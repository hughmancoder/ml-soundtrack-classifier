"""
Phase 5: 75 Hz Hysteresis Post-Processing & GUI Schema Export.

Converts continuous 75 Hz frame probability matrices (T x 11) into clean,
timestamped instrument event intervals matching the desktop GUI schema:
    {"start_time", "end_time", "duration", "instrument", "confidence"}

Features:
- Temporal median filtering (default 0.35 s, recommended 0.2-0.5 s range)
- Per-class dual-threshold hysteresis (onset_thr / offset_thr)
- Short-gap merging and minimum-duration pruning
- Validation-set grid tuner for per-class onset/offset thresholds
- JSON & CSV export identical to the existing desktop GUI format
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import scipy.signal as signal

from data.build_manifest import SED_CLASSES


class SEDPostProcessor:
    """Converts 75 Hz frame probabilities into clean start/end cue intervals."""

    def __init__(
        self,
        class_labels: Sequence[str] = SED_CLASSES,
        fps: float = 75.0,
        onset_thr: Union[float, Mapping[str, float]] = 0.55,
        offset_thr: Union[float, Mapping[str, float]] = 0.30,
        median_window_sec: float = 0.35,
        min_duration_sec: float = 0.25,
        merge_gap_sec: float = 0.15,
    ):
        self.class_labels = list(class_labels)
        self.fps = float(fps)
        self.median_window_sec = float(median_window_sec)
        self.min_duration_sec = float(min_duration_sec)
        self.merge_gap_sec = float(merge_gap_sec)

        if isinstance(onset_thr, Mapping):
            self.onset_thr = {c: float(onset_thr.get(c, 0.55)) for c in self.class_labels}
        else:
            self.onset_thr = {c: float(onset_thr) for c in self.class_labels}

        if isinstance(offset_thr, Mapping):
            self.offset_thr = {c: float(offset_thr.get(c, 0.30)) for c in self.class_labels}
        else:
            self.offset_thr = {c: float(offset_thr) for c in self.class_labels}

        # Ensure offset <= onset per class
        for c in self.class_labels:
            if self.offset_thr[c] > self.onset_thr[c]:
                self.offset_thr[c] = self.onset_thr[c]

    def _median_kernel_size(self) -> int:
        if self.median_window_sec <= 0.0:
            return 1
        raw_k = int(round(self.median_window_sec * self.fps))
        k = raw_k if raw_k % 2 == 1 else raw_k + 1
        return max(3, k)

    def apply_median_filter(self, probs: np.ndarray) -> np.ndarray:
        """Applies per-class 1D median smoothing across time."""
        P = np.asarray(probs, dtype=np.float32)
        if P.ndim != 2 or P.shape[0] == 0:
            return P
        k = self._median_kernel_size()
        if k <= 1 or P.shape[0] < 3:
            return P.copy()
        eff_k = min(k, P.shape[0] if P.shape[0] % 2 == 1 else P.shape[0] - 1)
        if eff_k < 3:
            return P.copy()

        out = np.empty_like(P)
        for c in range(P.shape[1]):
            out[:, c] = signal.medfilt(P[:, c], kernel_size=eff_k)
        return out

    def decode_events(
        self,
        probs: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
        apply_median: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Applies median filtering + per-class dual-threshold hysteresis + gap merging
        + duration pruning and returns chronologically sorted GUI event dicts.
        """
        P = self.apply_median_filter(probs) if apply_median else np.asarray(probs, dtype=np.float32)
        if P.ndim != 2 or P.shape[0] == 0:
            return []

        num_frames, num_classes = P.shape
        dt = 1.0 / self.fps
        if timestamps is None:
            ts = np.arange(num_frames, dtype=np.float64) * dt
        else:
            ts = np.asarray(timestamps, dtype=np.float64)

        all_events: List[Dict[str, Any]] = []
        n_iter = min(num_classes, len(self.class_labels))

        for c in range(n_iter):
            cls_name = self.class_labels[c]
            p_on = self.onset_thr[cls_name]
            p_off = self.offset_thr[cls_name]
            col = P[:, c]

            raw_intervals: List[List[Any]] = []
            in_event = False
            start_idx = 0
            buf: List[float] = []

            for t in range(num_frames):
                val = float(col[t])
                if not in_event:
                    if val >= p_on:
                        in_event = True
                        start_idx = t
                        buf = [val]
                else:
                    if val >= p_off:
                        buf.append(val)
                    else:
                        in_event = False
                        s_t = float(ts[start_idx])
                        e_t = float(ts[t])
                        raw_intervals.append([s_t, e_t, buf])
                        buf = []

            if in_event:
                s_t = float(ts[start_idx])
                e_t = float(ts[-1]) + dt
                raw_intervals.append([s_t, e_t, buf])

            # Merge brief gaps for the same class
            merged: List[List[Any]] = []
            for s_t, e_t, vals in raw_intervals:
                if merged and (s_t - merged[-1][1]) <= self.merge_gap_sec:
                    merged[-1][1] = max(merged[-1][1], e_t)
                    merged[-1][2].extend(vals)
                else:
                    merged.append([s_t, e_t, list(vals)])

            # Prune short spikes
            for s_t, e_t, vals in merged:
                dur = e_t - s_t
                if dur >= self.min_duration_sec:
                    conf = float(np.mean(vals)) if vals else 0.0
                    all_events.append({
                        "start_time": round(s_t, 3),
                        "end_time": round(e_t, 3),
                        "duration": round(dur, 3),
                        "instrument": cls_name,
                        "confidence": round(conf, 4),
                    })

        all_events.sort(key=lambda e: (e["start_time"], e["end_time"], e["instrument"]))
        return all_events

    def process(self, probs: np.ndarray, timestamps: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
        return self.decode_events(probs, timestamps=timestamps, apply_median=True)

    def export_gui_annotations(
        self,
        events: Sequence[Mapping[str, Any]],
        json_path: Optional[str] = None,
        csv_path: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Exports detected events in the exact desktop GUI JSON / CSV schema."""
        if json_path:
            Path(json_path).parent.mkdir(parents=True, exist_ok=True)
            doc = {
                "metadata": metadata or {
                    "fps": self.fps,
                    "median_window_sec": self.median_window_sec,
                    "min_duration_sec": self.min_duration_sec,
                    "onset_thr": self.onset_thr,
                    "offset_thr": self.offset_thr,
                    "total_events": len(events),
                },
                "events": [dict(e) for e in events],
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=2)

        if csv_path:
            Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["start_time", "end_time", "duration", "instrument", "confidence"])
                for ev in events:
                    writer.writerow([
                        ev["start_time"],
                        ev["end_time"],
                        ev["duration"],
                        ev["instrument"],
                        ev["confidence"],
                    ])


def _hysteresis_binary(probs_1d: np.ndarray, p_on: float, p_off: float) -> np.ndarray:
    """Fast 1D dual-threshold hysteresis producing binary frame predictions."""
    out = np.zeros(len(probs_1d), dtype=np.int8)
    active = False
    for t in range(len(probs_1d)):
        val = probs_1d[t]
        if not active:
            if val >= p_on:
                active = True
                out[t] = 1
        else:
            if val >= p_off:
                out[t] = 1
            else:
                active = False
    return out


def tune_hysteresis_thresholds(
    val_probs_list: Sequence[np.ndarray],
    val_targets_list: Sequence[np.ndarray],
    class_labels: Sequence[str] = SED_CLASSES,
    fps: float = 75.0,
    onset_grid: Sequence[float] = (0.35, 0.45, 0.55, 0.65, 0.75),
    offset_ratio_grid: Sequence[float] = (0.5, 0.65, 0.8),
    median_window_sec: float = 0.35,
    default_onset: float = 0.55,
    default_offset: float = 0.30,
) -> Dict[str, Dict[str, float]]:
    """
    Tunes per-class hysteresis (onset_thr, offset_thr) on validation frame probabilities
    by maximizing frame-level F1 score.
    """
    pp = SEDPostProcessor(class_labels=class_labels, fps=fps, median_window_sec=median_window_sec)
    smoothed = [pp.apply_median_filter(p) for p in val_probs_list]

    onset_best: Dict[str, float] = {}
    offset_best: Dict[str, float] = {}

    for c_idx, cls_name in enumerate(class_labels):
        # Check if class has any positive validation frames
        total_pos = sum(int(np.sum(t[:, c_idx] >= 0.5)) for t in val_targets_list)
        if total_pos == 0:
            onset_best[cls_name] = float(default_onset)
            offset_best[cls_name] = float(default_offset)
            continue

        best_f1 = -1.0
        best_pair = (float(default_onset), float(default_offset))

        for p_on in onset_grid:
            for ratio in offset_ratio_grid:
                p_off = round(float(p_on) * float(ratio), 4)
                tp = fp = fn = 0
                for P_s, Y_t in zip(smoothed, val_targets_list):
                    pred = _hysteresis_binary(P_s[:, c_idx], p_on=float(p_on), p_off=p_off)
                    true = (Y_t[:, c_idx] >= 0.5).astype(np.int8)
                    tp += int(np.sum((pred == 1) & (true == 1)))
                    fp += int(np.sum((pred == 1) & (true == 0)))
                    fn += int(np.sum((pred == 0) & (true == 1)))
                denom = 2 * tp + fp + fn
                f1 = (2.0 * tp / denom) if denom > 0 else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_pair = (round(float(p_on), 4), p_off)

        onset_best[cls_name] = best_pair[0]
        offset_best[cls_name] = best_pair[1]

    return {"onset_thr": onset_best, "offset_thr": offset_best}


def _compute_frame_rms(audio: np.ndarray, sr: int, fps: float, num_frames: int) -> np.ndarray:
    """Computes frame-aligned RMS energy at `fps` Hz for a 1D waveform."""
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=-1)
    hop = max(1, int(round(sr / fps)))
    rms = np.zeros(num_frames, dtype=np.float32)
    n = len(y)
    if n == 0:
        return rms
    for t in range(num_frames):
        s = t * hop
        if s >= n:
            break
        e = min(n, s + hop)
        seg = y[s:e]
        rms[t] = float(np.sqrt(np.mean(seg * seg)))
    return rms


def _mask_to_events(
    mask: np.ndarray,
    scores: np.ndarray,
    label: str,
    fps: float,
    median_window_sec: float,
    min_duration_sec: float,
    merge_gap_sec: float,
) -> List[Dict[str, Any]]:
    """Smooths, merges, prunes, and converts a 1D boolean mask into GUI event dicts."""
    num_frames = len(mask)
    if num_frames == 0:
        return []

    arr = mask.astype(np.float32)
    if median_window_sec > 0.0 and num_frames >= 3:
        raw_k = int(round(median_window_sec * fps))
        k = raw_k if raw_k % 2 == 1 else raw_k + 1
        eff_k = min(max(3, k), num_frames if num_frames % 2 == 1 else num_frames - 1)
        if eff_k >= 3:
            arr = signal.medfilt(arr, kernel_size=eff_k)
    active = arr >= 0.5

    dt = 1.0 / fps
    raw_intervals: List[List[Any]] = []
    in_ev = False
    start_idx = 0
    for t in range(num_frames):
        if active[t] and not in_ev:
            in_ev = True
            start_idx = t
        elif not active[t] and in_ev:
            in_ev = False
            raw_intervals.append([start_idx * dt, t * dt, start_idx, t])
    if in_ev:
        raw_intervals.append([start_idx * dt, num_frames * dt, start_idx, num_frames])

    merged: List[List[Any]] = []
    for s_t, e_t, s_i, e_i in raw_intervals:
        if merged and (s_t - merged[-1][1]) <= merge_gap_sec:
            merged[-1][1] = max(merged[-1][1], e_t)
            merged[-1][3] = max(merged[-1][3], e_i)
        else:
            merged.append([s_t, e_t, s_i, e_i])

    events: List[Dict[str, Any]] = []
    for s_t, e_t, s_i, e_i in merged:
        dur = e_t - s_t
        if dur >= min_duration_sec:
            seg_scores = scores[s_i:e_i]
            conf = float(np.clip(np.mean(seg_scores) if len(seg_scores) > 0 else 0.0, 0.0, 1.0))
            events.append({
                "start_time": round(s_t, 3),
                "end_time": round(e_t, 3),
                "duration": round(dur, 3),
                "instrument": label,
                "confidence": round(conf, 4),
            })
    return events


def detect_nonmusic_and_dialogue_events(
    raw_audio: np.ndarray,
    probs: np.ndarray,
    instrument_events: Sequence[Mapping[str, Any]],
    dialogue_audio: Optional[np.ndarray] = None,
    fps: float = 75.0,
    sr: int = 24000,
    rms_silence_threshold: float = 0.008,
    dialogue_rms_threshold: float = 0.015,
    dialogue_ratio_threshold: float = 0.35,
    median_window_sec: float = 0.35,
    min_duration_sec: float = 0.50,
    merge_gap_sec: float = 0.35,
) -> List[Dict[str, Any]]:
    """
    Annotates `dialogue` (when a Stage 0 DX stem is provided) and audible `nonmusic`
    (foley, sword clashes, ambient room tone) segments complementary to the 11-class
    instrument events. Silent regions (RMS < rms_silence_threshold) are omitted.
    """
    P = np.asarray(probs, dtype=np.float32)
    if P.ndim != 2 or P.shape[0] == 0:
        return []
    num_frames = P.shape[0]

    rms_raw = _compute_frame_rms(raw_audio, sr=sr, fps=fps, num_frames=num_frames)
    music_active = np.zeros(num_frames, dtype=bool)
    for ev in instrument_events:
        s_i = max(0, int(round(float(ev["start_time"]) * fps)))
        e_i = min(num_frames, int(round(float(ev["end_time"]) * fps)))
        if e_i > s_i:
            music_active[s_i:e_i] = True

    max_music_prob = np.max(P, axis=1) if P.shape[1] > 0 else np.zeros(num_frames, dtype=np.float32)
    nonmusic_conf = np.clip(1.0 - max_music_prob, 0.0, 1.0)

    out_events: List[Dict[str, Any]] = []
    if dialogue_audio is not None and len(dialogue_audio) > 0:
        rms_dx = _compute_frame_rms(dialogue_audio, sr=sr, fps=fps, num_frames=num_frames)
        dx_ratio = np.clip(rms_dx / (rms_raw + 1e-6), 0.0, 1.0)
        dialogue_mask = (rms_dx >= float(dialogue_rms_threshold)) & (dx_ratio >= float(dialogue_ratio_threshold))
        dialogue_events = _mask_to_events(
            dialogue_mask,
            scores=dx_ratio,
            label="dialogue",
            fps=fps,
            median_window_sec=median_window_sec,
            min_duration_sec=min_duration_sec,
            merge_gap_sec=merge_gap_sec,
        )
        out_events.extend(dialogue_events)

        dialogue_active = np.zeros(num_frames, dtype=bool)
        for ev in dialogue_events:
            s_i = max(0, int(round(float(ev["start_time"]) * fps)))
            e_i = min(num_frames, int(round(float(ev["end_time"]) * fps)))
            if e_i > s_i:
                dialogue_active[s_i:e_i] = True

        nonmusic_mask = (rms_raw >= float(rms_silence_threshold)) & (~music_active) & (~dialogue_active)
    else:
        nonmusic_mask = (rms_raw >= float(rms_silence_threshold)) & (~music_active)

    nonmusic_events = _mask_to_events(
        nonmusic_mask,
        scores=nonmusic_conf,
        label="nonmusic",
        fps=fps,
        median_window_sec=median_window_sec,
        min_duration_sec=min_duration_sec,
        merge_gap_sec=merge_gap_sec,
    )
    out_events.extend(nonmusic_events)
    out_events.sort(key=lambda e: (e["start_time"], e["end_time"], e["instrument"]))
    return out_events

"""
Phase 2: Dynamic Polyphonic Cue Mixer & Offline Sharded Mixture Generator.

Synthesizes 10-second training mixtures at 24 kHz mono (exact 240,000 samples)
with aligned 75 Hz strong frame-level labels (750 x 11) and exact start/end
event annotations for PSDS evaluation.

- Mixes 1-4 active stems (blending Chinese solo stems and Western stems when
  both pools exist) with randomized loudness jitter and cosine cross-fades.
- Never loops/tiles short percussion strikes (avoids artificial tempo periodicity).
- Optionally adds low-level DX/FX background noise (label-free).
- Applies deterministic, seeded ArchivalFXChain degradation and saves shards
  offline so Stage 3 embedding caching is reproducible.
- Includes clean 24 kHz -> 16 kHz rational resampling for the BEATs branch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.signal as signal
import soundfile as sf
import torch
import yaml
from tqdm import tqdm

from data.archival_fx import ArchivalFXChain, ArchivalFXConfig, mix_noise_at_snr
from data.build_manifest import (
    CHINESE_CLASSES,
    CLASS_TO_IDX,
    NUM_CLASSES,
    SED_CLASSES,
    WESTERN_CLASSES,
    load_manifest,
)

CHINESE_INDICES = frozenset(CLASS_TO_IDX[c] for c in CHINESE_CLASSES)
WESTERN_INDICES = frozenset(CLASS_TO_IDX[c] for c in WESTERN_CLASSES)


def resample_to_16k(audio_24k: np.ndarray) -> np.ndarray:
    """Clean rational resampling from 24 kHz to 16 kHz (up=2, down=3) for BEATs."""
    arr = np.asarray(audio_24k, dtype=np.float32)
    if arr.ndim == 1:
        return signal.resample_poly(arr, up=2, down=3).astype(np.float32)
    return signal.resample_poly(arr, up=2, down=3, axis=-1).astype(np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resamples 1D float32 audio cleanly via polyphase rational resampling."""
    arr = np.asarray(audio, dtype=np.float32)
    if orig_sr == target_sr or len(arr) == 0:
        return arr
    gcd = int(np.gcd(int(orig_sr), int(target_sr)))
    up = int(target_sr) // gcd
    down = int(orig_sr) // gcd
    return signal.resample_poly(arr, up=up, down=down).astype(np.float32)


def _load_mono_24k(audio_path: str, target_sr: int = 24000) -> np.ndarray:
    y, sr = sf.read(audio_path, dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=-1)
    if int(sr) != target_sr:
        y = resample_audio(y, int(sr), target_sr)
    return y.astype(np.float32)


def _apply_cosine_fade(seg: np.ndarray, sr: int, fade_ms: float = 25.0) -> np.ndarray:
    fade_len = min(int(round(fade_ms * 0.001 * sr)), len(seg) // 2)
    if fade_len <= 1:
        return seg
    out = seg.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
    out[:fade_len] *= ramp
    out[-fade_len:] *= ramp[::-1]
    return out


def _rms_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x ** 2)))
    return 20.0 * np.log10(max(rms, 1e-8))


def _frames_to_events(frame_labels: np.ndarray, fps: float, class_names: Sequence[str]) -> List[Dict[str, Any]]:
    """Converts binary (T, C) frame mask into exact ground-truth start/end event dicts."""
    events: List[Dict[str, Any]] = []
    num_frames, num_classes = frame_labels.shape
    for c in range(num_classes):
        active = frame_labels[:, c] >= 0.5
        if not np.any(active):
            continue
        padded = np.concatenate([[False], active, [False]])
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        for s, e in zip(starts, ends):
            events.append({
                "class": str(class_names[c]),
                "class_idx": int(c),
                "start_sec": round(float(s) / fps, 4),
                "end_sec": round(float(e) / fps, 4),
            })
    events.sort(key=lambda ev: (ev["start_sec"], ev["end_sec"], ev["class"]))
    return events


def _synthetic_bg_bed(num_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesizes a soft speech/room-like bandlimited background bed when no DX/FX clips exist."""
    white = rng.standard_normal(num_samples).astype(np.float32)
    nyq = 0.5 * sr
    lo = float(rng.uniform(150.0, 400.0))
    hi = float(rng.uniform(1500.0, min(4200.0, nyq * 0.8)))
    sos = signal.butter(N=2, Wn=[lo, hi], btype="bandpass", fs=sr, output="sos")
    bed = signal.sosfilt(sos, white).astype(np.float32)
    # Slow amplitude envelope modulation simulating distant ambience / dialogue bursts
    t = np.arange(num_samples, dtype=np.float64) / float(sr)
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * float(rng.uniform(0.3, 1.5)) * t + float(rng.uniform(0, 2 * np.pi)))
    bed = (bed * env).astype(np.float32)
    std = float(np.std(bed))
    return (bed / std).astype(np.float32) if std > 1e-6 else bed


def _record_active_class_indices(rec: Mapping[str, Any]) -> List[int]:
    labels = rec.get("labels", [])
    mask = rec.get("label_mask", [1] * len(labels))
    return [i for i, (y, m) in enumerate(zip(labels, mask)) if int(y) == 1 and int(m) == 1]


class PolyphonicCueMixer:
    """
    Dynamic polyphonic cue synthesizer generating 10s 24 kHz mono mixtures with
    exact 75 Hz strong frame-level labels (750 x 11) and optional archival FX.
    """

    def __init__(
        self,
        sr: int = 24000,
        duration_sec: float = 10.0,
        fps: int = 75,
        min_sources: int = 1,
        max_sources: int = 4,
        bg_noise_prob: float = 0.35,
        loudness_jitter_db: Tuple[float, float] = (-10.0, 4.0),
        activity_rms_db: float = -40.0,
        min_cue_sec: float = 1.5,
        fade_ms: float = 25.0,
        fx_chain: Optional[ArchivalFXChain] = None,
        class_names: Sequence[str] = SED_CLASSES,
    ):
        self.sr = int(sr)
        self.duration_sec = float(duration_sec)
        self.fps = int(fps)
        self.num_samples = int(round(self.sr * self.duration_sec))
        self.num_frames = int(round(self.fps * self.duration_sec))
        self.samples_per_frame = self.num_samples / float(self.num_frames)
        self.min_sources = max(1, int(min_sources))
        self.max_sources = max(self.min_sources, int(max_sources))
        self.bg_noise_prob = float(bg_noise_prob)
        self.loudness_jitter_db = tuple(float(v) for v in loudness_jitter_db)
        self.activity_rms_db = float(activity_rms_db)
        self.min_cue_sec = float(min_cue_sec)
        self.fade_ms = float(fade_ms)
        self.fx_chain = fx_chain
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)

    def _sample_sources(
        self,
        source_records: Sequence[Mapping[str, Any]],
        rng: np.random.Generator,
    ) -> List[Mapping[str, Any]]:
        if not source_records:
            raise ValueError("source_records must be non-empty.")

        # Prefer fully-labeled single-instrument stems for exact strong frame labels
        labeled_pool = [r for r in source_records if _record_active_class_indices(r)]
        pool = labeled_pool if labeled_pool else list(source_records)

        k_max = min(self.max_sources, len(pool))
        k_min = min(self.min_sources, k_max)
        k = int(rng.integers(k_min, k_max + 1))

        # Split into Chinese and Western pools to encourage realistic cross-cultural blends
        cn_pool = [r for r in pool if any(i in CHINESE_INDICES for i in _record_active_class_indices(r))]
        west_pool = [r for r in pool if any(i in WESTERN_INDICES for i in _record_active_class_indices(r))]

        selected: List[Mapping[str, Any]] = []
        used_clips: set[str] = set()
        used_classes: set[int] = set()

        def _try_pick(candidate_pool: Sequence[Mapping[str, Any]], prefer_new_class: bool = True) -> bool:
            if not candidate_pool:
                return False
            cands = [r for r in candidate_pool if str(r.get("clip_id")) not in used_clips]
            if not cands:
                return False
            if prefer_new_class:
                novel = [r for r in cands if any(c not in used_classes for c in _record_active_class_indices(r))]
                if novel:
                    cands = novel
            pick = cands[int(rng.integers(0, len(cands)))]
            selected.append(pick)
            used_clips.add(str(pick.get("clip_id")))
            used_classes.update(_record_active_class_indices(pick))
            return True

        # Seed mix with one Chinese and one Western stem if both available and k >= 2
        if cn_pool and west_pool and k >= 2 and rng.random() < 0.7:
            _try_pick(cn_pool)
            _try_pick(west_pool)

        attempts = 0
        while len(selected) < k and attempts < k * 6:
            attempts += 1
            if not _try_pick(pool, prefer_new_class=True):
                _try_pick(pool, prefer_new_class=False)
        return selected

    def _select_segment(self, audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Selects a 1.5s-10.0s crop (or full clip if shorter, never tiling)."""
        if len(audio) <= self.num_samples:
            min_len = min(len(audio), int(round(self.min_cue_sec * self.sr)))
            if len(audio) <= min_len:
                return audio.copy()
            target_len = int(rng.integers(min_len, len(audio) + 1))
            max_start = len(audio) - target_len
            start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            return audio[start:start + target_len].copy()

        min_len = min(self.num_samples, int(round(self.min_cue_sec * self.sr)))
        target_len = int(rng.integers(min_len, self.num_samples + 1))
        max_start = len(audio) - target_len
        start = int(rng.integers(0, max_start + 1))
        return audio[start:start + target_len].copy()

    def _mark_active_frames(
        self,
        placed_seg: np.ndarray,
        start_sample: int,
        active_classes: Sequence[int],
        frame_labels: np.ndarray,
    ) -> None:
        end_sample = start_sample + len(placed_seg)
        f_start = max(0, int(np.floor(start_sample / self.samples_per_frame)))
        f_end = min(self.num_frames, int(np.ceil(end_sample / self.samples_per_frame)))
        if f_end <= f_start or not active_classes:
            return

        # Gate frame activation by local RMS energy so silent gaps in solo stems aren't labeled active
        any_active = False
        peak = float(np.max(np.abs(placed_seg)))
        if peak < 1e-6:
            return
        local_buf = np.zeros(self.num_samples, dtype=np.float32)
        local_buf[start_sample:end_sample] = placed_seg

        active_frames: List[int] = []
        for t in range(f_start, f_end):
            s0 = int(round(t * self.samples_per_frame))
            s1 = min(self.num_samples, int(round((t + 1) * self.samples_per_frame)))
            if s1 <= s0:
                continue
            if _rms_db(local_buf[s0:s1]) >= self.activity_rms_db:
                active_frames.append(t)
                any_active = True

        if not any_active:
            # Fallback for very quiet recordings: mark full placed interval
            active_frames = list(range(f_start, f_end))

        for t in active_frames:
            for c_idx in active_classes:
                frame_labels[t, c_idx] = 1.0

    def mix_single(
        self,
        source_records: Sequence[Mapping[str, Any]],
        bg_records: Optional[Sequence[Mapping[str, Any]]] = None,
        seed: int = 0,
        clip_id: Optional[str] = None,
        split: str = "train",
        apply_fx: bool = True,
        empty_mix_prob: float = 0.0,
    ) -> Dict[str, Any]:
        """Synthesizes one 10s polyphonic mixture with exact 75 Hz strong labels."""
        rng = np.random.default_rng(seed)
        is_empty_mix = bool(empty_mix_prob > 0.0 and rng.random() < empty_mix_prob)

        mix = np.zeros(self.num_samples, dtype=np.float32)
        frame_labels = np.zeros((self.num_frames, self.num_classes), dtype=np.float32)
        source_clip_ids: List[str] = []
        source_piece_ids: List[str] = []

        if not is_empty_mix:
            chosen = self._sample_sources(source_records, rng)
            for rec in chosen:
                audio_path = str(rec["audio_path"])
                if not os.path.exists(audio_path):
                    continue
                raw = _load_mono_24k(audio_path, target_sr=self.sr)
                if len(raw) < 16:
                    continue

                seg = self._select_segment(raw, rng)
                seg = _apply_cosine_fade(seg, self.sr, fade_ms=self.fade_ms)

                # Normalize stem RMS mildly then apply randomized loudness jitter (dB)
                seg_rms = float(np.sqrt(np.mean(seg ** 2)))
                if seg_rms > 1e-6:
                    target_rms = 0.12 * (10.0 ** (float(rng.uniform(*self.loudness_jitter_db)) / 20.0))
                    seg = seg * (target_rms / seg_rms)

                max_offset = max(0, self.num_samples - len(seg))
                start_sample = int(rng.integers(0, max_offset + 1)) if max_offset > 0 else 0
                end_sample = min(self.num_samples, start_sample + len(seg))
                seg = seg[:end_sample - start_sample]

                mix[start_sample:end_sample] += seg

                active_classes = _record_active_class_indices(rec)
                self._mark_active_frames(seg, start_sample, active_classes, frame_labels)
                source_clip_ids.append(str(rec.get("clip_id", "")))
                source_piece_ids.append(str(rec.get("piece_id", "")))

        # Optional background DX/FX noise (zero instrument labels), always added for pure nonmusic mixes
        used_bg = False
        if is_empty_mix or (rng.random() < self.bg_noise_prob):
            used_bg = True
            bg_audio: Optional[np.ndarray] = None
            if bg_records:
                valid_bg = [r for r in bg_records if os.path.exists(str(r.get("audio_path", "")))]
                if valid_bg:
                    bg_rec = valid_bg[int(rng.integers(0, len(valid_bg)))]
                    raw_bg = _load_mono_24k(str(bg_rec["audio_path"]), target_sr=self.sr)
                    if len(raw_bg) >= self.num_samples:
                        off = int(rng.integers(0, len(raw_bg) - self.num_samples + 1))
                        bg_audio = raw_bg[off:off + self.num_samples]
                    elif len(raw_bg) > 0:
                        bg_audio = np.zeros(self.num_samples, dtype=np.float32)
                        off = int(rng.integers(0, self.num_samples - len(raw_bg) + 1))
                        bg_audio[off:off + len(raw_bg)] = raw_bg
                    if is_empty_mix:
                        source_clip_ids.append(str(bg_rec.get("clip_id", "")))
                        source_piece_ids.append(str(bg_rec.get("piece_id", "")))
            if bg_audio is None:
                bg_audio = _synthetic_bg_bed(self.num_samples, self.sr, rng)

            if is_empty_mix:
                bg_rms = float(np.sqrt(np.mean(bg_audio ** 2)))
                if bg_rms > 1e-6:
                    target_rms = 0.10 * (10.0 ** (float(rng.uniform(-8.0, 3.0)) / 20.0))
                    bg_audio = bg_audio * (target_rms / bg_rms)
                mix = bg_audio.astype(np.float32)
            else:
                bg_snr = float(rng.uniform(10.0, 26.0))
                mix = mix_noise_at_snr(mix, bg_audio, bg_snr)

        # Peak-normalize composite mix cleanly before optical FX chain
        peak = float(np.max(np.abs(mix)))
        if peak > 0.95:
            mix = mix * (0.95 / peak)

        fx_meta: Dict[str, Any] = {"applied": []}
        if apply_fx and self.fx_chain is not None:
            mix, fx_meta = self.fx_chain.apply_with_metadata(mix, seed=int(seed) + 1_000_003)

        clip_labels = (np.max(frame_labels, axis=0) >= 0.5).astype(np.float32)
        label_mask = np.ones(self.num_classes, dtype=np.float32)
        frame_events = _frames_to_events(frame_labels, float(self.fps), self.class_names)

        return {
            "clip_id": clip_id or f"mix_{split}_{seed:06d}",
            "split": str(split),
            "audio_24k": mix.astype(np.float32),
            "frame_labels": frame_labels.astype(np.float32),
            "clip_labels": clip_labels.astype(np.float32),
            "label_mask": label_mask,
            "has_strong_labels": True,
            "frame_events": frame_events,
            "source_clip_ids": source_clip_ids,
            "source_piece_ids": source_piece_ids,
            "used_bg_noise": used_bg,
            "fx_meta": fx_meta,
        }

    def generate_sharded_dataset(
        self,
        manifest_records: Sequence[Mapping[str, Any]],
        output_dir: str = "data/mixtures",
        num_train: int = 1000,
        num_val: int = 200,
        num_test: int = 200,
        shard_size: int = 256,
        bg_records: Optional[Sequence[Mapping[str, Any]]] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Generates deterministic offline degraded mixture shards strictly per split.
        Never mixes pieces across train/val/test.
        """
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        # Exclude strictly held-out gold_wuxia_eval from synthetic mixing
        mixable = [
            r for r in manifest_records
            if r.get("source_dataset") != "gold_wuxia_eval"
            and os.path.exists(str(r.get("audio_path", "")))
        ]

        # Partition fully-labeled instruments vs label-free nonmusic DX/FX background clips per split
        split_pools: Dict[str, List[Mapping[str, Any]]] = {"train": [], "val": [], "test": []}
        bg_pools: Dict[str, List[Mapping[str, Any]]] = {"train": [], "val": [], "test": []}
        for r in mixable:
            s = str(r.get("split", "train"))
            if s not in split_pools:
                continue
            if sum(int(x) for x in r.get("label_mask", [])) == self.num_classes:
                if sum(int(x) for x in r.get("labels", [])) > 0:
                    split_pools[s].append(r)
                else:
                    bg_pools[s].append(r)

        split_counts = {"train": int(num_train), "val": int(num_val), "test": int(num_test)}
        shards_by_split: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
        generated_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

        hasher = hashlib.sha256()
        hasher.update(json.dumps({
            "sr": self.sr,
            "duration_sec": self.duration_sec,
            "fps": self.fps,
            "min_sources": self.min_sources,
            "max_sources": self.max_sources,
            "seed": seed,
            "counts": split_counts,
            "fx": self.fx_chain.to_dict() if self.fx_chain else None,
        }, sort_keys=True).encode("utf-8"))

        for split_idx, split_name in enumerate(("train", "val", "test")):
            pool = split_pools[split_name]
            target_n = split_counts[split_name]
            if target_n <= 0 or not pool:
                continue

            # Deterministic split seed offset
            base_seed = seed * 100_000 + split_idx * 10_000
            buffer: List[Dict[str, Any]] = []
            shard_idx = 0

            def _flush() -> None:
                nonlocal shard_idx
                if not buffer:
                    return
                shard_path = out_root / f"{split_name}_shard_{shard_idx:04d}.pt"
                torch.save(buffer, str(shard_path))
                shards_by_split[split_name].append(str(shard_path))
                shard_idx += 1
                buffer.clear()

            for i in tqdm(range(target_n), desc=f"Mixing {split_name} shards"):
                item_seed = base_seed + i
                clip_id = f"mix_{split_name}_{i:06d}"
                split_bg = list(bg_records or []) + bg_pools[split_name]
                sample = self.mix_single(
                    source_records=pool,
                    bg_records=split_bg if split_bg else None,
                    seed=item_seed,
                    clip_id=clip_id,
                    split=split_name,
                    apply_fx=True,
                    empty_mix_prob=0.12,
                )
                buffer.append(sample)
                generated_counts[split_name] += 1
                hasher.update(f"{clip_id}:{','.join(sample['source_clip_ids'])}".encode("utf-8"))

                if len(buffer) >= shard_size:
                    _flush()
            _flush()

        manifest = {
            "dataset_version_hash": hasher.hexdigest()[:16],
            "sr": self.sr,
            "duration_sec": self.duration_sec,
            "fps": self.fps,
            "num_samples": self.num_samples,
            "num_frames": self.num_frames,
            "classes": self.class_names,
            "counts": generated_counts,
            "shards": shards_by_split,
            "fx_config": self.fx_chain.to_dict() if self.fx_chain else None,
        }
        manifest_path = out_root / "mixtures_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"[mixer] Saved mixtures manifest (hash={manifest['dataset_version_hash']}, counts={generated_counts}) -> {manifest_path}")
        return manifest


def _load_sed_config(config_path: str) -> Dict[str, Any]:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return dict((yaml.safe_load(f) or {}).get("sed", {}))
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate offline degraded 10s polyphonic mixtures at 24 kHz / 75 Hz")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--manifest", type=str, default=None, help="Path to unified_manifest.jsonl or .parquet")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for mixture shards")
    parser.add_argument("--num-train", type=int, default=1000, help="Number of training mixtures")
    parser.add_argument("--num-val", type=int, default=200, help="Number of validation mixtures")
    parser.add_argument("--num-test", type=int, default=200, help="Number of test mixtures")
    parser.add_argument("--shard-size", type=int, default=None, help="Clips per .pt shard")
    parser.add_argument("--no-fx", action="store_true", help="Disable ArchivalFXChain degradation (for ablation)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    args = parser.parse_args()

    sed_cfg = _load_sed_config(args.config)
    mix_cfg = sed_cfg.get("mixer", {})
    fx_cfg = sed_cfg.get("archival_fx", {})
    man_cfg = sed_cfg.get("manifest", {})

    manifest_path = args.manifest or man_cfg.get("manifest_path", "data/manifests/unified_manifest.jsonl")
    if not os.path.exists(manifest_path):
        print(f"[mixer] Manifest not found at {manifest_path}. Run src/data/build_manifest.py after downloading datasets.")
        return

    records = load_manifest(manifest_path)
    if not records:
        print(f"[mixer] Manifest {manifest_path} is empty. Download datasets and rebuild manifest first.")
        return

    fx_chain = None if args.no_fx else ArchivalFXChain(
        sr=int(mix_cfg.get("sample_rate", 24000)),
        config=ArchivalFXConfig.from_dict(fx_cfg),
    )

    mixer = PolyphonicCueMixer(
        sr=int(mix_cfg.get("sample_rate", 24000)),
        duration_sec=float(mix_cfg.get("duration_sec", 10.0)),
        fps=int(mix_cfg.get("fps", 75)),
        min_sources=int(mix_cfg.get("min_sources", 1)),
        max_sources=int(mix_cfg.get("max_sources", 4)),
        bg_noise_prob=float(mix_cfg.get("bg_noise_prob", 0.35)),
        loudness_jitter_db=tuple(mix_cfg.get("loudness_jitter_db", [-10.0, 4.0])),
        activity_rms_db=float(mix_cfg.get("activity_rms_db", -40.0)),
        fx_chain=fx_chain,
        class_names=sed_cfg.get("classes", SED_CLASSES),
    )

    mixer.generate_sharded_dataset(
        manifest_records=records,
        output_dir=args.output_dir or mix_cfg.get("output_dir", "data/mixtures"),
        num_train=args.num_train,
        num_val=args.num_val,
        num_test=args.num_test,
        shard_size=int(args.shard_size or mix_cfg.get("shard_size", 256)),
        seed=int(args.seed if args.seed is not None else mix_cfg.get("seed", 42)),
    )


if __name__ == "__main__":
    main()

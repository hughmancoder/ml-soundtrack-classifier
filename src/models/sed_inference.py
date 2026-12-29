"""
Stage 4 Inference Wrapper for DualResolutionFusionSED (GUI & CLI).

Provides `run_sed_inference(...)` returning event dicts matching the exact
desktop GUI schema:
    {"start_time", "end_time", "duration", "instrument", "confidence"}
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import soundfile as sf
import torch
import yaml

from data.build_manifest import SED_CLASSES
from data.mixer import resample_audio
from eval.postprocess import SEDPostProcessor, detect_nonmusic_and_dialogue_events
from features.extract_embeddings import (
    BEATsExtractor,
    MERTMultiLayerExtractor,
    extract_cqt_hpss_batch,
    resolve_device,
)
from models.fusion_sed import DualResolutionFusionSED
from preprocess.separate_cass import BandItFilmSeparator
from soundtrack_classifier.evaluation_utils import prepare_audio_file


def _load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def run_sed_inference(
    audio_path: str,
    model_path: Optional[str] = None,
    class_labels: Optional[Sequence[str]] = None,
    mert_model_id: Optional[str] = None,
    use_beats: Optional[bool] = None,
    beats_checkpoint: Optional[str] = None,
    use_cqt_hpss: Optional[bool] = None,
    isolate_stems: bool = False,
    stem_mix_ratio: float = 0.85,
    separation_backend: str = "bandit",
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
    fps: float = 75.0,
    onset_thr: float = 0.55,
    offset_thr: float = 0.30,
    median_window_sec: float = 0.35,
    min_duration_sec: float = 0.25,
    merge_gap_sec: float = 0.15,
    include_nonmusic: bool = True,
    use_tuned_thresholds: Optional[bool] = None,
    device: Optional[str] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Runs end-to-end 4-stage SED inference on an audio or video file:
    Stage 0 (optional): BandIt CASS separation with configurable stem_mix_ratio (HTDemucs fallback)
    Stage 1: 75 Hz multi-layer MERT/CultureMERT (+ optional BEATs / HPSS CQT)
    Stage 3: DualResolutionFusionSED overlap-averaged frame probabilities
    Stage 4: Median smoothing + dual-threshold hysteresis + optional dialogue/nonmusic annotation
    """
    cfg = config if config is not None else _load_config()
    sed_cfg = cfg.get("sed", {})
    emb_cfg = sed_cfg.get("embeddings", {})
    model_cfg = dict(sed_cfg.get("model", {}))
    sep_cfg = sed_cfg.get("separation", {})
    post_cfg = sed_cfg.get("postprocess", {})

    dev = resolve_device(device or emb_cfg.get("device", "mps"))
    labels = list(class_labels or sed_cfg.get("classes", SED_CLASSES))
    eff_use_tuned = (
        bool(post_cfg.get("use_tuned_thresholds", False))
        if use_tuned_thresholds is None
        else bool(use_tuned_thresholds)
    )

    if progress_callback:
        progress_callback(0.05, "Preparing audio stream (24 kHz mono)...")
    raw_wav_path = prepare_audio_file(audio_path)
    wav_path = raw_wav_path
    dialogue_stem_path: Optional[str] = None

    # Stage 0: optional BandIt / HTDemucs stem isolation with MX blend
    if isolate_stems and stem_mix_ratio > 0.0:
        if progress_callback:
            progress_callback(0.12, f"Stage 0: Isolating music stem ({separation_backend}, ratio={stem_mix_ratio:.2f})...")
        try:
            separator = BandItFilmSeparator(
                backend=separation_backend or sep_cfg.get("backend", "bandit"),
                checkpoint_path=sep_cfg.get("checkpoint"),
                output_dir=sep_cfg.get("output_dir", "data/stems/bandit"),
                device=str(dev),
                allow_fallback=True,
            )
            sep_res = separator.separate(raw_wav_path, stem_mix_ratio=stem_mix_ratio)
            wav_path = sep_res["selected_audio"]
            dx_cand = sep_res.get("dialogue_stem")
            if dx_cand and os.path.exists(str(dx_cand)):
                dialogue_stem_path = str(dx_cand)
        except Exception as exc:
            print(f"[sed_inference] Warning: Stem separation failed ({exc}). Using raw mono audio.")

    # Load model checkpoint (or initialize architecture if checkpoint missing)
    ckpt_mert_id: Optional[str] = None
    ckpt_path = model_path or sed_cfg.get("training", {}).get("checkpoint_path", "models/fusion_sed_best.pt")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "model_config" in ckpt:
            model_cfg = dict(ckpt["model_config"])
        ckpt_mert_id = ckpt.get("mert_model_id")
        labels = list(ckpt.get("classes", labels))
        sed_head = DualResolutionFusionSED(**model_cfg)
        state = ckpt.get("state_dict", ckpt.get("head_state_dict"))
        if state is not None:
            sed_head.load_state_dict(state, strict=False)
        if eff_use_tuned:
            tuned = ckpt.get("tuned_thresholds")
            if isinstance(tuned, dict):
                if "onset_thr" in tuned:
                    onset_thr = tuned["onset_thr"]
                if "offset_thr" in tuned:
                    offset_thr = tuned["offset_thr"]
    else:
        print(f"[sed_inference] Notice: Checkpoint {ckpt_path} not found. Using initialized DualResolutionFusionSED.")
        model_cfg["num_classes"] = len(labels)
        model_cfg["use_beats"] = bool(use_beats) if use_beats is not None else False
        model_cfg["use_cqt_hpss"] = bool(use_cqt_hpss) if use_cqt_hpss is not None else False
        sed_head = DualResolutionFusionSED(**model_cfg)

    sed_head.to(dev).eval()

    eff_use_beats = bool(sed_head.use_beats) if use_beats is None else (bool(use_beats) and bool(sed_head.use_beats))
    eff_use_cqt = bool(sed_head.use_cqt_hpss) if use_cqt_hpss is None else (bool(use_cqt_hpss) and bool(sed_head.use_cqt_hpss))

    # Load audio at 24 kHz mono
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    if int(sr) != 24000:
        audio = resample_audio(audio, int(sr), 24000)

    total_samples = len(audio)
    total_sec = total_samples / 24000.0
    total_frames = max(1, int(round(total_sec * fps)))

    win_samples = max(1, int(round(window_sec * 24000)))
    hop_samples = max(1, int(round(hop_sec * 24000)))
    win_frames = max(1, int(round(window_sec * fps)))

    if progress_callback:
        progress_callback(0.25, "Stage 1: Loading MERT/CultureMERT backbone (MPS FP32)...")

    mert_ext = MERTMultiLayerExtractor(
        model_id=mert_model_id or ckpt_mert_id or emb_cfg.get("mert_model_id", "m-a-p/MERT-v1-95M"),
        include_input_layer=(sed_head.mert_num_layers >= 13),
        device=str(dev),
        fp16=False,
        target_fps=int(round(fps)),
    )
    beats_ext = (
        BEATsExtractor(
            checkpoint_path=beats_checkpoint or emb_cfg.get("beats_checkpoint"),
            device=str(dev),
            fp16=False,
            target_fps=int(round(fps)),
        )
        if eff_use_beats
        else None
    )

    prob_sum = np.zeros((total_frames, len(labels)), dtype=np.float32)
    prob_cnt = np.zeros((total_frames, 1), dtype=np.float32)

    starts = list(range(0, max(1, total_samples - win_samples + 1), hop_samples))
    if not starts or (starts[-1] + win_samples < total_samples):
        starts.append(max(0, total_samples - win_samples))

    for i, s_idx in enumerate(starts):
        seg = audio[s_idx:s_idx + win_samples]
        valid_len = len(seg)
        if valid_len < win_samples:
            seg = np.pad(seg, (0, win_samples - valid_len))

        if progress_callback:
            ratio = 0.30 + 0.55 * (i / max(1, len(starts)))
            progress_callback(ratio, f"Scoring window {i + 1}/{len(starts)} at 75 Hz...")

        mert_t = mert_ext.extract_batch([seg], target_frames=win_frames).to(dev)
        beats_t = beats_ext.extract_batch([seg], target_frames=win_frames).to(dev) if beats_ext is not None else None
        cqt_t = extract_cqt_hpss_batch([seg]).to(dev) if eff_use_cqt else None

        with torch.no_grad():
            out = sed_head(mert_t, beats=beats_t, cqt_hpss=cqt_t)
            fp = torch.sigmoid(out["frame_logits"]).squeeze(0).cpu().numpy()

        f_start = int(round((s_idx / 24000.0) * fps))
        valid_frames = min(win_frames, total_frames - f_start, int(round((valid_len / 24000.0) * fps)))
        if valid_frames > 0:
            prob_sum[f_start:f_start + valid_frames] += fp[:valid_frames]
            prob_cnt[f_start:f_start + valid_frames] += 1.0

    probs = prob_sum / np.maximum(prob_cnt, 1.0)

    if progress_callback:
        progress_callback(0.90, "Stage 4: Applying median smoothing and hysteresis decoding...")

    post = SEDPostProcessor(
        class_labels=labels,
        fps=fps,
        onset_thr=onset_thr,
        offset_thr=offset_thr,
        median_window_sec=median_window_sec,
        min_duration_sec=min_duration_sec,
        merge_gap_sec=merge_gap_sec,
    )
    events = post.process(probs)

    if include_nonmusic:
        if progress_callback:
            progress_callback(0.95, "Stage 4: Annotating dialogue & non-music segments...")
        raw_audio = audio
        if raw_wav_path != wav_path and os.path.exists(raw_wav_path):
            raw_audio, raw_sr = sf.read(raw_wav_path, dtype="float32")
            if raw_audio.ndim > 1:
                raw_audio = np.mean(raw_audio, axis=-1)
            if int(raw_sr) != 24000:
                raw_audio = resample_audio(raw_audio, int(raw_sr), 24000)

        dx_audio: Optional[np.ndarray] = None
        if dialogue_stem_path is not None and os.path.exists(dialogue_stem_path):
            dx_audio, dx_sr = sf.read(dialogue_stem_path, dtype="float32")
            if dx_audio.ndim > 1:
                dx_audio = np.mean(dx_audio, axis=-1)
            if int(dx_sr) != 24000:
                dx_audio = resample_audio(dx_audio, int(dx_sr), 24000)

        extra_events = detect_nonmusic_and_dialogue_events(
            raw_audio=raw_audio,
            probs=probs,
            instrument_events=events,
            dialogue_audio=dx_audio,
            fps=fps,
            sr=24000,
            rms_silence_threshold=float(post_cfg.get("rms_silence_threshold", 0.008)),
            dialogue_rms_threshold=float(post_cfg.get("dialogue_rms_threshold", 0.015)),
            dialogue_ratio_threshold=float(post_cfg.get("dialogue_ratio_threshold", 0.35)),
            median_window_sec=median_window_sec,
            min_duration_sec=float(post_cfg.get("nonmusic_min_duration_sec", 0.50)),
            merge_gap_sec=float(post_cfg.get("nonmusic_merge_gap_sec", 0.35)),
        )
        events = sorted(
            list(events) + extra_events,
            key=lambda e: (e["start_time"], e["end_time"], e["instrument"]),
        )

    if progress_callback:
        progress_callback(1.0, "Fusion SED inference complete!")
    return events

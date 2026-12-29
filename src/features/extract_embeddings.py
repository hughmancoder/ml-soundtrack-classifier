"""
Phase 3 (Stage 1): Cached Multi-Layer Foundation Embeddings Extraction.

Decouples heavy backbone inference from SED head training on Apple Silicon M4:
- MPS guardrail: defaults strictly to torch.float32 (rejects torch.bfloat16 on MPS).
  FP16 is supported strictly as an opt-in benchmarking flag (`--fp16`).
- MERT / CultureMERT branch (24 kHz mono -> 75 Hz frame rate, D=768):
  Supports `m-a-p/MERT-v1-95M` and `ntua-slp/CultureMERT-95M`, extracting all
  Transformer layers (plus optional CNN input layer -> L=13).
- BEATs branch (16 kHz mono via clean 2:3 polyphase resampling -> D=768):
  Linearly interpolates BEATs temporal tokens to match the exact 75 Hz grid.
- Optional 2-channel HPSS CQT branch reusing `soundtrack_classifier.features.cqt`.
- Versioned cache persistence keyed by dataset_version_hash + model config so
  repeated SED head experiments skip backbone forward passes completely.
"""
from __future__ import annotations

import os

# Prevent macOS transformers -> TensorFlow/Keras + pyarrow SIGABRT crash after torch import
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from data.build_manifest import load_manifest
from data.mixer import resample_audio, resample_to_16k

MERT_MODEL_ALIASES: Dict[str, str] = {
    "mert": "m-a-p/MERT-v1-95M",
    "mert-v1-95m": "m-a-p/MERT-v1-95M",
    "culturemert": "ntua-slp/CultureMERT-95M",
    "culturemert-95m": "ntua-slp/CultureMERT-95M",
}


def resolve_mert_model_id(name_or_id: str) -> str:
    return MERT_MODEL_ALIASES.get(name_or_id.strip().lower(), name_or_id.strip())


def resolve_device(device: Optional[str] = None) -> torch.device:
    if device is None:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def assert_valid_mps_dtype(device: torch.device, dtype: torch.dtype) -> None:
    """Explicitly guards against unsupported/unstable bfloat16 on Apple Silicon MPS."""
    if device.type == "mps" and dtype == torch.bfloat16:
        raise ValueError(
            "torch.bfloat16 is disallowed on Apple Silicon MPS in this pipeline. "
            "Use torch.float32 (default) or explicitly benchmark torch.float16."
        )


def _file_sha256_short(path: Optional[str]) -> str:
    if not path or not os.path.exists(path):
        return "none"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _align_time_axis(x: torch.Tensor, target_frames: int) -> torch.Tensor:
    """
    Linearly interpolates temporal axis to exact target_frames.
    Accepts (B, T, D) or (B, L, T, D).
    """
    if x.dim() == 3:
        if x.shape[1] == target_frames:
            return x
        return F.interpolate(
            x.transpose(1, 2), size=target_frames, mode="linear", align_corners=False
        ).transpose(1, 2)
    if x.dim() == 4:
        b, l, t, d = x.shape
        if t == target_frames:
            return x
        flat = x.reshape(b * l, t, d).transpose(1, 2)
        interp = F.interpolate(flat, size=target_frames, mode="linear", align_corners=False)
        return interp.transpose(1, 2).reshape(b, l, target_frames, d)
    raise ValueError(f"Expected 3D or 4D tensor for temporal alignment, got shape {tuple(x.shape)}.")


class MERTMultiLayerExtractor:
    """
    Extracts all Transformer hidden states from MERT-v1-95M or CultureMERT-95M
    at 24 kHz mono aligned to the 75 Hz frame grid.
    """

    def __init__(
        self,
        model_id: str = "m-a-p/MERT-v1-95M",
        include_input_layer: bool = True,
        device: Optional[str] = "mps",
        fp16: bool = False,
        target_fps: int = 75,
        model: Optional[nn.Module] = None,
    ):
        self.model_id = resolve_mert_model_id(model_id)
        self.include_input_layer = bool(include_input_layer)
        self.device = resolve_device(device)
        self.dtype = torch.float16 if (fp16 and self.device.type in ("mps", "cuda")) else torch.float32
        assert_valid_mps_dtype(self.device, self.dtype)
        self.target_fps = int(target_fps)
        self.model: Optional[nn.Module] = model
        self._model_loaded = model is not None

    def load(self) -> None:
        if self._model_loaded and self.model is not None:
            self.model.to(device=self.device, dtype=self.dtype)
            self.model.eval()
            return
        from transformers import AutoModel

        print(f"[MERT] Loading {self.model_id} on {self.device} ({self.dtype})...")
        m = AutoModel.from_pretrained(self.model_id, trust_remote_code=True)
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        m.to(device=self.device, dtype=self.dtype)
        self.model = m
        self._model_loaded = True

    def extract_batch(
        self,
        waveforms_24k: Sequence[np.ndarray],
        target_frames: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Returns tensor of shape (B, L, target_frames, D) on CPU (float32).
        L=13 when include_input_layer=True (CNN input + 12 Transformer layers).
        """
        self.load()
        assert self.model is not None

        arr = np.stack([np.asarray(w, dtype=np.float32) for w in waveforms_24k], axis=0)
        if target_frames is None:
            duration_sec = arr.shape[1] / 24000.0
            target_frames = max(1, int(round(duration_sec * self.target_fps)))

        inp = torch.tensor(arr, dtype=self.dtype, device=self.device)
        with torch.no_grad():
            out = self.model(inp, output_hidden_states=True)
            if hasattr(out, "hidden_states") and out.hidden_states is not None:
                hs = list(out.hidden_states)
            elif isinstance(out, dict) and "hidden_states" in out:
                hs = list(out["hidden_states"])
            else:
                hs = [out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]]

            if not self.include_input_layer and len(hs) > 1:
                hs = hs[1:]

            stacked = torch.stack([h.float() for h in hs], dim=1)  # (B, L, T_raw, D)
            aligned = _align_time_axis(stacked, target_frames)
        return aligned.cpu()


class BEATsExtractor:
    """
    BEATs acoustic tokenizer feature extractor operating at 16 kHz.

    Collapses frequency patch tokens per temporal step and linearly interpolates
    the resulting sequence onto the exact 75 Hz MERT frame grid (B, target_frames, 768).
    Supports:
    1) Injected mock/custom PyTorch module (for offline tests)
    2) Installed official `beats` package
    3) Local checkpoint (.pt) compatible with BEATs state dict
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = "mps",
        fp16: bool = False,
        target_fps: int = 75,
        embed_dim: int = 768,
        model: Optional[nn.Module] = None,
    ):
        self.checkpoint_path = checkpoint_path
        self.device = resolve_device(device)
        self.dtype = torch.float16 if (fp16 and self.device.type in ("mps", "cuda")) else torch.float32
        assert_valid_mps_dtype(self.device, self.dtype)
        self.target_fps = int(target_fps)
        self.embed_dim = int(embed_dim)
        self.model: Optional[nn.Module] = model
        self._loaded = model is not None
        self._is_official_beats = False

    def load(self) -> None:
        if self._loaded and self.model is not None:
            self.model.to(device=self.device, dtype=self.dtype)
            self.model.eval()
            return

        if not self.checkpoint_path or not os.path.exists(self.checkpoint_path):
            raise RuntimeError(
                "BEATs checkpoint not found. Download BEATs_iter3_plus_AS2M.pt and pass "
                "`--beats-checkpoint path/to/BEATs_iter3_plus_AS2M.pt`, or disable BEATs with `--no-beats`."
            )

        # Try official Microsoft unilm BEATs package if installed
        try:
            from beats.BEATs import BEATs, BEATsConfig  # type: ignore

            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            cfg = BEATsConfig(ckpt["cfg"])
            m = BEATs(cfg)
            m.load_state_dict(ckpt["model"])
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
            m.to(device=self.device, dtype=self.dtype)
            self.model = m
            self._is_official_beats = True
            self._loaded = True
            return
        except ImportError:
            pass

        # Fallback: TorchScript or serialized nn.Module checkpoint
        try:
            m = torch.jit.load(self.checkpoint_path, map_location=self.device)
            m.eval()
            self.model = m
            self._loaded = True
            return
        except Exception:
            pass

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, nn.Module):
            ckpt.eval()
            ckpt.to(device=self.device, dtype=self.dtype)
            self.model = ckpt
            self._loaded = True
            return

        raise RuntimeError(
            f"Loaded BEATs checkpoint '{self.checkpoint_path}', but the official `beats` package "
            "(https://github.com/microsoft/unilm/tree/master/beats) is not installed to instantiate "
            "raw state dicts. Install `beats` or supply a TorchScript/nn.Module checkpoint, or pass `--no-beats`."
        )

    def extract_batch(
        self,
        waveforms_24k: Sequence[np.ndarray],
        target_frames: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Resamples 24 kHz waveforms to 16 kHz, extracts BEATs frame embeddings,
        and linearly interpolates temporal tokens to (B, target_frames, 768).
        """
        self.load()
        assert self.model is not None

        wavs_16k = [resample_to_16k(w) for w in waveforms_24k]
        max_len = max(len(w) for w in wavs_16k)
        padded = np.stack([np.pad(w, (0, max_len - len(w))) for w in wavs_16k], axis=0)

        if target_frames is None:
            duration_sec = len(waveforms_24k[0]) / 24000.0
            target_frames = max(1, int(round(duration_sec * self.target_fps)))

        inp = torch.tensor(padded, dtype=self.dtype, device=self.device)
        padding_mask = torch.zeros(inp.shape, dtype=torch.bool, device=self.device)

        with torch.no_grad():
            if self._is_official_beats:
                feats = self.model.extract_features(inp, padding_mask=padding_mask)[0]
            else:
                feats = self.model(inp)
                if isinstance(feats, (tuple, list)):
                    feats = feats[0]
                elif isinstance(feats, dict):
                    feats = feats.get("last_hidden_state", next(iter(feats.values())))

            feats = feats.float()
            # If output includes frequency patches (B, T_b, F_b, D), mean-pool frequency dim
            if feats.dim() == 4:
                feats = feats.mean(dim=2)
            # Align BEATs patch timeline onto exact 75 Hz MERT grid
            aligned = _align_time_axis(feats, target_frames)
        return aligned.cpu()


def extract_cqt_hpss_batch(
    waveforms_24k: Sequence[np.ndarray],
    sr_cqt: int = 22050,
    n_bins: int = 168,
    bins_per_octave: int = 24,
    hop_length: int = 512,
) -> torch.Tensor:
    """
    Reuses existing Archival CRNN 2-channel HPSS CQT front-end to extract
    (B, 2, n_bins, T_cqt) log-compressed z-normalized tensors.
    """
    from soundtrack_classifier.features.cqt import CQTExtractor

    extractor = CQTExtractor(
        sr=sr_cqt,
        fmin=65.4,
        n_bins=n_bins,
        bins_per_octave=bins_per_octave,
        hop_length=hop_length,
        device="cpu",
    )
    wavs_22k = [resample_audio(w, 24000, sr_cqt) for w in waveforms_24k]
    max_len = max(len(w) for w in wavs_22k)
    batch_t = torch.tensor(
        np.stack([np.pad(w, (0, max_len - len(w))) for w in wavs_22k], axis=0),
        dtype=torch.float32,
    )
    with torch.no_grad():
        hpss = extractor.extract(batch_t, return_hpss=True)  # (B, 2, F, T)
        feats = torch.log1p(10.0 * hpss)
        mean = feats.mean(dim=(-2, -1), keepdim=True)
        std = feats.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
        feats = (feats - mean) / std
    return feats.cpu()


def compute_cache_key(
    dataset_version_hash: str,
    mert_model_id: str,
    include_input_layer: bool,
    use_beats: bool,
    beats_checkpoint: Optional[str],
    use_cqt_hpss: bool,
    target_fps: int,
    duration_sec: float,
) -> str:
    payload = {
        "dataset_version_hash": str(dataset_version_hash),
        "mert_model_id": resolve_mert_model_id(mert_model_id),
        "include_input_layer": bool(include_input_layer),
        "use_beats": bool(use_beats),
        "beats_ckpt_hash": _file_sha256_short(beats_checkpoint) if use_beats else "none",
        "use_cqt_hpss": bool(use_cqt_hpss),
        "target_fps": int(target_fps),
        "duration_sec": float(duration_sec),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def benchmark_mps_precision(
    mert_model_id: str = "m-a-p/MERT-v1-95M",
    duration_sec: float = 10.0,
    batch_size: int = 2,
    repeats: int = 5,
    model_fp32: Optional[nn.Module] = None,
    model_fp16: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Explicitly benchmarks MPS FP32 vs FP16 throughput and numerical drift."""
    dev = resolve_device("mps")
    rng = np.random.default_rng(0)
    wavs = [rng.standard_normal(int(24000 * duration_sec)).astype(np.float32) * 0.1 for _ in range(batch_size)]

    ext32 = MERTMultiLayerExtractor(model_id=mert_model_id, device=str(dev), fp16=False, model=model_fp32)
    _ = ext32.extract_batch(wavs)  # warmup
    t0 = time.perf_counter()
    out32 = None
    for _ in range(repeats):
        out32 = ext32.extract_batch(wavs)
    dt32 = (time.perf_counter() - t0) / max(1, repeats)

    report: Dict[str, Any] = {
        "device": str(dev),
        "batch_size": batch_size,
        "duration_sec": duration_sec,
        "fp32_sec_per_batch": round(dt32, 4),
    }

    if dev.type in ("mps", "cuda"):
        ext16 = MERTMultiLayerExtractor(model_id=mert_model_id, device=str(dev), fp16=True, model=model_fp16)
        _ = ext16.extract_batch(wavs)  # warmup
        t1 = time.perf_counter()
        out16 = None
        for _ in range(repeats):
            out16 = ext16.extract_batch(wavs)
        dt16 = (time.perf_counter() - t1) / max(1, repeats)
        max_diff = float((out32 - out16).abs().max().item()) if (out32 is not None and out16 is not None) else 0.0
        report["fp16_sec_per_batch"] = round(dt16, 4)
        report["speedup_x"] = round(dt32 / max(dt16, 1e-6), 3)
        report["max_abs_diff"] = round(max_diff, 6)
    return report


class CachedEmbeddingExtractor:
    """
    Coordinates MERT/CultureMERT, optional BEATs, and optional 2-ch HPSS CQT
    extraction with versioned shard caching to skip repeated forward passes.
    """

    def __init__(
        self,
        mert_extractor: MERTMultiLayerExtractor,
        beats_extractor: Optional[BEATsExtractor] = None,
        use_cqt_hpss: bool = False,
        target_fps: int = 75,
        duration_sec: float = 10.0,
        batch_size: int = 8,
        storage_dtype: str = "float16",
    ):
        self.mert = mert_extractor
        self.beats = beats_extractor
        self.use_cqt_hpss = bool(use_cqt_hpss)
        self.target_fps = int(target_fps)
        self.duration_sec = float(duration_sec)
        self.target_frames = max(1, int(round(self.duration_sec * self.target_fps)))
        self.batch_size = max(1, int(batch_size))
        self.storage_dtype = torch.float16 if storage_dtype == "float16" else torch.float32

    def extract_batch_items(self, waveforms_24k: Sequence[np.ndarray]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            "mert": self.mert.extract_batch(waveforms_24k, target_frames=self.target_frames).to(self.storage_dtype)
        }
        if self.beats is not None:
            out["beats"] = self.beats.extract_batch(waveforms_24k, target_frames=self.target_frames).to(self.storage_dtype)
        if self.use_cqt_hpss:
            out["cqt_hpss"] = extract_cqt_hpss_batch(waveforms_24k).to(self.storage_dtype)
        return out

    def extract_from_mixtures_manifest(
        self,
        mixtures_manifest_path: str,
        output_dir: str = "data/cache/embeddings",
        force: bool = False,
    ) -> Dict[str, Any]:
        with open(mixtures_manifest_path, "r", encoding="utf-8") as f:
            mix_meta = json.load(f)

        cache_key = compute_cache_key(
            dataset_version_hash=mix_meta["dataset_version_hash"],
            mert_model_id=self.mert.model_id,
            include_input_layer=self.mert.include_input_layer,
            use_beats=self.beats is not None,
            beats_checkpoint=self.beats.checkpoint_path if self.beats is not None else None,
            use_cqt_hpss=self.use_cqt_hpss,
            target_fps=self.target_fps,
            duration_sec=self.duration_sec,
        )

        out_root = Path(output_dir) / cache_key
        manifest_out = out_root / "cache_manifest.json"
        if manifest_out.exists() and not force:
            with open(manifest_out, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("cache_key") == cache_key:
                print(f"[cache] Hit for key={cache_key} at {out_root}; skipping extraction.")
                return cached

        out_root.mkdir(parents=True, exist_ok=True)
        shards_out: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
        counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

        for split_name, shard_paths in mix_meta.get("shards", {}).items():
            for shard_idx, sp in enumerate(tqdm(shard_paths, desc=f"Caching {split_name} embeddings")):
                items = torch.load(sp, weights_only=False)
                cached_items: List[Dict[str, Any]] = []

                for i in range(0, len(items), self.batch_size):
                    batch = items[i:i + self.batch_size]
                    wavs = [b["audio_24k"] for b in batch]
                    feats = self.extract_batch_items(wavs)

                    for j, orig in enumerate(batch):
                        entry: Dict[str, Any] = {
                            "clip_id": orig["clip_id"],
                            "split": split_name,
                            "source_dataset": orig.get("source_dataset", "synthetic_mix"),
                            "piece_id": ",".join(orig.get("source_piece_ids", [])),
                            "mert": feats["mert"][j],
                            "clip_labels": torch.tensor(orig["clip_labels"], dtype=torch.float32),
                            "label_mask": torch.tensor(orig["label_mask"], dtype=torch.float32),
                            "frame_labels": torch.tensor(orig["frame_labels"], dtype=torch.float32),
                            "has_strong_labels": bool(orig.get("has_strong_labels", True)),
                            "frame_events": orig.get("frame_events"),
                        }
                        if "beats" in feats:
                            entry["beats"] = feats["beats"][j]
                        if "cqt_hpss" in feats:
                            entry["cqt_hpss"] = feats["cqt_hpss"][j]
                        cached_items.append(entry)
                        counts[split_name] = counts.get(split_name, 0) + 1

                out_shard = out_root / f"{split_name}_emb_shard_{shard_idx:04d}.pt"
                torch.save(cached_items, str(out_shard))
                shards_out[split_name].append(str(out_shard))

        result = {
            "cache_key": cache_key,
            "cache_dir": str(out_root),
            "dataset_version_hash": mix_meta["dataset_version_hash"],
            "mert_model_id": self.mert.model_id,
            "include_input_layer": self.mert.include_input_layer,
            "use_beats": self.beats is not None,
            "use_cqt_hpss": self.use_cqt_hpss,
            "target_fps": self.target_fps,
            "duration_sec": self.duration_sec,
            "target_frames": self.target_frames,
            "classes": mix_meta.get("classes"),
            "counts": counts,
            "shards": shards_out,
        }
        with open(manifest_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[cache] Saved embedding cache (key={cache_key}, counts={counts}) -> {manifest_out}")
        return result

    def extract_from_unified_manifest(
        self,
        manifest_path: str,
        output_dir: str = "data/cache/embeddings",
        shard_size: int = 64,
        force: bool = False,
        source_filter: Optional[Sequence[str]] = None,
        apply_archival_fx: bool = False,
        fx_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Caches clip-level (weak/partial-label) datasets such as OpenMIC-2018 or gold_wuxia_eval."""
        from data.archival_fx import ArchivalFXChain, ArchivalFXConfig

        records = load_manifest(manifest_path)
        if source_filter:
            allowed = set(source_filter)
            records = [r for r in records if r["source_dataset"] in allowed]
        records = [r for r in records if os.path.exists(r["audio_path"])]

        fx_chain = (
            ArchivalFXChain(sr=24000, config=ArchivalFXConfig.from_dict(fx_config))
            if apply_archival_fx
            else None
        )

        h = hashlib.sha256(
            json.dumps({
                "clips": [r["clip_id"] for r in records],
                "archival_fx": bool(apply_archival_fx),
            }, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        cache_key = compute_cache_key(
            dataset_version_hash=h,
            mert_model_id=self.mert.model_id,
            include_input_layer=self.mert.include_input_layer,
            use_beats=self.beats is not None,
            beats_checkpoint=self.beats.checkpoint_path if self.beats is not None else None,
            use_cqt_hpss=self.use_cqt_hpss,
            target_fps=self.target_fps,
            duration_sec=self.duration_sec,
        )

        out_root = Path(output_dir) / cache_key
        manifest_out = out_root / "cache_manifest.json"
        if manifest_out.exists() and not force:
            with open(manifest_out, "r", encoding="utf-8") as f:
                return json.load(f)

        out_root.mkdir(parents=True, exist_ok=True)
        target_samples = int(round(self.duration_sec * 24000))
        by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for r in records:
            by_split.setdefault(r["split"], []).append(r)

        shards_out: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
        counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

        for split_name, split_recs in by_split.items():
            buf: List[Dict[str, Any]] = []
            shard_idx = 0

            def _flush() -> None:
                nonlocal shard_idx
                if not buf:
                    return
                sp = out_root / f"{split_name}_emb_shard_{shard_idx:04d}.pt"
                torch.save(buf, str(sp))
                shards_out[split_name].append(str(sp))
                shard_idx += 1
                buf.clear()

            for i in tqdm(range(0, len(split_recs), self.batch_size), desc=f"Caching manifest {split_name}"):
                batch_recs = split_recs[i:i + self.batch_size]
                wavs: List[np.ndarray] = []
                for r in batch_recs:
                    y, sr = sf.read(r["audio_path"], dtype="float32")
                    if y.ndim > 1:
                        y = np.mean(y, axis=-1)
                    if int(sr) != 24000:
                        y = resample_audio(y, int(sr), 24000)
                    if len(y) > target_samples:
                        y = y[:target_samples]
                    elif len(y) < target_samples:
                        y = np.pad(y, (0, target_samples - len(y)))
                    if fx_chain is not None and split_name == "train":
                        clip_seed = int(hashlib.sha256(r["clip_id"].encode("utf-8")).hexdigest()[:8], 16)
                        y = fx_chain.apply(y, seed=clip_seed)
                    wavs.append(y.astype(np.float32))

                feats = self.extract_batch_items(wavs)
                for j, r in enumerate(batch_recs):
                    entry: Dict[str, Any] = {
                        "clip_id": r["clip_id"],
                        "split": split_name,
                        "source_dataset": r["source_dataset"],
                        "piece_id": r["piece_id"],
                        "mert": feats["mert"][j],
                        "clip_labels": torch.tensor(r["labels"], dtype=torch.float32),
                        "label_mask": torch.tensor(r["label_mask"], dtype=torch.float32),
                        "frame_labels": torch.zeros((self.target_frames, len(r["labels"])), dtype=torch.float32),
                        "has_strong_labels": False,
                        "frame_events": r.get("frame_events"),
                    }
                    if "beats" in feats:
                        entry["beats"] = feats["beats"][j]
                    if "cqt_hpss" in feats:
                        entry["cqt_hpss"] = feats["cqt_hpss"][j]
                    buf.append(entry)
                    counts[split_name] += 1
                    if len(buf) >= shard_size:
                        _flush()
            _flush()

        result = {
            "cache_key": cache_key,
            "cache_dir": str(out_root),
            "dataset_version_hash": h,
            "mert_model_id": self.mert.model_id,
            "include_input_layer": self.mert.include_input_layer,
            "use_beats": self.beats is not None,
            "use_cqt_hpss": self.use_cqt_hpss,
            "target_fps": self.target_fps,
            "duration_sec": self.duration_sec,
            "target_frames": self.target_frames,
            "counts": counts,
            "shards": shards_out,
        }
        with open(manifest_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        return result


def _load_emb_config(config_path: str) -> Dict[str, Any]:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return dict((yaml.safe_load(f) or {}).get("sed", {}))
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache multi-layer MERT/CultureMERT + BEATs embeddings (MPS FP32 default)")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--mixtures-manifest", type=str, default=None, help="Path to data/mixtures/mixtures_manifest.json")
    parser.add_argument("--manifest", type=str, default=None, help="Optional unified manifest (.jsonl/.parquet) for weak datasets")
    parser.add_argument("--source-filter", type=str, nargs="*", default=None, help="Filter manifest records by source_dataset")
    parser.add_argument("--apply-archival-fx", action="store_true", help="Apply deterministic ArchivalFXChain to train split")
    parser.add_argument("--output-dir", type=str, default=None, help="Embedding cache root directory")
    parser.add_argument("--mert-model", type=str, default=None, help="mert | culturemert | HF model ID")
    parser.add_argument("--no-input-layer", action="store_true", help="Exclude CNN input layer (keep only 12 Transformer layers)")
    parser.add_argument("--use-beats", action="store_true", default=None, help="Enable BEATs 16 kHz branch")
    parser.add_argument("--no-beats", action="store_true", help="Disable BEATs branch")
    parser.add_argument("--beats-checkpoint", type=str, default=None, help="Path to BEATs checkpoint (.pt)")
    parser.add_argument("--use-cqt-hpss", action="store_true", help="Also cache 2-ch HPSS CQT tensors")
    parser.add_argument("--device", type=str, default=None, help="mps | cuda | cpu")
    parser.add_argument("--fp16", action="store_true", help="Opt-in FP16 inference (default is FP32)")
    parser.add_argument("--storage-dtype", type=str, default=None, choices=["float16", "float32"], help="On-disk cache dtype")
    parser.add_argument("--batch-size", type=int, default=None, help="Extraction batch size")
    parser.add_argument("--force", action="store_true", help="Recompute even if cache key hits")
    parser.add_argument("--benchmark-precision", action="store_true", help="Run MPS FP32 vs FP16 benchmark")
    args = parser.parse_args()

    sed_cfg = _load_emb_config(args.config)
    emb_cfg = sed_cfg.get("embeddings", {})
    mix_cfg = sed_cfg.get("mixer", {})

    mert_id = args.mert_model or emb_cfg.get("mert_model_id", "m-a-p/MERT-v1-95M")
    if args.benchmark_precision:
        report = benchmark_mps_precision(mert_model_id=resolve_mert_model_id(mert_id))
        print(json.dumps(report, indent=2))
        return

    use_beats = False if args.no_beats else (True if args.use_beats else bool(emb_cfg.get("use_beats", True)))
    beats_ckpt = args.beats_checkpoint or emb_cfg.get("beats_checkpoint")
    if use_beats and (not beats_ckpt or not os.path.exists(str(beats_ckpt))):
        print("[extract_embeddings] Warning: BEATs checkpoint missing; disabling BEATs branch for this run.")
        use_beats = False

    mert_ext = MERTMultiLayerExtractor(
        model_id=mert_id,
        include_input_layer=not args.no_input_layer,
        device=args.device or emb_cfg.get("device", "mps"),
        fp16=bool(args.fp16 or emb_cfg.get("fp16", False)),
        target_fps=int(mix_cfg.get("fps", 75)),
    )
    beats_ext = (
        BEATsExtractor(
            checkpoint_path=beats_ckpt,
            device=args.device or emb_cfg.get("device", "mps"),
            fp16=bool(args.fp16 or emb_cfg.get("fp16", False)),
            target_fps=int(mix_cfg.get("fps", 75)),
        )
        if use_beats
        else None
    )

    cached_ext = CachedEmbeddingExtractor(
        mert_extractor=mert_ext,
        beats_extractor=beats_ext,
        use_cqt_hpss=bool(args.use_cqt_hpss or emb_cfg.get("use_cqt_hpss", False)),
        target_fps=int(mix_cfg.get("fps", 75)),
        duration_sec=float(mix_cfg.get("duration_sec", 10.0)),
        batch_size=int(args.batch_size or emb_cfg.get("batch_size", 8)),
        storage_dtype=args.storage_dtype or emb_cfg.get("storage_dtype", "float16"),
    )

    out_dir = args.output_dir or emb_cfg.get("cache_dir", "data/cache/embeddings")
    mix_manifest = args.mixtures_manifest or os.path.join(mix_cfg.get("output_dir", "data/mixtures"), "mixtures_manifest.json")

    if args.manifest:
        if not os.path.exists(args.manifest):
            print(f"[extract_embeddings] Unified manifest not found at {args.manifest}.")
            return
        cached_ext.extract_from_unified_manifest(
            args.manifest,
            output_dir=out_dir,
            force=args.force,
            source_filter=args.source_filter,
            apply_archival_fx=args.apply_archival_fx,
            fx_config=sed_cfg.get("archival_fx"),
        )
    elif os.path.exists(mix_manifest):
        cached_ext.extract_from_mixtures_manifest(mix_manifest, output_dir=out_dir, force=args.force)
    else:
        print(
            f"[extract_embeddings] Neither mixtures manifest ({mix_manifest}) nor unified manifest found. "
            "Run Phase 1 (build_manifest.py) and Phase 2 (mixer.py) once datasets are downloaded."
        )


if __name__ == "__main__":
    main()

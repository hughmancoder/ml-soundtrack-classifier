"""
Phase 3 (Stage 0): Cinematic Audio Source Separation (CASS) via BandIt (DnR).

Separates monophonic archival film soundtracks into Dialogue (DX), Music (MX),
and Effects (FX) stems before instrument tagging. Supports a configurable
`stem_mix_ratio` (default: 0.85 * MX + 0.15 * original mono) to cushion
against separation dropouts or artifact leakage in complex film mixtures.

Uses chunked overlap-add (30 s chunks, 2 s overlap) in FP32 so full 90-minute
feature films process safely within Apple Silicon M4 16 GB unified memory.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import soundfile as sf
import torch
import yaml

from data.mixer import resample_audio


def blend_music_stem(
    music_stem: np.ndarray,
    original_mono: np.ndarray,
    stem_mix_ratio: float = 0.85,
) -> np.ndarray:
    """
    Blends isolated music stem (MX) with raw mono film audio.

    ratio = 1.0 -> pure separated MX stem
    ratio = 0.85 -> 85% MX + 15% original mono (recommended default heuristic)
    ratio = 0.0 -> pure original mono (bypasses separation)
    """
    ratio = float(stem_mix_ratio)
    if not (0.0 <= ratio <= 1.0):
        raise ValueError(f"stem_mix_ratio must be in [0.0, 1.0], got {ratio}.")

    mx = np.asarray(music_stem, dtype=np.float32)
    orig = np.asarray(original_mono, dtype=np.float32)
    if mx.ndim > 1:
        mx = np.mean(mx, axis=-1)
    if orig.ndim > 1:
        orig = np.mean(orig, axis=-1)

    if ratio == 0.0:
        return np.clip(orig, -1.0, 1.0).astype(np.float32)

    target_len = max(len(mx), len(orig))
    if len(mx) < target_len:
        mx = np.pad(mx, (0, target_len - len(mx)))
    if len(orig) < target_len:
        orig = np.pad(orig, (0, target_len - len(orig)))

    if ratio == 1.0:
        return np.clip(mx[:target_len], -1.0, 1.0).astype(np.float32)

    blended = ratio * mx + (1.0 - ratio) * orig
    return np.clip(blended, -1.0, 1.0).astype(np.float32)


def _overlap_add_separate(
    audio: np.ndarray,
    sr: int,
    separate_chunk_fn: Callable[[np.ndarray], Dict[str, np.ndarray]],
    chunk_sec: float = 30.0,
    overlap_sec: float = 2.0,
) -> Dict[str, np.ndarray]:
    """Runs chunked Hann-windowed overlap-add separation to bound peak RAM/VRAM."""
    total_samples = len(audio)
    chunk_len = max(1, int(round(chunk_sec * sr)))
    overlap_len = min(int(round(overlap_sec * sr)), chunk_len // 4)
    hop_len = max(1, chunk_len - overlap_len)

    if total_samples <= chunk_len:
        out = separate_chunk_fn(audio)
        return {k: np.asarray(v, dtype=np.float32)[:total_samples] for k, v in out.items()}

    window = np.hanning(chunk_len).astype(np.float32)
    window = np.maximum(window, 1e-4)

    accum: Dict[str, np.ndarray] = {}
    weight_sum = np.zeros(total_samples, dtype=np.float32)

    pos = 0
    while pos < total_samples:
        end = min(total_samples, pos + chunk_len)
        seg = audio[pos:end]
        valid_len = len(seg)
        if valid_len < chunk_len:
            seg = np.pad(seg, (0, chunk_len - valid_len))

        stems = separate_chunk_fn(seg)
        w = window[:valid_len]
        weight_sum[pos:end] += w

        for name, stem_arr in stems.items():
            s_1d = np.asarray(stem_arr, dtype=np.float32)
            if s_1d.ndim > 1:
                s_1d = np.mean(s_1d, axis=-1)
            if name not in accum:
                accum[name] = np.zeros(total_samples, dtype=np.float32)
            accum[name][pos:end] += s_1d[:valid_len] * w

        if end >= total_samples:
            break
        pos += hop_len

    safe_w = np.maximum(weight_sum, 1e-6)
    return {name: (arr / safe_w).astype(np.float32) for name, arr in accum.items()}


class BandItFilmSeparator:
    """
    Stage 0 Cinematic Audio Source Separator (CASS).

    Defaults to BandIt (common-encoder, multi-decoder DnR model) outputting
    dialogue (DX), music (MX), and effects (FX) stems. Optionally falls back to
    HTDemucs when `allow_fallback=True` or `backend="htdemucs"`.
    """

    def __init__(
        self,
        backend: str = "bandit",
        checkpoint_path: Optional[str] = None,
        output_dir: str = "data/stems/bandit",
        target_sr: int = 44100,
        chunk_sec: float = 30.0,
        overlap_sec: float = 2.0,
        device: Optional[str] = None,
        allow_fallback: bool = False,
        separator_fn: Optional[Callable[[np.ndarray, int], Dict[str, np.ndarray]]] = None,
    ):
        self.backend = str(backend).lower()
        self.checkpoint_path = checkpoint_path
        self.output_dir = output_dir
        self.target_sr = int(target_sr)
        self.chunk_sec = float(chunk_sec)
        self.overlap_sec = float(overlap_sec)
        self.allow_fallback = bool(allow_fallback)
        self._separator_fn = separator_fn

        if device is None:
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = str(device)

        self._bandit_model: Any = None

    def _load_bandit_model(self) -> Any:
        if self._bandit_model is not None:
            return self._bandit_model

        # Try official BandIt package / checkpoint if available
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            try:
                loaded = torch.jit.load(self.checkpoint_path, map_location=self.device)
                loaded.eval()
                self._bandit_model = loaded
                return self._bandit_model
            except Exception:
                pass
            try:
                ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
                if isinstance(ckpt, torch.nn.Module):
                    ckpt.eval()
                    self._bandit_model = ckpt
                    return self._bandit_model
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load BandIt checkpoint at '{self.checkpoint_path}': {exc}"
                ) from exc

        try:
            import bandit  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "BandIt (DnR checkpoint) is not installed in this environment. "
                "Install the BandIt model (https://github.com/kwatcharasupat/bandit) and pass "
                "`--checkpoint path/to/bandit_dnr.ckpt`, or pass `--backend htdemucs` / "
                "`--allow-fallback` to use the installed Demucs separator."
            ) from exc

        raise RuntimeError(
            "BandIt package is available, please provide `--checkpoint path/to/bandit_dnr.pt` "
            "or a custom TorchScript/nn.Module DnR model."
        )

    def _run_bandit_chunk(self, chunk: np.ndarray) -> Dict[str, np.ndarray]:
        model = self._load_bandit_model()
        # FP32 default on MPS (never bfloat16)
        wav = torch.tensor(chunk, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            out = model(wav)

        stems: Dict[str, np.ndarray] = {}
        if isinstance(out, dict):
            for k, v in out.items():
                key = str(k).lower()
                if "speech" in key or "dialogue" in key or key == "dx":
                    norm_k = "dialogue"
                elif "music" in key or key == "mx":
                    norm_k = "music"
                elif "effect" in key or "sfx" in key or key == "fx":
                    norm_k = "effects"
                else:
                    norm_k = key
                arr = v.detach().cpu().numpy().squeeze()
                stems[norm_k] = arr.mean(axis=0) if arr.ndim > 1 else arr
        elif isinstance(out, torch.Tensor):
            # Standard DnR ordering: [speech/dialogue, music, effects]
            arr = out.detach().cpu().numpy().squeeze(0)
            names = ("dialogue", "music", "effects")
            for i, name in enumerate(names[: arr.shape[0]]):
                s = arr[i]
                stems[name] = s.mean(axis=0) if s.ndim > 1 else s
        else:
            raise RuntimeError(f"Unsupported BandIt model output type: {type(out)}")

        if "music" not in stems:
            raise RuntimeError(f"BandIt output missing 'music' stem; found keys: {list(stems.keys())}")
        return stems

    def _run_htdemucs(self, audio_path: str, track_out_dir: Path) -> Dict[str, str]:
        demucs_out = track_out_dir / "_htdemucs_raw"
        demucs_out.mkdir(parents=True, exist_ok=True)
        cmd = ["demucs", "-n", "htdemucs", "-o", str(demucs_out), str(audio_path)]
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            subprocess.run(
                ["python3", "-m", "demucs", "-n", "htdemucs", "-o", str(demucs_out), str(audio_path)],
                check=True,
            )

        stem_dir = demucs_out / "htdemucs" / Path(audio_path).stem
        other_wav = stem_dir / "other.wav"
        vocals_wav = stem_dir / "vocals.wav"
        drums_wav = stem_dir / "drums.wav"
        bass_wav = stem_dir / "bass.wav"
        if not other_wav.exists():
            raise FileNotFoundError(f"Expected HTDemucs music stem not found at {other_wav}")

        # Combine harmonic accompaniment (other + bass + drums) as MX proxy
        mx, sr = sf.read(str(other_wav), dtype="float32")
        if mx.ndim > 1:
            mx = np.mean(mx, axis=-1)
        for extra in (bass_wav, drums_wav):
            if extra.exists():
                y, _ = sf.read(str(extra), dtype="float32")
                if y.ndim > 1:
                    y = np.mean(y, axis=-1)
                n = min(len(mx), len(y))
                mx[:n] += y[:n]
        mx = np.clip(mx, -1.0, 1.0).astype(np.float32)

        music_path = track_out_dir / "music_stem.wav"
        sf.write(str(music_path), mx, sr, subtype="FLOAT")

        result = {"music_stem": str(music_path)}
        if vocals_wav.exists():
            dx, _ = sf.read(str(vocals_wav), dtype="float32")
            if dx.ndim > 1:
                dx = np.mean(dx, axis=-1)
            dx_path = track_out_dir / "dialogue_stem.wav"
            sf.write(str(dx_path), dx, sr, subtype="FLOAT")
            result["dialogue_stem"] = str(dx_path)
        return result

    def separate(
        self,
        audio_path: str,
        output_dir: Optional[str] = None,
        stem_mix_ratio: float = 0.85,
        force_recompute: bool = False,
    ) -> Dict[str, Any]:
        """
        Separates film audio into music_stem.wav and blended music_stem_blend.wav.

        Returns a dict containing:
            music_stem, music_stem_blend, dialogue_stem (opt), effects_stem (opt),
            selected_audio (path to use downstream), actual_backend, stem_mix_ratio, sr.
        """
        audio_file = Path(audio_path)
        if not audio_file.exists():
            raise FileNotFoundError(f"Film audio file not found: {audio_path}")

        ratio = float(stem_mix_ratio)
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"stem_mix_ratio must be in [0.0, 1.0], got {ratio}.")

        out_root = Path(output_dir or self.output_dir)
        track_out_dir = out_root / audio_file.stem
        track_out_dir.mkdir(parents=True, exist_ok=True)

        music_path = track_out_dir / "music_stem.wav"
        blend_path = track_out_dir / "music_stem_blend.wav"
        meta_path = track_out_dir / "separation_meta.json"

        orig_audio, orig_sr = sf.read(str(audio_file), dtype="float32")
        if orig_audio.ndim > 1:
            orig_audio = np.mean(orig_audio, axis=-1)

        if ratio == 0.0:
            return {
                "music_stem": str(audio_file),
                "music_stem_blend": str(audio_file),
                "selected_audio": str(audio_file),
                "actual_backend": "bypass",
                "stem_mix_ratio": 0.0,
                "sr": int(orig_sr),
            }

        actual_backend = self.backend
        stem_paths: Dict[str, str] = {}

        if music_path.exists() and not force_recompute:
            mx_audio, mx_sr = sf.read(str(music_path), dtype="float32")
            if mx_audio.ndim > 1:
                mx_audio = np.mean(mx_audio, axis=-1)
            stem_paths["music_stem"] = str(music_path)
            for name in ("dialogue", "effects"):
                cached_stem = track_out_dir / f"{name}_stem.wav"
                if cached_stem.exists():
                    stem_paths[f"{name}_stem"] = str(cached_stem)
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    actual_backend = str(json.load(f).get("actual_backend", self.backend))
        elif self._separator_fn is not None:
            proc_audio = resample_audio(orig_audio, int(orig_sr), self.target_sr)
            stems = _overlap_add_separate(
                proc_audio,
                self.target_sr,
                lambda c: self._separator_fn(c, self.target_sr),  # type: ignore[misc]
                chunk_sec=self.chunk_sec,
                overlap_sec=self.overlap_sec,
            )
            mx_audio = stems["music"]
            mx_sr = self.target_sr
            sf.write(str(music_path), mx_audio, mx_sr, subtype="FLOAT")
            stem_paths["music_stem"] = str(music_path)
            for name in ("dialogue", "effects"):
                if name in stems:
                    p = track_out_dir / f"{name}_stem.wav"
                    sf.write(str(p), stems[name], mx_sr, subtype="FLOAT")
                    stem_paths[f"{name}_stem"] = str(p)
            actual_backend = "custom"
        elif self.backend == "bandit":
            try:
                proc_audio = resample_audio(orig_audio, int(orig_sr), self.target_sr)
                stems = _overlap_add_separate(
                    proc_audio,
                    self.target_sr,
                    self._run_bandit_chunk,
                    chunk_sec=self.chunk_sec,
                    overlap_sec=self.overlap_sec,
                )
                mx_audio = stems["music"]
                mx_sr = self.target_sr
                sf.write(str(music_path), mx_audio, mx_sr, subtype="FLOAT")
                stem_paths["music_stem"] = str(music_path)
                for name in ("dialogue", "effects"):
                    if name in stems:
                        p = track_out_dir / f"{name}_stem.wav"
                        sf.write(str(p), stems[name], mx_sr, subtype="FLOAT")
                        stem_paths[f"{name}_stem"] = str(p)
                actual_backend = "bandit"
            except RuntimeError:
                if not self.allow_fallback:
                    raise
                print("[separate_cass] BandIt unavailable; falling back to HTDemucs.")
                stem_paths.update(self._run_htdemucs(str(audio_file), track_out_dir))
                mx_audio, mx_sr = sf.read(stem_paths["music_stem"], dtype="float32")
                if mx_audio.ndim > 1:
                    mx_audio = np.mean(mx_audio, axis=-1)
                actual_backend = "htdemucs"
        elif self.backend == "htdemucs":
            stem_paths.update(self._run_htdemucs(str(audio_file), track_out_dir))
            mx_audio, mx_sr = sf.read(stem_paths["music_stem"], dtype="float32")
            if mx_audio.ndim > 1:
                mx_audio = np.mean(mx_audio, axis=-1)
            actual_backend = "htdemucs"
        else:
            raise ValueError(f"Unsupported separation backend '{self.backend}'. Expected 'bandit' or 'htdemucs'.")

        # Compute blended MX + original mono stem
        orig_for_blend = resample_audio(orig_audio, int(orig_sr), int(mx_sr))
        blended = blend_music_stem(mx_audio, orig_for_blend, stem_mix_ratio=ratio)
        sf.write(str(blend_path), blended, int(mx_sr), subtype="FLOAT")
        selected = str(music_path) if ratio == 1.0 else str(blend_path)

        meta = {
            "input_audio": str(audio_file),
            "requested_backend": self.backend,
            "actual_backend": actual_backend,
            "stem_mix_ratio": ratio,
            "sr": int(mx_sr),
            "music_stem": str(music_path),
            "music_stem_blend": str(blend_path),
            "selected_audio": selected,
            **{k: v for k, v in stem_paths.items() if k not in ("music_stem",)},
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return meta


def _load_sep_config(config_path: str) -> Dict[str, Any]:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return dict((yaml.safe_load(f) or {}).get("sed", {}).get("separation", {}))
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 CASS separation (BandIt DnR) with stem blending")
    parser.add_argument("--input", type=str, required=True, help="Path to full-length mono film audio (.wav)")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for separated stems")
    parser.add_argument("--backend", type=str, default=None, choices=["bandit", "htdemucs"], help="Separation backend")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to BandIt DnR checkpoint")
    parser.add_argument("--stem-mix-ratio", type=float, default=None, help="MX blend ratio in [0, 1] (default 0.85)")
    parser.add_argument("--device", type=str, default=None, help="Device: mps | cuda | cpu")
    parser.add_argument("--allow-fallback", action="store_true", help="Fallback to HTDemucs if BandIt unavailable")
    parser.add_argument("--force", action="store_true", help="Recompute stems even if cached")
    args = parser.parse_args()

    cfg = _load_sep_config(args.config)
    sep = BandItFilmSeparator(
        backend=args.backend or cfg.get("backend", "bandit"),
        checkpoint_path=args.checkpoint or cfg.get("checkpoint"),
        output_dir=args.output_dir or cfg.get("output_dir", "data/stems/bandit"),
        chunk_sec=float(cfg.get("chunk_sec", 30.0)),
        overlap_sec=float(cfg.get("overlap_sec", 2.0)),
        device=args.device,
        allow_fallback=args.allow_fallback,
    )
    ratio = float(args.stem_mix_ratio if args.stem_mix_ratio is not None else cfg.get("stem_mix_ratio", 0.85))
    result = sep.separate(args.input, stem_mix_ratio=ratio, force_recompute=args.force)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

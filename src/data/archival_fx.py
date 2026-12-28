"""
Phase 2: Stochastic Archival Optical Film Degradation & Augmentation Chain.

Provides physically grounded, reproducible DSP primitives modeling 1960s
optical mono soundtracks (e.g., Shaw Brothers / King Hu films) while keeping
models robust to cleaner remastered editions and preventing filter overfitting:

- Randomized Academy Curve EQ (40-100 Hz HPF, 1.6-4.0 kHz HF roll-off hitting
  -10 to -28 dB at 8 kHz, applied with p=0.7)
- Soft clipping / tanh saturation (variable-density optical print compression)
- Mild pitch wow & flutter (dual LFO fractional-sample delay modulation)
- Pink optical hiss floor, sparse dust crackle impulses, and 50 Hz mains hum
- FilterAugment (waveform FFT & spectrogram random multi-band gain weighting)
- Partial-label-aware in-batch Mixup for PyTorch training
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import scipy.signal as signal

try:
    import torch
except ImportError:
    torch = None  # type: ignore


@dataclass
class ArchivalFXConfig:
    """Configuration for stochastic archival film degradation."""

    academy_curve_prob: float = 0.7
    hp_range_hz: Tuple[float, float] = (40.0, 100.0)
    hf_rolloff_range_hz: Tuple[float, float] = (1600.0, 4000.0)
    hf_atten_8k_db_range: Tuple[float, float] = (-28.0, -10.0)

    saturation_prob: float = 0.6
    saturation_drive_range: Tuple[float, float] = (1.1, 2.8)
    saturation_asymmetry: float = 0.05

    wow_flutter_prob: float = 0.5
    wow_freq_range_hz: Tuple[float, float] = (0.3, 1.5)
    wow_depth_ms_range: Tuple[float, float] = (0.2, 1.2)
    flutter_freq_range_hz: Tuple[float, float] = (4.0, 12.0)
    flutter_depth_ms_range: Tuple[float, float] = (0.03, 0.20)

    hiss_prob: float = 0.7
    hiss_snr_db_range: Tuple[float, float] = (24.0, 46.0)

    crackle_prob: float = 0.4
    crackle_rate_per_sec: Tuple[float, float] = (0.5, 4.0)
    crackle_amp_range: Tuple[float, float] = (0.02, 0.14)

    hum_prob: float = 0.4
    hum_freq_hz: float = 50.0
    hum_level_db_range: Tuple[float, float] = (-48.0, -32.0)

    filter_augment_prob: float = 0.6
    filter_augment_db_range: Tuple[float, float] = (-6.0, 6.0)
    filter_augment_bands: Tuple[int, int] = (3, 6)
    filter_augment_mode: str = "linear"

    mixup_prob: float = 0.5

    @classmethod
    def from_dict(cls, cfg: Optional[Dict[str, Any]]) -> "ArchivalFXConfig":
        if not cfg:
            return cls()
        kwargs: Dict[str, Any] = {}
        for field_name in cls.__dataclass_fields__:
            if field_name in cfg and cfg[field_name] is not None:
                val = cfg[field_name]
                if isinstance(getattr(cls, field_name), tuple) and isinstance(val, list):
                    kwargs[field_name] = tuple(val)
                else:
                    kwargs[field_name] = val
        return cls(**kwargs)


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1)
    return arr.copy()


def _rbj_high_shelf_sos(sr: int, cutoff_hz: float, gain_db: float, slope: float = 0.8) -> np.ndarray:
    """Computes a stable RBJ audio-EQ biquad high-shelf filter in SOS format."""
    nyq = 0.5 * sr
    fc = float(np.clip(cutoff_hz, 20.0, nyq * 0.95))
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * fc / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    slope = max(0.1, float(slope))
    alpha = sin_w0 / 2.0 * np.sqrt(max(1e-6, (A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0))
    sqrt_A = np.sqrt(A)

    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + 2.0 * sqrt_A * alpha)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - 2.0 * sqrt_A * alpha)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + 2.0 * sqrt_A * alpha
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - 2.0 * sqrt_A * alpha

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def design_academy_curve_sos(
    sr: int,
    hp_hz: float,
    hf_rolloff_hz: float,
    target_8k_atten_db: float,
) -> np.ndarray:
    """
    Designs a cascaded SOS filter modeling a vintage optical Academy Curve:
    - 2nd-order Butterworth high-pass at hp_hz (40-100 Hz)
    - Calibrated high-shelf rolling off from hf_rolloff_hz (1.6-4.0 kHz) to
      achieve exact target_8k_atten_db (-28 to -10 dB) at 8 kHz.
    """
    nyq = 0.5 * sr
    safe_hp = float(np.clip(hp_hz, 20.0, nyq * 0.25))
    sos_hp = signal.butter(N=2, Wn=safe_hp, btype="high", fs=sr, output="sos")

    ref_hz = min(8000.0, nyq * 0.92)
    safe_fc = float(np.clip(hf_rolloff_hz, 500.0, ref_hz * 0.75))
    target_db = float(target_8k_atten_db)

    # Calibrate shelf gain via bisection so magnitude at 8 kHz hits target_8k_atten_db exactly
    lo_db, hi_db = -60.0, 0.0
    best_sos_hs = _rbj_high_shelf_sos(sr, safe_fc, target_db, slope=0.75)
    for _ in range(18):
        mid_db = 0.5 * (lo_db + hi_db)
        sos_hs = _rbj_high_shelf_sos(sr, safe_fc, mid_db, slope=0.75)
        sos_test = np.vstack([sos_hp, sos_hs])
        _, h = signal.sosfreqz(sos_test, worN=[ref_hz], fs=sr)
        mag_db = 20.0 * np.log10(max(float(np.abs(h[0])), 1e-12))
        best_sos_hs = sos_hs
        if mag_db > target_db:
            hi_db = mid_db
        else:
            lo_db = mid_db

    return np.vstack([sos_hp, best_sos_hs])


def apply_academy_curve(
    audio: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    hp_range_hz: Tuple[float, float] = (40.0, 100.0),
    hf_rolloff_range_hz: Tuple[float, float] = (1600.0, 4000.0),
    hf_atten_8k_db_range: Tuple[float, float] = (-28.0, -10.0),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Applies a randomized Academy Curve optical filter."""
    y = _to_mono_float32(audio)
    hp_hz = float(rng.uniform(*hp_range_hz))
    hf_hz = float(rng.uniform(*hf_rolloff_range_hz))
    atten_db = float(rng.uniform(*hf_atten_8k_db_range))

    sos = design_academy_curve_sos(sr=sr, hp_hz=hp_hz, hf_rolloff_hz=hf_hz, target_8k_atten_db=atten_db)
    if len(y) > 12:
        y = signal.sosfilt(sos, y).astype(np.float32)

    return y, {
        "hp_hz": round(hp_hz, 2),
        "hf_rolloff_hz": round(hf_hz, 2),
        "hf_atten_8k_db": round(atten_db, 2),
    }


def apply_optical_saturation(
    audio: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    drive_range: Tuple[float, float] = (1.1, 2.8),
    drive: Optional[float] = None,
    asymmetry: float = 0.05,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Applies smooth variable-density optical print soft clipping via tanh saturation.
    Preserves small-signal gain while gently compressing dynamic peaks.
    """
    y = _to_mono_float32(audio)
    if drive is None:
        eff_drive = float(rng.uniform(*drive_range)) if rng is not None else float(drive_range[0])
    else:
        eff_drive = float(drive)

    if eff_drive <= 1.0:
        return y, {"drive": eff_drive}

    bias = float(asymmetry) * (float(rng.uniform(-1.0, 1.0)) if rng is not None else 0.0)
    sat = (np.tanh(eff_drive * (y + bias)) - np.tanh(eff_drive * bias)) / eff_drive
    return sat.astype(np.float32), {"drive": round(eff_drive, 3), "bias": round(bias, 4)}


def apply_wow_flutter(
    audio: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    wow_freq_range_hz: Tuple[float, float] = (0.3, 1.5),
    wow_depth_ms_range: Tuple[float, float] = (0.2, 1.2),
    flutter_freq_range_hz: Tuple[float, float] = (4.0, 12.0),
    flutter_depth_ms_range: Tuple[float, float] = (0.03, 0.20),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Applies subtle projector-transport pitch wow & flutter via vectorized
    fractional-sample LFO delay interpolation. Preserves exact signal length.
    """
    y = _to_mono_float32(audio)
    n = len(y)
    if n < 16:
        return y, {}

    t = np.arange(n, dtype=np.float64) / float(sr)
    wow_f = float(rng.uniform(*wow_freq_range_hz))
    wow_ms = float(rng.uniform(*wow_depth_ms_range))
    wow_phi = float(rng.uniform(0.0, 2.0 * np.pi))

    flut_f = float(rng.uniform(*flutter_freq_range_hz))
    flut_ms = float(rng.uniform(*flutter_depth_ms_range))
    flut_phi = float(rng.uniform(0.0, 2.0 * np.pi))

    delay_samples = (
        wow_ms * 0.001 * sr * np.sin(2.0 * np.pi * wow_f * t + wow_phi)
        + flut_ms * 0.001 * sr * np.sin(2.0 * np.pi * flut_f * t + flut_phi)
    )
    sample_idx = np.arange(n, dtype=np.float64)
    warped_idx = np.clip(sample_idx - delay_samples, 0.0, n - 1.0)
    out = np.interp(warped_idx, sample_idx, y).astype(np.float32)

    return out, {
        "wow_freq_hz": round(wow_f, 3),
        "wow_depth_ms": round(wow_ms, 3),
        "flutter_freq_hz": round(flut_f, 3),
        "flutter_depth_ms": round(flut_ms, 3),
    }


def generate_pink_noise(num_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Generates unit-variance pink-shaped optical film grain hiss."""
    white = rng.standard_normal(num_samples).astype(np.float32)
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float64)
    a = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float64)
    try:
        pink = signal.lfilter(b, a, white).astype(np.float32)
    except Exception:
        pink = white
    std = float(np.std(pink))
    if std > 1e-6:
        pink = pink / std
    return pink


def mix_noise_at_snr(audio: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mixes noise into audio at target SNR (dB), guarding near-silent clips."""
    sig_power = float(np.mean(audio ** 2))
    noise_power = float(np.mean(noise ** 2))
    if noise_power < 1e-9:
        return audio.astype(np.float32)
    if sig_power < 1e-7:
        faint_target = 10.0 ** (-(snr_db + 15.0) / 10.0)
        scale = np.sqrt(faint_target / (noise_power + 1e-9))
        return (audio + noise * scale).astype(np.float32)
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / (noise_power + 1e-9))
    return (audio + noise * scale).astype(np.float32)


def apply_optical_hiss(
    audio: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    snr_db_range: Tuple[float, float] = (24.0, 46.0),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Adds continuous pink optical film grain noise at randomized SNR."""
    y = _to_mono_float32(audio)
    snr_db = float(rng.uniform(*snr_db_range))
    hiss = generate_pink_noise(len(y), rng)
    out = mix_noise_at_snr(y, hiss, snr_db)
    return out, {"hiss_snr_db": round(snr_db, 2)}


def apply_sparse_crackle(
    audio: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    rate_per_sec: Tuple[float, float] = (0.5, 4.0),
    amp_range: Tuple[float, float] = (0.02, 0.14),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Injects sparse exponential-decay optical dust crackle impulses."""
    y = _to_mono_float32(audio)
    n = len(y)
    duration = n / float(max(sr, 1))
    rate = float(rng.uniform(*rate_per_sec))
    num_impulses = int(rng.poisson(rate * duration))
    if num_impulses <= 0 or n < 8:
        return y, {"num_impulses": 0}

    crackle = np.zeros(n, dtype=np.float32)
    decay_len = max(4, min(int(0.0025 * sr), n))
    decay_env = np.exp(-np.linspace(0.0, 5.0, decay_len, dtype=np.float32))
    positions = rng.integers(0, n, size=num_impulses)
    amps = rng.uniform(*amp_range, size=num_impulses) * rng.choice([-1.0, 1.0], size=num_impulses)

    for pos, amp in zip(positions, amps):
        end = min(n, int(pos) + decay_len)
        seg_len = end - int(pos)
        crackle[int(pos):end] += float(amp) * decay_env[:seg_len]

    return (y + crackle).astype(np.float32), {"num_impulses": int(num_impulses)}


def apply_mains_hum(
    audio: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    freq_hz: float = 50.0,
    level_db_range: Tuple[float, float] = (-48.0, -32.0),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Injects subtle projector AC mains hum (fundamental + 2nd/3rd harmonics)."""
    y = _to_mono_float32(audio)
    level_db = float(rng.uniform(*level_db_range))
    amp = 10.0 ** (level_db / 20.0)
    t = np.arange(len(y), dtype=np.float64) / float(sr)
    phi = float(rng.uniform(0.0, 2.0 * np.pi))

    hum = (
        0.70 * np.sin(2.0 * np.pi * freq_hz * t + phi)
        + 0.22 * np.sin(2.0 * np.pi * (2.0 * freq_hz) * t + 2.0 * phi)
        + 0.08 * np.sin(2.0 * np.pi * (3.0 * freq_hz) * t + 3.0 * phi)
    ).astype(np.float32)
    hum_std = float(np.std(hum))
    if hum_std > 1e-6:
        hum = hum / hum_std
    return (y + amp * hum).astype(np.float32), {"hum_freq_hz": float(freq_hz), "hum_level_db": round(level_db, 2)}


def apply_filter_augment(
    audio: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    num_bands_range: Tuple[int, int] = (3, 6),
    db_range: Tuple[float, float] = (-6.0, 6.0),
    mode: str = "linear",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Applies FilterAugment in the waveform domain via FFT multi-band random gain weighting.
    Prevents classifiers from latching onto brittle static EQ or filter signatures.
    """
    y = _to_mono_float32(audio)
    n = len(y)
    if n < 32:
        return y, {}

    num_bands = int(rng.integers(num_bands_range[0], num_bands_range[1] + 1))
    nyq = 0.5 * sr
    # Log-spaced band boundaries from 60 Hz to Nyquist
    f_min = min(60.0, nyq * 0.1)
    edges = np.geomspace(max(1.0, f_min), max(f_min + 1.0, nyq), num_bands + 1)
    gains_db = rng.uniform(db_range[0], db_range[1], size=num_bands)

    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    if mode == "step":
        curve_db = np.zeros_like(freqs, dtype=np.float64)
        for i in range(num_bands):
            lo, hi = edges[i], edges[i + 1]
            mask = (freqs >= lo) & (freqs < hi if i < num_bands - 1 else freqs <= hi)
            curve_db[mask] = gains_db[i]
        curve_db[freqs < edges[0]] = gains_db[0]
    else:
        centers = np.sqrt(edges[:-1] * edges[1:])
        log_f = np.log10(np.maximum(freqs, 1.0))
        log_c = np.log10(np.maximum(centers, 1.0))
        curve_db = np.interp(log_f, log_c, gains_db)

    gain_lin = 10.0 ** (curve_db / 20.0)
    spec = np.fft.rfft(y)
    out = np.fft.irfft(spec * gain_lin, n=n).astype(np.float32)

    return out, {
        "num_bands": num_bands,
        "mode": mode,
        "gains_db": [round(float(g), 2) for g in gains_db],
    }


def apply_spec_filter_augment(
    spec: Any,
    rng: Optional[np.random.Generator] = None,
    num_bands_range: Tuple[int, int] = (3, 6),
    db_range: Tuple[float, float] = (-6.0, 6.0),
    linear: bool = True,
) -> Any:
    """
    Applies FilterAugment directly to a 2D/3D/4D spectrogram tensor or ndarray
    with shape (..., F, T).
    """
    gen = rng if rng is not None else np.random.default_rng()
    num_bands = int(gen.integers(num_bands_range[0], num_bands_range[1] + 1))
    n_freq = int(spec.shape[-2])
    edges = np.linspace(0, n_freq, num_bands + 1)
    gains_db = gen.uniform(db_range[0], db_range[1], size=num_bands)

    freq_idx = np.arange(n_freq, dtype=np.float64)
    if linear:
        centers = 0.5 * (edges[:-1] + edges[1:])
        curve_db = np.interp(freq_idx, centers, gains_db)
    else:
        curve_db = np.zeros(n_freq, dtype=np.float64)
        for i in range(num_bands):
            mask = (freq_idx >= edges[i]) & (freq_idx < edges[i + 1] if i < num_bands - 1 else freq_idx <= edges[i + 1])
            curve_db[mask] = gains_db[i]

    gain_lin = (10.0 ** (curve_db / 20.0)).astype(np.float32)
    shape = [1] * (spec.ndim - 2) + [n_freq, 1]

    if torch is not None and isinstance(spec, torch.Tensor):
        w = torch.tensor(gain_lin, dtype=spec.dtype, device=spec.device).view(*shape)
        return spec * w
    return spec * gain_lin.reshape(shape)


def apply_batch_mixup(
    x: Any,
    y: Any,
    y_mask: Optional[Any] = None,
    frame_y: Optional[Any] = None,
    has_strong: Optional[Any] = None,
    prob: float = 0.5,
    alpha: float = 0.4,
    generator: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Partial-label-aware in-batch PyTorch Mixup.

    For clip-level multi-label targets:
        y_mix    = lam * y_a + (1 - lam) * y_b
        mask_mix = mask_a * mask_b   (prevents unobserved classes from polluting labels)
    For strong frame-level targets:
        frame_y_mix    = lam * frame_y_a + (1 - lam) * frame_y_b
        has_strong_mix = has_strong_a & has_strong_b
    """
    if torch is None:
        raise ImportError("PyTorch is required for apply_batch_mixup.")

    batch_size = int(x.shape[0])
    out: Dict[str, Any] = {
        "x": x,
        "y": y,
        "y_mask": y_mask,
        "frame_y": frame_y,
        "has_strong": has_strong,
        "applied": False,
        "lam": 1.0,
    }
    if batch_size < 2 or prob <= 0.0:
        return out

    rand_val = float(torch.rand(1, generator=generator).item())
    if rand_val > prob:
        return out

    if alpha > 0.0:
        beta = torch.distributions.Beta(alpha, alpha)
        lam = float(beta.sample().item())
        lam = max(lam, 1.0 - lam)
    else:
        lam = 0.5

    perm = torch.randperm(batch_size, device=x.device, generator=generator)

    out["x"] = lam * x + (1.0 - lam) * x[perm]
    out["y"] = lam * y + (1.0 - lam) * y[perm]
    if y_mask is not None:
        out["y_mask"] = y_mask * y_mask[perm]
    if frame_y is not None:
        out["frame_y"] = lam * frame_y + (1.0 - lam) * frame_y[perm]
    if has_strong is not None:
        out["has_strong"] = has_strong.bool() & has_strong[perm].bool()
    out["applied"] = True
    out["lam"] = lam
    return out


class ArchivalFXChain:
    """
    Seedable stochastic 1960s optical mono soundtrack degradation pipeline.

    Default probabilities match the SED specification:
    - Academy Curve EQ: p=0.7 (40-100 Hz HPF, 1.6-4.0 kHz roll-off to -10..-28 dB @ 8 kHz)
    - Optical saturation: p=0.6
    - Wow & flutter: p=0.5
    - Optical hiss: p=0.7
    - Sparse crackle: p=0.4
    - 50 Hz mains hum: p=0.4
    - FilterAugment: p=0.6
    """

    def __init__(self, sr: int = 24000, config: Optional[Union[ArchivalFXConfig, Dict[str, Any]]] = None):
        self.sr = int(sr)
        if isinstance(config, ArchivalFXConfig):
            self.cfg = config
        else:
            self.cfg = ArchivalFXConfig.from_dict(config)

    def apply_with_metadata(
        self,
        audio: np.ndarray,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        rng = np.random.default_rng(seed)
        raw = _to_mono_float32(audio)
        in_rms = float(np.sqrt(np.mean(raw ** 2)))
        y = raw.copy()
        meta: Dict[str, Any] = {"sr": self.sr, "seed": seed, "applied": []}

        # 1. Pitch wow & flutter (transport speed variation)
        if rng.random() < self.cfg.wow_flutter_prob:
            y, wf_meta = apply_wow_flutter(
                y,
                self.sr,
                rng,
                wow_freq_range_hz=self.cfg.wow_freq_range_hz,
                wow_depth_ms_range=self.cfg.wow_depth_ms_range,
                flutter_freq_range_hz=self.cfg.flutter_freq_range_hz,
                flutter_depth_ms_range=self.cfg.flutter_depth_ms_range,
            )
            meta["applied"].append("wow_flutter")
            meta["wow_flutter"] = wf_meta

        # 2. Optical saturation (variable-density emulsion soft clipping)
        if rng.random() < self.cfg.saturation_prob:
            y, sat_meta = apply_optical_saturation(
                y,
                rng=rng,
                drive_range=self.cfg.saturation_drive_range,
                asymmetry=self.cfg.saturation_asymmetry,
            )
            meta["applied"].append("saturation")
            meta["saturation"] = sat_meta

        # 3. Additive optical artifacts (hiss, crackle, 50 Hz hum)
        if rng.random() < self.cfg.hiss_prob:
            y, hiss_meta = apply_optical_hiss(y, self.sr, rng, snr_db_range=self.cfg.hiss_snr_db_range)
            meta["applied"].append("hiss")
            meta["hiss"] = hiss_meta

        if rng.random() < self.cfg.crackle_prob:
            y, cr_meta = apply_sparse_crackle(
                y,
                self.sr,
                rng,
                rate_per_sec=self.cfg.crackle_rate_per_sec,
                amp_range=self.cfg.crackle_amp_range,
            )
            if cr_meta.get("num_impulses", 0) > 0:
                meta["applied"].append("crackle")
            meta["crackle"] = cr_meta

        if rng.random() < self.cfg.hum_prob:
            y, hum_meta = apply_mains_hum(
                y,
                self.sr,
                rng,
                freq_hz=self.cfg.hum_freq_hz,
                level_db_range=self.cfg.hum_level_db_range,
            )
            meta["applied"].append("hum")
            meta["hum"] = hum_meta

        # 4. Randomized Academy Curve EQ (applied to signal + noise together)
        if rng.random() < self.cfg.academy_curve_prob:
            y, ac_meta = apply_academy_curve(
                y,
                self.sr,
                rng,
                hp_range_hz=self.cfg.hp_range_hz,
                hf_rolloff_range_hz=self.cfg.hf_rolloff_range_hz,
                hf_atten_8k_db_range=self.cfg.hf_atten_8k_db_range,
            )
            meta["applied"].append("academy_curve")
            meta["academy_curve"] = ac_meta

        # 5. FilterAugment (band-gain randomization against filter overfitting)
        if rng.random() < self.cfg.filter_augment_prob:
            y, fa_meta = apply_filter_augment(
                y,
                self.sr,
                rng,
                num_bands_range=self.cfg.filter_augment_bands,
                db_range=self.cfg.filter_augment_db_range,
                mode=self.cfg.filter_augment_mode,
            )
            meta["applied"].append("filter_augment")
            meta["filter_augment"] = fa_meta

        # 6. Gentle RMS preservation (avoid artificial loudness inflation) & peak limit
        if in_rms > 1e-4:
            out_rms = float(np.sqrt(np.mean(y ** 2)))
            if out_rms > in_rms:
                y = y * (in_rms / out_rms)

        y = np.clip(y, -1.0, 1.0).astype(np.float32)
        return y, meta

    def apply(self, audio: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
        degraded, _ = self.apply_with_metadata(audio, seed=seed)
        return degraded

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self.cfg)

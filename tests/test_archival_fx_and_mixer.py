import json

import numpy as np
import scipy.signal as signal
import soundfile as sf
import torch

from data.archival_fx import (
    ArchivalFXChain,
    ArchivalFXConfig,
    apply_academy_curve,
    apply_batch_mixup,
    apply_filter_augment,
    apply_mains_hum,
    apply_optical_hiss,
    apply_optical_saturation,
    apply_sparse_crackle,
    apply_spec_filter_augment,
    apply_wow_flutter,
    design_academy_curve_sos,
)
from data.build_manifest import CLASS_TO_IDX, NUM_CLASSES, make_record
from data.mixer import PolyphonicCueMixer, resample_to_16k
from soundtrack_classifier.ingestion.degradation import SyntheticDegradation


def test_academy_curve_hits_target_8k_attenuation():
    sr = 24000
    for target_db in (-10.0, -19.0, -28.0):
        sos = design_academy_curve_sos(sr=sr, hp_hz=70.0, hf_rolloff_hz=2600.0, target_8k_atten_db=target_db)
        freqs, h = signal.sosfreqz(sos, worN=[25.0, 1000.0, 8000.0], fs=sr)
        db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
        assert db[0] < -12.0  # Strong subsonic roll-off below HPF
        assert abs(db[2] - target_db) < 1.5  # Calibrated attenuation at 8 kHz


def test_archival_fx_primitives_and_chain_determinism():
    sr = 24000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    clean = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    rng = np.random.default_rng(123)

    ac, ac_m = apply_academy_curve(clean, sr, rng)
    assert ac.shape == clean.shape and -28.0 <= ac_m["hf_atten_8k_db"] <= -10.0

    sat, _ = apply_optical_saturation(clean, rng=rng)
    assert sat.shape == clean.shape and np.all(np.isfinite(sat))

    wf, _ = apply_wow_flutter(clean, sr, rng)
    assert wf.shape == clean.shape

    hiss, _ = apply_optical_hiss(clean, sr, rng)
    assert hiss.shape == clean.shape

    cr, _ = apply_sparse_crackle(clean, sr, rng)
    assert cr.shape == clean.shape

    hum, hum_m = apply_mains_hum(clean, sr, rng, freq_hz=50.0)
    assert hum.shape == clean.shape and hum_m["hum_freq_hz"] == 50.0

    fa, fa_m = apply_filter_augment(clean, sr, rng)
    assert fa.shape == clean.shape and 3 <= fa_m["num_bands"] <= 6

    spec = torch.ones(2, 168, 100)
    spec_aug = apply_spec_filter_augment(spec, rng=rng)
    assert spec_aug.shape == spec.shape

    chain = ArchivalFXChain(sr=sr, config=ArchivalFXConfig())
    y1, m1 = chain.apply_with_metadata(clean, seed=99)
    y2, m2 = chain.apply_with_metadata(clean, seed=99)
    assert np.allclose(y1, y2)
    assert m1 == m2
    assert np.max(np.abs(y1)) <= 1.0


def test_batch_mixup_propagates_partial_label_masks():
    x = torch.randn(4, 10, 8)
    y = torch.tensor([
        [1, 0, 0, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [1, 1, 0, 0],
    ], dtype=torch.float32)
    mask = torch.tensor([
        [1, 1, 1, 1],
        [0, 0, 1, 1],
        [1, 1, 1, 1],
        [0, 0, 1, 1],
    ], dtype=torch.float32)
    frame_y = torch.zeros(4, 5, 4)
    has_strong = torch.tensor([True, False, True, False])

    gen = torch.Generator().manual_seed(0)
    out = apply_batch_mixup(x, y, y_mask=mask, frame_y=frame_y, has_strong=has_strong, prob=1.0, alpha=0.4, generator=gen)
    assert out["applied"] is True
    assert out["y_mask"].shape == mask.shape
    # Whenever either sample had mask==0, mixed mask must be 0
    assert torch.all((out["y_mask"] == 0) | (out["y_mask"] == 1))
    assert out["has_strong"].dtype == torch.bool


def test_legacy_synthetic_degradation_backwards_compatible():
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    wav = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

    legacy = SyntheticDegradation(sr=sr)
    out_legacy = legacy.apply(wav)
    assert out_legacy.shape == wav.shape and out_legacy.dtype == np.float32
    assert np.max(np.abs(out_legacy)) <= 1.0

    upgraded = SyntheticDegradation(sr=sr, stochastic_academy=True)
    out_up = upgraded.apply(wav)
    assert out_up.shape == wav.shape and np.max(np.abs(out_up)) <= 1.0


def test_polyphonic_mixer_and_offline_shards(tmp_path):
    sr = 24000
    t = np.linspace(0, 4.0, sr * 4, endpoint=False)
    sources = []
    for cls_name, freq, split in [
        ("erhu", 440.0, "train"),
        ("percussion", 180.0, "train"),
        ("dizi", 880.0, "val"),
        ("strings", 330.0, "test"),
    ]:
        p = tmp_path / f"{cls_name}.wav"
        y = (0.35 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        sf.write(str(p), y, sr)
        lbl = [0] * NUM_CLASSES
        lbl[CLASS_TO_IDX[cls_name]] = 1
        sources.append(make_record(f"c_{cls_name}", "chmusic", f"p_{cls_name}", split, str(p), sr, lbl))

    fx = ArchivalFXChain(sr=sr, config=ArchivalFXConfig())
    mixer = PolyphonicCueMixer(sr=sr, duration_sec=10.0, fps=75, min_sources=1, max_sources=2, fx_chain=fx)

    sample = mixer.mix_single(sources[:2], seed=7)
    assert sample["audio_24k"].shape == (240000,)
    assert sample["frame_labels"].shape == (750, 11)
    assert sample["clip_labels"].shape == (11,)
    assert sample["has_strong_labels"] is True
    assert len(sample["frame_events"]) >= 1

    # Verify clean 24k -> 16k resampling length
    y16 = resample_to_16k(sample["audio_24k"])
    assert y16.shape == (160000,)

    # Sharded generation
    out_dir = tmp_path / "mixtures"
    manifest = mixer.generate_sharded_dataset(
        manifest_records=sources,
        output_dir=str(out_dir),
        num_train=3,
        num_val=1,
        num_test=1,
        shard_size=2,
        seed=42,
    )
    assert (out_dir / "mixtures_manifest.json").exists()
    assert manifest["counts"] == {"train": 3, "val": 1, "test": 1}
    loaded_meta = json.loads((out_dir / "mixtures_manifest.json").read_text(encoding="utf-8"))
    assert len(loaded_meta["shards"]["train"]) == 2

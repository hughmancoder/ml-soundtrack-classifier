import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn as nn

from features.extract_embeddings import (
    BEATsExtractor,
    CachedEmbeddingExtractor,
    MERTMultiLayerExtractor,
    assert_valid_mps_dtype,
)
from preprocess.separate_cass import BandItFilmSeparator, blend_music_stem


class _MockMERT(nn.Module):
    def __init__(self, num_layers=13, dim=768, out_frames=749):
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim
        self.out_frames = out_frames

    def forward(self, x, output_hidden_states=True):
        b = x.shape[0]
        hs = tuple(
            torch.full((b, self.out_frames, self.dim), float(i), device=x.device, dtype=x.dtype)
            for i in range(self.num_layers)
        )
        return SimpleNamespace(hidden_states=hs, last_hidden_state=hs[-1])


class _MockBEATs(nn.Module):
    def __init__(self, out_frames=496, dim=768):
        super().__init__()
        self.out_frames = out_frames
        self.dim = dim

    def forward(self, x_16k):
        b = x_16k.shape[0]
        return torch.randn(b, self.out_frames, self.dim, device=x_16k.device, dtype=x_16k.dtype)


def test_blend_music_stem_ratios():
    mx = np.ones(1000, dtype=np.float32) * 0.5
    orig = np.ones(1000, dtype=np.float32) * 0.1

    assert np.allclose(blend_music_stem(mx, orig, 0.0), orig)
    assert np.allclose(blend_music_stem(mx, orig, 1.0), mx)
    assert np.allclose(blend_music_stem(mx, orig, 0.85), 0.85 * mx + 0.15 * orig)

    with pytest.raises(ValueError):
        blend_music_stem(mx, orig, 1.5)


def test_bandit_separator_custom_overlap_add_and_missing_error(tmp_path):
    sr = 44100
    wav_path = tmp_path / "film.wav"
    audio = (0.3 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 1.5, int(sr * 1.5)))).astype(np.float32)
    sf.write(str(wav_path), audio, sr)

    # Without BandIt installed/checkpoint, explicit error is raised unless fallback allowed
    sep_missing = BandItFilmSeparator(backend="bandit", output_dir=str(tmp_path / "stems"), device="cpu")
    with pytest.raises(RuntimeError, match="BandIt"):
        sep_missing.separate(str(wav_path), stem_mix_ratio=0.85)

    # Custom DnR separator function runs overlap-add and writes blended stem
    def mock_sep(chunk, _sr):
        return {"dialogue": chunk * 0.1, "music": chunk * 0.8, "effects": chunk * 0.1}

    sep = BandItFilmSeparator(
        backend="bandit",
        output_dir=str(tmp_path / "stems_ok"),
        chunk_sec=0.5,
        overlap_sec=0.1,
        separator_fn=mock_sep,
    )
    meta = sep.separate(str(wav_path), stem_mix_ratio=0.85)
    assert meta["stem_mix_ratio"] == 0.85
    assert (tmp_path / "stems_ok" / "film" / "music_stem.wav").exists()
    assert (tmp_path / "stems_ok" / "film" / "music_stem_blend.wav").exists()


def test_mps_bfloat16_guard():
    with pytest.raises(ValueError, match="bfloat16"):
        assert_valid_mps_dtype(torch.device("mps"), torch.bfloat16)
    # FP32 and FP16 allowed
    assert_valid_mps_dtype(torch.device("mps"), torch.float32)
    assert_valid_mps_dtype(torch.device("mps"), torch.float16)


def test_mert_beats_extraction_and_versioned_cache(tmp_path):
    wav_10s = np.random.default_rng(0).standard_normal(240000).astype(np.float32) * 0.05

    mert_ext = MERTMultiLayerExtractor(device="cpu", fp16=False, model=_MockMERT(num_layers=13, dim=768, out_frames=749))
    mert_out = mert_ext.extract_batch([wav_10s], target_frames=750)
    assert mert_out.shape == (1, 13, 750, 768)

    beats_ext = BEATsExtractor(device="cpu", fp16=False, model=_MockBEATs(out_frames=496, dim=768))
    beats_out = beats_ext.extract_batch([wav_10s], target_frames=750)
    assert beats_out.shape == (1, 750, 768)

    # Create a tiny mixtures shard + manifest and test cache hit
    mix_dir = tmp_path / "mix"
    mix_dir.mkdir()
    shard_path = mix_dir / "train_shard_0000.pt"
    sample = {
        "clip_id": "mix_train_000000",
        "split": "train",
        "audio_24k": wav_10s,
        "frame_labels": np.zeros((750, 11), dtype=np.float32),
        "clip_labels": np.zeros((11,), dtype=np.float32),
        "label_mask": np.ones((11,), dtype=np.float32),
        "has_strong_labels": True,
        "frame_events": [],
        "source_piece_ids": ["p1"],
    }
    torch.save([sample], str(shard_path))
    mix_manifest = mix_dir / "mixtures_manifest.json"
    mix_manifest.write_text(
        json.dumps({
            "dataset_version_hash": "deadbeef12345678",
            "classes": [f"c{i}" for i in range(11)],
            "shards": {"train": [str(shard_path)], "val": [], "test": []},
        }),
        encoding="utf-8",
    )

    cached = CachedEmbeddingExtractor(
        mert_extractor=mert_ext,
        beats_extractor=beats_ext,
        use_cqt_hpss=False,
        batch_size=2,
        storage_dtype="float16",
    )
    cache_dir = tmp_path / "cache"
    res1 = cached.extract_from_mixtures_manifest(str(mix_manifest), output_dir=str(cache_dir))
    assert res1["counts"]["train"] == 1
    out_shard = torch.load(res1["shards"]["train"][0], weights_only=False)
    assert out_shard[0]["mert"].shape == (13, 750, 768)
    assert out_shard[0]["beats"].shape == (750, 768)
    assert out_shard[0]["mert"].dtype == torch.float16

    # Second run returns exact cache hit
    res2 = cached.extract_from_mixtures_manifest(str(mix_manifest), output_dir=str(cache_dir))
    assert res2["cache_key"] == res1["cache_key"]

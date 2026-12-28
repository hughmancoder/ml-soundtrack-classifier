import json

import numpy as np
import pytest
import soundfile as sf

from data.build_manifest import (
    CLASS_TO_IDX,
    NUM_CLASSES,
    OPENMIC_DEFAULT_CLASSES,
    SED_CLASSES,
    compute_manifest_version_hash,
    ingest_chmusic,
    ingest_folder_dataset,
    ingest_openmic2018,
    load_gold_wuxia_eval,
    load_manifest,
    normalize_chmusic_piece_id,
    save_manifest,
    verify_no_piece_leakage,
)


def _write_dummy_wav(path, sr=24000, sec=0.5):
    t = np.linspace(0, sec, int(sr * sec), endpoint=False)
    y = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr)


def test_chmusic_group_splits_and_excerpt_anti_leakage(tmp_path):
    musics = tmp_path / "ChMusic" / "Musics"
    # Erhu tracks 1-5
    for i in range(1, 6):
        _write_dummy_wav(musics / f"1.{i}.wav")
    # Guzheng 9.1 and 9.4 share 'Lin Chong Ye Ben' (excerpt 1 & 2) -> both must land in val
    _write_dummy_wav(musics / "9.1.wav")
    _write_dummy_wav(musics / "9.4.wav")
    _write_dummy_wav(musics / "9.5.wav")

    recs = ingest_chmusic(str(musics), map_path="chmusic_class_map.hjson", val_tracks=(4,), test_tracks=(5,))
    by_id = {r["clip_id"]: r for r in recs}

    assert by_id["chmusic_1.1"]["split"] == "train"
    assert by_id["chmusic_1.4"]["split"] == "val"
    assert by_id["chmusic_1.5"]["split"] == "test"
    assert by_id["chmusic_1.5"]["labels"][CLASS_TO_IDX["erhu"]] == 1
    assert sum(by_id["chmusic_1.5"]["label_mask"]) == NUM_CLASSES

    # Excerpts of the same piece share normalized piece_id and split
    assert by_id["chmusic_9.1"]["piece_id"] == by_id["chmusic_9.4"]["piece_id"]
    assert by_id["chmusic_9.1"]["split"] == by_id["chmusic_9.4"]["split"] == "val"
    assert by_id["chmusic_9.5"]["split"] == "test"

    verify_no_piece_leakage(recs)
    assert normalize_chmusic_piece_id(9, "Lin Chong Ye Ben (excerpt 1)") == normalize_chmusic_piece_id(
        9, "Lin Chong Ye Ben (excerpt 2)"
    )


def test_openmic2018_partial_label_masking(tmp_path):
    om_root = tmp_path / "openmic-2018"
    (om_root / "partitions").mkdir(parents=True)
    audio_dir = om_root / "audio" / "000"
    _write_dummy_wav(audio_dir / "000001_000000.ogg", sr=22050) if False else _write_dummy_wav(
        audio_dir / "000001_000000.wav", sr=22050
    )
    _write_dummy_wav(audio_dir / "000002_000000.wav", sr=22050)

    n_cls = len(OPENMIC_DEFAULT_CLASSES)
    cls_idx = {c: i for i, c in enumerate(OPENMIC_DEFAULT_CLASSES)}
    y_true = np.zeros((2, n_cls), dtype=np.float32)
    y_mask = np.zeros((2, n_cls), dtype=np.float32)

    # Sample 0: violin=1 (masked), drums=0 (masked), flute/brass unobserved
    y_true[0, cls_idx["violin"]] = 0.9
    y_mask[0, cls_idx["violin"]] = 1.0
    y_true[0, cls_idx["drums"]] = 0.1
    y_mask[0, cls_idx["drums"]] = 1.0

    # Sample 1: trumpet=0.8 (masked), clarinet=0.9 (masked)
    y_true[1, cls_idx["trumpet"]] = 0.8
    y_mask[1, cls_idx["trumpet"]] = 1.0
    y_true[1, cls_idx["clarinet"]] = 0.9
    y_mask[1, cls_idx["clarinet"]] = 1.0

    np.savez(
        str(om_root / "openmic-2018.npz"),
        sample_key=np.array(["000001_000000", "000002_000000"]),
        Y_true=y_true,
        Y_mask=y_mask,
    )
    (om_root / "partitions" / "split01_train.csv").write_text("000001_000000\n", encoding="utf-8")
    (om_root / "partitions" / "split01_test.csv").write_text("000002_000000\n", encoding="utf-8")

    recs = ingest_openmic2018(str(om_root), val_ratio=0.0)
    assert len(recs) == 2
    by_id = {r["clip_id"]: r for r in recs}

    r0 = by_id["openmic_000001_000000"]
    assert r0["split"] == "train"
    # All 7 traditional Chinese classes strictly masked out (0)
    assert r0["label_mask"][:7] == [0] * 7
    assert r0["labels"][CLASS_TO_IDX["strings"]] == 1
    assert r0["label_mask"][CLASS_TO_IDX["strings"]] == 1
    assert r0["labels"][CLASS_TO_IDX["percussion"]] == 0
    assert r0["label_mask"][CLASS_TO_IDX["percussion"]] == 1
    assert r0["label_mask"][CLASS_TO_IDX["woodwind"]] == 0
    assert r0["label_mask"][CLASS_TO_IDX["brass"]] == 0

    r1 = by_id["openmic_000002_000000"]
    assert r1["split"] == "test"
    assert r1["label_mask"][:7] == [0] * 7
    assert r1["labels"][CLASS_TO_IDX["brass"]] == 1
    assert r1["labels"][CLASS_TO_IDX["woodwind"]] == 1


def test_gold_wuxia_eval_readonly_and_leakage_guard(tmp_path):
    gold_dir = tmp_path / "gold_wuxia_eval"
    _write_dummy_wav(gold_dir / "clips" / "cdwm_01.wav")
    entry = {
        "clip_id": "cdwm_01",
        "film": "Come Drink with Me",
        "audio_path": "clips/cdwm_01.wav",
        "labels": ["erhu", "percussion"],
        "frame_events": [{"class": "erhu", "start_sec": 0.0, "end_sec": 0.4}],
    }
    (gold_dir / "annotations.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")

    recs = load_gold_wuxia_eval(str(gold_dir))
    assert len(recs) == 1
    assert recs[0]["source_dataset"] == "gold_wuxia_eval"
    assert recs[0]["split"] == "test"
    assert recs[0]["labels"][CLASS_TO_IDX["erhu"]] == 1
    assert recs[0]["labels"][CLASS_TO_IDX["percussion"]] == 1
    assert recs[0]["frame_events"][0]["class_idx"] == CLASS_TO_IDX["erhu"]

    # Leakage check must catch a gold record moved into train
    bad_gold = [dict(recs[0], split="train")]
    with pytest.raises(ValueError, match="gold_wuxia_eval"):
        verify_no_piece_leakage(bad_gold)

    # Leakage check must catch shared piece_id across train/test
    bad_pair = [
        dict(recs[0], source_dataset="chmusic", piece_id="shared_piece", split="train"),
        dict(recs[0], source_dataset="chmusic", piece_id="shared_piece", split="test"),
    ]
    with pytest.raises(ValueError, match="leakage"):
        verify_no_piece_leakage(bad_pair)


def test_folder_manifest_jsonl_parquet_roundtrip_and_hash(tmp_path):
    train_dir = tmp_path / "train"
    _write_dummy_wav(train_dir / "erhu" / "recA_seg01.wav")
    _write_dummy_wav(train_dir / "erhu" / "recA_seg02.wav")
    _write_dummy_wav(train_dir / "strings_western" / "w1.wav")
    _write_dummy_wav(train_dir / "nonmusic" / "dlg1.wav")

    recs = ingest_folder_dataset(str(train_dir), seed=7)
    verify_no_piece_leakage(recs)

    # Both segments from recA must share piece_id and split
    seg_recs = [r for r in recs if "recA" in r["audio_path"]]
    assert len(seg_recs) == 2
    assert seg_recs[0]["piece_id"] == seg_recs[1]["piece_id"]
    assert seg_recs[0]["split"] == seg_recs[1]["split"]

    # strings_western maps to canonical 'strings'; nonmusic -> all zero
    sw = [r for r in recs if "w1" in r["audio_path"]][0]
    assert sw["labels"][CLASS_TO_IDX["strings"]] == 1
    nm = [r for r in recs if "dlg1" in r["audio_path"]][0]
    assert sum(nm["labels"]) == 0

    h1 = compute_manifest_version_hash(recs)
    h2 = compute_manifest_version_hash(list(reversed(recs)))
    assert h1 == h2

    jsonl_p = tmp_path / "out" / "manifest.jsonl"
    pq_p = tmp_path / "out" / "manifest.parquet"
    meta = save_manifest(recs, jsonl_path=str(jsonl_p), parquet_path=str(pq_p))
    assert meta["version_hash"] == h1
    assert jsonl_p.exists() and pq_p.exists()

    loaded_j = load_manifest(str(jsonl_p))
    loaded_p = load_manifest(str(pq_p))
    assert len(loaded_j) == len(loaded_p) == len(recs)
    assert list(SED_CLASSES) == meta["classes"]

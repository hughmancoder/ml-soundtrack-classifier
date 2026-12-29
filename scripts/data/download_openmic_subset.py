#!/usr/bin/env python3
"""
Disk-Smart Selective OpenMIC-2018 Subset Downloader.

Supports two sources:
  1. `hf` (default, fast CDN): `CPJKU/openmic` Parquet shards on HuggingFace Hub
     (`shard_train_0.parquet` + `shard_test_0.parquet`, 32 kHz MP3 bytes).
  2. `zenodo`: Official `openmic-2018-v1.0.0.tgz` archive (record 1432913).

In both modes, it extracts ONLY:
  - Standard OpenMIC-2018 metadata (`openmic-2018.npz`, `class-map.json`,
    `partitions/split01_train.csv`, `partitions/split01_test.csv`)
  - A balanced subset of audio clips covering the 4 Western SED classes
    (`brass`, `woodwind`, `strings`, `percussion`) for joint partial-label
    training and evaluation.

Immediately deletes temporary downloaded archives afterward (unless `--keep-raw`).
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data.build_manifest import (  # noqa: E402
    OPENMIC_DEFAULT_CLASSES,
    OPENMIC_TO_SED_MAP,
    WESTERN_CLASSES,
)

HF_TRAIN_URL = "https://huggingface.co/datasets/CPJKU/openmic/resolve/main/data/shard_train_0.parquet"
HF_TEST_URL = "https://huggingface.co/datasets/CPJKU/openmic/resolve/main/data/shard_test_0.parquet"
ZENODO_URL = "https://zenodo.org/api/records/1432913/files/openmic-2018-v1.0.0.tgz/content"

METADATA_BASENAMES = {
    "openmic-2018.npz",
    "class-map.json",
    "openmic-2018-aggregated-labels.csv",
    "split01_train.csv",
    "split01_test.csv",
}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[openmic] Downloading {url} -> {dest}...", flush=True)
    cmd = ["curl", "-L", "-C", "-", "--retry", "5", "--retry-delay", "3", "-o", str(dest), url]
    subprocess.run(cmd, check=True)
    print(f"[openmic] Downloaded {dest.name}: {dest.stat().st_size / (1024 * 1024):.1f} MB", flush=True)


def _pick_balanced_indices(
    y_true: np.ndarray,
    y_mask: np.ndarray,
    class_map: Dict[str, int],
    limit: int,
    seed: int,
) -> Tuple[List[int], Dict[str, int]]:
    n = y_true.shape[0]
    idx_to_pos: Dict[int, Set[str]] = {}
    idx_to_neg: Dict[int, Set[str]] = {}
    for i in range(n):
        pos: Set[str] = set()
        obs: Set[str] = set()
        for om_cls, sed_cls in OPENMIC_TO_SED_MAP.items():
            col = class_map.get(om_cls)
            if col is None or col >= y_mask.shape[1]:
                continue
            if y_mask[i, col] >= 0.5:
                obs.add(sed_cls)
                if y_true[i, col] >= 0.5:
                    pos.add(sed_cls)
        if obs:
            idx_to_pos[i] = pos
            idx_to_neg[i] = obs - pos

    rng = random.Random(seed)
    selected: List[int] = []
    used: Set[int] = set()
    pos_target = max(1, (limit * 4) // 5 // len(WESTERN_CLASSES))
    pos_counts = {c: 0 for c in WESTERN_CLASSES}

    # Prioritize rarest Western class first (brass -> woodwind -> percussion -> strings)
    for cls in ("brass", "woodwind", "percussion", "strings"):
        cands = [i for i, p in idx_to_pos.items() if i not in used and cls in p]
        rng.shuffle(cands)
        for i in cands:
            if pos_counts[cls] >= pos_target or len(selected) >= limit:
                break
            selected.append(i)
            used.add(i)
            for p in idx_to_pos[i]:
                pos_counts[p] += 1

    neg_cands = [i for i, ng in idx_to_neg.items() if i not in used and ng]
    rng.shuffle(neg_cands)
    for i in neg_cands:
        if len(selected) >= limit:
            break
        selected.append(i)
        used.add(i)
        for p in idx_to_pos[i]:
            pos_counts[p] += 1

    return selected, pos_counts


def extract_from_hf_parquets(
    output_dir: Path,
    max_train: int = 300,
    max_test: int = 120,
    seed: int = 42,
    keep_raw: bool = False,
) -> Dict[str, object]:
    import pyarrow.parquet as pq

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / "_hf_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    train_pq = tmp_dir / "shard_train_0.parquet"
    test_pq = tmp_dir / "shard_test_0.parquet"

    class_map = {name: i for i, name in enumerate(OPENMIC_DEFAULT_CLASSES)}
    with open(output_dir / "class-map.json", "w", encoding="utf-8") as f:
        json.dump(class_map, f, indent=2)

    all_keys: List[str] = []
    all_true: List[np.ndarray] = []
    all_mask: List[np.ndarray] = []
    split_keys: Dict[str, List[str]] = {"train": [], "test": []}
    split_pos_stats: Dict[str, Dict[str, int]] = {}
    total_bytes = 0
    extracted_count = 0

    for split_name, url, pq_path, limit in (
        ("train", HF_TRAIN_URL, train_pq, max_train),
        ("test", HF_TEST_URL, test_pq, max_test),
    ):
        if not pq_path.exists():
            download_file(url, pq_path)

        print(f"[openmic] Reading {split_name} shard metadata from {pq_path.name}...", flush=True)
        # Read metadata columns first without pulling audio blobs into RAM
        meta_tbl = pq.read_table(str(pq_path), columns=["filename", "true", "mask"])
        filenames = [str(Path(fn).stem) for fn in meta_tbl["filename"].to_pylist()]
        y_true = np.array(meta_tbl["true"].to_pylist(), dtype=np.float32)
        y_mask = np.array(meta_tbl["mask"].to_pylist(), dtype=np.float32)

        chosen_idx, pos_counts = _pick_balanced_indices(
            y_true, y_mask, class_map, limit=limit, seed=seed + (0 if split_name == "train" else 1)
        )
        split_pos_stats[f"{split_name}_positives"] = pos_counts
        print(f"[openmic] Selected {len(chosen_idx)} {split_name} clips (positives={pos_counts})", flush=True)

        # Read only mp3_bytes for selected rows using take()
        audio_tbl = pq.read_table(str(pq_path), columns=["mp3_bytes"]).take(chosen_idx)
        mp3_list = audio_tbl["mp3_bytes"].to_pylist()

        for row_i, blob in zip(chosen_idx, mp3_list):
            key = filenames[row_i]
            prefix = key[:3]
            dest = output_dir / "audio" / prefix / f"{key}.mp3"
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw_bytes = bytes(blob)
            with open(dest, "wb") as out_f:
                out_f.write(raw_bytes)
            total_bytes += len(raw_bytes)
            extracted_count += 1
            all_keys.append(key)
            all_true.append(y_true[row_i])
            all_mask.append(y_mask[row_i])
            split_keys[split_name].append(key)

        del meta_tbl, audio_tbl, mp3_list
        if not keep_raw and pq_path.exists():
            pq_path.unlink()
            print(f"[openmic] Deleted temp shard {pq_path.name}", flush=True)

    # Write standard OpenMIC-2018 NPZ + split CSVs
    part_dir = output_dir / "partitions"
    part_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "test"):
        with open(part_dir / f"split01_{split_name}.csv", "w", encoding="utf-8") as f:
            for k in split_keys[split_name]:
                f.write(f"{k}\n")

    np.savez(
        str(output_dir / "openmic-2018.npz"),
        sample_key=np.array(all_keys),
        Y_true=np.stack(all_true, axis=0).astype(np.float32),
        Y_mask=np.stack(all_mask, axis=0).astype(np.float32),
    )

    if not keep_raw and tmp_dir.exists():
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    summary = {
        "source": "CPJKU/openmic",
        "extracted_clips": extracted_count,
        "train_clips": len(split_keys["train"]),
        "test_clips": len(split_keys["test"]),
        "audio_size_mb": round(total_bytes / (1024 * 1024), 2),
        "seed": seed,
        **split_pos_stats,
    }
    with open(output_dir / "subset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[openmic] Done! Extracted {extracted_count} clips ({summary['audio_size_mb']} MB) -> {output_dir}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download disk-smart OpenMIC-2018 Western-class subset")
    parser.add_argument("--source", type=str, default="hf", choices=["hf", "zenodo"], help="Download source")
    parser.add_argument("--output-dir", type=str, default="data/openmic-2018", help="Target directory")
    parser.add_argument("--max-train", type=int, default=300, help="Max clips from split01_train")
    parser.add_argument("--max-test", type=int, default=120, help="Max clips from split01_test")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--keep-raw", action="store_true", help="Keep temporary downloaded shards/tarball")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.source == "hf":
        extract_from_hf_parquets(
            output_dir=out_dir,
            max_train=args.max_train,
            max_test=args.max_test,
            seed=args.seed,
            keep_raw=args.keep_raw,
        )
    else:
        tar_path = out_dir / "_openmic_tmp.tgz"
        if not tar_path.exists():
            download_file(ZENODO_URL, tar_path)
        with tarfile.open(str(tar_path), "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                p = Path(m.name)
                if p.name in METADATA_BASENAMES:
                    parts = list(p.parts)
                    rel = Path(*parts[1:]) if parts and parts[0].startswith("openmic-2018") else p
                    dest = out_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is not None:
                        with open(dest, "wb") as out_f:
                            out_f.write(src_f.read())
        print("[openmic] Metadata extracted from Zenodo. Use --source hf for fast audio subset extraction.", flush=True)
        if not args.keep_raw and tar_path.exists():
            tar_path.unlink()


if __name__ == "__main__":
    main()

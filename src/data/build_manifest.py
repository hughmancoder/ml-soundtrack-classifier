"""
Phase 1: Unified Data Ingestion & Leakage-Free Splits.

Builds a canonical JSONL / Parquet manifest across:
- ChMusic solo Chinese instrument recordings (grouped strictly by piece_id;
  track 5 -> test, track 4 -> val, tracks 1-3 -> train by default)
- OpenMIC-2018 weakly labeled multi-instrument clips mapped to
  {percussion, strings, woodwind, brass} with label_mask=0 on all 7
  traditional Chinese classes
- Local class-folder datasets (e.g., data/train/<class>/*.wav)
- gold_wuxia_eval/ (strictly read-only test anchor set)

Canonical 11-class SED taxonomy (non-music / dialogue / foley = all-zero vector):
    ["sheng", "dizi", "erhu", "pipa", "suona", "guzheng", "yangqin",
     "percussion", "strings", "woodwind", "brass"]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

try:
    import hjson  # type: ignore
except ImportError:
    hjson = None

try:
    import soundfile as sf  # type: ignore
except ImportError:
    sf = None

try:
    import pandas as pd  # type: ignore
except ImportError:
    pd = None

# Canonical 11-class SED taxonomy
CHINESE_CLASSES: Tuple[str, ...] = (
    "sheng",
    "dizi",
    "erhu",
    "pipa",
    "suona",
    "guzheng",
    "yangqin",
)
WESTERN_CLASSES: Tuple[str, ...] = (
    "percussion",
    "strings",
    "woodwind",
    "brass",
)
SED_CLASSES: Tuple[str, ...] = CHINESE_CLASSES + WESTERN_CLASSES
NUM_CLASSES: int = len(SED_CLASSES)
CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(SED_CLASSES)}

# Class alias normalization for legacy dataset folders / annotations
CLASS_ALIASES: Dict[str, str] = {
    "strings_western": "strings",
    "western_strings": "strings",
    "bowed_strings": "strings",
    "plucked_strings": "strings",
    "woodwinds": "woodwind",
    "perc": "percussion",
    "drums": "percussion",
}

NONMUSIC_LABELS = frozenset({"nonmusic", "non_music", "non-music", "noise", "silence", "dialogue", "foley"})

# OpenMIC-2018 (20 instrument classes) -> 4 Western SED classes
OPENMIC_TO_SED_MAP: Dict[str, str] = {
    # Percussion
    "cymbals": "percussion",
    "drums": "percussion",
    "mallet_percussion": "percussion",
    # Strings
    "violin": "strings",
    "cello": "strings",
    "guitar": "strings",
    "banjo": "strings",
    "mandolin": "strings",
    "ukulele": "strings",
    "bass": "strings",
    # Woodwind
    "flute": "woodwind",
    "clarinet": "woodwind",
    "saxophone": "woodwind",
    # Brass
    "trumpet": "brass",
    "trombone": "brass",
}

# Standard OpenMIC-2018 alphabetical class index order (used if class-map CSV absent)
OPENMIC_DEFAULT_CLASSES: Tuple[str, ...] = (
    "accordion",
    "banjo",
    "bass",
    "cello",
    "clarinet",
    "cymbals",
    "drums",
    "flute",
    "guitar",
    "mallet_percussion",
    "mandolin",
    "organ",
    "piano",
    "saxophone",
    "synthesizer",
    "trombone",
    "trumpet",
    "ukulele",
    "violin",
    "voice",
)

AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".m4a")


def _probe_sample_rate(audio_path: str, default_sr: int = 0) -> int:
    """Safely reads the native sample rate of an audio file without loading samples."""
    if sf is None or not os.path.exists(audio_path):
        return int(default_sr)
    try:
        return int(sf.info(audio_path).samplerate)
    except Exception:
        return int(default_sr)


def _strip_excerpt_suffix(name: str) -> str:
    """Strips '(excerpt)', '(excerpt 1)', '(excerpts)' suffixes for piece grouping."""
    cleaned = re.sub(r"\s*\(\s*excerpts?\s*\d*\s*\)\s*", "", name, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", "_", cleaned.strip().lower())
    return re.sub(r"[^a-z0-9_]+", "", cleaned).strip("_")


def _strip_slice_suffix(stem: str) -> str:
    """Strips segment/slice/chunk/copy duplicate suffixes so related files share piece_id."""
    cleaned = stem.strip()
    cleaned = re.sub(r"\s+copy(\s+\d+)?$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*\(\d+\)\s*$", "", cleaned)
    cleaned = re.sub(r"([_-](seg|segment|slice|chunk|clip|part|win)\d+)+$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip("_- ").lower() or stem.lower()


def _parse_simple_hjson(text: str) -> Dict[str, Any]:
    """Minimal fallback parser for chmusic_class_map.hjson when hjson package is unavailable."""
    lines = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue
        lines.append(stripped)

    # Try converting key: value HJSON syntax into valid JSON
    joined = "\n".join(lines)
    # Remove trailing commas before closing braces/brackets
    joined = re.sub(r",\s*([}\]])", r"\1", joined)
    # Insert quotes around simple keys at start of lines
    out_lines: List[str] = []
    for line in joined.splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*:\s*(.*)$", line)
        if m:
            key, val = m.group(1), m.group(2).strip()
            if val == "" or val in ("{", "["):
                out_lines.append(f'"{key}": {val}')
            elif val.startswith('"') or val.startswith("{") or val.startswith("[") or re.fullmatch(r"-?\d+(\.\d+)?", val):
                out_lines.append(f'"{key}": {val}')
            else:
                out_lines.append(f'"{key}": {json.dumps(val)}')
        elif line in ("{", "}", "[", "]"):
            out_lines.append(line)
        else:
            out_lines.append(json.dumps(line))

    # Add commas between adjacent JSON properties/elements
    fixed: List[str] = []
    for i, line in enumerate(out_lines):
        if i + 1 < len(out_lines):
            nxt = out_lines[i + 1]
            cur_ends_val = not line.endswith(("{", "[", ": ", ":"))
            nxt_starts_new = not nxt.startswith(("}", "]"))
            if cur_ends_val and nxt_starts_new and not line.endswith(","):
                line = line + ","
        fixed.append(line)
    return json.loads("\n".join(fixed))


def load_chmusic_class_map(map_path: str = "chmusic_class_map.hjson") -> Dict[str, Any]:
    """Loads ChMusic instrument & file mapping from HJSON or JSON."""
    candidates = [
        map_path,
        "chmusic_class_map.hjson",
        "chmusic_class_map.json",
        "config/chmusic_class_map.hjson",
        "config/chmusic_class_map.json",
    ]
    resolved: Optional[str] = None
    for cand in candidates:
        if cand and os.path.exists(cand):
            resolved = cand
            break

    if resolved is None:
        raise FileNotFoundError(f"Could not locate ChMusic mapping file. Checked: {candidates}")

    with open(resolved, "r", encoding="utf-8") as f:
        text = f.read()

    if resolved.endswith(".json"):
        return json.loads(text)
    if hjson is not None:
        return dict(hjson.loads(text))
    return _parse_simple_hjson(text)


def normalize_class_name(raw_name: str) -> Optional[str]:
    """Normalizes class name to canonical 11-class SED taxonomy, or None for nonmusic."""
    key = raw_name.strip().lower()
    if key in NONMUSIC_LABELS:
        return None
    mapped = CLASS_ALIASES.get(key, key)
    if mapped in CLASS_TO_IDX:
        return mapped
    return None


def normalize_chmusic_piece_id(
    instrument_id: Any,
    music_name: Optional[str] = None,
    music_number: Optional[Any] = None,
) -> str:
    """
    Produces a piece-level group ID for ChMusic so excerpts of the same piece
    (e.g. 'Lin Chong Ye Ben (excerpt 1)' and '(excerpt 2)') share one piece_id.
    """
    inst_str = str(instrument_id).strip()
    if music_name:
        base = _strip_excerpt_suffix(str(music_name))
        if base:
            return f"chmusic_inst{inst_str}_{base}"
    if music_number is not None:
        return f"chmusic_inst{inst_str}_track{music_number}"
    return f"chmusic_inst{inst_str}"


def make_record(
    clip_id: str,
    source_dataset: str,
    piece_id: str,
    split: str,
    audio_path: str,
    sr: int,
    labels: Sequence[int],
    label_mask: Optional[Sequence[int]] = None,
    frame_events: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Creates a validated canonical manifest record."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")
    lbl = [int(bool(x)) for x in labels]
    if len(lbl) != NUM_CLASSES:
        raise ValueError(f"labels must have length {NUM_CLASSES}, got {len(lbl)}.")
    msk = [int(bool(x)) for x in (label_mask if label_mask is not None else [1] * NUM_CLASSES)]
    if len(msk) != NUM_CLASSES:
        raise ValueError(f"label_mask must have length {NUM_CLASSES}, got {len(msk)}.")

    return {
        "clip_id": str(clip_id),
        "source_dataset": str(source_dataset),
        "piece_id": str(piece_id),
        "split": str(split),
        "audio_path": str(audio_path),
        "sr": int(sr),
        "labels": lbl,
        "label_mask": msk,
        "frame_events": frame_events if frame_events is not None else None,
    }


def _assign_grouped_splits(
    piece_ids: Sequence[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, str]:
    """Deterministically assigns unique piece_ids to train/val/test without overlap."""
    unique_pieces = sorted(set(piece_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_pieces)

    n = len(unique_pieces)
    if n == 0:
        return {}
    if n == 1:
        return {unique_pieces[0]: "train"}

    n_test = int(round(n * test_ratio)) if test_ratio > 0 else 0
    n_val = int(round(n * val_ratio)) if val_ratio > 0 else 0
    if test_ratio > 0 and n_test == 0 and n >= 3:
        n_test = 1
    if val_ratio > 0 and n_val == 0 and n >= 2:
        n_val = 1
    while n_test + n_val >= n:
        if n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1

    mapping: Dict[str, str] = {}
    for i, pid in enumerate(unique_pieces):
        if i < n_test:
            mapping[pid] = "test"
        elif i < n_test + n_val:
            mapping[pid] = "val"
        else:
            mapping[pid] = "train"
    return mapping


def ingest_chmusic(
    chmusic_dir: str,
    map_path: str = "chmusic_class_map.hjson",
    val_tracks: Sequence[int] = (4,),
    test_tracks: Sequence[int] = (5,),
) -> List[Dict[str, Any]]:
    """
    Ingests ChMusic solo recordings with strict piece-level group splits.

    Default split convention: tracks 1-3 train, track 4 val, track 5 test.
    If multiple excerpts share the same normalized piece_id, the highest-priority
    split (test > val > train) is applied to the entire piece to prevent leakage.
    """
    root = Path(chmusic_dir)
    if not root.exists():
        return []

    class_map = load_chmusic_class_map(map_path)
    files_map = class_map.get("files", {})
    instruments_map = class_map.get("instruments", {})

    val_set = {int(t) for t in val_tracks}
    test_set = {int(t) for t in test_tracks}

    audio_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS and not p.name.startswith(".")
    )

    prelim: List[Dict[str, Any]] = []
    piece_split_priority: Dict[str, int] = {}  # 0=train, 1=val, 2=test

    for path in audio_files:
        fname = path.name
        meta = files_map.get(fname)
        if meta is None:
            prefix = fname.split(".")[0]
            parts = path.stem.split(".")
            track_num: Optional[int] = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
            inst_meta = instruments_map.get(prefix)
            if inst_meta is None:
                continue
            inst_id = prefix
            music_name = None
            target_raw = inst_meta.get("target_class", "")
        else:
            inst_id = meta.get("instrument_id", fname.split(".")[0])
            music_name = meta.get("music_name")
            track_num = meta.get("music_number")
            if track_num is not None:
                track_num = int(track_num)
            target_raw = meta.get("target_class", "")

        canonical_cls = normalize_class_name(str(target_raw))
        if canonical_cls is None:
            continue

        piece_id = normalize_chmusic_piece_id(inst_id, music_name, track_num)

        if track_num in test_set:
            prio = 2
        elif track_num in val_set:
            prio = 1
        else:
            prio = 0

        piece_split_priority[piece_id] = max(piece_split_priority.get(piece_id, 0), prio)

        labels = [0] * NUM_CLASSES
        labels[CLASS_TO_IDX[canonical_cls]] = 1

        prelim.append({
            "clip_id": f"chmusic_{path.stem}",
            "piece_id": piece_id,
            "audio_path": str(path),
            "sr": _probe_sample_rate(str(path), default_sr=44100),
            "labels": labels,
        })

    prio_to_split = {0: "train", 1: "val", 2: "test"}
    records: List[Dict[str, Any]] = []
    for item in prelim:
        split = prio_to_split[piece_split_priority[item["piece_id"]]]
        records.append(
            make_record(
                clip_id=item["clip_id"],
                source_dataset="chmusic",
                piece_id=item["piece_id"],
                split=split,
                audio_path=item["audio_path"],
                sr=item["sr"],
                labels=item["labels"],
                label_mask=[1] * NUM_CLASSES,
                frame_events=None,
            )
        )
    return records


def _load_openmic_class_map(openmic_root: Path) -> Dict[str, int]:
    """Loads OpenMIC-2018 class_name -> column_index mapping."""
    class_map_path = openmic_root / "class-map.json"
    if class_map_path.exists():
        with open(class_map_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {str(k).strip().lower(): int(v) for k, v in raw.items()}
    return {name: idx for idx, name in enumerate(OPENMIC_DEFAULT_CLASSES)}


def _read_split_keys(csv_path: Path) -> set[str]:
    """Reads OpenMIC-2018 split01_{train,test}.csv sample keys."""
    if not csv_path.exists():
        return set()
    keys: set[str] = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            val = line.strip().split(",")[0].strip().strip('"')
            if val and val.lower() not in ("sample_key", "key", "id"):
                keys.add(val)
    return keys


def _find_openmic_audio(openmic_root: Path, sample_key: str) -> Optional[Path]:
    """Locates an OpenMIC audio file in standard nested audio/<prefix>/<key>.ogg layout."""
    audio_root = openmic_root / "audio"
    if not audio_root.exists():
        return None
    prefix = sample_key[:3]
    for ext in (".ogg", ".wav", ".flac", ".mp3"):
        cand = audio_root / prefix / f"{sample_key}{ext}"
        if cand.exists():
            return cand
        flat = audio_root / f"{sample_key}{ext}"
        if flat.exists():
            return flat
    return None


def _map_openmic_vector(
    y_true_row: Mapping[str, float],
    y_mask_row: Mapping[str, float],
) -> Tuple[List[int], List[int]]:
    """
    Maps a single OpenMIC-2018 sample into 11-class SED (labels, label_mask).

    - All 7 traditional Chinese classes receive label=0, label_mask=0.
    - Each of the 4 Western classes receives:
        * label=1, label_mask=1 if any mapped OpenMIC class has mask==1 and prob>=0.5
        * label=0, label_mask=1 if no positive, and >=1 mapped class has mask==1
        * label=0, label_mask=0 otherwise
    """
    labels = [0] * NUM_CLASSES
    label_mask = [0] * NUM_CLASSES

    grouped: Dict[str, List[Tuple[float, bool]]] = {c: [] for c in WESTERN_CLASSES}
    for om_cls, sed_cls in OPENMIC_TO_SED_MAP.items():
        if om_cls in y_mask_row and bool(y_mask_row[om_cls] >= 0.5):
            grouped[sed_cls].append((float(y_true_row.get(om_cls, 0.0)), True))

    for sed_cls, obs in grouped.items():
        if not obs:
            continue
        idx = CLASS_TO_IDX[sed_cls]
        label_mask[idx] = 1
        if any(val >= 0.5 for val, _ in obs):
            labels[idx] = 1
        else:
            labels[idx] = 0

    return labels, label_mask


def ingest_openmic2018(
    openmic_dir: str,
    val_ratio: float = 0.15,
    seed: int = 42,
    require_audio: bool = False,
) -> List[Dict[str, Any]]:
    """
    Ingests OpenMIC-2018 partial-label clips using openmic-2018.npz (preferred)
    or openmic-2018-aggregated-labels.csv fallback.
    """
    root = Path(openmic_dir)
    if not root.exists():
        return []

    class_map = _load_openmic_class_map(root)
    train_keys = _read_split_keys(root / "partitions" / "split01_train.csv")
    test_keys = _read_split_keys(root / "partitions" / "split01_test.csv")

    npz_path = root / "openmic-2018.npz"
    agg_csv = root / "openmic-2018-aggregated-labels.csv"

    samples: List[Tuple[str, Dict[str, float], Dict[str, float]]] = []

    if npz_path.exists():
        data = np.load(str(npz_path), allow_pickle=True)
        sample_keys = [str(k) for k in data["sample_key"]]
        y_true = np.asarray(data["Y_true"], dtype=np.float32)
        y_mask = np.asarray(data["Y_mask"], dtype=np.float32)

        for i, key in enumerate(sample_keys):
            t_row = {cls: float(y_true[i, col]) for cls, col in class_map.items() if col < y_true.shape[1]}
            m_row = {cls: float(y_mask[i, col]) for cls, col in class_map.items() if col < y_mask.shape[1]}
            samples.append((key, t_row, m_row))
    elif agg_csv.exists():
        by_key: Dict[str, Tuple[Dict[str, float], Dict[str, float]]] = {}
        with open(agg_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = str(row.get("sample_key", "")).strip()
                inst = str(row.get("instrument", "")).strip().lower()
                rel = float(row.get("relevance", 0.0))
                if not key or not inst:
                    continue
                t_row, m_row = by_key.setdefault(key, ({}, {}))
                t_row[inst] = rel
                m_row[inst] = 1.0
        for key, (t_row, m_row) in sorted(by_key.items()):
            samples.append((key, t_row, m_row))
    else:
        return []

    # Determine train/val/test assignments strictly by sample_key (piece_id)
    if train_keys or test_keys:
        pool_for_val = [k for k, _, _ in samples if k not in test_keys]
        val_map = _assign_grouped_splits(pool_for_val, val_ratio=val_ratio, test_ratio=0.0, seed=seed)
        split_for_key = {k: ("test" if k in test_keys else val_map.get(k, "train")) for k, _, _ in samples}
    else:
        all_keys = [k for k, _, _ in samples]
        split_for_key = _assign_grouped_splits(all_keys, val_ratio=val_ratio, test_ratio=0.15, seed=seed)

    records: List[Dict[str, Any]] = []
    for key, t_row, m_row in samples:
        audio_path_obj = _find_openmic_audio(root, key)
        if audio_path_obj is None:
            if require_audio:
                continue
            audio_path = str(root / "audio" / key[:3] / f"{key}.ogg")
            sr = 22050
        else:
            audio_path = str(audio_path_obj)
            sr = _probe_sample_rate(audio_path, default_sr=22050)

        labels, label_mask = _map_openmic_vector(t_row, m_row)
        # Skip clips where none of our 4 Western classes are observed
        if sum(label_mask) == 0:
            continue

        records.append(
            make_record(
                clip_id=f"openmic_{key}",
                source_dataset="openmic2018",
                piece_id=f"openmic_{key}",
                split=split_for_key[key],
                audio_path=audio_path,
                sr=sr,
                labels=labels,
                label_mask=label_mask,
                frame_events=None,
            )
        )
    return records


def ingest_folder_dataset(
    train_dir: str,
    source_dataset: str = "local_folder",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    chmusic_map_path: str = "chmusic_class_map.hjson",
    chmusic_val_tracks: Sequence[int] = (4,),
    chmusic_test_tracks: Sequence[int] = (5,),
) -> List[Dict[str, Any]]:
    """
    Ingests a directory structured as <train_dir>/<class_name>/*.wav with
    per-class stratified, piece-grouped splits.

    - Maps legacy 'strings_western' -> 'strings' and 'nonmusic' -> all-zero vector.
    - Detects ChMusic filenames (e.g. '9.1.wav', '9.4.wav') via chmusic_class_map.hjson
      so multi-excerpt pieces share a single piece_id and respect val/test tracks.
    - Normalizes duplicate copy suffixes (' copy', ' (1)') under one piece_id.
    """
    root = Path(train_dir)
    if not root.exists():
        return []

    ch_files_map: Dict[str, Any] = {}
    try:
        ch_files_map = load_chmusic_class_map(chmusic_map_path).get("files", {})
    except Exception:
        ch_files_map = {}

    val_set = {int(t) for t in chmusic_val_tracks}
    test_set = {int(t) for t in chmusic_test_tracks}

    items: List[Tuple[Path, str, str, List[int], Optional[int]]] = []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        raw_cls = cls_dir.name.strip().lower()
        canonical = normalize_class_name(raw_cls)
        if canonical is None and raw_cls not in NONMUSIC_LABELS:
            continue

        labels = [0] * NUM_CLASSES
        if canonical is not None:
            labels[CLASS_TO_IDX[canonical]] = 1

        for audio_file in sorted(
            p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS and not p.name.startswith(".")
        ):
            fname = audio_file.name
            fixed_prio: Optional[int] = None
            if fname in ch_files_map and re.fullmatch(r"\d+\.\d+", audio_file.stem):
                meta = ch_files_map[fname]
                piece_id = normalize_chmusic_piece_id(
                    meta.get("instrument_id", audio_file.stem.split(".")[0]),
                    meta.get("music_name"),
                    meta.get("music_number"),
                )
                track_num = meta.get("music_number")
                if track_num is not None:
                    tn = int(track_num)
                    fixed_prio = 2 if tn in test_set else (1 if tn in val_set else 0)
            else:
                piece_id = f"{source_dataset}_{raw_cls}_{_strip_slice_suffix(audio_file.stem)}"
            items.append((audio_file, raw_cls, piece_id, labels, fixed_prio))

    # Stratify grouped splits per class so every class with >=3 pieces hits train/val/test
    prio_to_split = {0: "train", 1: "val", 2: "test"}
    by_class: Dict[str, List[Tuple[str, Optional[int]]]] = {}
    for _, raw_cls, piece_id, _, fixed_prio in items:
        by_class.setdefault(raw_cls, []).append((piece_id, fixed_prio))

    split_map: Dict[str, str] = {}
    for cls_idx, (raw_cls, entries) in enumerate(sorted(by_class.items())):
        # Highest-priority fixed split per piece_id (test > val > train)
        piece_prios: Dict[str, int] = {}
        fixed_pieces: set[str] = set()
        all_cls_pieces: set[str] = set()
        for pid, fp in entries:
            all_cls_pieces.add(pid)
            if fp is not None:
                fixed_pieces.add(pid)
                piece_prios[pid] = max(piece_prios.get(pid, 0), fp)

        for pid in fixed_pieces:
            split_map[pid] = prio_to_split[piece_prios[pid]]

        free_pieces = sorted(all_cls_pieces - fixed_pieces)
        if not free_pieces:
            continue

        # Guarantee at least 1 val and 1 test piece per class when >=3 unique pieces exist
        has_val = any(split_map.get(p) == "val" for p in fixed_pieces)
        has_test = any(split_map.get(p) == "test" for p in fixed_pieces)
        has_train = any(split_map.get(p) == "train" for p in fixed_pieces)

        if len(all_cls_pieces) >= 3 and (not has_val or not has_test):
            rng = random.Random(seed + cls_idx * 97)
            shuffled = list(free_pieces)
            rng.shuffle(shuffled)
            if not has_test and shuffled:
                split_map[shuffled.pop(0)] = "test"
                has_test = True
            if not has_val and shuffled:
                split_map[shuffled.pop(0)] = "val"
                has_val = True
            if not has_train and shuffled:
                split_map[shuffled.pop(0)] = "train"
                has_train = True
            if shuffled:
                extra = _assign_grouped_splits(
                    shuffled,
                    val_ratio=val_ratio if val_ratio > 0 else 0.0,
                    test_ratio=test_ratio if test_ratio > 0 else 0.0,
                    seed=seed + cls_idx * 31,
                )
                split_map.update(extra)
        else:
            extra = _assign_grouped_splits(
                free_pieces,
                val_ratio=0.0 if (has_val and val_ratio == 0) else val_ratio,
                test_ratio=0.0 if (has_test and test_ratio == 0) else test_ratio,
                seed=seed + cls_idx * 31,
            )
            split_map.update(extra)

    records: List[Dict[str, Any]] = []
    for audio_file, raw_cls, piece_id, labels, _ in items:
        records.append(
            make_record(
                clip_id=f"{source_dataset}_{raw_cls}_{audio_file.stem}",
                source_dataset=source_dataset,
                piece_id=piece_id,
                split=split_map[piece_id],
                audio_path=str(audio_file),
                sr=_probe_sample_rate(str(audio_file), default_sr=44100),
                labels=labels,
                label_mask=[1] * NUM_CLASSES,
                frame_events=None,
            )
        )
    return records


def _parse_labels_field(raw: Any) -> Tuple[List[int], List[int]]:
    """Parses label specs from gold_wuxia_eval (list of names, binary vector, or comma-separated string)."""
    label_mask = [1] * NUM_CLASSES
    if raw is None:
        return [0] * NUM_CLASSES, label_mask

    if isinstance(raw, list) and len(raw) == NUM_CLASSES and all(isinstance(v, (int, float, bool)) for v in raw):
        return [int(bool(v)) for v in raw], label_mask

    if isinstance(raw, str):
        names = [x.strip() for x in re.split(r"[,;]", raw) if x.strip()]
    elif isinstance(raw, Iterable):
        names = [str(x).strip() for x in raw if str(x).strip()]
    else:
        names = []

    labels = [0] * NUM_CLASSES
    for name in names:
        canonical = normalize_class_name(name)
        if canonical is not None:
            labels[CLASS_TO_IDX[canonical]] = 1
    return labels, label_mask


def load_gold_wuxia_eval(gold_dir: str = "data/gold_wuxia_eval") -> List[Dict[str, Any]]:
    """
    Strictly read-only loader for manually annotated anchor clips from
    Come Drink with Me, Dragon Inn, and A Touch of Zen.

    Every returned record is locked to source_dataset='gold_wuxia_eval' and split='test'.
    Supports annotations.jsonl, annotations.json, or annotations.csv.
    """
    root = Path(gold_dir)
    if not root.exists():
        return []

    raw_rows: List[Dict[str, Any]] = []
    jsonl_file = root / "annotations.jsonl"
    json_file = root / "annotations.json"
    csv_file = root / "annotations.csv"

    if jsonl_file.exists():
        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))
    elif json_file.exists():
        with open(json_file, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, list):
            raw_rows.extend(loaded)
        elif isinstance(loaded, dict) and "clips" in loaded:
            raw_rows.extend(loaded["clips"])
    elif csv_file.exists():
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                events_val = row.get("frame_events")
                parsed_events = json.loads(events_val) if events_val else None
                raw_rows.append({
                    **row,
                    "frame_events": parsed_events,
                })
    else:
        return []

    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        rel_path = str(row.get("audio_path") or row.get("file") or row.get("filename") or "").strip()
        if not rel_path:
            continue
        p = Path(rel_path)
        full_path = p if p.is_absolute() else (root / p)
        clip_id = str(row.get("clip_id") or f"gold_wuxia_{full_path.stem}_{idx:03d}")
        film = str(row.get("film") or row.get("piece_id") or _strip_slice_suffix(full_path.stem))
        piece_id = f"gold_wuxia_{_strip_excerpt_suffix(film)}"

        labels_raw = row.get("labels", row.get("instruments"))
        labels, default_mask = _parse_labels_field(labels_raw)
        mask_raw = row.get("label_mask")
        label_mask = [int(bool(x)) for x in mask_raw] if (isinstance(mask_raw, list) and len(mask_raw) == NUM_CLASSES) else default_mask

        frame_events = row.get("frame_events")
        if isinstance(frame_events, list):
            norm_events: List[Dict[str, Any]] = []
            for ev in frame_events:
                cls_raw = ev.get("class") or ev.get("instrument") or ""
                cls_name = normalize_class_name(str(cls_raw))
                if cls_name is None:
                    continue
                idx_c = CLASS_TO_IDX[cls_name]
                labels[idx_c] = 1
                norm_events.append({
                    "class": cls_name,
                    "class_idx": idx_c,
                    "start_sec": float(ev.get("start_sec", ev.get("start_time", 0.0))),
                    "end_sec": float(ev.get("end_sec", ev.get("end_time", 0.0))),
                })
            frame_events = norm_events
        else:
            frame_events = None

        sr = int(row.get("sr") or _probe_sample_rate(str(full_path), default_sr=24000))
        records.append(
            make_record(
                clip_id=clip_id,
                source_dataset="gold_wuxia_eval",
                piece_id=piece_id,
                split="test",  # Strictly read-only evaluation split
                audio_path=str(full_path),
                sr=sr,
                labels=labels,
                label_mask=label_mask,
                frame_events=frame_events,
            )
        )
    return records


def verify_no_piece_leakage(records: Sequence[Mapping[str, Any]]) -> None:
    """
    Verifies that no piece_id appears in more than one split among train/val/test.
    gold_wuxia_eval records are always strictly locked to split='test'.
    Raises ValueError on any detected leakage.
    """
    for rec in records:
        if rec.get("source_dataset") == "gold_wuxia_eval" and rec.get("split") != "test":
            raise ValueError(
                f"gold_wuxia_eval record '{rec.get('clip_id')}' must be in 'test' split, got '{rec.get('split')}'."
            )

    split_pieces: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for rec in records:
        if rec.get("source_dataset") == "gold_wuxia_eval":
            continue
        split = str(rec["split"])
        split_pieces[split].add(str(rec["piece_id"]))

    overlaps: List[str] = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = sorted(split_pieces[a] & split_pieces[b])
        if shared:
            overlaps.append(f"{a}<->{b}: {shared[:10]}")

    if overlaps:
        raise ValueError("Piece-level data leakage detected across splits: " + "; ".join(overlaps))


def compute_manifest_version_hash(records: Sequence[Mapping[str, Any]]) -> str:
    """Computes a deterministic SHA-256 hash identifying the manifest contents & splits."""
    h = hashlib.sha256()
    canonical = sorted(
        (
            str(r["clip_id"]),
            str(r["source_dataset"]),
            str(r["piece_id"]),
            str(r["split"]),
            str(r["audio_path"]),
            tuple(int(x) for x in r["labels"]),
            tuple(int(x) for x in r["label_mask"]),
        )
        for r in records
    )
    h.update(json.dumps(canonical, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()[:16]


def save_manifest(
    records: Sequence[Mapping[str, Any]],
    jsonl_path: str,
    parquet_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Saves manifest records to JSONL and optionally Parquet, returning summary metadata."""
    verify_no_piece_leakage(records)
    version_hash = compute_manifest_version_hash(records)

    jp = Path(jsonl_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    with open(jp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(dict(rec)) + "\n")

    if parquet_path:
        if pd is None:
            raise ImportError("pandas and pyarrow are required to export Parquet manifests.")
        pp = Path(parquet_path)
        pp.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for rec in records:
            row = dict(rec)
            row["frame_events"] = json.dumps(rec["frame_events"]) if rec.get("frame_events") is not None else None
            rows.append(row)
        columns = ["clip_id", "source_dataset", "piece_id", "split", "audio_path", "sr", "labels", "label_mask", "frame_events"]
        df = pd.DataFrame(rows, columns=columns)
        df.to_parquet(str(pp), index=False)

    counts_by_split: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    counts_by_source: Dict[str, int] = {}
    for rec in records:
        counts_by_split[rec["split"]] = counts_by_split.get(rec["split"], 0) + 1
        src = str(rec["source_dataset"])
        counts_by_source[src] = counts_by_source.get(src, 0) + 1

    meta = {
        "version_hash": version_hash,
        "total_records": len(records),
        "classes": list(SED_CLASSES),
        "counts_by_split": counts_by_split,
        "counts_by_source": counts_by_source,
        "jsonl_path": str(jp),
        "parquet_path": str(parquet_path) if parquet_path else None,
    }
    meta_path = jp.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_manifest(path: str) -> List[Dict[str, Any]]:
    """Loads manifest records from JSONL or Parquet."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    if p.suffix.lower() == ".parquet":
        if pd is None:
            raise ImportError("pandas and pyarrow are required to read Parquet manifests.")
        df = pd.read_parquet(str(p))
        records: List[Dict[str, Any]] = []
        for row in df.to_dict(orient="records"):
            fe = row.get("frame_events")
            if isinstance(fe, str) and fe:
                fe_parsed = json.loads(fe)
            else:
                fe_parsed = None
            records.append(
                make_record(
                    clip_id=row["clip_id"],
                    source_dataset=row["source_dataset"],
                    piece_id=row["piece_id"],
                    split=row["split"],
                    audio_path=row["audio_path"],
                    sr=int(row["sr"]),
                    labels=list(row["labels"]),
                    label_mask=list(row["label_mask"]),
                    frame_events=fe_parsed,
                )
            )
        return records

    records = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records.append(
                make_record(
                    clip_id=row["clip_id"],
                    source_dataset=row["source_dataset"],
                    piece_id=row["piece_id"],
                    split=row["split"],
                    audio_path=row["audio_path"],
                    sr=int(row["sr"]),
                    labels=row["labels"],
                    label_mask=row.get("label_mask"),
                    frame_events=row.get("frame_events"),
                )
            )
    return records


def build_unified_manifest(
    chmusic_dir: Optional[str] = None,
    chmusic_map: str = "chmusic_class_map.hjson",
    chmusic_val_tracks: Sequence[int] = (4,),
    chmusic_test_tracks: Sequence[int] = (5,),
    openmic_dir: Optional[str] = None,
    train_dir: Optional[str] = None,
    gold_wuxia_dir: Optional[str] = None,
    output_jsonl: str = "data/manifests/unified_manifest.jsonl",
    output_parquet: Optional[str] = "data/manifests/unified_manifest.parquet",
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Ingests all available datasets into a single leakage-free manifest."""
    records: List[Dict[str, Any]] = []

    if chmusic_dir and os.path.exists(chmusic_dir):
        ch_recs = ingest_chmusic(
            chmusic_dir=chmusic_dir,
            map_path=chmusic_map,
            val_tracks=chmusic_val_tracks,
            test_tracks=chmusic_test_tracks,
        )
        records.extend(ch_recs)
        print(f"[build_manifest] ChMusic: {len(ch_recs)} records from {chmusic_dir}")
    elif chmusic_dir:
        print(f"[build_manifest] Skipping missing ChMusic dir: {chmusic_dir}")

    if openmic_dir and os.path.exists(openmic_dir):
        om_recs = ingest_openmic2018(openmic_dir=openmic_dir, seed=seed, require_audio=True)
        records.extend(om_recs)
        print(f"[build_manifest] OpenMIC-2018: {len(om_recs)} records from {openmic_dir}")
    elif openmic_dir:
        print(f"[build_manifest] Skipping missing OpenMIC-2018 dir: {openmic_dir}")

    if train_dir and os.path.exists(train_dir):
        folder_recs = ingest_folder_dataset(train_dir=train_dir, source_dataset="local_folder", seed=seed)
        records.extend(folder_recs)
        print(f"[build_manifest] Local folder: {len(folder_recs)} records from {train_dir}")
    elif train_dir:
        print(f"[build_manifest] Skipping missing local train dir: {train_dir}")

    if gold_wuxia_dir and os.path.exists(gold_wuxia_dir):
        gold_recs = load_gold_wuxia_eval(gold_dir=gold_wuxia_dir)
        records.extend(gold_recs)
        print(f"[build_manifest] gold_wuxia_eval (read-only test): {len(gold_recs)} records from {gold_wuxia_dir}")
    elif gold_wuxia_dir:
        print(f"[build_manifest] Skipping missing gold_wuxia_eval dir: {gold_wuxia_dir}")

    meta = save_manifest(records, jsonl_path=output_jsonl, parquet_path=output_parquet)
    print(
        f"[build_manifest] Saved {meta['total_records']} records "
        f"(hash={meta['version_hash']}, splits={meta['counts_by_split']}) -> {output_jsonl}"
    )
    return records, meta


def _load_sed_config(config_path: str) -> Dict[str, Any]:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return dict(cfg.get("sed", {}))
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified leakage-free SED manifest (JSONL + Parquet)")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--chmusic-dir", type=str, default=None, help="Path to raw ChMusic Musics/ directory")
    parser.add_argument("--chmusic-map", type=str, default=None, help="Path to chmusic_class_map.hjson")
    parser.add_argument("--chmusic-val-tracks", type=int, nargs="*", default=None, help="ChMusic track numbers for val split")
    parser.add_argument("--chmusic-test-tracks", type=int, nargs="*", default=None, help="ChMusic track numbers for test split")
    parser.add_argument("--openmic-dir", type=str, default=None, help="Path to OpenMIC-2018 dataset root")
    parser.add_argument("--train-dir", type=str, default=None, help="Path to local class-folder dataset (data/train)")
    parser.add_argument("--gold-dir", type=str, default=None, help="Path to read-only gold_wuxia_eval directory")
    parser.add_argument("--output-jsonl", type=str, default=None, help="Output JSONL manifest path")
    parser.add_argument("--output-parquet", type=str, default=None, help="Output Parquet manifest path")
    parser.add_argument("--no-parquet", action="store_true", help="Skip Parquet export")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for grouped splits")
    args = parser.parse_args()

    sed_cfg = _load_sed_config(args.config)
    man_cfg = sed_cfg.get("manifest", {})

    chmusic_dir = args.chmusic_dir if args.chmusic_dir is not None else man_cfg.get("chmusic_dir", "data/raw/ChMusic/Musics")
    chmusic_map = args.chmusic_map or man_cfg.get("chmusic_map", "chmusic_class_map.hjson")
    val_tracks = args.chmusic_val_tracks if args.chmusic_val_tracks is not None else man_cfg.get("chmusic_val_tracks", [4])
    test_tracks = args.chmusic_test_tracks if args.chmusic_test_tracks is not None else man_cfg.get("chmusic_test_tracks", [5])
    openmic_dir = args.openmic_dir if args.openmic_dir is not None else man_cfg.get("openmic_dir", "data/openmic-2018")
    train_dir = args.train_dir if args.train_dir is not None else man_cfg.get("train_dir", "data/train")
    gold_dir = args.gold_dir if args.gold_dir is not None else man_cfg.get("gold_wuxia_dir", "data/gold_wuxia_eval")
    output_jsonl = args.output_jsonl or man_cfg.get("manifest_path", "data/manifests/unified_manifest.jsonl")
    output_parquet = None if args.no_parquet else (args.output_parquet or man_cfg.get("parquet_path", "data/manifests/unified_manifest.parquet"))

    build_unified_manifest(
        chmusic_dir=chmusic_dir,
        chmusic_map=chmusic_map,
        chmusic_val_tracks=val_tracks,
        chmusic_test_tracks=test_tracks,
        openmic_dir=openmic_dir,
        train_dir=train_dir,
        gold_wuxia_dir=gold_dir,
        output_jsonl=output_jsonl,
        output_parquet=output_parquet,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

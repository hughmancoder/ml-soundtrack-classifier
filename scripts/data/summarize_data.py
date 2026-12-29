import glob
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
import yaml

AUDIO_EXTENSIONS = ("*.wav", "*.flac", "*.mp3", "*.ogg", "*.m4a")
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS + ("*.mp4", "*.m4v", "*.mov", "*.mkv", "*.avi", "*.webm")
ANNOTATION_EXTENSIONS = ("*.json", "*.jsonl", "*.csv", "*.tsv", "*.txt")


def load_config(config_path: str = "config/config.yaml") -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def format_time(seconds: float) -> str:
    """Formats duration into HH:MM:SS or MM:SS string."""
    total_sec = int(round(seconds))
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    sec = total_sec % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def _format_size_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return total


def _count_files(path: Path, extensions: tuple[str, ...]) -> List[Path]:
    if not path.exists():
        return []
    found: List[Path] = []
    exts_lower = {e.lstrip("*").lower() for e in extensions}
    for root, _, files in os.walk(path):
        for fn in files:
            if fn.startswith("."):
                continue
            if Path(fn).suffix.lower() in exts_lower:
                found.append(Path(root) / fn)
    return sorted(found)


def summarize_local_train(data_dir: str, silence_threshold: float = 0.005, output_dir: str = "data") -> None:
    """Summarizes local class-folder training audio in data/train/."""
    print("\n" + "=" * 78)
    print(f"SECTION 1 — LOCAL TRAINING AUDIO ({data_dir})")
    print("=" * 78)

    if not os.path.exists(data_dir):
        print(f"[!] Data directory '{data_dir}' does not exist.")
        return

    config = load_config()
    cfg_labels = config.get("train_labels", [])
    dir_classes = [
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith(".")
    ]

    # Preserve train_labels order, append any additional discovered directories
    classes = [c for c in cfg_labels if c in dir_classes]
    for c in sorted(dir_classes):
        if c not in classes:
            classes.append(c)

    total_files = 0
    total_duration_sec = 0.0
    total_silent = 0
    silent_paths = []

    print(f"{'Instrument Class':<18} | {'Total Files':<11} | {'Duration (s)':<14} | {'Time (m:s)':<10} | {'Silent Files':<10}")
    print("-" * 78)

    for cls in classes:
        cls_dir = os.path.join(data_dir, cls)
        files: List[str] = []
        for ext in ("*.wav", "*.flac", "*.mp3", "*.ogg"):
            files.extend(glob.glob(os.path.join(cls_dir, ext)))
        files.sort()

        class_total = len(files)
        class_duration = 0.0
        class_silent = 0

        for f in files:
            try:
                info = sf.info(f)
                class_duration += info.duration

                audio, _ = sf.read(f, dtype="float32", always_2d=False)
                rms_energy = np.sqrt(np.mean(audio**2))
                if rms_energy < silence_threshold:
                    class_silent += 1
                    silent_paths.append(f)
            except Exception as e:
                print(f"Error reading file {f}: {e}")

        total_files += class_total
        total_duration_sec += class_duration
        total_silent += class_silent

        print(
            f"{cls:<18} | {class_total:<11} | {class_duration:.1f}s{'':<1}"
            f"{'':<{max(0, 13 - len(f'{class_duration:.1f}s'))}}| {format_time(class_duration):<10} | {class_silent:<10}"
        )

    print("-" * 78)
    total_sec_str = f"{total_duration_sec:.1f}s"
    total_time_str = format_time(total_duration_sec)
    print(f"{'TOTAL':<18} | {total_files:<11} | {total_sec_str:<14} | {total_time_str:<10} | {total_silent:<10}")
    print("=" * 78)

    total_hrs = total_duration_sec / 3600.0
    print(f"[+] Total local audio: {total_files} files, {total_duration_sec:.2f}s (~{total_hrs:.2f} hrs / {total_time_str})")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "silent_clips.txt")
    with open(output_path, "w", encoding="utf-8") as out:
        out.write(f"# Silent clips (RMS < {silence_threshold})\n")
        out.write(f"# Total: {total_silent} / {total_files}\n")
        out.write(f"# Dataset Total Duration: {total_duration_sec:.2f}s ({total_time_str})\n\n")
        for path in sorted(silent_paths):
            out.write(path + "\n")

    print(f"[+] Silent clips report written to: {output_path}")
    if total_silent > 0:
        print(f"[!] Warning: Found {total_silent} silent or near-silent files.")
    else:
        print("[+] No silent files detected in data/train/.")


def summarize_additional_datasets(config: dict) -> None:
    """Summarizes OpenMIC-2018, raw ChMusic, gold_wuxia_eval, and inference clips."""
    sed_manifest_cfg = config.get("sed", {}).get("manifest", {})
    openmic_dir = Path(sed_manifest_cfg.get("openmic_dir", "data/openmic-2018"))
    chmusic_dir = Path(sed_manifest_cfg.get("chmusic_dir", "data/raw/ChMusic/Musics"))
    gold_dir = Path(sed_manifest_cfg.get("gold_wuxia_dir", "data/gold_wuxia_eval"))
    inference_dir = Path("data/inference")

    print("\n" + "=" * 78)
    print("SECTION 2 — ADDITIONAL DATASETS & INFERENCE CLIPS")
    print("=" * 78)

    # OpenMIC-2018
    summary_json = openmic_dir / "subset_summary.json"
    if summary_json.exists():
        with open(summary_json, "r", encoding="utf-8") as f:
            om = json.load(f)
        n_total = int(om.get("extracted_clips", 0))
        n_train = int(om.get("train_clips", 0))
        n_test = int(om.get("test_clips", 0))
        size_mb = om.get("audio_size_mb")
        size_str = f"{size_mb:.2f} MB" if isinstance(size_mb, (int, float)) else _format_size_mb(_dir_size_bytes(openmic_dir / "audio"))
        est_dur = n_total * 10.0
        print(f"OpenMIC-2018 ({openmic_dir}):")
        print(f"  Clips: {n_total} ({n_train} train / {n_test} test) | Est. duration: {format_time(est_dur)} ({est_dur:.0f}s) | Size: {size_str}")
        if om.get("train_positives"):
            tp = ", ".join(f"{k}: {v}" for k, v in om["train_positives"].items())
            print(f"  Train positives: {tp}")
        if om.get("test_positives"):
            vp = ", ".join(f"{k}: {v}" for k, v in om["test_positives"].items())
            print(f"  Test positives : {vp}")
    elif openmic_dir.exists():
        audio_files = _count_files(openmic_dir / "audio", AUDIO_EXTENSIONS)
        size_str = _format_size_mb(_dir_size_bytes(openmic_dir))
        print(f"OpenMIC-2018 ({openmic_dir}): {len(audio_files)} audio files | Size: {size_str}")
    else:
        print(f"OpenMIC-2018 ({openmic_dir}): not present (run `make download-openmic`)")

    # Raw ChMusic
    if chmusic_dir.exists():
        cm_files = _count_files(chmusic_dir, AUDIO_EXTENSIONS)
        print(f"Raw ChMusic ({chmusic_dir}): {len(cm_files)} audio files | Size: {_format_size_mb(_dir_size_bytes(chmusic_dir))}")
    else:
        print(f"Raw ChMusic ({chmusic_dir}): not present (local_folder in data/train/ used instead)")

    # Gold Wuxia Evaluation Set (read-only anchor set)
    if gold_dir.exists():
        gold_audio = _count_files(gold_dir, AUDIO_EXTENSIONS)
        gold_ann = _count_files(gold_dir, ANNOTATION_EXTENSIONS)
        print(f"Gold Wuxia Eval ({gold_dir}): {len(gold_audio)} audio clips, {len(gold_ann)} annotation files")
        if len(gold_audio) == 0:
            print("  Note: Strictly read-only holdout. Add 20-30 hand-annotated cues from focus films to verify real optical-track generalization.")
    else:
        print(f"Gold Wuxia Eval ({gold_dir}): not present (add 20-30 read-only annotated film cues here)")

    # Inference movie/audio clips
    if inference_dir.exists():
        inf_files = _count_files(inference_dir, MEDIA_EXTENSIONS)
        print(f"Inference Clips ({inference_dir}): {len(inf_files)} file(s)")
        for fp in inf_files:
            try:
                sz = _format_size_mb(fp.stat().st_size)
            except OSError:
                sz = "n/a"
            print(f"  - {fp.name} ({sz})")
    else:
        print(f"Inference Clips ({inference_dir}): not present")


def summarize_unified_manifest(config: dict) -> None:
    """Summarizes the unified leakage-free SED manifest and 11-class counts."""
    sed_manifest_cfg = config.get("sed", {}).get("manifest", {})
    jsonl_path = Path(sed_manifest_cfg.get("manifest_path", "data/manifests/unified_manifest.jsonl"))
    meta_path = jsonl_path.with_suffix(".meta.json")

    print("\n" + "=" * 78)
    print(f"SECTION 3 — UNIFIED SED MANIFEST ({jsonl_path})")
    print("=" * 78)

    if not jsonl_path.exists():
        print(f"[!] Manifest not found at {jsonl_path}. Run `make build-manifest`.")
        return

    meta: dict = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    records: List[dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    classes = list(meta.get("classes") or config.get("sed", {}).get("classes", []))
    version_hash = meta.get("version_hash", "unknown")
    split_counts: Dict[str, int] = {}
    source_counts: Dict[str, int] = {}
    for rec in records:
        sp = str(rec.get("split", "unknown"))
        src = str(rec.get("source_dataset", "unknown"))
        split_counts[sp] = split_counts.get(sp, 0) + 1
        source_counts[src] = source_counts.get(src, 0) + 1

    print(f"Version Hash : {version_hash} | Total Records: {len(records)}")
    print("Splits       : " + " | ".join(f"{k}: {split_counts[k]}" for k in ("train", "val", "test") if k in split_counts))
    print("Sources      : " + " | ".join(f"{k}: {v}" for k, v in sorted(source_counts.items())))

    if not classes:
        return

    pos_by_split = {sp: [0] * len(classes) for sp in ("train", "val", "test")}
    masked_counts = [0] * len(classes)
    for rec in records:
        sp = str(rec.get("split", ""))
        labels = rec.get("labels", [])
        mask = rec.get("label_mask", [])
        for i in range(min(len(classes), len(labels), len(mask))):
            if int(mask[i]) == 0:
                masked_counts[i] += 1
            elif int(labels[i]) == 1 and sp in pos_by_split:
                pos_by_split[sp][i] += 1

    print("-" * 78)
    print(f"{'SED Class':<14} | {'Train+':>7} | {'Val+':>6} | {'Test+':>6} | {'Total+':>7} | {'Masked/Unlabeled':>16}")
    print("-" * 78)
    for i, cls in enumerate(classes):
        tr = pos_by_split["train"][i]
        va = pos_by_split["val"][i]
        te = pos_by_split["test"][i]
        tot = tr + va + te
        print(f"{cls:<14} | {tr:>7} | {va:>6} | {te:>6} | {tot:>7} | {masked_counts[i]:>16}")
    print("-" * 78)


def _load_openmic_manifest_splits(config: dict) -> Dict[str, int]:
    """Counts openmic2018 train/val/test splits from the unified manifest."""
    jsonl_path = Path(config.get("sed", {}).get("manifest", {}).get("manifest_path", "data/manifests/unified_manifest.jsonl"))
    counts = {"train": 0, "val": 0, "test": 0}
    if not jsonl_path.exists():
        return counts
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if str(rec.get("source_dataset", "")).startswith("openmic"):
                sp = str(rec.get("split", ""))
                if sp in counts:
                    counts[sp] += 1
    return counts


def _load_stage2_eval_metrics(reports_dir: Path = Path("reports/sed")) -> Dict[str, Dict[str, object]]:
    """Loads held-out Stage 2 joint test metrics keyed by checkpoint basename."""
    metrics: Dict[str, Dict[str, object]] = {}
    if not reports_dir.exists():
        return metrics
    for rp in sorted(reports_dir.glob("eval_s2_*.json")):
        try:
            with open(rp, "r", encoding="utf-8") as f:
                data = json.load(f)
            ckpt_name = os.path.basename(str(data.get("checkpoint", "")))
            if not ckpt_name:
                continue
            ov = data.get("overall", {})
            ps = data.get("event_psds", {})
            metrics[ckpt_name] = {
                "mAP": ov.get("mAP"),
                "macro_f1": ov.get("macro_f1"),
                "psds2": ps.get("psds2"),
                "num_samples": ov.get("num_samples"),
                "report": rp.name,
            }
        except Exception:
            continue
    return metrics


def summarize_artifacts(config: dict) -> None:
    """Summarizes synthetic mixtures, joint Stage 2 pool, embedding caches, and trained checkpoints."""
    sed_cfg = config.get("sed", {})
    mix_dir = Path(sed_cfg.get("mixer", {}).get("output_dir", "data/mixtures"))
    mix_manifest = mix_dir / "mixtures_manifest.json"
    openmic_summary = Path(sed_cfg.get("manifest", {}).get("openmic_dir", "data/openmic-2018")) / "subset_summary.json"
    cache_dir = Path(sed_cfg.get("embeddings", {}).get("cache_dir", "data/cache/embeddings"))
    models_dir = Path(config.get("paths", {}).get("models_dir", "models"))

    print("\n" + "=" * 96)
    print("SECTION 4 — SYNTHETIC MIXTURES, JOINT STAGE 2 POOL & TRAINED MODELS")
    print("=" * 96)

    # Synthetic mixtures
    if mix_manifest.exists():
        with open(mix_manifest, "r", encoding="utf-8") as f:
            mm = json.load(f)
        counts = {k: int(mm.get("counts", {}).get(k, 0)) for k in ("train", "val", "test")}
        total_mix = sum(counts.values())
        dur_sec = float(mm.get("duration_sec", 10.0))
        total_dur = total_mix * dur_sec
        shards = mm.get("shards", {})
        shard_str = ", ".join(f"{k}: {len(shards.get(k, []))}" for k in ("train", "val", "test"))
        split_str = " / ".join(f"{k}: {counts[k]}" for k in ("train", "val", "test"))
        print(f"Synthetic Mixtures ({mix_manifest}):")
        print(f"  Total: {total_mix} clips ({split_str}) | Duration: {format_time(total_dur)} ({dur_sec:.0f}s @ {mm.get('sr', 24000)} Hz / {mm.get('fps', 75)} Hz)")
        print(f"  Shards: {shard_str} | Hash: {mm.get('dataset_version_hash', 'unknown')}")

        # Joint Stage 2 Pool (Synthetic Mixtures + OpenMIC-2018)
        if openmic_summary.exists():
            om_splits = _load_openmic_manifest_splits(config)
            if sum(om_splits.values()) == 0:
                with open(openmic_summary, "r", encoding="utf-8") as f:
                    om_meta = json.load(f)
                om_tr_total = int(om_meta.get("train_clips", 0))
                om_val = int(round(0.15 * om_tr_total))
                om_splits = {"train": om_tr_total - om_val, "val": om_val, "test": int(om_meta.get("test_clips", 0))}
            joint = {k: counts[k] + om_splits[k] for k in ("train", "val", "test")}
            joint_total = sum(joint.values())
            joint_dur = joint_total * dur_sec
            joint_str = " / ".join(f"{k}: {joint[k]}" for k in ("train", "val", "test"))
            print(f"Joint Stage 2 Pool (Synthetic Mixtures + OpenMIC-2018):")
            print(f"  Total: {joint_total} clips ({joint_str}) | Est. duration: {format_time(joint_dur)}")
    else:
        print(f"Synthetic Mixtures ({mix_manifest}): not built yet (run `make build-mixtures`)")

    # Embedding caches
    if cache_dir.exists():
        manifests = sorted(cache_dir.glob("**/cache_manifest.json"))
        if manifests:
            sz = _format_size_mb(_dir_size_bytes(cache_dir))
            print(f"Embedding Caches ({cache_dir}): {len(manifests)} cache(s) | Disk: {sz}")
        else:
            print(f"Embedding Caches ({cache_dir}): empty / cleaned")
    else:
        print(f"Embedding Caches ({cache_dir}): not present")

    # Trained checkpoints + held-out Stage 2 test metrics
    s2_test = _load_stage2_eval_metrics()
    pt_files = sorted(models_dir.glob("*.pt")) if models_dir.exists() else []
    print(f"Trained Models ({models_dir}): {len(pt_files)} checkpoint(s)")
    if pt_files:
        torch_mod = None
        try:
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("USE_TORCH", "1")
            import torch as torch_mod  # lazy import to keep --train-only fast
        except Exception:
            torch_mod = None

        ckpt_rows: List[dict] = []
        sig_to_test: Dict[tuple, Dict[str, object]] = {}
        for p in pt_files:
            row = {
                "name": p.name,
                "size": _format_size_mb(p.stat().st_size),
                "backbone": "-",
                "val": "-",
                "sig": None,
                "tuned": False,
            }
            if torch_mod is not None:
                try:
                    ck = torch_mod.load(str(p), map_location="cpu", weights_only=False)
                    if isinstance(ck, dict):
                        mert_id = ck.get("mert_model_id") or ""
                        short_mert = mert_id.split("/")[-1] if mert_id else "unknown"
                        mcfg = ck.get("model_config") or {}
                        use_lw = mcfg.get("use_layer_weights")
                        if use_lw is not None:
                            layer_mode = "all_layers" if use_lw else "last_layer"
                            row["backbone"] = f"{short_mert} ({layer_mode})"
                        elif mert_id:
                            row["backbone"] = short_mert
                        bm = ck.get("best_metrics") or {}
                        if "mAP" in bm or "macro_f1" in bm:
                            m_ap = f"{bm['mAP']:.4f}" if isinstance(bm.get("mAP"), (int, float)) else "n/a"
                            m_f1 = f"{bm['macro_f1']:.4f}" if isinstance(bm.get("macro_f1"), (int, float)) else "n/a"
                            row["val"] = f"{m_ap} / {m_f1}"
                        row["tuned"] = bool(ck.get("tuned_thresholds"))
                        if row["tuned"]:
                            row["val"] += " *"
                        sig = (mert_id, use_lw, round(float(bm["mAP"]), 6)) if isinstance(bm.get("mAP"), (int, float)) else None
                        row["sig"] = sig
                        if sig and p.name in s2_test:
                            sig_to_test[sig] = s2_test[p.name]
                except Exception:
                    row["backbone"] = "(metadata unreadable)"
            ckpt_rows.append(row)

        print("-" * 96)
        print(f"{'Checkpoint':<32} | {'Size':>8} | {'Backbone / Mode':<28} | {'Val mAP / F1':<15} | {'Test mAP / F1 / PSDS-2'}")
        print("-" * 96)
        for row in ckpt_rows:
            tinfo = s2_test.get(row["name"]) or (sig_to_test.get(row["sig"]) if row["sig"] else None)
            if tinfo and isinstance(tinfo.get("mAP"), (int, float)):
                t_map = f"{tinfo['mAP']:.4f}"
                t_f1 = f"{tinfo['macro_f1']:.4f}" if isinstance(tinfo.get("macro_f1"), (int, float)) else "n/a"
                t_psds2 = f"{tinfo['psds2']:.4f}" if isinstance(tinfo.get("psds2"), (int, float)) else "n/a"
                test_str = f"{t_map} / {t_f1} / {t_psds2}"
            else:
                test_str = "-"
            print(f"{row['name']:<32} | {row['size']:>8} | {row['backbone']:<28} | {row['val']:<15} | {test_str}")
        print("-" * 96)
        print("  (* includes validation-tuned per-class hysteresis thresholds; Test from reports/sed/eval_s2_*.json, n=184)")
    print("=" * 96)


def summarize_data(
    data_dir: str,
    silence_threshold: float = 0.005,
    output_dir: str = "data",
    train_only: bool = False,
) -> None:
    """Summarizes data/train/ and (unless train_only=True) the entire SED dataset workspace."""
    config = load_config()
    summarize_local_train(data_dir, silence_threshold=silence_threshold, output_dir=output_dir)
    if not train_only:
        summarize_additional_datasets(config)
        summarize_unified_manifest(config)
        summarize_artifacts(config)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Summarize the full soundtrack classifier dataset, manifest, and checkpoints.")
    parser.add_argument("--data_dir", type=str, default="data/train", help="Path to the local training audio directory.")
    parser.add_argument("--threshold", type=float, default=0.005, help="RMS threshold below which a file is considered silent.")
    parser.add_argument("--train-only", action="store_true", help="Only summarize data/train/ (skip OpenMIC, manifest, mixtures, and models).")
    args = parser.parse_args()

    if args.data_dir == "data/train" and os.path.exists("config/config.yaml"):
        cfg = load_config()
        if "paths" in cfg and "data_dir" in cfg["paths"]:
            args.data_dir = cfg["paths"]["data_dir"]

    summarize_data(args.data_dir, silence_threshold=args.threshold, train_only=args.train_only)

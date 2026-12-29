#!/usr/bin/env python3
"""
Unified End-to-End CLI for the Four-Stage Cached-Embedding SED Pipeline.

Mirrors `scripts/cli/ast_pipeline.py` and `scripts/cli/rnn_pipeline.py`,
delegating all heavy logic to reusable library modules under `src/`.

Phases:
  manifest  - Phase 1: Build leakage-free unified manifest (JSONL + Parquet)
  mix       - Phase 2: Generate 10s degraded polyphonic mixtures (24 kHz / 75 Hz)
  separate  - Phase 3a (Stage 0): BandIt (DnR) music-stem isolation + MX blend
  embed     - Phase 3b (Stage 1): Extract & cache multi-layer MERT/CultureMERT + BEATs embeddings
  train     - Phase 4a (Stage 1 train): Frozen-backbone DualResolutionFusionSED (MPS FP32)
  lora      - Phase 4b (Stage 2 train): Optional LoRA fine-tuning on MERT attention projections
  eval      - Phase 5: Evaluate mAP, Macro-F1, high-risk confusions, and PSDS-1/2
  score     - Run end-to-end inference on an audio/video file and export JSON/CSV
  all       - Run manifest -> mix -> embed -> train -> eval (plus score if --input given)
"""
from __future__ import annotations

import os

# Prevent macOS transformers -> TensorFlow/Keras + pyarrow SIGABRT crash after torch import
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure src/ is importable when run directly as `python3 scripts/cli/sed_pipeline.py`
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import yaml  # noqa: E402


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _print_events_table(events: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 72)
    print(f"{'Start (s)':<12}{'End (s)':<12}{'Duration':<12}{'Instrument':<18}{'Confidence'}")
    print("-" * 72)
    for ev in events[:40]:
        print(
            f"{ev['start_time']:<12.2f}{ev['end_time']:<12.2f}{ev['duration']:<12.2f}"
            f"{ev['instrument']:<18}{ev['confidence']:.4f}"
        )
    if len(events) > 40:
        print(f"... [{len(events) - 40} more events]")
    print("=" * 72)


def run_phase(phase: str, args: argparse.Namespace, cfg: Dict[str, Any]) -> None:
    sed_cfg = cfg.get("sed", {})
    man_cfg = sed_cfg.get("manifest", {})
    mix_cfg = sed_cfg.get("mixer", {})
    fx_cfg = sed_cfg.get("archival_fx", {})
    sep_cfg = sed_cfg.get("separation", {})
    emb_cfg = sed_cfg.get("embeddings", {})
    model_cfg = dict(sed_cfg.get("model", {}))
    train_cfg = dict(sed_cfg.get("training", {}))
    lora_cfg = dict(sed_cfg.get("lora", {}))
    post_cfg = dict(sed_cfg.get("postprocess", {}))
    eval_cfg = dict(sed_cfg.get("eval", {}))

    cache_dir = emb_cfg.get("cache_dir", "data/cache/embeddings")
    mix_dir = mix_cfg.get("output_dir", "data/mixtures")
    mix_manifest = os.path.join(mix_dir, "mixtures_manifest.json")
    manifest_jsonl = man_cfg.get("manifest_path", "data/manifests/unified_manifest.jsonl")
    manifest_parquet = man_cfg.get("parquet_path", "data/manifests/unified_manifest.parquet")
    ckpt_path = args.checkpoint or train_cfg.get("checkpoint_path", "models/fusion_sed_best.pt")
    mert_model = args.mert_model or emb_cfg.get("mert_model_id", "m-a-p/MERT-v1-95M")
    stem_mix_ratio = float(
        args.stem_mix_ratio if args.stem_mix_ratio is not None else sep_cfg.get("stem_mix_ratio", 0.85)
    )
    report_dir = eval_cfg.get("report_dir", "reports/sed")

    if args.dry_run:
        print(f"[DRY RUN] phase={phase} | mert={mert_model} | manifest={manifest_jsonl} | mix_dir={mix_dir} | cache_dir={cache_dir} | ckpt={ckpt_path} | stem_mix_ratio={stem_mix_ratio}")
        return

    if phase == "manifest":
        from data.build_manifest import build_unified_manifest

        build_unified_manifest(
            chmusic_dir=man_cfg.get("chmusic_dir", "data/raw/ChMusic/Musics"),
            chmusic_map=man_cfg.get("chmusic_map", "chmusic_class_map.hjson"),
            chmusic_val_tracks=man_cfg.get("chmusic_val_tracks", [4]),
            chmusic_test_tracks=man_cfg.get("chmusic_test_tracks", [5]),
            openmic_dir=man_cfg.get("openmic_dir", "data/openmic-2018"),
            train_dir=man_cfg.get("train_dir", "data/train"),
            gold_wuxia_dir=man_cfg.get("gold_wuxia_dir", "data/gold_wuxia_eval"),
            output_jsonl=manifest_jsonl,
            output_parquet=manifest_parquet,
        )

    elif phase == "mix":
        from data.archival_fx import ArchivalFXChain, ArchivalFXConfig
        from data.build_manifest import SED_CLASSES, load_manifest
        from data.mixer import PolyphonicCueMixer

        if not os.path.exists(manifest_jsonl):
            print(f"[sed_pipeline] Manifest not found at {manifest_jsonl}. Run `--phase manifest` first.")
            return
        records = load_manifest(manifest_jsonl)
        if not records:
            print(f"[sed_pipeline] Manifest {manifest_jsonl} is empty. Place datasets under data/ first.")
            return

        fx_chain = ArchivalFXChain(
            sr=int(mix_cfg.get("sample_rate", 24000)),
            config=ArchivalFXConfig.from_dict(fx_cfg),
        )
        mixer = PolyphonicCueMixer(
            sr=int(mix_cfg.get("sample_rate", 24000)),
            duration_sec=float(mix_cfg.get("duration_sec", 10.0)),
            fps=int(mix_cfg.get("fps", 75)),
            min_sources=int(mix_cfg.get("min_sources", 1)),
            max_sources=int(mix_cfg.get("max_sources", 4)),
            bg_noise_prob=float(mix_cfg.get("bg_noise_prob", 0.35)),
            loudness_jitter_db=tuple(mix_cfg.get("loudness_jitter_db", [-10.0, 4.0])),
            activity_rms_db=float(mix_cfg.get("activity_rms_db", -40.0)),
            fx_chain=fx_chain,
            class_names=sed_cfg.get("classes", SED_CLASSES),
        )
        mixer.generate_sharded_dataset(
            manifest_records=records,
            output_dir=mix_dir,
            num_train=args.num_train,
            num_val=args.num_val,
            num_test=args.num_test,
            shard_size=int(mix_cfg.get("shard_size", 256)),
            seed=int(mix_cfg.get("seed", 42)),
        )

    elif phase == "separate":
        from preprocess.separate_cass import BandItFilmSeparator

        if not args.input or not os.path.exists(args.input):
            print(f"[sed_pipeline] Error: valid --input audio path required for phase 'separate' (got: {args.input}).")
            sys.exit(1)
        sep = BandItFilmSeparator(
            backend=sep_cfg.get("backend", "bandit"),
            checkpoint_path=sep_cfg.get("checkpoint"),
            output_dir=sep_cfg.get("output_dir", "data/stems/bandit"),
            chunk_sec=float(sep_cfg.get("chunk_sec", 30.0)),
            overlap_sec=float(sep_cfg.get("overlap_sec", 2.0)),
            allow_fallback=args.allow_fallback,
        )
        res = sep.separate(args.input, stem_mix_ratio=stem_mix_ratio)
        print(json.dumps(res, indent=2))

    elif phase == "embed":
        from features.extract_embeddings import (
            BEATsExtractor,
            CachedEmbeddingExtractor,
            MERTMultiLayerExtractor,
        )

        if not os.path.exists(mix_manifest):
            print(f"[sed_pipeline] Mixtures manifest not found at {mix_manifest}. Run `--phase mix` first.")
            return
        use_beats = bool(emb_cfg.get("use_beats", True))
        beats_ckpt = emb_cfg.get("beats_checkpoint")
        if use_beats and (not beats_ckpt or not os.path.exists(str(beats_ckpt))):
            print("[sed_pipeline] Warning: BEATs checkpoint missing; disabling BEATs branch.")
            use_beats = False

        mert_ext = MERTMultiLayerExtractor(
            model_id=mert_model,
            device=emb_cfg.get("device", "mps"),
            fp16=bool(emb_cfg.get("fp16", False)),
            target_fps=int(mix_cfg.get("fps", 75)),
        )
        beats_ext = (
            BEATsExtractor(
                checkpoint_path=beats_ckpt,
                device=emb_cfg.get("device", "mps"),
                fp16=bool(emb_cfg.get("fp16", False)),
                target_fps=int(mix_cfg.get("fps", 75)),
            )
            if use_beats
            else None
        )
        cached = CachedEmbeddingExtractor(
            mert_extractor=mert_ext,
            beats_extractor=beats_ext,
            use_cqt_hpss=bool(emb_cfg.get("use_cqt_hpss", False)),
            target_fps=int(mix_cfg.get("fps", 75)),
            duration_sec=float(mix_cfg.get("duration_sec", 10.0)),
            batch_size=int(emb_cfg.get("batch_size", 8)),
            storage_dtype=emb_cfg.get("storage_dtype", "float16"),
        )
        cached.extract_from_mixtures_manifest(mix_manifest, output_dir=cache_dir)

    elif phase == "train":
        from data.build_manifest import SED_CLASSES
        from train_sed import _find_cache_manifest, train_sed_from_cache

        manifest_path = _find_cache_manifest(cache_dir)
        if manifest_path is None:
            print(f"[sed_pipeline] No cache_manifest.json found under {cache_dir}. Run `--phase embed` first.")
            return
        train_sed_from_cache(
            cache_manifest_paths=[manifest_path],
            model_config=model_cfg,
            training_config=train_cfg,
            class_names=list(sed_cfg.get("classes", SED_CLASSES)),
            device=emb_cfg.get("device", "mps"),
            checkpoint_path=ckpt_path,
            metrics_out=os.path.join(report_dir, "train_sed_metrics.json"),
        )

    elif phase == "lora":
        import torch
        from torch.utils.data import DataLoader
        from transformers import AutoModel

        from data.build_manifest import SED_CLASSES
        from features.extract_embeddings import resolve_mert_model_id
        from models.fusion_sed import DualResolutionFusionSED
        from train_lora import (
            MERTLoRASEDModel,
            MixtureWaveformDataset,
            inject_lora_adapters,
            train_lora_stage2,
        )

        if not os.path.exists(mix_manifest) or not os.path.exists(ckpt_path):
            print(f"[sed_pipeline] Need both {mix_manifest} and {ckpt_path} for LoRA fine-tuning.")
            return
        mert_id = resolve_mert_model_id(mert_model)
        backbone = AutoModel.from_pretrained(mert_id, trust_remote_code=True)
        backbone, _ = inject_lora_adapters(
            backbone,
            target_modules=lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "out_proj"]),
            r=int(lora_cfg.get("r", 8)),
            alpha=int(lora_cfg.get("alpha", 16)),
            dropout=float(lora_cfg.get("dropout", 0.1)),
        )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        head_cfg = dict(ckpt["model_config"])
        head_cfg["use_beats"] = False
        head_cfg["use_cqt_hpss"] = False
        sed_head = DualResolutionFusionSED(**head_cfg)
        sed_head.load_state_dict(ckpt["state_dict"], strict=False)

        with open(mix_manifest, "r", encoding="utf-8") as f:
            mix_meta = json.load(f)
        train_ds = MixtureWaveformDataset(mix_meta.get("shards", {}).get("train", []))
        val_ds = MixtureWaveformDataset(mix_meta.get("shards", {}).get("val", []))
        wrapper = MERTLoRASEDModel(backbone=backbone, sed_head=sed_head, target_fps=int(mix_cfg.get("fps", 75)))
        train_lora_stage2(
            model=wrapper,
            train_loader=DataLoader(train_ds, batch_size=4, shuffle=True),
            val_loader=DataLoader(val_ds, batch_size=4, shuffle=False) if len(val_ds) > 0 else None,
            class_names=list(sed_cfg.get("classes", SED_CLASSES)),
            lr_lora=float(lora_cfg.get("lr_lora", 1e-4)),
            lr_head=float(lora_cfg.get("lr_head", 3e-4)),
            epochs=int(lora_cfg.get("epochs", 15)),
            early_stopping_patience=int(lora_cfg.get("early_stopping_patience", 5)),
            loss_type=str(train_cfg.get("loss", "asl")),
            device=emb_cfg.get("device", "mps"),
            checkpoint_path=lora_cfg.get("checkpoint_path", "models/fusion_sed_lora_best.pt"),
        )

    elif phase == "eval":
        from eval.metrics import evaluate_cached_checkpoint
        from train_sed import _find_cache_manifest

        manifest_path = _find_cache_manifest(cache_dir)
        if not os.path.exists(ckpt_path) or manifest_path is None:
            print(f"[sed_pipeline] Need checkpoint ({ckpt_path}) and cached embeddings under {cache_dir}.")
            return
        out_json = args.output or os.path.join(report_dir, "eval_report.json")
        report = evaluate_cached_checkpoint(
            checkpoint_path=ckpt_path,
            cache_manifest_path=manifest_path,
            split="test",
            device=emb_cfg.get("device", "mps"),
            report_out=out_json,
        )
        print(json.dumps(report, indent=2))

    elif phase == "score":
        from data.build_manifest import SED_CLASSES
        from eval.postprocess import SEDPostProcessor
        from models.sed_inference import run_sed_inference

        if not args.input or not os.path.exists(args.input):
            print(f"[sed_pipeline] Error: valid --input audio/video path required for phase 'score' (got: {args.input}).")
            sys.exit(1)
        events = run_sed_inference(
            audio_path=args.input,
            model_path=ckpt_path,
            mert_model_id=mert_model,
            isolate_stems=args.isolate_stems,
            stem_mix_ratio=stem_mix_ratio,
            window_sec=float(post_cfg.get("window_sec", 10.0)),
            hop_sec=float(post_cfg.get("hop_sec", 5.0)),
            onset_thr=float(post_cfg.get("default_onset_thr", 0.55)),
            offset_thr=float(post_cfg.get("default_offset_thr", 0.30)),
            median_window_sec=float(post_cfg.get("median_window_sec", 0.35)),
            min_duration_sec=float(post_cfg.get("min_duration_sec", 0.25)),
            merge_gap_sec=float(post_cfg.get("merge_gap_sec", 0.15)),
            include_nonmusic=bool(post_cfg.get("include_nonmusic", True)),
            use_tuned_thresholds=bool(post_cfg.get("use_tuned_thresholds", False)),
            config=cfg,
        )
        out_json = args.output or os.path.join(report_dir, f"sed_events_{Path(args.input).stem}.json")
        out_csv = args.csv or os.path.join(report_dir, f"sed_events_{Path(args.input).stem}.csv")
        pp = SEDPostProcessor(
            class_labels=sed_cfg.get("classes", SED_CLASSES),
            fps=float(post_cfg.get("fps", 75.0)),
        )
        pp.export_gui_annotations(events, json_path=out_json, csv_path=out_csv)
        _print_events_table(events)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified CLI for the Four-Stage Cached-Embedding SED Pipeline")
    parser.add_argument("input", nargs="?", default=None, help="Audio/video file for 'separate' or 'score' phases")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["manifest", "mix", "separate", "embed", "train", "lora", "eval", "score", "all"],
        help="Pipeline phase to execute",
    )
    parser.add_argument("--mert-model", type=str, default=None, help="mert | culturemert | HF model ID")
    parser.add_argument("--stem-mix-ratio", type=float, default=None, help="MX blend ratio in [0, 1] (default 0.85)")
    parser.add_argument("--isolate-stems", action="store_true", help="Run Stage 0 stem separation before scoring")
    parser.add_argument("--allow-fallback", action="store_true", help="Allow HTDemucs fallback if BandIt unavailable")
    parser.add_argument("--num-train", type=int, default=1000, help="Number of training mixtures for phase 'mix'")
    parser.add_argument("--num-val", type=int, default=200, help="Number of validation mixtures for phase 'mix'")
    parser.add_argument("--num-test", type=int, default=200, help="Number of test mixtures for phase 'mix'")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path override")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path override")
    parser.add_argument("--csv", type=str, default=None, help="Output CSV path override")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved execution plan without running")
    args = parser.parse_args()

    cfg = load_config(args.config)
    phases = ["manifest", "mix", "embed", "train", "eval"] if args.phase == "all" else [args.phase]
    if args.phase == "all" and args.input:
        phases.append("score")

    print(f"Executing SED Pipeline [phase={args.phase}]...")
    for ph in phases:
        run_phase(ph, args, cfg)


if __name__ == "__main__":
    main()

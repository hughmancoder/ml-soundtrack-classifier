"""
Recommended 5-Stage Ablation Runner for the Upgraded SED Pipeline.

Executes (or prints in --dry-run mode) the five controlled experiments:
  Stage 1: Baseline reproduction (existing AST + Archival CRNN)
  Stage 2: Backbone swap frozen (MERT-v1-95M vs. CultureMERT-95M; single final layer vs. learnable all-layer sum)
  Stage 3: Fusion check (best MERT + BEATs + optional HPSS CQT branch)
  Stage 4: Data & Loss check (Standard BCE vs. Masked ASL + FilterAugment + dynamic Academy Curve mixing)
  Stage 5: Domain check on real films (raw mono vs. BandIt MX stem 1.0 vs. 0.85/0.15 blend, followed by LoRA)

Logs every run into reports/sed/ablation_log.jsonl and reports/sed/ablation_summary.md.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class AblationExperiment:
    stage: int
    exp_id: str
    description: str
    command: List[str]
    metrics_file: Optional[str] = None


def build_ablation_matrix(
    python_exe: str = sys.executable,
    best_mert: str = "culturemert",
    film_audio: str = "data/test/come-drink-with-me/Come Drink With Me.wav",
    cache_dir: str = "data/cache/embeddings",
    report_dir: str = "reports/sed",
) -> List[AblationExperiment]:
    py = python_exe
    return [
        # Stage 1: Baseline reproduction
        AblationExperiment(
            stage=1,
            exp_id="s1_baseline_ast",
            description="Baseline reproduction: Existing AST probing head on current dataset splits",
            command=[py, "src/soundtrack_classifier/ast/test_ast.py", "--audio", film_audio, "--output", f"{report_dir}/s1_ast_baseline.json"],
            metrics_file=f"{report_dir}/s1_ast_baseline.json",
        ),
        AblationExperiment(
            stage=1,
            exp_id="s1_baseline_crnn",
            description="Baseline reproduction: Existing Archival CRNN (2-ch HPSS CQT + BiGRU)",
            command=[py, "src/soundtrack_classifier/rnn/test_rnn.py", "--audio", film_audio, "--output", f"{report_dir}/s1_crnn_baseline.json"],
            metrics_file=f"{report_dir}/s1_crnn_baseline.json",
        ),
        # Stage 2: Backbone swap (frozen)
        AblationExperiment(
            stage=2,
            exp_id="s2_mert_last_layer",
            description="Frozen MERT-v1-95M, final Transformer layer only",
            command=[py, "src/train_sed.py", "--cache-dir", cache_dir, "--mert-single-layer", "--no-beats", "--checkpoint", "models/ablation_s2_mert_last.pt", "--metrics-out", f"{report_dir}/s2_mert_last_layer.json"],
            metrics_file=f"{report_dir}/s2_mert_last_layer.json",
        ),
        AblationExperiment(
            stage=2,
            exp_id="s2_mert_all_layers",
            description="Frozen MERT-v1-95M, learnable weighted sum over all layers",
            command=[py, "src/train_sed.py", "--cache-dir", cache_dir, "--no-beats", "--checkpoint", "models/ablation_s2_mert_all.pt", "--metrics-out", f"{report_dir}/s2_mert_all_layers.json"],
            metrics_file=f"{report_dir}/s2_mert_all_layers.json",
        ),
        AblationExperiment(
            stage=2,
            exp_id="s2_culturemert_extract",
            description="Extract cached multi-layer CultureMERT-95M embeddings",
            command=[py, "src/features/extract_embeddings.py", "--mert-model", "culturemert", "--no-beats", "--output-dir", f"{cache_dir}/culturemert"],
        ),
        AblationExperiment(
            stage=2,
            exp_id="s2_culturemert_all_layers",
            description="Frozen CultureMERT-95M, learnable weighted sum over all layers",
            command=[py, "src/train_sed.py", "--cache-dir", f"{cache_dir}/culturemert", "--no-beats", "--checkpoint", "models/ablation_s2_culturemert_all.pt", "--metrics-out", f"{report_dir}/s2_culturemert_all_layers.json"],
            metrics_file=f"{report_dir}/s2_culturemert_all_layers.json",
        ),
        # Stage 3: Fusion check
        AblationExperiment(
            stage=3,
            exp_id="s3_mert_beats_fusion",
            description=f"Fusion check: Best MERT ({best_mert}) + BEATs 16 kHz (aligned to 75 Hz)",
            command=[py, "src/train_sed.py", "--cache-dir", cache_dir, "--checkpoint", "models/ablation_s3_mert_beats.pt", "--metrics-out", f"{report_dir}/s3_mert_beats_fusion.json"],
            metrics_file=f"{report_dir}/s3_mert_beats_fusion.json",
        ),
        AblationExperiment(
            stage=3,
            exp_id="s3_mert_beats_cqt_hpss",
            description=f"Fusion check: Best MERT ({best_mert}) + BEATs + 2-ch HPSS CQT branch",
            command=[py, "src/train_sed.py", "--cache-dir", cache_dir, "--use-cqt-hpss", "--checkpoint", "models/ablation_s3_full_fusion.pt", "--metrics-out", f"{report_dir}/s3_mert_beats_cqt_hpss.json"],
            metrics_file=f"{report_dir}/s3_mert_beats_cqt_hpss.json",
        ),
        # Stage 4: Data & Loss check
        AblationExperiment(
            stage=4,
            exp_id="s4_loss_masked_bce",
            description="Data & Loss check: Standard Masked BCE baseline",
            command=[py, "src/train_sed.py", "--cache-dir", cache_dir, "--loss", "bce", "--checkpoint", "models/ablation_s4_bce.pt", "--metrics-out", f"{report_dir}/s4_loss_masked_bce.json"],
            metrics_file=f"{report_dir}/s4_loss_masked_bce.json",
        ),
        AblationExperiment(
            stage=4,
            exp_id="s4_loss_masked_asl_fx",
            description="Data & Loss check: Masked ASL + FilterAugment + dynamic Academy Curve mixing",
            command=[py, "src/train_sed.py", "--cache-dir", cache_dir, "--loss", "asl", "--gamma-neg", "4.0", "--gamma-pos", "0.0", "--mixup-prob", "0.5", "--checkpoint", "models/ablation_s4_asl_fx.pt", "--metrics-out", f"{report_dir}/s4_loss_masked_asl_fx.json"],
            metrics_file=f"{report_dir}/s4_loss_masked_asl_fx.json",
        ),
        # Stage 5: Domain check on real films + LoRA fine-tuning
        AblationExperiment(
            stage=5,
            exp_id="s5_bandit_mx_only",
            description="Domain check: BandIt MX stem isolation (stem_mix_ratio=1.0)",
            command=[py, "src/preprocess/separate_cass.py", "--input", film_audio, "--stem-mix-ratio", "1.0"],
        ),
        AblationExperiment(
            stage=5,
            exp_id="s5_bandit_mx_blend_85",
            description="Domain check: BandIt MX stem blend (0.85 MX + 0.15 original mono)",
            command=[py, "src/preprocess/separate_cass.py", "--input", film_audio, "--stem-mix-ratio", "0.85"],
        ),
        AblationExperiment(
            stage=5,
            exp_id="s5_lora_finetune",
            description="Stage 2 LoRA fine-tuning (r=8, alpha=16) on best MERT backbone + Fusion SED head",
            command=[py, "src/train_lora.py", "--mert-model", best_mert, "--stage1-checkpoint", "models/fusion_sed_best.pt", "--r", "8", "--alpha", "16", "--checkpoint", "models/fusion_sed_lora_best.pt"],
        ),
    ]


def write_summary_markdown(log_path: str, summary_path: str) -> None:
    entries: List[Dict[str, Any]] = []
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))

    lines = [
        "# SED Ablation Summary",
        "",
        "| Stage | Experiment | Status | Macro-F1 | mAP | Duration (s) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for e in entries:
        m = e.get("metrics") or {}
        f1 = f"{m['best_macro_f1']:.4f}" if isinstance(m.get("best_macro_f1"), (int, float)) else "-"
        ap = f"{m['best_mAP']:.4f}" if isinstance(m.get("best_mAP"), (int, float)) else "-"
        lines.append(
            f"| {e['stage']} | `{e['exp_id']}` | {e['status']} | {f1} | {ap} | {e.get('duration_sec', 0.0):.1f} |"
        )
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or dry-run the 5-stage SED ablation matrix")
    parser.add_argument("--stage", type=str, default="all", choices=["1", "2", "3", "4", "5", "all"], help="Ablation stage to run")
    parser.add_argument("--best-mert", type=str, default="culturemert", help="Winner from Stage 2 (mert | culturemert)")
    parser.add_argument("--cache-dir", type=str, default="data/cache/embeddings", help="Embedding cache directory")
    parser.add_argument("--film-audio", type=str, default="data/test/come-drink-with-me/Come Drink With Me.wav", help="Film WAV for Stage 1 & 5")
    parser.add_argument("--report-dir", type=str, default="reports/sed", help="Report output directory")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    args = parser.parse_args()

    matrix = build_ablation_matrix(
        python_exe=sys.executable,
        best_mert=args.best_mert,
        film_audio=args.film_audio,
        cache_dir=args.cache_dir,
        report_dir=args.report_dir,
    )
    selected = matrix if args.stage == "all" else [e for e in matrix if str(e.stage) == args.stage]

    log_path = os.path.join(args.report_dir, "ablation_log.jsonl")
    summary_path = os.path.join(args.report_dir, "ablation_summary.md")

    if args.dry_run:
        print(f"=== DRY RUN: SED Ablation Plan ({len(selected)} experiments) ===")
        for exp in selected:
            print(f"\n[Stage {exp.stage}] {exp.exp_id}: {exp.description}")
            print("  CMD:", " ".join(exp.command))
        return

    Path(args.report_dir).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("USE_TF", "0")
    env.setdefault("USE_TORCH", "1")
    env["PYTHONPATH"] = f"src:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "src"

    for exp in selected:
        print(f"\n=== [Stage {exp.stage}] Running {exp.exp_id}: {exp.description} ===")
        t0 = time.perf_counter()
        proc = subprocess.run(exp.command, env=env)
        dt = time.perf_counter() - t0
        status = "ok" if proc.returncode == 0 else f"failed({proc.returncode})"

        metrics: Optional[Dict[str, Any]] = None
        if exp.metrics_file and os.path.exists(exp.metrics_file):
            try:
                with open(exp.metrics_file, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
            except Exception:
                metrics = None

        record = {
            **asdict(exp),
            "status": status,
            "duration_sec": round(dt, 2),
            "metrics": metrics,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    write_summary_markdown(log_path, summary_path)
    print(f"\n[run_ablations] Summary written to {summary_path}")


if __name__ == "__main__":
    main()

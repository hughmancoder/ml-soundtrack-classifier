# Repository & Pipeline Structure

This document explains how `ML_soundtrack_classifier` is organized, why there are three paths containing `data`, and how all training and inference pipelines are wired together across `src/`, `scripts/`, `config/`, and `Makefile`.

For dataset formats, naming conventions, and OpenMIC-2018 mapping details, see [docs/data.md](data.md).

---

## 1. Repository Layout

```text
ml-soundtrack-classifier/
├── config/
│   └── config.yaml                     # Global config (legacy cnn/crnn/ast + sed section)
├── chmusic_class_map.hjson             # ChMusic instrument & piece metadata mapping
├── Makefile                            # Single-command entrypoints for pipelines, GUI, tests
├── pyproject.toml                      # Package metadata & optional extras (test, lora)
├── requirements.txt                    # Python dependencies
├── data/                               # GIT-IGNORED (`/data/`): all audio datasets & caches
├── docs/                               # Architecture, data, training, inference, DSP, and packaging guides
│   ├── structure.md                    # This file: repo & pipeline structure
│   ├── data.md                         # Dataset placement, formats, taxonomy & manifest schema
│   ├── training.md                     # Model checkpoints, training recipes & parameter selection
│   ├── inference.md                    # GUI & film inference flow, dialogue/nonmusic & tuned presets
│   ├── degraded_dataset.md             # Stochastic archival optical DSP & legacy chain
│   ├── package.md                      # Standalone macOS GUI packaging guide
│   ├── cluster_scale_ml_soundtrack_classifier_implementation_guide.md
│   └── methods/                        # Model-specific approach docs
│       ├── sed_pipeline.md             # Four-stage cached-embedding SED pipeline
│       ├── ast_approach.md             # Legacy AST / MERT+CLAP clip-probing pipeline
│       ├── rnn_approach.md             # Archival CRNN (2-ch HPSS CQT + BiGRU)
│       └── cnn_approach.md             # ResNet-50 CQT baseline
├── models/                             # GIT-IGNORED (`/models/`): saved checkpoints (.pt)
├── reports/
│   └── sed/                            # SED eval reports, confusion diagnostics, ablation logs
├── scripts/
│   ├── cli/                            # End-to-end pipeline CLI runners
│   │   ├── sed_pipeline.py             # Four-stage SED CLI (manifest|mix|separate|embed|train|lora|eval|score|all)
│   │   ├── ast_pipeline.py             # Legacy AST CLI
│   │   ├── rnn_pipeline.py             # Legacy Archival CRNN CLI
│   │   └── run_ablations.py            # 5-stage controlled SED ablation runner
│   ├── data/                           # One-off dataset download, slicing, audit & debug scripts
│   │   ├── download_ch_music_archive.py
│   │   ├── download_openmic_subset.py  # Disk-smart balanced OpenMIC-2018 subset extractor
│   │   ├── slice_chmusic.py
│   │   ├── slice_film.py
│   │   ├── slice_nonmusic.py           # Backwards-compat wrapper -> slice_film.py
│   │   ├── summarize_data.py
│   │   └── debug_samples.py
│   ├── legacy/                         # Archived helper scripts (delete_silent_clips, pyqt6_gui, splice_movie)
│   ├── package_mac_app.sh              # Standalone macOS .app bundler
│   ├── plot_training_curves.py
│   └── precompute_cqt_hpss.py          # Legacy CRNN feature cache builder
├── src/
│   ├── data/                           # Python code: Phase 1–2 manifest, archival FX, mixer
│   │   ├── build_manifest.py
│   │   ├── archival_fx.py
│   │   └── mixer.py
│   ├── preprocess/                     # Python code: Stage 0 CASS (BandIt DnR)
│   │   └── separate_cass.py
│   ├── features/                       # Python code: Stage 1 multi-layer cached embeddings
│   │   └── extract_embeddings.py
│   ├── models/                         # Python code: Stage 3 DualResolutionFusionSED & inference
│   │   ├── fusion_sed.py
│   │   └── sed_inference.py
│   ├── eval/                           # Python code: Stage 4 metrics, confusions & hysteresis
│   │   ├── metrics.py
│   │   └── postprocess.py
│   ├── train_sed.py                    # Stage 1 trainer: frozen-backbone Fusion SED (MPS FP32)
│   ├── train_lora.py                   # Stage 2 trainer: optional LoRA fine-tuning
│   ├── train_ast.py                    # Legacy AST trainer
│   ├── train_rnn.py                    # Legacy Archival CRNN trainer
│   ├── train_cnn.py                    # Legacy CNN trainer
│   └── soundtrack_classifier/          # Legacy package + shared GUI & audio utilities
│       ├── gui.py                      # Gradio desktop app (supports AST and Fusion SED)
│       ├── audio_utils.py
│       ├── evaluation_utils.py
│       ├── features/cqt.py             # Shared 2-ch HPSS CQT extractor (reused by SED)
│       ├── ingestion/degradation.py    # Legacy SyntheticDegradation (reuses data.archival_fx)
│       ├── ast/
│       ├── rnn/
│       └── cnn/
└── tests/                              # Offline unit & integration tests
    ├── test_manifest.py
    ├── test_archival_fx_and_mixer.py
    ├── test_preprocess_and_cache.py
    ├── test_fusion_sed_and_lora.py
    ├── test_eval_and_postprocess.py
    ├── test_ast.py
    ├── test_crnn_model.py
    ├── test_hpss_cqt.py
    ├── test_rnn_dataset.py
    └── test_rnn_inference.py
```

---

## 2. Why There Are Three `data` Paths

| Path | Tracked in Git? | Role |
| :--- | :---: | :--- |
| **`data/`** *(repo root)* | No (`/data/` in `.gitignore`) | All audio datasets, annotations, generated manifests, mixtures, stems, and cached embeddings. See [docs/data.md](data.md). |
| **`src/data/`** | Yes | Importable Python library modules for manifest building, archival FX DSP, and polyphonic mixing. |
| **`scripts/data/`** | Yes | Standalone CLI helpers for downloading, slicing, auditing, and debugging raw datasets. |

---

## 3. How Pipelines Are Built (3-Layer Architecture)

Every pipeline follows the same clean three-layer split:

1. **Reusable Core Modules (`src/`)** — Pure library code and standalone trainers (`src/data/`, `src/preprocess/`, `src/features/`, `src/models/`, `src/eval/`, `src/train_*.py`, and `src/soundtrack_classifier/`). Unit tests import directly from here.
2. **Pipeline Orchestration CLIs (`scripts/cli/`)** — Thin command-line orchestrators that read `config/config.yaml` and wire stages together:
   - `scripts/cli/sed_pipeline.py` — Four-stage SED pipeline (`--phase manifest|mix|separate|embed|train|lora|eval|score|all`, supports `--dry-run`)
   - `scripts/cli/ast_pipeline.py` — Legacy 7-phase AST / MERT+CLAP pipeline
   - `scripts/cli/rnn_pipeline.py` — Legacy Archival CRNN streaming inference pipeline
   - `scripts/cli/run_ablations.py` — 5-stage controlled ablation runner
3. **Config & Task Entrypoints (`config/config.yaml` + `Makefile`)** — Centralized YAML parameters and one-line `make` targets (e.g., `make download-openmic`, `make summarize-data`, `make sed-pipeline sed_phase=all`, `make gui`, `make test`).

> **Note on macOS `transformers` + `pyarrow`:** Pipeline scripts and `Makefile` SED targets set `USE_TF=0 USE_TORCH=1 PYTHONPATH=src` to prevent TensorFlow/Keras symbol conflicts with `torch` and `pyarrow`.

---

## 4. Pipeline Stage → File & Command Map

| Stage / Phase | Core Module (`src/`) | CLI / Make Target | Output |
| :--- | :--- | :--- | :--- |
| Phase 1: Manifest & Splits | `src/data/build_manifest.py` | `make build-manifest` / `sed_pipeline.py --phase manifest` | `data/manifests/unified_manifest.{jsonl,parquet}` |
| Phase 2: Archival FX & Mixer | `src/data/archival_fx.py`, `src/data/mixer.py` | `make build-mixtures` / `sed_pipeline.py --phase mix` | `data/mixtures/{train,val,test}_shard_*.pt` |
| Phase 3a (Stage 0): CASS | `src/preprocess/separate_cass.py` | `make separate-cass input=...` / `--phase separate` | `data/stems/bandit/<film>/music_stem_blend.wav` |
| Phase 3b (Stage 1): Embedding Cache | `src/features/extract_embeddings.py` | `make extract-sed-embeddings` / `--phase embed` | `data/cache/embeddings/<cache_key>/cache_manifest.json` |
| Phase 4a (Stage 1 Train): Frozen SED | `src/models/fusion_sed.py`, `src/train_sed.py` | `make train-sed` / `--phase train` | `models/fusion_sed_best.pt` |
| Phase 4b (Stage 2 Train): LoRA | `src/train_lora.py` | `make train-lora` / `--phase lora` | `models/fusion_sed_lora_best.pt` |
| Phase 5: Eval & Post-Processing | `src/eval/metrics.py`, `src/eval/postprocess.py` | `make eval-sed` / `--phase eval` | `reports/sed/eval_report.json` |
| Full Film Scoring | `src/models/sed_inference.py` | `sed_pipeline.py <file> --phase score` | `reports/sed/sed_events_<stem>.{json,csv}` |
| Ablations (Stages 1–5) | `scripts/cli/run_ablations.py` | `make run-ablations` | `reports/sed/ablation_summary.md` |
| Desktop GUI | `src/soundtrack_classifier/gui.py` | `make gui` | Interactive browser UI + CSV export |

# ML Soundtrack Classifier

An End-to-End ML Pipeline for Soundtrack Annotation with to classify and localize traditional chinese and western instruments in early film audio for film analysis.

**Docs:** [Structure](docs/structure.md) · [Data Guide](docs/data.md) · [Training Guide](docs/training.md) · [Inference Guide](docs/inference.md) · [SED Pipeline](docs/methods/sed_pipeline.md) · [Cluster-Scale Guide](docs/cluster_scale_ml_soundtrack_classifier_implementation_guide.md) · [Degraded Dataset](docs/degraded_dataset.md) · [AST](docs/methods/ast_approach.md) · [CRNN](docs/methods/rnn_approach.md) · [CNN](docs/methods/cnn_approach.md) · [Packaging](docs/package.md)

Focus films
- Come drink with me
- A touch of zen
- Dragon Inn

## Installation

1. Clone the repository and navigate to the root directory:
```bash
git clone <repo_url>
cd ML_soundtrack_classifier
```

1. (Optional but recommended) Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows use `.venv\Scripts\activate`
```

1. Install the dependencies:
```bash
pip install -r requirements.txt
```

1. Install the package locally (optional):
```bash
`pip install -e .`
```

## Models

The repository supports four complementary model architectures tailored for archival film soundtrack analysis:
1. **Four-Stage Cached-Embedding Fusion SED (Recommended)** — Stage 0 BandIt (DnR) stem isolation (`0.85` MX blend) → cached 75 Hz multi-layer **MERT-v1-95M / CultureMERT-95M** + **BEATs** (optional 2-ch HPSS CQT) → **2-layer BiGRU** with Masked Asymmetric Loss & optional LoRA fine-tuning
2. **Audio Spectrogram Transformer (AST) and Foundation Model Probing** (legacy MERT-v1-95M + LAION-CLAP clip-level probing)
3. **Archival CRNN** (2-channel Harmonic-Percussive CQT front-end with bidirectional GRU)
4. **CNN Baseline** (ResNet-50 Transfer Learning on CQT spectrograms)

---

### Data Storage & How Pipelines Are Built

- **Datasets live exclusively in root `data/`** (git-ignored via `/data/` in `.gitignore` — do not commit audio files or caches).
  - `src/data/` contains reusable Python library modules (manifest builder, archival FX DSP, polyphonic mixer).
  - `scripts/data/` contains standalone CLI helpers for downloading, slicing, auditing, and debugging raw datasets.
- **Supported formats & expected folders** (`data/raw/ChMusic/Musics/`, `data/openmic-2018/`, `data/gold_wuxia_eval/`, `data/train/`, etc.) are documented in [docs/data.md](docs/data.md).
- **Pipeline architecture** (detailed in [docs/structure.md](docs/structure.md)):
  1. Core stages & trainers live in `src/` (`src/data/`, `src/preprocess/`, `src/features/`, `src/models/`, `src/eval/`, `src/train_*.py`).
  2. End-to-end orchestration CLIs live in `scripts/cli/` (`sed_pipeline.py`, `ast_pipeline.py`, `rnn_pipeline.py`, `run_ablations.py`).
  3. All workflows are parameterized by `config/config.yaml` and invoked via `Makefile` targets.

### Downloading the Dataset from Google Drive

Datasets are hosted externally on Google Drive and stored locally inside root `data/` (git-ignored via `/data/`).

**Option 1 — Browser Download**
1. Open the shared Google Drive link (`<GOOGLE_DRIVE_URL>`) and download the dataset archive or folder.
2. Extract it into `data/` so subdirectories match [docs/data.md](docs/data.md) (e.g., `data/raw/ChMusic/Musics/`, `data/openmic-2018/`, `data/gold_wuxia_eval/`, `data/train/`):
   ```bash
   unzip dataset.zip -d data/
   ```

**Option 2 — CLI Download with `gdown`**
```bash
pip install gdown

# Single archive (.zip / .tar.gz)
gdown --fuzzy "<GOOGLE_DRIVE_FILE_URL>" -O data/dataset.zip
unzip data/dataset.zip -d data/

# Or download an entire shared Google Drive folder
gdown --folder "<GOOGLE_DRIVE_FOLDER_URL>" -O data/
```

Verify the downloaded structure against [docs/data.md](docs/data.md), then audit or index the data:
```bash
make summarize-data    # Summarize full dataset (data/train, OpenMIC, manifest, mixtures, models)
make build-manifest    # Build unified leakage-free manifest under data/manifests/
```

---

### Quickstart (SED Pipeline)

Once datasets are downloaded into `data/` (see [docs/data.md](docs/data.md)):

```bash
make build-manifest          # Phase 1: leakage-free JSONL/Parquet manifest
make build-mixtures          # Phase 2: 10s degraded polyphonic mixtures (24 kHz / 75 Hz)
make extract-sed-embeddings  # Stage 1: cache multi-layer MERT/CultureMERT + BEATs embeddings
make train-sed               # Stage 3: train frozen-backbone DualResolutionFusionSED (MPS FP32)
make train-lora              # Optional Stage 2 LoRA fine-tuning
make eval-sed                # Evaluate mAP, Macro-F1, PSDS-1/2, high-risk confusions
make sed-pipeline sed_phase=all  # Unified CLI via scripts/cli/sed_pipeline.py
make run-ablations           # Dry-run the 5-stage ablation matrix
```

### Graphical User Interface (GUI)

Launch the standalone desktop application with interactive drag-and-drop inference, audio playback, waveform scrubbing, and event export (supports both **AST** and **Fusion SED**):

```bash
make gui
```

### Instruments in Focus

Canonical 11-class multi-label SED taxonomy (non-music / dialogue / foley = all-zero vector):

- **Traditional Chinese (7):** `sheng`, `dizi`, `erhu`, `pipa`, `suona`, `guzheng`, `yangqin`
- **Western / General (4):** `percussion`, `strings`, `woodwind`, `brass`

*(Legacy 12-class *`train_labels`* including *`nonmusic`* and *`strings_western`* remains supported in *`config/config.yaml`* for CNN/CRNN/AST pipelines.)*

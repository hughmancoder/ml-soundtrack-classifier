# Four-Stage Cached-Embedding SED Pipeline

This guide documents the upgraded Sound Event Detection (SED) architecture for `ML_soundtrack_classifier`, moving from a standalone Audio Spectrogram Transformer (AST) and clip-level CLAP probing to a cached-embedding, frame-accurate **75 Hz** pipeline engineered for Apple Silicon M4.

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    A["Mono Film Audio"] --> B["Stage 0: BandIt (DnR)<br/>MX + 0.15 Raw Blend"]
    B --> C1["Stage 1a: MERT-v1-95M /<br/>CultureMERT-95M (24 kHz, 75 Hz)"]
    B --> C2["Stage 1b: BEATs (16 kHz)<br/>Linear Interp -> 75 Hz"]
    B --> C3["Stage 1c (Optional):<br/>2-ch HPSS CQT"]
    C1 --> D["Versioned Disk Cache<br/>(float16 shards)"]
    C2 --> D
    C3 --> D
    D --> E["Stage 3: DualResolutionFusionSED<br/>Layer-Weighted Sum + 2-layer BiGRU"]
    E --> F["Frame Logits (B, T, 11)<br/>+ Clip Logits (B, 11)"]
    F --> G["Stage 4: Median Filter +<br/>Per-Class Hysteresis -> GUI JSON/CSV"]
```

| Pipeline Stage | Current Repo Setup | Upgraded Architecture | Rationale |
| :--- | :--- | :--- | :--- |
| **Stage 0: Stem Isolation** | Raw film audio / HTDemucs | **BandIt** (DnR common-encoder multi-decoder, automatic `HTDemucs` fallback if no BandIt checkpoint is installed) with `stem_mix_ratio` (default `0.85` MX + `0.15` raw) | Reduces DX/FX false positives; blending cushions separation dropouts/artifacts and exposes the DX stem for `dialogue` annotation. |
| **Stage 1a: Primary Backbone** | AST + MERT-v1-95M + CLAP | **MERT-v1-95M** or **CultureMERT-95M** (24 kHz, 75 Hz / 13.3 ms) | Learnable softmax weighted sum across all layers improves instrument probing vs. final-layer only. |
| **Stage 1b: Complementary** | AST (supervised AudioSet) | **BEATs** (~90M SSL acoustic tokenizer, 16 kHz -> 75 Hz) | Higher transfer accuracy on Western orchestral/percussion classes in OpenMIC-2018; 16 kHz cap aligns with optical bandwidth. |
| **Stage 1c: Acoustic Baseline** | Archival CRNN & ResNet-50 | Keep **2-ch HPSS CQT** branch optional; demote ResNet-50 & CLAP | HPSS separates harmonic lines (*erhu/dizi*) from sharp Peking opera transients; CLAP remains clip-level only. |
| **Stage 2: Data & Degradation** | Static signal processing | **Dynamic Polyphonic Mixer** + **ArchivalFXChain** (Academy Curve `p=0.7`, wow/flutter, saturation, hiss/crackle/hum, FilterAugment, Mixup `p=0.5`) | Exact 75 Hz (750 × 11) strong labels on synthetic mixtures + robustness to vintage optical and remastered editions. |
| **Stage 3: Training** | Full probing / fine-tuning | Frozen **BiGRU SED head** first (`train_sed.py`), then optional **LoRA** (`train_lora.py`) | Prevents overfitting ~90M-param Transformers on small instrument datasets. Uses Masked ASL + strong-frame Masked BCE. |
| **Stage 4: Post-Processing** | Export event list in GUI | **Median smoothing (0.2–0.5 s)** + **per-class dual-threshold hysteresis** + optional **`dialogue`/`nonmusic` annotation** + **PSDS-1/2** eval | Produces clean start/end cue intervals in the exact desktop GUI JSON/CSV schema. See [Inference Guide](../inference.md). |

---

## 2. Canonical 11-Class Taxonomy & Partial-Label Masking

The upgraded SED pipeline standardizes on **11 multi-label instrument classes** (non-music, speech, foley, and silence are represented by the all-zero vector `[0]*11`):

- **Traditional Chinese (7)**: `sheng`, `dizi`, `erhu`, `pipa`, `suona`, `guzheng`, `yangqin`
- **Western / General (4)**: `percussion`, `strings`, `woodwind`, `brass`

*(Legacy 12-class `train_labels` in `config/config.yaml` remains untouched so CNN, CRNN, and AST pipelines stay backwards compatible.)*

### Leakage-Free Splits & Masking (`src/data/build_manifest.py`)
- **ChMusic**: Grouped strictly by normalized `piece_id` (excerpts such as `(excerpt 1)` and `(excerpt 2)` are locked into the same split). Default: tracks 1–3 `train`, track 4 `val`, track 5 `test`.
- **OpenMIC-2018**: Mapped to `{percussion, strings, woodwind, brass}` with `label_mask = 0` on all 7 traditional Chinese classes.
  - `percussion`: `cymbals`, `drums`, `mallet_percussion`
  - `strings`: `violin`, `cello`, `guitar`, `banjo`, `mandolin`, `ukulele`, `bass`
  - `woodwind`: `flute`, `clarinet`, `saxophone`
  - `brass`: `trumpet`, `trombone`
- **`gold_wuxia_eval/`**: Strictly read-only evaluation anchor set from *Come Drink with Me*, *Dragon Inn*, and *A Touch of Zen* (`split="test"`).

---

## 3. Loss Functions & Training

Implemented in `src/models/fusion_sed.py`:

- **Masked Asymmetric Loss (ASL)** on clip logits (`gamma_neg=4.0`, `gamma_pos=0.0`, `clip=0.05`): down-weights easy negatives and outputs **zero loss and zero gradient** wherever `label_mask == 0`.
- **Frame-level Masked BCE**: applied strictly to samples with `has_strong_labels == True` (synthetic 75 Hz mixtures). Weak OpenMIC-2018 clips contribute solely to the masked clip loss.
- **Stage 2 LoRA Fine-Tuning (`src/train_lora.py`)**: attaches low-rank adapters (`r=8–16`, `alpha=16–32`) to `q_proj`, `k_proj`, `v_proj`, `out_proj` while keeping base MERT weights frozen. Uses `peft` when installed and a pure-PyTorch `LoRALinear` fallback otherwise.

---

## 4. Evaluation & High-Risk Confusion Diagnostics

Implemented in `src/eval/metrics.py` and `src/eval/postprocess.py`:

- **Clip Metrics**: Masked `mAP`, `Macro-F1`, `Micro-F1`, and per-class AP/F1 evaluated strictly over `Y_mask == 1`.
- **High-Risk Pair Diagnostics**:
  - `erhu` vs. `strings`
  - `dizi` vs. `woodwind`
  - `suona` vs. `brass`
  - `yangqin` vs. `guzheng`
- **Event-Level PSDS (Bilen et al., ICASSP 2020)**:
  - **PSDS-1** (strict localization): `DTC=0.7`, `GTC=0.7`, `alpha_ct=0.0`, `alpha_st=1.0`
  - **PSDS-2** (presence / cross-trigger): `DTC=0.1`, `GTC=0.1`, `CTTC=0.3`, `alpha_ct=0.5`, `alpha_st=1.0`

---

## 5. Apple Silicon (M4) Engineering Playbook

- **Unified Memory Decoupling**: Extract and cache multi-layer backbone embeddings once per dataset version hash (`data/cache/embeddings/<cache_key>/`). Store shards as `float16` on disk and stream one shard at a time (`iter_shard_batches`) during training, upcasting to `float32` per mini-batch to avoid swapping on 16 GB unified memory.
- **Measured M4 Split (PyTorch 2.5.1)**: Transformer feature extraction (`extract_embeddings.py`) excels on `--device mps` FP32 (504 × 10s clips cached in ~2.5 min), whereas the 750-step bidirectional `nn.GRU` head trains ~8× faster on `--device cpu` (Apple M4 CPU/AMX: `0.37 s` vs. `2.98 s` on MPS for the BiGRU alone; `0.55 s/step` end-to-end at `B=16`).
- **MPS FP32 Default**: Never use `bfloat16` on MPS (`assert_valid_mps_dtype` explicitly guards against it). Benchmark `fp16` explicitly via:
  ```bash
  USE_TF=0 USE_TORCH=1 PYTHONPATH=src python3 src/features/extract_embeddings.py --benchmark-precision
  ```
- **macOS `transformers` + `pyarrow` Guard**: Scripts automatically set `USE_TF=0` and `USE_TORCH=1` before importing `transformers` to prevent Keras/TensorFlow symbol conflicts with `torch`/`pyarrow`.
- **Chunked Separation**: `BandItFilmSeparator` uses 30 s Hann-windowed overlap-add chunks so full 90-minute films stay well inside 16 GB unified memory.

---

## 6. Recommended 5-Stage Ablation Sequence

Preview all commands without datasets:
```bash
make run-ablations
```

Run stages in order once datasets are downloaded:
1. **Baseline reproduction**: Existing AST + Archival CRNN (`--stage 1`).
2. **Backbone swap (frozen)**: `MERT-v1-95M` vs. `CultureMERT-95M`, final layer only vs. learnable all-layer sum (`--stage 2`).
3. **Fusion check**: Best MERT + BEATs (+ optional 2-ch HPSS CQT branch) (`--stage 3`).
4. **Data & Loss check**: Masked BCE vs. Masked ASL + FilterAugment + Academy Curve mixing (`--stage 4`).
5. **Domain check & LoRA**: Raw mono vs. BandIt MX stem (`1.0` vs. `0.85` blend), followed by LoRA fine-tuning (`--stage 5`).

---

## 7. Quickstart Commands (Once Datasets Are Placed in `data/`)

```bash
# Phase 1: Build leakage-free manifest (JSONL + Parquet)
make build-manifest

# Phase 2: Generate deterministic degraded 10s mixtures at 24 kHz / 75 Hz
make build-mixtures

# Phase 3a (optional): Isolate film score stem with BandIt (DnR) + 0.85 blend
make separate-cass input="path/to/film.wav" sed_mix_ratio=0.85

# Phase 3b: Cache multi-layer embeddings (swap sed_mert=culturemert to compare)
make extract-sed-embeddings sed_mert=mert

# Phase 4a: Train frozen-backbone Fusion SED head (MPS FP32)
make train-sed

# Phase 4b (optional): LoRA fine-tune MERT attention projections
make train-lora sed_mert=mert

# Phase 5: Evaluate (mAP, Macro-F1, PSDS-1/2, high-risk confusions)
make eval-sed
```

## 8. Key Caveats

- No public dataset provides strongly labeled, frame-level polyphonic ground truth for 1960s optical Chinese film scores. Synthetic validation scores alone cannot verify real optical-track generalization; always treat `data/gold_wuxia_eval/` as your strictly held-out domain anchor.
- Pure DSP degradation reduces but does not eliminate the domain gap relative to authentic vintage optical transfers.

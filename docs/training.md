# Training & Parameter Selection Guide

This guide covers how the Sound Event Detection (SED) models are trained, which checkpoints are already available in `models/`, how to reproduce or improve runs, and how to select key parameters in `config/config.yaml`, `Makefile`, and the desktop GUI.

For architecture details, see [SED Pipeline](methods/sed_pipeline.md). For dataset layout and taxonomy, see [Data Guide](data.md).

---

## 1. Currently Trained Checkpoints (`models/`)

Five trained SED checkpoints (~11 MB each) are stored locally in `models/` (git-ignored). They were produced by the Stage 2 backbone ablation jointly trained on degraded strong synthetic mixtures (`320 train / 64 val / 64 test`) and the balanced OpenMIC-2018 Western-class subset (`300 train+val / 120 test`, 48.07 MB):

| Checkpoint | Backbone | Layer Aggregation | Overall Test mAP | Overall Macro-F1 | Syn mAP / F1 | OpenMIC mAP / F1 | PSDS-2 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`models/fusion_sed_best.pt`** *(GUI default)* | `ntua-slp/CultureMERT-95M` | All 13 layers (learnable sum) | **0.7571** | 0.6553 | **0.7141** / 0.5942 | 0.7631 / 0.7609 | **0.0765** |
| `models/ablation_s2_culturemert_all.pt` | `ntua-slp/CultureMERT-95M` | All 13 layers (source of promoted model) | **0.7571** | 0.6553 | **0.7141** / 0.5942 | 0.7631 / 0.7609 | **0.0765** |
| `models/ablation_s2_culturemert_last.pt` | `ntua-slp/CultureMERT-95M` | Final layer only | 0.7252 | 0.6435 | 0.6784 / 0.5633 | 0.7196 / 0.7557 | 0.0717 |
| `models/ablation_s2_mert_all.pt` | `m-a-p/MERT-v1-95M` | All 13 layers (learnable sum) | 0.7246 | 0.6270 | 0.6853 / 0.5935 | **0.7832** / **0.7785** | 0.0068 |
| `models/ablation_s2_mert_last.pt` | `m-a-p/MERT-v1-95M` | Final layer only | 0.7411 | **0.6840** | 0.6846 / **0.6268** | 0.7480 / 0.7673 | 0.0133 |

- **`fusion_sed_best.pt`** also stores validation-tuned per-class hysteresis thresholds (`tuned_thresholds`) and its exact `mert_model_id` (`ntua-slp/CultureMERT-95M`), so `make gui` automatically loads the right backbone.
- Full test metrics and confusion diagnostics live in `reports/sed/ablation_stage2_summary.md` and `reports/sed/eval_s2_*.json`.
- To compare checkpoints in the GUI, launch `make gui`, keep **Model Architecture** on **Fusion SED**, and pick any `.pt` file from the **Select Fusion SED Checkpoint** dropdown.

---

## 2. End-to-End Training Recipes

> **macOS environment guard:** Always run PyTorch + `transformers` commands with `USE_TF=0 USE_TORCH=1 PYTHONPATH=src` (handled automatically by every SED `Makefile` target).

### A. Stage 1 — Frozen-Backbone SED Head (Recommended Starting Point)

1. **Prepare data (one-time):**
   ```bash
   make download-openmic   # Downloads balanced ~48 MB OpenMIC-2018 subset (CPJKU/openmic)
   make build-manifest     # Builds leakage-free data/manifests/unified_manifest.{jsonl,parquet}
   make build-mixtures     # Synthesizes degraded 10 s mixtures @ 24 kHz / 75 Hz
   make summarize-data     # Audits data/train, OpenMIC, manifest, mixtures, and models
   ```

2. **Extract & cache embeddings (Apple M4 MPS FP32):**
   ```bash
   # Primary synthetic mixtures (strong 75 Hz labels)
   make extract-sed-embeddings sed_mert=culturemert sed_extract_device=mps

   # Optional: cache OpenMIC-2018 Western classes for joint weak-label training
   USE_TF=0 USE_TORCH=1 PYTHONPATH=src python3 src/features/extract_embeddings.py \
     --mert-model culturemert \
     --manifest data/manifests/unified_manifest.jsonl \
     --source-filter openmic2018 \
     --apply-archival-fx \
     --device mps \
     --output-dir data/cache/embeddings_openmic
   ```

3. **Train the BiGRU SED head (Apple M4 CPU — ~8× faster than MPS for 750-step GRUs):**
   ```bash
   # Synthetic mixtures only
   make train-sed sed_device=cpu sed_epochs=20 sed_batch_size=16 sed_lr=0.0005 sed_loss=asl

   # Joint training: synthetic mixtures + OpenMIC-2018 partial-label cache
   make train-sed \
     sed_cache_dir=data/cache/embeddings \
     sed_extra_cache_dir=data/cache/embeddings_openmic \
     sed_device=cpu \
     sed_epochs=20 \
     sed_batch_size=16 \
     sed_checkpoint=models/fusion_sed_best.pt
   ```

4. **Evaluate:**
   ```bash
   make eval-sed sed_checkpoint=models/fusion_sed_best.pt
   ```
   To include OpenMIC-2018 in evaluation too, pass `--extra-cache-manifest`:
   ```bash
   USE_TF=0 USE_TORCH=1 PYTHONPATH=src python3 src/eval/metrics.py \
     --checkpoint models/fusion_sed_best.pt \
     --cache-manifest data/cache/embeddings/<cache_key>/cache_manifest.json \
     --extra-cache-manifest data/cache/embeddings_openmic/<cache_key>/cache_manifest.json \
     --output reports/sed/eval_report.json
   ```

### B. Stage 2 — Optional LoRA Fine-Tuning

Once frozen probing converges, attach LoRA adapters to MERT/CultureMERT attention projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`) with early stopping on validation Macro-F1:

```bash
make train-lora sed_mert=culturemert sed_checkpoint=models/fusion_sed_best.pt sed_extract_device=mps
```

Or customize LoRA hyperparameters directly:

```bash
USE_TF=0 USE_TORCH=1 PYTHONPATH=src python3 src/train_lora.py \
  --mert-model culturemert \
  --stage1-checkpoint models/fusion_sed_best.pt \
  --r 8 --alpha 16 --dropout 0.1 \
  --lr-lora 1e-4 --lr-head 3e-4 \
  --epochs 15 --batch-size 4 --grad-accum 4 \
  --device mps \
  --checkpoint models/fusion_sed_lora_best.pt
```

### C. Controlled 5-Stage Ablations

Dry-run or execute the ablation sequence tracked in `scripts/cli/run_ablations.py`:

```bash
make run-ablations ablation_stage=all   # Dry-run by default
```

### D. Film Scoring & Desktop GUI

```bash
# CLI scoring on a clip (writes JSON + CSV under reports/sed/)
make sed-pipeline sed_phase=score input="data/inference/Come Drink With Me_part_06.mp4"

# Interactive GUI
make gui
```

---

## 3. Parameter Selection Reference

All defaults live under the `sed:` section of `config/config.yaml`. CLI flags and `Makefile` variables override them for a single run without editing the config.

### Backbone, Fusion & Hardware

| Parameter | Default | Override (`make` / CLI) | Guidance |
| :--- | :--- | :--- | :--- |
| `mert_model_id` / `culture_mert_model_id` | `mert` / `culturemert` | `sed_mert=culturemert` / `--mert-model` | Use `culturemert` for best overall mAP & non-Western timbre; test `mert` if OpenMIC Western F1 or precision is prioritized. |
| `use_layer_weights` | `true` (all 13 layers) | `--mert-single-layer` | Learnable softmax sum over all 12 Transformer layers + input layer generally improves instrument probing over the final layer alone. |
| `use_beats` | `true` (if checkpoint exists) | `--no-beats` | Automatically disabled if `beats_checkpoint` is missing on disk. Adds complementary AudioSet percussion/orchestral features once a BEATs checkpoint is downloaded. |
| `use_cqt_hpss` | `false` | `--use-cqt-hpss` | Optional 2-ch harmonic/percussive CQT branch from the Archival CRNN to sharpen percussion transients vs. bowed strings. |
| Extraction device | `mps` (FP32) | `sed_extract_device=mps` / `--device` | Run `MERT`/`CultureMERT` forward passes on `mps` in FP32 (~3m15s for 868 × 10 s clips). **Never use `bfloat16` on MPS.** |
| Head training device | `cpu` (`Makefile`) / `mps` (`config`) | `sed_device=cpu` / `--device` | **Use `cpu` for `train-sed`**: on Apple M4, AMX CPU runs 750-step `nn.GRU` ~8× faster than MPS (`0.37s` vs `2.98s` per step benchmark). |
| `storage_dtype` | `float16` | `--storage-dtype float32` | Halves on-disk embedding shard size with negligible numerical impact. Clean caches with `make clean-sed` after ablations to reclaim disk. |

### Loss, Imbalance & Regularization

| Parameter (`config.yaml` `sed.training`) | Default | CLI / `make` Override | Guidance |
| :--- | :--- | :--- | :--- |
| `loss` | `asl` | `sed_loss=asl` or `bce` | Use **Masked ASL** for multi-label class imbalance across 11 instruments; compare against `bce` during ablations. |
| `asl_gamma_neg` | `4.0` | `--gamma-neg` | Down-weights easy negatives. Lower to `2.0–3.0` if precision drops (too many false positives); raise to `4.0–5.0` if rare classes (`guzheng`, `pipa`, `yangqin`) under-fire. |
| `asl_gamma_pos` | `0.0` | `--gamma-pos` | Keep `0.0` unless positives are noisy. |
| `asl_clip` | `0.05` | *(edit `config.yaml`)* | Asymmetric probability shift margin that discards very low-confidence negative gradients. |
| `frame_loss_weight` / `clip_loss_weight` | `1.0` / `1.0` | *(edit `config.yaml`)* | Balances 75 Hz strong frame BCE (synthetic mixtures) vs. clip-level masked ASL (synthetic + OpenMIC). |
| `mixup_prob` | `0.5` | `--mixup-prob` | Applied only to dense/strong batches; automatically skipped on sparse partial-label batches (`label_mask == 0`). |

### Optimizer & Head Architecture

| Parameter | Default | CLI / `make` Override | Guidance |
| :--- | :--- | :--- | :--- |
| `epochs` | `50` (`config`) / `20` (`make`) | `sed_epochs=20` / `--epochs` | With early stopping, 15–25 epochs is usually enough on 320–620 clips. |
| `batch_size` | `32` (`config`) / `16` (`make`) | `sed_batch_size=16` / `--batch-size` | Keep `16` on 16 GB Macs to avoid swap pressure when streaming cached multi-layer tensors. |
| `lr` | `0.0005` | `sed_lr=0.0005` / `--lr` | Good default for AdamW on the frozen-backbone BiGRU head. Lower to `2e-4` if validation loss oscillates. |
| `early_stopping_patience` | `10` | `--early-stopping-patience` | Tracks validation Macro-F1 / mAP and keeps the best checkpoint weights. |
| `gru_hidden_size` / `gru_layers` / `dropout` | `256` / `2` / `0.3` | *(edit `config.yaml`)* | Bidirectional GRU at 75 Hz (`512` combined features). Increase `dropout` to `0.4` if overfitting small solo datasets. |
| `pooling` | `linear_softmax` | `--pooling attention` | `linear_softmax` gives sharper event-to-clip attribution; `attention` can help weaker clip-level tagging. |

### Stage 2 LoRA (`sed.lora`)

| Parameter | Default | CLI Override | Guidance |
| :--- | :--- | :--- | :--- |
| `r` / `alpha` | `8` / `16` | `--r` / `--alpha` | Standard `alpha = 2 * r`. Try `r=16, alpha=32` only after building a larger training set or adding `gold_wuxia_eval/`. |
| `dropout` | `0.1` | `--dropout` | Regularizes LoRA adapters against overfitting small optical-track datasets. |
| `lr_lora` / `lr_head` | `1e-4` / `3e-4` | `--lr-lora` / `--lr-head` | Keep adapter LR 3× lower than the head LR to preserve pre-trained CultureMERT/MERT representations. |
| `batch_size` / `grad_accum` | `4` / `4` | `--batch-size` / `--grad-accum` | Effective batch size of 16 while fitting 10 s raw waveforms in unified memory on Apple M4. |

### Post-Processing & GUI Inference Sliders

These controls convert 75 Hz frame probabilities into clean start/end timestamps without retraining:

| Control (`config.yaml` `sed.postprocess` / GUI) | Default | Effect & When to Tune |
| :--- | :--- | :--- |
| `stem_mix_ratio` (GUI: *Music Stem Blend Ratio*) | `0.85` | `1.0` = pure BandIt MX stem, `0.85` = 85% MX + 15% original mono (recommended safety blend against separation dropouts), `0.0` = raw mono. |
| `default_onset_thr` (GUI: *Detection Threshold / P_high*) | `0.55` | Raise to `0.65–0.75` to suppress false positives from speech/sword foley; lower to `0.40–0.45` to catch quiet cues. |
| `default_offset_thr` (GUI: *Release Threshold / P_low*) | `0.30` | Keep ~`0.20–0.25` below `P_high` for hysteresis so sustained erhu/dizi notes don't fragment. |
| `median_window_sec` (GUI: *Median Filter Window*) | `0.35 s` | Smooths brief frame dropouts. Use `0.2 s` for rapid Peking opera percussion, `0.5–1.0 s` for sustained orchestral beds. |
| `min_duration_sec` (GUI: *Min Event Duration*) | `0.25 s` | Prunes short blips. Raise to `0.6–1.0 s` when scoring long dialogue-heavy scenes. |
| `window_sec` / `hop_sec` | `10.0 s` / `5.0 s` | Overlap-averaged sliding windows. Shorter `hop_sec` (e.g., `2.5 s`) improves boundary smoothness at higher runtime. |

---

## 4. Practical Next Steps to Improve Real-Film Accuracy

1. **Populate `data/gold_wuxia_eval/`** with 20–30 short (5–15 s) hand-annotated cues from *Come Drink with Me*, *Dragon Inn*, and *A Touch of Zen* (kept strictly read-only for final testing).
2. **Test BandIt MX isolation (`0.85` vs `1.0` vs raw `0.0`)** on `gold_wuxia_eval/` before running longer LoRA training.
3. **Add a BEATs checkpoint** if you want to benchmark Stage 3 fusion (`CultureMERT + BEATs`).
4. **Watch the 4 high-risk confusion pairs** reported automatically by `make eval-sed`: `erhu vs strings`, `dizi vs woodwind`, `suona vs brass`, and `yangqin vs guzheng`.

---

## 5. Legacy Baselines

Legacy training pipelines remain documented under `docs/methods/`:
- [AST / MERT+CLAP Probing](methods/ast_approach.md) (`make train-ast`, `make test-ast`)
- [Archival CRNN (HPSS CQT + BiGRU)](methods/rnn_approach.md) (`make train-rnn`, `make test-rnn`)
- [ResNet-50 CNN Baseline](methods/cnn_approach.md) (`make train-cnn`, `make test-cnn`)

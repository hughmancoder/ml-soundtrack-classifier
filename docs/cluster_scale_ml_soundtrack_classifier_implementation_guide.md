# Cluster-Scale ML Soundtrack Classifier: Agent Implementation Guide
### Note: this is a research plan for an improved soundtrack classifier model based on recent publications

**Target Task:** Frame-level and excerpt-level multi-label instrument classification and localization (11 classes: `sheng`, `dizi`, `erhu`, `pipa`, `suona`, `guzheng`, `yangqin`, `percussion`, `strings`, `woodwind`, `brass`) on early Chinese martial arts (wuxia) films (*Come Drink with Me*, *A Touch of Zen*, *Dragon Inn*).

**Compute Target:** Multi-GPU Supercompute Cluster (e.g., A100/H100 nodes with PyTorch DDP/FSDP).

---

## Paradigm Shift: Local M4 Probing $\rightarrow$ Cluster-Scale Training

Instead of relying on frozen/cached 95M-parameter embeddings and lightweight probing, the pipeline should transition to:
1. **Large Multi-View & Long-Context Foundation Models:** Full fine-tuning and LoRA adaptation of 300M–637M+ parameter encoders (`MERT2-FS`, `MuQ-LC`, `Qwen2-Audio`).
2. **Diverse Multi-Encoder Ensembles:** Late-fused, LoRA-adapted ensembles trained jointly across multiple datasets.
3. **Domain-Specific Continual Pre-Training (CPT) & Semi-Supervised Learning:** Large-batch CPT on unlabeled Chinese traditional/opera/archival audio, paired with two-stage Mean Teacher training.
4. **Audio-Visual Source Separation (Stage 0):** Replacing audio-only separation (`BandIt`) with visually guided conditional flow matching (`AV-CASS`) using the film video streams.

---

## Architecture & Implementation Stages

### Stage 0: Audio-Visual Source Separation (AV-CASS)
Because the target inputs are full feature films, visual cues provide strong disambiguation for separating dialogue, sound effects (SFX/foley), and music.

- **Action for Agent:** Replace or supplement `BandIt` in the preprocessing pipeline with `AV-CASS` (`github.com/pantheon5100/AVCASS`).
- **Implementation Details:**
  - Extract dual visual streams from the target film reels (*Come Drink with Me*, *Dragon Inn*, *A Touch of Zen*):
    1. **Face Stream ($v_f$):** Extract using **TalkNet** to anchor dialogue separation.
    2. **Scene Stream ($v_s$):** Extract using **CAVP** to anchor SFX/foley separation.
  - Run conditional flow matching conditioned on $(v_f, v_s)$ to isolate the **music stem** cleanly with fewer misplaced speech/foley artifacts than audio-only `BandIt`.
  - Downmix and resample isolated music stems to both **24 kHz mono** (for MERT2/MuQ) and the native rate required by secondary encoders (`BEATs`/`Qwen2-Audio`/CRNN).

---

### Stage 1: Continual Pre-Training (CPT) & Semi-Supervised Data Strategy
A cluster removes single-GPU batch-size bottlenecks (such as 160-second effective batch sizes), enabling true domain adaptation to vintage mono film acoustics and Chinese timbres.

- **Action for Agent:** Implement a two-stage CPT script (following the `CultureMERT` masked prediction objective) prior to supervised fine-tuning.
- **Data Recipe:**
  - **Stage 1 Corpus:** Unlabeled traditional Chinese ensembles, Peking/Huangmei opera, and vintage mono archival film soundtracks.
  - **Forgetting Mitigation:** Mix **~20% Western classical/orchestral music** into Stage 1 to prevent catastrophic forgetting on the `strings`, `woodwind`, and `brass` classes.
- **Semi-Supervised Self-Training:**
  - Implement **two-stage Mean Teacher** training to leverage hours of unlabeled archival film audio alongside strongly labeled synthetic mixes (with archival degradation) and weakly labeled external datasets (e.g., `OpenMIC-2018`).

---

### Stage 2: Upgraded Foundation Model Backbones
Implement modular wrappers for the following backbones. Benchmark all candidates directly against the baseline `MERT-v1-95M`.

| Model | Architecture / Scale | Frame Rate / Context | Key Strengths for Wuxia Task |
| --- | --- | --- | --- |
| **`MERT2` (`MERT-v2-30s` / `MERT2-FS`)** | 24-layer, 1,024-dim Conformer (330M) + ConvNeXt frontend (24 kHz mono) | **25 Hz**; `MERT2-FS` supports **30–360 s** full-song bidirectional context | Trained to predict discrete multi-view targets from frozen `MuQ` + `Qwen2-Audio-Instruct`. SOTA on 14/15 MARBLE metrics. Ideal for tracking sustained operatic/orchestral cues across whole scenes. |
| **`MuQ` (`OpenMuQ`) + `MuQ-LC`** | 310M Conformer | **25 Hz**; extended context + overlapping logit aggregation | Pre-trained via Mel-RVQ on 160K hrs (`MuQ_iter`). `MuQ-LC` delivers **+5.22 pp frame macro-$F_1$** on continuous multi-label Chinese *guzheng* technique recognition (Tech99). |
| **`Qwen2-Audio` (Audio Encoder)** | 637M audio encoder | Multimodal / Semantic | Top ROC-AUC across cross-cultural (Western, Greek, Turkish, Indian classical) corpora in both probing (**88.59%**) and SFT (**89.37%**). |

> **Empirical Caveat (**`MERT-v1-330M`** vs. **`95M`**):** Do *not* blindly replace `MERT-v1-95M` with `MERT-v1-330M`. In cross-cultural benchmarks, `MERT-v1-95M` (87.25% avg ROC-AUC) outperformed `MERT-v1-330M` (85.55%), likely due to feature extraction choices and stronger Western bias in 330M's proprietary pre-training data. Always evaluate `MERT2`, `MuQ`, and `Qwen2-Audio` directly against `MERT-v1-95M`.

---

### Stage 3: LoRA-Adapted Multi-Encoder Ensemble
Following the **MIREX 2026 Audio Instrument Recognition (**`SSR`**)** paradigm—which used four LoRA-adapted audio encoders trained jointly on `OpenMIC-2018` + 7 external datasets—build a late-fused ensemble of four complementary models:

1. **Music-SSL Conformer:** `MERT2-FS` or `MuQ-LC` (LoRA-adapted)
2. **General-Audio / Acoustic Tokenizer:** `BEATs` (LoRA-adapted)
3. **Cross-Cultural / Semantic Encoder:** `Qwen2-Audio` encoder or `CultureMERT-95M` (LoRA-adapted)
4. **High-Resolution Local Branch:** Existing 2-channel **HPSS-CQT Archival CRNN** (BiGRU)

- **Why this Ensemble?** Late fusion reduces systematic timbral confusion pairs (e.g., `erhu` vs. Western `strings`, `suona` vs. `brass`).
- **Temporal Resolution Safeguard:** Both `MERT2` (**25 Hz**) and `MuQ-LC` (**25 Hz**) operate on coarser frame grids than `MERT-v1` (**75 Hz**). Keep a **75 Hz prediction head** or retain the lightweight **HPSS-CQT CRNN** branch in the ensemble to preserve **sub-50 ms onset precision** for fast Peking opera `percussion` hits.

---

## Agent Execution Checklist & Priority Order

To maximize Return on Investment (ROI) on cluster compute, implement and validate in this order:

1. **[ROI Priority 1] Backbone & Ensemble Upgrade:**
  - [ ] Add `MERT2-FS`, `MuQ-LC`, and `Qwen2-Audio` loaders with LoRA adapters.
  - [ ] Implement multi-dataset joint dataloader (`OpenMIC-2018` + synthetic degraded Chinese/Western mixes + external sets).
  - [ ] Build late-fusion ensemble combining the 3 LoRA foundation models + HPSS-CQT CRNN.
  - [ ] Verify frame grid alignment (upsample/align 25 Hz logits to 75 Hz grid for percussion onset evaluation).
2. **[ROI Priority 1] Continual Pre-Training (CPT):**
  - [ ] Prepare unlabeled corpus (~80% Chinese traditional/opera/archival film audio + ~20% Western music).
  - [ ] Run distributed Stage 1 masked-prediction CPT on the cluster, followed by two-stage Mean Teacher fine-tuning.
3. **[ROI Priority 2] Audio-Visual Preprocessing (**`AV-CASS`**):**
  - [ ] Integrate TalkNet (`v_f`) and CAVP (`v_s`) video feature extraction scripts.
  - [ ] Run `AV-CASS` inference on *Come Drink with Me*, *Dragon Inn*, and *A Touch of Zen* to generate clean music stems for final film evaluation.

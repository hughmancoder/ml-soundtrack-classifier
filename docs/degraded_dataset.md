## Synthetic Archival Degradation Pipeline

The repository provides two complementary, modular degradation interfaces sharing core DSP primitives in [`src/data/archival_fx.py`](../src/data/archival_fx.py):

### 1. Stochastic SED Archival FX Chain (`ArchivalFXChain` — Recommended)

**Implementation:** [`src/data/archival_fx.py`](../src/data/archival_fx.py)  
Used by the offline polyphonic cue mixer ([`src/data/mixer.py`](../src/data/mixer.py)) to bridge clean studio solo recordings and 1960s optical mono film tracks without letting models overfit to brittle static filters.

| Component | Default Probability | Parameters & Physical Rationale |
| :--- | :---: | :--- |
| **Pitch Wow & Flutter** | `0.5` | Vectorized fractional-sample dual-LFO delay warping (wow: `0.3–1.5 Hz`, `0.2–1.2 ms`; flutter: `4–12 Hz`, `0.03–0.20 ms`). Models optical projector transport drift. |
| **Optical Saturation** | `0.6` | Soft `tanh` clipping (`drive: 1.1–2.8`, mild asymmetry) modeling variable-density 35 mm optical emulsion compression. |
| **Optical Hiss** | `0.7` | Continuous pink-shaped film grain noise mixed at `24–46 dB` SNR. |
| **Sparse Crackle** | `0.4` | Poisson-distributed exponential-decay dust impulses (`0.5–4.0 / sec`). |
| **Mains Hum** | `0.4` | `50 Hz` fundamental + 2nd/3rd harmonics at `-48` to `-32 dB`. |
| **Randomized Academy Curve** | `0.7` | 2nd-order Butterworth HPF (`40–100 Hz`) + calibrated RBJ high-shelf rolling off from `1.6–4.0 kHz` to **`-10` to `-28 dB` at `8 kHz`** (verified via `sosfreqz`). Left off 30% of the time so models also generalize to cleaner remastered Blu-ray editions. |
| **FilterAugment** | `0.6` | Random multi-band gain weighting (`3–6` log-spaced bands, `±6 dB`) preventing reliance on exact filter signatures. Also available in spectrogram space (`apply_spec_filter_augment`). |
| **In-Batch Mixup** | `0.5` | Partial-label-aware PyTorch mixup (`apply_batch_mixup`): propagates `mask_mix = mask_a * mask_b` and `has_strong_mix = has_strong_a & has_strong_b`. |

### 2. Legacy `SyntheticDegradation` (Backwards-Compatible)

**Implementation:** [`src/soundtrack_classifier/ingestion/degradation.py`](../src/soundtrack_classifier/ingestion/degradation.py)  
Refactored to reuse `generate_pink_noise`, `mix_noise_at_snr`, and `apply_optical_saturation` from `src/data/archival_fx.py`, while preserving all existing constructor defaults and API behavior for CNN/CRNN pipelines.

Set `stochastic_academy: true` in a legacy config dict to opt existing pipelines into the full randomized `ArchivalFXChain` (plus optional `pedalboard` soundstage reverb).

# GUI & Film Inference Guide

This guide concisely explains how inference runs in the desktop GUI (`make gui`), what each setting applies, and which presets work best for early martial arts (wuxia) film soundtracks.

All defaults are sourced from `config/config.yaml` (`sed.separation` and `sed.postprocess`) and match [SED Pipeline](methods/sed_pipeline.md).

---

## 1. What Happens When You Click **Run Inference**

1. **Audio Preparation (`FFmpeg`)** — Extracts a mono WAV stream from uploaded audio or video (`.wav`, `.mp3`, `.flac`, `.mp4`, `.m4v`, `.mov`) and resamples to **24 kHz mono**.
2. **Stage 0 — Stem Isolation *(when `Isolate Music Stem` is enabled)*** — Runs **BandIt (DnR)** in 30 s Hann overlap-add chunks to separate dialogue (DX), music (MX), and effects (FX). If no BandIt checkpoint is installed locally, it automatically falls back to **HTDemucs** (`other + bass + drums` as MX proxy; `vocals` as DX stem). It then blends **`0.85 × MX + 0.15 × raw mono`** to cushion against separation dropouts or artifacts.
3. **Stage 1 — Multi-Layer Feature Extraction** — Slices the audio into overlapping windows (`10 s` window, `5 s` hop) and extracts **75 Hz** (`13.3 ms`) hidden-layer embeddings from the checkpoint's backbone (`ntua-slp/CultureMERT-95M` by default for `fusion_sed_best.pt`) in **FP32 on Apple Silicon MPS** (or CPU fallback).
4. **Stage 3 — Frame-Level Classification** — Runs `DualResolutionFusionSED` (learnable 13-layer weighted sum + 2-layer BiGRU) across each window and overlap-averages frame probabilities across the full track for the 11 instrument classes (`sheng`, `dizi`, `erhu`, `pipa`, `suona`, `guzheng`, `yangqin`, `percussion`, `strings`, `woodwind`, `brass`).
5. **Stage 4 — Post-Processing & Non-Music Annotation** — Applies 1D temporal median smoothing (`0.35 s`), dual-threshold hysteresis (`onset 0.55` / `offset 0.30`), gap merging (`0.15 s`), and minimum-duration pruning (`0.25 s`). When **`Include Non-Music / Dialogue`** is enabled, it appends complementary **`dialogue`** and **`nonmusic`** intervals.
6. **Output** — Displays chronologically sorted events (`Start Time`, `End Time`, `Duration`, `Instrument`, `Confidence`) in the **Events** table, ready for **Export CSV**.

---

## 2. How `dialogue` and `nonmusic` Annotation Works

The Fusion SED head outputs probabilities for the 11 instrument classes (non-music is represented by all-zero targets during training). To give you a complete soundtrack timeline:

- **With `Isolate Music Stem` ON:**
  - **`dialogue`**: Frames where the separated **DX stem** RMS is ≥ `0.015` and accounts for ≥ `35%` of the raw mono RMS. Detects speech cleanly even over quiet underscore.
  - **`nonmusic`**: Audible frames (raw RMS ≥ `0.008`) where neither an instrument event nor `dialogue` is active (foley, sword clashes, ambient wind/room tone). Confidence reports `1 − max_music_prob`.
- **With `Isolate Music Stem` OFF (raw mono):**
  - Only **`nonmusic`** is emitted for audible non-musical segments (`raw RMS ≥ 0.008` outside detected instrument events). No `dialogue` label is assigned without a DX stem.
- **Silence** (`raw RMS < 0.008`) is omitted.
- Non-music and dialogue intervals are smoothed with the same `Median Filter (s)` and pruned below `0.50 s` (`nonmusic_min_duration_sec`) with `0.35 s` gap merging (`nonmusic_merge_gap_sec`).

> **Threshold behavior:** `sed.postprocess.use_tuned_thresholds` defaults to `false` so the GUI sliders (`0.55` / `0.30`) are always respected verbatim. Set it to `true` in `config/config.yaml` only if you want a checkpoint's synthetic-validation per-class thresholds applied automatically.

---

## 3. Settings Reference

Click **Settings** in the GUI to choose a **Preset**, fine-tune individual parameters, or click **Reset to Defaults** to restore **Full film (default)**:

| Setting | Default | What It Controls |
| :--- | :---: | :--- |
| **Checkpoint** | `fusion_sed_best.pt` | Selects any trained SED `.pt` checkpoint in `models/` (auto-loads its `mert_model_id`). |
| **Isolate Music Stem** | **ON** (`true`) | Enables Stage 0 BandIt (DnR) / HTDemucs fallback separation and exposes the DX stem for `dialogue` labeling. |
| **Include Non-Music / Dialogue** | **ON** (`true`) | Appends `dialogue` (with stem isolation) and audible `nonmusic` intervals to the **Events** table. |
| **Stem Blend** | `0.85` | Mix ratio: `1.0` = pure MX stem, `0.85` = 85% MX + 15% raw mono (recommended), `0.0` = raw mono. |
| **Onset Threshold** | `0.55` | Frame confidence required to start a new instrument event (`P_high`). |
| **Offset Threshold** | `0.30` | Hysteresis release threshold (`P_low`) to end an active event; keeps sustained notes intact. |
| **Min Duration (s)** | `0.25` | Drops short instrument spikes below this duration. |
| **Median Filter (s)** | `0.35` | Temporal smoothing window (0.2–0.5 s range) to bridge brief dropouts. |
| **Window (s)** | `10.0` | Analysis window length matching the 10 s training mixture duration. |
| **Hop (s)** | `5.0` | Sliding-window stride (50% overlap averaging at `5.0 s`). |

---

## 4. Recommended Presets for Early Martial Arts Films

All four presets below are available directly from the **Preset** dropdown inside **Settings**:

| Scenario | Isolate Stem | Blend | Onset / Offset | Min Dur | Median | Window / Hop | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full film (default)** | ON | `0.85` | `0.55 / 0.30` | `0.25 s` | `0.35 s` | `10.0 / 5.0 s` | Balanced for mixed score, speech, and sword foley. |
| **Dialogue-heavy / sword fights** | ON | `0.90` | `0.65 / 0.35` | `0.50 s` | `0.40 s` | `10.0 / 5.0 s` | Suppresses transient steel clangs and shouting false positives. |
| **Rapid Peking opera percussion** | ON | `0.85` | `0.50 / 0.25` | `0.20 s` | `0.20 s` | `10.0 / 2.5 s` | Tighter median filter and smaller hop preserve fast hits. |
| **Clean music / solo excerpt** | OFF | `0.00` | `0.45 / 0.25` | `0.25 s` | `0.25 s` | `10.0 / 5.0 s` | Faster inference when speech and foley are absent (disables `Include Non-Music / Dialogue`). |

---

## 5. CLI Equivalent

Run the same end-to-end scoring pipeline without the GUI (writes JSON + CSV under `reports/sed/`):

```bash
make sed-pipeline sed_phase=score input="data/inference/Come Drink With Me_part_06.mp4"
```

To enable Stage 0 separation from the CLI with the default `0.85` blend:

```bash
USE_TF=0 USE_TORCH=1 PYTHONPATH=src python3 scripts/cli/sed_pipeline.py \
  "data/inference/Come Drink With Me_part_06.mp4" \
  --phase score --isolate-stems --allow-fallback --stem-mix-ratio 0.85
```

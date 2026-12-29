# Stage 2 Ablation Summary: MERT-v1-95M vs. CultureMERT-95M (+ OpenMIC-2018)

Jointly trained on degraded strong synthetic mixtures (`320 train / 64 val / 64 test`) + balanced OpenMIC-2018 Western-class subset (`300 train+val / 120 test`, 48.07 MB).

| Run | Backbone | Layer Mode | Overall mAP | Overall Macro-F1 | Syn mAP / F1 | OpenMIC mAP / F1 | PSDS-1 / PSDS-2 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `s2_mert_last_layer` | MERT-v1-95M | final_layer | **0.7411** | 0.6840 | 0.6846 / 0.6268 | 0.7480 / 0.7673 | 0.0000 / 0.0133 |
| `s2_mert_all_layers` | MERT-v1-95M | all_13_layers | **0.7246** | 0.6270 | 0.6853 / 0.5935 | 0.7832 / 0.7785 | 0.0000 / 0.0068 |
| `s2_culturemert_last_layer` | CultureMERT-95M | final_layer | **0.7252** | 0.6435 | 0.6784 / 0.5633 | 0.7196 / 0.7557 | 0.0015 / 0.0717 |
| `s2_culturemert_all_layers` | CultureMERT-95M | all_13_layers | **0.7571** | 0.6553 | 0.7141 / 0.5942 | 0.7631 / 0.7609 | 0.0000 / 0.0765 |

## Winner Promoted to `models/fusion_sed_best.pt`
- **`s2_culturemert_all_layers`** (`ntua-slp/CultureMERT-95M`, learnable 13-layer weighted sum):
  - Highest overall mAP (**0.7571**), highest synthetic-mixture mAP (**0.7141**), and highest PSDS-2 (**0.0765**).
  - Note: `s2_mert_last_layer` achieved the highest un-tuned Macro-F1 at fixed threshold `0.50` (**0.6840**). Both checkpoints remain saved under `models/` for easy comparison in the GUI.

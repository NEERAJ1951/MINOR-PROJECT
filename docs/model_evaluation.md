# Model Evaluation

Evaluated strictly on the **2,000-row held-out test split** (`1,999` `Normal Traffic`, `1` `Port Scanning`) using the saved `models/preprocessor.pkl` (`transform` only, zero refitting). Exact train-test row overlap: `0`.

## Comparison Table (`results/model_comparison.csv`)
| Model | Accuracy | Precision (W) | Recall (W) | Weighted F1 | Macro F1-score | Mean Class Recall | Min Class Recall | Recall (`Normal Traffic`) | Recall (`Port Scanning`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** *(Selected)* | 100.00% | 100.00% | 100.00% | 100.00% | **100.00%** | **100.00%** | **100.00%** | 100.00% | 100.00% |
| Decision Tree | 99.95% | 99.98% | 99.95% | 99.96% | 83.32% | 99.98% | 99.95% | 99.95% | 100.00% |
| XGBoost | 99.95% | 99.98% | 99.95% | 99.96% | 83.32% | 99.98% | 99.95% | 99.95% | 100.00% |
| Logistic Regression | 96.20% | 99.95% | 96.20% | 98.01% | 50.31% | 98.10% | 96.20% | 96.20% | 100.00% |

## Confusion Matrices
- **Random Forest**: `[[1999, 0], [0, 1]]`
- **Decision Tree**: `[[1998, 1], [0, 1]]`
- **XGBoost**: `[[1998, 1], [0, 1]]`
- **Logistic Regression**: `[[1923, 76], [0, 1]]`

## Selection Basis
`Random Forest` was selected strictly on **Macro F1-score (`100.00%`) and per-class recall (`100.00%` mean & min)**—not accuracy alone.

## Top Contributing Features (Phase 4)
- **Random Forest**: `Flow Bytes/s` (`0.07036`), `Destination Port` (`0.06689`), `Init_Win_bytes_forward` (`0.06346`), `Init_Win_bytes_backward` (`0.06346`), `Min Packet Length` (`0.05372`)
- **XGBoost**: `Flow Bytes/s` (`0.48503`), `Destination Port` (`0.11927`), `min_seg_size_forward` (`0.08433`), `Init_Win_bytes_backward` (`0.07503`), `Flow Duration` (`0.05199`)

## Note on Sample Size
Because the held-out test set contains only **1 `Port Scanning` record**, even a single false positive drops Macro F1 sharply (as seen for Decision Tree/XGBoost). Full multi-class CIC-IDS2017 evaluation is required before drawing production performance conclusions.

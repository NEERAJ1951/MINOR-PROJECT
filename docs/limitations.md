# Limitations & Unverified Areas

## 1. Small, Highly Imbalanced Sample Dataset
- The active dataset (`dataset/cleaned_data.csv`) contains `10,000` rows: `9,993` `Normal Traffic` (`99.93%`) and only `7` `Port Scanning` (`0.07%`).
- The 20% held-out test split contains only **1 minority attack sample**, so `100.00%` accuracy / Macro F1 for Random Forest must not be interpreted as generalized real-world performance.

## 2. Missing Attack Categories
- Only `Normal Traffic` and `Port Scanning` exist in the active dataset.
- Categories such as `DoS`, `DDoS`, `Bot`, `Brute Force`, `Web Attack`, and `Infiltration` are **unverified** until the full CIC-IDS2017 CSVs are placed in `dataset/raw/` or `dataset/processed/combined_dataset.csv` and models are retrained.

## 3. No Real System / Host Identifiers
- `dataset/cleaned_data.csv` contains no `Source IP`, `Destination IP`, `Hostname`, or `System ID`.
- Therefore, Phase 8 (`src/security_analysis.py`) skips `results/system_analysis.csv` rather than inventing fake computer identifiers.

## 4. Risk Scores & Model Confidence
- Model confidence reflects classifier certainty on its predicted label, **not** the true probability of a security breach.
- Risk scores (`0–100`) are deterministic, rule-based estimates combining category impact, rate anomalies, and bounded certainty adjustments.

## 5. Detection ≠ Prevention
- Flagging an alert does not block or prevent an attack; human review and network controls are required.
- Zero-day or unseen future attack patterns are **not** guaranteed to be detected by supervised models trained on historical flows.

## 6. Environment Consistency
- Always invoke scripts using `.\venv\Scripts\python.exe`. Mixing a different global Python/scikit-learn version (e.g., `1.9.0` vs `1.10.0`) causes `TypeError: Tree.__cinit__` when unpickling tree models.

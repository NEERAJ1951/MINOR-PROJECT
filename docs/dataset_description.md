# Dataset Description

## Current Active Dataset
- **File used**: `dataset/cleaned_data.csv` (copied/cleaned from `MINOR-PROJECT/dataset/Processed/sample_data.csv`, original untouched)
- **Primary paths configured (currently not present)**:
  - `dataset/processed/combined_dataset.csv`
  - `dataset/raw/*.csv`
- **Source family**: CIC-IDS2017 network flow traffic subset

## Actual Dimensions & Quality
- **Total rows**: `10,000`
- **Total columns**: `53` (`52` numeric flow features + `1` target column)
- **Target column**: `Attack Type` (`Label` does not exist in this 10k-row sample)
- **Missing values**: `0`
- **Infinite values**: `0`
- **Duplicate rows**: `0`
- **Host/system identifiers**: None (no `Source IP`, `Destination IP`, `Hostname`, or `System ID`)

## Actual Class Distribution
| Attack Type | Count | Share |
| --- | ---: | ---: |
| `Normal Traffic` | 9,993 | 99.93% |
| `Port Scanning` | 7 | 0.07% |

- **Imbalance ratio**: `1427.57:1`
- **Split (80:20, stratified, `random_state=42`)**: `8,000` train / `2,000` test (`1,999` `Normal Traffic`, `1` `Port Scanning`)
- **Train-test exact row overlap**: `0`

## Feature Groups (52 Numeric Features)
Includes `Destination Port`, `Flow Duration`, packet counts/lengths (`Fwd`/`Bwd`), flow/IAT rates & statistics (`Flow Bytes/s`, `Flow Packets/s`, `Flow IAT *`, `Fwd IAT *`, `Bwd IAT *`), header lengths, TCP flags (`FIN`, `PSH`, `ACK`), window sizes (`Init_Win_bytes_forward`, `Init_Win_bytes_backward`), `act_data_pkt_fwd`, `min_seg_size_forward`, and `Active`/`Idle` metrics.

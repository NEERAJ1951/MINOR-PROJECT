"""Input validation and preprocessing for single network log records."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

TARGET_LABEL_COLUMNS = {"label", "attack type", "target", "class"}


def validate_and_preprocess(
    log_record: dict[str, Any],
    feature_names: list[str],
    pipeline: Any,
    strict_features: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate a single log record dict and transform it with the saved training pipeline.

    - Strips any target-label columns so ground-truth labels are never used as inputs.
    - Rejects non-dict, empty, or completely incompatible records (0 known features).
    - Converts missing, non-numeric, or infinite values to NaN for safe training-pipeline imputation.
    - Never refits the preprocessor.
    """
    if not isinstance(log_record, dict):
        raise TypeError(
            f"log_record must be a dict of feature_name -> value; got {type(log_record).__name__}."
        )
    if not log_record:
        raise ValueError("log_record is empty.")

    cleaned_input: dict[str, Any] = {}
    ignored_target_cols: list[str] = []
    for raw_key, value in log_record.items():
        key = str(raw_key).strip()
        if key.lower() in TARGET_LABEL_COLUMNS:
            ignored_target_cols.append(key)
            continue
        cleaned_input[key] = value

    matched_features = [col for col in feature_names if col in cleaned_input]
    missing_features = [col for col in feature_names if col not in cleaned_input]

    if not matched_features:
        raise ValueError(
            "Incompatible log record: none of the expected model features were found. "
            f"Expected {len(feature_names)} features (e.g., {feature_names[:5]})."
        )

    if strict_features and missing_features:
        raise ValueError(
            f"Missing {len(missing_features)} required feature(s): {missing_features}"
        )

    row_values: dict[str, float] = {}
    invalid_fields: list[str] = []
    valid_numeric_count = 0

    for col in feature_names:
        if col not in cleaned_input:
            row_values[col] = np.nan
            continue

        val = cleaned_input[col]
        if val is None or (isinstance(val, str) and val.strip() == ""):
            row_values[col] = np.nan
            invalid_fields.append(col)
            continue

        try:
            num = float(val)
            if not math.isfinite(num):
                row_values[col] = np.nan
                invalid_fields.append(col)
            else:
                row_values[col] = num
                valid_numeric_count += 1
        except (TypeError, ValueError):
            row_values[col] = np.nan
            invalid_fields.append(col)

    if valid_numeric_count == 0:
        raise ValueError(
            "Incompatible log record: matched feature keys contained no valid finite numeric values."
        )

    df_aligned = pd.DataFrame([row_values], columns=feature_names)
    X_processed = np.asarray(pipeline.transform(df_aligned), dtype=np.float32)

    notes = {
        "matched_feature_count": len(matched_features),
        "missing_feature_count": len(missing_features),
        "invalid_fields": invalid_fields,
        "ignored_target_columns": ignored_target_cols,
    }
    return X_processed, notes

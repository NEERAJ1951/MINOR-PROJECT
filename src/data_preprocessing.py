"""Data loading, validation, cleaning, and leak-free preprocessing for CIC-IDS2017."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataset" / "raw"
PROCESSED_DIR = ROOT / "dataset" / "processed"
COMBINED_PATH = PROCESSED_DIR / "combined_dataset.csv"
CLEANED_FALLBACK_PATH = ROOT / "dataset" / "cleaned_data.csv"
SAMPLE_FALLBACK_PATH = ROOT / "MINOR-PROJECT" / "dataset" / "Processed" / "sample_data.csv"
MODELS_DIR = ROOT / "models"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"

# Identifiers/metadata that can leak host or time identity instead of traffic behavior.
IDENTIFIER_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Src IP",
    "Destination IP",
    "Dst IP",
    "Timestamp",
    "Unnamed: 0",
]

TARGET_CANDIDATES = ("Label", "Attack Type")


def resolve_dataset_source(strict: bool = False) -> tuple[str, list[Path]]:
    """Resolve the actual CIC-IDS2017 dataset path without generating fake data."""
    if COMBINED_PATH.is_file():
        return "processed_combined", [COMBINED_PATH]

    if RAW_DIR.is_dir():
        raw_csvs = sorted(RAW_DIR.glob("*.csv"))
        if raw_csvs:
            return "raw_csvs", raw_csvs

    if not strict:
        for fallback_name, fallback_path in (
            ("existing_cleaned", CLEANED_FALLBACK_PATH),
            ("existing_sample", SAMPLE_FALLBACK_PATH),
        ):
            if fallback_path.is_file():
                print(
                    "\n[NOTICE] Primary paths not found:\n"
                    f"  - {COMBINED_PATH}\n"
                    f"  - {RAW_DIR}\\*.csv\n"
                    f"Using existing actual project dataset: {fallback_path}"
                )
                return fallback_name, [fallback_path]

    raise FileNotFoundError(
        "No CIC-IDS2017 CSV dataset was found.\n"
        "Place your dataset CSV file(s) in one of these locations:\n"
        f"  1. {COMBINED_PATH}\n"
        f"  2. {RAW_DIR}\\*.csv\n"
        "No dummy/fake dataset will be generated."
    )


def _read_single_csv(path: Path) -> pd.DataFrame:
    """Safely read a CSV file with clear error messages for format or encoding issues."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    encodings = ("utf-8", "latin1", "cp1252")
    last_error: Exception | None = None

    for enc in encodings:
        try:
            df = pd.read_csv(path, low_memory=False, encoding=enc)
            df.columns = df.columns.str.strip()
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"CSV file is empty: {path}") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Invalid CSV format in {path}: {exc}") from exc
        except MemoryError as exc:
            raise MemoryError(
                f"Out of memory while reading {path}. "
                "Consider using a smaller subset or a machine with more RAM."
            ) from exc

    raise ValueError(f"Could not decode CSV file {path}: {last_error}")


def load_dataset(strict: bool = False) -> tuple[pd.DataFrame, str, list[Path]]:
    """Load dataset from resolved source(s) and print availability/format diagnostics."""
    print("\n============================================================")
    print("1. DATASET LOADING & VERIFICATION")
    print("============================================================")

    source_type, paths = resolve_dataset_source(strict=strict)
    dataframes: list[pd.DataFrame] = []

    for csv_path in paths:
        print(f"Loading CSV: {csv_path}")
        temp_df = _read_single_csv(csv_path)
        print(f"  -> Loaded shape: {temp_df.shape}, columns: {len(temp_df.columns)}")
        dataframes.append(temp_df)

    if len(dataframes) == 1:
        df = dataframes[0]
    else:
        common_cols = set(dataframes[0].columns)
        for frame in dataframes[1:]:
            common_cols &= set(frame.columns)
        if not common_cols:
            raise ValueError("Raw CSV files do not share common columns.")
        df = pd.concat(dataframes, ignore_index=True)

    if df.empty:
        raise ValueError("Loaded dataset contains 0 rows.")

    print(f"\nDataset loading status : SUCCESS ({source_type})")
    print(f"Dataset shape          : {df.shape}")
    print(f"Total records          : {len(df):,}")
    print(f"Total columns          : {len(df.columns)}")
    print(f"Column names           : {df.columns.tolist()}")
    return df, source_type, paths


def detect_target_column(df: pd.DataFrame) -> str:
    """Identify the target column ('Label' first, then verified 'Attack Type')."""
    for candidate in TARGET_CANDIDATES:
        if candidate in df.columns:
            if candidate != "Label":
                print(
                    f"\n[INFO] Target column 'Label' not found. "
                    f"Using verified dataset target column: '{candidate}'."
                )
            else:
                print("\n[INFO] Target column found: 'Label'")
            return candidate

    raise ValueError(
        "Missing target column ('Label'). "
        f"Available columns: {df.columns.tolist()}"
    )


def analyze_class_distribution(y: pd.Series, title: str = "Class Distribution") -> dict[str, Any]:
    """Print class counts, percentages, and imbalance ratio."""
    counts = y.value_counts()
    total = int(counts.sum())
    print(f"\n{title}:")
    for cls_name, cnt in counts.items():
        pct = (cnt / total * 100) if total else 0.0
        print(f"  - {cls_name:<25} {cnt:>10,} ({pct:6.2f}%)")

    max_cnt = int(counts.max())
    min_cnt = int(counts.min())
    imbalance_ratio = (max_cnt / min_cnt) if min_cnt > 0 else float("inf")
    print(f"Attack categories count: {len(counts)}")
    print(f"Imbalance ratio (max/min): {imbalance_ratio:.2f}:1")

    if min_cnt < 10:
        print(
            f"[WARNING] Very rare class detected (min count = {min_cnt}). "
            "Recall/precision on rare classes will have high variance."
        )
    elif imbalance_ratio >= 5.0:
        print(
            "[WARNING] Significant class imbalance detected. "
            "Class weighting / balanced sample weights will be applied during training."
        )

    return {
        "counts": {str(k): int(v) for k, v in counts.items()},
        "imbalance_ratio": float(imbalance_ratio),
        "min_class_count": min_cnt,
        "max_class_count": max_cnt,
    }


def inspect_and_clean_dataframe(
    df: pd.DataFrame, target_col: str
) -> tuple[pd.DataFrame, pd.Series, list[str], dict[str, Any]]:
    """Inspect data quality, remove identifiers & duplicates, and coerce numeric features."""
    print("\n============================================================")
    print("2. DATA QUALITY INSPECTION & CLEANING")
    print("============================================================")

    missing_total = int(df.isna().sum().sum())
    missing_by_col = df.isna().sum()
    missing_by_col = missing_by_col[missing_by_col > 0]
    duplicate_count = int(df.duplicated().sum())

    print(f"Missing values (raw)   : {missing_total:,}")
    if not missing_by_col.empty:
        print("Columns with missing values:")
        for col, cnt in missing_by_col.items():
            print(f"  - {col}: {int(cnt):,}")
    print(f"Duplicate records (raw): {duplicate_count:,}")

    cleaned = df.copy()
    cleaned[target_col] = cleaned[target_col].astype(str).str.strip()
    valid_target_mask = (
        cleaned[target_col].notna()
        & (cleaned[target_col] != "")
        & (cleaned[target_col].str.lower() != "nan")
    )
    dropped_bad_target = int((~valid_target_mask).sum())
    if dropped_bad_target:
        cleaned = cleaned.loc[valid_target_mask]
        print(f"Dropped rows with missing/invalid target: {dropped_bad_target:,}")

    # Remove duplicate records before splitting so identical rows do not leak across splits.
    rows_before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    dropped_dups = rows_before_dedup - len(cleaned)
    print(f"Duplicate rows removed : {dropped_dups:,}")

    # Separate target and drop non-generalizable identifier columns.
    y = cleaned[target_col].astype(str).str.strip()
    X = cleaned.drop(columns=[target_col])

    dropped_ids = [col for col in IDENTIFIER_COLUMNS if col in X.columns]
    if dropped_ids:
        print(f"Dropping identifier columns (leakage prevention): {dropped_ids}")
        X = X.drop(columns=dropped_ids)

    # Convert candidate feature columns to numeric; keep columns that have valid numbers.
    non_numeric_dropped: list[str] = []
    numeric_cols: dict[str, pd.Series] = {}
    for col in X.columns:
        series = pd.to_numeric(X[col], errors="coerce")
        if series.notna().any():
            numeric_cols[col] = series
        else:
            non_numeric_dropped.append(col)

    if non_numeric_dropped:
        print(f"Dropping non-numeric/empty columns: {non_numeric_dropped}")

    if not numeric_cols:
        raise ValueError("No valid numeric feature columns remained after cleaning.")

    X_num = pd.DataFrame(numeric_cols, index=X.index)

    inf_count = int(np.isinf(X_num.to_numpy(dtype=np.float64, na_value=np.nan)).sum())
    print(f"Infinite values found  : {inf_count:,} (replaced with NaN for train-only imputation)")
    X_num = X_num.replace([np.inf, -np.inf], np.nan)

    imbalance_info = analyze_class_distribution(y, title="Class Distribution (After Cleaning)")

    # Validate minimum training readiness.
    if len(X_num) < 10:
        raise ValueError(f"Insufficient training data: only {len(X_num)} valid rows available.")
    if y.nunique() < 2:
        raise ValueError(
            f"At least 2 attack/normal classes are required for training, found {y.nunique()}."
        )

    print(f"\nCleaned records        : {len(X_num):,}")
    print(f"Candidate features     : {X_num.shape[1]}")

    stats = {
        "missing_raw": missing_total,
        "duplicates_removed": dropped_dups,
        "infinite_replaced": inf_count,
        "identifiers_dropped": dropped_ids,
        "non_numeric_dropped": non_numeric_dropped,
        "dropped_bad_target": dropped_bad_target,
        "imbalance": imbalance_info,
    }
    return X_num, y, list(X_num.columns), stats


def build_preprocessor_pipeline() -> Pipeline:
    """Create leak-free preprocessing pipeline fit strictly on training data."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def save_preprocessing_artifacts(
    preprocessor: Pipeline,
    label_encoder: LabelEncoder,
    feature_names: list[str],
    target_col: str,
    source_paths: list[Path],
) -> None:
    """Persist fitted preprocessing pipeline, feature names, and label encoder."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    joblib.dump(
        {
            "pipeline": preprocessor,
            "feature_names": feature_names,
            "target_col": target_col,
            "source_paths": [str(p) for p in source_paths],
        },
        PREPROCESSOR_PATH,
    )
    print(f"Saved label encoder    : {LABEL_ENCODER_PATH}")
    print(f"Saved preprocessor     : {PREPROCESSOR_PATH}")


def preprocess_and_split(
    strict: bool = False,
    test_size: float = 0.20,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run full loading, validation, cleaning, 80:20 split, and leak-free preprocessing."""
    df, source_type, source_paths = load_dataset(strict=strict)
    target_col = detect_target_column(df)
    X_clean, y_clean, _, quality_stats = inspect_and_clean_dataframe(df, target_col)

    print("\n============================================================")
    print("3. LEAK-FREE PREPROCESSING & TRAIN-TEST SPLIT (80:20)")
    print("============================================================")

    min_class_count = int(y_clean.value_counts().min())
    stratify_y = y_clean if min_class_count >= 2 else None
    if stratify_y is None:
        print(
            "[WARNING] At least one class has fewer than 2 samples; "
            "falling back to non-stratified split."
        )

    X_train_df, X_test_df, y_train_str, y_test_str = train_test_split(
        X_clean,
        y_clean,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_y,
    )

    # Fit label encoder on training labels only (filter unseen test classes if unstratified).
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_str)

    known_classes = set(label_encoder.classes_)
    seen_mask = y_test_str.isin(known_classes)
    if not seen_mask.all():
        dropped_unseen = int((~seen_mask).sum())
        print(
            f"[WARNING] Dropping {dropped_unseen} test row(s) with class(es) absent from training set."
        )
        X_test_df = X_test_df.loc[seen_mask]
        y_test_str = y_test_str.loc[seen_mask]

    y_test = label_encoder.transform(y_test_str)

    # Drop features that are completely missing in the training split (fit on train only).
    valid_train_cols = [col for col in X_train_df.columns if X_train_df[col].notna().any()]
    dropped_all_nan_train = sorted(set(X_train_df.columns) - set(valid_train_cols))
    if dropped_all_nan_train:
        print(f"Dropping all-NaN training columns: {dropped_all_nan_train}")
        X_train_df = X_train_df[valid_train_cols]
        X_test_df = X_test_df[valid_train_cols]

    feature_names = list(X_train_df.columns)

    # Fit imputer + scaler strictly on X_train, then transform both splits.
    preprocessor = build_preprocessor_pipeline()
    X_train = np.asarray(preprocessor.fit_transform(X_train_df), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(X_test_df), dtype=np.float32)

    print(f"Training split shape   : {X_train.shape}")
    print(f"Testing split shape    : {X_test.shape}")
    print(f"Selected features      : {len(feature_names)}")
    print(f"Encoded classes        : {list(label_encoder.classes_)}")
    print("Preprocessing status   : COMPLETE (fitted strictly on training data)")

    # If raw CSVs were combined and combined_dataset.csv doesn't exist yet, persist it.
    if source_type == "raw_csvs" and not COMBINED_PATH.is_file():
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(COMBINED_PATH, index=False)
        print(f"Saved combined raw CSV : {COMBINED_PATH}")

    if save_artifacts:
        save_preprocessing_artifacts(
            preprocessor=preprocessor,
            label_encoder=label_encoder,
            feature_names=feature_names,
            target_col=target_col,
            source_paths=source_paths,
        )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "feature_names": feature_names,
        "target_col": target_col,
        "source_type": source_type,
        "source_paths": source_paths,
        "quality_stats": quality_stats,
        "raw_shape": df.shape,
        "cleaned_records": len(X_clean),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate, clean, and preprocess CIC-IDS2017 dataset."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require dataset/processed/combined_dataset.csv or dataset/raw/*.csv.",
    )
    args = parser.parse_args()
    preprocess_and_split(strict=args.strict, save_artifacts=True)


if __name__ == "__main__":
    main()

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "dataset"
CLEANED_PATH = OUTPUT_DIR / "cleaned_data.csv"


def find_sample_csv(root: Path) -> Path:
    """Locate sample_data.csv inside the project without scanning venv or .git."""
    preferred = root / "MINOR-PROJECT" / "dataset" / "Processed" / "sample_data.csv"
    if preferred.is_file():
        return preferred

    matches = [
        path
        for path in root.rglob("sample_data.csv")
        if "venv" not in path.parts and ".git" not in path.parts
    ]
    if not matches:
        raise FileNotFoundError(
            f"Could not find sample_data.csv anywhere under project root: {root}"
        )
    if len(matches) > 1:
        found = "\n".join(f"  - {p}" for p in matches)
        raise FileExistsError(
            f"Multiple sample_data.csv files found; please specify one:\n{found}"
        )
    return matches[0]


def detect_target_column(columns: list[str]) -> str:
    """Check for Label first, then known dataset target column Attack Type."""
    if "Label" in columns:
        print("\nTarget column check: 'Label' found.")
        return "Label"

    print("\nTarget column check: 'Label' does NOT exist.")
    if "Attack Type" in columns:
        print("Identified target column: 'Attack Type'")
        return "Attack Type"

    raise ValueError(
        "Neither 'Label' nor 'Attack Type' column was found. "
        f"Available columns: {columns}"
    )


def main() -> None:
    dataset_path = find_sample_csv(ROOT)
    print(f"Found dataset: {dataset_path}")

    df = pd.read_csv(dataset_path, low_memory=False)
    df.columns = df.columns.str.strip()

    print("\nDataset Loaded Successfully!")
    print("Dataset Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())

    print("\nFirst Five Rows:")
    print(df.head())

    # Inspect missing and infinite values before cleaning
    missing_before = df.isna().sum()
    missing_cols = missing_before[missing_before > 0]
    numeric_df = df.select_dtypes(include=[np.number])
    inf_count = int(np.isinf(numeric_df.to_numpy()).sum()) if not numeric_df.empty else 0

    print("\nMissing Values (total):", int(missing_before.sum()))
    if missing_cols.empty:
        print("No NaN/null values found.")
    else:
        print(missing_cols)
    print("Infinite Values (numeric columns):", inf_count)

    duplicate_count = int(df.duplicated().sum())
    print("Duplicate Rows:", duplicate_count)

    target_col = detect_target_column(df.columns.tolist())
    print(f"\nClass Distribution (before cleaning) for '{target_col}':")
    print(df[target_col].astype(str).str.strip().value_counts())

    # Clean dataset (without modifying the original file)
    print("\nCleaning Dataset...")
    cleaned_df = df.copy()
    cleaned_df[target_col] = cleaned_df[target_col].astype(str).str.strip()
    cleaned_df = cleaned_df.replace([np.inf, -np.inf], np.nan)

    rows_before_dropna = len(cleaned_df)
    cleaned_df = cleaned_df.dropna()
    dropped_missing = rows_before_dropna - len(cleaned_df)

    rows_before_dedup = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates()
    dropped_dups = rows_before_dedup - len(cleaned_df)

    print("Rows removed (NaN / Inf):", dropped_missing)
    print("Rows removed (Duplicates):", dropped_dups)
    print("Cleaned Dataset Shape:", cleaned_df.shape)
    print("Remaining Missing Values:", int(cleaned_df.isna().sum().sum()))

    print(f"\nClass Distribution (after cleaning) for '{target_col}':")
    print(cleaned_df[target_col].value_counts())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEANED_PATH, index=False)

    print(f"\nCleaned dataset saved to: {CLEANED_PATH}")
    print(f"Original dataset untouched at: {dataset_path}")


if __name__ == "__main__":
    main()

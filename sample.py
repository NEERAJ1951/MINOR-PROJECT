
import pandas as pd
from pathlib import Path

# Dataset folders
raw_folder = Path("dataset/raw")
output_folder = Path("dataset/Processed")

output_folder.mkdir(parents=True, exist_ok=True)

# Select one CSV file
files = list(raw_folder.glob("*.csv"))

if not files:
    raise FileNotFoundError("No CSV files found in dataset/raw")

file_path = files[0]

print("Reading:", file_path.name)

# Read only 10,000 rows
df = pd.read_csv(
    file_path,
    nrows=10000,
    low_memory=False
)

# Remove extra spaces in column names
df.columns = df.columns.str.strip()

# Save smaller CSV
output_path = output_folder / "sample_data.csv"

df.to_csv(output_path, index=False)

print("\nSample created successfully!")
print("Total rows:", len(df))
print("Total columns:", len(df.columns))
print("Saved at:", output_path)

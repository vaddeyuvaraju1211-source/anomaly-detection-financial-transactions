"""
Phase 1: Dataset Verification & Preparation Script.

Checks that the Kaggle Credit Card Fraud Detection dataset (`creditcard.csv`)
is placed correctly, validates expected columns, and prints summary statistics
for missing values, duplicate records, and class imbalance.

Usage:
    python src/check_dataset.py
"""

from pathlib import Path
import sys

# Resolve project root directory relative to this file (src/check_dataset.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"

EXPECTED_PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
EXPECTED_COLUMNS = ["Time"] + EXPECTED_PCA_COLUMNS + ["Amount", "Class"]


def inspect_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> int:
    """Validate and inspect the raw creditcard.csv dataset."""
    print("=" * 65)
    print("PHASE 1: CREDIT CARD FRAUD DATASET VERIFICATION")
    print("=" * 65)
    print(f"Checking path: {dataset_path}\n")

    if not dataset_path.exists():
        print("[ERROR] Dataset file not found!")
        print("\nPlease download the dataset from Kaggle:")
        print("  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print(f"\nExtract 'creditcard.csv' and place it at:\n  {dataset_path}")
        return 1

    try:
        import pandas as pd
    except ImportError:
        print("[ERROR] 'pandas' is not installed in this environment.")
        print("Activate your virtual environment and run:")
        print("  pip install -r requirements.txt")
        return 1

    print("[OK] File found. Loading CSV (this may take a few seconds)...")
    try:
        df = pd.read_csv(dataset_path)
    except Exception as exc:
        print(f"[ERROR] Failed to read CSV file: {exc}")
        return 1

    # 1. Basic shape
    rows, cols = df.shape
    print(f"\n1. Dataset Shape: {rows:,} rows x {cols} columns")

    # 2. Column verification
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    extra_cols = [col for col in df.columns if col not in EXPECTED_COLUMNS]
    if missing_cols:
        print(f"2. [WARNING] Missing expected columns: {missing_cols}")
    else:
        print("2. [OK] All 31 expected columns are present (Time, V1-V28, Amount, Class).")
    if extra_cols:
        print(f"   Extra columns found: {extra_cols}")

    # 3. Missing values
    total_missing = int(df.isna().sum().sum())
    print(f"\n3. Missing Values: {total_missing:,}")
    if total_missing > 0:
        cols_with_na = df.isna().sum()
        print(cols_with_na[cols_with_na > 0].to_string())

    # 4. Duplicate rows
    duplicate_count = int(df.duplicated().sum())
    duplicate_pct = (duplicate_count / rows * 100) if rows > 0 else 0.0
    print(f"\n4. Exact Duplicate Rows: {duplicate_count:,} ({duplicate_pct:.2f}%)")

    # 5. Class distribution (imbalance check)
    if "Class" in df.columns:
        class_counts = df["Class"].value_counts().sort_index()
        print("\n5. Class Distribution (0 = Normal, 1 = Fraud):")
        for label, count in class_counts.items():
            pct = (count / rows * 100) if rows > 0 else 0.0
            label_name = "Normal" if label == 0 else ("Fraud" if label == 1 else f"Unknown ({label})")
            print(f"   Class {label} ({label_name}): {count:,} ({pct:.4f}%)")

        if 0 in class_counts and 1 in class_counts and class_counts[1] > 0:
            ratio = class_counts[0] / class_counts[1]
            print(f"   Imbalance ratio (Normal : Fraud) = {ratio:.1f} : 1")

    # 6. Amount & Time summary
    if "Amount" in df.columns and "Time" in df.columns:
        print("\n6. Numeric Range Summary:")
        print(
            f"   Time   -> min: {df['Time'].min():,.1f}s | max: {df['Time'].max():,.1f}s "
            f"(~{df['Time'].max() / 3600:.1f} hours)"
        )
        print(
            f"   Amount -> min: {df['Amount'].min():,.2f} | median: {df['Amount'].median():,.2f} | "
            f"mean: {df['Amount'].mean():,.2f} | max: {df['Amount'].max():,.2f}"
        )

    # 7. First 3 rows preview
    print("\n7. Sample Preview (first 3 rows, key columns):")
    preview_cols = [c for c in ["Time", "V1", "V2", "V3", "Amount", "Class"] if c in df.columns]
    print(df[preview_cols].head(3).to_string(index=False))

    print("\n" + "=" * 65)
    print("[SUCCESS] Phase 1 dataset verification complete.")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(inspect_dataset())

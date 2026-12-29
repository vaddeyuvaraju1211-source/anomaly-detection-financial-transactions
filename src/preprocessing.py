"""
Phase 2: Data Preprocessing & Leakage-Free Pipeline Module.

Responsibilities:
- Load and validate raw transaction CSV datasets.
- Inspect missing values, exact duplicate rows, data types, and class balance.
- Clean the dataset (drop exact duplicates before splitting to prevent leakage).
- Separate input features (X) from target label (y) so Class is never an input.
- Perform stratified Train / Validation / Test splitting.
- Build a Scikit-learn preprocessing pipeline (median imputation + RobustScaler
  for Time and Amount, median imputation for PCA features V1-V28).
- Fit the preprocessor ONLY on training data to prevent data leakage.
- Save and load the fitted preprocessor with Joblib.

Run directly:
    python src/preprocessing.py
or as a module:
    python -m src.preprocessing
"""

from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import (
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    LABEL_ANOMALY,
    LABEL_NORMAL,
    PCA_FEATURES,
    PREPROCESSING_SUMMARY_PATH,
    PREPROCESSOR_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATASET_PATH,
    RAW_NUMERIC_SCALE_FEATURES,
    TARGET_COLUMN,
    TEST_SIZE,
    VALIDATION_SIZE,
)


@dataclass
class DatasetAudit:
    """Summary of raw dataset quality checks before modeling."""

    rows_raw: int
    columns_raw: int
    missing_values_total: int
    missing_by_column: dict[str, int]
    duplicate_rows: int
    duplicate_percentage: float
    rows_after_dedup: int
    invalid_target_rows: int
    normal_count_raw: int
    fraud_count_raw: int
    normal_count_clean: int
    fraud_count_clean: int
    fraud_percentage_clean: float
    imbalance_ratio_clean: float


@dataclass
class PreparedData:
    """Container holding leakage-free splits and the fitted preprocessor."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    X_train_scaled: np.ndarray
    X_val_scaled: np.ndarray
    X_test_scaled: np.ndarray
    preprocessor: ColumnTransformer
    audit: DatasetAudit


def load_dataset(csv_path: Path | str = RAW_DATASET_PATH) -> pd.DataFrame:
    """
    Load a financial transaction CSV file with clear error handling.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If the CSV is empty or cannot be parsed.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Download 'creditcard.csv' from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place it in 'data/raw/creditcard.csv'."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"The CSV file '{path}' is empty.") from exc
    except Exception as exc:
        raise ValueError(f"Could not read CSV file '{path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"The dataset '{path}' contains 0 rows.")

    return df


def validate_columns(
    df: pd.DataFrame,
    require_target: bool = True,
) -> list[str]:
    """
    Verify that required columns exist in the DataFrame.

    Args:
        df: Input transaction DataFrame.
        require_target: True for training/evaluation, False for inference uploads
                        where 'Class' might not be present.

    Returns:
        List of missing column names (empty if valid).
    """
    required = EXPECTED_COLUMNS if require_target else FEATURE_COLUMNS
    return [col for col in required if col not in df.columns]


def check_missing_values(df: pd.DataFrame) -> dict[str, int]:
    """Return a dictionary of {column_name: missing_count} for columns with NaNs."""
    na_counts = df.isna().sum()
    return {col: int(count) for col, count in na_counts.items() if count > 0}


def check_duplicates(df: pd.DataFrame) -> int:
    """Return the count of exact duplicate rows in the DataFrame."""
    return int(df.duplicated().sum())


def clean_dataset(
    df: pd.DataFrame,
    require_target: bool = True,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, DatasetAudit | None]:
    """
    Validate schema, convert features to numeric types, validate target labels,
    and remove exact duplicate records (when drop_duplicates=True).

    Note:
        Missing feature values are intentionally NOT imputed here using global
        dataset medians. Instead, median imputation happens inside the
        Scikit-learn Pipeline fitted ONLY on X_train to prevent data leakage.
    """
    missing_cols = validate_columns(df, require_target=require_target)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    cleaned = df.copy()
    rows_raw, cols_raw = cleaned.shape

    # Ensure feature columns are strictly numeric (invalid strings become NaN
    # and are imputed safely by the pipeline or rejected during API validation)
    for col in FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    missing_by_col = check_missing_values(cleaned)
    missing_total = sum(missing_by_col.values())
    duplicate_rows = check_duplicates(cleaned)
    duplicate_pct = (duplicate_rows / rows_raw * 100.0) if rows_raw > 0 else 0.0

    invalid_target_rows = 0
    normal_raw = 0
    fraud_raw = 0

    if require_target:
        cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
        valid_mask = cleaned[TARGET_COLUMN].isin([LABEL_NORMAL, LABEL_ANOMALY])
        invalid_target_rows = int((~valid_mask).sum())
        if invalid_target_rows > 0:
            cleaned = cleaned.loc[valid_mask].copy()
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

        normal_raw = int((cleaned[TARGET_COLUMN] == LABEL_NORMAL).sum())
        fraud_raw = int((cleaned[TARGET_COLUMN] == LABEL_ANOMALY).sum())

    # Remove exact duplicate rows BEFORE splitting so the same transaction
    # cannot leak across both training and test sets.
    if drop_duplicates and duplicate_rows > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    else:
        cleaned = cleaned.reset_index(drop=True)

    if not require_target:
        return cleaned, None

    rows_clean = len(cleaned)
    normal_clean = int((cleaned[TARGET_COLUMN] == LABEL_NORMAL).sum())
    fraud_clean = int((cleaned[TARGET_COLUMN] == LABEL_ANOMALY).sum())
    fraud_pct = (fraud_clean / rows_clean * 100.0) if rows_clean > 0 else 0.0
    imbalance_ratio = (normal_clean / fraud_clean) if fraud_clean > 0 else float("inf")

    audit = DatasetAudit(
        rows_raw=rows_raw,
        columns_raw=cols_raw,
        missing_values_total=missing_total,
        missing_by_column=missing_by_col,
        duplicate_rows=duplicate_rows,
        duplicate_percentage=round(duplicate_pct, 4),
        rows_after_dedup=rows_clean,
        invalid_target_rows=invalid_target_rows,
        normal_count_raw=normal_raw,
        fraud_count_raw=fraud_raw,
        normal_count_clean=normal_clean,
        fraud_count_clean=fraud_clean,
        fraud_percentage_clean=round(fraud_pct, 4),
        imbalance_ratio_clean=round(imbalance_ratio, 2),
    )
    return cleaned, audit


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate input features (X) and target label (y).
    Explicitly selects FEATURE_COLUMNS so 'Class' is NEVER passed as a feature.
    """
    missing_cols = validate_columns(df, require_target=True)
    if missing_cols:
        raise ValueError(f"Cannot split features/target; missing columns: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """
    Build the Scikit-learn preprocessing pipeline.

    Design rationale:
    - 'Time' and 'Amount': Median imputation + RobustScaler (uses median & IQR,
      making it far less sensitive to extreme financial amount outliers than
      StandardScaler).
    - 'V1'-'V28': Median imputation only (already PCA-transformed & centered;
      passthrough preserves their variance structure while still safely handling
      any missing values in future input records).
    - Column order is preserved deterministically via column list order:
      [Time, Amount, V1, ..., V28] -> consistent across training and inference!
    """
    scale_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    pca_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("time_amount", scale_pipeline, RAW_NUMERIC_SCALE_FEATURES),
            ("pca_features", pca_pipeline, PCA_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def get_transformed_feature_names() -> list[str]:
    """Return the exact feature order produced by build_preprocessor()."""
    return list(RAW_NUMERIC_SCALE_FEATURES) + list(PCA_FEATURES)


def split_train_val_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    val_size: float = VALIDATION_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """
    Create stratified Train / Validation / Test splits.

    Stratification guarantees that the rare fraud class keeps nearly the exact
    same proportion in train, validation, and test sets.
    """
    if test_size <= 0 or val_size <= 0 or (test_size + val_size) >= 1.0:
        raise ValueError("test_size and val_size must be positive and sum to < 1.0.")

    # Step 1: Hold out the final test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Step 2: Split remaining data into train and validation sets
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        stratify=y_temp,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def save_preprocessor(
    preprocessor: ColumnTransformer,
    output_path: Path | str = PREPROCESSOR_PATH,
) -> Path:
    """Persist the fitted preprocessor pipeline to disk using Joblib."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
    return path


def load_preprocessor(
    model_path: Path | str = PREPROCESSOR_PATH,
) -> ColumnTransformer:
    """Load the saved preprocessor pipeline from disk using Joblib."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved preprocessor not found at '{path}'. "
            "Run Phase 2/3 preprocessing & training first."
        )
    return joblib.load(path)


def transform_features(
    df: pd.DataFrame,
    preprocessor: ColumnTransformer,
) -> np.ndarray:
    """
    Apply a fitted preprocessor to new/unseen transaction records.
    Only selects FEATURE_COLUMNS (never touches 'Class' even if present).
    """
    missing_cols = validate_columns(df, require_target=False)
    if missing_cols:
        raise ValueError(f"Missing required feature columns for transform: {missing_cols}")

    feature_df = df[FEATURE_COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")

    return preprocessor.transform(feature_df)


def prepare_datasets(
    csv_path: Path | str = RAW_DATASET_PATH,
    save_artifacts: bool = False,
    random_state: int = RANDOM_STATE,
) -> PreparedData:
    """
    End-to-end leakage-free preprocessing workflow:
    1. Load raw CSV
    2. Validate & deduplicate (BEFORE splitting)
    3. Separate features X and target y
    4. Stratified split into train / validation / test
    5. Fit preprocessor ONLY on X_train
    6. Transform X_train, X_val, X_test
    7. Optionally save fitted preprocessor and JSON summary
    """
    raw_df = load_dataset(csv_path)
    cleaned_df, audit = clean_dataset(raw_df, require_target=True, drop_duplicates=True)
    assert audit is not None

    X, y = split_features_target(cleaned_df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        X, y, test_size=TEST_SIZE, val_size=VALIDATION_SIZE, random_state=random_state
    )

    # Fit ONLY on training data to strictly prevent data leakage
    preprocessor = build_preprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_val_scaled = preprocessor.transform(X_val)
    X_test_scaled = preprocessor.transform(X_test)

    if save_artifacts:
        save_preprocessor(preprocessor, PREPROCESSOR_PATH)
        save_preprocessing_summary(
            audit=audit,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            output_path=PREPROCESSING_SUMMARY_PATH,
        )

    return PreparedData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        X_train_scaled=X_train_scaled,
        X_val_scaled=X_val_scaled,
        X_test_scaled=X_test_scaled,
        preprocessor=preprocessor,
        audit=audit,
    )


def save_preprocessing_summary(
    audit: DatasetAudit,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    output_path: Path | str = PREPROCESSING_SUMMARY_PATH,
) -> Path:
    """Save a JSON audit summary of real dataset & split counts."""
    path = Path(output_path)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "audit": asdict(audit),
        "feature_columns": FEATURE_COLUMNS,
        "transformed_feature_order": get_transformed_feature_names(),
        "target_column": TARGET_COLUMN,
        "random_state": RANDOM_STATE,
        "splits": {
            "train": {
                "rows": int(len(y_train)),
                "normal": int((y_train == LABEL_NORMAL).sum()),
                "fraud": int((y_train == LABEL_ANOMALY).sum()),
                "fraud_pct": round(float(y_train.mean() * 100.0), 4),
            },
            "validation": {
                "rows": int(len(y_val)),
                "normal": int((y_val == LABEL_NORMAL).sum()),
                "fraud": int((y_val == LABEL_ANOMALY).sum()),
                "fraud_pct": round(float(y_val.mean() * 100.0), 4),
            },
            "test": {
                "rows": int(len(y_test)),
                "normal": int((y_test == LABEL_NORMAL).sum()),
                "fraud": int((y_test == LABEL_ANOMALY).sum()),
                "fraud_pct": round(float(y_test.mean() * 100.0), 4),
            },
        },
    }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path


def main() -> int:
    print("=" * 68)
    print("PHASE 2: DATA PREPROCESSING & LEAKAGE-FREE PIPELINE")
    print("=" * 68)

    try:
        data = prepare_datasets(RAW_DATASET_PATH, save_artifacts=True)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] {exc}")
        return 1

    a = data.audit
    print("\n1. Raw Dataset Audit:")
    print(f"   Raw Shape               : {a.rows_raw:,} rows x {a.columns_raw} columns")
    print(f"   Missing Values          : {a.missing_values_total:,}")
    if a.missing_by_column:
        print(f"   Columns with Missing    : {a.missing_by_column}")
    print(
        f"   Exact Duplicate Rows    : {a.duplicate_rows:,} ({a.duplicate_percentage:.4f}%)"
    )
    print(f"   Invalid Target Rows     : {a.invalid_target_rows:,}")
    print(f"   Cleaned Rows (deduped)  : {a.rows_after_dedup:,}")

    print("\n2. Class Distribution (Cleaned Dataset):")
    print(f"   Normal (Class 0)        : {a.normal_count_clean:,}")
    print(f"   Fraud  (Class 1)        : {a.fraud_count_clean:,} ({a.fraud_percentage_clean:.4f}%)")
    print(f"   Imbalance Ratio         : {a.imbalance_ratio_clean:.2f} : 1 (Normal : Fraud)")

    print("\n3. Stratified Train / Validation / Test Split (No Data Leakage):")
    for name, y_split in [
        ("Train     ", data.y_train),
        ("Validation", data.y_val),
        ("Test      ", data.y_test),
    ]:
        fraud_n = int((y_split == LABEL_ANOMALY).sum())
        normal_n = int((y_split == LABEL_NORMAL).sum())
        print(
            f"   {name}: {len(y_split):>7,} rows | Normal: {normal_n:>7,} | "
            f"Fraud: {fraud_n:>4} ({y_split.mean() * 100:.4f}%)"
        )

    print("\n4. Scaled Matrix Shapes (preprocessor fitted ONLY on X_train):")
    print(f"   X_train_scaled : {data.X_train_scaled.shape}")
    print(f"   X_val_scaled   : {data.X_val_scaled.shape}")
    print(f"   X_test_scaled  : {data.X_test_scaled.shape}")
    print(f"   Target 'Class' included as input feature? {'Class' in FEATURE_COLUMNS}")

    print("\n5. Saved Artifacts:")
    print(f"   Preprocessor   : {PREPROCESSOR_PATH}")
    print(f"   Audit Summary  : {PREPROCESSING_SUMMARY_PATH}")
    print("\n" + "=" * 68)
    print("[SUCCESS] Phase 2 preprocessing completed cleanly.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

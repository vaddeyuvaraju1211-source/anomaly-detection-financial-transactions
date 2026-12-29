"""
Phase 4: Python Prediction & Validation Backend Service.

Bridges the Streamlit frontend (or CLI/tests) with:
- Input validation (strict numeric checks, no NaN/Inf, no negative amount/time)
- Leakage-free preprocessing (reuses `models/preprocessor.joblib`)
- Saved ML models (`isolation_forest`, `local_outlier_factor`, `random_forest`)
- Risk categorization (`Low`, `Medium`, `High`)
- SQLite persistence (`src/database.py`)
- Safe privacy handling (strips extraneous personal fields before saving)
"""

from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DB_PATH, FEATURE_COLUMNS, PCA_FEATURES
from src.database import (
    generate_transaction_id,
    init_db,
    insert_batch_predictions,
    insert_transaction_prediction,
)
from src.model_utils import (
    MODEL_DISPLAY_NAMES,
    MODEL_KEY_IF,
    MODEL_PATHS,
    ModelArtifacts,
    load_all_artifacts,
    predict_dataframe,
)

DISCLAIMER_TEXT = (
    "Notice: Machine learning predictions indicate statistical anomalies only "
    "and are NOT proof of fraud. Verify suspicious transactions through human review."
)

# Guardrail against accidental huge file uploads exhausting laptop RAM
MAX_BATCH_ROWS = 50_000


def validate_single_transaction(tx_data: dict[str, Any]) -> dict[str, float]:
    """
    Validate and sanitize a single transaction dictionary.

    Checks:
    - All 30 required feature keys exist (`Time`, `V1`-`V28`, `Amount`).
    - Every value is numeric and finite (no strings, NaN, inf, or -inf).
    - `Time` and `Amount` are non-negative.
    - Extra unrelated/sensitive keys (e.g., card numbers, names) are discarded.
    """
    if not isinstance(tx_data, dict):
        raise ValueError("Transaction input must be a dictionary of feature values.")

    missing = [col for col in FEATURE_COLUMNS if col not in tx_data]
    if missing:
        raise ValueError(f"Missing required transaction fields: {missing}")

    cleaned: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        raw_val = tx_data[col]
        if isinstance(raw_val, bool):
            raise ValueError(f"Field '{col}' must be a valid number, not boolean.")
        try:
            num = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{col}' must be a valid number (got {raw_val!r}).") from exc

        if not math.isfinite(num):
            raise ValueError(f"Field '{col}' must be finite (no NaN or Infinity).")

        cleaned[col] = num

    if cleaned["Time"] < 0:
        raise ValueError("Transaction 'Time' cannot be negative.")
    if cleaned["Amount"] < 0:
        raise ValueError("Transaction 'Amount' cannot be negative.")

    return cleaned


def validate_batch_dataframe(
    df: pd.DataFrame,
    max_rows: int = MAX_BATCH_ROWS,
) -> pd.DataFrame:
    """
    Validate an uploaded batch CSV DataFrame before inference.

    - Ensures DataFrame is non-empty and within `max_rows`.
    - Ensures all 30 required feature columns (`Time`, `V1`-`V28`, `Amount`) exist.
    - Discards any extra/sensitive non-feature columns before inference (keeps
      only `FEATURE_COLUMNS`, so `Class` is never passed as an input feature).
    - Converts features to numeric values and rejects negative Amount/Time rows.
    """
    if df is None or df.empty:
        raise ValueError("Uploaded CSV dataset is empty.")

    if len(df) > max_rows:
        raise ValueError(
            f"Uploaded dataset has {len(df):,} rows, exceeding the safe limit of {max_rows:,} rows."
        )

    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Uploaded CSV is missing required columns: {missing_cols}. "
            "Expected: Time, V1 through V28, and Amount."
        )

    sanitized = df[FEATURE_COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        sanitized[col] = pd.to_numeric(sanitized[col], errors="coerce")

    if (sanitized["Amount"].dropna() < 0).any():
        raise ValueError("Dataset contains negative transaction 'Amount' values.")
    if (sanitized["Time"].dropna() < 0).any():
        raise ValueError("Dataset contains negative transaction 'Time' values.")

    return sanitized


def predict_single_transaction(
    tx_data: dict[str, Any],
    model_key: str = MODEL_KEY_IF,
    save_to_db: bool = True,
    source: str = "manual",
    artifacts: ModelArtifacts | None = None,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """
    End-to-end backend handler for a single transaction check:
    1. Validate transaction fields
    2. Load saved preprocessor & trained model (if not already provided)
    3. Run inference using the exact training preprocessing pipeline
    4. Assign risk category (`Low`, `Medium`, `High`)
    5. Optionally save record, prediction & alert into SQLite
    6. Return structured result dictionary
    """
    if model_key not in MODEL_PATHS:
        raise ValueError(
            f"Unsupported model '{model_key}'. Choose from {list(MODEL_PATHS.keys())}."
        )

    cleaned = validate_single_transaction(tx_data)
    loaded = artifacts if artifacts is not None else load_all_artifacts()

    df_one = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    pred_df = predict_dataframe(df_one, model_key=model_key, artifacts=loaded)
    row = pred_df.iloc[0]

    tx_id = generate_transaction_id("TXN")
    pca_only = {col: cleaned[col] for col in PCA_FEATURES}

    db_meta: dict[str, Any] = {"saved": False, "prediction_id": None, "alert_id": None}
    if save_to_db:
        init_db(db_path)
        stored = insert_transaction_prediction(
            tx_time=cleaned["Time"],
            amount=cleaned["Amount"],
            pca_features=pca_only,
            model_key=model_key,
            model_name=MODEL_DISPLAY_NAMES[model_key],
            predicted_label=int(row["predicted_label"]),
            prediction_status=str(row["prediction_status"]),
            anomaly_score=float(row["anomaly_score"]),
            risk_level=str(row["risk_level"]),
            source=source,
            transaction_id=tx_id,
            db_path=db_path,
        )
        db_meta = {
            "saved": True,
            "prediction_id": stored["prediction_id"],
            "alert_id": stored["alert_id"],
            "created_at": stored["created_at"],
        }

    return {
        "transaction_id": tx_id,
        "tx_time": cleaned["Time"],
        "amount": cleaned["Amount"],
        "model_key": model_key,
        "model_name": str(row["model_used"]),
        "predicted_label": int(row["predicted_label"]),
        "prediction_status": str(row["prediction_status"]),
        "anomaly_score": float(row["anomaly_score"]),
        "risk_level": str(row["risk_level"]),
        "database": db_meta,
        "disclaimer": DISCLAIMER_TEXT,
    }


def predict_batch_transactions(
    df: pd.DataFrame,
    model_key: str = MODEL_KEY_IF,
    save_to_db: bool = True,
    source: str = "csv_upload",
    max_db_save_rows: int = 5_000,
    artifacts: ModelArtifacts | None = None,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """
    End-to-end backend handler for uploaded CSV batches:
    1. Validate columns, size, and numeric types (ignores sensitive extra columns)
    2. Run prediction with the saved preprocessor & model
    3. Compute summary counts (total, normal, suspicious, risk breakdown)
    4. Optionally persist up to `max_db_save_rows` into SQLite cleanly
    """
    if model_key not in MODEL_PATHS:
        raise ValueError(
            f"Unsupported model '{model_key}'. Choose from {list(MODEL_PATHS.keys())}."
        )

    sanitized_df = validate_batch_dataframe(df)
    loaded = artifacts if artifacts is not None else load_all_artifacts()
    pred_df = predict_dataframe(sanitized_df, model_key=model_key, artifacts=loaded)

    tx_ids = [generate_transaction_id("CSV") for _ in range(len(pred_df))]
    pred_df.insert(0, "transaction_id", tx_ids)

    total_rows = int(len(pred_df))
    suspicious_count = int((pred_df["predicted_label"] == 1).sum())
    normal_count = total_rows - suspicious_count

    db_summary = {"saved_rows": 0, "alerts_created": 0, "truncated_for_db": False}
    if save_to_db and total_rows > 0:
        save_slice = pred_df.head(max_db_save_rows)
        db_summary["truncated_for_db"] = total_rows > max_db_save_rows

        records_to_insert: list[dict[str, Any]] = []
        for idx, row in save_slice.iterrows():
            pca_vals = {
                col: float(0.0 if pd.isna(row[col]) else row[col])
                for col in PCA_FEATURES
            }
            records_to_insert.append(
                {
                    "transaction_id": str(row["transaction_id"]),
                    "tx_time": float(0.0 if pd.isna(row["Time"]) else row["Time"]),
                    "amount": float(0.0 if pd.isna(row["Amount"]) else row["Amount"]),
                    "pca_features": pca_vals,
                    "source": source,
                    "model_key": model_key,
                    "model_name": str(row["model_used"]),
                    "predicted_label": int(row["predicted_label"]),
                    "prediction_status": str(row["prediction_status"]),
                    "anomaly_score": float(row["anomaly_score"]),
                    "risk_level": str(row["risk_level"]),
                }
            )
        insert_res = insert_batch_predictions(records_to_insert, db_path=db_path)
        db_summary["saved_rows"] = insert_res["inserted"]
        db_summary["alerts_created"] = insert_res["alerts_created"]

    return {
        "predictions_df": pred_df,
        "summary": {
            "total_transactions": total_rows,
            "normal_count": normal_count,
            "suspicious_count": suspicious_count,
            "suspicious_rate_pct": round((suspicious_count / total_rows * 100.0), 2),
            "high_risk_count": int((pred_df["risk_level"] == "High").sum()),
            "medium_risk_count": int((pred_df["risk_level"] == "Medium").sum()),
            "low_risk_count": int((pred_df["risk_level"] == "Low").sum()),
            "model_used": MODEL_DISPLAY_NAMES[model_key],
            "database": db_summary,
        },
        "disclaimer": DISCLAIMER_TEXT,
    }

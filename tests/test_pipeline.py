"""
Automated Tests for Preprocessing, ML Pipeline, Model I/O, Backend & CSV Uploads.

Note:
    These unit tests construct tiny in-memory SYNTHETIC fixture arrays purely to
    verify code logic (column validation, imputation, label mapping, Joblib
    persistence, and prediction formatting). They are NOT experimental results
    and do NOT substitute for running `python src/train.py` on `creditcard.csv`.

Run with:
    pytest
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor

from src.backend import (
    predict_batch_transactions,
    predict_single_transaction,
    validate_batch_dataframe,
    validate_single_transaction,
)
from src.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.evaluation import evaluate_predictions
from src.model_utils import (
    MODEL_KEY_IF,
    MODEL_KEY_LOF,
    MODEL_KEY_RF,
    ModelArtifacts,
    load_model,
    map_unsupervised_predictions,
    save_model,
)
from src.preprocessing import (
    build_preprocessor,
    check_missing_values,
    clean_dataset,
    load_dataset,
    prepare_datasets,
    split_features_target,
)


def _make_unit_test_dataframe(n_normal: int = 80, n_fraud: int = 12) -> pd.DataFrame:
    """Create a tiny in-memory fixture DataFrame solely for unit testing logic."""
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n_normal):
        row = {col: float(rng.normal(0.0, 0.5)) for col in FEATURE_COLUMNS}
        row["Time"] = float(i * 10)
        row["Amount"] = float(abs(rng.normal(40.0, 15.0)))
        row[TARGET_COLUMN] = 0
        rows.append(row)

    for i in range(n_fraud):
        row = {col: float(rng.normal(6.0, 0.5)) for col in FEATURE_COLUMNS}
        row["Time"] = float((n_normal + i) * 10)
        row["Amount"] = float(abs(rng.normal(1200.0, 100.0)))
        row[TARGET_COLUMN] = 1
        rows.append(row)

    return pd.DataFrame(rows)


def _build_fixture_artifacts(df: pd.DataFrame) -> ModelArtifacts:
    X, y = split_features_target(df)
    preprocessor = build_preprocessor()
    X_scaled = preprocessor.fit_transform(X)

    iso = IsolationForest(n_estimators=50, contamination=0.12, random_state=42).fit(X_scaled)
    lof = LocalOutlierFactor(n_neighbors=10, contamination=0.12, novelty=True).fit(X_scaled)
    rf = RandomForestClassifier(
        n_estimators=50, class_weight="balanced_subsample", random_state=42
    ).fit(X_scaled, y)

    metadata = {
        "models": {MODEL_KEY_RF: {"selected_threshold": 0.5}},
        "score_quantiles": {
            MODEL_KEY_IF: {"p95": 0.0, "p99": 0.08},
            MODEL_KEY_LOF: {"p95": 0.0, "p99": 0.5},
        },
    }
    return ModelArtifacts(
        preprocessor=preprocessor,
        models={MODEL_KEY_IF: iso, MODEL_KEY_LOF: lof, MODEL_KEY_RF: rf},
        metadata=metadata,
    )


def test_load_dataset_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(Path("does_not_exist_12345.csv"))


def test_load_dataset_empty_csv_raises(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(empty_csv)


def test_missing_values_detected_and_imputed_without_crash(tmp_path: Path) -> None:
    df = _make_unit_test_dataframe()
    df.loc[0, "Amount"] = np.nan
    df.loc[1, "V1"] = np.nan

    missing = check_missing_values(df)
    assert missing["Amount"] == 1
    assert missing["V1"] == 1

    csv_path = tmp_path / "fixture.csv"
    df.to_csv(csv_path, index=False)

    prepared = prepare_datasets(csv_path, save_artifacts=False)
    assert not np.isnan(prepared.X_train_scaled).any()
    assert not np.isnan(prepared.X_val_scaled).any()
    assert not np.isnan(prepared.X_test_scaled).any()
    assert TARGET_COLUMN not in prepared.X_train.columns


def test_duplicate_removal_happens_before_split() -> None:
    df = _make_unit_test_dataframe(n_normal=20, n_fraud=5)
    df_with_dup = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)
    cleaned, audit = clean_dataset(df_with_dup, require_target=True, drop_duplicates=True)
    assert audit is not None
    assert audit.duplicate_rows == 2
    assert len(cleaned) == len(df)


def test_unsupervised_label_mapping() -> None:
    raw = np.array([1, 1, -1, 1, -1])
    mapped = map_unsupervised_predictions(raw)
    assert mapped.tolist() == [0, 0, 1, 0, 1]


def test_invalid_single_transaction_inputs_rejected() -> None:
    valid_tx = {col: 0.0 for col in FEATURE_COLUMNS}
    valid_tx["Amount"] = 50.0
    valid_tx["Time"] = 100.0
    assert validate_single_transaction(valid_tx)["Amount"] == 50.0

    bad_neg = dict(valid_tx, Amount=-5.0)
    with pytest.raises(ValueError):
        validate_single_transaction(bad_neg)

    bad_str = dict(valid_tx, V1="not_a_number")
    with pytest.raises(ValueError):
        validate_single_transaction(bad_str)

    bad_nan = dict(valid_tx, V2=float("nan"))
    with pytest.raises(ValueError):
        validate_single_transaction(bad_nan)

    bad_bool = dict(valid_tx, V3=True)
    with pytest.raises(ValueError):
        validate_single_transaction(bad_bool)

    missing_field = {k: v for k, v in valid_tx.items() if k != "V28"}
    with pytest.raises(ValueError):
        validate_single_transaction(missing_field)


def test_model_save_and_load_round_trip(tmp_path: Path) -> None:
    df = _make_unit_test_dataframe()
    X, _ = split_features_target(df)
    model = IsolationForest(n_estimators=10, random_state=42).fit(X)

    model_path = tmp_path / "iso.joblib"
    save_model(model, model_path)
    reloaded = load_model(model_path)

    assert np.array_equal(model.predict(X), reloaded.predict(X))

    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing_model.joblib")


def test_normal_and_suspicious_predictions_and_batch_upload() -> None:
    df = _make_unit_test_dataframe()
    artifacts = _build_fixture_artifacts(df)

    normal_tx = {col: 0.0 for col in FEATURE_COLUMNS}
    normal_tx["Time"] = 10.0
    normal_tx["Amount"] = 35.0

    suspicious_tx = {col: 6.5 for col in FEATURE_COLUMNS}
    suspicious_tx["Time"] = 500.0
    suspicious_tx["Amount"] = 1500.0

    with tempfile.TemporaryDirectory() as td:
        db_file = Path(td) / "pipe_test.db"

        res_norm = predict_single_transaction(
            normal_tx, model_key=MODEL_KEY_RF, save_to_db=True, artifacts=artifacts, db_path=db_file
        )
        res_susp = predict_single_transaction(
            suspicious_tx, model_key=MODEL_KEY_RF, save_to_db=True, artifacts=artifacts, db_path=db_file
        )
        assert res_norm["predicted_label"] == 0
        assert res_norm["prediction_status"] == "Normal"
        assert res_susp["predicted_label"] == 1
        assert res_susp["prediction_status"] == "Suspicious"
        assert res_susp["database"]["alert_id"] is not None

        # Batch CSV validation strips extra/target columns
        batch_in = df.copy()
        batch_in["cardholder_name"] = "REDACTED"
        sanitized = validate_batch_dataframe(batch_in)
        assert TARGET_COLUMN not in sanitized.columns
        assert "cardholder_name" not in sanitized.columns

        batch_out = predict_batch_transactions(
            batch_in, model_key=MODEL_KEY_IF, save_to_db=True, artifacts=artifacts, db_path=db_file
        )
        assert batch_out["summary"]["total_transactions"] == len(batch_in)
        assert len(batch_out["predictions_df"]) == len(batch_in)


def test_evaluation_metrics_structure() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.6, 0.9, 0.4])
    m = evaluate_predictions(y_true, y_pred, scores, MODEL_KEY_RF)
    assert m["confusion_matrix"]["tn"] == 2
    assert m["confusion_matrix"]["fp"] == 1
    assert m["confusion_matrix"]["fn"] == 1
    assert m["confusion_matrix"]["tp"] == 1
    assert 0.0 <= m["pr_auc"] <= 1.0

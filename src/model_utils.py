"""
Phase 3: Model Saving, Loading & Prediction Utilities.

Provides clean, reusable functions separate from training so that the backend,
Streamlit dashboard, CLI scripts, and automated tests all share the exact same:
- Joblib saving/loading logic
- Unsupervised label mapping (-1 -> 1 Anomaly, 1 -> 0 Normal)
- Continuous anomaly scoring (higher score = MORE suspicious)
- Risk level assignment (Low / Medium / High)
- Preprocessing pipeline (always loads the fitted `models/preprocessor.joblib`)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from src.config import (
    ISOLATION_FOREST_PATH,
    LABEL_ANOMALY,
    LABEL_NORMAL,
    LOF_MODEL_PATH,
    MODEL_METADATA_PATH,
    PREPROCESSOR_PATH,
    RANDOM_FOREST_PATH,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
)
from src.preprocessing import load_preprocessor, transform_features

MODEL_KEY_IF = "isolation_forest"
MODEL_KEY_LOF = "local_outlier_factor"
MODEL_KEY_RF = "random_forest"

MODEL_DISPLAY_NAMES: dict[str, str] = {
    MODEL_KEY_IF: "Isolation Forest",
    MODEL_KEY_LOF: "Local Outlier Factor",
    MODEL_KEY_RF: "Random Forest",
}

MODEL_PATHS: dict[str, Path] = {
    MODEL_KEY_IF: ISOLATION_FOREST_PATH,
    MODEL_KEY_LOF: LOF_MODEL_PATH,
    MODEL_KEY_RF: RANDOM_FOREST_PATH,
}


@dataclass
class ModelArtifacts:
    """Loaded preprocessor, trained models, and training metadata."""

    preprocessor: ColumnTransformer
    models: dict[str, Any]
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Saving & Loading Functions
# ---------------------------------------------------------------------------
def save_model(model: Any, output_path: Path | str) -> Path:
    """Save a trained Scikit-learn model to disk using Joblib."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(model_path: Path | str) -> Any:
    """Load a saved Scikit-learn model from disk using Joblib."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{path}'. "
            "Run 'python src/train.py' to train and save the models first."
        )
    return joblib.load(path)


def save_metadata(metadata: dict[str, Any], output_path: Path | str = MODEL_METADATA_PATH) -> Path:
    """Save model metadata (thresholds, score quantiles, params) as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def load_metadata(metadata_path: Path | str = MODEL_METADATA_PATH) -> dict[str, Any]:
    """Load model metadata JSON generated during training."""
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at '{path}'. "
            "Run 'python src/train.py' first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_artifacts() -> ModelArtifacts:
    """Load the saved preprocessor, all three models, and metadata together."""
    preprocessor = load_preprocessor(PREPROCESSOR_PATH)
    models = {key: load_model(path) for key, path in MODEL_PATHS.items()}
    metadata = load_metadata(MODEL_METADATA_PATH)
    return ModelArtifacts(preprocessor=preprocessor, models=models, metadata=metadata)


# ---------------------------------------------------------------------------
# Label Mapping & Scoring Functions
# ---------------------------------------------------------------------------
def map_unsupervised_predictions(raw_preds: np.ndarray) -> np.ndarray:
    """
    Map Scikit-learn unsupervised outlier outputs to project binary labels.

    Scikit-learn convention (IsolationForest, LocalOutlierFactor):
         1 -> Inlier  (Normal)
        -1 -> Outlier (Anomaly)

    Project convention:
         0 -> Normal
         1 -> Suspicious / Anomaly
    """
    arr = np.asarray(raw_preds)
    return np.where(arr == -1, LABEL_ANOMALY, LABEL_NORMAL).astype(int)


def compute_model_outputs(
    model: Any,
    model_key: str,
    X_scaled: np.ndarray,
    rf_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate binary predictions and continuous anomaly scores for any model.

    Always enforces:
    - y_pred: 0 = Normal, 1 = Suspicious / Anomaly
    - anomaly_score: Higher value = MORE suspicious
      * Isolation Forest & LOF: negated decision_function (-score)
      * Random Forest: predicted fraud probability P(Class = 1)
    """
    if model_key in (MODEL_KEY_IF, MODEL_KEY_LOF):
        raw_preds = model.predict(X_scaled)
        y_pred = map_unsupervised_predictions(raw_preds)
        # decision_function returns negative values for outliers; negate so higher = more anomalous
        anomaly_scores = -np.asarray(model.decision_function(X_scaled), dtype=float)
        return y_pred, anomaly_scores

    if model_key == MODEL_KEY_RF:
        proba = np.asarray(model.predict_proba(X_scaled)[:, 1], dtype=float)
        y_pred = (proba >= rf_threshold).astype(int)
        return y_pred, proba

    raise ValueError(
        f"Unsupported model key '{model_key}'. "
        f"Expected one of: {list(MODEL_PATHS.keys())}."
    )


def assign_risk_level(
    score: float,
    model_key: str,
    metadata: dict[str, Any] | None = None,
    predicted_label: int | None = None,
) -> str:
    """
    Convert a continuous anomaly score into a human-readable risk category.

    For Random Forest (probability in [0, 1]):
        < 0.30        -> Low
        0.30 to <0.70 -> Medium
        >= 0.70       -> High

    For unsupervised models (Isolation Forest / LOF):
        Scikit-learn shifts `decision_function` so the anomaly boundary is 0.0
        (after negation: score > 0.0 means predicted Suspicious / Anomaly).
        Aligning risk bands with that boundary prevents confusing labels such
        as "Normal" with "High" risk:
        - predicted_label == 1 (or score > 0.0) -> High
        - borderline Normal (score >= p95)      -> Medium
        - typical Normal (score < p95)          -> Low
    """
    if model_key == MODEL_KEY_RF:
        if score >= 0.70:
            return RISK_HIGH
        if score >= 0.30:
            return RISK_MEDIUM
        return RISK_LOW

    quantiles = (
        metadata.get("score_quantiles", {}).get(model_key, {})
        if metadata
        else {}
    )
    med_thresh = float(quantiles.get("p95", -0.1))

    if predicted_label == LABEL_ANOMALY or score > 0.0:
        return RISK_HIGH
    if score >= med_thresh:
        return RISK_MEDIUM
    return RISK_LOW


def predict_dataframe(
    df: pd.DataFrame,
    model_key: str = MODEL_KEY_IF,
    artifacts: ModelArtifacts | None = None,
) -> pd.DataFrame:
    """
    Run end-to-end prediction on a raw transaction DataFrame.

    Always applies the exact same saved preprocessing pipeline used in training
    and never reads the target 'Class' column as an input feature.

    Returns a copy of the input rows enriched with:
        - predicted_label (0 or 1)
        - prediction_status ("Normal" or "Suspicious")
        - anomaly_score (float; higher = more suspicious)
        - risk_level ("Low", "Medium", or "High")
        - model_used (display name)
    """
    if model_key not in MODEL_PATHS:
        raise ValueError(
            f"Unknown model '{model_key}'. Choose from {list(MODEL_PATHS.keys())}."
        )

    loaded = artifacts if artifacts is not None else load_all_artifacts()
    X_scaled = transform_features(df, loaded.preprocessor)

    rf_threshold = float(
        loaded.metadata.get("models", {})
        .get(MODEL_KEY_RF, {})
        .get("selected_threshold", 0.5)
    )
    y_pred, scores = compute_model_outputs(
        model=loaded.models[model_key],
        model_key=model_key,
        X_scaled=X_scaled,
        rf_threshold=rf_threshold,
    )

    result = df.copy()
    result["predicted_label"] = y_pred
    result["prediction_status"] = np.where(
        y_pred == LABEL_ANOMALY, "Suspicious", "Normal"
    )
    result["anomaly_score"] = np.round(scores, 6)
    result["risk_level"] = [
        assign_risk_level(float(s), model_key, loaded.metadata, int(lbl))
        for s, lbl in zip(scores, y_pred)
    ]
    result["model_used"] = MODEL_DISPLAY_NAMES[model_key]
    return result

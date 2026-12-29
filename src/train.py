"""
Phase 3: Model Training, Evaluation & Joblib Persistence Script.

Trains three complementary models using the leakage-free Phase 2 preprocessor:
1. Isolation Forest (Primary Unsupervised Anomaly Detection)
2. Local Outlier Factor with novelty=True (Secondary Unsupervised Anomaly Detection)
3. Random Forest Classifier with class_weight='balanced_subsample' (Supervised Fraud Model)

Strict anti-leakage rules:
- Target column 'Class' is NEVER passed as an input feature.
- Unsupervised models (IF, LOF) fit ONLY on X_train_scaled (no labels used in fitting).
- Random Forest threshold is tuned ONLY on the validation set, never the test set.
- Final comparison metrics are computed on the completely held-out test set.

Run directly:
    python src/train.py
or as a module:
    python -m src.train
"""

from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor

from src.config import (
    EVALUATION_METRICS_PATH,
    FIGURES_DIR,
    ISOLATION_FOREST_PATH,
    LOF_MODEL_PATH,
    MODEL_COMPARISON_CSV_PATH,
    MODEL_METADATA_PATH,
    PREPROCESSOR_PATH,
    RANDOM_FOREST_PATH,
    RANDOM_STATE,
    RAW_DATASET_PATH,
)
from src.evaluation import (
    build_comparison_dataframe,
    evaluate_predictions,
    find_best_f1_threshold,
    save_evaluation_reports,
)
from src.model_utils import (
    MODEL_DISPLAY_NAMES,
    MODEL_KEY_IF,
    MODEL_KEY_LOF,
    MODEL_KEY_RF,
    compute_model_outputs,
    save_metadata,
    save_model,
)
from src.preprocessing import get_transformed_feature_names, prepare_datasets

# Practical cap so LOF novelty=True trains and serves quickly on student laptops
DEFAULT_MAX_LOF_SAMPLES = 30_000


# ---------------------------------------------------------------------------
# Individual Model Training Functions
# ---------------------------------------------------------------------------
def train_isolation_forest(
    X_train_scaled: np.ndarray,
    contamination: float,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 200,
) -> IsolationForest:
    """Train Isolation Forest (unsupervised: takes ONLY features, no labels)."""
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train_scaled)
    return model


def train_local_outlier_factor(
    X_train_scaled: np.ndarray,
    contamination: float,
    max_samples: int = DEFAULT_MAX_LOF_SAMPLES,
    n_neighbors: int = 20,
    random_state: int = RANDOM_STATE,
) -> tuple[LocalOutlierFactor, int]:
    """
    Train Local Outlier Factor with novelty=True so it can predict unseen data.

    Uses a reproducible random (label-free) subsample if X_train_scaled exceeds
    `max_samples` to keep fitting time and Joblib file size practical.
    """
    total_rows = X_train_scaled.shape[0]
    if total_rows > max_samples:
        rng = np.random.default_rng(random_state)
        indices = rng.choice(total_rows, size=max_samples, replace=False)
        X_fit = X_train_scaled[indices]
    else:
        X_fit = X_train_scaled

    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        novelty=True,
        n_jobs=-1,
    )
    model.fit(X_fit)
    return model, int(X_fit.shape[0])


def train_random_forest(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 200,
) -> RandomForestClassifier:
    """
    Train Random Forest Classifier with class_weight='balanced_subsample'
    to handle severe fraud class imbalance inside every decision tree.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)
    return model


def _compute_score_quantiles(scores: np.ndarray) -> dict[str, float]:
    """Compute real training anomaly score percentiles for risk categorization."""
    return {
        "p50": round(float(np.percentile(scores, 50)), 6),
        "p90": round(float(np.percentile(scores, 90)), 6),
        "p95": round(float(np.percentile(scores, 95)), 6),
        "p99": round(float(np.percentile(scores, 99)), 6),
        "min": round(float(np.min(scores)), 6),
        "max": round(float(np.max(scores)), 6),
    }


def _estimate_contamination(y_train: np.ndarray) -> float:
    """
    Estimate expected anomaly fraction strictly from training data prevalence,
    clamped into Scikit-learn's valid safe range (0.0005, 0.05].
    """
    rate = float(np.mean(y_train))
    return float(min(max(rate, 0.0005), 0.05))


# ---------------------------------------------------------------------------
# Full Training Pipeline
# ---------------------------------------------------------------------------
def run_training_pipeline(
    csv_path: Path | str = RAW_DATASET_PATH,
    max_lof_samples: int = DEFAULT_MAX_LOF_SAMPLES,
) -> dict[str, Any]:
    """Execute preprocessing, training, evaluation, saving, and plotting."""
    print("\n[1/6] Loading and preprocessing dataset (no data leakage)...")
    data = prepare_datasets(csv_path, save_artifacts=True, random_state=RANDOM_STATE)

    y_train_arr = np.asarray(data.y_train, dtype=int)
    y_val_arr = np.asarray(data.y_val, dtype=int)
    y_test_arr = np.asarray(data.y_test, dtype=int)

    contamination = _estimate_contamination(y_train_arr)
    print(f"      Train rows: {len(y_train_arr):,} | Val rows: {len(y_val_arr):,} | Test rows: {len(y_test_arr):,}")
    print(f"      Estimated contamination (from train only): {contamination:.5f}")

    # 1. Isolation Forest
    print("\n[2/6] Training Isolation Forest (unsupervised)...")
    t0 = time.perf_counter()
    iso_model = train_isolation_forest(data.X_train_scaled, contamination=contamination)
    iso_time = time.perf_counter() - t0
    _, iso_train_scores = compute_model_outputs(iso_model, MODEL_KEY_IF, data.X_train_scaled)
    save_model(iso_model, ISOLATION_FOREST_PATH)
    print(f"      Done in {iso_time:.2f}s -> saved to {ISOLATION_FOREST_PATH}")

    # 2. Local Outlier Factor
    print(f"\n[3/6] Training Local Outlier Factor (novelty=True, max {max_lof_samples:,} train rows)...")
    t0 = time.perf_counter()
    lof_model, lof_fit_rows = train_local_outlier_factor(
        data.X_train_scaled,
        contamination=contamination,
        max_samples=max_lof_samples,
    )
    lof_time = time.perf_counter() - t0
    # Score a subset (same cap) for quantile calibration to stay fast
    _, lof_val_scores_cal = compute_model_outputs(lof_model, MODEL_KEY_LOF, data.X_val_scaled)
    save_model(lof_model, LOF_MODEL_PATH)
    print(f"      Fitted on {lof_fit_rows:,} rows in {lof_time:.2f}s -> saved to {LOF_MODEL_PATH}")

    # 3. Random Forest Classifier
    print("\n[4/6] Training Random Forest Classifier (supervised, balanced_subsample)...")
    t0 = time.perf_counter()
    rf_model = train_random_forest(data.X_train_scaled, y_train_arr)
    rf_time = time.perf_counter() - t0
    save_model(rf_model, RANDOM_FOREST_PATH)
    print(f"      Done in {rf_time:.2f}s -> saved to {RANDOM_FOREST_PATH}")

    # 4. Evaluate on Validation Set & select optimal Random Forest threshold
    print("\n[5/6] Evaluating on Validation set & selecting RF threshold...")
    models = {
        MODEL_KEY_IF: iso_model,
        MODEL_KEY_LOF: lof_model,
        MODEL_KEY_RF: rf_model,
    }

    _, rf_val_scores = compute_model_outputs(rf_model, MODEL_KEY_RF, data.X_val_scaled, rf_threshold=0.5)
    best_rf_threshold, best_val_f1 = find_best_f1_threshold(y_val_arr, rf_val_scores)
    print(f"      Selected Random Forest threshold (max val F1): {best_rf_threshold:.4f} (val F1 = {best_val_f1:.4f})")

    validation_metrics: dict[str, dict[str, Any]] = {}
    for key, model in models.items():
        y_pred_val, scores_val = compute_model_outputs(
            model, key, data.X_val_scaled, rf_threshold=best_rf_threshold
        )
        validation_metrics[key] = evaluate_predictions(y_val_arr, y_pred_val, scores_val, key)

    # 5. Final Unbiased Evaluation on Held-Out Test Set
    print("\n[6/6] Evaluating all 3 models on held-out Test set & generating plots...")
    test_metrics: dict[str, dict[str, Any]] = {}
    test_scores_by_model: dict[str, np.ndarray] = {}
    for key, model in models.items():
        y_pred_test, scores_test = compute_model_outputs(
            model, key, data.X_test_scaled, rf_threshold=best_rf_threshold
        )
        test_metrics[key] = evaluate_predictions(y_test_arr, y_pred_test, scores_test, key)
        test_scores_by_model[key] = scores_test

    metadata: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "transformed_feature_order": get_transformed_feature_names(),
        "contamination_estimate_from_train": round(contamination, 6),
        "models": {
            MODEL_KEY_IF: {
                "display_name": MODEL_DISPLAY_NAMES[MODEL_KEY_IF],
                "type": "unsupervised",
                "train_seconds": round(iso_time, 3),
                "train_rows_used": int(data.X_train_scaled.shape[0]),
                "path": str(ISOLATION_FOREST_PATH),
            },
            MODEL_KEY_LOF: {
                "display_name": MODEL_DISPLAY_NAMES[MODEL_KEY_LOF],
                "type": "unsupervised",
                "novelty": True,
                "train_seconds": round(lof_time, 3),
                "train_rows_used": lof_fit_rows,
                "path": str(LOF_MODEL_PATH),
            },
            MODEL_KEY_RF: {
                "display_name": MODEL_DISPLAY_NAMES[MODEL_KEY_RF],
                "type": "supervised",
                "class_weight": "balanced_subsample",
                "selected_threshold": round(best_rf_threshold, 6),
                "validation_f1_at_threshold": round(best_val_f1, 6),
                "train_seconds": round(rf_time, 3),
                "train_rows_used": int(data.X_train_scaled.shape[0]),
                "path": str(RANDOM_FOREST_PATH),
            },
        },
        "score_quantiles": {
            MODEL_KEY_IF: _compute_score_quantiles(iso_train_scores),
            MODEL_KEY_LOF: _compute_score_quantiles(lof_val_scores_cal),
        },
    }
    save_metadata(metadata, MODEL_METADATA_PATH)

    metrics_path, comparison_csv_path, saved_plots = save_evaluation_reports(
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        test_scores_by_model=test_scores_by_model,
        y_test=y_test_arr,
        metrics_path=EVALUATION_METRICS_PATH,
        comparison_csv_path=MODEL_COMPARISON_CSV_PATH,
        figures_dir=FIGURES_DIR,
    )

    return {
        "comparison_df": build_comparison_dataframe(test_metrics),
        "metrics_path": metrics_path,
        "comparison_csv_path": comparison_csv_path,
        "saved_plots": saved_plots,
        "metadata_path": MODEL_METADATA_PATH,
        "preprocessor_path": PREPROCESSOR_PATH,
    }


def main() -> int:
    print("=" * 72)
    print("PHASE 3: MODEL TRAINING, EVALUATION & SAVING")
    print("=" * 72)

    try:
        results = run_training_pipeline(RAW_DATASET_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] {exc}")
        return 1

    print("\n" + "=" * 72)
    print("HELD-OUT TEST SET COMPARISON (SORTED BY PR-AUC)")
    print("=" * 72)
    display_cols = [
        "model_name",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "pr_auc",
        "tp",
        "fp",
        "fn",
    ]
    print(results["comparison_df"][display_cols].to_string(index=False))

    print("\nSaved Artifacts:")
    print(f"  [OK] Preprocessor     : {results['preprocessor_path']}")
    print(f"  [OK] Isolation Forest : {ISOLATION_FOREST_PATH}")
    print(f"  [OK] LOF (novelty)    : {LOF_MODEL_PATH}")
    print(f"  [OK] Random Forest    : {RANDOM_FOREST_PATH}")
    print(f"  [OK] Model Metadata   : {results['metadata_path']}")
    print(f"  [OK] Metrics JSON     : {results['metrics_path']}")
    print(f"  [OK] Comparison CSV   : {results['comparison_csv_path']}")
    for plot_path in results["saved_plots"]:
        print(f"  [OK] Evaluation Plot  : {plot_path}")

    print("\n" + "=" * 72)
    print("[SUCCESS] Phase 3 completed cleanly.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

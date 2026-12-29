"""
Phase 3: Model Evaluation & Visualization Module.

Computes imbalance-appropriate metrics for every trained model:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix (TN, FP, FN, TP)
- Precision-Recall Curve
- PR-AUC (Average Precision Score)

Generates high-resolution evaluation figures in `reports/figures/`:
- 08_confusion_matrices.png
- 09_precision_recall_curves.png
- 10_model_comparison.png

And exports real metrics to:
- reports/evaluation_metrics.json
- reports/model_comparison.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.config import (
    EVALUATION_METRICS_PATH,
    FIGURES_DIR,
    MODEL_COMPARISON_CSV_PATH,
)
from src.model_utils import MODEL_DISPLAY_NAMES


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    anomaly_scores: np.ndarray,
    model_key: str,
) -> dict[str, Any]:
    """Compute all required classification & anomaly detection metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    scores = np.asarray(anomaly_scores, dtype=float)

    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    return {
        "model_key": model_key,
        "model_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
        "accuracy": round(float(accuracy_score(y_t, y_p)), 6),
        "precision": round(float(precision_score(y_t, y_p, zero_division=0)), 6),
        "recall": round(float(recall_score(y_t, y_p, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_t, y_p, zero_division=0)), 6),
        "pr_auc": round(float(average_precision_score(y_t, scores)), 6),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "predicted_anomalies": int(y_p.sum()),
        "actual_anomalies": int(y_t.sum()),
    }


def find_best_f1_threshold(
    y_true: np.ndarray | pd.Series,
    proba_scores: np.ndarray,
) -> tuple[float, float]:
    """
    Find the probability threshold on the VALIDATION set that maximizes F1-score.
    Never called on the held-out test set to prevent data leakage.
    """
    y_t = np.asarray(y_true, dtype=int)
    scores = np.asarray(proba_scores, dtype=float)

    precisions, recalls, thresholds = precision_recall_curve(y_t, scores)
    if len(thresholds) == 0:
        return 0.5, 0.0

    # Align arrays (precision_recall_curve returns N+1 points for N thresholds)
    p = precisions[:-1]
    r = recalls[:-1]
    f1s = np.where((p + r) > 0, 2 * (p * r) / (p + r), 0.0)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def plot_confusion_matrices(
    metrics_by_model: dict[str, dict[str, Any]],
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Save side-by-side confusion matrix heatmaps for all evaluated models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(metrics_by_model)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, (key, m) in zip(axes, metrics_by_model.items()):
        matrix = np.array(m["confusion_matrix"]["matrix"])
        sns.heatmap(
            matrix,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Normal", "Pred Fraud"],
            yticklabels=["Actual Normal", "Actual Fraud"],
            annot_kws={"size": 11, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{m['model_name']}\n(P={m['precision']:.3f} | R={m['recall']:.3f} | F1={m['f1_score']:.3f})",
            fontsize=11,
            fontweight="bold",
        )

    fig.suptitle("Test Set Confusion Matrices", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "08_confusion_matrices.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_precision_recall_curves(
    y_true: np.ndarray | pd.Series,
    scores_by_model: dict[str, np.ndarray],
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Save overlaid Precision-Recall curves with real PR-AUC (Average Precision)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_t = np.asarray(y_true, dtype=int)
    baseline = float(y_t.mean())

    palette = {
        "isolation_forest": "#1f77b4",
        "local_outlier_factor": "#ff7f0e",
        "random_forest": "#2ca02c",
    }

    fig, ax = plt.subplots(figsize=(9, 6))
    for key, scores in scores_by_model.items():
        precision, recall, _ = precision_recall_curve(y_t, scores)
        ap = average_precision_score(y_t, scores)
        label = f"{MODEL_DISPLAY_NAMES.get(key, key)} (PR-AUC = {ap:.4f})"
        ax.plot(
            recall,
            precision,
            linewidth=2.2,
            color=palette.get(key, "#333333"),
            label=label,
        )

    ax.axhline(
        baseline,
        color="#d62728",
        linestyle="--",
        linewidth=1.3,
        label=f"No-Skill Baseline (Fraud Rate = {baseline:.4f})",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall (Fraud Cases Detected)")
    ax.set_ylabel("Precision (Flagged Alerts That Are Real Fraud)")
    ax.set_title("Precision-Recall Curves (Held-Out Test Set)", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9.5)

    out_path = out_dir / "09_precision_recall_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Save grouped bar chart comparing Accuracy, Precision, Recall, F1, and PR-AUC."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_cols = ["accuracy", "precision", "recall", "f1_score", "pr_auc"]
    melted = comparison_df.melt(
        id_vars=["model_name"],
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].map(
        {
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "pr_auc": "PR-AUC",
        }
    )

    fig, ax = plt.subplots(figsize=(11, 5.8))
    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="model_name",
        palette="Set2",
        ax=ax,
    )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (0 to 1)")
    ax.set_xlabel("Evaluation Metric")
    ax.set_title("Algorithm Performance Comparison (Held-Out Test Set)", fontsize=13, fontweight="bold")
    ax.legend(title="Model", loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, rotation=90, padding=3)

    fig.tight_layout()
    out_path = out_dir / "10_model_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_comparison_dataframe(metrics_by_model: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Convert evaluation metrics dict into a clean, sortable DataFrame."""
    rows = []
    for m in metrics_by_model.values():
        cm = m["confusion_matrix"]
        rows.append(
            {
                "model_key": m["model_key"],
                "model_name": m["model_name"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "pr_auc": m["pr_auc"],
                "tn": cm["tn"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tp": cm["tp"],
                "predicted_anomalies": m["predicted_anomalies"],
                "actual_anomalies": m["actual_anomalies"],
            }
        )
    return pd.DataFrame(rows).sort_values(by="pr_auc", ascending=False).reset_index(drop=True)


def save_evaluation_reports(
    validation_metrics: dict[str, dict[str, Any]],
    test_metrics: dict[str, dict[str, Any]],
    test_scores_by_model: dict[str, np.ndarray],
    y_test: np.ndarray | pd.Series,
    metrics_path: Path = EVALUATION_METRICS_PATH,
    comparison_csv_path: Path = MODEL_COMPARISON_CSV_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> tuple[Path, Path, list[Path]]:
    """Save JSON metrics, CSV comparison table, and all 3 evaluation plots."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_csv_path.parent.mkdir(parents=True, exist_ok=True)

    comparison_df = build_comparison_dataframe(test_metrics)
    comparison_df.to_csv(comparison_csv_path, index=False)

    payload = {
        "validation": validation_metrics,
        "test": test_metrics,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    saved_plots = [
        plot_confusion_matrices(test_metrics, figures_dir),
        plot_precision_recall_curves(y_test, test_scores_by_model, figures_dir),
        plot_model_comparison(comparison_df, figures_dir),
    ]
    return metrics_path, comparison_csv_path, saved_plots

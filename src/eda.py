"""
Phase 2: Exploratory Data Analysis (EDA) & Visualization Generator.

Generates all 7 required EDA charts directly from the real Credit Card Fraud
Detection dataset and saves them as high-resolution PNG files in `reports/figures/`,
along with a factual text summary in `reports/eda_summary.txt`.

Charts generated:
1. 01_normal_vs_fraud_amount.png       - Normal vs Fraudulent transactions (amount & count)
2. 02_transaction_amount_distribution.png - Raw & log-scale transaction amount distribution
3. 03_fraud_transaction_distribution.png  - Fraud transaction amount distribution & percentiles
4. 04_correlation_heatmap.png          - Full correlation heatmap (Time, V1-V28, Amount, Class)
5. 05_transaction_time_analysis.png    - Transaction volume & fraud rate over time (hours)
6. 06_class_distribution.png           - Class imbalance (linear & log scale)
7. 07_outlier_analysis.png             - IQR outlier analysis on Amount & top Class-correlated features

Run directly:
    python src/eda.py
or as a module:
    python -m src.eda
"""

from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from pathlib import Path

import matplotlib

# Non-interactive backend so plots save reliably without blocking on GUI windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    EDA_SUMMARY_PATH,
    FIGURES_DIR,
    LABEL_ANOMALY,
    LABEL_NORMAL,
    RAW_DATASET_PATH,
    TARGET_COLUMN,
)
from src.preprocessing import clean_dataset, load_dataset

# Clean, professional financial color palette
COLOR_NORMAL = "#1f77b4"  # Steel Blue
COLOR_FRAUD = "#d62728"   # Alert Crimson
COLOR_ACCENT = "#2c3e50"  # Deep Slate


def _configure_style() -> None:
    """Apply consistent visual styling across all generated charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )


def plot_normal_vs_fraud(df: pd.DataFrame, out_dir: Path) -> Path:
    """Chart 1: Side-by-side comparison of Normal vs Fraudulent transactions."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    normal = df[df[TARGET_COLUMN] == LABEL_NORMAL]["Amount"]
    fraud = df[df[TARGET_COLUMN] == LABEL_ANOMALY]["Amount"]

    # Panel A: Summary bar chart of mean vs median amount
    metrics = pd.DataFrame(
        {
            "Class": ["Normal", "Normal", "Fraud", "Fraud"],
            "Statistic": ["Mean", "Median", "Mean", "Median"],
            "Amount": [normal.mean(), normal.median(), fraud.mean(), fraud.median()],
        }
    )
    sns.barplot(
        data=metrics,
        x="Statistic",
        y="Amount",
        hue="Class",
        palette={"Normal": COLOR_NORMAL, "Fraud": COLOR_FRAUD},
        ax=axes[0],
    )
    axes[0].set_title("Mean vs Median Transaction Amount")
    axes[0].set_ylabel("Amount")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", fontsize=9)

    # Panel B: Amount distribution comparison on log1p scale
    sns.boxplot(
        x=df[TARGET_COLUMN].map({LABEL_NORMAL: "Normal", LABEL_ANOMALY: "Fraud"}),
        y=np.log1p(df["Amount"]),
        hue=df[TARGET_COLUMN].map({LABEL_NORMAL: "Normal", LABEL_ANOMALY: "Fraud"}),
        palette={"Normal": COLOR_NORMAL, "Fraud": COLOR_FRAUD},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Transaction Amount Spread (log(1 + Amount))")
    axes[1].set_xlabel("Transaction Type")
    axes[1].set_ylabel("log(1 + Amount)")

    fig.suptitle("Normal vs Fraudulent Transactions", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "01_normal_vs_fraud_amount.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_transaction_amount_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Chart 2: Overall transaction amount distribution (raw & log-transformed)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Raw amount clipped to 99th percentile for readability
    p99 = df["Amount"].quantile(0.99)
    sns.histplot(
        df.loc[df["Amount"] <= p99, "Amount"],
        bins=50,
        kde=True,
        color=COLOR_NORMAL,
        ax=axes[0],
    )
    axes[0].set_title(f"Transaction Amount (up to 99th pct: {p99:,.2f})")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Frequency")

    # Full log-transformed view including extreme values
    sns.histplot(
        np.log1p(df["Amount"]),
        bins=50,
        kde=True,
        color=COLOR_ACCENT,
        ax=axes[1],
    )
    axes[1].set_title("All Transaction Amounts (log(1 + Amount))")
    axes[1].set_xlabel("log(1 + Amount)")
    axes[1].set_ylabel("Frequency")

    fig.suptitle("Transaction Amount Distribution", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "02_transaction_amount_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fraud_transaction_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Chart 3: Fraud transaction amount distribution & normalized comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    fraud = df[df[TARGET_COLUMN] == LABEL_ANOMALY]
    normal = df[df[TARGET_COLUMN] == LABEL_NORMAL]

    # Panel A: Fraud-only histogram
    sns.histplot(
        fraud["Amount"],
        bins=40,
        kde=True,
        color=COLOR_FRAUD,
        ax=axes[0],
    )
    axes[0].axvline(
        fraud["Amount"].median(),
        color=COLOR_ACCENT,
        linestyle="--",
        linewidth=1.5,
        label=f"Median: {fraud['Amount'].median():.2f}",
    )
    axes[0].axvline(
        fraud["Amount"].mean(),
        color="orange",
        linestyle="-.",
        linewidth=1.5,
        label=f"Mean: {fraud['Amount'].mean():.2f}",
    )
    axes[0].set_title("Fraud Transaction Amount Distribution")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Fraud Count")
    axes[0].legend()

    # Panel B: Normalized density overlay (log1p scale)
    sns.kdeplot(
        np.log1p(normal["Amount"]),
        color=COLOR_NORMAL,
        fill=True,
        alpha=0.3,
        label="Normal",
        ax=axes[1],
    )
    sns.kdeplot(
        np.log1p(fraud["Amount"]),
        color=COLOR_FRAUD,
        fill=True,
        alpha=0.35,
        label="Fraud",
        ax=axes[1],
    )
    axes[1].set_title("Normalized Amount Density: Normal vs Fraud")
    axes[1].set_xlabel("log(1 + Amount)")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    fig.suptitle("Fraud Transaction Distribution Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "03_fraud_transaction_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    """Chart 4: Correlation heatmap across all numeric columns and Class."""
    corr = df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.2,
        square=True,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (Including Target Class)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "04_correlation_heatmap.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_transaction_time_analysis(df: pd.DataFrame, out_dir: Path) -> Path:
    """Chart 5: Transaction volume and fraud rate over elapsed time (hours)."""
    temp = df[["Time", TARGET_COLUMN]].copy()
    temp["Hour"] = (temp["Time"] // 3600).astype(int)

    hourly = temp.groupby("Hour")[TARGET_COLUMN].agg(
        total="count",
        fraud="sum",
    )
    hourly["normal"] = hourly["total"] - hourly["fraud"]
    hourly["fraud_rate_pct"] = (hourly["fraud"] / hourly["total"]) * 100.0

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    # Top panel: Total volume vs time (normal + fraud counts on separate axis)
    axes[0].plot(hourly.index, hourly["normal"], color=COLOR_NORMAL, linewidth=2, label="Normal Count")
    axes[0].set_ylabel("Normal Transactions", color=COLOR_NORMAL)
    axes[0].tick_params(axis="y", labelcolor=COLOR_NORMAL)
    axes[0].set_title("Transaction Volume by Elapsed Hour")

    ax_right = axes[0].twinx()
    ax_right.bar(hourly.index, hourly["fraud"], color=COLOR_FRAUD, alpha=0.45, width=0.7, label="Fraud Count")
    ax_right.set_ylabel("Fraud Transactions", color=COLOR_FRAUD)
    ax_right.tick_params(axis="y", labelcolor=COLOR_FRAUD)

    # Combine legends from both y-axes
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax_right.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="upper right")

    # Bottom panel: Hourly fraud rate (%)
    axes[1].plot(hourly.index, hourly["fraud_rate_pct"], marker="o", color=COLOR_FRAUD, linewidth=2)
    axes[1].fill_between(hourly.index, hourly["fraud_rate_pct"], color=COLOR_FRAUD, alpha=0.15)
    axes[1].set_title("Hourly Fraud Rate (%)")
    axes[1].set_xlabel("Elapsed Time (Hours from First Transaction)")
    axes[1].set_ylabel("Fraud Rate (%)")

    fig.suptitle("Transaction Time Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "05_transaction_time_analysis.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_class_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Chart 6: Class imbalance shown on both linear and logarithmic scales."""
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["Normal (0)", "Fraud (1)"]
    values = [int(counts.get(LABEL_NORMAL, 0)), int(counts.get(LABEL_ANOMALY, 0))]
    total = sum(values)
    colors = [COLOR_NORMAL, COLOR_FRAUD]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Linear scale
    bars1 = axes[0].bar(labels, values, color=colors)
    axes[0].set_title("Class Distribution (Linear Scale)")
    axes[0].set_ylabel("Number of Transactions")
    for bar, val in zip(bars1, values):
        pct = (val / total * 100.0) if total > 0 else 0.0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,}\n({pct:.4f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # Logarithmic scale so the minority Fraud class is clearly visible
    bars2 = axes[1].bar(labels, values, color=colors)
    axes[1].set_yscale("log")
    axes[1].set_title("Class Distribution (Log Scale)")
    axes[1].set_ylabel("Number of Transactions (log10)")
    for bar, val in zip(bars2, values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle("Class Imbalance: Normal vs Fraudulent Transactions", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "06_class_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _iqr_outlier_count(series: pd.Series) -> int:
    """Count values outside the standard [Q1 - 1.5*IQR, Q3 + 1.5*IQR] fence."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum())


def plot_outlier_analysis(df: pd.DataFrame, out_dir: Path) -> tuple[Path, list[str], dict[str, int]]:
    """
    Chart 7: Boxplot outlier analysis for Amount and top 3 features most
    correlated (by absolute Pearson correlation) with Class.
    """
    corr_with_class = df.corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN).abs()
    top_pca = [f for f in corr_with_class.sort_values(ascending=False).index if f not in ("Amount", "Time")][:3]
    selected_features = ["Amount"] + top_pca

    outlier_counts = {col: _iqr_outlier_count(df[col]) for col in selected_features}

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    class_labels = df[TARGET_COLUMN].map({LABEL_NORMAL: "Normal", LABEL_ANOMALY: "Fraud"})

    for ax, col in zip(axes.flat, selected_features):
        sns.boxplot(
            x=class_labels,
            y=df[col],
            hue=class_labels,
            palette={"Normal": COLOR_NORMAL, "Fraud": COLOR_FRAUD},
            legend=False,
            fliersize=2.5,
            ax=ax,
        )
        pct = outlier_counts[col] / len(df) * 100.0
        ax.set_title(f"{col} (IQR Outliers: {outlier_counts[col]:,} | {pct:.2f}%)")
        ax.set_xlabel("")
        ax.set_ylabel(col)

    fig.suptitle("Outlier Analysis: Amount & Top Class-Correlated Features", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "07_outlier_analysis.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path, selected_features, outlier_counts


def write_eda_summary(
    df: pd.DataFrame,
    raw_rows: int,
    duplicates_removed: int,
    top_corr_neg: pd.Series,
    top_corr_pos: pd.Series,
    outlier_counts: dict[str, int],
    saved_charts: list[Path],
    summary_path: Path = EDA_SUMMARY_PATH,
) -> Path:
    """Write a factual EDA summary report using real computed numbers."""
    normal = df[df[TARGET_COLUMN] == LABEL_NORMAL]
    fraud = df[df[TARGET_COLUMN] == LABEL_ANOMALY]

    lines = [
        "EXPLORATORY DATA ANALYSIS (EDA) SUMMARY",
        "=" * 60,
        f"Raw rows loaded            : {raw_rows:,}",
        f"Exact duplicates removed   : {duplicates_removed:,}",
        f"Clean rows analyzed        : {len(df):,}",
        f"Normal transactions (0)    : {len(normal):,}",
        f"Fraudulent transactions (1): {len(fraud):,} ({len(fraud) / len(df) * 100:.4f}%)",
        f"Imbalance ratio (N : F)    : {len(normal) / max(len(fraud), 1):.2f} : 1",
        "",
        "AMOUNT STATISTICS",
        "-" * 60,
        f"Normal -> min: {normal['Amount'].min():.2f} | median: {normal['Amount'].median():.2f} | mean: {normal['Amount'].mean():.2f} | max: {normal['Amount'].max():.2f}",
        f"Fraud  -> min: {fraud['Amount'].min():.2f} | median: {fraud['Amount'].median():.2f} | mean: {fraud['Amount'].mean():.2f} | max: {fraud['Amount'].max():.2f}",
        "",
        "TOP POSITIVE CORRELATIONS WITH CLASS",
        "-" * 60,
        *[f"  {col:<8}: {val:+.4f}" for col, val in top_corr_pos.items()],
        "",
        "TOP NEGATIVE CORRELATIONS WITH CLASS",
        "-" * 60,
        *[f"  {col:<8}: {val:+.4f}" for col, val in top_corr_neg.items()],
        "",
        "IQR OUTLIER COUNTS (SELECTED FEATURES)",
        "-" * 60,
        *[f"  {col:<8}: {cnt:,} ({cnt / len(df) * 100:.2f}%)" for col, cnt in outlier_counts.items()],
        "",
        "GENERATED FIGURES",
        "-" * 60,
        *[f"  - {p.name}" for p in saved_charts],
        "",
    ]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def run_eda(
    csv_path: Path | str = RAW_DATASET_PATH,
    figures_dir: Path | str = FIGURES_DIR,
) -> tuple[list[Path], Path]:
    """Run the complete EDA workflow and save all 7 charts plus text summary."""
    _configure_style()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(csv_path)
    df, audit = clean_dataset(raw_df, require_target=True, drop_duplicates=True)
    assert audit is not None

    saved_charts = [
        plot_normal_vs_fraud(df, out_dir),
        plot_transaction_amount_distribution(df, out_dir),
        plot_fraud_transaction_distribution(df, out_dir),
        plot_correlation_heatmap(df, out_dir),
        plot_transaction_time_analysis(df, out_dir),
        plot_class_distribution(df, out_dir),
    ]
    outlier_path, _selected, outlier_counts = plot_outlier_analysis(df, out_dir)
    saved_charts.append(outlier_path)

    corr_class = df.corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN)
    top_pos = corr_class.sort_values(ascending=False).head(5)
    top_neg = corr_class.sort_values(ascending=True).head(5)

    summary_path = write_eda_summary(
        df=df,
        raw_rows=audit.rows_raw,
        duplicates_removed=audit.duplicate_rows,
        top_corr_neg=top_neg,
        top_corr_pos=top_pos,
        outlier_counts=outlier_counts,
        saved_charts=saved_charts,
        summary_path=EDA_SUMMARY_PATH,
    )
    return saved_charts, summary_path


def main() -> int:
    print("=" * 68)
    print("PHASE 2: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 68)

    try:
        saved_charts, summary_path = run_eda(RAW_DATASET_PATH, FIGURES_DIR)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] {exc}")
        return 1

    print("\nGenerated 7 EDA Visualizations:")
    for chart in saved_charts:
        print(f"  [OK] {chart}")

    print(f"\nSaved EDA Text Summary:\n  [OK] {summary_path}")
    print("\n" + "=" * 68)
    print("[SUCCESS] Phase 2 EDA completed cleanly.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

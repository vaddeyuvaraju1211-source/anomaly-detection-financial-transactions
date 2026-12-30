"""
Central configuration constants for the Financial Transaction Anomaly Detection project.

Keeping all file paths, column names, split ratios, and model constants here
guarantees consistency across preprocessing, EDA, training, evaluation, backend,
database, tests, and the Streamlit dashboard.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory & File Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
RAW_DATASET_PATH: Path = RAW_DATA_DIR / "creditcard.csv"
PREPROCESSING_SUMMARY_PATH: Path = PROCESSED_DATA_DIR / "preprocessing_summary.json"
SAMPLE_TRANSACTIONS_PATH: Path = PROCESSED_DATA_DIR / "sample_transactions.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.joblib"
ISOLATION_FOREST_PATH: Path = MODELS_DIR / "isolation_forest.joblib"
LOF_MODEL_PATH: Path = MODELS_DIR / "local_outlier_factor.joblib"
RANDOM_FOREST_PATH: Path = MODELS_DIR / "random_forest.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
EDA_SUMMARY_PATH: Path = REPORTS_DIR / "eda_summary.txt"
EVALUATION_METRICS_PATH: Path = REPORTS_DIR / "evaluation_metrics.json"
MODEL_COMPARISON_CSV_PATH: Path = REPORTS_DIR / "model_comparison.csv"

DB_PATH: Path = PROJECT_ROOT / "data" / "transactions.db"

# ---------------------------------------------------------------------------
# Dataset Schema Constants
# ---------------------------------------------------------------------------
PCA_FEATURES: list[str] = [f"V{i}" for i in range(1, 29)]
RAW_NUMERIC_SCALE_FEATURES: list[str] = ["Time", "Amount"]
FEATURE_COLUMNS: list[str] = ["Time"] + PCA_FEATURES + ["Amount"]
TARGET_COLUMN: str = "Class"
EXPECTED_COLUMNS: list[str] = FEATURE_COLUMNS + [TARGET_COLUMN]

# ---------------------------------------------------------------------------
# Reproducibility & Split Ratios (70% train / 15% validation / 15% test)
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.15
VALIDATION_SIZE: float = 0.15  # Relative to the full cleaned dataset

# ---------------------------------------------------------------------------
# Label & Risk Conventions
# ---------------------------------------------------------------------------
LABEL_NORMAL: int = 0
LABEL_ANOMALY: int = 1

RISK_LOW: str = "Low"
RISK_MEDIUM: str = "Medium"
RISK_HIGH: str = "High"

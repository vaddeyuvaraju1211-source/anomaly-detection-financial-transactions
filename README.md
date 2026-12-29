# Anomaly Detection in Financial Transactions Using Machine Learning

A complete, modular **Final-Year Computer Science & Engineering (CSE)** project that detects unusual and potentially fraudulent financial transactions using unsupervised and supervised machine learning, SQLite persistence, and an interactive Streamlit web dashboard.

> **Important Disclaimer:** Machine learning predictions indicate **statistical anomalies only** and are **not proof of fraud**. Human review is required before taking any financial or account action.

---

## Features

- **Leakage-Free Preprocessing Pipeline:** Automated column validation, missing-value median imputation, exact duplicate removal *before* splitting, `RobustScaler` for `Time` and `Amount`, and stratified **70% / 15% / 15%** Train/Validation/Test splits.
- **Exploratory Data Analysis (EDA):** Generates 7 high-resolution charts (normal vs fraud amount, amount distribution, fraud distribution, correlation heatmap, time analysis, class imbalance, and IQR outlier analysis) plus a factual text summary.
- **Three Machine Learning Algorithms:**
  1. **Isolation Forest** (primary unsupervised anomaly detector)
  2. **Local Outlier Factor** with `novelty=True` (density-based unsupervised anomaly detector)
  3. **Random Forest Classifier** with `class_weight="balanced_subsample"` (supervised fraud classifier with validation-tuned threshold)
- **Imbalance-Aware Evaluation:** Computes Accuracy, Precision, Recall, F1-score, Confusion Matrix, Precision-Recall curves, and PR-AUC (Average Precision).
- **SQLite Persistence:** Normalized 3-table schema (`transactions`, `predictions`, `anomaly_alerts`) using safe `?` parameterized queries.
- **6-Page Streamlit Dashboard:** Home Dashboard, Upload Dataset, Single Transaction Detection, Fraud Alerts (with analyst review status updates), Analytics, and CSV Reports.
- **Automated Tests:** Unit tests covering database CRUD, SQL injection resistance, validation, preprocessing, label mapping, Joblib persistence, predictions, batch uploads, and CSV report export.

---

## Project Structure

```text
Anomaly detection FT/
├── app.py                        # 6-page Streamlit web dashboard
├── requirements.txt              # Python package dependencies
├── .gitignore                    # Excludes venv, raw CSV, DB, models & cache
├── data/
│   ├── raw/                      # Place downloaded creditcard.csv here
│   └── processed/                # preprocessing_summary.json
├── models/                       # Saved .joblib models & model_metadata.json
├── notebooks/                    # Optional exploratory notebooks
├── reports/
│   ├── figures/                  # Generated EDA & evaluation PNG charts
│   ├── PROJECT_REPORT.md         # Full 19-section final-year project report
│   └── DEMO_AND_VIVA_GUIDE.md    # Live demo script & 20 viva Q&As
├── src/
│   ├── __init__.py
│   ├── config.py                 # Central paths, schema & split constants
│   ├── check_dataset.py          # Phase 1 dataset verification script
│   ├── preprocessing.py          # Phase 2 leakage-free preprocessing pipeline
│   ├── eda.py                    # Phase 2 EDA visualizations & summary
│   ├── model_utils.py            # Phase 3 save/load/mapping/scoring/predict helpers
│   ├── evaluation.py             # Phase 3 metrics, PR-AUC & evaluation charts
│   ├── train.py                  # Phase 3 full training & evaluation pipeline
│   ├── database.py               # Phase 4 SQLite schema & safe CRUD operations
│   └── backend.py                # Phase 4 validation & prediction backend service
└── tests/
    ├── __init__.py
    ├── test_database.py          # SQLite unit tests (unittest / pytest)
    └── test_pipeline.py          # Preprocessing, ML, backend & upload tests
```

---

## Dataset Setup

1. Download the **Credit Card Fraud Detection** dataset from Kaggle:
   https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Extract the ZIP archive to obtain `creditcard.csv`.
3. Place it at:
   ```text
   data/raw/creditcard.csv
   ```

**Columns:** `Time` (elapsed seconds), `V1`–`V28` (PCA-anonymized features), `Amount` (transaction amount), `Class` (`0` = Normal, `1` = Fraud; never used as an input feature).

---

## Installation & Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
# (If Python 3.15 hits wheel build errors, install Python 3.12 and run: py -3.12 -m venv .venv)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Verify dataset placement
python src\check_dataset.py

# 4. Run preprocessing & generate all 7 EDA charts
python src\preprocessing.py
python src\eda.py

# 5. Train, evaluate, and save all 3 ML models
python src\train.py

# 6. Initialize SQLite database (optional; app.py also initializes it automatically)
python src\database.py

# 7. Run automated tests
pytest

# 8. Launch the Streamlit web dashboard
streamlit run app.py
```

Open the URL printed in the terminal (default: `http://localhost:8501`).

---

## Troubleshooting

- **PowerShell activation blocked:** Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, then reactivate `.venv`.
- **Missing wheels on Python 3.15:** Install Python 3.12 (64-bit), recreate `.venv` with `py -3.12 -m venv .venv`, and reinstall `requirements.txt`.
- **`Models Not Trained Yet` warning in UI:** Run `python src\train.py` after placing `data/raw/creditcard.csv`.
- **Port 8501 busy:** Run `streamlit run app.py --server.port 8502`.

---

## Security & Privacy Notes

- No hardcoded credentials, passwords, or API keys.
- All SQLite queries use parameterized `?` placeholders to prevent SQL injection.
- Input validation rejects non-numeric, non-finite (`NaN`/`Inf`), and negative `Time`/`Amount` values.
- Extra personal columns (names, card numbers, emails) are discarded before inference and storage.
- Predictions are explicitly labeled as statistical anomalies requiring human verification.

---

## Documentation

- [Final-Year Project Report (19 Sections)](reports/PROJECT_REPORT.md)
- [Project Demonstration & Viva Q&A Guide](reports/DEMO_AND_VIVA_GUIDE.md)

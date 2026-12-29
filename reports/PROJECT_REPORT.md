# Final-Year CSE Project Report

**Project Title:** Anomaly Detection in Financial Transactions Using Machine Learning  
**Domain:** Machine Learning, Financial Data Analytics, Web Application Development  

> **Academic Integrity Note:** All dataset counts, EDA figures, and model evaluation metrics in Section 15 were generated directly by executing this project's pipeline on the downloaded Kaggle Credit Card Fraud Detection dataset (`creditcard.csv`) and saved in `data/processed/preprocessing_summary.json`, `reports/eda_summary.txt`, `reports/evaluation_metrics.json`, and `reports/model_comparison.csv`. No experimental results or citations are fabricated.

---

## 1. Abstract

Financial transaction fraud causes significant monetary losses and erodes customer trust across digital payment platforms. Traditional rule-based detection systems rely on static thresholds that struggle to adapt to evolving transaction patterns and generate high false-alarm rates. This project presents an end-to-end **Anomaly Detection in Financial Transactions Using Machine Learning** system built with Python, Scikit-learn, SQLite, and Streamlit. The pipeline processes anonymized credit card transactions (`Time`, PCA features `V1`–`V28`, and `Amount`) using a leakage-free preprocessing workflow (deduplication prior to stratified splitting and `RobustScaler` fitted only on training data). Three complementary algorithms are implemented and evaluated: **Isolation Forest** (primary unsupervised anomaly detector), **Local Outlier Factor** with `novelty=True` (density-based unsupervised model), and **Random Forest Classifier** with `class_weight="balanced_subsample"` (supervised fraud classifier with validation-tuned probability threshold). Because fraud datasets exhibit severe class imbalance, performance is assessed using **Precision, Recall, F1-score, Confusion Matrix, Precision-Recall curves, and PR-AUC** alongside Accuracy. Trained artifacts are persisted with Joblib and served through a validated Python backend connected to a parameterized SQLite database and a six-page interactive Streamlit dashboard supporting batch CSV screening, single-transaction checks, fraud alert review, analytics, and CSV report export. Predictions are clearly presented as statistical anomalies rather than proof of fraud.

---

## 2. Introduction

Rapid growth in online banking, digital wallets, and card-based payments has sharply increased global transaction volume. While digital payments improve convenience, they also expand the attack surface for fraudulent behavior such as stolen-card abuse and unusual spending spikes.

Machine learning offers an adaptive approach to analyzing high-dimensional transaction behavior. **Unsupervised anomaly detection** algorithms identify rare deviations without requiring labeled fraud examples, while **supervised classification** learns discriminative boundaries from historical labeled records. Combining both perspectives inside a single modular system—paired with database-backed alert tracking and an accessible web dashboard—provides a practical, transparent decision-support tool for financial monitoring.

---

## 3. Problem Statement

Fraudulent transactions represent a tiny fraction of overall financial activity, creating an extreme **class imbalance** problem. Standard classifiers optimized solely for overall accuracy can achieve misleadingly high scores simply by predicting every transaction as legitimate while missing nearly all actual fraud. Furthermore, beginner and small-scale prototypes frequently suffer from **data leakage** (fitting scalers on the full dataset or splitting duplicate rows across train and test sets), lack persistent alert tracking, and fail to expose predictions through a safe, user-friendly interface.

Therefore, there is a need for an end-to-end, reproducible, leakage-free anomaly detection system that accurately compares unsupervised and supervised machine learning models using imbalance-aware metrics, stores predictions safely in a relational database, and empowers analysts to inspect, review, and export suspicious transactions.

---

## 4. Objectives

1. Load, audit, clean, and understand the Kaggle Credit Card Fraud Detection dataset (`creditcard.csv`), addressing missing values, duplicates, and class imbalance.
2. Perform Exploratory Data Analysis (EDA) across seven complementary visualizations covering amounts, time patterns, correlations, class distribution, and outliers.
3. Build a strict leakage-free Scikit-learn preprocessing pipeline (`SimpleImputer` + `RobustScaler`) fitted solely on training data and serialized with Joblib.
4. Implement and compare three machine learning algorithms: **Isolation Forest**, **Local Outlier Factor** (`novelty=True`), and **Random Forest Classifier** (`class_weight="balanced_subsample"`).
5. Evaluate all models using Accuracy, Precision, Recall, F1-score, Confusion Matrix, Precision-Recall Curve, and PR-AUC on a held-out test set.
6. Develop a validated Python backend and normalized SQLite database (`transactions`, `predictions`, `anomaly_alerts`) using parameterized SQL queries.
7. Build a professional six-page Streamlit dashboard featuring live monitoring, batch CSV upload, single-transaction checks, alert review updates, analytics, and CSV report downloads.
8. Verify system correctness using automated unit tests covering preprocessing, validation, ML persistence, database CRUD, SQL injection safety, and report exports.

---

## 5. Existing System

Conventional financial monitoring often relies on:
- **Static rule engines** (e.g., hard-coded amount limits or geographic velocity checks).
- **Manual spreadsheet review** or disconnected Jupyter notebook experiments.
- **Accuracy-focused classification** without proper imbalance handling or threshold tuning.

**Limitations:**
- Inability to adapt smoothly to novel or subtle multi-feature fraud patterns.
- High false-positive rates requiring excessive manual review.
- Lack of integrated persistence, alert workflow management, and reusable preprocessing pipelines.
- High risk of data leakage when experimental notebooks are not modularized.

---

## 6. Proposed System

The proposed system delivers a complete modular architecture separating configuration, preprocessing, EDA, model training, evaluation, inference utilities, database storage, backend validation, testing, and web presentation:

- **Reproducible ML Pipeline:** Identical Joblib-saved `preprocessor.joblib` is used during both training and real-time/batch inference.
- **Dual Learning Paradigm:** Combines unsupervised anomaly detectors (Isolation Forest, LOF) with a class-balanced supervised Random Forest classifier.
- **Safe Database Layer:** Parameterized SQLite queries prevent SQL injection and maintain foreign-key integrity across transactions, predictions, and analyst alerts.
- **Interactive Dashboard:** Clean six-page Streamlit UI allowing non-technical users to upload CSVs, analyze single transactions, manage alert review statuses (`Open`, `Under Review`, `Confirmed Fraud`, `False Positive`), and export CSV reports.
- **Ethical Transparency:** Displays a clear disclaimer that predictions reflect statistical anomalies only and require human verification.

---

## 7. Literature Survey

To maintain strict academic integrity, only verified foundational sources used directly in this project are listed below. Add additional peer-reviewed IEEE/ACM/Springer papers you personally read and verify through your college library or Google Scholar before submission.

| Source | Focus Area | Relevance to This Project |
| --- | --- | --- |
| **ULB Machine Learning Group — Kaggle Credit Card Fraud Detection Dataset** | Anonymized European credit card transactions (PCA-transformed features `V1`–`V28`, `Time`, `Amount`, `Class`) | Primary benchmark dataset exhibiting severe class imbalance. |
| **Liu, Ting, & Zhou (2008)** — *Isolation Forest* (referenced in Scikit-learn `IsolationForest` documentation) | Unsupervised tree-based anomaly isolation | Conceptual foundation for Algorithm 1 (primary unsupervised model). |
| **Breunig, Kriegel, Ng, & Sander (2000)** — *LOF: Identifying Density-Based Local Outliers* (referenced in Scikit-learn `LocalOutlierFactor` documentation) | Local density-based outlier scoring | Conceptual foundation for Algorithm 2 (`novelty=True` unsupervised model). |
| **Breiman (2001)** — *Random Forests* (referenced in Scikit-learn `RandomForestClassifier` documentation) | Ensemble bagging of decision trees | Conceptual foundation for Algorithm 3 (supervised classifier). |

> **Student Action Item:** Verify exact bibliographic details (publication venue, volume, pages, DOI) of any paper you cite directly in your college template, and add 3–5 recent peer-reviewed fraud-detection survey/research papers from IEEE Xplore or ACM Digital Library that you read yourself.

---

## 8. Software and Hardware Requirements

### Software Requirements
- **Operating System:** Windows 10/11 (64-bit), macOS, or Linux
- **Programming Language:** Python 3.10–3.12 recommended *(project tested syntactically on Python 3.15)*
- **Libraries (`requirements.txt`):** `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`, `plotly`, `streamlit`, `pytest`
- **Database:** SQLite 3 (bundled with Python standard library `sqlite3`)
- **IDE & Version Control:** Visual Studio Code, Git, GitHub

### Hardware Requirements
- **Minimum:** Dual-core CPU, 4 GB RAM, 2 GB free disk space
- **Recommended:** Quad-core CPU (Intel i5 / Ryzen 5 or higher), 8–16 GB RAM, SSD storage (speeds up CSV loading and LOF/Random Forest training)

---

## 9. System Architecture

```mermaid
flowchart TD
    A["Raw Dataset (creditcard.csv)"] --> B["Preprocessing Module (src/preprocessing.py)"]
    B --> C["EDA Module (src/eda.py)"]
    C --> D["EDA Figures & Summary (reports/)"]
    B --> E["Training Pipeline (src/train.py)"]
    E --> F["Saved Artifacts (models/*.joblib + metadata)"]
    U["User / Analyst (Browser)"] --> G["Streamlit Dashboard (app.py)"]
    G --> H["Backend Service (src/backend.py)"]
    H --> I["Model Utils (src/model_utils.py)"]
    F --> I
    H --> J["SQLite Database (src/database.py)"]
    J --> G
    I --> H
```

---

## 10. Data Flow Diagram

### Level 0 (Context DFD)

```mermaid
flowchart LR
    Analyst["Analyst / User"] -->|"CSV Upload / Manual Input / Alert Updates"| System["Financial Anomaly Detection System"]
    Dataset["Kaggle Dataset"] -->|"creditcard.csv"| System
    System -->|"Predictions, Risk Levels, Charts, Alerts, CSV Reports"| Analyst
```

### Level 1 (Process DFD)

```mermaid
flowchart TD
    D1["creditcard.csv"] --> P1["1. Validate & Clean Data"]
    P1 --> P2["2. Split (70/15/15) & Fit Preprocessor on Train"]
    P2 --> P3["3. Train IF, LOF & Random Forest"]
    P3 --> D2[("models/*.joblib")]
    P3 --> D3[("reports/metrics & figures")]
    User["User Input / CSV"] --> P4["4. Input Validation (backend.py)"]
    D2 --> P5["5. Transform & Predict (model_utils.py)"]
    P4 --> P5
    P5 --> P6["6. Assign Risk Level & Store"]
    P6 --> D4[("SQLite DB")]
    D4 --> P7["7. Alerts, Analytics & CSV Reports"]
    D3 --> P7
    P7 --> User
```

---

## 11. UML Diagrams

### Use Case Diagram

```mermaid
flowchart LR
    Analyst(("Analyst / User"))
    Admin(("Developer / ML Student"))
    Admin --> UC1["Verify & Preprocess Dataset"]
    Admin --> UC2["Generate EDA Charts"]
    Admin --> UC3["Train & Evaluate Models"]
    Analyst --> UC4["View Home Dashboard"]
    Analyst --> UC5["Upload CSV for Batch Detection"]
    Analyst --> UC6["Check Single Transaction"]
    Analyst --> UC7["Filter & Update Fraud Alerts"]
    Analyst --> UC8["Inspect Analytics & PR Curves"]
    Analyst --> UC9["Download CSV Reports"]
```

### Sequence Diagram (Single Transaction Detection)

```mermaid
sequenceDiagram
    participant U as User (Streamlit UI)
    participant B as Backend (src/backend.py)
    participant M as Model Utils (src/model_utils.py)
    participant DB as SQLite (src/database.py)

    U->>B: Submit Time, Amount, V1-V28 & Model
    B->>B: validate_single_transaction()
    B->>M: predict_dataframe() using saved preprocessor.joblib
    M-->>B: label (0/1), status, anomaly_score, risk_level
    B->>DB: insert_transaction_prediction() (atomic)
    Note over DB: Creates anomaly_alerts row if label == 1
    DB-->>B: transaction_id, prediction_id, alert_id
    B-->>U: Result banner + disclaimer
```

---

## 12. Methodology

1. **Dataset Acquisition & Verification:** Download `creditcard.csv` into `data/raw/` and run `src/check_dataset.py` to inspect schema, missing values, duplicates, and class balance.
2. **Data Cleaning & Leakage Prevention:** Convert features to numeric types, validate `Class ∈ {0, 1}`, and remove exact duplicate rows **before** splitting so no identical transaction appears in multiple sets.
3. **Stratified Splitting:** Divide cleaned records into **Train (70%)**, **Validation (15%)**, and **Test (15%)** sets using `stratify=y` and `random_state=42`.
4. **Preprocessing Pipeline:** Build a Scikit-learn `ColumnTransformer` applying median imputation + `RobustScaler` to `Time` and `Amount`, and median imputation to `V1`–`V28`. Fit strictly on `X_train` and transform validation/test/new data using the saved pipeline.
5. **Exploratory Data Analysis:** Generate 7 charts and summary stats in `reports/`.
6. **Model Training & Tuning:** Fit Isolation Forest and LOF (`novelty=True`) without labels on `X_train_scaled`; fit Random Forest with `class_weight="balanced_subsample"` on `(X_train_scaled, y_train)` and tune its probability threshold on `X_val_scaled` to maximize F1-score.
7. **Evaluation & Persistence:** Evaluate all models on the untouched held-out test set, save `.joblib` artifacts and `model_metadata.json`, and export metrics JSON/CSV and charts.
8. **Application Integration & Testing:** Serve predictions via `src/backend.py`, persist records in SQLite via `src/database.py`, visualize through `app.py`, and validate via `tests/`.

---

## 13. Algorithm Explanation

### 13.1 Isolation Forest (Primary Unsupervised Model)
Isolates observations by randomly selecting a feature and split value across an ensemble of trees (`n_estimators=200`). Anomalous transactions differ substantially from normal clusters and therefore require **fewer splits** (shorter average path length) to isolate. Raw Scikit-learn outputs (`1` = normal, `-1` = anomaly) are mapped to `0` (`Normal`) and `1` (`Suspicious`), and `decision_function` is negated so higher scores indicate greater anomaly risk.

### 13.2 Local Outlier Factor (`novelty=True`)
Measures local density deviation of a transaction relative to its `20` nearest neighbors (`n_neighbors=20`). Points lying in noticeably sparser regions than their neighbors receive higher anomaly scores. Enabling `novelty=True` allows scoring **new unseen transactions** after training; a reproducible label-free training subsample cap (`30,000` rows) ensures practical runtime on standard laptops.

### 13.3 Random Forest Classifier (Supervised Model)
Builds `200` randomized decision trees (`max_depth=16`, `min_samples_leaf=2`) using historical labels (`Class`). `class_weight="balanced_subsample"` compensates for severe class imbalance inside every bootstrap tree. Output fraud probabilities `P(Class = 1)` are thresholded using the validation-set optimal F1 threshold saved in `models/model_metadata.json`.

---

## 14. Implementation

The project is organized into focused Python modules:
- `src/config.py`: Centralizes paths, column names, split ratios, and risk labels.
- `src/check_dataset.py`: Validates raw CSV placement and prints initial quality metrics.
- `src/preprocessing.py`: Cleans, splits, builds, fits, and persists `models/preprocessor.joblib`.
- `src/eda.py`: Generates 7 PNG figures and `reports/eda_summary.txt`.
- `src/model_utils.py`: Handles Joblib saving/loading, label mapping, anomaly scoring, quantile-calibrated risk levels, and prediction.
- `src/evaluation.py`: Computes all metrics, selects validation F1 threshold, and plots confusion matrices, PR curves, and model comparisons.
- `src/train.py`: Orchestrates end-to-end training and artifact export.
- `src/database.py`: Manages SQLite schema, parameterized CRUD, alert workflow updates, and CSV export queries.
- `src/backend.py`: Validates inputs, strips non-feature columns, calls models, and persists results.
- `app.py`: Implements the 6-page Streamlit monitoring dashboard.

---

## 15. Results and Discussion

All results below are exact values recorded from running `src/preprocessing.py`, `src/eda.py`, and `src/train.py` on the Kaggle dataset (`random_state = 42`).

### 15.1 Dataset Statistics *(from `preprocessing_summary.json` & `eda_summary.txt`)*

| Metric | Value |
| --- | --- |
| Raw Rows × Columns | 284,807 × 31 |
| Missing Values | 0 |
| Exact Duplicate Rows Removed | 1,081 (0.3796%) |
| Cleaned Rows | 283,726 |
| Normal Transactions (`Class = 0`) | 283,253 (raw: 284,315) |
| Fraudulent Transactions (`Class = 1`) | 473 (raw: 492) |
| Fraud Percentage (Cleaned) | 0.1667% |
| Imbalance Ratio (Normal : Fraud) | 598.84 : 1 |
| Train / Validation / Test Split | 198,608 (331 fraud) / 42,559 (71 fraud) / 42,559 (71 fraud) |

**Transaction Amount Summary (Cleaned Dataset):**
- **Normal (`0`):** min = `0.00`, median = `22.00`, mean = `88.41`, max = `25,691.16`
- **Fraud (`1`):** min = `0.00`, median = `9.82`, mean = `123.87`, max = `2,125.87`

**Strongest Correlations with `Class`:**
- **Positive:** `V11` (`+0.1491`), `V4` (`+0.1293`), `V2` (`+0.0846`), `V19` (`+0.0336`), `V8` (`+0.0331`)
- **Negative:** `V17` (`-0.3135`), `V14` (`-0.2934`), `V12` (`-0.2507`), `V10` (`-0.2070`), `V16` (`-0.1872`)

### 15.2 Validation Set Comparison *(from `evaluation_metrics.json`)*

Random Forest's classification threshold was selected on the validation set to maximize F1-score (**`0.399703`**), yielding validation F1 = **`0.869565`**.

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.999577 | 0.895522 | 0.845070 | 0.869565 | 0.853450 | 60 | 7 | 11 | 42,481 |
| Isolation Forest | 0.997345 | 0.261364 | 0.323944 | 0.289308 | 0.147426 | 23 | 65 | 48 | 42,423 |
| Local Outlier Factor | 0.996241 | 0.021505 | 0.028169 | 0.024390 | 0.013864 | 2 | 91 | 69 | 42,397 |

### 15.3 Held-Out Test Set Comparison *(from `model_comparison.csv`)*

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Random Forest** | 0.999460 | 0.913793 | 0.746479 | 0.821705 | 0.818625 | 53 | 5 | 18 | 42,483 |
| **Isolation Forest** | 0.997204 | 0.175676 | 0.183099 | 0.179310 | 0.110586 | 13 | 61 | 58 | 42,427 |
| **Local Outlier Factor** | 0.996781 | 0.014706 | 0.014085 | 0.014388 | 0.010914 | 1 | 67 | 70 | 42,421 |

**Training Configuration Summary *(from `model_metadata.json`)*:**
- Estimated contamination (from training set only): `0.001667`
- **Isolation Forest:** trained on all `198,608` rows in `6.114s`
- **Local Outlier Factor (`novelty=True`):** fitted on `30,000` random unsupervised rows in `20.183s`
- **Random Forest (`class_weight="balanced_subsample"`):** trained on all `198,608` rows in `128.799s`

### 15.4 Discussion
- **Why Accuracy Alone Is Misleading (Proven by Real Results):** Every single model exceeded **99.67% accuracy** on the test set—yet Local Outlier Factor caught only **1 out of 71** real fraud cases (`Recall = 0.0141`, `PR-AUC = 0.0109`)! Evaluating only by accuracy would hide this complete failure on the minority fraud class.
- **Supervised vs Unsupervised Trade-off:** Because **Random Forest** learns directly from labeled fraud examples (`Class`), it strongly outperformed both unsupervised models, catching **53 of 71** fraud transactions with only **5 false alarms** (`Precision = 0.9138`, `F1 = 0.8217`, `PR-AUC = 0.8186`). **Isolation Forest** achieved meaningful unsupervised signal (`13 / 71` caught, `PR-AUC = 0.1106`—roughly 66× higher than the `0.0017` random baseline) without using *any* fraud labels, making it valuable when labeled fraud data is unavailable or new attack patterns emerge.
- **Why LOF Underperformed:** With 30 dimensions (high-dimensional PCA space) and only a `30,000`-row reference sample, local k-nearest-neighbor density estimates struggle to separate subtle fraud points from sparse normal transactions.
- **Visualizations:** All 10 generated charts (`01_normal_vs_fraud_amount.png` through `10_model_comparison.png`) are stored in `reports/figures/` and displayed inside the **Analytics** page of `app.py`.

---

## 16. Testing

| Test Module | Test Cases Covered | Status |
| --- | --- | --- |
| `tests/test_database.py` | DB initialization, empty stats, normal prediction (no alert), suspicious prediction (creates alert), alert status update, invalid status/negative amount rejection, SQL injection blocking (`' OR 1=1 --`), batch insert, CSV export round-trip | Executed (`unittest` via temp DB) — run locally with `python -m unittest tests\test_database.py` |
| `tests/test_pipeline.py` | Missing/empty CSV handling, missing value detection & pipeline imputation, deduplication before split, IF/LOF `-1→1` / `1→0` mapping, invalid single inputs (negative, string, NaN, bool, missing field), Joblib save/load round-trip, normal/suspicious predictions, CSV batch sanitization, evaluation metric structure | Syntax verified; run locally with `pytest` once `.venv` is installed |

---

## 17. Conclusion

This project demonstrates a complete, end-to-end financial transaction anomaly detection workflow combining leakage-free preprocessing, exploratory data analysis, unsupervised and supervised machine learning models, imbalance-aware evaluation, parameterized SQLite persistence, automated testing, and a six-page Streamlit dashboard. The modular architecture ensures consistency between training and deployment while emphasizing security, input validation, privacy, and responsible human-in-the-loop interpretation of anomaly alerts.

---

## 18. Future Scope

1. **Real-Time Streaming Ingestion:** Integrate Apache Kafka or message queues to score transactions in sub-second streaming pipelines.
2. **Explainable AI (SHAP / LIME):** Show per-transaction feature contributions alongside anomaly scores so fraud analysts understand *why* a record was flagged.
3. **Additional Models:** Benchmark Gradient Boosting (XGBoost/LightGBM) and deep Autoencoders using the same held-out evaluation protocol.
4. **Role-Based Authentication:** Add user login and audit logging for multi-analyst production environments.
5. **Drift Monitoring:** Track feature and score distribution shifts over time to trigger periodic model retraining.

---

## 19. References

1. ULB Machine Learning Group — Credit Card Fraud Detection Dataset (Kaggle): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Scikit-learn Documentation — Isolation Forest, Local Outlier Factor, Random Forest, Pipelines & Metrics: https://scikit-learn.org/stable/
3. Pandas Documentation: https://pandas.pydata.org/docs/
4. NumPy Documentation: https://numpy.org/doc/
5. Streamlit Documentation: https://docs.streamlit.io/
6. Plotly Python Graphing Library: https://plotly.com/python/
7. Matplotlib & Seaborn Documentation: https://matplotlib.org/ and https://seaborn.pydata.org/
8. Joblib Documentation: https://joblib.readthedocs.io/
9. Python `sqlite3` Standard Library Documentation: https://docs.python.org/3/library/sqlite3.html

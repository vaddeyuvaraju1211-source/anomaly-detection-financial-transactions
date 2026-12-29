# Project Demonstration Script & Viva Q&A Guide

## Part 1: 7-Minute Live Demonstration Script (For Examiners)

1. **Preparation (Before Viva)**
   - Ensure `.venv` is activated, `data/raw/creditcard.csv` is present, and `python src\train.py` + `python src\eda.py` have already been run so all `.joblib` models and `.png` charts exist.
   - Open two windows: VS Code (showing the modular folder structure) and your browser (`streamlit run app.py` at `http://localhost:8501`).

2. **Minute 1 — Problem & Architecture**
   - Explain the severe class imbalance problem in credit card fraud and why the system combines **two unsupervised models** (Isolation Forest, LOF) with **one supervised model** (Random Forest).
   - Briefly show `src/config.py`, `src/preprocessing.py`, `src/train.py`, `src/database.py`, `src/backend.py`, and `app.py`.

3. **Minute 2 — EDA & Training Evidence**
   - Open **Analytics → EDA Figures** tab and walk through Class Distribution (`06_class_distribution.png`), Correlation Heatmap (`04_correlation_heatmap.png`), and Time Analysis (`05_transaction_time_analysis.png`).
   - Switch to **Algorithm Performance & Confusion Matrix** tab to show real **PR-AUC**, **Precision/Recall/F1**, and the **Confusion Matrix** for each model.

4. **Minute 3 — Single Transaction Detection**
   - Go to **Single Transaction Detection**.
   - Test a typical low-amount transaction (near zero PCA values) → show green **Normal** banner + SQLite confirmation.
   - Test an extreme transaction (high amount + unusual PCA values) → show red **Suspicious** banner, higher anomaly score, risk level, and created Alert ID.
   - Point out the disclaimer banner explaining that predictions are *not proof of fraud*.

5. **Minute 4 — Batch CSV Upload**
   - Go to **Upload Dataset**, show the blank CSV template download and validation, upload a small anonymized sample CSV slice from `creditcard.csv`, run batch detection, and display summary counts + CSV download button.

6. **Minute 5 — Fraud Alerts Workflow**
   - Go to **Fraud Alerts**, filter by Risk Level (`High`), select an Alert ID, change status from `Open` to `Under Review`, add an analyst note, and save — demonstrating persistent SQLite updates.

7. **Minute 6 — Home Dashboard & Reports**
   - Return to **Home Dashboard** to show updated KPI cards, donut chart, and search/filtering.
   - Go to **Reports** and download the filtered prediction report CSV.

8. **Minute 7 — Testing Proof**
   - Run `pytest` (or `python -m unittest tests\test_database.py`) in VS Code terminal to prove automated verification passes.

---

## Part 2: 20 Viva Questions & Clear Answers

### Q1. What is the main goal of your project?
To detect unusual and potentially fraudulent financial transactions using machine learning, compare unsupervised and supervised approaches fairly on imbalanced data, store predictions safely in SQLite, and provide an interactive Streamlit monitoring dashboard.

### Q2. What dataset did you use, and what are `V1`–`V28`?
The Kaggle Credit Card Fraud Detection dataset (`creditcard.csv`). `Time` is elapsed seconds, `Amount` is the transaction amount, `Class` is the target label (`0` Normal, `1` Fraud), and `V1`–`V28` are anonymized numerical features generated using **PCA (Principal Component Analysis)** to protect customer privacy.

### Q3. What is data leakage, and how did you prevent it?
Data leakage occurs when test-set information influences training, producing artificially optimistic metrics. We prevented it in three ways: (1) removing exact duplicate rows *before* splitting, (2) explicitly excluding `Class` from `FEATURE_COLUMNS`, and (3) fitting `SimpleImputer` and `RobustScaler` **only on `X_train`**.

### Q4. Why did you use `RobustScaler` instead of `StandardScaler` for `Time` and `Amount`?
Financial amounts contain extreme outliers (very large purchases). `StandardScaler` uses mean and standard deviation, which outliers heavily distort. `RobustScaler` uses the **median and interquartile range (IQR)**, making scaling stable.

### Q5. Why is Accuracy alone misleading for fraud detection?
Because fraud is rare. On an imbalanced dataset where nearly all rows are normal, a trivial model that predicts `Normal` for every transaction still achieves very high Accuracy while catching **0% of actual fraud**. We therefore focus on **Precision, Recall, F1-score, Confusion Matrix, and PR-AUC**.

### Q6. Explain the difference between Precision and Recall in fraud detection.
- **Precision:** Of all transactions flagged as suspicious, how many were truly fraud? (Measures false-alarm control.)
- **Recall:** Of all real fraud transactions, how many did our model detect? (Measures missed-fraud control.)

### Q7. Why did you use Stratified Train / Validation / Test splitting (70/15/15)?
Stratification (`stratify=y`) keeps nearly the same fraud ratio in all three splits. Having a separate **validation** set allows tuning Random Forest's probability threshold without ever touching the held-out **test** set.

### Q8. How does Isolation Forest work?
It builds random trees that split feature values repeatedly. Normal transactions sit in dense groups and take many splits to isolate, whereas anomalies lie far away and get isolated in very few splits. It requires **no fraud labels (`Class`)** during training.

### Q9. How do you map Isolation Forest and LOF outputs to project labels?
Scikit-learn returns `1` for inliers (normal) and `-1` for outliers (anomalies). We map `-1 → 1` (`Suspicious`) and `1 → 0` (`Normal`), and negate `decision_function` so that **higher `anomaly_score` always means more suspicious**.

### Q10. Why did you set `novelty=True` in Local Outlier Factor?
Default LOF (`novelty=False`) only detects outliers inside the exact dataset it was fitted on and cannot call `.predict()` on new transactions. Setting `novelty=True` allows saving the model with Joblib and scoring unseen validation, test, and user-submitted transactions.

### Q11. How does Random Forest handle class imbalance in your project?
We use `class_weight="balanced_subsample"`, which automatically assigns higher weights to rare fraud examples inside each tree's bootstrap sample, and we select the classification threshold on the validation set to maximize F1-score.

### Q12. What is PR-AUC, and why prefer it over ROC-AUC here?
PR-AUC (Average Precision) measures the area under the **Precision-Recall curve**. On severely imbalanced datasets, ROC-AUC can appear very high due to the huge number of true negatives (`TN`), whereas PR-AUC focuses directly on the minority fraud class.

### Q13. Why do you save the preprocessor with Joblib alongside the models?
At prediction time, raw user input (`Time`, `Amount`, `V1`–`V28`) must be transformed using the **exact same training medians and IQR scaling factors** used during training. Saving `models/preprocessor.joblib` guarantees zero training-serving skew.

### Q14. Why did you use SQLite instead of storing predictions only in CSV files?
SQLite provides structured relational tables (`transactions`, `predictions`, `anomaly_alerts`) with foreign keys, indexes, atomic transactions (rollback on error), fast filtered queries, and analyst update workflows (`Open` → `Confirmed Fraud` / `False Positive`).

### Q15. How did you protect the database against SQL injection?
Every SQL query in `src/database.py` uses **parameterized `?` placeholders** rather than concatenating or interpolating user input directly into SQL strings. This ensures input like `' OR 1=1 --` is treated strictly as plain text.

### Q16. What privacy and security precautions does the app follow?
No hardcoded passwords or API keys, strict numeric/finite/non-negative input validation, discarding extra personal columns (e.g., names or card numbers) before inference and storage, parameterized SQL queries, and anonymized PCA features.

### Q17. Why do you include a disclaimer saying predictions are not proof of fraud?
ML anomaly detectors produce probabilistic/statistical outlier scores and can trigger false positives (e.g., a legitimate user making an unusually large purchase). Human review is essential before blocking accounts or taking action.

### Q18. Why did you use `@st.cache_resource` in `app.py`?
Streamlit reruns the script on user interactions. Caching the loaded Joblib models and preprocessor prevents slow disk reloads every time a user switches pages or clicks a filter.

### Q19. What happens if someone runs the app without training the models first?
`try_load_models()` catches `FileNotFoundError` gracefully and shows a clear warning banner telling the user to place `creditcard.csv` and run `python src/train.py`, instead of crashing with a Python traceback.

### Q20. What are the main limitations and future improvements?
- Current LOF training caps reference samples at `30,000` rows for laptop speed.
- PCA features (`V1`–`V28`) hide original business feature names, making human explanations harder.
- Future upgrades include **SHAP explainability**, streaming ingestion (Kafka), XGBoost/Autoencoder comparisons, role-based login, and data-drift monitoring.

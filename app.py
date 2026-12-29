"""
Phase 5: Professional Streamlit Web Dashboard.

Anomaly Detection in Financial Transactions Using Machine Learning.

Pages:
1. Home Dashboard              - KPI cards, distribution charts, recent history
2. Upload Dataset              - CSV upload, validation, batch prediction & download
3. Single Transaction Detection - Interactive form, live prediction & DB logging
4. Fraud Alerts                - Search/filter alerts & update analyst review status
5. Analytics                   - Live DB analytics, algorithm comparison & EDA figures
6. Reports                     - Filter and export prediction & evaluation CSV reports

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.backend import (
    DISCLAIMER_TEXT,
    predict_batch_transactions,
    predict_single_transaction,
)
from src.config import (
    DB_PATH,
    EVALUATION_METRICS_PATH,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODEL_COMPARISON_CSV_PATH,
    PCA_FEATURES,
)
from src.database import (
    ALLOWED_REVIEW_STATUSES,
    get_all_predictions_for_report,
    get_fraud_alerts,
    get_summary_stats,
    get_transaction_history,
    init_db,
    update_alert_status,
)
from src.model_utils import (
    MODEL_DISPLAY_NAMES,
    MODEL_KEY_IF,
    MODEL_PATHS,
    ModelArtifacts,
    load_all_artifacts,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Financial Transaction Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="auto",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        color: #f8fafc;
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.1rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        color: #ffffff;
    }
    .main-header p {
        margin: 0.25rem 0 0 0;
        font-size: 0.92rem;
        color: #cbd5e1;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1d4ed8;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.55rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-card.alert { border-left-color: #dc2626; }
    .kpi-card.ok { border-left-color: #16a34a; }
    .kpi-card.warn { border-left-color: #d97706; }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .result-box {
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin: 0.75rem 0;
        border: 1px solid;
    }
    .result-normal {
        background-color: #f0fdf4;
        border-color: #86efac;
        color: #14532d;
    }
    .result-suspicious {
        background-color: #fef2f2;
        border-color: #fca5a5;
        color: #7f1d1d;
    }
    .disclaimer-bar {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        color: #78350f;
        padding: 0.65rem 0.9rem;
        border-radius: 6px;
        font-size: 0.84rem;
        margin-top: 0.6rem;
        margin-bottom: 0.8rem;
    }
    /* Responsive adjustments for Android phones & small tablets */
    @media (max-width: 768px) {
        .main-header {
            padding: 0.95rem 1rem;
        }
        .main-header h1 {
            font-size: 1.25rem;
            line-height: 1.3;
        }
        .main-header p {
            font-size: 0.82rem;
        }
        .kpi-value {
            font-size: 1.25rem;
        }
        .result-box {
            padding: 0.8rem 0.9rem;
            font-size: 0.9rem;
            word-break: break-word;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Initialize SQLite database safely on app startup
init_db(DB_PATH)

STATUS_COLORS = {"Normal": "#16a34a", "Suspicious": "#dc2626"}
RISK_COLORS = {"Low": "#16a34a", "Medium": "#d97706", "High": "#dc2626"}


# ---------------------------------------------------------------------------
# Helpers & Cached Model Loader
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained ML models and preprocessor...")
def get_cached_artifacts() -> ModelArtifacts:
    """Load saved Joblib models and preprocessor once per Streamlit session."""
    return load_all_artifacts()


def try_load_models() -> tuple[ModelArtifacts | None, str | None]:
    """Safely load trained artifacts, returning a friendly message if missing."""
    try:
        return get_cached_artifacts(), None
    except FileNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Unexpected error loading models: {exc}"


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="main-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, variant: str = "default") -> None:
    cls = "kpi-card" if variant == "default" else f"kpi-card {variant}"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        f'<div class="disclaimer-bar">{DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to UTF-8 CSV bytes for Streamlit download buttons."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def build_blank_csv_template() -> bytes:
    """Generate a valid empty CSV template with exact required feature columns."""
    empty_df = pd.DataFrame(columns=FEATURE_COLUMNS)
    return df_to_csv_bytes(empty_df)


def load_evaluation_json(path: Path = EVALUATION_METRICS_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def model_selector(key_suffix: str) -> str:
    """Render a consistent model dropdown returning the internal model key."""
    keys = list(MODEL_PATHS.keys())
    return st.selectbox(
        "Select Machine Learning Model",
        options=keys,
        index=keys.index(MODEL_KEY_IF),
        format_func=lambda k: MODEL_DISPLAY_NAMES[k],
        key=f"model_select_{key_suffix}",
        help="Isolation Forest (primary unsupervised), LOF (density unsupervised), Random Forest (supervised).",
    )


def check_models_banner(error_msg: str | None) -> None:
    if error_msg:
        st.warning(
            "**Trained models are not loaded yet.** Place `creditcard.csv` in "
            "`data/raw/creditcard.csv` and run `python src/train.py` in your terminal "
            "to generate the models before running predictions."
        )
        with st.expander("Technical details"):
            st.code(error_msg)


# ---------------------------------------------------------------------------
# Page 1: Home Dashboard
# ---------------------------------------------------------------------------
def page_home_dashboard() -> None:
    render_header(
        "🛡️ Financial Transaction Anomaly Detection",
        "Real-time monitoring dashboard powered by Isolation Forest, Local Outlier Factor, and Random Forest",
    )

    stats = get_summary_stats(DB_PATH)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Transactions", f"{stats['total_transactions']:,}")
    with c2:
        render_kpi_card("Normal", f"{stats['normal_transactions']:,}", "ok")
    with c3:
        render_kpi_card("Suspicious", f"{stats['suspicious_transactions']:,}", "alert")
    with c4:
        render_kpi_card("Suspicious Rate", f"{stats['suspicious_rate_pct']:.2f}%", "warn")
    with c5:
        render_kpi_card("Open Alerts", f"{stats['open_alerts']:,}", "alert")

    render_disclaimer()

    history = get_transaction_history(limit=1000, db_path=DB_PATH)
    if not history:
        st.info(
            "No transactions have been analyzed yet. Use **Upload Dataset** or "
            "**Single Transaction Detection** in the sidebar to run your first prediction."
        )
        return

    hist_df = pd.DataFrame(history)

    st.subheader("Transaction Distribution Overview")
    col_a, col_b = st.columns(2)
    with col_a:
        status_counts = (
            hist_df["prediction_status"].value_counts().reset_index()
        )
        status_counts.columns = ["Status", "Count"]
        fig_pie = px.pie(
            status_counts,
            names="Status",
            values="Count",
            hole=0.5,
            color="Status",
            color_discrete_map=STATUS_COLORS,
            title="Normal vs Suspicious Transactions",
        )
        fig_pie.update_layout(margin=dict(t=40, b=10, l=10, r=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        fig_amt = px.histogram(
            hist_df,
            x="amount",
            color="prediction_status",
            nbins=30,
            color_discrete_map=STATUS_COLORS,
            title="Transaction Amount Distribution",
            labels={"amount": "Transaction Amount", "prediction_status": "Status"},
        )
        fig_amt.update_layout(margin=dict(t=40, b=10, l=10, r=10), barmode="overlay")
        fig_amt.update_traces(opacity=0.75)
        st.plotly_chart(fig_amt, use_container_width=True)

    st.subheader("Recent Transaction History")
    f1, f2 = st.columns([1, 2])
    with f1:
        status_filter = st.selectbox("Filter by Status", ["All", "Normal", "Suspicious"])
    with f2:
        search_tx = st.text_input("Search by Transaction ID", placeholder="e.g., TXN- or CSV-")

    filtered = get_transaction_history(
        limit=200,
        status_filter=status_filter,
        search_query=search_tx,
        db_path=DB_PATH,
    )
    if filtered:
        display_df = pd.DataFrame(filtered)[
            [
                "transaction_id",
                "amount",
                "model_name",
                "prediction_status",
                "anomaly_score",
                "risk_level",
                "source",
                "predicted_at",
            ]
        ]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("No transactions match the selected filter.")


# ---------------------------------------------------------------------------
# Page 2: Upload Dataset
# ---------------------------------------------------------------------------
def page_upload_dataset(artifacts: ModelArtifacts | None, model_err: str | None) -> None:
    render_header(
        "📤 Upload Transaction Dataset",
        "Upload a CSV file containing anonymized transaction features (Time, V1-V28, Amount) for batch screening",
    )
    check_models_banner(model_err)

    col_left, col_right = st.columns([2, 1])
    with col_left:
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="Required columns: Time, V1 through V28, and Amount. If 'Class' exists, it is automatically ignored during prediction.",
        )
    with col_right:
        selected_model = model_selector("upload")
        save_to_db = st.checkbox("Save results to SQLite database (up to 5,000 rows)", value=True)
        st.download_button(
            label="Download Blank CSV Template",
            data=build_blank_csv_template(),
            file_name="transaction_upload_template.csv",
            mime="text/csv",
            use_container_width=True,
        )

    render_disclaimer()

    if uploaded_file is None:
        st.info("Upload a CSV file above to validate columns and run batch anomaly detection.")
        return

    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not parse uploaded CSV file: {exc}")
        return

    st.write(f"**Loaded file:** `{uploaded_file.name}` — **{len(raw_df):,} rows × {len(raw_df.columns)} columns**")
    with st.expander("Preview Uploaded Data (first 5 rows)"):
        st.dataframe(raw_df.head(5), use_container_width=True)

    missing_cols = [c for c in FEATURE_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        st.error(
            f"Validation failed — missing required columns: `{missing_cols}`.\n\n"
            "Download the blank template above to check the exact required headers."
        )
        return

    st.success("All 30 required feature columns (`Time`, `V1`–`V28`, `Amount`) are present.")

    if st.button("Run Batch Anomaly Detection", type="primary", disabled=(artifacts is None)):
        with st.spinner("Running preprocessing and anomaly detection..."):
            try:
                batch_res = predict_batch_transactions(
                    df=raw_df,
                    model_key=selected_model,
                    save_to_db=save_to_db,
                    source="csv_upload",
                    artifacts=artifacts,
                    db_path=DB_PATH,
                )
            except Exception as exc:
                st.error(f"Batch detection failed: {exc}")
                return

        summary = batch_res["summary"]
        pred_df = batch_res["predictions_df"]

        st.subheader("Batch Detection Summary")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Processed", f"{summary['total_transactions']:,}")
        with m2:
            render_kpi_card("Normal", f"{summary['normal_count']:,}", "ok")
        with m3:
            render_kpi_card("Suspicious", f"{summary['suspicious_count']:,}", "alert")
        with m4:
            render_kpi_card("High Risk", f"{summary['high_risk_count']:,}", "warn")

        if save_to_db:
            db_info = summary["database"]
            st.success(
                f"Saved **{db_info['saved_rows']:,}** predictions to SQLite "
                f"(**{db_info['alerts_created']:,}** fraud alerts created)."
            )
            if db_info["truncated_for_db"]:
                st.info("Only the first 5,000 rows were stored in SQLite; the full results are available in the CSV download below.")

        st.subheader("Prediction Results")
        result_cols = [
            "transaction_id",
            "Time",
            "Amount",
            "prediction_status",
            "anomaly_score",
            "risk_level",
            "model_used",
        ]
        st.dataframe(pred_df[result_cols].head(500), use_container_width=True, hide_index=True)

        st.download_button(
            label="Download Full Batch Predictions (CSV)",
            data=df_to_csv_bytes(pred_df),
            file_name="batch_anomaly_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Page 3: Single Transaction Detection
# ---------------------------------------------------------------------------
def page_single_detection(artifacts: ModelArtifacts | None, model_err: str | None) -> None:
    render_header(
        "🔍 Single Transaction Detection",
        "Enter anonymized transaction attributes to evaluate anomaly risk and store the prediction in SQLite",
    )
    check_models_banner(model_err)
    render_disclaimer()

    selected_model = model_selector("single")

    # Mobile-friendly one-tap synthetic demo presets (not real customer records)
    st.caption("Quick Demo Fill (synthetic test inputs for fast testing on mobile/desktop):")
    q1, q2, q3 = st.columns(3)
    if q1.button("Load Typical Normal Sample", use_container_width=True):
        st.session_state["input_Time"] = 45000.0
        st.session_state["input_Amount"] = 25.00
        for feat in PCA_FEATURES:
            st.session_state[f"input_{feat}"] = 0.0
        st.rerun()
    if q2.button("Load Extreme Outlier Sample", use_container_width=True):
        st.session_state["input_Time"] = 85000.0
        st.session_state["input_Amount"] = 4500.00
        for feat in PCA_FEATURES:
            st.session_state[f"input_{feat}"] = 0.0
        st.session_state["input_V1"] = -6.0
        st.session_state["input_V4"] = 5.5
        st.session_state["input_V10"] = -8.0
        st.session_state["input_V11"] = 6.0
        st.session_state["input_V12"] = -9.0
        st.session_state["input_V14"] = -10.0
        st.session_state["input_V17"] = -11.0
        st.rerun()
    if q3.button("Reset to Defaults", use_container_width=True):
        st.session_state["input_Time"] = 0.0
        st.session_state["input_Amount"] = 100.00
        for feat in PCA_FEATURES:
            st.session_state[f"input_{feat}"] = 0.0
        st.rerun()

    # Ensure defaults exist cleanly in session state
    st.session_state.setdefault("input_Time", 0.0)
    st.session_state.setdefault("input_Amount", 100.0)
    for feat in PCA_FEATURES:
        st.session_state.setdefault(f"input_{feat}", 0.0)

    with st.form("single_tx_form"):
        st.markdown("#### Primary Transaction Details")
        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            tx_time = st.number_input("Time (seconds since start)", min_value=0.0, step=10.0, key="input_Time")
        with col2:
            amount = st.number_input("Transaction Amount", min_value=0.0, step=10.0, format="%.2f", key="input_Amount")
        with col3:
            save_to_db = st.checkbox("Save prediction to SQLite", value=True)

        pca_inputs: dict[str, float] = {}
        with st.expander("PCA Features V1 – V14 (Anonymized — optional to edit)", expanded=False):
            cols_a = st.columns(7)
            for idx, feat in enumerate(PCA_FEATURES[:14]):
                with cols_a[idx % 7]:
                    pca_inputs[feat] = st.number_input(feat, format="%.4f", key=f"input_{feat}")

        with st.expander("PCA Features V15 – V28 (Anonymized — optional to edit)", expanded=False):
            cols_b = st.columns(7)
            for idx, feat in enumerate(PCA_FEATURES[14:]):
                with cols_b[idx % 7]:
                    pca_inputs[feat] = st.number_input(feat, format="%.4f", key=f"input_{feat}")

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary",
            disabled=(artifacts is None),
            use_container_width=True,
        )

    if not submitted:
        return

    payload: dict[str, Any] = {"Time": tx_time, "Amount": amount, **pca_inputs}
    try:
        res = predict_single_transaction(
            tx_data=payload,
            model_key=selected_model,
            save_to_db=save_to_db,
            source="manual",
            artifacts=artifacts,
            db_path=DB_PATH,
        )
    except Exception as exc:
        st.error(f"Could not process transaction: {exc}")
        return

    is_suspicious = res["predicted_label"] == 1
    css_class = "result-suspicious" if is_suspicious else "result-normal"
    heading = "⚠️ SUSPICIOUS TRANSACTION DETECTED" if is_suspicious else "✅ NORMAL TRANSACTION"

    st.markdown(
        f"""
        <div class="result-box {css_class}">
            <h3 style="margin:0 0 0.4rem 0;">{heading}</h3>
            <p style="margin:0;">
                <strong>Transaction ID:</strong> {res['transaction_id']} &nbsp;|&nbsp;
                <strong>Model:</strong> {res['model_name']} &nbsp;|&nbsp;
                <strong>Amount:</strong> {res['amount']:,.2f} &nbsp;|&nbsp;
                <strong>Anomaly Score:</strong> {res['anomaly_score']:.6f} &nbsp;|&nbsp;
                <strong>Risk Level:</strong> {res['risk_level']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if res["database"]["saved"]:
        msg = f"Saved to SQLite (Prediction ID: `{res['database']['prediction_id']}`)."
        if res["database"]["alert_id"] is not None:
            msg += f" Fraud alert created (Alert ID: `{res['database']['alert_id']}`)."
        st.caption(msg)


# ---------------------------------------------------------------------------
# Page 4: Fraud Alerts
# ---------------------------------------------------------------------------
def page_fraud_alerts() -> None:
    render_header(
        "🚨 Fraud Alerts Queue",
        "Inspect suspicious transactions flagged by ML models and update analyst review status",
    )
    render_disclaimer()

    f1, f2, f3 = st.columns([1, 1, 2])
    with f1:
        risk_filter = st.selectbox("Risk Level", ["All", "High", "Medium", "Low"])
    with f2:
        review_filter = st.selectbox("Review Status", ["All", *ALLOWED_REVIEW_STATUSES])
    with f3:
        search_query = st.text_input("Search Transaction ID", placeholder="e.g., TXN-2026...")

    alerts = get_fraud_alerts(
        risk_filter=risk_filter,
        review_status_filter=review_filter,
        search_query=search_query,
        limit=500,
        db_path=DB_PATH,
    )

    if not alerts:
        st.info("No fraud alerts match your current filters.")
        return

    alerts_df = pd.DataFrame(alerts)
    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Matching Alerts", f"{len(alerts_df):,}", "alert")
    with k2:
        high_cnt = int((alerts_df["risk_level"] == "High").sum())
        render_kpi_card("High Risk", f"{high_cnt:,}", "alert")
    with k3:
        open_cnt = int((alerts_df["review_status"] == "Open").sum())
        render_kpi_card("Open for Review", f"{open_cnt:,}", "warn")

    st.subheader("Suspicious Transaction Records")
    display_cols = [
        "alert_id",
        "transaction_id",
        "amount",
        "anomaly_score",
        "risk_level",
        "prediction_status",
        "model_name",
        "review_status",
        "analyst_notes",
        "updated_at",
    ]
    st.dataframe(alerts_df[display_cols], use_container_width=True, hide_index=True)

    st.subheader("Update Alert Review Status")
    alert_ids = [int(a["alert_id"]) for a in alerts]
    with st.form("update_alert_form"):
        u1, u2 = st.columns(2)
        with u1:
            selected_alert_id = st.selectbox("Select Alert ID", options=alert_ids)
        with u2:
            new_status = st.selectbox("New Review Status", options=list(ALLOWED_REVIEW_STATUSES))
        notes = st.text_area("Analyst Notes", placeholder="Document verification findings (do not enter PII or card numbers).")
        save_update = st.form_submit_button("Save Alert Update", type="primary")

    if save_update:
        try:
            ok = update_alert_status(
                alert_id=selected_alert_id,
                review_status=new_status,
                analyst_notes=notes,
                db_path=DB_PATH,
            )
            if ok:
                st.success(f"Alert #{selected_alert_id} updated to **{new_status}**.")
                st.rerun()
            else:
                st.error(f"Alert #{selected_alert_id} was not found.")
        except Exception as exc:
            st.error(f"Failed to update alert: {exc}")


# ---------------------------------------------------------------------------
# Page 5: Analytics
# ---------------------------------------------------------------------------
def page_analytics() -> None:
    render_header(
        "📊 Analytics & Model Evaluation",
        "Interactive prediction analytics from SQLite plus real held-out test metrics from Phase 3 training",
    )

    tab_live, tab_eval, tab_eda = st.tabs(
        ["Live Prediction Analytics", "Algorithm Performance & Confusion Matrix", "EDA Figures"]
    )

    # Tab 1: Live DB Analytics
    with tab_live:
        history = get_transaction_history(limit=2000, db_path=DB_PATH)
        if not history:
            st.info("No prediction history in SQLite yet. Run predictions on Page 2 or Page 3 first.")
        else:
            df = pd.DataFrame(history)
            c1, c2 = st.columns(2)
            with c1:
                fig_score = px.histogram(
                    df,
                    x="anomaly_score",
                    color="prediction_status",
                    nbins=35,
                    color_discrete_map=STATUS_COLORS,
                    title="Anomaly Score Distribution (Higher = More Suspicious)",
                )
                st.plotly_chart(fig_score, use_container_width=True)
            with c2:
                risk_counts = df["risk_level"].value_counts().reset_index()
                risk_counts.columns = ["Risk Level", "Count"]
                fig_risk = px.bar(
                    risk_counts,
                    x="Risk Level",
                    y="Count",
                    color="Risk Level",
                    color_discrete_map=RISK_COLORS,
                    title="Risk Level Breakdown",
                )
                st.plotly_chart(fig_risk, use_container_width=True)

            model_stats = (
                df.groupby(["model_name", "prediction_status"])
                .size()
                .reset_index(name="count")
            )
            fig_model = px.bar(
                model_stats,
                x="model_name",
                y="count",
                color="prediction_status",
                barmode="group",
                color_discrete_map=STATUS_COLORS,
                title="Predictions by Algorithm",
                labels={"model_name": "Model", "count": "Transactions"},
            )
            st.plotly_chart(fig_model, use_container_width=True)

    # Tab 2: Real offline evaluation metrics from Phase 3
    with tab_eval:
        eval_data = load_evaluation_json(EVALUATION_METRICS_PATH)
        if eval_data is None or "test" not in eval_data:
            st.warning(
                "No real evaluation metrics found yet (`reports/evaluation_metrics.json`). "
                "Run `python src/train.py` after placing `creditcard.csv` to populate real metrics."
            )
        else:
            test_metrics = eval_data["test"]
            if MODEL_COMPARISON_CSV_PATH.exists():
                comp_df = pd.read_csv(MODEL_COMPARISON_CSV_PATH)
                st.subheader("Held-Out Test Set Comparison Table")
                st.dataframe(comp_df, use_container_width=True, hide_index=True)

                melted = comp_df.melt(
                    id_vars=["model_name"],
                    value_vars=["accuracy", "precision", "recall", "f1_score", "pr_auc"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig_comp = px.bar(
                    melted,
                    x="Metric",
                    y="Score",
                    color="model_name",
                    barmode="group",
                    range_y=[0, 1.08],
                    title="Algorithm Performance Comparison (Test Set)",
                )
                st.plotly_chart(fig_comp, use_container_width=True)

            st.subheader("Interactive Confusion Matrix")
            model_keys = list(test_metrics.keys())
            chosen_key = st.selectbox(
                "Choose model to inspect",
                options=model_keys,
                format_func=lambda k: test_metrics[k]["model_name"],
            )
            cm = test_metrics[chosen_key]["confusion_matrix"]
            matrix = cm["matrix"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=matrix,
                    x=["Predicted Normal", "Predicted Fraud"],
                    y=["Actual Normal", "Actual Fraud"],
                    text=[[f"{v:,}" for v in row] for row in matrix],
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                title=f"Confusion Matrix — {test_metrics[chosen_key]['model_name']}",
                yaxis=dict(autorange="reversed"),
                height=380,
            )
            st.plotly_chart(fig_cm, use_container_width=True)

            pr_curve_img = FIGURES_DIR / "09_precision_recall_curves.png"
            if pr_curve_img.exists():
                st.subheader("Precision-Recall Curves")
                st.image(str(pr_curve_img), use_container_width=True)

    # Tab 3: Saved EDA figures
    with tab_eda:
        eda_images = sorted(FIGURES_DIR.glob("0[1-7]_*.png"))
        if not eda_images:
            st.info(
                "No EDA figures found yet in `reports/figures/`. "
                "Run `python src/eda.py` after placing `creditcard.csv`."
            )
        else:
            for img_path in eda_images:
                caption = img_path.stem.replace("_", " ").title()
                st.image(str(img_path), caption=caption, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 6: Reports
# ---------------------------------------------------------------------------
def page_reports() -> None:
    render_header(
        "📥 Anomaly Detection Reports",
        "Filter stored prediction records and export clean CSV reports for documentation and review",
    )

    c1, c2 = st.columns(2)
    with c1:
        status_filter = st.selectbox("Prediction Status", ["All", "Normal", "Suspicious"], key="rep_status")
    with c2:
        model_options = ["All"] + list(MODEL_DISPLAY_NAMES.values())
        model_filter = st.selectbox("Model Used", model_options, key="rep_model")

    records = get_all_predictions_for_report(
        status_filter=status_filter,
        model_name_filter=model_filter,
        db_path=DB_PATH,
    )

    if records:
        report_df = pd.DataFrame(records)
        st.write(f"**Matching records:** {len(report_df):,}")
        st.dataframe(report_df.head(500), use_container_width=True, hide_index=True)

        st.download_button(
            label="Download Prediction Report (CSV)",
            data=df_to_csv_bytes(report_df),
            file_name="anomaly_detection_report.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )
    else:
        st.info("No prediction records match your filters yet.")

    st.divider()
    st.subheader("Offline Model Evaluation Export")
    if MODEL_COMPARISON_CSV_PATH.exists():
        comp_df = pd.read_csv(MODEL_COMPARISON_CSV_PATH)
        st.download_button(
            label="Download Model Comparison Metrics (CSV)",
            data=df_to_csv_bytes(comp_df),
            file_name="model_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.caption("Run `python src/train.py` to generate `reports/model_comparison.csv`.")


# ---------------------------------------------------------------------------
# Sidebar Navigation & App Router
# ---------------------------------------------------------------------------
def main() -> None:
    st.sidebar.markdown("## 🛡️ Navigation")
    page = st.sidebar.radio(
        "Go to",
        options=[
            "Home Dashboard",
            "Upload Dataset",
            "Single Transaction Detection",
            "Fraud Alerts",
            "Analytics",
            "Reports",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    artifacts, model_err = try_load_models()
    if artifacts is not None:
        st.sidebar.success("Models Loaded")
    else:
        st.sidebar.warning("Models Not Trained Yet")

    st.sidebar.caption(
        "Final-Year CSE Project\n\n"
        "**Anomaly Detection in Financial Transactions Using Machine Learning**"
    )

    if page == "Home Dashboard":
        page_home_dashboard()
    elif page == "Upload Dataset":
        page_upload_dataset(artifacts, model_err)
    elif page == "Single Transaction Detection":
        page_single_detection(artifacts, model_err)
    elif page == "Fraud Alerts":
        page_fraud_alerts()
    elif page == "Analytics":
        page_analytics()
    elif page == "Reports":
        page_reports()


if __name__ == "__main__":
    main()

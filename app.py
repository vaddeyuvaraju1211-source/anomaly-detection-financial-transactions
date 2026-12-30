"""
Realistic Financial Transaction Anomaly Detection Operations Dashboard.

Built with Streamlit, Plotly, SQLite, and three real trained Scikit-learn models:
- Isolation Forest (unsupervised anomaly detection)
- Local Outlier Factor with novelty=True (density-based anomaly detection)
- Random Forest Classifier (supervised fraud classification)

Pages:
1. Command Center              - Executive KPIs, quick actions, live charts & feed
2. Live Transaction Monitor    - Real-time gateway simulator using real Kaggle rows
3. Batch CSV Screening         - Upload/validate CSV, batch score & download results
4. Single Transaction Analyzer - Presets, 3-model consensus, score gauge & check
5. Fraud Alert Queue           - Case triage, quick resolve buttons & analyst notes
6. Analytics & Benchmarks      - Live DB ops, test-set benchmarks, CM & EDA gallery
7. Reports & Audit Export      - Multi-export CSV/TXT center & safe DB maintenance

Run locally:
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
    EDA_SUMMARY_PATH,
    EVALUATION_METRICS_PATH,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODEL_COMPARISON_CSV_PATH,
    PCA_FEATURES,
    SAMPLE_TRANSACTIONS_PATH,
    TARGET_COLUMN,
)
from src.database import (
    ALLOWED_REVIEW_STATUSES,
    clear_all_records,
    get_alert_status_counts,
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
    MODEL_KEY_LOF,
    MODEL_KEY_RF,
    MODEL_PATHS,
    ModelArtifacts,
    load_all_artifacts,
    predict_dataframe,
)

# ---------------------------------------------------------------------------
# Navigation Pages
# ---------------------------------------------------------------------------
PAGE_HOME = "Command Center"
PAGE_LIVE = "Live Transaction Monitor"
PAGE_UPLOAD = "Batch CSV Screening"
PAGE_SINGLE = "Single Transaction Analyzer"
PAGE_ALERTS = "Fraud Alert Queue"
PAGE_ANALYTICS = "Analytics & Benchmarks"
PAGE_REPORTS = "Reports & Audit Export"

NAV_PAGES = [
    PAGE_HOME,
    PAGE_LIVE,
    PAGE_UPLOAD,
    PAGE_SINGLE,
    PAGE_ALERTS,
    PAGE_ANALYTICS,
    PAGE_REPORTS,
]

# ---------------------------------------------------------------------------
# Page Config & Modern Fintech Console CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="FraudShield ML — Financial Anomaly Operations",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="auto",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
    }
    .brand-bar {
        background: linear-gradient(125deg, #0b1220 0%, #162a45 55%, #1d4ed8 100%);
        color: #f8fafc;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.0rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
    }
    .brand-bar h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.01em;
    }
    .brand-bar p {
        margin: 0.25rem 0 0 0;
        font-size: 0.90rem;
        color: #dbeafe;
    }
    .status-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.7rem;
    }
    .status-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #f8fafc;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .status-pill.ok {
        background: rgba(22, 163, 74, 0.25);
        border-color: rgba(134, 239, 172, 0.6);
    }
    .status-pill.warn {
        background: rgba(217, 119, 6, 0.28);
        border-color: rgba(253, 230, 138, 0.6);
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #1d4ed8;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .kpi-card.alert { border-top-color: #dc2626; }
    .kpi-card.ok { border-top-color: #16a34a; }
    .kpi-card.warn { border-top-color: #d97706; }
    .kpi-card.info { border-top-color: #0284c7; }
    .kpi-label {
        font-size: 0.73rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 750;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.74rem;
        color: #64748b;
        margin-top: 0.15rem;
    }
    .decision-card {
        padding: 1.05rem 1.25rem;
        border-radius: 10px;
        margin: 0.75rem 0;
        border: 1px solid;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .decision-normal {
        background: #f0fdf4;
        border-color: #86efac;
        border-left: 5px solid #16a34a;
        color: #14532d;
    }
    .decision-suspicious {
        background: #fef2f2;
        border-color: #fca5a5;
        border-left: 5px solid #dc2626;
        color: #7f1d1d;
    }
    .badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        margin-left: 0.35rem;
    }
    .badge-high { background: #fee2e2; color: #991b1b; }
    .badge-medium { background: #fef3c7; color: #92400e; }
    .badge-low { background: #dcfce7; color: #166534; }
    .disclaimer-bar {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        color: #78350f;
        padding: 0.6rem 0.9rem;
        border-radius: 8px;
        font-size: 0.82rem;
        margin: 0.55rem 0 0.85rem 0;
    }
    .section-note {
        font-size: 0.84rem;
        color: #475569;
        margin-bottom: 0.5rem;
    }
    /* Responsive adjustments for Android phones & small tablets */
    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.75rem;
            padding-right: 0.75rem;
            padding-top: 1.0rem;
        }
        .brand-bar {
            padding: 0.95rem 1rem;
        }
        .brand-bar h1 {
            font-size: 1.22rem;
            line-height: 1.3;
        }
        .brand-bar p {
            font-size: 0.80rem;
        }
        .kpi-value {
            font-size: 1.28rem;
        }
        .decision-card {
            padding: 0.85rem 0.95rem;
            font-size: 0.90rem;
            word-break: break-word;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

STATUS_COLORS = {"Normal": "#16a34a", "Suspicious": "#dc2626"}
RISK_COLORS = {"Low": "#16a34a", "Medium": "#d97706", "High": "#dc2626"}

# Initialize SQLite database safely on app startup
init_db(DB_PATH)
st.session_state.setdefault("nav_page", PAGE_HOME)
st.session_state.setdefault("stream_cursor", 0)
st.session_state.setdefault("last_live_batch", None)
st.session_state.setdefault("last_single_result", None)
st.session_state.setdefault("last_single_consensus", None)


# ---------------------------------------------------------------------------
# Cached Loaders & Shared Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained ML models and preprocessor...")
def get_cached_artifacts() -> ModelArtifacts:
    return load_all_artifacts()


def try_load_models() -> tuple[ModelArtifacts | None, str | None]:
    try:
        return get_cached_artifacts(), None
    except FileNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Unexpected error loading models: {exc}"


@st.cache_data(show_spinner=False)
def load_sample_pool() -> pd.DataFrame | None:
    """Load the 200-row real anonymized Kaggle sample pool (160 Normal, 40 Fraud)."""
    if not SAMPLE_TRANSACTIONS_PATH.exists():
        return None
    try:
        df = pd.read_csv(SAMPLE_TRANSACTIONS_PATH)
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            return None
        return df
    except Exception:
        return None


def navigate_to(page_name: str) -> None:
    """Callback-safe navigation switcher."""
    if page_name in NAV_PAGES:
        st.session_state["nav_page"] = page_name


def render_header(
    title: str,
    subtitle: str,
    models_ready: bool = False,
    sample_ready: bool = False,
) -> None:
    m_cls = "ok" if models_ready else "warn"
    m_txt = "● Models Active (IF · LOF · RF)" if models_ready else "○ Models Not Loaded"
    s_cls = "ok" if sample_ready else "warn"
    s_txt = "● Real Sample Feed Ready (200 txns)" if sample_ready else "○ Sample Pool Missing"
    st.markdown(
        f"""
        <div class="brand-bar">
            <h1>{title}</h1>
            <p>{subtitle}</p>
            <div class="status-strip">
                <span class="status-pill {m_cls}">{m_txt}</span>
                <span class="status-pill ok">● SQLite Connected</span>
                <span class="status-pill {s_cls}">{s_txt}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    variant: str = "default",
) -> None:
    cls = "kpi-card" if variant == "default" else f"kpi-card {variant}"
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        f'<div class="disclaimer-bar">{DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


def check_models_banner(error_msg: str | None) -> None:
    if error_msg:
        st.warning(
            "**Trained models are not loaded yet.** Place `creditcard.csv` in "
            "`data/raw/creditcard.csv` and run `python src/train.py` before running predictions."
        )
        with st.expander("Technical details"):
            st.code(error_msg)


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def build_blank_csv_template() -> bytes:
    return df_to_csv_bytes(pd.DataFrame(columns=FEATURE_COLUMNS))


def load_evaluation_json(path: Path = EVALUATION_METRICS_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def model_selector(key_suffix: str, default_key: str = MODEL_KEY_RF) -> str:
    keys = list(MODEL_PATHS.keys())
    idx = keys.index(default_key) if default_key in keys else 0
    return st.selectbox(
        "Active Detection Model",
        options=keys,
        index=idx,
        format_func=lambda k: MODEL_DISPLAY_NAMES[k],
        key=f"model_select_{key_suffix}",
        help="Random Forest (supervised, highest PR-AUC), Isolation Forest (primary unsupervised), LOF (density unsupervised).",
    )


def build_risk_gauge(score: float, model_key: str, risk_level: str) -> go.Figure:
    """Create a sleek Plotly indicator gauge calibrated per model type."""
    if model_key == MODEL_KEY_RF:
        axis_min, axis_max = 0.0, 1.0
        steps = [
            {"range": [0.0, 0.30], "color": "#dcfce7"},
            {"range": [0.30, 0.70], "color": "#fef3c7"},
            {"range": [0.70, 1.0], "color": "#fee2e2"},
        ]
        threshold_val = 0.40
        title_txt = "Fraud Probability (Random Forest)"
        bar_color = RISK_COLORS.get(risk_level, "#1d4ed8")
    elif model_key == MODEL_KEY_IF:
        axis_min, axis_max = -0.35, 0.25
        steps = [
            {"range": [-0.35, -0.169], "color": "#dcfce7"},
            {"range": [-0.169, 0.0], "color": "#fef3c7"},
            {"range": [0.0, 0.25], "color": "#fee2e2"},
        ]
        threshold_val = 0.0
        title_txt = "Anomaly Score (Isolation Forest | >0 = Flagged)"
        bar_color = RISK_COLORS.get(risk_level, "#1d4ed8")
    else:
        axis_min, axis_max = -1.6, 3.0
        steps = [
            {"range": [-1.6, -0.997], "color": "#dcfce7"},
            {"range": [-0.997, 0.0], "color": "#fef3c7"},
            {"range": [0.0, 3.0], "color": "#fee2e2"},
        ]
        threshold_val = 0.0
        title_txt = "Anomaly Score (LOF | >0 = Flagged)"
        bar_color = RISK_COLORS.get(risk_level, "#1d4ed8")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"valueformat": ".4f", "font": {"size": 28}},
            title={"text": title_txt, "font": {"size": 13}},
            gauge={
                "axis": {"range": [axis_min, axis_max]},
                "bar": {"color": bar_color},
                "steps": steps,
                "threshold": {
                    "line": {"color": "#0f172a", "width": 3},
                    "thickness": 0.78,
                    "value": threshold_val,
                },
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=42, b=10))
    return fig


def score_all_models(tx_dict: dict[str, Any], artifacts: ModelArtifacts) -> pd.DataFrame:
    """Run all 3 trained models side-by-side on a single transaction without writing duplicates to DB."""
    df_one = pd.DataFrame([{col: float(tx_dict[col]) for col in FEATURE_COLUMNS}], columns=FEATURE_COLUMNS)
    rows = []
    for key in [MODEL_KEY_RF, MODEL_KEY_IF, MODEL_KEY_LOF]:
        pred_df = predict_dataframe(df_one, model_key=key, artifacts=artifacts)
        r = pred_df.iloc[0]
        rows.append(
            {
                "Model": MODEL_DISPLAY_NAMES[key],
                "Verdict": str(r["prediction_status"]),
                "Risk Level": str(r["risk_level"]),
                "Score": round(float(r["anomaly_score"]), 6),
                "Type": "Supervised" if key == MODEL_KEY_RF else "Unsupervised",
            }
        )
    return pd.DataFrame(rows)


def render_decision_card(res: dict[str, Any]) -> None:
    is_susp = res["predicted_label"] == 1
    css_cls = "decision-suspicious" if is_susp else "decision-normal"
    icon_title = "⚠️ FLAGGED — SUSPICIOUS TRANSACTION" if is_susp else "✅ CLEARED — NORMAL TRANSACTION"
    risk = res["risk_level"]
    badge_cls = f"badge-{risk.lower()}"
    st.markdown(
        f"""
        <div class="decision-card {css_cls}">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem;">
                <strong style="font-size:1.05rem;">{icon_title}</strong>
                <span class="badge {badge_cls}">{risk.upper()} RISK</span>
            </div>
            <div style="margin-top:0.45rem; font-size:0.89rem;">
                <strong>Transaction ID:</strong> <code>{res['transaction_id']}</code> &nbsp;|&nbsp;
                <strong>Amount:</strong> ${res['amount']:,.2f} &nbsp;|&nbsp;
                <strong>Model:</strong> {res['model_name']} &nbsp;|&nbsp;
                <strong>Score:</strong> {res['anomaly_score']:.6f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def process_real_pool_slice(
    pool_df: pd.DataFrame,
    count: int,
    model_key: str,
    artifacts: ModelArtifacts,
    source_label: str = "real_stream",
) -> tuple[pd.DataFrame, int]:
    """Slice next `count` real anonymized rows (wrapping cleanly) and score through backend."""
    total_pool = len(pool_df)
    start = int(st.session_state["stream_cursor"]) % total_pool
    indices = [(start + i) % total_pool for i in range(count)]
    slice_df = pool_df.iloc[indices].reset_index(drop=True)

    # Keep true Kaggle label separate strictly for optional post-prediction verification
    actual_labels = (
        slice_df[TARGET_COLUMN].astype(int).tolist()
        if TARGET_COLUMN in slice_df.columns
        else None
    )

    batch_res = predict_batch_transactions(
        df=slice_df,
        model_key=model_key,
        save_to_db=True,
        source=source_label,
        artifacts=artifacts,
        db_path=DB_PATH,
    )
    out_df = batch_res["predictions_df"].copy()
    if actual_labels is not None:
        out_df["actual_class_ref"] = actual_labels
        out_df["actual_status_ref"] = ["Fraud" if v == 1 else "Normal" for v in actual_labels]

    new_cursor = (start + count) % total_pool
    st.session_state["stream_cursor"] = new_cursor
    return out_df, new_cursor


# ---------------------------------------------------------------------------
# Page 1: Command Center (Home Dashboard)
# ---------------------------------------------------------------------------
def page_home_dashboard(
    artifacts: ModelArtifacts | None,
    model_err: str | None,
    sample_df: pd.DataFrame | None,
) -> None:
    render_header(
        "🛡️ FraudShield ML — Financial Operations Center",
        "Real-time transaction anomaly screening, risk scoring, and fraud case triage powered by Scikit-learn & SQLite",
        models_ready=(artifacts is not None),
        sample_ready=(sample_df is not None),
    )
    check_models_banner(model_err)

    stats = get_summary_stats(DB_PATH)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Screened", f"{stats['total_transactions']:,}", f"Avg ${stats['avg_amount']:,.2f}", "info")
    with c2:
        render_kpi_card("Normal Cleared", f"{stats['normal_transactions']:,}", "No alert raised", "ok")
    with c3:
        render_kpi_card("Suspicious Flagged", f"{stats['suspicious_transactions']:,}", f"{stats['suspicious_rate_pct']:.2f}% flag rate", "alert")
    with c4:
        render_kpi_card("Flagged Exposure", f"${stats['suspicious_amount_total']:,.2f}", f"{stats['high_risk_transactions']:,} high risk", "warn")
    with c5:
        render_kpi_card("Open Alerts", f"{stats['open_alerts']:,}", "Pending triage", "alert")

    # Quick Action Bar (all wired to real actions/callbacks!)
    st.markdown("#### Quick Operations")
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        if st.button(
            "▶ Analyze Real Batch (25 txns)",
            type="primary",
            disabled=(artifacts is None or sample_df is None),
            use_container_width=True,
        ):
            with st.spinner("Screening 25 real anonymized transactions..."):
                out_df, _ = process_real_pool_slice(
                    sample_df, count=25, model_key=MODEL_KEY_RF, artifacts=artifacts, source_label="command_center"
                )
            susp_n = int((out_df["predicted_label"] == 1).sum())
            st.toast(f"Screened 25 real transactions ({susp_n} flagged suspicious)!", icon="✅")
            st.rerun()
    with a2:
        st.button("📡 Open Live Monitor", on_click=navigate_to, args=(PAGE_LIVE,), use_container_width=True)
    with a3:
        st.button("🚨 Open Alert Queue", on_click=navigate_to, args=(PAGE_ALERTS,), use_container_width=True)
    with a4:
        if st.button("🔄 Refresh Metrics", use_container_width=True):
            st.rerun()

    render_disclaimer()

    history = get_transaction_history(limit=1500, db_path=DB_PATH)
    if not history:
        st.info(
            "No transactions have been logged yet. Click **Analyze Real Batch (25 txns)** above "
            "or open **Live Transaction Monitor** to process real anonymized Kaggle transactions immediately!"
        )
        return

    hist_df = pd.DataFrame(history)

    st.subheader("Live Monitoring Visualizations")
    col_a, col_b, col_c = st.columns([1.0, 1.35, 1.0])
    with col_a:
        sc = hist_df["prediction_status"].value_counts().reset_index()
        sc.columns = ["Status", "Count"]
        fig_pie = px.pie(
            sc,
            names="Status",
            values="Count",
            hole=0.58,
            color="Status",
            color_discrete_map=STATUS_COLORS,
            title="Cleared vs Flagged",
        )
        fig_pie.update_layout(height=300, margin=dict(t=42, b=10, l=8, r=8))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        fig_scatter = px.scatter(
            hist_df,
            x="amount",
            y="anomaly_score",
            color="prediction_status",
            color_discrete_map=STATUS_COLORS,
            hover_data=["transaction_id", "risk_level", "model_name"],
            title="Amount vs Anomaly Score (Hover to Inspect)",
            labels={"amount": "Amount ($)", "anomaly_score": "Anomaly Score"},
        )
        fig_scatter.update_layout(height=300, margin=dict(t=42, b=10, l=8, r=8))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_c:
        rc = hist_df["risk_level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0).reset_index()
        rc.columns = ["Risk", "Count"]
        fig_risk = px.bar(
            rc,
            x="Risk",
            y="Count",
            color="Risk",
            color_discrete_map=RISK_COLORS,
            title="Risk Tier Distribution",
        )
        fig_risk.update_layout(height=300, showlegend=False, margin=dict(t=42, b=10, l=8, r=8))
        st.plotly_chart(fig_risk, use_container_width=True)

    st.subheader("Recent Transaction Feed")
    f1, f2, f3 = st.columns([1, 1, 2])
    with f1:
        status_filter = st.selectbox("Status Filter", ["All", "Normal", "Suspicious"], key="home_status_filter")
    with f2:
        row_limit = st.selectbox("Show Rows", [25, 50, 100, 250], index=1, key="home_limit")
    with f3:
        search_tx = st.text_input("Search Transaction ID", placeholder="e.g., TXN- or CSV-", key="home_search")

    filtered = get_transaction_history(
        limit=row_limit,
        status_filter=status_filter,
        search_query=search_tx,
        db_path=DB_PATH,
    )
    if filtered:
        disp_cols = [
            "transaction_id",
            "amount",
            "model_name",
            "prediction_status",
            "anomaly_score",
            "risk_level",
            "source",
            "predicted_at",
        ]
        st.dataframe(pd.DataFrame(filtered)[disp_cols], use_container_width=True, hide_index=True)
    else:
        st.info("No transactions match the current filters.")


# ---------------------------------------------------------------------------
# Page 2: Live Transaction Monitor (Real Kaggle Stream Simulator)
# ---------------------------------------------------------------------------
def page_live_monitor(
    artifacts: ModelArtifacts | None,
    model_err: str | None,
    sample_df: pd.DataFrame | None,
) -> None:
    render_header(
        "📡 Live Transaction Monitor",
        "Simulate a real-time authorization gateway analyzing real anonymized transactions from Kaggle creditcard.csv",
        models_ready=(artifacts is not None),
        sample_ready=(sample_df is not None),
    )
    check_models_banner(model_err)

    if sample_df is None:
        st.error(
            "Sample pool `data/processed/sample_transactions.csv` was not found. "
            "Use **Batch CSV Screening** or **Single Transaction Analyzer** instead."
        )
        return

    st.caption(
        f"Real Sample Pool: **{len(sample_df)} deduplicated Kaggle transactions** "
        "(160 Normal + 40 Fraud, shuffled for realistic interactive demonstration — `Class` is strictly hidden from ML models)."
    )

    c1, c2, c3 = st.columns([1.4, 1.0, 1.2])
    with c1:
        selected_model = model_selector("live", default_key=MODEL_KEY_RF)
    with c2:
        batch_size = st.selectbox("Batch Size", [1, 5, 10, 25], index=1, key="live_batch_size")
    with c3:
        show_truth = st.toggle(
            "Reveal Actual Kaggle Label After Prediction",
            value=True,
            help="Strictly post-prediction evaluation only — models never receive the Class column.",
        )

    b1, b2, b3, b4 = st.columns([1.4, 1.4, 1.0, 1.2])
    with b1:
        run_single_btn = st.button(
            "⚡ Process Next 1 Real Transaction",
            type="primary",
            disabled=(artifacts is None),
            use_container_width=True,
        )
    with b2:
        run_batch_btn = st.button(
            f"▶ Process Next {batch_size} Transactions",
            disabled=(artifacts is None),
            use_container_width=True,
        )
    with b3:
        if st.button("↺ Reset Stream", use_container_width=True):
            st.session_state["stream_cursor"] = 0
            st.session_state["last_live_batch"] = None
            st.toast("Stream pointer reset to row #1.", icon="↺")
            st.rerun()
    with b4:
        st.metric("Stream Pointer", f"{st.session_state['stream_cursor']} / {len(sample_df)}")

    render_disclaimer()

    if run_single_btn and artifacts is not None:
        with st.spinner("Scoring next real transaction across all 3 models..."):
            out_df, _ = process_real_pool_slice(
                sample_df, count=1, model_key=selected_model, artifacts=artifacts, source_label="live_gateway"
            )
            st.session_state["last_live_batch"] = {
                "df": out_df,
                "model_key": selected_model,
                "consensus": score_all_models(out_df.iloc[0].to_dict(), artifacts),
            }
            st.rerun()

    if run_batch_btn and artifacts is not None:
        with st.spinner(f"Scoring {batch_size} real transactions..."):
            out_df, _ = process_real_pool_slice(
                sample_df, count=batch_size, model_key=selected_model, artifacts=artifacts, source_label="live_gateway"
            )
            st.session_state["last_live_batch"] = {
                "df": out_df,
                "model_key": selected_model,
                "consensus": score_all_models(out_df.iloc[0].to_dict(), artifacts) if len(out_df) == 1 else None,
            }
            st.rerun()

    live_state = st.session_state.get("last_live_batch")
    if live_state is None:
        st.info("Click **Process Next 1 Real Transaction** or **Process Next Batch** above to start monitoring.")
        return

    out_df: pd.DataFrame = live_state["df"]
    used_model_key: str = live_state["model_key"]

    if len(out_df) == 1:
        r = out_df.iloc[0]
        rec_dict = {
            "transaction_id": r["transaction_id"],
            "amount": float(r["Amount"]),
            "model_name": str(r["model_used"]),
            "predicted_label": int(r["predicted_label"]),
            "anomaly_score": float(r["anomaly_score"]),
            "risk_level": str(r["risk_level"]),
        }
        left, right = st.columns([1.35, 1.0])
        with left:
            render_decision_card(rec_dict)
            if show_truth and "actual_status_ref" in r:
                actual_str = str(r["actual_status_ref"])
                pred_is_anom = int(r["predicted_label"]) == 1
                actual_is_fraud = actual_str == "Fraud"
                if pred_is_anom and actual_is_fraud:
                    st.success(f"**Post-Prediction Audit:** TRUE POSITIVE (Actual: `{actual_str}`) — Fraud caught!")
                elif not pred_is_anom and not actual_is_fraud:
                    st.success(f"**Post-Prediction Audit:** TRUE NEGATIVE (Actual: `{actual_str}`) — Correctly cleared!")
                elif pred_is_anom and not actual_is_fraud:
                    st.warning(f"**Post-Prediction Audit:** FALSE POSITIVE (Actual: `{actual_str}`) — False alarm.")
                else:
                    st.error(f"**Post-Prediction Audit:** FALSE NEGATIVE (Actual: `{actual_str}`) — Missed fraud!")

            if live_state.get("consensus") is not None:
                st.markdown("##### 3-Model Consensus Check")
                st.dataframe(live_state["consensus"], use_container_width=True, hide_index=True)

        with right:
            st.plotly_chart(
                build_risk_gauge(float(r["anomaly_score"]), used_model_key, str(r["risk_level"])),
                use_container_width=True,
            )
    else:
        total = len(out_df)
        susp = int((out_df["predicted_label"] == 1).sum())
        norm = total - susp
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Batch Processed", f"{total}", "Saved to SQLite", "info")
        with m2:
            render_kpi_card("Cleared Normal", f"{norm}", "", "ok")
        with m3:
            render_kpi_card("Flagged Suspicious", f"{susp}", "Alerts created", "alert")
        with m4:
            if show_truth and "actual_class_ref" in out_df.columns:
                hits = int(((out_df["predicted_label"] == 1) & (out_df["actual_class_ref"] == 1)).sum())
                actual_f = int((out_df["actual_class_ref"] == 1).sum())
                render_kpi_card("Fraud Caught (TP)", f"{hits} / {actual_f}", "Actual fraud in batch", "warn")
            else:
                render_kpi_card("High Risk", f"{int((out_df['risk_level'] == 'High').sum())}", "", "warn")

        cols = [
            "transaction_id",
            "Time",
            "Amount",
            "prediction_status",
            "anomaly_score",
            "risk_level",
            "model_used",
        ]
        if show_truth and "actual_status_ref" in out_df.columns:
            cols.append("actual_status_ref")

        st.dataframe(out_df[cols], use_container_width=True, hide_index=True)
        st.download_button(
            "Download This Batch Results (CSV)",
            data=df_to_csv_bytes(out_df[cols]),
            file_name="live_batch_results.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Page 3: Batch CSV Screening
# ---------------------------------------------------------------------------
def page_upload_dataset(
    artifacts: ModelArtifacts | None,
    model_err: str | None,
    sample_df: pd.DataFrame | None,
) -> None:
    render_header(
        "📤 Batch CSV Upload & Screening",
        "Upload any transaction CSV containing Time, V1-V28, and Amount to run bulk fraud & anomaly screening",
        models_ready=(artifacts is not None),
        sample_ready=(sample_df is not None),
    )
    check_models_banner(model_err)

    col_left, col_right = st.columns([1.8, 1.2])
    with col_left:
        uploaded_file = st.file_uploader(
            "Upload CSV File",
            type=["csv"],
            help="Required: Time, V1–V28, Amount. If 'Class' exists it is automatically ignored during prediction.",
        )
    with col_right:
        selected_model = model_selector("upload", default_key=MODEL_KEY_RF)
        save_to_db = st.checkbox("Persist results to SQLite (up to 5,000 rows)", value=True)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Blank Template",
                data=build_blank_csv_template(),
                file_name="transaction_upload_template.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            if sample_df is not None:
                st.download_button(
                    "Sample CSV (50)",
                    data=df_to_csv_bytes(sample_df.head(50)[FEATURE_COLUMNS]),
                    file_name="sample_50_real_transactions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    render_disclaimer()

    if uploaded_file is None:
        st.info("Upload a CSV above—or tap **Sample CSV (50)** to download 50 real anonymized rows and try screening right away!")
        return

    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not parse uploaded CSV: {exc}")
        return

    st.write(f"**File:** `{uploaded_file.name}` — **{len(raw_df):,} rows × {len(raw_df.columns)} columns**")
    with st.expander("Preview Uploaded File (first 5 rows)"):
        st.dataframe(raw_df.head(5), use_container_width=True)

    missing_cols = [c for c in FEATURE_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        st.error(f"Missing required columns: `{missing_cols}`. Download the Blank Template to check column names.")
        return

    st.success("Schema validated — all 30 required feature columns (`Time`, `V1`–`V28`, `Amount`) found.")

    if st.button("🚀 Run Batch Anomaly Detection", type="primary", disabled=(artifacts is None), use_container_width=True):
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

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Processed", f"{summary['total_transactions']:,}", summary["model_used"], "info")
        with m2:
            render_kpi_card("Normal", f"{summary['normal_count']:,}", "", "ok")
        with m3:
            render_kpi_card("Suspicious", f"{summary['suspicious_count']:,}", f"{summary['suspicious_rate_pct']:.2f}%", "alert")
        with m4:
            render_kpi_card("High Risk", f"{summary['high_risk_count']:,}", f"{summary['medium_risk_count']:,} medium", "warn")

        if save_to_db:
            db_info = summary["database"]
            st.success(
                f"Saved **{db_info['saved_rows']:,}** predictions to SQLite "
                f"(**{db_info['alerts_created']:,}** fraud alerts created)."
            )
            if db_info["truncated_for_db"]:
                st.info("Only the first 5,000 rows were stored in SQLite; download the CSV below for all rows.")

        res_cols = [
            "transaction_id",
            "Time",
            "Amount",
            "prediction_status",
            "anomaly_score",
            "risk_level",
            "model_used",
        ]
        c_chart, c_table = st.columns([1.0, 2.0])
        with c_chart:
            fig_r = px.bar(
                x=["Low", "Medium", "High"],
                y=[summary["low_risk_count"], summary["medium_risk_count"], summary["high_risk_count"]],
                color=["Low", "Medium", "High"],
                color_discrete_map=RISK_COLORS,
                title="Batch Risk Distribution",
                labels={"x": "Risk Level", "y": "Transactions"},
            )
            fig_r.update_layout(height=300, showlegend=False, margin=dict(t=42, b=10, l=8, r=8))
            st.plotly_chart(fig_r, use_container_width=True)
        with c_table:
            st.dataframe(pred_df[res_cols].head(500), use_container_width=True, hide_index=True)

        st.download_button(
            "Download Full Batch Predictions (CSV)",
            data=df_to_csv_bytes(pred_df),
            file_name="batch_anomaly_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Page 4: Single Transaction Analyzer
# ---------------------------------------------------------------------------
def _apply_tx_to_state(tx_row: dict[str, Any]) -> None:
    st.session_state["input_Time"] = max(0.0, float(tx_row.get("Time", 0.0)))
    st.session_state["input_Amount"] = max(0.0, float(tx_row.get("Amount", 0.0)))
    for feat in PCA_FEATURES:
        st.session_state[f"input_{feat}"] = float(tx_row.get(feat, 0.0))


def page_single_detection(
    artifacts: ModelArtifacts | None,
    model_err: str | None,
    sample_df: pd.DataFrame | None,
) -> None:
    render_header(
        "🔍 Single Transaction Analyzer",
        "Inspect individual transactions with a calibrated risk gauge and side-by-side 3-model consensus",
        models_ready=(artifacts is not None),
        sample_ready=(sample_df is not None),
    )
    check_models_banner(model_err)
    render_disclaimer()

    # Initialize defaults cleanly before widgets
    st.session_state.setdefault("input_Time", 0.0)
    st.session_state.setdefault("input_Amount", 100.0)
    for feat in PCA_FEATURES:
        st.session_state.setdefault(f"input_{feat}", 0.0)

    st.caption("Quick Load Real Anonymized Transactions or Presets:")
    p1, p2, p3, p4 = st.columns(4)
    if p1.button("Load Real Normal", disabled=(sample_df is None), use_container_width=True):
        normals = sample_df[sample_df[TARGET_COLUMN] == 0]
        if not normals.empty:
            _apply_tx_to_state(normals.sample(1).iloc[0].to_dict())
            st.toast("Loaded a real Normal Kaggle transaction!", icon="✅")
            st.rerun()
    if p2.button("Load Real Fraud Case", disabled=(sample_df is None), use_container_width=True):
        frauds = sample_df[sample_df[TARGET_COLUMN] == 1]
        if not frauds.empty:
            _apply_tx_to_state(frauds.sample(1).iloc[0].to_dict())
            st.toast("Loaded a real Fraud Kaggle transaction (label hidden from model)!", icon="⚠️")
            st.rerun()
    if p3.button("Load High-Amount Outlier", use_container_width=True):
        synth = {feat: 0.0 for feat in PCA_FEATURES}
        synth.update(
            {
                "Time": 85000.0,
                "Amount": 4500.0,
                "V1": -6.0,
                "V4": 5.5,
                "V10": -8.0,
                "V11": 6.0,
                "V12": -9.0,
                "V14": -10.0,
                "V17": -11.0,
            }
        )
        _apply_tx_to_state(synth)
        st.rerun()
    if p4.button("Reset Form", use_container_width=True):
        _apply_tx_to_state({"Time": 0.0, "Amount": 100.0, **{f: 0.0 for f in PCA_FEATURES}})
        st.session_state["last_single_result"] = None
        st.session_state["last_single_consensus"] = None
        st.rerun()

    c_sel, c_chk = st.columns([2, 1])
    with c_sel:
        selected_model = model_selector("single", default_key=MODEL_KEY_RF)
    with c_chk:
        show_consensus = st.checkbox("Compare All 3 Models Side-by-Side", value=True)

    with st.form("single_tx_form"):
        st.markdown("#### Primary Transaction Inputs")
        col1, col2, col3 = st.columns(3)
        with col1:
            tx_time = st.number_input("Time (seconds)", min_value=0.0, step=10.0, key="input_Time")
        with col2:
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, step=10.0, format="%.2f", key="input_Amount")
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
            "🔍 Analyze Transaction",
            type="primary",
            disabled=(artifacts is None),
            use_container_width=True,
        )

    if submitted and artifacts is not None:
        payload: dict[str, Any] = {"Time": tx_time, "Amount": amount, **pca_inputs}
        try:
            res = predict_single_transaction(
                tx_data=payload,
                model_key=selected_model,
                save_to_db=save_to_db,
                source="manual_analyzer",
                artifacts=artifacts,
                db_path=DB_PATH,
            )
            st.session_state["last_single_result"] = res
            st.session_state["last_single_consensus"] = (
                score_all_models(payload, artifacts) if show_consensus else None
            )
        except Exception as exc:
            st.error(f"Could not process transaction: {exc}")

    last_res = st.session_state.get("last_single_result")
    if last_res is not None:
        left, right = st.columns([1.35, 1.0])
        with left:
            render_decision_card(last_res)
            if last_res["database"]["saved"]:
                msg = f"Logged to SQLite (Prediction ID `{last_res['database']['prediction_id']}`)."
                if last_res["database"]["alert_id"] is not None:
                    msg += f" Fraud alert created (Alert ID `{last_res['database']['alert_id']}`)."
                st.caption(msg)
            cons_df = st.session_state.get("last_single_consensus")
            if cons_df is not None:
                st.markdown("##### Side-by-Side 3-Model Consensus")
                st.dataframe(cons_df, use_container_width=True, hide_index=True)
        with right:
            st.plotly_chart(
                build_risk_gauge(last_res["anomaly_score"], last_res["model_key"], last_res["risk_level"]),
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# Page 5: Fraud Alert Queue (Case Management)
# ---------------------------------------------------------------------------
def page_fraud_alerts(
    artifacts: ModelArtifacts | None,
    sample_df: pd.DataFrame | None,
) -> None:
    render_header(
        "🚨 Fraud Alert Queue & Case Triage",
        "Investigate flagged suspicious transactions, log analyst decisions, and track open cases",
        models_ready=(artifacts is not None),
        sample_ready=(sample_df is not None),
    )
    render_disclaimer()

    counts = get_alert_status_counts(DB_PATH)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Alerts", f"{counts['total_alerts']:,}", "", "info")
    with k2:
        render_kpi_card("Open", f"{counts['Open']:,}", "Needs review", "alert")
    with k3:
        render_kpi_card("Under Review", f"{counts['Under Review']:,}", "In progress", "warn")
    with k4:
        render_kpi_card("Confirmed Fraud", f"{counts['Confirmed Fraud']:,}", "Escalated", "alert")
    with k5:
        render_kpi_card("False Positive", f"{counts['False Positive']:,}", "Cleared", "ok")

    f1, f2, f3 = st.columns([1, 1, 2])
    with f1:
        risk_filter = st.selectbox("Risk Level", ["All", "High", "Medium", "Low"], key="alert_risk_f")
    with f2:
        review_filter = st.selectbox("Review Status", ["All", *ALLOWED_REVIEW_STATUSES], key="alert_rev_f")
    with f3:
        search_query = st.text_input("Search Transaction ID", placeholder="e.g., CSV- or TXN-", key="alert_search")

    alerts = get_fraud_alerts(
        risk_filter=risk_filter,
        review_status_filter=review_filter,
        search_query=search_query,
        limit=500,
        db_path=DB_PATH,
    )

    if not alerts:
        st.info("No alerts match your current filters. Process real transactions on **Command Center** or **Live Transaction Monitor** to generate alerts.")
        return

    alerts_df = pd.DataFrame(alerts)
    disp_cols = [
        "alert_id",
        "transaction_id",
        "amount",
        "anomaly_score",
        "risk_level",
        "model_name",
        "review_status",
        "analyst_notes",
        "updated_at",
    ]
    st.dataframe(alerts_df[disp_cols], use_container_width=True, hide_index=True)

    st.download_button(
        "Export Filtered Alerts (CSV)",
        data=df_to_csv_bytes(alerts_df[disp_cols]),
        file_name="fraud_alerts_export.csv",
        mime="text/csv",
    )

    st.subheader("Case Triage Action")
    alert_ids = [int(a["alert_id"]) for a in alerts]
    selected_alert_id = st.selectbox("Select Alert ID to Review", options=alert_ids, key="triage_alert_id")

    # Fast one-click triage buttons
    qb1, qb2, qb3 = st.columns(3)
    if qb1.button("Mark Under Review", use_container_width=True):
        update_alert_status(selected_alert_id, "Under Review", "Marked under review via quick action", DB_PATH)
        st.toast(f"Alert #{selected_alert_id} → Under Review", icon="🔎")
        st.rerun()
    if qb2.button("Confirm Fraud", use_container_width=True):
        update_alert_status(selected_alert_id, "Confirmed Fraud", "Confirmed via quick triage action", DB_PATH)
        st.toast(f"Alert #{selected_alert_id} → Confirmed Fraud", icon="🚨")
        st.rerun()
    if qb3.button("Mark False Positive", use_container_width=True):
        update_alert_status(selected_alert_id, "False Positive", "Cleared as false positive via quick action", DB_PATH)
        st.toast(f"Alert #{selected_alert_id} → False Positive", icon="✅")
        st.rerun()

    with st.form("update_alert_form"):
        new_status = st.selectbox("Detailed Status", options=list(ALLOWED_REVIEW_STATUSES))
        notes = st.text_area("Analyst Investigation Notes", placeholder="Enter concise review notes (no personal or card data).")
        if st.form_submit_button("Save Detailed Update", type="primary"):
            try:
                ok = update_alert_status(selected_alert_id, new_status, notes, DB_PATH)
                if ok:
                    st.success(f"Alert #{selected_alert_id} updated to **{new_status}**.")
                    st.rerun()
                else:
                    st.error(f"Alert #{selected_alert_id} not found.")
            except Exception as exc:
                st.error(f"Update failed: {exc}")


# ---------------------------------------------------------------------------
# Page 6: Analytics & Model Intelligence
# ---------------------------------------------------------------------------
def page_analytics(
    artifacts: ModelArtifacts | None,
    sample_df: pd.DataFrame | None,
) -> None:
    render_header(
        "📊 Analytics & Model Intelligence",
        "Operational telemetry from SQLite, held-out Kaggle test-set benchmarks, and full EDA chart gallery",
        models_ready=(artifacts is not None),
        sample_ready=(sample_df is not None),
    )

    tab_live, tab_eval, tab_eda = st.tabs(
        ["Live Operations Analytics", "Model Benchmarks & Confusion Matrix", "Dataset EDA Gallery"]
    )

    with tab_live:
        history = get_transaction_history(limit=2500, db_path=DB_PATH)
        if not history:
            st.info("No SQLite predictions yet. Run a real batch on **Command Center** or **Live Transaction Monitor**.")
        else:
            df = pd.DataFrame(history)
            c1, c2 = st.columns(2)
            with c1:
                fig_score = px.histogram(
                    df,
                    x="anomaly_score",
                    color="prediction_status",
                    nbins=30,
                    color_discrete_map=STATUS_COLORS,
                    title="Anomaly Score Distribution",
                )
                st.plotly_chart(fig_score, use_container_width=True)
            with c2:
                ac = get_alert_status_counts(DB_PATH)
                review_df = pd.DataFrame(
                    [{"Status": k, "Count": v} for k, v in ac.items() if k != "total_alerts"]
                )
                if review_df["Count"].sum() > 0:
                    fig_rev = px.pie(
                        review_df,
                        names="Status",
                        values="Count",
                        hole=0.5,
                        title="Alert Case Review Breakdown",
                    )
                    st.plotly_chart(fig_rev, use_container_width=True)
                else:
                    st.info("No fraud alerts created yet for review breakdown.")

            model_stats = df.groupby(["model_name", "prediction_status"]).size().reset_index(name="count")
            fig_model = px.bar(
                model_stats,
                x="model_name",
                y="count",
                color="prediction_status",
                barmode="group",
                color_discrete_map=STATUS_COLORS,
                title="Transactions Screened by Algorithm",
            )
            st.plotly_chart(fig_model, use_container_width=True)

    with tab_eval:
        eval_data = load_evaluation_json(EVALUATION_METRICS_PATH)
        if eval_data is None or "test" not in eval_data:
            st.warning("No evaluation metrics found (`reports/evaluation_metrics.json`). Run `python src/train.py`.")
        else:
            test_metrics = eval_data["test"]
            if MODEL_COMPARISON_CSV_PATH.exists():
                comp_df = pd.read_csv(MODEL_COMPARISON_CSV_PATH)
                st.subheader("Held-Out Test Set Benchmarks (42,559 unseen rows, 71 fraud)")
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
                    title="Algorithm Comparison (Accuracy vs Precision, Recall, F1, PR-AUC)",
                )
                st.plotly_chart(fig_comp, use_container_width=True)

            st.subheader("Interactive Confusion Matrix")
            chosen_key = st.selectbox(
                "Inspect Model",
                options=list(test_metrics.keys()),
                format_func=lambda k: test_metrics[k]["model_name"],
            )
            cm = test_metrics[chosen_key]["confusion_matrix"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm["matrix"],
                    x=["Predicted Normal", "Predicted Fraud"],
                    y=["Actual Normal", "Actual Fraud"],
                    text=[[f"{v:,}" for v in row] for row in cm["matrix"]],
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

            pr_img = FIGURES_DIR / "09_precision_recall_curves.png"
            if pr_img.exists():
                st.subheader("Precision-Recall Curves")
                st.image(str(pr_img), use_container_width=True)

    with tab_eda:
        if EDA_SUMMARY_PATH.exists():
            with st.expander("View Real Dataset EDA Summary Text"):
                st.code(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
        eda_images = sorted(FIGURES_DIR.glob("0[1-7]_*.png"))
        if not eda_images:
            st.info("No EDA PNG figures found in `reports/figures/`. Run `python src/eda.py`.")
        else:
            for img_path in eda_images:
                st.image(str(img_path), caption=img_path.stem.replace("_", " ").title(), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 7: Reports & Audit Export
# ---------------------------------------------------------------------------
def page_reports(
    artifacts: ModelArtifacts | None,
    sample_df: pd.DataFrame | None,
) -> None:
    render_header(
        "📥 Reports, Audit Exports & Maintenance",
        "Export filtered prediction logs, alert queues, evaluation tables, and safely manage demo database state",
        models_ready=(artifacts is not None),
        sample_ready=(sample_df is not None),
    )

    c1, c2 = st.columns(2)
    with c1:
        status_filter = st.selectbox("Prediction Status", ["All", "Normal", "Suspicious"], key="rep_status")
    with c2:
        model_filter = st.selectbox("Model Used", ["All"] + list(MODEL_DISPLAY_NAMES.values()), key="rep_model")

    records = get_all_predictions_for_report(
        status_filter=status_filter,
        model_name_filter=model_filter,
        db_path=DB_PATH,
    )

    if records:
        report_df = pd.DataFrame(records)
        st.write(f"**Matching Records:** `{len(report_df):,}`")
        st.dataframe(report_df.head(500), use_container_width=True, hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Prediction Report (CSV)",
                data=df_to_csv_bytes(report_df),
                file_name="anomaly_detection_report.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )
        with d2:
            alerts = get_fraud_alerts(limit=5000, db_path=DB_PATH)
            if alerts:
                st.download_button(
                    "Download Alerts Queue (CSV)",
                    data=df_to_csv_bytes(pd.DataFrame(alerts)),
                    file_name="fraud_alerts_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
    else:
        st.info("No prediction records match your current filter.")

    st.divider()
    st.subheader("Project Benchmark & Summary Downloads")
    e1, e2 = st.columns(2)
    with e1:
        if MODEL_COMPARISON_CSV_PATH.exists():
            st.download_button(
                "Download Model Comparison (CSV)",
                data=MODEL_COMPARISON_CSV_PATH.read_bytes(),
                file_name="model_comparison.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with e2:
        if EDA_SUMMARY_PATH.exists():
            st.download_button(
                "Download EDA Summary (TXT)",
                data=EDA_SUMMARY_PATH.read_bytes(),
                file_name="eda_summary.txt",
                mime="text/plain",
                use_container_width=True,
            )

    st.divider()
    with st.expander("Database Maintenance (Reset Demo History)"):
        st.caption("Safely clears logged transactions, predictions, and alerts in SQLite (trained ML models are untouched).")
        confirm_clear = st.checkbox("I understand this will delete all logged records in `data/transactions.db`.", value=False)
        if st.button("Clear All Logged Records", disabled=not confirm_clear):
            res = clear_all_records(DB_PATH)
            st.session_state["stream_cursor"] = 0
            st.session_state["last_live_batch"] = None
            st.session_state["last_single_result"] = None
            st.session_state["last_single_consensus"] = None
            st.success(
                f"Cleared {res['deleted_transactions']} transactions, "
                f"{res['deleted_predictions']} predictions, and {res['deleted_alerts']} alerts."
            )
            st.rerun()


# ---------------------------------------------------------------------------
# Sidebar Router
# ---------------------------------------------------------------------------
def main() -> None:
    st.sidebar.markdown("## 🛡️ FraudShield ML")
    st.sidebar.caption("Financial Transaction Anomaly Ops")

    page = st.sidebar.radio(
        "Modules",
        options=NAV_PAGES,
        key="nav_page",
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    artifacts, model_err = try_load_models()
    sample_df = load_sample_pool()

    if artifacts is not None:
        st.sidebar.success("Models Loaded (IF · LOF · RF)")
    else:
        st.sidebar.warning("Models Not Loaded")

    stats = get_summary_stats(DB_PATH)
    st.sidebar.caption(
        f"**Screened:** {stats['total_transactions']:,}  |  "
        f"**Open Alerts:** {stats['open_alerts']:,}"
    )
    st.sidebar.caption(
        "Anomaly Detection in Financial Transactions\n\nFinal-Year CSE Project"
    )

    if page == PAGE_HOME:
        page_home_dashboard(artifacts, model_err, sample_df)
    elif page == PAGE_LIVE:
        page_live_monitor(artifacts, model_err, sample_df)
    elif page == PAGE_UPLOAD:
        page_upload_dataset(artifacts, model_err, sample_df)
    elif page == PAGE_SINGLE:
        page_single_detection(artifacts, model_err, sample_df)
    elif page == PAGE_ALERTS:
        page_fraud_alerts(artifacts, sample_df)
    elif page == PAGE_ANALYTICS:
        page_analytics(artifacts, sample_df)
    elif page == PAGE_REPORTS:
        page_reports(artifacts, sample_df)


if __name__ == "__main__":
    main()

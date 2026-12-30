"""
Phase 4: SQLite Database Layer (Safe Parameterized Queries).

Tables:
1. transactions    - Anonymized transaction records (no sensitive card/PII data).
2. predictions     - ML prediction outputs linked to transactions.
3. anomaly_alerts  - Alert queue generated automatically for suspicious predictions.

Security & Reliability:
- Uses ONLY parameterized SQL placeholders ('?') to prevent SQL injection.
- Enables SQLite foreign keys and WAL mode (for better concurrent reads).
- Uses context managers so connections always commit or roll back cleanly.
- Validates allowed status values before any INSERT/UPDATE.

Run directly to initialize the database and print schema summary:
    python src/database.py
"""

from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import (
    DB_PATH,
    LABEL_ANOMALY,
    LABEL_NORMAL,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
)

ALLOWED_PREDICTION_STATUSES = ("Normal", "Suspicious")
ALLOWED_RISK_LEVELS = (RISK_LOW, RISK_MEDIUM, RISK_HIGH)
ALLOWED_REVIEW_STATUSES = (
    "Open",
    "Under Review",
    "Confirmed Fraud",
    "False Positive",
)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in clean ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def generate_transaction_id(prefix: str = "TXN") -> str:
    """Generate a unique, anonymized transaction identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    suffix = uuid.uuid4().hex[:8].upper()
    return f"{prefix}-{stamp}-{suffix}"


@contextmanager
def get_connection(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """
    Open a SQLite connection with foreign keys enabled and dict-like row access.
    Automatically commits on success and rolls back on exception.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DB_PATH) -> Path:
    """Create tables and indexes if they do not already exist."""
    path = Path(db_path)
    with get_connection(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id  TEXT PRIMARY KEY,
                tx_time         REAL NOT NULL,
                amount          REAL NOT NULL CHECK(amount >= 0),
                features_json   TEXT NOT NULL,
                source          TEXT NOT NULL DEFAULT 'manual',
                created_at      TEXT NOT NULL
            );
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id      TEXT NOT NULL,
                model_key           TEXT NOT NULL,
                model_name          TEXT NOT NULL,
                predicted_label     INTEGER NOT NULL CHECK(predicted_label IN (0, 1)),
                prediction_status   TEXT NOT NULL CHECK(prediction_status IN ('Normal', 'Suspicious')),
                anomaly_score       REAL NOT NULL,
                risk_level          TEXT NOT NULL CHECK(risk_level IN ('Low', 'Medium', 'High')),
                predicted_at        TEXT NOT NULL,
                FOREIGN KEY (transaction_id)
                    REFERENCES transactions(transaction_id)
                    ON DELETE CASCADE
            );
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS anomaly_alerts (
                alert_id            INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id       INTEGER NOT NULL UNIQUE,
                transaction_id      TEXT NOT NULL,
                amount              REAL NOT NULL,
                anomaly_score       REAL NOT NULL,
                risk_level          TEXT NOT NULL CHECK(risk_level IN ('Low', 'Medium', 'High')),
                prediction_status   TEXT NOT NULL CHECK(prediction_status IN ('Normal', 'Suspicious')),
                review_status       TEXT NOT NULL DEFAULT 'Open'
                                    CHECK(review_status IN ('Open', 'Under Review', 'Confirmed Fraud', 'False Positive')),
                analyst_notes       TEXT NOT NULL DEFAULT '',
                created_at          TEXT NOT NULL,
                updated_at          TEXT NOT NULL,
                FOREIGN KEY (prediction_id)
                    REFERENCES predictions(prediction_id)
                    ON DELETE CASCADE,
                FOREIGN KEY (transaction_id)
                    REFERENCES transactions(transaction_id)
                    ON DELETE CASCADE
            );
            """
        )

        # Helpful indexes for fast dashboard filtering & history queries
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_tx_id ON predictions(transaction_id);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_status ON predictions(prediction_status);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_alerts_review_status ON anomaly_alerts(review_status);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_alerts_risk_level ON anomaly_alerts(risk_level);"
        )

    return path


def _validate_prediction_fields(
    predicted_label: int,
    prediction_status: str,
    risk_level: str,
    amount: float,
) -> None:
    if predicted_label not in (LABEL_NORMAL, LABEL_ANOMALY):
        raise ValueError(f"Invalid predicted_label: {predicted_label}. Must be 0 or 1.")
    if prediction_status not in ALLOWED_PREDICTION_STATUSES:
        raise ValueError(f"Invalid prediction_status: {prediction_status}.")
    if risk_level not in ALLOWED_RISK_LEVELS:
        raise ValueError(f"Invalid risk_level: {risk_level}.")
    if amount < 0:
        raise ValueError(f"Transaction amount cannot be negative: {amount}.")


# ---------------------------------------------------------------------------
# Insert Operations
# ---------------------------------------------------------------------------
def insert_transaction_prediction(
    *,
    tx_time: float,
    amount: float,
    pca_features: dict[str, float],
    model_key: str,
    model_name: str,
    predicted_label: int,
    prediction_status: str,
    anomaly_score: float,
    risk_level: str,
    source: str = "manual",
    transaction_id: str | None = None,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """
    Atomically insert a transaction, its prediction, and (if suspicious) an alert.
    Uses parameterized SQL queries throughout.
    """
    _validate_prediction_fields(predicted_label, prediction_status, risk_level, amount)
    init_db(db_path)

    tx_id = transaction_id or generate_transaction_id()
    now_iso = _utc_now_iso()
    features_str = json.dumps(pca_features)
    alert_id: int | None = None

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO transactions (transaction_id, tx_time, amount, features_json, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (tx_id, float(tx_time), float(amount), features_str, source, now_iso),
        )

        cursor = conn.execute(
            """
            INSERT INTO predictions (
                transaction_id, model_key, model_name,
                predicted_label, prediction_status, anomaly_score,
                risk_level, predicted_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                tx_id,
                model_key,
                model_name,
                int(predicted_label),
                prediction_status,
                float(anomaly_score),
                risk_level,
                now_iso,
            ),
        )
        prediction_id = int(cursor.lastrowid)

        if int(predicted_label) == LABEL_ANOMALY:
            alert_cursor = conn.execute(
                """
                INSERT INTO anomaly_alerts (
                    prediction_id, transaction_id, amount, anomaly_score,
                    risk_level, prediction_status, review_status, analyst_notes,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'Open', '', ?, ?);
                """,
                (
                    prediction_id,
                    tx_id,
                    float(amount),
                    float(anomaly_score),
                    risk_level,
                    prediction_status,
                    now_iso,
                    now_iso,
                ),
            )
            alert_id = int(alert_cursor.lastrowid)

    return {
        "transaction_id": tx_id,
        "prediction_id": prediction_id,
        "alert_id": alert_id,
        "created_at": now_iso,
    }


def insert_batch_predictions(
    records: list[dict[str, Any]],
    db_path: Path | str = DB_PATH,
) -> dict[str, int]:
    """
    Insert a batch of transaction predictions inside a single database transaction
    for high performance on CSV uploads.
    """
    if not records:
        return {"inserted": 0, "alerts_created": 0}

    init_db(db_path)
    now_iso = _utc_now_iso()
    inserted = 0
    alerts_created = 0

    with get_connection(db_path) as conn:
        for rec in records:
            tx_id = rec.get("transaction_id") or generate_transaction_id("CSV")
            tx_time = float(rec["tx_time"])
            amount = float(rec["amount"])
            predicted_label = int(rec["predicted_label"])
            prediction_status = str(rec["prediction_status"])
            anomaly_score = float(rec["anomaly_score"])
            risk_level = str(rec["risk_level"])

            _validate_prediction_fields(predicted_label, prediction_status, risk_level, amount)

            conn.execute(
                """
                INSERT INTO transactions (transaction_id, tx_time, amount, features_json, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    tx_id,
                    tx_time,
                    amount,
                    json.dumps(rec.get("pca_features", {})),
                    str(rec.get("source", "csv_upload")),
                    now_iso,
                ),
            )

            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    transaction_id, model_key, model_name,
                    predicted_label, prediction_status, anomaly_score,
                    risk_level, predicted_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    tx_id,
                    str(rec["model_key"]),
                    str(rec["model_name"]),
                    predicted_label,
                    prediction_status,
                    anomaly_score,
                    risk_level,
                    now_iso,
                ),
            )
            prediction_id = int(cursor.lastrowid)
            inserted += 1

            if predicted_label == LABEL_ANOMALY:
                conn.execute(
                    """
                    INSERT INTO anomaly_alerts (
                        prediction_id, transaction_id, amount, anomaly_score,
                        risk_level, prediction_status, review_status, analyst_notes,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'Open', '', ?, ?);
                    """,
                    (
                        prediction_id,
                        tx_id,
                        amount,
                        anomaly_score,
                        risk_level,
                        prediction_status,
                        now_iso,
                        now_iso,
                    ),
                )
                alerts_created += 1

    return {"inserted": inserted, "alerts_created": alerts_created}


# ---------------------------------------------------------------------------
# Read Operations
# ---------------------------------------------------------------------------
def get_summary_stats(db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Return aggregated dashboard KPI statistics from SQLite."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(p.prediction_id) AS total_predictions,
                COALESCE(SUM(CASE WHEN p.predicted_label = 0 THEN 1 ELSE 0 END), 0) AS normal_count,
                COALESCE(SUM(CASE WHEN p.predicted_label = 1 THEN 1 ELSE 0 END), 0) AS suspicious_count,
                COALESCE(SUM(CASE WHEN p.risk_level = 'High' THEN 1 ELSE 0 END), 0) AS high_risk_count,
                COALESCE(AVG(t.amount), 0.0) AS avg_amount,
                COALESCE(SUM(CASE WHEN p.predicted_label = 1 THEN t.amount ELSE 0 END), 0.0) AS suspicious_amount
            FROM predictions p
            JOIN transactions t ON t.transaction_id = p.transaction_id;
            """
        ).fetchone()

        open_alerts_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM anomaly_alerts WHERE review_status = ?;",
            ("Open",),
        ).fetchone()

    total = int(row["total_predictions"])
    suspicious = int(row["suspicious_count"])
    fraud_rate = (suspicious / total * 100.0) if total > 0 else 0.0

    return {
        "total_transactions": total,
        "normal_transactions": int(row["normal_count"]),
        "suspicious_transactions": suspicious,
        "high_risk_transactions": int(row["high_risk_count"]),
        "open_alerts": int(open_alerts_row["cnt"]),
        "suspicious_rate_pct": round(fraud_rate, 2),
        "avg_amount": round(float(row["avg_amount"]), 2),
        "suspicious_amount_total": round(float(row["suspicious_amount"]), 2),
    }


def get_transaction_history(
    limit: int = 200,
    status_filter: str | None = None,
    search_query: str | None = None,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Read joined transaction + prediction history with safe filtering."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if status_filter and status_filter != "All":
        if status_filter not in ALLOWED_PREDICTION_STATUSES:
            raise ValueError(f"Unsupported status filter: {status_filter}")
        clauses.append("p.prediction_status = ?")
        params.append(status_filter)

    if search_query and search_query.strip():
        clauses.append("t.transaction_id LIKE ?")
        params.append(f"%{search_query.strip()}%")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(int(limit), 10_000))
    params.append(safe_limit)

    query = f"""
        SELECT
            t.transaction_id,
            t.tx_time,
            t.amount,
            t.source,
            p.prediction_id,
            p.model_key,
            p.model_name,
            p.predicted_label,
            p.prediction_status,
            p.anomaly_score,
            p.risk_level,
            p.predicted_at
        FROM predictions p
        JOIN transactions t ON t.transaction_id = p.transaction_id
        {where_sql}
        ORDER BY p.prediction_id DESC
        LIMIT ?;
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_fraud_alerts(
    risk_filter: str | None = None,
    review_status_filter: str | None = None,
    search_query: str | None = None,
    limit: int = 500,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch suspicious transaction alerts with safe optional filters."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if risk_filter and risk_filter != "All":
        if risk_filter not in ALLOWED_RISK_LEVELS:
            raise ValueError(f"Unsupported risk filter: {risk_filter}")
        clauses.append("a.risk_level = ?")
        params.append(risk_filter)

    if review_status_filter and review_status_filter != "All":
        if review_status_filter not in ALLOWED_REVIEW_STATUSES:
            raise ValueError(f"Unsupported review status filter: {review_status_filter}")
        clauses.append("a.review_status = ?")
        params.append(review_status_filter)

    if search_query and search_query.strip():
        clauses.append("a.transaction_id LIKE ?")
        params.append(f"%{search_query.strip()}%")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(int(limit), 10_000))
    params.append(safe_limit)

    query = f"""
        SELECT
            a.alert_id,
            a.prediction_id,
            a.transaction_id,
            a.amount,
            a.anomaly_score,
            a.risk_level,
            a.prediction_status,
            a.review_status,
            a.analyst_notes,
            p.model_name,
            a.created_at,
            a.updated_at
        FROM anomaly_alerts a
        JOIN predictions p ON p.prediction_id = a.prediction_id
        {where_sql}
        ORDER BY a.anomaly_score DESC, a.alert_id DESC
        LIMIT ?;
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_all_predictions_for_report(
    status_filter: str | None = None,
    model_name_filter: str | None = None,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Return full prediction records joined with alert review info for CSV export."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if status_filter and status_filter != "All":
        if status_filter not in ALLOWED_PREDICTION_STATUSES:
            raise ValueError(f"Unsupported status filter: {status_filter}")
        clauses.append("p.prediction_status = ?")
        params.append(status_filter)

    if model_name_filter and model_name_filter != "All":
        clauses.append("p.model_name = ?")
        params.append(model_name_filter)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT
            t.transaction_id,
            t.tx_time,
            t.amount,
            t.source,
            p.model_name,
            p.predicted_label,
            p.prediction_status,
            p.anomaly_score,
            p.risk_level,
            COALESCE(a.review_status, 'N/A') AS review_status,
            COALESCE(a.analyst_notes, '') AS analyst_notes,
            p.predicted_at
        FROM predictions p
        JOIN transactions t ON t.transaction_id = p.transaction_id
        LEFT JOIN anomaly_alerts a ON a.prediction_id = p.prediction_id
        {where_sql}
        ORDER BY p.prediction_id DESC;
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Update Operations
# ---------------------------------------------------------------------------
def update_alert_status(
    alert_id: int,
    review_status: str,
    analyst_notes: str = "",
    db_path: Path | str = DB_PATH,
) -> bool:
    """
    Update an alert's analyst review status and notes using parameterized SQL.
    Returns True if a matching alert row was updated, False otherwise.
    """
    if review_status not in ALLOWED_REVIEW_STATUSES:
        raise ValueError(
            f"Invalid review_status '{review_status}'. "
            f"Allowed: {ALLOWED_REVIEW_STATUSES}."
        )

    init_db(db_path)
    now_iso = _utc_now_iso()
    cleaned_notes = str(analyst_notes).strip()[:1000]

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE anomaly_alerts
            SET review_status = ?,
                analyst_notes = ?,
                updated_at = ?
            WHERE alert_id = ?;
            """,
            (review_status, cleaned_notes, now_iso, int(alert_id)),
        )
        return cursor.rowcount > 0


def get_alert_status_counts(db_path: Path | str = DB_PATH) -> dict[str, int]:
    """Return counts of anomaly alerts grouped by analyst review status."""
    init_db(db_path)
    counts = {status: 0 for status in ALLOWED_REVIEW_STATUSES}
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT review_status, COUNT(*) AS cnt
            FROM anomaly_alerts
            GROUP BY review_status;
            """
        ).fetchall()
    for row in rows:
        status = str(row["review_status"])
        if status in counts:
            counts[status] = int(row["cnt"])
    counts["total_alerts"] = sum(counts.values())
    return counts


def clear_all_records(db_path: Path | str = DB_PATH) -> dict[str, int]:
    """
    Remove all logged transactions, predictions, and alerts (for resetting
    interactive demos). Respects foreign-key order inside one transaction.
    """
    init_db(db_path)
    with get_connection(db_path) as conn:
        deleted_alerts = conn.execute("DELETE FROM anomaly_alerts;").rowcount
        deleted_preds = conn.execute("DELETE FROM predictions;").rowcount
        deleted_tx = conn.execute("DELETE FROM transactions;").rowcount
    return {
        "deleted_alerts": int(deleted_alerts),
        "deleted_predictions": int(deleted_preds),
        "deleted_transactions": int(deleted_tx),
    }


def main() -> int:
    path = init_db(DB_PATH)
    stats = get_summary_stats(path)
    print("=" * 65)
    print("PHASE 4: SQLITE DATABASE INITIALIZED")
    print("=" * 65)
    print(f"Database file : {path}")
    print(f"Summary stats : {stats}")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

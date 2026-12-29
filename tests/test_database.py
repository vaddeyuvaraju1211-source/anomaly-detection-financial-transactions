"""
Automated Unit Tests for SQLite Database Layer (`src/database.py`).

Uses Python's built-in `unittest` framework so these tests pass with BOTH:
    pytest
and:
    python -m unittest tests/test_database.py

All tests run against isolated temporary SQLite files and clean up automatically.
"""

from __future__ import annotations

import csv
import io
import tempfile
import unittest
from pathlib import Path

from src import database as db


class TestDatabaseOperations(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_transactions.db"
        db.init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_init_and_empty_stats(self) -> None:
        stats = db.get_summary_stats(self.db_path)
        self.assertEqual(stats["total_transactions"], 0)
        self.assertEqual(stats["normal_transactions"], 0)
        self.assertEqual(stats["suspicious_transactions"], 0)
        self.assertEqual(stats["open_alerts"], 0)

    def test_normal_prediction_does_not_create_alert(self) -> None:
        res = db.insert_transaction_prediction(
            tx_time=12.0,
            amount=49.99,
            pca_features={"V1": 0.1, "V2": -0.2},
            model_key="isolation_forest",
            model_name="Isolation Forest",
            predicted_label=0,
            prediction_status="Normal",
            anomaly_score=-0.15,
            risk_level="Low",
            source="unit_test",
            db_path=self.db_path,
        )
        self.assertIsNotNone(res["prediction_id"])
        self.assertIsNone(res["alert_id"])
        stats = db.get_summary_stats(self.db_path)
        self.assertEqual(stats["normal_transactions"], 1)
        self.assertEqual(stats["open_alerts"], 0)

    def test_suspicious_prediction_creates_alert_and_updates(self) -> None:
        res = db.insert_transaction_prediction(
            tx_time=120.0,
            amount=2500.0,
            pca_features={"V1": -4.5, "V2": 3.8},
            model_key="random_forest",
            model_name="Random Forest",
            predicted_label=1,
            prediction_status="Suspicious",
            anomaly_score=0.92,
            risk_level="High",
            source="unit_test",
            db_path=self.db_path,
        )
        self.assertIsNotNone(res["alert_id"])

        alerts = db.get_fraud_alerts(risk_filter="High", db_path=self.db_path)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["review_status"], "Open")

        updated = db.update_alert_status(
            alert_id=res["alert_id"],
            review_status="Confirmed Fraud",
            analyst_notes="Reviewed test alert",
            db_path=self.db_path,
        )
        self.assertTrue(updated)

        updated_alerts = db.get_fraud_alerts(
            review_status_filter="Confirmed Fraud",
            db_path=self.db_path,
        )
        self.assertEqual(len(updated_alerts), 1)
        self.assertEqual(updated_alerts[0]["analyst_notes"], "Reviewed test alert")

    def test_invalid_status_and_negative_amount_rejected(self) -> None:
        with self.assertRaises(ValueError):
            db.insert_transaction_prediction(
                tx_time=1.0,
                amount=-10.0,
                pca_features={},
                model_key="isolation_forest",
                model_name="Isolation Forest",
                predicted_label=0,
                prediction_status="Normal",
                anomaly_score=0.0,
                risk_level="Low",
                db_path=self.db_path,
            )

        with self.assertRaises(ValueError):
            db.update_alert_status(
                alert_id=1,
                review_status="INVALID_STATUS",
                db_path=self.db_path,
            )

    def test_parameterized_queries_block_sql_injection(self) -> None:
        db.insert_transaction_prediction(
            tx_time=5.0,
            amount=100.0,
            pca_features={},
            model_key="isolation_forest",
            model_name="Isolation Forest",
            predicted_label=1,
            prediction_status="Suspicious",
            anomaly_score=0.4,
            risk_level="Medium",
            transaction_id="TXN-SAFE-001",
            db_path=self.db_path,
        )
        injection_attempt = "' OR 1=1 --"
        alerts = db.get_fraud_alerts(search_query=injection_attempt, db_path=self.db_path)
        history = db.get_transaction_history(search_query=injection_attempt, db_path=self.db_path)
        self.assertEqual(alerts, [])
        self.assertEqual(history, [])

    def test_batch_insert_and_csv_report_export(self) -> None:
        records = [
            {
                "tx_time": 10.0,
                "amount": 25.0,
                "pca_features": {"V1": 0.2},
                "model_key": "isolation_forest",
                "model_name": "Isolation Forest",
                "predicted_label": 0,
                "prediction_status": "Normal",
                "anomaly_score": -0.1,
                "risk_level": "Low",
            },
            {
                "tx_time": 20.0,
                "amount": 900.0,
                "pca_features": {"V1": -5.0},
                "model_key": "isolation_forest",
                "model_name": "Isolation Forest",
                "predicted_label": 1,
                "prediction_status": "Suspicious",
                "anomaly_score": 0.5,
                "risk_level": "High",
            },
        ]
        result = db.insert_batch_predictions(records, db_path=self.db_path)
        self.assertEqual(result["inserted"], 2)
        self.assertEqual(result["alerts_created"], 1)

        report_rows = db.get_all_predictions_for_report(db_path=self.db_path)
        self.assertEqual(len(report_rows), 2)

        # Verify clean CSV serialization round-trip (report downloading logic)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)
        buf.seek(0)
        parsed = list(csv.DictReader(buf))
        self.assertEqual(len(parsed), 2)
        self.assertIn("prediction_status", parsed[0])
        self.assertIn("anomaly_score", parsed[0])


if __name__ == "__main__":
    unittest.main()

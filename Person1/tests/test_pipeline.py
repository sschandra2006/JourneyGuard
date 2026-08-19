"""
Unit & Integration Tests for JourneyGuard AI Person 1 Pipeline
"""

import json
import os
import unittest
import pandas as pd

from src.data_generator import generate_synthetic_data
from src.journey import build_customer_journey, extract_customer_features
from src.friction import detect_friction
from src.ml_model import train_and_evaluate_model, predict_abandonment
from src.pipeline import generate_final_csv, analyze_customer


class TestJourneyGuardPerson1(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.output_csv = "data/journeyguard_500_detection_output.csv"
        cls.df, cls.metrics = generate_final_csv(cls.output_csv)

    def test_1_dataset_generation(self):
        customers_df, events_df = generate_synthetic_data(seed=42)
        self.assertEqual(len(customers_df), 500)
        self.assertEqual(customers_df["customer_id"].nunique(), 500)
        self.assertIn("C1024", customers_df["customer_id"].values)
        self.assertFalse(events_df.empty)

    def test_2_journey_reconstruction(self):
        _, events_df = generate_synthetic_data(seed=42)
        j_info = build_customer_journey("C1024", events_df)
        self.assertEqual(j_info["customer_id"], "C1024")
        self.assertTrue(len(j_info["journey"]) > 0)
        self.assertTrue(j_info["abandoned"])

    def test_3_feature_extraction(self):
        customers_df, events_df = generate_synthetic_data(seed=42)
        c1024_meta = customers_df[customers_df["customer_id"] == "C1024"].iloc[0].to_dict()
        feats = extract_customer_features(c1024_meta, events_df)
        
        self.assertGreaterEqual(feats["session_duration_sec"], 0)
        self.assertGreaterEqual(feats["checkout_duration_sec"], 0)
        self.assertGreaterEqual(feats["payment_attempts"], feats["payment_failures"])
        self.assertEqual(feats["abandoned"], 1)

    def test_4_friction_detection(self):
        c1024_feats = {"abandoned": 1, "payment_failures": 2}
        c1024_journey = ["product_view", "add_to_cart", "checkout_start", "payment_failed", "payment_retry", "payment_failed", "exit"]
        friction = detect_friction(c1024_feats, c1024_journey)
        self.assertEqual(friction, "PAYMENT")

    def test_5_ml_prediction(self):
        c1024_analysis = analyze_customer("C1024")
        prob = c1024_analysis["abandonment_probability"]
        risk_score = c1024_analysis["risk_score"]
        risk_level = c1024_analysis["risk_level"]

        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        self.assertGreaterEqual(risk_score, 0)
        self.assertLessEqual(risk_score, 100)
        self.assertIn(risk_level, ["LOW", "MEDIUM", "HIGH", "CRITICAL"])
        self.assertEqual(c1024_analysis["friction_type"], "PAYMENT")

    def test_6_csv_schema_and_integrity(self):
        self.assertTrue(os.path.exists(self.output_csv))
        df = pd.read_csv(self.output_csv)
        self.assertEqual(len(df), 500)
        self.assertEqual(df["customer_id"].nunique(), 500)

        # Exact 22 columns
        expected_columns = [
            "customer_id", "device", "customer_type", "cart_value", "journey",
            "session_duration_sec", "checkout_duration_sec", "payment_attempts",
            "payment_failures", "delivery_days", "products_viewed", "reviews_viewed",
            "specifications_viewed", "comparisons", "support_contacts", "previous_orders",
            "discount_pct", "abandoned", "friction_type", "abandonment_probability",
            "risk_score", "risk_level"
        ]
        self.assertListEqual(list(df.columns), expected_columns)

        # Verify NO Gemini/Recovery columns
        forbidden_cols = [
            "ai_confidence", "root_cause", "evidence", "recommended_action",
            "action_reason", "recovery_priority", "recovery_status",
            "revenue_recovered", "simulated_new_risk_score", "simulated_revenue_recovered"
        ]
        for fcol in forbidden_cols:
            self.assertNotIn(fcol, df.columns)

        # Check values bounds
        self.assertTrue(df["abandonment_probability"].between(0.0, 1.0).all())
        self.assertTrue(df["risk_score"].between(0, 100).all())
        self.assertTrue(df["abandoned"].isin([0, 1]).all())
        
        valid_frictions = {"PAYMENT", "DELIVERY", "PRODUCT_INFORMATION", "PRICE", "CHECKOUT", "SUPPORT", "OTHER", "NONE"}
        self.assertTrue(set(df["friction_type"]).issubset(valid_frictions))


if __name__ == "__main__":
    unittest.main()

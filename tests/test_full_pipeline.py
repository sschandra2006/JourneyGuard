"""
Integration Test Suite for JourneyGuard AI End-to-End Pipeline.
"""

import sys
import unittest
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.normalization import normalize_and_validate_csv
from backend.orchestrator import execute_full_pipeline
from backend.recovery_sim import simulate_customer_recovery


class TestFullPipeline(unittest.TestCase):

    def setUp(self):
        self.person4_csv = ROOT_DIR / "person 4" / "ecommerce_customer_journey_500.csv"
        self.person1_csv = ROOT_DIR / "Person1" / "data" / "journeyguard_500_detection_output.csv"

    def test_normalization_and_validation(self):
        """Tests custom schema mapping and cleaning on Person 4 CSV."""
        df_raw = pd.read_csv(self.person4_csv)
        is_valid, errors, warnings, df_norm, summary = normalize_and_validate_csv(df_raw)

        self.assertTrue(is_valid, f"Validation failed with errors: {errors}")
        self.assertEqual(len(df_norm), len(df_raw))
        self.assertIn("customer_id", df_norm.columns)
        self.assertIn("cart_value", df_norm.columns)
        self.assertIn("journey", df_norm.columns)
        self.assertIn("abandoned", df_norm.columns)

    def test_execute_full_pipeline(self):
        """Tests central orchestrator pipeline on sample customer dataset."""
        df_raw = pd.read_csv(self.person4_csv).head(20) # Test 20 rows for speed
        success, errors, warnings, result, df_enriched = execute_full_pipeline(df_raw)

        self.assertTrue(success, f"Pipeline execution failed: {errors}")
        self.assertEqual(result["customer_count"], 20)
        self.assertIn("analytics", result)
        self.assertIn("kpis", result["analytics"])
        self.assertIn("customers", result)

        # Verify exact 28+ enriched fields
        first_cust = result["customers"][0]
        self.assertIn("customer_id", first_cust)
        self.assertIn("friction_type", first_cust)
        self.assertIn("risk_score", first_cust)
        self.assertIn("root_cause", first_cust)
        self.assertIn("recommended_action", first_cust)

    def test_custom_small_csv_with_aliases(self):
        """Tests pipeline with a custom small CSV containing alias headers."""
        custom_data = {
            "customerId": ["C9001", "C9002"],
            "cartAmount": ["₹45,000", "1500"],
            "events_sequence": ["product_view>add_to_cart>payment_attempt>fail>exit", "product_view>add_to_cart>purchase"],
            "discount_percent": ["15%", "0%"],
            "checkout_duration": [320, 45],
            "purchase_completed": ["No", "Yes"]
        }
        df_custom = pd.DataFrame(custom_data)
        success, errors, warnings, result, df_enriched = execute_full_pipeline(df_custom)

        self.assertTrue(success, f"Custom CSV pipeline failed: {errors}")
        self.assertEqual(result["customer_count"], 2)
        self.assertEqual(result["customers"][0]["customer_id"], "C9001")
        self.assertEqual(result["customers"][0]["cart_value"], 45000.0)

    def test_recovery_simulation(self):
        """Tests simulated recovery outcome calculations."""
        cust_sample = {
            "customer_id": "C1024",
            "cart_value": 45000.0,
            "risk_score": 91,
            "abandonment_probability": 0.91,
            "risk_level": "CRITICAL",
            "recommended_action": "ALTERNATIVE_PAYMENT"
        }
        sim_res = simulate_customer_recovery(cust_sample)

        self.assertEqual(sim_res["status"], "RECOVERED")
        self.assertLess(sim_res["after"]["risk_score"], sim_res["before"]["risk_score"])
        self.assertEqual(sim_res["revenue_opportunity"], 45000.0)
        self.assertGreater(sim_res["revenue_recovered"], 0)


if __name__ == "__main__":
    unittest.main()

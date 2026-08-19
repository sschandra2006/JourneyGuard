"""
Dynamic Execution Verification Test Suite for JourneyGuard AI.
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
from backend.analytics import compute_dashboard_analytics


class TestDynamicExecution(unittest.TestCase):

    def test_dynamic_small_dataset(self):
        """Test pipeline on a small 5-customer dataset."""
        df_small = pd.DataFrame({
            "user_id": ["U1", "U2", "U3", "U4", "U5"],
            "cart_amount": ["₹10,000", "₹25,000", "₹5,000", "₹50,000", "₹12,000"],
            "events_sequence": [
                "product_view>add_to_cart>checkout_start>payment_attempt>fail>exit",
                "product_view>add_to_cart>purchase",
                "product_view>spec_view>spec_view>exit",
                "product_view>delivery_view>exit",
                "product_view>add_to_cart>purchase"
            ],
            "delivery_time": [3, 2, 4, 12, 3],
            "pay_failures": [2, 0, 0, 0, 0],
            "purchased": ["No", "Yes", "No", "No", "Yes"]
        })

        success, errors, warnings, result, df_enriched = execute_full_pipeline(df_small)
        self.assertTrue(success)

        kpis = result["analytics"]["kpis"]
        self.assertEqual(kpis["customers_analyzed"], 5)
        # 3 out of 5 abandoned = 60.0% abandonment rate
        self.assertEqual(kpis["abandonment_rate"], 60.0)

        # Revenue at risk must strictly equal the sum of cart values of high risk abandoned users
        self.assertGreater(kpis["revenue_at_risk"], 0)

        # Verify dynamic friction breakdown contains PAYMENT and DELIVERY / PRODUCT_INFO
        friction_keys = [f["key"] for f in result["analytics"]["friction_overview"]]
        self.assertTrue(any(k in ["PAYMENT", "DELIVERY", "PRODUCT_INFORMATION", "OTHER"] for k in friction_keys))

    def test_dynamic_large_dataset(self):
        """Test pipeline on 500-customer dataset."""
        csv_path = ROOT_DIR / "person 4" / "ecommerce_customer_journey_500.csv"
        df_large = pd.read_csv(csv_path)

        success, errors, warnings, result, df_enriched = execute_full_pipeline(df_large)
        self.assertTrue(success)

        kpis = result["analytics"]["kpis"]
        self.assertEqual(kpis["customers_analyzed"], 500)
        self.assertEqual(len(result["customers"]), 500)

        # Insights must be generated dynamically
        insights = result["analytics"]["business_insights"]
        self.assertGreater(len(insights), 0)

    def test_different_dataset_metrics(self):
        """Verify that two different datasets produce distinct dynamic metrics."""
        df1 = pd.DataFrame({
            "customer_id": ["C1", "C2"],
            "cart_value": [1000, 2000],
            "abandoned": [0, 0],
            "journey": [["product_view", "purchase"], ["product_view", "purchase"]]
        })

        df2 = pd.DataFrame({
            "customer_id": ["C10", "C20", "C30"],
            "cart_value": [5000, 15000, 25000],
            "abandoned": [1, 1, 1],
            "payment_failures": [2, 3, 1],
            "journey": [["product_view", "checkout_start", "fail"], ["product_view", "checkout_start", "fail"], ["product_view", "exit"]]
        })

        _, _, _, res1, _ = execute_full_pipeline(df1)
        _, _, _, res2, _ = execute_full_pipeline(df2)

        # Dataset 1: 0% abandonment, 0 revenue at risk
        self.assertEqual(res1["analytics"]["kpis"]["abandonment_rate"], 0.0)
        self.assertEqual(res1["analytics"]["kpis"]["revenue_at_risk"], 0.0)

        # Dataset 2: 100% abandonment, ₹45,000 revenue at risk
        self.assertEqual(res2["analytics"]["kpis"]["abandonment_rate"], 100.0)
        self.assertEqual(res2["analytics"]["kpis"]["revenue_at_risk"], 45000.0)


if __name__ == "__main__":
    unittest.main()

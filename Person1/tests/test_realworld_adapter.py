"""
Unit Tests for Real-World Data Adapter
"""

import unittest
from src.realworld_adapter import process_realworld_session, normalize_event_name, clean_numeric


class TestRealWorldAdapter(unittest.TestCase):

    def test_normalize_event_names(self):
        self.assertEqual(normalize_event_name("view_item"), "product_view")
        self.assertEqual(normalize_event_name("cart_add"), "add_to_cart")
        self.assertEqual(normalize_event_name("payment_error"), "payment_failed")
        self.assertEqual(normalize_event_name("begin_checkout"), "checkout_start")

    def test_clean_numeric(self):
        self.assertEqual(clean_numeric("15"), 15.0)
        self.assertEqual(clean_numeric(None, 5.0), 5.0)
        self.assertEqual(clean_numeric("invalid_string", 10.0), 10.0)

    def test_process_messy_payload(self):
        messy_events = [
            {"name": "page_view", "ts": "2026-08-19 10:00:00"},
            {"event": "cart_add", "ts": "2026-08-19 10:01:00"},
            {"event": "payment_error", "ts": "2026-08-19 10:02:00"},
            {"event": "session_exit", "ts": "2026-08-19 10:03:00"}
        ]
        messy_metadata = {
            "device": "MOBILE",
            "previous_orders": None,  # Null value
            "cart_value": "45000",   # String number
            "delivery_days": float("nan") # NaN value
        }
        res = process_realworld_session("TEST_MESSY_1", messy_events, messy_metadata)
        
        self.assertEqual(res["customer_id"], "TEST_MESSY_1")
        self.assertGreaterEqual(res["abandonment_probability"], 0.0)
        self.assertLessEqual(res["abandonment_probability"], 1.0)
        self.assertEqual(res["friction_type"], "PAYMENT")
        self.assertEqual(res["features"]["previous_orders"], 0)
        self.assertEqual(res["features"]["cart_value"], 45000)


if __name__ == "__main__":
    unittest.main()

"""
Real-World Data Ingestion & Live Inference Demo for JourneyGuard AI.

Demonstrates processing live/real-life e-commerce tracking payloads into JourneyGuard AI.
"""

import json
from src.realworld_adapter import process_realworld_session


def main():
    print("=" * 75)
    print("JOURNEYGUARD AI - REAL-WORLD DATA INGESTION & RISK PREDICTION DEMO")
    print("=" * 75)

    # Simulated Real-Life Live Event Stream payload (e.g., received via FastAPI / Webhook)
    real_life_payload = {
        "customer_id": "REAL_USER_9981",
        "metadata": {
            "device": "MOBILE",
            "customer_type": "RETURNING",
            "previous_orders": "3",          # Real-world payload may send numbers as strings
            "cart_value": 75000.50,          # Float cart value
            "delivery_days": 8,              # Long delivery estimate
            "discount_pct": 15
        },
        "events": [
            {"event": "view_item", "timestamp": "2026-08-19 13:10:00"},
            {"event": "view_reviews", "timestamp": "2026-08-19 13:11:15"},
            {"event": "compare_items", "timestamp": "2026-08-19 13:12:30"},
            {"event": "cart_add", "timestamp": "2026-08-19 13:13:00"},
            {"event": "begin_checkout", "timestamp": "2026-08-19 13:13:30"},
            {"event": "view_delivery", "timestamp": "2026-08-19 13:14:20"},
            {"event": "payment_error", "timestamp": "2026-08-19 13:15:10"},
            {"event": "payment_retry", "timestamp": "2026-08-19 13:16:00"},
            {"event": "payment_error", "timestamp": "2026-08-19 13:17:00"},
            {"event": "session_exit", "timestamp": "2026-08-19 13:18:00"}
        ]
    }

    print("\n[1] Ingesting Live Webhook Event Stream:")
    print(f"    - Customer ID  : {real_life_payload['customer_id']}")
    print(f"    - Device       : {real_life_payload['metadata']['device']}")
    print(f"    - Event Count  : {len(real_life_payload['events'])} events received")

    # Process real-world session through JourneyGuard adapter
    result = process_realworld_session(
        customer_id=real_life_payload["customer_id"],
        events=real_life_payload["events"],
        metadata=real_life_payload["metadata"]
    )

    print("\n[2] Processed JourneyGuard AI Analysis Output:")
    print("-" * 55)
    print(json.dumps(result, indent=2))

    print("\n" + "=" * 75)
    print("SUCCESS: Real-world session processed cleanly without errors!")
    print("=" * 75)


if __name__ == "__main__":
    main()

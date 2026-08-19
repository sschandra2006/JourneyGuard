"""
Journey Reconstruction & Feature Engineering Module for JourneyGuard AI (Person 1)

Handles chronological event sorting, journey reconstruction, session duration calculations,
abandonment determination, and extraction of the exact 13 ML features.
"""

from datetime import datetime
from typing import Dict, List, Any
import pandas as pd


def build_customer_journey(customer_id: str, events_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Reconstructs chronological customer journey and calculates high-level metadata.

    Args:
        customer_id: Customer ID (e.g., "C1024").
        events_df: DataFrame of event logs.

    Returns:
        Dict containing customer_id, journey event list, session_duration_sec, and abandoned boolean.
    """
    c_events = events_df[events_df["customer_id"] == customer_id].copy()
    if c_events.empty:
        return {
            "customer_id": customer_id,
            "journey": [],
            "session_duration_sec": 0,
            "abandoned": True
        }

    # Sort chronologically
    c_events["ts"] = pd.to_datetime(c_events["timestamp"])
    c_events = c_events.sort_values("ts")

    journey_list = c_events["event_type"].tolist()

    # Determine purchase / abandonment status
    has_purchased = "purchase" in journey_list
    abandoned = not has_purchased

    # Calculate session duration
    start_ts = c_events["ts"].iloc[0]
    end_ts = c_events["ts"].iloc[-1]
    session_duration_sec = max(0, int((end_ts - start_ts).total_seconds()))

    return {
        "customer_id": customer_id,
        "journey": journey_list,
        "session_duration_sec": session_duration_sec,
        "abandoned": abandoned
    }


def extract_customer_features(customer_meta: Dict[str, Any], events_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Extracts the EXACT 13 ML features and customer target label for a single customer.

    Features:
    1. session_duration_sec
    2. checkout_duration_sec
    3. payment_attempts
    4. payment_failures
    5. delivery_days
    6. products_viewed
    7. reviews_viewed
    8. specifications_viewed
    9. comparisons
    10. support_contacts
    11. previous_orders
    12. discount_pct
    13. cart_value
    """
    customer_id = customer_meta["customer_id"]
    c_events = events_df[events_df["customer_id"] == customer_id].copy()

    if not c_events.empty:
        c_events["ts"] = pd.to_datetime(c_events["timestamp"])
        c_events = c_events.sort_values("ts")
        journey = c_events["event_type"].tolist()
        
        # Session duration
        start_ts = c_events["ts"].iloc[0]
        end_ts = c_events["ts"].iloc[-1]
        session_duration_sec = max(0, int((end_ts - start_ts).total_seconds()))

        # Checkout duration
        checkout_events = c_events[c_events["event_type"] == "checkout_start"]
        if not checkout_events.empty:
            checkout_start_ts = checkout_events["ts"].iloc[0]
            checkout_duration_sec = max(0, int((end_ts - checkout_start_ts).total_seconds()))
        else:
            checkout_duration_sec = 0

        # Event counts
        products_viewed = sum(1 for e in journey if e == "product_view")
        reviews_viewed = sum(1 for e in journey if e == "review_view")
        specifications_viewed = sum(1 for e in journey if e == "specification_view")
        comparisons = sum(1 for e in journey if e == "compare")
        support_contacts = sum(1 for e in journey if e == "support_contact")

        # Payment metrics
        payment_failures = sum(1 for e in journey if e == "payment_failed")
        explicit_attempts = sum(1 for e in journey if e in ["payment_attempt", "payment_failed", "payment_retry", "payment_success"])
        payment_attempts = max(explicit_attempts, payment_failures)

        has_purchased = "purchase" in journey
        abandoned = 1 if not has_purchased else 0
    else:
        journey = []
        session_duration_sec = 0
        checkout_duration_sec = 0
        products_viewed = 0
        reviews_viewed = 0
        specifications_viewed = 0
        comparisons = 0
        support_contacts = 0
        payment_attempts = 0
        payment_failures = 0
        abandoned = 1

    features = {
        "customer_id": customer_id,
        "device": customer_meta.get("device", "desktop"),
        "customer_type": customer_meta.get("customer_type", "new"),
        "journey": journey,
        "session_duration_sec": session_duration_sec,
        "checkout_duration_sec": checkout_duration_sec,
        "payment_attempts": payment_attempts,
        "payment_failures": payment_failures,
        "delivery_days": max(1, int(customer_meta.get("delivery_days", 3))),
        "products_viewed": products_viewed,
        "reviews_viewed": reviews_viewed,
        "specifications_viewed": specifications_viewed,
        "comparisons": comparisons,
        "support_contacts": support_contacts,
        "previous_orders": max(0, int(customer_meta.get("previous_orders", 0))),
        "discount_pct": max(0, int(customer_meta.get("discount_pct", 0))),
        "cart_value": max(0, int(customer_meta.get("cart_value", 0))),
        "abandoned": abandoned
    }

    return features

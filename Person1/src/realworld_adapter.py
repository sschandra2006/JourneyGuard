"""
Real-World Data Adapter & Ingestion Engine for JourneyGuard AI

Handles real-life e-commerce tracking event streams (GA4, Segment, Shopify, Custom Analytics),
normalizes event names, validates messy inputs (missing keys, NaNs, string numbers),
extracts features, and executes real-time abandonment risk prediction.
"""

from typing import Dict, List, Any, Optional
import math
import pandas as pd
from src.journey import extract_customer_features
from src.friction import detect_friction
from src.ml_model import predict_abandonment, FEATURE_COLUMNS, load_model


# Standard Event Alias Map (Analytics → JourneyGuard Standard)
EVENT_NAME_ALIASES = {
    "page_view": "product_view",
    "view_item": "product_view",
    "product_view": "product_view",
    "view_reviews": "review_view",
    "review_view": "review_view",
    "view_specs": "specification_view",
    "specification_view": "specification_view",
    "compare_items": "compare",
    "compare": "compare",
    "cart_add": "add_to_cart",
    "add_to_cart": "add_to_cart",
    "cart_remove": "remove_from_cart",
    "remove_from_cart": "remove_from_cart",
    "begin_checkout": "checkout_start",
    "checkout_start": "checkout_start",
    "view_delivery": "delivery_view",
    "delivery_view": "delivery_view",
    "view_coupon": "coupon_view",
    "coupon_view": "coupon_view",
    "price_compare": "price_compare",
    "payment_attempt": "payment_attempt",
    "payment_error": "payment_failed",
    "payment_failed": "payment_failed",
    "payment_retry": "payment_retry",
    "payment_success": "payment_success",
    "contact_support": "support_contact",
    "support_contact": "support_contact",
    "purchase_complete": "purchase",
    "purchase": "purchase",
    "session_exit": "exit",
    "exit": "exit"
}


def normalize_event_name(raw_event_name: str) -> str:
    """Normalizes raw tracking event names to standard JourneyGuard event types."""
    cleaned = str(raw_event_name).strip().lower()
    return EVENT_NAME_ALIASES.get(cleaned, "product_view")


def clean_numeric(val: Any, default: float = 0.0) -> float:
    """Safely parses numeric inputs handling NaNs, Nones, and string numbers."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    try:
        num = float(val)
        return default if math.isnan(num) else num
    except (ValueError, TypeError):
        return default


def process_realworld_session(
    customer_id: str,
    events: List[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
    model_pipeline=None
) -> Dict[str, Any]:
    """
    Ingests raw real-world session data, cleans and extracts features,
    and returns full JourneyGuard analysis ready for Person 2 / Gemini.

    Args:
        customer_id: Unique identifier for customer or session.
        events: List of raw event dicts containing 'event_type' and optional 'timestamp'.
        metadata: Optional dict containing device, customer_type, cart_value, delivery_days, etc.
        model_pipeline: Optional pre-loaded ML pipeline.

    Returns:
        Dict formatted for Person 2 & JourneyGuard AI pipeline.
    """
    if metadata is None:
        metadata = {}

    # 1. Clean & Normalize Events
    cleaned_events = []
    for idx, evt in enumerate(events):
        event_name = evt.get("event_type") or evt.get("event") or evt.get("name") or "product_view"
        normalized_name = normalize_event_name(event_name)
        timestamp = evt.get("timestamp") or evt.get("ts") or f"2026-08-19 13:00:{idx:02d}"
        
        cleaned_events.append({
            "customer_id": customer_id,
            "timestamp": timestamp,
            "event_type": normalized_name
        })

    events_df = pd.DataFrame(cleaned_events)

    # 2. Extract Customer Profile Metadata with Fail-Safe Defaults
    customer_meta = {
        "customer_id": customer_id,
        "device": str(metadata.get("device", "desktop")).lower(),
        "customer_type": str(metadata.get("customer_type", "new")).lower(),
        "previous_orders": int(clean_numeric(metadata.get("previous_orders"), 0)),
        "cart_value": int(clean_numeric(metadata.get("cart_value"), 0)),
        "delivery_days": int(clean_numeric(metadata.get("delivery_days"), 3)),
        "discount_pct": int(clean_numeric(metadata.get("discount_pct"), 0))
    }

    # 3. Extract Core Features
    extracted_features = extract_customer_features(customer_meta, events_df)

    # 4. Predict Abandonment Risk
    ml_result = predict_abandonment(extracted_features, pipeline=model_pipeline)

    # 5. Detect Friction
    journey_list = [e["event_type"] for e in cleaned_events]
    friction_type = detect_friction(extracted_features, journey_list)

    # 6. Build Person 2 Compatible Analysis Output
    features_subset = {col: extracted_features[col] for col in FEATURE_COLUMNS}

    return {
        "customer_id": customer_id,
        "device": customer_meta["device"],
        "customer_type": customer_meta["customer_type"],
        "journey": journey_list,
        "features": features_subset,
        "friction_type": friction_type,
        "abandonment_probability": ml_result["probability"],
        "risk_score": ml_result["risk_score"],
        "risk_level": ml_result["risk_level"],
        "abandoned": bool(extracted_features["abandoned"])
    }

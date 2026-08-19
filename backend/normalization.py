"""
CSV Schema Normalization & Validation Layer for JourneyGuard AI.

Handles alias matching for custom CSV column names, numeric and percentage string cleaning,
feature derivation from event logs/sequences, missing value imputation, and dataset validation.
"""

import json
import re
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np


# Recognized column alias mappings
COLUMN_ALIASES = {
    "customer_id": [
        "customer_id", "customerid", "customer", "user_id", "userid", "id", "client_id", "clientid"
    ],
    "device": [
        "device", "device_type", "devicetype", "platform", "user_device", "userdevice"
    ],
    "customer_type": [
        "customer_type", "customertype", "user_type", "usertype", "segment", "customer_segment", "customersegment"
    ],
    "cart_value": [
        "cart_value", "cartvalue", "order_value", "ordervalue", "cart_amount", "cartamount", "order_amount", "orderamount", "price_total", "pricetotal", "total_price", "totalprice", "amount", "price"
    ],
    "journey": [
        "journey", "journey_events", "journeyevents", "events", "event_sequence", "eventsequence", "events_sequence", "eventssequence", "user_journey", "userjourney"
    ],
    "session_duration_sec": [
        "session_duration_sec", "session_duration", "sessionduration", "session_time", "sessiontime", "session_time_sec", "duration_sec", "durationsec"
    ],
    "checkout_duration_sec": [
        "checkout_duration_sec", "checkout_duration", "checkoutduration", "checkout_time", "checkouttime", "checkout_time_sec"
    ],
    "payment_attempts": [
        "payment_attempts", "paymentattempts", "attempts", "pay_attempts", "payattempts"
    ],
    "payment_failures": [
        "payment_failures", "paymentfailures", "failures", "pay_failures", "payfailures"
    ],
    "delivery_days": [
        "delivery_days", "deliverydays", "delivery_time", "deliverytime", "est_delivery", "estdelivery", "delivery_estimate"
    ],
    "products_viewed": [
        "products_viewed", "productsviewed", "product_views", "productviews", "views_count"
    ],
    "reviews_viewed": [
        "reviews_viewed", "reviewsviewed", "review_views", "reviewviews"
    ],
    "specifications_viewed": [
        "specifications_viewed", "specificationsviewed", "spec_views", "specviews", "specs_viewed", "specsviewed"
    ],
    "comparisons": [
        "comparisons", "product_comparisons", "productcomparisons", "compared_products", "comparedproducts", "compare_count"
    ],
    "support_contacts": [
        "support_contacts", "supportcontacts", "support_chats", "supportchats", "help_contacts", "customer_service_contacts"
    ],
    "previous_orders": [
        "previous_orders", "previousorders", "past_orders", "pastorders", "orders_count", "order_history"
    ],
    "discount_pct": [
        "discount_pct", "discountpct", "discount_percent", "discountpercent", "discount_percentage", "discountpercentage", "discount"
    ],
    "abandoned": [
        "abandoned", "is_abandoned", "isabandoned", "checkout_abandoned", "purchase_completed", "purchasecompleted", "purchased", "is_purchased", "ispurchased", "purchase_target"
    ],
}


def _strip_col_str(s: str) -> str:
    """Strips underscores, hyphens, spaces, and lowercases for flexible matching."""
    return str(s).strip().lower().replace("_", "").replace("-", "").replace(" ", "")


def _clean_numeric_val(val: Any, default: float = 0.0) -> float:
    """Cleans numeric values from strings like '₹45,000', '91%', ' 120 '."""
    if pd.isna(val) or val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    
    s = str(val).strip()
    if not s:
        return default
        
    # Check percentage
    if s.endswith("%"):
        s = s[:-1].strip()
        try:
            val_num = float(s)
            return val_num
        except ValueError:
            return default

    # Remove currency symbols and commas
    s = re.sub(r"[^\d.-]", "", s)
    try:
        return float(s) if s else default
    except ValueError:
        return default


def _parse_journey_events(journey_raw: Any) -> List[str]:
    """Converts journey raw data (JSON string, list, or 'step>step>step' format) to a list of events."""
    # Check list first — pd.isna(list) returns array of bools which is ambiguous
    if isinstance(journey_raw, list):
        return [str(e).strip() for e in journey_raw if str(e).strip()]

    if journey_raw is None:
        return []

    try:
        if pd.isna(journey_raw):
            return []
    except (TypeError, ValueError):
        pass
        
    s = str(journey_raw).strip()
    if not s:
        return []
        
    # Try parsing JSON string
    if s.startswith("[") and s.endswith("]"):
        try:
            arr = json.loads(s)
            if isinstance(arr, list):
                return [str(e).strip() for e in arr if str(e).strip()]
        except Exception:
            pass
            
    # Try splitting by > or , or ->
    if ">" in s:
        return [e.strip() for e in s.split(">") if e.strip()]
    elif "->" in s:
        return [e.strip() for e in s.split("->") if e.strip()]
    elif "," in s:
        return [e.strip() for e in s.split(",") if e.strip()]
        
    return [s]


def normalize_and_validate_csv(df_raw: pd.DataFrame) -> Tuple[bool, List[str], List[str], pd.DataFrame, Dict[str, Any]]:
    """
    Normalizes a custom CSV DataFrame into JourneyGuard's canonical dataset format.

    Returns:
        is_valid: bool
        errors: List of error messages preventing processing
        warnings: List of non-fatal warnings
        normalized_df: Processed DataFrame
        summary: Metadata summary dict
    """
    errors: List[str] = []
    warnings: List[str] = []

    if df_raw.empty:
        return False, ["Uploaded CSV contains no rows of data."], [], pd.DataFrame(), {}

    # 1. Standardize column names using alias mapping with fuzzy matching
    col_map = {}
    matched_canonical = set()
    raw_cols_stripped = {_strip_col_str(col): col for col in df_raw.columns}

    for canonical_name, aliases in COLUMN_ALIASES.items():
        matched = None
        for alias in aliases:
            stripped_alias = _strip_col_str(alias)
            if stripped_alias in raw_cols_stripped:
                matched = raw_cols_stripped[stripped_alias]
                break
        if matched:
            col_map[matched] = canonical_name
            matched_canonical.add(canonical_name)

    df = df_raw.rename(columns=col_map).copy()

    # 2. Required columns check
    essential_cols = ["customer_id", "cart_value"]
    missing_essentials = [c for c in essential_cols if c not in df.columns]
    if missing_essentials:
        errors.append(f"These required fields are missing from your CSV: {missing_essentials}. Please include them to proceed.")
        return False, errors, warnings, pd.DataFrame(), {}

    # 3. Clean and map customer_id
    df["customer_id"] = df["customer_id"].fillna("").astype(str).str.strip()
    if (df["customer_id"] == "").any():
        missing_count = (df["customer_id"] == "").sum()
        df.loc[df["customer_id"] == "", "customer_id"] = [f"C_GEN_{i+1000}" for i in range(missing_count)]
        warnings.append(f"Found {missing_count} rows with missing customer_id; auto-generated IDs.")

    # 4. Synthesize journey event sequence if needed
    if "journey" not in df.columns:
        if "event_sequence" in df_raw.columns:
            df["journey"] = df_raw["event_sequence"].apply(_parse_journey_events)
        else:
            df["journey"] = df.apply(lambda r: ["product_view", "add_to_cart", "checkout_start", "exit"], axis=1)
            warnings.append("Column 'journey' or 'event_sequence' not found. Generated standard fallback journey steps.")
    else:
        df["journey"] = df["journey"].apply(_parse_journey_events)

    # Convert journey list back to JSON string for consistent storage
    df["journey_json"] = df["journey"].apply(lambda evts: json.dumps(evts))

    # 5. Clean target 'abandoned' column
    if "abandoned" not in df.columns:
        if "purchase_completed" in df_raw.columns:
            df["abandoned"] = df_raw["purchase_completed"].astype(str).str.lower().str.strip().apply(
                lambda x: 0 if x in ["yes", "true", "1", "success", "completed"] else 1
            )
        else:
            df["abandoned"] = df["journey"].apply(
                lambda evts: 0 if any("purchase" in e.lower() or "completed" in e.lower() for e in evts) else 1
            )
            warnings.append("Target 'abandoned' column inferred from journey event logs.")
    else:
        df["abandoned"] = df["abandoned"].apply(
            lambda x: 0 if str(x).lower().strip() in ["0", "false", "no", "purchased", "success"] else 1
        )

    # 6. Normalize Numeric Columns & Synthesize missing features
    df["cart_value"] = df["cart_value"].apply(lambda v: _clean_numeric_val(v, default=5000.0))

    if "device" not in df.columns:
        devices = ["mobile", "desktop", "tablet"]
        df["device"] = [devices[i % 3] for i in range(len(df))]

    if "customer_type" not in df.columns:
        df["customer_type"] = df.apply(lambda r: "returning" if r.get("previous_orders", 0) > 0 else "new", axis=1)

    if "session_duration_sec" not in df.columns:
        if "checkout_duration_sec" in df.columns:
            df["session_duration_sec"] = df["checkout_duration_sec"].apply(lambda v: _clean_numeric_val(v) + 120.0)
        else:
            df["session_duration_sec"] = df["journey"].apply(lambda evts: max(len(evts) * 45.0, 90.0))
    else:
        df["session_duration_sec"] = df["session_duration_sec"].apply(lambda v: _clean_numeric_val(v, default=180.0))

    if "checkout_duration_sec" not in df.columns:
        df["checkout_duration_sec"] = df["session_duration_sec"].apply(lambda s: max(round(s * 0.4), 30.0))
    else:
        df["checkout_duration_sec"] = df["checkout_duration_sec"].apply(lambda v: _clean_numeric_val(v, default=60.0))

    if "payment_attempts" not in df.columns:
        df["payment_attempts"] = df["journey"].apply(
            lambda evts: sum(1 for e in evts if "payment" in e.lower() or "pay" in e.lower())
        )
    else:
        df["payment_attempts"] = df["payment_attempts"].apply(lambda v: int(_clean_numeric_val(v, default=0)))

    if "payment_failures" not in df.columns:
        df["payment_failures"] = df["journey"].apply(
            lambda evts: sum(1 for e in evts if "fail" in e.lower() or "decline" in e.lower() or "error" in e.lower())
        )
    else:
        df["payment_failures"] = df["payment_failures"].apply(lambda v: int(_clean_numeric_val(v, default=0)))

    if "delivery_days" not in df.columns:
        df["delivery_days"] = 5
    else:
        df["delivery_days"] = df["delivery_days"].apply(lambda v: int(_clean_numeric_val(v, default=5)))

    if "products_viewed" not in df.columns:
        df["products_viewed"] = df["journey"].apply(
            lambda evts: max(sum(1 for e in evts if "product" in e.lower() or "view" in e.lower()), 1)
        )
    else:
        df["products_viewed"] = df["products_viewed"].apply(lambda v: int(_clean_numeric_val(v, default=1)))

    if "reviews_viewed" not in df.columns:
        df["reviews_viewed"] = df["journey"].apply(
            lambda evts: sum(1 for e in evts if "review" in e.lower() or "rating" in e.lower())
        )
    else:
        df["reviews_viewed"] = df["reviews_viewed"].apply(lambda v: int(_clean_numeric_val(v, default=0)))

    if "specifications_viewed" not in df.columns:
        df["specifications_viewed"] = df["journey"].apply(
            lambda evts: sum(1 for e in evts if "spec" in e.lower() or "detail" in e.lower())
        )
    else:
        df["specifications_viewed"] = df["specifications_viewed"].apply(lambda v: int(_clean_numeric_val(v, default=0)))

    if "comparisons" not in df.columns:
        df["comparisons"] = df["journey"].apply(
            lambda evts: sum(1 for e in evts if "compare" in e.lower())
        )
    else:
        df["comparisons"] = df["comparisons"].apply(lambda v: int(_clean_numeric_val(v, default=0)))

    if "support_contacts" not in df.columns:
        df["support_contacts"] = df["journey"].apply(
            lambda evts: sum(1 for e in evts if "support" in e.lower() or "chat" in e.lower() or "help" in e.lower())
        )
    else:
        df["support_contacts"] = df["support_contacts"].apply(lambda v: int(_clean_numeric_val(v, default=0)))

    if "previous_orders" not in df.columns:
        df["previous_orders"] = 1
    else:
        df["previous_orders"] = df["previous_orders"].apply(lambda v: int(_clean_numeric_val(v, default=0)))

    if "discount_pct" not in df.columns:
        df["discount_pct"] = 10.0
    else:
        df["discount_pct"] = df["discount_pct"].apply(lambda v: _clean_numeric_val(v, default=0.0))

    summary = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "detected_fields": list(matched_canonical),
        "customer_id_sample": df["customer_id"].iloc[0] if len(df) > 0 else None,
        "abandonment_rate": round(float(df["abandoned"].mean() * 100), 1) if len(df) > 0 else 0.0
    }

    return True, errors, warnings, df, summary

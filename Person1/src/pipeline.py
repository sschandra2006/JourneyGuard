"""
Pipeline Module for JourneyGuard AI (Person 1)

Coordinates data generation, journey reconstruction, feature extraction, friction detection,
ML model training/prediction, single customer analysis, and final detection dataset CSV export.
"""

import json
import os
from typing import Dict, Any, Tuple
import pandas as pd

from src.data_generator import generate_synthetic_data
from src.journey import build_customer_journey, extract_customer_features
from src.friction import detect_friction
from src.ml_model import train_and_evaluate_model, predict_abandonment, FEATURE_COLUMNS


# Global in-memory cache for pipeline execution speed
_CUSTOMERS_CACHE: Dict[str, Dict[str, Any]] = {}
_EVENTS_DF_CACHE: pd.DataFrame = None
_MODEL_PIPELINE_CACHE = None


def initialize_pipeline(seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Generates 500 synthetic customers and event logs, extracts features, trains ML model.

    Returns:
        detection_df: DataFrame of processed customers.
        metrics: ML training evaluation metrics dictionary.
    """
    global _CUSTOMERS_CACHE, _EVENTS_DF_CACHE, _MODEL_PIPELINE_CACHE

    customers_df, events_df = generate_synthetic_data(seed=seed)
    _EVENTS_DF_CACHE = events_df

    # Feature engineering for all 500 customers
    feature_records = []
    _CUSTOMERS_CACHE = {}

    for _, row in customers_df.iterrows():
        customer_meta = row.to_dict()
        feats = extract_customer_features(customer_meta, events_df)
        feature_records.append(feats)
        _CUSTOMERS_CACHE[customer_meta["customer_id"]] = {
            "meta": customer_meta,
            "features": feats
        }

    features_df = pd.DataFrame(feature_records)

    # Train & evaluate ML model
    pipeline, metrics = train_and_evaluate_model(features_df, random_state=seed)
    _MODEL_PIPELINE_CACHE = pipeline

    # Run analysis & friction detection across all 500 customers
    detection_rows = []
    for _, row in features_df.iterrows():
        c_id = row["customer_id"]
        journey = row["journey"]
        
        # ML prediction
        ml_res = predict_abandonment(row.to_dict(), pipeline=pipeline)
        
        # Friction detection
        friction_type = detect_friction(row.to_dict(), journey)

        detection_row = {
            "customer_id": c_id,
            "device": row["device"],
            "customer_type": row["customer_type"],
            "cart_value": row["cart_value"],
            "journey": json.dumps(journey),
            "session_duration_sec": row["session_duration_sec"],
            "checkout_duration_sec": row["checkout_duration_sec"],
            "payment_attempts": row["payment_attempts"],
            "payment_failures": row["payment_failures"],
            "delivery_days": row["delivery_days"],
            "products_viewed": row["products_viewed"],
            "reviews_viewed": row["reviews_viewed"],
            "specifications_viewed": row["specifications_viewed"],
            "comparisons": row["comparisons"],
            "support_contacts": row["support_contacts"],
            "previous_orders": row["previous_orders"],
            "discount_pct": row["discount_pct"],
            "abandoned": row["abandoned"],
            "friction_type": friction_type,
            "abandonment_probability": ml_res["probability"],
            "risk_score": ml_res["risk_score"],
            "risk_level": ml_res["risk_level"]
        }
        detection_rows.append(detection_row)

    detection_df = pd.DataFrame(detection_rows)
    return detection_df, metrics


def analyze_customer(customer_id: str) -> Dict[str, Any]:
    """
    Analyzes a specific customer by ID returning full journey, features, friction, and ML predictions.
    """
    global _CUSTOMERS_CACHE, _EVENTS_DF_CACHE, _MODEL_PIPELINE_CACHE

    if not _CUSTOMERS_CACHE or _EVENTS_DF_CACHE is None or _MODEL_PIPELINE_CACHE is None:
        initialize_pipeline()

    if customer_id not in _CUSTOMERS_CACHE:
        raise ValueError(f"Customer ID {customer_id} not found.")

    c_info = _CUSTOMERS_CACHE[customer_id]
    feats = c_info["features"]
    journey_info = build_customer_journey(customer_id, _EVENTS_DF_CACHE)
    
    ml_res = predict_abandonment(feats, pipeline=_MODEL_PIPELINE_CACHE)
    friction_type = detect_friction(feats, journey_info["journey"])

    # Format output dictionary as required by Section 19
    features_subset = {col: feats[col] for col in FEATURE_COLUMNS}

    return {
        "customer_id": customer_id,
        "journey": journey_info["journey"],
        "features": features_subset,
        "friction_type": friction_type,
        "abandonment_probability": ml_res["probability"],
        "risk_score": ml_res["risk_score"],
        "risk_level": ml_res["risk_level"],
        "abandoned": bool(journey_info["abandoned"])
    }


def generate_final_csv(output_path: str = "data/journeyguard_500_detection_output.csv") -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Generates the dataset, runs Person-1 pipeline, and exports the final detection CSV.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    detection_df, metrics = initialize_pipeline()

    # Exact 22 column ordering check
    exact_22_columns = [
        "customer_id", "device", "customer_type", "cart_value", "journey",
        "session_duration_sec", "checkout_duration_sec", "payment_attempts",
        "payment_failures", "delivery_days", "products_viewed", "reviews_viewed",
        "specifications_viewed", "comparisons", "support_contacts", "previous_orders",
        "discount_pct", "abandoned", "friction_type", "abandonment_probability",
        "risk_score", "risk_level"
    ]
    detection_df = detection_df[exact_22_columns]
    detection_df.to_csv(output_path, index=False)

    return detection_df, metrics

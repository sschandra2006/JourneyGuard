"""
Generate Raw Input CSV Dataset for JourneyGuard AI (Raw features ONLY, NO ML/LLM outputs).
"""

import sys
import os
import json
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR / "Person1") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "Person1"))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Person1.src.data_generator import generate_synthetic_data
from Person1.src.journey import extract_customer_features

RAW_INPUT_18_COLUMNS = [
    "customer_id",
    "device",
    "customer_type",
    "cart_value",
    "journey",
    "session_duration_sec",
    "checkout_duration_sec",
    "payment_attempts",
    "payment_failures",
    "delivery_days",
    "products_viewed",
    "reviews_viewed",
    "specifications_viewed",
    "comparisons",
    "support_contacts",
    "previous_orders",
    "discount_pct",
    "abandoned"
]

def main():
    target_path = ROOT_DIR / "customer_journey_raw_500.csv"
    print(f"Generating RAW input customer dataset at: {target_path}...")

    customers_df, events_df = generate_synthetic_data(seed=42)
    feature_records = []

    for _, row in customers_df.iterrows():
        customer_meta = row.to_dict()
        feats = extract_customer_features(customer_meta, events_df)
        
        # Format journey as JSON string
        feats["journey"] = json.dumps(feats["journey"])
        feature_records.append(feats)

    df_raw = pd.DataFrame(feature_records)
    
    # Keep strictly the 18 raw input columns required for ML
    df_raw_18 = df_raw[RAW_INPUT_18_COLUMNS]
    
    df_raw_18.to_csv(target_path, index=False)

    print(f"[SUCCESS] Generated {len(df_raw_18)} raw customer rows with {len(df_raw_18.columns)} input columns.")
    print("Raw Input Columns (NO ML or LLM outputs):")
    for col in df_raw_18.columns:
        print(f" - {col}")

if __name__ == "__main__":
    main()

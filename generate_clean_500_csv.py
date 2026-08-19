"""
Generate Sample 500 Customer Journey CSV File for JourneyGuard AI.
"""

import sys
import os
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR / "Person1") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "Person1"))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Person1.src.pipeline import generate_final_csv

def main():
    target_path = ROOT_DIR / "customer_journey_sample_500.csv"
    print(f"Generating 500-customer sample dataset at: {target_path}...")
    
    # Generate final detection output dataset
    df, metrics = generate_final_csv(output_path=str(target_path))
    
    print(f"[SUCCESS] Generated {len(df)} customer rows with {len(df.columns)} columns.")
    print("Columns:", list(df.columns))
    print(f"Sample file created at: {target_path}")

if __name__ == "__main__":
    main()

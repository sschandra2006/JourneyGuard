"""
Main execution script for JourneyGuard AI - Person 1 Pipeline.

Runs synthetic data generation, feature engineering, model training, evaluation,
customer analysis demo (for test customer C1024), and final CSV export.
"""

import json
from src.pipeline import generate_final_csv, analyze_customer


def main():
    print("=" * 70)
    print("JOURNEYGUARD AI - PERSON 1 PIPELINE EXECUTION")
    print("=" * 70)

    output_csv = "data/journeyguard_500_detection_output.csv"
    print(f"[1/4] Running pipeline & generating output dataset: '{output_csv}'...")
    
    detection_df, metrics = generate_final_csv(output_csv)

    print("\n[2/4] ML MODEL EVALUATION METRICS:")
    print("-" * 40)
    for k, v in metrics.items():
        print(f"  - {k.capitalize():<12}: {v}")

    abandonment_count = int(detection_df["abandoned"].sum())
    total_customers = len(detection_df)
    abandonment_rate = (abandonment_count / total_customers) * 100

    print("\n[3/4] DATASET STATISTICS:")
    print("-" * 40)
    print(f"  - Total Customers      : {total_customers}")
    print(f"  - Abandoned Customers  : {abandonment_count} ({abandonment_rate:.1f}%)")
    print(f"  - Friction Distribution:")
    friction_counts = detection_df["friction_type"].value_counts()
    for ftype, count in friction_counts.items():
        pct = (count / total_customers) * 100
        print(f"      * {ftype:<20}: {count} ({pct:.1f}%)")

    print("\n[4/4] DEMO ANALYSIS FOR TEST CUSTOMER C1024:")
    print("-" * 40)
    c1024_res = analyze_customer("C1024")
    print(json.dumps(c1024_res, indent=2))

    print("\n" + "=" * 70)
    print(f"SUCCESS: Person 1 dataset exported to '{output_csv}'.")
    print("Person 2 can now consume this dataset for Gemini enrichment.")
    print("=" * 70)


if __name__ == "__main__":
    main()

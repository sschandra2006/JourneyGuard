"""
CSV processor for JourneyGuard AI: validates Person 1 detection output, runs Gemini/Fallback analysis,
and produces 28-column enriched dataset.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import pandas as pd

from .schemas import FrictionType, RiskLevel
from .gemini_service import analyze_customer_with_gemini, GeminiServiceError
from .fallback import generate_fallback_analysis

EXPECTED_INPUT_COLUMNS = [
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
    "abandoned",
    "friction_type",
    "abandonment_probability",
    "risk_score",
    "risk_level",
]

FINAL_28_COLUMNS = [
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
    "abandoned",
    "friction_type",
    "abandonment_probability",
    "risk_score",
    "risk_level",
    "ai_confidence",
    "root_cause",
    "evidence",
    "recommended_action",
    "action_reason",
    "recovery_priority",
]

NUMERIC_COLUMNS = [
    "cart_value",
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
    "abandonment_probability",
    "risk_score",
]

ALLOWED_FRICTION_TYPES = {f.value for f in FrictionType}
ALLOWED_RISK_LEVELS = {r.value for r in RiskLevel}


def validate_input_dataframe(df: pd.DataFrame) -> None:
    """
    Validates input DataFrame against all required Person 1 constraints.
    Raises ValueError with detailed contextual diagnostic if validation fails.
    """
    # 1. Column presence check
    missing_cols = set(EXPECTED_INPUT_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Input CSV is missing required columns: {sorted(list(missing_cols))}")

    if len(df) == 0:
        raise ValueError("Input CSV file contains no data rows.")

    # 2. customer_id non-empty and unique check
    if df["customer_id"].isnull().any() or (df["customer_id"].astype(str).str.strip() == "").any():
        raise ValueError("Validation Error: Found empty or null customer_id values.")

    duplicate_ids = df["customer_id"][df["customer_id"].duplicated()].tolist()
    if duplicate_ids:
        raise ValueError(f"Validation Error: Found duplicate customer_id values: {duplicate_ids[:5]}")

    # 3. Journey non-empty check
    if df["journey"].isnull().any() or (df["journey"].astype(str).str.strip() == "").any():
        raise ValueError("Validation Error: Found empty or null journey values.")

    # 4. Numeric metric validation
    for col in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            # Try parsing to detect non-numeric strings
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.isnull().any():
                invalid_rows = df[converted.isnull()][col].tolist()
                raise ValueError(f"Validation Error: Non-numeric values found in column '{col}': {invalid_rows[:5]}")

    # 5. Range checks: risk_score [0, 100], abandonment_probability [0.0, 1.0]
    invalid_risk = df[(df["risk_score"] < 0) | (df["risk_score"] > 100)]
    if not invalid_risk.empty:
        invalid_vals = invalid_risk[["customer_id", "risk_score"]].to_dict(orient="records")
        raise ValueError(f"Validation Error: risk_score must be between 0 and 100. Violations: {invalid_vals[:5]}")

    invalid_prob = df[(df["abandonment_probability"] < 0.0) | (df["abandonment_probability"] > 1.0)]
    if not invalid_prob.empty:
        invalid_vals = invalid_prob[["customer_id", "abandonment_probability"]].to_dict(orient="records")
        raise ValueError(f"Validation Error: abandonment_probability must be between 0.0 and 1.0. Violations: {invalid_vals[:5]}")

    # 6. Enum validation
    invalid_frictions = df[~df["friction_type"].astype(str).str.upper().isin(ALLOWED_FRICTION_TYPES)]
    if not invalid_frictions.empty:
        invalid_vals = invalid_frictions["friction_type"].unique().tolist()
        raise ValueError(f"Validation Error: Invalid friction_type value(s): {invalid_vals}. Allowed: {sorted(list(ALLOWED_FRICTION_TYPES))}")

    invalid_risks = df[~df["risk_level"].astype(str).str.upper().isin(ALLOWED_RISK_LEVELS)]
    if not invalid_risks.empty:
        invalid_vals = invalid_risks["risk_level"].unique().tolist()
        raise ValueError(f"Validation Error: Invalid risk_level value(s): {invalid_vals}. Allowed: {sorted(list(ALLOWED_RISK_LEVELS))}")


def prepare_compact_customer_input(row: pd.Series) -> Dict[str, Any]:
    """
    Transforms a raw CSV row into a clean, compact LLM input payload.
    """
    return {
        "customer_id": str(row["customer_id"]),
        "device": str(row["device"]),
        "customer_type": str(row["customer_type"]),
        "cart_value": float(row["cart_value"]),
        "journey": str(row["journey"]),
        "session_duration_sec": int(row["session_duration_sec"]),
        "checkout_duration_sec": int(row["checkout_duration_sec"]),
        "payment_attempts": int(row["payment_attempts"]),
        "payment_failures": int(row["payment_failures"]),
        "delivery_days": int(row["delivery_days"]),
        "products_viewed": int(row["products_viewed"]),
        "reviews_viewed": int(row["reviews_viewed"]),
        "specifications_viewed": int(row["specifications_viewed"]),
        "comparisons": int(row["comparisons"]),
        "support_contacts": int(row["support_contacts"]),
        "previous_orders": int(row["previous_orders"]),
        "discount_pct": float(row["discount_pct"]),
        "abandoned": bool(row["abandoned"]),
        "friction_type": str(row["friction_type"]).upper(),
        "abandonment_probability": float(row["abandonment_probability"]),
        "risk_score": float(row["risk_score"]),
        "risk_level": str(row["risk_level"]).upper(),
    }


def process_detection_csv(input_path: str, output_path: str = "data/journeyguard_500_ml_gemini_final.csv") -> Dict[str, Any]:
    """
    Processes Person 1 CSV file through Gemini/Fallback Intelligence Layer.
    Saves final 28-column enriched dataset and returns detailed run summary.
    """
    inp_file = Path(input_path)
    if not inp_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(inp_file)

    # 1. Validate dataset
    validate_input_dataframe(df)

    gemini_count = 0
    fallback_count = 0
    total_confidence = 0.0

    friction_dist: Dict[str, int] = {}
    action_dist: Dict[str, int] = {}
    priority_dist: Dict[str, int] = {}

    enriched_rows = []

    # Process each row
    for index, row in df.iterrows():
        compact_input = prepare_compact_customer_input(row)

        # Track input friction distribution
        f_type = compact_input["friction_type"]
        friction_dist[f_type] = friction_dist.get(f_type, 0) + 1

        # Attempt Gemini analysis with Fallback recovery
        is_fallback = False
        try:
            analysis = analyze_customer_with_gemini(compact_input)
            gemini_count += 1
        except (GeminiServiceError, Exception):
            analysis = generate_fallback_analysis(compact_input)
            fallback_count += 1
            is_fallback = True

        total_confidence += float(analysis.ai_confidence)

        act_val = analysis.recommended_action.value
        action_dist[act_val] = action_dist.get(act_val, 0) + 1

        prio_val = analysis.recovery_priority.value
        priority_dist[prio_val] = priority_dist.get(prio_val, 0) + 1

        # Construct enriched row preserving Person 1's friction_type
        row_dict = row.to_dict()
        row_dict["ai_confidence"] = float(analysis.ai_confidence)
        row_dict["root_cause"] = str(analysis.root_cause)
        row_dict["evidence"] = json.dumps(analysis.evidence)  # Serialized as JSON array string
        row_dict["recommended_action"] = act_val
        row_dict["action_reason"] = str(analysis.action_reason)
        row_dict["recovery_priority"] = prio_val

        enriched_rows.append(row_dict)

    enriched_df = pd.DataFrame(enriched_rows)

    # Enforce exact 28 columns in specified order
    final_df = enriched_df[FINAL_28_COLUMNS]

    # Save to output path
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(out_file, index=False)

    total_customers = len(df)
    avg_confidence = round(total_confidence / total_customers, 4) if total_customers > 0 else 0.0

    return {
        "total_customers": total_customers,
        "successful_gemini_responses": gemini_count,
        "fallback_responses": fallback_count,
        "average_ai_confidence": avg_confidence,
        "person_1_friction_distribution": friction_dist,
        "recommended_action_distribution": action_dist,
        "priority_distribution": priority_dist,
    }

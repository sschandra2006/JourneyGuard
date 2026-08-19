"""
Central Pipeline Orchestrator for JourneyGuard AI.

Executes the single canonical analysis pipeline:
CSV Upload -> Normalization -> Person 1 ML & Friction -> Person 2 Gemini Root Cause -> Person 3 Recovery -> Analytics Engine -> Dashboard Payload.
"""

import sys
import os
import json
import time
import math
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np
from pathlib import Path

# Ensure team directories are on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "Person1") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "Person1"))
if str(ROOT_DIR / "Person2") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "Person2"))
if str(ROOT_DIR / "person3") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "person3"))

# Import normalization & analytics
from backend.normalization import normalize_and_validate_csv
from backend.analytics import compute_dashboard_analytics

# Import Person 1 modules
try:
    from Person1.src.ml_model import load_model, train_and_evaluate_model, predict_abandonment, FEATURE_COLUMNS
    from Person1.src.friction import detect_friction
except ImportError:
    from src.ml_model import load_model, train_and_evaluate_model, predict_abandonment, FEATURE_COLUMNS
    from src.friction import detect_friction

# Import Person 2 modules
try:
    from Person2.ai.gemini_service import (
        analyze_customer_with_gemini,
        generate_executive_insights_with_gemini,
        GeminiServiceError
    )
    from Person2.ai.fallback import generate_fallback_analysis
    from Person2.ai.csv_processor import prepare_compact_customer_input
except ImportError:
    from ai.gemini_service import (
        analyze_customer_with_gemini,
        generate_executive_insights_with_gemini,
        GeminiServiceError
    )
    from ai.fallback import generate_fallback_analysis
    from ai.csv_processor import prepare_compact_customer_input

# Import Person 3 recovery engine
try:
    from person3.recovery_pipeline import RecoveryEnginePipeline
except ImportError:
    from recovery_pipeline import RecoveryEnginePipeline


def execute_full_pipeline(
    df_raw: pd.DataFrame,
    progress_callback=None
) -> Tuple[bool, List[str], List[str], Dict[str, Any], pd.DataFrame]:
    """
    Executes the unified 5-stage JourneyGuard analysis pipeline.

    Args:
        df_raw: Raw DataFrame loaded from uploaded CSV.
        progress_callback: Optional callable(step_name, percent_complete, details)

    Returns:
        (success, errors, warnings, dashboard_result_dict, enriched_dataframe)
    """
    def _notify(step: str, pct: int, msg: str = ""):
        if progress_callback:
            progress_callback(step, pct, msg)

    _notify("CSV Validation & Schema Normalization", 10, "Validating CSV fields and standardizing column schema...")
    is_valid, errors, warnings, df, summary = normalize_and_validate_csv(df_raw)

    if not is_valid or df.empty:
        return False, errors, warnings, {}, pd.DataFrame()

    total_customers = len(df)
    _notify("ML Abandonment Risk Prediction", 30, f"Running scikit-learn LogisticRegression model on {total_customers} customers...")

    # Load or train Person 1 ML model
    model_pipeline = None
    try:
        model_pipeline = load_model()
    except Exception:
        # If model artifact missing, train dynamically on canonical 500-sample or current df
        from Person1.src.pipeline import initialize_pipeline
        _, _ = initialize_pipeline()
        try:
            model_pipeline = load_model()
        except Exception:
            # Fallback: train on current dataset if valid
            model_pipeline, _ = train_and_evaluate_model(df)

    # 1. PERSON 1: ML Abandonment & Friction Detection
    detection_rows = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        journey_events = row["journey"] if isinstance(row["journey"], list) else json.loads(row.get("journey_json", "[]"))
        
        # Predict probability & risk score
        ml_res = predict_abandonment(row_dict, pipeline=model_pipeline)
        
        # Friction detection
        friction_type = detect_friction(row_dict, journey_events)

        row_dict["friction_type"] = friction_type
        row_dict["abandonment_probability"] = ml_res["probability"]
        row_dict["risk_score"] = ml_res["risk_score"]
        row_dict["risk_level"] = ml_res["risk_level"]
        detection_rows.append(row_dict)

    df_p1 = pd.DataFrame(detection_rows)

    _notify("Gemini AI Root-Cause Analysis", 60, f"Analyzing friction patterns & generating AI root causes for {total_customers} customers...")

    # 2. PERSON 2: Hybrid AI Root-Cause Engine (Selective Gemini for Top Critical + Fast Grounded Fallback)
    p2_results = []
    gemini_count = 0
    fallback_count = 0

    has_gemini_key = bool(os.getenv("GEMINI_API_KEY") and len(os.getenv("GEMINI_API_KEY").strip()) > 5)

    # Identify top 3 highest-value critical customers for real Gemini LLM analysis if API key is active
    gemini_target_ids = set()
    if has_gemini_key and len(df_p1) > 0:
        crit_mask = df_p1["risk_level"] == "CRITICAL"
        crit_df = df_p1[crit_mask]
        if len(crit_df) > 0:
            top_crit = crit_df.sort_values(by=["cart_value", "risk_score"], ascending=False).head(3)
            gemini_target_ids = set(top_crit["customer_id"].astype(str).tolist())
        else:
            top_high = df_p1.sort_values(by=["cart_value", "risk_score"], ascending=False).head(3)
            gemini_target_ids = set(top_high["customer_id"].astype(str).tolist())

    for idx, row in df_p1.iterrows():
        compact_input = prepare_compact_customer_input(row)
        cid = str(compact_input.get("customer_id"))

        analysis = None
        if cid in gemini_target_ids:
            try:
                analysis = analyze_customer_with_gemini(compact_input)
                gemini_count += 1
            except Exception as gem_err:
                print(f"[Gemini Customer Analysis Fallback for {cid}]: {gem_err}")
                analysis = generate_fallback_analysis(compact_input)
                fallback_count += 1
        else:
            analysis = generate_fallback_analysis(compact_input)
            fallback_count += 1

        row_dict = row.to_dict()
        row_dict["ai_confidence"] = float(analysis.ai_confidence)
        row_dict["root_cause"] = str(analysis.root_cause)
        
        if isinstance(analysis.evidence, list):
            row_dict["evidence"] = analysis.evidence
        else:
            row_dict["evidence"] = [str(analysis.evidence)]
            
        row_dict["recommended_action"] = analysis.recommended_action.value
        row_dict["action_reason"] = str(analysis.action_reason)
        row_dict["recovery_priority"] = analysis.recovery_priority.value
        p2_results.append(row_dict)

    df_p2 = pd.DataFrame(p2_results)

    _notify("Recovery Recommendation Engine", 80, "Evaluating Person 3 recovery strategies & outcome models...")

    # 3. PERSON 3: Recovery Strategy Pipeline
    recovery_engine = RecoveryEnginePipeline()
    p3_results = []

    for idx, row in df_p2.iterrows():
        row_s = pd.Series(row)
        # Evaluate row with recovery engine
        possible_rec, reason, prio = recovery_engine.evaluate_row(row_s)
        
        row_dict = row.to_dict()
        row_dict["possible_recovery_method"] = possible_rec
        row_dict["reason"] = reason
        # Keep recommended_action as canonical, update if empty
        if not row_dict.get("recommended_action") or row_dict["recommended_action"] == "NO_ACTION":
            row_dict["recommended_action"] = possible_rec
            row_dict["action_reason"] = reason
        p3_results.append(row_dict)

    df_final = pd.DataFrame(p3_results)

    _notify("Building Executive Dashboard", 95, "Calculating KPIs, funnel drop-offs, and revenue opportunity analytics...")
    analytics = compute_dashboard_analytics(df_final)

    # 4. Generate Live Gemini Executive Insights if API key is active
    if has_gemini_key:
        try:
            exec_insights = generate_executive_insights_with_gemini(analytics)
            if exec_insights:
                gemini_count += 1
                analytics["gemini_executive_insights"] = exec_insights.model_dump()
                # Prepend AI Executive summary to business insights list
                ai_insights_list = [
                    f"**Executive Briefing**: {exec_insights.summary}",
                ]
                for finding in exec_insights.key_findings:
                    ai_insights_list.append(f"**Key Finding**: {finding}")
                for rec in exec_insights.strategic_recommendations:
                    ai_insights_list.append(f"**Action Item**: {rec}")
                ai_insights_list.append(f"**Revenue Impact**: {exec_insights.estimated_revenue_impact}")
                analytics["business_insights"] = ai_insights_list
        except Exception as e:
            print(f"[Gemini Executive Insights Generation Error]: {e}")

    # Clean NaN values for JSON compliance
    for col in df_final.columns:
        if pd.api.types.is_numeric_dtype(df_final[col]):
            df_final[col] = df_final[col].fillna(0.0)
        else:
            df_final[col] = df_final[col].fillna("")

    # Convert records safely, replacing any remaining NaN or Inf with standard Python defaults
    records = df_final.to_dict(orient="records")
    clean_records = []
    for row in records:
        clean_row = {}
        for k, v in row.items():
            if isinstance(v, float) and (pd.isna(v) or np.isinf(v)):
                clean_row[k] = 0.0
            else:
                clean_row[k] = v
        clean_records.append(clean_row)

    dashboard_result = {
        "summary": summary,
        "analytics": analytics,
        "gemini_status": {
            "gemini_enabled": has_gemini_key,
            "gemini_calls": gemini_count,
            "fallback_calls": fallback_count,
            "used_fallback": fallback_count > 0
        },
        "customer_count": len(df_final),
        "customers": clean_records
    }

    return True, errors, warnings, dashboard_result, df_final



"""
Unit test suite for JourneyGuard AI Intelligence Layer (Person 2 Package).
Uses pytest and mocked Gemini API calls.
"""

import json
import pytest
import pandas as pd
from unittest.mock import patch
from pathlib import Path

from ai.schemas import (
    GeminiAnalysis,
    FrictionType,
    RecommendedAction,
    PriorityLevel,
    RiskLevel,
)
from ai.fallback import generate_fallback_analysis
from ai.gemini_service import analyze_customer_with_gemini, GeminiServiceError
from ai.csv_processor import (
    validate_input_dataframe,
    prepare_compact_customer_input,
    process_detection_csv,
    FINAL_28_COLUMNS,
)


@pytest.fixture
def sample_customer_payment():
    return {
        "customer_id": "CUST_TEST_PAYMENT",
        "device": "Mobile",
        "customer_type": "NEW",
        "cart_value": 150.0,
        "journey": "Home > Cart > Payment",
        "session_duration_sec": 300,
        "checkout_duration_sec": 120,
        "payment_attempts": 3,
        "payment_failures": 2,
        "delivery_days": 3,
        "products_viewed": 4,
        "reviews_viewed": 1,
        "specifications_viewed": 1,
        "comparisons": 0,
        "support_contacts": 0,
        "previous_orders": 0,
        "discount_pct": 0.0,
        "abandoned": True,
        "friction_type": "PAYMENT",
        "abandonment_probability": 0.85,
        "risk_score": 85.0,
        "risk_level": "CRITICAL",
    }


@pytest.fixture
def sample_customer_success():
    return {
        "customer_id": "CUST_TEST_SUCCESS",
        "device": "Desktop",
        "customer_type": "RETURNING",
        "cart_value": 85.0,
        "journey": "Home > Product > Cart > Checkout > Confirmation",
        "session_duration_sec": 150,
        "checkout_duration_sec": 30,
        "payment_attempts": 1,
        "payment_failures": 0,
        "delivery_days": 2,
        "products_viewed": 2,
        "reviews_viewed": 0,
        "specifications_viewed": 0,
        "comparisons": 0,
        "support_contacts": 0,
        "previous_orders": 5,
        "discount_pct": 5.0,
        "abandoned": False,
        "friction_type": "NONE",
        "abandonment_probability": 0.05,
        "risk_score": 5.0,
        "risk_level": "LOW",
    }


# 1. Test Input Validation Failures
def test_validation_missing_file():
    with pytest.raises(FileNotFoundError):
        process_detection_csv("non_existent_file.csv")


def test_validation_duplicate_ids(sample_customer_payment):
    df = pd.DataFrame([sample_customer_payment, sample_customer_payment])
    with pytest.raises(ValueError, match="duplicate customer_id"):
        validate_input_dataframe(df)


def test_validation_invalid_risk_score(sample_customer_payment):
    bad_cust = sample_customer_payment.copy()
    bad_cust["customer_id"] = "CUST_BAD_RISK"
    bad_cust["risk_score"] = 150.0  # Invalid > 100
    df = pd.DataFrame([bad_cust])
    with pytest.raises(ValueError, match="risk_score must be between 0 and 100"):
        validate_input_dataframe(df)


def test_validation_invalid_friction_enum(sample_customer_payment):
    bad_cust = sample_customer_payment.copy()
    bad_cust["customer_id"] = "CUST_BAD_FRICTION"
    bad_cust["friction_type"] = "INVALID_FRICTION_TYPE"
    df = pd.DataFrame([bad_cust])
    with pytest.raises(ValueError, match="Invalid friction_type"):
        validate_input_dataframe(df)


# 2. Test Compact Input Preparation
def test_compact_input_preparation(sample_customer_payment):
    row = pd.Series(sample_customer_payment)
    compact = prepare_compact_customer_input(row)
    assert compact["customer_id"] == "CUST_TEST_PAYMENT"
    assert compact["payment_failures"] == 2
    assert isinstance(compact["abandoned"], bool)
    assert isinstance(compact["cart_value"], float)


# 3. Test Pydantic Schema Constraints
def test_schema_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        GeminiAnalysis(
            friction_type=FrictionType.PAYMENT,
            ai_confidence=1.5,  # Invalid > 1.0
            root_cause="Payment gateway error",
            evidence=["2 payment failures"],
            recommended_action=RecommendedAction.ALTERNATIVE_PAYMENT,
            action_reason="Use alternative payment method",
            recovery_priority=PriorityLevel.HIGH,
        )


def test_schema_rejects_invalid_enum():
    with pytest.raises(ValueError):
        GeminiAnalysis(
            friction_type="UNKNOWN_FRICTION",  # Invalid enum
            ai_confidence=0.8,
            root_cause="Test error",
            evidence=[],
            recommended_action=RecommendedAction.NO_ACTION,
            action_reason="Test reason",
            recovery_priority=PriorityLevel.LOW,
        )


# 4. Test Scenario Cases (Fallback Logic Verification)
def test_payment_case_scenario(sample_customer_payment):
    res = generate_fallback_analysis(sample_customer_payment)
    assert res.recommended_action == RecommendedAction.ALTERNATIVE_PAYMENT
    assert res.recovery_priority == PriorityLevel.CRITICAL
    assert res.ai_confidence == 0.70


def test_delivery_case_scenario(sample_customer_payment):
    cust = sample_customer_payment.copy()
    cust["friction_type"] = "DELIVERY"
    cust["delivery_days"] = 9
    res = generate_fallback_analysis(cust)
    assert res.recommended_action == RecommendedAction.FASTER_DELIVERY


def test_product_information_case_scenario(sample_customer_payment):
    cust = sample_customer_payment.copy()
    cust["friction_type"] = "PRODUCT_INFORMATION"
    cust["specifications_viewed"] = 5
    res = generate_fallback_analysis(cust)
    assert res.recommended_action == RecommendedAction.PRODUCT_EXPLANATION


def test_price_case_scenario(sample_customer_payment):
    cust = sample_customer_payment.copy()
    cust["friction_type"] = "PRICE"
    res = generate_fallback_analysis(cust)
    assert res.recommended_action == RecommendedAction.COUPON


# 5. Test Successful Journey Returns NONE / NO_ACTION / LOW
def test_successful_journey_scenario(sample_customer_success):
    res = generate_fallback_analysis(sample_customer_success)
    assert res.friction_type == FrictionType.NONE
    assert res.recommended_action == RecommendedAction.NO_ACTION
    assert res.recovery_priority == PriorityLevel.LOW
    assert res.ai_confidence == 0.90


# 6. Test Gemini Failure Graceful Fallback
@patch("ai.gemini_service._call_gemini_api", side_effect=Exception("API Key Invalid"))
@patch("ai.gemini_service.os.getenv", return_value="MOCK_API_KEY")
def test_gemini_failure_uses_fallback(mock_env, mock_call, sample_customer_payment, tmp_path):
    # Process single row CSV via CSV Processor
    df = pd.DataFrame([sample_customer_payment])
    inp_csv = tmp_path / "input.csv"
    out_csv = tmp_path / "output.csv"
    df.to_csv(inp_csv, index=False)

    summary = process_detection_csv(str(inp_csv), str(out_csv))
    assert summary["fallback_responses"] == 1
    assert summary["successful_gemini_responses"] == 0

    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 1
    assert out_df.iloc[0]["recommended_action"] == RecommendedAction.ALTERNATIVE_PAYMENT.value


# 7. Test End-to-End CSV Processing and Column Ordering
def test_end_to_end_csv_processing(tmp_path, sample_customer_payment, sample_customer_success):
    df = pd.DataFrame([sample_customer_payment, sample_customer_success])
    inp_csv = tmp_path / "input.csv"
    out_csv = tmp_path / "output.csv"
    df.to_csv(inp_csv, index=False)

    mock_analysis = GeminiAnalysis(
        friction_type=FrictionType.PAYMENT,
        ai_confidence=0.92,
        root_cause="Gateway timeout on card processing",
        evidence=["2 failed payment attempts"],
        recommended_action=RecommendedAction.ALTERNATIVE_PAYMENT,
        action_reason="Offer alternative card or UPI option",
        recovery_priority=PriorityLevel.HIGH,
    )

    with patch("ai.csv_processor.analyze_customer_with_gemini", return_value=mock_analysis):
        summary = process_detection_csv(str(inp_csv), str(out_csv))

    assert summary["total_customers"] == 2
    assert summary["successful_gemini_responses"] == 2

    # Verify CSV file output
    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 2
    assert list(out_df.columns) == FINAL_28_COLUMNS
    assert len(out_df.columns) == 28
    assert out_df["customer_id"].nunique() == 2

    # Verify evidence serialization format
    evidence_str = out_df.iloc[0]["evidence"]
    parsed_evidence = json.loads(evidence_str)
    assert isinstance(parsed_evidence, list)
    assert "2 failed payment attempts" in parsed_evidence

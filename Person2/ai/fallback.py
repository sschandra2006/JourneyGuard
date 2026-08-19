"""
Deterministic fallback analysis generator when Gemini service is unavailable.
"""

from typing import Dict, Any
from .schemas import (
    GeminiAnalysis,
    FrictionType,
    RecommendedAction,
    PriorityLevel,
)


def generate_fallback_analysis(customer_data: Dict[str, Any]) -> GeminiAnalysis:
    """
    Generates a safe, grounded GeminiAnalysis without making any external API calls.
    """
    raw_friction = str(customer_data.get("friction_type", "NONE")).upper()
    try:
        friction_enum = FrictionType(raw_friction)
    except ValueError:
        friction_enum = FrictionType.OTHER

    abandoned = bool(customer_data.get("abandoned", False))
    try:
        risk_score = float(customer_data.get("risk_score", 0))
    except (ValueError, TypeError):
        risk_score = 0.0

    try:
        abandonment_prob = float(customer_data.get("abandonment_probability", 0))
    except (ValueError, TypeError):
        abandonment_prob = 0.0

    # Build grounded evidence array from supplied signals
    evidence = []
    
    session_sec = customer_data.get("session_duration_sec", 0)
    checkout_sec = customer_data.get("checkout_duration_sec", 0)
    attempts = customer_data.get("payment_attempts", 0)
    failures = customer_data.get("payment_failures", 0)
    delivery_days = customer_data.get("delivery_days", 0)
    specs = customer_data.get("specifications_viewed", 0)
    reviews = customer_data.get("reviews_viewed", 0)
    contacts = customer_data.get("support_contacts", 0)

    if failures > 0:
        evidence.append(f"Recorded {failures} payment failure(s) out of {attempts} attempt(s).")
    if checkout_sec > 180:
        evidence.append(f"Extended checkout duration of {checkout_sec} seconds observed.")
    if delivery_days > 5:
        evidence.append(f"Estimated delivery time is {delivery_days} days.")
    if specs > 2 or reviews > 3:
        evidence.append(f"High product information seeking ({specs} specs, {reviews} reviews viewed).")
    if contacts > 0:
        evidence.append(f"Customer made {contacts} support contact attempt(s).")

    if not evidence:
        evidence.append(f"Observed session duration {session_sec}s with friction signal {friction_enum.value}.")

    # Map friction to action based on specification rules
    if friction_enum == FrictionType.NONE or not abandoned:
        action = RecommendedAction.NO_ACTION
        confidence = 0.90
        priority = PriorityLevel.LOW
        root_cause = "No active customer journey friction detected."
        action_reason = "Customer journey completed successfully or exhibits no risk indicators."
    else:
        confidence = 0.70
        
        # Action mapping
        if friction_enum == FrictionType.PAYMENT:
            action = RecommendedAction.ALTERNATIVE_PAYMENT
            root_cause = f"Payment processing friction indicated by {failures} failure(s)."
            action_reason = "Provide alternative payment methods or gateway options."
        elif friction_enum == FrictionType.DELIVERY:
            action = RecommendedAction.FASTER_DELIVERY
            root_cause = f"Delivery timeline friction with estimated delivery in {delivery_days} days."
            action_reason = "Offer expedited shipping options or delivery incentives."
        elif friction_enum == FrictionType.PRODUCT_INFORMATION:
            action = RecommendedAction.PRODUCT_EXPLANATION
            root_cause = f"Product information seeking friction ({specs} spec views, {reviews} review views)."
            action_reason = "Provide clear product specifications and simplified comparison guides."
        elif friction_enum == FrictionType.PRICE:
            action = RecommendedAction.COUPON
            root_cause = "Price sensitivity or discount mismatch friction detected."
            action_reason = "Offer targeted discount voucher or promotional incentive."
        elif friction_enum in (FrictionType.CHECKOUT, FrictionType.TECHNICAL):
            action = RecommendedAction.SIMPLIFIED_CHECKOUT
            root_cause = f"Checkout or technical friction during checkout flow ({checkout_sec}s spent)."
            action_reason = "Simplify checkout steps and resolve technical hurdles."
        elif friction_enum == FrictionType.SUPPORT:
            action = RecommendedAction.HUMAN_SUPPORT
            root_cause = f"Customer support friction with {contacts} support contacts."
            action_reason = "Connect customer directly with customer support representative."
        else:
            action = RecommendedAction.HUMAN_SUPPORT
            root_cause = f"Unclassified or general friction signal ({friction_enum.value})."
            action_reason = "Engage proactive support team for personalized assistance."

        # Priority derivation
        if risk_score >= 80 or abandonment_prob >= 0.8:
            priority = PriorityLevel.CRITICAL
        elif risk_score >= 60 or abandonment_prob >= 0.6:
            priority = PriorityLevel.HIGH
        elif risk_score >= 35 or abandonment_prob >= 0.35:
            priority = PriorityLevel.MEDIUM
        else:
            priority = PriorityLevel.LOW

    return GeminiAnalysis(
        friction_type=friction_enum,
        ai_confidence=confidence,
        root_cause=root_cause,
        evidence=evidence,
        recommended_action=action,
        action_reason=action_reason,
        recovery_priority=priority,
    )

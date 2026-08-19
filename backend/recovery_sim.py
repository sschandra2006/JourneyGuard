"""
Recovery Simulation Engine for JourneyGuard AI.

Simulates customer recovery outcomes when recommended actions are applied.
Calculates Before vs. After Risk Scores, Recovery Status, and Revenue Recovered.
"""

from typing import Dict, Any


RECOVERY_EFFECTIVENESS = {
    "ALTERNATIVE_PAYMENT": 0.80,   # Reduces risk by 80%
    "PAYMENT_RETRY": 0.65,         # Reduces risk by 65%
    "FASTER_DELIVERY": 0.70,       # Reduces risk by 70%
    "ALTERNATIVE_PRODUCT": 0.60,   # Reduces risk by 60%
    "COUPON": 0.75,                # Reduces risk by 75%
    "PRODUCT_EXPLANATION": 0.65,   # Reduces risk by 65%
    "SIMPLIFIED_CHECKOUT": 0.75,   # Reduces risk by 75%
    "HUMAN_SUPPORT": 0.85,         # Reduces risk by 85%
    "VIP_SUPPORT_OUTREACH": 0.85,  # Reduces risk by 85%
    "CART_REMINDER": 0.50,         # Reduces risk by 50%
    "NO_ACTION": 0.0,
}


def simulate_customer_recovery(customer_row: Dict[str, Any], selected_action: str = None) -> Dict[str, Any]:
    """
    Simulates the impact of applying a recovery action to a high-risk customer.

    Args:
        customer_row: Dict containing customer analysis data.
        selected_action: Optional override for the recommended action.

    Returns:
        Dict: Simulated Before & After risk, revenue recovered, and status.
    """
    action = selected_action or customer_row.get("recommended_action") or customer_row.get("possible_recovery_method", "NO_ACTION")
    action = str(action).upper().strip()

    orig_prob = float(customer_row.get("abandonment_probability", 0.85))
    orig_risk_score = int(customer_row.get("risk_score", round(orig_prob * 100)))
    cart_val = float(customer_row.get("cart_value", 0.0))

    reduction_factor = RECOVERY_EFFECTIVENESS.get(action, 0.60)

    # Calculate post-recovery risk
    after_prob = round(max(orig_prob * (1.0 - reduction_factor), 0.05), 4)
    after_risk_score = int(round(after_prob * 100))

    # Revenue recovered calculation
    revenue_recovered = round(cart_val * reduction_factor, 2)

    # After Risk Level
    if after_risk_score <= 30:
        after_risk_level = "LOW"
    elif after_risk_score <= 60:
        after_risk_level = "MEDIUM"
    elif after_risk_score <= 80:
        after_risk_level = "HIGH"
    else:
        after_risk_level = "CRITICAL"

    return {
        "customer_id": customer_row.get("customer_id"),
        "applied_action": action,
        "is_simulated": True,
        "label": "Simulated Result",
        "before": {
            "abandonment_probability": orig_prob,
            "risk_score": orig_risk_score,
            "risk_level": customer_row.get("risk_level", "HIGH"),
        },
        "after": {
            "abandonment_probability": after_prob,
            "risk_score": after_risk_score,
            "risk_level": after_risk_level,
        },
        "status": "RECOVERED" if after_risk_score <= 30 else "PARTIALLY RECOVERED",
        "revenue_opportunity": cart_val,
        "revenue_recovered": revenue_recovered,
    }

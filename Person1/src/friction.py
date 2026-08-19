"""
Friction Detection Engine Module for JourneyGuard AI (Person 1)

Categorizes customer friction into supported categories based on behavioral features and event logs:
- PAYMENT
- DELIVERY
- CHECKOUT
- PRODUCT_INFORMATION
- PRICE
- SUPPORT
- OTHER
- NONE
"""

from typing import Dict, List, Any


def detect_friction(customer_features: Dict[str, Any], journey: List[str]) -> str:
    """
    Detects the primary friction type for a customer journey.

    Args:
        customer_features: Dictionary containing extracted customer features.
        journey: List of chronological event strings.

    Returns:
        Friction type string (PAYMENT, DELIVERY, CHECKOUT, PRODUCT_INFORMATION, PRICE, SUPPORT, OTHER, NONE).
    """
    abandoned = customer_features.get("abandoned", 1)
    
    # If customer completed purchase, friction is NONE
    if not abandoned or customer_features.get("abandoned") is False or abandoned == 0:
        return "NONE"

    payment_failures = customer_features.get("payment_failures", 0)
    delivery_days = customer_features.get("delivery_days", 0)
    checkout_duration_sec = customer_features.get("checkout_duration_sec", 0)
    reviews_viewed = customer_features.get("reviews_viewed", 0)
    specifications_viewed = customer_features.get("specifications_viewed", 0)
    comparisons = customer_features.get("comparisons", 0)
    support_contacts = customer_features.get("support_contacts", 0)

    # 1. PAYMENT FRICTION
    # payment_failures >= 2 OR payment_failed followed by retry/exit
    if payment_failures >= 2 or (payment_failures >= 1 and ("payment_retry" in journey or "exit" in journey)):
        return "PAYMENT"

    # 2. DELIVERY FRICTION
    # delivery_days >= 7 AND customer viewed delivery information AND exited without purchase
    if delivery_days >= 7 and "delivery_view" in journey:
        return "DELIVERY"

    # 3. CHECKOUT FRICTION
    # checkout_duration significantly above normal (e.g., >= 240s) AND exit
    if "checkout_start" in journey and checkout_duration_sec >= 240:
        return "CHECKOUT"

    # 4. PRODUCT_INFORMATION FRICTION
    # high review activity OR high spec activity OR repeated comparison activity
    if reviews_viewed >= 2 or specifications_viewed >= 2 or comparisons >= 2:
        return "PRODUCT_INFORMATION"

    # 5. PRICE FRICTION
    # coupon_view OR price_compare followed by exit
    if "coupon_view" in journey or "price_compare" in journey:
        return "PRICE"

    # 6. SUPPORT FRICTION
    # support_contacts >= 2 AND exit
    if support_contacts >= 2:
        return "SUPPORT"

    # 7. OTHER FRICTION
    # Exited without purchase, but didn't trigger specific strong signals above
    return "OTHER"

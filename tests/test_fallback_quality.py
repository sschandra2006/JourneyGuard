"""Quick fallback quality test."""
import sys
sys.path.insert(0, 'Person1')
sys.path.insert(0, '.')
from Person2.ai.fallback import generate_fallback_analysis

test_cases = [
    {'customer_id': 'C1', 'friction_type': 'PAYMENT', 'payment_failures': 3, 'risk_score': 85, 'risk_level': 'CRITICAL', 'cart_value': 45000},
    {'customer_id': 'C2', 'friction_type': 'DELIVERY', 'delivery_days': 12, 'risk_score': 72, 'risk_level': 'HIGH', 'cart_value': 25000},
    {'customer_id': 'C3', 'friction_type': 'PRICE', 'comparisons': 5, 'risk_score': 65, 'risk_level': 'HIGH', 'cart_value': 15000},
    {'customer_id': 'C4', 'friction_type': 'PRODUCT_INFORMATION', 'reviews_viewed': 8, 'risk_score': 60, 'risk_level': 'MEDIUM', 'cart_value': 8000},
    {'customer_id': 'C5', 'friction_type': 'CHECKOUT', 'checkout_duration_sec': 350, 'risk_score': 70, 'risk_level': 'HIGH', 'cart_value': 35000},
]
all_ok = True
for t in test_cases:
    r = generate_fallback_analysis(t)
    ok = bool(r.root_cause and r.recommended_action and r.evidence)
    print(f"[{'OK' if ok else 'FAIL'}] {t['friction_type']}: '{r.root_cause[:55]}' -> {r.recommended_action.value}")
    if not ok:
        all_ok = False

print()
print("Fallback quality:", "PASS" if all_ok else "FAIL")

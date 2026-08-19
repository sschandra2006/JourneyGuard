"""
Data Generator Module for JourneyGuard AI (Person 1)

Generates a synthetic dataset of 500 customers with realistic e-commerce customer journeys,
behavioral friction scenarios, customer profile attributes, and timestamped event logs.
"""

import random
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any
import pandas as pd


def generate_synthetic_data(seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generates synthetic customer metadata and customer event logs for 500 customers (C1001 - C1500).
    
    Returns:
        customers_df (pd.DataFrame): Customer-level metadata.
        events_df (pd.DataFrame): Event-level chronologically ordered logs.
    """
    random.seed(seed)
    
    customers: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    
    devices = ["mobile", "desktop", "tablet"]
    device_weights = [0.55, 0.35, 0.10]
    
    base_time = datetime(2026, 8, 1, 10, 0, 0)
    
    for i in range(1001, 1501):
        customer_id = f"C{i}"
        
        # Explicit test customer C1024 setup
        if customer_id == "C1024":
            device = "mobile"
            customer_type = "new"
            previous_orders = 0
            cart_value = 45000
            delivery_days = 5
            discount_pct = 10
            scenario = "payment_friction_abandon"
        else:
            device = random.choices(devices, weights=device_weights)[0]
            customer_type = random.choices(["new", "returning"], weights=[0.4, 0.6])[0]
            
            if customer_type == "new":
                previous_orders = 0
            else:
                previous_orders = random.randint(1, 15)
                
            cart_value = int(random.triangular(1500, 150000, 18000))
            discount_pct = random.choice([0, 5, 10, 15, 20, 25, 30])
            
            # Scenario selection based on approximate target distribution
            # Scenarios:
            # - success (60%)
            # - payment_friction (15% total: ~12% abandon, ~3% recover)
            # - delivery_friction (10% total: ~8% abandon, ~2% recover)
            # - product_info_friction (8% abandon)
            # - price_friction (5% abandon)
            # - checkout_friction (2% abandon)
            
            rand_val = random.random()
            if rand_val < 0.58:
                scenario = "success"
            elif rand_val < 0.73:
                # 80% abandon, 20% recover
                scenario = "payment_friction_abandon" if random.random() < 0.8 else "payment_friction_recover"
            elif rand_val < 0.83:
                scenario = "delivery_friction_abandon" if random.random() < 0.8 else "delivery_friction_recover"
            elif rand_val < 0.91:
                scenario = "product_info_friction_abandon"
            elif rand_val < 0.96:
                scenario = "price_friction_abandon"
            else:
                scenario = "checkout_friction_abandon"

            # Assign delivery days based on scenario
            if scenario.startswith("delivery_friction"):
                delivery_days = random.randint(7, 14)
            else:
                delivery_days = random.randint(1, 6)

        # Store customer profile metadata
        customer_meta = {
            "customer_id": customer_id,
            "device": device,
            "customer_type": customer_type,
            "previous_orders": previous_orders,
            "cart_value": cart_value,
            "delivery_days": delivery_days,
            "discount_pct": discount_pct,
            "scenario": scenario
        }
        customers.append(customer_meta)

        # Build events and timestamps
        c_events = build_event_sequence(customer_id, scenario, base_time + timedelta(minutes=i*3))
        events.extend(c_events)

    customers_df = pd.DataFrame(customers)
    events_df = pd.DataFrame(events)
    return customers_df, events_df


def build_event_sequence(customer_id: str, scenario: str, start_time: datetime) -> List[Dict[str, Any]]:
    """
    Generates a realistic timestamped sequence of events for a customer based on their scenario.
    """
    seq: List[Tuple[str, int]] = [] # list of (event_type, time_delta_seconds)
    
    if scenario == "C1024" or customer_id == "C1024":
        # Specific sequence for test customer C1024
        seq = [
            ("product_view", 15),
            ("add_to_cart", 30),
            ("checkout_start", 45),
            ("payment_failed", 40),
            ("payment_retry", 50),
            ("payment_failed", 40),
            ("exit", 20)
        ]
    elif scenario == "success":
        num_views = random.randint(1, 4)
        for _ in range(num_views):
            seq.append(("product_view", random.randint(15, 60)))
            if random.random() < 0.3:
                seq.append(("review_view", random.randint(20, 45)))
        seq.extend([
            ("add_to_cart", random.randint(10, 30)),
            ("checkout_start", random.randint(15, 45)),
            ("payment_attempt", random.randint(20, 60)),
            ("payment_success", random.randint(5, 15)),
            ("purchase", random.randint(5, 10))
        ])
    elif scenario == "payment_friction_abandon":
        seq.extend([
            ("product_view", random.randint(20, 60)),
            ("add_to_cart", random.randint(15, 35)),
            ("checkout_start", random.randint(20, 50)),
            ("payment_failed", random.randint(30, 70)),
            ("payment_retry", random.randint(40, 80)),
            ("payment_failed", random.randint(30, 60)),
            ("exit", random.randint(15, 45))
        ])
    elif scenario == "payment_friction_recover":
        seq.extend([
            ("product_view", random.randint(20, 60)),
            ("add_to_cart", random.randint(15, 35)),
            ("checkout_start", random.randint(20, 50)),
            ("payment_failed", random.randint(30, 70)),
            ("payment_retry", random.randint(40, 80)),
            ("payment_attempt", random.randint(30, 60)),
            ("payment_success", random.randint(5, 15)),
            ("purchase", random.randint(5, 10))
        ])
    elif scenario == "delivery_friction_abandon":
        seq.extend([
            ("product_view", random.randint(20, 60)),
            ("add_to_cart", random.randint(15, 35)),
            ("checkout_start", random.randint(20, 50)),
            ("delivery_view", random.randint(30, 90)),
            ("exit", random.randint(20, 60))
        ])
    elif scenario == "delivery_friction_recover":
        seq.extend([
            ("product_view", random.randint(20, 60)),
            ("add_to_cart", random.randint(15, 35)),
            ("checkout_start", random.randint(20, 50)),
            ("delivery_view", random.randint(30, 90)),
            ("payment_attempt", random.randint(30, 60)),
            ("payment_success", random.randint(5, 15)),
            ("purchase", random.randint(5, 10))
        ])
    elif scenario == "product_info_friction_abandon":
        seq.append(("product_view", random.randint(20, 40)))
        for _ in range(random.randint(2, 4)):
            seq.append(("review_view", random.randint(25, 60)))
            seq.append(("specification_view", random.randint(30, 70)))
            seq.append(("compare", random.randint(30, 80)))
        seq.append(("review_view", random.randint(20, 50)))
        seq.append(("exit", random.randint(15, 45)))
    elif scenario == "price_friction_abandon":
        seq.extend([
            ("product_view", random.randint(20, 50)),
            ("add_to_cart", random.randint(15, 30)),
            ("coupon_view", random.randint(30, 90)),
            ("price_compare", random.randint(40, 120)),
            ("exit", random.randint(20, 60))
        ])
    elif scenario == "checkout_friction_abandon":
        # Long checkout inactivity
        seq.extend([
            ("product_view", random.randint(20, 50)),
            ("add_to_cart", random.randint(15, 30)),
            ("checkout_start", random.randint(20, 40)),
            ("exit", random.randint(400, 900))  # Significant duration spent after checkout start
        ])
    else:
        # Fallback default sequence
        seq.extend([
            ("product_view", 30),
            ("exit", 10)
        ])

    event_records = []
    current_time = start_time
    for event_type, delta_sec in seq:
        current_time += timedelta(seconds=delta_sec)
        event_records.append({
            "customer_id": customer_id,
            "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": event_type,
            "product_id": f"P_{random.randint(100, 999)}"
        })

    return event_records

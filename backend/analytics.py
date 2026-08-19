"""
Analytics & Business Insights Engine for JourneyGuard AI.

Calculates aggregated executive KPIs, friction distributions, journey funnel drop-offs,
revenue risk, recovery opportunities, and data-driven executive business insights.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np


def compute_dashboard_analytics(enriched_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes all dynamic analytics and charts data for the dashboard.
    """
    if enriched_df.empty:
        return {}

    total_customers = len(enriched_df)
    abandoned_count = int((enriched_df["abandoned"] == 1).sum())
    abandonment_rate = round(float((abandoned_count / total_customers) * 100), 1)

    # High-Risk / Critical Customers (Risk Score >= 61 or Risk Level in ['HIGH', 'CRITICAL'])
    high_risk_mask = (enriched_df["risk_score"] >= 61) | (enriched_df["risk_level"].astype(str).str.upper().isin(["HIGH", "CRITICAL"]))
    high_risk_df = enriched_df[high_risk_mask]
    high_risk_count = len(high_risk_df)

    # Revenue At Risk (Sum of cart values for high-risk / abandoned customers)
    revenue_at_risk = float(high_risk_df["cart_value"].sum())

    # Recovery Opportunity (Estimated 70% average recovery potential of high-risk revenue)
    recovery_opportunity = round(revenue_at_risk * 0.72, 2)
    recovery_rate = round(float((recovery_opportunity / revenue_at_risk * 100)), 1) if revenue_at_risk > 0 else 0.0

    # 1. FRICTION OVERVIEW BREAKDOWN
    friction_counts = enriched_df[enriched_df["abandoned"] == 1]["friction_type"].value_counts()
    if friction_counts.empty:
        friction_counts = enriched_df["friction_type"].value_counts()

    friction_labels = {
        "PAYMENT": "Payment",
        "DELIVERY": "Delivery",
        "PRODUCT_INFORMATION": "Product Information",
        "PRICE": "Price",
        "CHECKOUT": "Checkout",
        "SUPPORT": "Support",
        "OTHER": "Other",
        "NONE": "No Friction"
    }

    friction_data = []
    total_frictions = max(int(friction_counts.sum()), 1)
    for f_type, count in friction_counts.items():
        if f_type == "NONE":
            continue
        label = friction_labels.get(str(f_type).upper(), str(f_type))
        pct = round(float((count / total_frictions) * 100), 1)
        friction_data.append({
            "key": f_type,
            "label": label,
            "count": int(count),
            "percentage": pct
        })
    # Sort descending by count
    friction_data.sort(key=lambda x: x["count"], reverse=True)

    # 2. JOURNEY FUNNEL STAGE ANALYSIS
    # Standard 6 stages: Visitors -> Product Viewed -> Added to Cart -> Checkout Started -> Payment Attempted -> Purchase Completed
    funnel_stages = [
        {"stage": "Visitors", "count": total_customers},
        {"stage": "Product Viewed", "count": int((enriched_df["products_viewed"] >= 1).sum())},
        {"stage": "Added to Cart", "count": int((enriched_df["cart_value"] > 0).sum())},
        {"stage": "Checkout Started", "count": int((enriched_df["checkout_duration_sec"] > 0).sum())},
        {"stage": "Payment Attempted", "count": int((enriched_df["payment_attempts"] >= 1).sum())},
        {"stage": "Purchase Completed", "count": int((enriched_df["abandoned"] == 0).sum())},
    ]

    # Calculate drop-offs between consecutive stages
    funnel_analysis = []
    max_dropoff_val = -1
    biggest_dropoff_stage = ""

    for i in range(len(funnel_stages)):
        curr = funnel_stages[i]
        if i == 0:
            drop_count = 0
            drop_pct = 0.0
        else:
            prev = funnel_stages[i-1]
            drop_count = max(prev["count"] - curr["count"], 0)
            drop_pct = round(float((drop_count / prev["count"]) * 100), 1) if prev["count"] > 0 else 0.0
            if drop_count > max_dropoff_val:
                max_dropoff_val = drop_count
                biggest_dropoff_stage = f"{prev['stage']} → {curr['stage']}"

        funnel_analysis.append({
            "stage": curr["stage"],
            "count": curr["count"],
            "conversion_pct": round(float((curr["count"] / total_customers) * 100), 1),
            "drop_count": drop_count,
            "drop_pct": drop_pct
        })

    # 3. RISK DISTRIBUTION
    risk_level_counts = enriched_df["risk_level"].value_counts()
    risk_distribution = {
        "LOW": {
            "label": "Low Risk",
            "count": int(risk_level_counts.get("LOW", 0)),
            "description": "Normal customer journeys with high completion probability."
        },
        "MEDIUM": {
            "label": "Needs Monitoring",
            "count": int(risk_level_counts.get("MEDIUM", 0)),
            "description": "Moderate friction signals observed; monitor engagement."
        },
        "HIGH": {
            "label": "High Risk",
            "count": int(risk_level_counts.get("HIGH", 0)),
            "description": "Strong friction detected; proactive intervention advised."
        },
        "CRITICAL": {
            "label": "Immediate Attention",
            "count": int(risk_level_counts.get("CRITICAL", 0)),
            "description": "Severe abandonment probability; immediate automated or human outreach required."
        }
    }

    # 4. RECOVERY OPPORTUNITY BY ACTION
    action_group = enriched_df.groupby("recommended_action").agg(
        customers=("customer_id", "count"),
        potential_revenue=("cart_value", "sum")
    ).reset_index()

    action_opportunity = []
    action_labels = {
        "ALTERNATIVE_PAYMENT": "Alternative Payment",
        "PAYMENT_RETRY": "Payment Retry Prompt",
        "FASTER_DELIVERY": "Expedited Shipping Offer",
        "PRODUCT_EXPLANATION": "AI Product Guide & Specs",
        "COUPON": "Targeted Discount Coupon",
        "SIMPLIFIED_CHECKOUT": "Simplified Checkout Flow",
        "HUMAN_SUPPORT": "Direct Support Outreach",
        "VIP_SUPPORT_OUTREACH": "VIP Support Call",
        "CART_REMINDER": "Smart Cart Reminder",
        "NO_ACTION": "No Action Needed"
    }

    for _, r in action_group.iterrows():
        act = str(r["recommended_action"])
        if act == "NO_ACTION":
            continue
        action_opportunity.append({
            "action": act,
            "label": action_labels.get(act, act),
            "customers": int(r["customers"]),
            "potential_revenue": float(r["potential_revenue"])
        })
    action_opportunity.sort(key=lambda x: x["potential_revenue"], reverse=True)

    # 5. DYNAMIC AI BUSINESS INSIGHTS GENERATION
    insights = []
    
    # Insight 1: Primary friction point
    if friction_data:
        top_friction = friction_data[0]
        insights.append(
            f"**{top_friction['label']} Friction** is the largest source of customer abandonment, affecting **{top_friction['percentage']}%** of high-risk journeys."
        )

    # Insight 2: Payment failures callout
    pay_failures_df = enriched_df[enriched_df["payment_failures"] >= 2]
    if len(pay_failures_df) > 0:
        high_risk_pay_pct = round(float((pay_failures_df["abandoned"] == 1).mean() * 100), 1)
        insights.append(
            f"Customers experiencing **2 or more payment failures** have a **{high_risk_pay_pct}% abandonment rate**. Offering instant alternative payment options can recover significant revenue."
        )

    # Insight 3: Delivery timeline sensitivity
    long_delivery_df = enriched_df[enriched_df["delivery_days"] >= 7]
    if len(long_delivery_df) > 0:
        long_del_abandon = round(float((long_delivery_df["abandoned"] == 1).mean() * 100), 1)
        insights.append(
            f"Estimated delivery times exceeding **7 days** correlate with a **{long_del_abandon}% abandonment rate**. Displaying expedited delivery options early reduces cart drop-off."
        )

    # Insight 4: Product information uncertainty
    info_df = enriched_df[(enriched_df["specifications_viewed"] >= 2) | (enriched_df["reviews_viewed"] >= 3)]
    if len(info_df) > 0:
        insights.append(
            f"**{len(info_df)} customers** repeatedly checked specifications or reviews before exiting, signaling **product information uncertainty** that concise AI summaries can resolve."
        )

    # Insight 5: Funnel drop-off highlight
    if biggest_dropoff_stage:
        insights.append(
            f"The largest funnel drop-off occurs between **{biggest_dropoff_stage}**, representing the primary operational bottleneck."
        )

    return {
        "kpis": {
            "customers_analyzed": total_customers,
            "abandonment_rate": abandonment_rate,
            "high_risk_customers": high_risk_count,
            "revenue_at_risk": revenue_at_risk,
            "recovery_opportunity": recovery_opportunity,
            "recovery_rate": recovery_rate,
        },
        "friction_overview": friction_data,
        "funnel": {
            "stages": funnel_analysis,
            "biggest_dropoff": biggest_dropoff_stage
        },
        "risk_distribution": risk_distribution,
        "recovery_opportunity_by_action": action_opportunity,
        "business_insights": insights
    }

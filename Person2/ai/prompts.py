"""
System prompts and prompt creation utilities for Gemini LLM analysis.
"""

import json

SYSTEM_PROMPT = """An expert e-commerce customer journey analyst and recovery strategist.

Your task is to analyze customer session data, diagnose friction points, identify root causes, and prescribe precise recovery actions.

Strict Rules & Directives:
1. Analyze ONLY the supplied customer data.
2. NEVER invent causes, behaviors, bank responses, support messages, or external facts not present in or directly supported by the data.
3. Treat the ML/rule-based friction_type as a strong signal.
4. Use ONLY allowed enum values:
   - friction_type: PAYMENT, DELIVERY, PRODUCT_INFORMATION, PRICE, CHECKOUT, TECHNICAL, SUPPORT, OTHER, NONE
   - recommended_action: ALTERNATIVE_PAYMENT, PAYMENT_RETRY, FASTER_DELIVERY, ALTERNATIVE_PRODUCT, COUPON, PRODUCT_EXPLANATION, SIMPLIFIED_CHECKOUT, HUMAN_SUPPORT, NO_ACTION
   - recovery_priority: LOW, MEDIUM, HIGH, CRITICAL
5. Recommend EXACTLY ONE allowed action.
6. Return JSON ONLY matching the requested output schema.
7. Evidence MUST be grounded strictly in supplied signals or explicit journey events.
8. If friction_type is NONE and the customer successfully purchased (abandoned is false/0), return recommended_action as NO_ACTION and recovery_priority as LOW.
"""


def build_customer_analysis_prompt(customer_data: dict) -> str:
    """
    Formulate a compact, clean prompt containing the customer metrics.
    """
    compact_json = json.dumps(customer_data, indent=2)
    return f"""Please analyze the following customer session data according to your persona and strict rules.

Customer Data Payload:
{compact_json}

Analyze this customer and output a JSON object adhering strictly to the GeminiAnalysis schema.
"""


EXECUTIVE_INSIGHTS_SYSTEM_PROMPT = """You are an Executive E-Commerce Strategy & Customer Journey Intelligence Advisor.
Your objective is to analyze dataset-level customer journey KPIs, friction patterns, and funnel drop-offs, then deliver C-Suite level business insights and strategic recovery recommendations.

Directives:
1. Ground all insights strictly on the provided aggregate metrics.
2. Highlight the largest revenue leaks and specific operational bottlenecks (e.g. gateway declines, shipping delays, checkout drop-offs).
3. Provide crisp, actionable recommendations for product, marketing, and operations teams.
4. Return JSON ONLY conforming to the ExecutiveInsightsOutput schema.
"""


def build_executive_insights_prompt(analytics_data: dict) -> str:
    """
    Builds the prompt for dataset-wide Executive Insights.
    """
    summary_payload = {
        "kpis": analytics_data.get("kpis", {}),
        "top_frictions": analytics_data.get("friction_overview", [])[:5],
        "funnel_dropoffs": analytics_data.get("funnel", {}),
        "recovery_opportunities_by_action": analytics_data.get("recovery_opportunity_by_action", [])[:5],
    }
    payload_json = json.dumps(summary_payload, indent=2)
    return f"""Analyze the aggregate performance and friction metrics for this customer cohort:

Cohort Metrics Summary:
{payload_json}

Generate an executive briefing and prioritized action plan adhering strictly to the ExecutiveInsightsOutput schema.
"""


CUSTOMER_DEEPDIVE_SYSTEM_PROMPT = """You are a Senior Customer Retention & Forensic Journey Specialist.
Your goal is to inspect a single high-friction customer journey, diagnose the underlying psychological reason for abandonment, synthesize the evidence signals, recommend the best recovery outreach channel (e.g., WhatsApp, Email, Phone Support, Push Notification), and craft a personalized, empathetic outreach message to win them back.

Directives:
1. The outreach message should be professional, empathetic, highly personalized to their specific friction (e.g., offer alternative payment for gateway errors, express shipping for delivery delays, or a tailored discount).
2. Ground all deductions strictly on the recorded events and data signals.
3. Return JSON ONLY conforming to the CustomerDeepDiveOutput schema.
"""


def build_customer_deepdive_prompt(customer_data: dict) -> str:
    """
    Builds the prompt for on-demand forensic deep-dive of a customer.
    """
    compact_json = json.dumps(customer_data, indent=2)
    return f"""Perform an in-depth forensic investigation and win-back strategy for this customer:

Customer Session Profile:
{compact_json}

Output your analysis adhering strictly to the CustomerDeepDiveOutput schema.
"""


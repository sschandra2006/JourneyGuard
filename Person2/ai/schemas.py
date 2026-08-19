"""
Pydantic schemas and Enums for JourneyGuard AI Intelligence Layer.
"""

from enum import Enum
from typing import List
from pydantic import BaseModel, Field, field_validator


class FrictionType(str, Enum):
    PAYMENT = "PAYMENT"
    DELIVERY = "DELIVERY"
    PRODUCT_INFORMATION = "PRODUCT_INFORMATION"
    PRICE = "PRICE"
    CHECKOUT = "CHECKOUT"
    TECHNICAL = "TECHNICAL"
    SUPPORT = "SUPPORT"
    OTHER = "OTHER"
    NONE = "NONE"


class RecommendedAction(str, Enum):
    ALTERNATIVE_PAYMENT = "ALTERNATIVE_PAYMENT"
    PAYMENT_RETRY = "PAYMENT_RETRY"
    FASTER_DELIVERY = "FASTER_DELIVERY"
    ALTERNATIVE_PRODUCT = "ALTERNATIVE_PRODUCT"
    COUPON = "COUPON"
    PRODUCT_EXPLANATION = "PRODUCT_EXPLANATION"
    SIMPLIFIED_CHECKOUT = "SIMPLIFIED_CHECKOUT"
    HUMAN_SUPPORT = "HUMAN_SUPPORT"
    NO_ACTION = "NO_ACTION"


class PriorityLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class GeminiAnalysis(BaseModel):
    friction_type: FrictionType
    ai_confidence: float = Field(..., ge=0.0, le=1.0, description="AI confidence score constrained between 0.0 and 1.0")
    root_cause: str = Field(..., min_length=1, description="Root cause explanation grounded strictly in customer signals")
    evidence: List[str] = Field(default_factory=list, description="List of evidence strings derived from session events")
    recommended_action: RecommendedAction
    action_reason: str = Field(..., min_length=1, description="Rationale for selecting the specific recovery action")
    recovery_priority: PriorityLevel

    @field_validator("root_cause", "action_reason")
    @classmethod
    def must_not_be_whitespace(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Field must not be empty or whitespace only.")
        return value.strip()


class ExecutiveInsightsOutput(BaseModel):
    summary: str = Field(..., description="High-level executive overview of customer friction and revenue risk.")
    key_findings: List[str] = Field(..., description="List of 3 to 5 critical operational findings with data callouts.")
    strategic_recommendations: List[str] = Field(..., description="Actionable recommendations for product and operations teams.")
    estimated_revenue_impact: str = Field(..., description="Summary of expected revenue recovery from interventions.")


class CustomerDeepDiveOutput(BaseModel):
    customer_id: str
    psychological_root_cause: str = Field(..., description="Detailed behavioral/psychological diagnosis of why this customer abandoned.")
    evidence_synthesis: List[str] = Field(default_factory=list, description="Synthesized friction signals from the journey timeline.")
    recommended_outreach_channel: str = Field(..., description="Best channel: e.g. WhatsApp, Email, In-App Prompt, Phone Outreach.")
    personalized_outreach_copy: str = Field(..., description="Ready-to-send recovery message template addressed to the customer.")
    winback_probability: float = Field(..., ge=0.0, le=1.0, description="Estimated probability of winning back this customer with the suggested recovery action.")


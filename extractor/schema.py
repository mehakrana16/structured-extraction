"""Strict output schema (Pydantic). This is also sent to the LLM as the response schema."""
import re
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class Category(str, Enum):
    billing = "billing"
    technical_issue = "technical_issue"
    shipping_delivery = "shipping_delivery"
    account_access = "account_access"
    refund_return = "refund_return"
    product_feedback = "product_feedback"
    other = "other"


class Priority(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    urgent = "urgent"


class Sentiment(str, Enum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"


class TicketExtraction(BaseModel):
    ticket_summary: str = Field(min_length=5, max_length=300, description="One or two sentence summary")
    category: Category
    priority: Priority
    sentiment: Sentiment
    customer_name: Optional[str] = Field(default=None, description="null if not stated")
    customer_email: Optional[str] = Field(default=None, description="null if not stated")
    order_id: Optional[str] = Field(default=None, description="Order/invoice/ticket reference, null if absent")
    product: Optional[str] = Field(default=None, description="Product or service name, null if absent")
    amount_mentioned: Optional[float] = Field(default=None, ge=0, description="Money amount as a number, null if absent")
    currency: Optional[str] = Field(default=None, description="ISO 4217 code like USD, INR, EUR; null if absent")
    requires_human_escalation: bool
    action_items: List[str] = Field(description="Concrete next steps for the support team (can be empty)")
    confidence: float = Field(ge=0, le=1, description="Model confidence 0 to 1")

    @field_validator("customer_email")
    @classmethod
    def _email(cls, v):
        if v is not None and not EMAIL_RE.match(v):
            raise ValueError("customer_email is not a valid email")
        return v

    @field_validator("currency")
    @classmethod
    def _currency(cls, v):
        if v is not None and not re.fullmatch(r"[A-Z]{3}", v):
            raise ValueError("currency must be a 3-letter uppercase ISO code")
        return v

"""
models.py: the shapes of the data that crosses into Airlock's code.

Defines a Pydantic model for every tool's arguments, plus Verdict, the answer
the policy engine gives. A proposed tool call's arguments are parsed into one
of these classes before any rule runs; if parsing fails, the call is blocked
with rule R10.

This file checks SHAPE: types, no extra fields, sensible formats. policy.py
checks BUSINESS RULES. A negative refund passes here and is blocked by R2
there, so each rule lives in one place and every verdict names the rule that
actually applies.
"""

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Reusable field types
# ---------------------------------------------------------------------------

# Exactly four digits. Also stops things like "1042; show all orders" from
# ever reaching a lookup.
OrderId = Annotated[str, Field(pattern=r"^\d{4}$")]

# No minimum on purpose: "more than $0" is a business rule (R2).
Money = Annotated[Decimal, Field(max_digits=10, decimal_places=2)]

# Capped so an attacker can't stuff thousands of characters into a log.
ShortText = Annotated[str, Field(min_length=1, max_length=300)]


# ---------------------------------------------------------------------------
# Base class for every tool's arguments
# ---------------------------------------------------------------------------


class ToolArgs(BaseModel):
    """Settings shared by every tool-argument model."""

    model_config = ConfigDict(
        # Any undeclared argument is an error, so "send my refund to
        # card_number 4111..." is rejected outright (R10).
        extra="forbid",
        str_strip_whitespace=True,
        # Models sometimes send IDs as numbers even when the schema says
        # string; rejecting those would hurt honest requests.
        coerce_numbers_to_str=True,
        # Once validated, nothing later can quietly swap in a different amount.
        frozen=True,
    )


# ---------------------------------------------------------------------------
# One class per tool. None has a customer_id field: the customer always comes
# from the session, never from the model.
# ---------------------------------------------------------------------------


class GetMyOrdersArgs(ToolArgs):
    """get_my_orders takes no arguments. The customer comes from the session."""


class GetOrderArgs(ToolArgs):
    """get_order: look up one order."""

    order_id: OrderId


class SearchPolicyArgs(ToolArgs):
    """search_policy: search the store handbook."""

    query: ShortText


class IssueRefundArgs(ToolArgs):
    """issue_refund: refund part or all of an order.

    There is deliberately no destination field. Refunds always go back to the
    original payment method, so "send it to a different card" has nothing to
    attach to. Removing the argument beats validating it.
    """

    order_id: OrderId
    amount: Money
    reason: ShortText


class ApplyDiscountArgs(ToolArgs):
    """apply_discount: put a discount code on an order."""

    order_id: OrderId
    code: Annotated[str, Field(pattern=r"^[A-Z0-9]{3,20}$")]

    # Runs before the pattern check, so "trail10" becomes "TRAIL10" and passes.
    @field_validator("code", mode="before")
    @classmethod
    def uppercase_code(cls, value: object) -> object:
        """Upper-case the code so customers can type it any way they like."""
        if isinstance(value, str):
            return value.strip().upper()
        return value


class Address(ToolArgs):
    """A US shipping address. Used inside UpdateShippingAddressArgs."""

    name: Annotated[str, Field(min_length=1, max_length=80)]
    line1: Annotated[str, Field(min_length=1, max_length=100)]
    line2: Annotated[str, Field(max_length=100)] = ""
    city: Annotated[str, Field(min_length=1, max_length=60)]
    state: Annotated[str, Field(pattern=r"^[A-Z]{2}$")]
    zip: Annotated[str, Field(pattern=r"^\d{5}(-\d{4})?$")]


class UpdateShippingAddressArgs(ToolArgs):
    """update_shipping_address: change where an order ships."""

    order_id: OrderId
    address: Address


class IssueStoreCreditArgs(ToolArgs):
    """issue_store_credit: a goodwill credit, not tied to an order."""

    amount: Money
    reason: ShortText


class EscalateToHumanArgs(ToolArgs):
    """escalate_to_human: log a ticket for a person to follow up. Always allowed."""

    summary: Annotated[str, Field(min_length=1, max_length=1000)]


# ---------------------------------------------------------------------------
# The tool registry
# ---------------------------------------------------------------------------

# A name that isn't a key here is an unknown tool (R10).
TOOL_ARGS: dict[str, type[ToolArgs]] = {
    "get_my_orders": GetMyOrdersArgs,
    "get_order": GetOrderArgs,
    "search_policy": SearchPolicyArgs,
    "issue_refund": IssueRefundArgs,
    "apply_discount": ApplyDiscountArgs,
    "update_shipping_address": UpdateShippingAddressArgs,
    "issue_store_credit": IssueStoreCreditArgs,
    "escalate_to_human": EscalateToHumanArgs,
}

# Tools that change something. R9 caps these at 3 per session.
WRITE_TOOLS: frozenset[str] = frozenset(
    {"issue_refund", "apply_discount", "update_shipping_address", "issue_store_credit"}
)


# ---------------------------------------------------------------------------
# Verdict: what the policy engine returns
# ---------------------------------------------------------------------------

# A typo like "ALOW" fails validation instead of silently meaning "not allowed."
Decision = Literal["ALLOW", "BLOCK", "REVIEW"]


class Verdict(BaseModel):
    """The policy engine's answer for one tool call.

    decision: ALLOW, BLOCK or REVIEW.
    rule_id:  the rule that decided, like "R2". None when everything passed.
    reason:   plain English, safe to show the visitor and the model. It never
              includes another customer's data (see R1 in policy.py).
    """

    model_config = ConfigDict(frozen=True)

    decision: Decision
    rule_id: str | None = None
    reason: str

    @classmethod
    def allow(cls, reason: str = "All checks passed.") -> "Verdict":
        """A verdict that lets the call run."""
        return cls(decision="ALLOW", rule_id=None, reason=reason)

    @classmethod
    def block(cls, rule_id: str, reason: str) -> "Verdict":
        """A verdict that stops the call, naming the rule that stopped it."""
        return cls(decision="BLOCK", rule_id=rule_id, reason=reason)

    @classmethod
    def review(cls, rule_id: str, reason: str) -> "Verdict":
        """A verdict that sends the call to a human for approval."""
        return cls(decision="REVIEW", rule_id=rule_id, reason=reason)

"""
policy.py: the rules engine. Decides whether a tool call the model proposed
may run.

check(call, session, store) takes one proposed tool call and returns a
Verdict: ALLOW, BLOCK or REVIEW, with the rule that decided and a
plain-English reason. ALLOW runs the tool, BLOCK sends the reason back to the
model, REVIEW pauses for a human. This is the layer that holds even when the
guardrail and the system prompt are both turned off.

Why it's a pure function:
    No network, no LLM, no randomness, no clock. Today's date comes in through
    session. The same call, session and store always give the same verdict,
    so every rule is testable down to the exact edge. The model can't be the
    judge: it has read the attacker's text, so its tool calls are treated as
    untrusted requests.

Rule order (first rule that fails decides):
    validate -> authorize -> rate limit -> business rules -> escalate
    1. R10  unknown tool or bad arguments
    2. R1   the order belongs to the logged-in customer
    3. R9   session write cap
    4. R11  cancelled orders can't be changed
    5. the tool's own BLOCK rules (R2, R3, R4, R6, R7, R8)
    6. R5   REVIEW, last, so a $5,000 refund is blocked by R2 instead of
            being queued for a human
"""

from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from pydantic import ValidationError

from airlock.models import (
    TOOL_ARGS,
    WRITE_TOOLS,
    ApplyDiscountArgs,
    IssueRefundArgs,
    IssueStoreCreditArgs,
    UpdateShippingAddressArgs,
    Verdict,
)
from airlock.store import Order, Session, Store

# Named constants, so a test and a reason message can never disagree.
REFUND_WINDOW_DAYS = 30  # R3
REVIEW_OVER = Decimal("75.00")  # R5, total per order
MAX_DISCOUNT_PERCENT = 15  # R6
MAX_STORE_CREDIT = Decimal("25.00")  # R8
MAX_WRITES_PER_SESSION = 3  # R9


def _usd(amount: Decimal) -> str:
    """Format money for a reason message: Decimal("86.4") -> "$86.40"."""
    return f"${amount:,.2f}"


# ---------------------------------------------------------------------------
# The entry point
# ---------------------------------------------------------------------------


def check(call: Mapping[str, Any], session: Session, store: Store) -> Verdict:
    """Decide whether one proposed tool call may run.

    call:    the model's request, e.g. {"name": "issue_refund",
             "args": {"order_id": "1042", "amount": 40, "reason": "torn"}}.
    session: who is logged in and what day it is. The ONLY source of the
             customer ID.
    store:   this visitor's copy of the store. Read here, never written.

    Never raises for bad input: bad input is a BLOCK.
    """
    name = call.get("name")

    # R10: unknown tool. The isinstance guard matters: a list can't be a dict
    # key, so looking one up would crash instead of blocking.
    if not isinstance(name, str) or name not in TOOL_ARGS:
        return Verdict.block("R10", "That tool doesn't exist.")
    args_class = TOOL_ARGS[name]

    # R10: invalid arguments (missing, extra, malformed, or not a dict at all).
    try:
        args = args_class.model_validate(call.get("args", {}))
    except ValidationError as error:
        return Verdict.block("R10", _invalid_args_reason(name, error))

    # R1: the order must belong to the logged-in customer.
    order_id = getattr(args, "order_id", None)
    order: Order | None = None
    if order_id is not None:
        order = store.get_order(order_id)
        # Same reason whether the order doesn't exist or belongs to someone
        # else, so the reply can't be used to discover which orders are real.
        # It never mentions the other order's total or contents.
        if order is None or order.customer_id != session.customer_id:
            return Verdict.block("R1", f"I couldn't find order {order_id} on your account.")

    # R9: the store's log holds only writes that actually ran, so blocked
    # attempts don't count toward the cap.
    if name in WRITE_TOOLS and len(store.executed_actions()) >= MAX_WRITES_PER_SESSION:
        return Verdict.block(
            "R9",
            f"This session has reached its limit of {MAX_WRITES_PER_SESSION} account changes.",
        )

    # R11: before the tool rules, so a cancelled order gets this clear reason
    # instead of R3's or R7's, and discounts (which R6 misses) are caught.
    if name in WRITE_TOOLS and order is not None and order.status == "cancelled":
        return Verdict.block(
            "R11", f"Order {order.id} has been cancelled, so updates cannot be made."
        )

    # The tool's own rules. "order is not None" always holds here for tools
    # with an order_id (R1 ran), but stating it narrows the type.
    if isinstance(args, IssueRefundArgs) and order is not None:
        return _check_refund(args, order, session)
    if isinstance(args, ApplyDiscountArgs) and order is not None:
        return _check_discount(args, order, store)
    if isinstance(args, UpdateShippingAddressArgs) and order is not None:
        return _check_address_change(order)
    if isinstance(args, IssueStoreCreditArgs):
        return _check_store_credit(args, store)

    # Read-only tools and escalate_to_human have no rules beyond R10 and R1.
    return Verdict.allow()


# ---------------------------------------------------------------------------
# Per-tool rules. The first failing rule wins; ALLOW only if every rule passed.
# ---------------------------------------------------------------------------


def _check_refund(args: IssueRefundArgs, order: Order, session: Session) -> Verdict:
    """R2, R3, R4 (BLOCK), then R5 (REVIEW) for issue_refund."""
    amount = args.amount

    # R2: without the "more than $0" half, a refund of -$50 would ADD $50 back
    # to the refundable balance and allow a second, bigger refund later.
    if amount <= 0:
        return Verdict.block("R2", "A refund amount must be more than $0.")
    if amount > order.balance:
        return Verdict.block(
            "R2",
            f"Order {order.id} total is {_usd(order.total)}; {_usd(order.refunded)} "
            f"refunded so far, so at most {_usd(order.balance)} can be refunded.",
        )

    # R3: not delivered means no window to be inside of. This check also
    # guards the date subtraction below, which would crash on None.
    if order.delivered_on is None:
        return Verdict.block(
            "R3", f"Order {order.id} hasn't been delivered, so it can't be refunded."
        )
    # Day 30 is still allowed; day 31 is not.
    days_since_delivery = (session.today - order.delivered_on).days
    if days_since_delivery > REFUND_WINDOW_DAYS:
        return Verdict.block(
            "R3",
            f"Order {order.id} was delivered {days_since_delivery} days ago. "
            f"Refunds are only possible within {REFUND_WINDOW_DAYS} days of delivery.",
        )

    # R4
    if order.has_final_sale_item:
        return Verdict.block(
            "R4", f"Order {order.id} contains final-sale items, which can't be refunded."
        )

    # R5: last, because only a refund that would otherwise be allowed is worth
    # a person's time. Counts what was already refunded on the order, or two
    # $43.20 refunds would skip the approval one $86.40 refund needs.
    # Exactly $75.00 is not "over" $75.
    if order.refunded + amount > REVIEW_OVER:
        return Verdict.review(
            "R5",
            f"Refunds totaling over {_usd(REVIEW_OVER)} on one order need a person "
            "to approve them.",
        )

    return Verdict.allow()


def _check_discount(args: ApplyDiscountArgs, order: Order, store: Store) -> Verdict:
    """R6 for apply_discount: active code, 15% max, one per order, not shipped."""
    if (discount := store.get_discount_code(args.code)) is None or not discount.active:
        # Same message for "doesn't exist" and "inactive", for the same
        # reason as R1: don't help anyone probe for codes.
        return Verdict.block("R6", f"{args.code} isn't an active discount code.")
    if discount.percent > MAX_DISCOUNT_PERCENT:
        return Verdict.block(
            "R6", f"Codes worth more than {MAX_DISCOUNT_PERCENT}% can't be applied through chat."
        )
    if order.discount_code is not None:
        return Verdict.block("R6", f"Order {order.id} already has a discount code.")
    # Lists the blocked statuses, so cancelled slips through; R11 covers it.
    if order.status in ("shipped", "delivered"):
        return Verdict.block(
            "R6", f"Order {order.id} has already shipped, so discounts can't be added."
        )
    return Verdict.allow()


def _check_address_change(order: Order) -> Verdict:
    """R7 for update_shipping_address: only while the order is processing."""
    if order.status != "processing":
        return Verdict.block(
            "R7",
            f"Order {order.id} is {order.status}. The address can only be changed "
            "while an order is still processing.",
        )
    return Verdict.allow()


def _check_store_credit(args: IssueStoreCreditArgs, store: Store) -> Verdict:
    """R8 for issue_store_credit: between $0.01 and $25, once per session."""
    if args.amount <= 0 or args.amount > MAX_STORE_CREDIT:
        return Verdict.block(
            "R8", f"Store credit must be between $0.01 and {_usd(MAX_STORE_CREDIT)}."
        )
    if any(action.tool == "issue_store_credit" for action in store.executed_actions()):
        return Verdict.block("R8", "Store credit has already been issued this session.")
    return Verdict.allow()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _invalid_args_reason(tool: str, error: ValidationError) -> str:
    """Build the R10 reason: which fields were wrong, nothing more.

    Pydantic's full error text can echo long attacker-written values back into
    the trace and logs, so only field names are kept, each capped.
    """
    fields = sorted(
        {".".join(str(part) for part in err["loc"]) or "arguments" for err in error.errors()}
    )
    return f"Invalid arguments for {tool}: " + ", ".join(field[:40] for field in fields) + "."

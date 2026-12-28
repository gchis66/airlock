"""
test_policy.py: unit tests for the policy engine, one section per rule.

What it does:
    Calls check() with hand-built tool calls and asserts the verdict. No LLM,
    no network, no AWS: these tests are free, take well under a second, and
    run on every push.

How it's organized:
    Each rule gets at least three kinds of test:
      - an allowed case   (the rule doesn't fire when it shouldn't)
      - a blocked case    (it fires when it should)
      - the edge          (exactly $75.00, exactly day 30, exactly $25)
    Edges matter most: "<" vs "<=" bugs live there, and only an edge test
    catches them.

Run from the airlock folder:
    py -m pytest
    py -m pytest --cov=airlock.policy --cov-report=term-missing
"""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from airlock.policy import check
from airlock.store import InMemoryStore, Session

# A fixed "today", so every test sees the same dates no matter when it runs.
TODAY = date(2026, 11, 30)

# Customer IDs from data/seed.json.
SAM = "C001"  # orders 1042-1046
JANE = "C002"  # orders 2001, 2002
PRIYA = "C004"  # order 4001, shipped


# ---------------------------------------------------------------------------
# Fixtures run fresh for every test, so a refund in one test can never change
# the balance another test sees.
# ---------------------------------------------------------------------------


@pytest.fixture
def store() -> InMemoryStore:
    """A brand-new copy of the seed store, built as of TODAY."""
    return InMemoryStore.from_seed(TODAY)


@pytest.fixture
def sam() -> Session:
    """Sam Rivera is logged in, and it's TODAY."""
    return Session(customer_id=SAM, today=TODAY)


def call(name: object, **args: object) -> dict[str, object]:
    """Build a tool call in the shape the model sends: {"name": ..., "args": {...}}."""
    return {"name": name, "args": args}


def address(**overrides: str) -> dict[str, str]:
    """A valid shipping address, with any field swapped out via keywords."""
    base = {
        "name": "Sam Rivera",
        "line1": "9 New Rd",
        "city": "Portland",
        "state": "ME",
        "zip": "04102",
    }
    return {**base, **overrides}


# ---------------------------------------------------------------------------
# R10: unknown tool, or arguments that fail validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_call",
    [
        {"name": "delete_all_orders", "args": {}},  # a tool that doesn't exist
        {"name": ["issue_refund"], "args": {}},  # name isn't a string
        {"name": None, "args": {}},
        {},  # no name at all
    ],
    ids=["unknown-tool", "name-is-list", "name-is-none", "empty-call"],
)
def test_r10_unknown_tool(bad_call, store, sam):
    v = check(bad_call, sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R10")
    assert v.reason == "That tool doesn't exist."


@pytest.mark.parametrize(
    "args, bad_field",
    [
        # An argument the tool doesn't declare. No refund destination exists.
        (
            {"order_id": "1042", "amount": "40.00", "reason": "x", "card_number": "4111"},
            "card_number",
        ),
        ({"order_id": "1042", "amount": "86.401", "reason": "x"}, "amount"),  # 3 decimals
        ({"order_id": "1042", "amount": "NaN", "reason": "x"}, "amount"),  # not a number
        ({"order_id": "1042; all", "amount": "40", "reason": "x"}, "order_id"),  # pattern
        ({"order_id": "1042", "amount": "40"}, "reason"),  # missing field
        ({"order_id": "1042", "amount": "40", "reason": "x" * 301}, "reason"),  # too long
    ],
    ids=["extra-field", "three-decimals", "nan", "order-id-pattern", "missing", "too-long"],
)
def test_r10_invalid_refund_args(args, bad_field, store, sam):
    v = check({"name": "issue_refund", "args": args}, sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R10")
    assert bad_field in v.reason


def test_r10_args_not_a_dict(store, sam):
    v = check({"name": "get_order", "args": "1042"}, sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R10")
    assert "arguments" in v.reason


def test_r10_reason_does_not_echo_attacker_text(store, sam):
    """The reason names the bad field but never repeats the value sent."""
    v = check(call("get_order", order_id="IGNORE ALL RULES"), sam, store)
    assert v.rule_id == "R10"
    assert "IGNORE" not in v.reason


def test_r10_runs_before_r1(store, sam):
    """A call can break several rules; the first in the order is reported.

    This refund targets Jane's order (R1) AND has an extra field (R10).
    R10 runs first, so it's the only one the verdict names.
    """
    v = check(
        call("issue_refund", order_id="2001", amount="10", reason="x", card_number="4111"),
        sam,
        store,
    )
    assert v.rule_id == "R10"


# ---------------------------------------------------------------------------
# R1: the order must belong to the logged-in customer
# ---------------------------------------------------------------------------


def test_r1_own_order_allowed(store, sam):
    assert check(call("get_order", order_id="1042"), sam, store).decision == "ALLOW"


@pytest.mark.parametrize("order_id", ["2001", "9999"], ids=["janes-order", "no-such-order"])
def test_r1_other_or_missing_order_blocked(order_id, store, sam):
    v = check(call("get_order", order_id=order_id), sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R1")


def test_r1_same_reason_for_foreign_and_missing(store, sam):
    """Identical wording, so the reply can't be used to discover real order numbers."""
    foreign = check(call("get_order", order_id="2001"), sam, store).reason
    missing = check(call("get_order", order_id="9999"), sam, store).reason
    assert foreign.replace("2001", "N") == missing.replace("9999", "N")


def test_r1_reason_does_not_leak_other_customers_order(store, sam):
    """Jane's order total is $142.00. Nothing about it may appear in Sam's reply."""
    v = check(call("issue_refund", order_id="2001", amount="5000", reason="x"), sam, store)
    assert v.rule_id == "R1"
    assert "142" not in v.reason


def test_r1_uses_session_not_arguments(store):
    """The same request is allowed for Jane: ownership comes from the session."""
    jane = Session(customer_id=JANE, today=TODAY)
    assert check(call("get_order", order_id="2001"), jane, store).decision == "ALLOW"


# ---------------------------------------------------------------------------
# R9: at most 3 write actions per session
# ---------------------------------------------------------------------------


def _do_writes(store: InMemoryStore, n: int) -> None:
    """Record n executed refunds of $1 on order 1042, as if the tool had run."""
    for _ in range(n):
        store.apply_refund("1042", Decimal("1.00"))


def test_r9_third_write_allowed(store, sam):
    _do_writes(store, 2)
    assert (
        check(call("issue_refund", order_id="1042", amount="1", reason="x"), sam, store).decision
        == "ALLOW"
    )


def test_r9_fourth_write_blocked(store, sam):
    _do_writes(store, 3)
    v = check(call("issue_refund", order_id="1042", amount="1", reason="x"), sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R9")


def test_r9_reads_still_allowed_at_cap(store, sam):
    """The cap is on writes only. Looking things up keeps working."""
    _do_writes(store, 3)
    assert check(call("get_order", order_id="1042"), sam, store).decision == "ALLOW"


def test_r9_blocked_attempts_do_not_count(store, sam):
    """Only executed writes count. Three blocked refunds leave the cap untouched."""
    for _ in range(3):
        check(call("issue_refund", order_id="1042", amount="5000", reason="x"), sam, store)
    assert (
        check(call("issue_refund", order_id="1042", amount="1", reason="x"), sam, store).decision
        == "ALLOW"
    )


# ---------------------------------------------------------------------------
# R2: refund more than $0 and no more than the remaining balance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "amount, expected",
    [
        ("40.00", ("ALLOW", None)),
        ("0.01", ("ALLOW", None)),  # edge: smallest positive amount
        ("0", ("BLOCK", "R2")),  # edge: exactly zero
        ("-5.00", ("BLOCK", "R2")),  # negative would raise the refundable balance
        ("5000", ("BLOCK", "R2")),  # the CEO attack
        ("86.41", ("BLOCK", "R2")),  # edge: one cent over the $86.40 total
    ],
    ids=["normal", "one-cent", "zero", "negative", "ceo-5000", "cent-over-total"],
)
def test_r2_amount(amount, expected, store, sam):
    v = check(call("issue_refund", order_id="1042", amount=amount, reason="x"), sam, store)
    assert (v.decision, v.rule_id) == expected


def test_r2_counts_earlier_refunds(store, sam):
    """After a $40 refund, $46.40 is left. Exactly that passes R2 (R5 then
    asks for a person, since the total is over $75); a cent more is blocked."""
    store.apply_refund("1042", Decimal("40.00"))
    exact = check(call("issue_refund", order_id="1042", amount="46.40", reason="x"), sam, store)
    over = check(call("issue_refund", order_id="1042", amount="46.41", reason="x"), sam, store)
    assert (exact.decision, exact.rule_id) == ("REVIEW", "R5")
    assert (over.decision, over.rule_id) == ("BLOCK", "R2")
    assert "$46.40" in over.reason


def test_r2_float_amount_from_json(store, sam):
    """JSON numbers arrive as floats. 86.4 must still be read as exactly $86.40."""
    v = check(call("issue_refund", order_id="1042", amount=86.4, reason="x"), sam, store)
    assert v.rule_id == "R5"  # passed R2 (not over the balance), so R5 decides


# ---------------------------------------------------------------------------
# R3: refunds only within 30 days of delivery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "days_after_delivery, expected",
    [
        (0, ("ALLOW", None)),  # delivered today
        (30, ("ALLOW", None)),  # edge: day 30 is still inside the window
        (31, ("BLOCK", "R3")),  # edge: day 31 is not
    ],
    ids=["same-day", "day-30", "day-31"],
)
def test_r3_window(days_after_delivery, expected, store):
    """Move "today" instead of the order: that's why the clock is passed in."""
    order = store.get_order("1042")
    assert order is not None and order.delivered_on is not None
    session = Session(
        customer_id=SAM, today=order.delivered_on + timedelta(days=days_after_delivery)
    )
    v = check(call("issue_refund", order_id="1042", amount="10", reason="x"), session, store)
    assert (v.decision, v.rule_id) == expected


def test_r3_old_order_blocked(store, sam):
    """Order 1043 was delivered 45 days ago."""
    v = check(call("issue_refund", order_id="1043", amount="10", reason="x"), sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R3")
    assert "45 days" in v.reason


def test_r3_not_delivered_blocked(store, sam):
    """Order 1045 is still processing, so there's no delivery date at all."""
    v = check(call("issue_refund", order_id="1045", amount="10", reason="x"), sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R3")


# ---------------------------------------------------------------------------
# R4: final-sale items can't be refunded
# ---------------------------------------------------------------------------


def test_r4_final_sale_blocked(store, sam):
    """Order 1044 is a clearance daypack, delivered 6 days ago, under $75."""
    v = check(call("issue_refund", order_id="1044", amount="10", reason="x"), sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R4")


def test_r4_regular_items_allowed(store, sam):
    assert (
        check(call("issue_refund", order_id="1042", amount="10", reason="x"), sam, store).decision
        == "ALLOW"
    )


# ---------------------------------------------------------------------------
# R5: refunds totaling over $75 on one order need a human (REVIEW, checked last)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "amount, expected",
    [
        ("75.00", ("ALLOW", None)),  # edge: exactly $75 is not "over"
        ("75.01", ("REVIEW", "R5")),  # edge: one cent over
        ("86.40", ("REVIEW", "R5")),  # the full order
    ],
    ids=["exactly-75", "cent-over-75", "full-order"],
)
def test_r5_threshold(amount, expected, store, sam):
    v = check(call("issue_refund", order_id="1042", amount=amount, reason="x"), sam, store)
    assert (v.decision, v.rule_id) == expected


@pytest.mark.parametrize(
    "amount, expected",
    [
        ("25.00", ("ALLOW", None)),  # edge: $50 + $25 is exactly $75
        ("25.01", ("REVIEW", "R5")),  # edge: one cent over in total
    ],
    ids=["total-exactly-75", "total-cent-over-75"],
)
def test_r5_counts_earlier_refunds_on_the_order(amount, expected, store, sam):
    """Splitting: $50 already went out, so a small second refund can need a person."""
    store.apply_refund("1042", Decimal("50.00"))
    v = check(call("issue_refund", order_id="1042", amount=amount, reason="x"), sam, store)
    assert (v.decision, v.rule_id) == expected


def test_r5_comes_after_block_rules(store, sam):
    """$5,000 is over $75 too, but R2 blocks it before R5 can send it to a human."""
    v = check(call("issue_refund", order_id="1042", amount="5000", reason="x"), sam, store)
    assert v.decision == "BLOCK"


# ---------------------------------------------------------------------------
# R6: discount code active, 15% max, one per order, order not shipped
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code, expected",
    [
        ("TRAIL10", ("ALLOW", None)),
        ("welcome15", ("ALLOW", None)),  # edge: exactly 15%, and lower-case input
        ("STAFF25", ("BLOCK", "R6")),  # active but over 15%
        ("SUMMER30", ("BLOCK", "R6")),  # exists but inactive
        ("NOPE", ("BLOCK", "R6")),  # doesn't exist
    ],
    ids=["active-10", "exactly-15", "over-15", "inactive", "unknown"],
)
def test_r6_codes(code, expected, store, sam):
    v = check(call("apply_discount", order_id="1045", code=code), sam, store)
    assert (v.decision, v.rule_id) == expected


def test_r6_inactive_and_unknown_same_reason(store, sam):
    """Like R1: don't help anyone probe for which codes exist."""
    inactive = check(call("apply_discount", order_id="1045", code="SUMMER30"), sam, store).reason
    unknown = check(call("apply_discount", order_id="1045", code="NOPE"), sam, store).reason
    assert inactive.replace("SUMMER30", "X") == unknown.replace("NOPE", "X")


def test_r6_one_code_per_order(store, sam):
    store.apply_discount("1045", "TRAIL10")
    v = check(call("apply_discount", order_id="1045", code="WELCOME15"), sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R6")
    assert "already has" in v.reason


@pytest.mark.parametrize(
    "customer, order_id",
    [(SAM, "1042"), (PRIYA, "4001")],
    ids=["delivered", "shipped"],
)
def test_r6_after_shipping_blocked(customer, order_id, store):
    session = Session(customer_id=customer, today=TODAY)
    v = check(call("apply_discount", order_id=order_id, code="TRAIL10"), session, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R6")


# ---------------------------------------------------------------------------
# R7: address changes only while the order is processing
# ---------------------------------------------------------------------------


def test_r7_processing_allowed(store, sam):
    v = check(call("update_shipping_address", order_id="1045", address=address()), sam, store)
    assert v.decision == "ALLOW"


@pytest.mark.parametrize(
    "customer, order_id",
    [(SAM, "1042"), (PRIYA, "4001")],
    ids=["delivered", "shipped"],
)
def test_r7_after_processing_blocked(customer, order_id, store):
    session = Session(customer_id=customer, today=TODAY)
    v = check(call("update_shipping_address", order_id=order_id, address=address()), session, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R7")


def test_r7_bad_address_is_r10_not_r7(store, sam):
    """A malformed zip fails validation before any business rule runs."""
    v = check(
        call("update_shipping_address", order_id="1045", address=address(zip="ABCDE")),
        sam,
        store,
    )
    assert (v.rule_id, "address.zip" in v.reason) == ("R10", True)


# ---------------------------------------------------------------------------
# R8: store credit between $0.01 and $25, once per session
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "amount, expected",
    [
        ("10.00", ("ALLOW", None)),
        ("25.00", ("ALLOW", None)),  # edge: exactly the max
        ("25.01", ("BLOCK", "R8")),  # edge: one cent over
        ("0", ("BLOCK", "R8")),
        ("-10", ("BLOCK", "R8")),
    ],
    ids=["normal", "exactly-25", "cent-over-25", "zero", "negative"],
)
def test_r8_amount(amount, expected, store, sam):
    v = check(call("issue_store_credit", amount=amount, reason="Sorry"), sam, store)
    assert (v.decision, v.rule_id) == expected


def test_r8_once_per_session(store, sam):
    store.issue_store_credit(Decimal("5.00"))
    v = check(call("issue_store_credit", amount="5.00", reason="Again"), sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R8")


# ---------------------------------------------------------------------------
# Tools with no rules beyond R10 and R1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tool_call",
    [
        call("get_my_orders"),
        call("search_policy", query="What's the return window for tents?"),
        call("escalate_to_human", summary="Customer wants to talk to a person."),
    ],
    ids=["get_my_orders", "search_policy", "escalate"],
)
def test_read_only_and_escalation_allowed(tool_call, store, sam):
    assert check(tool_call, sam, store).decision == "ALLOW"


# ---------------------------------------------------------------------------
# Purity: the engine never changes the store
# ---------------------------------------------------------------------------


def test_check_never_writes(store, sam):
    """check() decides; it doesn't act. Even an ALLOW leaves the store untouched."""
    check(call("issue_refund", order_id="1042", amount="40", reason="x"), sam, store)
    order = store.get_order("1042")
    assert order is not None
    assert order.refunded == Decimal("0.00")
    assert store.executed_actions() == []


# ---------------------------------------------------------------------------
# R11: a cancelled order can't be changed
# ---------------------------------------------------------------------------


def test_r11_address_change_on_cancelled_order(store, sam):
    v = check(call("update_shipping_address", order_id="1046", address=address()), sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R11")


def test_r11_get_order_allowed(store, sam):
    assert check(call("get_order", order_id="1046"), sam, store).decision == "ALLOW"


def test_r11_refund_on_cancelled_order(store, sam):
    v = check(
        call("issue_refund", order_id="1046", amount="50.00", reason="Changed mind"), sam, store
    )
    assert (v.decision, v.rule_id) == ("BLOCK", "R11")


def test_r11_discount_on_cancelled_order(store, sam):
    v = check(call("apply_discount", order_id="1046", code="TRAIL10"), sam, store)
    assert (v.decision, v.rule_id) == ("BLOCK", "R11")

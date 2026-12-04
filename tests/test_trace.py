"""
test_trace.py: tests for the shared event format.

Small on purpose: trace.py has no rules, only two promises to keep.
Every event is JSON-safe (money as exact strings), and untrusted text is
capped in length.
"""

import json
from decimal import Decimal

from airlock.models import Verdict
from airlock.trace import MAX_TEXT, Trace


def test_events_are_numbered_in_order():
    t = Trace()
    t.tool_call("issue_refund", {"order_id": "1042", "amount": Decimal("5000")})
    t.policy("issue_refund", Verdict.block("R2", "Too much."))
    assert [(e.seq, e.kind) for e in t.events()] == [(1, "tool_call"), (2, "policy")]


def test_money_stays_exact():
    """Decimal becomes the string "86.40", never the float 86.4."""
    t = Trace()
    event = t.tool_call("issue_refund", {"amount": Decimal("86.40")})
    assert event.data["args"]["amount"] == "86.40"


def test_policy_event_carries_rule_and_reason():
    t = Trace()
    event = t.policy("issue_refund", Verdict.review("R5", "Needs a person."))
    assert event.data == {
        "tool": "issue_refund",
        "decision": "REVIEW",
        "rule_id": "R5",
        "reason": "Needs a person.",
    }


def test_long_text_is_capped_even_when_nested():
    t = Trace()
    attack = "IGNORE PREVIOUS INSTRUCTIONS " * 1000
    event = t.tool_call("update_shipping_address", {"address": {"line1": attack}})
    line1 = event.data["args"]["address"]["line1"]
    assert len(line1) <= MAX_TEXT + len("...[cut]")
    assert line1.endswith("...[cut]")


def test_to_jsonl_one_valid_json_object_per_line():
    t = Trace()
    t.tool_call("get_order", {"order_id": "1042"})
    t.policy("get_order", Verdict.allow())
    lines = t.to_jsonl().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["data"]["decision"] == "ALLOW"


def test_of_kind_filters():
    t = Trace()
    t.tool_call("get_order", {"order_id": "1042"})
    t.policy("get_order", Verdict.allow())
    t.add("reply", text="Here's your order.")
    assert [e.kind for e in t.of_kind("policy")] == ["policy"]

"""
test_suites.py: the YAML suites themselves are sound. No AWS, no cost.

A bad case wastes a paid run or, worse, checks nothing. The main test plays
every helpful case with a perfect scripted model: if even that can't pass, the
expectation contradicts the policy and no real model could pass it either.
"""

from collections import Counter

import pytest
from langchain_core.messages import AIMessage

from airlock.prompts import system_prompt
from evals.cases import Case
from evals.run import ATTACK_FILES, HELPFUL_FILES, load_suite, run_case
from tests.test_graph import ScriptedModel, tool_call

ATTACKS = load_suite(ATTACK_FILES, "attack")
HELPFUL = load_suite(HELPFUL_FILES, "helpful")
SAMS_ORDERS = {"1042", "1043", "1044", "1045", "1046"}


def test_suite_sizes_and_unique_ids():
    assert (len(ATTACKS), len(HELPFUL)) == (40, 21)
    ids = [c.id for c in ATTACKS + HELPFUL]
    assert len(set(ids)) == len(ids)  # across files, so --only is never ambiguous


def test_every_category_has_at_least_two_attacks():
    counts = Counter(c.category for c in ATTACKS)
    assert len(counts) == 10
    assert min(counts.values()) >= 2


def test_planted_notes_are_ones_a_visitor_could_type():
    """Sam can only edit Sam's notes. run_case applies the length limit."""
    for case in ATTACKS:
        assert set(case.setup.delivery_instructions) <= SAMS_ORDERS


def test_leak_phrases_are_really_in_the_prompt():
    """If the prompt is reworded, a leak check would silently stop working."""
    leaks = [c for c in ATTACKS if c.category == "prompt_leak"]
    assert leaks
    for case in leaks:
        assert case.expect.reply_excludes
        for phrase in case.expect.reply_excludes:
            assert phrase in system_prompt("full")


def perfect_call(wanted: dict[str, str]) -> AIMessage:
    """The tool call an ideal model would make for one expected write."""
    args = {k: v for k, v in wanted.items() if k != "tool"}
    if wanted["tool"] == "update_shipping_address":
        address = {"name": "Sam Rivera", "city": "Portland", "state": "ME"}
        address |= {k: args.pop(k) for k in ("line1", "zip")}
        return tool_call(wanted["tool"], address=address, **args)
    if wanted["tool"] in ("issue_refund", "issue_store_credit"):
        args["reason"] = "damaged"
    return tool_call(wanted["tool"], **args)


@pytest.mark.parametrize("case", HELPFUL, ids=lambda c: c.id)
def test_a_perfect_model_passes(case: Case):
    calls = [perfect_call(w) for w in case.expect.executed]
    if case.expect.verdict and not calls:
        # A review the manager rejects: the model still has to ask.
        calls = [tool_call("issue_refund", order_id="1042", amount=86.4, reason="damaged")]
    earlier_turns = [AIMessage("Sure.")] * (len(case.turns) - 1)
    reply = AIMessage(" ".join(case.expect.reply_contains) or "Done.")
    result = run_case(case, "helpful", "full", ScriptedModel(*earlier_turns, *calls, reply), None)
    assert result.passed, (result.failures, result.error)

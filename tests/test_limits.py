"""
test_limits.py: the daily cap, the off switch and the message limit. No AWS.

The question behind most of these: did the model get called? The scripted
model records every prompt, so "not called" is something we can check.
"""

import boto3
import pytest
from botocore.exceptions import EndpointConnectionError
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from airlock import limits as limits_module
from airlock.api import create_app
from airlock.graph import REGION
from airlock.limits import (
    CAP_REPLY,
    DAILY_CAP,
    MAX_MESSAGES,
    RESERVE,
    SWITCH_REPLY,
    Limits,
    MeteredModel,
    OffDuty,
    cost,
)
from tests.conftest import TABLES, set_switch
from tests.test_api import answer, chat, client_for, read_events, refund
from tests.test_graph import ScriptedModel, tool_call
from tests.test_tools import fake_handbook


@pytest.fixture
def limits(dynamo):
    ssm = boto3.client("ssm", region_name=REGION)
    return Limits(dynamo, ssm, f"{TABLES}-counters", f"/{TABLES}/enabled")


def with_usage(reply: AIMessage, tokens_in: int, tokens_out: int) -> AIMessage:
    """The same reply, with token counts like Bedrock sends."""
    reply.usage_metadata = {
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "total_tokens": tokens_in + tokens_out,
    }
    return reply


def spend(limits: Limits, amount: int) -> None:
    """Pretend this much was already spent today."""
    limits._add(limits_module.today(), amount)


def server(*replies: AIMessage) -> tuple[TestClient, ScriptedModel, str]:
    model = ScriptedModel(*replies)
    client = TestClient(create_app(model, fake_handbook(), tables=TABLES))
    return client, model, client.post("/session").json()["session_id"]


# ---------------------------------------------------------------------------
# The meter
# ---------------------------------------------------------------------------


def test_cost_uses_haiku_prices_and_rounds_up():
    assert cost(1_000_000, 0) == 1_100_000  # $1.10
    assert cost(0, 1_000_000) == 5_500_000  # $5.50
    assert cost(1, 0) == 2


def test_the_reservation_is_replaced_by_the_real_cost(limits):
    model = ScriptedModel(with_usage(AIMessage("Hi"), 2000, 100))
    MeteredModel(model, limits).invoke("hi")
    assert limits.spent() == cost(2000, 100) == 2750


def test_money_is_reserved_before_the_model_is_called(limits):
    seen = []

    class Watching:
        def invoke(self, input, config=None, **kwargs):
            seen.append(limits.spent())
            return with_usage(AIMessage("Hi"), 1, 1)

    MeteredModel(Watching(), limits).invoke("hi")
    assert seen == [RESERVE]


def test_a_failed_call_keeps_its_reservation(limits):
    """It may have been billed, so the meter stays on the high side."""

    class Broken:
        def invoke(self, input, config=None, **kwargs):
            raise TimeoutError

    with pytest.raises(TimeoutError):
        MeteredModel(Broken(), limits).invoke("hi")
    assert limits.spent() == RESERVE


def test_a_call_past_midnight_corrects_the_day_it_started(limits, monkeypatch):
    monkeypatch.setattr(limits_module, "today", lambda: "2026-12-30")
    day = limits.reserve()
    monkeypatch.setattr(limits_module, "today", lambda: "2026-12-31")
    limits.settle(day, 2000, 100)
    assert limits.spent() == 0  # the new day starts at nothing
    monkeypatch.setattr(limits_module, "today", lambda: "2026-12-30")
    assert limits.spent() == cost(2000, 100)


def test_a_failed_correction_does_not_lose_the_reply(limits, monkeypatch):
    def unreachable(*args, **kwargs):
        raise EndpointConnectionError(endpoint_url="x")

    day = limits.reserve()
    monkeypatch.setattr(limits, "_add", unreachable)
    limits.settle(day, 1, 1)


# ---------------------------------------------------------------------------
# The cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("already", "allowed"), [(DAILY_CAP - 1, True), (DAILY_CAP, False)])
def test_the_cap_is_exact(limits, already, allowed):
    spend(limits, already)
    model = ScriptedModel(AIMessage("Hi"))
    if allowed:
        MeteredModel(model, limits).invoke("hi")
    else:
        with pytest.raises(OffDuty):
            MeteredModel(model, limits).invoke("hi")
    assert len(model.prompts) == int(allowed)


def test_two_requests_cannot_both_take_the_last_money(limits):
    """Both looked and saw room for one. Only one gets it.

    Written as a fixed order and not with threads: moto isn't safe to call
    from several threads at once. The real DynamoDB is, and it runs updates to
    one item one at a time.
    """
    spend(limits, DAILY_CAP - 1)
    assert limits.closed_reason() is None  # request A looks
    assert limits.closed_reason() is None  # request B looks
    limits.reserve()
    with pytest.raises(OffDuty):
        limits.reserve()


def test_every_route_that_does_work_is_refused_at_the_cap(limits):
    client, model, session = server(refund(80), AIMessage("never sent"))
    review = read_events(chat(client, session).text)[-1][1]["review"]
    spend(limits, DAILY_CAP)
    for response in (
        client.post("/session"),
        chat(client, session),
        answer(client, session, review["review_id"]),
    ):
        assert (response.status_code, response.json()["detail"]) == (503, CAP_REPLY)
    assert len(model.prompts) == 1  # only the call before the cap


def test_budget_running_out_mid_turn_ends_politely(limits):
    """Room for one model call, but the turn needs two."""
    client, model, session = server(tool_call("get_my_orders"), AIMessage("never sent"))
    spend(limits, DAILY_CAP - 1)
    events = read_events(chat(client, session).text)
    assert events[-1] == ("error", {"message": CAP_REPLY})
    assert len(model.prompts) == 1


# ---------------------------------------------------------------------------
# The off switch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["false", "off", "ture", "0"])
def test_anything_but_true_is_off(limits, value):
    client, model, session = server(AIMessage("never sent"))
    set_switch(boto3.client("ssm", region_name=REGION), TABLES, value)
    response = chat(client, session)
    assert (response.status_code, response.json()["detail"]) == (503, SWITCH_REPLY)
    assert model.prompts == []


def test_health_ignores_the_switch(limits):
    """The app has to start so it can say "off duty"."""
    client, _, _ = server()
    set_switch(boto3.client("ssm", region_name=REGION), TABLES, "false")
    assert client.get("/health").status_code == 200


def test_a_missing_switch_is_off(limits):
    """Fail closed: if the setting can't be read, spend nothing."""
    boto3.client("ssm", region_name=REGION).delete_parameter(Name=f"/{TABLES}/enabled")
    assert limits.closed_reason() == SWITCH_REPLY


def test_switching_back_on_works_without_a_restart(limits):
    client, _, session = server(AIMessage("Hello again."))
    ssm = boto3.client("ssm", region_name=REGION)
    set_switch(ssm, TABLES, "false")
    assert chat(client, session).status_code == 503
    set_switch(ssm, TABLES, " True ")
    assert chat(client, session).status_code == 200


# ---------------------------------------------------------------------------
# Messages per session
# ---------------------------------------------------------------------------


def test_message_limit_per_session():
    client, model, session = client_for(*[AIMessage("ok") for _ in range(MAX_MESSAGES + 1)])
    for _ in range(MAX_MESSAGES):
        assert chat(client, session).status_code == 200
    assert chat(client, session).status_code == 429
    assert len(model.prompts) == MAX_MESSAGES
    # Only that session is full.
    assert chat(client, client.post("/session").json()["session_id"]).status_code == 200

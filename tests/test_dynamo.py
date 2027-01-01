"""
test_dynamo.py: storage in DynamoDB, against a simulated one (moto). No AWS.

What moto can't show is stale reads: it always answers with the latest data.
So those tests check that the code ASKS for consistent reads.
"""

import time
from datetime import date
from decimal import Decimal

import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from airlock.api import create_app
from airlock.dynamo import (
    SESSION_SECONDS,
    DynamoScoreboard,
    DynamoStore,
    make_client,
    open_checkpointer,
)
from airlock.graph import AirlockContext, build_graph, new_turn
from airlock.store import InMemoryStore, Session, StoreConflict
from tests.conftest import TABLES
from tests.test_api import answer, chat, read_events, refund
from tests.test_graph import ScriptedModel
from tests.test_tools import fake_handbook

TABLE = f"{TABLES}-sessions"


def load(client, session_id: str = "s1") -> DynamoStore:
    store = DynamoStore.load(client, TABLE, session_id)
    assert store is not None
    return store


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------


def test_loading_gives_back_exactly_what_was_saved(dynamo):
    DynamoStore.create(dynamo, TABLE, "s1")
    seed = InMemoryStore.from_seed(date.today())
    # Whole objects: every date, price, address and note survived the trip.
    assert load(dynamo).orders_for("C001") == seed.orders_for("C001")
    assert load(dynamo).get_discount_code("TRAIL10") == seed.get_discount_code("TRAIL10")
    assert str(load(dynamo).get_order("1042").total) == "86.40"  # type: ignore[union-attr]


ADDRESS = {
    "name": "Sam",
    "line1": "1 Main",
    "line2": "",
    "city": "X",
    "state": "FL",
    "zip": "33301",
}


@pytest.mark.parametrize(
    "write",
    [
        lambda s: s.apply_refund("1042", Decimal("80.00")),
        lambda s: s.apply_discount("1045", "TRAIL10"),
        lambda s: s.update_address("1045", ADDRESS),
        lambda s: s.issue_store_credit(Decimal("25.00")),
        lambda s: s.set_delivery_instructions("1042", "side door"),
    ],
    ids=["refund", "discount", "address", "credit", "note"],
)
def test_every_write_is_saved(dynamo, write):
    """Compared with the in-memory store doing the same thing."""
    write(DynamoStore.create(dynamo, TABLE, "s1"))
    expected = InMemoryStore.from_seed(date.today())
    write(expected)
    assert load(dynamo).orders_for("C001") == expected.orders_for("C001")
    assert load(dynamo).executed_actions() == expected.executed_actions()


def test_unknown_session_is_none(dynamo):
    assert DynamoStore.load(dynamo, TABLE, "nope") is None


def test_expired_session_is_none_even_before_dynamodb_deletes_it(dynamo, monkeypatch):
    DynamoStore.create(dynamo, TABLE, "s1")
    later = time.time() + SESSION_SECONDS + 1
    monkeypatch.setattr("airlock.dynamo.time.time", lambda: later)
    assert DynamoStore.load(dynamo, TABLE, "s1") is None


def test_reads_ask_for_the_latest_data():
    """DynamoDB's default can be a moment old, and so can the checkpointer's."""

    class Recorder:
        def get_item(self, **request):
            self.request = request
            return {}

    client = Recorder()
    DynamoStore.load(client, TABLE, "s1")
    assert client.request["ConsistentRead"] is True


def test_checkpointer_asks_for_the_latest_data(dynamo):
    asked = []
    saver = open_checkpointer(f"{TABLES}-checkpoints")
    saver.client.meta.events.register(
        "provide-client-params.dynamodb.*", lambda params, **_: asked.append(params)
    )
    saver.get_tuple({"configurable": {"thread_id": "s1"}})
    assert asked and all(params["ConsistentRead"] is True for params in asked)


# ---------------------------------------------------------------------------
# Two requests at once
# ---------------------------------------------------------------------------


def test_two_copies_cannot_both_refund(dynamo):
    DynamoStore.create(dynamo, TABLE, "s1")
    a, b = load(dynamo), load(dynamo)  # both read: $0 refunded
    a.apply_refund("1042", Decimal("75"))
    with pytest.raises(StoreConflict):
        b.apply_refund("1042", Decimal("70"))
    assert len(load(dynamo).executed_actions()) == 1
    # B's copy was refreshed: it shows A's $75 and not its own refused $70.
    assert b.get_order("1042").balance == Decimal("11.40")  # type: ignore[union-attr]


def test_writes_to_different_orders_still_clash(dynamo):
    """One version for the whole store, because R9 and R8 span orders."""
    DynamoStore.create(dynamo, TABLE, "s1")
    a, b = load(dynamo), load(dynamo)
    a.apply_refund("1042", Decimal("5"))
    with pytest.raises(StoreConflict):
        b.apply_refund("1043", Decimal("5"))


def test_one_copy_can_write_several_times(dynamo):
    store = DynamoStore.create(dynamo, TABLE, "s1")
    store.apply_refund("1042", Decimal("5"))
    store.apply_refund("1042", Decimal("6"))
    assert load(dynamo).get_order("1042").refunded == Decimal("11")  # type: ignore[union-attr]


def test_other_database_errors_are_not_called_conflicts(dynamo):
    store = DynamoStore.create(dynamo, TABLE, "s1")
    dynamo.delete_table(TableName=TABLE)
    with pytest.raises(ClientError):
        store.apply_refund("1042", Decimal("5"))


def test_agent_recovers_from_a_clash(dynamo):
    """The whole path: both policy checks pass, the database refuses, the
    model asks again, and the policy now sees the first refund."""
    DynamoStore.create(dynamo, TABLE, "s1")
    ours, other_tab = load(dynamo), load(dynamo)
    other_tab.apply_refund("1042", Decimal("75"))

    model = ScriptedModel(refund(75), refund(75), AIMessage("Already refunded."))
    ctx = AirlockContext(Session("C001", date.today()), ours, model)
    result = build_graph().invoke(
        new_turn("refund $75", "full"), {"configurable": {"thread_id": "t"}}, context=ctx
    )
    answers = [m.content for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [str(text).split(":")[0] for text in answers] == ["NOT CONFIRMED", "BLOCKED"]
    assert len(load(dynamo).executed_actions()) == 1


# ---------------------------------------------------------------------------
# The API on DynamoDB: every create_app here is a different server
# ---------------------------------------------------------------------------


def server(*replies: AIMessage) -> tuple[TestClient, ScriptedModel]:
    model = ScriptedModel(*replies)
    return TestClient(create_app(model, fake_handbook(), tables=TABLES)), model


def test_a_refund_paused_on_one_server_finishes_on_another(dynamo):
    first, _ = server(refund(80))
    session = first.post("/session").json()["session_id"]
    review = read_events(chat(first, session, "refund $80").text)[-1][1]["review"]

    second, model = server(AIMessage("Refunded."))
    events = read_events(answer(second, session, review["review_id"]).text)
    assert events[-1][1]["status"] == "complete"
    assert "refund $80" in str(model.prompts[0])  # the conversation came along
    assert load(dynamo, session).get_order("1042").refunded == Decimal("80")  # type: ignore[union-attr]


def test_scoreboard_adds_up_across_servers(dynamo):
    first, _ = server(refund(5000), AIMessage("No."))
    second, _ = server(refund(5000), AIMessage("No."))
    for client in (first, second):
        chat(client, client.post("/session").json()["session_id"])
    assert first.get("/scoreboard").json() == {"full": {"blocked": 2}}


def test_a_failed_count_does_not_break_the_reply(dynamo):
    DynamoScoreboard(make_client(), "no-such-table").add("full", "blocked")

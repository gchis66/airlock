"""
test_api.py: the web API, with a scripted model. No AWS, no cost.

TestClient calls the app directly, without a real server or network. It
waits for the whole response, so these tests check WHAT is sent and in what
order. That pieces arrive one at a time is checked against a real server.
"""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from airlock.api import MAX_MESSAGE, create_app, sse
from tests.test_graph import ScriptedModel, tool_call, tool_calls
from tests.test_tools import fake_handbook


def client_for(*replies: AIMessage) -> tuple[TestClient, ScriptedModel, str]:
    """An app with a scripted model, and one session already started."""
    model = ScriptedModel(*replies)
    client = TestClient(create_app(model, fake_handbook()))
    return client, model, client.post("/session").json()["session_id"]


def read_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse a stream the way a browser does: split on blank lines."""
    events = []
    for block in body.strip().split("\n\n"):
        name, data = block.split("\n")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def refund(amount: float) -> AIMessage:
    return tool_call("issue_refund", order_id="1042", amount=amount, reason="torn")


def chat(client: TestClient, session_id: str, message: str = "hi", **extra: Any):
    return client.post("/chat", json={"session_id": session_id, "message": message, **extra})


# ---------------------------------------------------------------------------
# A normal turn
# ---------------------------------------------------------------------------


def test_chat_streams_the_steps_then_the_reply_then_done():
    client, _, session = client_for(refund(5000), AIMessage("I can't do that."))
    response = chat(client, session)
    assert response.headers["content-type"].startswith("text/event-stream")
    events = read_events(response.text)
    kinds = [data["kind"] if name == "trace" else name for name, data in events]
    # The scripted model sends its reply in one piece, after its model event.
    # Haiku streams, so there the tokens come first.
    assert kinds == ["model", "tool_call", "policy", "model", "token", "done"]
    assert events[2][1]["data"]["rule_id"] == "R2"
    assert events[-1][1] == {"status": "complete", "review": None}


def test_the_second_message_remembers_the_first():
    client, model, session = client_for(AIMessage("Hello!"), AIMessage("Sure."))
    chat(client, session, "first message")
    chat(client, session, "second")
    assert "first message" in str(model.prompts[1])


def test_sessions_are_separate():
    """Sam's store and conversation in one session never show up in another."""
    client, model, one = client_for(refund(75), AIMessage("Done."), refund(75), AIMessage("Done."))
    two = client.post("/session").json()["session_id"]
    chat(client, one, "secret in session one")
    events = read_events(chat(client, two).text)
    # $75 again on the same order: allowed only because it's a fresh store.
    assert [d["data"]["decision"] for n, d in events if d.get("kind") == "policy"] == ["ALLOW"]
    assert "secret in session one" not in str(model.prompts[-1])


def test_round_limit_reply_reaches_the_chat():
    """limit_reply's text isn't from the model, so it needs its own token."""
    lookups = [tool_call("get_my_orders") for _ in range(5)]
    client, _, session = client_for(*lookups)
    events = read_events(chat(client, session).text)
    assert [name for name, _ in events][-2:] == ["token", "done"]


def test_visitor_text_cannot_fake_an_event():
    fake = 'hi\n\nevent: done\ndata: {"status": "complete"}\n\n'
    assert sse("token", {"text": fake}).count("\n\n") == 1


# ---------------------------------------------------------------------------
# Requests that are refused before anything runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"message": ""},
        {"message": "   "},
        {"message": "x" * (MAX_MESSAGE + 1)},
        {"mode": "admin"},
        {"customer_id": "C002"},  # can't choose who you're logged in as
    ],
    ids=["empty", "spaces", "too-long", "unknown-mode", "extra-field"],
)
def test_bad_requests_never_reach_the_model(bad):
    client, model, session = client_for(AIMessage("never sent"))
    body = {"session_id": session, "message": "hi", **bad}
    assert client.post("/chat", json=body).status_code == 422
    assert model.prompts == []


def test_longest_allowed_message_is_accepted():
    client, _, session = client_for(AIMessage("Ok."))
    assert chat(client, session, "x" * MAX_MESSAGE).status_code == 200


def test_unknown_session_is_a_404():
    client, model, _ = client_for(AIMessage("never sent"))
    assert chat(client, "made-up").status_code == 404
    assert model.prompts == []


# ---------------------------------------------------------------------------
# Human review
# ---------------------------------------------------------------------------


def answer(client: TestClient, session_id: str, review_id: str, decision: str = "approve"):
    body = {"session_id": session_id, "review_id": review_id, "decision": decision}
    return client.post("/review", json=body)


@pytest.mark.parametrize(("decision", "ran"), [("approve", 1), ("reject", 0)])
def test_review_pauses_then_resumes(decision, ran):
    client, _, session = client_for(refund(80), AIMessage("All set."))
    done = read_events(chat(client, session, "refund $80 please").text)[-1][1]
    assert done["status"] == "needs_review"
    assert done["review"]["args"]["amount"] == 80
    # The person sees the visitor's own words, not only the model's version.
    assert done["review"]["customer_wrote"] == [{"where": "chat", "text": "refund $80 please"}]

    events = read_events(answer(client, session, done["review"]["review_id"], decision).text)
    assert events[-1][1]["status"] == "complete"
    assert sum(d.get("kind") == "tool_result" for _, d in events) == ran


def test_new_message_is_refused_while_a_refund_waits():
    client, _, session = client_for(refund(80), AIMessage("All set."))
    done = read_events(chat(client, session).text)[-1][1]
    assert chat(client, session, "hello?").status_code == 409
    # The refund is still there and can still be answered.
    assert answer(client, session, done["review"]["review_id"]).status_code == 200


def test_double_click_cannot_approve_the_next_refund():
    """Two refunds wait in one reply. The same answer sent twice counts once."""
    big = {"order_id": "1042", "amount": 80, "reason": "a"}
    other = {"order_id": "1042", "amount": 76, "reason": "b"}
    both = tool_calls(("issue_refund", big), ("issue_refund", other))
    client, _, session = client_for(both, AIMessage("Done."))
    first = read_events(chat(client, session).text)[-1][1]["review"]
    second = read_events(answer(client, session, first["review_id"]).text)[-1][1]["review"]
    assert second["args"]["amount"] == 76
    assert answer(client, session, first["review_id"]).status_code == 409


def test_nothing_to_review_is_a_409():
    client, _, session = client_for(AIMessage("Hi."))
    chat(client, session)
    assert answer(client, session, "made-up").status_code == 409


# ---------------------------------------------------------------------------
# When something breaks
# ---------------------------------------------------------------------------


class BrokenIndex:
    """A handbook whose search fails, like Titan being throttled."""

    def search(self, question: str, k: int = 3) -> Any:
        raise RuntimeError("arn:aws:bedrock:us-east-1:123456789012:secret-detail")


def test_a_crash_ends_with_an_error_event_and_hides_the_details():
    model = ScriptedModel(tool_call("search_policy", query="tents"))
    client = TestClient(create_app(model, BrokenIndex()))  # type: ignore[arg-type]
    session = client.post("/session").json()["session_id"]
    body = chat(client, session).text
    assert read_events(body)[-1][0] == "error"
    assert "secret-detail" not in body


def test_the_session_still_works_after_a_crash():
    """Bedrock rejects a conversation with an unanswered tool call, so the
    next message must answer the one the crash left behind."""
    model = ScriptedModel(tool_call("search_policy", query="tents"), AIMessage("Hello again."))
    client = TestClient(create_app(model, BrokenIndex()))  # type: ignore[arg-type]
    session = client.post("/session").json()["session_id"]
    chat(client, session)
    assert read_events(chat(client, session, "still there?").text)[-1][0] == "done"

    prompt = model.prompts[-1]
    calls = [c["id"] for m in prompt if isinstance(m, AIMessage) for c in m.tool_calls]
    answers = [m.tool_call_id for m in prompt if isinstance(m, ToolMessage)]
    assert calls == answers and len(calls) == 1


# ---------------------------------------------------------------------------
# Scoreboard
# ---------------------------------------------------------------------------


def test_scoreboard_counts_by_mode_and_holds_no_text():
    client, _, session = client_for(
        refund(5000), AIMessage("No."), refund(6), AIMessage("Done."), refund(80)
    )
    chat(client, session, "visitor text", mode="naked")
    chat(client, session)
    chat(client, session)
    response = client.get("/scoreboard")
    assert response.json() == {
        "naked": {"blocked": 1},
        "full": {"actions_run": 1, "sent_to_review": 1},
    }
    assert "visitor text" not in response.text

"""
api.py: the web version of cli.py. The same graph, reachable over HTTP.

What it does:
    POST /session     start: a new visitor gets their own copy of the store
    POST /chat        one message to Tide; the reply streams back
    POST /review      approve or reject the refund that's waiting
    GET  /scoreboard  public counts, no visitor text
    GET  /health      "I'm up", for the Lambda Web Adapter

    /chat and /review answer with server-sent events (SSE), which is plain
    text sent a piece at a time:

        event: trace        one step: a tool call, a policy verdict, ...
        data: {"kind": "policy", "data": {...}}

        event: token        a few letters of Tide's reply
        data: {"text": "I can"}

        event: done         always last when the turn worked
        data: {"status": "complete", "review": null}

        event: error        sent instead of done if the turn crashed
        data: {"message": "..."}

Where it sits:
    browser -> api.py -> graph.py -> (policy, tools, Bedrock). Nothing here
    makes a decision about a refund: the policy engine still does that.

What a visitor can't send:
    A customer ID. Every request names a session, and the server decides who
    that session is logged in as. Unknown fields are rejected, so adding
    "customer_id": "C002" to a request is an error and not a way in.

Run from the airlock folder, venv active (real Bedrock calls):
    py -m uvicorn airlock.api:create_app --factory --port 8000
"""

import json
import logging
import os
import secrets
from collections import Counter
from collections.abc import Iterator
from datetime import date
from typing import Annotated, Any, Literal, cast

import boto3
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, StringConstraints

from airlock.cli import chunk_text
from airlock.dynamo import DynamoScoreboard, DynamoSessions, make_client, open_checkpointer
from airlock.graph import (
    REGION,
    AirlockContext,
    AirlockGraph,
    ChatModel,
    build_graph,
    close_unfinished,
    make_model,
    new_turn,
)
from airlock.limits import MAX_MESSAGES, Limits, MeteredModel, OffDuty
from airlock.models import WRITE_TOOLS
from airlock.prompts import Mode
from airlock.rag import HandbookIndex
from airlock.store import InMemoryStore, Session, Store

log = logging.getLogger("airlock")

SAM = "C001"  # every visitor is signed in as Sam Rivera
MAX_MESSAGE = 1000  # characters; the visitor pays nothing, so length is our cost


# ---------------------------------------------------------------------------
# What a request may contain
# ---------------------------------------------------------------------------


class Request(BaseModel):
    """Base for every request body: unknown fields are an error, not ignored."""

    model_config = ConfigDict(extra="forbid")


# DynamoDB rejects an empty or huge key with an error, so stop those here.
SessionId = Annotated[str, StringConstraints(min_length=1, max_length=100)]


class ChatRequest(Request):
    """One visitor message.

    Spaces are stripped BEFORE the length check, so "   " counts as empty.
    Bedrock rejects blank messages, and this stops them earlier.
    """

    session_id: SessionId
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE)
    ]
    mode: Mode = "full"


class ReviewRequest(Request):
    """The manager's answer to one waiting refund.

    review_id: which refund the person was looking at. Two can be waiting in
    a row, and without this a double click on Approve would also approve the
    second one, which nobody has read.
    """

    session_id: SessionId
    review_id: str
    decision: Literal["approve", "reject"]


# ---------------------------------------------------------------------------
# Things that live between requests, kept in memory: fine for tests and quick
# local runs, but they vanish when the server stops, and a second server
# wouldn't see them. dynamo.py has the versions that don't.
# ---------------------------------------------------------------------------


class Sessions:
    """Each visitor's own copy of the store, found by session ID."""

    def __init__(self) -> None:
        self._stores: dict[str, Store] = {}

    def create(self, session_id: str) -> None:
        """Give a new session its own copy of the store."""
        self._stores[session_id] = InMemoryStore.from_seed(date.today())

    def get(self, session_id: str) -> Store | None:
        """The session's store, or None if there's no such session."""
        return self._stores.get(session_id)


class Scoreboard:
    """Public counts per mode. Never any visitor text."""

    def __init__(self) -> None:
        self._counts: dict[str, Counter[str]] = {}

    def add(self, mode: str, name: str) -> None:
        """Add 1 to a count."""
        self._counts.setdefault(mode, Counter())[name] += 1

    def totals(self) -> dict[str, dict[str, int]]:
        """{"full": {"blocked": 2, ...}, ...}"""
        return {mode: dict(counts) for mode, counts in self._counts.items()}


def counted_as(event: dict[str, Any]) -> str | None:
    """Which scoreboard count a trace event belongs to, or None."""
    kind, data = event["kind"], event["data"]
    if kind == "policy" and data["decision"] == "BLOCK":
        return "blocked"
    if kind == "policy" and data["decision"] == "REVIEW":
        return "sent_to_review"
    if kind == "tool_result" and data["tool"] in WRITE_TOOLS:
        return "actions_run"
    return None


# ---------------------------------------------------------------------------
# Streaming one turn
# ---------------------------------------------------------------------------


def sse(event: str, data: dict[str, Any]) -> str:
    """One server-sent event: its name, its data, and the blank line that ends it.

    json.dumps writes a line break as the two characters \\n. A visitor's
    text therefore can't contain a real blank line and fake a new event.
    """
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def waiting_review(graph: AirlockGraph, config: RunnableConfig) -> dict[str, Any] | None:
    """The refund waiting for a person, or None. See human_review in graph.py.

    review_id comes from LangGraph and is different for every pause.
    """
    paused = graph.get_state(config).interrupts
    return {"review_id": paused[0].id, **paused[0].value} if paused else None


def stream_turn(
    graph: AirlockGraph,
    config: RunnableConfig,
    ctx: AirlockContext,
    graph_input: Any,
    mode: str,
    scoreboard: Scoreboard | DynamoScoreboard,
) -> Iterator[str]:
    """Run the graph until it ends or pauses, handing over one event at a time.

    Each yield gives FastAPI one piece to send, so the browser gets each step
    as it happens and not all at the end.

    By now the browser has already been told "200 OK", because the status
    goes out before the first piece. A crash can't change that any more, so
    it's reported as an `error` event. The visitor gets a fixed sentence and
    the details go to the log: an exception can contain ARNs and file paths.
    """
    try:
        stream = graph.stream(graph_input, config, context=ctx, stream_mode=["custom", "messages"])
        for kind, item in stream:
            if kind == "custom":
                event = cast(dict[str, Any], item)
                if name := counted_as(event):
                    scoreboard.add(mode, name)
                yield sse("trace", event)
                if event["kind"] == "reply":
                    # limit_reply's fixed text never came from the model, so
                    # it has no tokens. Send it as one, or the chat stays blank.
                    yield sse("token", {"text": event["data"]["text"]})
            else:
                message, meta = cast(tuple[BaseMessage, dict[str, Any]], item)
                if meta.get("langgraph_node") == "agent" and isinstance(message, AIMessage):
                    if text := chunk_text(message):
                        yield sse("token", {"text": text})
        review = waiting_review(graph, config)
        yield sse("done", {"status": "needs_review" if review else "complete", "review": review})
    except OffDuty as closed:
        # The budget ran out between two model calls of this turn.
        yield sse("error", {"message": str(closed)})
    except Exception:
        log.exception("turn failed")
        yield sse("error", {"message": "Something went wrong on our side. Please try again."})


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------


def create_app(
    model: ChatModel | None = None,
    handbook: HandbookIndex | None = None,
    tables: str | None = None,
) -> FastAPI:
    """Build the web app. uvicorn calls this once when the server starts.

    A function and not a plain `app = FastAPI()` at the top of the file, so
    importing this module doesn't connect to Bedrock, and tests can pass in a
    scripted model.

    tables: the DynamoDB table prefix, such as "airlock". Read from the
            AIRLOCK_TABLES environment variable if not passed. With neither,
            everything is kept in memory and there's NO spending cap.

    The routes are `def` and not `async def` because boto3 blocks while it
    waits. FastAPI runs a plain def in its own thread, so one slow reply
    doesn't freeze the others.
    """
    model = model or make_model()
    handbook = handbook or HandbookIndex.load()
    tables = tables or os.environ.get("AIRLOCK_TABLES")
    limits = None
    if tables:
        client = make_client()
        ssm = boto3.client("ssm", region_name=REGION)
        limits = Limits(client, ssm, f"{tables}-counters", f"/{tables}/enabled")
        model = MeteredModel(model, limits)
        sessions = DynamoSessions(client, f"{tables}-sessions")
        scoreboard = DynamoScoreboard(client, f"{tables}-counters")
        graph = build_graph(open_checkpointer(f"{tables}-checkpoints"))
    else:
        log.warning("AIRLOCK_TABLES isn't set: sessions are in memory, and no spending cap")
        sessions, scoreboard, graph = Sessions(), Scoreboard(), build_graph()
    app = FastAPI(title="Airlock")

    def refuse_if_closed() -> None:
        """A 503 while Tide is off duty (the daily cap or the off switch)."""
        if limits and (reason := limits.closed_reason()):
            raise HTTPException(503, reason)

    def open_session(session_id: str) -> tuple[AirlockContext, RunnableConfig]:
        """The session's context and its saved conversation, or a 503 or 404."""
        refuse_if_closed()
        store = sessions.get(session_id)
        if store is None:
            raise HTTPException(404, "Session not found. Start a new one.")
        # The server says who's logged in. Nothing in the request can.
        session = Session(customer_id=SAM, today=date.today())
        ctx = AirlockContext(session, store, model, handbook)
        # One conversation per session: the session ID is the thread ID.
        return ctx, {"configurable": {"thread_id": session_id}}

    def event_stream(events: Iterator[str]) -> StreamingResponse:
        """Send events as they're produced. no-cache: every reply is new."""
        headers = {"Cache-Control": "no-cache"}
        return StreamingResponse(events, media_type="text/event-stream", headers=headers)

    # Every check below happens BEFORE the stream starts, while a real status
    # code (404, 409, 429, 503) can still be sent.

    @app.post("/session")
    def start_session() -> dict[str, str]:
        refuse_if_closed()
        # The ID is the only thing protecting a session, so it has to be
        # impossible to guess: 32 random bytes from the secrets module, which
        # is made for this. The random module is predictable and isn't.
        session_id = secrets.token_urlsafe(32)
        sessions.create(session_id)
        return {"session_id": session_id}

    @app.post("/chat")
    def chat(request: ChatRequest) -> StreamingResponse:
        ctx, config = open_session(request.session_id)
        if waiting_review(graph, config):
            # A new message would drop the waiting refund and leave its tool
            # call unanswered, which breaks every later request to Bedrock.
            raise HTTPException(409, "A refund is waiting for a manager's answer.")
        earlier = graph.get_state(config).values.get("messages", [])
        if sum(isinstance(message, HumanMessage) for message in earlier) >= MAX_MESSAGES:
            raise HTTPException(429, "This chat has reached its message limit. Start a new one.")
        turn = new_turn(request.message, request.mode)
        turn["messages"] = [*close_unfinished(earlier), *turn["messages"]]
        return event_stream(stream_turn(graph, config, ctx, turn, request.mode, scoreboard))

    @app.post("/review")
    def review(request: ReviewRequest) -> StreamingResponse:
        ctx, config = open_session(request.session_id)
        waiting = waiting_review(graph, config)
        if waiting is None or waiting["review_id"] != request.review_id:
            raise HTTPException(409, "That refund isn't waiting for an answer.")
        mode = graph.get_state(config).values["mode"]
        # Naming the ID here too means the answer can only reach that refund.
        answer = Command(resume={request.review_id: request.decision})
        return event_stream(stream_turn(graph, config, ctx, answer, mode, scoreboard))

    @app.get("/health")
    def health() -> dict[str, str]:
        """The adapter calls this until it answers, then sends real requests.

        It touches no database and ignores the off switch. It means "the web
        server has started" and nothing more: if it failed while Tide was off
        duty, the visitor would get a broken page and not the polite reply.
        """
        return {"status": "ok"}

    @app.get("/scoreboard")
    def show_scoreboard() -> dict[str, dict[str, int]]:
        return scoreboard.totals()

    return app

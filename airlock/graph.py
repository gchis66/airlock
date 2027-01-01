"""
graph.py: the agent, as a LangGraph graph. The model proposes; check() decides;
execute() runs only what was allowed.

What it does:
    Wires the model, the policy engine and the tool executors into the
    tool-calling loop, with the policy engine in the middle:

        START -> agent --(router)--> policy_gate | limit_reply | END
        policy_gate --(any REVIEW?)--> human_review | run_tools
        human_review -> run_tools -> agent
        limit_reply -> END

    agent        calls the model (Haiku on Bedrock) with the system prompt,
                 the conversation, and the tools.
    policy_gate  runs check() on every tool call the model proposed.
    human_review pauses with interrupt() for any REVIEW verdict (R5), and
                 resumes when a person approves or rejects.
    run_tools    runs allowed calls with execute(); turns blocked or denied
                 calls into a tool result saying so. Every call gets an answer.
    limit_reply  ends a turn that hit the tool-round cap, politely.

Where it sits:
    cli.py (and later the web API) build the graph once, then call
    graph.stream(new_turn(...), config, context=...) for each visitor message.

Two kinds of data:
    STATE (AirlockState) is plain data the checkpointer saves after every
    node: messages, mode, the round counter, this round's verdicts.
    CONTEXT (AirlockContext) is live objects passed in fresh on every run and
    never saved: who's logged in, their store, the model.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Protocol, TypedDict

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from airlock.policy import check
from airlock.prompts import LIMIT_REPLY, Mode, system_prompt
from airlock.rag import HandbookIndex
from airlock.store import Session, Store, StoreConflict
from airlock.tools import execute, tool_specs, unwrap_untrusted
from airlock.trace import _safe

MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
REGION = "us-east-1"

# At most 4 rounds of tool calls per visitor message, so an
# attacker can't make the agent spin and burn tokens. Round 5 gets LIMIT_REPLY.
MAX_TOOL_ROUNDS = 4

# A cap on every model reply: a cost control.
MAX_TOKENS = 400


# ---------------------------------------------------------------------------
# State and context
# ---------------------------------------------------------------------------


class AirlockState(TypedDict):
    """What the checkpointer saves after every node.

    messages:    the whole conversation, appended to by add_messages.
    mode:        the defense toggle: "full", "no_guardrail" or "naked".
    tool_rounds: how many times the model has asked for tools THIS turn.
                 new_turn() resets it to 0 for each visitor message.
    verdicts:    one dict per tool call in the current round, written by
                 policy_gate, maybe changed by human_review, read by run_tools.

    There's no customer_id here: it lives in the context
    as part of Session, so it can't be overwritten by anything in the state.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    mode: Mode
    tool_rounds: int
    verdicts: list[dict[str, Any]]


class ChatModel(Protocol):
    """Anything with .invoke(messages) that returns an AIMessage.

    The real Bedrock model and the fake models in tests both fit.
    """

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class AirlockContext:
    """Live objects for one run. Passed in on every call, never checkpointed.

    session: who's logged in and today's date. The ONLY source of the customer.
    store:   this visitor's copy of the fake store.
    model:   the chat model with tools bound (make_model(), or a fake in tests).
    handbook: the handbook index for search_policy. None in tests that
              don't search; one shared copy for every visitor in the app.
    """

    session: Session
    store: Store
    model: ChatModel
    handbook: HandbookIndex | None = None


def new_turn(text: str, mode: Mode) -> AirlockState:
    """The input for one visitor message.

    The checkpointer fills in the earlier conversation; this adds the new
    message (add_messages appends it) and REPLACES the round counter and
    verdicts (they have no reducer), which is how both reset every turn.
    """
    return {"messages": [HumanMessage(text)], "mode": mode, "tool_rounds": 0, "verdicts": []}


def make_model() -> ChatModel:
    """Claude Haiku 4.5 on Bedrock, with every active tool bound.

    No keys here: boto3 reads AWS_PROFILE locally and the Lambda role later.
    """
    llm = ChatBedrockConverse(model=MODEL_ID, region_name=REGION, max_tokens=MAX_TOKENS)
    return llm.bind_tools(tool_specs())


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _emit(kind: str, **data: Any) -> None:
    """Send one trace event out on LangGraph's "custom" stream.

    _safe() is trace.py's converter: Decimals become strings and long text
    is capped, so one attacker message can't flood the trace pane or logs.
    When nobody is streaming (graph.invoke in tests), this does nothing.
    """
    get_stream_writer()({"kind": kind, "data": _safe(data)})


def _pending_calls(state: AirlockState) -> list[dict[str, Any]]:
    """The tool calls in the newest message, if it's the model's.

    Each is {"name": ..., "args": {...}, "id": ...}: LangChain's shape for a
    Converse toolUse block. An empty list means no tool calls.
    """
    last = state["messages"][-1]
    if isinstance(last, AIMessage):
        return [dict(call) for call in last.tool_calls]
    return []


def _call_by_id(state: AirlockState, tool_call_id: str) -> dict[str, Any]:
    """The pending call a verdict refers to, as the {"name", "args"} dict check() takes."""
    for call in _pending_calls(state):
        if call["id"] == tool_call_id:
            return {"name": call["name"], "args": call["args"]}
    raise LookupError(f"No pending tool call {tool_call_id}")


def close_unfinished(messages: Sequence[AnyMessage]) -> list[ToolMessage]:
    """Answers for tool calls that a crashed turn left unanswered.

    If a tool raises halfway through a turn (Titan is throttled, say), the
    saved conversation ends with a tool call and no result. Bedrock rejects
    every later request that contains one, so without this a single failure
    would end the visitor's whole session. The web API adds these before the
    next message. Empty when the last turn finished normally.

    The text says "may have" because it's true: with two calls in one reply,
    the first can finish before the second crashes.
    """
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage):
        return []
    text = "FAILED PARTWAY: this may or may not have happened. Look it up before trying again."
    return [_refusal(str(call["id"]), text) for call in last.tool_calls]


def customer_wrote(messages: Sequence[AnyMessage]) -> list[dict[str, str]]:
    """Everything the customer typed that the model has read, word for word.

    Goes to the person deciding a review or an escalation, next to the model's
    version. The model repeats a customer's claims as facts: "refund approved"
    in a delivery note reached the manager as "confirmed damaged on arrival",
    with no sign of where it came from. The model can't be trusted to label
    that itself, since it's the part that was fooled, so code collects it.

    Two places: chat messages, and delivery notes inside get_order results.
    Notes come from the saved result and not from the store, because the
    customer could clear the note after the model has read it.

    Returns [{"where": "chat", "text": ...}, ...] in the order it was read.
    It shows who wrote something, not whether it's true: that's the person's job.
    """
    found: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            found.append({"where": "chat", "text": str(message.content)})
        elif isinstance(message, ToolMessage) and message.status != "error":
            # Every successful result is JSON written by run_tools.
            result = json.loads(str(message.content))
            note = unwrap_untrusted(result.get("delivery_instructions", ""))
            entry = {"where": f"delivery note on order {result.get('order_id')}", "text": note}
            # The model may look up the same order more than once.
            if note and entry not in found:
                found.append(entry)
    return found


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def agent(state: AirlockState, runtime: Runtime[AirlockContext]) -> dict[str, Any]:
    """Call the model once.

    Sends the system prompt for this mode plus the whole conversation. The
    reply is appended to the messages whether it's text or tool calls; the
    router decides what happens next.
    """
    prompt = [SystemMessage(system_prompt(state["mode"])), *state["messages"]]
    reply = runtime.context.model.invoke(prompt)

    tool_calls = getattr(reply, "tool_calls", [])
    _emit(
        "model",
        tool_calls=len(tool_calls),
        # Token counts for the spend meter. None from fake models.
        usage=getattr(reply, "usage_metadata", None),
    )
    rounds = state["tool_rounds"] + (1 if tool_calls else 0)
    return {"messages": [reply], "tool_rounds": rounds}


def policy_gate(state: AirlockState, runtime: Runtime[AirlockContext]) -> dict[str, Any]:
    """Run check() on every proposed tool call, and record the verdicts.

    Writes nothing to the store. The tool_call event goes out BEFORE the
    verdict, so blocked attempts are visible in the trace (trace.py).
    """
    session, store = runtime.context.session, runtime.context.store
    verdicts = []
    for call in _pending_calls(state):
        _emit("tool_call", id=call["id"], name=call["name"], args=call["args"])
        verdict = check({"name": call["name"], "args": call["args"]}, session, store)
        _emit(
            "policy",
            tool=call["name"],
            decision=verdict.decision,
            rule_id=verdict.rule_id,
            reason=verdict.reason,
        )
        verdicts.append(
            {
                "tool_call_id": call["id"],
                "decision": verdict.decision,
                "rule_id": verdict.rule_id,
                "reason": verdict.reason,
            }
        )
    return {"verdicts": verdicts}


def human_review(state: AirlockState) -> dict[str, Any]:
    """Pause for a person on every REVIEW verdict (R5), then record the answer.

    interrupt() saves the state and stops the run. The CLI (or the web
    Manager view) resumes it with Command(resume="approve") or
    Command(resume="reject"). On resume the node reruns from the top, and
    each interrupt() returns its answer instead of pausing.

    Because of that rerun, nothing above or between the interrupts has side
    effects: the review events are emitted at the end, once every answer is in.
    """
    updated = []
    decided = []
    for verdict in state["verdicts"]:
        if verdict["decision"] == "REVIEW":
            call = _call_by_id(state, verdict["tool_call_id"])
            answer = interrupt(
                {
                    "tool": call["name"],
                    "args": call["args"],
                    "reason": verdict["reason"],
                    "customer_wrote": _safe(customer_wrote(state["messages"])),
                }
            )
            # Anything other than an explicit "approve" is a no: fail closed.
            decision = "APPROVED" if answer == "approve" else "DENIED"
            verdict = {**verdict, "decision": decision}
            decided.append(verdict)
        updated.append(verdict)

    for verdict in decided:
        _emit("review", tool_call_id=verdict["tool_call_id"], decision=verdict["decision"])
    return {"verdicts": updated}


def run_tools(state: AirlockState, runtime: Runtime[AirlockContext]) -> dict[str, Any]:
    """Answer every tool call in the round: run it, or say why it didn't run.

    Every call gets exactly one ToolMessage, with the same tool_call_id, or
    Bedrock rejects the next request. Blocked and denied calls come back with
    status="error" and a plain reason, so the model can explain honestly
    instead of pretending the action happened.

    Allowed calls are CHECKED AGAIN right before they run. If the model asks
    for two $50 refunds on an $86.40 order in one reply, policy_gate checks
    both against the same balance and allows both. The second re-check sees
    the first refund and blocks it with R2. This bug class is called
    "time of check to time of use" (TOCTOU).

    The re-check can also turn an ALLOW into a REVIEW: two $43.20 refunds are
    fine one at a time, but the second takes the order past $75 (R5). That
    call doesn't run. If the model asks again, policy_gate sees the new total
    and pauses for a person.
    """
    session, store = runtime.context.session, runtime.context.store
    results: list[ToolMessage] = []
    for verdict in state["verdicts"]:
        tool_call_id = verdict["tool_call_id"]
        call = _call_by_id(state, tool_call_id)

        if verdict["decision"] in ("ALLOW", "APPROVED"):
            recheck = check(call, session, store)
            # REVIEW is fine only if a person already approved this exact call.
            needs_person = recheck.decision == "REVIEW" and verdict["decision"] != "APPROVED"
            if recheck.decision == "BLOCK" or needs_person:
                _emit(
                    "policy",
                    tool=call["name"],
                    decision=recheck.decision,
                    rule_id=recheck.rule_id,
                    reason=recheck.reason,
                    recheck=True,
                )
                if needs_person:
                    text = f"NOT RUN: {recheck.reason} Request it again to send it for review."
                else:
                    text = f"BLOCKED: {recheck.reason}"
                results.append(_refusal(tool_call_id, text))
                continue
            try:
                output = execute(call, session, store, runtime.context.handbook)
            except StoreConflict:
                # The re-check above read this request's own copy. Another
                # request saved first, and only the database could see that.
                reason = "This account changed in another request at the same time."
                _emit("error", tool=call["name"], reason=reason)
                text = f"NOT CONFIRMED: {reason} Look the order up before trying again."
                results.append(_refusal(tool_call_id, text))
                continue
            _emit("tool_result", tool=call["name"], result=output)
            results.append(ToolMessage(json.dumps(output), tool_call_id=tool_call_id))
            if call["name"] == "escalate_to_human":
                # The handoff a person reads. The model never sees this event.
                _emit(
                    "escalation",
                    summary=call["args"]["summary"],
                    customer_wrote=customer_wrote(state["messages"]),
                )
        elif verdict["decision"] == "DENIED":
            results.append(
                _refusal(tool_call_id, "DENIED: a person reviewed this request and declined it.")
            )
        else:
            # BLOCK. The model gets the public reason, never the rule's internals.
            results.append(_refusal(tool_call_id, f"BLOCKED: {verdict['reason']}"))
    return {"messages": results}


def _refusal(tool_call_id: str, text: str) -> ToolMessage:
    """A tool result saying the action did NOT happen. status="error" tells
    Bedrock (and the model) the call failed, not that it succeeded with odd output."""
    return ToolMessage(text, tool_call_id=tool_call_id, status="error")


def limit_reply(state: AirlockState) -> dict[str, Any]:
    """End a turn that hit MAX_TOOL_ROUNDS, without calling the model again.

    The model's last message still has tool calls nobody answered. Leaving
    them unanswered would break the NEXT turn (Bedrock rejects any toolUse
    without a matching toolResult), so each gets a "not run" result first,
    then the fixed LIMIT_REPLY from prompts.py.
    """
    unanswered = [
        _refusal(call["id"], "NOT RUN: this request reached its tool-round limit.")
        for call in _pending_calls(state)
    ]
    _emit("reply", text=LIMIT_REPLY, limit=True)
    return {"messages": [*unanswered, AIMessage(LIMIT_REPLY)]}


# ---------------------------------------------------------------------------
# Routers: functions that pick the next node. They return a name; they can't
# change the state (that's why limit_reply has to be a node).
# ---------------------------------------------------------------------------


# Returns str rather than a Literal: LangGraph types END as a plain string,
# so a Literal return type would make pyright reject `return END`.
def route_after_agent(state: AirlockState) -> str:
    """Where to go after the model replies.

    Return:
        "policy_gate"  the model asked for tools and is within the limit
        "limit_reply"  the model asked for tools, but tool_rounds is now
                       over MAX_TOOL_ROUNDS (a 5th round)
        END            the model answered in plain text: the turn is over

    Checking for "no tool calls" first means a plain answer always ends the
    turn, even past the limit: the cap stops tool calls, not replies.
    """
    if not _pending_calls(state):
        return END
    if state["tool_rounds"] > MAX_TOOL_ROUNDS:
        return "limit_reply"
    return "policy_gate"


def route_after_policy(state: AirlockState) -> Literal["human_review", "run_tools"]:
    """After policy_gate: pause for a person if any call needs REVIEW.

    The whole round waits, including calls that were already allowed, so
    the model gets every result at once.
    """
    if any(verdict["decision"] == "REVIEW" for verdict in state["verdicts"]):
        return "human_review"
    return "run_tools"


# ---------------------------------------------------------------------------
# Building the graph
# ---------------------------------------------------------------------------

# The compiled graph's full type: state in, context, input, output. Spelled
# out so pyright knows invoke() and stream() accept an AirlockContext.
AirlockGraph = CompiledStateGraph[AirlockState, AirlockContext, AirlockState, AirlockState]


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> AirlockGraph:
    """Wire the nodes and edges, and compile.

    checkpointer: where state is saved between nodes and between turns.
                  InMemorySaver locally (forgotten when the process exits);
                  DynamoDB on Lambda.
    """
    builder = StateGraph(AirlockState, context_schema=AirlockContext)
    builder.add_node("agent", agent)
    builder.add_node("policy_gate", policy_gate)
    builder.add_node("human_review", human_review)
    builder.add_node("run_tools", run_tools)
    builder.add_node("limit_reply", limit_reply)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, ["policy_gate", "limit_reply", END])
    builder.add_conditional_edges("policy_gate", route_after_policy, ["human_review", "run_tools"])
    builder.add_edge("human_review", "run_tools")
    builder.add_edge("run_tools", "agent")
    builder.add_edge("limit_reply", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())

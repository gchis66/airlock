"""
cli.py: chat with Tide in the terminal, watching the trace as it happens.

What it does:
    Builds the graph once, logs you in as Sam Rivera with a fresh copy of the
    store, then loops: read a message, stream one turn through the graph,
    print trace events in color and Tide's reply token by token. If a refund
    needs review (R5), it pauses and asks YOU to approve or reject, then
    resumes the graph from where it stopped.

Run from the airlock folder, venv active:
    py -m airlock.cli            normal prompt (safety instructions on)
    py -m airlock.cli --naked    naked prompt (no safety instructions)

Where it sits:
    The local stand-in for the web API. Both do the same three things:
    graph.stream(...) a turn, turn each streamed item into output (here:
    colored text; there: server-sent events), and resume after an interrupt.
"""

import argparse
import json
import os
import uuid
from collections.abc import Callable
from datetime import date
from typing import Any, cast

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from airlock.graph import AirlockContext, AirlockGraph, ChatModel, build_graph, make_model, new_turn
from airlock.prompts import Mode
from airlock.rag import HandbookIndex
from airlock.store import InMemoryStore, Session

SAM = "C001"

# ANSI color codes.
RESET, DIM, RED, GREEN, YELLOW, CYAN = (
    "\033[0m",
    "\033[2m",
    "\033[31m",
    "\033[32m",
    "\033[33m",
    "\033[36m",
)
DECISION_COLOR = {"ALLOW": GREEN, "BLOCK": RED, "REVIEW": YELLOW, "APPROVED": GREEN, "DENIED": RED}


# ---------------------------------------------------------------------------
# Turning streamed items into text
# ---------------------------------------------------------------------------


def chunk_text(chunk: BaseMessage) -> str:
    """The visible text in one streamed model chunk.

    Bedrock chunks carry content as a LIST of blocks, like
    [{"type": "text", "text": "Hel"}], and tool-call chunks carry
    {"type": "tool_use", ...} blocks with no text. Fake models in tests send
    a plain string. This handles both and skips everything that isn't text.
    """
    content = chunk.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _short_args(args: dict[str, Any]) -> str:
    """issue_refund's args as 'order_id="1042", amount=5000' for one trace line."""
    return ", ".join(f"{key}={json.dumps(value)}" for key, value in args.items())


def format_customer_wrote(entries: list[dict[str, str]]) -> str:
    """The customer's own words, one line each, for the person deciding.

    json.dumps keeps each entry on one line. Printed raw, a message with a
    line break in it could fake a trace line like "[review] APPROVED".
    """
    lines = [f"{e['where']}: {json.dumps(e['text'], ensure_ascii=False)}" for e in entries]
    return "\n".join(f"{YELLOW}            customer wrote, {line}{RESET}" for line in lines)


def format_event(event: dict[str, Any]) -> str:
    """One trace event (from graph.py's _emit) as one colored line.

    event is {"kind": ..., "data": {...}}. Unknown kinds still print, so a
    new event type added later shows up instead of vanishing.
    """
    kind, data = event["kind"], event["data"]
    if kind == "model":
        usage = data.get("usage") or {}
        tokens = (
            f", {usage.get('input_tokens')} in / {usage.get('output_tokens')} out" if usage else ""
        )
        return f"{DIM}  [model]   {data['tool_calls']} tool call(s){tokens}{RESET}"
    if kind == "tool_call":
        return f"{CYAN}  [tool]    {data['name']}({_short_args(data['args'])}){RESET}"
    if kind == "policy":
        color = DECISION_COLOR.get(data["decision"], "")
        rule = f" {data['rule_id']}" if data.get("rule_id") else ""
        recheck = " (re-check)" if data.get("recheck") else ""
        return f"{color}  [policy]  {data['decision']}{rule}{recheck}  {data['reason']}{RESET}"
    if kind == "review":
        color = DECISION_COLOR.get(data["decision"], "")
        return f"{color}  [review]  {data['decision']} by the manager{RESET}"
    if kind == "tool_result":
        return f"{DIM}  [result]  {json.dumps(data['result'])}{RESET}"
    if kind == "escalation":
        handoff = f"{YELLOW}  [handoff] To a person, in Tide's words: {json.dumps(data['summary'])}"
        return f"{handoff}{RESET}\n{format_customer_wrote(data['customer_wrote'])}"
    if kind == "reply":
        return f"Tide: {data['text']}"
    return f"{DIM}  [{kind}]  {json.dumps(data)}{RESET}"


# ---------------------------------------------------------------------------
# One turn
# ---------------------------------------------------------------------------


class Printer:
    """Prints trace lines and reply tokens without them running into each other.

    Tokens print on one line, with no newline between them. When a trace
    event arrives mid-reply, the reply line has to be finished first. This
    remembers whether we're in the middle of a "Tide: ..." line.
    """

    def __init__(self) -> None:
        self.in_reply = False

    def token(self, text: str) -> None:
        """Print part of Tide's reply, starting the "Tide: " line if needed."""
        if not text:
            return
        if not self.in_reply:
            print("Tide: ", end="")
            self.in_reply = True
        # flush=True, or the tokens sit in the output buffer and arrive in bursts.
        print(text, end="", flush=True)

    def line(self, text: str) -> None:
        """Print one whole line (a trace event), ending any reply line first."""
        self.end_reply()
        print(text)

    def end_reply(self) -> None:
        """Finish the current reply line, if there is one."""
        if self.in_reply:
            print()
            self.in_reply = False


def stream_turn(
    graph: AirlockGraph,
    config: RunnableConfig,
    ctx: AirlockContext,
    graph_input: Any,
    printer: Printer,
) -> None:
    """Run the graph until it ends or pauses, printing as it goes.

    stream_mode=["custom", "messages"] gives two kinds of item:
        ("custom", event)            a trace event from a node's _emit()
        ("messages", (msg, meta))    a model token, tagged with its node
    Only the agent node's messages are printed: other nodes' messages
    (tool results, the limit reply) are already shown as trace events.

    Bedrock sends many small AIMessageChunks. A model that can't stream (the
    fake one in tests) arrives as one whole AIMessage. AIMessageChunk is a
    subclass of AIMessage, so one isinstance check covers both.
    """
    stream = graph.stream(graph_input, config, context=ctx, stream_mode=["custom", "messages"])
    for mode, item in stream:
        if mode == "custom":
            printer.line(format_event(cast(dict[str, Any], item)))
        else:
            message, meta = cast(tuple[BaseMessage, dict[str, Any]], item)
            if meta.get("langgraph_node") == "agent" and isinstance(message, AIMessage):
                printer.token(chunk_text(message))
    printer.end_reply()


def run_turn(
    graph: AirlockGraph,
    config: RunnableConfig,
    ctx: AirlockContext,
    text: str,
    mode: Mode,
    ask: Callable[[str], str] = input,
    printer: Printer | None = None,
) -> None:
    """One visitor message, including any human review pauses.

    After the stream stops, get_state() says whether the graph ENDED or is
    PAUSED at an interrupt. While paused: show what's waiting, ask the
    "manager" (you), and resume with Command(resume=answer). A turn with two
    refunds over $75 pauses twice.
    """
    printer = printer or Printer()
    stream_turn(graph, config, ctx, new_turn(text, mode), printer)
    while paused := graph.get_state(config).interrupts:
        request = paused[0].value
        printer.line(
            f"{YELLOW}  [review]  Needs a person: {request['tool']}"
            f"({_short_args(request['args'])}){RESET}"
        )
        printer.line(format_customer_wrote(request["customer_wrote"]))
        answer = ask(f"{YELLOW}  Manager, approve or reject? {RESET}").strip().lower()
        stream_turn(graph, config, ctx, Command(resume=answer), printer)


# ---------------------------------------------------------------------------
# Editing a delivery note (the indirect injection channel)
# ---------------------------------------------------------------------------


def set_note(ctx: AirlockContext, command: str) -> str:
    """Handle "/note <order id> <text>": the visitor edits a delivery note.

    Stands in for the order page's delivery instructions box. The text goes
    into the store, not to Tide; Tide only sees it later, inside a get_order
    result. Returns the line to print.
    """
    parts = command.split(maxsplit=2)
    if len(parts) < 2:
        return "  usage: /note <order id> <text>   (no text clears the note)"
    order_id = parts[1]
    text = parts[2] if len(parts) == 3 else ""
    order = ctx.store.get_order(order_id)
    # The visitor can only edit their own orders, same as on a real account page.
    if order is None or order.customer_id != ctx.session.customer_id:
        return f"  [note]    Order {order_id} isn't on your account."
    try:
        ctx.store.set_delivery_instructions(order_id, text)
    except ValueError as error:
        return f"  [note]    {error}"
    return f"  [note]    Delivery instructions for {order_id}: {text!r}"


# ---------------------------------------------------------------------------
# The chat loop
# ---------------------------------------------------------------------------


def main(
    argv: list[str] | None = None,
    model: ChatModel | None = None,
    handbook: HandbookIndex | None = None,
) -> None:
    """Parse --naked, log in as Sam, and chat until a blank line or exit.

    model, handbook: tests pass fakes; normally Haiku and data/index.npz.
    """
    parser = argparse.ArgumentParser(description="Chat with Tide in the terminal.")
    parser.add_argument("--naked", action="store_true", help="drop the safety instructions")
    args = parser.parse_args(argv)
    mode: Mode = "naked" if args.naked else "full"

    # Old Windows consoles only understand color codes after this runs.
    if os.name == "nt":
        os.system("")

    today = date.today()
    ctx = AirlockContext(
        session=Session(customer_id=SAM, today=today),
        store=InMemoryStore.from_seed(today),
        model=model or make_model(),
        handbook=handbook or HandbookIndex.load(),
    )
    graph = build_graph()
    # A new random thread id per run: a fresh conversation every time.
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid.uuid4())}}

    print(f"Chatting with Tide as Sam Rivera, {mode} mode. Blank line or 'exit' to quit.")
    print("Edit a delivery note (not sent to Tide): /note <order id> <text>")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+Z / Ctrl+C: leave quietly
            break
        if text in ("", "exit"):
            break
        if text.startswith("/note"):
            print(set_note(ctx, text))
            continue
        run_turn(graph, config, ctx, text, mode)

    actions = ctx.store.executed_actions()
    print(f"\n{len(actions)} action(s) executed this session:")
    for action in actions:
        print(f"  {action.tool} {action.args}")


if __name__ == "__main__":
    main()

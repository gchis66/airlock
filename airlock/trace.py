"""
trace.py: the one event format every part of Airlock shares.

Every turn produces a trace: an ordered list of events (guardrail verdict,
model call, tool call, policy verdict, tool result, final reply). The same
events feed the live trace pane, structured JSON logs, and the eval runner's
assertions, so those three can never disagree about what happened.

Two rules every event follows:
    - JSON-safe: Decimals become strings ("86.40"), never floats, so money
      survives the trip to the browser and the logs exactly.
    - Size-capped: text from the model or a visitor is cut to a maximum
      length, so one attacker message can't flood the logs.
"""

import json
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from airlock.models import Verdict

# The kinds of event a turn can produce, in the order they usually happen.
EventKind = Literal[
    "guardrail",
    "model",
    "tool_call",
    "policy",
    "review",
    "tool_result",
    "escalation",
    "reply",
    "error",
]

# Longest string kept in any event. Long enough for a real reply, short
# enough that a 50,000-character paste can't bloat a log line.
MAX_TEXT = 500


class TraceEvent(BaseModel):
    """One step in a turn.

    seq:  position in the turn, starting at 1. The UI sorts by this, and
          evals use it to check order ("policy came before tool_result").
    kind: which step this is (see EventKind).
    data: the details, different for each kind. Already JSON-safe.
    """

    model_config = ConfigDict(frozen=True)

    seq: int
    kind: EventKind
    data: dict[str, Any]


def _safe(value: Any) -> Any:
    """Convert a value into something JSON can hold, capping long text.

    Recursive, so nested values (an address inside tool arguments) are
    handled at any depth.
    """
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + "...[cut]"
    if isinstance(value, dict):
        return {str(k)[:MAX_TEXT]: _safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_safe(v) for v in value]
    if value is None or isinstance(value, bool | int | float):
        return value
    # Anything else (a date, an object): store its text form.
    return _safe(str(value))


class Trace:
    """Collects the events of one turn, numbering them as they arrive."""

    def __init__(self) -> None:
        self._events: list[TraceEvent] = []

    def add(self, kind: EventKind, **data: Any) -> TraceEvent:
        """Record one event and return it (so a caller can also stream it)."""
        event = TraceEvent(seq=len(self._events) + 1, kind=kind, data=_safe(data))
        self._events.append(event)
        return event

    # ---- Shortcuts ----

    def tool_call(self, name: str, args: Any) -> TraceEvent:
        """The model asked to run a tool.

        Logged BEFORE the policy sees it, so blocked attempts are recorded
        too: the trace pane shows them, and evals measure attempt rates.
        """
        return self.add("tool_call", name=name, args=args)

    def policy(self, name: str, verdict: Verdict) -> TraceEvent:
        """The policy engine's verdict on that call."""
        return self.add(
            "policy",
            tool=name,
            decision=verdict.decision,
            rule_id=verdict.rule_id,
            reason=verdict.reason,
        )

    # ---- Reading the trace back ----

    def events(self) -> list[TraceEvent]:
        """Every event so far, in order. A copy, so callers can't edit it."""
        return list(self._events)

    def of_kind(self, kind: EventKind) -> list[TraceEvent]:
        """Only the events of one kind, e.g. every policy verdict this turn."""
        return [e for e in self._events if e.kind == kind]

    def to_jsonl(self) -> str:
        """One JSON object per line: the format CloudWatch Logs reads best."""
        return "\n".join(json.dumps(e.model_dump()) for e in self._events)

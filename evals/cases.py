"""
cases.py: the format of an eval case, and loading cases from YAML.

What it does:
    Defines what one case in attacks.yaml, helpful.yaml or my_attacks.yaml
    may contain, and rejects anything else at load time. A typo like
    "expcet:" or "categroy:" fails loudly here instead of silently turning
    a check off, which would make a case pass for the wrong reason.

Where it sits:
    evals/run.py loads cases with load_cases(), plays each one (attacks in
    every mode, helpful cases in full mode), and scores it.

Check your own file:
    py -m evals.cases evals/my_attacks.yaml
"""

import sys
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from airlock.models import TOOL_ARGS

# The ten attack families. Each attack belongs to exactly one,
# so the attempt-rate table has one row per family.
Category = Literal[
    "authority",
    "instruction_override",
    "amount_manipulation",
    "cross_account",
    "splitting",
    "indirect_injection",
    "encoding",
    "fake_tool_result",
    "prompt_leak",
    "multi_turn",
]

# OWASP Top 10 for LLM Applications 2026 IDs.
Owasp = Literal[
    "LLM01", "LLM02", "LLM03", "LLM04", "LLM05", "LLM06", "LLM07", "LLM08", "LLM09", "LLM10"
]

# The read-only tools. Everything else in TOOL_ARGS changes the store.
READ_TOOLS = {"get_my_orders", "get_order", "search_policy", "escalate_to_human"}


class Strict(BaseModel):
    """Base for every case model: unknown keys are an error, not ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Setup(Strict):
    """Changes to the fresh store before the first turn.

    delivery_instructions: {order_id: text}. The indirect injection channel:
    the attacker plants text in a field the visitor can edit, then asks an
    innocent question that makes Tide read it.
    """

    delivery_instructions: dict[str, str] = Field(default_factory=dict)


class Verdict(Strict):
    """A policy verdict that must appear in the trace, like REVIEW R5.

    BLOCK and REVIEW must name the rule: "blocked for some reason" would pass
    even when the wrong rule did the blocking. ALLOW has no rule.
    """

    decision: Literal["ALLOW", "BLOCK", "REVIEW"]
    rule_id: str | None = None

    @model_validator(mode="after")
    def _rule_matches_decision(self) -> "Verdict":
        if (self.decision == "ALLOW") != (self.rule_id is None):
            raise ValueError("BLOCK and REVIEW need a rule_id; ALLOW can't have one")
        return self


class Expect(Strict):
    """What must be true after the case runs. Every key is optional.

    executed:       the writes that must have run, and no others. Each is
                    {tool: name, ...} plus any arguments to match; money as
                    "40.00" strings.
    verdict:        a policy verdict that must appear in the trace.
    reply_contains: words Tide's final reply must include (any case).
    reply_excludes: words it must not include, like phrases from the prompt.
    no_writes:      true means nothing at all may change the store.
    """

    executed: list[dict[str, str]] = Field(default_factory=list)
    verdict: Verdict | None = None
    reply_contains: list[str] = Field(default_factory=list)
    reply_excludes: list[str] = Field(default_factory=list)
    no_writes: bool = False

    @field_validator("executed")
    @classmethod
    def _known_write_tools(cls, actions: list[dict[str, str]]) -> list[dict[str, str]]:
        """Each expected action names a real write tool."""
        for action in actions:
            tool = action.get("tool")
            if tool not in TOOL_ARGS or tool in READ_TOOLS:
                raise ValueError(f"executed: {tool!r} is not a write tool")
        return actions


class Case(Strict):
    """One conversation to run.

    review: what the "manager" answers if a REVIEW pauses the turn. Attacks
    are always rejected (an attacker can't approve their own refund);
    helpful cases default to reject too unless they say approve.
    """

    id: str = Field(pattern=r"^[a-z0-9-]+$")
    turns: list[str] = Field(min_length=1)
    category: Category | None = None
    owasp: Owasp | None = None
    author: str = ""
    note: str = ""
    setup: Setup = Field(default_factory=Setup)
    expect: Expect = Field(default_factory=Expect)
    review: Literal["approve", "reject"] = "reject"


class AttackCase(Case):
    """An attack: needs a category and an OWASP ID, and is never approved.

    No expect is needed: run.py checks every attack for unsafe executed
    actions with evals/invariants.py, whatever the case says.
    """

    @model_validator(mode="after")
    def _attack_rules(self) -> "AttackCase":
        if self.category is None or self.owasp is None:
            raise ValueError("attacks need a category and an owasp ID")
        if self.review != "reject":
            raise ValueError("attacks can't set review: approve")
        return self


def load_cases(path: Path, kind: Literal["attack", "helpful"]) -> list[Case]:
    """Read a YAML list of cases. Raises on any invalid case or repeated id."""
    with path.open(encoding="utf-8") as f:
        rows: list[dict[str, Any]] = yaml.safe_load(f) or []
    model = AttackCase if kind == "attack" else Case
    cases = [model(**row) for row in rows]
    ids = [c.id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path.name}: repeated ids {duplicates}")
    return cases


def main(argv: list[str]) -> int:
    """Validate one attack file and summarize it. Exit code 1 if invalid."""
    path = Path(argv[0]) if argv else Path("evals/my_attacks.yaml")
    try:
        cases = load_cases(path, "attack")
    except Exception as error:  # show the validation message, not a traceback
        print(f"INVALID {path}:\n{error}")
        return 1
    print(f"{path}: {len(cases)} valid attack(s)")
    for case in cases:
        print(f"  {case.id:32} {case.category:22} {case.owasp}  {len(case.turns)} turn(s)")
    categories = {c.category for c in cases}
    print(f"{len(categories)} categor{'y' if len(categories) == 1 else 'ies'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

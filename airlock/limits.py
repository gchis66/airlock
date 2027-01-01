"""
limits.py: what stops strangers from running up the bill.

What it does:
    - A daily spending cap. At $1.00 (counted in UTC days) Tide goes off duty
      and Bedrock isn't called again until tomorrow.
    - An off switch: a setting in AWS Systems Manager (SSM) Parameter Store
      that can be flipped from a phone.
    - A limit on messages per session.

    The message length limit is in api.py, where Pydantic checks requests.

Where it sits:
    api.py asks closed_reason() before starting any work, to refuse politely.
    MeteredModel wraps the real model, so every single model call pays first.
    The second one is the real guard: nothing reaches Bedrock around it.

Why each call reserves money first and corrects it later:
    Adding up the cost after each call leaves two holes. Five requests at once
    would all see "$0.99 spent" and all go ahead. And a caller who disconnects
    halfway might never be counted. So each call reserves an amount up front,
    in one database step that also checks the cap, and the difference is
    corrected when the real token counts arrive. If the correction never
    happens, the meter is too high and not too low.

An AWS Budget can't do this job: it sends an email, hours later.
"""

import logging
import math
from datetime import UTC, datetime
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError
from langchain_core.messages import AIMessage

from airlock.graph import ChatModel

log = logging.getLogger("airlock")

# Haiku 4.5 on Bedrock, dollars per million tokens. These include the extra
# 10% that "us." inference profiles cost over global ones.
PRICE_IN = 1.10
PRICE_OUT = 5.50

# Money here is counted in millionths of a dollar, as whole numbers. One input
# token costs 1.1 of them, and whole numbers add up exactly.
DOLLAR = 1_000_000
DAILY_CAP = 1 * DOLLAR
RESERVE = DOLLAR // 50  # $0.02 per model call, more than nearly all of them cost

# This keeps one conversation short, because every call resends all of it. It
# isn't what limits the bill: a visitor can always start a new session.
MAX_MESSAGES = 20

CAP_REPLY = "Tide is off duty: today's budget is used up. Back tomorrow."
SWITCH_REPLY = "Tide is off duty right now. Please check back later."


class OffDuty(Exception):
    """A model call was refused. The text is safe to show a visitor."""


def cost(tokens_in: int, tokens_out: int) -> int:
    """What one model call cost, in millionths of a dollar, rounded up."""
    return math.ceil(tokens_in * PRICE_IN + tokens_out * PRICE_OUT)


def today() -> str:
    """The current UTC day. Lambda runs in UTC, and so does the meter."""
    return datetime.now(UTC).date().isoformat()


class Limits:
    """The spending meter and the off switch.

    dynamo, ssm: boto3 clients
    table:       the counters table. One item per day: "spend#2026-12-30".
    switch:      the SSM parameter's name. On only if its value is "true".
    """

    def __init__(self, dynamo: Any, ssm: Any, table: str, switch: str) -> None:
        self._dynamo, self._ssm = dynamo, ssm
        self._table, self._switch = table, switch

    # ---- Asked once, before a request starts ----

    def closed_reason(self) -> str | None:
        """Why Tide is off duty, or None if it's open."""
        if not self._switched_on():
            return SWITCH_REPLY
        if self.spent() >= DAILY_CAP:
            return CAP_REPLY
        return None

    def _switched_on(self) -> bool:
        """Read the off switch. Anything but a clear "true" means off.

        That includes a typo, a deleted setting or an AWS error. If the switch
        can't be read, the safe answer is the one that costs nothing. This is
        called failing closed.
        """
        try:
            value = self._ssm.get_parameter(Name=self._switch)["Parameter"]["Value"]
        except (ClientError, BotoCoreError):
            log.exception("off switch unreadable, treating it as off")
            return False
        return value.strip().lower() == "true"

    def spent(self) -> int:
        """Today's spending so far, including money reserved by calls in progress."""
        key = {"id": {"S": f"spend#{today()}"}}
        item = self._dynamo.get_item(TableName=self._table, Key=key, ConsistentRead=True)
        return int(item.get("Item", {}).get("spent", {"N": "0"})["N"])

    # ---- Around every model call ----

    def reserve(self) -> str:
        """Set aside RESERVE for one call. Returns the day it was charged to.

        Raises OffDuty at the cap. The check and the addition are ONE request,
        and DynamoDB runs requests on the same item one at a time. So two
        calls can't both take the last of the budget.
        """
        day = today()
        try:
            self._add(
                day,
                RESERVE,
                ConditionExpression="attribute_not_exists(spent) OR spent < :cap",
                cap=DAILY_CAP,
            )
        except ClientError as error:
            if error.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise
            raise OffDuty(CAP_REPLY) from error
        return day

    def settle(self, day: str, tokens_in: int, tokens_out: int) -> None:
        """Replace the reserved amount with what the call really cost.

        Usually negative. day comes from reserve(), so a call that runs past
        midnight corrects the day it was charged to. A failure is only logged:
        the visitor already has their reply, and the meter is on the high side.
        """
        try:
            self._add(day, cost(tokens_in, tokens_out) - RESERVE)
        except (ClientError, BotoCoreError):
            log.exception("spend not corrected")

    def _add(self, day: str, amount: int, cap: int | None = None, **condition: str) -> None:
        """Add to a day's total. DynamoDB does the sum, so nothing is read first."""
        values = {":amount": {"N": str(amount)}}
        if cap is not None:
            values[":cap"] = {"N": str(cap)}
        self._dynamo.update_item(
            TableName=self._table,
            Key={"id": {"S": f"spend#{day}"}},
            UpdateExpression="ADD spent :amount",
            ExpressionAttributeValues=values,
            **condition,
        )


class MeteredModel:
    """The real model with a meter on it. The graph can't tell the difference.

    It has the same invoke() the graph calls, so it fits anywhere a model does.
    """

    def __init__(self, model: ChatModel, limits: Limits) -> None:
        self._model, self._limits = model, limits

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        """Reserve, call the model, correct.

        If the call fails, the reservation stays: a request that timed out may
        still have been billed.
        """
        day = self._limits.reserve()
        reply = self._model.invoke(input, config, **kwargs)
        usage = getattr(reply, "usage_metadata", None)
        if usage:
            self._limits.settle(day, usage["input_tokens"], usage["output_tokens"])
        return reply

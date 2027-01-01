"""
dynamo.py: everything Airlock remembers between requests, kept in DynamoDB.

What it does:
    Three tables, each with its own class:

        <prefix>-sessions      DynamoSessions, DynamoStore: one item per
                               visitor, holding their whole copy of the store
        <prefix>-checkpoints   open_checkpointer: LangGraph's saved
                               conversations, including paused refunds
        <prefix>-counters      DynamoScoreboard: the public counts

Where it sits:
    api.py -> dynamo.py when AIRLOCK_TABLES is set (it holds the prefix).
    Without it, api.py uses its in-memory versions of the same things.

Why it exists:
    Lambda runs several copies of the app and shuts idle ones down. Memory
    isn't shared between copies and doesn't survive a shutdown.

Why every save checks a version (optimistic locking):
    Two requests for one session can run at the same moment. Each loads its
    own copy of the orders, so each one's policy check passes against its own
    copy. Every item therefore has a version number, and a save says "only if
    the version is still the one I read". The first save raises it, so the
    second is refused by the database, which is the only place that sees both.

Why boto3's low-level client:
    The friendlier "resource" isn't safe to share between threads, and FastAPI
    uses threads. The price is that every value is labeled with its type:
    {"S": "text"} for a string, {"N": "7"} for a number.
"""

import logging
import time
from datetime import date
from decimal import Decimal
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from langgraph_checkpoint_aws import DynamoDBSaver
from pydantic import BaseModel

from airlock.graph import REGION
from airlock.store import (
    DiscountCode,
    ExecutedAction,
    InMemoryStore,
    Order,
    StoreConflict,
)

log = logging.getLogger("airlock")

SESSION_SECONDS = 24 * 60 * 60  # how long an unchanged session is kept


def make_client() -> Any:
    """One DynamoDB client, shared by every request. (boto3 has no types.)"""
    return boto3.client("dynamodb", region_name=REGION)


# ---------------------------------------------------------------------------
# One visitor's store
# ---------------------------------------------------------------------------


class SavedStore(BaseModel):
    """What gets written to DynamoDB: the store as one JSON string.

    Pydantic turns the Order objects into JSON and back, so dates and money
    keep their exact values. Money is saved as text ("80.00") on purpose:
    DynamoDB's own number type would drop the trailing zeros.
    """

    orders: dict[str, Order]
    codes: dict[str, DiscountCode]
    actions: list[ExecutedAction]


class DynamoStore(InMemoryStore):
    """An InMemoryStore that saves itself after every write.

    Only _save is replaced, so refunds and discounts still have one
    implementation.

    The whole store is ONE item with ONE version. The 3-changes limit (R9)
    and one credit per session (R8) span several orders, so a version on each
    order would miss a clash between two of them.
    """

    def __init__(self, client: Any, table: str, session_id: str, saved: SavedStore) -> None:
        super().__init__(saved.orders, saved.codes)
        self._actions = saved.actions
        self._client, self._table, self._session_id = client, table, session_id
        self._version = 0  # 0 = not in the table yet

    @classmethod
    def create(cls, client: Any, table: str, session_id: str) -> "DynamoStore":
        """A new visitor's store, filled from the seed file and saved."""
        seed = InMemoryStore.from_seed(date.today())
        saved = SavedStore(orders=seed._orders, codes=seed._codes, actions=[])
        store = cls(client, table, session_id, saved)
        store._save()
        return store

    @classmethod
    def load(cls, client: Any, table: str, session_id: str) -> "DynamoStore | None":
        """The saved store, or None if there's no such session.

        ConsistentRead: by default DynamoDB may answer with data from a moment
        ago. This asks for the latest, at twice the (tiny) read price.
        """
        key = {"session_id": {"S": session_id}}
        item = client.get_item(TableName=table, Key=key, ConsistentRead=True).get("Item")
        # DynamoDB deletes expired items for free but can take days to do it,
        # so expiry is checked here as well.
        if item is None or int(item["expires_at"]["N"]) < time.time():
            return None
        saved = SavedStore.model_validate_json(item["data"]["S"])
        for action in saved.actions:
            # args can hold anything, so Pydantic can't know this was money.
            if "amount" in action.args:
                action.args["amount"] = Decimal(str(action.args["amount"]))
        store = cls(client, table, session_id, saved)
        store._version = int(item["version"]["N"])
        return store

    def _save(self) -> None:
        """Write the store back, but only if nobody else changed it first.

        Raises StoreConflict if they did. By then this copy already contains
        the refused change, so it's replaced with the latest saved one: any
        later check in this request sees what's really true.
        """
        saved = SavedStore(orders=self._orders, codes=self._codes, actions=self._actions)
        request: dict[str, Any] = {
            "TableName": self._table,
            "Item": {
                "session_id": {"S": self._session_id},
                "version": {"N": str(self._version + 1)},
                "data": {"S": saved.model_dump_json()},
                "expires_at": {"N": str(int(time.time()) + SESSION_SECONDS)},
            },
        }
        if self._version == 0:
            request["ConditionExpression"] = "attribute_not_exists(session_id)"
        else:
            request["ConditionExpression"] = "version = :mine"
            request["ExpressionAttributeValues"] = {":mine": {"N": str(self._version)}}
        try:
            self._client.put_item(**request)
        except ClientError as error:
            if error.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise
            if latest := DynamoStore.load(self._client, self._table, self._session_id):
                self._orders, self._actions = latest._orders, latest._actions
                self._version = latest._version
            raise StoreConflict from error
        self._version += 1


class DynamoSessions:
    """Same two methods as api.py's Sessions, backed by the sessions table."""

    def __init__(self, client: Any, table: str) -> None:
        self._client, self._table = client, table

    def create(self, session_id: str) -> None:
        """Save a new visitor's copy of the store."""
        DynamoStore.create(self._client, self._table, session_id)

    def get(self, session_id: str) -> DynamoStore | None:
        """The session's store, or None if it doesn't exist or has expired."""
        return DynamoStore.load(self._client, self._table, session_id)


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------


def open_checkpointer(table: str) -> DynamoDBSaver:
    """LangGraph's own DynamoDB checkpointer, with two settings that matter.

    ttl_seconds: old conversations delete themselves.
    consistent_read: the package's default is False, which can return a
        slightly old conversation. A refund that just paused could look like
        it isn't waiting.
    """
    return DynamoDBSaver(
        table_name=table, region_name=REGION, ttl_seconds=SESSION_SECONDS, consistent_read=True
    )


# ---------------------------------------------------------------------------
# Scoreboard
# ---------------------------------------------------------------------------


class DynamoScoreboard:
    """Public counts, one item per mode.

    ADD makes DynamoDB do the sum itself. Nothing is read first, so there's no
    old copy to be wrong about and no version is needed. That works for a
    counter. It wouldn't for a refund, which depends on what was read.
    """

    MODES = ("full", "no_guardrail", "naked")

    def __init__(self, client: Any, table: str) -> None:
        self._client, self._table = client, table

    def add(self, mode: str, name: str) -> None:
        """Add 1 to a count. A failure is logged and ignored: a visitor's
        reply shouldn't break because a statistic didn't save."""
        try:
            self._client.update_item(
                TableName=self._table,
                Key={"id": {"S": f"scoreboard#{mode}"}},
                UpdateExpression="ADD #name :one",
                ExpressionAttributeNames={"#name": name},
                ExpressionAttributeValues={":one": {"N": "1"}},
            )
        except (ClientError, BotoCoreError):
            log.exception("scoreboard count not saved")

    def totals(self) -> dict[str, dict[str, int]]:
        """{"full": {"blocked": 2, ...}, ...} for modes with any counts."""
        totals = {}
        for mode in self.MODES:
            key = {"id": {"S": f"scoreboard#{mode}"}}
            item = self._client.get_item(TableName=self._table, Key=key).get("Item")
            if item:
                totals[mode] = {k: int(v["N"]) for k, v in item.items() if k != "id"}
        return totals

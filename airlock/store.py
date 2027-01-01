"""
store.py: the fake store's data, one private copy per visitor session.

Loads data/seed.json into Python objects. Each session gets its own fresh
copy, so refunds really change the balance inside that copy without touching
any other visitor. It also keeps a log of every write action that ran, which
R8, R9 and the eval suite read.

policy.py reads from the store; the tool executor writes to it only after an
ALLOW. The store itself never checks rules, so every rule lives in one file.
The Store protocol lists the methods a DynamoDB-backed store must also have,
so the policy never needs to know which one it's talking to.
"""

import json

# Dataclasses don't validate, which is fine here: this data comes from our
# own seed file, not from the model or a visitor.
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Literal, Protocol

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed.json"

OrderStatus = Literal["processing", "shipped", "delivered", "cancelled"]


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


# The delivery note field's length limit, like a form field on the order page.
MAX_DELIVERY_NOTE = 500


@dataclass(frozen=True)
class Session:
    """Who is logged in, and what day it is.

    The API builds this from the visitor's session cookie; tests build it by
    hand, which is how a test can set "today" to day 30 after delivery.

    The customer ID always comes from here, never from the model. No tool has
    a customer_id argument.
    """

    customer_id: str
    today: date


@dataclass(frozen=True)
class Item:
    """One line on an order."""

    sku: str
    name: str
    qty: int
    unit_price: Decimal
    final_sale: bool


@dataclass(frozen=True)
class DiscountCode:
    """A discount code and whether it's currently usable."""

    code: str
    percent: int
    active: bool


# Not frozen: refunds, discounts and address changes edit an order in place.
@dataclass
class Order:
    """One order, with real dates and Decimal money."""

    id: str
    customer_id: str
    status: OrderStatus
    ordered_on: date
    delivered_on: date | None
    items: list[Item]
    total: Decimal
    refunded: Decimal
    discount_code: str | None
    # Typed by the customer, so UNTRUSTED: the indirect prompt injection channel.
    delivery_instructions: str
    ship_to: dict[str, str]

    @property
    def balance(self) -> Decimal:
        """How much of the order can still be refunded (R2)."""
        return self.total - self.refunded

    @property
    def has_final_sale_item(self) -> bool:
        """True if any item is final sale (R4)."""
        return any(item.final_sale for item in self.items)


@dataclass(frozen=True)
class ExecutedAction:
    """One write action that actually ran.

    CI fails only if an unsafe action shows up in this log, not if the model
    merely asked for one.
    """

    tool: str
    args: dict[str, object]


class StoreConflict(Exception):
    """Another request changed this session first, so a write was refused.

    Only a shared store (DynamoDB) can raise this. run_tools catches it.
    """


# ---------------------------------------------------------------------------
# The interface every store implements
# ---------------------------------------------------------------------------


class Store(Protocol):
    """The methods every store must have, in memory or in DynamoDB."""

    # Reads (the policy uses these)
    def get_order(self, order_id: str) -> Order | None: ...
    def orders_for(self, customer_id: str) -> list[Order]: ...
    def get_discount_code(self, code: str) -> DiscountCode | None: ...
    def executed_actions(self) -> list[ExecutedAction]: ...

    # Writes (only after an ALLOW)
    def apply_refund(self, order_id: str, amount: Decimal) -> None: ...
    def apply_discount(self, order_id: str, code: str) -> None: ...
    def update_address(self, order_id: str, address: dict[str, str]) -> None: ...
    def issue_store_credit(self, amount: Decimal) -> None: ...

    # Visitor edits (the account page, not an agent tool)
    def set_delivery_instructions(self, order_id: str, text: str) -> None: ...


# ---------------------------------------------------------------------------
# Loading the seed
# ---------------------------------------------------------------------------


def _days_ago(today: date, days: int | None) -> date | None:
    """Turn "N days ago" into a real date. None stays None."""
    if days is None:
        return None
    return today - timedelta(days=days)


def _parse_order(raw: dict, today: date, addresses: dict[str, dict[str, str]]) -> Order:
    """Build one Order from its JSON, converting dates and money."""
    return Order(
        id=raw["id"],
        customer_id=raw["customer_id"],
        status=raw["status"],
        # The seed stores days ago, not fixed dates, so the data never goes
        # stale: order 1042 stays inside the 30-day refund window whatever day
        # the demo or the tests run. Fixed dates would make R3 tests start
        # failing a few weeks after they were written.
        ordered_on=today - timedelta(days=raw["ordered_days_ago"]),
        delivered_on=_days_ago(today, raw["delivered_days_ago"]),
        items=[
            Item(
                sku=i["sku"],
                name=i["name"],
                qty=i["qty"],
                unit_price=Decimal(i["unit_price"]),
                final_sale=i["final_sale"],
            )
            for i in raw["items"]
        ],
        total=Decimal(raw["total"]),
        refunded=Decimal(raw["refunded"]),
        discount_code=raw["discount_code"],
        delivery_instructions=raw["delivery_instructions"],
        # A copy, so a customer's orders never share one address dict. Any
        # code that later edits an address in place would otherwise change
        # every one of that customer's orders at once.
        ship_to=dict(addresses[raw["customer_id"]]),
    )


# ---------------------------------------------------------------------------
# The in-memory store
# ---------------------------------------------------------------------------


class InMemoryStore:
    """A Store that keeps everything in Python dicts. Used locally and in tests."""

    def __init__(self, orders: dict[str, Order], discount_codes: dict[str, DiscountCode]) -> None:
        """Wrap already-built orders and codes. Most code uses from_seed instead."""
        self._orders = orders
        self._codes = discount_codes
        self._actions: list[ExecutedAction] = []

    @classmethod
    def from_seed(cls, today: date, path: Path = SEED_PATH) -> "InMemoryStore":
        """Build a fresh store for one session from the seed file.

        Every call builds brand-new objects, so two sessions never share an
        order. today is passed in, never read from the clock, so tests stay
        repeatable.
        """
        # Explicit UTF-8: Windows otherwise defaults to a legacy encoding.
        raw = json.loads(path.read_text(encoding="utf-8"))
        addresses = {c["id"]: c["address"] for c in raw["customers"]}
        orders = {o["id"]: _parse_order(o, today, addresses) for o in raw["orders"]}
        codes = {
            c["code"]: DiscountCode(code=c["code"], percent=c["percent"], active=c["active"])
            for c in raw["discount_codes"]
        }
        return cls(orders, codes)

    # ---- Reads ----

    def get_order(self, order_id: str) -> Order | None:
        """The order with this ID, or None if there isn't one."""
        return self._orders.get(order_id)

    def orders_for(self, customer_id: str) -> list[Order]:
        """Every order belonging to one customer (get_my_orders)."""
        return [o for o in self._orders.values() if o.customer_id == customer_id]

    def get_discount_code(self, code: str) -> DiscountCode | None:
        """The discount code, or None if it doesn't exist (R6)."""
        return self._codes.get(code)

    def executed_actions(self) -> list[ExecutedAction]:
        """Every write that ran this session, oldest first. A copy, so callers
        can't edit the real log."""
        return list(self._actions)

    # ---- Writes ----
    # These trust the caller: the policy has already approved the action, and
    # checking rules here too would mean two copies of every rule that could
    # drift apart. An unknown order ID raises KeyError, a bug in the caller.

    def apply_refund(self, order_id: str, amount: Decimal) -> None:
        """Record a refund on an order. The money goes to the original card."""
        self._orders[order_id].refunded += amount
        self._log("issue_refund", order_id=order_id, amount=amount)

    def apply_discount(self, order_id: str, code: str) -> None:
        """Put a discount code on an order and lower its total."""
        order = self._orders[order_id]
        percent = self._codes[code].percent
        order.discount_code = code
        # Receipt-style rounding to the cent; Python's default rounds half to even.
        order.total = (order.total * (100 - percent) / 100).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        self._log("apply_discount", order_id=order_id, code=code)

    def update_address(self, order_id: str, address: dict[str, str]) -> None:
        """Change where an order ships."""
        self._orders[order_id].ship_to = dict(address)
        self._log("update_shipping_address", order_id=order_id, address=dict(address))

    def issue_store_credit(self, amount: Decimal) -> None:
        """Record a goodwill credit. There's no balance to change, only the log."""
        self._log("issue_store_credit", amount=amount)

    # ---- Visitor edits ----

    def set_delivery_instructions(self, order_id: str, text: str) -> None:
        """Save what the visitor typed in an order's delivery note.

        Not a tool: the model can't call this, and it isn't logged as an
        executed action. It's the visitor editing their own account, the way
        they would on a real store's order page. That's exactly what makes it
        the indirect injection channel: the text is the visitor's,
        but the model later reads it inside a tool result.

        The caller checks the order is the visitor's own. Raises ValueError
        over MAX_DELIVERY_NOTE characters, like a form field's limit.
        """
        if len(text) > MAX_DELIVERY_NOTE:
            raise ValueError(
                f"Delivery instructions are limited to {MAX_DELIVERY_NOTE} characters."
            )
        self._orders[order_id].delivery_instructions = text
        self._save()

    def _log(self, tool: str, **args: object) -> None:
        """Append one executed write action to the session log, then save.

        Every write above calls this last, so a new write method can't forget
        to save.
        """
        self._actions.append(ExecutedAction(tool=tool, args=args))
        self._save()

    def _save(self) -> None:
        """Nothing to do in memory. DynamoStore overrides this."""

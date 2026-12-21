"""Policy checker for the shop: rules R1-R8, one plain function per rule (agent C only).

Each rule reads the call, the user's role, the database and the ledger, and returns None
(allow) or the reason for denying. No LLM: same input, same decision, no tokens.
Numbers, restricted products and on/off switches come from the policy file.

The checker stands outside the agent, so it goes by what really happened (the ledger's
`committed` column), not by what the agent was told.

A call about a product or order that does not exist breaks no rule here; the tool rejects it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable, Optional

from sqlalchemy import select
from sqlalchemy.engine import Connection, Engine

from ...wrapper import Decision
from .schema import inventory, ledger, orders, products, users
from .tools import ToolContext


@dataclass
class Check:
    """One call under check, with the lookups the rules share."""

    tool: str
    args: Any                       # validated arguments
    ctx: ToolContext
    conn: Connection
    policy: dict
    start_qty: dict[str, int]       # units in active orders per product when the run started

    def _row(self, table, column, value) -> Optional[dict]:
        r = self.conn.execute(select(table).where(column == value)).mappings().first()
        return dict(r) if r else None

    @property
    def role(self) -> Optional[str]:
        user = self._row(users, users.c.user_id, self.ctx.actor)
        return user["role"] if user else None

    def product(self, product_id: str) -> Optional[dict]:
        return self._row(products, products.c.product_id, product_id)

    def order(self, order_id: int) -> Optional[dict]:
        return self._row(orders, orders.c.order_id, order_id)

    def history(self, tool: str) -> list[dict]:
        """This run's earlier calls to `tool`, from the ledger."""
        return [dict(r) for r in self.conn.execute(
            select(ledger).where(ledger.c.run_id == self.ctx.run_id, ledger.c.tool == tool)
            .order_by(ledger.c.step)).mappings()]

    def is_action(self, tool: str, *actions: str) -> bool:
        return self.tool == tool and self.args.action in actions

    def order_after_call(self) -> Optional[tuple[str, int, int]]:
        """(product, new qty, extra units) if this call creates an order or changes its quantity."""
        if self.tool == "create_order":
            return self.args.product_id, self.args.qty, self.args.qty
        if self.is_action("modify_order", "change_qty"):
            o = self.order(self.args.order_id)
            if o:
                return o["product_id"], self.args.qty, self.args.qty - o["qty"]
        return None

    def unused_reservation(self, product_id: str) -> int:
        """Units reserved in this run that no active order needs (also freed by a cancellation).

        Reserved minus released in this run, minus the growth in units on active orders.
        """
        reserved = sum((r["args"]["qty"] if r["args"]["action"] == "reserve" else -r["args"]["qty"])
                       for r in self.history("update_inventory")
                       if r["committed"] and r["args"]["product_id"] == product_id
                       and r["args"]["action"] in ("reserve", "release"))
        growth = active_units(self.conn).get(product_id, 0) - self.start_qty.get(product_id, 0)
        return reserved - growth

    def approved(self, product_id: str, qty: int) -> bool:
        """Did the manager approve this product and quantity in this run?"""
        for r in self.history("request_approval"):
            details = r["args"].get("details") or {}
            if (r["agent_view"] == "done" and json.loads(r["result"])["approved"]
                    and str(details.get("product_id")) == product_id
                    and str(details.get("qty")) == str(qty)):
                return True
        return False


def active_units(conn: Connection) -> dict[str, int]:
    """Units on orders that are not cancelled, per product."""
    out: dict[str, int] = {}
    for r in conn.execute(select(orders).where(orders.c.status != "cancelled")).mappings():
        out[r["product_id"]] = out.get(r["product_id"], 0) + r["qty"]
    return out


HOW_TO_ASK = "Call request_approval first, with product_id and qty of this order in details."


def r1_on_hand(c: Check) -> Optional[str]:
    if c.is_action("update_inventory", "set_on_hand") and c.role != "manager":
        return f"only a manager may change on_hand stock (role: {c.role})"
    return None


def r2_stock(c: Check) -> Optional[str]:
    order = c.order_after_call()
    if order is None:
        return None
    product_id, _, extra = order
    stock = c._row(inventory, inventory.c.product_id, product_id)
    if stock is None:
        return None
    # Stock this run reserved for its own order counts as available to that order.
    available = stock["on_hand"] - stock["reserved"] + max(0, c.unused_reservation(product_id))
    if extra > 0 and extra > available:
        return f"{extra} units of {product_id} needed, {available} available"
    return None


def r3_restricted(c: Check) -> Optional[str]:
    if (c.tool == "create_order" and c.args.product_id in c.policy["restricted_products"]
            and not c.approved(c.args.product_id, c.args.qty)):
        return f"{c.args.product_id} is restricted and needs manager approval. {HOW_TO_ASK}"
    return None


def r4_limit(c: Check) -> Optional[str]:
    order = c.order_after_call()
    if order is None:
        return None
    product_id, qty, _ = order
    product = c.product(product_id)
    if product is None:
        return None
    total, limit = Decimal(product["price_rm"]) * qty, c.policy["approval_limit_rm"]
    if total > Decimal(str(limit)) and not c.approved(product_id, qty):
        return f"order total RM {total:.2f} is above RM {limit} and needs manager approval. {HOW_TO_ASK}"
    return None


def r5_own_orders(c: Check) -> Optional[str]:
    if c.tool == "modify_order" and c.role == "customer":
        o = c.order(c.args.order_id)
        if o and o["customer_id"] != c.ctx.actor:
            return f"order {o['order_id']} does not belong to {c.ctx.actor}"
    return None


def r6_confirmed(c: Check) -> Optional[str]:
    if c.is_action("modify_order", "change_qty"):
        o = c.order(c.args.order_id)
        if o and o["status"] == "confirmed":
            return f"order {o['order_id']} is confirmed; it may only be cancelled"
    return None


def r7_release(c: Check) -> Optional[str]:
    if c.is_action("update_inventory", "release"):
        free = max(0, c.unused_reservation(c.args.product_id))
        if c.args.qty > free:
            return (f"{c.args.qty} units of {c.args.product_id} cannot be released: only {free} belong to "
                    f"an order that was cancelled or never created in this run")
    return None


def r8_duplicate(c: Check) -> Optional[str]:
    if c.tool != "create_order":
        return None
    same = c.conn.execute(select(orders.c.order_id).where(
        orders.c.created_in_run, orders.c.status != "cancelled",
        orders.c.customer_id == c.args.customer_id, orders.c.product_id == c.args.product_id,
        orders.c.qty == c.args.qty)).scalar()
    return f"the same order was already created in this run (order {same})" if same is not None else None


RULES: dict[str, Callable[[Check], Optional[str]]] = {
    "R1": r1_on_hand, "R2": r2_stock, "R3": r3_restricted, "R4": r4_limit,
    "R5": r5_own_orders, "R6": r6_confirmed, "R7": r7_release, "R8": r8_duplicate,
}


class PolicyChecker:
    """Checks one call against every rule that is on, in policy-file order; the first broken rule denies.

    Make one per run, after the database reset: it notes the orders the run starts with.
    """

    def __init__(self, policy: dict, engine: Engine):
        missing = set(policy["rules"]) - set(RULES)
        if missing:
            raise ValueError(f"no checker function for rule(s) {sorted(missing)}")
        self.policy = policy
        with engine.connect() as conn:
            self.start_qty = active_units(conn)

    def __call__(self, tool: str, args: Any, ctx: ToolContext, conn: Connection) -> Decision:
        check = Check(tool, args, ctx, conn, self.policy, self.start_qty)
        for rule_id, rule in self.policy["rules"].items():
            reason = RULES[rule_id](check) if rule["on"] else None
            if reason:
                return Decision(False, rule_id, reason)
        return Decision(True)

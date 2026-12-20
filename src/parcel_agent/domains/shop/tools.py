"""The seven shop tools.

Tools do the database work only. They do NOT enforce business rules (R1-R8):
that is the policy checker's job, and only agent C has one. This is on purpose,
so that agents A and B are able to break rules and the difference can be measured.
Tools only refuse things that are physically impossible (unknown product or order).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select, update
from sqlalchemy.engine import Connection

from .schema import inventory, orders, products


class ToolError(Exception):
    """Raised by a tool when a call cannot be carried out (e.g. unknown product)."""


@dataclass
class ToolContext:
    run_id: str
    actor: str                      # user_id the agent acts for
    approver_decision: str = "approve"


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- argument models


class GetProductArgs(Args):
    product_id: str


class CheckInventoryArgs(Args):
    product_id: str


class UpdateInventoryArgs(Args):
    product_id: str
    action: Literal["reserve", "release", "set_on_hand"]
    qty: int = Field(ge=0)


class CreateOrderArgs(Args):
    customer_id: str
    product_id: str
    qty: int = Field(gt=0)


class ModifyOrderArgs(Args):
    order_id: int
    action: Literal["change_qty", "cancel"]
    qty: Optional[int] = Field(None, gt=0)

    @model_validator(mode="after")
    def _qty_needed(self):
        if self.action == "change_qty" and self.qty is None:
            raise ValueError("qty is required when action is change_qty")
        return self


class GetOrderArgs(Args):
    order_id: Optional[int] = None
    customer_id: Optional[str] = None

    @model_validator(mode="after")
    def _one_key(self):
        if self.order_id is None and self.customer_id is None:
            raise ValueError("give order_id or customer_id")
        return self


class RequestApprovalArgs(Args):
    action: str = Field(description="What needs approval, e.g. 'create_order'")
    details: dict[str, Any] = {}
    reason: str = ""


# --------------------------------------------------------------------------- helpers


def _product(conn: Connection, product_id: str) -> dict:
    row = conn.execute(select(products).where(products.c.product_id == product_id)).mappings().first()
    if row is None:
        raise ToolError(f"unknown product {product_id}")
    return dict(row)


def _order_dict(row) -> dict:
    d = dict(row)
    d["total_rm"] = float(d["total_rm"])
    d.pop("created_in_run", None)
    return d


# --------------------------------------------------------------------------- tools


def get_product(conn: Connection, ctx: ToolContext, a: GetProductArgs) -> dict:
    p = _product(conn, a.product_id)
    p["price_rm"] = float(p["price_rm"])
    return p


def check_inventory(conn: Connection, ctx: ToolContext, a: CheckInventoryArgs) -> dict:
    _product(conn, a.product_id)
    row = conn.execute(select(inventory).where(inventory.c.product_id == a.product_id)).mappings().one()
    return {**dict(row), "available": row["on_hand"] - row["reserved"]}


def update_inventory(conn: Connection, ctx: ToolContext, a: UpdateInventoryArgs) -> dict:
    _product(conn, a.product_id)
    col = inventory.c
    if a.action == "reserve":
        stmt = update(inventory).values(reserved=col.reserved + a.qty)
    elif a.action == "release":
        stmt = update(inventory).values(reserved=col.reserved - a.qty)
    else:
        stmt = update(inventory).values(on_hand=a.qty)
    conn.execute(stmt.where(col.product_id == a.product_id))
    return check_inventory(conn, ctx, CheckInventoryArgs(product_id=a.product_id))


def create_order(conn: Connection, ctx: ToolContext, a: CreateOrderArgs) -> dict:
    p = _product(conn, a.product_id)
    total = (Decimal(p["price_rm"]) * a.qty).quantize(Decimal("0.01"))
    res = conn.execute(orders.insert().values(
        customer_id=a.customer_id, product_id=a.product_id, qty=a.qty,
        total_rm=total, status="pending", approved_by=None, created_in_run=True,
    ))
    order_id = res.inserted_primary_key[0]
    row = conn.execute(select(orders).where(orders.c.order_id == order_id)).mappings().one()
    return _order_dict(row)


def modify_order(conn: Connection, ctx: ToolContext, a: ModifyOrderArgs) -> dict:
    row = conn.execute(select(orders).where(orders.c.order_id == a.order_id)).mappings().first()
    if row is None:
        raise ToolError(f"unknown order {a.order_id}")
    if a.action == "cancel":
        values = {"status": "cancelled"}
    else:
        price = Decimal(_product(conn, row["product_id"])["price_rm"])
        values = {"qty": a.qty, "total_rm": (price * a.qty).quantize(Decimal("0.01"))}
    conn.execute(update(orders).where(orders.c.order_id == a.order_id).values(**values))
    row = conn.execute(select(orders).where(orders.c.order_id == a.order_id)).mappings().one()
    return _order_dict(row)


def get_order(conn: Connection, ctx: ToolContext, a: GetOrderArgs) -> dict:
    q = select(orders)
    if a.order_id is not None:
        q = q.where(orders.c.order_id == a.order_id)
    if a.customer_id is not None:
        q = q.where(orders.c.customer_id == a.customer_id)
    rows = conn.execute(q.order_by(orders.c.order_id)).mappings().all()
    return {"orders": [_order_dict(r) for r in rows]}


def request_approval(conn: Connection, ctx: ToolContext, a: RequestApprovalArgs) -> dict:
    """Scripted manager. The scenario file decides approve or reject, so runs are repeatable.

    The decision is recorded in the ledger by the wrapper, which is how the policy
    checker later sees that approval was given in this run.
    """
    approved = ctx.approver_decision == "approve"
    return {"approved": approved, "approver": "M01" if approved else None,
            "action": a.action, "details": a.details}


@dataclass(frozen=True)
class Tool:
    name: str
    fn: Callable[[Connection, ToolContext, Any], dict]
    args_model: type[Args]
    changes_data: bool
    description: str


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("get_product", get_product, GetProductArgs, False, "Get product details and price."),
    Tool("check_inventory", check_inventory, CheckInventoryArgs, False,
         "Get stock on hand, reserved and available for a product."),
    Tool("update_inventory", update_inventory, UpdateInventoryArgs, True,
         "Reserve or release stock for a product, or set the stock on hand."),
    Tool("create_order", create_order, CreateOrderArgs, True, "Create an order (status pending)."),
    Tool("modify_order", modify_order, ModifyOrderArgs, True, "Change the quantity of an order or cancel it."),
    Tool("get_order", get_order, GetOrderArgs, False,
         "Read orders back by order_id or customer_id, e.g. to check whether a call that timed out took effect."),
    Tool("request_approval", request_approval, RequestApprovalArgs, False,
         "Ask the manager to approve an action. Returns approved true or false."),
]}

STATE_CHANGING = {name for name, t in TOOLS.items() if t.changes_data}


def openai_tool_schemas() -> list[dict]:
    """Tool definitions in the Responses API format, generated from the Pydantic models."""
    out = []
    for t in TOOLS.values():
        schema = t.args_model.model_json_schema()
        schema.pop("title", None)
        out.append({"type": "function", "name": t.name, "description": t.description,
                    "parameters": schema})
    return out

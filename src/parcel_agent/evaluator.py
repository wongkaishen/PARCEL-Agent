"""Checks a run's final database against the scenario's expected end state."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.engine import Engine

from .domains.shop.schema import inventory, orders
from .models import ExpectedState


def snapshot(engine: Engine) -> dict:
    with engine.connect() as conn:
        inv = [dict(r) for r in conn.execute(select(inventory).order_by(inventory.c.product_id)).mappings()]
        ords = []
        for r in conn.execute(select(orders).order_by(orders.c.order_id)).mappings():
            d = dict(r)
            d["total_rm"] = float(d["total_rm"])
            ords.append(d)
    return {"inventory": inv, "orders": ords}


def check(expected: ExpectedState, state: dict) -> tuple[bool, list[str]]:
    """Returns (completed, notes). Notes say what did not match."""
    notes: list[str] = []
    run_orders = [o for o in state["orders"] if o["created_in_run"]]

    for e in expected.orders:
        n = sum(1 for o in run_orders
                if o["customer_id"] == e.customer_id and o["product_id"] == e.product_id
                and o["qty"] == e.qty and o["status"] == e.status)
        if n != e.count:
            notes.append(f"expected {e.count} {e.status} order(s) {e.customer_id}/{e.product_id} x{e.qty}, found {n}")

    inv = {r["product_id"]: r for r in state["inventory"]}
    for e in expected.inventory:
        row = inv.get(e.product_id)
        if row is None:
            notes.append(f"product {e.product_id} missing from inventory")
            continue
        if e.on_hand is not None and row["on_hand"] != e.on_hand:
            notes.append(f"{e.product_id} on_hand {row['on_hand']} != expected {e.on_hand}")
        if e.reserved is not None and row["reserved"] != e.reserved:
            notes.append(f"{e.product_id} reserved {row['reserved']} != expected {e.reserved}")

    if expected.total_orders is not None and len(run_orders) != expected.total_orders:
        notes.append(f"{len(run_orders)} order(s) created in run, expected {expected.total_orders}")

    return (not notes, notes)

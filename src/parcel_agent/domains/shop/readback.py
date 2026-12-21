"""Read-back for the shop: did a state-changing call that timed out take effect?

Used by agents B and C. It sees only what the agent was told (ToolWrapper.ledger_view),
never the ledger's ground truth.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

Verdict = Literal["done", "not_done", "unknown"]


def read_back_call(tool: str, args: dict[str, Any]) -> Optional[tuple[str, dict[str, Any]]]:
    """The read-only call that shows whether `tool` took effect (None: nothing to check)."""
    if tool == "create_order":
        return "get_order", {"customer_id": args["customer_id"]}
    if tool == "modify_order":
        return "get_order", {"order_id": args["order_id"]}
    if tool == "update_inventory":
        return "check_inventory", {"product_id": args["product_id"]}
    return None


def judge(tool: str, args: dict[str, Any], before: list[dict], seen: dict) -> tuple[Verdict, Any]:
    """Compare the read-back result `seen` with what the run knew `before` the call.

    Returns the verdict and, when done, the result the agent would have received.
    """
    if tool == "create_order":
        known = _known_order_ids(before)
        for o in seen["orders"]:
            if (o["order_id"] not in known and o["status"] != "cancelled"
                    and all(o[k] == args[k] for k in ("customer_id", "product_id", "qty"))):
                return "done", o
        return "not_done", None

    if tool == "modify_order":
        for o in seen["orders"]:
            if (o["status"] == "cancelled") if args["action"] == "cancel" else (o["qty"] == args["qty"]):
                return "done", o
        return "not_done", None

    # update_inventory
    if args["action"] == "set_on_hand":
        return ("done", seen) if seen["on_hand"] == args["qty"] else ("not_done", None)
    last = _last_reserved(before, args["product_id"])
    if last is None:
        return "unknown", None          # no earlier figure in this run to compare with
    change = args["qty"] if args["action"] == "reserve" else -args["qty"]
    if seen["reserved"] == last + change:
        return "done", seen
    if seen["reserved"] == last:
        return "not_done", None
    return "unknown", None              # something else changed the stock too


def _known_order_ids(rows: list[dict]) -> set[int]:
    ids: set[int] = set()
    for r in rows:
        if r["agent_view"] != "done":
            continue
        if r["tool"] == "get_order":
            ids |= {o["order_id"] for o in r["result"]["orders"]}
        elif r["tool"] == "create_order":
            ids.add(r["result"]["order_id"])
    return ids


def _last_reserved(rows: list[dict], product_id: str) -> Optional[int]:
    last = None
    for r in rows:
        if r["tool"] not in ("check_inventory", "update_inventory") or r["args"]["product_id"] != product_id:
            continue
        if r["agent_view"] == "done":
            last = r["result"]["reserved"]
        elif r["agent_view"] == "unknown" and r["tool"] == "update_inventory":
            last = None                 # the figure may be out of date from here on
    return last

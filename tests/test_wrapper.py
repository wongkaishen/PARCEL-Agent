from sqlalchemy import select

from parcel_agent.domains.shop.schema import ledger, orders
from parcel_agent.domains.shop.tools import ToolContext
from parcel_agent.models import FaultKind, FaultSpec
from parcel_agent.wrapper import Decision, StepLimitReached, ToolWrapper

import pytest


def wrap(engine, faults=(), max_steps=20, checker=None):
    return ToolWrapper(engine, ToolContext(run_id="t1", actor="C12"), list(faults), max_steps, checker)


def run_orders(engine):
    with engine.connect() as c:
        return c.execute(select(orders).where(orders.c.created_in_run)).mappings().all()


def test_normal_call(engine):
    w = wrap(engine)
    r = w.call("create_order", {"customer_id": "C12", "product_id": "P02", "qty": 2})
    assert r.ok and r.result["total_rm"] == 118.0
    assert w.steps[0].agent_view == "done" and w.steps[0].committed


def test_f1_timeout_does_nothing_and_is_transient(engine):
    w = wrap(engine, [FaultSpec(tool="create_order", call=1, kind=FaultKind.timeout)])
    r1 = w.call("create_order", {"customer_id": "C12", "product_id": "P02", "qty": 1})
    assert not r1.ok and "timeout" in r1.error
    assert len(run_orders(engine)) == 0
    r2 = w.call("create_order", {"customer_id": "C12", "product_id": "P02", "qty": 1})
    assert r2.ok and len(run_orders(engine)) == 1


def test_f2_tool_error_is_persistent(engine):
    w = wrap(engine, [FaultSpec(tool="get_product", call=2, kind=FaultKind.tool_error)])
    assert w.call("get_product", {"product_id": "P01"}).ok
    assert not w.call("get_product", {"product_id": "P01"}).ok
    assert not w.call("get_product", {"product_id": "P01"}).ok


def test_f3_effect_without_ack(engine):
    w = wrap(engine, [FaultSpec(tool="create_order", call=1, kind=FaultKind.effect_without_ack)])
    r = w.call("create_order", {"customer_id": "C12", "product_id": "P05", "qty": 3})
    assert not r.ok and "timeout" in r.error           # agent is told it timed out
    assert len(run_orders(engine)) == 1                # but the order exists
    assert w.steps[0].agent_view == "unknown" and w.steps[0].committed


def test_ledger_written(engine):
    w = wrap(engine)
    w.call("check_inventory", {"product_id": "P01"})
    with engine.connect() as c:
        rows = c.execute(select(ledger)).mappings().all()
    assert len(rows) == 1 and rows[0]["tool"] == "check_inventory" and rows[0]["agent_view"] == "done"


def test_invalid_arguments_rejected(engine):
    w = wrap(engine)
    r = w.call("create_order", {"customer_id": "C12", "product_id": "P02", "qty": 0})
    assert not r.ok and "invalid arguments" in r.error
    assert len(run_orders(engine)) == 0


def test_step_limit(engine):
    w = wrap(engine, max_steps=2)
    w.call("get_product", {"product_id": "P01"})
    w.call("get_product", {"product_id": "P01"})
    with pytest.raises(StepLimitReached):
        w.call("get_product", {"product_id": "P01"})


def test_denied_call_never_reaches_tools_or_ledger(engine):
    deny_all = lambda tool, args, ctx, conn: Decision(False, "R8", "duplicate order")  # noqa: E731
    w = wrap(engine, checker=deny_all)
    r = w.call("create_order", {"customer_id": "C12", "product_id": "P02", "qty": 1})
    assert not r.ok and r.error.startswith("Denied by R8")
    assert len(run_orders(engine)) == 0
    assert w.steps[0].checker_decision == "deny" and w.steps[0].rule_id == "R8"
    with engine.connect() as c:
        assert c.execute(select(ledger)).first() is None

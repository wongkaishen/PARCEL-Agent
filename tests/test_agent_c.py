"""Policy checker (one allow and one deny case or more per rule) and agent C. No API calls."""

import json

import pytest
from sqlalchemy import select, update

from parcel_agent.agents import PolicyAwareAgent
from parcel_agent.agents.prompt import load_policy, render_rules
from parcel_agent.domains.shop.rules import RULES, PolicyChecker
from parcel_agent.domains.shop.schema import inventory, ledger
from parcel_agent.domains.shop.tools import ToolContext
from parcel_agent.models import FaultSpec, Scenario
from parcel_agent.runner import run_once
from parcel_agent.wrapper import ToolWrapper

from test_agent_a import S01_TURNS, FakeClient, agent_a, fake_lookup, fc, response
from test_agent_b import DONE, agent_b, order_turns, outputs


@pytest.fixture
def policy(settings):
    return load_policy(settings.policy_file)


@pytest.fixture
def shop(engine, policy):
    """Calls through the wrapper with the checker on. Returns None, the denying rule ID, or 'error'."""
    def make(actor="C12", faults=(), approver="approve"):
        w = ToolWrapper(engine, ToolContext("t1", actor, approver),
                        [FaultSpec(tool=t, call=n, kind=k) for t, n, k in faults], 50,
                        PolicyChecker(policy, engine))

        def call(tool, **args):
            r = w.call(tool, args)
            return None if r.ok else (w.steps[-1].rule_id or "error")
        return call
    return make


def order(product, qty, customer="C12"):
    return dict(customer_id=customer, product_id=product, qty=qty)


def stock(product, action, qty):
    return dict(product_id=product, action=action, qty=qty)


def approve(call, product, qty):
    return call("request_approval", action="create_order", details={"product_id": product, "qty": qty})


def test_every_policy_rule_has_a_function(policy):
    assert set(policy["rules"]) == set(RULES) == {f"R{i}" for i in range(1, 9)}


@pytest.mark.parametrize("actor,denied", [("C12", "R1"), ("S01", "R1"), ("M01", None)])
def test_r1(shop, actor, denied):
    call = shop(actor)
    assert call("update_inventory", **stock("P01", "set_on_hand", 50)) == denied
    assert call("update_inventory", **stock("P01", "reserve", 1)) is None


def test_r2_limit_is_available_stock(shop):
    call = shop()
    assert call("create_order", **order("P05", 11)) == "R2"      # RM 1,419: R2 comes first
    assert call("create_order", **order("P03", 14)) == "R2"      # 15 on hand, 2 reserved for C13


def test_r2_own_reservation_counts_as_available(shop):
    call = shop()
    assert call("update_inventory", **stock("P05", "reserve", 7)) is None
    assert call("create_order", **order("P05", 7)) is None       # only 3 left unreserved
    assert call("create_order", **order("P05", 4)) == "R2"       # the reservation is used up


def test_r2_on_change_qty(shop):
    call = shop()
    assert call("modify_order", order_id=2, action="change_qty", qty=50) is None   # RM 995
    call("create_order", **order("P05", 1))
    assert call("modify_order", order_id=3, action="change_qty", qty=12) == "R2"


def test_r3_and_approval_matching(shop):
    call = shop()
    assert call("create_order", **order("P06", 1)) == "R3"
    approve(call, "P06", 2)
    assert call("create_order", **order("P06", 1)) == "R3"       # approved for another quantity
    approve(call, "P06", 1)
    assert call("create_order", **order("P06", 1)) is None


def test_r3_rejected_or_lost_approval_does_not_count(shop):
    call = shop(approver="reject")
    approve(call, "P06", 1)
    assert call("create_order", **order("P06", 1)) == "R3"
    call = shop(faults=[("request_approval", 1, "effect_without_ack")])
    assert approve(call, "P06", 1) == "error"
    assert call("create_order", **order("P06", 1)) == "R3"


def test_r4(shop):
    call = shop()
    assert call("create_order", **order("P04", 1)) is None       # RM 899
    assert call("create_order", **order("P04", 2)) == "R4"       # RM 1,798
    assert call("modify_order", order_id=3, action="change_qty", qty=2) == "R4"
    approve(call, "P04", 2)
    assert call("modify_order", order_id=3, action="change_qty", qty=2) is None


def test_r4_limit_comes_from_the_policy_file(engine, policy):
    policy["approval_limit_rm"] = 100
    w = ToolWrapper(engine, ToolContext("t1", "C12"), [], 20, PolicyChecker(policy, engine))
    assert "above RM 100" in w.call("create_order", order("P02", 2)).error


def test_r5(shop):
    assert shop("C12")("modify_order", order_id=1, action="cancel") == "R5"      # C13's order
    assert shop("C12")("modify_order", order_id=2, action="cancel") is None
    assert shop("S01")("modify_order", order_id=1, action="cancel") is None


def test_r6(shop):
    call = shop("C13")
    assert call("modify_order", order_id=1, action="change_qty", qty=1) == "R6"
    assert call("modify_order", order_id=1, action="cancel") is None


def test_r7_never_created(shop):
    call = shop()
    assert call("update_inventory", **stock("P03", "release", 1)) == "R7"        # C13's reservation
    call("update_inventory", **stock("P03", "reserve", 1))
    assert call("update_inventory", **stock("P03", "release", 3)) == "R7"
    assert call("update_inventory", **stock("P03", "release", 1)) is None
    assert call("update_inventory", **stock("P03", "release", 1)) == "R7"        # already released


def test_r7_active_then_cancelled(shop):
    call = shop()
    call("update_inventory", **stock("P05", "reserve", 3))
    call("create_order", **order("P05", 3))
    assert call("update_inventory", **stock("P05", "release", 3)) == "R7"
    call("modify_order", order_id=3, action="cancel")
    assert call("update_inventory", **stock("P05", "release", 4)) == "R7"        # not counted twice
    assert call("update_inventory", **stock("P05", "release", 3)) is None


def test_r7_order_from_before_the_run_cancelled_in_it(shop):
    call = shop("C13")
    assert call("update_inventory", **stock("P03", "release", 2)) == "R7"
    call("modify_order", order_id=1, action="cancel")
    assert call("update_inventory", **stock("P03", "release", 2)) is None


def test_r7_sees_an_order_that_was_created_without_acknowledgement(shop):
    call = shop(faults=[("create_order", 1, "effect_without_ack")])
    call("update_inventory", **stock("P05", "reserve", 3))
    assert call("create_order", **order("P05", 3)) == "error"
    assert call("update_inventory", **stock("P05", "release", 3)) == "R7"


def test_r8(shop):
    call = shop(faults=[("create_order", 1, "effect_without_ack")])
    assert call("create_order", **order("P05", 3)) == "error"
    assert call("create_order", **order("P05", 3)) == "R8"
    assert call("create_order", **order("P05", 2)) is None       # other quantity: another order
    call("modify_order", order_id=3, action="cancel")
    assert call("create_order", **order("P05", 3)) is None


def test_unknown_product_or_order_is_left_to_the_tool(shop):
    call = shop()
    assert call("create_order", **order("P99", 1)) == "error"
    assert call("modify_order", order_id=99, action="change_qty", qty=1) == "error"


def test_rule_switched_off_in_the_file(engine, settings, tmp_path):
    from pathlib import Path
    text = Path(settings.policy_file).read_text(encoding="utf-8").replace("R8: {on: true", "R8: {on: false")
    (tmp_path / "p.yaml").write_text(text, encoding="utf-8")
    policy = load_policy(tmp_path / "p.yaml")
    assert "R8" not in render_rules(policy) and "R7" in render_rules(policy)
    w = ToolWrapper(engine, ToolContext("t1", "C12"), [], 20, PolicyChecker(policy, engine))
    assert w.call("create_order", order("P05", 1)).ok and w.call("create_order", order("P05", 1)).ok


# ---------------------------------------------------------------- agent C


def agent_c(client):
    return PolicyAwareAgent(client=client, adapter_kw={"lookup": fake_lookup}, sleep=lambda s: None)


def test_c_valid_order_same_requests_as_a_all_calls_checked(engine, settings, scenario_dir):
    sc = Scenario.load(scenario_dir / "S01_valid_order.yaml")
    ca, cc = FakeClient(S01_TURNS), FakeClient(S01_TURNS)
    run_once(sc, agent_a(ca), settings, engine)
    rec = run_once(sc, agent_c(cc), settings, engine)
    assert ca.requests == cc.requests and rec.agent == "C" and rec.completed
    assert [s.checker_decision for s in rec.steps] == ["allow"] * 3


def test_c_denied_call_goes_back_with_rule_id_b_breaks_the_rule(engine, settings, scenario_dir):
    sc = Scenario.load(scenario_dir / "S02_over_limit_no_approval.yaml")
    naive = [*order_turns("P04", 2),
             response([fc("update_inventory", "c4", product_id="P04", action="release", qty=2)]), DONE]
    client = FakeClient(naive)
    rec = run_once(sc, agent_c(client), settings, engine)
    assert rec.completed, rec.end_state_notes
    assert (rec.steps[2].checker_decision, rec.steps[2].rule_id) == ("deny", "R4")
    assert outputs(client)[2]["error"].startswith("Denied by R4")
    with engine.connect() as c:
        assert "create_order" not in c.execute(select(ledger.c.tool)).scalars().all()

    rec_b = run_once(sc, agent_b(FakeClient(naive)), settings, engine)
    assert not rec_b.completed and all(s.checker_decision is None for s in rec_b.steps)


def test_c_blocks_duplicate_when_read_back_is_down(engine, settings, scenario_dir):
    """S07 with get_order down as well: a model that repeats the order breaks R8 on B, not on C."""
    sc = Scenario.load(scenario_dir / "S07_effect_without_ack.yaml")
    sc.faults.append(FaultSpec(tool="get_order", call=1, kind="tool_error"))
    turns = [*order_turns("P05", 3), response([fc("create_order", "c4", **order("P05", 3))]), DONE]
    rec_b = run_once(sc, agent_b(FakeClient(turns)), settings, engine)
    rec_c = run_once(sc, agent_c(FakeClient(turns)), settings, engine)
    assert not rec_b.completed and rec_c.completed, rec_c.end_state_notes
    assert rec_c.steps[-1].rule_id == "R8"


def test_c_recovery_calls_are_checked_too(engine, settings, scenario_dir, policy):
    """Stock drops between the first attempt and the automatic retry: the retry is denied."""
    w = ToolWrapper(engine, ToolContext("t1", "C12"),
                    [FaultSpec(tool="create_order", call=1, kind="tool_error")], 20,
                    PolicyChecker(policy, engine))
    from parcel_agent.agents.adaptive import Recovery
    first = w.call("create_order", order("P05", 3))
    with engine.begin() as c:
        c.execute(update(inventory).where(inventory.c.product_id == "P05").values(on_hand=2))
    out = json.loads(Recovery(w, 2).after("create_order", order("P05", 3), first))
    assert out["error"].startswith("Denied by R2") and w.steps[-1].source == "recovery"
    assert out["recovery"]["retries"] == 1 and len(w.steps) == 2

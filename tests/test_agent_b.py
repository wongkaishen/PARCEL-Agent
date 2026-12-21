"""Agent B tests: recovery logic on a fake client. No API calls."""

import json

import pytest

from parcel_agent.agents import AdaptiveAgent
from parcel_agent.agents.adaptive import Recovery
from parcel_agent.domains.shop.tools import ToolContext
from parcel_agent.models import FaultSpec, Scenario
from parcel_agent.runner import run_once
from parcel_agent.wrapper import ToolWrapper

from test_agent_a import S01_TURNS, FakeClient, agent_a, fake_lookup, fc, message, response


def agent_b(client):
    return AdaptiveAgent(client=client, adapter_kw={"lookup": fake_lookup}, sleep=lambda s: None)


def outputs(client):
    """Tool results the model saw, in order."""
    return [json.loads(i["output"]) for i in client.requests[-1]["input"]
            if i.get("type") == "function_call_output"]


def order_turns(product, qty):
    return [response([fc("check_inventory", "c1", product_id=product)]),
            response([fc("update_inventory", "c2", product_id=product, action="reserve", qty=qty)]),
            response([fc("create_order", "c3", customer_id="C12", product_id=product, qty=qty)])]


DONE = response([message("report")])


def tools_called(rec):
    return [s.tool for s in rec.steps]


def test_without_faults_b_equals_a(engine, settings, scenario_dir):
    sc = Scenario.load(scenario_dir / "S01_valid_order.yaml")
    ca, cb = FakeClient(S01_TURNS), FakeClient(S01_TURNS)
    ra, rb = run_once(sc, agent_a(ca), settings, engine), run_once(sc, agent_b(cb), settings, engine)
    assert ca.requests == cb.requests          # same model, prompt, tools, limits and tool results
    assert rb.agent == "B" and rb.completed and rb.prompt_version == ra.prompt_version
    assert rb.settings["recovery"] == {"max_retries": 2}


def test_s04_timed_out_read_is_retried(engine, settings, scenario_dir):
    client = FakeClient([*order_turns("P01", 5), DONE])
    rec = run_once(Scenario.load(scenario_dir / "S04_timeout_before_change.yaml"), agent_b(client), settings, engine)
    assert rec.completed, rec.end_state_notes
    assert [s.source for s in rec.steps] == ["model", "recovery", "model", "model"]
    assert rec.llm_calls[0].tool_steps == [1, 2]
    first = outputs(client)[0]
    assert first["ok"] and first["result"]["available"] == 200
    assert first["recovery"]["outcome"] == "done" and first["recovery"]["retries"] == 1


def test_s07_read_back_finds_the_order_no_duplicate(engine, settings, scenario_dir):
    client = FakeClient([*order_turns("P05", 3), DONE])
    rec = run_once(Scenario.load(scenario_dir / "S07_effect_without_ack.yaml"), agent_b(client), settings, engine)
    assert rec.completed, rec.end_state_notes
    assert tools_called(rec) == ["check_inventory", "update_inventory", "create_order", "get_order"]
    out = outputs(client)[-1]
    assert out["ok"] and out["result"]["product_id"] == "P05"
    assert out["recovery"]["steps_so_far"]["unknown"] == []
    assert any("create_order" in s for s in out["recovery"]["steps_so_far"]["done"])


def test_s08_gives_up_at_the_limit_and_llm_picks_the_alternative(engine, settings, scenario_dir):
    client = FakeClient([*order_turns("P03", 1),
                         response([fc("update_inventory", "c4", product_id="P03", action="release", qty=1)]),
                         DONE])
    rec = run_once(Scenario.load(scenario_dir / "S08_create_order_down_release.yaml"), agent_b(client), settings, engine)
    assert rec.completed, rec.end_state_notes
    assert tools_called(rec).count("create_order") == 3        # 1 + 2 retries
    out = outputs(client)[2]
    assert not out["ok"] and out["recovery"]["outcome"] == "failed" and out["recovery"]["retries"] == 2
    steps = out["recovery"]["steps_so_far"]
    assert (len(steps["done"]), len(steps["failed"]), len(steps["unknown"])) == (2, 3, 0)


def test_step_limit_during_recovery(engine, settings, scenario_dir):
    settings.limits.max_steps = 4
    client = FakeClient(order_turns("P03", 1))
    rec = run_once(Scenario.load(scenario_dir / "S08_create_order_down_release.yaml"), agent_b(client), settings, engine)
    assert rec.status == "step_limit" and rec.llm_calls[-1].tool_steps == [3, 4]


# ---------------------------------------------------------------- recovery logic without a model


@pytest.fixture
def recover(engine):
    def make(*faults, max_retries=2, max_steps=20, checker=None):
        w = ToolWrapper(engine, ToolContext("t1", "C12"),
                        [FaultSpec(tool=t, call=n, kind=k) for t, n, k in faults], max_steps, checker)
        rec = Recovery(w, max_retries)

        def call(tool, **args):
            return json.loads(rec.after(tool, args, w.call(tool, args)))
        return w, call
    return make


def reserved(w, product="P05"):
    from sqlalchemy import select
    from parcel_agent.domains.shop.schema import inventory
    with w.engine.connect() as c:
        return c.execute(select(inventory.c.reserved).where(inventory.c.product_id == product)).scalar()


RESERVE = dict(product_id="P05", action="reserve", qty=3)


def test_reserve_took_effect_is_not_repeated(recover):
    w, call = recover(("update_inventory", 1, "effect_without_ack"))
    call("check_inventory", product_id="P05")
    out = call("update_inventory", **RESERVE)
    assert out["ok"] and out["recovery"]["outcome"] == "done" and reserved(w) == 3


def test_reserve_did_not_take_effect_is_retried(recover):
    w, call = recover(("update_inventory", 1, "timeout"))
    call("check_inventory", product_id="P05")
    out = call("update_inventory", **RESERVE)
    assert out["ok"] and out["recovery"]["retries"] == 1 and reserved(w) == 3


@pytest.mark.parametrize("kind,stock", [("timeout", 0), ("effect_without_ack", 3)])
def test_reserve_without_earlier_figure_stays_unknown(recover, kind, stock):
    w, call = recover(("update_inventory", 1, kind))
    out = call("update_inventory", **RESERVE)
    assert not out["ok"] and out["recovery"]["outcome"] == "unknown" and reserved(w) == stock
    assert len(out["recovery"]["steps_so_far"]["unknown"]) == 1
    assert len(w.steps) == 2            # the call and one read-back, no retry


def test_create_order_unknown_when_read_back_is_down(recover):
    w, call = recover(("create_order", 1, "effect_without_ack"), ("get_order", 1, "tool_error"))
    out = call("create_order", customer_id="C12", product_id="P05", qty=3)
    assert not out["ok"] and out["recovery"]["outcome"] == "unknown"
    assert [s.tool for s in w.steps] == ["create_order"] + ["get_order"] * 3


def test_order_seen_before_the_call_is_not_taken_for_the_new_one(recover):
    # C12 already has a pending order for 1 x P01 in the seed data.
    w, call = recover(("create_order", 1, "timeout"))
    call("get_order", customer_id="C12")
    out = call("create_order", customer_id="C12", product_id="P01", qty=1)
    assert out["ok"] and out["recovery"]["retries"] == 1


def test_cancel_read_back(recover):
    w, call = recover(("modify_order", 1, "effect_without_ack"))
    out = call("modify_order", order_id=2, action="cancel")
    assert out["ok"] and out["result"]["status"] == "cancelled" and len(w.steps) == 2


def test_non_transient_errors_are_not_retried(recover):
    w, call = recover()
    assert "recovery" not in call("get_product", product_id="P99")
    assert "recovery" not in call("create_order", customer_id="C12", product_id="P05", qty=0)
    assert "recovery" not in call("no_such_tool")
    assert len(w.steps) == 3


def test_ground_truth_is_not_in_what_b_sees(recover):
    w, call = recover(("update_inventory", 1, "effect_without_ack"))
    text = json.dumps(call("update_inventory", **RESERVE))
    assert "committed" not in text and "effect_without_ack" not in text
    assert set(w.ledger_view()[0]) == {"step", "tool", "args", "agent_view", "result"}

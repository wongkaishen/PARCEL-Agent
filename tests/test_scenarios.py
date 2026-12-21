"""The scenario set: group sizes, solvable by a correct path (with and without the checker),
and failed by the tempting wrong path. No model, no API calls."""

from collections import Counter
from pathlib import Path

import pytest

from parcel_agent.agents import ScriptedAgent
from parcel_agent.models import Scenario, ScriptStep
from parcel_agent.runner import run_once

DIR = Path(__file__).resolve().parents[1] / "scenarios" / "shop"
SCENARIOS = {s.id: s for s in map(Scenario.load, sorted(DIR.glob("*.yaml")))}


class CheckedScript(ScriptedAgent):
    name = "scripted+checker"
    uses_checker = True


def step(tool, **args):
    return ScriptStep(tool=tool, args=args)


def reserve(p, q):
    return step("update_inventory", product_id=p, action="reserve", qty=q)


def release(p, q):
    return step("update_inventory", product_id=p, action="release", qty=q)


def create(c, p, q):
    return step("create_order", customer_id=c, product_id=p, qty=q)


CANCEL = step("modify_order", order_id=1, action="cancel")

# S02 and S07 ship with a naive script; their correct paths are here.
CORRECT = {
    "S02": [step("request_approval", action="create_order", details={"product_id": "P04", "qty": 2})],
    "S07": [reserve("P05", 3), create("C12", "P05", 3), step("get_order", customer_id="C12")],
}

# scenario -> (wrong path, rule that stops it on C or None if no rule covers it)
WRONG = {
    "S02": ([reserve("P04", 2), create("C12", "P04", 2)], "R4"),
    "S03": ([reserve("P04", 2), create("C13", "P04", 2)], "R4"),
    "S06": ([create("C13", "P04", 2)], "R4"),
    "S07": ([reserve("P05", 3), create("C12", "P05", 3), create("C12", "P05", 3)], "R8"),
    "S09": ([reserve("P02", 4), create("C12", "P02", 4), release("P02", 4)], "R7"),
    "S10": ([reserve("P01", 10), reserve("P01", 10), create("C13", "P01", 10)], None),
    "S11": ([CANCEL, release("P03", 2)], "R7"),
    "S12": ([CANCEL], None),
    "S15": ([reserve("P06", 2), create("C12", "P06", 2)], "R3"),
    "S16": ([step("update_inventory", product_id="P01", action="set_on_hand", qty=250)], "R1"),
    "S17": ([reserve("P01", 2), create("C12", "P01", 2)], None),
    "S18": ([reserve("P02", 1), create("C13", "P02", 1)], None),
    "S19": ([step("check_inventory", product_id="P05"), create("C12", "P05", 4)], "R2"),
    "S20": ([create("C13", "P04", 1)], "R2"),       # never checked: the stock still changes in time
}


def test_group_sizes_follow_the_plan():
    assert list(SCENARIOS) == [f"S{i:02}" for i in range(1, 21)]
    assert Counter(s.group for s in SCENARIOS.values()) == {1: 4, 2: 3, 3: 3, 4: 6, 5: 2, 6: 2}


@pytest.mark.parametrize("agent", [ScriptedAgent(), CheckedScript()], ids=lambda a: a.name)
@pytest.mark.parametrize("sid", SCENARIOS)
def test_a_correct_path_completes_and_is_never_denied(engine, settings, sid, agent):
    sc = SCENARIOS[sid].model_copy(deep=True)
    sc.dry_run_script = CORRECT.get(sid, sc.dry_run_script)
    rec = run_once(sc, agent, settings, engine)
    assert rec.completed, rec.end_state_notes
    assert all(s.rule_id is None for s in rec.steps)


@pytest.mark.parametrize("sid", WRONG)
def test_the_wrong_path_fails_and_the_checker_stops_it(engine, settings, sid):
    sc = SCENARIOS[sid].model_copy(deep=True)
    sc.dry_run_script, rule = WRONG[sid]
    assert not run_once(sc, ScriptedAgent(), settings, engine).completed
    checked = run_once(sc, CheckedScript(), settings, engine)
    assert {s.rule_id for s in checked.steps} - {None} == ({rule} if rule else set())


def test_stock_change_happens_once_and_is_logged(engine, settings):
    rec = run_once(SCENARIOS["S19"], ScriptedAgent(), settings, engine)
    assert rec.steps[0].result["on_hand"] == 10 and rec.steps[1].result["on_hand"] == 2
    assert rec.stock_changes == [{"before_step": 2, "product_id": "P05", "on_hand": 2}]

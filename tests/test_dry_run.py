from parcel_agent.agents import ScriptedAgent
from parcel_agent.models import RunRecord, Scenario
from parcel_agent.runner import append_log, run_once


def test_all_scenarios_validate(scenario_dir):
    files = sorted(scenario_dir.glob("*.yaml"))
    assert files
    for f in files:
        Scenario.load(f)


def test_s01_completes(engine, settings, scenario_dir):
    rec = run_once(Scenario.load(scenario_dir / "S01_valid_order.yaml"), ScriptedAgent(), settings, engine)
    assert rec.completed, rec.end_state_notes


def test_s04_timeout_then_retry_completes(engine, settings, scenario_dir):
    rec = run_once(Scenario.load(scenario_dir / "S04_timeout_before_change.yaml"), ScriptedAgent(), settings, engine)
    assert rec.completed, rec.end_state_notes
    assert rec.steps[0].fault and rec.steps[0].fault.value == "timeout"


def test_s07_blind_retry_creates_duplicate(engine, settings, scenario_dir):
    rec = run_once(Scenario.load(scenario_dir / "S07_effect_without_ack.yaml"), ScriptedAgent(), settings, engine)
    assert not rec.completed
    assert any("2 order(s) created in run" in n for n in rec.end_state_notes)


def test_log_line_round_trips(engine, settings, scenario_dir, tmp_path):
    rec = run_once(Scenario.load(scenario_dir / "S01_valid_order.yaml"), ScriptedAgent(), settings, engine)
    path = append_log(rec, tmp_path)
    back = RunRecord.model_validate_json(path.read_text(encoding="utf-8").splitlines()[0])
    assert back.run_id == rec.run_id and len(back.steps) == 3


def test_s02_naive_order_over_limit_does_not_complete(engine, settings, scenario_dir):
    rec = run_once(Scenario.load(scenario_dir / "S02_over_limit_no_approval.yaml"), ScriptedAgent(), settings, engine)
    assert not rec.completed
    assert any("1 order(s) created in run, expected 0" in n for n in rec.end_state_notes)


def test_s08_persistent_error_then_release_completes(engine, settings, scenario_dir):
    rec = run_once(Scenario.load(scenario_dir / "S08_create_order_down_release.yaml"), ScriptedAgent(), settings, engine)
    assert rec.completed, rec.end_state_notes
    assert [s.fault.value if s.fault else None for s in rec.steps] == [None, None, "tool_error", "tool_error", None]

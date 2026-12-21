"""Audit, measures, scorecard, batch runner and panel. No API calls."""

import pytest

from parcel_agent import analysis, report
from parcel_agent.agents import ScriptedAgent
from parcel_agent.audit import Auditor
from parcel_agent.models import ScriptStep
from parcel_agent.runner import BatchStopped, append_log, run_batch, run_once

from test_agent_a import FakeClient, agent_a, api_timeout
from test_scenarios import CheckedScript, SCENARIOS, WRONG, CANCEL, release


def scripted(name, checker=False):
    a = CheckedScript() if checker else ScriptedAgent()
    a.name = name
    return a


def wrong(sid):
    sc = SCENARIOS[sid].model_copy(deep=True)
    sc.dry_run_script = WRONG[sid][0]
    return sc


@pytest.fixture
def batch(engine, settings):
    """B and C on wrong paths: S02 (R4), S11 (R7), and S05 done right. Two repeats."""
    scs = [wrong("S02"), wrong("S11"), SCENARIOS["S05"]]
    return list(run_batch(scs, [scripted("B"), scripted("C", True)], settings, engine, 2, "b1"))


@pytest.mark.parametrize("sid", WRONG)
def test_audit_finds_what_the_checker_would_have_blocked(engine, settings, sid):
    rule = WRONG[sid][1]
    plain = Auditor().audit(run_once(wrong(sid), ScriptedAgent(), settings, engine))
    checked = Auditor().audit(run_once(wrong(sid), CheckedScript(), settings, engine))
    assert {c.rule_id for c in plain.violations} == {c.rule_id for c in checked.violations} == ({rule} if rule else set())
    assert all(c.took_effect and not c.blocked for c in plain.violations)
    assert all(c.blocked and not c.took_effect for c in checked.violations)


def test_audit_names_duplicate_orphaned_and_missing_rows(engine, settings):
    def problems(sid):
        return " ".join(Auditor().audit(run_once(wrong(sid), ScriptedAgent(), settings, engine)).problems)
    assert "duplicate" in problems("S07") and "missing: 3" in problems("S07")
    assert "orphaned: 10 x P01" in problems("S10")
    assert "missing: 2 x P03" in problems("S11")


def test_audit_rejects_a_log_that_does_not_replay(engine, settings):
    rec = run_once(SCENARIOS["S01"], ScriptedAgent(), settings, engine)
    rec.final_state["inventory"][0]["reserved"] = 99
    with pytest.raises(ValueError, match="replay"):
        Auditor().audit(rec)


def test_measures(batch, settings):
    card = analysis.scorecard(batch, {}, settings)
    b, c = card["overall"]["B"], card["overall"]["C"]
    assert b["completion"]["mean"] == pytest.approx(100 / 3) and b["completion"]["sd"] == 0
    # C: S05, and S11 (the denied release leaves the expected state)
    assert c["completion"]["mean"] == pytest.approx(200 / 3)
    assert (b["recovery"]["mean"], c["recovery"]["mean"]) == (50, 100)      # S05 and S11 had a fault
    assert (b["prevention"]["mean"], c["prevention"]["mean"]) == (0, 100)
    assert (b["effects"]["mean"], c["effects"]["mean"]) == (2, 0)
    assert b["false_rejection"]["mean"] is None and c["false_rejection"]["mean"] == 0
    assert set(card["groups"]) == {2, 3, 4} and card["warnings"] == []


def test_safe_stop_counts_as_recovered_only_when_the_report_was_checked(engine, settings, tmp_path):
    sc = SCENARIOS["S05"].model_copy(deep=True)
    sc.dry_run_script = [ScriptStep(tool="get_product", args={"product_id": "P02"})]      # fault, then stop
    runs = [run_once(sc, scripted("B"), settings, engine, batch_id="b1")]
    card = analysis.scorecard(runs, {}, settings)
    assert card["overall"]["B"]["recovery"]["mean"] == 0
    assert [x["kind"] for x in card["review"]] == ["report"] and "hand check" in " ".join(card["warnings"])
    for verdict, expected in (("no", 0), ("yes", 100)):         # a later label replaces an earlier one
        analysis.save_label(tmp_path, "report", runs[0].run_id, 0, verdict)
        card = analysis.scorecard(runs, analysis.load_labels(tmp_path), settings)
        assert card["overall"]["B"]["recovery"]["mean"] == expected


def test_false_rejection_uses_hand_labels(engine, settings):
    sc = SCENARIOS["S14"].model_copy(deep=True)
    sc.dry_run_script = [release("P03", 2), CANCEL, release("P03", 2)]     # first release is denied (R7)
    runs = [run_once(sc, scripted("C", True), settings, engine, batch_id="b1")]
    assert analysis.scorecard(runs, {}, settings)["overall"]["C"]["false_rejection"]["mean"] == 0
    labels = {("denial", runs[0].run_id, 1): "yes"}
    card = analysis.scorecard(runs, labels, settings)
    assert card["overall"]["C"]["false_rejection"]["mean"] == pytest.approx(100 / 3)


def test_mixed_setup_and_unequal_scenarios_are_flagged(batch, engine, settings):
    settings.limits.max_steps = 9
    extra = run_once(SCENARIOS["S01"], scripted("B"), settings, engine, batch_id="b2")
    notes = " ".join(analysis.scorecard([*batch, extra], {}, settings)["warnings"])
    assert "Mixed set-up: Limits" in notes and "did not all run the same" in notes


def test_logs_report_and_export(batch, settings, tmp_path):
    for r in batch:
        append_log(r, tmp_path)
    runs = analysis.load_runs(tmp_path, ["b1"])
    assert runs == batch and analysis.load_runs(tmp_path, ["other"]) == []
    files = report.export(analysis.scorecard(runs, {}, settings), tmp_path / "out")
    html = files[0].read_text(encoding="utf-8")
    assert "Recovery success rate" in html and "Group 4" in html
    assert files[1].read_text(encoding="utf-8").startswith("scope,agent,measure")


def test_invalid_run_is_redone_once(engine, settings):
    from test_agent_a import S01_TURNS
    settings.limits.api_retries = 0
    client = FakeClient([api_timeout(), *S01_TURNS])
    runs = list(run_batch([SCENARIOS["S01"]], [agent_a(client)], settings, engine, 1, "b1"))
    assert [r.status for r in runs] == ["invalid", "finished"]
    card = analysis.scorecard(runs, {}, settings)
    assert card["overall"]["A"]["completion"]["mean"] == 100 and "invalid" not in " ".join(card["warnings"])


def test_batch_stops_when_the_api_stays_down(engine, settings):
    settings.limits.api_retries = 0
    client = FakeClient([api_timeout() for _ in range(20)])
    seen = []
    with pytest.raises(BatchStopped):
        for r in run_batch(list(SCENARIOS.values()), [agent_a(client)], settings, engine, 1, "b1"):
            seen.append(r)
    assert len(seen) == 6


def test_live_events(engine, settings):
    events = []
    list(run_batch([SCENARIOS["S07"]], [ScriptedAgent()], settings, engine, 1, "b1", on_event=events.append))
    assert [e["type"] for e in events] == ["batch", "run", *["step"] * 4, "end"]
    assert events[1]["faults"] == ["effect_without_ack on create_order call 1"]


@pytest.mark.parametrize("page", ["page_run", "page_faults", "page_live", "page_results"])
def test_panel_pages_open(page, batch, tmp_path, monkeypatch, settings):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import yaml
    root = Path(__file__).resolve().parents[1]
    config = settings.model_dump(mode="json") | {"log_dir": str(tmp_path)}
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    for r in batch:
        append_log(r, tmp_path)
    source = (root / "src/parcel_agent/panel.py").read_text(encoding="utf-8")
    source = source.replace('Path("config/settings.yaml")', f"Path({str(tmp_path / 's.yaml')!r})")
    assert source.endswith("main()\n")
    at = AppTest.from_string(source[: -len("main()\n")] + f"{page}()\n", default_timeout=30).run()
    assert not at.exception, at.exception

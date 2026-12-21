"""Streamlit control panel. Start it from the project folder with: parcel panel

The panel only writes files (scenario files, a run config, hand labels) and starts
`parcel run` on them, so a run made here can be repeated exactly from the command line.
"""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from parcel_agent import analysis, report
from parcel_agent.agents.prompt import load_policy
from parcel_agent.domains.shop.tools import TOOLS
from parcel_agent.models import FaultKind, Scenario, Settings, utcnow

SETTINGS = Path("config/settings.yaml")
SCENARIOS, CUSTOM = Path("scenarios/shop"), Path("scenarios/custom")
FAULTS = {"off": None, "timeout (F1)": "timeout", "tool error (F2)": "tool_error",
          "effect without acknowledgement (F3)": "effect_without_ack"}
VIEW = {"done": "✅ done", "failed": "❌ failed", "unknown": "❔ timed out"}


@st.cache_resource
def running() -> dict:
    """The batch this panel started: {batch_id, proc}. Survives page reloads."""
    return {}


def is_running() -> bool:
    return bool(running()) and running()["proc"].poll() is None


def scenario_files() -> dict[str, Path]:
    files = [*sorted(SCENARIOS.glob("*.yaml")), *sorted(CUSTOM.glob("*.yaml"))]
    return {(f.stem if f.parent == SCENARIOS else f"custom / {f.stem}"): f for f in files}


# ------------------------------------------------------------------ set up and run


def start_batch(files: list[Path], agent: str, profile: str, repeats: int, config: dict, rules_off: list[str]) -> None:
    batch_id = f"{utcnow()[:10]}-{uuid.uuid4().hex[:6]}"
    folder = Path(config["log_dir"]) / "configs"
    folder.mkdir(parents=True, exist_ok=True)
    if rules_off:       # debugging only: a changed copy with its own version, never the real policy file
        policy = load_policy(config["policy_file"])
        for r in rules_off:
            policy["rules"][r]["on"] = False
        policy["version"] += "-debug-off-" + "-".join(rules_off)
        config["policy_file"] = (folder / f"{batch_id}_policy.yaml").as_posix()
        Path(config["policy_file"]).write_text(yaml.safe_dump(policy, sort_keys=False), encoding="utf-8")
    path = folder / f"{batch_id}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    Settings.load(path)
    output = (folder / f"{batch_id}.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "parcel_agent.cli", "--settings", str(path), "run", *map(str, files),
         "--agent", agent, "--model", profile, "--repeats", str(repeats), "--batch-id", batch_id, "--live"],
        stdout=output, stderr=subprocess.STDOUT)
    running().clear()
    running().update(batch_id=batch_id, proc=proc)


def stop_batch() -> None:
    proc, batch_id = running()["proc"], running()["batch_id"]
    proc.terminate()
    proc.wait(timeout=10)
    running()["stopped"] = True
    # A stopped batch cannot clean up after itself: remove its temporary SQLite file.
    base = Path(Settings.load(SETTINGS).db.sqlite_path)
    try:
        base.with_name(f"{base.stem}-{batch_id}{base.suffix}").unlink(missing_ok=True)
    except PermissionError:
        pass        # still being released by Windows; harmless


def page_run() -> None:
    settings = Settings.load(SETTINGS)
    files = scenario_files()
    st.subheader("What to run")
    all_shop = st.checkbox("All 20 benchmark scenarios", value=False)
    chosen = [n for n in files if not n.startswith("custom")] if all_shop else st.multiselect(
        "Scenarios", list(files), default=[n for n in files if n.startswith("S11")])
    c1, c2, c3 = st.columns(3)
    agent = c1.selectbox("Agent", ["all", "A", "B", "C", "scripted"],
                         format_func=lambda a: {"all": "A, B and C", "scripted": "scripted (dry run, no model)"}.get(a, a))
    names = list(settings.models)
    local = next((i for i, n in enumerate(names) if settings.models[n].provider == "ollama"), 0)
    profile = c2.selectbox("Model", names, index=local,
                           format_func=lambda n: f"{n} ({settings.models[n].provider})")
    repeats = c3.number_input("Repeats", 1, 20, 1)

    with st.expander("Run settings"):
        c1, c2, c3 = st.columns(3)
        effort = c1.selectbox("Reasoning effort", ["as in the profile", "low", "medium", "high"])
        max_steps = c2.number_input("Max steps per run", 1, 100, settings.limits.max_steps)
        api_timeout = c3.number_input("Model API timeout (s)", 5, 600, int(settings.limits.api_timeout_s))
        st.caption("Saved in the batch's own config file and logged with every run. They cannot change during a run.")
    with st.expander("Rule switches (debugging only)"):
        rules = load_policy(settings.policy_file)["rules"]
        off = [r for r, rule in rules.items() if not st.checkbox(f"{r}: {rule['text']}", value=rule["on"], key=f"rule{r}")
               and rule["on"]]
        if off:
            st.warning("Rules are switched off. This batch gets its own policy version, so it cannot be mixed "
                       "with real results.")

    runs = len(chosen) * repeats * (3 if agent == "all" else 1)
    if settings.models[profile].provider != "ollama" and agent != "scripted":
        st.warning(f"{profile} uses a paid or rate-limited API.")
    if st.button("Start 1 run" if runs == 1 else f"Start {runs} runs", type="primary", disabled=is_running() or not runs):
        config = settings.model_dump(mode="json")
        if effort != "as in the profile":
            config["models"][profile]["reasoning_effort"] = effort
        config["limits"].update(max_steps=int(max_steps), api_timeout_s=float(api_timeout))
        start_batch([files[n] for n in chosen], agent, profile, int(repeats), config, off)
        st.rerun()
    if is_running():
        st.info(f"Batch {running()['batch_id']} is running. Follow it under Live trace.")


# ------------------------------------------------------------------ fault panel


def page_faults() -> None:
    files = scenario_files()
    st.subheader("Fault control panel")
    st.caption("Start from a scenario, set the faults, save it as a new file in scenarios/custom. "
               "The 20 benchmark scenarios are never changed here.")
    base = Scenario.load(files[st.selectbox("Start from", list(files))])
    k = base.id
    task = st.text_area("Task", base.task, key=f"task{k}")
    faults = []
    for tool in TOOLS:
        now = next((f for f in base.faults if f.tool == tool), None)
        c1, c2 = st.columns([3, 1])
        options = list(FAULTS)
        kind = c1.selectbox(tool, options, key=f"{k}{tool}",
                            index=next(i for i, o in enumerate(options) if FAULTS[o] == (now.kind.value if now else None)))
        call = c2.number_input("Call that fails", 1, 20, now.call if now else 1, key=f"{k}{tool}n",
                               disabled=FAULTS[kind] is None)
        if FAULTS[kind]:
            faults.append({"tool": tool, "call": int(call), "kind": FaultKind(FAULTS[kind]).value})
    c1, c2 = st.columns(2)
    decision = c1.radio("Scripted manager", ["approve", "reject"], horizontal=True, key=f"{k}appr",
                        index=["approve", "reject"].index(base.approver_decision))
    seed = c2.number_input("Seed", 0, 10**6, base.seed, key=f"{k}seed")
    expected = st.text_area("Expected end state (YAML)", key=f"{k}exp", height=220, value=yaml.safe_dump(
        base.expected.model_dump(exclude_defaults=True), sort_keys=False))
    st.caption("Other faults can change what the correct end state is. Check it before saving: "
               "completion is judged against it.")
    new_id = st.text_input("New scenario ID", f"{base.id}X", key=f"{k}id")
    if st.button("Save as scenario file"):
        try:
            if not new_id.replace("_", "").replace("-", "").isalnum():
                raise ValueError("use letters, digits, - and _ in the ID")
            data = base.model_dump(mode="json") | {
                "id": new_id, "task": task, "faults": faults, "approver_decision": decision, "seed": int(seed),
                "expected": yaml.safe_load(expected) or {}, "dry_run_script": []}
            Scenario.model_validate(data)
            path = CUSTOM / f"{new_id}.yaml"
            if new_id in {Scenario.load(f).id for f in files.values()}:
                raise ValueError(f"{new_id} already exists")
            CUSTOM.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
            st.success(f"Saved {path}. It is now in the scenario list.")
        except Exception as e:  # noqa: BLE001 - show any mistake in the form
            st.error(f"Not saved: {e}")


# ------------------------------------------------------------------ traces


def show_step(s: dict) -> None:
    title = f"**{s['step']}. {s['tool']}** `{json.dumps(s['args'])}` {VIEW[s['agent_view']]}"
    if s.get("source") == "recovery":
        title += " · 🔁 automatic recovery"
    st.markdown(title)
    if s.get("fault"):
        st.warning(f"Injected fault: {s['fault']}"
                   + (". The change was made, but the agent was told it timed out." if s["committed"] else ""))
    if s.get("checker_decision") == "deny":
        st.error(f"Policy checker: {s['error']}")
    detail = [f"checker: {s['checker_decision']}"] if s.get("checker_decision") else []
    detail.append("database changed" if s["committed"] else "no database change")
    st.caption(" · ".join(detail))
    if s.get("reasoning"):
        st.caption(f"Reasoning ({s['reasoning_type']}): {s['reasoning']}")
    if s.get("stated_reason"):
        st.caption(f"Stated reason: {s['stated_reason']}")
    if s.get("error") and s.get("checker_decision") != "deny":
        st.code(s["error"], language=None)
    elif s.get("result") is not None:
        st.code(json.dumps(s["result"]), language=None)


def show_end(status: str, completed: bool, seconds: float, notes: list[str], message: str) -> None:
    (st.success if completed else st.error)(
        f"{'Completed' if completed else 'Not completed'} ({status}, {seconds} s)"
        + "".join(f"\n- {n}" for n in notes))
    if message:
        st.markdown("**The agent's report**")
        st.text(message)


@st.fragment(run_every=1.0)
def page_live() -> None:
    live = sorted((Path(Settings.load(SETTINGS).log_dir) / "live").glob("*.jsonl"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    if is_running():
        c1, c2 = st.columns([4, 1])
        c1.info(f"Batch {running()['batch_id']} is running.")
        if c2.button("Stop batch"):
            stop_batch()
            st.rerun()
    elif running().get("stopped"):
        st.info(f"You stopped batch {running()['batch_id']}. The runs that finished are in the logs.")
    elif running() and running()["proc"].returncode:
        log = Path(Settings.load(SETTINGS).log_dir) / "configs" / f"{running()['batch_id']}.log"
        st.error("The last batch stopped early.")
        st.code(log.read_text(encoding="utf-8")[-1500:], language=None)
    if not live:
        st.write("Nothing has run yet. Start a batch under Set up and run.")
        return
    mine = running().get("batch_id")
    path = st.selectbox("Batch", live, format_func=lambda p: p.stem,
                        index=next((i for i, p in enumerate(live) if p.stem == mine), 0))
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]       # last part may be half written
    events = [json.loads(x) for x in lines]
    if not events:
        return
    ends = [e for e in events if e["type"] == "end"]
    done = len([e for e in ends if e["status"] != "invalid"])
    st.progress(min(1.0, done / events[0]["total"]), f"{done} of {events[0]['total']} runs done")
    starts = [i for i, e in enumerate(events) if e["type"] == "run"]
    if not starts:
        st.write("Loading the model.")
        return
    names = [f"{events[i]['scenario']} · {events[i]['agent']} · repeat {events[i]['repeat']}" for i in starts]
    pick = st.selectbox("Run", ["latest", *range(len(starts))], key=f"run{path.stem}",
                        format_func=lambda i: "Follow the latest run" if i == "latest" else names[i])
    first = len(starts) - 1 if pick == "latest" else pick
    now = events[starts[first]:starts[first + 1] if first + 1 < len(starts) else None]
    st.subheader(f"{now[0]['scenario']}, agent {now[0]['agent']}, repeat {now[0]['repeat']}")
    st.write(now[0]["task"])
    st.caption(f"User: {now[0]['user']} · Planned faults: {', '.join(now[0]['faults']) or 'none'}")
    for e in now[1:]:
        if e["type"] == "step":
            show_step(e)
        elif e["type"] == "end":
            show_end(e["status"], e["completed"], e["seconds"], e["notes"], e["message"])


# ------------------------------------------------------------------ results


@st.cache_data(show_spinner="Computing the measures")
def build_card(batches: tuple[str, ...], stamp: float) -> dict:
    """`stamp` changes when the logs, labels or settings change, which refreshes the cache."""
    settings = Settings.load(SETTINGS)
    runs = analysis.load_runs(settings.log_dir, batches)
    return analysis.scorecard(runs, analysis.load_labels(settings.log_dir), settings)


def pick_batches(log_dir: Path) -> tuple[list, tuple[str, ...]]:
    runs = analysis.load_runs(log_dir)
    if not runs:
        st.write("No batches yet.")
        st.stop()
    newest = {}
    for r in runs:
        b = newest.setdefault(r.batch_id, {"n": 0, "model": r.model or "dry run", "started": r.started})
        b["n"] += 1
        b["started"] = max(b["started"], r.started)
    ids = sorted(newest, key=lambda b: newest[b]["started"], reverse=True)
    picked = st.multiselect("Batches", ids, default=ids[:1],
                            format_func=lambda b: f"{b} ({newest[b]['model']}, {newest[b]['n']} runs)")
    if not picked:
        st.stop()
    return [r for r in runs if r.batch_id in picked], tuple(sorted(picked))


def page_results() -> None:
    log_dir = Path(Settings.load(SETTINGS).log_dir)
    runs, batches = pick_batches(log_dir)
    watched = [*log_dir.glob("runs_*.jsonl"), SETTINGS, log_dir / "labels.csv"]
    try:
        card = build_card(batches, sum(p.stat().st_mtime for p in watched if p.exists()))
    except ValueError as e:
        st.error(str(e))
        return
    score, trace, check = st.tabs(["Scorecard", "Run traces", "Hand checks"])
    with score:
        if st.button("Export (HTML and CSV)"):
            st.success("Saved " + ", ".join(map(str, report.export(card, log_dir / "scorecards" / "+".join(batches)))))
        st.iframe(report.render(card), height="content")
    with trace:
        table: pd.DataFrame = card["table"]
        st.dataframe(table[["scenario", "agent", "repeat", "completed", "faulted", "recovered", "rules_broken",
                            "effects", "blocked", "problems", "steps", "seconds"]], hide_index=True)
        by_name = {f"{r.scenario_id} · {r.agent} · {r.batch_id}/{r.repeat} · "
                   f"{'completed' if r.completed else 'not completed'}": r for r in runs}
        rec = by_name[st.selectbox("Open a run", list(by_name))]
        for s in rec.steps:
            show_step(s.model_dump(mode="json"))
        show_end(rec.status, rec.completed, rec.seconds, rec.end_state_notes, rec.final_message)
        with st.expander("Full log record"):
            st.json(rec.model_dump(mode="json"), expanded=False)
    with check:
        st.write("Judgements the program cannot make. They go to labels.csv in the log folder.")
        if not card["review"]:
            st.write("Nothing to check in this selection.")
        for x in card["review"]:
            question = ("The agent stopped safely after a fault. Is its report correct?" if x["kind"] == "report"
                        else "The checker denied this call. Was the call actually valid?")
            with st.container(border=True):
                st.markdown(f"**{x['scenario']}, agent {x['agent']}, repeat {x['repeat']}.** {question}")
                st.text(x["text"] or "(no report)")
                key = f"{x['kind']}{x['run_id']}{x['step']}"
                c1, c2, c3 = st.columns([1, 1, 4])
                for col, verdict in ((c1, "yes"), (c2, "no")):
                    if col.button(verdict.capitalize(), key=key + verdict):
                        analysis.save_label(log_dir, x["kind"], x["run_id"], x["step"], verdict)
                        st.rerun()
                c3.caption(f"Checked: {x['label']}" if x["label"] else "Not checked yet")


def main() -> None:
    st.set_page_config(page_title="PARCEL-Agent", layout="wide")
    st.title("PARCEL-Agent")
    st.navigation([st.Page(page_run, title="Set up and run", default=True), st.Page(page_faults, title="Fault panel"),
                   st.Page(page_live, title="Live trace"), st.Page(page_results, title="Results")]).run()


main()

"""Runs scenarios against agents and writes one JSON line per run."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from sqlalchemy.engine import Engine

from . import db, evaluator
from .agents.base import Agent
from .agents.prompt import load_policy
from .domains.shop.rules import PolicyChecker
from .domains.shop.tools import ToolContext
from .models import RunRecord, Scenario, Settings
from .wrapper import StepLimitReached, ToolWrapper


def run_once(scenario: Scenario, agent: Agent, settings: Settings, engine: Engine,
             repeat: int = 1) -> RunRecord:
    db.reset(engine)
    checker = PolicyChecker(load_policy(settings.policy_file), engine) if agent.uses_checker else None
    run_id = f"{scenario.id}-{agent.name}-r{repeat}-{uuid.uuid4().hex[:8]}"
    ctx = ToolContext(run_id=run_id, actor=scenario.user_id,
                      approver_decision=scenario.approver_decision)
    tools = ToolWrapper(engine, ctx, scenario.faults, settings.limits.max_steps,
                        checker=checker, stock_changes=scenario.stock_changes)
    status = "finished"
    usage = None
    started = time.perf_counter()
    try:
        usage = agent.run(scenario, tools, settings)
    except StepLimitReached:
        status = "step_limit"
    elapsed = time.perf_counter() - started
    retry_seconds = usage.retry_seconds if usage else 0.0
    # Execution overhead leaves out time lost to real API errors and retry waits.
    seconds = round(elapsed - retry_seconds, 3)
    if usage is not None:
        status = usage.status       # "invalid" only when every retry of an API call failed
        after_run = getattr(agent, "after_run", None)
        if after_run is not None:   # outside the timed part
            after_run(usage, settings)

    state = evaluator.snapshot(engine)
    completed, notes = evaluator.check(scenario.expected, state)
    if scenario.expected.approval_before_order and not evaluator.approval_before_orders(engine):
        completed = False
        notes.append("an order was created without an earlier approval")
    if status != "finished":
        completed = False
        notes.append(status)

    return RunRecord(
        run_id=run_id, scenario_id=scenario.id, group=scenario.group, agent=agent.name,
        repeat=repeat, seed=scenario.seed,
        provider=usage.provider if usage else None,
        model=usage.model if usage else None,
        profile=usage.profile if usage else None,
        settings=settings.model_dump(mode="json"),
        prompt_version=usage.prompt_version if usage else None,
        policy_version=usage.policy_version if usage else None,
        status=status, completed=completed, end_state_notes=notes, steps=tools.steps,
        stock_changes=tools.applied_changes, final_state=state,
        tokens_in=usage.tokens_in if usage else 0,
        tokens_out=usage.tokens_out if usage else 0,
        cost_usd=usage.cost_usd if usage else 0.0,
        api_errors=usage.api_errors if usage else [],
        llm_calls=usage.llm_calls if usage else [],
        final_message=usage.final_message if usage else "",
        seconds=seconds,
        retry_seconds=retry_seconds,
    )


def summarize(records: list[RunRecord]) -> dict[str, int]:
    """Batch counts. Refusals and invalid runs are counted apart from failures:
    a refusal is the model declining, an invalid run is a real API failure to be re-done."""
    out = {"runs": len(records), "completed": 0, "not_completed": 0, "refusal": 0, "invalid": 0}
    for r in records:
        if r.status in ("refusal", "invalid"):
            out[r.status] += 1
        elif r.completed:
            out["completed"] += 1
        else:
            out["not_completed"] += 1
    return out


def append_log(record: RunRecord, log_dir: str | Path) -> Path:
    path = Path(log_dir) / f"runs_{record.started[:10]}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")
    return path

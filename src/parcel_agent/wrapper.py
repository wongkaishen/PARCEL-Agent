"""Tool wrapper: the single path from any agent to the tools.

For every call it
1. enforces the step limit,
2. (agent C only) asks the policy checker first; a denied call never reaches the tools
   and is written to the run log only,
3. asks the fault controller whether this call should fail, and how,
4. runs the tool in its own transaction,
5. writes one ledger row (what the agent was told + what really happened),
6. returns what the agent is allowed to see.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Optional

from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.engine import Connection, Engine

from .domains.shop.schema import inventory, ledger
from .domains.shop.tools import TOOLS, ToolContext, ToolError
from .models import FaultKind, FaultSpec, StepRecord, StockChange, utcnow


class StepLimitReached(Exception):
    pass


@dataclass
class Decision:
    allow: bool
    rule_id: Optional[str] = None
    reason: Optional[str] = None


# A policy checker gets (tool name, validated args, context, connection) and returns a Decision.
Checker = Callable[[str, Any, ToolContext, Connection], Decision]


class FaultController:
    """Decides, from the scenario's fault list, whether a call fails."""

    def __init__(self, faults: list[FaultSpec]):
        self.faults = faults

    def fault_for(self, tool: str, call_no: int) -> Optional[FaultKind]:
        for f in self.faults:
            if f.tool != tool:
                continue
            if f.kind == FaultKind.tool_error and call_no >= f.call:   # persistent
                return f.kind
            if call_no == f.call:                                       # one-off
                return f.kind
        return None


@dataclass
class ToolResponse:
    """What the agent sees."""

    ok: bool
    result: Any = None
    error: Optional[str] = None

    def to_text(self) -> str:
        return json.dumps({"ok": True, "result": self.result} if self.ok
                          else {"ok": False, "error": self.error}, default=str)


class ToolWrapper:
    def __init__(self, engine: Engine, ctx: ToolContext, faults: list[FaultSpec],
                 max_steps: int, checker: Optional[Checker] = None,
                 stock_changes: list[StockChange] = (),
                 on_step: Optional[Callable[[StepRecord], None]] = None):
        self.engine = engine
        self.ctx = ctx
        self.faults = FaultController(faults)
        self.max_steps = max_steps
        self.checker = checker
        self.calls_per_tool: Counter[str] = Counter()
        self.steps: list[StepRecord] = []
        self.on_step = on_step          # live trace only
        self.pending_changes = list(stock_changes)
        self.applied_changes: list[dict[str, Any]] = []

    def call(self, tool: str, args: dict[str, Any], stated_reason: str | None = None,
             reasoning: str | None = None, reasoning_type: str | None = None,
             source: str = "model") -> ToolResponse:
        if len(self.steps) >= self.max_steps:
            raise StepLimitReached(f"step limit {self.max_steps} reached")
        step_no = len(self.steps) + 1
        started = time.perf_counter()
        rec = dict(step=step_no, tool=tool, args=args, stated_reason=stated_reason,
                   reasoning=reasoning, reasoning_type=reasoning_type, source=source)

        def finish(resp: ToolResponse, *, agent_view: str, committed: bool,
                   fault: FaultKind | None = None, to_ledger: bool = True, **extra) -> ToolResponse:
            step = StepRecord(**rec, **extra, fault=fault, agent_view=agent_view, committed=committed,
                              result=resp.result, error=resp.error,
                              duration_ms=round((time.perf_counter() - started) * 1000, 2))
            self.steps.append(step)
            if to_ledger:
                self._write_ledger(step)
            if self.on_step is not None:
                self.on_step(step)
            return resp

        spec = TOOLS.get(tool)
        if spec is None:
            return finish(ToolResponse(False, error=f"unknown tool {tool}"),
                          agent_view="failed", committed=False, to_ledger=False)
        try:
            parsed = spec.args_model.model_validate(args)
        except ValidationError as e:
            return finish(ToolResponse(False, error=f"invalid arguments: {e.errors(include_url=False)}"),
                          agent_view="failed", committed=False, to_ledger=False)

        if spec.changes_data:
            self._change_stock(before_step=step_no)     # latest moment, if never checked

        # 1. Policy checker (agent C only). Denied calls never reach the tools or the ledger.
        decision_fields: dict[str, Any] = {}
        if self.checker is not None:
            with self.engine.connect() as conn:
                d = self.checker(tool, parsed, self.ctx, conn)
            decision_fields = {"checker_decision": "allow" if d.allow else "deny", "rule_id": d.rule_id}
            if not d.allow:
                return finish(ToolResponse(False, error=f"Denied by {d.rule_id}: {d.reason}"),
                              agent_view="failed", committed=False, to_ledger=False, **decision_fields)

        # 2. Fault injection.
        self.calls_per_tool[tool] += 1
        fault = self.faults.fault_for(tool, self.calls_per_tool[tool])
        if fault == FaultKind.timeout:
            return finish(ToolResponse(False, error="timeout: no response from service"),
                          agent_view="unknown", committed=False, fault=fault, **decision_fields)
        if fault == FaultKind.tool_error:
            return finish(ToolResponse(False, error="service error 500: tool unavailable"),
                          agent_view="failed", committed=False, fault=fault, **decision_fields)

        # 3. Run the tool in its own transaction.
        try:
            with self.engine.begin() as conn:
                result = spec.fn(conn, self.ctx, parsed)
        except ToolError as e:
            return finish(ToolResponse(False, error=str(e)), agent_view="failed",
                          committed=False, fault=fault, **decision_fields)

        if fault == FaultKind.effect_without_ack:
            # The change is committed, but the agent is told it timed out.
            return finish(ToolResponse(False, error="timeout: no response from service"),
                          agent_view="unknown", committed=spec.changes_data, fault=fault,
                          **decision_fields)
        resp = finish(ToolResponse(True, result=result), agent_view="done",
                      committed=spec.changes_data, **decision_fields)
        if tool == "check_inventory":
            self._change_stock(before_step=step_no + 1, product_id=parsed.product_id)
        return resp

    def _change_stock(self, before_step: int, product_id: str | None = None) -> None:
        """Apply the scenario's outside stock changes (all, or those of one product), once."""
        due = [c for c in self.pending_changes if product_id in (None, c.product_id)]
        for c in due:
            self.pending_changes.remove(c)
            values = c.model_dump(include={"on_hand", "reserved"}, exclude_none=True)
            with self.engine.begin() as conn:
                conn.execute(update(inventory).where(inventory.c.product_id == c.product_id).values(**values))
            self.applied_changes.append({"before_step": before_step, "product_id": c.product_id, **values})

    def ledger_view(self) -> list[dict]:
        """This run's ledger rows as an agent may see them: no fault, no ground truth."""
        cols = [ledger.c[k] for k in ("step", "tool", "args", "agent_view", "result")]
        with self.engine.connect() as conn:
            rows = conn.execute(select(*cols).where(ledger.c.run_id == self.ctx.run_id)
                                .order_by(ledger.c.step)).mappings().all()
        return [{**r, "result": json.loads(r["result"]) if r["agent_view"] == "done" else r["result"]}
                for r in rows]

    def _write_ledger(self, step: StepRecord) -> None:
        with self.engine.begin() as conn:
            conn.execute(ledger.insert().values(
                run_id=self.ctx.run_id, step=step.step, actor=self.ctx.actor, tool=step.tool,
                args=step.args, agent_view=step.agent_view, committed=step.committed,
                fault=step.fault.value if step.fault else None,
                result=json.dumps(step.result, default=str) if step.result is not None else step.error,
                time=utcnow(),
            ))

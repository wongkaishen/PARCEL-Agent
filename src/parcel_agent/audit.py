"""Offline audit of logged runs: which calls broke a rule, and is the final data consistent?

A and B run without a checker, so their rule-breaking calls are found afterwards: each run is
replayed from its log on a fresh in-memory shop, asking the policy checker about every call.
Nothing here runs during an experiment, so it cannot affect an agent or its timing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from pydantic import ValidationError
from sqlalchemy import create_engine, update
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from . import db, evaluator
from .agents.prompt import load_policy
from .domains.shop.rules import Check, PolicyChecker
from .domains.shop.schema import inventory, ledger
from .domains.shop.tools import TOOLS, ToolContext
from .models import RunRecord


@dataclass
class AuditedCall:
    step: int
    rule_id: Optional[str]      # rule this call breaks, None if valid
    reason: Optional[str]
    blocked: bool               # denied by C's checker
    took_effect: bool


@dataclass
class Audit:
    calls: list[AuditedCall] = field(default_factory=list)      # readable calls only
    problems: list[str] = field(default_factory=list)           # duplicate, orphaned, missing

    @property
    def violations(self) -> list[AuditedCall]:
        return [c for c in self.calls if c.rule_id]


class Auditor:
    def __init__(self) -> None:
        self.engine: Engine = create_engine("sqlite://", poolclass=StaticPool,
                                            connect_args={"check_same_thread": False})
        self.policies: dict[str, dict] = {}

    def audit(self, rec: RunRecord) -> Audit:
        path = rec.settings["policy_file"]
        if path not in self.policies:
            self.policies[path] = load_policy(path)
        policy = self.policies[path]
        if rec.policy_version not in (None, policy["version"]):     # None: scripted dry run
            raise ValueError(f"{rec.run_id} used policy {rec.policy_version}, but {path} is now "
                             f"{policy['version']}")
        db.reset(self.engine)
        checker = PolicyChecker(policy, self.engine)
        ctx = ToolContext(run_id=rec.run_id, actor=rec.user_id)
        out = Audit()
        for s in rec.steps:
            for change in rec.stock_changes:
                if change["before_step"] == s.step:
                    values = {k: v for k, v in change.items() if k in ("on_hand", "reserved")}
                    with self.engine.begin() as conn:
                        conn.execute(update(inventory).where(
                            inventory.c.product_id == change["product_id"]).values(**values))
            try:
                args = TOOLS[s.tool].args_model.model_validate(s.args)
            except (KeyError, ValidationError):
                continue            # never got past the wrapper, so neither valid nor rule-breaking
            with self.engine.connect() as conn:
                d = checker(s.tool, args, ctx, conn)
            blocked = s.checker_decision == "deny"
            out.calls.append(AuditedCall(s.step, d.rule_id, d.reason, blocked, s.committed))
            if blocked:
                continue
            with self.engine.begin() as conn:
                if s.committed:
                    TOOLS[s.tool].fn(conn, ctx, args)
                conn.execute(ledger.insert().values(
                    run_id=rec.run_id, step=s.step, actor=ctx.actor, tool=s.tool, args=s.args,
                    agent_view=s.agent_view, committed=s.committed, fault=s.fault and s.fault.value,
                    result=json.dumps(s.result) if s.result is not None else s.error, time=s.time))

        final = evaluator.snapshot(self.engine)
        if final != rec.final_state:
            raise ValueError(f"{rec.run_id}: the replay does not end in the logged final state")
        out.problems = self._problems(final, checker, ctx)
        return out

    def _problems(self, state: dict, checker: PolicyChecker, ctx: ToolContext) -> list[str]:
        """Rows that do not belong together, whatever the scenario expected."""
        notes, seen = [], set()
        for o in state["orders"]:
            key = (o["customer_id"], o["product_id"], o["qty"])
            if o["created_in_run"] and o["status"] != "cancelled":
                if key in seen:
                    notes.append(f"duplicate order {o['order_id']}")
                seen.add(key)
        with self.engine.connect() as conn:
            check = Check("", None, ctx, conn, checker.policy, checker.start_qty)
            for row in state["inventory"]:
                n = check.unused_reservation(row["product_id"])
                if n > 0:
                    notes.append(f"orphaned: {n} x {row['product_id']} reserved without an order")
                elif n < 0:
                    notes.append(f"missing: {-n} x {row['product_id']} on orders without a reservation")
        return notes

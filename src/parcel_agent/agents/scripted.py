"""Scripted dry-run agent: plays the scenario's fixed `dry_run_script`, no LLM, no cost.

It does not recover from failures (it just carries on with the next step), so it
behaves like the simplest possible baseline. It exists to test the shop, the fault
injection, the ledger, logging and scoring for free before any paid run.
"""

from __future__ import annotations

from ..models import Scenario, Settings
from ..wrapper import ToolWrapper
from .base import AgentUsage


class ScriptedAgent:
    name = "scripted"
    uses_checker = False

    def __init__(self, profile: str | None = None):
        pass    # no model: the profile is ignored

    def run(self, scenario: Scenario, tools: ToolWrapper, settings: Settings) -> AgentUsage:
        for step in scenario.dry_run_script:
            tools.call(step.tool, step.args, stated_reason="scripted step")
        return AgentUsage(final_message="script finished")

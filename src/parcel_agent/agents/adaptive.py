"""Agent B: the baseline loop plus recovery logic in code (adaptive recovery).

Same model, system prompt, tools and limits as A. The only difference is what happens
when a tool call fails:

1. Timed-out change: read back first (get_order, or check_inventory for stock). Took effect:
   done. Did not: retry. Cannot tell: no retry, the step stays unknown.
2. Timed-out read, or a service error: retry.
3. Any other error (bad arguments, unknown product, denied by the checker): no retry.
4. Retries stop at settings.recovery.max_retries.

Whenever recovery ran, the tool result also carries the outcome and the run's
done / failed / unknown steps from the ledger, so the LLM can pick an alternative path.
Recovery calls go through the same wrapper, so they count as steps and (agent C) are checked.
"""

from __future__ import annotations

import json
from typing import Any

from ..domains.shop.readback import judge, read_back_call
from ..domains.shop.tools import STATE_CHANGING
from ..models import Settings
from ..providers import Reply, ToolCall
from ..wrapper import ToolResponse, ToolWrapper
from .baseline import BaselineAgent


class Recovery:
    """Recovery logic and step tracking for one run."""

    def __init__(self, tools: ToolWrapper, max_retries: int):
        self.tools = tools
        self.max_retries = max_retries
        self.resolved: dict[int, str] = {}      # ledger step -> status settled by a read-back

    def after(self, tool: str, args: dict[str, Any], resp: ToolResponse) -> str:
        """Recover from `resp`, the first response to this call. Returns the text for the LLM."""
        if resp.ok or not self._can_recover(resp):
            return resp.to_text()
        retries = 0
        while True:
            if self._timed_out(resp) and tool in STATE_CHANGING:
                step = self.tools.steps[-1].step
                verdict, result = self._read_back(tool, args, step)
                if verdict == "done":
                    self.resolved[step] = "done"
                    return self._text(ToolResponse(True, result=result), "done", retries,
                                      "The call timed out, but a read-back shows it took effect.")
                if verdict == "unknown":
                    return self._text(resp, "unknown", retries,
                                      "The call timed out and a read-back could not show whether "
                                      "it took effect, so it was not retried.")
                self.resolved[step] = "failed"
            if retries >= self.max_retries:
                return self._text(resp, "failed", retries, "The retry limit was reached.")
            retries += 1
            resp = self.tools.call(tool, args, source="recovery",
                                   stated_reason=f"recovery: retry {retries} of {self.max_retries}")
            if resp.ok:
                return self._text(resp, "done", retries, "A retry succeeded.")
            if not self._can_recover(resp):
                return self._text(resp, "failed", retries, "The retry was refused.")

    def _read_back(self, tool: str, args: dict[str, Any], step: int) -> tuple[str, Any]:
        """One read-back, itself retried up to the same limit. Unknown if it never answers."""
        read_tool, read_args = read_back_call(tool, args)
        before = [r for r in self.tools.ledger_view() if r["step"] < step]
        for _ in range(self.max_retries + 1):
            r = self.tools.call(read_tool, read_args, source="recovery",
                                stated_reason=f"recovery: check whether {tool} (step {step}) took effect")
            if r.ok:
                return judge(tool, args, before, r.result)
            if not self._can_recover(r):
                break
        return "unknown", None

    def step_list(self) -> dict[str, list[str]]:
        """Done / failed / unknown steps of this run, from the ledger plus read-backs."""
        out: dict[str, list[str]] = {"done": [], "failed": [], "unknown": []}
        for r in self.tools.ledger_view():
            status = self.resolved.get(r["step"], r["agent_view"])
            out[status].append(f"step {r['step']}: {r['tool']} {json.dumps(r['args'])}")
        return out

    def _text(self, resp: ToolResponse, outcome: str, retries: int, note: str) -> str:
        body = json.loads(resp.to_text())
        body["recovery"] = {"outcome": outcome, "retries": retries, "note": note,
                            "steps_so_far": self.step_list()}
        return json.dumps(body)

    # The agent goes by the error text, the same text agent A's model sees.
    @staticmethod
    def _timed_out(resp: ToolResponse) -> bool:
        return (resp.error or "").startswith("timeout")

    @classmethod
    def _can_recover(cls, resp: ToolResponse) -> bool:
        return cls._timed_out(resp) or (resp.error or "").startswith("service error")


class AdaptiveAgent(BaselineAgent):
    name = "B"
    uses_checker = False

    def start_run(self, tools: ToolWrapper, settings: Settings) -> None:
        self.recovery = Recovery(tools, settings.recovery.max_retries)

    def handle_call(self, call: ToolCall, tools: ToolWrapper, reply: Reply) -> tuple[str, bool]:
        resp = self._run_tool(call, tools, reply)
        text = self.recovery.after(call.name, tools.steps[-1].args, resp)
        return text, not json.loads(text)["ok"]

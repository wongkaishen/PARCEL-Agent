"""Agent A: the baseline. A plain tool-calling loop; the LLM decides everything alone.

No recovery logic, no step tracking, no policy checker. Tool errors (including
injected faults) go back to the model as plain text, exactly as the wrapper returns them.

Each turn:
1. send the system prompt, the task and the full history (OpenRouter is stateless),
2. log the reply: tokens, cost, provider, reasoning summary,
3. run each function call through the tool wrapper with its stated reason,
4. stop when the model answers without a tool call, or a limit is hit.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ..models import LLMCallRecord, Scenario, Settings
from ..wrapper import StepLimitReached, ToolResponse, ToolWrapper
from . import llm
from .base import AgentUsage
from .prompt import PROMPT_VERSION, STATED_REASON, agent_tools, load_policy, system_prompt


class BaselineAgent:
    name = "A"
    uses_checker = False

    def __init__(self, client: Any = None, sleep=None, lookup=None):
        # client=None: a real OpenRouter client is made on first run.
        # Tests pass a fake client and lookup, so no API call is ever made.
        self.client = client
        self.sleep = sleep
        self.lookup = lookup or llm.lookup_generation

    def after_run(self, usage: AgentUsage, settings: Settings) -> None:
        """Called by the runner after the timed part: record which provider served each call."""
        for rec in usage.llm_calls:
            if not rec.response_id:
                rec.provider_lookup_error = "no response id"
                continue
            try:
                rec.provider = self.lookup(settings, rec.response_id).get("provider_name")
            except Exception as e:  # noqa: BLE001 - a failed lookup must not lose the run
                rec.provider_lookup_error = f"{type(e).__name__}: {e}"

    def run(self, scenario: Scenario, tools: ToolWrapper, settings: Settings) -> AgentUsage:
        if self.client is None:
            self.client = llm.make_client(settings)
        caller = llm.Caller(self.client, settings, **({"sleep": self.sleep} if self.sleep else {}))
        policy = load_policy(settings.policy_file)
        usage = AgentUsage(prompt_version=PROMPT_VERSION, policy_version=policy["version"])
        instructions = system_prompt(scenario, policy)
        tool_defs = agent_tools()
        history: list[dict] = [{"role": "user", "content": scenario.task}]
        turn = 0

        while True:
            turn += 1
            reply = caller.call(**llm.request_kwargs(settings, instructions, history, tool_defs))
            usage.api_errors = list(caller.errors)
            usage.retry_seconds = round(caller.retry_seconds, 3)
            if reply is None:           # all retries failed: invalid, to be re-done
                usage.status = "invalid"
                return usage

            usage.tokens_in += reply.tokens_in
            usage.tokens_out += reply.tokens_out
            usage.cost_usd += reply.cost_usd or 0.0
            record = LLMCallRecord(
                turn=turn, response_id=reply.response_id, model=reply.model, provider=reply.provider,
                tokens_in=reply.tokens_in, tokens_out=reply.tokens_out,
                reasoning_tokens=reply.reasoning_tokens, cost_usd=reply.cost_usd,
                reasoning=reply.reasoning, reasoning_type=reply.reasoning_type,
                message=reply.message or None, seconds=reply.seconds, attempts=reply.attempts)
            usage.llm_calls.append(record)
            if reply.message:
                usage.final_message = reply.message

            if not reply.function_calls:
                return usage            # the model answered without a tool call: done
            if usage.tokens_in + usage.tokens_out > settings.limits.max_tokens_per_run:
                usage.status = "token_limit"
                return usage

            history += [llm.history_item(i) for i in reply.output]
            for fc in reply.function_calls:
                try:
                    resp = self._run_tool(fc, tools, reply)
                except StepLimitReached:
                    usage.status = "step_limit"
                    return usage
                record.tool_steps.append(len(tools.steps))
                history.append({"type": "function_call_output", "call_id": fc["call_id"],
                                "output": resp.to_text()})

    @staticmethod
    def _run_tool(fc: dict, tools: ToolWrapper, reply: llm.ModelReply) -> ToolResponse:
        try:
            args = json.loads(fc.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = None
        if not isinstance(args, dict):
            # Unreadable arguments still go through the wrapper, which rejects them as
            # invalid, so the step is counted, logged and the error returned to the model.
            args = {"_unparsed_arguments": fc.get("arguments")}
        reason: Optional[str] = args.pop(STATED_REASON, None)
        return tools.call(fc["name"], args, stated_reason=reason,
                          reasoning=reply.reasoning, reasoning_type=reply.reasoning_type)

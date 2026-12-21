"""Agent A: the baseline. A plain tool-calling loop; the LLM decides everything alone.

No recovery logic, no step tracking, no policy checker. Tool errors (including
injected faults) go back to the model as plain text, exactly as the wrapper returns them.

Provider-neutral: the model profile picks the adapter (providers/), and every
model gets the same system prompt, tools and limits.

Each turn:
1. send the system prompt and the full history (stateless on every provider),
2. log the reply: tokens, cost, provider, reasoning summary,
3. run each tool call through the tool wrapper with its stated reason,
4. stop when the model answers without a tool call, or a limit is hit.
"""

from __future__ import annotations

from typing import Any, Optional

from ..models import LLMCallRecord, Scenario, Settings
from ..providers import Adapter, Caller, Reply, ToolCall, make_adapter
from ..wrapper import StepLimitReached, ToolResponse, ToolWrapper
from .base import AgentUsage
from .prompt import PROMPT_VERSION, STATED_REASON, agent_tools, load_policy, system_prompt


class BaselineAgent:
    name = "A"
    uses_checker = False

    def __init__(self, profile: Optional[str] = None, client: Any = None, sleep=None,
                 adapter_kw: Optional[dict] = None):
        # profile=None: the settings' main_model. client=None: the adapter makes a real
        # client on first call. Tests pass a fake client, so no API call is ever made.
        self.profile_name = profile
        self.client = client
        self.sleep = sleep
        self.adapter_kw = adapter_kw or {}
        self.adapter: Optional[Adapter] = None

    def _adapter(self, settings: Settings) -> Adapter:
        if self.adapter is None:
            profile = settings.profile(self.profile_name or settings.main_model)
            self.adapter = make_adapter(profile, settings.limits, client=self.client, **self.adapter_kw)
        return self.adapter

    def warm_up(self, settings: Settings) -> Optional[str]:
        """Once before a batch (e.g. load a local Ollama model). Not a run; not in the run log."""
        return self._adapter(settings).warm_up()

    def run(self, scenario: Scenario, tools: ToolWrapper, settings: Settings) -> AgentUsage:
        name = self.profile_name or settings.main_model
        profile = settings.profile(name)
        self._adapter(settings)
        caller = Caller(self.adapter, profile, settings.limits,
                        **({"sleep": self.sleep} if self.sleep else {}))
        policy = load_policy(settings.policy_file)
        usage = AgentUsage(prompt_version=PROMPT_VERSION, policy_version=policy["version"],
                           provider=profile.provider, model=profile.model, profile=name)
        instructions = system_prompt(scenario, policy)
        tool_defs = agent_tools()
        messages: list[dict] = [{"role": "user", "content": scenario.task}]
        turn = 0
        self.start_run(tools, settings)

        while True:
            turn += 1
            reply = caller.call(instructions, messages, tool_defs)
            usage.api_errors = list(caller.errors)
            usage.retry_seconds = round(caller.retry_seconds, 3)
            if reply is None:           # all retries failed: invalid, to be re-done
                usage.status = "invalid"
                return usage

            record = self._record(turn, reply)
            usage.llm_calls.append(record)
            usage.tokens_in += reply.tokens_in
            usage.tokens_out += reply.tokens_out
            usage.cost_usd += reply.cost_usd or 0.0
            if reply.text:
                usage.final_message = reply.text
            messages.append({"role": "assistant", "reply": reply})

            if reply.stop_reason == "refusal":
                usage.status = "refusal"    # the model declined: no tool call of this turn runs
                return usage
            if not reply.tool_calls:
                return usage            # the model answered without a tool call: done
            if usage.tokens_in + usage.tokens_out > settings.limits.max_tokens_per_run:
                usage.status = "token_limit"
                return usage

            for call in reply.tool_calls:
                first = len(tools.steps) + 1
                try:
                    output, is_error = self.handle_call(call, tools, reply)
                except StepLimitReached:
                    usage.status = "step_limit"
                    return usage
                finally:
                    record.tool_steps += range(first, len(tools.steps) + 1)
                messages.append({"role": "tool", "call": call, "output": output,
                                 "is_error": is_error})

    # The two hooks below are the only parts agent B replaces.
    def start_run(self, tools: ToolWrapper, settings: Settings) -> None:
        pass

    def handle_call(self, call: ToolCall, tools: ToolWrapper, reply: Reply) -> tuple[str, bool]:
        """Run one tool call. Returns the text for the model and whether it is an error."""
        resp = self._run_tool(call, tools, reply)
        return resp.to_text(), not resp.ok

    def after_run(self, usage: AgentUsage, settings: Settings) -> None:
        """Called by the runner after the timed part (e.g. OpenRouter provider lookup)."""
        if self.adapter is not None:
            self.adapter.after_run(usage.llm_calls)

    @staticmethod
    def _record(turn: int, r: Reply) -> LLMCallRecord:
        return LLMCallRecord(
            turn=turn, response_id=r.response_id, model=r.model, provider=r.provider,
            tokens_in=r.tokens_in, tokens_out=r.tokens_out, reasoning_tokens=r.reasoning_tokens,
            cached_tokens=r.cached_tokens, cost_usd=r.cost_usd, cost_source=r.cost_source,
            stop_reason=r.stop_reason, reasoning=r.reasoning, reasoning_type=r.reasoning_type,
            message=r.text or None, seconds=r.seconds, attempts=r.attempts)

    @staticmethod
    def _run_tool(call: ToolCall, tools: ToolWrapper, reply: Reply) -> ToolResponse:
        if call.arguments is None:
            # Unreadable arguments still go through the wrapper, which rejects them as
            # invalid, so the step is counted, logged and the error returned to the model.
            args: dict = {"_unparsed_arguments": call.raw_arguments}
        else:
            args = dict(call.arguments)
        reason: Optional[str] = args.pop(STATED_REASON, None)
        return tools.call(call.name, args, stated_reason=reason,
                          reasoning=reply.reasoning, reasoning_type=reply.reasoning_type)

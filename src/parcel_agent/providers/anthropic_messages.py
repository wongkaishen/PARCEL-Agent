"""Adapter for Claude models: official anthropic Python SDK, Messages API, manual tool loop.

- Credentials: the zero-argument client resolves ANTHROPIC_API_KEY, or a profile
  from `ant auth login` (browser sign-in, no key needed).
- thinking {"type": "adaptive", "display": "summarized"}: the summary is logged as
  the reasoning (type "summary"); depth is set with output_config.effort.
- No temperature (not a parameter of current models); tool_choice auto only.
- The assistant's content (thinking blocks included) is sent back unchanged, and all
  tool results of a turn go back together in one user message.
- Anthropic does not report cost in the response: it comes from the profile's price table.
"""

from __future__ import annotations

from typing import Any

from ..models import Limits, LLMCallRecord, ModelProfile
from .base import ProviderAPIError, Reply, ToolCall


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class AnthropicAdapter:
    name = "anthropic"

    def __init__(self, profile: ModelProfile, limits: Limits, client: Any = None):
        self.profile = profile
        self.limits = limits
        self.client = client

    def _make_client(self):
        import anthropic

        # SDK retries are off: the Caller retries, so every real API error is logged.
        return anthropic.Anthropic(timeout=self.limits.api_timeout_s, max_retries=0)

    # ------------------------------------------------------------------ request
    @staticmethod
    def to_messages(messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        pending_results: list[dict] = []

        def flush():
            if pending_results:
                out.append({"role": "user", "content": list(pending_results)})
                pending_results.clear()

        for m in messages:
            if m["role"] == "tool":
                pending_results.append({"type": "tool_result", "tool_use_id": m["call"].call_id,
                                        "content": m["output"], "is_error": m["is_error"]})
                continue
            flush()
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                out.append({"role": "assistant", "content": m["reply"].native})
        flush()
        return out

    @staticmethod
    def to_tools(tools: list[dict]) -> list[dict]:
        return [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                for t in tools]

    def request_kwargs(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        kw: dict[str, Any] = dict(
            model=self.profile.model, max_tokens=self.limits.max_output_tokens, system=system,
            messages=self.to_messages(messages), tools=self.to_tools(tools),
            tool_choice={"type": "auto"},
            thinking={"type": "adaptive", "display": self.profile.thinking_display or "summarized"},
        )
        if self.profile.reasoning_effort:
            kw["output_config"] = {"effort": self.profile.reasoning_effort}
        return kw

    # ------------------------------------------------------------------ call
    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> Reply:
        import anthropic

        if self.client is None:
            self.client = self._make_client()
        try:
            resp = self.client.messages.create(**self.request_kwargs(system, messages, tools))
        except anthropic.APIError as e:     # timeouts, connection errors, 4xx/5xx
            raise ProviderAPIError(f"{type(e).__name__}: {e}") from e
        return self.parse(resp)

    @staticmethod
    def parse(resp: Any) -> Reply:
        content = list(_get(resp, "content") or [])
        texts, thinking, calls = [], [], []
        for block in content:
            kind = _get(block, "type")
            if kind == "text":
                texts.append(_get(block, "text", ""))
            elif kind == "thinking" and _get(block, "thinking"):
                thinking.append(_get(block, "thinking"))
            elif kind == "tool_use":
                args = _get(block, "input")
                calls.append(ToolCall(call_id=_get(block, "id"), name=_get(block, "name"),
                                      arguments=dict(args) if isinstance(args, dict) else None,
                                      raw_arguments=None if isinstance(args, dict) else str(args)))
        usage = _get(resp, "usage")
        uncached = int(_get(usage, "input_tokens", 0) or 0)
        cache_read = int(_get(usage, "cache_read_input_tokens", 0) or 0)
        cache_write = int(_get(usage, "cache_creation_input_tokens", 0) or 0)
        return Reply(
            text="\n".join(t for t in texts if t), tool_calls=calls,
            reasoning="\n".join(thinking) or None, reasoning_type="summary" if thinking else "none",
            # Anthropic counts cached input separately; tokens_in is the total, as for other providers.
            tokens_in=uncached + cache_read + cache_write,
            tokens_out=int(_get(usage, "output_tokens", 0) or 0),
            cached_tokens=cache_read,
            provider="anthropic", model=_get(resp, "model"), response_id=_get(resp, "id"),
            stop_reason=_get(resp, "stop_reason"), native=content,
        )

    def after_run(self, calls: list[LLMCallRecord]) -> None:
        pass

    def warm_up(self):
        return None

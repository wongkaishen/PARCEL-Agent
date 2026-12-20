"""Adapters on the OpenAI Python SDK's Responses API.

- openai_official: OpenAI itself (no base_url), key OPENAI_API_KEY.
- openrouter: base_url https://openrouter.ai/api/v1, key OPENROUTER_API_KEY. Cost is
  reported by OpenRouter; the serving provider is looked up after the run.
  Free models need no extra adapter: use a model ID ending in ":free".
- ollama: local models through Ollama's OpenAI-compatible /v1/responses (stateless).
  Cost 0.

All three are stateless here (store=False): the full history is sent every turn.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Optional

from ..models import Limits, LLMCallRecord, ModelProfile
from .base import ProviderAPIError, Reply, ToolCall


def _dump(obj: Any) -> dict:
    return obj if isinstance(obj, dict) else obj.model_dump()


def _clean(item: dict) -> dict:
    """An output item as it is sent back in the next request's input."""
    return {k: v for k, v in item.items() if v is not None}


class OpenAIResponsesAdapter:
    name = "openai_official"
    env_key = "OPENAI_API_KEY"
    default_base_url: Optional[str] = None
    # With store=False, OpenAI needs the encrypted reasoning to accept reasoning items sent back.
    include = ["reasoning.encrypted_content"]

    def __init__(self, profile: ModelProfile, limits: Limits, client: Any = None):
        self.profile = profile
        self.limits = limits
        self.client = client

    # ------------------------------------------------------------------ client
    def _api_key(self) -> str:
        key = os.environ.get(self.env_key)
        if not key:
            raise RuntimeError(f"{self.env_key} is not set (see .env.example)")
        return key

    def _make_client(self):
        from openai import OpenAI

        base_url = self.profile.base_url or self.default_base_url
        # SDK retries are off: the Caller retries, so every real API error is logged.
        return OpenAI(api_key=self._api_key(), timeout=self.limits.api_timeout_s, max_retries=0,
                      **({"base_url": base_url} if base_url else {}))

    # ------------------------------------------------------------------ request
    def to_input(self, messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                out += [_clean(i) for i in m["reply"].native]
            elif m["role"] == "tool":
                out.append({"type": "function_call_output", "call_id": m["call"].call_id,
                            "output": m["output"]})
        return out

    @staticmethod
    def to_tools(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "name": t["name"], "description": t["description"],
                 "parameters": t["parameters"], "strict": False} for t in tools]

    def request_kwargs(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        kw: dict[str, Any] = dict(model=self.profile.model, instructions=system,
                                  input=self.to_input(messages), tools=self.to_tools(tools),
                                  store=False, max_output_tokens=self.limits.max_output_tokens)
        reasoning = {k: v for k, v in {"effort": self.profile.reasoning_effort,
                                       "summary": self.profile.reasoning_summary}.items() if v}
        if reasoning:
            kw["reasoning"] = reasoning
            if self.include:
                kw["include"] = list(self.include)
        return kw

    # ------------------------------------------------------------------ call
    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> Reply:
        from openai import APIError

        if self.client is None:
            self.client = self._make_client()
        try:
            resp = self.client.responses.create(**self.request_kwargs(system, messages, tools))
        except APIError as e:          # timeouts, connection errors, 4xx/5xx
            raise ProviderAPIError(f"{type(e).__name__}: {e}") from e
        raw = _dump(resp)
        if raw.get("error"):
            raise ProviderAPIError(f"response error: {raw['error']}")
        if raw.get("status") not in (None, "completed"):
            raise ProviderAPIError(f"response status {raw.get('status')}: {raw.get('incomplete_details')}")
        reply = self.parse(raw)
        self.set_cost_and_provider(reply, raw)
        return reply

    def set_cost_and_provider(self, reply: Reply, raw: dict) -> None:
        reply.provider = "openai"

    @staticmethod
    def parse(raw: dict) -> Reply:
        output = [_dump(i) for i in raw.get("output") or []]
        texts, summaries, reasoning_texts, calls, refusals = [], [], [], [], []
        for item in output:
            kind = item.get("type")
            if kind == "message":
                for c in item.get("content") or []:
                    if c.get("type") == "output_text":
                        texts.append(c.get("text", ""))
                    elif c.get("type") == "refusal":
                        refusals.append(c.get("refusal", ""))
            elif kind == "reasoning":
                summaries += [s.get("text", "") for s in item.get("summary") or [] if s.get("text")]
                reasoning_texts += [c.get("text", "") for c in item.get("content") or [] if c.get("text")]
            elif kind == "function_call":
                raw_args = item.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = None
                calls.append(ToolCall(call_id=item["call_id"], name=item["name"],
                                      arguments=args if isinstance(args, dict) else None,
                                      raw_arguments=raw_args))
        if summaries:
            reasoning, rtype = "\n".join(summaries), "summary"
        elif reasoning_texts:
            reasoning, rtype = "\n".join(reasoning_texts), "text"
        else:
            reasoning, rtype = None, "none"

        usage = raw.get("usage") or {}
        cost = usage.get("cost")
        return Reply(
            text="\n".join(t for t in texts + refusals if t), tool_calls=calls,
            reasoning=reasoning, reasoning_type=rtype,
            tokens_in=int(usage.get("input_tokens") or 0),
            tokens_out=int(usage.get("output_tokens") or 0),
            reasoning_tokens=int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0),
            cached_tokens=int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0),
            cost_usd=float(cost) if cost is not None else None,
            cost_source="reported" if cost is not None else "none",
            model=raw.get("model"), response_id=raw.get("id"),
            stop_reason="refusal" if refusals else raw.get("status"), native=output,
        )

    def after_run(self, calls: list[LLMCallRecord]) -> None:
        pass

    def warm_up(self) -> Optional[str]:
        return None


class OpenRouterAdapter(OpenAIResponsesAdapter):
    name = "openrouter"
    env_key = "OPENROUTER_API_KEY"
    default_base_url = "https://openrouter.ai/api/v1"
    include: list[str] = []      # pilot (21 Dec) ran fine without it

    def __init__(self, profile: ModelProfile, limits: Limits, client: Any = None,
                 lookup: Optional[Callable[[str], dict]] = None):
        super().__init__(profile, limits, client)
        self.lookup = lookup or self.lookup_generation

    def request_kwargs(self, system, messages, tools) -> dict:
        kw = super().request_kwargs(system, messages, tools)
        if self.profile.provider_routing:
            kw["extra_body"] = {"provider": self.profile.provider_routing}
        return kw

    def set_cost_and_provider(self, reply: Reply, raw: dict) -> None:
        # OpenRouter reports cost in usage.cost (cost_source "reported"); the Responses
        # reply does not say which provider served it, so after_run looks it up.
        reply.provider = raw.get("provider")

    def lookup_generation(self, generation_id: str, tries: int = 6, wait_s: float = 1.0,
                          sleep: Callable[[float], None] = time.sleep) -> dict:
        """OpenRouter's record of one call (provider_name, total_cost, ...).

        The record can take several seconds to appear (pilot, 21 Dec: 404 after 3 tries
        1 s apart, found minutes later), so a 404 is retried with doubling waits:
        1+2+4+8+16 s at most. Runs after the timed part of the run.
        """
        import urllib.error
        import urllib.parse
        import urllib.request

        base = (self.profile.base_url or self.default_base_url).rstrip("/")
        url = f"{base}/generation?" + urllib.parse.urlencode({"id": generation_id})
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self._api_key()}"})
        for i in range(tries):
            try:
                with urllib.request.urlopen(req, timeout=self.limits.api_timeout_s) as r:
                    return json.load(r)["data"]
            except urllib.error.HTTPError as e:
                if e.code != 404 or i == tries - 1:
                    raise
                sleep(wait_s * 2 ** i)
        raise RuntimeError("unreachable")

    def after_run(self, calls: list[LLMCallRecord]) -> None:
        for rec in calls:
            if not rec.response_id:
                rec.provider_lookup_error = "no response id"
                continue
            try:
                rec.provider = self.lookup(rec.response_id).get("provider_name")
            except Exception as e:  # noqa: BLE001 - a failed lookup must not lose the run
                rec.provider_lookup_error = f"{type(e).__name__}: {e}"


class OllamaAdapter(OpenAIResponsesAdapter):
    name = "ollama"
    default_base_url = "http://localhost:11434/v1"
    include: list[str] = []
    # Loading a model from disk can take longer than limits.api_timeout_s (pilot, 21 Dec:
    # the first call of a cold qwen2.5:3b timed out at 60 s). The warm-up is not a run,
    # so it gets its own, longer timeout and the run limits stay the same for every model.
    warm_up_timeout_s = 600

    def warm_up(self) -> Optional[str]:
        """One tiny call so the model is loaded before the first measured run."""
        from openai import APIError

        if self.client is None:
            self.client = self._make_client()
        started = time.perf_counter()
        try:
            self.client.with_options(timeout=self.warm_up_timeout_s).responses.create(
                model=self.profile.model, input="Reply with OK.", max_output_tokens=16, store=False)
        except APIError as e:
            # Not fatal: the runs' own retry rule still applies.
            return f"warm-up of {self.profile.model} failed ({type(e).__name__}: {e}); runs go ahead"
        return (f"warm-up: {self.profile.model} loaded in {time.perf_counter() - started:.1f}s "
                f"(not logged as a run)")

    def _api_key(self) -> str:
        return "ollama"          # the client needs a value; a local Ollama ignores it

    def set_cost_and_provider(self, reply: Reply, raw: dict) -> None:
        reply.provider = "ollama"
        reply.cost_usd = 0.0
        reply.cost_source = "local"

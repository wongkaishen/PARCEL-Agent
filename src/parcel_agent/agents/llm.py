"""Talking to the model: OpenAI Python SDK, Responses API, pointed at OpenRouter.

Shared by agents A, B and C. Kept free of agent logic so it can be tested with a
fake client (no API calls, no cost).

OpenRouter's Responses API is stateless, so the caller sends the full history
every turn.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..models import Settings


def make_client(settings: Settings):
    """OpenAI SDK client for OpenRouter. The key comes from OPENROUTER_API_KEY (.env)."""
    from openai import OpenAI

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (copy .env.example to .env)")
    # SDK retries are off: we retry ourselves so that every real API error is logged.
    return OpenAI(base_url=settings.base_url, api_key=key,
                  timeout=settings.limits.api_timeout_s, max_retries=0)


def request_kwargs(settings: Settings, instructions: str, history: list[dict],
                   tools: list[dict]) -> dict:
    reasoning: dict[str, Any] = {"effort": settings.reasoning_effort}
    if settings.reasoning_summary:
        reasoning["summary"] = settings.reasoning_summary
    kw: dict[str, Any] = dict(model=settings.model, instructions=instructions, input=history,
                              tools=tools, reasoning=reasoning, store=False)
    if settings.provider_routing:
        kw["extra_body"] = {"provider": settings.provider_routing}
    return kw


@dataclass
class ModelReply:
    """The parts of one model response the agent loop and the logs need."""

    raw: dict
    output: list[dict]                     # output items, sent back as history next turn
    function_calls: list[dict]
    message: str
    reasoning: Optional[str]
    reasoning_type: str                    # summary | text | none
    tokens_in: int
    tokens_out: int
    reasoning_tokens: int
    cost_usd: Optional[float]
    model: Optional[str]
    provider: Optional[str]
    response_id: Optional[str]
    seconds: float = 0.0
    attempts: int = 1


def parse_response(raw: dict) -> ModelReply:
    output = raw.get("output") or []
    calls = [i for i in output if i.get("type") == "function_call"]

    texts: list[str] = []
    summaries: list[str] = []
    reasoning_texts: list[str] = []
    for item in output:
        if item.get("type") == "message":
            texts += [c.get("text", "") for c in item.get("content") or []
                      if c.get("type") == "output_text"]
        elif item.get("type") == "reasoning":
            summaries += [s.get("text", "") for s in item.get("summary") or [] if s.get("text")]
            reasoning_texts += [c.get("text", "") for c in item.get("content") or [] if c.get("text")]
    if summaries:
        reasoning, rtype = "\n".join(summaries), "summary"
    elif reasoning_texts:
        reasoning, rtype = "\n".join(reasoning_texts), "text"
    else:
        reasoning, rtype = None, "none"

    usage = raw.get("usage") or {}
    details = usage.get("output_tokens_details") or {}
    cost = usage.get("cost")
    return ModelReply(
        raw=raw, output=output, function_calls=calls, message="\n".join(t for t in texts if t),
        reasoning=reasoning, reasoning_type=rtype,
        tokens_in=int(usage.get("input_tokens") or 0),
        tokens_out=int(usage.get("output_tokens") or 0),
        reasoning_tokens=int(details.get("reasoning_tokens") or 0),
        cost_usd=float(cost) if cost is not None else None,
        model=raw.get("model"), provider=raw.get("provider"), response_id=raw.get("id"),
    )


def history_item(item: dict) -> dict:
    """An output item as it is sent back in the next request's input."""
    return {k: v for k, v in item.items() if v is not None}


@dataclass
class Caller:
    """Sends one request, retrying real API errors up to api_retries times.

    Every error is recorded in `errors` (kept apart from injected faults). If a
    retry succeeds the run stays valid; if all retries fail, call() returns None
    and the agent ends the run as invalid, to be re-done.

    `retry_seconds` adds up the time lost to failed attempts and back-off waits,
    so it can be left out of execution overhead.
    """

    client: Any
    settings: Settings
    sleep: Callable[[float], None] = time.sleep
    errors: list[str] = field(default_factory=list)
    retry_seconds: float = 0.0

    def call(self, **kwargs) -> Optional[ModelReply]:
        from openai import APIError

        attempts = 0
        while attempts <= self.settings.limits.api_retries:
            attempts += 1
            error: Optional[str] = None
            started = time.perf_counter()
            try:
                resp = self.client.responses.create(**kwargs)
            except APIError as e:          # timeouts, connection errors, 4xx/5xx
                error = f"{type(e).__name__}: {e}"
            else:
                raw = resp if isinstance(resp, dict) else resp.model_dump()
                if raw.get("error"):
                    error = f"response error: {raw['error']}"
                elif raw.get("status") not in (None, "completed"):
                    error = f"response status {raw.get('status')}: {raw.get('incomplete_details')}"
            if error is None:
                reply = parse_response(raw)
                reply.seconds = round(time.perf_counter() - started, 3)
                reply.attempts = attempts
                return reply
            self.errors.append(f"attempt {attempts}: {error}")
            if attempts <= self.settings.limits.api_retries:
                self.sleep(2 ** attempts)
            self.retry_seconds += time.perf_counter() - started
        return None


def lookup_generation(settings: Settings, generation_id: str, tries: int = 6,
                      wait_s: float = 1.0, sleep: Callable[[float], None] = time.sleep) -> dict:
    """OpenRouter's record of one call (provider_name, total_cost, ...).

    The Responses API reply does not say which provider served the call, so the
    runner asks here after the run, outside the timed part. The record can take
    several seconds to appear (pilot, 21 Dec: 404 after 3 tries 1 s apart, found
    minutes later), so a 404 is retried with doubling waits: 1+2+4+8+16 s at most.
    """
    import json
    import urllib.error
    import urllib.parse
    import urllib.request

    url = f"{settings.base_url.rstrip('/')}/generation?" + urllib.parse.urlencode({"id": generation_id})
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=settings.limits.api_timeout_s) as r:
                return json.load(r)["data"]
        except urllib.error.HTTPError as e:
            if e.code != 404 or i == tries - 1:
                raise
            sleep(wait_s * 2 ** i)
    raise RuntimeError("unreachable")

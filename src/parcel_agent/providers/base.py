"""The one interface every model provider implements.

The agent loop keeps a provider-neutral history:

    {"role": "user", "content": str}
    {"role": "assistant", "reply": Reply}             # Reply.native = the provider's own items,
                                                       # sent back unchanged (reasoning, thinking blocks)
    {"role": "tool", "call": ToolCall, "output": str, "is_error": bool}

and neutral tool definitions {"name", "description", "parameters" (JSON schema)}.
Each adapter turns these into its own request and its response into a Reply.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

from ..models import Limits, LLMCallRecord, ModelProfile


class ProviderAPIError(Exception):
    """A real API failure (timeout, connection, 4xx/5xx, error response). Never an injected fault."""


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: Optional[dict]          # None if the model's arguments could not be parsed
    raw_arguments: Optional[str] = None


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: Optional[str] = None
    reasoning_type: str = "none"       # summary | text | none
    tokens_in: int = 0                 # all input tokens, cached ones included
    tokens_out: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: Optional[float] = None
    cost_source: str = "none"          # reported | price_table | local | none
    provider: Optional[str] = None
    model: Optional[str] = None
    response_id: Optional[str] = None
    stop_reason: Optional[str] = None
    native: Any = None                 # provider items to send back next turn
    seconds: float = 0.0
    attempts: int = 1


class Adapter(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> Reply:
        """One model call. Raises ProviderAPIError on a real API failure."""
        ...

    def after_run(self, calls: list[LLMCallRecord]) -> None:
        """Called after the timed part of a run (e.g. to look up the serving provider)."""
        ...

    def warm_up(self) -> Optional[str]:
        """Called once before a batch; not a run and not logged as one. Returns a note or None."""
        ...


def apply_price(reply: Reply, profile: ModelProfile) -> None:
    """Cost from the profile's price table, for providers that do not report cost."""
    if reply.cost_usd is not None or profile.price is None:
        return
    p = profile.price
    cached_price = p.cached_input if p.cached_input is not None else p.input
    reply.cost_usd = ((reply.tokens_in - reply.cached_tokens) * p.input
                      + reply.cached_tokens * cached_price
                      + reply.tokens_out * p.output) / 1_000_000
    reply.cost_source = "price_table"


@dataclass
class Caller:
    """Sends one model call, retrying real API errors up to limits.api_retries times.

    Every error is recorded in `errors` (kept apart from injected faults). If a
    retry succeeds the run stays valid; if all retries fail, call() returns None
    and the agent ends the run as invalid, to be re-done.

    `retry_seconds` adds up the time lost to failed attempts and back-off waits,
    so it can be left out of execution overhead.
    """

    adapter: Adapter
    profile: ModelProfile
    limits: Limits
    sleep: Callable[[float], None] = time.sleep
    errors: list[str] = field(default_factory=list)
    retry_seconds: float = 0.0

    def call(self, system: str, messages: list[dict], tools: list[dict]) -> Optional[Reply]:
        attempts = 0
        while attempts <= self.limits.api_retries:
            attempts += 1
            started = time.perf_counter()
            try:
                reply = self.adapter.complete(system, messages, tools)
            except ProviderAPIError as e:
                self.errors.append(f"attempt {attempts}: {e}")
                if attempts <= self.limits.api_retries:
                    self.sleep(2 ** attempts)
                self.retry_seconds += time.perf_counter() - started
                continue
            reply.seconds = round(time.perf_counter() - started, 3)
            reply.attempts = attempts
            apply_price(reply, self.profile)
            return reply
        return None

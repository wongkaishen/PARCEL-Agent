"""Model providers behind one interface (see base.py).

    openrouter       OpenAI SDK, Responses API, OpenRouter (also ":free" models)
    openai_official  OpenAI SDK, Responses API, OpenAI itself
    anthropic        anthropic SDK, Messages API
    ollama           OpenAI SDK, Responses API, local Ollama
"""

from __future__ import annotations

from typing import Any

from ..models import Limits, ModelProfile
from .anthropic_messages import AnthropicAdapter
from .base import Adapter, Caller, ProviderAPIError, Reply, ToolCall, apply_price
from .openai_responses import OllamaAdapter, OpenAIResponsesAdapter, OpenRouterAdapter

ADAPTERS = {
    "openrouter": OpenRouterAdapter,
    "openai_official": OpenAIResponsesAdapter,
    "anthropic": AnthropicAdapter,
    "ollama": OllamaAdapter,
}


def make_adapter(profile: ModelProfile, limits: Limits, client: Any = None, **kw) -> Adapter:
    return ADAPTERS[profile.provider](profile, limits, client=client, **kw)


__all__ = ["ADAPTERS", "Adapter", "AnthropicAdapter", "Caller", "OllamaAdapter",
           "OpenAIResponsesAdapter", "OpenRouterAdapter", "ProviderAPIError", "Reply",
           "ToolCall", "apply_price", "make_adapter"]

"""Common interface for every agent (scripted, A, B, C)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol

from ..models import Scenario, Settings
from ..wrapper import Checker, ToolWrapper


@dataclass
class AgentUsage:
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    api_errors: list[str] = field(default_factory=list)
    final_message: str = ""


class Agent(Protocol):
    name: str
    uses_checker: bool

    def run(self, scenario: Scenario, tools: ToolWrapper, settings: Settings) -> AgentUsage: ...


def no_checker() -> Optional[Checker]:
    return None

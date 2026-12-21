"""Agents under test: the scripted dry-run agent, A (baseline) and B (adaptive). Next: C (policy-aware)."""

from .adaptive import AdaptiveAgent
from .base import Agent, AgentUsage
from .baseline import BaselineAgent
from .scripted import ScriptedAgent

AGENTS = {"scripted": ScriptedAgent, "A": BaselineAgent, "B": AdaptiveAgent}

__all__ = ["AdaptiveAgent", "Agent", "AgentUsage", "BaselineAgent", "ScriptedAgent", "AGENTS"]

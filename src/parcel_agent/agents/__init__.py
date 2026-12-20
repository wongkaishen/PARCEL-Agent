"""Agents under test: the scripted dry-run agent and A (baseline). Next: B (adaptive), C (policy-aware)."""

from .base import Agent, AgentUsage
from .baseline import BaselineAgent
from .scripted import ScriptedAgent

AGENTS = {"scripted": ScriptedAgent, "A": BaselineAgent}

__all__ = ["Agent", "AgentUsage", "BaselineAgent", "ScriptedAgent", "AGENTS"]

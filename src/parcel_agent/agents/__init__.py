"""Agents under test. Today: the scripted dry-run agent. Next: A (baseline), B (adaptive), C (policy-aware)."""

from .base import Agent, AgentUsage
from .scripted import ScriptedAgent

AGENTS = {"scripted": ScriptedAgent}

__all__ = ["Agent", "AgentUsage", "ScriptedAgent", "AGENTS"]

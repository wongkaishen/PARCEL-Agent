"""Agents under test: the scripted dry-run agent, A (baseline), B (adaptive)
and C (policy-aware)."""

from .adaptive import AdaptiveAgent
from .base import Agent, AgentUsage
from .baseline import BaselineAgent
from .policy_aware import PolicyAwareAgent
from .scripted import ScriptedAgent

AGENTS = {"scripted": ScriptedAgent, "A": BaselineAgent, "B": AdaptiveAgent, "C": PolicyAwareAgent}

__all__ = ["AdaptiveAgent", "Agent", "AgentUsage", "BaselineAgent", "PolicyAwareAgent", "ScriptedAgent", "AGENTS"]

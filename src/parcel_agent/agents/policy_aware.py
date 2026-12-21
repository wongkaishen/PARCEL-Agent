"""Agent C: agent B plus the policy checker.

The runner gives the tool wrapper a policy checker when uses_checker is true. Every call,
recovery calls included, is checked first; a denied call goes back to the LLM with the rule ID
and reason, and never reaches the tools or the ledger.
"""

from .adaptive import AdaptiveAgent


class PolicyAwareAgent(AdaptiveAgent):
    name = "C"
    uses_checker = True

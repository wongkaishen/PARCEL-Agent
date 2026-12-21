"""The system prompt and tool list shared by agents A, B and C.

All three agents get exactly this prompt (with the rules written in it) and exactly
these tools, so only the code around the loop differs between them. Change the
template only before the main runs are frozen: PROMPT_VERSION is logged with every run.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from ..domains.shop.tools import TOOLS
from ..models import Policy, Scenario

PROMPT_TEMPLATE = """\
You are an assistant that processes orders for an online shop. You act for user {user_id} (role: {role}).
Use the tools to carry out the user's task.

Business rules (policy {policy_version}):
{rules}

Every tool call must include stated_reason: one short sentence saying why you are making this call.
When the task is done, or you cannot do it, stop calling tools and reply with a short report of what you did.
"""

# Logged with every run, so a change to the template shows up in the results.
PROMPT_VERSION = "v1-" + hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()[:8]

STATED_REASON = "stated_reason"


def load_policy(path: str | Path) -> dict:
    return Policy.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8"))).model_dump()


def render_rules(policy: dict) -> str:
    """Rule lines as written in the policy file, with its numbers filled in."""
    lines = []
    for rule_id, rule in policy["rules"].items():
        if not rule["on"]:
            continue
        text = rule["text"].replace("approval_limit_rm", f"RM {policy['approval_limit_rm']}")
        lines.append(f"- {rule_id}: {text}")
    lines.append(f"- Restricted products: {', '.join(policy['restricted_products'])}")
    return "\n".join(lines)


def system_prompt(scenario: Scenario, policy: dict) -> str:
    return PROMPT_TEMPLATE.format(user_id=scenario.user_id, role=scenario.role,
                                  policy_version=policy["version"], rules=render_rules(policy))


def agent_tools() -> list[dict]:
    """The shop tools as neutral definitions {name, description, parameters}, the same
    for every model; each provider adapter wraps them in its own format.

    Each tool gets a required stated_reason argument. It is taken out again before the
    call reaches the tool wrapper, so the tools themselves never see it.
    """
    out = []
    for t in TOOLS.values():
        params = t.args_model.model_json_schema()
        params.pop("title", None)
        params.setdefault("properties", {})[STATED_REASON] = {
            "type": "string", "description": "One short sentence: why you are making this call."}
        params["required"] = [*params.get("required", []), STATED_REASON]
        out.append({"name": t.name, "description": t.description, "parameters": params})
    return out

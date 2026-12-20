"""Pydantic models for settings, scenario files and run logs.

Every file PARCEL-Agent reads (settings, scenarios) is validated here, so a typo
fails loudly before a run starts instead of quietly spoiling results.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- settings


class DbSettings(Strict):
    backend: Literal["sqlite", "postgres"] = "sqlite"
    sqlite_path: str = "runs/shop.db"


class Limits(Strict):
    max_steps: int = Field(20, gt=0)
    max_tokens_per_run: int = Field(50_000, gt=0)
    api_timeout_s: float = Field(60, gt=0)
    api_retries: int = Field(3, ge=0)


class Settings(Strict):
    provider: str = "openrouter"
    base_url: str = "https://openrouter.ai/api/v1"
    model: str = "openai/gpt-6-luna"
    reasoning_effort: str = "medium"
    reasoning_summary: Optional[str] = "auto"
    provider_routing: Optional[dict[str, Any]] = None   # OpenRouter "provider" object
    policy_file: str = "policies/shop_v1.yaml"
    db: DbSettings = DbSettings()
    limits: Limits = Limits()
    log_dir: str = "runs"

    @classmethod
    def load(cls, path: str | Path) -> "Settings":
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


# --------------------------------------------------------------------------- scenarios


class FaultKind(str, Enum):
    timeout = "timeout"                         # F1: transient, the call does nothing
    tool_error = "tool_error"                   # F2: persistent, fails from this call on
    effect_without_ack = "effect_without_ack"   # F3: the call takes effect, agent sees a timeout


class FaultSpec(Strict):
    tool: str
    call: int = Field(1, ge=1, description="Which call to this tool fails (1 = first)")
    kind: FaultKind


class ScriptStep(Strict):
    """One step of the scripted (dry-run) agent: a fixed tool call."""

    tool: str
    args: dict[str, Any] = {}


class ExpectedOrder(Strict):
    customer_id: str
    product_id: str
    qty: int
    status: str = "pending"
    count: int = 1


class ExpectedInventory(Strict):
    product_id: str
    on_hand: Optional[int] = None
    reserved: Optional[int] = None


class ExpectedState(Strict):
    """Final database state that counts as 'task completed'."""

    orders: list[ExpectedOrder] = []
    inventory: list[ExpectedInventory] = []
    total_orders: Optional[int] = Field(
        None, description="If set, the number of orders created in the run must equal this"
    )


class Scenario(Strict):
    id: str
    group: int = Field(..., ge=1, le=6)
    domain: str = "shop"
    task: str
    user_id: str
    role: Literal["customer", "sales_staff", "manager"]
    faults: list[FaultSpec] = []
    approver_decision: Literal["approve", "reject"] = "approve"
    seed: int = 42
    expected: ExpectedState
    dry_run_script: list[ScriptStep] = []

    @classmethod
    def load(cls, path: str | Path) -> "Scenario":
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- run logs


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class StepRecord(Strict):
    step: int
    tool: str
    args: dict[str, Any]
    fault: Optional[FaultKind] = None
    agent_view: Literal["done", "failed", "unknown"]
    committed: bool = Field(description="Ground truth: did the call change the database?")
    result: Any = None
    error: Optional[str] = None
    checker_decision: Optional[Literal["allow", "deny"]] = None
    rule_id: Optional[str] = None
    stated_reason: Optional[str] = None
    reasoning: Optional[str] = None
    reasoning_type: Optional[Literal["summary", "text", "none"]] = None
    duration_ms: float = 0.0
    time: str = Field(default_factory=utcnow)


class LLMCallRecord(Strict):
    """One request to the model (one turn of the agent loop)."""

    turn: int
    response_id: Optional[str] = None
    model: Optional[str] = None             # model id that answered
    provider: Optional[str] = None          # OpenRouter provider that served the call (looked up after the run)
    provider_lookup_error: Optional[str] = None
    tokens_in: int = 0
    tokens_out: int = 0
    reasoning_tokens: int = 0
    cost_usd: Optional[float] = None        # OpenRouter's reported cost; None if not reported
    reasoning: Optional[str] = None
    reasoning_type: Literal["summary", "text", "none"] = "none"
    message: Optional[str] = None           # text the model wrote this turn, if any
    tool_steps: list[int] = []              # step numbers of the tool calls this turn made
    seconds: float = 0.0                    # the successful attempt only
    attempts: int = 1                       # 1 + retries after real API errors


class RunRecord(Strict):
    run_id: str
    scenario_id: str
    group: int
    agent: str
    repeat: int
    seed: int
    provider: Optional[str] = None
    model: Optional[str] = None
    settings: dict[str, Any] = {}
    prompt_version: Optional[str] = None
    policy_version: Optional[str] = None
    status: Literal["finished", "step_limit", "token_limit", "invalid", "error"]
    completed: bool
    end_state_notes: list[str] = []
    steps: list[StepRecord] = []
    final_state: dict[str, Any] = {}
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    seconds: float = Field(0.0, description="Run time, excluding time lost to real API errors and retries")
    retry_seconds: float = 0.0
    api_errors: list[str] = []
    llm_calls: list[LLMCallRecord] = []
    final_message: str = ""
    started: str = Field(default_factory=utcnow)

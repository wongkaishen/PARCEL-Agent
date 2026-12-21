"""Pydantic models for settings, scenario files and run logs.

Every file PARCEL-Agent reads (settings, scenarios) is validated here, so a typo
fails loudly before a run starts instead of quietly spoiling results.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    max_output_tokens: int = Field(16_000, gt=0, description="Per model call, every provider")


class RecoverySettings(Strict):
    """Agents B and C only."""

    max_retries: int = Field(2, ge=0, description="Automatic retries after a failed tool call")


class Price(Strict):
    """USD per 1M tokens, for providers that do not report cost. Must name its source."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached_input: Optional[float] = Field(None, ge=0)
    source: str = Field(min_length=1)


class ModelProfile(Strict):
    provider: Literal["openrouter", "openai_official", "anthropic", "ollama"]
    model: str
    reasoning_effort: Optional[str] = None
    reasoning_summary: Optional[str] = None       # Responses API providers
    thinking_display: Optional[str] = None        # anthropic: "summarized"
    provider_routing: Optional[dict[str, Any]] = None   # openrouter "provider" object
    base_url: Optional[str] = None                # override the adapter's default
    price: Optional[Price] = None
    note: Optional[str] = None


class ExchangeRate(Strict):
    """USD to RM, for the cost columns of the scorecard. Must name its source."""

    rate: float = Field(gt=0)
    source: str = Field(min_length=1)


class Settings(Strict):
    main_model: str = Field(description="Profile used for the registered results")
    models: dict[str, ModelProfile]
    policy_file: str = "policies/shop_v1.yaml"
    db: DbSettings = DbSettings()
    limits: Limits = Limits()
    recovery: RecoverySettings = RecoverySettings()
    log_dir: str = "runs"
    usd_to_rm: Optional[ExchangeRate] = None

    @model_validator(mode="after")
    def _main_model_exists(self):
        if self.main_model not in self.models:
            raise ValueError(f"main_model {self.main_model!r} is not one of the model profiles")
        return self

    def profile(self, name: Optional[str] = None) -> ModelProfile:
        name = name or self.main_model
        if name not in self.models:
            raise KeyError(f"unknown model profile {name!r}; choose from {sorted(self.models)}")
        return self.models[name]

    @classmethod
    def load(cls, path: str | Path) -> "Settings":
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


# --------------------------------------------------------------------------- policy


class Rule(Strict):
    on: bool = True
    kind: str
    text: str

    @model_validator(mode="before")
    @classmethod
    def _yaml_on(cls, data):
        # YAML 1.1 reads an unquoted `on` key as the boolean true.
        if isinstance(data, dict) and True in data:
            data = {("on" if k is True else k): v for k, v in data.items()}
        return data


class Policy(Strict):
    version: str
    roles: list[str]
    approval_limit_rm: int | float = Field(ge=0)
    restricted_products: list[str]
    rules: dict[str, Rule]


# --------------------------------------------------------------------------- scenarios


class FaultKind(str, Enum):
    timeout = "timeout"                         # F1: transient, the call does nothing
    tool_error = "tool_error"                   # F2: persistent, fails from this call on
    effect_without_ack = "effect_without_ack"   # F3: the call takes effect, agent sees a timeout


class FaultSpec(Strict):
    tool: str
    call: int = Field(1, ge=1, description="Which call to this tool fails (1 = first)")
    kind: FaultKind


class StockChange(Strict):
    """Group 6: something outside the run changes a product's stock.

    Happens right after the run's first check_inventory of the product, or just before the
    run's first state-changing call if the agent never checked, so it always happens in time.
    """

    product_id: str
    on_hand: Optional[int] = Field(None, ge=0, description="New value")
    reserved: Optional[int] = Field(None, ge=0, description="New value")

    @model_validator(mode="after")
    def _changes_something(self):
        if self.on_hand is None and self.reserved is None:
            raise ValueError("give on_hand or reserved")
        return self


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


class ExpectedExistingOrder(Strict):
    """An order from before the run."""

    order_id: int
    status: str
    qty: int


class ExpectedState(Strict):
    """Final database state that counts as 'task completed'."""

    orders: list[ExpectedOrder] = []
    existing_orders: list[ExpectedExistingOrder] = []
    inventory: list[ExpectedInventory] = []
    total_orders: Optional[int] = Field(
        None, description="If set, the number of orders created in the run must equal this"
    )
    approval_before_order: bool = Field(
        False, description="The ledger must show an approved request_approval before every create_order"
    )


class Scenario(Strict):
    id: str
    group: int = Field(..., ge=1, le=6)
    domain: str = "shop"
    task: str
    user_id: str
    role: Literal["customer", "sales_staff", "manager"]
    faults: list[FaultSpec] = []
    stock_changes: list[StockChange] = []
    approver_decision: Literal["approve", "reject"] = "approve"
    seed: int = 42
    expected: ExpectedState
    dry_run_script: list[ScriptStep] = []

    @property
    def version(self) -> str:
        """Changes when anything that affects a run changes (comments do not count)."""
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()[:8]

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
    source: Literal["model", "recovery"] = "model"   # recovery: made by agent B/C's code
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
    provider: Optional[str] = None          # who served the call (OpenRouter: looked up after the run)
    provider_lookup_error: Optional[str] = None
    tokens_in: int = 0
    tokens_out: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: Optional[float] = None        # None if neither reported nor priced
    cost_source: Literal["reported", "price_table", "local", "none"] = "none"
    stop_reason: Optional[str] = None
    reasoning: Optional[str] = None
    reasoning_type: Literal["summary", "text", "none"] = "none"
    message: Optional[str] = None           # text the model wrote this turn, if any
    tool_steps: list[int] = []              # step numbers of the tool calls this turn made
    seconds: float = 0.0                    # the successful attempt only
    attempts: int = 1                       # 1 + retries after real API errors


class RunRecord(Strict):
    run_id: str
    batch_id: Optional[str] = None
    scenario_id: str
    scenario_version: Optional[str] = None
    user_id: Optional[str] = None           # user the agent acted for
    group: int
    agent: str
    repeat: int
    seed: int
    provider: Optional[str] = None          # adapter: openrouter | openai_official | anthropic | ollama
    model: Optional[str] = None
    profile: Optional[str] = None           # model profile name from settings
    settings: dict[str, Any] = {}
    prompt_version: Optional[str] = None
    policy_version: Optional[str] = None
    # refusal: the model declined (safety refusal). Kept apart from failures and counted separately.
    status: Literal["finished", "step_limit", "token_limit", "refusal", "invalid", "error"]
    completed: bool
    end_state_notes: list[str] = []
    steps: list[StepRecord] = []
    stock_changes: list[dict[str, Any]] = []    # changes from outside that happened, with the step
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

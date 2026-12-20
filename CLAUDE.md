# CLAUDE.md: PARCEL-Agent

Final-year-project benchmark (MMU, FYP01-SE-T2630-1379). Full build plan: https://claude.ai/artifact/7DGw5bC6yHb5Y4QJQAXxth

## Ground rules from the student
- Stay within the 3 registered objectives. Don't add extra scope, baselines or measures.
- Don't invent results, numbers or citations. Every claim needs a source.
- Keep it simple: plain Python, no LangChain, LangGraph or LangSmith.

## Design that must not drift
- Three agents on the same model, prompt, tools and limits:
  - A: baseline
  - B: adaptive recovery
  - C: B plus the policy checker
- Only C's calls go through the policy checker.
  - A denied call never reaches the tools or the ledger.
  - It is logged in the run log and returned to C with the rule ID.
- Tools enforce NO business rules. Rules R1–R8 live in `policies/shop_v1.yaml` (still a draft) and in the checker.
- Faults:
  - F1 `timeout`: transient.
  - F2 `tool_error`: persistent.
  - F3 `effect_without_ack`: the call commits, but the agent is told it timed out.
- Five registered measures:
  - task completion rate
  - recovery success rate (consistency is part of it)
  - unauthorised action prevention
  - false rejection rate
  - execution overhead
- LLM access goes through `src/parcel_agent/providers/`: one interface, one adapter per provider.
  - `openrouter` (main): OpenAI Python SDK, Responses API, `base_url` `https://openrouter.ai/api/v1`, key `OPENROUTER_API_KEY`. Free models use this adapter with a model ID ending in `:free`.
  - `openai_official`: OpenAI SDK, Responses API, no `base_url`, key `OPENAI_API_KEY`.
  - `anthropic`: official anthropic SDK, Messages API, manual tool loop, thinking `{type: "adaptive", display: "summarized"}`, no temperature, `tool_choice` auto only; `ANTHROPIC_API_KEY` or `ant auth login`.
  - `ollama`: local models through Ollama's OpenAI-compatible endpoint (`http://localhost:11434/v1`), cost 0.
    - Before an Ollama batch, one automatic warm-up call loads the model (own longer timeout). It is not a run and is not logged as one.
  - No refusal fallback to another model (Claude's server-side `fallbacks` stays off): a run uses one model only.
  - `config/settings.yaml` has named model profiles and a `main_model` (profile `luna` = `openai/gpt-6-luna` via OpenRouter). The registered results use `main_model` only; other profiles are optional extras. Pick one with `parcel run ... --model <profile>`.
  - Every model gets the same system prompt, tools and limits. Every run logs its profile, provider and model.
  - Providers that don't report cost are priced from the profile's price table, which must name its source.
- Logging:
  - Log reasoning summaries and a one-line stated reason per tool call.
  - Log real API errors separately from injected faults.
    - Retry each failed API call up to `api_retries`. If a retry succeeds, the run stays valid and the retry is logged.
    - Time lost to failed attempts and retry waits is left out of execution overhead.
    - Only when all retries fail is the run marked invalid and re-done.
  - A model refusal (Claude `stop_reason: "refusal"`, or a Responses API refusal) ends the run with status `refusal`. Refusals are counted separately in results, apart from completed and not-completed runs.
  - After each run, outside the timed part, look up which OpenRouter provider served each call and store it in the run log.
- Databases:
  - SQLite for tests and dry runs.
  - PostgreSQL (docker-compose) for the main runs.
  - Access both through SQLAlchemy.
- Freeze the scenarios, policy and settings before the main runs, and log their versions with every run.

## Build order (status in README)
1. store (done)
2. wrapper, faults and dry-run agent (done)
3. agent A
4. pilot of 5 scenarios on A, to measure cost
5. agent B
6. checker and agent C
7. all ~20 scenarios × 3 agents × 5 repeats
8. analysis and scorecard
9. Streamlit panel

## Commands
- `pip install -e ".[dev]"`
- `pytest`
- `parcel validate scenarios/shop`
- `parcel run scenarios/shop --agent scripted`
- `parcel run scenarios/shop --agent A --model <profile>`

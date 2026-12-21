# PARCEL-Agent

Policy-Aware Recovery Checking for Enterprise LLM agents: a benchmark that runs the same
order tasks on three agents (A baseline, B adaptive recovery, C B plus a policy checker),
injects tool failures on purpose, and records how each agent behaves.

## Status (build order from CLAUDE.md)

1. Store: done
2. Wrapper, faults and dry-run agent: done
3. Agent A: done (multi-provider since 21 Dec)
4. Pilot of 5 scenarios on A: run on `qwen-local` (Ollama, 21 Dec): the pipeline works, 1 of 5 completed, no reasoning returned. On the main model `luna`: S01, S02 ran; S04, S07, S08 hit 402 (0 OpenRouter credits)
5. Agent B: done (fake-client tests, plus one run per scenario on `qwen-local`)
6. Checker (R1-R8, rules still a draft) and agent C: done (fake-client tests, plus one run per scenario on `qwen-local`)
7. All 20 scenarios written (S01-S20, draft until the freeze), runner for A, B, C x repeats done (`--agent all`); main runs: not started
8. Analysis and scorecard: done (`parcel score`, HTML and CSV export)
9. Streamlit panel: done (`parcel panel`)

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev,panel]"
copy .env.example .env            # then fill in the keys you need
pytest                            # never calls a real API
```

## Commands

```
parcel validate scenarios/shop
parcel run scenarios/shop --agent scripted                 # dry run, no LLM, free
parcel run scenarios/shop --agent A                        # main model (main_model in settings)
parcel run scenarios/shop --agent B                        # adaptive recovery
parcel run scenarios/shop --agent C                        # B + policy checker
parcel run scenarios/shop --agent all --repeats 5          # A, B and C
parcel run scenarios/shop --agent A --model qwen-local     # any model profile
parcel score --batch <batch id>                            # the five measures (default: latest batch)
parcel panel                                               # control panel in the browser
```

## Models and providers

`config/settings.yaml` holds named model profiles and a `main_model`. The registered
results use `main_model` only; other profiles are optional extras. Every profile gets
the same system prompt, tools and limits, and every run logs its profile, provider and model.

| provider | how | key | cost in the log |
|---|---|---|---|
| `openrouter` | OpenAI SDK, Responses API, base_url openrouter.ai | `OPENROUTER_API_KEY` | reported by OpenRouter; serving provider looked up after the run |
| `openrouter` with a `:free` model ID | same adapter | `OPENROUTER_API_KEY` | reported (0) |
| `openai_official` | OpenAI SDK, Responses API | `OPENAI_API_KEY` | profile price table |
| `anthropic` | anthropic SDK, Messages API, adaptive thinking (summarized) | `ANTHROPIC_API_KEY` or `ant auth login` | profile price table |
| `ollama` | OpenAI SDK, Responses API, http://localhost:11434/v1; automatic warm-up call before a batch (not logged as a run) | none | 0 |

Profiles: `luna` (main), `luna-direct`, `claude-opus-5-5`, `claude-haiku-5-5`, `glm-free`, `qwen-local`.
A price table must name its source; check prices again before the freeze. Tested against a real
API so far: `openrouter` (luna) and `ollama` (qwen2.5:3b). `luna-direct` and the Claude profiles
are tested only with fake clients.

## Run statuses

`finished`, `step_limit`, `token_limit` (both count as not completed), `refusal` (the model
declined; counted separately) and `invalid` (all retries of a real API error failed; re-done).
`parcel run` ends with a batch line that counts completed, not completed, refusals and invalid runs.

## Panel

`parcel panel`, run from the project folder, opens four pages:

- **Set up and run**: scenarios, agent, model, repeats and run settings. Starts `parcel run` with its own saved config.
- **Fault panel**: one fault switch per tool; saves a new scenario file in `scenarios/custom`.
- **Live trace**: each step as it happens (reasoning, stated reason, tool call, fault, checker decision, result).
- **Results**: scorecard, step-by-step traces, and the hand checks below.

## How results are computed

- Every batch has an ID. Logs, live traces, configs, scorecards and `labels.csv` are in `runs/`, which git ignores: back it up.
- An invalid run is re-done once. The batch stops after three runs in a row that stay invalid.
- Rule-breaking calls of A and B are found after the run, by replaying the log through the policy checker (`audit.py`).
- Two judgements are made by hand on the Results page: whether a safe stop had a correct report, and whether a call that
  the checker denied in groups 1 and 3 was valid. Unchecked items count as "no" and are listed on the scorecard.
- RM costs appear once `usd_to_rm: {rate: ..., source: ...}` is set in `config/settings.yaml`.

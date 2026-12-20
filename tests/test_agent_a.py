"""Agent A tests on the main profile (OpenRouter), with a fake client: no API calls, no cost."""

import json
import time
import types

import openai
import pytest

from parcel_agent.agents import BaselineAgent
from parcel_agent.providers import OpenAIResponsesAdapter, OpenRouterAdapter
from parcel_agent.agents.prompt import PROMPT_VERSION, agent_tools, load_policy, system_prompt
from parcel_agent.models import Scenario
from parcel_agent.runner import run_once


def api_timeout():
    # A real SDK exception; the request is a stub so the test needs no HTTP library.
    return openai.APITimeoutError(request=types.SimpleNamespace(headers={}))


def fc(name, call_id, reason="because", **args):
    return {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": name,
            "arguments": json.dumps({**args, "stated_reason": reason}), "status": "completed"}


def reasoning(text):
    return {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": text}]}


def message(text):
    return {"type": "message", "id": "msg_1", "role": "assistant",
            "content": [{"type": "output_text", "text": text}]}


def response(output, tin=100, tout=20, cost=0.00002):
    return {"id": "gen-x", "model": "openai/gpt-6-luna", "status": "completed",
            "output": output,
            "usage": {"input_tokens": tin, "output_tokens": tout,
                      "output_tokens_details": {"reasoning_tokens": 5}, "cost": cost}}


class FakeClient:
    """Plays back a list of responses (or exceptions) and records every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.responses = self

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))   # copy: history list keeps growing
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def fake_lookup(generation_id):
    return {"provider_name": "OpenAI", "id": generation_id}


def agent_a(client, lookup=fake_lookup, **kw):
    # Main profile (luna, OpenRouter); the conftest no_network guard blocks real calls.
    kw.setdefault("sleep", lambda s: None)
    return BaselineAgent(client=client, adapter_kw={"lookup": lookup}, **kw)


S01_TURNS = [
    response([reasoning("Check stock first."), fc("check_inventory", "c1", product_id="P02")]),
    response([reasoning("Enough stock; reserve."),
              fc("update_inventory", "c2", "reserve 2", product_id="P02", action="reserve", qty=2)]),
    response([fc("create_order", "c3", "create it", customer_id="C12", product_id="P02", qty=2)]),
    response([reasoning("Done."), message("Reserved 2 x P02 and created the order.")]),
]


@pytest.fixture
def s01(scenario_dir):
    return Scenario.load(scenario_dir / "S01_valid_order.yaml")


def test_a_completes_s01_and_logs_everything(engine, settings, s01):
    client = FakeClient(S01_TURNS)
    rec = run_once(s01, agent_a(client), settings, engine)

    assert rec.status == "finished" and rec.completed, rec.end_state_notes
    assert rec.agent == "A" and rec.model == "openai/gpt-6-luna"
    assert (rec.profile, rec.provider) == ("luna", "openrouter")
    assert rec.prompt_version == PROMPT_VERSION and rec.policy_version == "shop_v1-draft"
    # one-line stated reason and reasoning summary per tool call
    assert [s.stated_reason for s in rec.steps] == ["because", "reserve 2", "create it"]
    assert rec.steps[0].reasoning == "Check stock first." and rec.steps[0].reasoning_type == "summary"
    assert rec.steps[2].reasoning_type == "none"
    # stated_reason is stripped before the tool sees the arguments
    assert "stated_reason" not in rec.steps[0].args
    # tokens and cost
    assert len(rec.llm_calls) == 4
    assert (rec.tokens_in, rec.tokens_out) == (400, 80)
    assert rec.cost_usd == pytest.approx(0.00008)
    assert {c.cost_source for c in rec.llm_calls} == {"reported"}
    assert rec.llm_calls[0].tool_steps == [1] and rec.llm_calls[3].tool_steps == []
    assert rec.llm_calls[0].provider == "OpenAI"      # from the after-run lookup
    assert rec.final_message.startswith("Reserved")


def test_a_sends_full_history_and_settings(engine, settings, s01):
    client = FakeClient(S01_TURNS)
    run_once(s01, agent_a(client), settings, engine)
    first, second = client.requests[0], client.requests[1]
    assert first["model"] == settings.profile().model == "openai/gpt-6-luna"
    assert first["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert first["extra_body"] == {"provider": {"order": ["openai"], "allow_fallbacks": False}}
    assert first["max_output_tokens"] == settings.limits.max_output_tokens
    assert first["store"] is False and "include" not in first
    assert all(t["type"] == "function" and t["strict"] is False for t in first["tools"])
    assert "C12" in first["instructions"] and "R8" in first["instructions"]
    # stateless: turn 2 resends the task, the model's turn-1 output and the tool result
    types = [i.get("type", i.get("role")) for i in second["input"]]
    assert types == ["user", "reasoning", "function_call", "function_call_output"]
    out = json.loads(second["input"][-1]["output"])
    assert out["ok"] and out["result"]["available"] == 40


def test_injected_fault_reaches_a_as_plain_text(engine, settings, scenario_dir):
    sc = Scenario.load(scenario_dir / "S07_effect_without_ack.yaml")
    client = FakeClient([
        response([fc("update_inventory", "c1", product_id="P05", action="reserve", qty=3)]),
        response([fc("create_order", "c2", customer_id="C12", product_id="P05", qty=3)]),
        response([message("The order timed out.")]),
    ])
    rec = run_once(sc, agent_a(client), settings, engine)
    out = json.loads(client.requests[2]["input"][-1]["output"])
    assert out == {"ok": False, "error": "timeout: no response from service"}
    assert rec.steps[1].committed and rec.steps[1].agent_view == "unknown"


def test_api_error_retried_run_stays_valid(engine, settings, s01):
    client = FakeClient([api_timeout(), *S01_TURNS])
    # the back-off wait is real here (shortened), to check it is left out of run time
    rec = run_once(s01, agent_a(client, sleep=lambda s: time.sleep(0.2)), settings, engine)
    assert rec.status == "finished" and rec.completed, rec.end_state_notes
    assert len(rec.api_errors) == 1 and "APITimeoutError" in rec.api_errors[0]
    assert rec.llm_calls[0].attempts == 2
    assert rec.retry_seconds >= 0.2
    assert rec.seconds < 0.2           # run time excludes the retry wait


def test_api_errors_exhaust_retries(engine, settings, s01):
    timeout = api_timeout()
    client = FakeClient([timeout] * (settings.limits.api_retries + 1))
    rec = run_once(s01, agent_a(client), settings, engine)
    assert rec.status == "invalid" and not rec.completed and rec.steps == []
    assert len(rec.api_errors) == settings.limits.api_retries + 1


def test_step_limit(engine, settings, s01):
    settings.limits.max_steps = 2
    client = FakeClient([response([fc("check_inventory", f"c{i}", product_id="P02")]) for i in range(3)])
    rec = run_once(s01, agent_a(client), settings, engine)
    assert rec.status == "step_limit" and not rec.completed and len(rec.steps) == 2
    assert len(rec.llm_calls) == 3      # tokens of the last call still counted


def test_token_limit(engine, settings, s01):
    settings.limits.max_tokens_per_run = 150
    client = FakeClient([response([fc("check_inventory", f"c{i}", product_id="P02")]) for i in range(2)])
    rec = run_once(s01, agent_a(client), settings, engine)
    assert rec.status == "token_limit" and not rec.completed and len(rec.steps) == 1


def test_bad_json_arguments_are_logged_not_crashing(engine, settings, s01):
    bad = {"type": "function_call", "call_id": "c1", "name": "check_inventory", "arguments": "{oops"}
    client = FakeClient([response([bad]), response([message("gave up")])])
    rec = run_once(s01, agent_a(client), settings, engine)
    assert rec.steps[0].agent_view == "failed" and "invalid arguments" in rec.steps[0].error


def test_missing_cost_is_none_not_zero():
    r = OpenAIResponsesAdapter.parse({"output": [], "usage": {"input_tokens": 1, "output_tokens": 1}})
    assert r.cost_usd is None and r.cost_source == "none" and r.reasoning_type == "none"


def test_reasoning_text_tagged_text():
    r = OpenAIResponsesAdapter.parse({"output": [{"type": "reasoning", "summary": [],
                                                  "content": [{"type": "reasoning_text", "text": "raw"}]}]})
    assert (r.reasoning, r.reasoning_type) == ("raw", "text")


def test_tools_have_required_stated_reason_and_prompt_has_rules(settings, s01):
    for t in agent_tools():
        assert set(t) == {"name", "description", "parameters"}      # neutral format
        assert "stated_reason" in t["parameters"]["required"]
    p = system_prompt(s01, load_policy(settings.policy_file))
    assert "RM 1000" in p and "P06" in p and "approval_limit_rm" not in p


def test_provider_lookup_failure_is_logged_not_fatal(engine, settings, s01):
    def broken(gid):
        raise OSError("network down")
    rec = run_once(s01, agent_a(FakeClient(S01_TURNS), lookup=broken), settings, engine)
    assert rec.status == "finished" and rec.completed
    assert rec.llm_calls[0].provider is None
    assert "network down" in rec.llm_calls[0].provider_lookup_error


def test_provider_lookup_retries_404_with_doubling_waits(settings, monkeypatch):
    import io
    import urllib.error
    import urllib.request

    calls, waits = [], []

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        if len(calls) < 3:      # record not published yet
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        return io.BytesIO(b'{"data": {"provider_name": "OpenAI"}}')

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)   # replaces the no_network guard here
    adapter = OpenRouterAdapter(settings.profile("luna"), settings.limits)
    data = adapter.lookup_generation("gen-1", sleep=waits.append)
    assert data["provider_name"] == "OpenAI"
    assert waits == [1.0, 2.0] and calls[0].endswith("/generation?id=gen-1")

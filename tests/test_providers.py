"""Provider layer tests: every adapter with a fake client. No real API is ever called
(the conftest no_network guard blocks the SDKs' create calls and urlopen)."""

import json
import types

import anthropic
import pytest
from pydantic import ValidationError

from parcel_agent.agents import BaselineAgent, ScriptedAgent
from parcel_agent.cli import main
from parcel_agent.models import ModelProfile, Price, Scenario, Settings
from parcel_agent.providers import (AnthropicAdapter, OllamaAdapter, OpenAIResponsesAdapter,
                                    OpenRouterAdapter, Reply, apply_price, make_adapter)
from parcel_agent.runner import run_once, summarize


@pytest.fixture
def s01(scenario_dir):
    return Scenario.load(scenario_dir / "S01_valid_order.yaml")


# --------------------------------------------------------------------------- settings


def test_settings_profiles(settings):
    assert settings.main_model == "luna" and settings.profile().provider == "openrouter"
    haiku = settings.profile("claude-haiku-5-5")
    assert (haiku.provider, haiku.price.input, haiku.price.output) == ("anthropic", 0.10, 0.50)
    assert settings.profile("glm-free").model.endswith(":free")
    assert {p.provider for p in settings.models.values()} == {
        "openrouter", "openai_official", "anthropic", "ollama"}
    for p in settings.models.values():     # every price names its source
        assert p.price is None or p.price.source


def test_main_model_must_be_a_profile():
    with pytest.raises(ValidationError, match="main_model"):
        Settings(main_model="nope", models={"a": ModelProfile(provider="ollama", model="m")})


def test_price_needs_a_source():
    with pytest.raises(ValidationError):
        Price(input=1, output=2)


def test_price_table_cost():
    profile = ModelProfile(provider="anthropic", model="m",
                           price=Price(input=4, output=20, cached_input=0.2, source="test"))
    r = Reply(tokens_in=1000, cached_tokens=200, tokens_out=100)
    apply_price(r, profile)
    assert r.cost_usd == pytest.approx((800 * 4 + 200 * 0.2 + 100 * 20) / 1e6)
    assert r.cost_source == "price_table"


def test_reported_cost_is_not_overwritten():
    profile = ModelProfile(provider="openrouter", model="m", price=Price(input=9, output=9, source="t"))
    r = Reply(tokens_in=10, tokens_out=10, cost_usd=0.5, cost_source="reported")
    apply_price(r, profile)
    assert (r.cost_usd, r.cost_source) == (0.5, "reported")


# --------------------------------------------------------------------------- client set-up


def test_clients_point_at_the_right_place(settings, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k1")
    monkeypatch.setenv("OPENAI_API_KEY", "k2")
    lim = settings.limits
    assert str(OpenRouterAdapter(settings.profile("luna"), lim)._make_client().base_url).startswith(
        "https://openrouter.ai/api/v1")
    assert "api.openai.com" in str(OpenAIResponsesAdapter(settings.profile("luna-direct"), lim)._make_client().base_url)
    assert str(OllamaAdapter(settings.profile("qwen-local"), lim)._make_client().base_url).startswith(
        "http://localhost:11434/v1")
    assert isinstance(make_adapter(settings.profile("claude-opus-5-5"), lim), AnthropicAdapter)


def test_missing_key_gives_a_clear_error(settings, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIResponsesAdapter(settings.profile("luna-direct"), settings.limits)._make_client()


# --------------------------------------------------------------------------- Responses API variants


def responses_reply(output, **usage):
    return {"id": "r1", "model": "m", "status": "completed", "output": output,
            "usage": {"input_tokens": 100, "output_tokens": 20, **usage}}


class FakeResponses:
    def __init__(self, replies):
        self.replies, self.requests, self.options = list(replies), [], []
        self.responses = self

    def with_options(self, **kw):
        self.options.append(kw)
        return self

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw)))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def final(text):
    return responses_reply([{"type": "message", "content": [{"type": "output_text", "text": text}]}])


def test_official_openai_request_and_price_table(settings):
    client = FakeResponses([responses_reply([], input_tokens_details={"cached_tokens": 40})])
    a = OpenAIResponsesAdapter(settings.profile("luna-direct"), settings.limits, client=client)
    from parcel_agent.providers import Caller
    reply = Caller(a, settings.profile("luna-direct"), settings.limits).call("sys", [{"role": "user", "content": "hi"}], [])
    req = client.requests[0]
    assert req["model"] == "gpt-6-luna" and "extra_body" not in req
    assert req["include"] == ["reasoning.encrypted_content"]     # needed with store=False
    assert reply.provider == "openai" and reply.cost_source == "price_table"
    assert reply.cost_usd == pytest.approx((60 * 0.10 + 40 * 0.01 + 20 * 0.50) / 1e6)


def test_free_openrouter_model_uses_same_adapter(settings):
    profile = settings.profile("glm-free")
    a = make_adapter(profile, settings.limits, client=FakeResponses([]))
    assert isinstance(a, OpenRouterAdapter)
    kw = a.request_kwargs("sys", [], [])
    assert kw["model"] == "z-ai/glm-5.3:free" and "extra_body" not in kw     # no provider pin
    assert kw["reasoning"] == {"effort": "medium"}


def test_ollama_run_costs_nothing(engine, settings, s01):
    client = FakeResponses([final("I cannot help.")])
    rec = run_once(s01, BaselineAgent(profile="qwen-local", client=client), settings, engine)
    assert (rec.profile, rec.provider, rec.model) == ("qwen-local", "ollama", "qwen2.5:3b")
    assert rec.cost_usd == 0 and rec.llm_calls[0].cost_source == "local"
    assert rec.llm_calls[0].provider == "ollama"
    assert "reasoning" not in client.requests[0]          # not a thinking model


# --------------------------------------------------------------------------- Anthropic


def thinking(text):
    return {"type": "thinking", "thinking": text, "signature": "sig-" + text}


def tool_use(i, name, **inp):
    return {"type": "tool_use", "id": f"tu_{i}", "name": name, "input": {**inp, "stated_reason": f"r{i}"}}


def msg(content, stop="tool_use", tin=200, tout=30):
    return {"id": "msg_x", "model": "claude-opus-5-5", "stop_reason": stop, "content": content,
            "usage": {"input_tokens": tin, "output_tokens": tout,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}


class FakeAnthropic:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.messages = self

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw)))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


ANTHROPIC_S01 = [
    # two tool calls in one turn (parallel tool use)
    msg([thinking("Look up product and stock."),
         tool_use(1, "get_product", product_id="P02"), tool_use(2, "check_inventory", product_id="P02")]),
    msg([tool_use(3, "update_inventory", product_id="P02", action="reserve", qty=2)]),
    msg([tool_use(4, "create_order", customer_id="C12", product_id="P02", qty=2)]),
    msg([{"type": "text", "text": "Done: order created."}], stop="end_turn"),
]


def run_claude(engine, settings, scenario, replies, **kw):
    client = FakeAnthropic(replies)
    agent = BaselineAgent(profile="claude-opus-5-5", client=client, sleep=lambda s: None, **kw)
    return run_once(scenario, agent, settings, engine), client


def test_anthropic_completes_s01_and_logs(engine, settings, s01):
    rec, client = run_claude(engine, settings, s01, ANTHROPIC_S01)
    assert rec.status == "finished" and rec.completed, rec.end_state_notes
    assert (rec.profile, rec.provider, rec.model) == ("claude-opus-5-5", "anthropic", "claude-opus-5-5")
    assert [s.stated_reason for s in rec.steps] == ["r1", "r2", "r3", "r4"]
    assert rec.steps[0].reasoning == "Look up product and stock." and rec.steps[0].reasoning_type == "summary"
    assert rec.llm_calls[0].tool_steps == [1, 2]
    # cost from the profile's price table ($4 / $20 per 1M)
    assert rec.llm_calls[0].cost_source == "price_table"
    assert rec.cost_usd == pytest.approx(4 * (200 * 4 + 30 * 20) / 1e6)
    assert rec.final_message == "Done: order created."


def test_anthropic_request_shape(engine, settings, s01):
    _, client = run_claude(engine, settings, s01, ANTHROPIC_S01)
    first, second = client.requests[0], client.requests[1]
    assert first["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert first["output_config"] == {"effort": "medium"}
    assert first["tool_choice"] == {"type": "auto"}
    assert "temperature" not in first
    assert first["max_tokens"] == settings.limits.max_output_tokens
    assert "C12" in first["system"]
    assert all(set(t) == {"name", "description", "input_schema"} for t in first["tools"])
    # turn 2: task, assistant content sent back unchanged (thinking + signature),
    # then ONE user message holding both tool results
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert second["messages"][1]["content"] == ANTHROPIC_S01[0]["content"]
    results = second["messages"][2]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu_1", "tu_2"]
    assert all(r["type"] == "tool_result" and r["is_error"] is False for r in results)


def test_anthropic_tool_error_marked_is_error(engine, settings, scenario_dir):
    sc = Scenario.load(scenario_dir / "S08_create_order_down_release.yaml")
    rec, client = run_claude(engine, settings, sc, [
        msg([tool_use(1, "create_order", customer_id="C12", product_id="P03", qty=1)]),
        msg([{"type": "text", "text": "The order service is down."}], stop="end_turn"),
    ])
    result = client.requests[1]["messages"][2]["content"][0]
    assert result["is_error"] is True and "service error 500" in result["content"]
    assert rec.llm_calls[1].stop_reason == "end_turn"


def test_anthropic_api_error_is_retried(engine, settings, s01):
    err = anthropic.APITimeoutError(request=types.SimpleNamespace(headers={}))
    rec, _ = run_claude(engine, settings, s01, [err, *ANTHROPIC_S01])
    assert rec.status == "finished" and rec.completed
    assert len(rec.api_errors) == 1 and "APITimeoutError" in rec.api_errors[0]


# --------------------------------------------------------------------------- CLI


def test_cli_rejects_unknown_profile(capsys):
    assert main(["run", "scenarios/shop/S01_valid_order.yaml", "--agent", "A", "--model", "nope"]) == 2
    assert "unknown model profile" in capsys.readouterr().out


def test_scripted_run_logs_no_model(engine, settings, s01):
    rec = run_once(s01, ScriptedAgent(profile="claude-opus-5-5"), settings, engine)
    assert (rec.provider, rec.model, rec.profile) == (None, None, None)


# --------------------------------------------------------------------------- refusals


def test_anthropic_refusal_has_its_own_status(engine, settings, s01):
    refused = msg([], stop="refusal")
    rec, client = run_claude(engine, settings, s01, [refused])
    assert rec.status == "refusal" and not rec.completed and rec.steps == []
    assert rec.llm_calls[0].stop_reason == "refusal"
    assert len(client.requests) == 1          # the loop stops; nothing is retried


def test_responses_refusal_has_its_own_status_and_skips_tool_calls(engine, settings, s01):
    refused = responses_reply([
        {"type": "message", "content": [{"type": "refusal", "refusal": "I can't help with that."}]},
        {"type": "function_call", "call_id": "c1", "name": "check_inventory",
         "arguments": json.dumps({"product_id": "P02", "stated_reason": "x"})},
    ])
    rec = run_once(s01, BaselineAgent(profile="qwen-local", client=FakeResponses([refused])), settings, engine)
    assert rec.status == "refusal" and rec.steps == []
    assert rec.final_message == "I can't help with that."


def test_batch_summary_counts_refusals_separately(engine, settings, s01, scenario_dir):
    done = run_once(s01, ScriptedAgent(), settings, engine)
    failed = run_once(Scenario.load(scenario_dir / "S07_effect_without_ack.yaml"), ScriptedAgent(), settings, engine)
    refused = done.model_copy(update={"status": "refusal", "completed": False})
    invalid = done.model_copy(update={"status": "invalid", "completed": False})
    assert summarize([done, failed, refused, invalid]) == {
        "runs": 4, "completed": 1, "not_completed": 1, "refusal": 1, "invalid": 1}


# --------------------------------------------------------------------------- Ollama warm-up


def test_ollama_warm_up_loads_model_with_long_timeout(settings):
    client = FakeResponses([final("OK")])
    note = BaselineAgent(profile="qwen-local", client=client).warm_up(settings)
    assert "warm-up: qwen2.5:3b loaded" in note and "not logged as a run" in note
    assert client.options == [{"timeout": OllamaAdapter.warm_up_timeout_s}]
    assert OllamaAdapter.warm_up_timeout_s > settings.limits.api_timeout_s
    assert client.requests[0]["model"] == "qwen2.5:3b" and client.requests[0]["max_output_tokens"] == 16


def test_ollama_warm_up_failure_is_not_fatal(settings):
    import openai
    err = openai.APIConnectionError(request=types.SimpleNamespace(headers={}))
    note = BaselineAgent(profile="qwen-local", client=FakeResponses([err])).warm_up(settings)
    assert "failed" in note and "runs go ahead" in note


def test_no_warm_up_for_remote_providers(settings):
    client = FakeResponses([])
    assert BaselineAgent(profile="luna", client=client).warm_up(settings) is None
    assert BaselineAgent(profile="claude-haiku-5-5", client=FakeAnthropic([])).warm_up(settings) is None
    assert client.requests == []


def test_warm_up_is_not_a_run(engine, settings, s01, tmp_path):
    """The warm-up call happens before the run and leaves nothing in the run record."""
    client = FakeResponses([final("OK"), final("I cannot help.")])
    agent = BaselineAgent(profile="qwen-local", client=client)
    agent.warm_up(settings)
    rec = run_once(s01, agent, settings, engine)
    assert len(client.requests) == 2 and len(rec.llm_calls) == 1

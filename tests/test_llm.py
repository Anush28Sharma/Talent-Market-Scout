import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from scout import cli, config, llm
from scout.llm_cache import SQLiteCache
from scout.schemas import ParsedRequest


class GoogleQuota(Exception):
    """Stands in for RESOURCE_EXHAUSTED / HTTP 429."""


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.delenv("LLM_CACHE", raising=False)
    llm.reset_timings()


def install(monkeypatch, behaviours):
    """Replace init_chat_model. behaviours: model name -> list of outcomes (exception or result),
    consumed one per invoke, last one repeating. Returns the per-model call log."""
    calls = []

    class FakeModel:
        def __init__(self, name):
            self.name = name

        def with_structured_output(self, schema):
            def invoke(_):
                calls.append(self.name)
                queue = behaviours[self.name]
                item = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(item, Exception):
                    raise item
                return item
            return RunnableLambda(invoke)

    monkeypatch.setattr(llm, "init_chat_model", lambda name, **kw: FakeModel(name))
    return calls


OK = ParsedRequest(role="Nurse")
CHAIN = config.TIER_CHAIN["main"]


def test_chain_order_and_contents():
    assert [m.split(":")[1] for m in config.MODEL_CHAIN] == [
        "gemini-3.5-flash-lite", "gemini-3.7-flash", "gemini-3.6-flash", "openai/gpt-oss-120b"]
    assert config.TIER_CHAIN["cheap"] == config.TIER_CHAIN["main"] == config.MODEL_CHAIN  # same for now
    assert config.LLM_TIMEOUT_SECONDS == 20


def test_models_without_an_api_key_are_skipped(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    assert llm.available_models() == config.MODEL_CHAIN[:3]
    monkeypatch.delenv("GOOGLE_API_KEY")
    assert llm.available_models() == []
    with pytest.raises(RuntimeError, match="API key"):
        llm.structured(ParsedRequest)


def test_first_model_answers_and_is_recorded(monkeypatch):
    calls = install(monkeypatch, {n: [OK] for n in CHEAP_NAMES()})
    assert llm.run(ParsedRequest, [], node="intake", tier="cheap") == OK
    assert calls == ["google_genai:gemini-3.5-flash-lite"]
    assert llm.CALLS[0].model == "gemini-3.5-flash-lite" and llm.CALLS[0].ok


def CHEAP_NAMES():
    return config.MODEL_CHAIN


def test_quota_error_moves_on_immediately_without_retrying_the_same_model(monkeypatch):
    calls = install(monkeypatch, {
        "google_genai:gemini-3.5-flash-lite": [GoogleQuota("429 RESOURCE_EXHAUSTED")],
        "google_genai:gemini-3.7-flash": [GoogleQuota("429 RESOURCE_EXHAUSTED")],
        "google_genai:gemini-3.6-flash": [OK],
        "groq:openai/gpt-oss-120b": [OK],
    })
    assert llm.run(ParsedRequest, [], node="n") == OK
    assert calls == ["google_genai:gemini-3.5-flash-lite", "google_genai:gemini-3.7-flash",
                     "google_genai:gemini-3.6-flash"]  # each failing model tried exactly once
    assert llm.CALLS[0].model == "gemini-3.6-flash"


def test_falls_all_the_way_to_groq(monkeypatch):
    boom = GoogleQuota("429")
    calls = install(monkeypatch, {n: [boom] for n in config.MODEL_CHAIN[:3]} | {config.MODEL_CHAIN[3]: [OK]})
    llm.run(ParsedRequest, [], node="n")
    assert len(calls) == 4 and llm.CALLS[0].model == "openai/gpt-oss-120b"


def test_malformed_output_is_retried_once_on_the_same_model(monkeypatch):
    try:
        ParsedRequest.model_validate({"role": 5})
    except ValidationError as e:
        bad = e
    calls = install(monkeypatch, {n: [bad, OK] for n in config.MODEL_CHAIN})
    assert llm.run(ParsedRequest, [], node="n") == OK
    assert calls == ["google_genai:gemini-3.5-flash-lite"] * 2
    assert llm.CALLS[0].model == "gemini-3.5-flash-lite"


def test_all_models_failing_raises_and_records_the_failure(monkeypatch):
    install(monkeypatch, {n: [GoogleQuota("429")] for n in config.MODEL_CHAIN})
    with pytest.raises(GoogleQuota):
        llm.run(ParsedRequest, [], node="n")
    assert llm.CALLS[0].ok is False and llm.CALLS[0].model is None


def test_clients_are_built_with_timeout_and_no_client_retries(monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "init_chat_model", lambda name, **kw: seen.append((name, kw)) or _Passthrough())
    llm.structured(ParsedRequest)
    assert [n for n, _ in seen] == config.MODEL_CHAIN
    assert all(kw == {"timeout": 20, "max_retries": 0} for _, kw in seen)


class _Passthrough:
    def with_structured_output(self, schema):
        return RunnableLambda(lambda x: OK)


def test_models_summary_per_node(monkeypatch):
    install(monkeypatch, {n: [OK] for n in config.MODEL_CHAIN})
    llm.run(ParsedRequest, [], node="intake")
    llm.run(ParsedRequest, [], node="assess_clarity")
    llm.run(ParsedRequest, [], node="assess_clarity")
    assert llm.models_summary() == {"intake": "gemini-3.5-flash-lite x1", "assess_clarity": "gemini-3.5-flash-lite x2"}


def test_cli_timing_table_counts_calls_per_model():
    llm.CALLS[:] = [llm.CallTiming("intake", "cheap", 1.0, True, "gemini-3.5-flash-lite"),
                    llm.CallTiming("assess_clarity", "cheap", 2.0, True, "gemini-3.7-flash"),
                    llm.CallTiming("apply_answers", "cheap", 1.5, True, "gemini-3.5-flash-lite")]
    lines = []
    cli.print_timings(9.0, lines.append)
    text = "\n".join(lines)
    assert "gemini-3.5-flash-lite x2, gemini-3.7-flash x1" in text
    assert "Total: 3 calls, LLM time 4.5s, wall clock 9.0s" in text


# ---- dev cache

def test_sqlite_cache_round_trip_and_persistence(tmp_path):
    path = tmp_path / "c" / "llm.sqlite"
    gens = [ChatGeneration(message=AIMessage(content="hello"))]
    c = SQLiteCache(path)
    assert c.lookup("p", "m") is None
    c.update("p", "m", gens)
    assert c.lookup("p", "m")[0].message.content == "hello"
    assert c.lookup("p", "other-model") is None
    assert SQLiteCache(path).lookup("p", "m")[0].message.content == "hello"  # survives a new connection
    c.clear()
    assert c.lookup("p", "m") is None


def test_cache_is_only_enabled_with_the_env_flag(monkeypatch, tmp_path):
    from langchain_core.globals import get_llm_cache, set_llm_cache
    monkeypatch.setattr(llm, "_cache_enabled", False)
    monkeypatch.setattr(config, "LLM_CACHE_PATH", tmp_path / "llm.sqlite")
    set_llm_cache(None)
    llm._maybe_enable_cache()
    assert get_llm_cache() is None and not (tmp_path / "llm.sqlite").exists()
    monkeypatch.setenv("LLM_CACHE", "1")
    llm._maybe_enable_cache()
    assert isinstance(get_llm_cache(), SQLiteCache)
    set_llm_cache(None)


def test_cached_model_call_is_not_repeated(tmp_path):
    from langchain_core.globals import set_llm_cache
    set_llm_cache(SQLiteCache(tmp_path / "llm.sqlite"))
    try:
        m = FakeListChatModel(responses=["first", "second"])
        assert m.invoke("same prompt").content == "first"
        assert m.invoke("same prompt").content == "first"   # served from cache
        assert m.invoke("different prompt").content == "second"
    finally:
        set_llm_cache(None)

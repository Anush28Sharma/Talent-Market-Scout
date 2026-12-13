import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from scout import cli, config, llm
from scout.llm_cache import SQLiteCache
from scout.schemas import ParsedRequest


SLEEPS: list[float] = []
DAILY = "429 RESOURCE_EXHAUSTED: Generate content requests per day limit exceeded"


class GoogleQuota(Exception):
    """Stands in for RESOURCE_EXHAUSTED / HTTP 429."""


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    SLEEPS.clear()
    monkeypatch.setattr(llm, "_sleep", SLEEPS.append)      # backoff waits cost nothing in tests, and are recorded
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
        "gemini-3.5-flash-lite", "gemini-3.6-flash", "openai/gpt-oss-120b"]
    assert "gemini-3.7-flash" not in " ".join(config.MODEL_CHAIN)     # removed: 504 on structured output
    assert config.TIER_CHAIN["cheap"] == config.TIER_CHAIN["main"] == config.MODEL_CHAIN  # same for now
    assert config.LLM_TIMEOUT_SECONDS == 20


def test_models_without_an_api_key_are_skipped(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    assert llm.available_models() == config.MODEL_CHAIN[:2]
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
        "google_genai:gemini-3.5-flash-lite": [GoogleQuota(DAILY)],
        "google_genai:gemini-3.6-flash": [OK],
        "groq:openai/gpt-oss-120b": [OK],
    })
    assert llm.run(ParsedRequest, [], node="n") == OK
    assert calls == ["google_genai:gemini-3.5-flash-lite", "google_genai:gemini-3.6-flash"]   # failing model tried once
    assert llm.CALLS[0].model == "gemini-3.6-flash"


def test_falls_all_the_way_to_groq(monkeypatch):
    boom = GoogleQuota(DAILY)
    calls = install(monkeypatch, {n: [boom] for n in config.MODEL_CHAIN[:2]} | {config.MODEL_CHAIN[2]: [OK]})
    llm.run(ParsedRequest, [], node="n")
    assert len(calls) == 3 and llm.CALLS[0].model == "openai/gpt-oss-120b"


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
    install(monkeypatch, {n: [GoogleQuota(DAILY)] for n in config.MODEL_CHAIN})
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
                    llm.CallTiming("assess_clarity", "cheap", 2.0, True, "gemini-3.6-flash"),
                    llm.CallTiming("apply_answers", "cheap", 1.5, True, "gemini-3.5-flash-lite")]
    lines = []
    cli.print_timings(9.0, lines.append)
    text = "\n".join(lines)
    assert "gemini-3.5-flash-lite x2, gemini-3.6-flash x1" in text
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


# ---- fallback chain with real LangChain fake chat models (no network, no API keys used)

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.output_parsers import PydanticOutputParser


class QuotaError(Exception):
    pass


def _fake_chat(replies, *, fail_with=None, log=None, name=""):
    """A real chat model whose replies are scripted JSON strings (parsed by the real parser).
    If fail_with is set, every call raises it instead, like a provider returning 429."""

    class Fake(GenericFakeChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if log is not None:
                log.append(name)
            if fail_with is not None:
                raise fail_with
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        def with_structured_output(self, schema, **kwargs):
            return self | PydanticOutputParser(pydantic_object=schema)

    return Fake(messages=iter([AIMessage(content=r) for r in replies]))


def _install_chat_models(monkeypatch, models):
    monkeypatch.setattr(llm, "init_chat_model", lambda name, **kw: models[name])


GOOD_JSON = '{"role": "Nurse", "location": "Leeds"}'


def test_simulated_429_moves_to_the_next_model_with_real_chat_models(monkeypatch):
    log = []
    quota = QuotaError("429 RESOURCE_EXHAUSTED: free tier requests per day limit exceeded")
    models = {
        "google_genai:gemini-3.5-flash-lite": _fake_chat([], fail_with=quota, log=log, name="lite"),
        "google_genai:gemini-3.6-flash": _fake_chat([GOOD_JSON], log=log, name="flash36"),
        "groq:openai/gpt-oss-120b": _fake_chat([GOOD_JSON], log=log, name="groq"),
    }
    _install_chat_models(monkeypatch, models)

    result = llm.run(ParsedRequest, [("human", "Nurse, Leeds")], node="intake")

    assert result == ParsedRequest(role="Nurse", location="Leeds")   # parsed by the real parser
    assert log == ["lite", "flash36"]       # 429 model tried exactly once, next model answered, rest untouched
    assert llm.CALLS[0].model == "gemini-3.6-flash" and llm.CALLS[0].ok


def test_429_on_every_google_model_ends_at_groq(monkeypatch):
    log = []
    quota = QuotaError(DAILY)
    models = {n: _fake_chat([], fail_with=quota, log=log, name=n.split(":")[1]) for n in config.MODEL_CHAIN[:2]}
    models[config.MODEL_CHAIN[2]] = _fake_chat([GOOD_JSON], log=log, name="groq")
    _install_chat_models(monkeypatch, models)

    llm.run(ParsedRequest, [("human", "x")], node="n")

    assert log == ["gemini-3.5-flash-lite", "gemini-3.6-flash", "groq"]
    assert llm.CALLS[0].model == "openai/gpt-oss-120b"


def test_unparseable_reply_is_retried_on_the_same_model_not_the_next(monkeypatch):
    log = []
    models = {n: _fake_chat(["this is not json", GOOD_JSON], log=log, name=n.split(":")[1])
              for n in config.MODEL_CHAIN}
    _install_chat_models(monkeypatch, models)

    result = llm.run(ParsedRequest, [("human", "x")], node="n")

    assert result.role == "Nurse"
    assert log == ["gemini-3.5-flash-lite"] * 2          # same model, second attempt succeeded
    assert llm.CALLS[0].model == "gemini-3.5-flash-lite"


def test_missing_key_models_are_never_called_even_on_429(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    log = []
    quota = QuotaError(DAILY)
    models = {n: _fake_chat([], fail_with=quota, log=log, name=n.split(":")[1]) for n in config.MODEL_CHAIN}
    _install_chat_models(monkeypatch, models)

    with pytest.raises(QuotaError):
        llm.run(ParsedRequest, [("human", "x")], node="n")

    assert "openai/gpt-oss-120b" not in log and len(log) == 2   # Groq skipped: no key set
    assert llm.CALLS[0].ok is False


# ---- same-model backoff for 503 / per-minute 429 (3 s, then 8 s), then fall back


class Overloaded(Exception):
    pass


def test_a_503_is_retried_on_the_same_model_after_3_then_8_seconds(monkeypatch):
    calls = install(monkeypatch, {config.MODEL_CHAIN[0]: [Overloaded("503 UNAVAILABLE: high demand"), Overloaded("503 UNAVAILABLE"), OK],
                                  config.MODEL_CHAIN[1]: [OK], config.MODEL_CHAIN[2]: [OK]})
    assert llm.run(ParsedRequest, [], node="n") == OK
    assert calls == [config.MODEL_CHAIN[0]] * 3 and SLEEPS == [3, 8]                 # same model, waits 3 s then 8 s
    assert llm.CALLS[0].model == "gemini-3.5-flash-lite"


def test_after_two_retries_a_still_overloaded_model_is_given_up_on(monkeypatch):
    calls = install(monkeypatch, {config.MODEL_CHAIN[0]: [Overloaded("503 UNAVAILABLE")], config.MODEL_CHAIN[1]: [OK],
                                  config.MODEL_CHAIN[2]: [OK]})
    assert llm.run(ParsedRequest, [], node="n") == OK
    assert calls == [config.MODEL_CHAIN[0]] * 3 + [config.MODEL_CHAIN[1]] and SLEEPS == [3, 8]
    assert llm.CALLS[0].model == "gemini-3.6-flash"


def test_a_per_minute_429_is_retried_but_a_daily_quota_429_is_not(monkeypatch):
    calls = install(monkeypatch, {config.MODEL_CHAIN[0]: [Overloaded("429 RESOURCE_EXHAUSTED: rate limit, retry in 20s"), OK],
                                  config.MODEL_CHAIN[1]: [OK], config.MODEL_CHAIN[2]: [OK]})
    llm.run(ParsedRequest, [], node="n")
    assert calls == [config.MODEL_CHAIN[0]] * 2 and SLEEPS == [3]

    SLEEPS.clear()
    calls = install(monkeypatch, {config.MODEL_CHAIN[0]: [Overloaded(DAILY)], config.MODEL_CHAIN[1]: [OK], config.MODEL_CHAIN[2]: [OK]})
    llm.run(ParsedRequest, [], node="n")
    assert calls == [config.MODEL_CHAIN[0], config.MODEL_CHAIN[1]] and SLEEPS == []        # waiting cannot help: next model at once


@pytest.mark.parametrize("error,transient", [
    ("503 UNAVAILABLE. This model is currently experiencing high demand", True),
    ("Error 503: The model is overloaded", True), ("429 Too Many Requests: rate limit exceeded", True),
    ("429 RESOURCE_EXHAUSTED: Quota exceeded, GenerateRequestsPerDayPerProjectPerModel-FreeTier", False),
    ("429 RESOURCE_EXHAUSTED: requests per day limit exceeded", False),
    ("Daily limit reached", False), ("401 invalid api key", False), ("ValueError: bad schema", False),
    ("504 DEADLINE_EXCEEDED", False),
])
def test_which_errors_count_as_transient(error, transient):
    assert llm.is_transient(Exception(error)) is transient


def test_other_errors_do_not_wait_at_all(monkeypatch):
    calls = install(monkeypatch, {config.MODEL_CHAIN[0]: [RuntimeError("boom")], config.MODEL_CHAIN[1]: [OK], config.MODEL_CHAIN[2]: [OK]})
    llm.run(ParsedRequest, [], node="n")
    assert calls == [config.MODEL_CHAIN[0], config.MODEL_CHAIN[1]] and SLEEPS == []


def test_the_backoff_is_configured_as_3_then_8_seconds():
    assert config.LLM_TRANSIENT_BACKOFF_SECONDS == (3, 8)


def test_providers_filter_limits_a_call_to_one_provider(monkeypatch):
    assert llm.available_models("cheap", ("groq",)) == ["groq:openai/gpt-oss-120b"]
    assert llm.available_models("cheap", ("google_genai",)) == config.MODEL_CHAIN[:2]
    monkeypatch.delenv("GROQ_API_KEY")
    assert llm.available_models("cheap", ("groq",)) == []
    with pytest.raises(RuntimeError, match="No LLM API key"):
        llm.structured(ParsedRequest, providers=("groq",))

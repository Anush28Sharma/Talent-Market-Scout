import inspect
from collections import defaultdict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout import cli, config, llm
from scout.graph import build_graph
from scout.nodes import clarify
from scout.nodes.clarify import is_vague, normalise_answers, rule_issues
from scout.nodes.intake import intake
from scout.nodes.memory import load_prefs, save_prefs
from scout.routers import route_after_clarity
from scout.schemas import QA, ClarityAssessment, DefaultChoice, ParsedRequest


class FakeLLM:
    """Replaces llm.structured. Scripted responses per schema; the last one repeats."""

    def __init__(self):
        self.scripts = {}
        self.calls = defaultdict(list)  # schema -> [messages]

    def script(self, schema, *responses):
        self.scripts[schema] = list(responses)

    def __call__(self, schema, **_):
        fake = self

        class Runnable:
            def invoke(self, messages):
                fake.calls[schema].append(messages)
                queue = fake.scripts[schema]
                item = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(item, Exception):
                    raise item
                return item

        return Runnable()


@pytest.fixture
def fake(monkeypatch):
    f = FakeLLM()
    monkeypatch.setattr(llm, "structured", f)
    return f


def never_ask(_):
    raise AssertionError("graph paused but the test did not expect a pause")


ENGINEER_TEXAS = ParsedRequest(role="Engineer", location="Texas", country_code="us")
ASK = ClarityAssessment(
    is_clear=False, issues=["role ambiguous"],
    questions=["Which kind of engineer? (Software / Mechanical / Civil)"],
    default_if_unanswered=[DefaultChoice(field="role", value="Software Engineer")],
)


# ---------------------------------------------------------------- router

@pytest.mark.parametrize("clear,rounds,expected", [
    (True, 0, "plan_search"),
    (True, 5, "plan_search"),
    (False, 0, "ask_user"),
    (False, 1, "ask_user"),
    (False, config.MAX_CLARIFY_ROUNDS, "plan_search"),  # cap reached: defaults were applied
    (False, config.MAX_CLARIFY_ROUNDS + 1, "plan_search"),
])
def test_route_after_clarity(clear, rounds, expected):
    state = {"clarity": ClarityAssessment(is_clear=clear), "clarify_rounds": rounds}
    assert route_after_clarity(state) == expected


def test_route_after_clarity_defaults_to_zero_rounds():
    assert route_after_clarity({"clarity": ClarityAssessment(is_clear=False)}) == "ask_user"


# ---------------------------------------------------------------- rule checks

def codes(**kw):
    return [i.code for i in rule_issues(ParsedRequest(**kw))]


def test_rules_accept_a_specific_request():
    assert codes(role="Data Analyst", location="Bangalore", country_code="in") == []
    assert codes(role="Senior Software Engineer", location="Austin, Texas", country_code="us") == []


@pytest.mark.parametrize("role", ["Engineer", "manager", "Senior Engineer", "Lead Analyst"])
def test_generic_roles_are_flagged(role):
    assert "role_generic" in codes(role=role, location="Pune")


def test_missing_role_and_location_are_flagged():
    assert codes() == ["role_missing", "location_missing"]


def test_broad_and_multi_country_locations():
    assert "location_broad" in codes(role="Nurse", location="Texas")
    assert "location_broad" in codes(role="Nurse", location="India")
    assert "location_multi" in codes(role="Nurse", location="Hyderabad")
    assert codes(role="Nurse", location="Hyderabad, India") == []  # user disambiguated


def test_unsupported_country_is_flagged():
    issues = rule_issues(ParsedRequest(role="Nurse", location="Dubai", country_code="ae"))
    assert [i.code for i in issues] == ["country_unsupported"]
    assert "supported market" in issues[0].question


# ---------------------------------------------------------------- helpers

def test_normalise_answers_accepts_list_dict_and_str():
    qs = ["a?", "b?"]
    assert normalise_answers(["x", "y"], qs) == ["x", "y"]
    assert normalise_answers(["x"], qs) == ["x", ""]
    assert normalise_answers(["x", "y", "z"], qs) == ["x", "y"]
    assert normalise_answers({"b?": "y"}, qs) == ["", "y"]
    assert normalise_answers("only", qs) == ["only", ""]
    assert normalise_answers(None, qs) == ["", ""]


@pytest.mark.parametrize("a,vague", [("idk", True), ("I don't know", True), ("Not sure!", True),
                                      ("", True), ("Mechanical Engineer", False), ("Austin", False)])
def test_is_vague(a, vague):
    assert is_vague(a) is vague


def test_ask_user_contains_only_interrupt():
    src = inspect.getsource(clarify.ask_user)
    assert "llm" not in src and "adzuna" not in src and "try" not in src
    assert src.count("interrupt(") == 1


# ---------------------------------------------------------------- graph flows

def test_clear_request_runs_without_a_pause(fake):
    fake.script(ParsedRequest, ParsedRequest(role="Data Analyst", location="Bangalore", country_code="in"))
    fake.script(ClarityAssessment, ClarityAssessment(is_clear=True))
    nodes = []
    state = cli.run(build_graph(), "Data Analyst, Bangalore", ask=never_ask, out=nodes.append)
    assert [n for n in nodes if n.startswith("[node]")] == [
        "[node] load_prefs", "[node] intake", "[node] assess_clarity", "[node] done_clarify"]
    assert state["request"].role == "Data Analyst" and state.get("clarify_rounds", 0) == 0


def test_pause_and_resume_on_the_same_thread(fake):
    fake.script(ParsedRequest, ENGINEER_TEXAS)  # intake call
    fake.script(ClarityAssessment, ASK, ClarityAssessment(is_clear=True))
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "t1"}}

    first = graph.invoke({"raw_request": "Engineer, Texas", "user_id": "u"}, cfg)
    payload = first["__interrupt__"][0].value
    assert payload == {"type": "clarify", "questions": ASK.questions}
    assert graph.get_state(cfg).next == ("ask_user",)
    assert len(fake.calls[ClarityAssessment]) == 1  # ask_user itself made no LLM call

    # the answer merge returns the updated request
    fake.script(ParsedRequest, ParsedRequest(role="Mechanical Engineer", location="Austin", country_code="us"))
    out = graph.invoke(Command(resume=["Mechanical, in Austin"]), cfg)

    assert "__interrupt__" not in out
    assert out["request"].role == "Mechanical Engineer" and out["request"].location == "Austin"
    assert out["clarify_rounds"] == 1
    assert [(x.q, x.a) for x in out["qa_log"]] == [(ASK.questions[0], "Mechanical, in Austin")]
    # intake ran once only (call 1); resume did not redo earlier nodes. 2nd ParsedRequest call = apply_answers.
    assert len(fake.calls[ParsedRequest]) == 2
    assert len(fake.calls[ClarityAssessment]) == 2


def test_a_different_thread_does_not_resume_the_paused_one(fake):
    fake.script(ParsedRequest, ENGINEER_TEXAS)
    fake.script(ClarityAssessment, ASK)
    graph = build_graph()
    graph.invoke({"raw_request": "Engineer, Texas"}, {"configurable": {"thread_id": "a"}})
    assert graph.get_state({"configurable": {"thread_id": "a"}}).next == ("ask_user",)
    assert graph.get_state({"configurable": {"thread_id": "b"}}).next == ()


def test_vague_answers_ask_again_then_apply_defaults(fake):
    fake.script(ParsedRequest, ENGINEER_TEXAS)
    sharper = ClarityAssessment(
        is_clear=False, questions=["Pick one: Software Engineer, Mechanical Engineer, Civil Engineer?"],
        default_if_unanswered=[DefaultChoice(field="role", value="Software Engineer")])
    fake.script(ClarityAssessment, ASK, sharper, sharper)
    pauses, prompts_seen = [], []

    def ask(prompt):
        pauses.append(prompt)
        return "idk"

    state = cli.run(build_graph(), "Engineer, Texas", ask=ask, out=prompts_seen.append)

    assert len(pauses) == 2                       # asked twice, never a third time
    assert state["clarify_rounds"] == 2
    assert len(fake.calls[ClarityAssessment]) == 3  # 3rd call applies the defaults
    assert len(fake.calls[ParsedRequest]) == 1    # only intake: vague answers never reach the LLM merge
    assert state["request"].role == "Software Engineer"
    assert any("Assumed role 'Software Engineer'" in a for a in state["assumptions"])
    assert any("covers all of Texas" in a for a in state["assumptions"])  # broad location logged too


def test_a_location_default_replaces_the_search_all_of_region_note(fake):
    fake.script(ParsedRequest, ENGINEER_TEXAS)
    with_loc = ClarityAssessment(is_clear=False, questions=["Which city?"], default_if_unanswered=[
        DefaultChoice(field="role", value="Software Engineer"), DefaultChoice(field="location", value="Austin, TX")])
    fake.script(ClarityAssessment, with_loc)
    state = cli.run(build_graph(), "Engineer, Texas", ask=lambda _: "idk", out=lambda *_: None)
    assert state["request"].location == "Austin, TX"
    assert not any("covers all of" in a for a in state["assumptions"])  # would contradict the default


def test_only_non_vague_answers_reach_the_merge(fake):
    two_q = ClarityAssessment(is_clear=False, questions=["Which role?", "Which city?"])
    fake.script(ClarityAssessment, two_q, ClarityAssessment(is_clear=True))
    fake.script(ParsedRequest,
                ParsedRequest(role="Mechanical Engineer", location="Texas", country_code="us"),   # intake
                ParsedRequest(role="Mechanical Engineer", location="Austin", country_code="us"))  # merge
    answers = iter(["idk", "Austin"])
    cli.run(build_graph(), "Engineer, Texas", ask=lambda _: next(answers), out=lambda *_: None)
    merge_prompt = fake.calls[ParsedRequest][1][1][1]  # 2nd call, human message text
    assert "Which city?" in merge_prompt and "Which role?" not in merge_prompt


def test_unsupported_country_skips_llm_judgement_and_logs_assumption(fake):
    fake.script(ParsedRequest, ParsedRequest(role="Nurse", location="Dubai", country_code="ae"))
    fake.script(ClarityAssessment, ClarityAssessment(is_clear=True))  # must not be consulted
    questions = []
    state = cli.run(build_graph(), "Nurse, Dubai", ask=lambda _: "idk", out=questions.append)
    assert fake.calls[ClarityAssessment] == []
    assert any("supported market" in q for q in questions)
    assert any("not supported by Adzuna" in a for a in state["assumptions"])


def test_llm_outage_degrades_to_rules_instead_of_crashing(fake):
    boom = RuntimeError("down")
    fake.script(ParsedRequest, boom)
    fake.script(ClarityAssessment, boom)
    state = cli.run(build_graph(), "Engineer, Texas", ask=lambda _: "idk", out=lambda *_: None)
    assert state["request"].role == "Software Engineer"  # rule default after two vague rounds
    assert any("LLM failed at intake" in a for a in state["assumptions"])


# ---------------------------------------------------------------- memory + intake

class FakeRuntime:
    def __init__(self, store):
        self.store = store


def test_prefs_are_noops_without_a_store():
    assert load_prefs({"user_id": "u"}, FakeRuntime(None)) == {"prefs": {}}
    assert save_prefs({"request": ParsedRequest(currency="USD")}, FakeRuntime(None)) == {}


def test_prefs_round_trip_through_the_store():
    store = InMemoryStore()
    save_prefs({"user_id": "u", "request": ParsedRequest(currency="USD", pay_period="monthly")}, FakeRuntime(store))
    assert load_prefs({"user_id": "u"}, FakeRuntime(store)) == {"prefs": {"currency": "USD", "pay_period": "monthly"}}
    assert load_prefs({"user_id": "other"}, FakeRuntime(store)) == {"prefs": {}}


def test_prefs_are_not_saved_when_nothing_was_chosen():
    store = InMemoryStore()
    save_prefs({"user_id": "u", "request": ParsedRequest(role="x")}, FakeRuntime(store))
    assert store.get(("users", "u"), "prefs") is None


def test_intake_fills_gaps_from_prefs_and_normalises_country(fake):
    fake.script(ParsedRequest, ParsedRequest(role="Nurse", location="Leeds", country_code=" GB "))
    out = intake({"raw_request": "Nurse, Leeds", "prefs": {"currency": "USD"}})
    assert out["request"].currency == "USD" and out["request"].country_code == "gb"
    assert any("saved preference" in a for a in out["assumptions"])


def test_intake_never_overrides_what_the_user_said(fake):
    fake.script(ParsedRequest, ParsedRequest(role="Nurse", location="Leeds", currency="GBP"))
    out = intake({"raw_request": "Nurse, Leeds in GBP", "prefs": {"currency": "USD"}})
    assert out["request"].currency == "GBP" and out["assumptions"] == []


def test_intake_resolves_country_names(fake):
    fake.script(ParsedRequest, ParsedRequest(role="Nurse", location="India"))
    assert intake({"raw_request": "Nurse, India"})["request"].country_code == "in"


def test_graph_uses_the_store_for_prefs(fake):
    store = InMemoryStore()
    store.put(("users", "u1"), "prefs", {"currency": "USD"})
    fake.script(ParsedRequest, ParsedRequest(role="Data Analyst", location="Pune", country_code="in"))
    fake.script(ClarityAssessment, ClarityAssessment(is_clear=True))
    state = cli.run(build_graph(InMemorySaver(), store), "Data Analyst, Pune", user_id="u1",
                    ask=never_ask, out=lambda *_: None)
    assert state["request"].currency == "USD"


def test_llm_clients_have_a_timeout_and_tiers_fall_back_to_each_other(monkeypatch):
    seen = []

    class Dummy:
        def with_structured_output(self, schema):
            return self
        def with_retry(self, **_):
            return self
        def with_fallbacks(self, _):
            return self

    monkeypatch.setattr(llm, "init_chat_model", lambda name, **kw: seen.append((name, kw)) or Dummy())
    llm.structured(ParsedRequest, tier="cheap")
    llm.structured(ParsedRequest, tier="main")
    assert [n for n, _ in seen] == [config.CHEAP_MODEL, config.MAIN_MODEL, config.MAIN_MODEL, config.CHEAP_MODEL]
    assert all(kw["timeout"] == config.LLM_TIMEOUT_SECONDS == 20 and kw["max_retries"] == 0 for _, kw in seen)


def test_run_records_timing_for_ok_and_failed_calls(fake):
    llm.reset_timings()
    fake.script(ParsedRequest, ParsedRequest(role="x"), RuntimeError("boom"))
    llm.run(ParsedRequest, [], node="a", tier="cheap")
    with pytest.raises(RuntimeError):
        llm.run(ParsedRequest, [], node="b", tier="main")
    assert [(c.node, c.tier, c.ok) for c in llm.CALLS] == [("a", "cheap", True), ("b", "main", False)]
    assert all(c.seconds >= 0 for c in llm.CALLS)


def test_nodes_use_the_cheap_tier(monkeypatch):
    tiers = {}
    monkeypatch.setattr(llm, "run", lambda schema, messages, *, node, tier="main":
                        tiers.setdefault(node, tier) and (_ for _ in ()).throw(RuntimeError("stop")))
    intake({"raw_request": "A, B"})
    clarify.assess_clarity({"request": ParsedRequest(role="Nurse", location="Leeds", country_code="gb")})
    clarify.apply_answers({"request": ParsedRequest(), "clarity": ClarityAssessment(is_clear=False, questions=["q"]),
                           "qa_log": [QA(q="q", a="Austin")]})
    assert tiers == {"intake": "cheap", "assess_clarity": "cheap", "apply_answers": "cheap"}

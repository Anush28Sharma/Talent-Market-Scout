"""Whole-graph runs from the clarify loop through fetching postings. Fake LLM + offline Adzuna only."""
import json

import httpx
import pytest
from langchain_core.messages import ToolMessage

from tests.conftest import DONE, ai_calls, only_titles_containing, tool_call
from scout import adzuna, cli
from scout.graph import build_graph
from scout.nodes.plan import _clean_plan
from scout.processing.dedupe import dedupe
from scout.schemas import ClarityAssessment, ExtractionBatch, ParsedRequest, SearchPlan

TAIL = ["compute_stats", "decide_outlook", "write_brief", "validate_brief", "render", "save_prefs"]
BLR_REQ = ParsedRequest(role="Data Analyst", location="Bangalore", country_code="in")
BLR_PLAN = SearchPlan(title_variants=["Data Analyst", "Business Data Analyst"], location="Bangalore", country_code="in")
RUST_REQ = ParsedRequest(role="Rust Developer", location="Pune", country_code="in")
RUST_PLAN = SearchPlan(title_variants=["Rust Developer", "Rust Engineer"], location="Pune", country_code="in")


def clear(fake, req, plan):
    fake.script(ParsedRequest, req)
    fake.script(ClarityAssessment, ClarityAssessment(is_clear=True))
    fake.script(SearchPlan, plan)


def go(text="x", **kw):
    out: list[str] = []
    state = cli.run(build_graph(), text, out=out.append, **kw)
    return state, [line[7:] for line in out if line.startswith("[node] ")], out


def never_ask(prompt):
    raise AssertionError(f"unexpected pause: {prompt!r}")


# ---------------------------------------------------------------- Bangalore: no pause

def test_bangalore_runs_without_any_pause_and_counts_add_up(fake, offline_adzuna):
    clear(fake, BLR_REQ, BLR_PLAN)
    offline_adzuna.seed("bangalore_data_analyst", "data analyst", "Bangalore")
    offline_adzuna.seed("bangalore_data_analyst", "business data analyst", "Bangalore")
    offline_adzuna.seed("bangalore_data_analyst", "data analyst", "", days=60)
    fake.script_agent(
        ai_calls(tool_call("data analyst", "Bangalore")), DONE,                 # round 1
        ai_calls(tool_call("business data analyst", "Bangalore")), DONE,        # round 2 (broadened)
        ai_calls(tool_call("data analyst", "", days=60)), DONE,                 # round 3 (wider)
    )

    state, nodes, _ = go("Data Analyst, Bangalore", auto_approve=True, ask=never_ask)

    assert "ask_user" not in nodes and "review_plan" not in nodes
    assert nodes.count("tools") == 3 and nodes.count("broaden") == 2 and nodes[-6:] == TAIL
    assert "extract_batch" in nodes and nodes.index("extract_batch") < nodes.index("merge_skills") < nodes.index("compute_stats")
    s = state["stats"]
    assert (s.n_fetched, s.n_deduped, s.n_relevant) == (150, 47, 21)   # 3 identical pages collapse by dedupe
    assert (s.n_title_keep, s.n_title_uncertain, s.n_dropped_title) == (15, 6, 26)   # keep / uncertain (model decides) / drop
    assert s.market_count == 201 and s.pay_disclosed == 1 and s.pay_predicted_excluded == 0
    assert state["search_round"] == 2 and len(state["searches_run"]) == 3 and state["api_errors"] == []
    assert "fetched 150, after dedupe 47, relevant by title 21" in state["brief_markdown"]
    assert len(fake.agent_calls) == 6


def test_enough_postings_skips_broadening(fake, offline_adzuna):
    clear(fake, BLR_REQ, BLR_PLAN)
    rows = [{"id": str(i), "title": "Data Analyst", "company": {"display_name": f"Co{i}"},
             "location": {"display_name": "Bangalore"}, "created": "2026-12-01T00:00:00Z",
             "description": "SQL", "redirect_url": "u"} for i in range(50)]
    offline_adzuna.seed_data({"count": 400, "results": rows}, "data analyst", "Bangalore")
    fake.script_agent(ai_calls(tool_call("data analyst", "Bangalore")), DONE)

    state, nodes, _ = go(auto_approve=True, ask=never_ask)

    assert "broaden" not in nodes and state["search_round"] == 0
    assert state["stats"].n_relevant == 50 and state["market_count"] == 400


# ---------------------------------------------------------------- Texas: clarify pause -> plan review -> fetch

TEXAS_PLAN = SearchPlan(title_variants=["Software Engineer", "Software Developer"], location="Austin", country_code="us")


def texas_setup(fake, offline_adzuna):
    fake.script(ParsedRequest, ParsedRequest(role="Engineer", location="Texas", country_code="us"),
                ParsedRequest(role="Software Engineer", location="Austin", country_code="us"))  # intake, then merge
    fake.script(ClarityAssessment,
                ClarityAssessment(is_clear=False, questions=["Which engineer?", "Which city?"]),
                ClarityAssessment(is_clear=True))
    fake.script(SearchPlan, TEXAS_PLAN)
    for what, where, days in [("software engineer", "Austin", 30), ("Software Developer", "Austin", 30),
                              ("Software Engineer", "", 60)]:  # the last two are the ladder's queries
        offline_adzuna.seed("austin_software_engineer", what, where, country="us", days=days)
    fake.script_agent(ai_calls(tool_call("software engineer", "Austin", "us")), DONE)


def test_texas_clarify_pause_then_plan_review_then_fetch(fake, offline_adzuna):
    texas_setup(fake, offline_adzuna)
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return "" if "Press Enter" in prompt else ["Software Engineer", "Austin"][len(asked) - 1]

    state, nodes, out = go("Engineer, Texas", ask=ask)

    assert len(asked) == 3                                           # 2 clarify answers, then the plan prompt
    i = nodes.index
    assert i("assess_clarity") < i("ask_user") < i("apply_answers") < i("plan_search") < i("review_plan") < i("search_agent")
    assert any("Search plan:" in line for line in out) and any('"Software Developer"' in line for line in out)
    assert state["clarify_rounds"] == 1 and state["plan_approved"] is True
    assert state["request"].role == "Software Engineer" and state["request"].location == "Austin"
    # 36 of 47 unique postings are software-engineering titles (29 keep, 7 uncertain): Java/Salesforce developers included,
    # so 36 >= 30 and the search does not need to broaden at all
    assert state["stats"].n_fetched == 50 and state["stats"].n_relevant == 36 and "broaden" not in nodes
    assert state["stats"].pay_disclosed == 14 and state["stats"].pay_predicted_excluded == 22   # predicted never counted as stated
    assert state["api_errors"] == [] and state["search_round"] == 0


def test_auto_approve_skips_the_plan_review(fake, offline_adzuna):
    texas_setup(fake, offline_adzuna)
    asked = []
    state, nodes, _ = go("Engineer, Texas", auto_approve=True,
                         ask=lambda p: asked.append(p) or ["Software Engineer", "Austin"][len(asked) - 1])
    assert "review_plan" not in nodes and len(asked) == 2 and state["plan_approved"] is True


def test_edited_plan_is_used_by_the_search_agent(fake, offline_adzuna):
    clear(fake, BLR_REQ, BLR_PLAN)
    edited = BLR_PLAN.model_copy(update={"max_days_old": 14})
    offline_adzuna.seed("bangalore_data_analyst", "data analyst", "Bangalore", days=14)
    fake.script_agent(ai_calls(tool_call("data analyst", "Bangalore", days=14)), DONE)

    state, nodes, _ = go(ask=lambda p: json.dumps(edited.model_dump()))

    assert state["plan"].max_days_old == 14 and "Search plan was edited by the user" in state["assumptions"]
    assert '"max_days_old":14' in fake.agent_calls[0][0].content          # the agent's system prompt carries the edit
    assert state["searches_run"][0].max_days_old == 14 and state["searches_run"][0].error is None


@pytest.mark.parametrize("bad", ['{"title_variants": []}', "not json at all", '{"plan": 1}'])
def test_invalid_plan_edit_keeps_the_original_and_logs_it(fake, offline_adzuna, bad):
    clear(fake, BLR_REQ, BLR_PLAN)
    offline_adzuna.seed("bangalore_data_analyst", "data analyst", "Bangalore")
    fake.script_agent(ai_calls(tool_call("data analyst", "Bangalore")), DONE)

    state, _, _ = go(ask=lambda p: bad)

    assert state["plan"] == _clean_plan(BLR_PLAN, BLR_REQ)                  # the original (with the default exclusions), unchanged by the bad edit
    assert any("invalid" in a and "original plan was used" in a for a in state["assumptions"])
    assert state["plan_approved"] is True


# ---------------------------------------------------------------- niche role and empty results

def test_niche_role_broadens_twice_then_continues(fake, offline_adzuna):
    clear(fake, RUST_REQ, RUST_PLAN)
    offline_adzuna.seed("niche_rust_pune", "rust developer", "Pune")
    offline_adzuna.seed("niche_rust_pune", "rust engineer", "Pune")
    offline_adzuna.seed("niche_rust_pune", "rust developer", "", days=60)
    fake.script_agent(ai_calls(tool_call("rust developer", "Pune")), DONE,
                      ai_calls(tool_call("rust engineer", "Pune")), DONE,
                      ai_calls(tool_call("rust developer", "", days=60)), DONE)
    fake.script(ExtractionBatch, only_titles_containing("rust"))           # a strict model: only Rust titles are relevant

    state, nodes, _ = go(auto_approve=True, ask=never_ask)

    assert nodes.count("broaden") == 2 and state["search_round"] == 2     # capped at MAX_BROADEN_RETRIES
    assert nodes[-6:] == TAIL                                             # then carries on with what it has
    s = state["stats"]
    assert (s.n_fetched, s.n_deduped, s.n_relevant, s.n_analysed, s.market_count) == (9, 3, 3, 1, 3)
    assert (s.n_title_keep, s.n_title_uncertain, s.n_dropped_llm) == (0, 3, 2)   # all three were uncertain; the model kept one
    assert [p.title for p in state["postings"]][0] == "Rust Engineer - SWF - OT"
    assert sorted(e.posting_id for e in state["extractions"] if e.is_relevant) == [p.id for p in state["postings"] if "Rust" in p.title]


def test_zero_postings_path_ends_with_a_valid_stub_brief(fake, offline_adzuna):
    clear(fake, ParsedRequest(role="Quantum Computing Researcher", location="Pune", country_code="in"),
          SearchPlan(title_variants=["Quantum Computing Researcher"], location="Pune", country_code="in"))
    for what, where, days in [("quantum computing researcher", "Pune", 30), ("quantum computing researcher", "", 60)]:
        offline_adzuna.seed("empty_quantum_pune", what, where, days=days)
    fake.script_agent(ai_calls(tool_call("quantum computing researcher", "Pune")), DONE,
                      DONE,                                                       # round 2: agent makes no call -> ladder
                      ai_calls(tool_call("quantum computing researcher", "", days=60)), DONE)

    state, nodes, _ = go(auto_approve=True, ask=never_ask)

    s = state["stats"]
    assert (s.n_fetched, s.n_deduped, s.n_relevant, s.pay_disclosed) == (0, 0, 0, 0)
    assert s.market_count is None and state["postings"] == []
    assert nodes.count("broaden") == 2 and nodes[-1] == "save_prefs"
    assert "extract_batch" not in nodes                  # nothing to extract: straight to stats
    assert "relevant by title 0" in state["brief_markdown"]


# ---------------------------------------------------------------- the agent's tool loop

def test_agent_that_never_calls_a_tool_is_covered_by_the_fallback_ladder(fake, offline_adzuna):
    plan = RUST_PLAN.model_copy(update={"exclusions": ["intern"]})
    clear(fake, RUST_REQ, plan)
    for what, where, days in [("Rust Developer", "Pune", 30), ("Rust Engineer", "Pune", 30), ("Rust Developer", "", 60)]:
        offline_adzuna.seed("niche_rust_pune", what, where, days=days, what_exclude="intern")
    fake.script_agent(DONE)                                                    # never calls a tool

    state, _, _ = go(auto_approve=True, ask=never_ask)

    notes = state["assumptions"]
    assert any("made no tool call" in a for a in notes)
    assert any("added title variants ['Rust Engineer']" in a for a in notes)
    assert any("searched all of 'in' for 60 days" in a for a in notes)
    assert [r.where for r in state["searches_run"]] == ["Pune", "Pune", ""] and state["api_errors"] == []
    assert len(fake.agent_calls) == 6                  # per round: the agent declines, the ladder searches, the agent looks again


def test_quota_guard_trims_calls_and_skips_the_pointless_llm_turn(fake, offline_adzuna):
    clear(fake, BLR_REQ, BLR_PLAN)
    fake.script_agent(ai_calls(tool_call("a", "x"), tool_call("b", "x"), tool_call("c", "x")), DONE)

    state, nodes, _ = go(auto_approve=True, ask=never_ask)

    queries = [r.query for r in state["searches_run"][:2]]
    assert queries == ["a", "b"] and "c" not in [r.query for r in state["searches_run"]]   # 3rd call over the cap of 2
    assert nodes[nodes.index("tools") + 1:nodes.index("tools") + 3] == ["count_tool_calls", "collect"]  # no 2nd agent turn


def test_agent_repeating_a_query_is_not_allowed_to_rerun_it(fake, offline_adzuna):
    clear(fake, BLR_REQ, BLR_PLAN)
    offline_adzuna.seed("bangalore_data_analyst", "data analyst", "Bangalore")
    fake.script_agent(lambda msgs: ai_calls(tool_call("data analyst", "Bangalore")))   # always the same query

    state, _, _ = go(auto_approve=True, ask=never_ask)

    keys = [(r.query, r.where, r.max_days_old) for r in state["searches_run"]]
    assert keys.count(("data analyst", "Bangalore", 30)) == 1            # the repeat was dropped
    assert len(keys) >= 2                                                 # the ladder supplied new queries instead


# ---------------------------------------------------------------- tool failures never stop the run

def _api_env(monkeypatch, handler):
    monkeypatch.setenv("ADZUNA_OFFLINE", "0")
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    monkeypatch.setattr(adzuna, "_TRANSPORT", httpx.MockTransport(handler))
    monkeypatch.setattr(adzuna, "_sleep", lambda s: None)


def test_simulated_429_becomes_a_tool_message_and_the_run_continues(fake, offline_adzuna, monkeypatch):
    hits = []
    _api_env(monkeypatch, lambda req: hits.append(req) or httpx.Response(429, json={}))
    clear(fake, BLR_REQ, BLR_PLAN)
    fake.script_agent(ai_calls(tool_call("data analyst", "Bangalore")), DONE)

    state, nodes, _ = go(auto_approve=True, ask=never_ask)

    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs and tool_msgs[0].content.startswith("ERROR: rate_limited")   # the model sees a message, not a crash
    assert state["searches_run"][0].error.startswith("rate_limited")
    assert state["api_errors"] and "rate_limited" in state["api_errors"][0]
    assert len(hits) >= 3                                                          # tenacity retried before giving up
    assert nodes[-1] == "save_prefs" and "API errors" in state["brief_markdown"]


def test_unexpected_tool_exception_is_handled_by_the_tool_node(fake, offline_adzuna, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(adzuna, "search", boom)
    clear(fake, BLR_REQ, BLR_PLAN)
    fake.script_agent(ai_calls(tool_call("data analyst", "Bangalore")), DONE)

    state, nodes, _ = go(auto_approve=True, ask=never_ask)

    first = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert first.status == "error" and "boom" in first.content
    assert state["searches_run"][0].error and nodes[-1] == "save_prefs"


def test_api_failure_in_one_round_does_not_lose_postings_from_another(fake, offline_adzuna, monkeypatch):
    offline_adzuna.seed("bangalore_data_analyst", "data analyst", "Bangalore")        # round 1 works from cache
    _api_env(monkeypatch, lambda req: httpx.Response(500, json={}))                   # later live calls fail
    monkeypatch.setenv("ADZUNA_OFFLINE", "0")
    clear(fake, BLR_REQ, BLR_PLAN)
    fake.script_agent(ai_calls(tool_call("data analyst", "Bangalore")), DONE,
                      ai_calls(tool_call("business data analyst", "Bangalore")), DONE)

    state, _, _ = go(auto_approve=True, ask=never_ask)

    assert state["stats"].n_relevant == 21 and len(state["api_errors"]) >= 1
    assert state["searches_run"][0].error is None and state["searches_run"][1].error is not None


def test_searches_are_recorded_once_even_though_collect_runs_every_round(fake, offline_adzuna):
    clear(fake, BLR_REQ, BLR_PLAN)
    offline_adzuna.seed("bangalore_data_analyst", "data analyst", "Bangalore")
    fake.script_agent(ai_calls(tool_call("data analyst", "Bangalore")), DONE)
    state, nodes, _ = go(auto_approve=True, ask=never_ask)
    assert nodes.count("collect") == 3
    assert len([r for r in state["searches_run"] if r.query == "data analyst" and r.where == "Bangalore"]) == 1
    assert len(state["searches_run"]) == len(state["api_errors"]) + sum(1 for r in state["searches_run"] if not r.error)


def test_dedupe_helper_agrees_with_the_graph_on_the_fixture():
    from tests.conftest import FIXTURES
    rows = json.loads((FIXTURES / "bangalore_data_analyst.json").read_text(encoding="utf-8"))["results"]
    assert len(dedupe([adzuna.to_posting(r) for r in rows]).postings) == 47

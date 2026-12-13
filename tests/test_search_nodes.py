import inspect

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from scout import config
from scout.nodes import plan as plan_mod
from scout.nodes.plan import _clean_plan, default_plan, plan_search, resolve_plan_review, review_plan
from scout.nodes.search import broaden, collect, count_tool_calls, ladder_calls, query_key
from langgraph.types import Send

from scout.routers import (
    route_after_agent, route_after_collect, route_after_plan, route_after_tools, route_after_validate,
)
from scout.schemas import ParsedRequest, Posting, SearchPlan, SearchRecord
from tests.conftest import tool_call

PLAN = SearchPlan(title_variants=["Data Analyst", "Business Analyst"], location="Pune", country_code="in")


def posting(i, title="Data Analyst", company=None, **kw):
    return Posting(id=str(i), title=title, company=company or f"Co{i}", location="Pune", **kw)


def tool_msg(call, postings=(), count=0, error=None, with_artifact=True):
    art = {"postings": list(postings), "count": count, "query": call["args"], "error": error} if with_artifact else None
    return ToolMessage(content="summary" if not error else f"ERROR: {error}", tool_call_id=call["id"], artifact=art)


# ---------------------------------------------------------------- routers: every branch

def test_route_after_plan():
    assert route_after_plan({"auto_approve": True}) == "search_agent"
    assert route_after_plan({"auto_approve": False}) == "review_plan"
    assert route_after_plan({}) == "review_plan"


@pytest.mark.parametrize("used,has_calls,expected", [
    (0, True, "tools"), (1, True, "tools"),
    (config.MAX_TOOL_CALLS_PER_ROUND, True, "collect"),   # quota used up
    (0, False, "collect"), (1, False, "collect"),          # agent finished
])
def test_route_after_agent(used, has_calls, expected):
    msg = AIMessage(content="", tool_calls=[tool_call("a", "b")] if has_calls else [])
    assert route_after_agent({"messages": [msg], "tool_calls_this_round": used}) == expected


def test_route_after_agent_ignores_a_non_ai_last_message():
    assert route_after_agent({"messages": [HumanMessage("hi")]}) == "collect"


@pytest.mark.parametrize("used,expected", [(0, "search_agent"), (1, "search_agent"),
                                           (config.MAX_TOOL_CALLS_PER_ROUND, "collect")])
def test_route_after_tools(used, expected):
    assert route_after_tools({"tool_calls_this_round": used}) == expected


@pytest.mark.parametrize("n,rnd", [
    (0, 0), (5, 1), (config.MIN_RELEVANT_POSTINGS - 1, 0),
])
def test_route_after_collect_broadens_while_retries_remain(n, rnd):
    assert route_after_collect({"postings": [object()] * n, "search_round": rnd}) == "broaden"


def test_route_after_collect_with_no_postings_after_the_retries_goes_straight_to_stats():
    state = {"postings": [], "search_round": config.MAX_BROADEN_RETRIES}
    assert route_after_collect(state) == "compute_stats"          # a Send with an empty list would stall the graph


@pytest.mark.parametrize("n,rnd,sizes", [
    (5, config.MAX_BROADEN_RETRIES, [5]),                         # retries used up: carry on with what we have
    (config.MIN_RELEVANT_POSTINGS, 0, [25, 5]),                   # enough; batches of 25
    (25, config.MAX_BROADEN_RETRIES, [25]),                       # fewer than 30 but retries used up: one batch
    (50, 0, [25, 25]),
    (51, 0, [25, 25, 1]),
    (120, 0, [25, 25, 25, 25, 20]),                               # five batches
    (500, 0, [25] * 20),
])
def test_route_after_collect_fans_out_one_send_per_batch(n, rnd, sizes):
    postings = [posting(i) for i in range(n)]
    out = route_after_collect({"postings": postings, "search_round": rnd, "request": ParsedRequest(role="Data Analyst")})
    assert all(isinstance(s, Send) and s.node == "extract_batch" for s in out)
    assert [len(s.arg["batch"]) for s in out] == sizes and all(s.arg["role"] == "Data Analyst" for s in out)
    assert [p.id for s in out for p in s.arg["batch"]] == [p.id for p in postings]   # order kept, nothing lost


def test_route_after_validate():
    assert route_after_validate({"brief": object()}) == "render"
    assert route_after_validate({}) == "write_brief"
    assert route_after_validate({"brief": None}) == "write_brief"


def test_config_limits_were_reduced_for_the_free_tier():
    assert config.MAX_TOOL_CALLS_PER_ROUND == 2 and config.BATCH_SIZE == 25 and config.MAX_BROADEN_RETRIES == 2


# ---------------------------------------------------------------- review_plan

def test_review_plan_contains_only_the_interrupt():
    src = inspect.getsource(review_plan)
    assert src.count("interrupt(") == 1 and "llm" not in src and "try" not in src and "except" not in src


def test_resolve_plain_approval_keeps_the_plan():
    out = resolve_plan_review(PLAN, {"approve": True})
    assert out == {"plan": PLAN, "plan_approved": True, "assumptions": []}


def test_resolve_valid_edit_replaces_the_plan_and_is_logged():
    edited = PLAN.model_copy(update={"max_days_old": 7, "country_code": "IN"})
    out = resolve_plan_review(PLAN, {"approve": True, "plan": edited.model_dump()})
    assert out["plan"].max_days_old == 7 and out["plan"].country_code == "in"
    assert out["assumptions"] == ["Search plan was edited by the user"]


def test_resolve_edit_given_as_a_json_string():
    out = resolve_plan_review(PLAN, {"approve": True, "plan": PLAN.model_copy(update={"target": 200}).model_dump_json()})
    assert out["plan"].target == 200


def test_an_edited_plan_cannot_ask_for_fewer_than_the_minimum_postings():
    out = resolve_plan_review(PLAN, {"approve": True, "plan": PLAN.model_copy(update={"target": 10}).model_dump()})
    assert out["plan"].target == 100


@pytest.mark.parametrize("bad", [
    {"title_variants": []},                        # violates min_length
    {"title_variants": ["x"], "location": 5},      # wrong type, missing field
    "not json",
    42,
])
def test_resolve_invalid_edit_keeps_the_original_and_logs_it(bad):
    out = resolve_plan_review(PLAN, {"approve": True, "plan": bad})
    assert out["plan"] == PLAN and out["plan_approved"] is True
    assert len(out["assumptions"]) == 1 and "invalid" in out["assumptions"][0]


def test_resolve_unapproved_without_edit_still_proceeds_and_says_so():
    out = resolve_plan_review(PLAN, {"approve": False})
    assert out["plan"] == PLAN and "not approved" in out["assumptions"][0]


@pytest.mark.parametrize("answer", [True, None, "yes", {}])
def test_resolve_non_dict_answers_count_as_approval(answer):
    assert resolve_plan_review(PLAN, answer)["plan"] == PLAN


# ---------------------------------------------------------------- plan_search

def test_clean_plan_puts_the_role_first_and_uses_the_requests_place():
    plan = SearchPlan(title_variants=["Business Analyst", "data analyst", "BI Analyst"], location="Bengaluru",
                      country_code="IN")
    req = ParsedRequest(role="Data Analyst", location="Bangalore", country_code="in")
    out = _clean_plan(plan, req)
    assert out.title_variants == ["Data Analyst", "Business Analyst", "BI Analyst"]   # no case-insensitive duplicate
    assert out.location == "Bangalore" and out.country_code == "in"


def test_clean_plan_keeps_at_most_four_variants():
    plan = SearchPlan(title_variants=["Alpha Role", "Beta Role", "Gamma Role", "Delta Role"], location="x", country_code="in")
    out = _clean_plan(plan, ParsedRequest(role="Role", location="x", country_code="in"))    # the role is prepended: 5 -> 4
    assert len(out.title_variants) == 4 and out.title_variants[0] == "Role"


def test_clean_plan_drops_abbreviations_but_keeps_the_role_itself():
    plan = SearchPlan(title_variants=["SWE", "Software Developer", "SDE", "Backend Engineer"], location="x", country_code="us")
    out = _clean_plan(plan, ParsedRequest(role="Software Engineer", location="x", country_code="us"))
    assert out.title_variants == ["Software Engineer", "Software Developer", "Backend Engineer"]
    keep = _clean_plan(SearchPlan(title_variants=["Nurse"], location="x", country_code="gb"),
                       ParsedRequest(role="Nurse", location="x", country_code="gb"))
    assert keep.title_variants == ["Nurse"]                  # a one-word role is not an abbreviation


def test_clean_plan_forces_the_target_into_the_allowed_range():
    base = dict(title_variants=["Nurse"], location="x", country_code="gb")
    req = ParsedRequest(role="Nurse", location="x", country_code="gb")
    assert _clean_plan(SearchPlan(**base, target=30), req).target == 100          # never below 100
    assert _clean_plan(SearchPlan(**base), req).target == 150                     # the default
    assert _clean_plan(SearchPlan(**base, target=900), req).target == 250         # Adzuna cap


def test_plan_search_falls_back_to_a_default_plan_when_the_llm_fails(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("all models failed")
    monkeypatch.setattr(plan_mod.llm, "run", boom)
    out = plan_search({"request": ParsedRequest(role="Nurse", location="Leeds", country_code="gb"), "auto_approve": True})
    assert out["plan"].title_variants == ["Nurse"] and out["plan"].country_code == "gb"
    assert "LLM failed at plan_search" in out["assumptions"][0] and out["plan_approved"] is True


def test_default_plan_without_a_role_uses_the_raw_text():
    assert default_plan(ParsedRequest(), "Welder, Leeds").title_variants == ["Welder"]


# ---------------------------------------------------------------- collect / count / broaden

def test_count_tool_calls_counts_only_the_latest_batch():
    c1, c2, c3 = tool_call("a", "x"), tool_call("b", "x"), tool_call("c", "x")
    msgs = [HumanMessage("go"), AIMessage(content="", tool_calls=[c1]), tool_msg(c1),
            AIMessage(content="", tool_calls=[c2, c3]), tool_msg(c2), tool_msg(c3)]
    assert count_tool_calls({"messages": msgs, "tool_calls_this_round": 1}) == {"tool_calls_this_round": 3}
    assert count_tool_calls({"messages": [HumanMessage("go")]}) == {"tool_calls_this_round": 0}


def collect_state(msgs, **extra):
    return {"messages": msgs, "plan": PLAN, "request": ParsedRequest(role="Data Analyst"), **extra}


def test_collect_dedupes_filters_and_counts():
    c = tool_call("data analyst", "Pune")
    rows = [posting(1), posting(1), posting(2, company="Co1"), posting(3, title="Data Entry Clerk"),
            posting(4, title="Senior Data Analyst", company="Zed", salary_min=1, salary_max=2, salary_is_predicted="0")]
    out = collect(collect_state([AIMessage(content="", tool_calls=[c]), tool_msg(c, rows, count=321)]))
    # 5 fetched; id 1 twice (exact dup) and id 2 is the same ad as id 1 (same company/title/place, near dup)
    assert out["n_fetched"] == 5 and out["n_deduped"] == 3
    assert sorted(p.id for p in out["postings"]) == ["1", "4"]              # "Data Entry Clerk" is not relevant
    assert out["market_count"] == 321 and out["api_errors"] == []
    assert [(r.query, r.returned, r.error) for r in out["searches_run"]] == [("data analyst", 5, None)]


def test_collect_records_only_new_searches_on_later_rounds():
    c1, c2 = tool_call("a", "Pune"), tool_call("b", "Pune")
    msgs = [AIMessage(content="", tool_calls=[c1]), tool_msg(c1, [posting(1)], count=10),
            AIMessage(content="", tool_calls=[c2]), tool_msg(c2, [posting(2)], count=20)]
    done = [SearchRecord(query="a", where="Pune", country="in", max_days_old=30, returned=1)]
    out = collect(collect_state(msgs, searches_run=done, market_count=10))
    assert [r.query for r in out["searches_run"]] == ["b"]                  # "a" was recorded in an earlier round
    assert out["market_count"] == 10 and out["n_fetched"] == 2             # all postings are still re-collected


def test_collect_keeps_postings_when_a_later_search_fails():
    c1, c2 = tool_call("a", "Pune"), tool_call("b", "Pune")
    msgs = [AIMessage(content="", tool_calls=[c1]), tool_msg(c1, [posting(1)], count=7),
            AIMessage(content="", tool_calls=[c2]), tool_msg(c2, error="rate_limited: HTTP 429")]
    out = collect(collect_state(msgs))
    assert len(out["postings"]) == 1 and out["market_count"] == 7
    assert out["searches_run"][1].error == "rate_limited: HTTP 429" and "rate_limited" in out["api_errors"][0]


def test_collect_handles_a_tool_message_without_an_artifact():
    c = tool_call("a", "Pune")
    err = ToolMessage(content="Error: RuntimeError('boom')", tool_call_id=c["id"], status="error")
    out = collect(collect_state([AIMessage(content="", tool_calls=[c]), err]))
    assert out["postings"] == [] and "boom" in out["searches_run"][0].error and out["market_count"] is None


def test_collect_does_not_use_a_failed_search_for_market_count():
    c = tool_call("a", "Pune")
    out = collect(collect_state([AIMessage(content="", tool_calls=[c]), tool_msg(c, count=99, error="partial")]))
    assert out["market_count"] is None


def test_broaden_tells_the_agent_what_was_tried_and_resets_the_counter():
    c = tool_call("data analyst", "Pune")
    state = {"messages": [AIMessage(content="", tool_calls=[c])], "search_round": 0, "tool_calls_this_round": 2,
             "postings": [posting(1)] * 12}
    out = broaden(state)
    text = out["messages"][0].content
    assert out["search_round"] == 1 and out["tool_calls_this_round"] == 0
    assert "Round 2 of 3" in text and "Only 12 relevant" in text and '"data analyst" in pune [in]' in text
    assert "Don't repeat a query" in text


# ---------------------------------------------------------------- the fallback ladder

def test_ladder_rounds_widen_in_order():
    r0, _ = ladder_calls(PLAN, 0, [], 2)
    assert [(c["args"]["what"], c["args"]["where"]) for c in r0] == [("Data Analyst", "Pune")]
    r1, note1 = ladder_calls(PLAN, 1, [], 2)
    assert [c["args"]["what"] for c in r1] == ["Business Analyst"] and "added title variants" in note1
    r2, note2 = ladder_calls(PLAN, 2, [], 2)
    assert r2[0]["args"]["where"] == "" and r2[0]["args"]["max_days_old"] == 60 and "all of 'in'" in note2


def test_ladder_skips_queries_already_tried_and_respects_the_limit():
    tried = [query_key({"what": "Data Analyst", "where": "Pune", "country": "in", "max_days_old": 30})]
    assert ladder_calls(PLAN, 0, tried, 2)[0] == []
    assert ladder_calls(PLAN, 0, [], 0)[0] == []


def test_ladder_with_one_variant_extends_the_window_instead():
    one = PLAN.model_copy(update={"title_variants": ["Data Analyst"]})
    (call,), note = ladder_calls(one, 1, [], 2)
    assert call["args"]["max_days_old"] == 60 and "60 days" in note


def test_ladder_passes_exclusions_to_the_tool():
    (call,), _ = ladder_calls(PLAN.model_copy(update={"exclusions": ["intern", "trainee"]}), 0, [], 2)
    assert call["args"]["what_exclude"] == "intern trainee"


# ---------------------------------------------------------------- the exported graph picture

def test_docs_graph_mmd_is_current():
    """docs/graph.mmd must match the real wiring. Regenerate with: python scripts/export_graph.py"""
    from pathlib import Path
    from scripts.export_graph import mermaid
    committed = (Path(__file__).resolve().parents[1] / "docs" / "graph.mmd").read_text(encoding="utf-8")
    assert committed == mermaid()
    for edge in ("search_agent", "count_tool_calls", "broaden", "review_plan", "compute_stats"):
        assert edge in committed

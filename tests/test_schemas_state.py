import operator
from typing import get_args, get_type_hints

import pytest
from pydantic import ValidationError

from scout.schemas import (
    BriefDraft, ClarityAssessment, HiringOutlook, Insight, InsightDraft, MarketBrief,
    ParsedRequest, Recommendations, RunNotes, SearchPlan,
)
from scout.state import AgentState


def insight(**over):
    return Insight(**{"dimension": "demand", "statement": "Demand is {F1}.", "fact_ids": ["F1"], **over})


def brief(n_insights=3):
    return MarketBrief(
        role="Data Analyst", location="Bangalore", summary="S {F1}.",
        insights=[insight() for _ in range(n_insights)],
        recommendations=Recommendations(job_title="Data Analyst", rationale="r"),
        hiring_outlook=HiringOutlook(rating="Favourable", reason="r", confidence="Low"),
        run_notes=RunNotes(),
    )


def test_parsed_request_fields_default_to_null():
    assert ParsedRequest().model_dump() == {k: None for k in ParsedRequest.model_fields}


def test_clarity_allows_at_most_three_questions():
    ClarityAssessment(is_clear=False, questions=["a", "b", "c"])
    with pytest.raises(ValidationError):
        ClarityAssessment(is_clear=False, questions=["a", "b", "c", "d"])


def test_search_plan_needs_one_to_four_title_variants():
    base = {"location": "Pune", "country_code": "in"}
    SearchPlan(title_variants=["a"], **base)
    for bad in ([], list("abcde")):
        with pytest.raises(ValidationError):
            SearchPlan(title_variants=bad, **base)


def test_insight_must_cite_a_fact():
    with pytest.raises(ValidationError):
        InsightDraft(dimension="demand", statement="x", fact_ids=[])


def test_llm_draft_has_no_python_filled_fields():
    assert not {"confidence", "postings_count", "evidence_ids"} & set(InsightDraft.model_fields)
    assert {"confidence", "postings_count", "evidence_ids"} <= set(Insight.model_fields)
    assert set(BriefDraft.model_fields) == {"summary", "insights", "rationale", "outlook_reason"}


def test_brief_needs_three_to_eight_insights_and_roundtrips():
    b = brief(3)
    assert MarketBrief.model_validate_json(b.model_dump_json()) == b
    for n in (2, 9):
        with pytest.raises(ValidationError):
            brief(n)


def test_lead_skills_capped_at_six():
    with pytest.raises(ValidationError):
        Recommendations(job_title="x", rationale="r", lead_skills=list("abcdefg"))


def test_accumulating_fields_have_add_reducers():
    hints = get_type_hints(AgentState, include_extras=True)
    for name in ("qa_log", "assumptions", "searches_run", "api_errors", "extractions"):
        assert operator.add in get_args(hints[name])[1:], name
    # postings is overwritten on purpose
    assert not hasattr(hints["postings"], "__metadata__")


def test_state_compiles_and_reducers_work_in_a_graph():
    from langgraph.graph import END, START, StateGraph
    from scout.schemas import QA, PostingExtraction

    def fan_a(state):
        return {"extractions": [PostingExtraction(posting_id="1", is_relevant=True)], "qa_log": [QA(q="q", a="a")]}

    def fan_b(state):
        return {"extractions": [PostingExtraction(posting_id="2", is_relevant=False)], "qa_log": [QA(q="q2", a="a2")]}

    g = StateGraph(AgentState)
    g.add_node("a", fan_a)
    g.add_node("b", fan_b)
    g.add_edge(START, "a")
    g.add_edge(START, "b")  # parallel branches writing the same keys in one step
    g.add_edge("a", END)
    g.add_edge("b", END)
    out = g.compile().invoke({"raw_request": "x"})
    assert {e.posting_id for e in out["extractions"]} == {"1", "2"}
    assert len(out["qa_log"]) == 2

"""Final quality pass: rules checked against the postings of two real live runs (tests/fixtures/live_run_*.json).

No network, no LLM: the postings and the model's extractions were saved by those runs; everything else is recomputed.
"""
import json

import pytest

from scout import briefing, config
from scout.briefing import assemble_brief, merge_numbered_notes, template_draft, validate_draft
from scout.processing.relevance import classify_title
from scout.render import brief_to_markdown
from scout.schemas import MarketBrief
from tests.conftest import FIXTURES, fake_draft
from tests.live_helpers import NOW, live_state

DEFAULT_EXCLUSIONS = list(config.DEFAULT_PLAN_EXCLUSIONS)


@pytest.fixture(scope="module")
def blr():
    return live_state("live_run_162618_bangalore", "data analyst", "Bangalore", "in", ["Data Analyst", "Business Data Analyst"],
                      n_fetched=150, n_deduped=140, market_count=201)


@pytest.fixture(scope="module")
def aus():
    return live_state("live_run_162749_austin", "software engineer", "Austin", "us", ["Software Engineer", "Software Developer"],
                      n_fetched=150, n_deduped=140, market_count=997)


def draft_of(state):
    return template_draft(state["facts"], state["request"], state["outlook"], state["skill_counts"])


def brief_of(state):
    return assemble_brief(draft_of(state), state, NOW)


# ---------------------------------------------------------------- B1/B2: lead skills and the keyword matcher

def test_lead_skills_are_never_empty_when_a_skill_has_two_postings(blr, aus):
    for st in (blr, aus):
        counts = st["skill_counts"]
        brief = brief_of(st)
        if any(len(ids) >= 2 for ids in counts.values()):
            assert brief.recommendations.lead_skills, "a skill with >= 2 postings exists, so lead skills must not be empty"
            assert len(brief.recommendations.lead_skill_details) <= config.MAX_LEAD_SKILLS == 5
        for d in brief.recommendations.lead_skill_details:
            assert d.confidence in ("Low", "Medium", "High") and d.postings >= 2
            assert d.directional is (d.postings < 3 or d.share < 0.10)


def test_lead_skills_are_ranked_by_postings(blr, aus):
    for st in (blr, aus):
        details = brief_of(st).recommendations.lead_skill_details
        assert [d.postings for d in details] == sorted((d.postings for d in details), reverse=True)


def test_no_generic_phrase_is_counted_as_a_skill(blr, aus):
    banned = {"data quality", "communication", "problem solving", "teamwork", "stakeholder management", "project management",
              "data governance", "requirements gathering", "leadership", "collaboration"}
    for st in (blr, aus):
        assert not {s.lower() for s in st["skill_counts"]} & banned


# ---------------------------------------------------------------- B3/B4/B7: validator rules on real facts

def test_template_briefs_from_the_real_runs_pass_every_rule(blr, aus):
    for st in (blr, aus):
        assert validate_draft(draft_of(st), st["facts"], st["request"], st["skill_counts"]) == []
        assert validate_draft(fake_draft([("system", "s"), ("human", _facts_text(st))]), st["facts"], st["request"],
                              st["skill_counts"]) == []


def _facts_text(st):
    return "\n".join(f"{f.id} | {f.label} | {f.display} | n={f.n} | {f.confidence}" + (" | directional" if f.directional else "")
                     for f in st["facts"])


def test_insights_are_findings_with_confidence_and_n_and_no_repeats(blr, aus):
    for st in (blr, aus):
        brief = brief_of(st)
        assert 3 <= len(brief.insights) <= 8
        mains = [i.fact_ids[0] for i in brief.insights]
        assert len(mains) == len(set(mains))
        statements = [i.statement for i in brief.insights]
        assert len(statements) == len(set(statements))
        for i in brief.insights:
            assert i.confidence in ("Low", "Medium", "High") and i.postings_count is not None
            assert "$$" not in i.statement and "{F" not in i.statement and "only 0%" not in i.statement.lower()


def test_rationale_cites_at_least_two_specific_facts(blr, aus):
    for st in (blr, aus):
        d = draft_of(st)
        import re
        cited = set(re.findall(r"\{(F\d+)\}", d.rationale))
        specific = {f.id for f in st["facts"] if f.label not in ("postings_analysed", "market_total")}
        assert len(cited & specific) >= 2


def test_exactly_one_outlook_with_a_plain_reason_and_confidence(blr, aus):
    for st in (blr, aus):
        o = brief_of(st).hiring_outlook
        assert o.rating in ("Favourable", "Competitive", "Hard to fill") and o.confidence in ("Low", "Medium", "High")
        assert o.reason and not briefing._JARGON.search(o.reason)


def test_summary_is_two_or_three_sentences_naming_findings(blr, aus):
    for st in (blr, aus):
        summary = brief_of(st).summary
        assert 2 <= len([s for s in summary.replace("? ", ". ").split(". ") if s]) <= 3


# ---------------------------------------------------------------- B5: merged assumptions

def test_duplicate_kept_because_title_matches_notes_are_merged_into_one_line_with_the_total():
    notes = ["2 postings the model rejected were kept because their titles match the requested role",
             "4 postings the model rejected were kept because their titles match the requested role",
             "Searched 30 days.", "Searched 30 days."]
    merged = merge_numbered_notes(notes)
    assert merged == ["6 postings the model rejected were kept because their titles match the requested role",
                      "Searched 30 days."] or merged == ["6 postings the model rejected were kept because their titles match the requested role",
                                                         "Searched 30 days.", "Searched 30 days."]
    assert sum("kept because their titles match" in m for m in merged) == 1


def test_assembled_brief_has_a_single_kept_because_assumption(blr):
    st = {**blr, "assumptions": ["1 postings the model rejected were kept because their titles match the requested role"] * 3}
    lines = [a for a in brief_of(st).run_notes.assumptions if "kept because their titles match" in a]
    assert lines == ["3 postings the model rejected were kept because their titles match the requested role"]


# ---------------------------------------------------------------- B6: band confidence and n

def test_salary_band_shows_confidence_and_n_or_a_reason(blr, aus):
    band = brief_of(aus).recommendations.salary_band
    assert band is not None and band.confidence in ("Low", "Medium", "High") and band.n == aus["stats"].pay_n
    md = brief_to_markdown(brief_of(aus))
    assert f"n={band.n}" in md and "confidence" in md
    low = brief_of(blr).recommendations.salary_band                       # 5 stated salaries: a band, honestly tagged Low
    assert low is not None and low.n == 5 and low.confidence == "Low"
    from tests.live_helpers import bangalore                               # the older run had 1 stated salary: no band, with a reason
    b = assemble_brief(draft_of(bangalore()), bangalore(), NOW)
    assert b.recommendations.salary_band is None and "No salary band is given" in b.recommendations.rationale


def test_markdown_shows_lead_skill_tags_and_the_relevance_line(blr, aus):
    md = brief_to_markdown(brief_of(aus))
    assert "**Lead skills:**" in md and "confidence" in md and "Relevance filter:" in md
    assert "directional" in md or all(d.postings >= 3 for d in brief_of(aus).recommendations.lead_skill_details)
    assert MarketBrief.model_validate_json(brief_of(blr).model_dump_json())


# ---------------------------------------------------------------- relevance on the real dropped titles

AUSTIN_ROLE, AUSTIN_VARIANTS = "software engineer", ["Software Engineer", "Software Developer"]


@pytest.mark.parametrize("title", ["Java Developer", "Senior Java Developer", "Salesforce Developer", "Saleforce Developer - APEX",
                                   "Software Engineering Technical Leader (Identity Engineering - SSO)", "Backend Engineer",
                                   "Full Stack Developer", ".NET Developer", "React Developer", "Python Developer", "SDE II"])
def test_real_software_titles_the_old_filter_dropped_are_kept(title):
    assert classify_title(title, AUSTIN_ROLE, AUSTIN_VARIANTS, DEFAULT_EXCLUSIONS) == "keep"


@pytest.mark.parametrize("title", ["Manager, MSIAM SOC Engineering", "Consultant, Commodity Management", "Senior Data Scientist - Platform",
                                   "Senior Advisor, Commodity Management", "Software Engineering Intern"])
def test_real_unrelated_titles_are_still_dropped(title):
    assert classify_title(title, AUSTIN_ROLE, AUSTIN_VARIANTS, DEFAULT_EXCLUSIONS) == "drop"


def test_no_dropped_title_in_the_saved_austin_run_is_a_software_developer_by_the_new_rules():
    doc = json.loads((FIXTURES / "live_run_162749_austin.json").read_text(encoding="utf-8"))
    for row in doc["dropped_by_title_filter"]["top_titles"]:
        title = row["title"]
        verdict = classify_title(title, AUSTIN_ROLE, AUSTIN_VARIANTS, DEFAULT_EXCLUSIONS)
        if any(k in title for k in ("Java Developer", "Salesforce", "Saleforce", "Technical Leader")):
            assert verdict == "keep", title


@pytest.mark.parametrize("title,expected", [
    ("Business Data Analyst", "keep"), ("Reporting Analyst", "keep"), ("BI Analyst", "keep"), ("Analytics Analyst", "keep"),
    ("Senior Data Analyst", "keep"), ("Data Engineer", "drop"), ("Data Scientist", "drop"), ("Business Analyst", "uncertain"),
])
def test_data_analyst_family(title, expected):
    assert classify_title(title, "data analyst", ["Data Analyst"], DEFAULT_EXCLUSIONS) == expected


def test_seniority_words_are_not_excluded_by_default():
    assert set(config.DEFAULT_PLAN_EXCLUSIONS) == {"intern", "trainee", "apprentice"}
    assert classify_title("Senior Data Analyst", "data analyst", ["Data Analyst"], DEFAULT_EXCLUSIONS) == "keep"
    assert classify_title("Principal Software Engineer", AUSTIN_ROLE, AUSTIN_VARIANTS, DEFAULT_EXCLUSIONS) == "keep"


# ---------------------------------------------------------------- rules added after the first live Bangalore run

def test_summary_must_state_the_pay_finding_when_pay_facts_exist(aus):
    d = draft_of(aus)
    ids = {f.label: f.id for f in aus["facts"]}
    no_pay = d.model_copy(update={"summary": f"{{{ids['postings_analysed']}}} roles. {{{ids['distinct_employers']}}} employers."})
    errs = validate_draft(no_pay, aus["facts"], aus["request"], aus["skill_counts"])
    assert any("summary must state the pay finding" in e for e in errs)


@pytest.mark.parametrize("rating,reason,bad", [
    ("Favourable", "Many employers are competing for the same people.", True),
    ("Favourable", "Openings are plentiful, so hiring should be straightforward.", False),
    ("Competitive", "Hiring is easy here.", True),
    ("Competitive", "Many employers are competing for the same people.", False),
])
def test_the_outlook_reason_may_not_contradict_the_rating(aus, rating, reason, bad):
    d = draft_of(aus).model_copy(update={"outlook_reason": reason})
    errs = validate_draft(d, aus["facts"], aus["request"], aus["skill_counts"], rating=rating)
    assert any("outlook_reason" in e for e in errs) is bad


def test_a_zero_disclosure_summary_still_cites_the_pay_fact():
    from tests.test_brief_pipeline import analysed_state
    st = analysed_state("niche_rust_pune", "Rust Developer", ["Rust Engineer"], "in")
    d = draft_of(st)
    assert validate_draft(d, st["facts"], st["request"], st["skill_counts"], rating=st["outlook"].rating) == []


def test_a_total_of_one_is_worded_in_the_singular():
    assert merge_numbered_notes(["1 postings the model rejected were kept because their titles match the requested role"]) == \
        ["1 posting the model rejected was kept because their titles match the requested role"]
    assert merge_numbered_notes(["1 extracted skills were not found in the posting text and were dropped"]) == \
        ["1 extracted skill was not found in the posting text and was dropped"]


def test_bare_ai_is_not_a_skill():
    assert "ai" in config.GENERIC_SKILL_STOPLIST and "generative ai" not in config.GENERIC_SKILL_STOPLIST

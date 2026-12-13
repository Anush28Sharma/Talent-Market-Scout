"""Fixes after reviewing two live runs (Bangalore data analyst, Austin software engineer).

Uses the saved runs' postings as fixtures (tests/fixtures/live_run_*.json) plus fake LLMs. No live calls.
"""
import json
import re

import httpx
import pytest

from scout import adzuna, briefing, config, llm, prompts
from scout.briefing import assemble_brief, smart_title, template_draft, validate_draft
from scout.nodes.plan import _clean_plan
from scout.nodes.search import collect, ladder_calls
from scout.outputs import postings_document
from scout.processing.dedupe import dedupe
from scout.processing.facts import build_facts
from scout.processing.relevance import classify_title, is_relevant_title
from scout.processing.skills import (
    Canonicaliser, build_skill_counts, clean_extractions, lead_skill_rows, lead_skills, match_skills, postings_with_any_skill,
    qualifying_skills,
)
from scout.processing.stats import is_concentrated
from scout.render import brief_to_markdown, substitute
from scout.schemas import (
    BriefDraft, Fact, InsightDraft, MarketStats, ParsedRequest, Posting, PostingExtraction, SearchPlan,
)
from scout.skill_catalog import SKILL_CATALOG
from tests.conftest import FIXTURES, fake_draft
from tests.live_helpers import NOW, austin, bangalore
from tests.test_adzuna import FakeAdzuna, page


@pytest.fixture(scope="module")
def blr():
    return bangalore()


@pytest.fixture(scope="module")
def aus():
    return austin()


def P(i, title="Data Analyst", desc="", company=None, **kw):
    return Posting(id=str(i), title=title, company=company or f"Co{i}", location="x", description=desc, **kw)


def ex(pid, skills=(), relevant=True, **kw):
    return PostingExtraction(posting_id=str(pid), is_relevant=relevant, skills=list(skills), **kw)


# ================================================================ 1. SKILLS

def test_the_catalogue_is_about_150_skills_with_aliases():
    assert 130 <= len(SKILL_CATALOG) <= 200
    assert all(isinstance(a, list) for a in SKILL_CATALOG.values()) and len(config.SKILL_ALIASES) > 300
    assert all(config.SKILL_ALIASES[c.lower()] == c for c in SKILL_CATALOG)           # every name maps to itself


@pytest.mark.parametrize("text,expected", [
    ("Strong SQL, Python and Power BI required", {"SQL", "Python", "Power BI"}),
    ("PowerBI dashboards and T-SQL queries", {"Power BI", "SQL"}),
    ("Experience with Java and JavaScript", {"Java", "JavaScript"}),            # Java must not match inside JavaScript
    ("C# and C++ developers", {"C#", "C++"}),
    ("Cloud: AWS, Azure, GCP", {"AWS", "Azure", "Google Cloud"}),
    ("ASP.NET Core APIs with PostgreSQL", {".NET", "PostgreSQL"}),
    ("Advanced Excel and MS Excel VBA", {"Excel", "VBA"}),
    ("Tableau/Looker experience, dbt, Snowflake", {"Tableau", "Looker", "dbt", "Snowflake"}),
    ("Docker, k8s and Terraform in CI/CD pipelines", {"Docker", "Kubernetes", "Terraform", "CI/CD"}),
    ("Skilled in R programming and SAS", {"R", "SAS"}),
    ("Golang microservices", {"Go", "Microservices"}),
    ("scikit-learn, TensorFlow and PySpark", {"scikit-learn", "TensorFlow", "Apache Spark"}),
])
def test_matcher_finds_named_skills(text, expected):
    assert expected <= set(match_skills(text))


@pytest.mark.parametrize("text", [
    "We want people who excel in fast-paced teams",       # 'excel' the verb
    "Excel in customer service",                            # sentence-start verb
    "Take the Go to market lead role",                      # not Golang
    "R&D department and Part R of the plan",                # not the R language
    "Embedded in the SQLite3 world",                        # no SQL inside another word
    "Javascripting is not a word",
    "SASS styling",                                         # SaaS/Sass is not SAS
])
def test_matcher_ignores_false_friends(text):
    found = set(match_skills(text))
    assert not found & {"Excel", "Go", "R", "SQL", "Java", "JavaScript", "SAS"}, found


def test_matcher_is_case_insensitive_where_safe_and_exact_where_not():
    assert "SQL" in match_skills("sql and python") and "Python" in match_skills("PYTHON")
    assert "Git" not in match_skills("get it done, git-based flow".replace("git", "GIT"))  # 'Git' is case-sensitive
    assert "Git" in match_skills("We use Git daily") and "Excel" in match_skills("Excel, SQL")


def test_llm_and_matcher_skills_are_united_and_counted_once_per_posting():
    postings = [P(1, desc="We use SQL and Tableau daily"), P(2, desc="Python scripting"), P(3, desc="nothing named")]
    extractions = [ex(1, ["SQL", "Looker"]),            # SQL repeated by the matcher; Looker is the model's own
                   ex(2, ["Postgres"]), ex(3, [])]
    counts = build_skill_counts(extractions, postings, {"1", "2", "3"})
    assert counts["SQL"] == ["1"] and counts["Tableau"] == ["1"] and counts["Looker"] == ["1"]       # once each
    assert counts["Python"] == ["2"] and counts["PostgreSQL"] == ["2"]                                # matcher + LLM
    assert "3" not in {i for ids in counts.values() for i in ids}


def test_the_matcher_still_works_when_the_model_returned_nothing_for_a_posting():
    counts = build_skill_counts([], [P(1, desc="SQL and Power BI")], {"1"})                           # no extraction at all
    assert counts == {"Power BI": ["1"], "SQL": ["1"]} or set(counts) == {"SQL", "Power BI"}


def test_matcher_skills_of_rejected_postings_do_not_count():
    counts = build_skill_counts([ex(2, [], relevant=False)], [P(1, desc="SQL"), P(2, desc="SQL")], {"1"})
    assert counts == {"SQL": ["1"]}


@pytest.mark.parametrize("with_skill,analysed,qualifies", [
    (3, 30, True), (3, 31, False),          # 3 postings but 9.7% of 31: under 10%
    (2, 10, False),                         # 20% but only 2 postings
    (3, 10, True), (10, 100, True), (9, 100, False), (1, 3, False), (0, 40, False),
])
def test_a_skill_qualifies_only_with_three_postings_and_ten_percent(with_skill, analysed, qualifies):
    counts = {"SQL": [str(i) for i in range(with_skill)]} if with_skill else {}
    assert bool(qualifying_skills(counts, analysed)) is qualifies


def test_lead_skills_are_top_five_by_postings_with_directional_below_the_bar():
    counts = {f"S{i}": [str(j) for j in range(20 - i)] for i in range(10)}            # S0 has 20 postings ... S9 has 11
    counts["Rare"] = ["1", "2"]
    assert lead_skills(counts, 40) == [f"S{i}" for i in range(5)]                      # capped at 5, by count
    rows = lead_skill_rows({"Rare": ["1", "2"], "Single": ["1"]}, 40)
    assert [(r["name"], r["directional"]) for r in rows] == [("Rare", True)]           # 2 postings: shown, but directional
    assert lead_skills({"Single": ["1"]}, 40) == [] and lead_skills({}, 0) == []       # "none" only if no skill has 2


def test_a_skill_with_three_postings_and_ten_percent_is_not_directional():
    solid = lead_skill_rows({"SQL": ["1", "2", "3"]}, 30)[0]
    assert not solid["directional"] and solid["confidence"] in ("Low", "Medium")
    assert lead_skill_rows({"SQL": ["1", "2", "3"]}, 31)[0]["directional"]             # 9.7% of 31: under 10%


def test_postings_with_any_skill():
    assert postings_with_any_skill({"SQL": ["1", "2"], "R": ["2", "3"]}) == ["1", "2", "3"]


def test_skill_facts_exist_for_every_lead_skill_and_coverage_is_a_fact(blr):
    f = {x.label: x for x in blr["facts"]}
    assert {k for k in f if k.startswith("skill:")} == {"skill:Data Modeling", "skill:SQL"}      # 2 postings each: directional
    assert f["skill:SQL"].directional and f["skills_coverage"].display == "20%" and f["skills_coverage"].n == 20
    assert len(f["skills_coverage"].evidence_ids) == 4                                 # the 4 postings that name a skill


def test_the_bangalore_brief_lists_directional_skills_not_singletons(blr):
    assert blr["skill_counts"]["SQL"] and len(blr["skill_counts"]["SQL"]) == 2
    brief = assemble_brief(template_draft(blr["facts"], blr["request"], blr["outlook"], blr["skill_counts"]), blr, NOW)
    assert brief.recommendations.lead_skills == ["Data Modeling", "SQL"]                 # not SAS, PL/SQL, PySpark (1 posting each)
    assert all(d.directional and d.confidence == "Low" for d in brief.recommendations.lead_skill_details)
    assert "SAS" not in brief.recommendations.rationale and "PL/SQL" not in brief.recommendations.rationale


def test_when_no_skill_clears_the_bar_the_brief_calls_the_skills_directional(aus):
    draft = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    brief = assemble_brief(draft, aus, NOW)
    skills_insight = next(i for i in brief.insights if i.dimension == "skills")
    assert "directional only" in skills_insight.statement and "Generative AI" in skills_insight.statement
    assert brief.recommendations.lead_skills == ["Generative AI", "AWS", "SQL"]
    assert "directional" in brief.recommendations.rationale
    caveats = " ".join(brief.run_notes.data_caveats)
    assert "lead skills are directional only" in caveats and "Only 11 of the 40" in caveats


def test_no_skill_in_two_postings_gives_none_identified_with_a_reason(aus):
    state = {**aus, "skill_counts": {"Lonely": ["1"]}}
    brief = assemble_brief(template_draft(state["facts"], state["request"], state["outlook"], {"Lonely": ["1"]}), state, NOW)
    assert brief.recommendations.lead_skills == [] and "none identified" in brief_to_markdown(brief)
    assert any("No skill appears in 2 or more postings" in c for c in brief.run_notes.data_caveats)


def test_a_skills_insight_is_required_even_when_no_skill_qualifies(aus):
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    without = d.model_copy(update={"insights": [i for i in d.insights if i.dimension != "skills"] + [
        InsightDraft(dimension="demand", fact_ids=[aus["facts"][0].id], statement=f"Pad {{{aus['facts'][0].id}}}.")]})
    errs = validate_draft(without, aus["facts"], aus["request"], aus["skill_counts"])
    assert any("'skills'" in e for e in errs)


def test_the_extraction_prompt_demands_every_named_skill_and_carries_real_examples():
    s = prompts.EXTRACT_SYSTEM
    assert "EVERY tool, programming language, platform" in s and "explicitly" in s
    assert "SQL, PL/SQL, Python, SAS, PySpark" in s and "Kyndryl" in s and "Cisco" in s       # the two real Bangalore postings
    assert "skills []" in s and "return an empty list" in s                                  # boilerplate names nothing
    assert "Data Operations Analyst" in s and "close variant" in s                           # relevance wording loosened
    assert "Do not invent or infer skills" in s


def test_extraction_prompt_examples_do_not_leak_into_a_run(fake):
    """A fake that reads <posting> blocks must only see the human turn, never the few-shot examples."""
    from tests.conftest import keyword_extraction
    msgs = prompts.extract_messages("Data Analyst", [P(7, desc="SQL")])
    assert [e.posting_id for e in keyword_extraction(msgs).extractions] == ["7"]


def test_real_bangalore_excerpts_mostly_name_no_skill(blr):
    """Diagnosis: the 500-character excerpts are usually company boilerplate. This is a data limit, not an extractor bug."""
    analysed = [p for p in blr["postings"] if p.id in {pid for ids in blr["skill_counts"].values() for pid in ids}]
    assert len(analysed) == 4 and blr["stats"].n_analysed == 20
    assert all(len(p.description) == 500 for p in blr["postings"])


# ================================================================ 2. RENDER BUGS

def fact(i, label, display="x", value=1, **kw):
    return Fact(id=f"F{i}", label=label, display=display, value=value, n=10, confidence="Medium", **kw)


@pytest.mark.parametrize("text,out", [
    ("Median is $" + "{F1}.", "Median is $169,050."),            # the typed $ is absorbed: no $$
    ("Median is {F1}.", "Median is $169,050."),
    ("Median is £" + "{F1}.", "Median is $169,050."),       # a different symbol cannot stack either
    ("Median is $" + "{F2}.", "Median is $38%."),                # a % display keeps the typed $ (the validator rejects this)
])
def test_substitute_never_doubles_a_currency_symbol(text, out):
    facts = [fact(1, "pay", "$169,050"), fact(2, "share", "38%")]
    assert substitute(text, facts) == out and "$$" not in substitute(text, facts)


def test_the_validator_rejects_a_currency_symbol_typed_before_a_placeholder():
    facts = [fact(1, "postings_analysed"), fact(2, "market_total"), fact(3, "pay_median_annual")]
    d = BriefDraft(summary="Pay is $" + "{F3}. Demand is {F1}.",
                   insights=[InsightDraft(dimension="demand", fact_ids=["F1"], statement="{F1} roles."),
                             InsightDraft(dimension="compensation", fact_ids=["F3"], statement="Median is $" + "{F3}."),
                             InsightDraft(dimension="other", fact_ids=["F2"], statement="{F2} total.")],
                   rationale="Because {F1}.", outlook_reason="ok")
    errs = validate_draft(d, facts, ParsedRequest(role="X"), {})
    assert sum("currency symbol is written next to a placeholder" in e for e in errs) == 2


def test_a_full_brief_with_a_typed_dollar_sign_has_no_double_dollar(aus):
    """The Austin run printed '$$169,050'. Even a draft that slips a $ through renders cleanly."""
    ids = {f.label: f.id for f in aus["facts"]}
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    sneaky = d.model_copy(update={"summary": f"Pay is $" + "{" + ids["pay_median_annual"] + "}" + f" a year. {{{ids['postings_analysed']}}} roles."})
    brief = assemble_brief(sneaky, aus, NOW)
    assert "$$" not in brief_to_markdown(brief) and "$169,050" in brief.summary


def test_employer_facts_are_atomic(aus):
    f = {x.label: x for x in aus["facts"]}
    assert (f["top_employer_name"].display, f["top_employer_postings"].display, f["top_employer_share"].display) == ("Oracle", "15", "38%")
    assert "top_employer" not in f                                                      # the combined "Oracle (15 postings)" is gone
    assert f["top_employer_name"].evidence_ids == f["top_employer_postings"].evidence_ids and len(f["top_employer_name"].evidence_ids) == 15


def test_prose_reads_oracle_posted_n_of_the_analysed_roles_not_oracle_with_oracle(aus):
    brief = assemble_brief(template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"]), aus, NOW)
    text = " ".join(i.statement for i in brief.insights) + brief.summary
    assert "Oracle posted 15 of the analysed roles, 38% of the sample" in text
    assert "Oracle with Oracle" not in text and "(15 postings) postings" not in text and "Oracle (15 postings)" not in text


@pytest.mark.parametrize("text", [
    "{F1} roles and {F1} again.",                       # the same fact twice in one sentence
    "{F1} ({F2}) postings.",                            # "X (Y)": the old 'Oracle with Oracle (15 postings)' shape
    "A count {F1} of roles.",                           # "count 20"
])
def test_the_validator_rejects_repeated_or_duplicated_placeholders(text):
    facts = [fact(1, "postings_analysed"), fact(2, "market_total"), fact(3, "distinct_employers")]
    d = BriefDraft(summary="{F1} roles. {F2} matches.", rationale="Because {F1}.", outlook_reason="ok",
                   insights=[InsightDraft(dimension="demand", fact_ids=["F1", "F2"], statement=text),
                             InsightDraft(dimension="other", fact_ids=["F3"], statement="{F3} employers."),
                             InsightDraft(dimension="other", fact_ids=["F2"], statement="{F2} total.")])
    assert validate_draft(d, facts, ParsedRequest(role="X"), {}), text


def test_the_same_fact_in_two_different_sentences_is_fine():
    facts = [fact(1, "postings_analysed"), fact(2, "market_total"), fact(3, "distinct_employers"), fact(4, "top5_employer_share"),
             fact(5, "remote_share")]
    d = BriefDraft(summary="{F1} roles. {F2} matches.", rationale="Because {F3} and {F4}.", outlook_reason="ok",
                   insights=[InsightDraft(dimension="demand", fact_ids=["F3", "F1"], statement="{F3} employers. Of {F1}, many."),
                             InsightDraft(dimension="other", fact_ids=["F4"], statement="{F4} top five."),
                             InsightDraft(dimension="other", fact_ids=["F5"], statement="{F5} remote.")])
    assert validate_draft(d, facts, ParsedRequest(role="X"), {}) == []


def test_no_staffing_fact_when_the_share_is_zero(aus, blr):
    assert aus["stats"].staffing_share == 0 and "staffing_agency_share" not in {f.label for f in aus["facts"]}
    shown = next(f for f in blr["facts"] if f.label == "staffing_agency_share")       # Bangalore really has one: worth a fact
    assert shown.value > 0
    assert "pay_predicted_excluded" not in {f.label for f in blr["facts"]}             # none predicted in Bangalore
    assert "pay_predicted_excluded" in {f.label for f in aus["facts"]}                  # 28 in Austin: worth a fact


def test_the_validator_rejects_an_insight_about_a_zero_or_trivial_fact():
    facts = [fact(1, "postings_analysed", value=40), fact(2, "market_total"), fact(3, "staffing_agency_share", "0%", value=0),
             fact(4, "pay_disclosure_share", "0%", value=0), fact(5, "distinct_employers"), fact(6, "top5_employer_share")]
    base = dict(summary="{F1} roles. {F2} matches. Pay: {F4}.", rationale="Because {F5} and {F6}.", outlook_reason="ok")
    lead = [InsightDraft(dimension="demand", fact_ids=["F5", "F1"], statement="{F5} employers hire {F1} roles."),
            InsightDraft(dimension="demand", fact_ids=["F6"], statement="The top five hold {F6}.")]
    trivial = BriefDraft(**base, insights=lead + [InsightDraft(dimension="other", fact_ids=["F3"], statement="Staffing agencies are {F3}.")])
    assert any("zero or trivial fact (staffing_agency_share)" in e for e in validate_draft(trivial, facts, ParsedRequest(role="X"), {}))
    meaningful = BriefDraft(**base, insights=lead + [InsightDraft(dimension="compensation", fact_ids=["F4"], statement="Pay is {F4} disclosed.")])
    assert validate_draft(meaningful, facts, ParsedRequest(role="X"), {}) == []          # "nobody states pay" IS a finding


def test_template_briefs_never_mention_staffing_or_zero_facts(aus, blr):
    for st in (aus, blr):
        brief = assemble_brief(template_draft(st["facts"], st["request"], st["outlook"], st["skill_counts"]), st, NOW)
        assert "staffing" not in " ".join(i.statement for i in brief.insights).lower()


def test_seniority_is_a_demand_insight_not_other(aus):
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    senior = next(i for i in d.insights if "senior positions" in i.statement)
    assert senior.dimension == "demand" and not [i for i in d.insights if i.dimension == "other"]


@pytest.mark.parametrize("raw,pretty", [
    ("software engineer", "Software Engineer"), ("data analyst", "Data Analyst"), ("bangalore", "Bangalore"),
    ("SWE", "SWE"), ("iOS Developer", "iOS Developer"), ("rust developer", "Rust Developer"), ("", ""),
])
def test_smart_title(raw, pretty):
    assert smart_title(raw) == pretty


def test_the_brief_title_is_title_cased(aus, blr):
    b = assemble_brief(template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"]), aus, NOW)
    assert (b.role, b.location, b.recommendations.job_title) == ("Software Engineer", "Austin", "Software Engineer")
    assert brief_to_markdown(b).startswith("# Hiring market brief: Software Engineer, Austin")
    assert assemble_brief(template_draft(blr["facts"], blr["request"], blr["outlook"], blr["skill_counts"]), blr, NOW).location == "Bangalore"


def stats_with(n, top, share=None):
    return MarketStats(n_analysed=n, top_employer_count=top, top_employer_share=(top / n if n else None) if share is None else share)


@pytest.mark.parametrize("n,top,expected", [
    (40, 10, True),            # exactly 25%
    (40, 9, False),            # 22.5%
    (40, 15, True),            # Oracle in the Austin run
    (9, 5, False),             # a sample under 10 is too small to call concentration
    (10, 3, True), (10, 2, False),      # the employer needs at least 3 postings
    (0, 0, False),
])
def test_concentration_needs_25_percent_of_a_real_sample(n, top, expected):
    assert is_concentrated(stats_with(n, top)) is expected


def test_austin_has_a_concentration_fact_insight_and_caveat(aus):
    labels = {f.label for f in aus["facts"]}
    assert "employer_concentration" in labels and "employer_spread" not in labels
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    brief = assemble_brief(d, aus, NOW)
    assert any("one employer" in i.statement for i in brief.insights) and "Oracle alone accounts for 38%" in brief.summary
    assert any("Oracle accounts for 38% of the analysed postings (15 of 40)" in c for c in brief.run_notes.data_caveats)


def test_a_draft_without_a_concentration_insight_is_rejected_when_one_is_needed(aus):
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    ids = {f.id for f in aus["facts"] if f.label in ("employer_concentration", "top_employer_share", "top_employer_postings", "top_employer_name")}
    keep = [i for i in d.insights if not (ids & set(i.fact_ids))] or d.insights[:1]
    pad = InsightDraft(dimension="demand", fact_ids=[aus["facts"][0].id], statement=f"Padding {{{aus['facts'][0].id}}}.")
    bad = d.model_copy(update={"insights": (keep + [pad, pad, pad])[:max(3, len(keep))]})
    errs = validate_draft(bad, aus["facts"], aus["request"], aus["skill_counts"])
    assert any("add an insight about that concentration" in e for e in errs)


def test_no_concentration_demand_when_the_top_employer_is_small(blr):
    assert "employer_concentration" not in {f.label for f in blr["facts"]}
    brief = assemble_brief(template_draft(blr["facts"], blr["request"], blr["outlook"], blr["skill_counts"]), blr, NOW)
    assert not any("accounts for" in c and "analysed postings" in c for c in brief.run_notes.data_caveats)


def test_hiring_spread_across_many_employers_is_surfaced(blr):
    s = blr["stats"]
    assert s.distinct_employers == 20 and s.n_analysed == 20 and s.employer_spread == 1.0
    f = {x.label: x for x in blr["facts"]}
    assert f["employer_spread"].display == "100%"
    brief = assemble_brief(template_draft(blr["facts"], blr["request"], blr["outlook"], blr["skill_counts"]), blr, NOW)
    assert any("Hiring is spread across many employers: 20 different companies posted the 20 analysed roles" in i.statement
               for i in brief.insights) and "Hiring is spread across many employers" in brief.summary


@pytest.mark.parametrize("n,distinct,expected", [(20, 16, True), (20, 15, False), (9, 9, False), (10, 8, True), (50, 30, False)])
def test_spread_needs_a_sample_of_ten_and_a_ratio_of_80_percent(n, distinct, expected):
    postings = [P(i, company=f"Company {i % distinct}") for i in range(n)]
    from scout.processing.salary import summarise_pay
    from scout.processing.stats import compute_market_stats
    stats = compute_market_stats(postings, [], summarise_pay(postings, "USD"), n_fetched=n, n_deduped=n, market_count=None, now=NOW)
    facts, _ = build_facts(stats, postings, summarise_pay(postings, "USD"), NOW)
    assert ("employer_spread" in {f.label for f in facts}) is expected


# ================================================================ 3. FETCH VOLUME

@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(adzuna, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(adzuna, "_sleep", lambda s: None)
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    monkeypatch.setenv("ADZUNA_OFFLINE", "0")
    monkeypatch.delenv("ADZUNA_MAX_CALLS_PER_RUN", raising=False)
    adzuna.reset_budget()

    def install(*responses):
        f = FakeAdzuna(*responses)
        monkeypatch.setattr(adzuna, "_TRANSPORT", httpx.MockTransport(f))
        return f
    return install


def test_the_default_adzuna_budget_covers_a_150_posting_run(api):
    assert config.ADZUNA_DEFAULT_MAX_CALLS_PER_RUN == 20 and adzuna.max_calls_per_run() == 20


def test_when_adzuna_has_250_or_fewer_matches_every_one_is_fetched(api):
    f = api(page(50, count=120), page(50, count=120), page(20, count=120))
    res = adzuna.search("x", "y", "in", max_results=50)                    # asked for 50, but there are only 120 in total
    assert len(res.results) == 120 and len(f.requests) == 3 and res.count == 120


def test_exactly_250_matches_are_all_fetched_in_five_pages(api):
    f = api(*[page(50, count=250) for _ in range(5)])
    assert len(adzuna.search("x", "y", "in", max_results=10).results) == 250 and len(f.requests) == 5


def test_above_250_matches_only_the_target_is_fetched(api):
    f = api(page(50, count=400), page(50, count=400), page(50, count=400))
    res = adzuna.search("x", "y", "in", max_results=100)
    assert len(res.results) == 100 and len(f.requests) == 2


def test_the_fetch_is_capped_at_250_even_if_more_is_asked(api):
    f = api(*[page(50, count=5000) for _ in range(7)])
    assert len(adzuna.search("x", "y", "in", max_results=900).results) == 250 and len(f.requests) == 5


def test_fetching_stops_at_the_total_count(api):
    f = api(page(50, count=100), page(50, count=100), page(50, count=100))     # a third page would be wasted
    assert len(adzuna.search("x", "y", "in", max_results=250).results) == 100 and len(f.requests) == 2


def test_the_default_fetch_is_the_plan_target(api):
    assert config.PLAN_TARGET_DEFAULT == 150 and config.PLAN_TARGET_MIN == 100
    f = api(*[page(50, count=900) for _ in range(5)])
    assert len(adzuna.search("x", "y", "in").results) == 150 and len(f.requests) == 3


def test_the_tool_passes_the_plan_target_and_summarises(api):
    f = api(page(50, count=40 + 50), page(40, count=90))
    content, artifact = adzuna.search_jobs.func("data analyst", "Pune", "in", max_results=150)
    assert content.startswith("90 returned of 90 total") and len(artifact["postings"]) == 90 and len(f.requests) == 2


def test_plan_target_defaults_to_150_never_below_100_and_is_capped():
    base = dict(title_variants=["Nurse"], location="x", country_code="gb")
    req = ParsedRequest(role="Nurse", location="x", country_code="gb")
    assert SearchPlan(**base).target == 150
    assert [_clean_plan(SearchPlan(**base, target=t), req).target for t in (1, 99, 100, 175, 250, 999)] == [100, 100, 100, 175, 250, 250]


def test_the_plan_prompt_forbids_abbreviations_and_asks_for_150():
    s = prompts.PLAN_SYSTEM
    assert "target: 150" in s and "Never lower than 100" in s
    assert 'no "SWE", "SDE", "BA", "DA"' in s and "written out in full" in s and "genuinely different job title" in s


def test_the_search_agent_prompt_asks_for_one_query_per_distinct_variant_max_two_per_round():
    text = prompts.search_agent_system("{}", max_calls=config.MAX_TOOL_CALLS_PER_ROUND, round_no=1, used=0, tried=[])
    assert "one query per distinct, sensible title variant" in text and "Max 2 tool calls per round" in text
    assert "max_results equal to the plan's target" in text and "Do not use abbreviations as search terms" in text
    assert "only a rewording" in text


def test_the_fallback_ladder_fetches_the_plans_target():
    plan = SearchPlan(title_variants=["Nurse", "Staff Nurse"], location="Leeds", country_code="gb", target=200)
    (call,), _ = ladder_calls(plan, 0, [], 2)
    assert call["args"]["max_results"] == 200


# ---- relevance audit: what the two filters removed

def test_collect_records_which_titles_the_title_filter_dropped():
    from langchain_core.messages import AIMessage, ToolMessage
    from tests.conftest import tool_call
    c = tool_call("data analyst", "Pune")
    rows = [P(1, "Data Analyst"), P(2, "Data Entry Clerk"), P(3, "data entry clerk"), P(4, "Sales Intern"), P(5, "Senior Data Analyst")]
    msgs = [AIMessage(content="", tool_calls=[c]),
            ToolMessage(content="s", tool_call_id=c["id"], artifact={"postings": rows, "count": 5, "query": c["args"], "error": None})]
    out = collect({"messages": msgs, "plan": SearchPlan(title_variants=["Data Analyst"], location="Pune", country_code="in"),
                   "request": ParsedRequest(role="Data Analyst")})
    assert sorted(out["dropped_titles"]) == ["Data Entry Clerk", "Sales Intern", "data entry clerk"]
    assert sorted(p.title for p in out["postings"]) == ["Data Analyst", "Senior Data Analyst"]


def test_stats_count_both_stages_and_list_the_top_dropped_titles():
    from scout.processing.salary import summarise_pay
    from scout.processing.stats import compute_market_stats
    postings = [P(i) for i in range(1, 5)]
    extractions = [ex(1), ex(2, relevant=False), ex(3, relevant=False), ex(4)]
    postings[1] = P(2, "Business Analyst"); postings[2] = P(3, "business analyst")
    stats = compute_market_stats(postings, extractions, summarise_pay([postings[0], postings[3]], "INR"), n_fetched=9, n_deduped=8,
                                 market_count=None, now=NOW, dropped_titles=["Data Entry", "Data Entry", "Sales Intern"])
    assert (stats.n_dropped_title, stats.n_dropped_llm, stats.n_analysed) == (3, 2, 2)
    assert set(stats.top_dropped_titles[:2]) == {"Business Analyst x2 (LLM check)", "Data Entry x2 (title filter)"}
    assert stats.top_dropped_titles[2] == "Sales Intern x1 (title filter)"


def test_postings_json_carries_an_audit_of_dropped_titles(blr):
    extra = {**blr, "dropped_titles": ["Data Entry Clerk"] * 3 + ["Sales Intern"]}
    doc = postings_document(extra)
    assert set(doc) == {"postings", "dropped_by_title_filter", "dropped_by_llm_check"} and len(doc["postings"]) == 33
    assert doc["dropped_by_title_filter"] == {"count": 4, "top_titles": [{"title": "Data Entry Clerk", "count": 3}, {"title": "Sales Intern", "count": 1}]}
    llm = doc["dropped_by_llm_check"]
    assert llm["count"] == 13 and llm["top_titles"][0] == {"title": "Business Analyst", "count": 2}
    assert len(llm["top_titles"]) <= 10
    assert all({"skills_counted", "pay_stated", "analysed"} <= set(row) for row in doc["postings"])


def test_run_notes_and_markdown_list_the_three_way_filter_and_the_top_dropped_titles(blr):
    state = {**blr, "dropped_titles": ["Data Entry Clerk"] * 3}
    from scout.nodes.analyse import compute_stats
    state.update(compute_stats(state))
    brief = assemble_brief(template_draft(state["facts"], state["request"], state["outlook"], state["skill_counts"]), state, NOW)
    n = brief.run_notes
    assert (n.postings_dropped_title_filter, n.postings_dropped_llm_check) == (3, 13)
    assert n.top_dropped_titles[0] == "Data Entry Clerk x3 (title filter)" and any("(LLM check)" in t for t in n.top_dropped_titles)
    md = brief_to_markdown(brief)
    assert "3 dropped by title" in md and "Most common dropped titles" in md and "Relevance filter:" in md
    assert any(c.startswith("Relevance:") and "3 dropped by title" in c for c in n.data_caveats)


def test_real_data_analyst_titles_survive_the_title_filter():
    """Checked on the recorded Bangalore search: no title containing both 'data' and 'analyst' is dropped by the title filter."""
    rows = json.loads((FIXTURES / "bangalore_data_analyst.json").read_text(encoding="utf-8"))["results"]
    postings = dedupe([adzuna.to_posting(r) for r in rows]).postings
    for p in postings:
        words = p.title.lower().replace(",", " ").replace("-", " ").split()
        if "data" in words and "analyst" in words and "scientist" not in words:
            assert is_relevant_title(p.title, "Data Analyst", ["Business Analyst"]), p.title


def test_the_guard_keeps_the_real_data_analyst_roles_the_model_rejected_on_the_live_run():
    """On the live Bangalore run the model rejected 13 of 33 title matches, including real data-analyst roles."""
    rows = json.loads((FIXTURES / "live_run_bangalore.json").read_text(encoding="utf-8"))
    postings = [Posting.model_validate({k: r[k] for k in Posting.model_fields if k in r}) for r in rows]
    returned = [PostingExtraction(posting_id=p.id, is_relevant=r["analysed"]) for p, r in zip(postings, rows)]
    keep = {p.id for p in postings if classify_title(p.title, "data analyst", ["Data Analyst", "Business Data Analyst"], ["intern"]) == "keep"}
    cleaned, notes = clean_extractions(returned, postings, keep)
    rejected_after = sorted(p.title for p, e in zip(postings, cleaned) if not e.is_relevant)
    assert "Data Operation Analyst" not in rejected_after and "Senior Analyst, Data Automation" not in rejected_after
    assert not [t for t in rejected_after if "Data Analyst" in t]
    assert rejected_after.count("Business Analyst") == 2 and len(rejected_after) == 7           # plain business analysts stay out
    assert any("6 postings the model rejected were kept because their titles match the requested role" in n for n in notes)


def test_without_keep_ids_the_model_decides_and_with_them_a_title_match_is_protected():
    p, e = [P(1, "Data Operation Analyst")], [ex(1, relevant=False)]
    assert clean_extractions(e, p)[0][0].is_relevant is False                                    # nothing protected: model decides
    assert clean_extractions(e, p, {"1"})[0][0].is_relevant is True


def test_the_title_filter_respects_plan_exclusions():
    assert classify_title("Data Analyst Intern", "data analyst", ["Data Analyst"], ["intern"]) == "drop"
    assert classify_title("Senior Data Analyst", "data analyst", ["Data Analyst"], ["intern", "trainee", "apprentice"]) == "keep"


def test_java_and_salesforce_developers_are_kept_for_software_engineer():
    for title in ("Java Developer", "Salesforce Developer", "Backend Engineer", "SDE II", "Software Engineering Technical Leader"):
        assert classify_title(title, "software engineer", ["Software Engineer"], ["intern"]) == "keep", title
    assert classify_title("Manager, Software Engineering", "software engineer", ["Software Engineer"], []) == "drop"


# ================================================================ 4. PROSE

def test_the_brief_prompt_asks_for_decision_relevant_plain_english_findings():
    s = prompts.BRIEF_SYSTEM
    assert "customer success manager" in s and "plain business English" in s
    assert "2-3 sentences stating the 2-3 findings that matter most" in s
    for topic in ("pay", "concentrated in one employer or spread across many", "requested skills", "outlook"):
        assert topic in s
    assert 'never "count {F4}"' in s and "at most once per sentence" in s
    assert "at least TWO specific facts" in s and "belong to the demand dimension" in s
    assert "never just a count" in s and "must be different" in s and "under 20%" in s
    assert "Do not write an insight about a zero or trivial fact" in s and "currency symbol next to a placeholder" in s


def test_summary_needs_two_findings_and_rationale_needs_two_facts(aus):
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    ids = {f.label: f.id for f in aus["facts"]}
    thin = d.model_copy(update={"summary": f"Demand is {{{ids['postings_analysed']}}}. Nothing else to say."})
    assert any("at least two findings" in e for e in validate_draft(thin, aus["facts"], aus["request"], aus["skill_counts"]))
    vague = d.model_copy(update={"rationale": "It is the usual title."})
    assert any("rationale must cite at least two specific facts" in e for e in validate_draft(vague, aus["facts"], aus["request"], aus["skill_counts"]))
    one = d.model_copy(update={"rationale": f"Pay is {{{ids['pay_median_annual']}}}."})
    assert any("at least two specific facts" in e for e in validate_draft(one, aus["facts"], aus["request"], aus["skill_counts"]))
    counts = d.model_copy(update={"rationale": f"{{{ids['postings_analysed']}}} and {{{ids['market_total']}}}."})
    assert any("at least two specific facts" in e for e in validate_draft(counts, aus["facts"], aus["request"], aus["skill_counts"]))
    assert validate_draft(d, aus["facts"], aus["request"], aus["skill_counts"]) == []


def test_template_summaries_state_pay_concentration_or_spread_in_plain_english(aus, blr):
    a = assemble_brief(template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"]), aus, NOW).summary
    assert a == ("Analysed Software Engineer roles in Austin: 40 postings from 21 different employers, out of 997 matching openings. "
                 "Stated pay centres on $169,050 a year, though only 30% of postings state it. "
                 "Oracle alone accounts for 38% of the roles, and the hiring outlook is competitive.")
    b = assemble_brief(template_draft(blr["facts"], blr["request"], blr["outlook"], blr["skill_counts"]), blr, NOW).summary
    assert "Hiring is spread across many employers" in b and "Pay is rarely stated" in b
    for text in (a, b):
        assert not re.search(r"\bcount\b", text.lower()) and len([s for s in text.split(". ") if s]) <= 3


def test_template_rationale_cites_specific_facts(aus, blr):
    a = assemble_brief(template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"]), aus, NOW)
    assert "$169,050" in a.recommendations.rationale and "Oracle posts 38%" in a.recommendations.rationale
    b = assemble_brief(template_draft(blr["facts"], blr["request"], blr["outlook"], blr["skill_counts"]), blr, NOW)
    assert "Data Modeling (10%)" in b.recommendations.rationale and "directional" in b.recommendations.rationale


def test_template_insights_never_repeat_a_main_fact_or_state_only_a_count(aus, blr):
    for st in (aus, blr):
        d = template_draft(st["facts"], st["request"], st["outlook"], st["skill_counts"])
        mains = [i.fact_ids[0] for i in d.insights]
        assert len(mains) == len(set(mains)) and 3 <= len(d.insights) <= 8
        assert validate_draft(d, st["facts"], st["request"], st["skill_counts"]) == []


def test_pay_is_never_thin_at_twenty_percent_or_more_but_may_be_below(aus):
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])         # Austin: 30% disclose pay
    bad = d.model_copy(update={"summary": d.summary.replace("though only", "though thin: only")})
    assert any("do not call pay data 'thin'" in e for e in validate_draft(bad, aus["facts"], aus["request"], aus["skill_counts"]))


def test_outlook_reason_is_plain_and_jargon_is_rejected(aus):
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    jargon = d.model_copy(update={"outlook_reason": "A demand-side proxy signal."})
    assert any("plain English" in e for e in validate_draft(jargon, aus["facts"], aus["request"], aus["skill_counts"]))


def test_a_count_only_insight_is_rejected(aus):
    ids = {f.label: f.id for f in aus["facts"]}
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    ins = d.insights[:]
    ins[0] = InsightDraft(dimension="demand", fact_ids=[ids["postings_analysed"]], statement=f"{{{ids['postings_analysed']}}} roles were analysed.")
    errs = validate_draft(d.model_copy(update={"insights": ins}), aus["facts"], aus["request"], aus["skill_counts"])
    assert any("only states a count" in e for e in errs)


def test_two_insights_cannot_share_a_main_fact(aus):
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    ins = d.insights[:]
    ins[1] = ins[1].model_copy(update={"fact_ids": ins[0].fact_ids[:1] + ins[1].fact_ids[1:]})
    errs = validate_draft(d.model_copy(update={"insights": ins}), aus["facts"], aus["request"], aus["skill_counts"])
    assert any("repeats the main fact" in e for e in errs)


def test_a_directional_skill_must_be_called_directional(aus):
    ids = {f.label: f.id for f in aus["facts"]}
    d = template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"])
    sid = ids["skill:Generative AI"]
    ins = [i if i.dimension != "skills" else InsightDraft(dimension="skills", fact_ids=[sid], statement=f"Generative AI leads at {{{sid}}}.")
           for i in d.insights]
    errs = validate_draft(d.model_copy(update={"insights": ins}), aus["facts"], aus["request"], aus["skill_counts"])
    assert any("must say the skill is 'directional'" in e for e in errs)


def test_fake_llm_drafts_obey_the_stricter_rules(aus, blr):
    """The shared fake must stay valid, or every pipeline test would silently exercise the template instead."""
    for st in (aus, blr):
        msgs = [("system", "s"), ("human", prompts.brief_messages(
            request_json=st["request"].model_dump_json(), qa=[], assumptions=[], facts=st["facts"], outlook=st["outlook"],
            lead_skills=[])[1][1])]
        assert validate_draft(fake_draft(msgs), st["facts"], st["request"], st["skill_counts"]) == []


# ================================================================ 5. MODEL CHAIN

def test_gemini_37_flash_is_gone_from_the_chain():
    assert config.MODEL_CHAIN == ["google_genai:gemini-3.5-flash-lite", "google_genai:gemini-3.6-flash", "groq:openai/gpt-oss-120b"]
    assert all("3.7" not in m for m in config.TIER_CHAIN["cheap"] + config.TIER_CHAIN["main"])
    assert "gemini-3.7-flash" not in open(config.__file__, encoding="utf-8").read().split("MODEL_CHAIN")[1][:400]


def test_the_template_outlook_reason_reads_as_a_plain_sentence(aus):
    brief = assemble_brief(template_draft(aus["facts"], aus["request"], aus["outlook"], aus["skill_counts"]), aus, NOW)
    assert brief.hiring_outlook.reason == "997 matching openings across 21 different employers mean many companies are chasing the same candidates."

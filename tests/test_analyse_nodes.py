import json
from datetime import datetime, timezone

import pytest

from scout import adzuna
from scout.nodes import analyse
from scout.nodes.analyse import compute_stats, decide_outlook
from scout.processing.dedupe import dedupe
from scout.processing.relevance import is_relevant_title
from scout.schemas import ParsedRequest, SearchPlan
from tests.conftest import FIXTURES

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(analyse, "_now", lambda: NOW)


def state_from_fixture(name, role, variants, country):
    rows = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    fetched = [adzuna.to_posting(r) for r in rows["results"]]
    deduped = dedupe(fetched).postings
    relevant = [p for p in deduped if is_relevant_title(p.title, role, variants, [])]
    return {
        "postings": relevant, "n_fetched": len(fetched), "n_deduped": len(deduped), "market_count": rows["count"],
        "request": ParsedRequest(role=role, location="x", country_code=country),
        "plan": SearchPlan(title_variants=variants, location="x", country_code=country),
    }


def facts_by_label(out):
    return {f.label: f for f in out["facts"]}


def test_bangalore_fixture_facts():
    out = compute_stats(state_from_fixture("bangalore_data_analyst", "Data Analyst", ["Business Analyst"], "in"))
    s, f = out["stats"], facts_by_label(out)
    assert (s.n_fetched, s.n_deduped, s.n_relevant, s.market_count, s.currency) == (50, 47, 16, 201, "INR")
    assert f["postings_analysed"].display == "16" and f["market_total"].display == "201"
    assert f["pay_stated_count"].value == 1 and f["pay_disclosure_share"].display == "6%"   # 1 of 16
    assert "pay_median_annual" not in f                        # a single stated salary is no band
    assert f["pay_min_annual"].confidence == "Low" and f["pay_min_annual"].display.startswith("₹")
    assert all(x.display for x in out["facts"]) and len({x.id for x in out["facts"]}) == len(out["facts"])


def test_austin_fixture_facts_exclude_predicted_pay():
    out = compute_stats(state_from_fixture("austin_software_engineer", "Software Engineer", ["Software Developer"], "us"))
    s, f = out["stats"], facts_by_label(out)
    assert s.currency == "USD" and s.n_relevant == 23
    assert f["pay_predicted_excluded"].value == 13 and f["pay_stated_count"].value == 10
    assert f["pay_disclosure_share"].display == "43%"          # 10 of 23: predicted never counts as disclosed
    assert f["pay_median_annual"].display.startswith("$") and f["pay_median_annual"].n == s.pay_n <= 10
    stated_ids = set(f["pay_stated_count"].evidence_ids)
    assert not stated_ids & set(f["pay_predicted_excluded"].evidence_ids)       # no posting is both


def test_every_fact_cites_postings_that_exist():
    st = state_from_fixture("austin_software_engineer", "Software Engineer", ["Software Developer"], "us")
    known = {p.id for p in st["postings"]}
    for fact in compute_stats(st)["facts"]:
        assert set(fact.evidence_ids) <= known


def test_zero_postings_state_still_produces_valid_stats_and_facts():
    out = compute_stats({"postings": [], "n_fetched": 0, "n_deduped": 0, "market_count": None,
                         "request": ParsedRequest(role="X", country_code="in"),
                         "plan": SearchPlan(title_variants=["X"], location="Pune", country_code="in")})
    assert out["stats"].n_relevant == 0 and out["stats"].pay_disclosure is None
    assert {f.label for f in out["facts"]} == {"postings_analysed", "pay_predicted_excluded"}


def test_missing_postings_key_is_handled():
    assert compute_stats({"request": ParsedRequest(country_code="us")})["stats"].n_relevant == 0


def test_requested_currency_that_cannot_be_honoured_is_logged_not_faked():
    st = state_from_fixture("bangalore_data_analyst", "Data Analyst", ["Business Analyst"], "in")
    st["request"] = st["request"].model_copy(update={"currency": "usd"})
    out = compute_stats(st)
    assert out["stats"].currency == "INR"
    assert "USD was requested" in out["assumptions"][0] and "no FX" in out["assumptions"][0]
    st["request"] = st["request"].model_copy(update={"currency": "INR"})
    assert compute_stats(st)["assumptions"] == []


def test_decide_outlook_node_cites_fact_ids():
    out = compute_stats(state_from_fixture("austin_software_engineer", "Software Engineer", ["Software Developer"], "us"))
    o = decide_outlook({**out})["outlook"]
    ids = {f.label: f.id for f in out["facts"]}
    # 1,028 total matches, but the 23 relevant postings come from only 12 employers (< 20): not "Competitive"
    assert o.rating == "Favourable" and o.signals["market_count"] == 1028 and o.signals["distinct_employers"] == 12
    assert o.reason_fact_ids == [ids["market_total"], ids["distinct_employers"]]       # recency is not a reason
    assert o.confidence == "Medium"                              # n = 23


def test_outlook_node_is_competitive_when_many_employers_post():
    st = state_from_fixture("austin_software_engineer", "Software Engineer", ["Software Developer"], "us")
    out = compute_stats(st)
    stats = out["stats"].model_copy(update={"distinct_employers": 25})
    o = decide_outlook({"stats": stats, "facts": out["facts"]})["outlook"]
    assert o.rating == "Competitive"


def test_recency_is_biased_high_by_the_newest_first_fetch_and_the_tests_say_so():
    """Searches are sorted by date and capped, so the sample is the newest postings. Recency numbers
    from it are an upper bound, not the market's real posting age. Documented in the run notes later."""
    out = compute_stats(state_from_fixture("bangalore_data_analyst", "Data Analyst", ["Business Analyst"], "in"))
    assert out["stats"].velocity_7d == 1.0 and out["stats"].median_age_days < 7

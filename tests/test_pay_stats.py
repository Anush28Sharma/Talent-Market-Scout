"""Day 2 part 1: pay normalisation, confidence, outlook, demand stats, facts and display formatting."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from scout import adzuna, config
from scout.processing.confidence import confidence, employer_consistent, pay_consistent, skill_consistent
from scout.processing.facts import build_facts, format_money, format_pct, signal_fact_ids
from scout.processing.outlook import decide_outlook
from scout.processing.salary import detect_period, normalise_pay, pay_stats, summarise_pay
from scout.processing.stats import compute_market_stats, is_staffing, parse_created
from scout.schemas import MarketStats, Posting, PostingExtraction
from tests.conftest import FIXTURES

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


def P(id=1, lo=None, hi=None, predicted="0", title="Data Analyst", desc="", company="Acme", days_ago=None, **kw):
    created = (NOW - timedelta(days=days_ago)).isoformat().replace("+00:00", "Z") if days_ago is not None else None
    return Posting(id=str(id), title=title, description=desc, company=company, salary_min=lo, salary_max=hi,
                   salary_is_predicted=predicted, created=created, **kw)


# ---------------------------------------------------------------- normalise_pay

def test_hourly_text_cue_is_annualised_with_2080_hours():
    r = normalise_pay(P(lo=40, hi=50, desc="Pay is $45 per hour, contract"), "USD")
    assert r.pay.period_detected == "hourly" and r.pay.how == "text cue" and r.pay.annual == 45 * 2080


def test_hourly_by_magnitude_for_usd_when_no_cue():
    r = normalise_pay(P(lo=30, hi=30), "USD")
    assert r.pay.period_detected == "hourly" and r.pay.how == "magnitude" and r.pay.annual == 30 * 2080


def test_monthly_inr_by_magnitude():
    r = normalise_pay(P(lo=60_000, hi=80_000), "INR")           # 70,000 / month
    assert r.pay.period_detected == "monthly" and r.pay.annual == 70_000 * 12


def test_annual_inr_above_the_threshold_is_left_alone():
    r = normalise_pay(P(lo=1_200_000, hi=1_800_000), "INR")
    assert r.pay.period_detected == "annual" and r.pay.how == "default" and r.pay.annual == 1_500_000


def test_text_cue_beats_magnitude():
    # 200,000 is above the INR "monthly" threshold, so by size alone it would be annual; the text says monthly
    r = normalise_pay(P(lo=200_000, hi=200_000, desc="monthly retainer"), "INR")
    assert r.pay.period_detected == "monthly" and r.pay.how == "text cue" and r.pay.annual == 2_400_000


def test_a_period_mistake_is_caught_by_the_plausibility_bounds():
    r = normalise_pay(P(lo=9_000_000, hi=9_000_000, desc="per month"), "INR")      # 108M a year
    assert r.pay is None and r.reason == "outlier_high"


@pytest.mark.parametrize("text,period", [
    ("12 LPA", "annual"), ("Rs 5 per annum", "annual"), ("$50/hr", "hourly"), ("per day basis", "daily"),
    ("weekly pay", "weekly"), ("INR 50k per month", "monthly"), ("p.a. plus bonus", "annual"),
])
def test_text_cues(text, period):
    assert detect_period(text, 1, "USD") == (period, "text cue")


def test_false_friends_do_not_trigger_a_cue():
    assert detect_period("PA to the CEO, annual bonus", 90_000, "USD") == ("annual", "default")
    assert detect_period("monthly bonus, 10 LPA", 900_000, "INR")[0] == "annual"   # explicit annual cue wins


def test_predicted_pay_is_excluded_and_never_used():
    r = normalise_pay(P(lo=900_000, hi=1_000_000, predicted="1"), "INR")
    assert r.pay is None and r.reason == "predicted"


def test_missing_pay_is_excluded():
    assert normalise_pay(P(), "USD").reason == "missing"
    assert normalise_pay(P(predicted="1"), "USD").reason == "missing"   # a predicted flag with no figure is just missing


def test_one_sided_range_uses_the_one_figure():
    assert normalise_pay(P(lo=1_000_000), "INR").pay.annual == 1_000_000


@pytest.mark.parametrize("lo,hi,currency,reason", [
    (5_000, 6_000, "USD", "outlier_low"),          # 5.5k a year, read as annual
    (60, 80, "INR", "outlier_low"),                # tiny figure
    (9_000_000, 9_000_000, "USD", "outlier_high"),
    (5_000_000, 6_000_000, "INR", None),           # 55 lakh: high but plausible
])
def test_outliers_are_dropped_with_a_reason(lo, hi, currency, reason):
    assert normalise_pay(P(lo=lo, hi=hi), currency).reason == reason


def test_unknown_currency_skips_the_plausibility_check():
    assert normalise_pay(P(lo=5, hi=5), "XXX").pay is not None


# ---------------------------------------------------------------- pay_stats

def test_quartiles_for_four_or_more_values():
    s = pay_stats([10, 20, 30, 40])
    assert s.n == 4 and s.median == 25 and s.q1 == 17.5 and s.q3 == 32.5 and s.has_band
    assert s.low == 10 and s.high == 40


@pytest.mark.parametrize("values", [[5], [5, 9], [5, 9, 7]])
def test_fewer_than_four_values_give_the_range_only(values):
    s = pay_stats(values)
    assert not s.has_band and s.median is None and s.q1 is None and (s.low, s.high) == (min(values), max(values))


def test_no_values():
    s = pay_stats([])
    assert s.n == 0 and s.low is None and not s.has_band


def test_quartiles_stay_inside_the_observed_range():
    s = pay_stats([100, 100, 100, 5000])
    assert s.low <= s.q1 <= s.median <= s.q3 <= s.high


def test_summary_counts_every_exclusion_reason_and_disclosure_share():
    postings = [
        P(1, 1_000_000, 1_200_000), P(2, 1_100_000, 1_300_000), P(3, 900_000, 1_000_000),   # used
        P(4, 800_000, 900_000, predicted="1"),                                              # predicted
        P(5), P(6),                                                                         # missing
        P(7, 60, 80),                                                                       # outlier (stated)
    ]
    s = summarise_pay(postings, "INR")
    assert (s.stated, s.predicted_excluded, s.missing, s.outliers_dropped) == (4, 1, 2, 1)
    assert s.used_ids == ["1", "2", "3"] and s.outlier_ids == ["7"] and s.predicted_ids == ["4"]
    assert s.disclosure_share == 4 / 7                    # predicted never counts as disclosed
    assert s.stats.n == 3 and not s.stats.has_band       # 3 values: range only


def test_summary_with_no_salaries_at_all():
    s = summarise_pay([P(1), P(2), P(3)], "USD")
    assert s.stated == 0 and s.disclosure_share == 0 and s.stats.n == 0 and s.used_ids == []


def test_summary_with_no_postings():
    s = summarise_pay([], "USD")
    assert s.disclosure_share is None and s.stats.n == 0


# ---------------------------------------------------------------- confidence

@pytest.mark.parametrize("n,consistent,expected", [
    (0, True, "Low"), (9, True, "Low"), (10, True, "Medium"), (29, True, "Medium"),
    (30, True, "High"), (31, True, "High"),
    (30, False, "Medium"), (100, False, "Medium"),        # large but inconsistent is capped at Medium
    (9, False, "Low"), (10, False, "Medium"),
])
def test_confidence_edges(n, consistent, expected):
    assert confidence(n, consistent) == expected


@pytest.mark.parametrize("q1,med,q3,ok", [
    (80, 100, 140, True),        # IQR/median = 0.6 exactly: allowed
    (80, 100, 141, False),       # just over
    (100, 100, 100, True),
    (None, 100, None, False),    # no band (n < 4)
    (0, 0, 0, False),            # median 0: undefined
])
def test_pay_consistency_rule(q1, med, q3, ok):
    assert pay_consistent(q1, med, q3) is ok


def test_other_consistency_rules():
    assert skill_consistent(0.25) and not skill_consistent(0.249)
    assert employer_consistent(3) and not employer_consistent(2)


def test_a_wide_pay_sample_cannot_be_high_confidence():
    wide = pay_stats([200_000] * 10 + [2_000_000] * 10 + [1_000_000] * 10)       # n = 30 but junior and senior pooled
    assert confidence(wide.n, pay_consistent(wide.q1, wide.median, wide.q3)) == "Medium"


# ---------------------------------------------------------------- outlook: every branch

def stats(**kw) -> MarketStats:
    base = dict(n_analysed=40, n_seniority_known=40, market_count=100, distinct_employers=10, velocity_7d=0.2, senior_share=0.2)
    return MarketStats(**{**base, **kw})


def test_hard_to_fill_when_senior_and_scarce():
    d = decide_outlook(stats(senior_share=0.6, market_count=49))
    assert d.rating == "Hard to fill"


def test_hard_to_fill_boundaries_are_inclusive_for_share_and_exclusive_for_count():
    assert decide_outlook(stats(senior_share=0.5, market_count=49)).rating == "Hard to fill"
    assert decide_outlook(stats(senior_share=0.49, market_count=10)).rating == "Favourable"
    assert decide_outlook(stats(senior_share=0.9, market_count=50)).rating == "Favourable"


def test_recency_no_longer_affects_the_rating():
    """Postings are fetched newest first, so velocity is ~100% whatever the market is. It must not matter."""
    hot = decide_outlook(stats(senior_share=0.9, market_count=500, velocity_7d=1.0))
    cold = decide_outlook(stats(senior_share=0.9, market_count=500, velocity_7d=0.0))
    assert hot.rating == cold.rating == "Favourable"
    assert "velocity_7d" not in hot.signals


def test_senior_alone_is_not_enough():
    assert decide_outlook(stats(senior_share=0.9, market_count=100)).rating == "Favourable"


def test_competitive_when_many_postings_and_employers():
    d = decide_outlook(stats(market_count=200, distinct_employers=20))
    assert d.rating == "Competitive"


def test_competitive_needs_both_conditions():
    assert decide_outlook(stats(market_count=199, distinct_employers=50)).rating == "Favourable"
    assert decide_outlook(stats(market_count=900, distinct_employers=19)).rating == "Favourable"


def test_favourable_is_the_default():
    assert decide_outlook(stats()).rating == "Favourable"


# seniority coverage: the share only counts with >= 10 known postings AND >= 50% of analysed postings

@pytest.mark.parametrize("known,analysed,counts", [
    (10, 20, True),        # exactly the minimums
    (20, 40, True),
    (40, 40, True),
    (9, 12, False),        # high coverage but fewer than 10 known
    (10, 21, False),       # 10 known but under half of the postings
    (5, 5, False),         # tiny sample, fully covered
    (0, 40, False),
])
def test_seniority_only_counts_with_enough_coverage(known, analysed, counts):
    d = decide_outlook(stats(n_analysed=analysed, n_seniority_known=known, senior_share=1.0, market_count=10))
    assert d.rating == ("Hard to fill" if counts else "Favourable")
    assert (d.signals["senior_share"] == 1.0) is counts
    assert d.signals["seniority_coverage"] == known / analysed


def test_the_bangalore_case_five_known_of_sixteen_is_ignored():
    d = decide_outlook(stats(n_analysed=16, n_seniority_known=5, senior_share=1.0, market_count=40))
    assert d.rating == "Favourable" and d.signals["senior_share"] is None


def test_seniority_coverage_is_shown_but_never_triggers_anything():
    d = decide_outlook(stats(n_analysed=40, n_seniority_known=1, senior_share=1.0, market_count=500))
    assert d.signals["seniority_coverage"] == 1 / 40 and d.rating == "Favourable"


def test_missing_signals_never_trigger_a_rating():
    d = decide_outlook(stats(senior_share=None, market_count=None))
    assert d.rating == "Favourable" and d.signals["senior_share"] is None


def test_outlook_returns_signals_and_the_facts_behind_the_rating():
    ids = {"market_count": "F2", "distinct_employers": "F3", "senior_share": "F9", "pay_disclosure": "F10"}
    d = decide_outlook(stats(market_count=300, distinct_employers=25), ids)
    assert d.rating == "Competitive" and d.reason_fact_ids == ["F2", "F3"]
    assert set(d.signals) == {"market_count", "distinct_employers", "senior_share", "seniority_coverage", "pay_disclosure"}
    h = decide_outlook(stats(senior_share=0.8, market_count=10), ids)
    assert h.reason_fact_ids == ["F9", "F2"]
    assert decide_outlook(stats(), ids).reason_fact_ids == ["F2", "F3"]


def test_outlook_has_its_own_confidence():
    assert decide_outlook(stats(n_analysed=40)).confidence == "High"
    assert decide_outlook(stats(n_analysed=12)).confidence == "Medium"
    assert decide_outlook(stats(n_analysed=3)).confidence == "Low"
    assert decide_outlook(stats(n_analysed=40, market_count=None)).confidence == "Medium"   # no total-match signal


def test_outlook_with_zero_postings_is_low_confidence():
    d = decide_outlook(MarketStats())
    assert d.confidence == "Low" and d.signals["distinct_employers"] is None


# ---------------------------------------------------------------- display formatting

@pytest.mark.parametrize("amount,text", [
    (1_250_000, "₹12.5 L"), (1_200_000, "₹12 L"), (100_000, "₹1 L"), (99_999, "₹99,999"),
    (85_000, "₹85,000"), (8_500, "₹8,500"), (12_500_000, "₹1.25 Cr"), (10_000_000, "₹1 Cr"), (45_000_000, "₹4.5 Cr"),
])
def test_inr_uses_lakh_and_crore(amount, text):
    assert format_money(amount, "INR") == text


@pytest.mark.parametrize("amount,currency,text", [
    (85_000, "USD", "$85,000"), (1_234_567, "USD", "$1,234,567"), (62_400.4, "GBP", "£62,400"),
    (70_000, "EUR", "€70,000"), (90_000, "AUD", "AUD 90,000"), (120_000, "CAD", "CAD 120,000"),
])
def test_other_currencies(amount, currency, text):
    assert format_money(amount, currency) == text


def test_percent_formatting():
    assert format_pct(0.384) == "38%" and format_pct(0) == "0%" and format_pct(1) == "100%"


# ---------------------------------------------------------------- demand stats

def run_stats(postings, extractions=(), pay_currency="USD", **kw):
    pay = summarise_pay(postings, pay_currency)
    return compute_market_stats(postings, list(extractions), pay, n_fetched=len(postings), n_deduped=len(postings),
                                market_count=kw.get("market_count", 500), now=NOW)


def test_recency_shares_and_median_age():
    ps = [P(1, days_ago=1), P(2, days_ago=5), P(3, days_ago=10), P(4, days_ago=30), P(5)]   # last has no date
    s = run_stats(ps)
    assert s.n_dated == 4 and s.velocity_7d == 0.5 and s.share_14d == 0.75 and s.median_age_days == 7.5


def test_no_dates_means_no_recency():
    s = run_stats([P(1), P(2)])
    assert s.n_dated == 0 and s.velocity_7d is None and s.median_age_days is None


def test_employer_normalisation_concentration_and_staffing_flag():
    ps = ([P(i, company="Infosys Ltd.") for i in range(3)] + [P(10 + i, company="INFOSYS Limited") for i in range(2)]
          + [P(20, company="Acme Pvt Ltd"), P(21, company="Zed Staffing Solutions"), P(22, company="Quick Recruitment"),
             P(23, company="Other"), P(24, company="Another"), P(25, company="Third"), P(26, company="")])
    s = run_stats(ps)
    assert s.top_employers[0].name == "infosys" and s.top_employers[0].count == 5
    assert s.distinct_employers == 7                            # blank company is not an employer
    assert s.top5_concentration == 9 / 11                        # 11 postings have an employer; top 5 hold 5+1+1+1+1
    assert s.staffing_share == 2 / 11
    assert [e.staffing for e in s.top_employers if "staffing" in e.name or "recruit" in e.name] == [True, True]


def test_staffing_keyword_list():
    assert is_staffing("ABC Consulting") and is_staffing("Global Staffing Inc") and is_staffing("TalentRecruit")
    assert not is_staffing("Cisco")


def test_extraction_filters_postings_and_supplies_the_mix():
    ps = [P(1), P(2), P(3), P(4)]
    ex = [PostingExtraction(posting_id="1", is_relevant=True, seniority="senior", remote=True),
          PostingExtraction(posting_id="2", is_relevant=True, seniority="senior", remote=False),
          PostingExtraction(posting_id="3", is_relevant=False, seniority="junior"),     # LLM says not the role
          PostingExtraction(posting_id="4", is_relevant=True, seniority="unknown")]
    s = run_stats(ps, ex)
    assert s.n_relevant == 4 and s.n_analysed == 3
    assert s.seniority_mix == {"senior": 2, "unknown": 1} and s.n_seniority_known == 2 and s.senior_share == 1.0
    assert s.remote_share == 0.5 and s.n_remote_known == 2


def test_without_extractions_seniority_and_remote_are_unknown_not_guessed():
    s = run_stats([P(1, title="Senior Data Analyst"), P(2)])
    assert s.seniority_mix == {"unknown": 2} and s.senior_share is None and s.remote_share is None


def test_contract_mix_uses_the_posting_fields():
    ps = [P(1, contract_type="permanent"), P(2, contract_time="full_time"), P(3, contract_type="contract", contract_time="part_time"), P(4)]
    assert run_stats(ps).contract_mix == {"permanent": 1, "full_time": 1, "contract part_time": 1, "unknown": 1}


def test_zero_postings():
    s = run_stats([])
    assert (s.n_relevant, s.n_analysed, s.distinct_employers) == (0, 0, 0)
    assert s.pay_disclosure is None and s.top5_concentration is None and s.staffing_share is None


def test_parse_created():
    assert parse_created("2026-12-01T10:00:00Z") == datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
    assert parse_created("2026-12-01T10:00:00").tzinfo is not None
    assert parse_created("garbage") is None and parse_created(None) is None


# ---------------------------------------------------------------- the fact registry

def facts_for(postings, extractions=(), currency="USD", market_count=321):
    pay = summarise_pay(postings, currency)
    s = compute_market_stats(postings, list(extractions), pay, n_fetched=len(postings), n_deduped=len(postings),
                             market_count=market_count, now=NOW)
    facts, ids = build_facts(s, postings, pay, NOW)
    return {f.label: f for f in facts}, ids, s


def test_facts_have_stable_sequential_ids_and_evidence():
    ps = [P(i, 1_000_000 + i * 100_000, 1_100_000 + i * 100_000, company=f"Co{i}", days_ago=i) for i in range(6)]
    facts, ids, _ = facts_for(ps, currency="INR", market_count=6)               # all 6 matches fetched: recency is reportable
    assert [f.id for f in facts.values()] == [f"F{i}" for i in range(1, len(facts) + 1)]
    med = facts["pay_median_annual"]
    assert med.n == 6 and med.evidence_ids == [p.id for p in ps] and med.display.startswith("₹")
    assert facts["share_posted_7d"].evidence_ids == ["0", "1", "2", "3", "4", "5"]
    assert ids["market_total"] == facts["market_total"].id and facts["market_total"].display == "6"


def test_recency_facts_exist_only_when_the_whole_market_was_fetched():
    ps = [P(i, company=f"Co{i}", days_ago=i) for i in range(6)]
    assert not {"share_posted_7d", "share_posted_14d", "median_posting_age_days"} & set(facts_for(ps, market_count=321)[0])
    assert {"share_posted_7d", "share_posted_14d", "median_posting_age_days"} <= set(facts_for(ps, market_count=6)[0])
    assert facts_for(ps, market_count=6)[2].whole_market_fetched and not facts_for(ps, market_count=None)[2].whole_market_fetched


def test_pay_facts_for_a_band():
    ps = [P(i, v, v) for i, v in enumerate([1_000_000, 1_200_000, 1_400_000, 1_600_000], 1)]
    facts, _, _ = facts_for(ps, currency="INR")
    assert facts["pay_median_annual"].display == "₹13 L"
    assert facts["pay_band_annual"].display == "₹11.5 L to ₹14.5 L"
    assert "pay_min_annual" not in facts
    assert facts["pay_median_annual"].confidence == "Low"       # only 4 values


def test_fewer_than_four_pay_values_give_a_low_confidence_range_and_no_median():
    facts, _, _ = facts_for([P(1, 50_000, 50_000), P(2, 70_000, 70_000)])
    assert "pay_median_annual" not in facts and "pay_band_annual" not in facts
    assert facts["pay_min_annual"].display == "$50,000" and facts["pay_max_annual"].display == "$70,000"
    assert facts["pay_min_annual"].confidence == facts["pay_max_annual"].confidence == "Low"


def test_no_salaries_still_reports_disclosure_but_no_pay_numbers():
    facts, _, _ = facts_for([P(1), P(2), P(3)])
    assert facts["pay_disclosure_share"].display == "0%" and "pay_stated_count" not in facts   # a zero count is no fact
    assert not [k for k in facts if k.startswith(("pay_median", "pay_q", "pay_min", "pay_max", "pay_band"))]


def test_predicted_pay_is_a_fact_but_never_a_pay_number():
    ps = [P(1, 900_000, 1_000_000, predicted="1"), P(2, 800_000, 900_000, predicted="1"), P(3)]
    facts, _, _ = facts_for(ps, currency="INR")
    assert facts["pay_predicted_excluded"].value == 2 and facts["pay_predicted_excluded"].evidence_ids == ["1", "2"]
    assert facts["pay_disclosure_share"].value == 0 and "pay_median_annual" not in facts


def test_outliers_become_a_fact_only_when_present():
    ps = [P(1, 1_000_000, 1_000_000), P(2, 60, 80)]
    facts, _, _ = facts_for(ps, currency="INR")
    assert facts["pay_outliers_dropped"].value == 1 and facts["pay_outliers_dropped"].evidence_ids == ["2"]
    assert "pay_outliers_dropped" not in facts_for([P(1, 1_000_000, 1_000_000)], currency="INR")[0]


def test_zero_postings_make_only_the_facts_that_can_be_computed():
    facts, ids, s = facts_for([])
    assert set(facts) == {"postings_analysed", "market_total"}          # nothing zero or trivial is created
    assert facts["postings_analysed"].value == 0 and facts["postings_analysed"].confidence == "Low"


def test_top_employer_confidence_needs_three_postings():
    many, _, _ = facts_for([P(i, company="Big Co") for i in range(40)])
    few, _, _ = facts_for([P(1, company="A"), P(2, company="B")] * 1 + [P(i, company=f"C{i}") for i in range(3, 40)])
    assert many["top_employer_name"].confidence == "High" and few["top_employer_name"].confidence == "Medium"
    assert many["top_employer_name"].display == "Big Co" and many["top_employer_postings"].display == "40"


def test_mix_facts_appear_only_with_extractions():
    ps = [P(i, company=f"C{i}") for i in range(12)]
    assert "senior_share" not in facts_for(ps)[0]
    ex = [PostingExtraction(posting_id=str(i), is_relevant=True, seniority="senior" if i % 2 else "junior") for i in range(12)]
    facts, _, _ = facts_for(ps, ex)
    assert facts["senior_share"].display == "50%" and facts["senior_share"].n == 12


@pytest.mark.parametrize("known,total,present", [
    (10, 20, True),        # exactly 10 known and half the postings
    (9, 12, False),        # high coverage but fewer than 10 known
    (10, 21, False),       # 10 known but under half
    (2, 2, False),         # a tiny sample, fully known
])
def test_the_seniority_fact_needs_ten_known_levels_covering_half_the_postings(known, total, present):
    ps = [P(i, company=f"C{i}") for i in range(total)]
    ex = [PostingExtraction(posting_id=str(i), is_relevant=True, seniority="senior" if i < known else "unknown") for i in range(total)]
    assert ("senior_share" in facts_for(ps, ex)[0]) is present


def test_signal_fact_ids_maps_outlook_signals_to_facts():
    facts, ids, _ = facts_for([P(i, company=f"C{i}", days_ago=1) for i in range(5)])
    m = signal_fact_ids(ids)
    assert m["market_count"] == ids["market_total"] and "velocity_7d" not in m
    assert "senior_share" not in m                       # no extractions, so no such fact


# ---------------------------------------------------------------- the real fixtures

def fixture_postings(name):
    rows = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))["results"]
    return [adzuna.to_posting(r) for r in rows]


def test_austin_fixture_pay_matches_the_known_split():
    ps = fixture_postings("austin_software_engineer")
    s = summarise_pay(ps, "USD")
    assert (s.stated, s.predicted_excluded) == (19, 31) and s.n_postings == 50
    assert s.disclosure_share == 19 / 50
    assert s.stats.n + s.outliers_dropped == 19 and s.stats.has_band
    assert 30_000 < s.stats.median < 600_000


def test_bangalore_fixture_has_almost_no_stated_pay():
    s = summarise_pay(fixture_postings("bangalore_data_analyst"), "INR")
    assert s.stated == 2 and s.predicted_excluded == 0 and not s.stats.has_band


def test_config_thresholds_match_the_plan():
    assert (config.CONF_HIGH_N, config.CONF_MEDIUM_N, config.PAY_IQR_RATIO_MAX) == (30, 10, 0.6)
    assert (config.OUTLOOK_HARD_SENIOR_SHARE, config.OUTLOOK_COMPETITIVE_MARKET_COUNT) == (0.5, 200)

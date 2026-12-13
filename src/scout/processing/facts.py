"""Fact registry and money formatting (PLAN section 6).

Every number the brief can mention is a Fact with an id (F1, F2, ...). The LLM only ever writes
`{F3}`; Python substitutes `display`. Each fact carries the posting ids behind it (evidence) and
a confidence tag. Pure Python; the clock is a parameter.
"""
from datetime import datetime

from scout import config
from scout.processing.confidence import confidence, employer_consistent, pay_consistent, skill_consistent
from scout.processing.dedupe import norm_company
from scout.processing.salary import PaySummary
from scout.processing.skills import lead_skill_rows, postings_with_any_skill
from scout.processing.stats import is_concentrated, is_staffing, parse_created
from scout.schemas import Fact, MarketStats, Posting


# ---------------------------------------------------------------- display formatting

def _trim(x: float, decimals: int) -> str:
    return f"{x:.{decimals}f}".rstrip("0").rstrip(".")


def format_money(amount: float, currency: str) -> str:
    """INR uses lakh/crore (Rs 12.5 L, Rs 1.25 Cr); $, pound and euro get symbols; other currencies use the code."""
    if currency == "INR":
        symbol = config.CURRENCY_SYMBOLS["INR"]
        if amount >= 1e7:
            return f"{symbol}{_trim(amount / 1e7, 2)} Cr"
        if amount >= 1e5:
            return f"{symbol}{_trim(amount / 1e5, 1)} L"
        return f"{symbol}{round(amount):,}"
    symbol = config.CURRENCY_SYMBOLS.get(currency)
    return f"{symbol}{round(amount):,}" if symbol else f"{currency} {round(amount):,}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def format_pct(share: float) -> str:
    return f"{round(share * 100)}%"


# Outlook signal name -> fact label, so a rating can point at the facts behind it.
SIGNAL_FACT_LABELS = {
    "market_count": "market_total", "distinct_employers": "distinct_employers",
    "senior_share": "senior_share", "pay_disclosure": "pay_disclosure_share",
}


def signal_fact_ids(label_to_id: dict[str, str]) -> dict[str, str]:
    return {sig: label_to_id[label] for sig, label in SIGNAL_FACT_LABELS.items() if label in label_to_id}


# ---------------------------------------------------------------- the registry

class _Registry:
    def __init__(self) -> None:
        self.facts: list[Fact] = []
        self.ids: dict[str, str] = {}   # label -> id

    def add(self, label, value, display, n=None, conf=None, evidence=None, directional=False) -> None:
        fact = Fact(id=f"F{len(self.facts) + 1}", label=label, value=value, display=display, n=n,
                    confidence=conf, evidence_ids=list(evidence or []), directional=directional)
        self.facts.append(fact)
        self.ids[label] = fact.id


def build_facts(stats: MarketStats, analysed: list[Posting], pay: PaySummary, now: datetime,
                skill_counts: dict[str, list[str]] | None = None) -> tuple[list[Fact], dict[str, str]]:
    """Returns (facts in a stable order, label -> fact id). Facts for things that cannot be
    computed (no postings, no pay, no dates) are simply not created: the brief can't cite them."""
    r = _Registry()
    n = stats.n_analysed
    all_ids = [p.id for p in analysed]
    cur = stats.currency

    # demand
    r.add("postings_analysed", n, str(n), n, confidence(n), all_ids)
    if stats.market_count is not None:
        r.add("market_total", stats.market_count, f"{stats.market_count:,}", n, confidence(n))
    if n:
        r.add("distinct_employers", stats.distinct_employers, str(stats.distinct_employers), n, confidence(n), all_ids)
    if stats.top_employers:
        top = stats.top_employers[0]
        top_ids = [p.id for p in analysed if norm_company(p.company) == top.name]
        # atomic: the name, the count and the share are separate facts, so prose can say
        # "Oracle posted 15 of the analysed roles" without repeating one fact twice
        r.add("top_employer_name", stats.top_employer_name, stats.top_employer_name, n,
              confidence(n, employer_consistent(top.count)), top_ids)
        r.add("top_employer_postings", top.count, str(top.count), n, confidence(n, employer_consistent(top.count)), top_ids)
        r.add("top_employer_share", stats.top_employer_share, format_pct(stats.top_employer_share), n,
              confidence(n, employer_consistent(top.count)), top_ids)
        in_top5 = {e.name for e in stats.top_employers}
        r.add("top5_employer_share", stats.top5_concentration, format_pct(stats.top5_concentration), n,
              confidence(n), [p.id for p in analysed if norm_company(p.company) in in_top5])
    if is_concentrated(stats):   # exists only when it is worth saying: a real sample dominated by one employer
        r.add("employer_concentration", stats.top_employer_share, format_pct(stats.top_employer_share), n,
              confidence(n, True), [p.id for p in analysed if norm_company(p.company) == stats.top_employers[0].name])
    if (stats.employer_spread is not None and stats.employer_spread >= config.SPREAD_RATIO
            and n >= config.SPREAD_MIN_POSTINGS):
        r.add("employer_spread", stats.employer_spread, format_pct(stats.employer_spread), n, confidence(n), all_ids)
    if stats.staffing_share:   # a 0% staffing share is not worth a fact
        r.add("staffing_agency_share", stats.staffing_share, format_pct(stats.staffing_share), n, confidence(n),
              [p.id for p in analysed if norm_company(p.company) and is_staffing(p.company)])

    # recency: only meaningful when the WHOLE market was fetched. Otherwise the sample is the newest postings and
    # "posted this week" is near 100% whatever the market is like, so no fact exists for a brief to lean on.
    if stats.n_dated and stats.whole_market_fetched:
        def within(days):
            out = []
            for p in analysed:
                c = parse_created(p.created)
                if c is not None and max((now - c).total_seconds() / 86400, 0.0) <= days:
                    out.append(p.id)
            return out
        r.add("share_posted_7d", stats.velocity_7d, format_pct(stats.velocity_7d), stats.n_dated,
              confidence(stats.n_dated), within(7))
        r.add("share_posted_14d", stats.share_14d, format_pct(stats.share_14d), stats.n_dated,
              confidence(stats.n_dated), within(14))
        r.add("median_posting_age_days", stats.median_age_days, f"{_trim(stats.median_age_days, 1)} days",
              stats.n_dated, confidence(stats.n_dated))

    # pay: how many disclose, what was excluded
    if stats.pay_disclosure is not None:
        r.add("pay_disclosure_share", stats.pay_disclosure, format_pct(stats.pay_disclosure), n, confidence(n),
              pay.stated_ids)
        if stats.pay_disclosed:
            r.add("pay_stated_count", stats.pay_disclosed, str(stats.pay_disclosed), n, confidence(n), pay.stated_ids)
    if stats.pay_predicted_excluded:
        r.add("pay_predicted_excluded", stats.pay_predicted_excluded, str(stats.pay_predicted_excluded), n,
              confidence(n), pay.predicted_ids)
    if stats.pay_outliers_dropped:
        r.add("pay_outliers_dropped", stats.pay_outliers_dropped, str(stats.pay_outliers_dropped), n,
              confidence(n), pay.outlier_ids)

    # pay: the numbers (employer-stated only)
    if stats.pay_n >= config.PAY_MIN_N_FOR_BAND:
        conf = confidence(stats.pay_n, pay_consistent(stats.pay_q1, stats.pay_median, stats.pay_q3))
        r.add("pay_median_annual", stats.pay_median, format_money(stats.pay_median, cur), stats.pay_n, conf, pay.used_ids)
        r.add("pay_q1_annual", stats.pay_q1, format_money(stats.pay_q1, cur), stats.pay_n, conf, pay.used_ids)
        r.add("pay_q3_annual", stats.pay_q3, format_money(stats.pay_q3, cur), stats.pay_n, conf, pay.used_ids)
        r.add("pay_band_annual", None, f"{format_money(stats.pay_q1, cur)} to {format_money(stats.pay_q3, cur)}",
              stats.pay_n, conf, pay.used_ids)
    elif stats.pay_n >= 1:   # fewer than 4: range only, always Low
        r.add("pay_min_annual", stats.pay_min, format_money(stats.pay_min, cur), stats.pay_n, "Low", pay.used_ids)
        r.add("pay_max_annual", stats.pay_max, format_money(stats.pay_max, cur), stats.pay_n, "Low", pay.used_ids)

    # skills: only those seen in >= 3 postings AND >= 10% of them (a singleton is not a trend). Coverage tells the
    # reader how much of the sample named any skill at all (excerpts are ~500 characters and often boilerplate).
    if n and stats.skills_coverage is not None:
        with_skills = postings_with_any_skill(skill_counts or {})
        r.add("skills_coverage", stats.skills_coverage, format_pct(stats.skills_coverage), n, confidence(n), with_skills)
    for row in lead_skill_rows(skill_counts or {}, n):     # top 5 by postings, each in >= 2; below the bar = directional
        r.add(f"skill:{row['name']}", row["share"], format_pct(row["share"]), n, row["confidence"], row["evidence_ids"],
              directional=row["directional"])

    # mix (only when LLM extractions provided it)
    if (stats.senior_share is not None and stats.n_seniority_known >= config.OUTLOOK_MIN_SENIORITY_KNOWN
            and stats.n_seniority_known / n >= config.OUTLOOK_MIN_SENIORITY_COVERAGE):   # >= 10 known AND >= 50% coverage
        r.add("senior_share", stats.senior_share, format_pct(stats.senior_share), stats.n_seniority_known,
              confidence(stats.n_seniority_known))
    if stats.remote_share is not None:
        r.add("remote_share", stats.remote_share, format_pct(stats.remote_share), stats.n_remote_known,
              confidence(stats.n_remote_known))
    return r.facts, r.ids

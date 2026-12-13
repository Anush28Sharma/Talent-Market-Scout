"""Hiring outlook: a deterministic, DEMAND-SIDE rubric (PLAN section 7).

The API has no supply data (candidate counts), so this is a proxy and the brief must say so.
The LLM later writes only a one-line reason, citing the facts named in `reason_fact_ids`.

Two deliberate departures from the first draft of the rubric, found on real fixtures:
- Posting recency is not a signal. Searches fetch the newest postings first (capped), so the share
  "posted this week" is near 100% whatever the market is like.
- Seniority only counts with enough coverage. A share over the few postings whose seniority is
  known (5 of 16 in one fixture) says little, so it is ignored below a minimum.
"""
from scout import config
from scout.processing.confidence import confidence
from scout.schemas import MarketStats, OutlookDecision

SIGNALS = ("market_count", "distinct_employers", "senior_share", "seniority_coverage", "pay_disclosure")


def _signals(stats: MarketStats) -> dict[str, float | int | None]:
    coverage = stats.n_seniority_known / stats.n_analysed if stats.n_analysed else None
    enough = (stats.n_seniority_known >= config.OUTLOOK_MIN_SENIORITY_KNOWN
              and coverage is not None and coverage >= config.OUTLOOK_MIN_SENIORITY_COVERAGE)
    return {
        "market_count": stats.market_count,
        "distinct_employers": stats.distinct_employers if stats.n_analysed else None,
        "senior_share": stats.senior_share if enough else None,   # None = not enough data to use
        "seniority_coverage": coverage,                             # shown for transparency, never a trigger
        "pay_disclosure": stats.pay_disclosure,
    }


def decide_outlook(stats: MarketStats, fact_ids: dict[str, str] | None = None) -> OutlookDecision:
    """`fact_ids` maps a signal name to its Fact id, so the decision can point at its evidence.
    A missing signal (None) can never satisfy a condition: no data does not trigger a rating."""
    s = _signals(stats)
    senior, market, employers = s["senior_share"], s["market_count"], s["distinct_employers"]

    hard = (senior is not None and senior >= config.OUTLOOK_HARD_SENIOR_SHARE
            and market is not None and market < config.OUTLOOK_HARD_MARKET_COUNT)
    competitive = (market is not None and market >= config.OUTLOOK_COMPETITIVE_MARKET_COUNT
                   and employers is not None and employers >= config.OUTLOOK_COMPETITIVE_EMPLOYERS)

    if hard:
        rating, used = "Hard to fill", ["senior_share", "market_count"]
    elif competitive:
        rating, used = "Competitive", ["market_count", "distinct_employers"]
    else:
        rating, used = "Favourable", ["market_count", "distinct_employers"]

    ids = fact_ids or {}
    return OutlookDecision(
        rating=rating,
        signals=s,
        reason_fact_ids=[ids[name] for name in used if name in ids],
        # own confidence: how much data stands behind it; without the total-match signal it cannot be High
        confidence=confidence(stats.n_analysed, consistent=market is not None),
    )

"""Analysis nodes. compute_stats turns postings into numbers and facts; decide_outlook rates demand.

All arithmetic is in processing/ (pure, unit-tested). These nodes only gather inputs and store results.
"""
from datetime import datetime, timezone

from scout import config
from scout.processing.facts import build_facts, signal_fact_ids
from scout.processing.outlook import decide_outlook as rate_outlook
from scout.processing.salary import summarise_pay
from scout.processing.stats import analysed_postings, compute_market_stats


def _now() -> datetime:
    """The clock, in one place so tests can pin it."""
    return datetime.now(timezone.utc)


def compute_stats(state):
    postings = state.get("postings", [])
    extractions = state.get("extractions", [])
    request = state.get("request")
    plan = state.get("plan")
    country = ((plan.country_code if plan else "") or (request.country_code if request else "") or "").lower()
    currency = config.COUNTRY_CURRENCY.get(country, "")
    notes: list[str] = []
    if request and request.currency and request.currency.upper() != currency:
        # No FX table yet: never show converted numbers we cannot back up.
        notes.append(f"Currency {request.currency.upper()} was requested, but amounts are shown in {currency or 'local currency'} (no FX conversion available)")

    now = _now()
    analysed = analysed_postings(postings, extractions)
    pay = summarise_pay(analysed, currency)
    stats = compute_market_stats(
        postings, extractions, pay,
        n_fetched=state.get("n_fetched", 0), n_deduped=state.get("n_deduped", 0),
        market_count=state.get("market_count"), now=now,
        skill_counts=state.get("skill_counts", {}), dropped_titles=state.get("dropped_titles", []),
        n_title_keep=state.get("n_title_keep"), uncertain_ids=state.get("uncertain_ids", []))
    facts, _ = build_facts(stats, analysed, pay, now, state.get("skill_counts"))
    return {"stats": stats, "facts": facts, "assumptions": notes}


def decide_outlook(state):
    ids = signal_fact_ids({f.label: f.id for f in state.get("facts", [])})
    return {"outlook": rate_outlook(state["stats"], ids)}

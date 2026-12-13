"""Demand, employer and mix statistics (PLAN section 6). Pure Python; the clock is a parameter.

`compute_market_stats` fills a MarketStats from the analysed postings. Seniority and remote come
from LLM extractions when they exist; without them they are counted as unknown, never guessed.
"""
import statistics
from collections import Counter
from datetime import datetime, timezone

from scout import config
from scout.processing.dedupe import norm, norm_company
from scout.processing.salary import PaySummary
from scout.processing.skills import postings_with_any_skill
from scout.schemas import EmployerCount, MarketStats, Posting, PostingExtraction


def parse_created(value: str | None) -> datetime | None:
    """Adzuna 'created' is ISO 8601 ('2026-12-01T10:00:00Z'). Bad or missing values give None."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def is_concentrated(stats: MarketStats) -> bool:
    """One employer holds >= 25% of a meaningful sample (>= 10 postings, the employer has >= 3 of them)."""
    return (stats.n_analysed >= config.CONCENTRATION_MIN_POSTINGS and stats.top_employer_count >= config.CONCENTRATION_MIN_TOP
            and (stats.top_employer_share or 0) >= config.CONCENTRATION_THRESHOLD)


def employer_display_names(postings: list[Posting]) -> dict[str, str]:
    """normalised employer key -> its most common original spelling ('ibm' -> 'IBM')."""
    spellings: dict[str, Counter] = {}
    for p in postings:
        key = norm_company(p.company)
        if key:
            spellings.setdefault(key, Counter())[p.company.strip()] += 1
    return {key: counts.most_common(1)[0][0] for key, counts in spellings.items()}


def is_staffing(company: str) -> bool:
    name = norm(company)
    return any(k in name for k in config.STAFFING_KEYWORDS)


def analysed_postings(postings: list[Posting], extractions: list[PostingExtraction]) -> list[Posting]:
    """Final stats use postings that pass BOTH relevance checks: the title filter (already applied)
    and the LLM's per-posting check. Postings with no extraction are kept (the check did not run)."""
    verdict = {e.posting_id: e.is_relevant for e in extractions}
    return [p for p in postings if verdict.get(p.id, True)]


def _share(n: int, total: int) -> float | None:
    return n / total if total else None


def top_titles(titles: list[str], stage: str, limit: int = 10) -> list[tuple[str, int, str]]:
    """Most common dropped titles as (title in its commonest spelling, count, stage). Case-insensitive."""
    groups: dict[str, Counter] = {}
    for title in titles:
        groups.setdefault(norm(title), Counter())[title.strip()] += 1
    rows = [(c.most_common(1)[0][0], sum(c.values()), stage) for c in groups.values()]
    return sorted(rows, key=lambda r: (-r[1], r[0].lower()))[:limit]


def dropped_by_llm_check(postings: list[Posting], extractions: list[PostingExtraction]) -> list[Posting]:
    verdict = {e.posting_id: e.is_relevant for e in extractions}
    return [p for p in postings if verdict.get(p.id, True) is False]


def compute_market_stats(
    postings: list[Posting],
    extractions: list[PostingExtraction],
    pay: PaySummary,
    *,
    n_fetched: int,
    n_deduped: int,
    market_count: int | None,
    now: datetime,
    skill_counts: dict[str, list[str]] | None = None,
    dropped_titles: list[str] | None = None,
    n_title_keep: int | None = None,
    uncertain_ids: list[str] | None = None,
) -> MarketStats:
    """`postings` = title-relevant postings. `pay` must have been summarised over the analysed ones.
    `dropped_titles` = titles the title filter removed (for the audit trail)."""
    analysed = analysed_postings(postings, extractions)
    by_id = {e.posting_id: e for e in extractions}

    # recency
    ages = []
    for p in analysed:
        created = parse_created(p.created)
        if created is not None:
            ages.append(max((now - created).total_seconds() / 86400, 0.0))

    # employers (blank names are unknown, not an employer)
    counts: Counter[str] = Counter()
    for p in analysed:
        key = norm_company(p.company)
        if key:
            counts[key] += 1
    with_employer = sum(counts.values())
    top = counts.most_common(config.TOP_EMPLOYERS_SHOWN)
    labels = employer_display_names(analysed)
    staffing_postings = sum(1 for p in analysed if norm_company(p.company) and is_staffing(p.company))

    # mix
    seniority = Counter(by_id[p.id].seniority if p.id in by_id else "unknown" for p in analysed)
    known_seniority = sum(n for k, n in seniority.items() if k != "unknown")
    remote_known = [by_id[p.id].remote for p in analysed if p.id in by_id and by_id[p.id].remote is not None]
    contract = Counter(
        " ".join(x for x in (p.contract_type, p.contract_time) if x) or "unknown" for p in analysed)

    llm_dropped = dropped_by_llm_check(postings, extractions)
    audit = (top_titles(dropped_titles or [], "title filter") + top_titles([p.title for p in llm_dropped], "LLM check"))
    audit = sorted(audit, key=lambda r: -r[1])[:10]
    with_skills = postings_with_any_skill(skill_counts or {})

    return MarketStats(
        n_fetched=n_fetched,
        n_deduped=n_deduped,
        n_relevant=len(postings),
        n_analysed=len(analysed),
        market_count=market_count,
        currency=pay.currency,
        pay_disclosed=pay.stated,
        pay_disclosure=pay.disclosure_share,
        pay_predicted_excluded=pay.predicted_excluded,
        pay_outliers_dropped=pay.outliers_dropped,
        pay_n=pay.stats.n,
        pay_median=pay.stats.median,
        pay_q1=pay.stats.q1,
        pay_q3=pay.stats.q3,
        pay_min=pay.stats.low,
        pay_max=pay.stats.high,
        n_dated=len(ages),
        velocity_7d=_share(sum(a <= 7 for a in ages), len(ages)),
        share_14d=_share(sum(a <= 14 for a in ages), len(ages)),
        median_age_days=statistics.median(ages) if ages else None,
        distinct_employers=len(counts),
        top_employers=[EmployerCount(name=n, label=labels.get(n, n.title()), count=c, staffing=is_staffing(n)) for n, c in top],
        top_employer_name=labels.get(top[0][0], top[0][0].title()) if top else None,
        top_employer_count=top[0][1] if top else 0,
        top_employer_share=_share(top[0][1], len(analysed)) if top else None,
        employer_spread=_share(len(counts), with_employer),
        n_with_skills=len(with_skills),
        skills_coverage=_share(len(with_skills), len(analysed)) if skill_counts is not None else None,
        n_title_keep=len(postings) - len(uncertain_ids or []) if n_title_keep is None else n_title_keep,
        n_title_uncertain=len(uncertain_ids or []),
        whole_market_fetched=market_count is not None and n_fetched >= market_count > 0,
        n_dropped_title=len(dropped_titles or []),
        n_dropped_llm=len(llm_dropped),
        top_dropped_titles=[f"{title} x{n} ({stage})" for title, n, stage in audit],
        top5_concentration=_share(sum(c for _, c in top), with_employer),
        staffing_share=_share(staffing_postings, with_employer),
        seniority_mix=dict(seniority),
        n_seniority_known=known_seniority,
        senior_share=_share(seniority.get("senior", 0), known_seniority),
        n_remote_known=len(remote_known),
        remote_share=_share(sum(1 for r in remote_known if r), len(remote_known)),
        contract_mix=dict(contract),
    )

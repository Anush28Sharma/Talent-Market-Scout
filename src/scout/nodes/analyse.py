"""Analysis nodes. STUB: counts only. TODO Day 2: salary stats, skills (Send batches), facts, outlook."""
from scout.schemas import MarketStats


def compute_stats(state):
    """TODO Day 2: pay median/IQR, skills, recency, employers, Fact registry. For now: counts."""
    postings = state.get("postings", [])
    predicted = sum(
        1 for p in postings
        if p.salary_is_predicted == "1" and (p.salary_min is not None or p.salary_max is not None))
    stats = MarketStats(
        n_fetched=state.get("n_fetched", 0),
        n_deduped=state.get("n_deduped", 0),
        n_relevant=len(postings),
        market_count=state.get("market_count"),
        pay_disclosed=sum(p.salary_disclosed for p in postings),
        pay_predicted_excluded=predicted,
    )
    return {"stats": stats, "facts": []}

"""Brief nodes. STUB: dumps counts. TODO Day 2: BriefDraft with {F#} placeholders, validate_brief, render."""
from scout import llm


def write_brief(state):
    """TODO Day 2: LLM prose from facts, validation, fallback template. For now: a counts dump."""
    s = state["stats"]
    req = state["request"]
    lines = [
        f"# Market brief (STUB): {req.role}, {req.location}",
        "",
        f"- Postings fetched: {s.n_fetched}",
        f"- After dedupe: {s.n_deduped}",
        f"- Relevant to the role: {s.n_relevant}",
        f"- Adzuna total matches (primary query): {s.market_count}",
        f"- With employer-stated pay: {s.pay_disclosed}",
        f"- Predicted pay excluded: {s.pay_predicted_excluded}",
        f"- Searches run: {len(state.get('searches_run', []))}; broaden rounds: {state.get('search_round', 0)}",
    ]
    if state.get("api_errors"):
        lines += ["", "API errors:"] + [f"- {e}" for e in state["api_errors"]]
    if state.get("assumptions"):
        lines += ["", "Assumptions:"] + [f"- {a}" for a in state["assumptions"]]
    return {"brief_markdown": "\n".join(lines), "llm_models": llm.models_summary()}

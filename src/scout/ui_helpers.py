"""Pure helpers for the Streamlit app (no streamlit import, so they are unit-tested directly)."""
import re
from collections import Counter

from langchain_core.messages import AIMessage

from scout.processing.skills import lead_skill_rows

# The pipeline as the user sees it: five stages, each covering several graph nodes.
STAGES: list[tuple[str, set[str]]] = [
    ("Understand", {"load_prefs", "intake", "assess_clarity", "ask_user", "apply_answers"}),
    ("Plan", {"plan_search", "review_plan"}),
    ("Search", {"search_agent", "tools", "count_tool_calls", "collect", "broaden"}),
    ("Analyse", {"extract_batch", "merge_skills", "compute_stats", "decide_outlook"}),
    ("Brief", {"write_brief", "validate_brief", "render", "save_prefs", "market_not_covered"}),
]
STAGE_NAMES = [name for name, _ in STAGES]


def stage_of(node: str) -> int | None:
    return next((i for i, (_, nodes) in enumerate(STAGES) if node in nodes), None)


def _tool_calls(update: dict) -> list[dict]:
    return [c for m in update.get("messages", []) if isinstance(m, AIMessage) for c in (m.tool_calls or [])]


def describe_update(node: str, update: dict | None) -> str | None:
    """One friendly line for the live activity log, or None for nodes not worth mentioning."""
    u = update or {}
    if node == "intake" and u.get("request"):
        r = u["request"]
        return f"Understood the request: {r.role or '?'} in {r.location or '?'}"
    if node == "assess_clarity" and u.get("clarity") is not None:
        return "The request is clear" if u["clarity"].is_clear else "A few details are missing: asking you"
    if node == "apply_answers" and u.get("request"):
        r = u["request"]
        return f"Updated the request: {r.role or '?'} in {r.location or '?'}"
    if node == "plan_search" and u.get("plan"):
        return "Search plan ready: " + ", ".join(u["plan"].title_variants)
    if node == "review_plan":
        return "Plan confirmed"
    if node == "search_agent":
        calls = _tool_calls(u)
        if calls:
            c = calls[0]["args"]
            where = c.get("where") or "the whole country"
            extra = f" (+{len(calls) - 1} more)" if len(calls) > 1 else ""
            return f"Searching Adzuna for “{c.get('what', '')}” in {where}{extra}"
        return None
    if node == "collect" and "n_fetched" in u:
        return f"{u['n_fetched']} postings fetched, {u['n_deduped']} unique, {len(u.get('postings', []))} match the role"
    if node == "broaden":
        return "Too few matches so far: broadening the search"
    if node == "extract_batch":
        return "Reading postings for skills and seniority"
    if node == "merge_skills":
        return f"{len(u.get('skill_counts', {}))} distinct skills identified"
    if node == "compute_stats":
        return "Computing pay and demand statistics"
    if node == "decide_outlook" and u.get("outlook"):
        return f"Hiring outlook: {u['outlook'].rating}"
    if node == "market_not_covered":
        return "This market is not covered: writing an explanatory brief instead of searching"
    if node == "write_brief":
        return "Writing the brief"
    if node == "validate_brief":
        return "Brief checked: every number traces to a fact" if u.get("brief") is not None else "Draft rejected: rewriting it"
    return None


_PAREN_SLASH = re.compile(r"\(([^()]*/[^()]*)\)")
_EXAMPLES = re.compile(r"for example:\s*([^)]+)\)", re.I)


def parse_options(question: str) -> list[str]:
    """Suggested answers found inside a question, e.g. '(Software / Mechanical / Civil)' or
    '(for example: Data Analyst, Nurse)'. Shown as one-click chips; the user can always type instead."""
    options: list[str] = []
    m = _PAREN_SLASH.search(question)
    if m:
        options = [o.strip(" ?.") for o in m.group(1).split("/")]
    else:
        m = _EXAMPLES.search(question)
        if m:
            options = [o.strip(" ?.") for o in m.group(1).split(",")]
    return list(dict.fromkeys(o for o in options if 0 < len(o) <= 40))[:6]


# ---------------------------------------------------------------- results

def facts_by_label(state) -> dict:
    return {f.label: f for f in state.get("facts", [])}


def kpi_cards(state) -> list[dict]:
    """The headline numbers, each a computed fact (never typed by a model)."""
    f, s = facts_by_label(state), state["stats"]
    if "pay_median_annual" in f:
        pay, pay_sub = f["pay_median_annual"].display, f"median of {s.pay_n} stated salaries"
    elif "pay_min_annual" in f:
        pay = f["pay_min_annual"].display if s.pay_min == s.pay_max else f"{f['pay_min_annual'].display} to {f['pay_max_annual'].display}"
        pay_sub = f"range from {s.pay_n} stated salar{'y' if s.pay_n == 1 else 'ies'}; too few for a median"
    else:
        pay, pay_sub = "Not enough data", "no usable stated salaries"
    top_name, top_share = s.top_employer_name, s.top_employer_share
    return [
        {"label": "Relevant postings", "value": str(s.n_analysed), "sub": f"of {s.n_fetched} fetched"},
        {"label": "Market size", "value": f["market_total"].display if "market_total" in f else "n/a",
         "sub": "total Adzuna matches"},
        {"label": "Median pay (annual)" if "pay_median_annual" in f else "Stated pay", "value": pay, "sub": pay_sub},
        {"label": "Pay transparency", "value": f["pay_disclosure_share"].display if "pay_disclosure_share" in f else "n/a",
         "sub": f"{s.pay_disclosed} of {s.n_analysed} postings state pay"},
        {"label": "Employers", "value": str(s.distinct_employers) if s.n_analysed else "n/a",
         "sub": f"{top_name} leads with {round(top_share * 100)}% of roles" if top_name else "distinct companies"},
    ]


def skill_rows(state, limit: int = 5) -> list[dict]:
    """The lead skills: top 5 by postings, each in >= 2 analysed postings; below 3 postings / 10% they are 'directional'."""
    n = state["stats"].n_analysed
    return [{"skill": r["name"], "share": r["share"], "postings": r["postings"], "directional": r["directional"],
             "confidence": r["confidence"]} for r in lead_skill_rows(state.get("skill_counts", {}), n)[:limit]]


def employer_rows(state) -> list[dict]:
    return [{"name": e.label or e.name.title(), "count": e.count, "staffing": e.staffing}
            for e in state["stats"].top_employers]


def posting_rows(state) -> list[dict]:
    """Evidence table: the analysed postings with what was extracted from each."""
    extractions = {e.posting_id: e for e in state.get("extractions", [])}
    counted: dict[str, list[str]] = {}
    for skill, ids in state.get("skill_counts", {}).items():
        for pid in ids:
            counted.setdefault(pid, []).append(skill)
    rows = []
    for p in state.get("postings", []):
        e = extractions.get(p.id)
        if e is not None and not e.is_relevant:
            continue                                   # the model's relevance check removed it: not part of the analysis
        rows.append({
            "Title": p.title, "Company": p.company, "Location": p.location,
            "Pay stated": "yes" if p.salary_disclosed else ("estimate only" if p.salary_is_predicted == "1" and p.salary_min else "no"),
            "Seniority": e.seniority if e else "unknown", "Skills": ", ".join(counted.get(p.id, [])),
            "Posted": (p.created or "")[:10], "Link": p.url or "",
        })
    return rows


def llm_call_summary(calls) -> dict[str, int]:
    return dict(Counter(c.model or ("unknown" if c.ok else "failed") for c in calls))

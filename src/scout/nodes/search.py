"""The search loop: search_agent -> tools -> count_tool_calls -> ... -> collect -> (broaden).

Who decides what (PLAN section 5): routers decide WHETHER to search again or broaden; the LLM
agent decides HOW (which query, which area, which window). If the agent makes no usable tool call
a deterministic ladder picks the query, so a round never silently does nothing.
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from scout import config, llm, prompts
from scout.adzuna import search_jobs
from scout.processing.dedupe import dedupe
from scout.processing.relevance import classify_title
from scout.schemas import SearchPlan, SearchRecord

TOOLS = [search_jobs]
# Tool errors come back as ToolMessages (search_jobs already returns them as text; this also
# covers anything unexpected), so a failed search never crashes the run.
tools = ToolNode(TOOLS, handle_tool_errors=True)

KICKOFF = "Round 1: run the searches described in the plan."


# ---------------------------------------------------------------- helpers (pure)

def query_key(args: dict) -> tuple:
    return (str(args.get("what", "")).strip().lower(), str(args.get("where", "")).strip().lower(),
            str(args.get("country", "")).strip().lower(), int(args.get("max_days_old", 30) or 30))


def _tool_calls(messages) -> list[dict]:
    return [c for m in messages if isinstance(m, AIMessage) for c in (m.tool_calls or [])]


def tried_queries(messages) -> list[tuple]:
    return [query_key(c["args"]) for c in _tool_calls(messages)]


def describe(key: tuple) -> str:
    what, where, country, days = key
    return f'"{what}" in {where or "(whole country)"} [{country}], last {days} days'


def ladder_calls(plan: SearchPlan, search_round: int, tried: list[tuple], limit: int) -> tuple[list[dict], str]:
    """Deterministic fallback: which queries to run if the agent made none. Returns (tool_calls, note)."""
    variants = plan.title_variants or [""]
    days = plan.max_days_old
    if search_round <= 0:
        candidates = [(variants[0], plan.location, days)]
        note = "The search agent made no tool call, so the planned first query was run"
    elif search_round == 1:
        candidates = [(v, plan.location, max(days, 30)) for v in variants[1:3]] or [(variants[0], plan.location, max(days, 60))]
        note = f"Broadened by the fallback ladder: added title variants {variants[1:3]}" if len(variants) > 1 \
            else "Broadened by the fallback ladder: extended the window to 60 days"
    else:
        candidates = [(variants[0], "", max(days, 60))]
        note = f"Broadened by the fallback ladder: searched all of '{plan.country_code}' for 60 days"
    calls = []
    for i, (what, where, d) in enumerate(candidates):
        args = {"what": what, "where": where, "country": plan.country_code, "max_days_old": d, "max_results": plan.target}
        if plan.exclusions:
            args["what_exclude"] = " ".join(plan.exclusions)
        if query_key(args) in tried or any(query_key(c["args"]) == query_key(args) for c in calls):
            continue
        calls.append({"name": "search_jobs", "args": args, "id": f"ladder-{search_round}-{i}", "type": "tool_call"})
    return calls[:limit], note if calls else ""


# ---------------------------------------------------------------- nodes

def search_agent(state):
    plan: SearchPlan = state["plan"]
    history = list(state.get("messages", []))
    used = state.get("tool_calls_this_round", 0)
    rnd = state.get("search_round", 0)
    remaining = max(config.MAX_TOOL_CALLS_PER_ROUND - used, 0)
    tried = tried_queries(history)

    system = SystemMessage(prompts.search_agent_system(
        plan.model_dump_json(), max_calls=config.MAX_TOOL_CALLS_PER_ROUND, round_no=rnd + 1, used=used,
        tried=[describe(k) for k in tried]))
    new: list = [] if history else [HumanMessage(KICKOFF)]
    notes: list[str] = []
    try:
        reply = llm.run_agent(TOOLS, [system, *history, *new], node="search_agent", tier="main")
    except Exception as e:  # noqa: BLE001 - fall back to the ladder below
        reply = AIMessage(content="")
        notes.append(f"LLM failed at search_agent ({type(e).__name__}: {str(e)[:150]}); used the fallback ladder")

    calls, seen = [], set(tried)
    for c in reply.tool_calls or []:  # quota guard + "don't repeat a query"
        k = query_key(c["args"])
        if k not in seen and len(calls) < remaining:
            calls.append(c)
            seen.add(k)
    if not calls and used == 0 and remaining:
        calls, note = ladder_calls(plan, rnd, tried, remaining)
        if note:
            notes.append(note)
    reply = AIMessage(content=reply.content or "", tool_calls=calls)
    return {"messages": [*new, reply], "assumptions": notes}


def count_tool_calls(state):
    """Count the ToolMessages the ToolNode just produced (everything after the last AIMessage)."""
    n = 0
    for m in reversed(state.get("messages", [])):
        if isinstance(m, ToolMessage):
            n += 1
        elif isinstance(m, AIMessage):
            break
    return {"tool_calls_this_round": state.get("tool_calls_this_round", 0) + n}


def collect(state):
    """Tool results -> deduped, title-relevant postings plus the run-note records (new searches only)."""
    messages = state.get("messages", [])
    args_by_id = {c["id"]: c["args"] for c in _tool_calls(messages)}
    records: list[SearchRecord] = []
    all_postings = []
    market_count = state.get("market_count")
    for m in (m for m in messages if isinstance(m, ToolMessage)):
        args = args_by_id.get(m.tool_call_id, {})
        art = m.artifact if isinstance(m.artifact, dict) else None
        error = art.get("error") if art else str(m.content)[:200]
        found = art["postings"] if art else []
        records.append(SearchRecord(
            query=str(args.get("what", "")), where=str(args.get("where", "")), country=str(args.get("country", "")),
            max_days_old=int(args.get("max_days_old", 30) or 30), returned=len(found), error=error))
        all_postings.extend(found)
        if market_count is None and art and not error and art.get("count"):
            market_count = art["count"]  # total for the first successful query = the demand signal

    plan: SearchPlan = state["plan"]
    request = state["request"]
    deduped = dedupe(all_postings).postings
    role = request.role or plan.title_variants[0]
    tier = {p.id: classify_title(p.title, role, plan.title_variants, plan.exclusions) for p in deduped}
    relevant = [p for p in deduped if tier[p.id] != "drop"]          # keep + uncertain (the model rules on uncertain)

    new_records = records[len(state.get("searches_run", [])):]  # earlier rounds are already recorded
    return {
        "postings": relevant,
        "dropped_titles": [p.title for p in deduped if tier[p.id] == "drop"],   # audit: removed by the title filter
        "uncertain_ids": [p.id for p in relevant if tier[p.id] == "uncertain"],
        "n_title_keep": sum(1 for p in relevant if tier[p.id] == "keep"),
        "n_fetched": len(all_postings),
        "n_deduped": len(deduped),
        "market_count": market_count,
        "searches_run": new_records,
        "api_errors": [f'"{r.query}" in {r.where or "(whole country)"}: {r.error}' for r in new_records if r.error],
    }


def broaden(state):
    """Start the next round: say what was tried and what to try, reset the per-round counter."""
    rnd = state.get("search_round", 0) + 1
    tried = [describe(k) for k in tried_queries(state.get("messages", []))]
    text = (
        f"Round {rnd + 1} of {config.MAX_BROADEN_RETRIES + 1}. Only {len(state.get('postings', []))} relevant "
        f"postings so far (want {config.MIN_RELEVANT_POSTINGS}). Already tried:\n"
        + "\n".join(f"- {t}" for t in tried)
        + "\nOptions: another title variant from the plan, a wider area (empty `where` = whole country) "
          "or a longer window (up to 60 days). Don't repeat a query."
    )
    return {"messages": [HumanMessage(text)], "search_round": rnd, "tool_calls_this_round": 0}

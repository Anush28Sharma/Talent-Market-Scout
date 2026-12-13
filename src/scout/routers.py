"""Routing decisions live here, in conditional edges, not inside nodes."""
from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.types import Send

from scout import config


def unsupported_market(state) -> bool:
    request = state.get("request")
    code = ((request.country_code if request else "") or "").strip().lower()
    return bool(code) and code not in config.SUPPORTED_COUNTRIES


def route_after_clarity(state) -> Literal["ask_user", "plan_search", "market_not_covered"]:
    if state["clarity"].is_clear:
        return "plan_search"
    if state.get("clarify_rounds", 0) >= config.MAX_CLARIFY_ROUNDS:
        # Out of questions. An unsupported market ends here with an explicit brief; anything else carries on
        # with the defaults assess_clarity already applied and logged.
        return "market_not_covered" if unsupported_market(state) else "plan_search"
    return "ask_user"


def route_after_plan(state) -> Literal["review_plan", "search_agent"]:
    """--auto-approve skips the plan-review pause. A plain flag in state, no exception handling."""
    return "search_agent" if state.get("auto_approve") else "review_plan"


def route_after_agent(state) -> Literal["tools", "collect"]:
    last = state["messages"][-1]
    has_calls = isinstance(last, AIMessage) and bool(last.tool_calls)
    if has_calls and state.get("tool_calls_this_round", 0) < config.MAX_TOOL_CALLS_PER_ROUND:
        return "tools"
    return "collect"


def route_after_tools(state) -> Literal["search_agent", "collect"]:
    """Quota used up: go straight to collect instead of paying for an LLM turn that can't call a tool."""
    if state.get("tool_calls_this_round", 0) >= config.MAX_TOOL_CALLS_PER_ROUND:
        return "collect"
    return "search_agent"


def chunked(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def route_after_collect(state) -> "Literal['broaden', 'compute_stats'] | list[Send]":
    """Too few postings -> broaden (while retries remain). None at all -> straight to stats (a Send
    with an empty list would stall the graph). Otherwise fan out one extract_batch per BATCH_SIZE postings."""
    postings = state.get("postings", [])
    rejected = any((r.error or "").startswith(("auth", "budget")) for r in state.get("searches_run", []))
    if (len(postings) < config.MIN_RELEVANT_POSTINGS and state.get("search_round", 0) < config.MAX_BROADEN_RETRIES
            and not rejected):   # bad credentials or an empty call budget: another query cannot succeed
        return "broaden"
    if not postings:
        return "compute_stats"
    role = state["request"].role
    uncertain = set(state.get("uncertain_ids", []))
    return [Send("extract_batch", {"batch": batch, "role": role,
                                   "keep_ids": [p.id for p in batch if p.id not in uncertain]})   # no model veto on these
            for batch in chunked(postings, config.BATCH_SIZE)]


def route_after_validate(state) -> Literal["write_brief", "render"]:
    """validate_brief sets `brief` once it has a valid one (the model's draft, or the template after
    the attempts ran out). Without it, the draft was rejected and write_brief tries again."""
    return "render" if state.get("brief") is not None else "write_brief"

"""Routing decisions live here, in conditional edges, not inside nodes."""
from typing import Literal

from langchain_core.messages import AIMessage

from scout import config


def route_after_clarity(state) -> Literal["ask_user", "plan_search"]:
    if state["clarity"].is_clear:
        return "plan_search"
    if state.get("clarify_rounds", 0) >= config.MAX_CLARIFY_ROUNDS:
        return "plan_search"  # assess_clarity already applied defaults and logged assumptions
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


def route_after_collect(state) -> Literal["broaden", "compute_stats"]:
    n = len(state.get("postings", []))
    if n < config.MIN_RELEVANT_POSTINGS and state.get("search_round", 0) < config.MAX_BROADEN_RETRIES:
        return "broaden"
    # TODO Day 2: with n > 0 return [Send("extract_batch", {...}) for each chunk of config.BATCH_SIZE].
    # n == 0 must go straight to compute_stats (a Send with an empty list would stall the graph).
    return "compute_stats"

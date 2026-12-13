"""Routing decisions live here, in conditional edges, not inside nodes."""
from typing import Literal

from scout import config


def route_after_clarity(state) -> Literal["ask_user", "plan_search"]:
    if state["clarity"].is_clear:
        return "plan_search"
    if state.get("clarify_rounds", 0) >= config.MAX_CLARIFY_ROUNDS:
        return "plan_search"  # assess_clarity already applied defaults and logged assumptions
    return "ask_user"

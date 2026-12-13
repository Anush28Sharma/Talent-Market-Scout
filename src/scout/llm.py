"""LLM access. Everything goes through init_chat_model, so changing provider is a config change.

Two tiers: "cheap" (Flash-Lite: intake, clarity, answer merge, extraction) and "main" (Flash:
planning, search agent, brief). Each tier falls back to the other one.
No temperature argument on purpose: gemini-3.8-flash ignores it (numbers come from Python anyway).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Literal, TypeVar

from langchain.chat_models import init_chat_model
from pydantic import BaseModel

from scout import config

T = TypeVar("T", bound=BaseModel)
Tier = Literal["main", "cheap"]
log = logging.getLogger("scout.llm")


@dataclass
class CallTiming:
    node: str
    tier: str
    seconds: float
    ok: bool


CALLS: list[CallTiming] = []  # every run() call since the last reset_timings()


def reset_timings() -> None:
    CALLS.clear()


def structured(schema: type[T], *, tier: Tier = "main", attempts: int = 2):
    """Runnable returning a validated `schema` object.

    The tier's model (with retry) goes first; if it still fails, the other tier's model takes over.
    Nodes call this as `llm.structured(...)` (module attribute) so tests can swap it for a fake.
    """
    # timeout: the Gemini client has none by default; max_retries=0 so retries are ours (visible, capped).
    opts = {"timeout": config.LLM_TIMEOUT_SECONDS, "max_retries": 0}
    names = {"main": config.MAIN_MODEL, "cheap": config.CHEAP_MODEL}
    first, second = (("main", "cheap") if tier == "main" else ("cheap", "main"))

    def build(which: str):
        return init_chat_model(names[which], **opts).with_structured_output(schema).with_retry(
            stop_after_attempt=attempts)

    return build(first).with_fallbacks([build(second)])


def run(schema: type[T], messages, *, node: str, tier: Tier = "main") -> T:
    """Invoke `structured(schema)` once and time it. `structured` is looked up at call time (patchable)."""
    start = time.perf_counter()
    ok = False
    try:
        result = structured(schema, tier=tier).invoke(messages)
        ok = True
        return result
    finally:
        seconds = time.perf_counter() - start
        CALLS.append(CallTiming(node, tier, seconds, ok))
        log.info("llm call node=%s tier=%s %.1fs %s", node, tier, seconds, "ok" if ok else "FAILED")

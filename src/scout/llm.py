"""LLM access: free tiers only, a fallback chain of models, all built with init_chat_model.

Chain (config.MODEL_CHAIN): Flash-Lite -> Flash 3.7 -> Flash 3.6 -> Groq gpt-oss-120b. Each model
has its own free quota. Any error (429/RESOURCE_EXHAUSTED, timeout, 503, bad output) moves straight
to the next model; only malformed structured output is retried once on the same model.
No temperature argument on purpose (gemini flash models ignore it; numbers come from Python).
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass
from typing import Literal, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from langchain_core.globals import set_llm_cache
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ValidationError

from scout import config

T = TypeVar("T", bound=BaseModel)
Tier = Literal["main", "cheap"]
log = logging.getLogger("scout.llm")

_cache_enabled = False


@dataclass
class CallTiming:
    node: str
    tier: str
    seconds: float
    ok: bool
    model: str | None = None  # the model that actually answered (None if every model failed)


CALLS: list[CallTiming] = []  # every run() call since the last reset_timings()


def reset_timings() -> None:
    CALLS.clear()


def available_models(tier: Tier = "main") -> list[str]:
    """The tier's chain, minus models whose provider API key is not set."""
    out = []
    for name in config.TIER_CHAIN[tier]:
        provider = name.split(":", 1)[0]
        if os.environ.get(config.PROVIDER_KEY_ENV.get(provider, "")):
            out.append(name)
    return out


def _maybe_enable_cache() -> None:
    """Opt-in dev cache: LLM_CACHE=1 stores every model response in .cache/llm.sqlite."""
    global _cache_enabled
    if _cache_enabled or os.environ.get("LLM_CACHE") != "1":
        return
    from scout.llm_cache import SQLiteCache
    set_llm_cache(SQLiteCache(config.LLM_CACHE_PATH))
    _cache_enabled = True


def _chain(make, tier: Tier, on_answer, start: int = 0):
    """Fallback chain over the tier's models. `make(chat_model)` wraps one model (structured output
    or bound tools). Any error moves to the next model; `on_answer(name)` fires for the winner."""
    _maybe_enable_cache()
    names = available_models(tier)[start:]   # start > 0 skips the models that already failed
    if not names:
        raise RuntimeError("No LLM API key is set: add GOOGLE_API_KEY and/or GROQ_API_KEY to .env")
    # max_retries=0: the client's own retries would repeat a 429 on the same model.
    opts = {"timeout": config.LLM_TIMEOUT_SECONDS, "max_retries": 0}

    def build(name: str):
        short = name.split(":", 1)[1]

        def record(result):
            if on_answer is not None:
                on_answer(short)
            return result

        return make(init_chat_model(name, **opts)) | RunnableLambda(record)

    chains = [build(n) for n in names]
    return chains[0].with_fallbacks(chains[1:]) if len(chains) > 1 else chains[0]


def structured(schema: type[T], *, tier: Tier = "main", attempts: int = 2, on_answer=None, start: int = 0):
    """Runnable returning a validated `schema` object, built from the tier's fallback chain.

    Only malformed output is retried on the same model; 429s, timeouts and 5xx fall through.
    Nodes call this as `llm.structured(...)` (module attribute) so tests can swap it for a fake.
    """
    def make(model):
        return model.with_structured_output(schema).with_retry(
            retry_if_exception_type=(ValidationError, OutputParserException), stop_after_attempt=attempts)

    return _chain(make, tier, on_answer, start)


def agent(tools: list, *, tier: Tier = "main", on_answer=None):
    """Runnable returning an AIMessage (maybe with tool_calls) from the tier's fallback chain."""
    return _chain(lambda model: model.bind_tools(tools), tier, on_answer)


def _timed(build, messages, node: str, tier: Tier):
    answered: list[str] = []
    start = time.perf_counter()
    ok = False
    try:
        result = build(answered.append).invoke(messages)
        ok = True
        return result
    finally:
        seconds = time.perf_counter() - start
        model = answered[-1] if answered else None
        CALLS.append(CallTiming(node, tier, seconds, ok, model))
        log.info("llm call node=%s model=%s %.1fs %s", node, model, seconds, "ok" if ok else "FAILED")


def run(schema: type[T], messages, *, node: str, tier: Tier = "main", start: int = 0) -> T:
    """Invoke `structured(schema)` once, timing it and recording which model answered.
    `structured` is looked up at call time, so tests can patch it."""
    return _timed(lambda cb: structured(schema, tier=tier, on_answer=cb, start=start), messages, node, tier)


def run_agent(tools: list, messages, *, node: str, tier: Tier = "main"):
    """Invoke the tool-calling chain once (timed). `agent` is looked up at call time (patchable)."""
    return _timed(lambda cb: agent(tools, tier=tier, on_answer=cb), messages, node, tier)


def models_summary() -> dict[str, str]:
    """node -> 'model xN' for the run notes (RunNotes.models)."""
    per_node: dict[str, Counter] = {}
    for c in CALLS:
        per_node.setdefault(c.node, Counter())[c.model or ("unknown" if c.ok else "none (all failed)")] += 1
    return {node: ", ".join(f"{m} x{n}" for m, n in counts.items()) for node, counts in per_node.items()}

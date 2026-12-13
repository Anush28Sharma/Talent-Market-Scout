"""Rebuild the analysis state from a saved live run (tests/fixtures/live_run_*.json): real postings, the
model's real extractions, no network and no LLM."""
import json
from datetime import datetime, timezone

from scout.nodes import analyse
from scout.nodes.analyse import compute_stats, decide_outlook
from scout.nodes.extract import merge_skills
from scout.schemas import ParsedRequest, Posting, PostingExtraction, SearchPlan
from tests.conftest import FIXTURES

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


def live_state(name: str, role: str, location: str, country: str, variants: list[str], *, n_fetched: int,
               n_deduped: int, market_count: int, extra: dict | None = None) -> dict:
    rows = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))["postings"] \
        if isinstance(json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8")), dict) \
        else json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    postings = [Posting.model_validate({k: r[k] for k in Posting.model_fields if k in r}) for r in rows]
    extractions = [PostingExtraction.model_validate(r["extraction"]) for r in rows if r.get("extraction")]
    state = {
        "postings": postings, "extractions": extractions, "n_fetched": n_fetched, "n_deduped": n_deduped,
        "market_count": market_count, "dropped_titles": [], "assumptions": [], "qa_log": [], "searches_run": [],
        "api_errors": [], "search_round": 0,
        "request": ParsedRequest(role=role, location=location, country_code=country),
        "plan": SearchPlan(title_variants=variants, location=location, country_code=country),
        **(extra or {}),
    }
    state.update(merge_skills(state))
    original, analyse._now = analyse._now, lambda: NOW
    try:
        state.update(compute_stats(state))
    finally:
        analyse._now = original
    state.update(decide_outlook(state))
    return state


def bangalore() -> dict:
    return live_state("live_run_bangalore", "data analyst", "bangalore", "in", ["Data Analyst", "Business Analyst"],
                      n_fetched=105, n_deduped=99, market_count=201)


def austin() -> dict:
    return live_state("live_run_austin", "software engineer", "Austin", "us", ["Software Engineer", "Software Developer"],
                      n_fetched=100, n_deduped=94, market_count=997)

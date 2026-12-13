"""write_brief -> validate_brief -> (retry | render) -> save_prefs.

write_brief: the LLM writes a BriefDraft (words + {F#} placeholders). validate_brief: Python checks
it; if invalid the router sends it back with the errors as feedback. Attempts 1-2 use the main
model, attempt 3 the next model in the chain, then a deterministic template. A valid MarketBrief
is always produced.
"""
from datetime import datetime, timezone

from scout import briefing, config, llm, prompts, render
from scout.processing.skills import lead_skills
from scout.schemas import BriefDraft

TOTAL_ATTEMPTS = config.BRIEF_PRIMARY_ATTEMPTS + config.BRIEF_FALLBACK_ATTEMPTS


def _plain(text: str) -> str:
    """Error text goes into the finished brief: it must never contain a {F#}-looking token."""
    return text.replace("{", "[").replace("}", "]")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def write_brief(state):
    attempt = state.get("brief_attempts", 0)
    stats = state["stats"]
    if stats.n_analysed == 0:  # nothing to write about: no LLM call, validate_brief builds the template
        return {"brief_draft": None, "brief_attempts": TOTAL_ATTEMPTS,
                "validation_errors": ["No relevant postings were found."]}
    messages = prompts.brief_messages(
        request_json=state["request"].model_dump_json(),
        qa=[(x.q, x.a) for x in state.get("qa_log", [])], assumptions=state.get("assumptions", []),
        facts=state["facts"], outlook=state["outlook"],
        lead_skills=lead_skills(state.get("skill_counts", {}), stats.n_analysed),
        errors=state.get("validation_errors") or None)
    start = 0 if attempt < config.BRIEF_PRIMARY_ATTEMPTS else 1   # last try goes to the next model
    try:
        draft = llm.run(BriefDraft, messages, node="write_brief", tier="main", start=start)
    except Exception as e:  # noqa: BLE001 - every model failed: go straight to the template
        return {"brief_draft": None, "brief_attempts": TOTAL_ATTEMPTS,
                "validation_errors": [f"LLM failed at write_brief ({type(e).__name__}: {str(e)[:150]})"]}
    return {"brief_draft": draft, "brief_attempts": attempt + 1}


def validate_brief(state):
    draft = state.get("brief_draft")
    attempts = state.get("brief_attempts", 0)
    errors: list[str] = list(state.get("validation_errors") or [])
    source_note = None
    if draft is not None:
        errors = briefing.validate_draft(draft, state["facts"], state["request"], state.get("skill_counts", {}),
                                          rating=state["outlook"].rating)
        if not errors:
            return {"brief": _assemble(draft, state, None), "validation_errors": [], "llm_models": llm.models_summary()}
        if attempts < TOTAL_ATTEMPTS:
            return {"validation_errors": errors, "brief_draft": None}   # router -> write_brief with these errors
        source_note = ("The prose was written from a template because the language model's draft did not pass "
                       f"validation after {attempts} attempts (last problem: {_plain(errors[0])}).")
    elif state["stats"].n_analysed == 0:
        source_note = "No relevant postings were found, so the brief was written from a template."
    else:
        source_note = ("The prose was written from a template because the language model was unavailable "
                       f"({_plain(errors[0]) if errors else 'no draft'}).")
    template = briefing.template_draft(state["facts"], state["request"], state["outlook"], state.get("skill_counts", {}))
    return {"brief": _assemble(template, state, source_note), "validation_errors": errors,
            "llm_models": llm.models_summary()}


def _assemble(draft, state, source_note):
    return briefing.assemble_brief(draft, {**state, "llm_models": llm.models_summary()}, _now(), source_note)


def render_brief(state):
    brief = state["brief"]
    return {"brief_json": brief.model_dump(mode="json"), "brief_markdown": render.brief_to_markdown(brief)}

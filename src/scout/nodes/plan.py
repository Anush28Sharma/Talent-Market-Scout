"""plan_search (LLM -> SearchPlan) and review_plan (human approves or edits it).

review_plan contains ONLY interrupt(): on resume LangGraph re-runs the node from its first line,
so anything before interrupt() would run twice. Validating the answer is pure Python and happens
after interrupt() returns, outside any try/except around the interrupt.
"""
import json

from langgraph.types import interrupt
from pydantic import ValidationError

from scout import config, llm, prompts
from scout.schemas import ParsedRequest, SearchPlan


def _is_abbreviation(variant: str, role: str) -> bool:
    """'swe', 'sde', 'ba': a lone short token is a jargon abbreviation, which job boards match badly."""
    v = variant.strip()
    return " " not in v and len(v) <= 4 and v.lower() != (role or "").strip().lower()


def _exclusions(plan: SearchPlan, req: ParsedRequest, user_text: str) -> list[str]:
    """Only intern/trainee/apprentice by default. Any other excluded word must come from the user's own words,
    and a seniority word ('senior', 'lead'...) is never excluded unless the user asked for it."""
    said = set(user_text.lower().replace(",", " ").split())
    kept = []
    for word in plan.exclusions:
        w = word.strip().lower()
        if not w or w in kept:
            continue
        if w in config.SENIORITY_EXCLUSION_WORDS and not (req.seniority or w in said):
            continue
        if w in config.DEFAULT_PLAN_EXCLUSIONS or w in said:
            kept.append(w)
    return kept or list(config.DEFAULT_PLAN_EXCLUSIONS)


def _clean_plan(plan: SearchPlan, req: ParsedRequest, user_text: str = "") -> SearchPlan:
    """Make the plan agree with the request: role first, request's place and country win, no abbreviations,
    and a fetch target of at least PLAN_TARGET_MIN."""
    variants: list[str] = []
    for v in [req.role or "", *plan.title_variants]:
        if v.strip() and v.strip().lower() not in {x.lower() for x in variants} and not _is_abbreviation(v, req.role or ""):
            variants.append(v.strip())
    return plan.model_copy(update={
        "target": min(max(plan.target, config.PLAN_TARGET_MIN), config.ADZUNA_MAX_RESULTS),
        "exclusions": _exclusions(plan, req, user_text),
        "title_variants": variants[:4] or [plan.location],
        "location": (req.location or plan.location or "").strip(),
        "country_code": (req.country_code or plan.country_code or "").strip().lower(),
    })


def default_plan(req: ParsedRequest, raw_request: str = "") -> SearchPlan:
    """Used when the LLM is unavailable: search the role as written."""
    role = req.role or raw_request.split(",")[0].strip() or "jobs"
    return SearchPlan(
        title_variants=[role], location=req.location or "", country_code=(req.country_code or "").lower(),
        target=config.PLAN_TARGET_DEFAULT, exclusions=list(config.DEFAULT_PLAN_EXCLUSIONS))


def plan_search(state):
    req: ParsedRequest = state["request"]
    notes: list[str] = []
    try:
        plan = llm.run(SearchPlan, prompts.plan_messages(req.model_dump_json(), state.get("assumptions", [])),
                       node="plan_search", tier="main")
    except Exception as e:  # noqa: BLE001 - a run must continue even if the LLM is down
        plan = default_plan(req, state.get("raw_request", ""))
        notes.append(f"LLM failed at plan_search ({type(e).__name__}: {str(e)[:150]}); searching the role as written")
    return {
        "plan": _clean_plan(plan, req, " ".join([state.get("raw_request", ""), *[x.a for x in state.get("qa_log", [])]])),
        "plan_approved": bool(state.get("auto_approve")),
        "assumptions": notes,
        "search_round": 0,
        "tool_calls_this_round": 0,
    }


def resolve_plan_review(original: SearchPlan, answer) -> dict:
    """Pure: turn the resume value into state updates. Invalid edits keep the original plan."""
    edited = answer.get("plan") if isinstance(answer, dict) else None
    plan, notes = original, []
    if edited is None:
        if isinstance(answer, dict) and answer.get("approve") is False:
            notes.append("Plan was not approved but no edit was given; the original plan was used")
    else:
        try:
            raw = json.loads(edited) if isinstance(edited, str) else edited
            plan = SearchPlan.model_validate(raw)
            plan = plan.model_copy(update={"country_code": plan.country_code.strip().lower(),
                                           "target": min(max(plan.target, config.PLAN_TARGET_MIN), config.ADZUNA_MAX_RESULTS)})
            if plan != original:
                notes.append("Search plan was edited by the user")
        except (ValueError, ValidationError) as e:  # json.JSONDecodeError is a ValueError
            plan = original
            notes.append(f"Plan edit was invalid ({type(e).__name__}) and ignored; the original plan was used")
    return {"plan": plan, "plan_approved": True, "assumptions": notes}


def review_plan(state):
    answer = interrupt({"type": "plan_review", "plan": state["plan"].model_dump()})
    return resolve_plan_review(state["plan"], answer)

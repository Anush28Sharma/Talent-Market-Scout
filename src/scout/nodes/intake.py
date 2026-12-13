"""intake: raw text -> ParsedRequest (LLM), with saved preferences filling the gaps."""
from scout import config, llm, prompts
from scout.schemas import ParsedRequest


def _naive_parse(text: str) -> ParsedRequest:
    """Fallback if the LLM is unavailable: 'Role, Location'."""
    role, _, location = text.partition(",")
    return ParsedRequest(role=role.strip() or None, location=location.strip() or None)


def intake(state):
    raw = state["raw_request"]
    prefs = state.get("prefs") or {}
    assumptions: list[str] = []
    try:
        request = llm.run(ParsedRequest, prompts.intake_messages(raw, prefs), node="intake", tier="cheap")
    except Exception as e:  # noqa: BLE001 - a run must continue even if the LLM is down
        request = _naive_parse(raw)
        assumptions.append(f"LLM failed at intake ({type(e).__name__}: {str(e)[:150]}); split the request on the first comma")

    updates = {}
    if request.country_code:
        updates["country_code"] = request.country_code.strip().lower()
    elif request.location and request.location.strip().lower() in config.COUNTRY_NAME_TO_CODE:
        updates["country_code"] = config.COUNTRY_NAME_TO_CODE[request.location.strip().lower()]
    elif request.location and request.location.split(",")[0].strip().lower() in config.KNOWN_UNSUPPORTED_PLACES:
        updates["country_code"] = config.KNOWN_UNSUPPORTED_PLACES[request.location.split(",")[0].strip().lower()]
    for field in ("currency", "pay_period"):
        if getattr(request, field) is None and prefs.get(field):
            updates[field] = prefs[field]
            assumptions.append(f"{field} '{prefs[field]}' taken from saved preference")
    request = request.model_copy(update=updates)
    return {"request": request, "assumptions": assumptions}

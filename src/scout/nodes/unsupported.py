"""market_not_covered: the request is for a country Adzuna does not cover and the user did not pick another.

No search, no model call: an explicit brief saying so (not a generic "no data" brief), then render and save as usual.
"""
from datetime import datetime, timezone

from scout import config
from scout.briefing import smart_title
from scout.schemas import (
    Fact, HiringOutlook, Insight, MarketBrief, MarketStats, Recommendations, RunNotes,
)


def market_not_covered(state):
    req = state["request"]
    code = (req.country_code or "").lower()
    name, supported = config.country_name(code), config.supported_markets_text()
    role, place = smart_title(req.role or "this role"), smart_title(req.location or name)
    facts = [
        Fact(id="F1", label="requested_market", value=code, display=name),
        Fact(id="F2", label="supported_market_count", value=len(config.SUPPORTED_COUNTRIES),
             display=str(len(config.SUPPORTED_COUNTRIES))),
    ]
    reason = f"{name} is not covered by our job data source (Adzuna), so no postings were searched."
    insights = [
        Insight(dimension="demand", fact_ids=["F1"], statement=f"No demand figures are available: {reason}"),
        Insight(dimension="compensation", fact_ids=["F1"], statement=f"No pay figures are available for {name}."),
        Insight(dimension="other", fact_ids=["F2"], statement=f"Supported markets ({len(config.SUPPORTED_COUNTRIES)}): {supported}."),
    ]
    brief = MarketBrief(
        role=role, location=place,
        summary=f"Market not covered: we can't produce a hiring brief for {role} in {place}. {reason}",
        insights=insights,
        recommendations=Recommendations(
            job_title=role,
            rationale=f"No recommendation can be made without data. To get a brief, ask again for one of the supported markets: {supported}."),
        hiring_outlook=HiringOutlook(rating="Not assessed", reason=f"Not assessed: {name} is outside the supported markets.",
                                     confidence="Low"),
        run_notes=RunNotes(
            questions_and_answers=list(state.get("qa_log", [])),
            assumptions=list(state.get("assumptions", [])),
            data_caveats=[f"Market not covered: {name} is not one of Adzuna's {len(config.SUPPORTED_COUNTRIES)} supported markets. "
                          "No search was run and no statistics were computed."],
            models=dict(state.get("llm_models", {})),
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )
    return {"brief": brief, "facts": facts, "stats": MarketStats(), "market_covered": False}

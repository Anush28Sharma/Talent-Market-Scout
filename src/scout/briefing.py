"""Validate the LLM's BriefDraft, build a template draft, and assemble the final MarketBrief.

The LLM writes words and {F#} placeholders only. Everything numeric, every confidence tag, the
salary band, the outlook rating and the run notes are filled in here by Python. If the model cannot
produce a valid draft, `template_draft` writes one from the facts, so a run always ends with a
valid brief.
"""
import re
from datetime import datetime

from scout import config
from scout.processing.facts import plural
from scout.render import substitute
from scout.schemas import (
    BriefDraft, Fact, HiringOutlook, Insight, InsightDraft, MarketBrief, ParsedRequest, Recommendations,
    RunNotes, SalaryBand,
)

PLACEHOLDER = re.compile(r"\{(F\d+)\}")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_CONF_ORDER = {"Low": 0, "Medium": 1, "High": 2}


# ---------------------------------------------------------------- validation

def _allowed_digit_words(request: ParsedRequest, skill_counts: dict) -> set[str]:
    """Words containing digits that may appear: the role, the place and skill names (e.g. 'Web3', 'S3')."""
    text = " ".join([request.role or "", request.location or "", *skill_counts])
    return {w.strip(".,;:!?()[]\"'").lower() for w in text.split() if any(c.isdigit() for c in w)}


def required_dimensions(facts: list[Fact]) -> set[str]:
    labels = {f.label for f in facts}
    has_postings = any(f.label == "postings_analysed" and f.value for f in facts)
    required = {"demand"} if has_postings else set()
    if labels & {"pay_median_annual", "pay_min_annual"}:
        required.add("compensation")
    if any(label.startswith("skill:") for label in labels):
        required.add("skills")
    return required


def validate_draft(draft: BriefDraft, facts: list[Fact], request: ParsedRequest, skill_counts: dict) -> list[str]:
    """Every problem found, worded so the model can fix it. Empty list = valid."""
    ids = {f.id for f in facts}
    allowed = _allowed_digit_words(request, skill_counts)
    errors: list[str] = []

    texts = [("summary", draft.summary), ("rationale", draft.rationale), ("outlook_reason", draft.outlook_reason)]
    texts += [(f"insight {i}", ins.statement) for i, ins in enumerate(draft.insights, 1)]
    for where, text in texts:
        for pid in dict.fromkeys(PLACEHOLDER.findall(text)):
            if pid not in ids:
                errors.append(f"{where}: {{{pid}}} does not exist in the FACTS table; use only listed ids")
        rest = PLACEHOLDER.sub(" ", text)
        if "{" in rest or "}" in rest:
            errors.append(f"{where}: malformed placeholder; write numbers exactly like {{F3}}")
        for word in rest.split():
            if any(c.isdigit() for c in word) and word.strip(".,;:!?()[]\"'").lower() not in allowed:
                errors.append(f"{where}: raw number '{word}' written; remove it or use a {{F#}} placeholder")

    for i, ins in enumerate(draft.insights, 1):
        if not ins.fact_ids:
            errors.append(f"insight {i}: cites no fact; list the fact_ids it uses")
        for fid in ins.fact_ids:
            if fid not in ids:
                errors.append(f"insight {i}: fact_ids lists {fid}, which does not exist")
        for pid in dict.fromkeys(PLACEHOLDER.findall(ins.statement)):
            if pid in ids and pid not in ins.fact_ids:
                errors.append(f"insight {i}: the sentence uses {{{pid}}} but fact_ids does not list {pid}")

    sentences = [s for s in _SENTENCE_END.split(draft.summary.strip()) if s]
    if not config.SUMMARY_MIN_SENTENCES <= len(sentences) <= config.SUMMARY_MAX_SENTENCES:
        errors.append(f"summary has {len(sentences)} sentences; it must have "
                      f"{config.SUMMARY_MIN_SENTENCES} to {config.SUMMARY_MAX_SENTENCES}")

    covered = {ins.dimension for ins in draft.insights}
    for dim in sorted(required_dimensions(facts) - covered):
        errors.append(f"no insight covers '{dim}', which has facts; add one")
    return errors


# ---------------------------------------------------------------- deterministic template

def lead_skills(skill_counts: dict[str, list[str]]) -> list[str]:
    return list(skill_counts)[: config.MAX_LEAD_SKILLS]   # skill_counts is ordered by count, descending


def template_draft(facts: list[Fact], request: ParsedRequest, outlook, skill_counts: dict) -> BriefDraft:
    """A draft written from the facts with no LLM. Passes validate_draft by construction."""
    f = {x.label: x.id for x in facts}
    role, place = request.role or "this role", request.location or "this location"

    def ref(*labels):
        return [f[label] for label in labels if label in f]

    if "postings_analysed" not in f:   # defensive: compute_stats always makes it
        raise ValueError("facts must include postings_analysed")
    n = next(x.value for x in facts if x.label == "postings_analysed")
    p1 = f["postings_analysed"]

    insights: list[InsightDraft] = []
    if not n:
        summary = (f"No relevant {role} postings were found in {place}, so no market statistics are available. "
                   f"Only {{{p1}}} postings could be analysed; try a broader title or location.")
        insights = [
            InsightDraft(dimension="demand", fact_ids=[p1],
                         statement=f"Insufficient data: {{{p1}}} relevant postings were analysed."),
            InsightDraft(dimension="compensation", fact_ids=[p1],
                         statement=f"No pay figures can be given because {{{p1}}} postings were available."),
            InsightDraft(dimension="skills", fact_ids=[p1],
                         statement=f"No skills can be reported because {{{p1}}} postings were available."),
        ]
        return BriefDraft(summary=summary, insights=insights,
                          rationale=f"With no relevant postings there is no evidence to recommend a title or skills beyond {role}.",
                          outlook_reason=f"Insufficient data: only {{{p1}}} relevant postings were analysed.")

    market = ref("market_total")
    demand = f"{{{p1}}} relevant postings were analysed" + (f" out of {{{market[0]}}} total matches." if market else ".")
    insights.append(InsightDraft(dimension="demand", fact_ids=[p1, *market], statement=demand))
    emp = ref("distinct_employers", "top_employer")
    if len(emp) == 2:
        insights.append(InsightDraft(dimension="demand", fact_ids=emp,
                                     statement=f"Postings come from {{{emp[0]}}} distinct employers; the largest is {{{emp[1]}}}."))
    share = ref("pay_disclosure_share")
    if "pay_median_annual" in f:
        cited = ref("pay_median_annual", "pay_band_annual", "pay_disclosure_share")
        text = f"Median stated annual pay is {{{f['pay_median_annual']}}}, with a typical range of {{{f['pay_band_annual']}}}."
        if share:
            text += f" Only {{{share[0]}}} of postings state pay."
        insights.append(InsightDraft(dimension="compensation", fact_ids=cited, statement=text))
    elif "pay_min_annual" in f:
        insights.append(InsightDraft(
            dimension="compensation", fact_ids=ref("pay_min_annual", "pay_max_annual"),
            statement=f"Stated pay ranges from {{{f['pay_min_annual']}}} to {{{f['pay_max_annual']}}}, but very few postings state pay."))
    elif share:
        insights.append(InsightDraft(dimension="compensation", fact_ids=share,
                                     statement=f"Pay is rarely stated: only {{{share[0]}}} of postings include it."))
    top_skills = [x for x in facts if x.label.startswith("skill:")][:3]
    if top_skills:
        names = ", ".join(f"{x.label[6:]} ({{{x.id}}})" for x in top_skills)
        insights.append(InsightDraft(dimension="skills", fact_ids=[x.id for x in top_skills],
                                     statement=f"The most requested skills are {names}."))
    recency = ref("share_posted_7d")
    if recency:
        insights.append(InsightDraft(dimension="other", fact_ids=recency,
                                     statement=f"{{{recency[0]}}} of the postings fetched were posted in the last week."))
    while len(insights) < 3:   # pad from always-available facts so the minimum of three insights holds
        insights.append(InsightDraft(dimension="other", fact_ids=[p1],
                                     statement=f"This brief rests on {{{p1}}} analysed postings."))

    summary = (f"This brief covers {{{p1}}} relevant {role} postings in {place}. "
               + (f"Adzuna reports {{{market[0]}}} total matches for the search." if market
                  else "No total match count was available."))
    skills = ", ".join(lead_skills(skill_counts)) or "no clearly requested skills"
    return BriefDraft(
        summary=summary, insights=insights[:8],
        rationale=f"{role} is the title searched; the most requested skills in the postings were {skills}.",
        outlook_reason=("Rated on demand signals only: "
                        + ", ".join(f"{{{i}}}" for i in outlook.reason_fact_ids) + ".") if outlook.reason_fact_ids
        else "Rated on demand signals only; too little data for a stronger reason.")


# ---------------------------------------------------------------- assembling the MarketBrief

def _weakest(levels: list[str | None]) -> str | None:
    known = [x for x in levels if x]
    return min(known, key=_CONF_ORDER.__getitem__) if known else None


def _data_caveats(state, source_note: str | None) -> list[str]:
    s = state["stats"]
    notes = [
        "Skills come from the job title and a truncated excerpt (about 500 characters) of each posting, so niche skills are undercounted.",
        "The hiring outlook is a demand-side proxy; Adzuna provides no candidate supply data.",
        "Postings are fetched newest first and capped, so posting-age figures are upper bounds on how fresh the market is.",
    ]
    if s.pay_predicted_excluded:
        notes.append(f"{plural(s.pay_predicted_excluded, 'posting')} carried Adzuna-estimated pay; it was excluded from every pay statistic.")
    if s.pay_outliers_dropped:
        notes.append(f"{plural(s.pay_outliers_dropped, 'stated salary').replace('salarys', 'salaries')} implausible for the detected pay period, dropped.")
    if s.pay_n < config.PAY_MIN_N_FOR_BAND:
        notes.append("Too few postings state pay to give a salary band.")
    if s.n_analysed == 0:
        notes.append("No relevant postings were found, so no statistics are available.")
    elif s.n_analysed < config.CONF_HIGH_N:
        notes.append(f"Only {plural(s.n_analysed, 'relevant posting')} {'was' if s.n_analysed == 1 else 'were'} analysed; treat the results as indicative.")
    if source_note:
        notes.append(source_note)
    return notes


def assemble_brief(draft: BriefDraft, state, now: datetime, source_note: str | None = None) -> MarketBrief:
    """Python fills everything the LLM must not: confidence, counts, evidence, band, rating, run notes."""
    facts: list[Fact] = state["facts"]
    by_id = {f.id: f for f in facts}
    stats, outlook, request = state["stats"], state["outlook"], state["request"]
    skill_counts = state.get("skill_counts", {})

    insights = []
    for ins in draft.insights:
        cited = [by_id[i] for i in ins.fact_ids if i in by_id]
        evidence = list(dict.fromkeys(e for f in cited for e in f.evidence_ids))
        ns = [f.n for f in cited if f.n is not None]
        insights.append(Insight(
            dimension=ins.dimension, statement=substitute(ins.statement, facts), fact_ids=ins.fact_ids,
            confidence=_weakest([f.confidence for f in cited]), postings_count=min(ns) if ns else None,
            evidence_ids=evidence))

    band, band_note = None, ""
    if stats.pay_q1 is not None and stats.pay_q3 is not None:
        band = SalaryBand(low=stats.pay_q1, high=stats.pay_q3, currency=stats.currency, period="annual",
                          basis=f"IQR of {stats.pay_n} postings with employer-stated pay")
    else:
        band_note = (f" No salary band is given: only {plural(stats.pay_n, 'posting')} state{'s' if stats.pay_n == 1 else ''} usable pay "
                     f"(at least {config.PAY_MIN_N_FOR_BAND} are needed).")

    notes = RunNotes(
        questions_and_answers=list(state.get("qa_log", [])),
        searches=list(state.get("searches_run", [])),
        postings_fetched=stats.n_fetched, postings_deduped=stats.n_deduped,
        postings_relevant=stats.n_relevant, postings_analysed=stats.n_analysed,
        pay_disclosed=stats.pay_disclosed, pay_predicted_excluded=stats.pay_predicted_excluded,
        retries_used=state.get("search_round", 0), api_errors=list(state.get("api_errors", [])),
        assumptions=list(state.get("assumptions", [])), data_caveats=_data_caveats(state, source_note),
        models=dict(state.get("llm_models", {})), generated_at=now.isoformat(timespec="seconds"),
    )
    return MarketBrief(
        role=request.role or "Unknown role", location=request.location or "Unknown location",
        summary=substitute(draft.summary, facts), insights=insights,
        recommendations=Recommendations(
            job_title=request.role or "Unknown role", salary_band=band, lead_skills=lead_skills(skill_counts),
            rationale=substitute(draft.rationale, facts) + band_note),
        hiring_outlook=HiringOutlook(rating=outlook.rating, reason=substitute(draft.outlook_reason, facts),
                                     confidence=outlook.confidence),
        run_notes=notes,
    )

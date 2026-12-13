"""Validate the LLM's BriefDraft, build a template draft, and assemble the final MarketBrief.

The LLM writes words and {F#} placeholders only. Everything numeric, every confidence tag, the
salary band, the outlook rating and the run notes are filled in here by Python. If the model cannot
produce a valid draft, `template_draft` writes one from the facts, so a run always ends with a
valid brief.
"""
import re
from collections import Counter
from datetime import datetime

from scout import config
from scout.processing.facts import plural
from scout.processing.skills import lead_skills, qualifying_skills
from scout.processing.stats import is_concentrated
from scout.render import substitute
from scout.schemas import (
    BriefDraft, Fact, HiringOutlook, Insight, InsightDraft, MarketBrief, ParsedRequest, Recommendations,
    RunNotes, SalaryBand,
)

PLACEHOLDER = re.compile(r"\{(F\d+)\}")
_CURRENCY_BEFORE = re.compile(r"[$£€₹]\s?\{F\d+\}")      # $ £ € ₹ typed before a placeholder
_COUNT_PHRASE = re.compile(r"\bcount\s*\{F\d+\}", re.IGNORECASE)         # "count {F2}" reads as "count 20"
_PAREN_DUPLICATE = re.compile(r"\{F\d+\}\s*\(\s*\{F\d+\}\s*\)")          # "{F7} ({F8})": the "X with X" pattern
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_CONF_ORDER = {"Low": 0, "Medium": 1, "High": 2}
# A zero is only worth a sentence for these (nobody states pay IS the finding). Any other zero is trivial.
_ZERO_IS_MEANINGFUL = {"postings_analysed", "pay_disclosure_share"}


def smart_title(text: str) -> str:
    """Capitalise lower-case words ('software engineer' -> 'Software Engineer'); leave 'SWE', 'iOS', 'DevOps' alone."""
    return " ".join(w.capitalize() if w.islower() else w for w in (text or "").split())


# ---------------------------------------------------------------- validation

def _allowed_digit_words(request: ParsedRequest, skill_counts: dict) -> set[str]:
    """Words containing digits that may appear: the role, the place and skill names (e.g. 'Web3', 'S3')."""
    text = " ".join([request.role or "", request.location or "", *skill_counts])
    return {w.strip(".,;:!?()[]\"'").lower() for w in text.split() if any(c.isdigit() for c in w)}


def _value(facts: list[Fact], label: str):
    return next((f.value for f in facts if f.label == label), None)


def _analysed(facts: list[Fact]) -> int:
    return int(_value(facts, "postings_analysed") or 0)


def required_dimensions(facts: list[Fact]) -> set[str]:
    labels = {f.label for f in facts}
    required = {"demand"} if _analysed(facts) else set()
    if labels & {"pay_median_annual", "pay_min_annual"}:
        required.add("compensation")
    if _analysed(facts) and ("skills_coverage" in labels or any(label.startswith("skill:") for label in labels)):
        required.add("skills")
    return required


def is_trivial(fact: Fact) -> bool:
    return fact.value == 0 and fact.label not in _ZERO_IS_MEANINGFUL


def concentrated(facts: list[Fact]) -> bool:
    return any(f.label == "employer_concentration" for f in facts)


def validate_draft(draft: BriefDraft, facts: list[Fact], request: ParsedRequest, skill_counts: dict) -> list[str]:
    """Every problem found, worded so the model can fix it. Empty list = valid."""
    ids = {f.id for f in facts}
    by_id = {f.id: f for f in facts}
    has_data = _analysed(facts) > 0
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
        if _CURRENCY_BEFORE.search(text):
            errors.append(f"{where}: a currency symbol is written next to a placeholder; the placeholder already "
                          "includes the symbol, so remove yours")
        if _COUNT_PHRASE.search(text):
            errors.append(f"{where}: do not write 'count {{F#}}'; say what is being counted in plain words")
        if _PAREN_DUPLICATE.search(text):
            errors.append(f"{where}: a placeholder followed by another in brackets repeats the same information; "
                          "use each fact once")
        for sentence in _SENTENCE_END.split(text.strip()):
            repeated = [pid for pid, n in Counter(PLACEHOLDER.findall(sentence)).items() if n > 1]
            if repeated:
                errors.append(f"{where}: {{{repeated[0]}}} appears twice in one sentence; use each fact once per sentence")

    for i, ins in enumerate(draft.insights, 1):
        if not ins.fact_ids:
            errors.append(f"insight {i}: cites no fact; list the fact_ids it uses")
        for fid in ins.fact_ids:
            if fid not in ids:
                errors.append(f"insight {i}: fact_ids lists {fid}, which does not exist")
        for pid in dict.fromkeys(PLACEHOLDER.findall(ins.statement)):
            if pid in ids and pid not in ins.fact_ids:
                errors.append(f"insight {i}: the sentence uses {{{pid}}} but fact_ids does not list {pid}")
        cited = [by_id[x] for x in ins.fact_ids if x in by_id]
        if has_data and cited and all(is_trivial(f) for f in cited):
            errors.append(f"insight {i}: it is about a zero or trivial fact ({cited[0].label}); drop that insight")

    sentences = [s for s in _SENTENCE_END.split(draft.summary.strip()) if s]
    if not config.SUMMARY_MIN_SENTENCES <= len(sentences) <= config.SUMMARY_MAX_SENTENCES:
        errors.append(f"summary has {len(sentences)} sentences; it must have "
                      f"{config.SUMMARY_MIN_SENTENCES} to {config.SUMMARY_MAX_SENTENCES}")
    if has_data and len(set(PLACEHOLDER.findall(draft.summary))) < 2:
        errors.append("summary must state at least two findings, each using a different fact placeholder")
    if has_data and not PLACEHOLDER.search(draft.rationale):
        errors.append("rationale must cite at least one specific fact with a placeholder")

    covered = {ins.dimension for ins in draft.insights}
    for dim in sorted(required_dimensions(facts) - covered):
        errors.append(f"no insight covers '{dim}', which has facts; add one")
    if concentrated(facts):
        names = {f.id for f in facts if f.label in ("employer_concentration", "top_employer_share", "top_employer_postings", "top_employer_name")}
        if not any(names & set(ins.fact_ids) for ins in draft.insights):
            errors.append("one employer has a large share of the postings: add an insight about that concentration "
                          "(use the top_employer facts)")
    return errors


# ---------------------------------------------------------------- deterministic template

def template_draft(facts: list[Fact], request: ParsedRequest, outlook, skill_counts: dict) -> BriefDraft:
    """A draft written from the facts with no LLM. Passes validate_draft by construction."""
    f = {x.label: x.id for x in facts}
    value = {x.label: x.value for x in facts}
    role, place = smart_title(request.role or "this role"), smart_title(request.location or "this location")
    if "postings_analysed" not in f:   # defensive: compute_stats always makes it
        raise ValueError("facts must include postings_analysed")
    n, p1 = value["postings_analysed"], f["postings_analysed"]

    if not n:
        return BriefDraft(
            summary=(f"No relevant {role} postings were found in {place}, so no market statistics are available. "
                     f"Only {{{p1}}} postings could be analysed; try a broader title or location."),
            insights=[
                InsightDraft(dimension="demand", fact_ids=[p1],
                             statement=f"Insufficient data: {{{p1}}} relevant postings were analysed."),
                InsightDraft(dimension="compensation", fact_ids=[p1],
                             statement=f"No pay figures can be given because {{{p1}}} postings were available."),
                InsightDraft(dimension="skills", fact_ids=[p1],
                             statement=f"No skills can be reported because {{{p1}}} postings were available."),
            ],
            rationale=f"With no relevant postings there is no evidence to recommend a title or skills beyond {role}.",
            outlook_reason=f"Insufficient data: only {{{p1}}} relevant postings were analysed.")

    def ref(*labels):
        return [f[label] for label in labels if label in f]

    posting_word = "posting" if n == 1 else "postings"
    market = ref("market_total")
    insights: list[InsightDraft] = []

    # demand: size of the market
    insights.append(InsightDraft(
        dimension="demand", fact_ids=[p1, *market],
        statement=f"{{{p1}}} relevant {posting_word} were analysed" + (f" out of {{{market[0]}}} total matches." if market else ".")))

    # demand: who is hiring (concentration beats spread beats a plain description)
    name, count, share = ref("top_employer_name"), ref("top_employer_postings"), ref("top_employer_share")
    if name and count and share and concentrated(facts):
        insights.append(InsightDraft(
            dimension="demand", fact_ids=[name[0], count[0], share[0]],
            statement=f"{{{name[0]}}} posted {{{count[0]}}} of the analysed roles, {{{share[0]}}} of the sample, "
                      "so hiring leans heavily on one employer."))
    elif "employer_spread" in f and "distinct_employers" in f:
        insights.append(InsightDraft(
            dimension="demand", fact_ids=[f["distinct_employers"], p1],
            statement=f"Hiring is spread across many employers: {{{f['distinct_employers']}}} different companies "
                      f"posted the {{{p1}}} analysed roles."))
    elif name and count and "distinct_employers" in f:
        insights.append(InsightDraft(
            dimension="demand", fact_ids=[f["distinct_employers"], name[0], count[0]],
            statement=f"Roles come from {{{f['distinct_employers']}}} distinct employers; the largest, "
                      f"{{{name[0]}}}, posted {{{count[0]}}}."))

    # demand: seniority
    if "senior_share" in f:
        insights.append(InsightDraft(
            dimension="demand", fact_ids=[f["senior_share"]],
            statement=f"{{{f['senior_share']}}} of the roles that state a seniority are senior positions."))

    # compensation
    share_pay = ref("pay_disclosure_share")
    if "pay_median_annual" in f:
        text = (f"Median stated annual pay is {{{f['pay_median_annual']}}}, with a typical range of "
                f"{{{f['pay_band_annual']}}}.")
        if share_pay:
            text += f" Only {{{share_pay[0]}}} of postings state pay."
        insights.append(InsightDraft(dimension="compensation", fact_ids=ref("pay_median_annual", "pay_band_annual", "pay_disclosure_share"),
                                     statement=text))
    elif "pay_min_annual" in f:
        insights.append(InsightDraft(
            dimension="compensation", fact_ids=ref("pay_min_annual", "pay_max_annual"),
            statement=f"Stated pay ranges from {{{f['pay_min_annual']}}} to {{{f['pay_max_annual']}}}, but very few "
                      "postings state pay."))
    elif share_pay and value.get("pay_disclosure_share") == 0:
        insights.append(InsightDraft(dimension="compensation", fact_ids=[p1, share_pay[0]],
                                     statement=f"None of the {{{p1}}} analysed postings state pay ({{{share_pay[0]}}} disclose it)."))
    elif share_pay:
        insights.append(InsightDraft(dimension="compensation", fact_ids=share_pay,
                                     statement=f"Pay is rarely stated: only {{{share_pay[0]}}} of postings include it."))

    # skills: qualifying ones, or an honest "nothing stands out"
    top_skills = [x for x in facts if x.label.startswith("skill:")][:3]
    if top_skills:
        names = ", ".join(f"{x.label[6:]} ({{{x.id}}})" for x in top_skills)
        insights.append(InsightDraft(dimension="skills", fact_ids=[x.id for x in top_skills],
                                     statement=f"The most requested skills are {names}."))
    elif "skills_coverage" in f:
        insights.append(InsightDraft(
            dimension="skills", fact_ids=[f["skills_coverage"]],
            statement=f"Skills could be identified in only {{{f['skills_coverage']}}} of the postings, and none appears "
                      "often enough to count as a clear trend."))
    while len(insights) < 3:   # pad from always-available facts so the minimum of three insights holds
        insights.append(InsightDraft(dimension="demand", fact_ids=[p1],
                                     statement=f"This brief rests on {{{p1}}} analysed {posting_word}."))

    # summary: 2-3 sentences, the findings that matter most
    s1 = (f"Analysed {role} roles in {place}: {{{p1}}} relevant {posting_word}"
          + (f" out of {{{market[0]}}} total matches." if market else "."))
    if "pay_median_annual" in f:
        s2 = f"Stated pay centres on {{{f['pay_median_annual']}}} a year, though only {{{share_pay[0]}}} of postings state it."
    elif share_pay and value.get("pay_disclosure_share") == 0:
        s2 = f"None of the postings states pay."
    elif share_pay:
        s2 = f"Pay is rarely stated: only {{{share_pay[0]}}} of postings include it."
    else:
        s2 = "Pay information is limited."
    if name and share and concentrated(facts):
        s3 = f" {{{name[0]}}} alone accounts for {{{share[0]}}} of the roles."
    elif "employer_spread" in f:
        s3 = " Hiring is spread across many employers."
    elif top_skills:
        s3 = f" {top_skills[0].label[6:]} is the most requested skill, in {{{top_skills[0].id}}} of postings."
    else:
        s3 = ""
    summary = f"{s1} {s2}{s3}"

    skills = ", ".join(f"{x.label[6:]} ({{{x.id}}})" for x in top_skills)
    rationale = (f"Search under the title {role}; lead with {skills}." if top_skills else
                 f"Search under the title {role}: {{{market[0] if market else p1}}} "
                 f"{'total matches' if market else 'analysed postings'} support it. No skill appears often enough to prioritise.")
    return BriefDraft(
        summary=summary, insights=insights[:8], rationale=rationale,
        outlook_reason=_outlook_reason(facts, outlook))


_REASON_PHRASES = {"market_total": "total matches", "distinct_employers": "distinct employers",
                   "senior_share": "of roles with a stated seniority are senior"}


def _outlook_reason(facts: list[Fact], outlook) -> str:
    """'Rated on demand signals only: 997 total matches and 21 distinct employers.' (placeholders, no raw numbers)."""
    label = {f.id: f.label for f in facts}
    parts = [f"{{{i}}} {_REASON_PHRASES[label[i]]}" for i in outlook.reason_fact_ids if label.get(i) in _REASON_PHRASES]
    if not parts:
        return "Rated on demand signals only; too little data for a stronger reason."
    return "Rated on demand signals only: " + " and ".join(parts) + "."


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
    if s.n_analysed and s.skills_coverage is not None and s.skills_coverage < 0.5:
        notes.append(f"Only {s.n_with_skills} of the {s.n_analysed} analysed postings name any skill in their short excerpt, "
                     "so the skills picture is partial.")
    if s.n_analysed and not qualifying_skills(state.get("skill_counts", {}), s.n_analysed):
        notes.append(f"No skill appears in at least {config.LEAD_SKILL_MIN_POSTINGS} postings and "
                     f"{round(config.LEAD_SKILL_MIN_SHARE * 100)}% of them, so no skills are called out as in demand.")
    if is_concentrated(s):
        notes.append(f"{s.top_employer_name} accounts for {round(s.top_employer_share * 100)}% of the analysed postings "
                     f"({s.top_employer_count} of {s.n_analysed}), so the picture leans on one employer's hiring.")
    if s.pay_predicted_excluded:
        notes.append(f"{plural(s.pay_predicted_excluded, 'posting')} carried Adzuna-estimated pay; it was excluded from every pay statistic.")
    if s.pay_outliers_dropped:
        notes.append(f"{plural(s.pay_outliers_dropped, 'stated salary').replace('salarys', 'salaries')} implausible for the detected pay period, dropped.")
    if s.pay_n < config.PAY_MIN_N_FOR_BAND:
        notes.append("Too few postings state pay to give a salary band.")
    if s.n_dropped_title or s.n_dropped_llm:
        notes.append(f"Relevance filtering removed {s.n_dropped_title} postings by title and {s.n_dropped_llm} more in the "
                     "model's relevance check; the most common dropped titles are listed in the run notes.")
    if any(e.split(": ", 1)[-1].startswith("auth") for e in state.get("api_errors", [])):
        notes.append("Adzuna rejected the API credentials (HTTP 401/403), so nothing was fetched: check ADZUNA_APP_ID and ADZUNA_APP_KEY.")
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
    role = smart_title(request.role or "Unknown role")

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
        postings_dropped_title_filter=stats.n_dropped_title, postings_dropped_llm_check=stats.n_dropped_llm,
        top_dropped_titles=list(stats.top_dropped_titles),
        pay_disclosed=stats.pay_disclosed, pay_predicted_excluded=stats.pay_predicted_excluded,
        retries_used=state.get("search_round", 0), api_errors=list(state.get("api_errors", [])),
        assumptions=list(state.get("assumptions", [])), data_caveats=_data_caveats(state, source_note),
        models=dict(state.get("llm_models", {})), generated_at=now.isoformat(timespec="seconds"),
    )
    return MarketBrief(
        role=role, location=smart_title(request.location or "Unknown location"),
        summary=substitute(draft.summary, facts), insights=insights,
        recommendations=Recommendations(
            job_title=role, salary_band=band, lead_skills=lead_skills(skill_counts, stats.n_analysed),
            rationale=substitute(draft.rationale, facts) + band_note),
        hiring_outlook=HiringOutlook(rating=outlook.rating, reason=substitute(draft.outlook_reason, facts),
                                     confidence=outlook.confidence),
        run_notes=notes,
    )

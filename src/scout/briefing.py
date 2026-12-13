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
from scout.processing.skills import lead_skill_rows
from scout.processing.stats import is_concentrated
from scout.render import substitute
from scout.schemas import (
    BriefDraft, Fact, HiringOutlook, Insight, InsightDraft, LeadSkill, MarketBrief, ParsedRequest, Recommendations,
    RunNotes, SalaryBand,
)

PLACEHOLDER = re.compile(r"\{(F\d+)\}")
_CURRENCY_BEFORE = re.compile(r"[$£€₹]\s?\{F\d+\}")      # $ £ € ₹ typed before a placeholder
_COUNT_PHRASE = re.compile(r"\bcount\s*\{F\d+\}", re.IGNORECASE)         # "count {F2}" reads as "count 20"
_PAREN_DUPLICATE = re.compile(r"\{F\d+\}\s*\(\s*\{F\d+\}\s*\)")          # "{F7} ({F8})": the "X with X" pattern
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_THIN = re.compile(r"\bthin\b", re.IGNORECASE)
_JARGON = re.compile(r"\b(signals?|proxy|demand-side|rubric|facts?)\b", re.IGNORECASE)
_CONF_ORDER = {"Low": 0, "Medium": 1, "High": 2}
# A zero is only worth a sentence for these (nobody states pay IS the finding). Any other zero is trivial.
_ZERO_IS_MEANINGFUL = {"postings_analysed", "pay_disclosure_share"}
# Facts that are only a count: an insight resting on nothing else states no finding.
_COUNT_ONLY = {"postings_analysed", "market_total"}
THIN_BELOW = 0.20            # "thin" pay data may only be said when under this share of postings state pay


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


def validate_draft(draft: BriefDraft, facts: list[Fact], request: ParsedRequest, skill_counts: dict, rating: str | None = None) -> list[str]:
    """Every problem found, worded so the model can fix it. Empty list = valid."""
    ids = {f.id for f in facts}
    by_id = {f.id: f for f in facts}
    has_data = _analysed(facts) > 0
    allowed = _allowed_digit_words(request, skill_counts)
    disclosure = _value(facts, "pay_disclosure_share")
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
        if disclosure is not None and disclosure >= THIN_BELOW and _THIN.search(text):
            errors.append(f"{where}: do not call pay data 'thin': {round(disclosure * 100)}% of postings state pay, "
                          f"and 'thin' is only for under {round(THIN_BELOW * 100)}%")
        for sentence in _SENTENCE_END.split(text.strip()):
            repeated = [pid for pid, n in Counter(PLACEHOLDER.findall(sentence)).items() if n > 1]
            if repeated:
                errors.append(f"{where}: {{{repeated[0]}}} appears twice in one sentence; use each fact once per sentence")
    if rating and rating != "Competitive" and re.search(r"compet|chasing|fierce", draft.outlook_reason, re.IGNORECASE):
        errors.append(f"outlook_reason: the rating is {rating}, so do not describe companies competing for candidates; "
                      "explain why hiring looks " + ("straightforward" if rating == "Favourable" else "hard"))
    if rating == "Competitive" and re.search(r"straightforward|easy|easily", draft.outlook_reason, re.IGNORECASE):
        errors.append("outlook_reason: the rating is Competitive, so do not say hiring is easy")
    if _JARGON.search(draft.outlook_reason):
        errors.append("outlook_reason: write it in plain English for a non-analyst; avoid words like "
                      "'signal', 'proxy', 'demand-side', 'fact'")

    mains: dict[str, int] = {}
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
        if has_data and cited and all(f.label in _COUNT_ONLY for f in cited):
            errors.append(f"insight {i}: it only states a count; give a finding (who is hiring, pay, skills, how "
                          "concentrated or spread out hiring is) and let the count be supporting detail")
        if any(f.directional for f in cited) and "directional" not in ins.statement.lower():
            errors.append(f"insight {i}: it cites a directional skill, so the sentence must say the skill is 'directional'")
        main = ins.fact_ids[0] if ins.fact_ids else None
        if has_data and main in mains:
            errors.append(f"insight {i} repeats the main fact of insight {mains[main]} ({main}); every insight needs its own finding")
        elif main and main not in mains:
            mains[main] = i

    sentences = [s for s in _SENTENCE_END.split(draft.summary.strip()) if s]
    if not config.SUMMARY_MIN_SENTENCES <= len(sentences) <= config.SUMMARY_MAX_SENTENCES:
        errors.append(f"summary has {len(sentences)} sentences; it must have "
                      f"{config.SUMMARY_MIN_SENTENCES} to {config.SUMMARY_MAX_SENTENCES}")
    if has_data and len(set(PLACEHOLDER.findall(draft.summary))) < 2:
        errors.append("summary must state at least two findings, each using a different fact placeholder")
    pay_ids = {f.id for f in facts if f.label in ("pay_median_annual", "pay_min_annual", "pay_disclosure_share") and not is_trivial(f)}
    if has_data and pay_ids and not (pay_ids & set(PLACEHOLDER.findall(draft.summary))):
        errors.append("summary must state the pay finding (use the pay_median_annual or pay_disclosure_share fact)")
    if has_data:
        specific_available = {f.id for f in facts if f.label not in _COUNT_ONLY and not is_trivial(f)}
        cited_specific = set(PLACEHOLDER.findall(draft.rationale)) & specific_available
        if len(cited_specific) < min(2, len(specific_available)):
            errors.append("rationale must cite at least two specific facts (pay, the top skills, employer concentration or "
                          "spread), not just counts")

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

_OUTLOOK_PLAIN = {
    "Competitive": "{market} matching openings across {distinct} different employers mean many companies are chasing the same candidates.",
    "Favourable": "With {market} matching openings and {distinct} employers hiring, demand looks steady rather than overheated.",
    "Hard to fill": "Most roles are senior ({senior} of those that state a level) and there are few openings ({market}), which points to a scarce, specialist profile.",
}


def _plain_outlook_reason(facts: list[Fact], outlook) -> str:
    """One plain-English sentence for the rating, using placeholders for the figures."""
    f = {x.label: x.id for x in facts}
    rating = outlook.rating
    if rating == "Hard to fill" and {"senior_share", "market_total"} <= set(f):
        return _OUTLOOK_PLAIN[rating].format(senior="{%s}" % f["senior_share"], market="{%s}" % f["market_total"])
    if "market_total" in f and "distinct_employers" in f and rating in ("Competitive", "Favourable"):
        return _OUTLOOK_PLAIN[rating].format(market="{%s}" % f["market_total"], distinct="{%s}" % f["distinct_employers"])
    if "market_total" in f:
        return "Adzuna lists {%s} matching openings, which is what this rating rests on." % f["market_total"]
    return "There is too little data for a stronger statement about how hard this role is to fill."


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
            outlook_reason="There is too little data for a stronger statement about how hard this role is to fill.")

    def ref(*labels):
        return [f[label] for label in labels if label in f]

    posting_word = "posting" if n == 1 else "postings"
    market, distinct = ref("market_total"), ref("distinct_employers")
    name, count, share = ref("top_employer_name"), ref("top_employer_postings"), ref("top_employer_share")
    share_pay = ref("pay_disclosure_share")
    rows = [{"name": x.label[6:], "directional": x.directional} for x in facts if x.label.startswith("skill:")]
    insights: list[InsightDraft] = []

    # 1. demand: how big the market is and how many employers are behind the analysed roles
    if distinct:
        if market:
            insights.append(InsightDraft(
                dimension="demand", fact_ids=[market[0], distinct[0], p1],
                statement=f"Adzuna lists {{{market[0]}}} matching openings; the {{{p1}}} analysed roles come from "
                          f"{{{distinct[0]}}} different employers."))
        else:
            insights.append(InsightDraft(
                dimension="demand", fact_ids=[distinct[0], p1],
                statement=f"{{{p1}}} roles from {{{distinct[0]}}} different employers were analysed."))

    # 2. demand: concentration beats spread beats a plain description
    if name and count and share and concentrated(facts):
        insights.append(InsightDraft(
            dimension="demand", fact_ids=[name[0], count[0], share[0]],
            statement=f"{{{name[0]}}} posted {{{count[0]}}} of the analysed roles, {{{share[0]}}} of the sample, "
                      "so hiring leans heavily on one employer."))
    elif "employer_spread" in f and distinct:
        insights.append(InsightDraft(
            dimension="demand", fact_ids=[f["employer_spread"], distinct[0], p1],
            statement=f"Hiring is spread across many employers: {{{distinct[0]}}} different companies posted the "
                      f"{{{p1}}} analysed roles, so no single employer dominates."))
    elif name and count:
        insights.append(InsightDraft(
            dimension="demand", fact_ids=[name[0], count[0]],
            statement=f"The largest single employer, {{{name[0]}}}, posted {{{count[0]}}} of the analysed roles."))

    # 3. demand: seniority (the fact only exists with >= 10 known levels covering >= half the postings)
    if "senior_share" in f:
        insights.append(InsightDraft(
            dimension="demand", fact_ids=[f["senior_share"]],
            statement=f"{{{f['senior_share']}}} of the roles that state a level are senior positions."))

    # 4. demand: recency (the facts only exist when the whole market was fetched)
    if "share_posted_7d" in f:
        insights.append(InsightDraft(
            dimension="demand", fact_ids=[f["share_posted_7d"]],
            statement=f"{{{f['share_posted_7d']}}} of the matching roles were posted in the last week."))

    # 5. compensation
    if "pay_median_annual" in f:
        text = f"Median stated annual pay is {{{f['pay_median_annual']}}}, with a typical range of {{{f['pay_band_annual']}}}."
        if share_pay:
            text += f" Only {{{share_pay[0]}}} of postings state pay."
        insights.append(InsightDraft(dimension="compensation", fact_ids=ref("pay_median_annual", "pay_band_annual", "pay_disclosure_share"),
                                     statement=text))
    elif "pay_min_annual" in f and value.get("pay_min_annual") == value.get("pay_max_annual"):
        insights.append(InsightDraft(
            dimension="compensation", fact_ids=ref("pay_min_annual"),
            statement=f"Only one posting states usable pay, at {{{f['pay_min_annual']}}} a year, so there is no pay range to report."))
    elif "pay_min_annual" in f:
        insights.append(InsightDraft(
            dimension="compensation", fact_ids=ref("pay_min_annual", "pay_max_annual"),
            statement=f"Stated pay ranges from {{{f['pay_min_annual']}}} to {{{f['pay_max_annual']}}}, but very few "
                      "postings state pay."))
    elif share_pay and value.get("pay_disclosure_share") == 0:
        insights.append(InsightDraft(dimension="compensation", fact_ids=[share_pay[0], p1],
                                     statement=f"None of the {{{p1}}} analysed postings state pay ({{{share_pay[0]}}} disclose it)."))
    elif share_pay:
        insights.append(InsightDraft(dimension="compensation", fact_ids=share_pay,
                                     statement=f"Pay is rarely stated: only {{{share_pay[0]}}} of postings include it."))

    # 6. skills: in demand, directional only, or nothing identified
    solid = [r for r in rows if not r["directional"]]
    skill_fact = {x.label[6:]: x.id for x in facts if x.label.startswith("skill:")}
    if solid:
        names = ", ".join(f"{r['name']} ({{{skill_fact[r['name']]}}})" for r in solid[:3])
        insights.append(InsightDraft(dimension="skills", fact_ids=[skill_fact[r["name"]] for r in solid[:3]],
                                     statement=f"The most requested skills are {names}."))
    elif rows:
        names = ", ".join(f"{r['name']} ({{{skill_fact[r['name']]}}})" for r in rows[:3])
        insights.append(InsightDraft(
            dimension="skills", fact_ids=[skill_fact[r["name"]] for r in rows[:3]],
            statement=f"Skills are directional only, since none appears in enough postings to count as a trend: {names}."))
    elif "skills_coverage" in f:
        insights.append(InsightDraft(
            dimension="skills", fact_ids=[f["skills_coverage"]],
            statement=f"Skills could be identified in only {{{f['skills_coverage']}}} of the postings, and none appears "
                      "in even two of them."))
    mains = {i.fact_ids[0] for i in insights}
    for extra in ("top5_employer_share", "median_posting_age_days", "remote_share"):   # pad to the minimum of three
        if len(insights) >= 3:
            break
        if extra in f and f[extra] not in mains:
            text = {"top5_employer_share": "The five biggest employers account for {%s} of the analysed roles.",
                    "median_posting_age_days": "The typical matching role has been open for {%s}.",
                    "remote_share": "{%s} of the roles that say so are remote."}[extra] % f[extra]
            insights.append(InsightDraft(dimension="demand", fact_ids=[f[extra]], statement=text))
            mains.add(f[extra])
    while len(insights) < 3:   # last resort: a distinct fact each time, so no main fact repeats
        spare = next((x.id for x in facts if x.id not in mains and x.label not in _COUNT_ONLY and not is_trivial(x)), None)
        if spare is None:
            break
        insights.append(InsightDraft(dimension="demand", fact_ids=[spare], statement=f"Another figure behind this brief is {{{spare}}}."))
        mains.add(spare)

    # summary: 2-3 sentences, the findings that matter most
    if distinct:
        s1 = (f"Analysed {role} roles in {place}: {{{p1}}} {posting_word} from {{{distinct[0]}}} different employers"
              + (f", out of {{{market[0]}}} matching openings." if market else "."))
    else:
        s1 = f"Analysed {role} roles in {place}: {{{p1}}} relevant {posting_word}" + (f" out of {{{market[0]}}} matching openings." if market else ".")
    if "pay_median_annual" in f:
        s2 = f"Stated pay centres on {{{f['pay_median_annual']}}} a year, though only {{{share_pay[0]}}} of postings state it."
    elif share_pay and value.get("pay_disclosure_share") == 0:
        s2 = f"No posting states pay ({{{share_pay[0]}}} disclose it)."
    elif share_pay:
        s2 = f"Pay is rarely stated: only {{{share_pay[0]}}} of postings include it."
    else:
        s2 = "Pay information is limited."
    rating = outlook.rating.lower()
    if name and share and concentrated(facts):
        s3 = f"{{{name[0]}}} alone accounts for {{{share[0]}}} of the roles, and the hiring outlook is {rating}."
    elif "employer_spread" in f:
        s3 = f"Hiring is spread across many employers, and the hiring outlook is {rating}."
    else:
        s3 = f"The hiring outlook is {rating}."
    summary = f"{s1} {s2} {s3}"

    # rationale: at least two specific facts (pay, skills, concentration or spread)
    parts = []
    if "pay_median_annual" in f:
        parts.append(f"stated pay centres on {{{f['pay_median_annual']}}}")
    elif share_pay:
        parts.append(f"only {{{share_pay[0]}}} of postings state pay")
    if rows:
        lead = ", ".join(f"{r['name']} ({{{skill_fact[r['name']]}}})" for r in rows[:2])
        parts.append(("lead with " if not rows[0]["directional"] else "the directional skills are ") + lead)
    if name and share and concentrated(facts):
        parts.append(f"{{{name[0]}}} posts {{{share[0]}}} of the roles, so ask whether the client competes with it")
    elif distinct:
        parts.append(f"the roles come from {{{distinct[0]}}} different employers")
    rationale = f"Search under the title {role}: " + "; ".join(parts) + "."
    return BriefDraft(summary=summary, insights=insights[:8], rationale=rationale,
                      outlook_reason=_plain_outlook_reason(facts, outlook))


# ---------------------------------------------------------------- assembling the MarketBrief

_LEADING_NUMBER = re.compile(r"^(\d+)(?=\s)")


def merge_numbered_notes(notes: list[str]) -> list[str]:
    """'2 postings were kept...' and '4 postings were kept...' from parallel batches become one line: '6 postings...'."""
    order: list[str] = []
    totals: dict[str, int] = {}
    for note in notes:
        m = _LEADING_NUMBER.match(note)
        key = "{n}" + note[m.end():] if m else note
        if key not in totals:
            order.append(key)
            totals[key] = 0
        totals[key] += int(m.group(1)) if m else 0
    out = []
    for k in order:
        if "{n}" not in k:
            out.append(k)
            continue
        text = k.replace("{n}", str(totals[k]), 1)
        if totals[k] == 1:                                    # 1 posting was, not "1 postings were"
            for plural_form, singular in (("1 postings the model rejected were kept", "1 posting the model rejected was kept"),
                                          ("1 extracted skills were not found in the posting text and were dropped", "1 extracted skill was not found in the posting text and was dropped")):
                text = text.replace(plural_form, singular)
        out.append(text)
    return out


def _weakest(levels: list[str | None]) -> str | None:
    known = [x for x in levels if x]
    return min(known, key=_CONF_ORDER.__getitem__) if known else None


def _data_caveats(state, source_note: str | None) -> list[str]:
    s = state["stats"]
    rows = lead_skill_rows(state.get("skill_counts", {}), s.n_analysed)
    notes = [
        "Skills come from the job title and a truncated excerpt (about 500 characters) of each posting, so niche skills are undercounted.",
        "The hiring outlook is a demand-side proxy; Adzuna provides no candidate supply data.",
    ]
    if not s.whole_market_fetched:
        notes.append("Only part of the market was fetched (newest postings first), so posting-age figures are not reported: "
                     "they would describe the newest postings, not the market.")
    if s.n_analysed and s.skills_coverage is not None and s.skills_coverage < 0.5:
        notes.append(f"Only {s.n_with_skills} of the {s.n_analysed} analysed postings name any skill in their short excerpt, "
                     "so the skills picture is partial.")
    if s.n_analysed and not rows:
        notes.append(f"No skill appears in {config.LEAD_SKILL_DIRECTIONAL_MIN} or more postings, so no lead skills are named.")
    elif rows and all(r["directional"] for r in rows):
        notes.append(f"The lead skills are directional only: none appears in at least {config.LEAD_SKILL_MIN_POSTINGS} postings "
                     f"and {round(config.LEAD_SKILL_MIN_SHARE * 100)}% of them.")
    if is_concentrated(s):
        notes.append(f"{s.top_employer_name} accounts for {round(s.top_employer_share * 100)}% of the analysed postings "
                     f"({s.top_employer_count} of {s.n_analysed}), so the picture leans on one employer's hiring.")
    if s.pay_predicted_excluded:
        notes.append(f"{plural(s.pay_predicted_excluded, 'posting')} carried Adzuna-estimated pay; it was excluded from every pay statistic.")
    if s.pay_outliers_dropped:
        notes.append(f"{plural(s.pay_outliers_dropped, 'stated salary').replace('salarys', 'salaries')} implausible for the detected pay period, dropped.")
    if s.pay_n < config.PAY_MIN_N_FOR_BAND:
        notes.append("Too few postings state pay to give a salary band.")
    if s.n_title_uncertain or s.n_dropped_title:
        notes.append(f"Relevance: {s.n_title_keep} postings kept by title, {s.n_dropped_title} dropped by title, "
                     f"{s.n_title_uncertain} uncertain and decided by the model ({s.n_title_uncertain - s.n_dropped_llm} kept, "
                     f"{s.n_dropped_llm} dropped); the most common dropped titles are listed in the run notes.")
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
    by_label = {f.label: f for f in facts}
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
        band_fact = by_label.get("pay_band_annual")
        band = SalaryBand(low=stats.pay_q1, high=stats.pay_q3, currency=stats.currency, period="annual",
                          basis=f"IQR of {stats.pay_n} postings with employer-stated pay",
                          confidence=band_fact.confidence if band_fact else None, n=stats.pay_n)
    else:
        band_note = (f" No salary band is given: only {plural(stats.pay_n, 'posting')} state{'s' if stats.pay_n == 1 else ''} usable pay "
                     f"(at least {config.PAY_MIN_N_FOR_BAND} are needed).")

    notes = RunNotes(
        questions_and_answers=list(state.get("qa_log", [])),
        searches=list(state.get("searches_run", [])),
        postings_fetched=stats.n_fetched, postings_deduped=stats.n_deduped,
        postings_relevant=stats.n_relevant, postings_analysed=stats.n_analysed,
        postings_title_keep=stats.n_title_keep, postings_title_uncertain=stats.n_title_uncertain,
        postings_uncertain_kept=stats.n_title_uncertain - stats.n_dropped_llm,
        postings_dropped_title_filter=stats.n_dropped_title, postings_dropped_llm_check=stats.n_dropped_llm,
        top_dropped_titles=list(stats.top_dropped_titles),
        pay_disclosed=stats.pay_disclosed, pay_predicted_excluded=stats.pay_predicted_excluded,
        retries_used=state.get("search_round", 0), api_errors=list(state.get("api_errors", [])),
        assumptions=merge_numbered_notes(list(state.get("assumptions", []))), data_caveats=_data_caveats(state, source_note),
        models=dict(state.get("llm_models", {})), generated_at=now.isoformat(timespec="seconds"),
    )
    details = [LeadSkill(name=r["name"], postings=r["postings"], share=r["share"], confidence=r["confidence"],
                         directional=r["directional"]) for r in lead_skill_rows(skill_counts, stats.n_analysed)]
    return MarketBrief(
        role=role, location=smart_title(request.location or "Unknown location"),
        summary=substitute(draft.summary, facts), insights=insights,
        recommendations=Recommendations(
            job_title=role, salary_band=band, lead_skills=[d.name for d in details], lead_skill_details=details,
            rationale=substitute(draft.rationale, facts) + band_note),
        hiring_outlook=HiringOutlook(rating=outlook.rating, reason=substitute(draft.outlook_reason, facts),
                                     confidence=outlook.confidence),
        run_notes=notes,
    )

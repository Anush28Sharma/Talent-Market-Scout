"""Rendering: placeholder substitution and the Markdown brief, both from Python templates.

The Markdown is never written by an LLM, so every number in it comes from a Fact.
"""
import re

from scout.processing.facts import format_money, plural
from scout.schemas import Fact, MarketBrief

_PLACEHOLDER = re.compile(r"([$£€₹]?)\{(F\d+)\}")
_SYMBOLS = "$£€₹"


def substitute(text: str, facts: list[Fact]) -> str:
    """Replace each {F#} with that fact's display string. Unknown ids become '(unavailable)'.
    A display string that already carries a currency symbol never gets a second one: a model that
    writes '$' before the placeholder must not produce '$$169,050'."""
    display = {f.id: f.display for f in facts}

    def one(m):
        symbol, fid = m.group(1), m.group(2)
        shown = display.get(fid, "(unavailable)")
        return shown if (symbol and shown[:1] in _SYMBOLS) else symbol + shown

    return _PLACEHOLDER.sub(one, text)


_DIMENSION_TITLES = {"demand": "Demand", "compensation": "Compensation", "skills": "Skills", "other": "Other"}


def brief_to_markdown(brief: MarketBrief) -> str:
    n = brief.run_notes
    lines = [f"# Hiring market brief: {brief.role}, {brief.location}", "",
             f"_Generated {n.generated_at}. Every number is a computed fact over the postings listed in `postings.json`._", "",
             "## Summary", "", brief.summary, "",
             f"## Hiring outlook: {brief.hiring_outlook.rating} ({brief.hiring_outlook.confidence} confidence)", "",
             brief.hiring_outlook.reason, "",
             "_Demand-side proxy only: the data has no candidate supply information._", "", "## Insights", ""]
    for dim in ("demand", "compensation", "skills", "other"):
        group = [i for i in brief.insights if i.dimension == dim]
        if not group:
            continue
        lines += [f"### {_DIMENSION_TITLES[dim]}", ""]
        for i in group:
            lines.append(f"- {i.statement} _(confidence: {i.confidence or 'n/a'}; based on "
                         f"{plural(i.postings_count, 'posting') if i.postings_count is not None else 'n/a'})_")
        lines.append("")

    rec = brief.recommendations
    lines += ["## Recommendations", "", f"- **Job title:** {rec.job_title}"]
    if rec.salary_band:
        b = rec.salary_band
        tag = f"; {b.confidence} confidence" if b.confidence else ""
        lines.append(f"- **Salary band ({b.period}):** {format_money(b.low, b.currency)} to "
                     f"{format_money(b.high, b.currency)} ({b.basis}{tag}; n={b.n})")
    else:
        lines.append("- **Salary band:** not available (see below)")
    if rec.lead_skill_details:
        skills = "; ".join(f"{s.name} ({'directional, ' if s.directional else ''}{s.confidence} confidence, "
                           f"{plural(s.postings, 'posting')}, {round(s.share * 100)}%)" for s in rec.lead_skill_details)
    else:
        skills = "none identified (no skill appears in two or more postings)"
    lines += [f"- **Lead skills:** {skills}", "", rec.rationale, "", "## Run notes", ""]

    if n.questions_and_answers:
        lines.append("**Clarifying questions**")
        for qa in n.questions_and_answers:
            lines.append(f"- Q: {qa.q}  \n  A: {qa.a}")
        lines.append("")
    lines += [
        f"**Postings:** fetched {n.postings_fetched}, after dedupe {n.postings_deduped}, "
        f"relevant by title {n.postings_relevant}, analysed {n.postings_analysed}.",
        f"**Relevance filter:** {n.postings_title_keep} kept by title, {n.postings_dropped_title_filter} dropped by title, "
        f"{n.postings_title_uncertain} uncertain (the model kept {n.postings_uncertain_kept}, dropped {n.postings_dropped_llm_check}).",
        f"**Pay:** {n.pay_disclosed} with employer-stated pay; {n.pay_predicted_excluded} Adzuna-estimated salaries excluded.",
        f"**Searches:** {len(n.searches)} run, {n.retries_used} broadening rounds.", ""]
    for s in n.searches:
        status = f"error: {s.error}" if s.error else f"{s.returned} results"
        lines.append(f"- \"{s.query}\" in {s.where or 'whole country'} [{s.country}], last {s.max_days_old} days: {status}")
    if n.searches:
        lines.append("")
    for title, items in (("Most common dropped titles", n.top_dropped_titles), ("Assumptions", n.assumptions), ("Data caveats", n.data_caveats), ("API errors", n.api_errors)):
        if items:
            lines += [f"**{title}**"] + [f"- {x}" for x in items] + [""]
    if n.models:
        lines += ["**Models that answered:** " + "; ".join(f"{k}: {v}" for k, v in n.models.items()), ""]
    return "\n".join(lines).rstrip() + "\n"

"""Demo mode: run the REAL graph with no network and no API keys.

A scripted stand-in for the language model answers each node's real prompt, and the recorded Adzuna
responses in tests/fixtures are served through the real cache layer (offline mode). Everything else
(routers, dedupe, relevance, pay maths, facts, validation, rendering) is the production code.

Use `with demo_mode():` around graph calls. It patches `llm.structured` / `llm.agent` and the
Adzuna cache for the duration, then restores them.
"""
import json
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from scout import adzuna, config, llm
from scout.schemas import (
    BriefDraft, ClarityAssessment, ExtractionBatch, InsightDraft, ParsedRequest, PostingExtraction, SearchPlan,
)

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
MODEL_LABEL = "demo-scripted"


@dataclass(frozen=True)
class Scenario:
    role: str
    location: str
    country: str
    fixture: str
    variants: tuple[str, ...]

    @property
    def request(self) -> str:
        return f"{self.role}, {self.location}"


SCENARIOS = [
    Scenario("Data Analyst", "Bangalore", "in", "bangalore_data_analyst", ("Data Analyst", "Business Data Analyst")),
    Scenario("Software Engineer", "Austin", "us", "austin_software_engineer", ("Software Engineer", "Software Developer")),
    Scenario("Rust Developer", "Pune", "in", "niche_rust_pune", ("Rust Developer", "Rust Engineer")),
]
CLARIFY_EXAMPLE = "Engineer, Texas"          # needs two clarifying answers; resolves to Software Engineer, Austin
EXAMPLES = [s.request for s in SCENARIOS] + [CLARIFY_EXAMPLE]

_CITY_COUNTRY = {"bangalore": "in", "bengaluru": "in", "pune": "in", "austin": "us", "dallas": "us",
                 "houston": "us", "san antonio": "us", "texas": "us"}


def _key(text: str) -> str:
    return " ".join((text or "").lower().replace("bengaluru", "bangalore").split())


def match_scenario(role: str, location: str) -> Scenario | None:
    return next((s for s in SCENARIOS if _key(s.role) == _key(role) and _key(s.location) == _key(location)), None)


def supports(text: str) -> bool:
    """Does demo mode have recorded data for this request (or the clarify walk-through)?"""
    role, _, location = text.partition(",")
    return _key(text) == _key(CLARIFY_EXAMPLE) or match_scenario(role, location) is not None


# ---------------------------------------------------------------- scripted model responses

_POSTING = re.compile(r'<posting id="([^"]+)">\s*title: (.*?)\s*company: .*?\s*excerpt: (.*?)\s*</posting>', re.S)
_TOOLS = ["SQL", "Excel", "Python", "Tableau", "Power BI", "PowerBI", "Java", "AWS", "Azure", "Spark", "Looker", "ETL",
          "JavaScript", "React", "Rust", "Kubernetes", "Docker", "Go", "C++", "Linux", "Git", "Snowflake", "dbt"]
_FACT = re.compile(r"^(F\d+) \| (\S+) \| (.*?) \| n=", re.M)


def _text(messages) -> str:
    return "\n".join(m[1] if isinstance(m, tuple) else str(m.content) for m in messages)


def _human(messages) -> str:
    """Only the human turn: system prompts mention tags like <user_request> and must not be parsed."""
    last = messages[-1]
    return last[1] if isinstance(last, tuple) else str(last.content)


def _parse_request(raw: str) -> ParsedRequest:
    role, _, location = raw.partition(",")
    role, location = role.strip() or None, location.strip() or None
    return ParsedRequest(role=role, location=location, country_code=_CITY_COUNTRY.get(_key(location or "")))


def _merge_answers(text: str) -> ParsedRequest:
    current = ParsedRequest.model_validate_json(re.search(r"Current ParsedRequest: (\{.*?\})\n", text, re.S).group(1))
    for answer in re.findall(r"^A: (.*)$", text, re.M):
        a = answer.strip()
        if not a:
            continue
        if _key(a) in _CITY_COUNTRY:
            current = current.model_copy(update={"location": a.title(), "country_code": _CITY_COUNTRY[_key(a)]})
        else:
            current = current.model_copy(update={"role": a.title() if a.islower() else a})
    return current


def _plan_for(request: ParsedRequest) -> SearchPlan:
    scenario = match_scenario(request.role or "", request.location or "")
    variants = list(scenario.variants) if scenario else [request.role or "jobs"]
    return SearchPlan(title_variants=variants, location=request.location or "", country_code=request.country_code or "in")


def _queries(plan: SearchPlan) -> list[tuple[str, str, int]]:
    """What the scripted agent searches, round by round: the role, then a variant, then the whole country."""
    first, days = plan.title_variants[0], plan.max_days_old
    second = plan.title_variants[1] if len(plan.title_variants) > 1 else first
    return [(first, plan.location, days), (second, plan.location, days if second != first else 60), (first, "", 60)]


def _seed(fixture: str, country: str, what: str, where: str, days: int) -> None:
    data = json.loads((FIXTURES / f"{fixture}.json").read_text(encoding="utf-8"))
    params = adzuna.build_params(what, where, days)
    adzuna._cache_write(adzuna._cache_key(country, 1, params), data)
    if len(data["results"]) >= 50:
        adzuna._cache_write(adzuna._cache_key(country, 2, params), {"count": data["count"], "results": []})


def _agent_reply(messages) -> AIMessage:
    """Scripted search agent: issue the next planned query when a round starts, say DONE after results."""
    plan = SearchPlan.model_validate_json(re.search(r"^(\{.*\})$", messages[0].content, re.M).group(0))
    history = messages[1:]
    if history and isinstance(history[-1], ToolMessage):
        return AIMessage(content="DONE")
    done = sum(len(m.tool_calls) for m in history if isinstance(m, AIMessage))
    scenario = match_scenario(plan.title_variants[0], plan.location)
    queries = _queries(plan)
    if scenario is None or done >= len(queries):
        return AIMessage(content="DONE")
    what, where, days = queries[done]
    what = what.lower()                      # the tool call below sends it lower-cased; the cache key must match
    _seed(scenario.fixture, plan.country_code, what, where, days)
    call = {"name": "search_jobs", "type": "tool_call", "id": f"demo-{done}",
            "args": {"what": what, "where": where, "country": plan.country_code,
                     "max_days_old": days, "max_results": plan.target}}
    return AIMessage(content="", tool_calls=[call])


def _extraction(messages) -> ExtractionBatch:
    out = []
    for pid, title, excerpt in _POSTING.findall(_human(messages)):
        text = f"{title} {excerpt}"
        skills = [k for k in _TOOLS if re.search(r"(?<![A-Za-z+#])" + re.escape(k) + r"(?![A-Za-z+#])", text)]
        low = title.lower()
        seniority = ("senior" if re.search(r"\b(senior|sr|lead|principal|staff)\b", low)
                     else "junior" if re.search(r"\b(junior|jr|associate)\b", low) else "unknown")
        out.append(PostingExtraction(posting_id=pid, is_relevant=True, skills=skills, seniority=seniority))
    return ExtractionBatch(extractions=out)


def _draft(messages) -> BriefDraft:
    """Prose written from the FACTS table the prompt lists: placeholders only, never a digit."""
    text = _human(messages)
    facts = _FACT.findall(text)
    by_label = {label: fid for fid, label, _ in facts}
    shown = {fid: display for fid, _, display in facts}      # a writer may read the values; it still writes placeholders
    request = json.loads(re.search(r"Request: (\{.*?\})\n", text, re.S).group(1))
    role, place = request.get("role") or "this role", request.get("location") or "this market"
    f = by_label.get
    one = shown.get(f("postings_analysed")) == "1"
    skills = [(label[6:], fid) for fid, label, _ in facts if label.startswith("skill:")][:3]
    concentrated = bool(f("employer_concentration"))

    first = (f"{{{f('postings_analysed')}}} relevant {role} {'posting was' if one else 'postings were'} analysed in {place}"
             + (f", out of {{{f('market_total')}}} total Adzuna matches." if f("market_total") else "."))
    pay_share = f("pay_disclosure_share")
    if f("pay_median_annual"):
        second = f"Stated pay centres on {{{f('pay_median_annual')}}} a year, but only {{{pay_share}}} of postings state it."
    elif pay_share and shown.get(pay_share) == "0%":
        second = "No posting states pay."
    elif pay_share:
        second = f"Pay is rarely stated: only {{{pay_share}}} of postings include it."
    else:
        second = "Pay information is limited."
    third = (f" {{{f('top_employer_name')}}} alone accounts for {{{f('top_employer_share')}}} of the roles." if concentrated
             else " Hiring is spread across many employers." if f("employer_spread") else "")

    insights = [InsightDraft(dimension="demand", fact_ids=[x for x in (f("postings_analysed"), f("market_total")) if x],
                             statement=first)]
    if concentrated:
        ids = [f("top_employer_name"), f("top_employer_postings"), f("top_employer_share")]
        insights.append(InsightDraft(dimension="demand", fact_ids=ids,
                                     statement=f"{{{ids[0]}}} posted {{{ids[1]}}} of the analysed roles, {{{ids[2]}}} of the sample, "
                                               "so hiring leans heavily on one employer."))
    elif f("employer_spread"):
        insights.append(InsightDraft(dimension="demand", fact_ids=[f("distinct_employers"), f("postings_analysed")],
                                     statement=f"Hiring is spread across many employers: {{{f('distinct_employers')}}} different "
                                               f"companies posted the {{{f('postings_analysed')}}} analysed roles."))
    elif f("distinct_employers") and f("top_employer_name"):
        insights.append(InsightDraft(dimension="demand", fact_ids=[f("distinct_employers"), f("top_employer_name"), f("top_employer_postings")],
                                     statement=f"Roles come from {{{f('distinct_employers')}}} distinct employers; the largest, "
                                               f"{{{f('top_employer_name')}}}, posted {{{f('top_employer_postings')}}}."))
    if f("senior_share"):
        insights.append(InsightDraft(dimension="demand", fact_ids=[f("senior_share")],
                                     statement=f"{{{f('senior_share')}}} of the roles that state a seniority are senior positions."))
    if f("pay_median_annual"):
        insights.append(InsightDraft(dimension="compensation", fact_ids=[f("pay_median_annual"), f("pay_band_annual")],
                                     statement=f"Stated annual pay has a median of {{{f('pay_median_annual')}}}, with the middle half of postings between {{{f('pay_band_annual')}}}."))
    elif f("pay_min_annual"):
        insights.append(InsightDraft(dimension="compensation", fact_ids=[f("pay_min_annual"), f("pay_max_annual")],
                                     statement=f"Only a handful of postings state pay, ranging from {{{f('pay_min_annual')}}} to {{{f('pay_max_annual')}}}."))
    elif pay_share:
        insights.append(InsightDraft(dimension="compensation", fact_ids=[pay_share],
                                     statement=(f"Pay is rarely disclosed: only {{{pay_share}}} of postings include a salary."
                                                if shown.get(pay_share) != "0%" else
                                                f"Pay is not disclosed: {{{pay_share}}} of postings include a salary.")))
    if skills:
        names = ", ".join(f"{name} ({{{fid}}})" for name, fid in skills)
        insights.append(InsightDraft(dimension="skills", fact_ids=[fid for _, fid in skills],
                                     statement=f"The most requested skills are {names}."))
    elif f("skills_coverage"):
        insights.append(InsightDraft(dimension="skills", fact_ids=[f("skills_coverage")],
                                     statement=f"Skills could be identified in only {{{f('skills_coverage')}}} of the postings, "
                                               "and none appears often enough to count as a clear trend."))
    while len(insights) < 3:
        insights.append(InsightDraft(dimension="demand", fact_ids=[f("postings_analysed")],
                                     statement=f"This brief rests on {{{f('postings_analysed')}}} analysed postings."))
    behind = [x.strip() for x in re.search(r"facts behind it: ([^\n]*)", text).group(1).split(",") if x.strip().startswith("F")]
    reason = ("Rated on demand signals only: " + " and ".join(f"{{{x}}}" for x in behind[:2]) + " in the sample."
              if behind else "Rated on demand signals only.")
    lead = ", ".join(name for name, _ in skills)
    rationale = (f"Searching under the title {role} matches how employers write this role; lead with {lead}, "
                 f"each named in roughly {{{skills[0][1]}}} of postings or more." if skills else
                 f"Searching under the title {role} matches how employers write this role; "
                 f"{{{f('market_total') or f('postings_analysed')}}} {'total matches' if f('market_total') else 'analysed postings'} "
                 "support it, though no skill stands out.")
    return BriefDraft(summary=f"{first} {second}{third}", insights=insights[:8], outlook_reason=reason, rationale=rationale)


class _Scripted:
    """Stands in for llm.structured / llm.agent. Reports a model name so the run notes show it."""

    @staticmethod
    def _answer(on_answer):
        if on_answer is not None:
            on_answer(MODEL_LABEL)

    def structured(self, schema, *, on_answer=None, **_):
        outer = self

        class Runnable:
            def invoke(self, messages):
                text = _human(messages)
                outer._answer(on_answer)
                if schema is ParsedRequest:
                    if "<user_request>" in text:
                        return _parse_request(re.search(r"<user_request>(.*?)</user_request>", text, re.S).group(1))
                    return _merge_answers(text)
                if schema is ClarityAssessment:
                    return ClarityAssessment(is_clear=True)          # the deterministic rule checks decide
                if schema is SearchPlan:
                    return _plan_for(ParsedRequest.model_validate_json(re.search(r"ParsedRequest: (\{.*?\})\n", text, re.S).group(1)))
                if schema is ExtractionBatch:
                    return _extraction(messages)
                if schema is BriefDraft:
                    return _draft(messages)
                raise NotImplementedError(schema)

        return Runnable()

    def agent(self, tools, *, on_answer=None, **_):
        outer = self

        class Runnable:
            def invoke(self, messages):
                outer._answer(on_answer)
                return _agent_reply(messages)

        return Runnable()


@contextmanager
def demo_mode():
    """Offline for the duration: scripted model + recorded Adzuna data through the real cache layer."""
    saved = (llm.structured, llm.agent, adzuna.CACHE_DIR, adzuna._TRANSPORT, os.environ.get("ADZUNA_OFFLINE"))
    scripted = _Scripted()
    with tempfile.TemporaryDirectory() as tmp:
        llm.structured, llm.agent = scripted.structured, scripted.agent
        adzuna.CACHE_DIR, adzuna._TRANSPORT = Path(tmp) / "adzuna", None
        os.environ["ADZUNA_OFFLINE"] = "1"
        try:
            yield
        finally:
            llm.structured, llm.agent, adzuna.CACHE_DIR, adzuna._TRANSPORT = saved[:4]
            if saved[4] is None:
                os.environ.pop("ADZUNA_OFFLINE", None)
            else:
                os.environ["ADZUNA_OFFLINE"] = saved[4]

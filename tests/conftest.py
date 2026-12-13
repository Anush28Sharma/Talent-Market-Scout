"""Shared test doubles. No test makes a live LLM or Adzuna call."""
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from scout import adzuna, llm
from scout.schemas import BriefDraft, ExtractionBatch, InsightDraft, PostingExtraction

FIXTURES = Path(__file__).parent / "fixtures"
_ids = itertools.count(1)


def tool_call(what, where, country="in", days=30, max_results=50, **extra):
    """One search_jobs tool call, shaped like an LLM's."""
    args = {"what": what, "where": where, "country": country, "max_days_old": days, "max_results": max_results, **extra}
    return {"name": "search_jobs", "args": args, "id": f"call-{next(_ids)}", "type": "tool_call"}


def ai_calls(*calls):
    return AIMessage(content="", tool_calls=list(calls))


DONE = AIMessage(content="DONE")


# ---------------------------------------------------------------- scripted LLM behaviours

def _text(messages) -> str:
    return "\n".join(m[1] if isinstance(m, tuple) else str(m.content) for m in messages)


POSTING_BLOCK = re.compile(r'<posting id="([^"]+)">\s*title: (.*?)\s*company: .*?\s*excerpt: (.*?)\s*</posting>', re.S)
KEYWORDS = ["SQL", "Excel", "Python", "Tableau", "Power BI", "PowerBI", "Java", "AWS", "Azure", "Spark", "Looker", "ETL", "JavaScript", "React"]


def keyword_extraction(messages) -> ExtractionBatch:
    """A deterministic stand-in for the extraction LLM: reads the real prompt format, finds known
    tool names in each posting's text, and guesses seniority from the title."""
    out = []
    for pid, title, excerpt in POSTING_BLOCK.findall(messages[-1][1]):   # the human turn only: the system prompt has few-shot examples
        text = f"{title} {excerpt}"
        skills = [k for k in KEYWORDS if re.search(r"(?<![A-Za-z])" + re.escape(k) + r"(?![A-Za-z])", text, re.I)]
        low = title.lower()
        seniority = ("senior" if re.search(r"\b(senior|sr|lead|principal|staff)\b", low)
                     else "junior" if re.search(r"\b(junior|jr|associate)\b", low) else "unknown")
        out.append(PostingExtraction(posting_id=pid, is_relevant=True, skills=skills, seniority=seniority))
    return ExtractionBatch(extractions=out)


FACT_LINE = re.compile(r"^(F\d+) \| (\S+) \|", re.M)


def fake_draft(messages) -> BriefDraft:
    """A valid BriefDraft built only from the fact ids the prompt actually lists."""
    facts = FACT_LINE.findall(_text(messages))
    ids = {label: fid for fid, label in facts}
    first = ids.get("postings_analysed") or facts[0][0]
    second = next((ids[k] for k in ("market_total", "distinct_employers", "pay_disclosure_share") if k in ids),
                  next((fid for fid, _ in facts if fid != first), first))
    insights = [InsightDraft(dimension="demand", fact_ids=[first],
                             statement=f"Fake prose: {{{first}}} relevant postings were analysed.")]
    conc = ids.get("employer_concentration")
    if conc:
        insights.append(InsightDraft(dimension="demand", fact_ids=[conc],
                                     statement=f"Fake prose: one employer holds {{{conc}}} of the roles."))
    pay = ids.get("pay_median_annual") or ids.get("pay_min_annual")
    if pay:
        insights.append(InsightDraft(dimension="compensation", fact_ids=[pay],
                                     statement=f"Fake prose: stated annual pay centres on {{{pay}}}."))
    skill = next((fid for fid, label in facts if label.startswith("skill:")), None) or ids.get("skills_coverage")
    if skill:
        insights.append(InsightDraft(dimension="skills", fact_ids=[skill],
                                     statement=f"Fake prose: the skills signal appears in {{{skill}}} of postings."))
    other = ids.get("market_total") or first
    while len(insights) < 3:
        insights.append(InsightDraft(dimension="demand", fact_ids=[other],
                                     statement=f"Fake prose: Adzuna lists {{{other}}} in total."))
    return BriefDraft(
        summary=f"Fake prose: {{{first}}} relevant postings were studied. A second finding is {{{second}}}.",
        insights=insights, rationale=f"Fake prose: the title and skills follow the postings ({{{first}}}).",
        outlook_reason="Fake prose: rated from demand signals only.")


class FakeLLM:
    """Replaces llm.structured and llm.agent.

    script(schema, *responses): structured-output replies. Each is a model instance, an Exception
    to raise, or a callable(messages) -> instance. The last one repeats.
    script_agent(*responses): tool-calling replies (AIMessage, Exception or callable).
    """

    def __init__(self):
        self.scripts = {}
        self.agent_responses = [DONE]
        self.calls = defaultdict(list)    # schema -> [messages]
        self.kwargs = defaultdict(list)   # schema -> [kwargs passed to llm.structured, e.g. start=1]
        self.agent_calls = []

    def script(self, schema, *responses):
        self.scripts[schema] = list(responses)

    def script_agent(self, *responses):
        self.agent_responses = list(responses)

    def __call__(self, schema, **kw):
        fake = self

        class Runnable:
            def invoke(self, messages):
                fake.calls[schema].append(messages)
                fake.kwargs[schema].append(kw)
                queue = fake.scripts[schema]
                item = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(item, Exception):
                    raise item
                return item(messages) if callable(item) else item

        return Runnable()

    def agent(self, tools, **_):
        fake = self

        class Runnable:
            def invoke(self, messages):
                fake.agent_calls.append(messages)
                queue = fake.agent_responses
                item = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(item, Exception):
                    raise item
                return item(messages) if callable(item) else item

        return Runnable()


@pytest.fixture
def fake(monkeypatch):
    f = FakeLLM()
    f.script(ExtractionBatch, keyword_extraction)   # sensible defaults so any graph run can finish;
    f.script(BriefDraft, fake_draft)                # tests override them with fake.script(...)
    monkeypatch.setattr(llm, "structured", f)
    monkeypatch.setattr(llm, "agent", f.agent)
    return f


class Seeder:
    def seed(self, fixture: str, what: str, where: str, country: str = "in", days: int = 30,
             what_exclude: str | None = None):
        """Put a recorded Adzuna response in the cache under the key a search for these args will use."""
        data = json.loads((FIXTURES / f"{fixture}.json").read_text(encoding="utf-8"))
        self.seed_data(data, what, where, country, days, what_exclude)

    def seed_data(self, data: dict, what: str, where: str, country: str = "in", days: int = 30,
                  what_exclude: str | None = None):
        params = adzuna.build_params(what, where, days, what_exclude)
        adzuna._cache_write(adzuna._cache_key(country, 1, params), data)
        if len(data["results"]) >= 50:  # a full first page: a max_results=100 search will ask for page 2
            adzuna._cache_write(adzuna._cache_key(country, 2, params), {"count": data["count"], "results": []})

    def seed_pages(self, pages: list[dict], what: str, where: str, country: str = "in", days: int = 30):
        """Explicit pages 1..n (each {'count', 'results'}) for searches that want more than 50 results."""
        params = adzuna.build_params(what, where, days)
        for number, data in enumerate(pages, 1):
            adzuna._cache_write(adzuna._cache_key(country, number, params), data)


@pytest.fixture
def offline_adzuna(tmp_path, monkeypatch):
    """ADZUNA_OFFLINE=1 with an empty cache directory: only seeded queries can succeed."""
    monkeypatch.setattr(adzuna, "CACHE_DIR", tmp_path / "adzuna-cache")
    monkeypatch.setenv("ADZUNA_OFFLINE", "1")
    monkeypatch.setattr(adzuna, "_TRANSPORT", None)
    adzuna.reset_budget()
    return Seeder()

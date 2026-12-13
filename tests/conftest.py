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


FACT_LINE = re.compile(r"^(F\d+) \| ([^|]+?) \| ([^|]*?) \| n=([^|]*?) \| (\w+)(?: \| (directional))?$", re.M)
COUNT_LABELS = {"postings_analysed", "market_total"}


def fake_draft(messages) -> BriefDraft:
    """A valid BriefDraft built only from the fact ids the prompt actually lists. Every insight states a finding
    (never a bare count), each has its own main fact, the rationale cites two specific facts, the outlook is plain."""
    rows = FACT_LINE.findall(messages[-1][1])
    ids = {label.strip(): fid for fid, label, _d, _n, _c, _dir in rows}
    directional = {fid for fid, _l, _d, _n, _c, flag in rows if flag}
    first = ids.get("postings_analysed") or rows[0][0]
    specific = [fid for fid, label, *_ in rows if label.strip() not in COUNT_LABELS and fid != first]
    used: set[str] = set()
    insights = []

    def add(dimension, fact_ids, text):
        insights.append(InsightDraft(dimension=dimension, fact_ids=fact_ids, statement=text))
        used.add(fact_ids[0])

    distinct = ids.get("distinct_employers")
    if distinct:
        add("demand", [distinct, first], f"Fake prose: {{{first}}} roles from {{{distinct}}} different employers.")
    conc = ids.get("employer_concentration")
    if conc:
        add("demand", [conc], f"Fake prose: one employer holds {{{conc}}} of the roles.")
    pay = ids.get("pay_median_annual") or ids.get("pay_min_annual")
    if pay:
        add("compensation", [pay], f"Fake prose: stated annual pay centres on {{{pay}}}.")
    skill = next((fid for fid, label, *_ in rows if label.strip().startswith("skill:")), None) or ids.get("skills_coverage")
    if skill:
        word = "a directional hint" if skill in directional else "the skills picture"
        add("skills", [skill], f"Fake prose: {word} appears in {{{skill}}} of postings.")
    for fid in specific:                       # pad with other facts, one main fact each
        if len(insights) >= 3:
            break
        if fid not in used:
            add("demand", [fid], f"Fake prose: another figure worth knowing is {{{fid}}}.")
    if not insights:                           # no data at all: the (exempt) no-data shape
        add("demand", [first], f"Fake prose: {{{first}}} postings were studied.")
    second = distinct or (specific[0] if specific else first)
    cites = [fid for fid in (pay, skill, conc, distinct) if fid] + specific
    pair = list(dict.fromkeys(cites))[:2] or [first]
    return BriefDraft(
        summary=f"Fake prose: {{{first}}} relevant postings were studied. A second finding is {{{second}}}."
                + (f" Pay is {{{pay or ids['pay_disclosure_share']}}}." if pay or "pay_disclosure_share" in ids else ""),
        insights=insights, rationale="Fake prose: the title follows " + " and ".join(f"{{{x}}}" for x in pair) + ".",
        outlook_reason="Fake prose: demand looks steady for this role.")


def only_titles_containing(word: str):
    """A strict stand-in for the relevance check: a posting is relevant only if its title contains `word`."""
    def respond(messages):
        titles = {pid: title for pid, title, _ in POSTING_BLOCK.findall(messages[-1][1])}
        got = keyword_extraction(messages)
        return ExtractionBatch(extractions=[
            e.model_copy(update={"is_relevant": word.lower() in titles[e.posting_id].lower()}) for e in got.extractions])
    return respond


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

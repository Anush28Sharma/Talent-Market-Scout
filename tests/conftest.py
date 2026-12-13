"""Shared test doubles. No test makes a live LLM or Adzuna call."""
import itertools
import json
from collections import defaultdict
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from scout import adzuna, llm

FIXTURES = Path(__file__).parent / "fixtures"
_ids = itertools.count(1)


def tool_call(what, where, country="in", days=30, max_results=50, **extra):
    """One search_jobs tool call, shaped like an LLM's."""
    args = {"what": what, "where": where, "country": country, "max_days_old": days, "max_results": max_results, **extra}
    return {"name": "search_jobs", "args": args, "id": f"call-{next(_ids)}", "type": "tool_call"}


def ai_calls(*calls):
    return AIMessage(content="", tool_calls=list(calls))


DONE = AIMessage(content="DONE")


class FakeLLM:
    """Replaces llm.structured and llm.agent.

    script(schema, *responses): structured-output replies (last one repeats; an Exception is raised).
    script_agent(*responses): tool-calling replies; each is an AIMessage, an Exception or a
    callable(messages) -> AIMessage. Last one repeats.
    """

    def __init__(self):
        self.scripts = {}
        self.agent_responses = [DONE]
        self.calls = defaultdict(list)   # schema -> [messages]
        self.agent_calls = []            # [messages]

    def script(self, schema, *responses):
        self.scripts[schema] = list(responses)

    def script_agent(self, *responses):
        self.agent_responses = list(responses)

    def __call__(self, schema, **_):
        fake = self

        class Runnable:
            def invoke(self, messages):
                fake.calls[schema].append(messages)
                queue = fake.scripts[schema]
                item = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(item, Exception):
                    raise item
                return item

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
    monkeypatch.setattr(llm, "structured", f)
    monkeypatch.setattr(llm, "agent", f.agent)
    return f


class Seeder:
    def __init__(self):
        pass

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


@pytest.fixture
def offline_adzuna(tmp_path, monkeypatch):
    """ADZUNA_OFFLINE=1 with an empty cache directory: only seeded queries can succeed."""
    monkeypatch.setattr(adzuna, "CACHE_DIR", tmp_path / "adzuna-cache")
    monkeypatch.setenv("ADZUNA_OFFLINE", "1")
    monkeypatch.setattr(adzuna, "_TRANSPORT", None)
    adzuna.reset_budget()
    return Seeder()

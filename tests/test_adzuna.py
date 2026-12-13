import json
import os
import time
from pathlib import Path

import httpx
import pytest

from scout import adzuna, config
from scout.adzuna import AdzunaError

FIXTURES = Path(__file__).parent / "fixtures"


def make_result(i, **over):
    r = {
        "id": str(1000 + i),
        "title": f"Data Analyst {i}",
        "description": "Excel and SQL...",
        "created": "2026-12-01T10:00:00Z",
        "redirect_url": f"https://example.test/{i}",
        "company": {"display_name": "Acme"},
        "location": {"display_name": "Bangalore, Karnataka"},
        "category": {"label": "IT Jobs"},
        "contract_type": "permanent",
        "salary_min": 600000.0,
        "salary_max": 800000.0,
        "salary_is_predicted": "0",
    }
    r.update(over)
    return r


def page(n, count=500):
    return {"count": count, "results": [make_result(i) for i in range(n)]}


class FakeAdzuna:
    """httpx transport that replays queued responses and records requests."""

    def __init__(self, *responses):
        self.queue = list(responses)
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        status, body = item if isinstance(item, tuple) else (200, item)
        return httpx.Response(status, json=body)


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(adzuna, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(adzuna, "_sleep", lambda s: None)
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setenv("ADZUNA_OFFLINE", "0")
    monkeypatch.setenv("ADZUNA_MAX_CALLS_PER_RUN", "12")
    adzuna.reset_budget()


@pytest.fixture
def fake(monkeypatch):
    def install(*responses):
        f = FakeAdzuna(*responses)
        monkeypatch.setattr(adzuna, "_TRANSPORT", httpx.MockTransport(f))
        return f
    return install


# ---- pagination / params

def test_paginates_until_max_results(fake):
    f = fake(page(50), page(50), page(50))
    res = adzuna.search("data analyst", "Bangalore", "in", max_results=150)
    assert len(res.results) == 150 and res.pages_fetched == 3 and res.count == 500
    pages = [r.url.path.rsplit("/", 1)[1] for r in f.requests]
    assert pages == ["1", "2", "3"]


def test_stops_on_short_page(fake):
    fake(page(50), page(12))
    res = adzuna.search("x", "y", "in", max_results=9999)
    assert len(res.results) == 62 and res.pages_fetched == 2


def test_caps_at_250_results_over_five_pages(fake):
    f = fake(*[page(50, count=5000) for _ in range(6)])
    res = adzuna.search("x", "y", "in", max_results=9999)
    assert len(res.results) == 250 and res.pages_fetched == 5 and len(f.requests) == 5


def test_stops_once_total_count_is_reached(fake):
    # count == 100 and page 2 is full: a third request would be wasted
    f = fake(page(50, count=100), page(50, count=100), page(50, count=100))
    res = adzuna.search("x", "y", "in", max_results=250)
    assert len(res.results) == 100 and len(f.requests) == 2


def test_request_params_and_only_search_endpoint(fake):
    f = fake(page(3))
    adzuna.search("data analyst", "Bangalore", "in", max_days_old=14, what_exclude="intern")
    req = f.requests[0]
    assert req.url.path == "/v1/api/jobs/in/search/1"
    q = dict(req.url.params)
    assert q["what"] == "data analyst" and q["where"] == "Bangalore"
    assert q["max_days_old"] == "14" and q["results_per_page"] == "50"
    assert q["sort_by"] == "date" and q["what_exclude"] == "intern"
    assert q["app_id"] == "test-id"


def test_unsupported_country_and_empty_query_raise_typed_errors(fake):
    with pytest.raises(AdzunaError) as e:
        adzuna.search("engineer", "Dubai", "ae")
    assert e.value.kind == "bad_request"
    with pytest.raises(AdzunaError):
        adzuna.search("  ", "Pune", "in")


# ---- cache

def test_second_identical_search_uses_cache_and_no_http(fake):
    f = fake(page(5))
    adzuna.search("data analyst", "Bangalore", "in", max_results=50)
    again = adzuna.search("data analyst", "Bangalore", "in", max_results=50)
    assert len(f.requests) == 1
    assert again.pages_from_cache == 1 and adzuna.calls_made() == 1


def test_cache_key_ignores_credentials(fake, monkeypatch):
    fake(page(5))
    adzuna.search("a", "b", "in", max_results=50)
    monkeypatch.setenv("ADZUNA_APP_KEY", "different")
    fake()  # any HTTP would pop from an empty queue
    assert adzuna.search("a", "b", "in", max_results=50).pages_from_cache == 1
    assert not any("test-key" in p.read_text() for p in adzuna.CACHE_DIR.iterdir())


def test_expired_entry_is_refetched_unless_offline(fake, monkeypatch):
    fake(page(5), page(7))
    adzuna.search("a", "b", "in", max_results=50)
    old = time.time() - config.ADZUNA_CACHE_TTL_SECONDS - 10
    for p in adzuna.CACHE_DIR.iterdir():
        os.utime(p, (old, old))
    assert len(adzuna.search("a", "b", "in", max_results=50).results) == 7
    for p in adzuna.CACHE_DIR.iterdir():
        os.utime(p, (old, old))
    monkeypatch.setenv("ADZUNA_OFFLINE", "1")  # offline ignores TTL
    fake()
    assert len(adzuna.search("a", "b", "in", max_results=50).results) == 7


def test_offline_miss_is_an_error_and_makes_no_call(fake, monkeypatch):
    f = fake()
    monkeypatch.setenv("ADZUNA_OFFLINE", "1")
    with pytest.raises(AdzunaError) as e:
        adzuna.search("a", "b", "in")
    assert e.value.kind == "offline" and f.requests == []


def test_corrupt_cache_entry_is_a_miss(fake):
    fake(page(2), page(4))
    adzuna.search("a", "b", "in", max_results=50)
    for p in adzuna.CACHE_DIR.iterdir():
        p.write_text("{not json")
    assert len(adzuna.search("a", "b", "in", max_results=50).results) == 4


def test_errors_are_not_cached(fake):
    fake((401, {}), page(2))
    with pytest.raises(AdzunaError):
        adzuna.search("a", "b", "in", max_results=50)
    assert len(adzuna.search("a", "b", "in", max_results=50).results) == 2


# ---- retry

def test_retries_429_then_succeeds(fake):
    f = fake((429, {}), (503, {}), page(4))
    res = adzuna.search("a", "b", "in", max_results=50)
    assert len(res.results) == 4 and len(f.requests) == 3


def test_retry_uses_exponential_backoff(fake, monkeypatch):
    sleeps = []
    monkeypatch.setattr(adzuna, "_sleep", sleeps.append)
    fake((500, {}), (500, {}), page(1))
    adzuna.search("a", "b", "in", max_results=50)
    assert sleeps == [1, 2]


def test_gives_up_after_three_attempts_with_typed_error(fake):
    f = fake((500, {}), (500, {}), (500, {}), page(1))
    with pytest.raises(AdzunaError) as e:
        adzuna.search("a", "b", "in", max_results=50)
    assert e.value.kind == "server_error" and len(f.requests) == 3


def test_timeout_is_retried(fake):
    f = fake(httpx.ConnectTimeout("slow"), page(2))
    assert len(adzuna.search("a", "b", "in", max_results=50).results) == 2
    assert len(f.requests) == 2


@pytest.mark.parametrize("status,kind", [(401, "auth"), (403, "auth"), (400, "bad_request")])
def test_client_errors_are_not_retried(fake, status, kind):
    f = fake((status, {}), page(1))
    with pytest.raises(AdzunaError) as e:
        adzuna.search("a", "b", "in", max_results=50)
    assert e.value.kind == kind and len(f.requests) == 1


def test_missing_credentials_fail_before_any_call(fake, monkeypatch):
    f = fake(page(1))
    monkeypatch.delenv("ADZUNA_APP_ID")
    with pytest.raises(AdzunaError) as e:
        adzuna.search("a", "b", "in")
    assert e.value.kind == "auth" and f.requests == [] and adzuna.calls_made() == 0


def test_non_json_body_is_bad_response(monkeypatch):
    monkeypatch.setattr(adzuna, "_TRANSPORT",
                        httpx.MockTransport(lambda r: httpx.Response(200, text="<html>")))
    with pytest.raises(AdzunaError) as e:
        adzuna.search("a", "b", "in", max_results=50)
    assert e.value.kind == "bad_response"


# ---- budget

def test_budget_blocks_calls_beyond_limit(fake, monkeypatch):
    monkeypatch.setenv("ADZUNA_MAX_CALLS_PER_RUN", "2")
    f = fake(page(50), page(50), page(50))
    res = adzuna.search("a", "b", "in", max_results=150)
    assert len(f.requests) == 2 and len(res.results) == 100
    assert res.error is not None and res.error.kind == "budget"  # partial, not an exception
    with pytest.raises(AdzunaError) as e:
        adzuna.search("other", "b", "in", max_results=50)
    assert e.value.kind == "budget"


def test_retry_attempts_count_against_budget(fake, monkeypatch):
    monkeypatch.setenv("ADZUNA_MAX_CALLS_PER_RUN", "2")
    fake((500, {}), (500, {}), page(1))
    with pytest.raises(AdzunaError) as e:
        adzuna.search("a", "b", "in", max_results=50)
    assert e.value.kind == "budget" and adzuna.calls_made() == 2


def test_cache_hits_do_not_use_budget(fake, monkeypatch):
    fake(page(5))
    adzuna.search("a", "b", "in", max_results=50)
    monkeypatch.setenv("ADZUNA_MAX_CALLS_PER_RUN", "1")
    for _ in range(3):
        adzuna.search("a", "b", "in", max_results=50)
    assert adzuna.calls_made() == 1


def test_reset_budget(fake, monkeypatch):
    monkeypatch.setenv("ADZUNA_MAX_CALLS_PER_RUN", "1")
    fake(page(1), page(1))
    adzuna.search("a", "b", "in", max_results=50)
    adzuna.reset_budget()
    adzuna.search("c", "b", "in", max_results=50)


# ---- mapping

def test_to_posting_maps_fields():
    p = adzuna.to_posting(make_result(1))
    assert p.id == "1001" and p.company == "Acme" and p.category == "IT Jobs"
    assert p.url == "https://example.test/1" and p.salary_disclosed


def test_to_posting_tolerates_missing_fields_and_int_flag():
    p = adzuna.to_posting({"id": 7, "title": "T", "salary_is_predicted": 1, "salary_min": "50000"})
    assert p.id == "7" and p.company == "" and p.salary_is_predicted == "1" and p.salary_min == 50000.0
    assert adzuna.to_posting({"title": "no id"}) is None
    assert adzuna.to_posting({"id": 1}) is None


def test_predicted_salary_is_not_disclosed():
    p = adzuna.to_posting(make_result(1, salary_is_predicted="1"))
    assert not p.salary_disclosed
    assert not adzuna.to_posting(make_result(1, salary_min=None, salary_max=None)).salary_disclosed


# ---- the tool

def test_tool_returns_summary_and_artifact(fake):
    rows = [make_result(0), make_result(1, salary_is_predicted="1"),
            make_result(2, salary_min=None, salary_max=None)]
    fake({"count": 321, "results": rows})
    content, artifact = adzuna.search_jobs.func("data analyst", "Bangalore", "in", max_results=50)
    assert content.startswith("3 returned of 321 total. 1 with employer-stated pay.")
    assert "Top titles:" in content
    assert len(artifact["postings"]) == 3 and artifact["count"] == 321 and artifact["error"] is None


def test_tool_invoked_via_toolcall_gives_toolmessage_with_artifact(fake):
    fake(page(4))
    msg = adzuna.search_jobs.invoke({"type": "tool_call", "id": "c1", "name": "search_jobs",
                                     "args": {"what": "a", "where": "b", "country": "in"}})
    assert "4 returned" in msg.content and len(msg.artifact["postings"]) == 4


@pytest.mark.parametrize("responses", [[(500, {})] * 3, [(401, {})]])
def test_tool_never_raises_on_api_errors(fake, responses):
    fake(*responses)
    content, artifact = adzuna.search_jobs.func("a", "b", "in")
    assert content.startswith("ERROR:") and artifact["postings"] == [] and artifact["error"]


def test_tool_reports_unsupported_country_as_message():
    content, artifact = adzuna.search_jobs.func("engineer", "Dubai", "ae")
    assert content.startswith("ERROR: bad_request") and artifact["postings"] == []


def test_tool_flags_partial_results(fake, monkeypatch):
    monkeypatch.setenv("ADZUNA_MAX_CALLS_PER_RUN", "1")
    fake(page(50), page(50))
    content, artifact = adzuna.search_jobs.func("a", "b", "in", max_results=100)
    assert "partial" in content and len(artifact["postings"]) == 50 and artifact["error"].startswith("budget")


# ---- recorded fixtures (skipped until scripts/record_fixtures.py has run)

RECORDED = sorted(f for f in FIXTURES.glob("*.json") if not f.name.startswith("live_run_"))   # raw API responses only


@pytest.mark.skipif(not RECORDED, reason="no recorded fixtures yet: run scripts/record_fixtures.py")
@pytest.mark.parametrize("path", RECORDED, ids=lambda p: p.stem)
def test_recorded_fixture_parses(path, monkeypatch):
    data = json.loads(path.read_text(encoding="utf-8"))
    def serve(request):   # the recorded page 1, then nothing more (the recording holds one page only)
        page = request.url.path.rsplit("/", 1)[1]
        return httpx.Response(200, json=data if page == "1" else {"count": data["count"], "results": []})

    monkeypatch.setattr(adzuna, "_TRANSPORT", httpx.MockTransport(serve))
    content, artifact = adzuna.search_jobs.func("x", "y", "in", max_results=50)
    assert not content.startswith("ERROR")
    assert len(artifact["postings"]) == len(data["results"]) - sum(
        1 for r in data["results"] if adzuna.to_posting(r) is None)
    assert artifact["count"] == data["count"]

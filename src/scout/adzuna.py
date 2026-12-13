"""Adzuna client: disk cache, tenacity retry, per-run call budget, and the `search_jobs` tool.

This is the ONLY module that talks HTTP to Adzuna. It only ever calls the /search endpoint
(never the histogram or salary-history endpoints). Errors are typed (`AdzunaError`) and the
tool turns them into message text, so nothing raises into the graph.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from langchain_core.tools import tool
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from scout import config
from scout.schemas import Posting

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "adzuna"

# Test seams: tests swap these instead of hitting the network or sleeping.
_TRANSPORT: httpx.BaseTransport | None = None
_sleep = time.sleep

_calls_made = 0  # process-level count of real HTTP requests (cache hits are free)


class AdzunaError(Exception):
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


class _Transient(AdzunaError):
    """429 / 5xx / timeout / connection problem: worth retrying."""


# ---------------------------------------------------------------- budget

def max_calls_per_run() -> int:
    try:
        return int(os.environ.get("ADZUNA_MAX_CALLS_PER_RUN", config.ADZUNA_DEFAULT_MAX_CALLS_PER_RUN))
    except ValueError:
        return config.ADZUNA_DEFAULT_MAX_CALLS_PER_RUN


def reset_budget() -> None:
    """Call at the start of each run."""
    global _calls_made
    _calls_made = 0


def calls_made() -> int:
    return _calls_made


def _is_offline() -> bool:
    return os.environ.get("ADZUNA_OFFLINE", "0") == "1"


# ---------------------------------------------------------------- cache

def _cache_key(country: str, page: int, params: dict[str, Any]) -> str:
    # Credentials are not part of the key: the same query shares a cache entry whichever key made it.
    blob = json.dumps({"country": country, "page": page, **params}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()


def _cache_read(key: str, ignore_ttl: bool) -> dict | None:
    path = CACHE_DIR / f"{key}.json"
    try:
        if not ignore_ttl and time.time() - path.stat().st_mtime > config.ADZUNA_CACHE_TTL_SECONDS:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # missing or corrupt entry counts as a miss


def _cache_write(key: str, data: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_DIR / f"{key}.json.tmp"
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(CACHE_DIR / f"{key}.json")
    except OSError:
        pass  # a cache that can't be written must not break a run


# ---------------------------------------------------------------- HTTP

def _request_once(url: str, params: dict[str, Any]) -> dict:
    """One HTTP attempt. Counts against the budget. Raises AdzunaError."""
    global _calls_made
    if _calls_made >= max_calls_per_run():
        raise AdzunaError("budget", f"call budget of {max_calls_per_run()} per run is used up")
    _calls_made += 1
    try:
        with httpx.Client(timeout=config.ADZUNA_HTTP_TIMEOUT_SECONDS, transport=_TRANSPORT) as client:
            resp = client.get(url, params=params)
    except httpx.TimeoutException as e:
        raise _Transient("timeout", str(e)) from e
    except httpx.TransportError as e:
        raise _Transient("network", str(e)) from e

    if resp.status_code == 429:
        raise _Transient("rate_limited", "HTTP 429")
    if resp.status_code >= 500:
        raise _Transient("server_error", f"HTTP {resp.status_code}")
    if resp.status_code in (401, 403):
        raise AdzunaError("auth", f"HTTP {resp.status_code}: check ADZUNA_APP_ID / ADZUNA_APP_KEY")
    if resp.status_code != 200:
        raise AdzunaError("bad_request", f"HTTP {resp.status_code}")
    try:
        data = resp.json()
    except ValueError as e:
        raise AdzunaError("bad_response", "body was not JSON") from e
    if not isinstance(data, dict) or "results" not in data:
        raise AdzunaError("bad_response", "no 'results' field")
    return data


def fetch_page(country: str, page: int, params: dict[str, Any]) -> tuple[dict, bool]:
    """Return (raw response, from_cache) for one search page.

    Order: cache -> (offline stops here) -> credentials -> retried HTTP call -> cache write.
    """
    key = _cache_key(country, page, params)
    cached = _cache_read(key, ignore_ttl=_is_offline())
    if cached is not None:
        return cached, True
    if _is_offline():
        raise AdzunaError("offline", "ADZUNA_OFFLINE=1 and this query is not in the cache")

    app_id, app_key = os.environ.get("ADZUNA_APP_ID"), os.environ.get("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise AdzunaError("auth", "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set")

    url = f"{config.ADZUNA_BASE_URL}/{country}/search/{page}"
    full = {"app_id": app_id, "app_key": app_key, **params}
    retrying = Retrying(
        stop=stop_after_attempt(config.ADZUNA_RETRY_ATTEMPTS),
        wait=wait_exponential(multiplier=1, min=1, max=4),  # 1 s, 2 s
        retry=retry_if_exception_type(_Transient),
        sleep=lambda s: _sleep(s),
        reraise=True,
    )
    data = retrying(_request_once, url, full)
    _cache_write(key, data)
    return data, False


# ---------------------------------------------------------------- search

@dataclass
class SearchResult:
    results: list[dict] = field(default_factory=list)  # raw Adzuna result dicts
    count: int = 0                                     # Adzuna's total matches for the query
    pages_fetched: int = 0
    pages_from_cache: int = 0
    error: AdzunaError | None = None                   # set when a later page failed (partial data)


def build_params(what: str, where: str, max_days_old: int = 30,
                 what_exclude: str | None = None, distance: int | None = None) -> dict[str, Any]:
    """The query params (minus credentials and page) for one search. Also the cache-key input."""
    params: dict[str, Any] = {
        "what": what.strip(),
        "where": where.strip(),
        "results_per_page": config.ADZUNA_PAGE_SIZE,
        "max_days_old": int(max_days_old),
        "sort_by": "date",
    }
    if distance is not None:
        params["distance"] = int(distance)
    if what_exclude:
        params["what_exclude"] = what_exclude.strip()
    return {k: v for k, v in params.items() if v != ""}


def search(
    what: str,
    where: str,
    country: str,
    max_days_old: int = 30,
    max_results: int = config.PLAN_TARGET_DEFAULT,
    what_exclude: str | None = None,
    distance: int | None = None,
) -> SearchResult:
    """Paginate (50 per page). If Adzuna has <= 250 matches in total, fetch ALL of them; otherwise fetch
    up to max_results (cap 250). Stops early at the total count or a short page. Raises AdzunaError if page 1 fails;
    if a later page fails, returns what was fetched with `error` set."""
    country = country.strip().lower()
    if country not in config.SUPPORTED_COUNTRIES:
        raise AdzunaError("bad_request", f"unsupported country '{country}'")
    if not what.strip():
        raise AdzunaError("bad_request", "'what' is empty")

    max_results = max(1, min(int(max_results), config.ADZUNA_MAX_RESULTS))
    params = build_params(what, where, max_days_old, what_exclude, distance)

    out = SearchResult()
    limit = max_results
    for page in range(1, config.ADZUNA_MAX_PAGES + 1):
        try:
            data, cached = fetch_page(country, page, params)
        except AdzunaError as e:
            if page == 1:
                raise
            out.error = e
            break
        rows = data.get("results") or []
        out.results.extend(rows)
        out.count = int(data.get("count") or out.count)
        out.pages_fetched += 1
        out.pages_from_cache += int(cached)
        if page == 1 and 0 < out.count <= config.ADZUNA_MAX_RESULTS:
            limit = out.count            # Adzuna has few enough matches to fetch every one of them
        if len(rows) < config.ADZUNA_PAGE_SIZE:
            break  # last page
        if len(out.results) >= limit or (out.count and len(out.results) >= out.count):
            break  # wanted amount reached, or everything Adzuna has for this query
    out.results = out.results[:limit]
    return out


# ---------------------------------------------------------------- mapping + tool

def _num(v: Any) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def to_posting(raw: dict) -> Posting | None:
    """Flatten one raw result. Returns None if it has no id or title."""
    if raw.get("id") is None or not raw.get("title"):
        return None
    predicted = raw.get("salary_is_predicted")
    return Posting(
        id=str(raw["id"]),
        title=str(raw["title"]),
        company=((raw.get("company") or {}).get("display_name")) or "",
        location=((raw.get("location") or {}).get("display_name")) or "",
        description=raw.get("description") or "",
        created=raw.get("created"),
        url=raw.get("redirect_url"),
        salary_min=_num(raw.get("salary_min")),
        salary_max=_num(raw.get("salary_max")),
        salary_is_predicted=None if predicted is None else str(predicted),
        contract_type=raw.get("contract_type"),
        contract_time=raw.get("contract_time"),
        category=((raw.get("category") or {}).get("label")),
    )


def _top_titles(postings: list[Posting], n: int = 5) -> list[str]:
    return [t for t, _ in Counter(p.title.strip().lower() for p in postings).most_common(n)]


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    where: str,
    country: str,
    max_days_old: int = 30,
    max_results: int = config.PLAN_TARGET_DEFAULT,
    what_exclude: str | None = None,
):
    """Search live job postings on Adzuna.

    what: job title keywords, e.g. "data analyst". where: city or region, e.g. "Bangalore".
    country: 2-letter Adzuna code (in, us, gb...). max_days_old: posting age limit in days.
    max_results: how many to fetch, use the plan's target (cap 250). If Adzuna has 250 or fewer matches
    in total, all of them are fetched. what_exclude: words to exclude from matches.
    Returns a short summary; the full postings are kept by the system, not shown to you.
    """
    query = {"what": what, "where": where, "country": country,
             "max_days_old": max_days_old, "max_results": max_results, "what_exclude": what_exclude}
    try:
        res = search(what, where, country, max_days_old, max_results, what_exclude)
    except AdzunaError as e:
        msg = f"ERROR: {e.kind} ({e.detail}). Try fewer calls or different terms."
        return msg, {"postings": [], "count": 0, "query": query, "error": f"{e.kind}: {e.detail}"}

    postings = [p for p in (to_posting(r) for r in res.results) if p is not None]
    summary = (
        f"{len(postings)} returned of {res.count} total. "
        f"{sum(p.salary_disclosed for p in postings)} with employer-stated pay. "
        f"Top titles: {_top_titles(postings)}."
    )
    error = None
    if res.error is not None:
        error = f"{res.error.kind}: {res.error.detail}"
        summary += f" WARNING: a later page failed ({error}); results are partial."
    return summary, {"postings": postings, "count": res.count, "query": query, "error": error}

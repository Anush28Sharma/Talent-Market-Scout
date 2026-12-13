"""Record 3 raw Adzuna search responses (page 1 only = 3 API calls) into tests/fixtures.

Needs ADZUNA_APP_ID / ADZUNA_APP_KEY in .env. Goes through scout.adzuna.fetch_page so it
shares the cache/retry/budget. Run once: python scripts/record_fixtures.py
"""
import json
import sys
from pathlib import Path

from scout import adzuna, config

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

QUERIES = {
    "bangalore_data_analyst": ("in", {"what": "data analyst", "where": "Bangalore"}),
    "austin_software_engineer": ("us", {"what": "software engineer", "where": "Austin"}),
    "niche_rust_pune": ("in", {"what": "rust developer", "where": "Pune"}),
}


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    adzuna.reset_budget()
    for name, (country, q) in QUERIES.items():
        params = {**q, "results_per_page": config.ADZUNA_PAGE_SIZE, "max_days_old": 30, "sort_by": "date"}
        try:
            data, _ = adzuna.fetch_page(country, 1, params)
        except adzuna.AdzunaError as e:
            print(f"{name}: FAILED {e}")
            return 1
        (FIXTURES / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        print(f"{name}: count={data.get('count')} results={len(data.get('results', []))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


import json
from pathlib import Path

import pytest

from scout import adzuna
from scout.processing.dedupe import dedupe, norm_company
from scout.processing.relevance import is_relevant_title
from scout.schemas import Posting

FIX = Path(__file__).parent / "fixtures"


def P(id, title="Data Analyst", company="Acme", location="Pune", created="2026-12-01", **kw):
    return Posting(id=str(id), title=title, company=company, location=location, created=created, **kw)


# ---- dedupe

def test_exact_id_duplicates_are_dropped_first_wins():
    r = dedupe([P(1), P(1, title="Other"), P(2, company="Zed")])
    assert [p.id for p in r.postings] == ["1", "2"] and r.exact_removed == 1 and r.near_removed == 0


def test_same_ad_on_two_boards_collapses_and_keeps_the_newest():
    old = P(1, created="2026-11-01", company="Acme Pvt. Ltd.")
    new = P(2, created="2026-12-05", company="ACME Private Limited", title="data analyst!")
    r = dedupe([old, new])
    assert [p.id for p in r.postings] == ["2"] and r.near_removed == 1


def test_pay_is_merged_from_the_older_copy_when_the_newest_has_none():
    old = P(1, created="2026-11-01", salary_min=500000, salary_max=700000, salary_is_predicted="0")
    new = P(2, created="2026-12-05")
    (kept,) = dedupe([old, new]).postings
    assert kept.id == "2" and kept.salary_min == 500000 and kept.salary_disclosed


def test_predicted_pay_is_never_copied_over_as_stated_pay():
    old = P(1, created="2026-11-01", salary_min=1, salary_max=2, salary_is_predicted="1")
    (kept,) = dedupe([old, P(2, created="2026-12-05")]).postings
    assert kept.salary_min is None and not kept.salary_disclosed


def test_stated_pay_replaces_predicted_pay_on_the_winner():
    stated = P(1, created="2026-11-01", salary_min=500, salary_max=600, salary_is_predicted="0")
    predicted_new = P(2, created="2026-12-05", salary_min=9, salary_max=9, salary_is_predicted="1")
    (kept,) = dedupe([stated, predicted_new]).postings
    assert kept.id == "2" and kept.salary_min == 500 and kept.salary_is_predicted == "0"


def test_different_locations_or_companies_are_not_duplicates():
    r = dedupe([P(1), P(2, location="Delhi"), P(3, company="Other")])
    assert len(r.postings) == 3


def test_company_suffix_normalisation():
    assert norm_company("Infosys Limited") == norm_company("INFOSYS Ltd.") == "infosys"


def test_dedupe_empty():
    assert dedupe([]).postings == []


def test_dedupe_on_the_bangalore_fixture_removes_the_near_duplicates():
    rows = json.loads((FIX / "bangalore_data_analyst.json").read_text(encoding="utf-8"))["results"]
    postings = [adzuna.to_posting(r) for r in rows]
    r = dedupe(postings)
    assert r.exact_removed == 0 and r.near_removed >= 1 and len(r.postings) == 50 - r.near_removed


# ---- relevance

@pytest.mark.parametrize("title,expected", [
    ("Data Analyst", True),
    ("Senior Data Analyst - Finance", True),
    ("Sr. Data Analysts", True),
    ("Clinical Data Analyst II", True),
    ("Senior Analyst/Associate - Data Analyst", True),
    ("Data Entry Clerk", False),
    ("Market Analyst", False),            # right head noun, wrong modifier
    ("Data Scientist", False),
    ("Data Analyst Intern", False),       # exclusion word
    ("Sales Data Analyst", True),      # only intern/trainee/apprentice are excluded by default now
    ("Senior Application Solution Developer", False),
])
def test_data_analyst_titles(title, expected):
    assert is_relevant_title(title, "Data Analyst", ["Business Data Analyst"]) is expected


def test_variants_widen_the_match():
    assert not is_relevant_title("Rust Engineer - SWF", "Rust Developer")
    assert is_relevant_title("Rust Engineer - SWF", "Rust Developer", ["Rust Engineer"])


def test_a_modifier_is_required_when_the_role_has_one():
    assert not is_relevant_title("Senior Full Stack Developer", "Rust Developer", ["Rust Engineer"])


def test_single_word_roles():
    assert is_relevant_title("Staff Nurse", "Nurse")
    assert not is_relevant_title("Nursery Assistant", "Nurse")


def test_exclusion_is_lifted_when_the_role_asks_for_it():
    assert is_relevant_title("Sales Manager", "Sales Manager")
    assert is_relevant_title("Software Intern", "Software Intern")      # role asks for 'intern'
    assert is_relevant_title("Data Analyst", "Data Analyst", exclusions=["analyst"])  # role words always win


def test_custom_exclusions():
    assert not is_relevant_title("Data Analyst - Contract", "Data Analyst", exclusions=["contract"])


def test_empty_title_or_role():
    assert not is_relevant_title("", "Data Analyst")
    assert not is_relevant_title("Data Analyst", "")


def test_bangalore_fixture_relevance_counts():
    rows = json.loads((FIX / "bangalore_data_analyst.json").read_text(encoding="utf-8"))["results"]
    kept = [r["title"] for r in rows if is_relevant_title(r["title"], "Data Analyst", ["Business Analyst"])]
    assert 10 <= len(kept) < 30 and "Data Analyst" in kept
    assert "IT Delivery" not in kept and "Associate, FP&A" not in kept

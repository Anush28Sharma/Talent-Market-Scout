"""Dedupe postings: exact Adzuna id, then near-duplicates (same ad syndicated across boards).

Pure Python. Near-duplicate key = (company, title, location), each normalised. Within a group the
most recent `created` wins; if the winner has no employer-stated pay but another copy does, the pay
is copied over.
"""
import re
from dataclasses import dataclass

from scout.schemas import Posting

_COMPANY_SUFFIXES = {"pvt", "ltd", "limited", "inc", "llc", "private", "corp", "corporation", "co", "plc", "gmbh"}


def norm(text: str) -> str:
    """Lowercase, drop punctuation, collapse spaces."""
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).split())


def norm_company(name: str) -> str:
    words = [w for w in norm(name).split() if w not in _COMPANY_SUFFIXES]
    return " ".join(words)


def near_key(p: Posting) -> tuple[str, str, str]:
    return (norm_company(p.company), norm(p.title), norm(p.location))


@dataclass
class DedupeResult:
    postings: list[Posting]
    exact_removed: int = 0
    near_removed: int = 0


def _merge_pay(winner: Posting, group: list[Posting]) -> Posting:
    if winner.salary_disclosed:
        return winner
    donor = next((p for p in group if p.salary_disclosed), None)
    if donor is None:
        return winner
    return winner.model_copy(update={
        "salary_min": donor.salary_min, "salary_max": donor.salary_max,
        "salary_is_predicted": donor.salary_is_predicted,
    })


def dedupe(postings: list[Posting]) -> DedupeResult:
    seen_ids: set[str] = set()
    unique: list[Posting] = []
    for p in postings:
        if p.id in seen_ids:
            continue
        seen_ids.add(p.id)
        unique.append(p)
    exact_removed = len(postings) - len(unique)

    groups: dict[tuple[str, str, str], list[Posting]] = {}
    for p in unique:  # dicts keep first-seen order, so the output order is deterministic
        groups.setdefault(near_key(p), []).append(p)

    kept: list[Posting] = []
    for group in groups.values():
        winner = max(group, key=lambda p: p.created or "")  # ISO timestamps sort as text; ties keep the first
        kept.append(_merge_pay(winner, group))
    return DedupeResult(kept, exact_removed, len(unique) - len(kept))

"""Skill cleaning and canonicalisation (PLAN section 6). Pure Python, no LLM call.

Per-posting extraction (an LLM) gives raw skill strings. Here they are checked against the posting
text (a skill the text does not contain is dropped), mapped to canonical names with the alias table
in config.py then rapidfuzz, and counted ONCE per posting (a set of posting ids per skill).
"""
import re

from rapidfuzz import fuzz, process

from scout import config
from scout.schemas import Posting, PostingExtraction

_KEEP = re.compile(r"[^a-z0-9+#./ ]+")


def skill_key(raw: str) -> str:
    """Lowercase, hyphens/underscores to spaces, drop odd punctuation, collapse spaces."""
    text = raw.lower().replace("-", " ").replace("_", " ")
    return " ".join(_KEEP.sub(" ", text).split()).strip(" .")


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", text.lower())


def mentioned_in(skill: str, text: str) -> bool:
    """Is the skill (or a spacing/punctuation variant of it) literally in the posting text?"""
    needle = _compact(skill)
    return bool(needle) and needle in _compact(text)


class Canonicaliser:
    """alias table first, then fuzzy match (>= SKILL_FUZZY_THRESHOLD) against everything known so far."""

    def __init__(self) -> None:
        self.by_key: dict[str, str] = {k: v for k, v in config.SKILL_ALIASES.items()}
        for canonical in set(config.SKILL_ALIASES.values()):
            self.by_key.setdefault(skill_key(canonical), canonical)

    def canonical(self, raw: str) -> str | None:
        key = skill_key(raw)
        if not key or len(key) > config.MAX_SKILL_NAME_LEN:
            return None
        if key in self.by_key:
            known = self.by_key[key]
            # prefer a spelling that has capitals ('Tableau' over 'tableau') for names not in the alias table
            if known == known.lower() and raw.strip() != raw.strip().lower() and key not in config.SKILL_ALIASES:
                self.by_key[key] = known = raw.strip()
            return known
        if len(key) >= config.SKILL_MIN_FUZZY_LEN:
            match = process.extractOne(key, list(self.by_key), scorer=fuzz.ratio, score_cutoff=config.SKILL_FUZZY_THRESHOLD)
            if match is not None:
                return self.by_key[match[0]]
        self.by_key[key] = raw.strip()
        return raw.strip()


def clean_extractions(
    returned: list[PostingExtraction], postings: list[Posting]
) -> tuple[list[PostingExtraction], list[str]]:
    """Guard the LLM's output: only requested ids, one per id, only skills the text really contains."""
    by_id = {p.id: p for p in postings}
    out: dict[str, PostingExtraction] = {}
    notes: list[str] = []
    unknown_ids = dropped_skills = 0
    for e in returned:
        post = by_id.get(e.posting_id)
        if post is None:
            unknown_ids += 1
            continue
        if e.posting_id in out:
            continue
        text = f"{post.title} {post.description}"
        seen: set[str] = set()
        kept: list[str] = []
        for raw in e.skills:
            key = skill_key(raw)
            if not key or key in seen:
                continue
            if len(key) > config.MAX_SKILL_NAME_LEN or not mentioned_in(raw, text):
                dropped_skills += 1
                continue
            seen.add(key)
            kept.append(raw.strip())
        out[e.posting_id] = e.model_copy(update={"skills": kept[: config.MAX_SKILLS_PER_POSTING]})
    if unknown_ids:
        notes.append(f"Extraction returned {unknown_ids} entries for unknown posting ids; ignored")
    if dropped_skills:
        notes.append(f"{dropped_skills} extracted skills were not found in the posting text and were dropped")
    missing = len(postings) - len(out)
    if missing:
        notes.append(f"Extraction skipped {missing} postings; they stay in the analysis without skills")
    return list(out.values()), notes


def build_skill_counts(extractions: list[PostingExtraction], analysed_ids: set[str]) -> dict[str, list[str]]:
    """canonical skill -> sorted posting ids. A set, so a skill counts once per posting.
    Only postings relevant in BOTH filters count (title filter already applied; LLM verdict here)."""
    canon = Canonicaliser()
    sets: dict[str, set[str]] = {}
    for e in extractions:
        if not e.is_relevant or e.posting_id not in analysed_ids:
            continue
        for raw in e.skills:
            name = canon.canonical(raw)
            if name:
                sets.setdefault(name, set()).add(e.posting_id)
    ordered = sorted(sets.items(), key=lambda kv: (-len(kv[1]), kv[0].lower()))
    return {name: sorted(ids) for name, ids in ordered}

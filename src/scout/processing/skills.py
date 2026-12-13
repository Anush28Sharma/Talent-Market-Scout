"""Skill cleaning, matching and canonicalisation (PLAN section 6). Pure Python, no LLM call.

Two sources of skills per posting, united and counted ONCE per posting:
1. the language model's extraction (guarded: a skill the text does not contain is dropped), and
2. a deterministic matcher: a catalogue of ~150 common skills with aliases, word-boundary regexes,
   run on title + excerpt. It guarantees the common tools are never missed.
Names are canonicalised with the alias table, then rapidfuzz (>= 92) for near spellings.
"""
import re

from rapidfuzz import fuzz, process

from scout import config
from scout.processing.confidence import confidence, skill_consistent
from scout.schemas import Posting, PostingExtraction
from scout.skill_catalog import SKILL_CATALOG

_KEEP = re.compile(r"[^a-z0-9+#./ ]+")


def skill_key(raw: str) -> str:
    """Lowercase, hyphens/underscores to spaces, drop odd punctuation, collapse spaces."""
    text = raw.lower().replace("-", " ").replace("_", " ")
    return " ".join(_KEEP.sub(" ", text).split()).strip(" .")


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", text.lower())


def is_generic(raw: str) -> bool:
    """Soft skills and generic phrases ('communication', 'problem solving') are not skills a CSM can act on."""
    return skill_key(raw) in config.GENERIC_SKILL_STOPLIST


def mentioned_in(skill: str, text: str) -> bool:
    """Is the skill (or a spacing/punctuation variant of it) literally in the posting text?"""
    needle = _compact(skill)
    return bool(needle) and needle in _compact(text)


# ---------------------------------------------------------------- the deterministic matcher

# Words that make a bare 'Excel' a verb ("excel in a fast-paced environment"), not the tool.
_NOT_A_VERB = r"(?!\s+(?:in|at|as|with|and\s+(?:grow|thrive|lead))\b)"


def _alias_regex(alias: str, canonical: str) -> re.Pattern:
    """Word-boundary pattern for one alias. '=' prefix = case-sensitive."""
    case_sensitive = alias.startswith("=")
    body = re.escape(alias.lstrip("="))
    tail = _NOT_A_VERB if canonical == "Excel" else ""
    # not glued to other letters/digits on either side ('Java' must not match 'JavaScript')
    return re.compile(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9]){tail}", 0 if case_sensitive else re.IGNORECASE)


# Canonical names that are ordinary words or single letters. They match only through their explicit
# (usually case-sensitive) aliases, never as a bare lower-case word.
_AMBIGUOUS_CANONICALS = {"Go", "R", "Excel", "Rust", "Scala", "SAS", "Git", "iOS", "Jest", "Bash", "Flask"}


def _build_matchers() -> list[tuple[str, list[re.Pattern]]]:
    out = []
    for canonical, aliases in SKILL_CATALOG.items():
        names = [canonical, *aliases]
        patterns = [_alias_regex(a, canonical) for a in names if not (a == canonical and canonical in _AMBIGUOUS_CANONICALS)]
        out.append((canonical, patterns))
    return out


_MATCHERS = _build_matchers()


def match_skills(text: str) -> list[str]:
    """Canonical names of every catalogue skill named in `text`, in catalogue order."""
    return [canonical for canonical, patterns in _MATCHERS if any(p.search(text) for p in patterns)]


# ---------------------------------------------------------------- canonicalising the LLM's strings

class Canonicaliser:
    """alias table first, then fuzzy match (>= SKILL_FUZZY_THRESHOLD) against everything known so far."""

    def __init__(self) -> None:
        self.by_key: dict[str, str] = dict(config.SKILL_ALIASES)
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
    returned: list[PostingExtraction], postings: list[Posting], keep_ids: set[str] | None = None,
) -> tuple[list[PostingExtraction], list[str]]:
    """Guard the LLM's output: only requested ids, one per id, only skills the text really contains, no generic
    phrases as skills, and no rejection of a posting the title filter already KEPT (`keep_ids`: its title is the
    role or in its family, so the model has no veto)."""
    by_id = {p.id: p for p in postings}
    out: dict[str, PostingExtraction] = {}
    notes: list[str] = []
    unknown_ids = dropped_skills = protected = 0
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
            if is_generic(raw):
                continue
            if len(key) > config.MAX_SKILL_NAME_LEN or not mentioned_in(raw, text):
                dropped_skills += 1
                continue
            seen.add(key)
            kept.append(raw.strip())
        update: dict = {"skills": kept[: config.MAX_SKILLS_PER_POSTING]}
        if keep_ids and not e.is_relevant and e.posting_id in keep_ids:
            update["is_relevant"] = True      # the title says it is this role; the model's veto does not stand
            protected += 1
        out[e.posting_id] = e.model_copy(update=update)
    if unknown_ids:
        notes.append(f"Extraction returned {unknown_ids} entries for unknown posting ids; ignored")
    if protected:
        notes.append(f"{protected} postings the model rejected were kept because their titles match the requested role")
    if dropped_skills:
        notes.append(f"{dropped_skills} extracted skills were not found in the posting text and were dropped")
    missing = len(postings) - len(out)
    if missing:
        notes.append(f"Extraction skipped {missing} postings; they stay in the analysis without skills")
    return list(out.values()), notes


# ---------------------------------------------------------------- counting

def build_skill_counts(
    extractions: list[PostingExtraction], postings: list[Posting], analysed_ids: set[str]
) -> dict[str, list[str]]:
    """canonical skill -> sorted posting ids. LLM skills UNION matcher skills per posting, as sets, so a
    skill counts once per posting. Only postings relevant in BOTH filters count."""
    canon = Canonicaliser()
    llm_skills = {e.posting_id: e.skills for e in extractions}
    sets: dict[str, set[str]] = {}
    for p in postings:
        if p.id not in analysed_ids:
            continue
        found = set(match_skills(f"{p.title} {p.description}"))
        for raw in llm_skills.get(p.id, []):
            name = None if is_generic(raw) else canon.canonical(raw)
            if name:
                found.add(name)
        for name in found:
            sets.setdefault(name, set()).add(p.id)
    ordered = sorted(sets.items(), key=lambda kv: (-len(kv[1]), kv[0].lower()))
    return {name: sorted(ids) for name, ids in ordered}


def qualifying_skills(skill_counts: dict[str, list[str]], n_analysed: int) -> dict[str, list[str]]:
    """Only skills that appear in >= LEAD_SKILL_MIN_POSTINGS postings AND >= LEAD_SKILL_MIN_SHARE of
    the analysed postings. Anything less is a coincidence, not a trend."""
    if not n_analysed:
        return {}
    return {name: ids for name, ids in skill_counts.items()
            if len(ids) >= config.LEAD_SKILL_MIN_POSTINGS and len(ids) / n_analysed >= config.LEAD_SKILL_MIN_SHARE}


def lead_skill_rows(skill_counts: dict[str, list[str]], n_analysed: int) -> list[dict]:
    """The top skills by postings, at most MAX_LEAD_SKILLS, each in at least LEAD_SKILL_DIRECTIONAL_MIN postings.
    A skill under the 'in demand' bar (>= 3 postings AND >= 10%) is still listed but marked directional and
    never rated above Low confidence. Empty only if no skill appears in two postings."""
    if not n_analysed:
        return []
    rows = []
    for name, ids in skill_counts.items():            # skill_counts is ordered by count, descending
        if len(ids) < config.LEAD_SKILL_DIRECTIONAL_MIN:
            continue
        share = len(ids) / n_analysed
        directional = len(ids) < config.LEAD_SKILL_MIN_POSTINGS or share < config.LEAD_SKILL_MIN_SHARE
        rows.append({"name": name, "postings": len(ids), "share": share, "directional": directional,
                     "confidence": "Low" if directional else confidence(n_analysed, skill_consistent(share)),
                     "evidence_ids": list(ids)})
    return rows[: config.MAX_LEAD_SKILLS]


def lead_skills(skill_counts: dict[str, list[str]], n_analysed: int) -> list[str]:
    return [r["name"] for r in lead_skill_rows(skill_counts, n_analysed)]


def postings_with_any_skill(skill_counts: dict[str, list[str]]) -> list[str]:
    return sorted({pid for ids in skill_counts.values() for pid in ids})

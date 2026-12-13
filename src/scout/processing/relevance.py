"""Title-relevance filter, applied before the "enough postings?" check.

Adzuna matches loosely ("Data Analyst" also returns "Data Entry Clerk"). A title stays if, for the
role or any title variant in the plan, it contains the phrase's head noun (last word) AND at least
one of its modifiers (earlier words). Titles with an exclusion word (intern, trainer, sales...) are
dropped unless the role itself asks for that word. Pure Python.
"""
import re

from scout import config

_NOISE = config.SENIORITY_WORDS | {"i", "ii", "iii", "iv", "and", "the", "of", "for", "a", "an", "&"}


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def tokens(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9+#]+", (text or "").lower())]


def _terms(phrase: str) -> tuple[str, list[str]] | None:
    words = [w for w in tokens(phrase) if w not in _NOISE]
    return (words[-1], words[:-1]) if words else None


def is_relevant_title(title: str, role: str, variants: list[str] | tuple[str, ...] = (),
                      exclusions: list[str] | tuple[str, ...] = ()) -> bool:
    title_tokens = set(tokens(title))
    wanted = {w for phrase in [role, *variants] for w in tokens(phrase)}
    blocked = {_stem(e.lower()) for e in [*config.DEFAULT_TITLE_EXCLUSIONS, *exclusions]} - wanted
    if title_tokens & blocked:
        return False
    for phrase in [role, *variants]:
        terms = _terms(phrase)
        if terms is None:
            continue
        head, mods = terms
        if head in title_tokens and (not mods or any(m in title_tokens for m in mods)):
            return True
    return False


# ---------------------------------------------------------------- three-way classification

def _family_for(role: str) -> dict | None:
    """The role family a request belongs to, but only when the request IS the family's base role
    ('software engineer'), never a specialised one ('rust developer')."""
    key = " ".join(w for w in re.findall(r"[a-z0-9+#]+", (role or "").lower()) if w not in config.SENIORITY_WORDS)
    return next((f for f in config.ROLE_FAMILIES if key in f["roles"]), None)


def classify_title(title: str, role: str, variants: list[str] | tuple[str, ...] = (),
                   exclusions: list[str] | tuple[str, ...] = ()) -> str:
    """'keep' (the title is the role or in its family: the model cannot veto it), 'drop' (nothing in common) or
    'uncertain' (shares the role's job noun, or matched only through a plan variant: the model decides)."""
    title_tokens = set(tokens(title))
    wanted = {w for phrase in [role, *variants] for w in tokens(phrase)}
    blocked = {_stem(e.lower()) for e in [*config.DEFAULT_TITLE_EXCLUSIONS, *exclusions]} - wanted
    if title_tokens & blocked:
        return "drop"
    family = _family_for(role)
    if family is not None:
        in_family = any(re.search(p, title, re.IGNORECASE) for p in family["patterns"])
        if in_family and not re.search(family["not"], title, re.IGNORECASE):
            return "keep"
    elif is_relevant_title(title, role, (), exclusions):
        return "keep"
    if is_relevant_title(title, role, variants, exclusions):
        return "uncertain"                       # matched only through a title variant
    heads = {_stem(h) for h in family["heads"]} if family else {t[0] for t in map(_terms, [role, *variants]) if t}
    return "uncertain" if heads & title_tokens else "drop"

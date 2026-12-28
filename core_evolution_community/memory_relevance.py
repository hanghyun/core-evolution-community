"""Lexical memory relevance with Unicode normalization and Korean particles.

A zero score means no lexical evidence, not a judgment of truth or authority.
Applications must supply names or other terms to ignore for each query.
"""
from __future__ import annotations

import unicodedata
import re
from typing import Iterable, Mapping

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_PARTICLES = ("에게서", "으로", "에서는", "에서", "에게", "까지", "부터", "처럼",
              "한테", "보다", "은", "는", "이", "가", "을", "를", "에", "와", "과", "로", "도", "의", "만")


def words(text: str) -> set[str]:
    return set(_WORD_RE.findall(unicodedata.normalize("NFC", text or "").casefold()))


def _forms(word: str) -> set[str]:
    forms = {word}
    for particle in _PARTICLES:
        if word.endswith(particle) and len(word) > len(particle):
            forms.add(word[:-len(particle)])
            break
    # 하다 may attach to a noun. Only remove a complete grammatical ending,
    # never an arbitrary shared prefix of unrelated nouns.
    for form in tuple(forms):
        noun = re.fullmatch(r"([가-힣]+?)(?:하(?:다|고|는|면|여|자|기|지)|해(?:요)?|했(?:다|어|어요|고|던))", form)
        if noun:
            forms.add(noun.group(1))
    return forms


def _same_word(a: str, b: str) -> bool:
    return a == b or bool(_forms(a) & _forms(b))


def shared_words(query_words: Iterable[str], text_words: Iterable[str]) -> int:
    """How many words of the query also occur (as the same word stem) in the memory text."""
    forms = {form for word in text_words for form in _forms(word)}
    return sum(1 for q in set(query_words) if _forms(q) & forms)


def relevance(query: str, text: str, *, ignore: Iterable[str] = ()) -> float:
    """Share of the two texts' distinct words that they have in common (0 = no evidence).
    Words that are the same word as one in ``ignore`` (character names) are not evidence."""
    ignore = tuple(ignore)
    q = {w for w in words(query) if not any(_same_word(w, name) for name in ignore)}
    t = words(text)
    shared = shared_words(q, t)
    return min(1.0, shared / max(1, len(q) + len(t) - shared)) if shared else 0.0


def with_concept_aliases(query: str, aliases: Mapping[str, Iterable[str]], *,
                         ignore: Iterable[str] = ()) -> str:
    """Add configured concept words to this request's relevance evidence only.

    Snapshot groups before selection, then activate them from the original
    non-name words only. Added terms cannot activate another group. Names
    neither trigger groups nor become evidence through an alias expansion.
    The original query/context and the store policy are never modified.
    """
    ignore = tuple(ignore)
    original = {word for word in words(query) if not shared_words((word,), ignore)}
    if not original or not isinstance(aliases, Mapping):
        return query
    groups = tuple(
        tuple(term for term in (key, *values) if isinstance(term, str))
        for key, values in tuple(aliases.items())
        if isinstance(key, str) and isinstance(values, (tuple, list))
    )
    extra: set[str] = set()
    for group in groups:
        terms = tuple(words(term) for term in group)
        if any(term and not shared_words(term, ignore)
               and shared_words(term, original) == len(term) for term in terms):
            extra.update(word for term in terms for word in term
                         if not shared_words((word,), ignore))
    extra.difference_update(original)
    return query + "\n" + " ".join(sorted(extra)) if extra else query


def is_browse(query: str) -> bool:
    # Relevance may discard a short token as insufficient matching evidence.
    # That does not turn an actual question into a request to list memories.
    return _WORD_RE.search(query or "") is None

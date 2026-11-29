"""Small, dependency-free text utilities shared by chunking, retrieval and guardrails."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be been being but by can could did do does for from had has have
    how i if in into is it its may might must no not of on or our should so such than that the
    their them then there these they this those to was were what when where which who whom why
    will with would you your patient patients please per any all also about only over under
    documented document given based according""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def stem(token: str) -> str:
    """Tiny suffix-stripping stemmer: enough to join diabetes/diabetic, visits/visit,
    calculate/calculated. Deliberately conservative (stem must keep >= 4 chars)."""
    for suffix in ("ations", "ation", "ities", "ness", "ing", "ies", "ied", "ed", "es", "ic", "al", "s", "e"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)] + ("y" if suffix in ("ies", "ied") else "")
    return token


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    out = []
    for t in tokens:
        if drop_stopwords and t in STOPWORDS:
            continue
        out.append(stem(t))
    return out


def content_terms(text: str) -> set[str]:
    """Content-bearing terms of a query: stemmed, no stopwords, no identifiers/numbers."""
    terms = set()
    for t in tokenize(text):
        if re.fullmatch(r"[pm]-?\d+|\d+(\.\d+)?|\d{4}-\d{2}-\d{2}", t):
            continue
        if len(t) <= 1:
            continue
        terms.add(t)
    return terms


def split_sentences(text: str) -> list[str]:
    """Sentence splitter that also treats list items / numbered lines as sentences."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^(?:[-*•]|\d+\.)\s+", "", line)
        for s in _SENT_SPLIT_RE.split(line):
            s = s.strip()
            if s:
                sentences.append(s)
    return sentences


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token). Production would use the provider's
    count_tokens endpoint; this is only for context budgeting and cost estimates."""
    return max(1, len(text) // 4)


def normalize_for_match(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\[[^\]]*\]", " ", text)  # drop inline citation markers
    text = re.sub(r"[^a-z0-9%./\- ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

"""Tokenisation shared by lexical retrieval, hashing embeddings and the extractive answerer."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in
    into is it its may me must my no not of on or our should so than that the their them then there
    these they this those to was we were what when where which who whom why will with would you your
    about after any all also am before between both during each few more most other over same some
    such only own too very just up down out off again further once here s t don""".split()
)

_SUFFIXES = (
    "ization",
    "ations",
    "ation",
    "ments",
    "ment",
    "ness",
    "ings",
    "ing",
    "edly",
    "ies",
    "ied",
    "ers",
    "ed",
    "es",
    "ly",
    "er",
    "s",
)


def stem(word: str) -> str:
    """A tiny suffix-stripping stemmer: good enough to match 'deploys'/'deployed'/'deploying'.

    A trailing 'e' is dropped after stripping so 'code'/'codes' and 'base'/'based' agree.
    """
    if len(word) <= 3 or not word.isalpha():
        return word
    base = word
    if len(word) > 4:
        for suffix in _SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                base = word[: -len(suffix)]
                if suffix in ("ies", "ied"):
                    base += "y"
                break
    if base.endswith("e") and len(base) > 3:
        base = base[:-1]
    return base


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    words = _WORD.findall(text.lower())
    if not keep_stopwords:
        words = [w for w in words if w not in STOPWORDS]
    return [stem(w) for w in words]


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[*`-])")


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences; markdown list items are treated as their own sentences."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.match(r"^([-*+]|\d+[.)])\s+", line):
            sentences.append(re.sub(r"^([-*+]|\d+[.)])\s+", "", line))
            continue
        sentences.extend(s.strip() for s in _SENTENCE.split(line) if s.strip())
    return sentences

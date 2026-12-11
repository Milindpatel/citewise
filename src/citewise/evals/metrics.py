"""Retrieval and answer-quality metrics. All functions are pure and individually unit-tested."""

from __future__ import annotations

import math
from collections.abc import Sequence


def dedupe(seq: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    return len(set(dedupe(retrieved)[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    for i, doc in enumerate(dedupe(retrieved)):
        if doc in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    ranked = dedupe(retrieved)[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked) if d in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg else 0.0


def fact_coverage(answer: str, facts: Sequence[str]) -> float:
    if not facts:
        return 1.0
    lowered = answer.lower()
    return sum(1 for f in facts if f.lower() in lowered) / len(facts)


def citation_precision(cited: Sequence[str], relevant: set[str]) -> float:
    if not cited:
        return 0.0
    return sum(1 for c in cited if c in relevant) / len(cited)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0

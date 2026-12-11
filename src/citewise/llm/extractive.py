"""Offline, deterministic answer generator.

Scores every sentence in the retrieved passages by weighted query-term overlap (IDF-like weights
computed over the passages, plus a small bonus for higher-ranked passages) and returns the best
one or two sentences verbatim with their citation markers. It never invents text, which makes it a
useful baseline for evals and a safe default when no LLM key is configured.
"""

from __future__ import annotations

import math

from citewise.llm.base import ContextPassage
from citewise.text.tokenize import split_sentences, tokenize


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, max_sentences: int = 2, min_relative_score: float = 0.5) -> None:
        self.max_sentences = max_sentences
        self.min_relative_score = min_relative_score

    def generate(self, question: str, passages: list[ContextPassage]) -> str:
        q_terms = set(tokenize(question))
        if not q_terms or not passages:
            return "I don't know."

        candidates: list[tuple[int, str, set[str]]] = []
        for p in passages:
            for s in split_sentences(p.text):
                candidates.append((p.marker, s, set(tokenize(s))))
        if not candidates:
            return "I don't know."

        n = len(candidates)
        df = {t: sum(1 for _, _, toks in candidates if t in toks) for t in q_terms}
        weight = {t: math.log(1 + n / (1 + df[t])) for t in q_terms}

        scored = []
        for order, (marker, sentence, toks) in enumerate(candidates):
            overlap = sum(weight[t] for t in q_terms & toks)
            if overlap <= 0:
                continue
            rank_bonus = 1.0 / (1 + 0.15 * (marker - 1))
            length_penalty = 1.0 if len(toks) >= 4 else 0.7
            scored.append((overlap * rank_bonus * length_penalty, order, marker, sentence))
        if not scored:
            return "I don't know."

        scored.sort(key=lambda x: (-x[0], x[1]))
        best_score, _, best_marker, _ = scored[0]
        # Supporting sentences must come from the same passage as the best one: mixing passages
        # is where extractive answers start stitching together unrelated facts.
        picked = [scored[0]] + [
            s
            for s in scored[1:]
            if s[2] == best_marker and s[0] >= best_score * self.min_relative_score
        ]
        picked = picked[: self.max_sentences]
        picked.sort(key=lambda x: x[1])  # keep document order for readability
        return " ".join(f"{sentence.rstrip()} [{marker}]" for _, _, marker, sentence in picked)

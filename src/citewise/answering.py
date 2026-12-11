"""Grounded answering pipeline: retrieve -> abstain gate -> generate -> validate citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from citewise.llm.base import AnswerGenerator, ContextPassage
from citewise.retrieval.hybrid import Hit

IDK = "I don't know."
_MARKER = re.compile(r"\[(\d+)\]")
_IDK_PATTERN = re.compile(r"^\s*i\s+don'?t\s+know\.?\s*$", re.IGNORECASE)


@dataclass
class Citation:
    marker: int
    chunk_id: int
    document_id: int
    document_title: str
    heading: str
    snippet: str


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    grounded: bool
    confidence: float
    citations: list[Citation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)


def validate_citations(text: str, hits: list[Hit]) -> tuple[list[Citation], list[str]]:
    """Map [n] markers to retrieved chunks and report anything the model made up."""
    warnings: list[str] = []
    seen: dict[int, Citation] = {}
    for m in _MARKER.finditer(text):
        n = int(m.group(1))
        if n < 1 or n > len(hits):
            warnings.append(f"citation [{n}] does not refer to a retrieved passage")
            continue
        if n not in seen:
            c = hits[n - 1].chunk
            seen[n] = Citation(
                n, c.chunk_id, c.document_id, c.document_title, c.heading, c.text[:240]
            )
    # Every sentence that states something should carry a citation.
    # Split before a capitalised word that follows terminal punctuation or a citation group, so
    # both "Claim [1]. Next" and "Claim. [1] Next" keep each marker with its own sentence.
    sentences = [s for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", text.strip()) if s]
    uncited = [s for s in sentences if not _MARKER.search(s) and len(s.split()) > 3]
    if uncited:
        warnings.append(f"{len(uncited)} sentence(s) without a citation")
    if not seen:
        warnings.append("answer has no valid citations")
    return sorted(seen.values(), key=lambda c: c.marker), warnings


def answer_question(
    question: str, hits: list[Hit], generator: AnswerGenerator, abstain_threshold: float
) -> Answer:
    confidence = max((h.coverage for h in hits), default=0.0)
    if not hits or confidence < abstain_threshold:
        return Answer(
            question,
            IDK,
            abstained=True,
            grounded=True,
            confidence=confidence,
            warnings=["retrieval confidence below threshold"]
            if hits
            else ["no passages retrieved"],
            hits=hits,
        )

    passages = [
        ContextPassage(i + 1, h.chunk.document_title, h.chunk.heading, h.chunk.text)
        for i, h in enumerate(hits)
    ]
    text = generator.generate(question, passages).strip()
    if _IDK_PATTERN.match(text):
        return Answer(
            question,
            IDK,
            abstained=True,
            grounded=True,
            confidence=confidence,
            warnings=["generator abstained"],
            hits=hits,
        )

    citations, warnings = validate_citations(text, hits)
    grounded = bool(citations) and not any("does not refer" in w for w in warnings)
    return Answer(
        question,
        text,
        abstained=False,
        grounded=grounded,
        confidence=confidence,
        citations=citations,
        warnings=warnings,
        hits=hits,
    )

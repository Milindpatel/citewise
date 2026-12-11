from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ContextPassage:
    marker: int  # 1-based citation marker shown to the model as [n]
    title: str
    heading: str
    text: str


class AnswerGenerator(Protocol):
    name: str

    def generate(self, question: str, passages: list[ContextPassage]) -> str:
        """Return an answer that cites passages inline as [n]."""
        ...


SYSTEM_PROMPT = (
    "You answer questions strictly from the numbered context passages. "
    "Cite every factual sentence with the passage number in square brackets, e.g. [2]. "
    "If the passages do not contain the answer, reply exactly: I don't know."
)


def render_context(passages: list[ContextPassage]) -> str:
    parts = []
    for p in passages:
        where = f"{p.title} > {p.heading}" if p.heading else p.title
        parts.append(f"[{p.marker}] ({where})\n{p.text}")
    return "\n\n".join(parts)

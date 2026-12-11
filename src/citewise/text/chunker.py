"""Heading-aware chunking.

Markdown is split into sections by heading; each section's sentences are packed greedily into
chunks of at most ``max_words`` words, repeating ``overlap`` trailing sentences at the start of the
next chunk so facts that straddle a boundary remain retrievable. Each chunk remembers its heading
path ("Expenses > Travel") which is prepended at index time, a cheap but effective context trick.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from citewise.text.tokenize import split_sentences

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass(frozen=True)
class ChunkDraft:
    ordinal: int
    heading: str
    text: str

    @property
    def indexed_text(self) -> str:
        return f"{self.heading}\n{self.text}" if self.heading else self.text


def _sections(markdown: str) -> list[tuple[str, str]]:
    path: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((" > ".join(t for _, t in path), body))
        buf.clear()

    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            buf.append(line)
            continue
        m = None if in_code else _HEADING.match(line)
        if m:
            flush()
            level, title = len(m.group(1)), m.group(2)
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, title))
        else:
            buf.append(line)
    flush()
    return sections


def chunk_markdown(markdown: str, *, max_words: int = 90, overlap: int = 1) -> list[ChunkDraft]:
    if max_words < 1:
        raise ValueError("max_words must be positive")
    drafts: list[ChunkDraft] = []
    for heading, body in _sections(markdown):
        sentences = split_sentences(body)
        current: list[str] = []
        words = 0
        for sentence in sentences:
            n = len(sentence.split())
            if current and words + n > max_words:
                drafts.append(ChunkDraft(len(drafts), heading, " ".join(current)))
                current = current[-overlap:] if overlap else []
                words = sum(len(s.split()) for s in current)
                # Never let overlap alone push us past the budget indefinitely.
                if words + n > max_words:
                    current, words = [], 0
            current.append(sentence)
            words += n
        if current:
            drafts.append(ChunkDraft(len(drafts), heading, " ".join(current)))
    return drafts

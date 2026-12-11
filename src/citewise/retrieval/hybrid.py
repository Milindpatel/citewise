"""Collection index and hybrid retrieval (BM25 + dense, fused with Reciprocal Rank Fusion)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from citewise.models import Chunk, Collection, Document
from citewise.retrieval.bm25 import BM25
from citewise.retrieval.embeddings import Embedder, cosine
from citewise.text.tokenize import tokenize

Mode = Literal["bm25", "vector", "hybrid"]
RRF_K = 60


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: int
    document_id: int
    document_title: str
    heading: str
    text: str
    tokens: frozenset[str]
    embedding: Sequence[float]


@dataclass(frozen=True)
class Hit:
    chunk: IndexedChunk
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    coverage: float  # fraction of distinct query terms present in the chunk


class CollectionIndex:
    def __init__(self, chunks: list[IndexedChunk], token_lists: list[list[str]]) -> None:
        self.chunks = chunks
        self.bm25 = BM25(token_lists)

    def search(self, query: str, query_vec: Sequence[float], k: int, mode: Mode) -> list[Hit]:
        if not self.chunks:
            return []
        q_terms = tokenize(query)
        q_set = set(q_terms)

        bm25_scores = self.bm25.scores(q_terms)
        bm25_order = [
            i
            for i in sorted(range(len(self.chunks)), key=lambda i: -bm25_scores[i])
            if bm25_scores[i] > 0
        ]
        vec_scores = [cosine(query_vec, c.embedding) for c in self.chunks]
        vec_order = sorted(range(len(self.chunks)), key=lambda i: -vec_scores[i])

        bm25_rank = {i: r for r, i in enumerate(bm25_order)}
        vec_rank = {i: r for r, i in enumerate(vec_order)}

        if mode == "bm25":
            scored = [(i, bm25_scores[i]) for i in bm25_order]
        elif mode == "vector":
            scored = [(i, vec_scores[i]) for i in vec_order]
        else:
            fused: dict[int, float] = {}
            for ranking in (bm25_order, vec_order):
                for r, i in enumerate(ranking):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
            scored = sorted(fused.items(), key=lambda kv: -kv[1])

        hits = []
        for i, score in scored[:k]:
            c = self.chunks[i]
            coverage = len(q_set & c.tokens) / len(q_set) if q_set else 0.0
            hits.append(
                Hit(c, round(score, 6), bm25_rank.get(i), vec_rank.get(i), round(coverage, 4))
            )
        return hits


class IndexCache:
    """Per-process cache of collection indexes, invalidated by ``Collection.version``.

    The ingestion worker runs in another process and bumps the version in the database, so API
    replicas never serve a stale index for longer than one request.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[int, tuple[int, CollectionIndex]] = {}

    def get(self, session: Session, collection: Collection) -> CollectionIndex:
        with self._lock:
            entry = self._entries.get(collection.id)
            if entry and entry[0] == collection.version:
                return entry[1]
        index = build_index(session, collection.id)
        with self._lock:
            self._entries[collection.id] = (collection.version, index)
        return index

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def build_index(session: Session, collection_id: int) -> CollectionIndex:
    rows = session.execute(
        select(Chunk, Document.title)
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.collection_id == collection_id, Document.status == "ready")
        .order_by(Chunk.id)
    ).all()
    chunks: list[IndexedChunk] = []
    token_lists: list[list[str]] = []
    for chunk, title in rows:
        toks = tokenize(f"{title} {chunk.heading} {chunk.text}")
        token_lists.append(toks)
        chunks.append(
            IndexedChunk(
                chunk.id,
                chunk.document_id,
                title,
                chunk.heading,
                chunk.text,
                frozenset(toks),
                chunk.embedding,
            )
        )
    return CollectionIndex(chunks, token_lists)


def retrieve(
    session: Session,
    cache: IndexCache,
    embedder: Embedder,
    collection: Collection,
    query: str,
    k: int,
    mode: Mode,
) -> list[Hit]:
    index = cache.get(session, collection)
    query_vec = embedder.embed([query])[0] if mode != "bm25" else []
    return index.search(query, query_vec, k, mode)

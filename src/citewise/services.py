"""Application services shared by the API, worker, CLI and eval runner."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field

from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session, sessionmaker

from citewise import jobqueue
from citewise.answering import Answer, answer_question
from citewise.config import Settings
from citewise.db import init_db, make_engine, make_sessionmaker, session_scope
from citewise.llm.base import AnswerGenerator
from citewise.models import Chunk, Collection, Document, Job
from citewise.providers import build_embedder, build_generator
from citewise.retrieval.embeddings import Embedder
from citewise.retrieval.hybrid import Hit, IndexCache, Mode, retrieve
from citewise.text.chunker import chunk_markdown

log = logging.getLogger("citewise")

INGEST_JOB = "ingest_document"


class NotFound(LookupError):
    pass


class Conflict(ValueError):
    def __init__(self, message: str, existing_id: int | None = None) -> None:
        super().__init__(message)
        self.existing_id = existing_id


@dataclass
class App:
    settings: Settings
    engine: Engine
    sessions: sessionmaker[Session]
    embedder: Embedder
    generator: AnswerGenerator
    cache: IndexCache = field(default_factory=IndexCache)

    @classmethod
    def from_settings(cls, settings: Settings) -> App:
        engine = make_engine(settings.database_url)
        init_db(engine)
        return cls(
            settings,
            engine,
            make_sessionmaker(engine),
            build_embedder(settings),
            build_generator(settings),
        )

    # ---- collections -------------------------------------------------------------------
    def create_collection(self, session: Session, name: str, description: str = "") -> Collection:
        if session.scalar(select(Collection).where(Collection.name == name)):
            raise Conflict(f"collection '{name}' already exists")
        col = Collection(name=name, description=description)
        session.add(col)
        session.flush()
        return col

    def get_collection(self, session: Session, collection_id: int) -> Collection:
        col = session.get(Collection, collection_id)
        if col is None:
            raise NotFound(f"collection {collection_id} not found")
        return col

    def get_collection_by_name(self, session: Session, name: str) -> Collection | None:
        return session.scalar(select(Collection).where(Collection.name == name))

    # ---- documents ---------------------------------------------------------------------
    def add_document(
        self,
        session: Session,
        collection: Collection,
        title: str,
        content: str,
        source: str = "",
        inline: bool | None = None,
    ) -> tuple[Document, int | None]:
        """Store a document and enqueue (or run) ingestion. Returns (document, job_id).

        ``inline=None`` follows ``settings.inline_ingest``; True ingests synchronously.
        """
        digest = hashlib.sha256(content.encode()).hexdigest()
        existing = session.scalar(
            select(Document).where(
                Document.collection_id == collection.id, Document.sha256 == digest
            )
        )
        if existing:
            raise Conflict("identical document already in collection", existing.id)
        doc = Document(
            collection_id=collection.id, title=title, source=source, content=content, sha256=digest
        )
        session.add(doc)
        session.flush()
        if self.settings.inline_ingest if inline is None else inline:
            self.ingest_document(session, doc.id)
            return doc, None
        job = jobqueue.enqueue(
            session, INGEST_JOB, {"document_id": doc.id}, self.settings.job_max_attempts
        )
        return doc, job.id

    def ingest_document(self, session: Session, document_id: int) -> Document:
        doc = session.get(Document, document_id)
        if doc is None:
            raise NotFound(f"document {document_id} not found")
        drafts = chunk_markdown(
            doc.content,
            max_words=self.settings.chunk_max_words,
            overlap=self.settings.chunk_overlap_sentences,
        )
        if not drafts:
            doc.status, doc.error = "failed", "document produced no text chunks"
            session.flush()
            return doc
        vectors = self.embedder.embed([f"{doc.title}\n{d.indexed_text}" for d in drafts])
        session.execute(delete(Chunk).where(Chunk.document_id == doc.id))
        for d, vec in zip(drafts, vectors, strict=True):
            session.add(
                Chunk(
                    document_id=doc.id,
                    collection_id=doc.collection_id,
                    ordinal=d.ordinal,
                    heading=d.heading,
                    text=d.text,
                    embedding=vec,
                )
            )
        doc.status, doc.error, doc.chunk_count = "ready", None, len(drafts)
        self._bump(session, doc.collection_id)
        session.flush()
        return doc

    def delete_document(self, session: Session, document_id: int) -> None:
        doc = session.get(Document, document_id)
        if doc is None:
            raise NotFound(f"document {document_id} not found")
        collection_id = doc.collection_id
        session.delete(doc)
        self._bump(session, collection_id)
        session.flush()

    def _bump(self, session: Session, collection_id: int) -> None:
        col = session.get(Collection, collection_id)
        if col is not None:
            col.version += 1

    # ---- query -------------------------------------------------------------------------
    def search(
        self,
        session: Session,
        collection: Collection,
        query: str,
        k: int | None = None,
        mode: Mode = "hybrid",
    ) -> list[Hit]:
        return retrieve(
            session, self.cache, self.embedder, collection, query, k or self.settings.top_k, mode
        )

    def ask(
        self,
        session: Session,
        collection: Collection,
        question: str,
        k: int | None = None,
        mode: Mode = "hybrid",
    ) -> Answer:
        hits = self.search(session, collection, question, k, mode)
        return answer_question(question, hits, self.generator, self.settings.abstain_threshold)

    # ---- worker ------------------------------------------------------------------------
    def run_one_job(self) -> bool:
        """Claim and process a single job. Returns False when the queue is empty."""
        with session_scope(self.sessions) as session:
            job = jobqueue.claim(session, self.settings.job_visibility_timeout_seconds)
            if job is None:
                return False
            job_id, kind, payload = job.id, job.kind, dict(job.payload)
        try:
            with session_scope(self.sessions) as session:
                if kind != INGEST_JOB:
                    raise ValueError(f"unknown job kind {kind!r}")
                self.ingest_document(session, int(payload["document_id"]))
        except Exception as exc:  # any failure is recorded on the job
            log.exception("job %s failed", job_id)
            with session_scope(self.sessions) as session:
                job = session.get(Job, job_id)
                if job is not None and not jobqueue.fail(session, job, repr(exc)):
                    doc = session.get(Document, int(payload.get("document_id", 0)))
                    if doc is not None:
                        doc.status, doc.error = "failed", repr(exc)
            return True
        with session_scope(self.sessions) as session:
            job = session.get(Job, job_id)
            if job is not None:
                jobqueue.complete(session, job)
        return True

    def drain(self, max_jobs: int = 10_000) -> int:
        n = 0
        while n < max_jobs and self.run_one_job():
            n += 1
        return n

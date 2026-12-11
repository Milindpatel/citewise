from datetime import UTC, datetime, timedelta

from citewise import jobqueue
from citewise.db import session_scope
from citewise.models import Document, Job
from citewise.services import INGEST_JOB


def test_enqueue_claim_complete(core):
    with session_scope(core.sessions) as s:
        job_id = jobqueue.enqueue(s, "noop", {"x": 1}).id
    with session_scope(core.sessions) as s:
        job = jobqueue.claim(s)
        assert job is not None and job.id == job_id
        assert job.status == "running" and job.attempts == 1
        assert jobqueue.claim(s) is None  # nothing else runnable
        jobqueue.complete(s, job)
    with session_scope(core.sessions) as s:
        assert s.get(Job, job_id).status == "done"


def test_failure_backoff_then_dead_letter(core):
    with session_scope(core.sessions) as s:
        job_id = jobqueue.enqueue(s, "noop", {}, max_attempts=2).id
    with session_scope(core.sessions) as s:
        job = jobqueue.claim(s)
        assert jobqueue.fail(s, job, "boom") is True
        assert job.status == "queued" and job.last_error == "boom"
        assert jobqueue.claim(s) is None  # backoff: not due yet
        job.run_after = datetime.now(UTC) - timedelta(seconds=1)
    with session_scope(core.sessions) as s:
        job = jobqueue.claim(s)
        assert job.attempts == 2
        assert jobqueue.fail(s, job, "boom again") is False
    with session_scope(core.sessions) as s:
        assert s.get(Job, job_id).status == "failed"


def test_stale_running_job_is_reclaimed(core):
    with session_scope(core.sessions) as s:
        job = jobqueue.enqueue(s, "noop", {})
        job.status = "running"
        job.locked_at = datetime.now(UTC) - timedelta(minutes=30)
    with session_scope(core.sessions) as s:
        reclaimed = jobqueue.claim(s, visibility_timeout_s=60)
        assert reclaimed is not None and reclaimed.attempts == 1


def test_worker_ingests_queued_document(core):
    with session_scope(core.sessions) as s:
        col = core.create_collection(s, "w")
        doc, job_id = core.add_document(s, col, "Doc", "# Doc\nSome indexed content here.")
        assert job_id is not None and doc.status == "pending"
        doc_id = doc.id
    assert core.drain() == 1
    with session_scope(core.sessions) as s:
        doc = s.get(Document, doc_id)
        assert doc.status == "ready" and doc.chunk_count == 1
        assert doc.collection.version == 1
        assert s.get(Job, job_id).status == "done"


def test_worker_marks_document_failed_after_retries(core, monkeypatch):
    core.settings.job_max_attempts = 1

    def explode(session, document_id):
        raise RuntimeError("embedding service down")

    with session_scope(core.sessions) as s:
        col = core.create_collection(s, "f")
        doc, job_id = core.add_document(s, col, "Doc", "# Doc\nText body.")
        doc_id = doc.id
    monkeypatch.setattr(core, "ingest_document", explode)
    assert core.run_one_job() is True
    with session_scope(core.sessions) as s:
        assert s.get(Job, job_id).status == "failed"
        doc = s.get(Document, doc_id)
        assert doc.status == "failed" and "embedding service down" in doc.error


def test_unknown_job_kind_fails(core):
    with session_scope(core.sessions) as s:
        job_id = jobqueue.enqueue(s, "mystery", {}, max_attempts=1).id
    core.run_one_job()
    with session_scope(core.sessions) as s:
        job = s.get(Job, job_id)
        assert job.status == "failed" and "unknown job kind" in job.last_error
    assert INGEST_JOB == "ingest_document"


def test_concurrent_workers_never_claim_the_same_job(core):
    """Two open transactions claim different jobs (SKIP LOCKED on PostgreSQL).

    On SQLite a single writer holds the database lock, so this is PostgreSQL-only.
    """
    import pytest

    if core.engine.dialect.name != "postgresql":
        pytest.skip("requires PostgreSQL (set CITEWISE_TEST_DATABASE_URL)")
    with session_scope(core.sessions) as s:
        ids = {jobqueue.enqueue(s, "noop", {}).id for _ in range(3)}
    s1, s2 = core.sessions(), core.sessions()
    try:
        j1, j2 = jobqueue.claim(s1), jobqueue.claim(s2)
        assert j1 is not None and j2 is not None
        assert j1.id != j2.id and {j1.id, j2.id} <= ids
    finally:
        s1.rollback()
        s2.rollback()
        s1.close()
        s2.close()

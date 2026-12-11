"""A small durable job queue on top of the application database.

On PostgreSQL, workers claim jobs with ``SELECT ... FOR UPDATE SKIP LOCKED`` so any number of
workers can poll concurrently without double-processing. On SQLite (tests / single-node demo) the
same code runs because SQLite serialises writers. Failed jobs are retried with exponential backoff
and jobs whose worker died are reclaimed after a visibility timeout.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from citewise.models import Job


def _now() -> datetime:
    return datetime.now(UTC)


def enqueue(session: Session, kind: str, payload: dict[str, Any], max_attempts: int = 3) -> Job:
    job = Job(kind=kind, payload=payload, max_attempts=max_attempts, run_after=_now())
    session.add(job)
    session.flush()
    return job


def claim(session: Session, visibility_timeout_s: int = 300) -> Job | None:
    """Claim one runnable job (queued and due, or running with an expired lease)."""
    now = _now()
    stale = now - timedelta(seconds=visibility_timeout_s)
    stmt = (
        select(Job)
        .where(
            or_(
                and_(Job.status == "queued", Job.run_after <= now),
                and_(Job.status == "running", Job.locked_at < stale),
            )
        )
        .order_by(Job.run_after, Job.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    job = session.execute(stmt).scalar_one_or_none()
    if job is None:
        return None
    job.status = "running"
    job.locked_at = now
    job.attempts += 1
    session.flush()
    return job


def complete(session: Session, job: Job) -> None:
    job.status = "done"
    job.locked_at = None
    job.last_error = None
    session.flush()


def fail(session: Session, job: Job, error: str, base_delay_s: float = 2.0) -> bool:
    """Record a failure. Returns True if the job will be retried."""
    job.last_error = error[:2000]
    job.locked_at = None
    if job.attempts >= job.max_attempts:
        job.status = "failed"
        session.flush()
        return False
    job.status = "queued"
    job.run_after = _now() + timedelta(seconds=base_delay_s * 2 ** (job.attempts - 1))
    session.flush()
    return True

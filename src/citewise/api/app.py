from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict
from importlib import resources

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from citewise import __version__
from citewise.api import schemas
from citewise.config import Settings, get_settings
from citewise.models import Collection, Document, EvalRun, Job
from citewise.retrieval.hybrid import Hit
from citewise.services import App, Conflict, NotFound


def _hit_out(h: Hit) -> schemas.HitOut:
    c = h.chunk
    return schemas.HitOut(
        chunk_id=c.chunk_id,
        document_id=c.document_id,
        document_title=c.document_title,
        heading=c.heading,
        text=c.text,
        score=h.score,
        bm25_rank=h.bm25_rank,
        vector_rank=h.vector_rank,
        coverage=h.coverage,
    )


def create_app(settings: Settings | None = None, core: App | None = None) -> FastAPI:
    core = core or App.from_settings(settings or get_settings())
    api = FastAPI(
        title="citewise",
        version=__version__,
        description="Grounded Q&A with hybrid retrieval, citations and evals.",
    )
    api.state.core = core

    def get_session() -> Iterator[Session]:
        session = core.sessions()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    @api.exception_handler(NotFound)
    async def _not_found(_: Request, exc: NotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @api.exception_handler(Conflict)
    async def _conflict(_: Request, exc: Conflict) -> JSONResponse:
        return JSONResponse(
            status_code=409, content={"detail": str(exc), "existing_id": exc.existing_id}
        )

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> str:
        return resources.files("citewise.static").joinpath("index.html").read_text("utf-8")

    @api.get("/health")
    def health(session: Session = Depends(get_session)) -> dict[str, object]:
        session.execute(select(1))
        queued = (
            session.scalar(
                select(func.count()).select_from(Job).where(Job.status.in_(["queued", "running"]))
            )
            or 0
        )
        return {
            "status": "ok",
            "version": __version__,
            "llm": core.generator.name,
            "embedder": core.embedder.name,
            "queue_depth": queued,
        }

    # ---- collections -------------------------------------------------------------------
    @api.post(
        "/collections", status_code=status.HTTP_201_CREATED, response_model=schemas.CollectionOut
    )
    def create_collection(
        body: schemas.CollectionIn, session: Session = Depends(get_session)
    ) -> schemas.CollectionOut:
        col = core.create_collection(session, body.name, body.description)
        return schemas.CollectionOut.model_validate(col)

    @api.get("/collections", response_model=list[schemas.CollectionOut])
    def list_collections(session: Session = Depends(get_session)) -> list[schemas.CollectionOut]:
        counts: dict[int, int] = {
            cid: n
            for cid, n in session.execute(
                select(Document.collection_id, func.count()).group_by(Document.collection_id)
            )
        }
        out = []
        for col in session.scalars(select(Collection).order_by(Collection.id)):
            item = schemas.CollectionOut.model_validate(col)
            item.document_count = counts.get(col.id, 0)
            out.append(item)
        return out

    @api.get("/collections/{collection_id}", response_model=schemas.CollectionOut)
    def get_collection(
        collection_id: int, session: Session = Depends(get_session)
    ) -> schemas.CollectionOut:
        col = core.get_collection(session, collection_id)
        item = schemas.CollectionOut.model_validate(col)
        item.document_count = (
            session.scalar(
                select(func.count()).select_from(Document).where(Document.collection_id == col.id)
            )
            or 0
        )
        return item

    # ---- documents ---------------------------------------------------------------------
    @api.post(
        "/collections/{collection_id}/documents",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=schemas.DocumentCreated,
    )
    def add_document(
        collection_id: int, body: schemas.DocumentIn, session: Session = Depends(get_session)
    ) -> schemas.DocumentCreated:
        col = core.get_collection(session, collection_id)
        doc, job_id = core.add_document(session, col, body.title, body.content, body.source)
        return schemas.DocumentCreated(
            document=schemas.DocumentOut.model_validate(doc), job_id=job_id
        )

    @api.get("/collections/{collection_id}/documents", response_model=list[schemas.DocumentOut])
    def list_documents(
        collection_id: int, session: Session = Depends(get_session)
    ) -> list[Document]:
        core.get_collection(session, collection_id)
        return list(
            session.scalars(
                select(Document)
                .where(Document.collection_id == collection_id)
                .order_by(Document.id)
            )
        )

    @api.get("/documents/{document_id}", response_model=schemas.DocumentOut)
    def get_document(document_id: int, session: Session = Depends(get_session)) -> Document:
        doc = session.get(Document, document_id)
        if doc is None:
            raise NotFound(f"document {document_id} not found")
        return doc

    @api.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_document(document_id: int, session: Session = Depends(get_session)) -> None:
        core.delete_document(session, document_id)

    @api.get("/jobs/{job_id}", response_model=schemas.JobOut)
    def get_job(job_id: int, session: Session = Depends(get_session)) -> Job:
        job = session.get(Job, job_id)
        if job is None:
            raise NotFound(f"job {job_id} not found")
        return job

    # ---- retrieval & answers -------------------------------------------------------------
    @api.post("/collections/{collection_id}/search", response_model=list[schemas.HitOut])
    def search(
        collection_id: int, body: schemas.QueryIn, session: Session = Depends(get_session)
    ) -> list[schemas.HitOut]:
        col = core.get_collection(session, collection_id)
        return [_hit_out(h) for h in core.search(session, col, body.query, body.k, body.mode)]

    @api.post("/collections/{collection_id}/ask", response_model=schemas.AnswerOut)
    def ask(
        collection_id: int, body: schemas.AskIn, session: Session = Depends(get_session)
    ) -> schemas.AnswerOut:
        col = core.get_collection(session, collection_id)
        ans = core.ask(session, col, body.question, body.k, body.mode)
        return schemas.AnswerOut(
            question=ans.question,
            answer=ans.answer,
            abstained=ans.abstained,
            grounded=ans.grounded,
            confidence=ans.confidence,
            citations=[schemas.CitationOut(**asdict(c)) for c in ans.citations],
            warnings=ans.warnings,
            passages=[_hit_out(h) for h in ans.hits],
        )

    # ---- evals -------------------------------------------------------------------------
    @api.get("/eval-runs", response_model=list[schemas.EvalRunOut])
    def list_eval_runs(limit: int = 20, session: Session = Depends(get_session)) -> list[EvalRun]:
        if not 1 <= limit <= 200:
            raise HTTPException(422, "limit must be between 1 and 200")
        return list(session.scalars(select(EvalRun).order_by(EvalRun.id.desc()).limit(limit)))

    @api.get("/eval-runs/{run_id}", response_model=schemas.EvalRunDetail)
    def get_eval_run(run_id: int, session: Session = Depends(get_session)) -> EvalRun:
        run = session.get(EvalRun, run_id)
        if run is None:
            raise NotFound(f"eval run {run_id} not found")
        return run

    return api

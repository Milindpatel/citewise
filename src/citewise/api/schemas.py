from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Mode = Literal["bm25", "vector", "hybrid"]


class CollectionIn(BaseModel):
    name: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9][A-Za-z0-9 _.-]*$")
    description: str = Field(default="", max_length=2000)


class CollectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    description: str
    version: int
    created_at: datetime
    document_count: int = 0


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1, max_length=2_000_000)
    source: str = Field(default="", max_length=500)

    @field_validator("content")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("content must not be blank")
        return v


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    collection_id: int
    title: str
    source: str
    status: str
    error: str | None
    chunk_count: int
    created_at: datetime


class DocumentCreated(BaseModel):
    document: DocumentOut
    job_id: int | None


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    kind: str
    status: str
    attempts: int
    max_attempts: int
    last_error: str | None
    payload: dict[str, Any]


class QueryIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=50)
    mode: Mode = "hybrid"


class HitOut(BaseModel):
    chunk_id: int
    document_id: int
    document_title: str
    heading: str
    text: str
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    coverage: float


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=50)
    mode: Mode = "hybrid"


class CitationOut(BaseModel):
    marker: int
    chunk_id: int
    document_id: int
    document_title: str
    heading: str
    snippet: str


class AnswerOut(BaseModel):
    question: str
    answer: str
    abstained: bool
    grounded: bool
    confidence: float
    citations: list[CitationOut]
    warnings: list[str]
    passages: list[HitOut]


class EvalRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    dataset: str
    mode: str
    case_count: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    fact_coverage: float
    citation_precision: float
    abstention_accuracy: float
    created_at: datetime


class EvalRunDetail(EvalRunOut):
    report: dict[str, Any]

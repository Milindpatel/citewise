"""Eval harness.

A dataset is a JSON file::

    {
      "name": "handbook",
      "corpus_dir": "corpus",            # relative to the dataset file; *.md / *.txt
      "k": 4,
      "cases": [
        {"id": "oncall-1", "question": "...", "relevant": ["oncall.md"],
         "facts": ["15 minutes"], "should_abstain": false}
      ]
    }

The runner ingests the corpus into a throw-away collection, asks every question in each retrieval
mode and reports retrieval metrics (recall@k, MRR, nDCG@k), answer metrics (fact coverage,
citation precision) and abstention accuracy - so retrieval changes can be judged by numbers rather
than vibes, and CI can fail when quality regresses.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel, Field

from citewise.db import session_scope
from citewise.evals import metrics as m
from citewise.models import EvalRun
from citewise.retrieval.hybrid import Mode
from citewise.services import App

MODES: tuple[Mode, ...] = get_args(Mode)


class EvalCase(BaseModel):
    id: str
    question: str
    relevant: list[str] = Field(default_factory=list)
    facts: list[str] = Field(default_factory=list)
    should_abstain: bool = False
    tags: list[str] = Field(default_factory=list)


class EvalDataset(BaseModel):
    name: str
    corpus_dir: str = "corpus"
    k: int = Field(default=4, ge=1, le=50)
    cases: list[EvalCase] = Field(min_length=1)

    @classmethod
    def load(cls, path: Path) -> tuple[EvalDataset, Path]:
        ds = cls.model_validate_json(path.read_text("utf-8"))
        return ds, (path.parent / ds.corpus_dir).resolve()


@dataclass
class CaseResult:
    id: str
    question: str
    tags: list[str]
    answer: str
    confidence: float
    abstained: bool
    should_abstain: bool
    retrieved: list[str]
    cited: list[str]
    recall: float
    rr: float
    ndcg: float
    facts: float
    citation_precision: float


@dataclass
class ModeReport:
    mode: str
    k: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    fact_coverage: float
    citation_precision: float
    abstention_accuracy: float
    cases: list[CaseResult] = field(default_factory=list)
    by_tag: dict[str, dict[str, float]] = field(default_factory=dict)
    calibration: list[dict[str, float]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            k: v for k, v in self.__dict__.items() if k not in ("cases", "by_tag", "calibration")
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "by_tag": self.by_tag,
            "calibration": self.calibration,
            "cases": [c.__dict__ for c in self.cases],
        }


def _by_tag(results: list[CaseResult]) -> dict[str, dict[str, float]]:
    tags = sorted({t for r in results for t in (r.tags or ["untagged"])})
    out: dict[str, dict[str, float]] = {}
    for tag in tags:
        rs = [r for r in results if tag in (r.tags or ["untagged"])]
        out[tag] = {
            "n": len(rs),
            "recall_at_k": round(m.mean([r.recall for r in rs]), 4),
            "fact_coverage": round(m.mean([r.facts for r in rs]), 4),
            "abstention_accuracy": round(
                m.mean([1.0 if r.abstained == r.should_abstain else 0.0 for r in rs]), 4
            ),
        }
    return out


def calibrate(
    results: list[CaseResult],
    thresholds: tuple[float, ...] = (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6),
) -> list[dict[str, float]]:
    """What-if table for the abstention threshold using each case's retrieval confidence.

    ``answer_rate`` is the share of answerable questions that would be attempted and
    ``abstain_rate`` the share of unanswerable questions that would be refused; a good
    threshold keeps both high.
    """
    answerable = [r for r in results if not r.should_abstain]
    unanswerable = [r for r in results if r.should_abstain]
    rows = []
    for t in thresholds:
        rows.append(
            {
                "threshold": t,
                "answer_rate": round(
                    m.mean([1.0 if r.confidence >= t else 0.0 for r in answerable]), 4
                ),
                "abstain_rate": round(
                    m.mean([1.0 if r.confidence < t else 0.0 for r in unanswerable]), 4
                ),
            }
        )
    return rows


def load_corpus(corpus: Path) -> list[tuple[str, str]]:
    files = sorted([*corpus.glob("*.md"), *corpus.glob("*.txt")])
    if not files:
        raise FileNotFoundError(f"no .md/.txt files in {corpus}")
    return [(f.name, f.read_text("utf-8")) for f in files]


def _title(name: str, content: str) -> str:
    for line in content.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return name


def run_eval(
    core: App,
    dataset: EvalDataset,
    corpus: Path,
    modes: tuple[Mode, ...] = MODES,
    persist: bool = True,
) -> list[ModeReport]:
    reports: list[ModeReport] = []
    with session_scope(core.sessions) as session:
        col = core.create_collection(
            session, f"eval-{dataset.name}-{uuid.uuid4().hex[:8]}", "temporary eval collection"
        )
        for name, content in load_corpus(corpus):
            # Synchronous ingest: evals must never depend on a running worker.
            core.add_document(
                session, col, _title(name, content), content, source=name, inline=True
            )
        session.flush()
        source_of = {d.id: d.source for d in col.documents}

        for mode in modes:
            results: list[CaseResult] = []
            for case in dataset.cases:
                ans = core.ask(session, col, case.question, dataset.k, mode)
                retrieved = [source_of[h.chunk.document_id] for h in ans.hits]
                cited = [source_of[c.document_id] for c in ans.citations]
                rel = set(case.relevant)
                scored = not case.should_abstain
                results.append(
                    CaseResult(
                        id=case.id,
                        question=case.question,
                        tags=case.tags,
                        answer=ans.answer,
                        confidence=ans.confidence,
                        abstained=ans.abstained,
                        should_abstain=case.should_abstain,
                        retrieved=m.dedupe(retrieved),
                        cited=m.dedupe(cited),
                        recall=m.recall_at_k(retrieved, rel, dataset.k) if scored else 1.0,
                        rr=m.reciprocal_rank(retrieved, rel) if scored else 1.0,
                        ndcg=m.ndcg_at_k(retrieved, rel, dataset.k) if scored else 1.0,
                        facts=(
                            m.fact_coverage(ans.answer, case.facts)
                            if scored and not ans.abstained
                            else (1.0 if not scored else 0.0)
                        ),
                        citation_precision=(
                            m.citation_precision(cited, rel)
                            if scored and cited
                            else (1.0 if not scored else 0.0)
                        ),
                    )
                )
            answerable = [r for r in results if not r.should_abstain]
            reports.append(
                ModeReport(
                    mode=mode,
                    k=dataset.k,
                    recall_at_k=round(m.mean([r.recall for r in answerable]), 4),
                    mrr=round(m.mean([r.rr for r in answerable]), 4),
                    ndcg_at_k=round(m.mean([r.ndcg for r in answerable]), 4),
                    fact_coverage=round(m.mean([r.facts for r in answerable]), 4),
                    citation_precision=round(m.mean([r.citation_precision for r in answerable]), 4),
                    abstention_accuracy=round(
                        m.mean([1.0 if r.abstained == r.should_abstain else 0.0 for r in results]),
                        4,
                    ),
                    cases=results,
                    by_tag=_by_tag(results),
                    calibration=calibrate(results),
                )
            )

        # The eval collection is scratch data; remove it so it never pollutes real search.
        session.delete(col)
        if persist:
            for rep in reports:
                session.add(
                    EvalRun(
                        dataset=dataset.name,
                        mode=rep.mode,
                        case_count=len(rep.cases),
                        report=rep.to_dict(),
                        **{k: v for k, v in rep.summary().items() if k not in ("mode", "k")},
                    )
                )
    return reports


def render_markdown(dataset: EvalDataset, reports: list[ModeReport]) -> str:
    lines = [
        f"# Eval report: {dataset.name}",
        "",
        f"{len(dataset.cases)} cases, k={dataset.k}",
        "",
        "| mode | recall@k | MRR | nDCG@k | fact coverage | citation precision | abstention acc |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        lines.append(
            f"| {r.mode} | {r.recall_at_k:.3f} | {r.mrr:.3f} | {r.ndcg_at_k:.3f} | "
            f"{r.fact_coverage:.3f} | {r.citation_precision:.3f} | "
            f"{r.abstention_accuracy:.3f} |"
        )
    tag_names = sorted({t for r in reports for t in r.by_tag})
    if tag_names:
        lines += [
            "",
            "## By tag (recall@k / fact coverage / abstention acc)",
            "",
            "| mode | "
            + " | ".join(f"{t} (n={reports[0].by_tag[t]['n']:.0f})" for t in tag_names)
            + " |",
            "|---|" + "---|" * len(tag_names),
        ]
        for r in reports:
            cells = [
                f"{r.by_tag[t]['recall_at_k']:.2f} / {r.by_tag[t]['fact_coverage']:.2f} / "
                f"{r.by_tag[t]['abstention_accuracy']:.2f}"
                for t in tag_names
            ]
            lines.append(f"| {r.mode} | " + " | ".join(cells) + " |")
    hybrid = next((r for r in reports if r.mode == "hybrid"), reports[0])
    lines += [
        "",
        f"## Abstention threshold calibration ({hybrid.mode})",
        "",
        "| threshold | answer rate (answerable) | abstain rate (unanswerable) |",
        "|---|---|---|",
    ]
    lines += [
        f"| {row['threshold']:.2f} | {row['answer_rate']:.2f} | {row['abstain_rate']:.2f} |"
        for row in hybrid.calibration
    ]
    failures = [
        (r.mode, c)
        for r in reports
        for c in r.cases
        if c.abstained != c.should_abstain or c.recall < 1.0 or c.facts < 1.0
    ]
    if failures:
        lines += ["", "## Misses", ""]
        for mode, c in failures:
            lines.append(
                f"- **{mode} / {c.id}**: recall={c.recall:.2f} facts={c.facts:.2f} "
                f"abstained={c.abstained} (expected {c.should_abstain})"
            )
    return "\n".join(lines) + "\n"


def to_json(reports: list[ModeReport]) -> str:
    return json.dumps([r.to_dict() for r in reports], indent=2)

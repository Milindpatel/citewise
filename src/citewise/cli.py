from __future__ import annotations

import json
import logging
import signal
import time
from pathlib import Path
from types import FrameType
from typing import Annotated, Any

import typer

from citewise.config import get_settings
from citewise.db import session_scope
from citewise.evals.runner import MODES, EvalDataset, render_markdown, run_eval, to_json
from citewise.services import App, Conflict

app = typer.Typer(
    help="citewise: grounded Q&A with hybrid retrieval and evals.", no_args_is_help=True
)


def _core() -> App:
    return App.from_settings(get_settings())


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the HTTP API and dashboard."""
    import uvicorn

    from citewise.api.app import create_app

    uvicorn.run(create_app(), host=host, port=port)


@app.command()
def worker(once: Annotated[bool, typer.Option(help="Drain the queue then exit")] = False) -> None:
    """Process ingestion jobs from the queue."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    core = _core()
    stopping = False

    def _stop(_sig: int, _frame: FrameType | None) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    typer.echo("worker started")
    while not stopping:
        processed = core.drain(max_jobs=50)
        if processed:
            typer.echo(f"processed {processed} job(s)")
        elif once:
            break
        else:
            time.sleep(core.settings.worker_poll_seconds)


@app.command()
def ingest(directory: Path, collection: str = "default", inline: bool = True) -> None:
    """Ingest every .md/.txt file in DIRECTORY into COLLECTION."""
    core = _core()
    files = sorted([*directory.glob("*.md"), *directory.glob("*.txt")])
    if not files:
        raise typer.BadParameter(f"no .md/.txt files in {directory}")
    with session_scope(core.sessions) as session:
        col = core.get_collection_by_name(session, collection) or core.create_collection(
            session, collection
        )
        for f in files:
            content = f.read_text("utf-8")
            title = next(
                (ln[2:].strip() for ln in content.splitlines() if ln.startswith("# ")), f.stem
            )
            try:
                doc, _ = core.add_document(
                    session, col, title, content, source=f.name, inline=True if inline else None
                )
            except Conflict:
                typer.echo(f"skip   {f.name} (unchanged)")
                continue
            typer.echo(f"added  {f.name} -> document {doc.id}")


@app.command()
def ask(
    question: str,
    collection: str = "default",
    mode: str = "hybrid",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Ask a question against a collection."""
    core = _core()
    if mode not in MODES:
        raise typer.BadParameter(f"mode must be one of {MODES}")
    with session_scope(core.sessions) as session:
        col = core.get_collection_by_name(session, collection)
        if col is None:
            raise typer.BadParameter(f"collection '{collection}' does not exist")
        ans = core.ask(session, col, question, mode=mode)
    if as_json:
        payload: dict[str, Any] = {
            "answer": ans.answer,
            "abstained": ans.abstained,
            "grounded": ans.grounded,
            "confidence": ans.confidence,
            "warnings": ans.warnings,
            "citations": [c.__dict__ for c in ans.citations],
        }
        typer.echo(json.dumps(payload, indent=2))
        return
    typer.echo(ans.answer)
    for c in ans.citations:
        where = c.heading or c.document_title  # heading path already starts at the H1
        typer.echo(f"  [{c.marker}] {where}")


@app.command("eval")
def eval_cmd(
    dataset: Path,
    mode: Annotated[list[str] | None, typer.Option(help="Repeatable; default: all")] = None,
    out: Annotated[Path | None, typer.Option(help="Write JSON report here")] = None,
    markdown: Annotated[Path | None, typer.Option(help="Write Markdown report here")] = None,
    gate_mode: str = "hybrid",
    min_recall: float = 0.0,
    min_mrr: float = 0.0,
    min_fact_coverage: float = 0.0,
    min_abstention_accuracy: float = 0.0,
) -> None:
    """Run an eval dataset and optionally fail (exit 1) below quality thresholds."""
    modes = tuple(mode or MODES)
    bad = [x for x in modes if x not in MODES]
    if bad:
        raise typer.BadParameter(f"unknown mode(s) {bad}; choose from {MODES}")
    ds, corpus = EvalDataset.load(dataset)
    reports = run_eval(_core(), ds, corpus, modes)  # type: ignore[arg-type]
    md = render_markdown(ds, reports)
    typer.echo(md)
    if out:
        out.write_text(to_json(reports), "utf-8")
    if markdown:
        markdown.write_text(md, "utf-8")

    gate = next((r for r in reports if r.mode == gate_mode), None)
    if gate is None:
        return
    checks = {
        "recall@k": (gate.recall_at_k, min_recall),
        "mrr": (gate.mrr, min_mrr),
        "fact_coverage": (gate.fact_coverage, min_fact_coverage),
        "abstention_accuracy": (gate.abstention_accuracy, min_abstention_accuracy),
    }
    failed = {k: v for k, v in checks.items() if v[0] < v[1]}
    if failed:
        for name, (got, want) in failed.items():
            typer.echo(f"GATE FAILED [{gate_mode}] {name}: {got:.3f} < {want:.3f}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"quality gate passed for mode '{gate_mode}'")


if __name__ == "__main__":  # pragma: no cover
    app()

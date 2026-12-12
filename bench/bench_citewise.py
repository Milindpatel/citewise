"""Answer-time benchmark for citewise (offline providers: hashing embedder + extractive answerer).

Run from the repository root with the citewise virtualenv active (pip install -e ".[dev]"):

    python bench/bench_citewise.py --repo . \
        --db postgresql+psycopg://citewise:citewise@localhost:5432/citewise \
        --distractors 0,500,2000 --passes 20 --http

What it measures, per corpus size:
  * ingestion: wall time to chunk + embed + store every document (inline, one process)
  * cold ask: the first question after ingestion, which builds the in-memory BM25 + vector index
  * warm ask (in-process): App.ask() for each of the 31 eval questions, after one warm-up pass,
    repeated --passes times. Includes the DB round trips a real request makes.
  * warm ask (HTTP, optional --http): POST /collections/{id}/ask against `citewise serve`
    (uvicorn, one worker) on 127.0.0.1, same questions, same passes.

Corpus sizes: the 8 bundled sample documents, plus N synthetic "distractor" documents
generated deterministically (seeded) so retrieval has to search a bigger index. The synthetic
documents are filler built from the sample corpus vocabulary; they are not real data.

With an LLM provider configured (CITEWISE_LLM_PROVIDER=openai), the same script measures your
real end-to-end answer time; model latency will dominate those numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path


def pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    i = max(0, min(len(s) - 1, -(-int(p * len(s)) // 100) - 1))
    return s[i]


def summary(ms: list[float]) -> dict[str, float]:
    return {
        "n": len(ms),
        "p50_ms": round(statistics.median(ms), 2),
        "p95_ms": round(pct(ms, 95), 2),
        "p99_ms": round(pct(ms, 99), 2),
        "mean_ms": round(statistics.fmean(ms), 2),
    }


def synthetic_docs(corpus: list[tuple[str, str]], n: int, seed: int = 7) -> list[tuple[str, str]]:
    """Deterministic filler Markdown documents, ~120-200 words each, 2-4 sections."""
    rng = random.Random(seed)
    words = sorted({w.lower() for _, text in corpus for w in re.findall(r"[A-Za-z]{3,}", text)})
    docs = []
    for i in range(n):
        title = f"Synthetic policy {i:05d} " + " ".join(rng.sample(words, 2)).title()
        parts = [f"# {title}", ""]
        for s in range(rng.randint(2, 4)):
            parts.append(f"## Section {s + 1} " + " ".join(rng.sample(words, 2)).title())
            parts.append("")
            for _ in range(rng.randint(2, 4)):
                sentence = " ".join(rng.choice(words) for _ in range(rng.randint(8, 16)))
                parts.append(sentence.capitalize() + ".")
            parts.append("")
        docs.append((title, "\n".join(parts)))
    return docs


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--db", default="sqlite:///./citewise-bench.db")
    ap.add_argument("--distractors", default="0,500,2000")
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--http", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    os.environ["CITEWISE_DATABASE_URL"] = a.db
    from citewise.config import Settings
    from citewise.db import session_scope
    from citewise.services import App

    settings = Settings(database_url=a.db, inline_ingest=True)
    core = App.from_settings(settings)

    dataset = json.loads((a.repo / "examples" / "handbook-eval.json").read_text())
    questions = [c["question"] for c in dataset["cases"]]
    corpus_dir = a.repo / "examples" / dataset["corpus_dir"]
    corpus = []
    for f in sorted(corpus_dir.glob("*.md")):
        text = f.read_text("utf-8")
        title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), f.stem)
        corpus.append((title, text))

    machine = {
        "cpu": platform.processor() or platform.machine(),
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "db": a.db.split("@")[-1] if "@" in a.db else a.db,
        "providers": f"{settings.embedder} embedder, {settings.llm_provider} answerer",
        "top_k": settings.top_k,
    }
    try:
        cpu = next(
            ln.split(":", 1)[1].strip()
            for ln in Path("/proc/cpuinfo").read_text().splitlines()
            if ln.startswith("model name")
        )
        machine["cpu"] = cpu
    except (OSError, StopIteration):
        pass

    run_tag = time.strftime("%H%M%S")
    results = []
    for n in [int(x) for x in a.distractors.split(",")]:
        docs = corpus + synthetic_docs(corpus, n)
        name = f"bench-{n}-{run_tag}"
        t0 = time.perf_counter()
        with session_scope(core.sessions) as s:
            col = core.create_collection(s, name)
            for title, text in docs:
                core.add_document(s, col, title, text, inline=True)
            col_id = col.id
        ingest_s = time.perf_counter() - t0
        with session_scope(core.sessions) as s:
            col = core.get_collection(s, col_id)
            chunks = (
                sum(d.chunk_count or 0 for d in col.documents)
                if hasattr(col, "documents")
                else None
            )

        def ask_once(q: str, col_id: int = col_id) -> float:
            t = time.perf_counter()
            with session_scope(core.sessions) as s:
                col = core.get_collection(s, col_id)
                core.ask(s, col, q)
            return (time.perf_counter() - t) * 1000

        cold_ms = ask_once(questions[0])
        for q in questions:  # warm-up pass
            ask_once(q)
        warm = [ask_once(q) for _ in range(a.passes) for q in questions]

        row = {
            "documents": len(docs),
            "synthetic_documents": n,
            "chunks": chunks,
            "ingest_seconds": round(ingest_s, 2),
            "ingest_docs_per_s": round(len(docs) / ingest_s, 1),
            "cold_first_ask_ms": round(cold_ms, 1),
            "warm_in_process": summary(warm),
        }

        if a.http:
            port = free_port()
            env = {**os.environ, "CITEWISE_DATABASE_URL": a.db}
            srv = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "citewise.api.app:create_app",
                    "--factory",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--log-level",
                    "warning",
                ],
                env=env,
            )
            import httpx

            base = f"http://127.0.0.1:{port}"
            try:
                with httpx.Client(base_url=base, timeout=60) as c:
                    for _ in range(200):
                        try:
                            if c.get("/health").status_code == 200:
                                break
                        except httpx.TransportError:
                            time.sleep(0.1)

                    def http_ask(q: str, c: httpx.Client = c, col_id: int = col_id) -> float:
                        t = time.perf_counter()
                        r = c.post(f"/collections/{col_id}/ask", json={"question": q})
                        r.raise_for_status()
                        return (time.perf_counter() - t) * 1000

                    http_cold = http_ask(questions[0])
                    for q in questions:
                        http_ask(q)
                    http_warm = [http_ask(q) for _ in range(a.passes) for q in questions]
                row["http_cold_first_ask_ms"] = round(http_cold, 1)
                row["warm_http"] = summary(http_warm)
            finally:
                srv.terminate()
                srv.wait(timeout=10)
        results.append(row)
        print(json.dumps(row), flush=True)

    out = {"machine": machine, "passes": a.passes, "questions": len(questions), "results": results}
    if a.json:
        a.json.write_text(json.dumps(out, indent=2))
    print("\ncorpus docs  chunks  ingest s  cold ms  in-proc p50/p95 ms  http p50/p95 ms")
    for r in results:
        w = r["warm_in_process"]
        h = r.get("warm_http")
        hs = f"{h['p50_ms']:.1f} / {h['p95_ms']:.1f}" if h else "-"
        print(
            f"{r['documents']:>11} {r['chunks']!s:>7} {r['ingest_seconds']:>9} "
            f"{r['cold_first_ask_ms']:>8} {w['p50_ms']:>8.1f} / {w['p95_ms']:<8.1f} {hs}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# citewise

[![CI](https://github.com/Milindpatel/citewise/actions/workflows/ci.yml/badge.svg)](https://github.com/Milindpatel/citewise/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**citewise** is a question-answering service for internal documents that would rather say
*"I don't know"* than make something up. It ingests Markdown through a durable job queue,
retrieves passages with hybrid search (BM25 + dense vectors fused with Reciprocal Rank Fusion),
answers with inline `[n]` citations that are validated against what was actually retrieved, and
ships with an **eval harness** that scores retrieval and answer quality per mode and gates CI on
the results. Every component has an offline implementation, so the whole system, including the
tests and the evals, runs without an API key; plug in any OpenAI-compatible model when you want
generative answers.

## Features

- **Ingestion pipeline**: heading-aware Markdown chunking with sentence overlap; content-hash
  de-duplication; ingestion runs in a separate worker process via a PostgreSQL-backed job queue
  (`FOR UPDATE SKIP LOCKED`, retries with exponential backoff, dead-lettering, lease expiry
  for crashed workers).
- **Hybrid retrieval**: Okapi BM25 and dense cosine search, fused with RRF; switch per request
  with `mode=bm25|vector|hybrid`. Each hit reports its rank in both retrievers and its query-term
  coverage, which makes ranking decisions explainable.
- **Grounded answers**: a retrieval-confidence gate abstains before calling the generator, and a
  citation validator maps `[n]` markers to chunks, flags invented citations and uncited sentences,
  and marks the answer `grounded` or not.
- **Pluggable providers**: deterministic `extractive` answerer and `hashing` embedder for offline
  use, or OpenAI-compatible chat/embeddings (OpenAI, vLLM, Ollama, LM Studio...).
- **Evals as a first-class feature**: recall@k, MRR, nDCG@k, fact coverage, citation precision and
  abstention accuracy, per retrieval mode and per tag, plus an abstention-threshold calibration
  table. Results are stored in the database, shown on the dashboard, and enforced in CI.
- **Index cache with cross-process invalidation**: API processes cache per-collection indexes
  keyed on a `version` counter the worker bumps, so new documents become searchable on the next
  request without any pub/sub.
- **REST API + dashboard**: FastAPI with OpenAPI docs at `/docs`, a dependency-free single-page
  dashboard at `/` (collections, ingestion, answers with per-passage rank explanations, eval
  history), and a `citewise` CLI (`serve`, `worker`, `ingest`, `ask`, `eval`).

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        UI[Dashboard /]
        CLI[citewise CLI]
        HTTP[REST clients]
    end

    subgraph API["API (FastAPI, N replicas)"]
        R[Routes + validation]
        IC[(Index cache<br/>keyed by collection.version)]
        RET[Hybrid retriever<br/>BM25 + dense + RRF]
        GATE{Confidence<br/>gate}
        GEN[Answer generator<br/>extractive / OpenAI-compatible]
        VAL[Citation validator]
    end

    subgraph Worker["Worker (M replicas)"]
        CLAIM[Claim job<br/>SKIP LOCKED]
        CHUNK[Chunk Markdown]
        EMB[Embed chunks]
    end

    DB[(PostgreSQL<br/>collections, documents,<br/>chunks, jobs, eval_runs)]
    EVAL[Eval harness]

    UI & CLI & HTTP --> R
    R -- "POST /documents" --> DB
    R -- "enqueue ingest job" --> DB
    CLAIM --> DB
    CLAIM --> CHUNK --> EMB -- "chunks + version++" --> DB
    R -- "/ask" --> RET
    RET <--> IC
    IC -. "rebuild when version changes" .-> DB
    RET --> GATE
    GATE -- "low confidence" --> IDK["I don't know."]
    GATE -- "ok" --> GEN --> VAL --> R
    EVAL -- "ingest, ask, score" --> RET
    EVAL -- "persist runs" --> DB
```

Request path for `POST /collections/{id}/ask`:

1. Load the collection; fetch its index from the in-process cache, rebuilding only if
   `collection.version` changed.
2. Score chunks with BM25 and cosine similarity, fuse rankings with RRF (`k=60`), take top-k.
3. **Gate**: if the best chunk covers less than `CITEWISE_ABSTAIN_THRESHOLD` of the query terms,
   answer "I don't know." without calling the model.
4. Generate an answer from numbered passages, then validate every `[n]` against the retrieved set.

## Tech stack

Python 3.12+, FastAPI, Pydantic v2, SQLAlchemy 2, PostgreSQL 17 (SQLite for local/dev), httpx,
Typer, pytest, Ruff, mypy, Docker Compose, GitHub Actions.

## Quick start

### Local (no services needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

citewise ingest examples/corpus --collection handbook      # chunks + embeds 8 sample docs
citewise ask "How quickly must on-call acknowledge a page?" --collection handbook
# The primary on-call engineer must acknowledge a page within 15 minutes, at any hour. [1]
# If the primary does not acknowledge, the page escalates to the secondary after 15 minutes ... [1]
#   [1] On-call Policy > Response expectations

citewise serve                                              # dashboard on http://127.0.0.1:8000
```

### Full stack with Docker (API + 2 workers + PostgreSQL)

```bash
cp .env.example .env
docker compose up --build
# open http://localhost:8000, or:
curl -X POST localhost:8000/collections -H 'content-type: application/json' -d '{"name":"handbook"}'
curl -X POST localhost:8000/collections/1/documents -H 'content-type: application/json' \
  -d '{"title":"Deploys","content":"# Deploys\nCanaries get 5 percent of traffic for 30 minutes."}'
curl -X POST localhost:8000/collections/1/ask -H 'content-type: application/json' \
  -d '{"question":"How long does a canary run?"}'
```

### Using a real LLM

```bash
export CITEWISE_LLM_PROVIDER=openai CITEWISE_EMBEDDER=openai CITEWISE_OPENAI_API_KEY=sk-...
# or point at a local OpenAI-compatible server:
export CITEWISE_OPENAI_BASE_URL=http://localhost:11434/v1 CITEWISE_OPENAI_MODEL=llama3.1
```

Changing the embedder changes vector dimensions, so re-ingest existing collections afterwards.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, providers, queue depth |
| POST/GET | `/collections` | Create / list collections |
| GET | `/collections/{id}` | Collection details |
| POST | `/collections/{id}/documents` | Add a document (202 + `job_id`; 409 on duplicate content) |
| GET | `/collections/{id}/documents` | List documents and ingestion status |
| GET/DELETE | `/documents/{id}` | Inspect / remove a document |
| GET | `/jobs/{id}` | Ingestion job status, attempts, last error |
| POST | `/collections/{id}/search` | Ranked passages (`mode`, `k`) |
| POST | `/collections/{id}/ask` | Grounded answer with citations |
| GET | `/eval-runs`, `/eval-runs/{id}` | Stored eval results |

Interactive docs: `http://localhost:8000/docs`.

## Testing and evals

```bash
make lint      # ruff check + ruff format --check + mypy
make test      # 49 tests on SQLite (the SKIP LOCKED concurrency test is skipped there)
make test-pg   # the same suite against PostgreSQL, including the concurrency test
make eval      # eval harness + quality gate; writes reports/eval.{json,md}
```

The test suite covers unit behaviour (tokeniser, chunker, BM25, embeddings, RRF, citation
validation, metrics, queue state machine) and integration paths (HTTP to DB to worker to
retrieval, CLI commands, eval persistence). Provider clients are tested with `httpx.MockTransport`,
so no network is needed.

Current results on the bundled handbook dataset (31 cases, offline providers, k=4):

| mode | recall@k | MRR | nDCG@k | fact coverage | citation precision | abstention acc |
|---|---|---|---|---|---|---|
| bm25 | 0.929 | 0.929 | 0.929 | 0.821 | 0.857 | 0.871 |
| vector | 0.964 | 0.911 | 0.925 | 0.821 | 0.857 | 0.871 |
| hybrid | **0.964** | **0.946** | **0.951** | 0.821 | 0.857 | 0.871 |

By tag (recall@k / fact coverage / abstention accuracy) for hybrid: `lexical` 1.00 / 1.00 / 1.00,
`unanswerable` abstains on 3/3, `paraphrase` 0.88 / 0.38 / 0.50. The paraphrase set ("Can I
expense wine?" against a policy that says "Alcohol is not reimbursable") is there on purpose: it
shows exactly where lexical signals stop working and gives a measurable target for swapping in
neural embeddings or query rewriting. CI fails if hybrid drops below recall 0.9, MRR 0.9, fact
coverage 0.75 or abstention accuracy 0.8.

## Performance

Answer latency with the offline providers (hashing embedder, extractive answerer, k=4), measured in
December 2026 on a 4 vCPU Intel Xeon (2.10 GHz) cloud VM with 15 GB RAM, PostgreSQL 16 and one uvicorn
worker. Each row covers the 31 eval questions, one warm-up pass, then 10 passes (310 requests over
HTTP). The larger corpora add seeded synthetic filler documents to the 8 handbook documents.

| Documents | Chunks | First ask after ingest | p50 (HTTP) | p95 (HTTP) |
|---|---|---|---|---|
| 8 (handbook) | 32 | 28 ms | 4.6 ms | 5.7 ms |
| 508 | 1,498 | 525 ms | 51 ms | 75 ms |
| 2,008 | 5,981 | 1.8 s | 187 ms | 245 ms |
| 5,008 | 14,903 | 4.3 s | 478 ms | 615 ms |

- Retrieval scores every chunk in Python, so latency grows linearly with the index (about 0.03 ms per
  chunk at p50). This is the baseline the pgvector / ANN roadmap item should beat.
- The first request after new documents arrive rebuilds the in-memory index for that process.
- With an LLM provider, the model's response time adds to these figures. Set
  `CITEWISE_LLM_PROVIDER=openai` (and a key or base URL) and run the same script to measure it.

Reproduce:

```bash
pip install -e ".[dev]"
python bench/bench_citewise.py --repo . --db sqlite:///./bench.db \
  --distractors 0,500,2000,5000 --passes 10 --http
```

The table above used PostgreSQL; pass `--db postgresql+psycopg://USER:PASSWORD@HOST:5432/DB` to match it.

## Design decisions and trade-offs

- **Postgres as the queue.** A `jobs` table with `SKIP LOCKED` gives transactional enqueue (the
  document row and its job commit together, with no dual-write problem) and one less piece of
  infrastructure than Redis or RabbitMQ. The trade-off is polling latency and lower throughput
  ceilings, which is fine for document ingestion.
- **In-process indexes over a vector database.** Chunks and embeddings live in Postgres; each API
  process builds BM25 + vector indexes in memory and invalidates them by version number. This is
  simple and fast for tens of thousands of chunks; pgvector or a dedicated ANN index is the
  roadmap item for larger corpora.
- **Abstain before generating.** The confidence gate is cheap, deterministic and testable, and it
  prevents the generator from ever seeing irrelevant context. It is deliberately conservative;
  the calibration table in the eval report shows the answer-rate versus refusal-rate trade-off
  for each threshold.
- **Offline-first providers.** The hashing embedder and extractive answerer make tests, CI and
  demos hermetic and reproducible, and they act as a baseline any LLM configuration must beat.
- **Citations are validated, not trusted.** Models can cite passages that don't exist; the
  validator reports this and the API surfaces `grounded: false` rather than hiding it.
- **SQLite and PostgreSQL from one codebase.** The full suite runs on both in CI, so local
  development needs no services, while concurrency behaviour is still tested on the real database.

## Roadmap

- pgvector-backed ANN search for large collections
- Cross-encoder or LLM re-ranking stage, measured with the eval harness
- Query rewriting / HyDE to close the paraphrase gap
- LLM-as-judge faithfulness scoring alongside string-match fact coverage
- PDF and HTML ingestion, plus incremental re-ingestion of changed sources
- API keys and per-collection access control

See the repository's issues for detailed proposals.

## Project layout

```
src/citewise/
  api/            FastAPI app and Pydantic schemas
  evals/          metrics and eval runner
  llm/            extractive and OpenAI-compatible generators
  retrieval/      BM25, embedders, hybrid index and cache
  text/           tokeniser and Markdown chunker
  answering.py    confidence gate, generation and citation validation
  jobqueue.py     Postgres/SQLite job queue
  services.py     application service layer shared by API, worker, CLI and evals
  static/         dashboard
examples/         sample corpus and eval dataset
tests/            unit and integration tests
```

## License

MIT, see [LICENSE](LICENSE).

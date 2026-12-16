#!/usr/bin/env bash
# Measure the Docker stack: image size, cold start, warm start and memory.
#
#   bash bench/bench_docker.sh           # uses `docker compose` in the repo root
#   COMPOSE="docker compose -f docker-compose.yml -f docker-compose.ollama.yml" bash bench/bench_docker.sh
#
# It runs `docker compose down -v` first, so it deletes the stack's volumes (database included).
# Needs: docker with the compose plugin, curl, python3.
set -euo pipefail

cd "$(dirname "$0")/.."
COMPOSE=${COMPOSE:-docker compose}
PORT=${CITEWISE_PORT:-8000}
IMAGE=${IMAGE:-citewise:local}
ASKS=${ASKS:-200}
now() { python3 -c 'import time; print(time.time())'; }
since() { python3 -c "import sys; print(f'{float(sys.argv[2]) - float(sys.argv[1]):.1f}')" "$1" "$(now)"; }

$COMPOSE build --quiet
# Size of the files inside the image, the same on every storage driver.
bytes=$(docker run --rm --user 0 --entrypoint du "$IMAGE" -sxb / | cut -f1)
echo "image ${IMAGE}: $((bytes / 1000 / 1000)) MB of files"

# 1) Cold start: no containers, no volumes. Includes PostgreSQL's first-time initdb.
$COMPOSE down -v --remove-orphans >/dev/null 2>&1 || true
t=$(now); $COMPOSE up -d --wait >/dev/null 2>&1; echo "cold start (fresh volumes, until all healthy): $(since "$t") s"

# 2) Warm start: volumes kept, containers recreated.
$COMPOSE down >/dev/null 2>&1
t=$(now); $COMPOSE up -d --wait >/dev/null 2>&1; echo "warm start (volumes kept, until all healthy): $(since "$t") s"

# 3) API process start to first successful /health, database already up.
$COMPOSE stop api >/dev/null 2>&1
t=$(now); $COMPOSE start api >/dev/null 2>&1
until curl -fs "localhost:${PORT}/health" >/dev/null 2>&1; do sleep 0.05; done
echo "api container start to first 200 on /health: $(since "$t") s"
$COMPOSE up -d --wait >/dev/null 2>&1

# 4) Memory: ingest the sample corpus through the queue, ask questions, then read docker stats.
curl -fs -X POST "localhost:${PORT}/collections" -H 'content-type: application/json' \
  -d '{"name":"bench"}' >/dev/null
cid=$(curl -fs "localhost:${PORT}/collections" | python3 -c \
  'import json, sys; print(next(c["id"] for c in json.load(sys.stdin) if c["name"] == "bench"))')
for f in examples/corpus/*.md; do
  python3 -c 'import json, sys; t = open(sys.argv[1]).read(); print(json.dumps({"title": t.splitlines()[0].lstrip("# "), "content": t}))' "$f" \
    | curl -fs -X POST "localhost:${PORT}/collections/${cid}/documents" -H 'content-type: application/json' -d @- >/dev/null
done
until [ "$(curl -fs "localhost:${PORT}/health" | python3 -c 'import json, sys; print(json.load(sys.stdin)["queue_depth"])')" = 0 ]; do sleep 0.2; done
for _ in $(seq "$ASKS"); do
  curl -fs -X POST "localhost:${PORT}/collections/${cid}/ask" -H 'content-type: application/json' \
    -d '{"question":"How quickly must on-call acknowledge a page?"}' >/dev/null
done
echo "memory after ingesting 8 documents and ${ASKS} questions:"
docker stats --no-stream --format '  {{.Name}}: {{.MemUsage}}' $($COMPOSE ps -q)

.PHONY: install lint test test-pg eval serve worker up up-ollama down bench-docker

install:
	python -m venv .venv && .venv/bin/pip install -e ".[dev]"

lint:
	ruff check . && ruff format --check . && mypy

test:
	pytest

test-pg:
	CITEWISE_TEST_DATABASE_URL=postgresql+psycopg://citewise:citewise@localhost:5432/citewise pytest

eval:
	mkdir -p reports
	citewise eval examples/handbook-eval.json --out reports/eval.json --markdown reports/eval.md \
	  --min-recall 0.9 --min-mrr 0.9 --min-fact-coverage 0.75 --min-abstention-accuracy 0.8

serve:
	citewise serve

worker:
	citewise worker

up:
	docker compose up --build -d --wait

up-ollama:
	docker compose -f docker-compose.yml -f docker-compose.ollama.yml up --build -d --wait

down:
	docker compose down -v

bench-docker:
	bash bench/bench_docker.sh

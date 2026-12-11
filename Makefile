.PHONY: install lint test test-pg eval serve worker up down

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
	test -f .env || cp .env.example .env
	docker compose up --build -d

down:
	docker compose down -v

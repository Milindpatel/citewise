from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from citewise.api.app import create_app
from citewise.config import Settings
from citewise.db import Base
from citewise.services import App

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    # CITEWISE_TEST_DATABASE_URL lets CI run the same suite against PostgreSQL.
    url = os.environ.get("CITEWISE_TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 'test.db'}"
    return Settings(database_url=url, _env_file=None, **overrides)  # type: ignore[call-arg]


@pytest.fixture
def make_core(tmp_path: Path) -> Iterator[object]:
    created: list[App] = []

    def factory(**overrides: object) -> App:
        core = App.from_settings(_settings(tmp_path, **overrides))
        if not created:  # start every test from an empty schema
            Base.metadata.drop_all(core.engine)
            Base.metadata.create_all(core.engine)
        created.append(core)
        return core

    yield factory
    for core in created:
        core.engine.dispose()


@pytest.fixture
def core(make_core) -> App:  # type: ignore[no-untyped-def]
    return make_core()  # type: ignore[no-any-return]


@pytest.fixture
def client(core: App) -> Iterator[TestClient]:
    with TestClient(create_app(core=core)) as c:
        yield c


@pytest.fixture
def corpus_dir() -> Path:
    return EXAMPLES / "corpus"


@pytest.fixture
def eval_dataset_path() -> Path:
    return EXAMPLES / "handbook-eval.json"

"""Integration tests: HTTP API -> services -> database -> queue worker -> retrieval."""

from pathlib import Path


def _seed(client, core, corpus_dir: Path, name: str = "handbook") -> int:
    col = client.post("/collections", json={"name": name}).json()
    for f in sorted(corpus_dir.glob("*.md")):
        r = client.post(
            f"/collections/{col['id']}/documents",
            json={"title": f.stem, "content": f.read_text(), "source": f.name},
        )
        assert r.status_code == 202, r.text
        assert r.json()["job_id"] is not None
    assert core.drain() == len(list(corpus_dir.glob("*.md")))
    return int(col["id"])


def test_health_and_dashboard(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["llm"] == "extractive" and h["embedder"] == "hashing"
    page = client.get("/")
    assert page.status_code == 200 and "<title>citewise</title>" in page.text


def test_end_to_end_ingest_queue_and_ask(client, core, corpus_dir):
    cid = _seed(client, core, corpus_dir)

    docs = client.get(f"/collections/{cid}/documents").json()
    assert all(d["status"] == "ready" and d["chunk_count"] > 0 for d in docs)
    col = client.get(f"/collections/{cid}").json()
    assert col["document_count"] == 8 and col["version"] == 8

    r = client.post(
        f"/collections/{cid}/ask",
        json={"question": "How quickly must the primary on-call acknowledge a page?"},
    )
    assert r.status_code == 200
    body = r.json()
    assert "15 minutes" in body["answer"]
    assert body["grounded"] and not body["abstained"]
    assert body["citations"][0]["document_title"] == "oncall"
    assert body["passages"][0]["coverage"] > 0.5


def test_ask_abstains_on_unanswerable(client, core, corpus_dir):
    cid = _seed(client, core, corpus_dir)
    body = client.post(
        f"/collections/{cid}/ask", json={"question": "What is the stock option vesting schedule?"}
    ).json()
    assert body["abstained"] and body["answer"] == "I don't know." and body["citations"] == []


def test_search_modes(client, core, corpus_dir):
    cid = _seed(client, core, corpus_dir)
    for mode in ("bm25", "vector", "hybrid"):
        hits = client.post(
            f"/collections/{cid}/search",
            json={"query": "canary rollback traffic", "k": 3, "mode": mode},
        ).json()
        assert hits and hits[0]["document_title"] == "deploys", mode
        assert len(hits) <= 3


def test_delete_document_invalidates_index(client, core, corpus_dir):
    cid = _seed(client, core, corpus_dir)
    q = {"query": "parental leave weeks", "k": 1}
    first = client.post(f"/collections/{cid}/search", json=q).json()[0]
    assert first["document_title"] == "pto"
    assert client.delete(f"/documents/{first['document_id']}").status_code == 204
    after = client.post(f"/collections/{cid}/search", json=q).json()
    assert all(h["document_title"] != "pto" for h in after)
    assert client.get(f"/documents/{first['document_id']}").status_code == 404


def test_inline_ingest_mode(make_core):
    from fastapi.testclient import TestClient

    from citewise.api.app import create_app

    core = make_core(inline_ingest=True)
    with TestClient(create_app(core=core)) as c:
        cid = c.post("/collections", json={"name": "inline"}).json()["id"]
        r = c.post(f"/collections/{cid}/documents", json={"title": "t", "content": "# T\nHello."})
        assert r.json()["job_id"] is None and r.json()["document"]["status"] == "ready"


def test_validation_conflicts_and_not_found(client):
    assert client.post("/collections", json={"name": ""}).status_code == 422
    assert client.post("/collections", json={"name": "bad/name"}).status_code == 422
    cid = client.post("/collections", json={"name": "dup"}).json()["id"]
    assert client.post("/collections", json={"name": "dup"}).status_code == 409

    payload = {"title": "t", "content": "# T\nSame body."}
    first = client.post(f"/collections/{cid}/documents", json=payload).json()
    dup = client.post(f"/collections/{cid}/documents", json=payload)
    assert dup.status_code == 409 and dup.json()["existing_id"] == first["document"]["id"]

    assert (
        client.post(
            f"/collections/{cid}/documents", json={"title": "t", "content": "   "}
        ).status_code
        == 422
    )
    assert client.post(f"/collections/{cid}/ask", json={"question": "x", "k": 0}).status_code == 422
    assert (
        client.post(f"/collections/{cid}/search", json={"query": "x", "mode": "magic"}).status_code
        == 422
    )
    assert client.get("/collections/999").status_code == 404
    assert client.post("/collections/999/ask", json={"question": "x"}).status_code == 404
    assert client.get("/jobs/999").status_code == 404
    assert client.delete("/documents/999").status_code == 404
    assert client.get("/eval-runs/999").status_code == 404
    assert client.get("/eval-runs?limit=0").status_code == 422


def test_job_endpoint_reports_status(client, core):
    cid = client.post("/collections", json={"name": "jobs"}).json()["id"]
    job_id = client.post(
        f"/collections/{cid}/documents", json={"title": "t", "content": "# T\nBody."}
    ).json()["job_id"]
    assert client.get(f"/jobs/{job_id}").json()["status"] == "queued"
    assert client.get("/health").json()["queue_depth"] == 1
    core.drain()
    assert client.get(f"/jobs/{job_id}").json()["status"] == "done"


def test_collection_list_counts(client, core, corpus_dir):
    _seed(client, core, corpus_dir, name="a")
    client.post("/collections", json={"name": "b"})
    cols = {c["name"]: c["document_count"] for c in client.get("/collections").json()}
    assert cols == {"a": 8, "b": 0}

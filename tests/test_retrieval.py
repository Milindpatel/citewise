import math

import httpx

from citewise.retrieval.bm25 import BM25
from citewise.retrieval.embeddings import HashingEmbedder, OpenAIEmbedder, cosine
from citewise.retrieval.hybrid import CollectionIndex, IndexedChunk
from citewise.text.tokenize import tokenize


def _index(texts: list[str]) -> tuple[CollectionIndex, HashingEmbedder]:
    emb = HashingEmbedder(256)
    vecs = emb.embed(texts)
    chunks = [
        IndexedChunk(i, i, f"doc{i}", "", t, frozenset(tokenize(t)), v)
        for i, (t, v) in enumerate(zip(texts, vecs, strict=True))
    ]
    return CollectionIndex(chunks, [tokenize(t) for t in texts]), emb


def test_bm25_prefers_rare_matching_terms():
    docs = [tokenize(t) for t in ["the cat sat", "the dog sat", "a cat and a cat"]]
    scores = BM25(docs).scores(tokenize("cat"))
    assert scores[1] == 0
    assert scores[2] > scores[0] > 0


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder(128)
    a, b = emb.embed(["deploy canary rollback"]), emb.embed(["deploy canary rollback"])
    assert a == b
    assert math.isclose(sum(x * x for x in a[0]), 1.0, rel_tol=1e-9)


def test_hashing_embedder_captures_morphology():
    emb = HashingEmbedder(512)
    q, near, far = emb.embed(["deploying services", "service deployment", "parental leave weeks"])
    assert cosine(q, near) > cosine(q, far)


def test_hybrid_search_modes_and_coverage():
    index, emb = _index(
        [
            "Production canary receives five percent of traffic.",
            "Meals are reimbursed up to 75 dollars per day.",
            "Rollback a canary from the dashboard.",
        ]
    )
    q = "canary traffic"
    qv = emb.embed([q])[0]
    for mode in ("bm25", "vector", "hybrid"):
        hits = index.search(q, qv, 2, mode)  # type: ignore[arg-type]
        assert hits[0].chunk.chunk_id == 0, mode
    hybrid = index.search(q, qv, 3, "hybrid")
    assert hybrid[0].coverage == 1.0
    assert hybrid[0].bm25_rank == 0 and hybrid[0].vector_rank == 0
    assert all(h.score > 0 for h in hybrid)


def test_bm25_mode_omits_non_matching_chunks():
    index, _ = _index(["alpha beta", "gamma delta"])
    hits = index.search("alpha", [], 5, "bm25")
    assert [h.chunk.chunk_id for h in hits] == [0]


def test_empty_index_returns_nothing():
    assert CollectionIndex([], []).search("q", [], 3, "hybrid") == []


def test_openai_embedder_request_and_parsing():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["json"] = request.read().decode()
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 2.0]},
                    {"index": 0, "embedding": [3.0, 4.0]},
                ]
            },
        )

    client = httpx.Client(base_url="http://x/v1", transport=httpx.MockTransport(handler))
    emb = OpenAIEmbedder("k", "http://x/v1", "m", 2, client=client)
    out = emb.embed(["a", "b"])
    assert seen["path"] == "/v1/embeddings"
    assert '"dimensions":2' in seen["json"].replace(" ", "")
    assert out == [[0.6, 0.8], [0.0, 1.0]]

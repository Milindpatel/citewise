import math

from citewise.evals import metrics as m


def test_recall_and_mrr_use_deduped_documents():
    retrieved = ["a.md", "a.md", "b.md", "c.md"]
    assert m.recall_at_k(retrieved, {"b.md"}, 2) == 1.0
    assert m.recall_at_k(retrieved, {"c.md"}, 2) == 0.0
    assert m.reciprocal_rank(retrieved, {"b.md"}) == 0.5
    assert m.reciprocal_rank(retrieved, {"z.md"}) == 0.0


def test_ndcg():
    assert m.ndcg_at_k(["a", "b"], {"a"}, 2) == 1.0
    assert math.isclose(m.ndcg_at_k(["b", "a"], {"a"}, 2), 1 / math.log2(3))
    assert m.ndcg_at_k(["x"], set(), 3) == 1.0


def test_fact_coverage_and_citation_precision():
    assert m.fact_coverage("Wait 15 Minutes then escalate", ["15 minutes", "director"]) == 0.5
    assert m.fact_coverage("anything", []) == 1.0
    assert m.citation_precision(["a", "b"], {"a"}) == 0.5
    assert m.citation_precision([], {"a"}) == 0.0


def test_mean_of_empty_is_zero():
    assert m.mean([]) == 0.0

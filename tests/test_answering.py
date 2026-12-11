import httpx

from citewise.answering import IDK, answer_question, validate_citations
from citewise.llm.base import ContextPassage
from citewise.llm.extractive import ExtractiveGenerator
from citewise.llm.openai_compat import OpenAICompatibleGenerator
from citewise.retrieval.hybrid import Hit, IndexedChunk


def _hit(i: int, text: str, coverage: float = 1.0) -> Hit:
    return Hit(
        IndexedChunk(100 + i, 10 + i, f"Doc {i}", "Section", text, frozenset(), []),
        1.0 / (i + 1),
        i,
        i,
        coverage,
    )


class StaticGenerator:
    name = "static"

    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, question, passages):  # type: ignore[no-untyped-def]
        return self.text


def test_extractive_generator_picks_and_cites_best_sentence():
    passages = [
        ContextPassage(
            1,
            "Expenses",
            "Meals",
            "Meals are reimbursed up to 75 dollars per day. Alcohol is not reimbursable.",
        ),
        ContextPassage(2, "PTO", "", "Employees get 20 vacation days."),
    ]
    out = ExtractiveGenerator().generate("What is the daily meal limit?", passages)
    assert out.startswith("Meals are reimbursed up to 75 dollars per day. [1]")
    assert "[2]" not in out


def test_extractive_generator_abstains_without_overlap():
    passages = [ContextPassage(1, "T", "", "Completely unrelated text about weather.")]
    assert ExtractiveGenerator().generate("parental leave weeks?", passages) == IDK


def test_validate_citations_maps_markers_and_flags_inventions():
    hits = [_hit(0, "alpha"), _hit(1, "beta")]
    cites, warnings = validate_citations("Alpha is true [1]. Beta too [2][1]. Gamma [7].", hits)
    assert [c.marker for c in cites] == [1, 2]
    assert cites[1].chunk_id == 101 and cites[1].document_title == "Doc 1"
    assert any("[7]" in w for w in warnings)


def test_validate_citations_flags_uncited_sentences():
    _, warnings = validate_citations("This long claim has no citation at all.", [_hit(0, "x")])
    assert "1 sentence(s) without a citation" in warnings
    assert "answer has no valid citations" in warnings


def test_answer_abstains_below_threshold():
    ans = answer_question("q", [_hit(0, "text", coverage=0.2)], StaticGenerator("x [1]"), 0.5)
    assert ans.abstained and ans.answer == IDK and ans.confidence == 0.2


def test_answer_abstains_with_no_hits():
    ans = answer_question("q", [], StaticGenerator("x [1]"), 0.0)
    assert ans.abstained and ans.warnings == ["no passages retrieved"]


def test_answer_respects_generator_idk():
    ans = answer_question("q", [_hit(0, "t")], StaticGenerator("I don't know"), 0.0)
    assert ans.abstained and ans.warnings == ["generator abstained"]


def test_answer_ungrounded_when_citation_invented():
    ans = answer_question("q", [_hit(0, "t")], StaticGenerator("Claim one [1]. Claim [3]."), 0.0)
    assert not ans.abstained
    assert not ans.grounded


def test_answer_grounded_happy_path():
    ans = answer_question("q", [_hit(0, "t")], StaticGenerator("Fact stated here [1]."), 0.0)
    assert ans.grounded and ans.citations[0].chunk_id == 100 and ans.warnings == []


def test_openai_generator_sends_context_and_parses_reply():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = request.read().decode()
        return httpx.Response(200, json={"choices": [{"message": {"content": " Answer [1] "}}]})

    client = httpx.Client(base_url="http://llm/v1", transport=httpx.MockTransport(handler))
    gen = OpenAICompatibleGenerator("k", "http://llm/v1", "model-x", client=client)
    out = gen.generate("Why?", [ContextPassage(1, "Doc", "H", "Because.")])
    assert out == "Answer [1]"
    assert "[1] (Doc > H)" in captured["body"] and '"temperature":0' in captured["body"]


def test_validate_citations_accepts_marker_after_period():
    hits = [_hit(0, "alpha")]
    _, warnings = validate_citations("First claim is here. [1] Second claim is here. [1]", hits)
    assert warnings == []

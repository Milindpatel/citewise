from citewise.text.chunker import chunk_markdown
from citewise.text.tokenize import split_sentences, stem, tokenize


def test_stem_normalises_inflections():
    assert stem("deploys") == stem("deployed") == stem("deploying") == stem("deploy")
    assert stem("codes") == stem("code")
    assert stem("policies") == stem("policy")
    assert stem("429") == "429"


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("The Primary MUST acknowledge") == ["primary", "acknowledg"]
    assert "the" in tokenize("the", keep_stopwords=True)


def test_split_sentences_handles_lists_and_prose():
    text = "First one. Second one!\n- bullet item\n1. numbered item"
    assert split_sentences(text) == ["First one.", "Second one!", "bullet item", "numbered item"]


def test_chunker_tracks_heading_path():
    md = (
        "# Guide\nIntro text here.\n## Setup\nInstall it. Run it.\n"
        "### Linux\nUse apt.\n## Usage\nCall it."
    )
    chunks = chunk_markdown(md)
    assert [c.heading for c in chunks] == [
        "Guide",
        "Guide > Setup",
        "Guide > Setup > Linux",
        "Guide > Usage",
    ]
    assert chunks[2].indexed_text.startswith("Guide > Setup > Linux\nUse apt.")


def test_chunker_respects_budget_with_overlap():
    body = " ".join(f"Sentence number {i} has five words." for i in range(12))
    chunks = chunk_markdown(f"# T\n{body}", max_words=20, overlap=1)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 20
    # the last sentence of chunk n is repeated at the start of chunk n+1
    last = chunks[0].text.split(". ")[-1]
    assert chunks[1].text.startswith(last.rstrip("."))


def test_chunker_ignores_headings_inside_code_fences():
    md = "# Real\nText.\n```\n# not a heading\n```\nMore."
    chunks = chunk_markdown(md)
    assert {c.heading for c in chunks} == {"Real"}


def test_chunker_skips_empty_documents():
    assert chunk_markdown("# Only a heading\n\n") == []

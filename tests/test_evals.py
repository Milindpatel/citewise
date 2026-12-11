import json

from typer.testing import CliRunner

from citewise.cli import app as cli_app
from citewise.evals.runner import CaseResult, EvalDataset, calibrate, render_markdown, run_eval


def test_run_eval_on_example_dataset(core, client, eval_dataset_path):
    ds, corpus = EvalDataset.load(eval_dataset_path)
    reports = run_eval(core, ds, corpus)
    by_mode = {r.mode: r for r in reports}
    assert set(by_mode) == {"bm25", "vector", "hybrid"}

    hybrid = by_mode["hybrid"]
    # Quality floor for the offline baseline; also enforced by the CI eval gate.
    assert hybrid.recall_at_k >= 0.9
    assert hybrid.mrr >= 0.9
    assert hybrid.fact_coverage >= 0.75
    assert hybrid.abstention_accuracy >= 0.8
    # Hybrid fusion should be at least as good as either retriever alone on MRR.
    assert hybrid.mrr >= max(by_mode["bm25"].mrr, by_mode["vector"].mrr) - 1e-9
    assert hybrid.by_tag["lexical"]["recall_at_k"] == 1.0
    assert hybrid.by_tag["unanswerable"]["abstention_accuracy"] == 1.0

    # Runs are persisted and the scratch collection is cleaned up.
    runs = client.get("/eval-runs").json()
    assert {r["mode"] for r in runs} == {"bm25", "vector", "hybrid"}
    detail = client.get(f"/eval-runs/{runs[0]['id']}").json()
    assert len(detail["report"]["cases"]) == len(ds.cases)
    assert client.get("/collections").json() == []

    md = render_markdown(ds, reports)
    assert "| hybrid |" in md and "Abstention threshold calibration" in md


def _case(conf: float, abstain: bool) -> CaseResult:
    return CaseResult("c", "q", [], "", conf, False, abstain, [], [], 1, 1, 1, 1, 1)


def test_calibration_table():
    rows = calibrate([_case(0.9, False), _case(0.4, False), _case(0.2, True)], (0.3, 0.5))
    assert rows == [
        {"threshold": 0.3, "answer_rate": 1.0, "abstain_rate": 1.0},
        {"threshold": 0.5, "answer_rate": 0.5, "abstain_rate": 1.0},
    ]


def test_cli_eval_gate_and_reports(tmp_path, monkeypatch, eval_dataset_path):
    monkeypatch.setenv("CITEWISE_DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    from citewise.config import get_settings

    get_settings.cache_clear()
    runner = CliRunner()
    out = tmp_path / "report.json"
    ok = runner.invoke(
        cli_app,
        [
            "eval",
            str(eval_dataset_path),
            "--mode",
            "hybrid",
            "--out",
            str(out),
            "--min-recall",
            "0.9",
        ],
    )
    assert ok.exit_code == 0, ok.output
    assert "quality gate passed" in ok.output
    assert json.loads(out.read_text())[0]["mode"] == "hybrid"

    bad = runner.invoke(
        cli_app, ["eval", str(eval_dataset_path), "--mode", "hybrid", "--min-recall", "1.01"]
    )
    assert bad.exit_code == 1
    get_settings.cache_clear()


def test_cli_ingest_and_ask(tmp_path, monkeypatch, corpus_dir):
    monkeypatch.setenv("CITEWISE_DATABASE_URL", f"sqlite:///{tmp_path / 'cli2.db'}")
    from citewise.config import get_settings

    get_settings.cache_clear()
    runner = CliRunner()
    r = runner.invoke(cli_app, ["ingest", str(corpus_dir), "--collection", "hb"])
    assert r.exit_code == 0 and r.output.count("added") == 8
    again = runner.invoke(cli_app, ["ingest", str(corpus_dir), "--collection", "hb"])
    assert again.output.count("skip") == 8
    ans = runner.invoke(
        cli_app,
        ["ask", "What is the API rate limit on the Starter plan?", "--collection", "hb", "--json"],
    )
    assert ans.exit_code == 0, ans.output
    payload = json.loads(ans.output)
    assert "100 requests per minute" in payload["answer"] and payload["grounded"]
    get_settings.cache_clear()

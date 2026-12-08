import csv
import json

from ers.eval.answers import AnswerRunSummary
from ers.eval.judge import JudgeSummary
from ers.eval.report import (
    render_answers_markdown,
    render_retrieval_markdown,
    summarize_setup,
    verdict_from_records,
    write_manifest,
    write_query_scores,
    write_setups_csv,
)
from ers.eval.resources import ResourceSummary
from ers.eval.retrieval import Verdict
from ers.eval.runner import QueryRecord
from ers.setups import SETUPS, get_setup

EXPECTED = {"q": {"a"}}


def record(setup, run=1, question_id="q", ids=("a",), *, failed=False, selection_failed=False):
    return QueryRecord(
        setup=setup,
        run=run,
        question_id=question_id,
        document_ids=list(ids),
        top_sections=[],
        reranked=True,
        selection_failed=selection_failed,
        message=None,
        error="Onyx failed" if failed else None,
        failed=failed,
        timings_ms={"onyx": 100, "rerank": 30, "total": 135},
    )


def test_summary_quality_over_runs():
    records = [record("S2"), record("S2", run=2, ids=("x", "y", "a"))]
    summary = summarize_setup(get_setup("S2"), records, EXPECTED)
    assert (summary.ndcg_mean, summary.ndcg_min, summary.ndcg_max) == (0.75, 0.5, 1.0)
    assert (summary.recall_mean, summary.recall_min, summary.recall_max) == (1.0, 1.0, 1.0)
    assert summary.runs == 2


def test_summary_excludes_failed_records_and_counts_all_failures():
    records = [
        record("S5", selection_failed=True),
        record("S5", question_id="missing", failed=True, ids=()),
        record("S5", question_id="answer-only", ids=()),
    ]
    summary = summarize_setup(get_setup("S5"), records, EXPECTED | {"missing": {"b"}})
    assert (summary.ndcg_mean, summary.failed, summary.selection_failed) == (1.0, 1, 1)
    assert (summary.questions, summary.attempted) == (2, 3)
    assert summary.p95_total_ms == 135


def test_overhead_and_single_latency():
    summary = summarize_setup(get_setup("S2"), [record("S2")], EXPECTED)
    assert summary.p50_onyx_ms == 100
    assert summary.p50_rerank_ms == 30
    assert summary.p50_overhead_ms == 5
    assert summary.p95_total_ms is None


def test_summary_single_run():
    summary = summarize_setup(get_setup("S2-cpu"), [record("S2-cpu")], EXPECTED)
    assert summary.ndcg_min == summary.ndcg_mean == summary.ndcg_max == 1.0
    assert summary.runs == 1


def test_setup_with_no_successful_queries_displays_missing_metrics():
    summary = summarize_setup(get_setup("S2"), [record("S2", failed=True)], EXPECTED)
    assert summary.failed == 1
    assert summary.ndcg_mean is None
    assert summary.p50_total_ms is None


def test_markdown_has_all_rows_and_labels():
    summaries = [
        summarize_setup(
            setup, [record(setup.name, run) for run in range(1, setup.runs + 1)], EXPECTED
        )
        for setup in SETUPS
    ]
    output = render_retrieval_markdown(
        summaries,
        {"S2": {"enterprise-rag-showcase-tei-gpu-1": ResourceSummary(1024**2, 4.1, 3)}},
        Verdict(True, 1.0, -0.04, 0.02, 0.3, []),
        {"corpus_size": 3000, "retrieval_questions": 112},
    )
    for summary in summaries:
        row = next(line for line in output.splitlines() if line.startswith(f"| {summary.setup} |"))
        if summary.setup == "S2-cpu":
            assert "+4 vCPU / 4 GB for the reranker" in row
            assert "1 run" in row
        else:
            assert "3 runs" in row
        if summary.uses_gpu:
            assert "GPU" in row
    assert "Hypothesis: confirmed" in output
    assert "enterprise-rag-showcase-tei-gpu-1" in output
    assert "4.1%" in output


def test_verdict_pairs_same_questions_and_uses_report_quality():
    records = {
        "S2": [record("S2"), record("S2", question_id="missing", failed=True)],
        "S5": [record("S5", question_id="missing", ids=()), record("S5")],
    }
    expected = EXPECTED | {"missing": {"b"}}
    summaries = {
        setup: summarize_setup(get_setup(setup), rows, expected) for setup, rows in records.items()
    }
    verdict = verdict_from_records(records, summaries, expected)
    assert verdict.ci_low == verdict.ci_high == 0.0
    assert verdict.ndcg_ratio == 2.0
    assert not verdict.confirmed
    assert verdict.latency_ratio == 1.0


def test_report_discloses_missing_scored_questions_and_pair_count(tmp_path):
    records = [
        record("S2"),
        record("S2", run=2),
        record("S2", question_id="absent", failed=True),
        record("S2", run=2, question_id="absent", failed=True),
        record("S2", question_id="answer-only", failed=True),
    ]
    expected = EXPECTED | {"absent": {"x"}}
    summary = summarize_setup(get_setup("S2"), records, expected)
    assert (summary.scored, summary.scored_failed, summary.unscored_failed) == (2, 2, 1)
    assert summary.questions_without_scores == 1
    output = render_retrieval_markdown(
        [summary],
        {},
        Verdict(False, 1.0, 0.0, 0.0, 1.0, [], paired_questions=1),
        {"corpus_size": 2, "retrieval_questions": 2},
    )
    assert "S2 minus S5" in output and "1 of 2" in output
    assert "| S2 | 2 | 2 | 1 | 1 |" in output
    path = tmp_path / "query-scores.csv"
    write_query_scores(path, {"S2": records}, expected)
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(row["question_id"], row["ndcg_at_10"]) for row in rows] == [
        ("q", "1.0"),
        ("q", "1.0"),
        ("absent", ""),
        ("absent", ""),
        ("answer-only", ""),
    ]


def test_csv_leaves_unavailable_metrics_empty(tmp_path):
    summary = summarize_setup(get_setup("S2"), [record("S2", failed=True)], EXPECTED)
    path = tmp_path / "reports" / "setups.csv"
    write_setups_csv(path, [summary])
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["p95_total_ms"] == ""
    assert rows[0]["failed"] == "1"


def test_manifest_written(tmp_path):
    manifest = {
        "onyx_tag": "v5.1.4",
        "tei_images": {"gpu": "image:gpu", "cpu": "image:cpu"},
        "reranker_revision": "rev",
        "bench_commit": "bench",
        "dataset_revision": "data",
        "slice_sources": ["confluence", "google_drive"],
        "corpus_size": 3000,
        "corpus_seed": 20261203,
        "retrieval_questions": 112,
        "onyx_llm": "claude-haiku-5-5",
        "local_model": "qwen3-4b-instruct-2507",
        "run_date": "2026-12-07",
        "repo_commit": "branch-head",
    }
    path = tmp_path / "nested" / "run-manifest.json"
    write_manifest(path, manifest)
    assert json.loads(path.read_text(encoding="utf-8")) == manifest


def test_answers_markdown_rows():
    answers = AnswerRunSummary("S1", 130, 1, 1, 1_000_000, 2_000_000)
    judge = JudgeSummary(132, 80.0, 81.5, 75.3, 0.25, 72.5)
    rendered = render_answers_markdown([(answers, judge)], {"corpus_size": 3000})
    assert (
        "| Setup | Questions | Correctness | Completeness | Document recall | "
        "Invalid extra docs | Overall | Refused | Failed | Answer tokens in | "
        "Answer tokens out | Answer cost (USD) |"
    ) in rendered
    assert (
        "| S1 | 132 | 80.00% | 81.50% | 75.30% | 0.25 | 72.50% | 1 | 1 | 1000000 | 2000000 | $1.1000 |"
        in rendered
    )


def test_answers_markdown_notes():
    text = render_answers_markdown([], {"corpus_size": 3000})
    for note in (
        "retrieval run 1",
        "one answer pass and one judge pass",
        "claude-sonnet-5-5",
        "3,000-document corpus",
        "public leaderboard",
        "prevents a direct score comparison",
    ):
        assert note in text

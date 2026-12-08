import json
from contextlib import nullcontext
from pathlib import Path

import pytest

from ers.bench.dataset import BenchQuestion
from ers.config import Settings
from ers.eval.commands import EvaluationQuestions, _benchmark_provenance, run_report, run_retrieval
from ers.eval.resources import ContainerState, ResourceSummary
from ers.eval.runner import read_records
from ers.onyx_admin import HAIKU, LOCAL, OnyxAdminError
from ers.onyx_client import OnyxAuthError
from ers.pipeline import RankedSection, SearchResult
from ers.setups import Reranker


def benchmark():
    scored = BenchQuestion("q", "basic", ("confluence",), "scored", ("a",), "answer")
    empty = BenchQuestion("z", "info_not_found", ("confluence",), "no answer", (), "none")
    return EvaluationQuestions([scored], [scored, empty], frozenset({"a"}))


class FakeAdmin:
    def __init__(self, calls, start=HAIKU, *, switch_works=True):
        self.calls = calls
        self.model = start
        self.switch_works = switch_works

    def use_models(self, target):
        self.calls.append(("set", target.model_name))
        if self.switch_works or target == HAIKU:
            self.model = target

    def active_models(self):
        self.calls.append(("read", self.model.model_name))
        return (self.model.model_name,) * 2


class FakePipeline:
    def __init__(self, calls, error=None, ids=frozenset({"a"})):
        self.calls = calls
        self.error = error
        self.onyx = self
        self.ids = ids

    def list_ingested_ids(self):
        return self.ids

    def search(self, query, setup, top_k):
        self.calls.append(("search", setup.name, query))
        if self.error is not None:
            raise self.error
        return SearchResult(
            [RankedSection("a", "Title", None, "Body", 0.8, 1)],
            ["a"],
            setup.reranker is not Reranker.NONE,
            False,
            None,
            {"onyx": 1.0, "rerank": 0.0, "total": 1.0},
        )


class FakeSampler:
    def summary(self):
        base = (
            "api_server",
            "background",
            "cache",
            "indexing_model_server",
            "inference_model_server",
            "mcp_server",
            "nginx",
            "object-store",
            "opensearch",
            "relational_db",
            "web_server",
            "tei-gpu",
            "tei-cpu",
            "llama-server",
        )
        return {
            f"enterprise-rag-showcase-{service}-1": ResourceSummary(1000, 2.0, 1)
            for service in base
        }


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr("ers.eval.commands.load_evaluation_questions", lambda _: benchmark())
    monkeypatch.setattr(
        "ers.eval.commands.collect_run_metadata",
        lambda evaluation, _setups, **_: {
            **_benchmark_provenance(evaluation),
            "repo_commit": "revision",
            "onyx_tag": "v5.1.4",
            "tei_images": {},
            "run_date": "2026-12-07",
        },
    )
    return Settings("http://onyx.test", "test-token", "", "", None, Path("data"), tmp_path)


def stable(names):
    return {name: ContainerState(name, 0, False, True) for name in names}


def run(
    settings,
    names,
    admin,
    pipeline,
    *,
    oom_check=lambda _: [],
    runs=None,
    state_reader=stable,
    sampler=FakeSampler,
):
    return run_retrieval(
        settings,
        names,
        runs,
        admin,
        pipeline,
        sampler_factory=lambda: nullcontext(sampler()),
        oom_check=oom_check,
        state_reader=state_reader,
    )


def test_oom_stops_without_writing_for_the_current_setup(settings, capsys):
    calls = []
    name = "enterprise-rag-showcase-api_server-1"

    def check(names):
        assert name in names
        return [name]

    assert run(settings, ["S1"], FakeAdmin(calls), FakePipeline(calls), oom_check=check) == 1
    assert name in capsys.readouterr().out
    assert not list((settings.results_dir / "runs").glob("S1.*"))


def test_container_restart_stops_even_if_oom_flag_was_cleared(settings, capsys):
    calls = []
    reads = iter([0, 1])

    def states(names):
        count = next(reads)
        return {name: ContainerState(name, count, False, True) for name in names}

    assert run(settings, ["S1"], FakeAdmin(calls), FakePipeline(calls), state_reader=states) == 1
    assert "enterprise-rag-showcase-api_server-1" in capsys.readouterr().out
    assert not list((settings.results_dir / "runs").glob("S1.*"))


def test_missing_resource_samples_stop_before_publishing_results(settings, capsys):
    class EmptySampler:
        def summary(self):
            return {}

    calls = []
    assert run(settings, ["S2"], FakeAdmin(calls), FakePipeline(calls), sampler=EmptySampler) == 1
    output = capsys.readouterr().out
    assert "resource samples" in output and "enterprise-rag-showcase-tei-gpu-1" in output
    assert not list((settings.results_dir / "runs").glob("S2.*"))


def test_s2_cpu_gets_only_scored_questions(settings):
    calls = []
    assert run(settings, ["S2", "S2-cpu"], FakeAdmin(calls), FakePipeline(calls)) == 0
    records = settings.results_dir / "runs"
    assert {r.question_id for r in read_records(records / "S2.jsonl")} == {"q", "z"}
    assert len(read_records(records / "S2.jsonl")) == 6
    cpu = read_records(records / "S2-cpu.jsonl")
    assert [(r.question_id, r.run) for r in cpu] == [("q", 1)]


def test_local_rows_switch_and_restore(settings):
    calls = []
    assert run(settings, ["S5", "S5-local", "S6-local"], FakeAdmin(calls), FakePipeline(calls)) == 0
    assert [c for c in calls if c[0] == "set"] == [
        ("set", LOCAL.model_name),
        ("set", HAIKU.model_name),
    ]
    assert calls.index(("search", "S5", "scored")) < calls.index(("set", LOCAL.model_name))
    switch = calls.index(("set", LOCAL.model_name))
    assert calls[switch + 1] == ("read", LOCAL.model_name)
    assert calls[-2:] == [("set", HAIKU.model_name), ("read", HAIKU.model_name)]


def test_restore_models_on_auth_failure(settings):
    calls = []
    with pytest.raises(OnyxAuthError):
        run(settings, ["S5-local"], FakeAdmin(calls), FakePipeline(calls, OnyxAuthError("no")))
    assert calls[-2:] == [("set", HAIKU.model_name), ("read", HAIKU.model_name)]


def test_partial_local_switch_reports_both_models_then_restores(settings, capsys):
    class PartialAdmin(FakeAdmin):
        def use_models(self, target):
            if target == LOCAL:
                self.model = LOCAL
                raise OnyxAdminError("selection update failed")
            super().use_models(target)

        def active_models(self):
            return self.model.model_name, HAIKU.model_name

    calls = []
    assert run(settings, ["S5-local"], PartialAdmin(calls), FakePipeline(calls)) == 1
    output = capsys.readouterr().out
    assert "selection update failed" in output
    assert f"text={LOCAL.model_name}" in output and f"selection={HAIKU.model_name}" in output
    assert calls == [("set", HAIKU.model_name)]


def test_restore_failure_does_not_hide_the_query_error(settings, capsys):
    class RestoreFails(FakeAdmin):
        def use_models(self, target):
            if target == HAIKU:
                raise OnyxAdminError("restore unavailable")
            super().use_models(target)

    calls = []
    with pytest.raises(OnyxAuthError, match="no access"):
        run(
            settings,
            ["S5-local"],
            RestoreFails(calls),
            FakePipeline(calls, OnyxAuthError("no access")),
        )
    assert "restore unavailable" in capsys.readouterr().err


def test_wrong_active_haiku_model_stops_before_search(settings, capsys):
    calls = []
    assert run(settings, ["S3"], FakeAdmin(calls, LOCAL), FakePipeline(calls)) == 1
    assert f"text={LOCAL.model_name}" in capsys.readouterr().out
    assert all(call[0] != "search" for call in calls)


def test_model_change_during_measurement_stops_before_publishing(settings, capsys):
    calls = []
    admin = FakeAdmin(calls)

    class ChangingPipeline(FakePipeline):
        def search(self, query, setup, top_k):
            result = super().search(query, setup, top_k)
            admin.model = LOCAL
            return result

    assert run(settings, ["S3"], admin, ChangingPipeline(calls)) == 1
    assert f"text={LOCAL.model_name}" in capsys.readouterr().out
    assert not list((settings.results_dir / "runs").glob("S3.*"))


def test_no_local_run_when_the_switch_has_no_effect(settings, capsys):
    calls = []
    admin = FakeAdmin(calls, switch_works=False)
    assert run(settings, ["S5-local"], admin, FakePipeline(calls)) == 1
    assert f"text={HAIKU.model_name}" in capsys.readouterr().out
    assert ("set", HAIKU.model_name) in calls
    assert all(call[0] != "search" for call in calls)


def test_restore_haiku_before_a_requested_haiku_row(settings):
    calls = []
    assert run(settings, ["S5-local", "S3"], FakeAdmin(calls), FakePipeline(calls), runs=1) == 0
    assert calls.index(("set", HAIKU.model_name)) < calls.index(("search", "S3", "scored"))


def test_refuses_wrong_index_before_search(settings):
    calls = []
    with pytest.raises(ValueError, match="corpus"):
        run(settings, ["S1"], FakeAdmin(calls), FakePipeline(calls, ids={"different"}))
    assert not calls


def test_report_from_two_independent_runs(settings):
    calls = []
    for setup in ("S2", "S5"):
        assert run(settings, [setup], FakeAdmin(calls), FakePipeline(calls)) == 0
    assert run_report(settings) == 0
    report = (settings.results_dir / "retrieval.md").read_text(encoding="utf-8")
    assert "| S2 | GPU | 3 runs |" in report and "| S5 | CPU | 3 runs |" in report
    assert "Hypothesis: not confirmed" in report
    manifest = json.loads((settings.results_dir / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["repo_commit"] == "revision"
    assert manifest["runs_per_setup"] == {"S2": 3, "S5": 3}
    assert set(manifest["setup_results_sha256"]) == {"S2", "S5"}
    assert manifest["report_repo_commit"]
    assert (settings.results_dir / "runs" / "query-scores.csv").is_file()


def test_report_requires_the_original_benchmark_inputs(settings):
    calls = []
    assert run(settings, ["S2"], FakeAdmin(calls), FakePipeline(calls)) == 0
    meta = settings.results_dir / "runs" / "S2.meta.json"
    contents = json.loads(meta.read_text(encoding="utf-8"))
    contents["manifest"]["questions_sha256"] = "different"
    meta.write_text(json.dumps(contents), encoding="utf-8")
    with pytest.raises(ValueError, match="benchmark inputs.*S2"):
        run_report(settings)


def test_report_identifies_missing_run_metadata(settings):
    calls = []
    assert run(settings, ["S2"], FakeAdmin(calls), FakePipeline(calls)) == 0
    (settings.results_dir / "runs" / "S2.meta.json").unlink()
    with pytest.raises(ValueError, match="metadata.*S2"):
        run_report(settings)


def test_report_rejects_stale_metadata_after_a_partial_write(settings):
    calls = []
    assert run(settings, ["S2"], FakeAdmin(calls), FakePipeline(calls)) == 0
    path = settings.results_dir / "runs" / "S2.jsonl"
    with path.open("a", encoding="utf-8") as records:
        records.write("\n")
    with pytest.raises(ValueError, match="S2"):
        run_report(settings)


def test_answer_evaluation_uses_verified_saved_retrieval(settings, monkeypatch):
    from ers.eval.answers import AnswerOutput
    from ers.eval.commands import run_answer_evaluation

    calls = []
    assert run(settings, ["S1", "S2-cpu"], FakeAdmin(calls), FakePipeline(calls), runs=1) == 0
    saved_calls = tuple(calls)

    def answer(client, question, sections):
        assert sections == [{"document_id": "a", "title": "Title", "content": "Body"}]
        return AnswerOutput(f"{question} [1]", 10, 2, "end_turn")

    monkeypatch.setattr("ers.eval.answers.generate_answer", answer)
    assert run_answer_evaluation(settings, ["S1", "S2-cpu"], object()) == 0
    assert tuple(calls) == saved_calls
    target = settings.results_dir / "answers"
    assert sorted(path.name for path in target.iterdir()) == ["S1.jsonl", "S1.meta.json"]
    rows = [
        json.loads(line) for line in (target / "S1.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["question_id"] for row in rows] == ["q", "z"]
    assert [row["document_ids"] for row in rows] == [["a"], ["a"]]
    meta = json.loads((target / "S1.meta.json").read_text(encoding="utf-8"))
    recorded = settings.results_dir / "runs" / "S1.meta.json"
    assert (
        meta["retrieval_sha256"]
        == json.loads(recorded.read_text(encoding="utf-8"))["records_sha256"]
    )
    assert meta["summary"]["answered"] == 2
    assert meta["summary"]["input_tokens"] == 20


@pytest.fixture
def saved_answers(settings, monkeypatch):
    from ers.eval.answers import AnswerOutput
    from ers.eval.commands import run_answer_evaluation

    calls = []
    assert run(settings, ["S1"], FakeAdmin(calls), FakePipeline(calls), runs=1) == 0
    monkeypatch.setattr(
        "ers.eval.answers.generate_answer",
        lambda *args: AnswerOutput("Answer [1]", 9, 3, "end_turn"),
    )
    assert run_answer_evaluation(settings, ["S1"], object()) == 0
    return settings.results_dir / "answers" / "S1.jsonl"


@pytest.fixture
def saved_scores(settings, saved_answers, monkeypatch):
    from ers.eval.commands import run_judge_evaluation
    from ers.eval.judge import JudgeSummary

    def judge(bench_dir, staged_answers, questions, output, expected_answers):
        assert (bench_dir.name, questions.name) == ("EnterpriseRAG-Bench", "questions.jsonl")
        assert staged_answers != saved_answers
        assert staged_answers.read_bytes() == saved_answers.read_bytes()
        assert expected_answers == 2
        score = {
            "completed_questions": 2,
            "average_correctness_pct": 100.0,
            "average_completeness_pct": 90.0,
            "average_recall_pct": 100.0,
            "average_invalid_extra_docs": 0.0,
            "combined_correctness_completeness_score": 90.0,
        }
        output.write_text(json.dumps({"aggregate_stats": score}), encoding="utf-8")
        return JudgeSummary(2, 100.0, 90.0, 100.0, 0.0, 90.0)

    monkeypatch.setattr("ers.eval.commands.run_judge", judge)
    assert run_judge_evaluation(settings, ["S1"]) == 0
    return settings.results_dir / "judge" / "S1.json"


def test_judge_scores_match_saved_answer_identity(saved_answers, saved_scores):
    metadata = json.loads(saved_answers.with_suffix(".meta.json").read_text(encoding="utf-8"))
    score = json.loads(saved_scores.read_text(encoding="utf-8"))
    assert score["provenance"]["answers_sha256"] == metadata["answers_sha256"]
    assert score["provenance"]["judge_model"] == "claude-sonnet-5-5"
    assert score["provenance"]["requirements_cutoff"] == "2026-12-03"
    assert score["provenance"]["parallelism"] == 4


def test_judge_rejects_changed_answers_before_starting(settings, saved_answers, monkeypatch):
    from ers.eval.commands import run_judge_evaluation

    with saved_answers.open("a", encoding="utf-8") as stream:
        stream.write("\n")

    def should_not_run(*args):
        pytest.fail("The scorer attempted to use changed answer inputs")

    monkeypatch.setattr("ers.eval.commands.run_judge", should_not_run)
    with pytest.raises(ValueError, match="Saved answers do not match"):
        run_judge_evaluation(settings, ["S1"])


def test_report_includes_judged_answers(settings, saved_scores):
    assert run_report(settings) == 0
    text = (settings.results_dir / "answers.md").read_text(encoding="utf-8")
    assert "| S1 | 2 | 100.00% | 90.00% | 100.00% | 0.00 | 90.00% | 0 | 0 | 18 | 6 |" in text
    manifest = json.loads((settings.results_dir / "run-manifest.json").read_text(encoding="utf-8"))
    evidence = manifest["answer_evaluation"]
    assert evidence["retrieval_run"] == 1
    assert evidence["artifacts"]["S1"]["judge"]["scores_sha256"]


def test_report_rejects_scores_from_another_answer_run(settings, saved_scores):
    score = json.loads(saved_scores.read_text(encoding="utf-8"))
    score["provenance"]["answers_sha256"] = "stale"
    saved_scores.write_text(json.dumps(score), encoding="utf-8")
    with pytest.raises(ValueError, match="Saved scores do not match"):
        run_report(settings)
    assert not (settings.results_dir / "answers.md").exists()


def test_report_rejects_changed_score_statistics(settings, saved_scores):
    score = json.loads(saved_scores.read_text(encoding="utf-8"))
    score["aggregate_stats"]["average_correctness_pct"] = 50.0
    saved_scores.write_text(json.dumps(score), encoding="utf-8")
    with pytest.raises(ValueError, match="Saved scores do not match"):
        run_report(settings)
    assert not (settings.results_dir / "answers.md").exists()


def test_retrieval_only_report_removes_stale_answer_table(settings, saved_scores):
    assert run_report(settings) == 0
    answer_table = settings.results_dir / "answers.md"
    assert answer_table.exists()

    saved_scores.unlink()
    assert run_report(settings) == 0
    assert not answer_table.exists()
    manifest = json.loads((settings.results_dir / "run-manifest.json").read_text(encoding="utf-8"))
    assert "answer_evaluation" not in manifest

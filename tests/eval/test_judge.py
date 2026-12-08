import json
import subprocess
from pathlib import Path

import pytest

from ers.config import MissingSettingError
from ers.eval.judge import JudgeSummary, judge_command, judge_env, read_judge_results, run_judge


def stats(count):
    return {
        "aggregate_stats": {
            "completed_questions": count,
            "average_correctness_pct": 75.0,
            "average_completeness_pct": 60.0,
            "average_recall_pct": 80.0,
            "average_invalid_extra_docs": 1.5,
            "combined_correctness_completeness_score": 52.5,
        }
    }


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "example-test-key")
    answers = tmp_path / "answers.jsonl"
    questions = tmp_path / "questions.jsonl"
    answers.write_text(
        "".join(
            json.dumps({"question_id": qid, "answer": "text", "document_ids": []}) + "\n"
            for qid in ("q1", "q2", "q3")
        ),
        encoding="utf-8",
    )
    questions.write_text(
        "".join(
            json.dumps(
                {
                    "question_id": qid,
                    "question_type": kind,
                    "expected_doc_ids": docs,
                    "question": "question",
                    "source_types": [],
                    "gold_answer": "gold",
                }
            )
            + "\n"
            for qid, kind, docs in [
                ("q1", "basic", ["d"]),
                ("q2", "basic", ["d"]),
                ("q3", "info_not_found", []),
            ]
        ),
        encoding="utf-8",
    )
    return answers, questions, tmp_path / "score.json"


def write_result(args, payload):
    Path(args[args.index("--results-file") + 1]).write_text(json.dumps(payload), encoding="utf-8")


def test_command(tmp_path, files):
    answers, questions, result = files
    assert judge_command(tmp_path, answers, questions, result) == [
        "uv",
        "run",
        "--no-project",
        "--exclude-newer",
        "2026-12-03",
        "--with-requirements",
        "requirements.txt",
        "python",
        "-m",
        "src.scripts.answer_evaluation.metrics_based_eval",
        "--answers-file",
        str(answers),
        "--questions-file",
        str(questions),
        "--results-file",
        str(result),
        "--parallelism",
        "4",
        "--no-correction",
    ]


def test_env():
    env = judge_env(
        {
            "ANTHROPIC_API_KEY": "k",
            "PATH": "p",
            "LLM_PROVIDER": "other",
            "CHEAP_LLM_MODEL_NAME": "stale",
        }
    )
    assert env["LLM_PROVIDER"] == "anthropic"
    assert env["LLM_MODEL_NAME"] == "claude-sonnet-5-5"
    assert env["LLM_API_KEY"] == "k"
    assert env["PYTHONUTF8"] == "1"
    assert env["PATH"] == "p"
    assert "CHEAP_LLM_MODEL_NAME" not in env


def test_env_without_key():
    with pytest.raises(MissingSettingError) as failure:
        judge_env({"LLM_API_KEY": "other"})
    assert failure.value.name == "ANTHROPIC_API_KEY"


def test_missing_key_prevents_child_process(files, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    def unexpected(*args, **kwargs):
        pytest.fail("The scorer started without its required key")

    with pytest.raises(MissingSettingError, match="ANTHROPIC_API_KEY"):
        run_judge(tmp_path, *files, expected_answers=3, runner=unexpected)


def test_read_results(files):
    path = files[-1]
    path.write_text(json.dumps(stats(3)), encoding="utf-8")
    assert read_judge_results(path) == JudgeSummary(3, 75.0, 60.0, 80.0, 1.5, 52.5)


def test_run_judge_uses_bench_dir(files, tmp_path):
    bench = tmp_path / "bench"
    answers, questions, final_report = files

    def runner(args, **kwargs):
        assert kwargs["cwd"] == bench
        assert kwargs["env"]["LLM_API_KEY"] == "example-test-key"
        assert kwargs["encoding"] == "utf-8"
        worker_index = args.index("python") + 1
        assert Path(args[worker_index]).name == "_judge_worker.py"
        assert args[worker_index + 1] == "src.scripts.answer_evaluation.metrics_based_eval"
        assert Path(args[args.index("--results-file") + 1]) != final_report
        payload = stats(3)
        payload["questions"] = [
            {"question_id": qid, "correctness_reasoning": "Scored"} for qid in ("q1", "q2", "q3")
        ]
        write_result(args, payload)
        return subprocess.CompletedProcess(args, 0, "", "")

    summary = run_judge(bench, answers, questions, final_report, expected_answers=3, runner=runner)
    assert summary == read_judge_results(final_report)


def test_run_judge_count_mismatch(files, tmp_path):
    def runner(args, **kwargs):
        payload = stats(2)
        payload["questions"] = [{"question_id": "q1"}, {"question_id": "q2"}]
        write_result(args, payload)
        return subprocess.CompletedProcess(args, 0, "", "")

    with pytest.raises(RuntimeError, match=r"2.*3"):
        run_judge(tmp_path, *files, expected_answers=3, runner=runner)
    assert not files[-1].exists()


def test_scored_question_ids_must_match(files, tmp_path):
    def runner(args, **kwargs):
        payload = stats(3)
        payload["questions"] = [{"question_id": qid} for qid in ("q1", "q2", "q2")]
        write_result(args, payload)
        return subprocess.CompletedProcess(args, 0, "", "")

    with pytest.raises(RuntimeError, match="question IDs"):
        run_judge(tmp_path, *files, expected_answers=3, runner=runner)


def test_run_judge_nonzero_exit_keeps_preceding_result(files, tmp_path):
    final_report = files[-1]
    final_report.write_text("old report", encoding="utf-8")

    def runner(args, **kwargs):
        return subprocess.CompletedProcess(args, 1, "", "scorer failed with example-test-key")

    with pytest.raises(RuntimeError, match="scorer failed") as error:
        run_judge(tmp_path, *files, expected_answers=3, runner=runner)
    assert "example-test-key" not in str(error.value)
    assert final_report.read_text(encoding="utf-8") == "old report"


def test_explicit_empty_answers_remain_in_the_judged_denominator(files, tmp_path):
    answers, _, report = files
    original = "".join(
        json.dumps({"question_id": qid, "answer": answer, "document_ids": []}) + "\n"
        for qid, answer in (("q1", "text"), ("q2", ""), ("q3", ""))
    )
    answers.write_text(original, encoding="utf-8")

    def runner(args, **kwargs):
        payload = stats(1)
        payload["aggregate_stats"]["skipped_rows"] = 2
        payload["questions"] = [
            {
                "question_id": "q1",
                "question_type": "basic",
                "answer_correct": True,
                "correctness_reasoning": "Scored",
                "completeness_pct": 60.0,
                "document_recall_pct": 100.0,
                "invalid_extra_docs": 2,
            }
        ]
        write_result(args, payload)
        return subprocess.CompletedProcess(args, 0, "", "")

    summary = run_judge(tmp_path, *files, expected_answers=3, runner=runner)
    assert summary == JudgeSummary(3, 33.33, 20.0, 50.0, 1.0, 20.0)
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["unanswered_question_ids"] == ["q2", "q3"]
    assert payload["questions"][1]["document_recall_pct"] == 0.0
    assert payload["questions"][2]["document_recall_pct"] is None
    assert answers.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("has_gold", [True, False])
def test_correctness_evidence_required_when_gold_answer_exists(files, tmp_path, has_gold):
    if not has_gold:
        questions = [json.loads(line) for line in files[1].read_text(encoding="utf-8").splitlines()]
        questions[1]["gold_answer"] = ""
        files[1].write_text(
            "".join(json.dumps(question) + "\n" for question in questions), encoding="utf-8"
        )

    def runner(args, **kwargs):
        payload = stats(3)
        payload["questions"] = [
            {"question_id": "q1", "correctness_reasoning": "Scored"},
            {"question_id": "q2", "correctness_reasoning": ""},
            {"question_id": "q3", "correctness_reasoning": "Scored"},
        ]
        write_result(args, payload)
        return subprocess.CompletedProcess(args, 0, "", "")

    if has_gold:
        with pytest.raises(RuntimeError, match="omitted correctness evidence for 1 of 3 answers"):
            run_judge(tmp_path, *files, expected_answers=3, runner=runner)
        assert not files[-1].exists()
    else:
        assert run_judge(tmp_path, *files, expected_answers=3, runner=runner).questions == 3


def test_run_judge_reports_unwritten_rows(files, tmp_path):
    def runner(args, **kwargs):
        payload = stats(3)
        payload["questions"] = [{"question_id": "q1"}, {"question_id": "q2"}]
        write_result(args, payload)
        return subprocess.CompletedProcess(args, 0, "", "")

    with pytest.raises(RuntimeError, match="2 question rows.*3 expected answers"):
        run_judge(tmp_path, *files, expected_answers=3, runner=runner)
    assert not files[-1].exists()

import json

import pytest

from ers.config import MissingSettingError
from ers.eval.judge import judge_command, judge_env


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

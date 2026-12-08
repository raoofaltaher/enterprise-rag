import json
import math
import os
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ers.config import MissingSettingError

JUDGE_MODEL = "claude-sonnet-5-5"
JUDGE_REQUIREMENTS_CUTOFF = "2026-12-03"
JUDGE_PARALLELISM = 4


class JudgeError(RuntimeError):
    pass


@dataclass(frozen=True)
class JudgeSummary:
    questions: int
    correctness: float
    completeness: float
    document_recall: float
    invalid_extra_documents: float
    overall: float


def judge_command(
    bench_dir: Path, answers_file: Path, questions_file: Path, results_file: Path
) -> list[str]:
    return [
        "uv",
        "run",
        "--no-project",
        "--exclude-newer",
        JUDGE_REQUIREMENTS_CUTOFF,
        "--with-requirements",
        "requirements.txt",
        "python",
        "-m",
        "src.scripts.answer_evaluation.metrics_based_eval",
        "--answers-file",
        str(answers_file.resolve()),
        "--questions-file",
        str(questions_file.resolve()),
        "--results-file",
        str(results_file.resolve()),
        "--parallelism",
        str(JUDGE_PARALLELISM),
        "--no-correction",
    ]


def judge_env(base_env: Mapping[str, str]) -> dict[str, str]:
    key = base_env.get("ANTHROPIC_API_KEY")
    if not key:
        raise MissingSettingError("ANTHROPIC_API_KEY")
    env = dict(base_env)
    env.pop("CHEAP_LLM_MODEL_NAME", None)
    env.update(
        LLM_PROVIDER="anthropic", LLM_MODEL_NAME=JUDGE_MODEL, LLM_API_KEY=key, PYTHONUTF8="1"
    )
    return env


def _judge_summary(report: dict) -> JudgeSummary:
    try:
        stats = report["aggregate_stats"]
        count = stats["completed_questions"]
        percentages = (
            stats["average_correctness_pct"],
            stats["average_completeness_pct"],
            stats["average_recall_pct"],
            stats["combined_correctness_completeness_score"],
        )
        extras = stats["average_invalid_extra_docs"]
        if (
            type(count) is not int
            or count < 0
            or not all(0 <= value <= 100 for value in percentages)
            or not math.isfinite(extras)
            or extras < 0
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise JudgeError("The scorer returned invalid aggregate statistics") from None
    correctness, completeness, recall, overall = percentages
    return JudgeSummary(count, correctness, completeness, recall, extras, overall)


def read_judge_results(path: Path) -> JudgeSummary:
    return _judge_summary(json.loads(path.read_text(encoding="utf-8")))


def run_judge(
    bench_dir: Path,
    answers_file: Path,
    questions_file: Path,
    results_file: Path,
    expected_answers: int,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> JudgeSummary:
    env = judge_env(os.environ)
    with answers_file.open(encoding="utf-8") as source:
        answers = [json.loads(line) for line in source if line.strip()]
    question_ids = {row["question_id"] for row in answers}
    if len(answers) != expected_answers or len(question_ids) != expected_answers:
        raise JudgeError(f"The answer file must contain {expected_answers} distinct question IDs")
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=results_file.parent) as directory:
        staged = Path(directory) / results_file.name
        result = runner(
            judge_command(bench_dir, answers_file, questions_file, staged),
            cwd=bench_dir,
            env=env,
            capture_output=True,
            encoding="utf-8",
        )
        if result.returncode != 0:
            details = (result.stderr or result.stdout or "").strip()
            details = details.replace(env["LLM_API_KEY"], "[redacted]")
            raise JudgeError(f"Scorer exited with status {result.returncode}. {details[-2000:]}")

        report = json.loads(staged.read_text(encoding="utf-8"))
        summary = _judge_summary(report)
        scored_ids = {row["question_id"] for row in report.get("questions", [])}
        if summary.questions != expected_answers:
            raise JudgeError(
                f"Scorer returned {summary.questions} results for {expected_answers} answers"
            )
        if scored_ids != question_ids or len(report["questions"]) != expected_answers:
            raise JudgeError("Scorer results do not match the answer question IDs")
        staged.replace(results_file)
    return summary

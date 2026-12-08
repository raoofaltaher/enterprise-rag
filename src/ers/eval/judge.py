import json
import math
import os
import subprocess
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from ers._files import write_text_atomically
from ers.bench.dataset import BenchQuestion, read_questions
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


def _metrics(rows: Sequence[dict]) -> dict[str, float | int]:
    document_scores = [row for row in rows if row["document_recall_pct"] is not None]
    return {
        "count": len(rows),
        "average_correctness_pct": round(fmean(row["answer_correct"] for row in rows) * 100, 2),
        "average_completeness_pct": round(fmean(row["completeness_pct"] for row in rows), 2),
        "average_recall_pct": (
            round(fmean(row["document_recall_pct"] for row in document_scores), 2)
            if document_scores
            else 0.0
        ),
        "average_invalid_extra_docs": (
            round(fmean(row["invalid_extra_docs"] for row in document_scores), 2)
            if document_scores
            else 0.0
        ),
        "combined_correctness_completeness_score": round(
            fmean(row["completeness_pct"] if row["answer_correct"] else 0 for row in rows), 2
        ),
    }


def _include_unanswered(
    report: dict, unanswered: set[str], questions: Mapping[str, BenchQuestion]
) -> None:
    if not unanswered <= questions.keys():
        raise JudgeError("An unanswered question is missing from the benchmark data")
    for question_id in sorted(unanswered):
        question = questions[question_id]
        has_documents = bool(question.expected_doc_ids)
        report["questions"].append(
            {
                "question_id": question_id,
                "question_type": question.question_type,
                "corrected": False,
                "answer_correct": False,
                "correctness_reasoning": "",
                "completeness_pct": 0.0,
                "document_recall_pct": 0.0 if has_documents else None,
                "invalid_extra_docs": 0 if has_documents else None,
            }
        )
    rows = report["questions"]
    rows.sort(key=lambda row: row["question_id"])
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_type"]].append(row)
    totals = _metrics(rows)
    count = totals.pop("count")
    report["aggregate_stats"].update(totals, completed_questions=count, total_questions=count)
    report["question_type_stats"] = {kind: _metrics(group) for kind, group in groups.items()}
    report["unanswered_question_ids"] = sorted(unanswered)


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
    unanswered = {
        row["question_id"] for row in answers if not row["answer"] and not row["document_ids"]
    }

    results_file.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=results_file.parent) as directory:
        staged = Path(directory) / results_file.name
        command = judge_command(bench_dir, answers_file, questions_file, staged)
        command[command.index("-m")] = str(Path(__file__).with_name("_judge_worker.py").resolve())
        result = runner(
            command,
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
        rows = report.get("questions", [])
        if len(rows) != summary.questions:
            raise JudgeError(
                f"Scorer wrote {len(rows)} question rows for {expected_answers} expected answers. "
                f"It reported {summary.questions} completed scores."
            )
        scored_ids = {row["question_id"] for row in rows}
        questions = {question.question_id: question for question in read_questions(questions_file)}
        if summary.questions != expected_answers:
            if (
                summary.questions != expected_answers - len(unanswered)
                or scored_ids != question_ids - unanswered
                or report["aggregate_stats"].get("skipped_rows") != len(unanswered)
            ):
                raise JudgeError(
                    f"Scorer returned {summary.questions} results for {expected_answers} answers"
                )
            _include_unanswered(report, unanswered, questions)
            write_text_atomically(staged, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            summary = _judge_summary(report)
        rows = report.get("questions", [])
        if len(rows) != expected_answers or {row["question_id"] for row in rows} != question_ids:
            raise JudgeError("Scorer results do not match the answer question IDs")
        missing = sum(
            row["question_id"] not in unanswered
            and bool(questions[row["question_id"]].gold_answer)
            and not (row.get("correctness_reasoning") or "").strip()
            for row in rows
        )
        if missing:
            raise JudgeError(
                f"The scorer omitted correctness evidence for {missing} of {expected_answers} answers"
            )
        staged.replace(results_file)
    return summary

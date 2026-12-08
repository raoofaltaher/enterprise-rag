from collections.abc import Mapping
from pathlib import Path

from ers.config import MissingSettingError

JUDGE_MODEL = "claude-sonnet-5-5"
JUDGE_REQUIREMENTS_CUTOFF = "2026-12-03"
JUDGE_PARALLELISM = 4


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

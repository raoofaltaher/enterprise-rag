import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Self

from ers._files import write_text_atomically
from ers.bench.dataset import BenchQuestion
from ers.onyx_admin import HAIKU_MODEL
from ers.onyx_client import OnyxAuthError, OnyxError
from ers.pipeline import Pipeline, SearchResult
from ers.setups import OnyxLlm, Reranker, Setup

TOP_K = 10


@dataclass(frozen=True)
class QueryRecord:
    setup: str
    run: int
    question_id: str
    document_ids: list[str]
    top_sections: list[dict[str, str]]
    reranked: bool
    selection_failed: bool
    message: str | None
    error: str | None
    failed: bool
    timings_ms: dict[str, float]
    attempts: int = 1

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_json(cls, line: str) -> Self:
        return cls(**json.loads(line))


class WrongModelError(Exception):
    pass


def require_expected_llm(
    setup: Setup, active_default: str, active_selection: str, local_model: str
) -> None:
    if setup.onyx_llm is OnyxLlm.NONE:
        return
    expected = local_model if setup.onyx_llm is OnyxLlm.LOCAL else HAIKU_MODEL
    if (active_default, active_selection) != (expected, expected):
        raise WrongModelError(
            f"{setup.name} requires {expected}. "
            f"Onyx models are text={active_default}, selection={active_selection}."
        )


def _search(pipeline: Pipeline, setup: Setup, query: str) -> tuple[SearchResult | OnyxError, int]:
    started = perf_counter()
    retry_ms = 0.0
    last_error: OnyxError
    for attempt in (1, 2):
        try:
            result = pipeline.search(query, setup, TOP_K)
        except OnyxAuthError:
            raise
        except OnyxError as error:
            last_error = error
            if attempt == 1:
                retry_ms = (perf_counter() - started) * 1000
            continue
        if attempt == 2:
            timings = dict(result.timings_ms)
            timings["onyx"] += retry_ms
            timings["total"] += retry_ms
            result = replace(result, timings_ms=timings)
        return result, attempt
    return last_error, 2


def _record(
    setup: Setup, run: int, question_id: str, outcome: SearchResult | OnyxError, attempts: int
) -> QueryRecord:
    if isinstance(outcome, OnyxError):
        return QueryRecord(
            setup.name,
            run,
            question_id,
            [],
            [],
            False,
            False,
            None,
            str(outcome),
            True,
            {},
            attempts,
        )

    sections = (
        [
            {"document_id": row.document_id, "title": row.title, "content": row.content}
            for row in outcome.sections[:TOP_K]
        ]
        if run == 1
        else []
    )
    reranker_failed = (
        setup.reranker is not Reranker.NONE
        and not outcome.reranked
        and not outcome.selection_failed
        and (bool(outcome.sections) or outcome.message is not None)
    )
    return QueryRecord(
        setup=setup.name,
        run=run,
        question_id=question_id,
        document_ids=list(outcome.document_ids),
        top_sections=sections,
        reranked=outcome.reranked,
        selection_failed=outcome.selection_failed,
        message=outcome.message,
        error=None,
        failed=reranker_failed,
        timings_ms=dict(outcome.timings_ms),
        attempts=attempts,
    )


def run_setup(
    pipeline: Pipeline,
    setup: Setup,
    questions: Sequence[BenchQuestion],
    runs: int | None = None,
    *,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[QueryRecord]:
    run_count = setup.runs if runs is None else runs
    if run_count < 1:
        raise ValueError("The run count must be positive")
    for question in questions[: setup.warmup]:
        _search(pipeline, setup, question.question)

    records = []
    total = run_count * len(questions)
    for run in range(1, run_count + 1):
        for question in questions:
            outcome, attempts = _search(pipeline, setup, question.question)
            records.append(_record(setup, run, question.question_id, outcome, attempts))
            if on_progress is not None:
                on_progress(len(records), total)
    return records


def write_records(path: Path, records: Sequence[QueryRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomically(path, "".join(f"{record.to_json()}\n" for record in records))


def read_records(path: Path) -> list[QueryRecord]:
    with path.open(encoding="utf-8") as source:
        return [QueryRecord.from_json(line) for line in source if line.strip()]

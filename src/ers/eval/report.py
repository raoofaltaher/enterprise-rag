import csv
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from io import StringIO
from pathlib import Path
from statistics import fmean

from ers._files import write_text_atomically
from ers.eval.answers import ANSWER_MODEL, AnswerRunSummary
from ers.eval.judge import JUDGE_MODEL, JudgeSummary
from ers.eval.resources import ResourceSummary
from ers.eval.retrieval import Verdict, hypothesis_verdict, ndcg_at_k, percentile, recall_at_k
from ers.eval.runner import QueryRecord
from ers.setups import OnyxLlm, Reranker, Setup


@dataclass(frozen=True)
class SetupSummary:
    setup: str
    uses_gpu: bool
    recall_mean: float | None
    recall_min: float | None
    recall_max: float | None
    ndcg_mean: float | None
    ndcg_min: float | None
    ndcg_max: float | None
    p50_total_ms: float | None
    p95_total_ms: float | None
    p50_onyx_ms: float | None
    p50_rerank_ms: float | None
    p50_overhead_ms: float | None
    llm_calls: int
    failed: int
    selection_failed: int
    questions: int
    runs: int = 0
    attempted: int = 0
    scored: int = 0
    scored_failed: int = 0
    unscored_failed: int = 0
    questions_without_scores: int = 0
    retried: int = 0


def _mean_and_range(values: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    return fmean(values), min(values), max(values)


def summarize_setup(
    setup: Setup, records: Sequence[QueryRecord], expected: Mapping[str, set[str]]
) -> SetupSummary:
    successful = [record for record in records if not record.failed]
    recall: dict[int, list[float]] = defaultdict(list)
    ndcg: dict[int, list[float]] = defaultdict(list)
    scored_questions = set()
    for record in successful:
        relevant = expected.get(record.question_id)
        if relevant:
            scored_questions.add(record.question_id)
            recall[record.run].append(recall_at_k(record.document_ids, relevant))
            ndcg[record.run].append(ndcg_at_k(record.document_ids, relevant))

    recall_mean, recall_min, recall_max = _mean_and_range([fmean(run) for run in recall.values()])
    ndcg_mean, ndcg_min, ndcg_max = _mean_and_range([fmean(run) for run in ndcg.values()])
    timings = [record.timings_ms for record in successful if record.timings_ms]
    totals = [timing["total"] for timing in timings]
    overhead = [timing["total"] - timing["onyx"] - timing["rerank"] for timing in timings]
    failed = len(records) - len(successful)
    scored_failed = sum(record.failed and record.question_id in expected for record in records)

    return SetupSummary(
        setup=setup.name,
        uses_gpu=setup.reranker is Reranker.GPU or setup.onyx_llm is OnyxLlm.LOCAL,
        recall_mean=recall_mean,
        recall_min=recall_min,
        recall_max=recall_max,
        ndcg_mean=ndcg_mean,
        ndcg_min=ndcg_min,
        ndcg_max=ndcg_max,
        p50_total_ms=percentile(totals, 50),
        p95_total_ms=percentile(totals, 95),
        p50_onyx_ms=percentile([timing["onyx"] for timing in timings], 50),
        p50_rerank_ms=percentile([timing["rerank"] for timing in timings], 50),
        p50_overhead_ms=percentile(overhead, 50),
        llm_calls=setup.onyx_llm_calls,
        failed=failed,
        selection_failed=sum(record.selection_failed for record in records),
        questions=len(expected),
        runs=len({record.run for record in records}),
        attempted=len(records),
        scored=sum(len(run) for run in ndcg.values()),
        scored_failed=scored_failed,
        unscored_failed=failed - scored_failed,
        questions_without_scores=len(expected) - len(scored_questions),
        retried=sum(record.attempts > 1 for record in records),
    )


def _per_question_ndcg(
    records: Sequence[QueryRecord], expected: Mapping[str, set[str]]
) -> dict[str, float]:
    samples: dict[str, list[float]] = defaultdict(list)
    for record in records:
        relevant = expected.get(record.question_id)
        if relevant and not record.failed:
            samples[record.question_id].append(ndcg_at_k(record.document_ids, relevant))
    return {question: fmean(scores) for question, scores in samples.items()}


def verdict_from_records(
    records: Mapping[str, Sequence[QueryRecord]],
    summaries: Mapping[str, SetupSummary],
    expected: Mapping[str, set[str]],
) -> Verdict:
    if "S2" not in summaries or "S5" not in summaries:
        return Verdict(
            False, math.nan, math.nan, math.nan, math.nan, ["S2 and S5 results are required"]
        )

    s2_by_question = _per_question_ndcg(records["S2"], expected)
    s5_by_question = _per_question_ndcg(records["S5"], expected)
    shared = sorted(s2_by_question.keys() & s5_by_question.keys())
    s2, s5 = summaries["S2"], summaries["S5"]
    return hypothesis_verdict(
        [s2_by_question[q] for q in shared],
        [s5_by_question[q] for q in shared],
        s2.p50_total_ms if s2.p50_total_ms is not None else math.nan,
        s5.p50_total_ms if s5.p50_total_ms is not None else math.nan,
        ndcg_means=(s2.ndcg_mean, s5.ndcg_mean),
    )


def _number(value: float | None, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if value is not None and math.isfinite(value) else "n/a"


def _quality(mean: float | None, low: float | None, high: float | None) -> str:
    if mean is None:
        return "n/a"
    return f"{_number(mean)} [{_number(low)}–{_number(high)}]"


def render_retrieval_markdown(
    summaries: Sequence[SetupSummary],
    resources: Mapping[str, Mapping[str, ResourceSummary]],
    verdict: Verdict,
    manifest: Mapping[str, object],
) -> str:
    lines = [
        "# Retrieval evaluation",
        "",
        (
            f"EnterpriseRAG-Bench slice with {manifest.get('corpus_size', 'n/a')} documents "
            f"and {manifest.get('retrieval_questions', 'n/a')} retrieval questions."
        ),
        "",
        (
            "Quality uses the mean and range of the completed runs. Latency uses successful attempts. "
            "Failure counts include the extra questions reserved for the answer evaluation."
        ),
        "",
        "## Retrieval results",
        "",
        (
            "| Setup | Hardware | Runs | Recall@10 | nDCG@10 | p50 total (ms) | p95 total (ms) | "
            "p50 Onyx (ms) | p50 rerank (ms) | p50 overhead (ms) | LLM calls/query | "
            "Attempts | Failed | Selection failed |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        hardware = "GPU" if summary.uses_gpu else "CPU"
        if summary.setup == "S2-cpu":
            hardware = "CPU (+4 vCPU / 4 GB for the reranker)"
        runs = f"{summary.runs} {'run' if summary.runs == 1 else 'runs'}"
        recall = _quality(summary.recall_mean, summary.recall_min, summary.recall_max)
        ndcg = _quality(summary.ndcg_mean, summary.ndcg_min, summary.ndcg_max)
        latency = (
            summary.p50_total_ms,
            summary.p95_total_ms,
            summary.p50_onyx_ms,
            summary.p50_rerank_ms,
            summary.p50_overhead_ms,
        )
        timings = " | ".join(_number(value, 2) for value in latency)
        lines.append(
            f"| {summary.setup} | {hardware} | {runs} | {recall} | {ndcg} | {timings} | "
            f"{summary.llm_calls} | {summary.attempted} | {summary.failed} | {summary.selection_failed} |"
        )

    lines.extend(
        [
            "",
            "## Scoring coverage",
            "",
            (
                "| Setup | Scored | Scored failures | Answer-only failures | "
                "Questions without scores | Retried queries |"
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        lines.append(
            f"| {summary.setup} | {summary.scored} | {summary.scored_failed} | "
            f"{summary.unscored_failed} | {summary.questions_without_scores} | {summary.retried} |"
        )

    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"Hypothesis: {'confirmed' if verdict.confirmed else 'not confirmed'}",
            "",
            (
                f"S2/S5 nDCG ratio {_number(verdict.ndcg_ratio)}. The paired 95% interval for "
                f"S2 minus S5 nDCG is [{_number(verdict.ci_low)}, {_number(verdict.ci_high)}] "
                f"using {verdict.paired_questions} of {manifest.get('retrieval_questions', 'n/a')} "
                f"retrieval questions. The S2/S5 p50 latency ratio is {_number(verdict.latency_ratio)}."
            ),
        ]
    )
    if verdict.reasons:
        lines.extend(["", *(f"- {reason}." for reason in verdict.reasons)])
    lines.extend(
        [
            "",
            "## Container resources",
            "",
            "| Setup | Container | Peak memory (MiB) | Mean CPU | Samples |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        for name, resource in sorted(resources.get(summary.setup, {}).items()):
            lines.append(
                f"| {summary.setup} | {name} | {resource.peak_mem_bytes / 1024**2:.1f} | "
                f"{resource.mean_cpu_percent:.1f}% | {resource.samples} |"
            )
    return "\n".join(lines) + "\n"


def render_answers_markdown(
    rows: Sequence[tuple[AnswerRunSummary, JudgeSummary]], manifest: Mapping[str, object]
) -> str:
    corpus = f"{int(manifest['corpus_size']):,}"
    lines = [
        "# Answer evaluation",
        "",
        (
            f"{ANSWER_MODEL} generates answers from the top 10 sections of retrieval run 1. "
            f"Each setup receives one answer pass and one judge pass with {JUDGE_MODEL}."
        ),
        "",
        (
            f"These scores use a {corpus}-document corpus. The public leaderboard uses GPT-5.4 "
            "and the full corpus, which prevents a direct score comparison."
        ),
        "",
        (
            "Empty failed and refused answers receive zero credit. Answer cost uses "
            "$0.10 per million input tokens and $0.50 per million output tokens."
        ),
        "",
        (
            "| Setup | Questions | Correctness | Completeness | Document recall | Invalid extra docs | "
            "Overall | Refused | Failed | Answer tokens in | Answer tokens out | Answer cost (USD) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for answer, judge in rows:
        cost = (answer.input_tokens * 0.10 + answer.output_tokens * 0.50) / 1_000_000
        lines.append(
            f"| {answer.setup} | {judge.questions} | {judge.correctness:.2f}% | "
            f"{judge.completeness:.2f}% | {judge.document_recall:.2f}% | "
            f"{judge.invalid_extra_documents:.2f} | {judge.overall:.2f}% | "
            f"{answer.refused} | {answer.failed} | {answer.input_tokens} | "
            f"{answer.output_tokens} | ${cost:.4f} |"
        )
    return "\n".join(lines) + "\n"


def write_setups_csv(path: Path, summaries: Sequence[SetupSummary]) -> None:
    buffer = StringIO(newline="")
    writer = csv.DictWriter(
        buffer, [field.name for field in fields(SetupSummary)], lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(asdict(summary) for summary in summaries)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomically(path, buffer.getvalue())


def write_query_scores(
    path: Path, records: Mapping[str, Sequence[QueryRecord]], expected: Mapping[str, set[str]]
) -> None:
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("setup", "run", "question_id", "recall_at_10", "ndcg_at_10", "failed"))
    for setup, rows in records.items():
        for record in rows:
            relevant = expected.get(record.question_id)
            scores = (
                (
                    recall_at_k(record.document_ids, relevant),
                    ndcg_at_k(record.document_ids, relevant),
                )
                if relevant and not record.failed
                else (None, None)
            )
            writer.writerow((setup, record.run, record.question_id, *scores, record.failed))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomically(path, buffer.getvalue())


def write_manifest(path: Path, manifest: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomically(
        path, json.dumps(dict(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )

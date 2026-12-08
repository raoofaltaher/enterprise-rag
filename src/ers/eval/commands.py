import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from anthropic import Anthropic

from ers._files import write_text_atomically
from ers.bench.dataset import (
    BENCH_COMMIT,
    BENCH_DATASET_REVISION,
    BENCH_DIR,
    CORPUS_FILE,
    CORPUS_SEED,
    CORPUS_SIZE,
    SLICE_SOURCES,
    BenchQuestion,
    answer_questions,
    build_corpus,
    doc_ids_by_source,
    fetch_bench_files,
    read_corpus_ids,
    read_questions,
    retrieval_questions,
    verify_bench_code,
)
from ers.config import Settings
from ers.eval.answers import ANSWER_MODEL, ANSWER_SYSTEM_PROMPT, AnswerRunSummary, run_answers
from ers.eval.judge import (
    JUDGE_MODEL,
    JUDGE_PARALLELISM,
    JUDGE_REQUIREMENTS_CUTOFF,
    JudgeSummary,
    _judge_summary,
    run_judge,
)
from ers.eval.report import (
    render_answers_markdown,
    render_retrieval_markdown,
    summarize_setup,
    verdict_from_records,
    write_manifest,
    write_query_scores,
    write_setups_csv,
)
from ers.eval.resources import (
    ContainerState,
    ResourceSampler,
    ResourceSummary,
    container_states,
    docker_stats_lines,
    oom_killed_containers,
)
from ers.eval.runner import (
    QueryRecord,
    WrongModelError,
    require_expected_llm,
    run_setup,
    write_records,
)
from ers.onyx_admin import HAIKU, LOCAL, LOCAL_MODEL, OnyxAdmin, OnyxAdminError
from ers.pipeline import Pipeline
from ers.setups import SETUPS, OnyxLlm, Reranker, Setup, get_setup
from ers.stack import load_compose

PROJECT = "enterprise-rag-showcase"


def _container(service: str) -> str:
    return f"{PROJECT}-{service}-1"


@dataclass(frozen=True)
class EvaluationQuestions:
    retrieval: list[BenchQuestion]
    for_answers: list[BenchQuestion]
    corpus_ids: frozenset[str]

    def for_setup(self, setup: Setup) -> list[BenchQuestion]:
        return self.for_answers if setup.answer_run else self.retrieval


def load_evaluation_questions(settings: Settings) -> EvaluationQuestions:
    verify_bench_code(BENCH_DIR)
    questions = read_questions(BENCH_DIR / "questions.jsonl")
    if len({question.question_id for question in questions}) != len(questions):
        raise ValueError("The benchmark contains duplicate question IDs")
    by_source = doc_ids_by_source(fetch_bench_files(settings.data_dir))
    slice_ids = set().union(*(by_source[source] for source in SLICE_SOURCES))
    retrieval = retrieval_questions(questions, slice_ids, SLICE_SOURCES)
    required = {doc_id for question in retrieval for doc_id in question.expected_doc_ids}
    corpus = read_corpus_ids(CORPUS_FILE)
    if not retrieval or corpus != build_corpus(slice_ids, required, CORPUS_SIZE, CORPUS_SEED):
        raise ValueError(
            "The manifest does not match the registered benchmark corpus. Run ers corpus."
        )
    return EvaluationQuestions(retrieval, answer_questions(questions, retrieval), frozenset(corpus))


def _compose_services() -> dict:
    return load_compose(Path("compose.yaml"))["services"]


def _benchmark_provenance(evaluation: EvaluationQuestions) -> dict:
    corpus = "\n".join(sorted(evaluation.corpus_ids))
    questions = json.dumps(
        [asdict(question) for question in evaluation.for_answers], sort_keys=True
    )
    return {
        "bench_commit": BENCH_COMMIT,
        "dataset_revision": BENCH_DATASET_REVISION,
        "slice_sources": list(SLICE_SOURCES),
        "corpus_size": len(evaluation.corpus_ids),
        "corpus_seed": CORPUS_SEED,
        "corpus_sha256": hashlib.sha256(corpus.encode("utf-8")).hexdigest(),
        "questions_sha256": hashlib.sha256(questions.encode("utf-8")).hexdigest(),
        "retrieval_questions": len(evaluation.retrieval),
        "answer_questions": len(evaluation.for_answers),
    }


def _git_revision() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, encoding="utf-8", timeout=10
    ).stdout.strip()


def collect_run_metadata(
    evaluation: EvaluationQuestions, setups: Sequence[Setup], *, repo_commit: str | None = None
) -> dict:
    rerankers = sorted(
        {setup.reranker.value for setup in setups if setup.reranker is not Reranker.NONE}
    )
    names = [_container("api_server"), *(_container(f"tei-{kind}") for kind in rerankers)]
    rendered = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            '{"image":{{json .Config.Image}},"cmd":{{json .Config.Cmd}}}',
            *names,
        ],
        check=True,
        capture_output=True,
        encoding="utf-8",
        timeout=20,
    ).stdout
    onyx, *tei = [json.loads(line) for line in rendered.splitlines()]
    onyx_image = onyx["image"]
    commit = repo_commit or _git_revision()
    command = _compose_services()["tei-gpu"]["command"]
    revision = command[command.index("--revision") + 1]
    tei_images = {}
    for device, container in zip(rerankers, tei, strict=True):
        args = container["cmd"]
        try:
            active_revision = args[args.index("--revision") + 1]
        except (AttributeError, IndexError, ValueError):
            raise ValueError(f"TEI {device} does not report a pinned reranker revision") from None
        if active_revision != revision:
            raise ValueError(f"TEI {device} uses {active_revision}, expected {revision}")
        tei_images[device] = container["image"]
    return {
        "onyx_tag": onyx_image.split("@", 1)[0].rsplit(":", 1)[-1],
        "onyx_image": onyx_image,
        "tei_images": tei_images,
        "reranker_revision": revision,
        **_benchmark_provenance(evaluation),
        "onyx_llm": HAIKU.model_name,
        "local_model": LOCAL_MODEL,
        "run_date": datetime.now(UTC).date().isoformat(),
        "repo_commit": commit,
    }


def _write_setup(
    path: Path,
    records: Sequence[QueryRecord],
    resources: dict[str, ResourceSummary],
    manifest: dict,
) -> None:
    write_records(path, records)
    write_manifest(
        path.with_suffix(".meta.json"),
        {
            "records_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "resources": {
                name: asdict(summary)
                for name, summary in resources.items()
                if name.startswith(f"{PROJECT}-")
            },
            "manifest": manifest,
        },
    )


def _switch_to_local(admin: OnyxAdmin) -> None:
    try:
        admin.use_models(LOCAL)
    except OnyxAdminError as error:
        try:
            text_model, selection_model = admin.active_models()
            observed = f"Onyx models are text={text_model}, selection={selection_model}."
        except OnyxAdminError:
            observed = "Could not read the active Onyx models."
        raise WrongModelError(f"Switch to {LOCAL_MODEL} failed. {error}. {observed}") from None


def _restore_haiku(admin: OnyxAdmin) -> None:
    admin.use_models(HAIKU)
    text_model, selection_model = admin.active_models()
    if (text_model, selection_model) != (HAIKU.model_name, HAIKU.model_name):
        raise WrongModelError(
            f"Haiku restore did not take effect. "
            f"Onyx models are text={text_model}, selection={selection_model}."
        )


def _required_containers(setup: Setup, onyx_containers: Sequence[str]) -> list[str]:
    required = list(onyx_containers)
    if setup.reranker is not Reranker.NONE:
        required.append(_container(f"tei-{setup.reranker.value}"))
    if setup.onyx_llm is OnyxLlm.LOCAL:
        required.append(_container("llama-server"))
    return required


def _announce_progress(setup: Setup, completed: int, total: int) -> None:
    if setup.reranker is Reranker.CPU or completed == total or completed % 25 == 0:
        print(f"{setup.name}: {completed}/{total} measured queries", flush=True)


def run_retrieval(
    settings: Settings,
    setup_names: Sequence[str],
    runs: int | None,
    admin: OnyxAdmin,
    pipeline: Pipeline,
    sampler_factory: Callable[[], ResourceSampler] | None = None,
    oom_check: Callable[[Sequence[str]], list[str]] = oom_killed_containers,
    *,
    state_reader: Callable[[Sequence[str]], dict[str, ContainerState]] = container_states,
) -> int:
    setups = [get_setup(name) for name in setup_names]
    if not setups or len(set(setup_names)) != len(setup_names) or (runs is not None and runs < 1):
        raise ValueError("Select distinct setups and a positive run count")
    evaluation = load_evaluation_questions(settings)
    current = pipeline.onyx.list_ingested_ids()
    if current != evaluation.corpus_ids:
        raise ValueError(
            f"Onyx does not match the benchmark corpus. "
            f"{len(evaluation.corpus_ids - current)} missing, {len(current - evaluation.corpus_ids)} extra."
        )
    containers = [
        _container(name)
        for name, config in _compose_services().items()
        if not config.get("profiles")
    ]
    local_active = False
    repo_commit = None
    try:
        try:
            for setup in setups:
                if setup.onyx_llm is OnyxLlm.LOCAL and not local_active:
                    local_active = True
                    _switch_to_local(admin)
                if setup.onyx_llm is OnyxLlm.HAIKU and local_active:
                    _restore_haiku(admin)
                    local_active = False
                if setup.onyx_llm is not OnyxLlm.NONE:
                    require_expected_llm(setup, *admin.active_models(), LOCAL_MODEL)

                manifest = collect_run_metadata(evaluation, [setup], repo_commit=repo_commit)
                repo_commit = manifest["repo_commit"]
                required = _required_containers(setup, containers)
                before = state_reader(required)
                unavailable = [
                    name for name in required if not before[name].running or before[name].oom_killed
                ]
                if unavailable:
                    print(
                        f"Required containers are unavailable: {', '.join(unavailable)}", flush=True
                    )
                    return 1

                questions = evaluation.for_setup(setup)
                run_count = setup.runs if runs is None else runs
                print(
                    f"{setup.name}: {len(questions)} questions, {run_count} measured runs",
                    flush=True,
                )
                sampler_context = (
                    ResourceSampler(read_lines=partial(docker_stats_lines, required))
                    if sampler_factory is None
                    else sampler_factory()
                )
                with sampler_context as sampler:
                    records = run_setup(
                        pipeline,
                        setup,
                        questions,
                        runs=runs,
                        on_progress=partial(_announce_progress, setup),
                    )
                killed = oom_check(containers)
                if killed:
                    print(f"Docker reported an out-of-memory kill: {', '.join(killed)}", flush=True)
                    return 1
                after = state_reader(required)
                unstable = [
                    name
                    for name in required
                    if not after[name].running
                    or after[name].oom_killed
                    or before[name] != after[name]
                ]
                if unstable:
                    print(
                        f"Containers restarted, stopped, or changed: {', '.join(unstable)}",
                        flush=True,
                    )
                    return 1
                if setup.onyx_llm is not OnyxLlm.NONE:
                    require_expected_llm(setup, *admin.active_models(), LOCAL_MODEL)
                resources = sampler.summary()
                missing = [
                    name
                    for name in required
                    if name not in resources or resources[name].samples < 1
                ]
                if missing:
                    print(f"No resource samples for: {', '.join(missing)}", flush=True)
                    return 1
                path = settings.results_dir / "runs" / f"{setup.name}.jsonl"
                _write_setup(path, records, {name: resources[name] for name in required}, manifest)
                print(f"{setup.name}: saved {len(records)} results to {path}", flush=True)
        finally:
            if local_active:
                original_error = sys.exception()
                try:
                    _restore_haiku(admin)
                except (OnyxAdminError, WrongModelError) as restore_error:
                    message = f"Could not restore Haiku. {restore_error}"
                    if original_error is None:
                        raise WrongModelError(message) from None
                    print(message, file=sys.stderr, flush=True)
    except WrongModelError as error:
        print(error, flush=True)
        return 1
    return 0


def _read_setup(
    path: Path, setup: Setup, expected_questions: Sequence[BenchQuestion], provenance: dict
) -> tuple[list[QueryRecord], dict[str, ResourceSummary], dict, str]:
    meta_path = path.with_suffix(".meta.json")
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        manifest = metadata["manifest"]
        resources = {name: ResourceSummary(**row) for name, row in metadata["resources"].items()}
        recorded_digest = metadata["records_sha256"]
        if not isinstance(manifest["tei_images"], dict) or not all(
            isinstance(manifest[key], str) for key in ("repo_commit", "run_date")
        ):
            raise TypeError
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        raise ValueError(
            f"Could not read saved metadata for {setup.name}. Rerun that setup."
        ) from None
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if recorded_digest != digest:
        raise ValueError(f"Saved results and metadata differ for {setup.name}. Rerun that setup.")
    if any(manifest.get(key) != value for key, value in provenance.items()):
        raise ValueError(f"Saved benchmark inputs do not match for {setup.name}. Rerun that setup.")
    try:
        records = [
            QueryRecord.from_json(line) for line in raw.decode("utf-8").split("\n") if line.strip()
        ]
    except (TypeError, ValueError):
        raise ValueError(
            f"Could not read saved results for {setup.name}. Rerun that setup."
        ) from None
    ids = {question.question_id for question in expected_questions}
    runs = {record.run for record in records}
    keys = {(record.run, record.question_id) for record in records}
    expected_keys = {(run, question_id) for run in range(1, len(runs) + 1) for question_id in ids}
    if (
        not runs
        or keys != expected_keys
        or len(records) != len(keys)
        or any(record.setup != setup.name for record in records)
    ):
        raise ValueError(f"Saved results are incomplete or invalid for {setup.name}")
    return records, resources, manifest, digest


def _answer_setups(names: Sequence[str]) -> list[Setup]:
    setups = [get_setup(name) for name in names]
    selected = [setup for setup in setups if setup.answer_run]
    if not selected or len(set(names)) != len(names):
        raise ValueError("Select distinct setups that support answer evaluation")
    return selected


def run_answer_evaluation(settings: Settings, setup_names: Sequence[str], client: Anthropic) -> int:
    setups = _answer_setups(setup_names)
    evaluation = load_evaluation_questions(settings)
    provenance = _benchmark_provenance(evaluation)
    revision = _git_revision()
    prompt_digest = hashlib.sha256(ANSWER_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    directory = settings.results_dir / "answers"
    directory.mkdir(parents=True, exist_ok=True)

    for setup in setups:
        records_path = settings.results_dir / "runs" / f"{setup.name}.jsonl"
        records, _, _, retrieval_digest = _read_setup(
            records_path, setup, evaluation.for_answers, provenance
        )
        output = directory / f"{setup.name}.jsonl"
        print(f"{setup.name}: generating {len(evaluation.for_answers)} answers", flush=True)
        with TemporaryDirectory(dir=directory) as staging:
            staged = Path(staging) / output.name
            summary = run_answers(client, setup.name, evaluation.for_answers, records, staged)
            manifest = {
                "summary": asdict(summary),
                "answers_sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
                "retrieval_sha256": retrieval_digest,
                "questions_sha256": provenance["questions_sha256"],
                "answer_model": ANSWER_MODEL,
                "prompt_sha256": prompt_digest,
                "repo_commit": revision,
            }
            staged.replace(output)
            write_manifest(output.with_suffix(".meta.json"), manifest)
        print(
            f"{setup.name}: {summary.answered} answered, {summary.refused} refused, "
            f"{summary.failed} failed",
            flush=True,
        )
    return 0


def _read_saved_answer(
    path: Path, setup: str, provenance: dict, retrieval_digest: str
) -> tuple[AnswerRunSummary, bytes, dict]:
    contents = path.read_bytes()
    try:
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        summary = AnswerRunSummary(**meta["summary"])
        expected = {
            "answers_sha256": hashlib.sha256(contents).hexdigest(),
            "retrieval_sha256": retrieval_digest,
            "questions_sha256": provenance["questions_sha256"],
            "answer_model": ANSWER_MODEL,
            "prompt_sha256": hashlib.sha256(ANSWER_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        }
        if (
            summary.setup != setup
            or any(meta.get(key) != value for key, value in expected.items())
            or summary.answered + summary.failed + summary.refused != provenance["answer_questions"]
        ):
            raise ValueError
    except (OSError, KeyError, TypeError, ValueError):
        raise ValueError(f"Saved answers do not match the benchmark inputs for {setup}") from None
    return summary, contents, meta


def _judge_provenance(answer_digest: str) -> dict:
    return {
        "answers_sha256": answer_digest,
        "judge_model": JUDGE_MODEL,
        "requirements_cutoff": JUDGE_REQUIREMENTS_CUTOFF,
        "parallelism": JUDGE_PARALLELISM,
    }


def run_judge_evaluation(settings: Settings, setup_names: Sequence[str]) -> int:
    setups = _answer_setups(setup_names)
    evaluation = load_evaluation_questions(settings)
    provenance = _benchmark_provenance(evaluation)
    revision = _git_revision()
    directory = settings.results_dir / "judge"
    directory.mkdir(parents=True, exist_ok=True)
    for setup in setups:
        records = settings.results_dir / "runs" / f"{setup.name}.jsonl"
        retrieval_digest = hashlib.sha256(records.read_bytes()).hexdigest()
        answers = settings.results_dir / "answers" / f"{setup.name}.jsonl"
        _, contents, meta = _read_saved_answer(answers, setup.name, provenance, retrieval_digest)
        print(f"{setup.name}: scoring {len(evaluation.for_answers)} answers", flush=True)
        with TemporaryDirectory(dir=directory) as staging:
            snapshot = Path(staging) / answers.name
            snapshot.write_bytes(contents)
            scored_path = snapshot.with_suffix(".json")
            summary = run_judge(
                BENCH_DIR,
                snapshot,
                BENCH_DIR / "questions.jsonl",
                scored_path,
                expected_answers=len(evaluation.for_answers),
            )
            scores = json.loads(scored_path.read_text(encoding="utf-8"))
            scores["provenance"] = {
                **_judge_provenance(meta["answers_sha256"]),
                "repo_commit": revision,
            }
            write_manifest(scored_path, scores)
            score_digest = hashlib.sha256(scored_path.read_bytes()).hexdigest()
            destination = directory / scored_path.name
            scored_path.replace(destination)
            write_text_atomically(destination.with_suffix(".sha256"), f"{score_digest}\n")
        print(f"{setup.name}: scored {summary.questions} answers", flush=True)
    return 0


def _combined_manifest(manifests: dict[str, dict], runs_per_setup: dict[str, int]) -> dict:
    first = next(iter(manifests.values()))
    shared = {
        key: value
        for key, value in first.items()
        if key not in {"tei_images", "run_date", "repo_commit"}
    }
    images = {}
    for setup, manifest in manifests.items():
        if any(manifest.get(key) != value for key, value in shared.items()):
            raise ValueError(f"Saved benchmark inputs do not match for {setup}")
        for device, image in manifest["tei_images"].items():
            if device in images and images[device] != image:
                raise ValueError(f"Saved TEI {device} images do not match for {setup}")
            images[device] = image
    revisions = {name: item["repo_commit"] for name, item in manifests.items()}
    dates = {name: item["run_date"] for name, item in manifests.items()}
    return {
        **shared,
        "tei_images": images,
        "run_date": max(dates.values()),
        "repo_commit": next(iter(revisions.values()))
        if len(set(revisions.values())) == 1
        else "mixed",
        "setup_revisions": revisions,
        "setup_run_dates": dates,
        "runs_per_setup": runs_per_setup,
    }


def _read_answer_scores(
    directory: Path, provenance: dict, retrieval_digests: dict[str, str]
) -> tuple[list[tuple[AnswerRunSummary, JudgeSummary]], dict]:
    rows = []
    artifacts = {}
    for setup in SETUPS:
        path = directory / "judge" / f"{setup.name}.json"
        if not setup.answer_run or not path.is_file():
            continue
        if setup.name not in retrieval_digests:
            raise ValueError(f"Saved scores require the retrieval results for {setup.name}")

        answer_path = directory / "answers" / f"{setup.name}.jsonl"
        answer, _, meta = _read_saved_answer(
            answer_path, setup.name, provenance, retrieval_digests[setup.name]
        )
        raw = path.read_bytes()
        score_digest = hashlib.sha256(raw).hexdigest()
        try:
            recorded_digest = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
        except (OSError, ValueError):
            raise ValueError(
                f"No usable score digest for {setup.name}. Run ers eval judge."
            ) from None
        if score_digest != recorded_digest:
            raise ValueError(f"Saved scores do not match the recorded output for {setup.name}")
        scores = json.loads(raw)
        judge = _judge_summary(scores)
        binding = scores.get("provenance")
        expected = _judge_provenance(meta["answers_sha256"])
        if (
            not isinstance(binding, dict)
            or any(binding.get(key) != value for key, value in expected.items())
            or judge.questions != provenance["answer_questions"]
        ):
            raise ValueError(f"Saved scores do not match the answer run for {setup.name}")
        rows.append((answer, judge))
        artifacts[setup.name] = {
            "answer": meta,
            "judge": {**binding, "scores_sha256": score_digest},
        }
    return rows, artifacts


def run_report(settings: Settings) -> int:
    evaluation = load_evaluation_questions(settings)
    expected = {
        question.question_id: set(question.expected_doc_ids) for question in evaluation.retrieval
    }
    records = {}
    resources = {}
    manifests = {}
    digests = {}
    summaries = {}
    provenance = _benchmark_provenance(evaluation)
    for setup in SETUPS:
        path = settings.results_dir / "runs" / f"{setup.name}.jsonl"
        if path.exists():
            rows, resource_summary, manifest, digest = _read_setup(
                path, setup, evaluation.for_setup(setup), provenance
            )
            records[setup.name] = rows
            resources[setup.name] = resource_summary
            manifests[setup.name] = manifest
            digests[setup.name] = digest
            summaries[setup.name] = summarize_setup(setup, rows, expected)
    if not summaries:
        raise ValueError("No retrieval runs found. Run ers eval retrieval first.")
    manifest = _combined_manifest(
        manifests, {name: summary.runs for name, summary in summaries.items()}
    )
    manifest["setup_results_sha256"] = digests
    manifest["report_repo_commit"] = _git_revision()
    verdict = verdict_from_records(records, summaries, expected)
    table = render_retrieval_markdown(list(summaries.values()), resources, verdict, manifest)
    answer_rows, answer_artifacts = _read_answer_scores(settings.results_dir, provenance, digests)
    if answer_rows:
        manifest["answer_evaluation"] = {
            "retrieval_run": 1,
            "answer_model": ANSWER_MODEL,
            "judge_model": JUDGE_MODEL,
            "artifacts": answer_artifacts,
        }
        answer_table = render_answers_markdown(answer_rows, manifest)
        write_text_atomically(settings.results_dir / "answers.md", answer_table)
        print(f"Saved the answer report for {len(answer_rows)} setups in {settings.results_dir}")
    write_text_atomically(settings.results_dir / "retrieval.md", table)
    write_setups_csv(settings.results_dir / "setups.csv", list(summaries.values()))
    write_query_scores(settings.results_dir / "runs" / "query-scores.csv", records, expected)
    write_manifest(settings.results_dir / "run-manifest.json", manifest)
    if not answer_rows:
        (settings.results_dir / "answers.md").unlink(missing_ok=True)
    print(f"Saved the retrieval report for {len(summaries)} setups in {settings.results_dir}")
    return 0

import argparse
import json
import os
import random
import subprocess
import sys
from io import TextIOWrapper
from pathlib import Path

from ers._search_contract import DEFAULT_TOP_K, SearchRequest
from ers.bench.dataset import (
    BENCH_DIR,
    CORPUS_FILE,
    CORPUS_SEED,
    CORPUS_SIZE,
    SLICE_SOURCES,
    build_corpus,
    doc_ids_by_source,
    fetch_bench_files,
    read_corpus_ids,
    read_documents,
    read_questions,
    retrieval_questions,
    verify_bench_code,
    write_corpus_ids,
)
from ers.bench.loader import load_documents, prune_documents, wait_until_searchable
from ers.config import MissingSettingError, Settings, load_settings
from ers.eval.judge import JudgeError
from ers.eval.runner import WrongModelError, require_expected_llm
from ers.onyx_admin import LOCAL_MODEL, OnyxAdmin, OnyxAdminError
from ers.onyx_client import OnyxClient, OnyxError
from ers.pipeline import Pipeline
from ers.setups import SERVICE_SETUP, SETUPS, OnyxLlm, Reranker, get_setup
from ers.stack import run_setup
from ers.tei_client import TeiClient

CPU_RERANK_TIMEOUT_S = 180.0


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _port(value: str) -> int:
    number = _positive_int(value)
    if number > 65535:
        raise argparse.ArgumentTypeError("must be at most 65535")
    return number


def _setup_names(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",")]
    choices = {setup.name for setup in SETUPS}
    if len(set(names)) != len(names) or not set(names) <= choices:
        raise argparse.ArgumentTypeError(
            "choose distinct setups from " + ", ".join(sorted(choices))
        )
    return names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ers")
    commands = parser.add_subparsers()

    setup = commands.add_parser("setup", help="Start and configure the local Onyx stack")
    setup.add_argument("--profile", action="append", default=[])
    setup.add_argument("--local-llm", action="store_true")
    setup.set_defaults(handler=_setup)

    corpus = commands.add_parser("corpus", help="Build the seeded benchmark corpus")
    corpus.add_argument("--size", type=_positive_int, default=CORPUS_SIZE)
    corpus.add_argument("--seed", type=int, default=CORPUS_SEED)
    corpus.set_defaults(handler=_corpus)

    load = commands.add_parser("load", help="Sync the benchmark corpus to Onyx")
    load.add_argument("--concurrency", type=_positive_int, default=4)
    load.set_defaults(handler=_load)

    onyx_search = commands.add_parser(
        "onyx-search", help="Search Onyx without LLM expansion or selection"
    )
    onyx_search.add_argument("query")
    onyx_search.set_defaults(handler=_onyx_search)

    search = commands.add_parser("search", help="Run a benchmark search setup")
    search.add_argument("query")
    search.add_argument("--setup", choices=[setup.name for setup in SETUPS], default=SERVICE_SETUP)
    search.add_argument("--top-k", type=_positive_int, default=DEFAULT_TOP_K)
    search.set_defaults(handler=_search)

    serve = commands.add_parser("serve", help="Serve the reranked search REST API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=_port, default=8100)
    serve.set_defaults(handler=_serve)

    mcp = commands.add_parser("mcp", help="Serve the reranked search MCP tool")
    mcp.add_argument("--host", default="127.0.0.1")
    mcp.add_argument("--port", type=_port, default=8101)
    mcp.set_defaults(handler=_mcp)

    evaluation = commands.add_parser("eval", help="Run benchmark evaluations")
    eval_commands = evaluation.add_subparsers(dest="evaluation", required=True)
    retrieval = eval_commands.add_parser("retrieval", help="Measure retrieval quality and latency")
    retrieval.add_argument("--setups", type=_setup_names, default=[setup.name for setup in SETUPS])
    retrieval.add_argument("--runs", type=_positive_int)
    retrieval.set_defaults(handler=_eval_retrieval)

    for name, help_text, handler in (
        ("answers", "Generate answers from saved retrieval runs", _eval_answers),
        ("judge", "Score saved answers with the benchmark", _eval_judge),
    ):
        answer_command = eval_commands.add_parser(name, help=help_text)
        answer_command.add_argument(
            "--setups",
            type=_setup_names,
            default=[setup.name for setup in SETUPS if setup.answer_run],
        )
        answer_command.set_defaults(handler=handler)

    report = commands.add_parser("report", help="Write the saved benchmark results")
    report.set_defaults(handler=_report)

    leak_check = commands.add_parser("leak-check", help="Check release files and Git history")
    leak_check.add_argument("--words", type=Path, required=True)
    leak_check.add_argument("--repo", type=Path, default=Path.cwd())
    leak_check.set_defaults(handler=_leak_check)

    check_readme = commands.add_parser(
        "check-readme", help="Compare README rows with benchmark results"
    )
    check_readme.add_argument("--readme", type=Path, default=Path("README.md"))
    check_readme.add_argument("--results", type=Path, nargs="+")
    check_readme.set_defaults(handler=_check_readme)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _setup(args: argparse.Namespace) -> int:
    return run_setup(Path.cwd(), args.profile, args.local_llm)


def _slice_documents(parquet_path: Path) -> tuple[set[str], set[str]]:
    verify_bench_code(BENCH_DIR)
    questions = read_questions(BENCH_DIR / "questions.jsonl")
    by_source = doc_ids_by_source(parquet_path)
    slice_ids = set().union(*(by_source.get(source, set()) for source in SLICE_SOURCES))
    retrieval = retrieval_questions(questions, slice_ids, SLICE_SOURCES)
    required_ids = {doc_id for question in retrieval for doc_id in question.expected_doc_ids}
    if not required_ids:
        raise ValueError("The benchmark slice has no eligible retrieval questions")
    return slice_ids, required_ids


def _corpus(args: argparse.Namespace) -> int:
    parquet_path = fetch_bench_files(Path(os.environ.get("ERS_DATA_DIR") or "data"))
    slice_ids, required_ids = _slice_documents(parquet_path)
    ids = build_corpus(slice_ids, required_ids, args.size, args.seed)
    write_corpus_ids(CORPUS_FILE, ids)
    print(
        f"corpus {len(ids)} ids: {len(required_ids)} expected, "
        f"{len(ids) - len(required_ids)} random, seed {args.seed}"
    )
    return 0


def _load(args: argparse.Namespace) -> int:
    settings = load_settings()
    corpus = read_corpus_ids(CORPUS_FILE)
    ids = set(corpus)
    if not corpus or "" in ids or len(ids) != len(corpus):
        raise ValueError("The corpus must contain unique, nonempty document IDs")
    parquet_path = fetch_bench_files(settings.data_dir)
    _, required_ids = _slice_documents(parquet_path)
    omitted = required_ids - ids
    if omitted:
        raise ValueError(f"The corpus omits {len(omitted)} required document IDs")
    docs = read_documents(parquet_path, SLICE_SOURCES, ids)
    missing_docs = sorted(ids - {doc.doc_id for doc in docs})
    if missing_docs:
        raise ValueError(f"Corpus IDs missing from the benchmark: {', '.join(missing_docs)}")
    sample = random.Random(CORPUS_SEED).sample(
        sorted(docs, key=lambda doc: doc.doc_id), min(5, len(docs))
    )
    with OnyxClient(settings.onyx_url, settings.onyx_pat) as client:
        deleted = prune_documents(client, ids)
        print(f"Deleted {len(deleted)} documents outside the corpus", flush=True)
        print(f"Loading {len(docs)} corpus documents with {args.concurrency} workers", flush=True)
        report = load_documents(client, docs, args.concurrency)
        print(report, flush=True)
        missing = wait_until_searchable(client, sample)
        indexed = client.list_ingested_ids()
    print(f"Missing searchable IDs: {missing}")
    if indexed != ids:
        print(f"Index mismatch: {len(ids - indexed)} missing, {len(indexed - ids)} unexpected")
        return 1
    return int(bool(report.failed or report.skipped_empty or missing))


def _onyx_search(args: argparse.Namespace) -> int:
    settings = load_settings()
    with OnyxClient(settings.onyx_url, settings.onyx_pat) as client:
        result = client.search(
            args.query, run_query_expansion=False, num_docs_fed_to_llm_selection=None
        )
    if isinstance(sys.stdout, TextIOWrapper) and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    for section in result.sections[:10]:
        print(f"{section.onyx_rank}\t{section.document_id}\t{section.score}\t{section.title}")
    return 0


def build_pipeline(settings: Settings) -> Pipeline:
    return Pipeline(
        OnyxClient(settings.onyx_url, settings.onyx_pat),
        {
            Reranker.GPU: TeiClient(settings.tei_url),
            Reranker.CPU: TeiClient(settings.tei_cpu_url, timeout_s=CPU_RERANK_TIMEOUT_S),
        },
    )


def _search(args: argparse.Namespace) -> int:
    request = SearchRequest(query=args.query, top_k=args.top_k)
    settings = load_settings()
    setup = get_setup(args.setup)
    if setup.onyx_llm is not OnyxLlm.NONE:
        active_models = OnyxAdmin(settings.onyx_url, settings.onyx_pat).active_models()
        require_expected_llm(setup, *active_models, LOCAL_MODEL)
    with build_pipeline(settings) as pipeline:
        result = pipeline.search(request.query, setup, request.top_k)
    print(
        json.dumps(result.to_payload(request.top_k) | {"selection_failed": result.selection_failed})
    )
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from ers.api import create_app

    with build_pipeline(load_settings()) as pipeline:
        uvicorn.run(create_app(pipeline), host=args.host, port=args.port, proxy_headers=False)
    return 0


def _mcp(args: argparse.Namespace) -> int:
    from mcp.server.transport_security import TransportSecuritySettings

    from ers.mcp_server import create_mcp_server

    hosts = [f"127.0.0.1:{args.port}", f"localhost:{args.port}"]
    with build_pipeline(load_settings()) as pipeline:
        create_mcp_server(pipeline).run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            transport_security=TransportSecuritySettings(
                allowed_hosts=hosts, allowed_origins=[f"http://{host}" for host in hosts]
            ),
        )
    return 0


def _eval_retrieval(args: argparse.Namespace) -> int:
    from ers.eval.commands import run_retrieval

    settings = load_settings()
    admin = OnyxAdmin(settings.onyx_url, settings.onyx_pat)
    with build_pipeline(settings) as pipeline:
        return run_retrieval(settings, args.setups, args.runs, admin, pipeline)


def _eval_answers(args: argparse.Namespace) -> int:
    from anthropic import Anthropic

    from ers.eval.commands import run_answer_evaluation

    settings = load_settings(require_anthropic=True, require_onyx=False)
    with Anthropic(api_key=settings.anthropic_api_key) as client:
        return run_answer_evaluation(settings, args.setups, client)


def _eval_judge(args: argparse.Namespace) -> int:
    from ers.eval.commands import run_judge_evaluation

    settings = load_settings(require_anthropic=True, require_onyx=False)
    return run_judge_evaluation(settings, args.setups)


def _report(_: argparse.Namespace) -> int:
    from ers.eval.commands import run_report

    return run_report(load_settings(require_onyx=False))


def _leak_check(args: argparse.Namespace) -> int:
    from ers.leakcheck import find_leaks, read_terms

    try:
        terms = read_terms(args.words)
    except (OSError, UnicodeError):
        raise ValueError("Could not read the disclosure word list") from None
    if not terms:
        raise ValueError("The word list has no terms")
    try:
        hits = find_leaks(args.repo, terms)
    except OSError:
        raise ValueError("Could not read the repository for the leak check") from None
    for hit in hits:
        location = hit.where if hit.line is None else f"{hit.where}:{hit.line}"
        print(location)
    if not hits:
        print("no leaks found")
    return int(bool(hits))


def _check_readme(args: argparse.Namespace) -> int:
    from ers.readmecheck import readme_mismatches, results_rows

    paths = args.results if args.results else sorted(Path("results").glob("*.md"))
    if not paths:
        raise ValueError("No benchmark result files were provided")
    readme = args.readme.read_text(encoding="utf-8-sig")
    if not results_rows(readme):
        raise ValueError("The README has no results rows")
    mismatches = readme_mismatches(readme, [path.read_text(encoding="utf-8-sig") for path in paths])
    for row in mismatches:
        print(row)
    if not mismatches:
        print("README matches results")
    return int(bool(mismatches))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    try:
        return handler(args)
    except (
        JudgeError,
        MissingSettingError,
        OnyxAdminError,
        OnyxError,
        OSError,
        ValueError,
        subprocess.SubprocessError,
        WrongModelError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 1

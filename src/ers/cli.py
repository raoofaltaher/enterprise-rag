import argparse
import os
import random
import subprocess
import sys
from io import TextIOWrapper
from pathlib import Path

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
from ers.config import MissingSettingError, load_settings
from ers.onyx_admin import OnyxAdminError
from ers.onyx_client import OnyxClient, OnyxError
from ers.stack import run_setup


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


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

    search = commands.add_parser(
        "onyx-search", help="Search Onyx without LLM expansion or selection"
    )
    search.add_argument("query")
    search.set_defaults(handler=_search)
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


def _search(args: argparse.Namespace) -> int:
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
        MissingSettingError,
        OnyxAdminError,
        OnyxError,
        OSError,
        ValueError,
        subprocess.CalledProcessError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 1

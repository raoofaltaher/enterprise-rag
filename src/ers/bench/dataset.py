import json
import random
import subprocess
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from pyarrow import parquet

from ers._files import write_text_atomically

SLICE_SOURCES = ("google_drive", "confluence")
RETRIEVAL_EXCLUDED = ("high_level", "info_not_found")
BENCH_COMMIT = "d36685e273713975ee20299bbf1ab64165575b3c"
BENCH_DATASET_REVISION = "69916e31c68aa5963c00248fd7f0bc12d04fd235"
BENCH_REPO_URL = "https://github.com/onyx-dot-app/EnterpriseRAG-Bench"
BENCH_DATASET_REPO = "onyx-dot-app/EnterpriseRAG-Bench"
BENCH_PARQUET = "data/documents/test.parquet"
BENCH_DIR = Path("vendor/EnterpriseRAG-Bench")
BENCH_SPARSE_PATHS = (
    "/src/",
    "/pyproject.toml",
    "/requirements.txt",
    "/questions.jsonl",
    "/answer_evaluation/",
    "/LICENSE",
    "/methodology.md",
)
CORPUS_SIZE = 3000
CORPUS_SEED = 20261203
CORPUS_FILE = Path("bench/corpus-ids.txt")


@dataclass(frozen=True)
class BenchDocument:
    doc_id: str
    source_type: str
    title: str
    content: str | None


@dataclass(frozen=True)
class BenchQuestion:
    question_id: str
    question_type: str
    source_types: tuple[str, ...]
    question: str
    expected_doc_ids: tuple[str, ...]
    gold_answer: str


def read_questions(path: Path) -> list[BenchQuestion]:
    questions = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            questions.append(
                BenchQuestion(
                    question_id=row["question_id"],
                    question_type=row["question_type"],
                    source_types=tuple(row["source_types"]),
                    question=row["question"],
                    expected_doc_ids=tuple(row.get("expected_doc_ids") or ()),
                    gold_answer=row["gold_answer"],
                )
            )
    return questions


def doc_ids_by_source(parquet_path: Path) -> dict[str, set[str]]:
    table = parquet.read_table(parquet_path, columns=["doc_id", "source_type"])
    ids: dict[str, set[str]] = {}
    for doc_id, source_type in zip(
        table["doc_id"].to_pylist(), table["source_type"].to_pylist(), strict=True
    ):
        ids.setdefault(source_type, set()).add(doc_id)
    return ids


def read_documents(
    parquet_path: Path, source_types: Sequence[str], doc_ids: set[str] | None = None
) -> list[BenchDocument]:
    if not source_types or doc_ids == set():
        return []
    columns = ["doc_id", "source_type", "title", "content"]
    filters = [("source_type", "in", list(source_types))]
    if doc_ids is not None:
        filters.append(("doc_id", "in", sorted(doc_ids)))
    table = parquet.read_table(parquet_path, columns=columns, filters=filters)
    docs = {}
    for batch in table.to_batches():
        for row in batch.to_pylist():
            if row["doc_id"] not in docs:
                docs[row["doc_id"]] = BenchDocument(**row)
    return list(docs.values())


def retrieval_questions(
    questions: Sequence[BenchQuestion], slice_doc_ids: set[str], slice_sources: Collection[str]
) -> list[BenchQuestion]:
    sources = set(slice_sources)
    return [
        row
        for row in questions
        if row.question_type not in RETRIEVAL_EXCLUDED
        and row.expected_doc_ids
        and sources.issuperset(row.source_types)
        and slice_doc_ids.issuperset(row.expected_doc_ids)
    ]


def answer_questions(
    questions: Sequence[BenchQuestion], retrieval_set: Sequence[BenchQuestion]
) -> list[BenchQuestion]:
    return [*retrieval_set, *(row for row in questions if row.question_type == "info_not_found")]


def build_corpus(slice_ids: set[str], required_ids: set[str], size: int, seed: int) -> list[str]:
    if not required_ids <= slice_ids:
        raise ValueError("Required document IDs must belong to the slice")
    if not len(required_ids) <= size <= len(slice_ids):
        raise ValueError("Corpus size must be between the required count and the slice count")
    sampled = random.Random(seed).sample(sorted(slice_ids - required_ids), size - len(required_ids))
    return sorted(required_ids.union(sampled))


def write_corpus_ids(path: Path, ids: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomically(path, "".join(f"{doc_id}\n" for doc_id in ids))


def read_corpus_ids(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def sparse_checkout_commands(target: Path) -> list[list[str]]:
    return [
        [
            "git",
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            "--sparse",
            BENCH_REPO_URL,
            str(target),
        ],
        ["git", "-C", str(target), "sparse-checkout", "set", "--no-cone", *BENCH_SPARSE_PATHS],
        ["git", "-C", str(target), "checkout", BENCH_COMMIT],
    ]


def verify_bench_code(target: Path) -> None:
    paths = [entry.strip("/") for entry in BENCH_SPARSE_PATHS]
    required = [target / path for path in paths]
    if not (target / ".git").exists() or not all(path.exists() for path in required):
        raise ValueError(f"Incomplete benchmark checkout at {target}")
    try:
        result = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError:
        raise ValueError(f"Cannot read benchmark revision at {target}") from None
    if result.stdout.strip() != BENCH_COMMIT:
        raise ValueError(f"Benchmark checkout at {target} must be at {BENCH_COMMIT}")
    diff = subprocess.run(
        ["git", "-C", str(target), "diff", "--quiet", "HEAD", "--", *paths],
        capture_output=True,
        check=False,
    )
    if diff.returncode == 1:
        raise ValueError(f"Modified benchmark files at {target}")
    if diff.returncode != 0:
        raise ValueError(f"Cannot verify benchmark files at {target}")
    extras = subprocess.run(
        ["git", "-C", str(target), "ls-files", "--others", "--exclude=__pycache__/", "--", *paths],
        capture_output=True,
        check=False,
    )
    if extras.returncode != 0:
        raise ValueError(f"Cannot verify benchmark files at {target}")
    if extras.stdout.strip():
        raise ValueError(f"Unexpected benchmark files at {target}")


def fetch_bench_code(target: Path = BENCH_DIR) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bench-", dir=target.parent) as temporary:
        checkout = Path(temporary) / target.name
        for command in sparse_checkout_commands(checkout):
            subprocess.run(command, check=True)
        verify_bench_code(checkout)
        checkout.rename(target)
    return target


def fetch_bench_files(data_dir: Path) -> Path:
    return Path(
        hf_hub_download(
            BENCH_DATASET_REPO,
            BENCH_PARQUET,
            repo_type="dataset",
            revision=BENCH_DATASET_REVISION,
            local_dir=data_dir,
        )
    )

import json
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ers.bench.dataset import (
    BENCH_COMMIT,
    BENCH_REPO_URL,
    BENCH_SPARSE_PATHS,
    BenchDocument,
    BenchQuestion,
    answer_questions,
    build_corpus,
    doc_ids_by_source,
    read_corpus_ids,
    read_documents,
    read_questions,
    retrieval_questions,
    sparse_checkout_commands,
    write_corpus_ids,
)

QUESTION = BenchQuestion("q", "basic", ("confluence",), "What?", ("a",), "Answer")


@pytest.fixture
def parquet_path(tmp_path):
    path = tmp_path / "sample.parquet"
    pq.write_table(
        pa.table(
            {
                "doc_id": ["a", "b", "a"],
                "source_type": ["confluence", "slack", "confluence"],
                "title": ["first", "outside", "second"],
                "content": ["body", "other body", None],
            }
        ),
        path,
        row_group_size=1,
    )
    return path


def test_retrieval_filter_keeps_inside_questions():
    assert retrieval_questions([QUESTION], {"a"}, {"confluence"}) == [QUESTION]


@pytest.mark.parametrize(
    "question",
    [
        replace(QUESTION, expected_doc_ids=("a", "outside")),
        replace(QUESTION, source_types=("slack",)),
        replace(QUESTION, question_type="high_level"),
        replace(QUESTION, question_type="info_not_found"),
        replace(QUESTION, expected_doc_ids=()),
    ],
)
def test_retrieval_filter_drops_ineligible_questions(question):
    assert retrieval_questions([question], {"a"}, {"confluence"}) == []


def test_answer_questions_adds_all_info_not_found():
    missing = replace(QUESTION, question_id="m", question_type="info_not_found")
    high = replace(QUESTION, question_id="h", question_type="high_level")
    assert answer_questions([QUESTION, high, missing], [QUESTION]) == [QUESTION, missing]


def test_build_corpus_keeps_required_and_is_deterministic():
    ids = {f"d{i:02}" for i in range(100)}
    required = set(sorted(ids)[:5])
    corpus = build_corpus(ids, required, 20, 1)
    assert len(corpus) == 20
    assert corpus == sorted(corpus)
    assert required <= set(corpus)
    assert corpus == build_corpus(ids, required, 20, 1)
    assert corpus != build_corpus(ids, required, 20, 2)


@pytest.mark.parametrize(("required", "size"), [({"a", "b"}, 1), (set(), 3), ({"x"}, 1)])
def test_build_corpus_rejects_impossible_sizes(required, size):
    with pytest.raises(ValueError):
        build_corpus({"a", "b"}, required, size, 1)


def test_corpus_ids_round_trip(tmp_path):
    path = tmp_path / "bench" / "corpus-ids.txt"
    write_corpus_ids(path, ["a", "b"])
    assert read_corpus_ids(path) == ["a", "b"]
    assert path.read_bytes() == b"a\nb\n"


def test_read_documents_filters_by_source(parquet_path):
    assert read_documents(parquet_path, ["slack"]) == [
        BenchDocument("b", "slack", "outside", "other body")
    ]
    assert read_documents(parquet_path, ["slack"], {"a"}) == []
    assert doc_ids_by_source(parquet_path) == {"confluence": {"a"}, "slack": {"b"}}


def test_read_documents_keeps_first_duplicate(parquet_path):
    assert read_documents(parquet_path, ["confluence"], {"a"}) == [
        BenchDocument("a", "confluence", "first", "body")
    ]


def test_read_questions_preserves_order_and_handles_missing_ids(tmp_path):
    row = {
        "question_id": "q",
        "question_type": "basic",
        "source_types": ["confluence"],
        "question": "What?",
        "expected_doc_ids": ["a"],
        "gold_answer": "Answer",
    }
    rows = [row, {**row, "question_id": "m", "expected_doc_ids": None}]
    path = tmp_path / "questions.jsonl"
    path.write_text("\n\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert read_questions(path) == [
        QUESTION,
        replace(QUESTION, question_id="m", expected_doc_ids=()),
    ]


def test_sparse_checkout_commands(tmp_path):
    target = str(tmp_path / "bench")
    assert sparse_checkout_commands(tmp_path / "bench") == [
        ["git", "clone", "--filter=blob:none", "--no-checkout", "--sparse", BENCH_REPO_URL, target],
        ["git", "-C", target, "sparse-checkout", "set", "--no-cone", *BENCH_SPARSE_PATHS],
        ["git", "-C", target, "checkout", BENCH_COMMIT],
    ]

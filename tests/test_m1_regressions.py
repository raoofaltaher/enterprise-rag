import subprocess

import httpx2
import pytest

from ers.bench import dataset
from ers.bench.dataset import BenchDocument
from ers.bench.loader import load_documents
from ers.onyx_client import OnyxClient, OnyxError


@pytest.mark.parametrize("body", [{}, [{"document_id": 1}], [{"document_id": ""}]])
def test_rejects_malformed_onyx_inventory(body):
    with (
        httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))
        ) as http,
        pytest.raises(OnyxError, match="Invalid Onyx ingestion list"),
    ):
        OnyxClient("http://example.test", "token", http).list_ingested_ids()


def test_load_treats_duplicate_input_ids_as_one_document():
    class Onyx:
        def __init__(self):
            self.sent = []

        def list_ingested_ids(self):
            return set()

        def ingest(self, doc):
            self.sent.append(doc.id)

    onyx = Onyx()
    doc = BenchDocument("a", "confluence", "Title", "Body")
    report = load_documents(onyx, [doc, doc], concurrency=2)
    assert onyx.sent == ["a"]
    assert (report.sent, report.skipped_existing) == (1, 1)


def test_pinned_benchmark_rejects_modified_tracked_inputs(tmp_path, monkeypatch):
    def git(*args):
        result = subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True
        )
        return result.stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Benchmark test")
    git("config", "user.email", "benchmark@example.test")
    questions = tmp_path / "questions.jsonl"
    questions.write_text("{}\n", encoding="utf-8")
    git("add", "questions.jsonl")
    git("-c", "core.hooksPath=.", "-c", "commit.gpgsign=false", "commit", "-qm", "Synthetic input")
    monkeypatch.setattr(dataset, "BENCH_COMMIT", git("rev-parse", "HEAD"))
    monkeypatch.setattr(dataset, "BENCH_SPARSE_PATHS", ("/questions.jsonl",))
    dataset.verify_bench_code(tmp_path)
    questions.write_text('{"modified": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Modified benchmark files"):
        dataset.verify_bench_code(tmp_path)

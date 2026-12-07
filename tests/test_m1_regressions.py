import subprocess

import httpx2
import pytest

from ers.bench import dataset
from ers.bench.dataset import BenchDocument
from ers.bench.loader import load_documents
from ers.onyx_client import OnyxClient, OnyxError
from ers.tei_client import TeiClient


@pytest.mark.parametrize("body", [{}, [{"document_id": 1}], [{"document_id": ""}]])
def test_rejects_malformed_onyx_inventory(body):
    with (
        httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))
        ) as http,
        pytest.raises(OnyxError, match="Invalid Onyx ingestion list"),
    ):
        OnyxClient("http://example.test", "token", http).list_ingested_ids()


@pytest.mark.parametrize("document_id", ["", "  "])
def test_rejects_blank_search_document_ids(document_id):
    body = {"search_docs": [{"document_id": document_id, "content": "Body"}]}
    with (
        httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))
        ) as http,
        pytest.raises(OnyxError, match="Invalid Onyx search response"),
    ):
        OnyxClient("http://example.test", "token", http).search(
            "query", run_query_expansion=False, num_docs_fed_to_llm_selection=None
        )


def test_loopback_clients_ignore_environment_proxies(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example.test:3128")
    reranker = TeiClient("http://127.0.0.1:8081")
    try:
        with OnyxClient("http://127.0.0.1:3700/api", "example-token") as onyx:
            assert not onyx._http.trust_env
            assert not reranker._http.trust_env
    finally:
        reranker.close()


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


@pytest.mark.parametrize("extra_input", [False, True])
def test_pinned_benchmark_rejects_changed_inputs(tmp_path, monkeypatch, extra_input):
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
    sources = tmp_path / "src"
    sources.mkdir()
    (sources / "__init__.py").write_text("", encoding="utf-8")
    git("add", "questions.jsonl", "src/__init__.py")
    git("-c", "core.hooksPath=.", "-c", "commit.gpgsign=false", "commit", "-qm", "Synthetic input")
    monkeypatch.setattr(dataset, "BENCH_COMMIT", git("rev-parse", "HEAD"))
    monkeypatch.setattr(dataset, "BENCH_SPARSE_PATHS", ("/questions.jsonl", "/src/"))
    cache = sources / "__pycache__"
    cache.mkdir()
    (cache / "__init__.cpython-312.pyc").write_bytes(b"generated file")
    dataset.verify_bench_code(tmp_path)

    if extra_input:
        (sources / "new_module.py").write_text("", encoding="utf-8")
    else:
        questions.write_text('{"modified": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="benchmark files"):
        dataset.verify_bench_code(tmp_path)

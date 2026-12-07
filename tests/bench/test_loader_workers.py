from threading import Event

from ers.bench.dataset import BenchDocument
from ers.bench.loader import load_documents


def test_loader_refills_a_free_worker():
    third_started = Event()

    class OverlappingWorkers:
        def list_ingested_ids(self):
            return set()

        def ingest(self, doc):
            if doc.id == "a":
                assert third_started.wait(2), (
                    "a slow request prevented another worker from starting"
                )
            if doc.id == "c":
                third_started.set()

    docs = [BenchDocument(doc_id, "confluence", doc_id, "Body") for doc_id in "abc"]
    result = load_documents(OverlappingWorkers(), docs, concurrency=2)
    assert result.sent == 3
    assert not result.failed

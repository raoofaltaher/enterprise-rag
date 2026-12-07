from collections import deque

import pytest

from ers.bench.dataset import BenchDocument
from ers.bench.loader import (
    load_documents,
    prune_documents,
    to_ingest_document,
    wait_until_searchable,
)
from ers.onyx_client import OnyxAuthError, OnyxError, OnyxSearchResponse, OnyxSection


def document(doc_id, content="body"):
    return BenchDocument(doc_id, "confluence", f"Title {doc_id}", content)


class FakeOnyx:
    def __init__(self, existing=(), errors=None, search_results=()):
        self.existing = set(existing)
        self.errors = errors or {}
        self.sent = []
        self.deleted = []
        self.search_results = deque(search_results)

    def list_ingested_ids(self):
        return self.existing

    def ingest(self, doc):
        if doc.id in self.errors:
            raise self.errors[doc.id]
        self.sent.append(doc.id)

    def delete(self, doc_id):
        self.deleted.append(doc_id)

    def search(self, query, *, run_query_expansion, num_docs_fed_to_llm_selection, num_hits):
        assert query == "Title d1"
        assert run_query_expansion is False
        assert num_docs_fed_to_llm_selection is None
        assert num_hits == 10
        ids = self.search_results.popleft() if self.search_results else []
        sections = [OnyxSection(doc_id, "", None, "", None, i) for i, doc_id in enumerate(ids, 1)]
        return OnyxSearchResponse(sections, None, [], 0.0)


def test_to_ingest_document():
    sent = to_ingest_document(document("dsid_1"))
    assert sent.id == "dsid_1"
    assert sent.link == "https://redwood-inference.example/docs/dsid_1"
    assert sent.source_type == "confluence"


def test_skips_existing_ids():
    client = FakeOnyx(existing=["a"])
    report = load_documents(client, [document("a"), document("b")])
    assert client.sent == ["b"]
    assert report.sent == report.skipped_existing == 1


@pytest.mark.parametrize("content", ["", None])
def test_skips_empty_content(content):
    client = FakeOnyx()
    assert load_documents(client, [document("a", content)]).skipped_empty == 1
    assert client.sent == []


def test_one_failure_does_not_stop_the_load():
    client = FakeOnyx(errors={"b": OnyxError("bad")})
    report = load_documents(client, list(map(document, "abc")))
    assert sorted(client.sent) == ["a", "c"]
    assert report.failed == [("b", "bad")]


def test_auth_error_stops_the_load():
    client = FakeOnyx(errors={"a": OnyxAuthError("expired", 401)})
    with pytest.raises(OnyxAuthError, match="expired"):
        load_documents(client, list(map(document, "abc")), concurrency=1)
    assert client.sent == []


def test_prune_deletes_only_outside_ids():
    client = FakeOnyx(existing=["a", "b", "x"])
    assert prune_documents(client, {"a", "b"}) == ["x"]
    assert client.deleted == ["x"]


def test_wait_retries_then_succeeds():
    client = FakeOnyx(search_results=[[], ["d1"]])
    delays = []
    assert wait_until_searchable(client, [document("d1")], sleep=delays.append) == []
    assert delays == [10.0]


def test_wait_reports_missing():
    client = FakeOnyx(search_results=[[f"x{i}" for i in range(10)] + ["d1"]])
    delays = []
    assert wait_until_searchable(client, [document("d1")], attempts=3, sleep=delays.append) == [
        "d1"
    ]
    assert delays == [10.0, 10.0]

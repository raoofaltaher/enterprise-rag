import json
from contextlib import contextmanager

import httpx2
import pytest

from ers.onyx_client import IngestDocument, OnyxAuthError, OnyxClient, OnyxError, OnyxSection

BASE = "http://onyx.test/api/"


@contextmanager
def client_for(handle):
    with httpx2.Client(transport=httpx2.MockTransport(handle)) as http:
        yield OnyxClient(BASE, "t", http)


def search(client):
    return client.search("q", run_query_expansion=False, num_docs_fed_to_llm_selection=None)


def test_search_request_without_llm_steps():
    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == BASE + "search/send-search-message"
        assert request.headers["Authorization"] == "Bearer t"
        assert json.loads(request.content) == {
            "search_query": "q",
            "num_hits": 50,
            "include_content": True,
            "run_query_expansion": False,
            "stream": False,
        }
        return httpx2.Response(200, json={"search_docs": []})

    with client_for(handle) as client:
        assert search(client).sections == []


def test_search_request_with_selection():
    def handle(request):
        body = json.loads(request.content)
        assert body["num_docs_fed_to_llm_selection"] == 20
        assert body["run_query_expansion"] is True
        return httpx2.Response(200, json={"search_docs": []})

    with client_for(handle) as client:
        client.search("q", run_query_expansion=True, num_docs_fed_to_llm_selection=20)


def test_search_response_parsing():
    response = httpx2.Response(
        200,
        json={
            "search_docs": [
                {
                    "document_id": "a",
                    "semantic_identifier": "A",
                    "link": "https://example.com",
                    "content": "One",
                    "score": 2.5,
                },
                {"document_id": "b", "semantic_identifier": "B", "content": "Two", "score": None},
            ],
            "llm_selected_doc_ids": None,
            "all_executed_queries": ["q"],
        },
    )
    with client_for(lambda _: response) as client:
        result = search(client)
    assert result.sections == [
        OnyxSection("a", "A", "https://example.com", "One", 2.5, 1),
        OnyxSection("b", "B", None, "Two", None, 2),
    ]
    assert result.llm_selected_doc_ids is None
    assert result.executed_queries == ["q"]
    assert result.elapsed_ms >= 0


def test_error_field_raises():
    with (
        client_for(lambda _: httpx2.Response(200, json={"error": "boom"})) as client,
        pytest.raises(OnyxError, match="boom"),
    ):
        search(client)


@pytest.mark.parametrize(
    ("status", "exception"), [(401, OnyxAuthError), (403, OnyxAuthError), (500, OnyxError)]
)
def test_http_error_status(status, exception):
    with (
        client_for(lambda _: httpx2.Response(status)) as client,
        pytest.raises(exception) as error,
    ):
        search(client)
    assert error.value.status == status


def test_timeout_raises_onyx_error():
    def handle(request):
        raise httpx2.ReadTimeout("timeout", request=request)

    with client_for(handle) as client, pytest.raises(OnyxError) as error:
        search(client)
    assert error.value.status is None


def test_ingest_payload():
    link = "https://redwood-inference.example/docs/dsid_1"

    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == BASE + "onyx-api/ingestion"
        assert json.loads(request.content) == {
            "document": {
                "id": "dsid_1",
                "semantic_identifier": "T",
                "title": "T",
                "sections": [{"text": "body", "link": link}],
                "metadata": {"bench_source_type": "confluence"},
            }
        }
        return httpx2.Response(200, json={"document_id": "dsid_1"})

    with client_for(handle) as client:
        client.ingest(IngestDocument("dsid_1", "T", "body", link, "confluence"))


def test_list_ingested_ids():
    def handle(request):
        assert request.method == "GET"
        assert str(request.url) == BASE + "onyx-api/ingestion"
        return httpx2.Response(200, json=[{"document_id": "a"}, {"document_id": "b"}])

    with client_for(handle) as client:
        assert client.list_ingested_ids() == {"a", "b"}


def test_delete_document():
    def handle(request):
        assert request.method == "DELETE"
        assert str(request.url) == BASE + "onyx-api/ingestion/dsid_1"
        return httpx2.Response(404)

    with client_for(handle) as client:
        client.delete("dsid_1")


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"search_docs": None},
        {"search_docs": {"document_id": "a"}},
        {"search_docs": [{"document_id": "a"}]},
    ],
)
def test_search_rejects_invalid_sections(body):
    with (
        client_for(lambda _: httpx2.Response(200, json=body)) as client,
        pytest.raises(OnyxError, match="Invalid Onyx search response"),
    ):
        search(client)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"document_id": "wrong"},
        {"document_id": "correct", "error": "rejected"},
    ],
)
def test_ingest_requires_the_document_acknowledgment(body):
    with (
        client_for(lambda _: httpx2.Response(200, json=body)) as client,
        pytest.raises(OnyxError, match="Onyx ingestion"),
    ):
        client.ingest(IngestDocument("correct", "T", "body", "http://example.test", "confluence"))


@pytest.mark.parametrize("field", [{"semantic_identifier": 1}, {"link": []}, {"score": False}])
def test_search_rejects_invalid_section_field_types(field):
    item = {"document_id": "a", "content": "body", **field}
    with (
        client_for(lambda _: httpx2.Response(200, json={"search_docs": [item]})) as client,
        pytest.raises(OnyxError, match="Invalid Onyx search response"),
    ):
        search(client)


def test_search_rejects_false_query_metadata():
    body = {"search_docs": [], "all_executed_queries": False}
    with (
        client_for(lambda _: httpx2.Response(200, json=body)) as client,
        pytest.raises(OnyxError, match="Invalid Onyx search response"),
    ):
        search(client)

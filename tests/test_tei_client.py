import json

import httpx2
import pytest

from ers.tei_client import TeiClient, TeiError


def test_rerank_request_body_and_scores_mapped_by_index():
    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == "http://tei.test/rerank"
        assert json.loads(request.content) == {"query": "q", "texts": ["a", "b"], "truncate": True}
        return httpx2.Response(200, json=[{"index": 1, "score": 0.9}, {"index": 0, "score": 0.1}])

    with httpx2.Client(transport=httpx2.MockTransport(handle)) as http:
        client = TeiClient("http://tei.test/", http=http)
        assert client.rerank("q", ["a", "b"]) == [0.1, 0.9]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"index": 0, "score": 0.2}],
        [{"index": 0, "score": 0.2}, {"index": 0, "score": 0.3}],
        [{"index": 0, "score": 0.2}, {"index": 2, "score": 0.3}],
        [{"index": 0, "score": 0.2}, {"index": True, "score": 0.3}],
        [{"index": 0, "score": 0.2}, {"index": 1, "score": "invalid"}],
    ],
)
def test_rejects_incomplete_or_invalid_scores(rows):
    with (
        httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=rows))
        ) as http,
        pytest.raises(TeiError, match="Invalid TEI rerank response"),
    ):
        TeiClient("http://tei.test", http=http).rerank("q", ["a", "b"])


@pytest.mark.parametrize("raw", ['[{"index":0,"score":NaN}]', "bad JSON"])
def test_rejects_nonfinite_scores_and_invalid_json(raw):
    with (
        httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200, content=raw))
        ) as http,
        pytest.raises(TeiError, match="Invalid TEI rerank response"),
    ):
        TeiClient("http://tei.test", http=http).rerank("q", ["a"])


def test_http_error_raises():
    with (
        httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(424, text="opaque body"))
        ) as http,
        pytest.raises(TeiError, match="424") as error,
    ):
        TeiClient("http://tei.test", http=http).rerank("q", ["a"])
    assert "opaque body" not in str(error.value)


def test_connection_error_raises():
    def handle(request):
        raise httpx2.ConnectError("down", request=request)

    with (
        httpx2.Client(transport=httpx2.MockTransport(handle)) as http,
        pytest.raises(TeiError, match="ConnectError"),
    ):
        TeiClient("http://tei.test", http=http).rerank("q", ["a"])


def test_invalid_endpoint_raises_a_safe_client_error():
    def handle(request):
        pytest.fail("An invalid endpoint should never reach the transport")

    with (
        httpx2.Client(transport=httpx2.MockTransport(handle)) as http,
        pytest.raises(TeiError, match="InvalidURL"),
    ):
        TeiClient("http://tei.test:invalid", http=http).rerank("q", ["a"])


def test_empty_texts_returns_empty_without_call():
    def handle(request):
        pytest.fail("TEI should not be called for zero passages")

    with httpx2.Client(transport=httpx2.MockTransport(handle)) as http:
        assert TeiClient("http://tei.test", http=http).rerank("q", []) == []

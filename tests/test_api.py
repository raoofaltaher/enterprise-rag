import httpx2
import pytest

from ers.api import create_app
from ers.onyx_client import OnyxAuthError, OnyxError
from ers.pipeline import RankedSection, SearchResult

pytestmark = pytest.mark.anyio


class Pipeline:
    def __init__(self, *, error=None, reranked=True, message=None):
        self.error = error
        self.reranked = reranked
        self.message = message
        self.calls = []

    def search(self, query, setup, top_k):
        self.calls.append((query, setup.name, top_k))
        if self.error is not None:
            raise self.error
        return SearchResult(
            [RankedSection("a", "Title", None, "Body", 0.7, 3)],
            ["a"],
            self.reranked,
            False,
            self.message,
            {"onyx": 1.0, "rerank": 2.0, "total": 3.0},
        )


async def search(pipeline, payload, base_url="http://127.0.0.1"):
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=create_app(pipeline)), base_url=base_url
    ) as http:
        return await http.post("/v1/search", json=payload)


async def test_search_returns_payload_and_uses_setup_s2():
    pipeline = Pipeline()
    response = await search(pipeline, {"query": "  question  "})
    assert response.status_code == 200
    assert pipeline.calls == [("question", "S2", 10)]
    assert response.json() == {
        "results": [
            {
                "document_id": "a",
                "title": "Title",
                "link": None,
                "content": "Body",
                "score": 0.7,
                "onyx_rank": 3,
            }
        ],
        "reranked": True,
        "message": None,
        "timings_ms": {"onyx": 1.0, "rerank": 2.0, "total": 3.0},
    }


@pytest.mark.parametrize("top_k", [0, -1, 51, False, 4.5, "1"])
async def test_top_k_bounds_and_type(top_k):
    pipeline = Pipeline()
    response = await search(pipeline, {"query": "question", "top_k": top_k})
    assert response.status_code == 422
    assert pipeline.calls == []


@pytest.mark.parametrize("query", ["", "   ", "x" * 2049, 1])
async def test_rejects_invalid_queries(query):
    pipeline = Pipeline()
    response = await search(pipeline, {"query": query})
    assert response.status_code == 422
    assert pipeline.calls == []


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (OnyxError("private upstream detail", status=500), "Onyx"),
        (OnyxAuthError("private upstream detail", status=401), "access token"),
    ],
)
async def test_onyx_error_gives_502_with_safe_detail(error, expected):
    response = await search(Pipeline(error=error), {"query": "question"})
    assert response.status_code == 502
    assert expected in response.json()["detail"]
    assert "private upstream detail" not in response.text


async def test_reranker_down_is_visible():
    response = await search(Pipeline(reranked=False, message="TEI down"), {"query": "question"})
    assert response.status_code == 200
    assert response.json()["reranked"] is False
    assert response.json()["message"] == "TEI down"


async def test_search_accepts_localhost():
    assert (
        await search(Pipeline(), {"query": "question"}, "http://localhost:8100")
    ).status_code == 200


async def test_search_rejects_nonlocal_host():
    pipeline = Pipeline()
    response = await search(pipeline, {"query": "question"}, "http://example.test")
    assert response.status_code == 400
    assert pipeline.calls == []

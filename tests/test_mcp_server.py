import mcp
import pytest

from ers.mcp_server import create_mcp_server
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


async def search(pipeline, payload):
    async with mcp.Client(create_mcp_server(pipeline)) as client:
        return await client.call_tool("search_reranked", payload)


async def test_tool_lists_its_query_and_top_k_schema():
    async with mcp.Client(create_mcp_server(Pipeline())) as client:
        tools = (await client.list_tools()).tools
    tool = next(tool for tool in tools if tool.name == "search_reranked")
    assert "query" in tool.input_schema["required"]
    assert tool.input_schema["properties"]["top_k"]["maximum"] == 50
    assert "reranker" in tool.description.lower()


async def test_call_returns_structured_payload_and_uses_s2():
    pipeline = Pipeline()
    result = await search(pipeline, {"query": "  question  "})
    assert not result.is_error
    assert pipeline.calls == [("question", "S2", 10)]
    assert result.structured_content == {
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


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "question", "top_k": 0},
        {"query": "question", "top_k": 51},
        {"query": "question", "top_k": -1},
        {"query": "question", "top_k": False},
        {"query": "question", "top_k": "10"},
        {"query": "   "},
        {"query": "x" * 2049},
    ],
)
async def test_bad_input_returns_tool_error(payload):
    pipeline = Pipeline()
    assert (await search(pipeline, payload)).is_error
    assert pipeline.calls == []


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (OnyxError("private upstream detail", 500), "Onyx"),
        (OnyxAuthError("private upstream detail", 401), "access token"),
    ],
)
async def test_onyx_error_returns_safe_tool_result(error, expected):
    result = await search(Pipeline(error=error), {"query": "question"})
    assert result.is_error
    content = " ".join(getattr(block, "text", "") for block in result.content)
    assert expected in content
    assert "private upstream detail" not in content


async def test_reranker_down_passes_through():
    result = await search(Pipeline(reranked=False, message="TEI down"), {"query": "question"})
    assert not result.is_error
    assert result.structured_content["reranked"] is False
    assert result.structured_content["message"] == "TEI down"

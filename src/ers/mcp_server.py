import asyncio
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ers._search_contract import DEFAULT_TOP_K, Query, TopK, onyx_error_detail
from ers.onyx_client import OnyxError
from ers.pipeline import Pipeline
from ers.setups import SERVICE_SETUP, get_setup


def create_mcp_server(pipeline: Pipeline) -> MCPServer:
    server = MCPServer("enterprise-rag")
    setup = get_setup(SERVICE_SETUP)

    @server.tool(
        name="search_reranked",
        description="Search the company knowledge base with the self-hosted reranker.",
        structured_output=True,
    )
    async def search_reranked(query: Query, top_k: TopK = DEFAULT_TOP_K) -> dict[str, Any]:
        try:
            result = await asyncio.to_thread(pipeline.search, query, setup, top_k)
        except OnyxError as error:
            raise ToolError(onyx_error_detail(error)) from None
        return result.to_payload(top_k)

    return server

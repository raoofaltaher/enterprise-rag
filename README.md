# Enterprise RAG

I built a Python search service that returns ranked evidence from enterprise documents. Onyx retrieves candidate passages, and a self-hosted BGE reranker orders them for the FastAPI endpoint and the `search_reranked` MCP tool.

## Results

| Setup | nDCG@10 | Median retrieval | Answer overall |
|---|---:|---:|---:|
| Hybrid search | 0.801 | 74 ms | 75.09% |
| Hybrid + GPU reranker | 0.852 | 394 ms | 71.62% |
| Haiku expansion + selection | 0.843 | 3,009 ms | 75.79% |
| Haiku expansion + selection + GPU reranker | 0.895 | 3,664 ms | 79.38% |

The registered retrieval hypothesis was confirmed on this 3,000-document synthetic slice. GPU reranking met the ranking threshold at 13.1% of the Haiku expansion and selection setup’s median latency and made zero query-time generative calls.

## How it works

![Enterprise RAG architecture with the live failover query, ranked source passage, and benchmark scores](assets/architecture.png)

Nine retrieval setups compared hybrid search, CPU and GPU reranking, and query expansion and document selection with Claude Haiku or local Qwen3. Across eight answer setups, Haiku generated cited answers from saved passages and Sonnet graded 1,056 answers, including questions the corpus could not answer. [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)

## Quickstart

You need Docker Compose with NVIDIA GPU access and `uv`. From the checkout, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`. Use a dedicated demo stack because the load command replaces the indexed corpus.

```sh
uv run --locked ers setup --profile gpu --profile service
uv run --locked --env-file .env ers load
uv run --locked --env-file .env ers search "In the regional failover policy draft, what is the priority order for failure signals?" --setup S2 --top-k 5
```

The expected top source is **Draft Spec: Policy Engine Extensions for Regional Failover Automation**.

## Try it over MCP

Codex and Claude Code can connect directly to `http://127.0.0.1:8101/mcp`.

```sh
codex mcp add enterprise-rag --url http://127.0.0.1:8101/mcp
claude mcp add --transport http --scope local enterprise-rag http://127.0.0.1:8101/mcp
```

Check `/mcp` and ask `search_reranked` the failover question above. In Codex Desktop, restart MCP servers from Settings after adding the connection. [Codex setup](https://learn.chatgpt.com/docs/extend/mcp?surface=cli) · [Claude Code setup](https://code.claude.com/docs/en/mcp)

<details>
<summary>See the Claude Code demo</summary>

![Claude Code called search_reranked and ranked the regional failover policy first](assets/mcp-demo.png)

</details>

<details>
<summary>Claude Desktop configuration</summary>

Install Node.js and merge this entry into the existing `mcpServers` object in `%APPDATA%\Claude\claude_desktop_config.json`. Restart Claude Desktop after saving. [Claude Desktop local MCP setup](https://support.claude.com/en/articles/10949351-getting-started-with-local-mcp-servers-on-claude-desktop)

```json
{
  "mcpServers": {
    "enterprise-rag": {
      "command": "cmd.exe",
      "args": ["/c", "npx", "-y", "mcp-remote@0.18.0", "http://127.0.0.1:8101/mcp", "--allow-http"]
    }
  }
}
```

On macOS, use `npx` as the command, drop the first two arguments, and edit `~/Library/Application Support/Claude/claude_desktop_config.json`.

</details>

Keep the unauthenticated REST and MCP endpoints bound to loopback.

## Scope and credits

The scores describe this synthetic corpus slice and judging setup. An enterprise pilot would also measure duplicate and outdated content and check document access with representative users.

This showcase uses the [MIT License](LICENSE). It builds on [Onyx Community Edition](https://github.com/onyx-dot-app/onyx) and [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), both MIT. [Hugging Face TEI](https://github.com/huggingface/text-embeddings-inference), [BAAI BGE reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3), and [Qwen3 GGUF](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) use Apache 2.0.

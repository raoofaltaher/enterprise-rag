import os

import httpx2
import mcp
import pytest

from ers.bench.dataset import (
    BENCH_DIR,
    BENCH_PARQUET,
    CORPUS_FILE,
    SLICE_SOURCES,
    doc_ids_by_source,
    read_corpus_ids,
    read_documents,
    read_questions,
    retrieval_questions,
    verify_bench_code,
)
from ers.bench.loader import LoadReport, load_documents
from ers.cli import build_pipeline
from ers.config import load_settings
from ers.onyx_admin import HAIKU, LOCAL, OnyxAdmin
from ers.setups import SETUPS, OnyxLlm, Reranker

pytestmark = pytest.mark.stack


@pytest.fixture(scope="module")
def settings():
    return load_settings()


@pytest.fixture(scope="module")
def parquet_path(settings):
    path = settings.data_dir / BENCH_PARQUET
    assert path.is_file(), "Run ers load to cache the pinned benchmark Parquet file"
    return path


@pytest.fixture(scope="module")
def question(parquet_path):
    verify_bench_code(BENCH_DIR)
    by_source = doc_ids_by_source(parquet_path)
    slice_ids = set().union(*(by_source[source] for source in SLICE_SOURCES))
    eligible = retrieval_questions(
        read_questions(BENCH_DIR / "questions.jsonl"), slice_ids, SLICE_SOURCES
    )
    assert eligible, "The benchmark slice has no retrieval questions"
    return eligible[0]


@pytest.fixture(scope="module")
def pipeline(settings):
    with build_pipeline(settings) as live:
        yield live


@pytest.fixture(scope="module")
def onyx_admin(settings):
    return OnyxAdmin(settings.onyx_url, settings.onyx_pat)


@pytest.fixture
def local_models(onyx_admin):
    assert onyx_admin.active_models() == (HAIKU.model_name, HAIKU.model_name)
    try:
        onyx_admin.use_models(LOCAL)
        assert onyx_admin.active_models() == (LOCAL.model_name, LOCAL.model_name)
        yield
    finally:
        onyx_admin.use_models(HAIKU)
        assert onyx_admin.active_models() == (HAIKU.model_name, HAIKU.model_name)


def test_load_skips_first_twenty_indexed_documents(pipeline, parquet_path):
    first_ids = set(read_corpus_ids(CORPUS_FILE)[:20])
    assert len(first_ids) == 20
    assert first_ids <= pipeline.onyx.list_ingested_ids(), (
        "Load the M1 corpus before running smoke tests"
    )
    documents = read_documents(parquet_path, SLICE_SOURCES, first_ids)
    assert {document.doc_id for document in documents} == first_ids
    assert load_documents(pipeline.onyx, documents) == LoadReport(skipped_existing=20)


def assert_ranked(pipeline, question, setup):
    result = pipeline.search(question.question, setup)
    assert result.sections
    if setup.reranker is not Reranker.NONE:
        assert result.reranked, result.message
    if setup.llm_selection_docs is not None:
        assert not result.selection_failed


@pytest.mark.parametrize(
    "setup", [s for s in SETUPS if s.onyx_llm is not OnyxLlm.LOCAL], ids=lambda s: s.name
)
def test_retrieval_setup(pipeline, question, setup, onyx_admin):
    if setup.onyx_llm is OnyxLlm.HAIKU:
        assert onyx_admin.active_models() == (HAIKU.model_name, HAIKU.model_name)
    assert_ranked(pipeline, question, setup)


@pytest.mark.skipif(
    os.environ.get("ERS_SMOKE_LOCAL") != "1", reason="Requires the local-llm profile"
)
@pytest.mark.parametrize(
    "setup", [s for s in SETUPS if s.onyx_llm is OnyxLlm.LOCAL], ids=lambda s: s.name
)
def test_local_retrieval_setup(pipeline, question, setup, local_models):
    assert_ranked(pipeline, question, setup)


def test_onyx_advertises_reachable_oauth_urls(settings):
    origin = settings.onyx_url.rstrip("/").removesuffix("/api")
    authorization_server = f"{origin}/api/oauth-provider"
    with httpx2.Client(base_url=origin, trust_env=False) as client:
        resource = client.get("/.well-known/oauth-protected-resource/mcp")
        resource.raise_for_status()
        server = client.get("/.well-known/oauth-authorization-server")
        server.raise_for_status()
    assert resource.json()["resource"].rstrip("/") == f"{origin}/mcp"
    assert resource.json()["authorization_servers"] == [authorization_server]
    metadata = server.json()
    assert metadata["issuer"] == authorization_server
    assert metadata["authorization_endpoint"] == f"{authorization_server}/authorize"
    assert metadata["token_endpoint"] == f"{authorization_server}/token"


@pytest.mark.anyio
async def test_rest_and_mcp_return_the_same_reranked_sections(question):
    request = {"query": question.question, "top_k": 5}
    async with httpx2.AsyncClient(timeout=60, trust_env=False) as http:
        response = await http.post("http://127.0.0.1:8100/v1/search", json=request)
    response.raise_for_status()
    rest = response.json()

    async with mcp.Client("http://127.0.0.1:8101/mcp") as client:
        result = await client.call_tool("search_reranked", request)
    assert not result.is_error, result.content
    tool = result.structured_content
    assert tool is not None
    assert rest["reranked"] and tool["reranked"]
    assert len(rest["results"]) == 5
    assert rest["message"] is None and tool["message"] is None
    for position, (rest_row, tool_row) in enumerate(
        zip(rest["results"], tool["results"], strict=True), start=1
    ):
        mismatched = {key for key in rest_row.keys() - {"score"} if rest_row[key] != tool_row[key]}
        assert not mismatched, f"Section {position} differs in {sorted(mismatched)}"
        assert tool_row["score"] == pytest.approx(rest_row["score"], abs=1e-3), (
            f"Section {position}"
        )

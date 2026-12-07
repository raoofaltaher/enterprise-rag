import pytest

from ers.onyx_client import OnyxSearchResponse, OnyxSection
from ers.pipeline import Pipeline, order_sections, unique_document_ids
from ers.setups import Reranker, get_setup
from ers.tei_client import TeiError


def section(doc_id, rank, score):
    return OnyxSection(doc_id, f"Title {doc_id}", None, f"text {doc_id}", score, rank)


SECTIONS = [section("a", 1, 0.2), section("b", 2, 0.3), section("c", 3, 0.4)]


class FakeOnyx:
    def __init__(self, selected=None, sections=None):
        self.selected = selected
        self.sections = SECTIONS if sections is None else sections
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return OnyxSearchResponse(self.sections, self.selected, [], 0)


class FakeTei:
    def rerank(self, query, texts):
        assert query == "query"
        assert texts == ["text a", "text b", "text c"]
        return [0.1, 0.9, 0.5]


def test_onyx_order_and_scores_without_reranker():
    ordered = order_sections(list(reversed(SECTIONS)), None, None)
    assert [row.document_id for row in ordered] == ["a", "b", "c"]
    assert [row.score for row in ordered] == [0.2, 0.3, 0.4]


def test_rerank_order_uses_scores():
    ordered = order_sections(SECTIONS, [0.1, 0.9, 0.5], None)
    assert [row.document_id for row in ordered] == ["b", "c", "a"]
    assert [row.score for row in ordered] == [0.9, 0.5, 0.1]


def test_rerank_tie_keeps_onyx_rank():
    ordered = order_sections(list(reversed(SECTIONS)), [1, 1, 1], None)
    assert [row.onyx_rank for row in ordered] == [1, 2, 3]


@pytest.mark.parametrize(
    ("scores", "selected", "ids"),
    [
        (None, {"c"}, ["c", "a", "b"]),
        ([0.1, 0.9, 0.5], {"a", "c"}, ["c", "a", "b"]),
        (None, {"unknown"}, ["a", "b", "c"]),
    ],
)
def test_selection_partitions_the_ranked_sections(scores, selected, ids):
    assert [row.document_id for row in order_sections(SECTIONS, scores, selected)] == ids


def test_unique_document_ids_keeps_first():
    rows = order_sections([SECTIONS[0], SECTIONS[1], section("a", 3, 0.1)], None, None)
    assert unique_document_ids(rows) == ["a", "b"]


def test_search_calls_onyx_with_setup_switches():
    onyx = FakeOnyx(["a"])
    Pipeline(onyx, {Reranker.GPU: FakeTei()}).search("query", get_setup("S6"))
    assert onyx.calls == [
        (
            "query",
            {"run_query_expansion": True, "num_docs_fed_to_llm_selection": 20, "num_hits": 50},
        )
    ]


def test_tei_down_falls_back_visibly():
    class OfflineTei:
        def rerank(self, query, texts):
            raise TeiError("down")

    result = Pipeline(FakeOnyx(), {Reranker.GPU: OfflineTei()}).search("query", get_setup("S2"))
    assert result.reranked is False
    assert "down" in result.message
    assert result.document_ids == ["a", "b", "c"]


def test_selection_failed_flag():
    result = Pipeline(FakeOnyx(), {}).search("query", get_setup("S5"))
    assert result.selection_failed is True
    assert result.document_ids == ["a", "b", "c"]


@pytest.mark.parametrize("setup", ["S6", "S6-local"])
def test_null_selection_keeps_onyx_order_with_reranker(setup):
    class UnneededTei:
        def rerank(self, query, texts):
            pytest.fail("Failed selection should use the Onyx order immediately")

    result = Pipeline(FakeOnyx(), {Reranker.GPU: UnneededTei()}).search("query", get_setup(setup))
    assert result.selection_failed and not result.reranked
    assert result.document_ids == ["a", "b", "c"]
    assert [row.score for row in result.sections] == [0.2, 0.3, 0.4]
    assert "selection" in result.message


def test_unavailable_reranker_keeps_onyx_order_with_selection():
    class OfflineTei:
        def rerank(self, query, texts):
            raise TeiError("offline")

    result = Pipeline(FakeOnyx(["c"]), {Reranker.GPU: OfflineTei()}).search(
        "query", get_setup("S6")
    )
    assert not result.selection_failed and not result.reranked
    assert result.document_ids == ["a", "b", "c"]
    assert "offline" in result.message


def test_timings():
    readings = iter([0, 1, 1, 3, 3.5])
    result = Pipeline(FakeOnyx(), {Reranker.GPU: FakeTei()}, clock=lambda: next(readings)).search(
        "query", get_setup("S2")
    )
    assert result.timings_ms == {"onyx": 1000.0, "rerank": 2000.0, "total": 3500.0}


def test_payload_respects_top_k():
    result = Pipeline(FakeOnyx(), {Reranker.GPU: FakeTei()}).search("query", get_setup("S2"))
    payload = result.to_payload(2)
    assert set(payload) == {"results", "message", "reranked", "timings_ms"}
    assert [row["document_id"] for row in payload["results"]] == ["b", "c"]
    assert set(payload["results"][0]) == {
        "document_id",
        "title",
        "link",
        "content",
        "score",
        "onyx_rank",
    }
    assert payload["reranked"] is True


def test_document_cutoff_counts_unique_ids_independently_of_sections():
    rows = [section("a", 1, 1), section("a", 2, 0.9), section("b", 3, 0.8)]
    result = Pipeline(FakeOnyx(sections=rows), {}).search("query", get_setup("S1"), top_k=2)
    assert [row.document_id for row in result.sections] == ["a", "a"]
    assert result.document_ids == ["a", "b"]


def test_no_candidates_does_not_call_reranker():
    class NoTei:
        def rerank(self, query, texts):
            pytest.fail("TEI should not be called for an empty candidate list")

    result = Pipeline(FakeOnyx(sections=[]), {Reranker.GPU: NoTei()}).search(
        "query", get_setup("S2")
    )
    assert result.reranked is False
    assert result.sections == []
    assert result.message is None

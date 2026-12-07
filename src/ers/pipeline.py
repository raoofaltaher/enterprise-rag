import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Self

from ers.onyx_client import OnyxClient, OnyxSection
from ers.setups import Reranker, Setup
from ers.tei_client import TeiClient, TeiError


@dataclass(frozen=True)
class RankedSection:
    document_id: str
    title: str
    link: str | None
    content: str
    score: float | None
    onyx_rank: int


@dataclass(frozen=True)
class SearchResult:
    sections: list[RankedSection]
    document_ids: list[str]
    reranked: bool
    selection_failed: bool
    message: str | None
    timings_ms: dict[str, float]

    def to_payload(self, top_k: int) -> dict:
        return {
            "results": [asdict(section) for section in self.sections[:top_k]],
            "reranked": self.reranked,
            "message": self.message,
            "timings_ms": self.timings_ms,
        }


def order_sections(
    sections: Sequence[OnyxSection],
    rerank_scores: Sequence[float] | None,
    selected_ids: Collection[str] | None,
) -> list[RankedSection]:
    if rerank_scores is None:
        pairs = [
            (section, section.score) for section in sorted(sections, key=lambda s: s.onyx_rank)
        ]
    else:
        pairs = sorted(
            zip(sections, rerank_scores, strict=True), key=lambda p: (-p[1], p[0].onyx_rank)
        )
    ranked = [
        RankedSection(
            section.document_id,
            section.title,
            section.link,
            section.content,
            score,
            section.onyx_rank,
        )
        for section, score in pairs
    ]
    if selected_ids:
        selected = set(selected_ids)
        ranked.sort(key=lambda section: section.document_id not in selected)
    return ranked


def unique_document_ids(sections: Sequence[RankedSection]) -> list[str]:
    return list(dict.fromkeys(section.document_id for section in sections))


class Pipeline:
    def __init__(
        self,
        onyx: OnyxClient,
        rerankers: Mapping[Reranker, TeiClient],
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.onyx = onyx
        self.rerankers = rerankers
        self._clock = clock

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.onyx.close()
        for reranker in self.rerankers.values():
            reranker.close()

    def search(self, query: str, setup: Setup, top_k: int = 10) -> SearchResult:
        started = self._clock()
        response = self.onyx.search(
            query,
            run_query_expansion=setup.run_query_expansion,
            num_docs_fed_to_llm_selection=setup.llm_selection_docs,
            num_hits=50,
        )
        onyx_ms = (self._clock() - started) * 1000
        selection_requested = setup.llm_selection_docs is not None
        selected_ids = response.llm_selected_doc_ids if selection_requested else None
        selection_failed = selection_requested and selected_ids is None
        scores = None
        message = "Onyx document selection failed" if selection_failed else None
        rerank_ms = 0.0

        if setup.reranker is not Reranker.NONE and response.sections and not selection_failed:
            reranker = self.rerankers.get(setup.reranker)
            if reranker is None:
                message = f"TEI {setup.reranker.value} is not configured"
            else:
                rerank_started = self._clock()
                try:
                    scores = reranker.rerank(
                        query, [section.content for section in response.sections]
                    )
                except TeiError as error:
                    message = f"Reranker unavailable: {error}"
                rerank_ms = (self._clock() - rerank_started) * 1000

        ordered = order_sections(
            response.sections, scores, selected_ids if message is None else None
        )
        document_ids = unique_document_ids(ordered)[:top_k]
        return SearchResult(
            sections=ordered[:top_k],
            document_ids=document_ids,
            reranked=scores is not None,
            selection_failed=selection_failed,
            message=message,
            timings_ms={
                "onyx": onyx_ms,
                "rerank": rerank_ms,
                "total": (self._clock() - started) * 1000,
            },
        )

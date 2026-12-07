import math
import time
from dataclasses import dataclass
from urllib.parse import quote

import httpx2

_INGESTION = "/onyx-api/ingestion"


@dataclass(frozen=True)
class OnyxSection:
    document_id: str
    title: str
    link: str | None
    content: str
    score: float | None
    onyx_rank: int


@dataclass(frozen=True)
class OnyxSearchResponse:
    sections: list[OnyxSection]
    llm_selected_doc_ids: list[str] | None
    executed_queries: list[str]
    elapsed_ms: float


@dataclass(frozen=True)
class IngestDocument:
    id: str
    title: str
    content: str
    link: str
    source_type: str


class OnyxError(Exception):
    def __init__(self, message: str, status: int | None = None):
        self.status = status
        super().__init__(message)


class OnyxAuthError(OnyxError):
    pass


def _string_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _section(row: dict, rank: int) -> OnyxSection:
    doc_id = row["document_id"]
    content = row["content"]
    semantic_title = row.get("semantic_identifier")
    title = row.get("title")
    link = row.get("link")
    score = row.get("score")
    if not isinstance(doc_id, str) or not doc_id.strip() or not isinstance(content, str):
        raise TypeError
    if any(
        value is not None and not isinstance(value, str) for value in (semantic_title, title, link)
    ):
        raise TypeError
    if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
        raise TypeError
    return OnyxSection(doc_id, semantic_title or title or "", link, content, score, rank)


class OnyxClient:
    def __init__(
        self, base_url: str, token: str, http: httpx2.Client | None = None, timeout_s: float = 120.0
    ):
        self._base = base_url.rstrip("/")
        self._token = token
        self._http = http if http is not None else httpx2.Client(trust_env=False)
        self._owns_client = http is None
        self._timeout_s = timeout_s

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def _request(self, method: str, path: str, *, ignore_missing: bool = False, **kwargs):
        try:
            response = self._http.request(
                method,
                self._base + path,
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=self._timeout_s,
                **kwargs,
            )
        except (httpx2.RequestError, httpx2.InvalidURL) as error:
            raise OnyxError(f"{method} {path}: {type(error).__name__}") from None
        status = response.status_code
        if status in (401, 403):
            raise OnyxAuthError(
                f"{method} {path}: HTTP {status}. Check the Onyx personal access token and its permissions.",
                status,
            )
        if not response.is_success and not (ignore_missing and status == 404):
            raise OnyxError(f"{method} {path}: HTTP {status}", status)
        return response

    def search(
        self,
        query: str,
        *,
        run_query_expansion: bool,
        num_docs_fed_to_llm_selection: int | None,
        num_hits: int = 50,
    ) -> OnyxSearchResponse:
        payload = {
            "search_query": query,
            "num_hits": num_hits,
            "include_content": True,
            "run_query_expansion": run_query_expansion,
            "stream": False,
        }
        if num_docs_fed_to_llm_selection is not None:
            payload["num_docs_fed_to_llm_selection"] = num_docs_fed_to_llm_selection
        started = time.perf_counter()
        response = self._request("POST", "/search/send-search-message", json=payload)
        elapsed_ms = (time.perf_counter() - started) * 1000
        try:
            body = response.json()
            if body.get("error") is not None:
                message = str(body["error"])
                if self._token:
                    message = message.replace(self._token, "[redacted]")
                raise OnyxError(f"Onyx search: {message}", response.status_code)
            rows = body["search_docs"]
            selected = body.get("llm_selected_doc_ids")
            queries = body.get("all_executed_queries")
            if queries is None:
                queries = []
            if not isinstance(rows, list) or not _string_list(queries):
                raise TypeError
            if selected is not None and not _string_list(selected):
                raise TypeError
            sections = [_section(row, rank) for rank, row in enumerate(rows, 1)]
            return OnyxSearchResponse(sections, selected, queries, elapsed_ms)
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
            raise OnyxError("Invalid Onyx search response", response.status_code) from None

    def ingest(self, doc: IngestDocument) -> None:
        response = self._request(
            "POST",
            _INGESTION,
            json={
                "document": {
                    "id": doc.id,
                    "semantic_identifier": doc.title,
                    "title": doc.title,
                    "sections": [{"text": doc.content, "link": doc.link}],
                    "metadata": {"bench_source_type": doc.source_type},
                }
            },
        )

        try:
            body = response.json()
        except ValueError:
            raise OnyxError("Invalid Onyx ingestion response", response.status_code) from None
        if not isinstance(body, dict) or body.get("error") is not None:
            raise OnyxError("Onyx ingestion did not confirm success", response.status_code)
        if body.get("document_id") != doc.id:
            raise OnyxError(f"Onyx ingestion did not confirm {doc.id}", response.status_code)

    def list_ingested_ids(self) -> set[str]:
        response = self._request("GET", _INGESTION)
        try:
            body = response.json()
            if not isinstance(body, list):
                raise TypeError
            ids = [doc["document_id"] for doc in body]
            if not all(isinstance(doc_id, str) and doc_id.strip() for doc_id in ids):
                raise TypeError
            return set(ids)
        except (KeyError, TypeError, ValueError):
            raise OnyxError("Invalid Onyx ingestion list", response.status_code) from None

    def delete(self, doc_id: str) -> None:
        self._request("DELETE", f"{_INGESTION}/{quote(doc_id, safe='')}", ignore_missing=True)

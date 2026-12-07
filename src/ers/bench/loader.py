import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from ers.bench.dataset import BenchDocument
from ers.onyx_client import IngestDocument, OnyxAuthError, OnyxClient, OnyxError

DOC_LINK_BASE = "https://redwood-inference.example/docs/"


@dataclass
class LoadReport:
    sent: int = 0
    skipped_existing: int = 0
    skipped_empty: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)


def to_ingest_document(doc: BenchDocument) -> IngestDocument:
    return IngestDocument(
        doc.doc_id, doc.title, doc.content or "", DOC_LINK_BASE + doc.doc_id, doc.source_type
    )


def load_documents(
    client: OnyxClient, docs: Iterable[BenchDocument], concurrency: int = 4
) -> LoadReport:
    if concurrency < 1:
        raise ValueError("Concurrency must be positive")
    existing = set(client.list_ingested_ids())
    report = LoadReport()
    pending: dict[Future[None], str] = {}

    def collect() -> None:
        completed, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in completed:
            doc_id = pending.pop(future)
            try:
                future.result()
            except OnyxAuthError:
                raise
            except OnyxError as error:
                report.failed.append((doc_id, str(error)))
            else:
                report.sent += 1

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        try:
            for doc in docs:
                if doc.doc_id in existing:
                    report.skipped_existing += 1
                elif not doc.content or not doc.content.strip():
                    report.skipped_empty += 1
                else:
                    existing.add(doc.doc_id)
                    pending[pool.submit(client.ingest, to_ingest_document(doc))] = doc.doc_id
                    if len(pending) == concurrency:
                        collect()
            while pending:
                collect()
        finally:
            for future in pending:
                future.cancel()
    report.failed.sort()
    return report


def prune_documents(client: OnyxClient, keep_ids: set[str]) -> list[str]:
    extra_ids = sorted(client.list_ingested_ids() - keep_ids)
    for doc_id in extra_ids:
        client.delete(doc_id)
    return extra_ids


def wait_until_searchable(
    client: OnyxClient,
    docs: Sequence[BenchDocument],
    attempts: int = 12,
    delay_s: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    if attempts < 1:
        raise ValueError("Search attempts must be positive")

    def found(doc: BenchDocument) -> bool:
        response = client.search(
            doc.title, run_query_expansion=False, num_docs_fed_to_llm_selection=None, num_hits=10
        )
        return any(section.document_id == doc.doc_id for section in response.sections[:10])

    missing = list(docs)
    for attempt in range(attempts):
        missing = [doc for doc in missing if not found(doc)]
        if not missing:
            break
        if attempt + 1 < attempts:
            sleep(delay_s)
    return [doc.doc_id for doc in missing]

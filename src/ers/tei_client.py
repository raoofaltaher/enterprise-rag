import math
from collections.abc import Sequence

import httpx2


class TeiError(Exception):
    pass


class TeiClient:
    def __init__(
        self, base_url: str, http: httpx2.Client | None = None, timeout_s: float = 30.0
    ) -> None:
        self._base = base_url.rstrip("/")
        self._http = http if http is not None else httpx2.Client(trust_env=False)
        self._owns_client = http is None
        self._timeout_s = timeout_s

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        try:
            response = self._http.post(
                f"{self._base}/rerank",
                json={"query": query, "texts": list(texts), "truncate": True},
                timeout=self._timeout_s,
            )
        except (httpx2.RequestError, httpx2.InvalidURL) as error:
            raise TeiError(f"TEI request failed: {type(error).__name__}") from None
        if not response.is_success:
            raise TeiError(f"TEI rerank returned HTTP {response.status_code}")
        try:
            return _scores_by_index(response.json(), len(texts))
        except (KeyError, OverflowError, TypeError, ValueError):
            raise TeiError("Invalid TEI rerank response") from None


def _scores_by_index(body: object, count: int) -> list[float]:
    if not isinstance(body, list) or len(body) != count:
        raise ValueError
    scores: dict[int, float] = {}
    for row in body:
        index = row["index"]
        score = row["score"]
        if type(index) is not int or type(score) not in (float, int):
            raise TypeError
        if not 0 <= index < count or index in scores or not math.isfinite(score):
            raise ValueError
        scores[index] = float(score)
    return [scores[index] for index in range(count)]

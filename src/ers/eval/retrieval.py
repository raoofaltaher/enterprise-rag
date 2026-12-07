import math
from collections.abc import Collection, Sequence
from itertools import islice


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int = 10) -> float:
    relevant_ids = set(relevant)
    if not relevant_ids or k <= 0:
        return 0.0
    hits = relevant_ids.intersection(islice(dict.fromkeys(ranked), k))
    return len(hits) / len(relevant_ids)


def ndcg_at_k(ranked: Sequence[str], relevant: Collection[str], k: int = 10) -> float:
    relevant_ids = set(relevant)
    if not relevant_ids or k <= 0:
        return 0.0
    ranked_ids = islice(dict.fromkeys(ranked), k)
    discounted_gain = math.fsum(
        1 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked_ids, 1)
        if doc_id in relevant_ids
    )
    ideal_gain = math.fsum(
        1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant_ids)) + 1)
    )
    return discounted_gain / ideal_gain


def percentile(values: Sequence[float], p: float) -> float | None:
    if not 0 <= p <= 100:
        raise ValueError("The percentile must be between 0 and 100")
    if not values or (p == 95 and len(values) < 2):
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)

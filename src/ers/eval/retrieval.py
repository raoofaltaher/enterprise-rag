import math
import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from itertools import islice
from statistics import fmean

NDCG_RATIO_MIN = 0.95
CI_LOW_MIN = -0.05
LATENCY_RATIO_MAX = 0.5
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261202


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


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = 0.95,
) -> tuple[float, float]:
    if not a or len(a) != len(b):
        raise ValueError("The bootstrap requires nonempty paired samples of equal length")
    if resamples < 1 or not 0 < confidence < 1:
        raise ValueError("Use a positive resample count and a confidence between 0 and 1")

    differences = [left - right for left, right in zip(a, b, strict=True)]
    rng = random.Random(seed)
    count = len(differences)
    means = [
        fmean(differences[rng.randrange(count)] for _ in range(count)) for _ in range(resamples)
    ]
    if len(means) == 1:
        return means[0], means[0]
    low = percentile(means, 50 * (1 - confidence))
    high = percentile(means, 50 * (1 + confidence))
    assert low is not None and high is not None
    return low, high


@dataclass(frozen=True)
class Verdict:
    confirmed: bool
    ndcg_ratio: float
    ci_low: float
    ci_high: float
    latency_ratio: float
    reasons: list[str]
    paired_questions: int = 0


def hypothesis_verdict(
    s2_ndcg: Sequence[float],
    s5_ndcg: Sequence[float],
    s2_p50_ms: float,
    s5_p50_ms: float,
    *,
    ndcg_means: tuple[float | None, float | None] | None = None,
) -> Verdict:
    reasons = []
    if s2_ndcg or s5_ndcg:
        ci_low, ci_high = paired_bootstrap_ci(s2_ndcg, s5_ndcg)
    else:
        ci_low = ci_high = math.nan
        reasons.append("No paired S2 and S5 results")
    if ndcg_means is not None:
        s2_mean, s5_mean = ndcg_means
    elif s2_ndcg:
        s2_mean, s5_mean = fmean(s2_ndcg), fmean(s5_ndcg)
    else:
        s2_mean = s5_mean = None
    ndcg_ratio = (
        s2_mean / s5_mean
        if s2_mean is not None and s5_mean is not None and s5_mean > 0
        else math.nan
    )
    latency_ratio = s2_p50_ms / s5_p50_ms if s5_p50_ms > 0 else math.nan
    if not math.isfinite(ndcg_ratio):
        reasons.append("The nDCG@10 ratio is undefined")
    elif ndcg_ratio < NDCG_RATIO_MIN and not math.isclose(
        ndcg_ratio, NDCG_RATIO_MIN, rel_tol=0, abs_tol=1e-12
    ):
        reasons.append(f"S2 mean nDCG@10 is below {NDCG_RATIO_MIN:.0%} of S5")
    if ci_low < CI_LOW_MIN and not math.isclose(ci_low, CI_LOW_MIN, rel_tol=0, abs_tol=1e-12):
        reasons.append(f"The paired nDCG@10 interval starts below {CI_LOW_MIN}")
    if not math.isfinite(latency_ratio):
        reasons.append("The p50 latency ratio is undefined")
    elif latency_ratio > LATENCY_RATIO_MAX and not math.isclose(
        latency_ratio, LATENCY_RATIO_MAX, rel_tol=0, abs_tol=1e-12
    ):
        reasons.append(f"S2 p50 latency exceeds {LATENCY_RATIO_MAX:.0%} of S5")
    return Verdict(not reasons, ndcg_ratio, ci_low, ci_high, latency_ratio, reasons, len(s2_ndcg))

import math

import pytest

from ers.eval.retrieval import ndcg_at_k, percentile, recall_at_k


def test_recall_perfect():
    assert recall_at_k(["a", "b"], {"a", "b"}) == 1.0


def test_recall_partial_and_cutoff():
    ranked = ["c", "a", *(f"n{i}" for i in range(9)), "b"]
    assert recall_at_k(ranked, {"a", "b"}) == 0.5


def test_recall_empty_ranked():
    assert recall_at_k([], {"a"}) == 0.0


def test_ndcg_perfect():
    assert ndcg_at_k(["a", "b", "c"], {"a", "b"}) == 1.0


def test_ndcg_hand_computed():
    assert ndcg_at_k(["x", "a"], {"a"}) == pytest.approx(1 / math.log2(3), abs=1e-9)


def test_ndcg_no_relevant_found():
    assert ndcg_at_k(["c"], {"a"}) == 0.0


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k])
def test_first_occurrence_counts_once(metric):
    assert metric(["a", "a", "b"], {"a", "b"}, k=2) == 1.0
    assert metric(["a", "a", "b"], {"a", "b"}, k=0) == 0.0
    assert metric(["a"], set()) == 0.0


def test_percentile_median_and_p95():
    assert percentile([4, 2, 1, 3], 50) == 2.5
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


def test_percentile_small_samples():
    assert percentile([], 50) is None
    assert percentile([7.0], 95) is None
    assert percentile([7.0], 50) == 7.0


@pytest.mark.parametrize("p", [-1, 101, math.nan])
def test_percentile_requires_a_valid_percentage(p):
    with pytest.raises(ValueError, match="percentile"):
        percentile([1, 2], p)

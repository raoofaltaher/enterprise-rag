import math

import pytest

from ers.eval.retrieval import (
    hypothesis_verdict,
    ndcg_at_k,
    paired_bootstrap_ci,
    percentile,
    recall_at_k,
)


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


def test_bootstrap_identical_is_zero():
    samples = [0.3, 0.7, 0.2]
    assert paired_bootstrap_ci(samples, samples) == (0.0, 0.0)


def test_bootstrap_is_deterministic():
    a, b = [0.1, 0.9, 0.8], [0.2, 0.5, 0.4]
    expected = paired_bootstrap_ci(a, b, resamples=500)
    assert paired_bootstrap_ci(a, b, resamples=500) == expected
    assert expected[0] <= 0.2333 <= expected[1]


@pytest.mark.parametrize(("a", "b"), [([1.0, 0.5], [1.0]), ([], [])])
def test_bootstrap_requires_nonempty_pairs(a, b):
    with pytest.raises(ValueError, match="paired"):
        paired_bootstrap_ci(a, b)


@pytest.mark.parametrize("kwargs", [{"resamples": 0}, {"confidence": 1.0}, {"confidence": 0.0}])
def test_bootstrap_requires_a_valid_interval(kwargs):
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.5], [0.7], **kwargs)


def test_verdict_confirmed():
    verdict = hypothesis_verdict([0.9, 0.8], [0.9, 0.8], 400, 1000)
    assert verdict.confirmed
    assert verdict.latency_ratio == 0.4
    assert verdict.reasons == []


def test_verdict_quality_too_low():
    verdict = hypothesis_verdict([0.5] * 3, [1.0] * 3, 400, 1000)
    assert not verdict.confirmed
    assert any("nDCG" in reason for reason in verdict.reasons)


def test_verdict_latency_too_high():
    verdict = hypothesis_verdict([1.0], [1.0], 600, 1000)
    assert not verdict.confirmed
    assert any("latency" in reason for reason in verdict.reasons)


def test_verdict_counts_each_threshold_at_equality():
    verdict = hypothesis_verdict([0.95], [1.0], 500, 1000)
    assert verdict.confirmed
    assert verdict.ci_low == pytest.approx(-0.05)


def test_verdict_quality_boundary_uses_float_safe_equality():
    assert hypothesis_verdict([0.5035], [0.53], 500, 1000).confirmed
    assert not hypothesis_verdict([0.503499], [0.53], 500, 1000).confirmed


def test_disjoint_pairs_keep_independent_ratios_visible():
    verdict = hypothesis_verdict([], [], 500, 1000, ndcg_means=(0.75, 0.5))
    assert not verdict.confirmed
    assert (verdict.ndcg_ratio, verdict.latency_ratio, verdict.paired_questions) == (1.5, 0.5, 0)
    assert math.isnan(verdict.ci_low)


def test_verdict_cannot_confirm_with_no_comparable_data():
    verdict = hypothesis_verdict([], [], 0, 0)
    assert not verdict.confirmed
    assert verdict.reasons


def test_verdict_reports_undefined_baseline_ratios():
    verdict = hypothesis_verdict([0.0], [0.0], 0, 0)
    assert not verdict.confirmed
    assert math.isnan(verdict.ndcg_ratio)
    assert math.isnan(verdict.latency_ratio)
    assert len(verdict.reasons) == 2

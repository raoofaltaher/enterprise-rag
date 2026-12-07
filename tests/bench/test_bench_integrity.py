import pytest

from ers.bench.dataset import verify_bench_code


def test_rejects_an_incomplete_benchmark_checkout(tmp_path):
    checkout = tmp_path / "EnterpriseRAG-Bench"
    checkout.mkdir()
    with pytest.raises(ValueError, match="Incomplete benchmark checkout"):
        verify_bench_code(checkout)

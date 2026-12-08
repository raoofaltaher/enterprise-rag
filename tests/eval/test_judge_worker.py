from types import ModuleType

import pytest

from ers.eval._judge_worker import score_benchmark


@pytest.mark.parametrize("failure", ["validate_single_fact", "strip_answer_citations"])
def test_scorer_rejects_a_failure_swallowed_upstream(failure, capsys):
    benchmark = ModuleType("benchmark")
    benchmark.validate_single_fact = lambda *args: True
    benchmark.strip_answer_citations = lambda answer: answer

    def fail(*args):
        raise RuntimeError("provider or parser details")

    def evaluate():
        with pytest.raises(RuntimeError):
            getattr(benchmark, failure)("answer")

    setattr(benchmark, failure, fail)
    benchmark.main = evaluate
    assert score_benchmark(benchmark) == 1
    error = capsys.readouterr().err
    assert failure in error
    assert "provider or parser details" not in error


def test_scorer_preserves_successful_operations(capsys):
    benchmark = ModuleType("benchmark")
    benchmark.validate_single_fact = lambda answer, fact: fact in answer
    benchmark.strip_answer_citations = lambda answer: answer.removesuffix(" [1]")

    def evaluate():
        assert benchmark.validate_single_fact("evidence", "evidence")
        assert not benchmark.validate_single_fact("evidence", "other fact")
        assert benchmark.strip_answer_citations("evidence [1]") == "evidence"

    benchmark.main = evaluate
    assert score_benchmark(benchmark) == 0
    assert not capsys.readouterr().err

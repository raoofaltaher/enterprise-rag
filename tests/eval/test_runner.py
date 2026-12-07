from dataclasses import replace

import pytest

from ers.bench.dataset import BenchQuestion
from ers.eval.runner import (
    WrongModelError,
    read_records,
    require_expected_llm,
    run_setup,
    write_records,
)
from ers.onyx_admin import HAIKU_MODEL, LOCAL_MODEL
from ers.onyx_client import OnyxAuthError, OnyxError
from ers.pipeline import RankedSection, SearchResult
from ers.setups import Reranker, get_setup


def questions(count):
    return [
        BenchQuestion(str(i), "basic", ("confluence",), f"question {i}", ("a",), "answer")
        for i in range(count)
    ]


class FakePipeline:
    def __init__(self, responses=()):
        self.calls = []
        self.responses = iter(responses)

    def search(self, query, setup, top_k=10):
        self.calls.append((query, setup.name, top_k))
        outcome = next(self.responses, None)
        if isinstance(outcome, OnyxError):
            raise outcome
        if outcome is not None:
            return outcome
        return SearchResult(
            [RankedSection("a", "Résumé", None, "Text\u2028on two lines", 0.8, 1)],
            ["a"],
            setup.reranker is not Reranker.NONE,
            False,
            None,
            {"onyx": 2.0, "rerank": 3.0, "total": 6.0},
        )


def test_warmup_not_recorded():
    pipeline = FakePipeline()
    records = run_setup(pipeline, get_setup("S1"), questions(25), runs=1)
    assert len(pipeline.calls) == 45
    assert len(records) == 25
    assert [record.question_id for record in records] == [str(i) for i in range(25)]


def test_three_runs_numbered():
    records = run_setup(FakePipeline(), get_setup("S1"), questions(2))
    assert [record.run for record in records] == [1, 1, 2, 2, 3, 3]
    assert records[0].top_sections == [
        {"document_id": "a", "title": "Résumé", "content": "Text\u2028on two lines"}
    ]
    assert all(not record.top_sections for record in records[2:])


def test_s2_cpu_warmup_and_single_run():
    pipeline = FakePipeline()
    records = run_setup(pipeline, get_setup("S2-cpu"), questions(25))
    assert len(pipeline.calls) == 27
    assert len(records) == 25
    assert all(record.run == 1 for record in records)


def test_error_is_recorded_and_other_questions_continue():
    pipeline = FakePipeline([OnyxError("temporary"), OnyxError("still unavailable")])
    records = run_setup(pipeline, replace(get_setup("S1"), warmup=0), questions(2), runs=1)
    assert len(records) == 2
    assert records[0].failed and "still unavailable" in records[0].error
    assert not records[1].failed
    assert [call[0] for call in pipeline.calls] == ["question 0", "question 0", "question 1"]


def test_onyx_error_retried_once():
    pipeline = FakePipeline([OnyxError("temporary")])
    records = run_setup(pipeline, replace(get_setup("S1"), warmup=0), questions(1), runs=1)
    assert len(pipeline.calls) == 2
    assert not records[0].failed


def test_successful_retry_records_first_attempt_time(monkeypatch):
    from ers.eval import runner

    readings = iter([5.0, 7.0])
    monkeypatch.setattr(runner, "perf_counter", lambda: next(readings), raising=False)
    pipeline = FakePipeline([OnyxError("temporary")])
    result = run_setup(pipeline, replace(get_setup("S1"), warmup=0), questions(1), runs=1)[0]
    assert result.attempts == 2
    assert result.timings_ms == {"onyx": 2002.0, "rerank": 3.0, "total": 2006.0}


def test_empty_rerank_result_is_a_successful_zero_hit():
    empty = SearchResult([], [], False, False, None, {"onyx": 1.0, "rerank": 0.0, "total": 2.0})
    result = run_setup(
        FakePipeline([empty]), replace(get_setup("S2"), warmup=0), questions(1), runs=1
    )[0]
    assert not result.failed and not result.reranked
    assert result.document_ids == []


def test_auth_error_stops_even_during_warmup():
    pipeline = FakePipeline([OnyxAuthError("unauthorized")])
    with pytest.raises(OnyxAuthError, match="unauthorized"):
        run_setup(pipeline, get_setup("S2"), questions(1))
    assert len(pipeline.calls) == 1


def test_reranker_fallback_counts_as_failed():
    fallback = SearchResult([], [], False, False, "TEI unavailable", {})
    pipeline = FakePipeline([fallback])
    records = run_setup(pipeline, replace(get_setup("S2"), warmup=0), questions(1), runs=1)
    assert records[0].failed
    assert records[0].message == "TEI unavailable"


def test_selection_fallback_remains_a_scored_result():
    fallback = SearchResult([], ["a"], False, True, "Onyx selection failed", {})
    pipeline = FakePipeline([fallback])
    records = run_setup(pipeline, replace(get_setup("S6"), warmup=0), questions(1), runs=1)
    assert not records[0].failed
    assert records[0].selection_failed
    assert records[0].document_ids == ["a"]


def test_require_expected_llm_local():
    with pytest.raises(WrongModelError, match=f"text={HAIKU_MODEL}.*selection=another-model"):
        require_expected_llm(get_setup("S5-local"), HAIKU_MODEL, "another-model", LOCAL_MODEL)
    require_expected_llm(get_setup("S5-local"), LOCAL_MODEL, LOCAL_MODEL, LOCAL_MODEL)


def test_require_expected_llm_haiku():
    with pytest.raises(WrongModelError, match=LOCAL_MODEL):
        require_expected_llm(get_setup("S5"), LOCAL_MODEL, LOCAL_MODEL, LOCAL_MODEL)
    require_expected_llm(get_setup("S5"), HAIKU_MODEL, HAIKU_MODEL, LOCAL_MODEL)
    require_expected_llm(get_setup("S1"), "unused", "unused", LOCAL_MODEL)


def test_records_round_trip_and_rerun_overwrite(tmp_path):
    records = run_setup(FakePipeline(), get_setup("S2"), questions(2), runs=1)
    previous = tmp_path / "runs" / "S1.jsonl"
    target = previous.with_name("S2.jsonl")
    write_records(previous, records)
    write_records(target, records)
    assert read_records(target) == records
    assert "Résumé" in target.read_text(encoding="utf-8")
    write_records(target, records[1:])
    assert read_records(target) == records[1:]
    assert read_records(previous) == records

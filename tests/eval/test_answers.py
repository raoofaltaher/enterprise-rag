import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from ers.bench.dataset import BenchQuestion
from ers.eval.answers import (
    ANSWER_SYSTEM_PROMPT,
    answer_line,
    build_user_message,
    cited_document_ids,
    generate_answer,
    parse_citations,
    run_answers,
)
from ers.eval.runner import QueryRecord


def test_no_citation():
    assert parse_citations("text", 10) == []


def test_many_citations_in_order():
    assert parse_citations("a [2] b [1][2] c [3]", 10) == [2, 1, 3]


def test_out_of_range_and_bad_markers():
    assert parse_citations("[0] [11] [abc] [4]", 10) == [4]


def test_oversized_marker_is_ignored():
    assert parse_citations("[" + "9" * 5000 + "] [2]", 10) == [2]


def test_cited_document_ids_unique():
    sections = [{"document_id": doc_id} for doc_id in ("d1", "d2", "d1")]
    assert cited_document_ids("[1] [3] [2]", sections) == ["d1", "d2"]


def test_answer_line_format():
    line = answer_line("qst_0001", "é\nsecond line", ["d1"])
    assert "\n" not in line
    assert "é" in line
    assert json.loads(line) == {
        "question_id": "qst_0001",
        "answer": "é\nsecond line",
        "document_ids": ["d1"],
    }


class FakeClient:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def response(text="A [1]", *, stop_reason="end_turn"):
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", text=""),
            SimpleNamespace(type="text", text=text),
        ],
        usage=SimpleNamespace(input_tokens=12, output_tokens=3),
        stop_reason=stop_reason,
    )


def question(qid="q1"):
    return BenchQuestion(qid, "basic", (), f"Ask {qid}?", (), "gold")


def record(qid="q1", *, run=1, setup="S1", failed=False):
    section = {"document_id": f"{qid}-{run}", "title": f"Title {qid} {run}", "content": "body"}
    return QueryRecord(
        setup, run, qid, [section["document_id"]], [section], False, False, None, None, failed, {}
    )


def answer_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_request_fields():
    client = FakeClient(response())
    generate_answer(client, "question", [])
    (kwargs,) = client.calls
    assert kwargs == {
        "model": "claude-haiku-5-5",
        "max_tokens": 16000,
        "system": ANSWER_SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": build_user_message("question", [])}],
    }


def test_user_message_numbers_passages():
    text = build_user_message(
        "q", [{"title": "T1", "content": "c1"}, {"title": "T2", "content": "c2"}]
    )
    assert all(value in text for value in ("q", "[1] T1", "c1", "[2] T2", "c2"))


def test_text_blocks_only():
    message = response()
    message.content.insert(1, SimpleNamespace(type="thinking", thinking="private reasoning"))
    assert generate_answer(FakeClient(message), "question", []).text == "A [1]"


def test_refusal_counted(tmp_path):
    path = tmp_path / "S1.jsonl"
    summary = run_answers(
        FakeClient(response(stop_reason="refusal")), "S1", [question()], [record()], path
    )
    assert answer_rows(path) == [{"question_id": "q1", "answer": "", "document_ids": []}]
    assert (summary.answered, summary.refused, summary.failed) == (0, 1, 0)
    assert (summary.input_tokens, summary.output_tokens) == (12, 3)


def test_api_error_counted(tmp_path):
    path = tmp_path / "S1.jsonl"
    request = httpx2.Request("POST", "https://api.example.test/messages")
    client = FakeClient(anthropic.APIConnectionError(request=request), response())
    summary = run_answers(
        client, "S1", [question("q1"), question("q2")], [record("q1"), record("q2")], path
    )
    assert answer_rows(path) == [
        {"question_id": "q1", "answer": "", "document_ids": []},
        {"question_id": "q2", "answer": "A [1]", "document_ids": ["q2-1"]},
    ]
    assert (summary.answered, summary.refused, summary.failed) == (1, 0, 1)


@pytest.mark.parametrize(
    ("status", "error_type"),
    [(429, anthropic.RateLimitError), (500, anthropic.APIStatusError)],
)
def test_status_errors_are_recorded_without_response_content(status, error_type):
    request = httpx2.Request("POST", "https://api.example.test/messages")
    failure = error_type(
        "response body", response=httpx2.Response(status, request=request), body=None
    )
    output = generate_answer(FakeClient(failure), "question", [])
    assert output.error and "response body" not in output.error
    assert output.text == ""


@pytest.mark.parametrize(("text", "reason"), [("  ", "end_turn"), ("A [1]", "max_tokens")])
def test_empty_or_truncated_answer_is_failed(tmp_path, text, reason):
    path = tmp_path / "S1.jsonl"
    client = FakeClient(response(text, stop_reason=reason))
    summary = run_answers(client, "S1", [question()], [record()], path)
    assert answer_rows(path) == [{"question_id": "q1", "answer": "", "document_ids": []}]
    assert (summary.answered, summary.refused, summary.failed) == (0, 0, 1)
    assert (summary.input_tokens, summary.output_tokens) == (12, 3)


def test_run_uses_stored_sections(tmp_path):
    path = tmp_path / "S1.jsonl"
    client = FakeClient(response(), response())
    questions = [question("q2"), question("q1")]
    records = [record("q1"), record("q2", run=2), record("q2")]
    result = run_answers(client, "S1", questions, records, path)
    assert [row["question_id"] for row in answer_rows(path)] == ["q2", "q1"]
    assert [row["document_ids"] for row in answer_rows(path)] == [["q2-1"], ["q1-1"]]
    assert "Title q2 1" in client.calls[0]["messages"][0]["content"]
    assert "Title q2 2" not in client.calls[0]["messages"][0]["content"]
    assert (result.setup, result.answered, result.input_tokens, result.output_tokens) == (
        "S1",
        2,
        24,
        6,
    )


@pytest.mark.parametrize("records", [[], [record(failed=True)], [record(run=2)]])
def test_missing_record_is_failed(tmp_path, records):
    path = tmp_path / "S1.jsonl"
    client = FakeClient()
    summary = run_answers(client, "S1", [question()], records, path)
    assert answer_rows(path) == [{"question_id": "q1", "answer": "", "document_ids": []}]
    assert summary.failed == 1 and client.calls == []


@pytest.mark.parametrize("records", [[record(), record()], [record(setup="S2")]])
def test_invalid_run_one_records_are_rejected(tmp_path, records):
    path = tmp_path / "S1.jsonl"
    client = FakeClient()
    with pytest.raises(ValueError, match="run 1"):
        run_answers(client, "S1", [question()], records, path)
    assert not path.exists()
    assert client.calls == []

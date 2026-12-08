import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from ers.eval.answers import (
    ANSWER_SYSTEM_PROMPT,
    answer_line,
    build_user_message,
    cited_document_ids,
    generate_answer,
    parse_citations,
)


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
    assert generate_answer(FakeClient(response()), "question", []).text == "A [1]"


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

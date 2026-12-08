import json

from ers.eval.answers import answer_line, cited_document_ids, parse_citations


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

import json
import re
from collections.abc import Mapping, Sequence

_CITATION = re.compile(r"\[([0-9]+)\]")


def parse_citations(answer: str, section_count: int) -> list[int]:
    citations: dict[int, None] = {}
    width = len(str(section_count))
    for marker in _CITATION.findall(answer):
        digits = marker.lstrip("0")
        if digits and len(digits) <= width:
            index = int(digits)
            if index <= section_count:
                citations[index] = None
    return list(citations)


def cited_document_ids(answer: str, sections: Sequence[Mapping[str, str]]) -> list[str]:
    return list(
        dict.fromkeys(
            sections[index - 1]["document_id"] for index in parse_citations(answer, len(sections))
        )
    )


def answer_line(question_id: str, answer: str, document_ids: Sequence[str]) -> str:
    return json.dumps(
        {"question_id": question_id, "answer": answer, "document_ids": list(document_ids)},
        ensure_ascii=False,
    )

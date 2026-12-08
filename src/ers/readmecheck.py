import re
from collections.abc import Sequence
from itertools import groupby

_SEPARATOR = re.compile(r"\|(?:\s*:?-+:?\s*\|)+")


def _is_table_line(line: str) -> bool:
    return line.startswith("|") and line.endswith("|")


def results_rows(readme_text: str) -> list[str]:
    lines = [line.strip() for line in readme_text.splitlines()]
    if "## Results" not in lines:
        return []
    start = lines.index("## Results") + 1
    end = next(
        (index for index in range(start, len(lines)) if lines[index].startswith("## ")), len(lines)
    )
    rows = []
    for is_table, block in groupby(lines[start:end], key=_is_table_line):
        if is_table:
            table = list(block)
            if len(table) >= 3 and _SEPARATOR.fullmatch(table[1]):
                rows.extend(table[2:])
    return rows


def readme_mismatches(readme_text: str, results_texts: Sequence[str]) -> list[str]:
    evidence = {line.strip() for text in results_texts for line in text.splitlines()}
    return [row for row in results_rows(readme_text) if row not in evidence]

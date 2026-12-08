import os
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LeakHit:
    where: str
    line: int | None


def read_terms(path: Path) -> list[str]:
    return [
        line for text in path.read_text(encoding="utf-8-sig").splitlines() if (line := text.strip())
    ]


def _git(repo: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "--no-pager", "-C", str(repo), *args],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError:
        raise ValueError("Could not read the repository for the leak check") from None
    return result.stdout.decode("utf-8", errors="replace")


def _matches(text: str, terms: Sequence[str]) -> bool:
    folded = text.casefold()
    return any(term in folded for term in terms)


def _file_text(data: bytes) -> str:
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    return data.decode(encoding, errors="replace")


def _tracked_hits(root: Path, terms: Sequence[str]) -> Iterator[LeakHit]:
    names = _git(root, "ls-files", "--cached", "-z").split("\0")
    for index, name in enumerate(dict.fromkeys(filter(None, names)), start=1):
        where = name
        if _matches(name, terms):
            where = f"<redacted tracked path {index}>"
            yield LeakHit(where, None)
        path = root / name
        if path.is_symlink():
            content = os.readlink(path)
        elif path.is_file():
            if not path.resolve().is_relative_to(root):
                raise ValueError("A tracked file points outside the checkout")
            content = _file_text(path.read_bytes())
        else:
            continue
        for number, line in enumerate(content.splitlines(), start=1):
            if _matches(line, terms):
                yield LeakHit(where, number)


def _history_hits(root: Path, terms: Sequence[str]) -> Iterator[LeakHit]:
    history = _git(
        root,
        "-c",
        "core.quotepath=false",
        "log",
        "--all",
        "--full-history",
        "--diff-merges=first-parent",
        "--format=%x00%H%n%B",
        "--no-show-signature",
        "--patch",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--text",
    )
    commit = None
    matched = False
    for line in history.splitlines():
        if line.startswith("\0") and len(line) in (41, 65):
            commit = line[1:]
            matched = False
        elif commit is not None and not matched and _matches(line, terms):
            yield LeakHit(f"history:{commit}", None)
            matched = True


def find_leaks(repo: Path, terms: Sequence[str]) -> list[LeakHit]:
    root = Path(_git(repo, "rev-parse", "--show-toplevel").strip()).resolve()
    folded = tuple(dict.fromkeys(term.strip().casefold() for term in terms if term.strip()))
    return [*_tracked_hits(root, folded), *_history_hits(root, folded)]

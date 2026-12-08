import os
import re
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

_OBJECT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_OBJECT_ERROR = "Could not read a Git object for the leak check"


@dataclass(frozen=True)
class LeakHit:
    where: str
    line: int | None


def read_terms(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [line for text in lines if (line := text.strip())]


def _git_command(repo: Path, *args: str) -> list[str]:
    return ["git", "--no-replace-objects", "--no-pager", "-C", str(repo), *args]


def _git(repo: Path, *args: str) -> str:
    try:
        result = subprocess.run(_git_command(repo, *args), check=True, capture_output=True)
    except subprocess.CalledProcessError:
        raise ValueError("Could not read the repository for the leak check") from None
    return result.stdout.decode("utf-8", errors="surrogateescape")


def _matches(text: str, terms: Sequence[str]) -> bool:
    folded = text.casefold()
    return any(term in folded for term in terms)


def _file_text(data: bytes) -> str:
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    return data.decode(encoding, errors="replace")


def _entries(listing: str) -> Iterator[tuple[list[str], str]]:
    for line in filter(None, listing.split("\0")):
        header, name = line.split("\t", 1)
        yield header.split(), name


def _tracked_hits(root: Path, locations: dict[str, str], terms: Sequence[str]) -> Iterator[LeakHit]:
    for name, where in locations.items():
        if name != where:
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


def _matching_objects(
    root: Path, object_ids: Sequence[str], terms: Sequence[str]
) -> dict[str, str]:
    matches = {}
    with TemporaryFile() as requests:
        for oid in object_ids:
            if not _OBJECT_ID.fullmatch(oid):
                raise ValueError(_OBJECT_ERROR)
            requests.write(oid.encode("ascii") + b"\n")
        requests.seek(0)
        with subprocess.Popen(
            _git_command(root, "cat-file", "--batch"),
            stdin=requests,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as process:
            assert process.stdout is not None
            try:
                for oid in object_ids:
                    header = process.stdout.readline().split()
                    if (
                        len(header) != 3
                        or header[0] != oid.encode("ascii")
                        or not header[2].isdigit()
                    ):
                        raise ValueError(_OBJECT_ERROR)
                    length = int(header[2])
                    content = process.stdout.read(length)
                    if len(content) != length or process.stdout.read(1) != b"\n":
                        raise ValueError(_OBJECT_ERROR)
                    kind = header[1].decode("ascii")
                    if kind in {"blob", "commit", "tag"} and _matches(_file_text(content), terms):
                        matches[oid] = kind
                if process.wait() != 0:
                    raise ValueError(_OBJECT_ERROR)
            except BaseException:
                if process.poll() is None:
                    process.kill()
                raise
    return matches


def _history_hits(root: Path, matches: dict[str, str], terms: Sequence[str]) -> Iterator[LeakHit]:
    for commit in _git(root, "rev-list", "--all").splitlines():
        if not _OBJECT_ID.fullmatch(commit):
            raise ValueError(_OBJECT_ERROR)
        if commit in matches or any(
            metadata[2] in matches or _matches(name, terms)
            for metadata, name in _entries(_git(root, "ls-tree", "-r", "-t", "-z", commit))
        ):
            yield LeakHit(f"history:{commit}", None)
    for oid, kind in matches.items():
        if kind == "tag":
            yield LeakHit(f"history:{oid}", None)


def find_leaks(repo: Path, terms: Sequence[str]) -> list[LeakHit]:
    root = Path(_git(repo, "rev-parse", "--show-toplevel").strip()).resolve()
    if _git(root, "rev-parse", "--is-shallow-repository").strip() == "true":
        raise ValueError("Use a full Git clone for the leak check")
    folded = tuple(dict.fromkeys(term.strip().casefold() for term in terms if term.strip()))
    if not folded:
        return []
    index = [
        (metadata[1], name) for metadata, name in _entries(_git(root, "ls-files", "--stage", "-z"))
    ]
    names = dict.fromkeys(name for _, name in index)
    locations = {
        name: f"<redacted tracked path {position}>" if _matches(name, folded) else name
        for position, name in enumerate(names, start=1)
    }
    reachable = _git(root, "rev-list", "--all", "--objects", "--no-object-names").splitlines()
    object_ids = list(dict.fromkeys([*reachable, *(oid for oid, _ in index)]))
    matches = _matching_objects(root, object_ids, folded)
    staged = (LeakHit(f"index:{locations[name]}", None) for oid, name in index if oid in matches)
    return list(
        dict.fromkeys(
            [
                *_tracked_hits(root, locations, folded),
                *staged,
                *_history_hits(root, matches, folded),
            ]
        )
    )

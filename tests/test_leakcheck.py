import subprocess

import pytest

from ers.cli import main
from ers.leakcheck import LeakHit, find_leaks, read_terms


def git(repo, *args):
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Test Writer")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "commit.gpgsign", "false")
    git(root, "config", "core.hooksPath", str(root / ".git" / "hooks"))
    return root


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "Save test fixture")
    return git(repo, "rev-parse", "HEAD")


def test_finds_term_in_tracked_file_case_insensitively(repo):
    (repo / "notes.txt").write_text("Notes\nexampleclient\n", encoding="utf-8")
    commit(repo)

    assert LeakHit("notes.txt", 2) in find_leaks(repo, ["ExampleClient"])


def test_finds_term_only_in_history(repo):
    path = repo / "archived.txt"
    path.write_text("Old ExampleClient reference", encoding="utf-8")
    archived = commit(repo)
    path.unlink()
    commit(repo)

    hits = find_leaks(repo, ["ExampleClient"])

    assert LeakHit(f"history:{archived}", None) in hits
    assert all(hit.where.startswith("history:") for hit in hits)


def test_clean_repository(repo):
    (repo / "notes.txt").write_text("Synthetic data only", encoding="utf-8")
    commit(repo)

    assert find_leaks(repo, ["ExampleClient"]) == []


def test_reads_nonblank_word_list_lines(tmp_path):
    words = tmp_path / "terms.txt"
    words.write_text("\n   \n ExampleClient \n", encoding="utf-8")

    assert read_terms(words) == ["ExampleClient"]


def test_cli_reports_the_location_without_printing_matched_terms(repo, tmp_path, capsys):
    (repo / "ExampleClient.txt").write_text("ExampleClient", encoding="utf-8")
    commit(repo)
    words = tmp_path / "terms.txt"
    words.write_text("exampleclient\n", encoding="utf-8")

    code = main(["leak-check", "--words", str(words), "--repo", str(repo)])
    captured = capsys.readouterr()

    assert code == 1
    assert "exampleclient" not in (captured.out + captured.err).casefold()
    assert "history:" in captured.out


def test_cli_rejects_an_empty_word_list(repo, tmp_path, capsys):
    words = tmp_path / "terms.txt"
    words.write_text("\n  \n", encoding="utf-8")

    code = main(["leak-check", "--words", str(words), "--repo", str(repo)])

    assert code == 1
    assert "word list has no terms" in capsys.readouterr().err.casefold()


def test_scans_git_author_identities(repo):
    git(repo, "config", "user.name", "ExampleClient")
    (repo / "notes.txt").write_text("Benchmark notes", encoding="utf-8")
    revision = commit(repo)

    assert LeakHit(f"history:{revision}", None) in find_leaks(repo, ["ExampleClient"])


def test_scans_deleted_utf16_files(repo):
    path = repo / "archived.txt"
    path.write_text("ExampleClient", encoding="utf-16")
    revision = commit(repo)
    path.unlink()
    commit(repo)

    assert LeakHit(f"history:{revision}", None) in find_leaks(repo, ["ExampleClient"])


def test_scans_the_index_when_the_working_copy_differs(repo):
    path = repo / "notes.txt"
    path.write_text("Benchmark notes", encoding="utf-8")
    commit(repo)
    path.write_text("ExampleClient", encoding="utf-8")
    git(repo, "add", "notes.txt")
    path.write_text("Clean working copy", encoding="utf-8")

    assert LeakHit("index:notes.txt", None) in find_leaks(repo, ["ExampleClient"])


def test_rejects_shallow_history(repo, tmp_path):
    (repo / "notes.txt").write_text("Benchmarks", encoding="utf-8")
    commit(repo)
    shallow = tmp_path / "shallow"
    git(repo, "clone", "--no-local", "--depth", "1", str(repo), str(shallow))

    with pytest.raises(ValueError, match="full Git clone"):
        find_leaks(shallow, ["ExampleClient"])


def test_unreadable_word_list_error_hides_its_location(repo, tmp_path, capsys):
    missing = tmp_path / "ExampleClient.txt"

    assert main(["leak-check", "--words", str(missing), "--repo", str(repo)]) == 1
    assert "exampleclient" not in capsys.readouterr().err.casefold()

from pathlib import Path

import pytest

from ers import cli
from ers.bench.dataset import BenchDocument
from ers.bench.loader import LoadReport
from ers.config import Settings


@pytest.fixture
def load_inputs(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus-ids.txt"
    corpus.write_text("a\nb\n")
    settings = Settings(
        "http://onyx.test/api", "example-token", "", "", None, Path("data"), Path("results")
    )
    monkeypatch.setattr(cli, "CORPUS_FILE", corpus)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "fetch_bench_files", lambda _: tmp_path / "bench.parquet")
    monkeypatch.setattr(
        cli, "_slice_documents", lambda _: ({"a", "b", "c"}, {"a", "b"}), raising=False
    )
    monkeypatch.setattr(
        cli,
        "read_documents",
        lambda *args: [
            BenchDocument("a", "confluence", "A", "Body A"),
            BenchDocument("b", "confluence", "B", "Body B"),
        ],
    )
    return corpus


def test_load_checks_expected_ids_before_touching_onyx(load_inputs, monkeypatch, capsys):
    load_inputs.write_text("a\n")

    def unexpected(*args):
        pytest.fail("Onyx was opened for an incomplete corpus")

    monkeypatch.setattr(cli, "OnyxClient", unexpected)
    assert cli.main(["load"]) == 1
    assert "omits 1 required document" in capsys.readouterr().err


def test_load_fails_when_the_index_does_not_match(load_inputs, monkeypatch, capsys):
    class FakeOnyx:
        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def list_ingested_ids(self):
            return {"a", "outside"}

    monkeypatch.setattr(cli, "OnyxClient", FakeOnyx)
    monkeypatch.setattr(cli, "prune_documents", lambda *args: [])
    monkeypatch.setattr(cli, "load_documents", lambda *args: LoadReport(sent=2))
    monkeypatch.setattr(cli, "wait_until_searchable", lambda *args: [])
    assert cli.main(["load"]) == 1
    assert "Index mismatch: 1 missing, 1 unexpected" in capsys.readouterr().out

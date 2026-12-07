import io
import sys
from pathlib import Path

from ers import cli
from ers.config import Settings
from ers.onyx_client import OnyxSearchResponse, OnyxSection


def test_redirected_search_output_uses_utf8(monkeypatch):
    class FakeOnyx:
        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def search(self, *args, **kwargs):
            return OnyxSearchResponse([OnyxSection("doc", "設計", None, "", 1.0, 1)], None, [], 0.0)

    settings = Settings(
        "http://onyx.test/api", "example-token", "", "", None, Path("data"), Path("results")
    )
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "OnyxClient", FakeOnyx)
    with io.TextIOWrapper(io.BytesIO(), encoding="cp1252") as stream:
        monkeypatch.setattr(sys, "stdout", stream)
        assert cli.main(["onyx-search", "question"]) == 0
        stream.flush()
        assert stream.buffer.getvalue().decode("utf-8").splitlines() == ["1\tdoc\t1.0\t設計"]

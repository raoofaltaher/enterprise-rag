from pathlib import Path

import pytest

from ers.cli import build_pipeline, main, parse_args
from ers.config import Settings
from ers.setups import Reranker


@pytest.mark.parametrize(("command", "port"), [("serve", 8100), ("mcp", 8101)])
def test_service_command_defaults(command, port):
    args = parse_args([command])
    assert (args.host, args.port) == ("127.0.0.1", port)


def test_search_command_options():
    args = parse_args(["search", "q", "--setup", "S4", "--top-k", "5"])
    assert (args.query, args.setup, args.top_k) == ("q", "S4", 5)
    args = parse_args(["search", "q"])
    assert (args.setup, args.top_k) == ("S2", 10)


def test_build_pipeline_maps_rerankers():
    settings = Settings(
        "http://onyx.test",
        "example-token",
        "http://gpu.test",
        "http://cpu.test",
        None,
        Path("data"),
        Path("results"),
    )
    with build_pipeline(settings) as pipeline:
        assert pipeline.onyx._base == settings.onyx_url
        assert pipeline.rerankers[Reranker.GPU]._base == settings.tei_url
        assert pipeline.rerankers[Reranker.CPU]._base == settings.tei_cpu_url
        assert pipeline.rerankers[Reranker.CPU]._timeout_s > 80


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "ers" in capsys.readouterr().out

import json
from pathlib import Path

import pytest

from ers.cli import build_pipeline, main, parse_args
from ers.config import Settings
from ers.onyx_admin import HAIKU, LOCAL
from ers.pipeline import SearchResult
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


@pytest.mark.parametrize(
    ("setup", "active", "expected"),
    [
        ("S5-local", (HAIKU.model_name, HAIKU.model_name), LOCAL.model_name),
        ("S4", (HAIKU.model_name, LOCAL.model_name), HAIKU.model_name),
    ],
)
def test_search_checks_the_active_models(monkeypatch, capsys, setup, active, expected):
    monkeypatch.setenv("ONYX_URL", "http://onyx.test")
    monkeypatch.setenv("ONYX_PAT", "example-token")
    monkeypatch.setattr("ers.onyx_admin.OnyxAdmin.active_models", lambda _: active)

    def build_pipeline(settings):
        pytest.fail("Search should stop when Onyx is using the wrong model")

    monkeypatch.setattr("ers.cli.build_pipeline", build_pipeline)
    assert main(["search", "query", "--setup", setup]) == 1
    error = capsys.readouterr().err
    assert setup in error and expected in error and all(model in error for model in active)


def test_search_reports_selection_failure(monkeypatch, capsys):
    monkeypatch.setenv("ONYX_URL", "http://onyx.test")
    monkeypatch.setenv("ONYX_PAT", "example-token")
    monkeypatch.setattr("ers.onyx_admin.OnyxAdmin.active_models", lambda _: (HAIKU.model_name,) * 2)

    def search(self, query, setup, top_k):
        assert (query, setup.name, top_k) == ("query", "S5", 3)
        return SearchResult([], [], False, True, "Selection failed", {})

    monkeypatch.setattr("ers.pipeline.Pipeline.search", search)
    assert main(["search", "query", "--setup", "S5", "--top-k", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["selection_failed"] is True


def test_eval_retrieval_args():
    args = parse_args(["eval", "retrieval", "--setups", "S1,S2", "--runs", "3"])
    assert args.setups == ["S1", "S2"]
    assert args.runs == 3
    defaults = parse_args(["eval", "retrieval"])
    assert defaults.runs is None
    assert "S2-cpu" in defaults.setups
    assert parse_args(["report"]).handler is not None


@pytest.mark.parametrize("setups", ["S100", "S2,S2", "S1,", ""])
def test_eval_rejects_invalid_setups(setups):
    with pytest.raises(SystemExit) as error:
        parse_args(["eval", "retrieval", "--setups", setups])
    assert error.value.code == 2


def test_report_can_use_saved_results_without_onyx_credentials(monkeypatch):
    monkeypatch.delenv("ONYX_URL", raising=False)
    monkeypatch.delenv("ONYX_PAT", raising=False)

    def run_report(settings):
        assert settings.onyx_pat == ""
        return 0

    monkeypatch.setattr("ers.eval.commands.run_report", run_report)
    assert main(["report"]) == 0


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "ers" in capsys.readouterr().out


def test_eval_answers_skips_s2_cpu(monkeypatch):
    from contextlib import nullcontext

    client = object()

    def run(settings, setups, api):
        assert settings.anthropic_api_key == "test-key"
        assert api is client
        assert setups == ["S1", "S2", "S3", "S4", "S5", "S6", "S5-local", "S6-local"]
        return 0

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ONYX_URL", raising=False)
    monkeypatch.delenv("ONYX_PAT", raising=False)
    monkeypatch.setattr("anthropic.Anthropic", lambda **kwargs: nullcontext(client))
    monkeypatch.setattr("ers.eval.commands.run_answer_evaluation", run, raising=False)
    assert main(["eval", "answers"]) == 0


def test_eval_judge_reports_scorer_error(monkeypatch, capsys):
    from ers.eval.judge import JudgeError

    def run(settings, setups):
        assert setups == ["S2"]
        raise JudgeError("Scorer returned 131 results for 132 answers")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ONYX_URL", raising=False)
    monkeypatch.delenv("ONYX_PAT", raising=False)
    monkeypatch.setattr("ers.eval.commands.run_judge_evaluation", run, raising=False)
    assert main(["eval", "judge", "--setups", "S2"]) == 1
    assert "131 results for 132 answers" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["answers", "judge"])
def test_answer_evaluation_requires_anthropic_key(monkeypatch, capsys, command):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["eval", command]) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err

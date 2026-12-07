import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from ers.stack import LLAMA_MODEL_FILE, compose_up_command, load_compose, run_setup


def test_compose_up_command():
    assert compose_up_command(["gpu"]) == [
        "docker",
        "compose",
        "--profile",
        "gpu",
        "up",
        "-d",
        "--wait",
    ]


def test_setup_stops_without_anthropic_key(tmp_path, capsys):
    (tmp_path / "compose.yaml").write_bytes(Path("compose.yaml").read_bytes())

    def not_called(*args, **kwargs):
        raise AssertionError("setup continued without an Anthropic key")

    assert run_setup(tmp_path, ["gpu"], False, runner=not_called, bootstrapper=not_called) == 2
    assert (
        "ANTHROPIC_API_KEY is empty in .env; add it and run ers setup again"
        in capsys.readouterr().out
    )


def test_setup_stops_on_policy_problem(tmp_path, capsys):
    (tmp_path / "compose.yaml").write_text(
        'services: {nginx: {profiles: [gpu], image: "a@sha256:1", ports: ["3700:80"]}}'
    )
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=example-key\n")

    def not_called(*args, **kwargs):
        raise AssertionError("setup started a stack with an invalid port")

    assert run_setup(tmp_path, ["gpu"], False, runner=not_called) == 1
    assert "3700:80" in capsys.readouterr().out


def test_setup_order(tmp_path, monkeypatch):
    (tmp_path / "compose.yaml").write_bytes(Path("compose.yaml").read_bytes())
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=example-key\n")
    (tmp_path / "vendor/EnterpriseRAG-Bench").mkdir(parents=True)
    monkeypatch.setattr("ers.stack.verify_bench_code", lambda path: None)
    calls = []

    def fetch_code():
        raise AssertionError("setup fetched an existing checkout")

    def fetch_model():
        calls.append("model")
        return tmp_path / "model"

    def runner(command, *, cwd, check, **kwargs):
        assert cwd == tmp_path
        assert check
        compose = ["docker", "compose", "--file", "compose.yaml", "--env-file", ".env"]
        compose.extend(["--profile", "gpu", "--profile", "local-llm"])
        if command == [*compose, "config", "--format", "json"]:
            assert kwargs["capture_output"] and kwargs["text"]
            assert kwargs["env"]["COMPOSE_PROFILES"] == ""
            calls.append("config")
            return CompletedProcess(
                command, 0, stdout=json.dumps(load_compose(tmp_path / "compose.yaml"))
            )
        assert command == [*compose, "up", "-d", "--wait"]
        calls.append("compose")
        return CompletedProcess(command, 0)

    def bootstrapper(path):
        assert path == tmp_path / ".env"
        calls.append("bootstrap")
        return ["Bootstrapped"]

    assert run_setup(tmp_path, ["gpu"], True, runner, bootstrapper, fetch_code, fetch_model) == 0
    assert calls == ["config", "model", "compose", "bootstrap"]


@pytest.mark.parametrize(
    ("profiles", "implicit", "active"),
    [
        (["gpu", "service"], "", ["gpu", "service"]),
        ([], "gpu,service", ["gpu", "service"]),
        (["*"], "", ["service", "gpu", "cpu", "local-llm"]),
    ],
)
def test_service_profile_starts_after_bootstrap(tmp_path, monkeypatch, profiles, implicit, active):
    (tmp_path / "compose.yaml").write_bytes(Path("compose.yaml").read_bytes())
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=example-key\n")
    (tmp_path / "vendor/EnterpriseRAG-Bench").mkdir(parents=True)
    monkeypatch.setattr("ers.stack.verify_bench_code", lambda path: None)
    compose = ["docker", "compose", "--file", "compose.yaml", "--env-file", ".env"]
    monkeypatch.setenv("COMPOSE_PROFILES", implicit)
    monkeypatch.setenv("ONYX_PAT", "old-token")
    monkeypatch.setenv("POSTGRES_PASSWORD", "change-me")
    monkeypatch.setenv("TEI_IMAGE", "example")
    model = tmp_path / "models" / LLAMA_MODEL_FILE
    model.parent.mkdir()
    model.touch()
    calls = []

    def runner(command, *, cwd, check, env, **kwargs):
        assert cwd == tmp_path and check
        assert env["COMPOSE_PROFILES"] == ""
        assert not {"ONYX_PAT", "POSTGRES_PASSWORD"}.intersection(env)
        assert env["TEI_IMAGE"] == "example"
        if command[-2:] == ["ers-api", "ers-mcp"]:
            assert "ONYX_PAT=reissued-token" in (cwd / ".env").read_text()
        calls.append(command)
        return CompletedProcess(command, 0, stdout=json.dumps(load_compose(cwd / "compose.yaml")))

    def bootstrapper(path):
        assert path == tmp_path / ".env"
        calls.append("bootstrap")
        with path.open("a", encoding="utf-8") as file:
            file.write("ONYX_PAT=reissued-token\n")
        return []

    assert run_setup(tmp_path, profiles, False, runner, bootstrapper) == 0
    flags = [arg for profile in active for arg in ("--profile", profile)]
    base_flags = [
        arg for profile in active if profile != "service" for arg in ("--profile", profile)
    ]
    assert calls == [
        [*compose, *flags, "config", "--format", "json"],
        [*compose, *base_flags, "up", "-d", "--wait"],
        "bootstrap",
        [*compose, *flags, "up", "-d", "--build", "--wait", "ers-api", "ers-mcp"],
    ]

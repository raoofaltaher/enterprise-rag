import re
from pathlib import Path

import pytest

from ers.stack import (
    ENV_DEFAULTS,
    LOCAL_SECRETS,
    compose_problems,
    ensure_local_secrets,
    generate_secret,
    load_compose,
    parse_memory,
    read_env_file,
    set_env_value,
)


def test_set_env_value_replaces_and_appends(tmp_path):
    path = tmp_path / ".env"
    path.write_bytes(b"A=1\r\nB=2\r\n")
    set_env_value(path, "B", "x")
    set_env_value(path, "C", "y")
    assert read_env_file(path) == {"A": "1", "B": "x", "C": "y"}
    assert path.read_bytes() == b"A=1\nB=x\nC=y\n"


def test_ensure_fills_missing_and_placeholder(tmp_path):
    path = tmp_path / ".env"
    path.write_text("POSTGRES_PASSWORD=change-me\nUSER_AUTH_SECRET=keep-me\n")
    written = ensure_local_secrets(path)
    assert set(written) == (set(LOCAL_SECRETS) | set(ENV_DEFAULTS) | {"ONYX_ADMIN_PASSWORD"}) - {
        "USER_AUTH_SECRET"
    }
    values = read_env_file(path)
    assert values["USER_AUTH_SECRET"] == "keep-me"
    assert "change-me" not in values.values()


def test_ensure_is_idempotent(tmp_path):
    path = tmp_path / ".env"
    ensure_local_secrets(path)
    original = path.read_bytes()
    assert ensure_local_secrets(path) == []
    assert path.read_bytes() == original


def test_ensure_output_holds_no_value(tmp_path):
    path = tmp_path / ".env"
    names = ensure_local_secrets(path)
    assert all(value not in name for name in names for value in read_env_file(path).values())


def test_opensearch_password_classes():
    for _ in range(50):
        value = generate_secret("OPENSEARCH_ADMIN_PASSWORD")
        assert all(re.search(pattern, value) for pattern in ("[A-Z]", "[a-z]", "[0-9]", "[-.]"))


def test_secret_characters():
    for name in (*LOCAL_SECRETS, "ONYX_ADMIN_PASSWORD"):
        for _ in range(50):
            assert re.fullmatch(r"[A-Za-z0-9_.-]{32,}", generate_secret(name))


def test_policy_flags_public_port():
    problems = compose_problems(
        {"services": {"web": {"profiles": ["p"], "image": "a@sha256:1", "ports": ["3700:80"]}}}
    )
    assert any("web" in p and "3700:80" in p for p in problems)


def test_policy_flags_unpinned_image():
    service = {"profiles": ["p"], "image": "nginx:1.30"}
    assert any("web" in p for p in compose_problems({"services": {"web": service}}))
    service["build"] = "."
    assert compose_problems({"services": {"web": service}}) == []


def test_policy_flags_missing_and_excess_limits():
    assert any("web" in p for p in compose_problems({"services": {"web": {}}}))
    service = {"deploy": {"resources": {"limits": {"cpus": "5", "memory": "9g"}}}}
    problems = compose_problems({"services": {"a": service, "b": service}})
    assert any("8.0" in p for p in problems)
    assert any("16 GiB" in p for p in problems)


def test_policy_flags_secret_in_wrong_service():
    service = {"profiles": ["p"], "environment": {"X": "${POSTGRES_PASSWORD:?x}"}}
    problems = compose_problems({"services": {"nginx": service}})
    assert any("nginx" in p and "POSTGRES_PASSWORD" in p for p in problems)


def test_parse_memory():
    assert parse_memory("1792m") == 1792 * 1024**2
    assert parse_memory("4g") == 4 * 1024**3


def test_repository_compose_passes():
    assert compose_problems(load_compose(Path("compose.yaml"))) == []


@pytest.mark.parametrize(("service", "port"), [("ers-api", 8100), ("ers-mcp", 8101)])
def test_service_containers_get_only_the_token(service, port):
    compose = load_compose(Path("compose.yaml"))
    config = compose["services"][service]
    assert config["profiles"] == ["service"]
    assert config["ports"] == [f"127.0.0.1:{port}:{port}"]
    assert config["environment"] == {
        "ONYX_URL": "http://api_server:8080",
        "ONYX_PAT": "${ONYX_PAT:-}",
        "TEI_URL": "http://tei-gpu:80",
        "TEI_CPU_URL": "http://tei-cpu:80",
    }
    assert not any(
        key in str(config) for key in (*LOCAL_SECRETS, "ANTHROPIC_API_KEY", "ONYX_ADMIN_PASSWORD")
    )
    assert compose_problems(compose) == []


@pytest.mark.parametrize(
    ("service", "key"),
    [
        ("ers-api", "ANTHROPIC_API_KEY"),
        ("ers-mcp", "ONYX_ADMIN_PASSWORD"),
        ("nginx", "ONYX_PAT"),
    ],
)
def test_compose_rejects_misplaced_service_credentials(service, key):
    doc = load_compose(Path("compose.yaml"))
    doc["services"][service]["environment"]["MISPLACED"] = "${" + key + "}"
    assert any(service in problem and key in problem for problem in compose_problems(doc))

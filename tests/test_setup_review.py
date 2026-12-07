import json
import os
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from ers.stack import ensure_local_secrets, run_setup, set_env_value


def test_setup_rejects_unpinned_rendered_image(tmp_path, capsys):
    (tmp_path / "compose.yaml").write_bytes(Path("compose.yaml").read_bytes())
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=example-key\n")

    def runner(command, *, cwd, check, capture_output, text, env):
        assert command[:6] == ["docker", "compose", "--file", "compose.yaml", "--env-file", ".env"]
        assert command[-3:] == ["config", "--format", "json"]
        assert cwd == tmp_path and check and capture_output and text
        return CompletedProcess(
            command,
            0,
            stdout=json.dumps(
                {"services": {"tei-gpu": {"profiles": ["gpu"], "image": "example:latest"}}}
            ),
        )

    assert run_setup(tmp_path, ["gpu"], False, runner=runner) == 1
    assert "tei-gpu: image must be pinned by digest" in capsys.readouterr().out


def test_set_env_value_keeps_original_when_replacement_fails(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("A=old\n")

    def fail(staged, destination):
        assert Path(staged).name.startswith(".env.")
        assert Path(staged).parent == Path(destination).parent
        raise PermissionError("example")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(PermissionError):
        set_env_value(path, "A", "new")
    assert path.read_text() == "A=old\n"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_setup_restricts_permissions_on_copied_environment(tmp_path):
    path = tmp_path / ".env"
    path.write_text("ANTHROPIC_API_KEY=example-key\n")
    path.chmod(0o644)
    ensure_local_secrets(path)
    assert path.stat().st_mode & 0o777 == 0o600

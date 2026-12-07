from pathlib import Path

import pytest

from ers.config import MissingSettingError, load_settings


def test_missing_onyx_pat_names_the_variable():
    with pytest.raises(MissingSettingError, match="ONYX_PAT") as error:
        load_settings({"ONYX_URL": "http://x"})
    assert error.value.name == "ONYX_PAT"


def test_defaults():
    settings = load_settings({"ONYX_URL": "http://x", "ONYX_PAT": "t"})
    assert settings.tei_url == "http://127.0.0.1:8081"
    assert settings.tei_cpu_url == "http://127.0.0.1:8082"
    assert settings.data_dir == Path("data")
    assert settings.results_dir == Path("results")
    assert settings.anthropic_api_key is None


def test_anthropic_key_required_only_when_asked():
    environ = {"ONYX_URL": "http://x", "ONYX_PAT": "t", "ANTHROPIC_API_KEY": ""}
    with pytest.raises(MissingSettingError, match="ANTHROPIC_API_KEY") as error:
        load_settings(environ, require_anthropic=True)
    assert error.value.name == "ANTHROPIC_API_KEY"


def test_repr_hides_secrets():
    settings = load_settings(
        {"ONYX_URL": "http://x", "ONYX_PAT": "secret-token", "ANTHROPIC_API_KEY": "secret-key"}
    )
    assert "secret-token" not in repr(settings)
    assert "secret-key" not in repr(settings)


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("ONYX_URL", "http://x")
    monkeypatch.setenv("ONYX_PAT", "t")
    monkeypatch.setenv("TEI_URL", "http://gpu")
    monkeypatch.setenv("TEI_CPU_URL", "http://cpu")
    monkeypatch.setenv("ERS_DATA_DIR", "custom/data")
    monkeypatch.setenv("ERS_RESULTS_DIR", "custom/results")
    settings = load_settings()
    assert settings.tei_url == "http://gpu"
    assert settings.tei_cpu_url == "http://cpu"
    assert settings.data_dir == Path("custom/data")
    assert settings.results_dir == Path("custom/results")

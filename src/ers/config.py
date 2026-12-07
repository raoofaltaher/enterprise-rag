import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


class MissingSettingError(Exception):
    def __init__(self, name: str):
        self.name = name
        super().__init__(f"{name} is required")


@dataclass(frozen=True)
class Settings:
    onyx_url: str
    onyx_pat: str = field(repr=False)
    tei_url: str
    tei_cpu_url: str
    anthropic_api_key: str | None = field(repr=False)
    data_dir: Path
    results_dir: Path


def load_settings(
    environ: Mapping[str, str] | None = None,
    require_anthropic: bool = False,
    *,
    require_onyx: bool = True,
) -> Settings:
    values = os.environ if environ is None else environ

    def require(name: str) -> str:
        value = values.get(name)
        if not value:
            raise MissingSettingError(name)
        return value

    return Settings(
        onyx_url=require("ONYX_URL") if require_onyx else values.get("ONYX_URL", ""),
        onyx_pat=require("ONYX_PAT") if require_onyx else values.get("ONYX_PAT", ""),
        tei_url=values.get("TEI_URL") or "http://127.0.0.1:8081",
        tei_cpu_url=values.get("TEI_CPU_URL") or "http://127.0.0.1:8082",
        anthropic_api_key=(
            require("ANTHROPIC_API_KEY")
            if require_anthropic
            else values.get("ANTHROPIC_API_KEY") or None
        ),
        data_dir=Path(values.get("ERS_DATA_DIR") or "data"),
        results_dir=Path(values.get("ERS_RESULTS_DIR") or "results"),
    )

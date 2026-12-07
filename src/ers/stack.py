import json
import os
import re
import secrets
import string
import subprocess
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import hf_hub_download

from ers._files import write_text_atomically
from ers.bench.dataset import BENCH_DIR, fetch_bench_code, verify_bench_code
from ers.onyx_admin import bootstrap

PLACEHOLDER = "change-me"
LOCAL_SECRETS = (
    "USER_AUTH_SECRET",
    "POSTGRES_PASSWORD",
    "S3_AWS_ACCESS_KEY_ID",
    "S3_AWS_SECRET_ACCESS_KEY",
    "OPENSEARCH_ADMIN_PASSWORD",
)
ENV_DEFAULTS = {"ONYX_URL": "http://127.0.0.1:3700/api", "ONYX_ADMIN_EMAIL": "admin@example.com"}
ONYX_MAX_CPUS = 8.0
ONYX_MAX_MEMORY_BYTES = 16 * 1024**3
SECRET_SERVICES = {
    "api_server": frozenset(LOCAL_SECRETS),
    "background": frozenset(LOCAL_SECRETS),
    "mcp_server": frozenset(LOCAL_SECRETS),
    "relational_db": frozenset({"POSTGRES_PASSWORD"}),
    "opensearch": frozenset({"OPENSEARCH_ADMIN_PASSWORD"}),
    "object-store": frozenset({"S3_AWS_ACCESS_KEY_ID", "S3_AWS_SECRET_ACCESS_KEY"}),
    "ers-api": frozenset({"ONYX_PAT"}),
    "ers-mcp": frozenset({"ONYX_PAT"}),
}
_SECRET_NAMES = frozenset((*LOCAL_SECRETS, "ONYX_PAT", "ONYX_ADMIN_PASSWORD", "ANTHROPIC_API_KEY"))
_SECRET_REFERENCE = re.compile(r"(?<!\$)\$\{?([A-Za-z_]\w*)")
_ENV_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_]\w*)\s*=\s*(.*)$")


def read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = _ENV_ASSIGNMENT.fullmatch(line)
        if not match:
            continue
        key, value = match.groups()
        value = value.strip()
        if value.startswith(("'", '"')):
            quoted = re.match(r"""^(['"])(.*?)\1(?:\s*#.*)?$""", value)
            if quoted:
                value = quoted[2]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        values[key] = value
    return values


def set_env_value(path: Path, key: str, value: str) -> None:
    if "\r" in value or "\n" in value:
        raise ValueError(f"{key} must fit on one line")
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.exists() else []
    assignment = f"{key}={value}"
    matches = [
        i for i, line in enumerate(lines) if (m := _ENV_ASSIGNMENT.match(line)) and m[1] == key
    ]
    if matches:
        lines[matches[-1]] = assignment
    else:
        lines.append(assignment)
    write_text_atomically(path, "\n".join(lines) + "\n")


def generate_secret(name: str) -> str:
    alphabet = string.ascii_letters + string.digits + "-_."
    value = "".join(secrets.choice(alphabet) for _ in range(32))
    if name == "OPENSEARCH_ADMIN_PASSWORD":
        value += "".join(
            secrets.choice(chars)
            for chars in (string.ascii_uppercase, string.ascii_lowercase, string.digits, "-.")
        )
    return value


def ensure_local_secrets(path: Path) -> list[str]:
    existing = read_env_file(path)
    changes = {
        key: generate_secret(key)
        for key in (*LOCAL_SECRETS, "ONYX_ADMIN_PASSWORD")
        if existing.get(key) in (None, "", PLACEHOLDER)
    }
    changes.update((key, value) for key, value in ENV_DEFAULTS.items() if not existing.get(key))
    for key, value in changes.items():
        set_env_value(path, key, value)
    if not changes and path.exists() and os.name == "posix":
        path.chmod(0o600)
    return list(changes)


def parse_memory(text: str) -> int:
    match = re.fullmatch(r"(\d+)([bkmg]?)", str(text).lower())
    if match is None:
        raise ValueError("Invalid memory limit")
    amount, unit = match.groups()
    return int(amount) * 1024 ** {"": 0, "b": 0, "k": 1, "m": 2, "g": 3}[unit]


def load_compose(path: Path) -> dict:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise TypeError("Compose must contain a YAML mapping")
    return doc


def compose_problems(doc: Mapping[str, Any]) -> list[str]:
    problems = []
    cpus = Decimal(0)
    memory = 0
    services = doc.get("services")
    if not isinstance(services, Mapping) or not services:
        return ["Compose must define services"]
    capped = []
    for name, service in services.items():
        if not isinstance(service, Mapping):
            problems.append(f"{name}: service must be a mapping")
            continue
        for port in service.get("ports", ()):
            loopback = (
                port.get("host_ip") == "127.0.0.1"
                if isinstance(port, Mapping)
                else isinstance(port, str) and port.startswith("127.0.0.1:")
            )
            if not loopback:
                problems.append(f"{name}: port {port} must bind 127.0.0.1")
        if "image" in service and "build" not in service and "@sha256:" not in service["image"]:
            problems.append(f"{name}: image must be pinned by digest")
        if not service.get("profiles"):
            limits = service.get("deploy", {}).get("resources", {}).get("limits", {})
            try:
                cpu_limit = Decimal(str(limits["cpus"]))
                memory_limit = parse_memory(limits["memory"])
                if not cpu_limit.is_finite() or cpu_limit <= 0 or memory_limit <= 0:
                    raise ValueError
            except (KeyError, TypeError, ValueError, InvalidOperation):
                problems.append(f"{name}: positive CPU and memory limits are required")
            else:
                capped.append(name)
                cpus += cpu_limit
                memory += memory_limit
        environment = service.get("environment") or {}
        env_keys = {entry.split("=", 1)[0] for entry in environment}
        interpolated = set(_SECRET_REFERENCE.findall(yaml.safe_dump(dict(service))))
        references = (env_keys | interpolated) & _SECRET_NAMES
        for key in sorted(references - SECRET_SERVICES.get(name, frozenset())):
            problems.append(f"{name}: {key} is not allowed")
    names = ", ".join(capped)
    if cpus > ONYX_MAX_CPUS:
        problems.append(f"{names}: total CPU limit exceeds {ONYX_MAX_CPUS} vCPU")
    if memory > ONYX_MAX_MEMORY_BYTES:
        problems.append(f"{names}: total memory limit exceeds 16 GiB")
    return problems


LLAMA_MODEL_REPO = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
LLAMA_MODEL_FILE = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
LLAMA_MODEL_REVISION = "a06e946bb6b655725eafa393f4a9745d460374c9"


def compose_up_command(profiles: Sequence[str]) -> list[str]:
    flags = [arg for profile in profiles for arg in ("--profile", profile)]
    return ["docker", "compose", *flags, "up", "-d", "--wait"]


def fetch_local_model(models_dir: Path = Path("models")) -> Path:
    return Path(
        hf_hub_download(
            LLAMA_MODEL_REPO, LLAMA_MODEL_FILE, revision=LLAMA_MODEL_REVISION, local_dir=models_dir
        )
    )


def run_setup(
    root: Path,
    profiles: Sequence[str],
    local_llm: bool,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    bootstrapper: Callable[[Path], list[str]] = bootstrap,
    fetch_code: Callable[[], Path] = fetch_bench_code,
    fetch_model: Callable[[], Path] = fetch_local_model,
) -> int:
    env_path = root / ".env"
    print("Prepare local secrets", flush=True)
    for key in ensure_local_secrets(env_path):
        print(f"  Wrote {key}")

    print("Check Anthropic configuration", flush=True)
    settings = read_env_file(env_path)
    if not settings.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is empty in .env; add it and run ers setup again")
        return 2

    print("Check Compose policy", flush=True)
    try:
        raw_compose = load_compose(root / "compose.yaml")
        problems = compose_problems(raw_compose)
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        print("Could not read compose.yaml")
        return 1
    if problems:
        print("\n".join(problems))
        return 1

    implicit = os.environ.get("COMPOSE_PROFILES", settings.get("COMPOSE_PROFILES", ""))
    requested = list(profiles) or [
        profile.strip() for profile in implicit.split(",") if profile.strip()
    ]
    if "*" in requested:
        requested = [
            profile
            for service in raw_compose["services"].values()
            for profile in service.get("profiles", ())
        ]
    if local_llm:
        requested.append("local-llm")
    active_profiles = list(dict.fromkeys(requested))

    compose_env = {key: value for key, value in os.environ.items() if key not in _SECRET_NAMES}
    compose_env["COMPOSE_PROFILES"] = ""
    compose = ["docker", "compose", "--file", "compose.yaml", "--env-file", ".env"]
    selected = [*compose, *compose_up_command(active_profiles)[2:-3]]
    try:
        rendered = runner(
            [*selected, "config", "--format", "json"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            env=compose_env,
        )
        problems = compose_problems(json.loads(rendered.stdout))
    except (OSError, TypeError, ValueError, subprocess.CalledProcessError):
        print("Could not render the selected Compose configuration")
        return 1
    if problems:
        print("\n".join(problems))
        return 1

    print("Check benchmark checkout", flush=True)
    bench_path = root / BENCH_DIR
    if bench_path.exists():
        verify_bench_code(bench_path)
    else:
        if fetch_code is fetch_bench_code:
            fetch_bench_code(bench_path)
        else:
            fetch_code()

    if "local-llm" in active_profiles:
        print("Check local model", flush=True)
        models_dir = root / "models"
        if not (models_dir / LLAMA_MODEL_FILE).is_file():
            if fetch_model is fetch_local_model:
                fetch_local_model(models_dir)
            else:
                fetch_model()

    print("Start Onyx and optional model services", flush=True)
    base_profiles = [profile for profile in active_profiles if profile != "service"]
    runner(
        [*compose, *compose_up_command(base_profiles)[2:]], cwd=root, check=True, env=compose_env
    )

    print("Configure Onyx", flush=True)
    for line in bootstrapper(env_path):
        print(f"  {line}")

    if "service" in active_profiles:
        print("Start reranked search services", flush=True)
        runner(
            [*selected, "up", "-d", "--build", "--wait", "ers-api", "ers-mcp"],
            cwd=root,
            check=True,
            env=compose_env,
        )
    return 0

import re
import secrets
import string
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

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
}
_SECRET_REFERENCE = re.compile(r"(?<!\$)\$\{(" + "|".join(LOCAL_SECRETS) + r")(?=[}:?+\-])")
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
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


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
        raise ValueError("Compose must contain a YAML mapping")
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
            if not isinstance(port, str) or not port.startswith("127.0.0.1:"):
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
        references = set(_SECRET_REFERENCE.findall(yaml.safe_dump(dict(service))))
        for key in sorted(references - SECRET_SERVICES.get(name, frozenset())):
            problems.append(f"{name}: {key} is not allowed")
    names = ", ".join(capped)
    if cpus > ONYX_MAX_CPUS:
        problems.append(f"{names}: total CPU limit exceeds {ONYX_MAX_CPUS} vCPU")
    if memory > ONYX_MAX_MEMORY_BYTES:
        problems.append(f"{names}: total memory limit exceeds 16 GiB")
    return problems

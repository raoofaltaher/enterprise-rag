import json
import math
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from threading import Event, Lock, Thread
from typing import Self

_MEMORY = re.compile(r"(\d+(?:\.\d+)?)\s*([A-Za-z]+)")
_UNITS = {"B": 1}
_UNITS.update({f"{unit}B": 1000**n for n, unit in enumerate("kMGTP", 1)})
_UNITS.update({f"{unit}iB": 1024**n for n, unit in enumerate("KMGTP", 1)})


@dataclass(frozen=True)
class ContainerSample:
    name: str
    cpu_percent: float
    mem_bytes: int


@dataclass(frozen=True)
class ResourceSummary:
    peak_mem_bytes: int
    mean_cpu_percent: float
    samples: int


def parse_docker_stats_line(line: str) -> ContainerSample:
    try:
        row = json.loads(line)
        name = row["Name"]
        cpu = row["CPUPerc"].strip()
        memory = _MEMORY.fullmatch(row["MemUsage"].split("/", 1)[0].strip())
        if not isinstance(name, str) or not name.strip() or not cpu.endswith("%") or not memory:
            raise ValueError
        percent = float(cpu[:-1])
        if not math.isfinite(percent) or percent < 0:
            raise ValueError
        amount, unit = memory.groups()
        return ContainerSample(name, percent, int(Decimal(amount) * _UNITS[unit]))
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("Invalid Docker stats sample") from None


def _docker_output(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], capture_output=True, check=True, encoding="utf-8", timeout=20
    ).stdout


def docker_stats_lines(names: Sequence[str] = ()) -> list[str]:
    return _docker_output("stats", "--no-stream", "--format", "{{json .}}", *names).splitlines()


@dataclass(frozen=True)
class ContainerState:
    id: str
    restarts: int
    oom_killed: bool
    running: bool


def container_states(names: Sequence[str]) -> dict[str, ContainerState]:
    fields = (
        '{"id":{{json .Id}},"restarts":{{.RestartCount}},'
        '"oom_killed":{{.State.OOMKilled}},"running":{{.State.Running}}}'
    )
    rows = _docker_output("inspect", "--format", fields, *names).splitlines()
    return {name: ContainerState(**json.loads(row)) for name, row in zip(names, rows, strict=True)}


def docker_inspect_oom(name: str) -> str:
    return _docker_output("inspect", "--format", "{{.State.OOMKilled}}", name)


def oom_killed_containers(
    names: Sequence[str], inspect: Callable[[str], str] = docker_inspect_oom
) -> list[str]:
    killed = []
    for name in names:
        status = inspect(name).strip().lower()
        if status == "true":
            killed.append(name)
        elif status != "false":
            raise ValueError(f"Docker returned an invalid OOM status for {name}")
    return killed


@dataclass
class _Totals:
    peak_mem_bytes: int = 0
    cpu_percent_sum: float = 0.0
    samples: int = 0

    def add(self, sample: ContainerSample) -> None:
        self.peak_mem_bytes = max(self.peak_mem_bytes, sample.mem_bytes)
        self.cpu_percent_sum += sample.cpu_percent
        self.samples += 1

    def summary(self) -> ResourceSummary:
        return ResourceSummary(
            self.peak_mem_bytes, self.cpu_percent_sum / self.samples, self.samples
        )


class ResourceSampler:
    def __init__(
        self, interval_s: float = 2.0, read_lines: Callable[[], list[str]] = docker_stats_lines
    ) -> None:
        if not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("The sampling interval must be positive and finite")
        self._interval = interval_s
        self._read_lines = read_lines
        self._totals: dict[str, _Totals] = {}
        self._lock = Lock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._error: Exception | None = None

    def __enter__(self) -> Self:
        if self._thread is not None:
            raise RuntimeError("This resource sampler is already running")
        self._stop.clear()
        self._totals.clear()
        self._error = None
        self._thread = Thread(target=self._sample, name="ers-docker-stats")
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _sample(self) -> None:
        try:
            while True:
                started = time.monotonic()
                batch = [
                    parse_docker_stats_line(line) for line in self._read_lines() if line.strip()
                ]
                with self._lock:
                    for sample in batch:
                        self._totals.setdefault(sample.name, _Totals()).add(sample)
                if self._stop.wait(max(0.0, self._interval - (time.monotonic() - started))):
                    return
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            with self._lock:
                self._error = error

    def summary(self) -> dict[str, ResourceSummary]:
        with self._lock:
            if self._error is not None:
                raise self._error
            return {name: total.summary() for name, total in self._totals.items()}

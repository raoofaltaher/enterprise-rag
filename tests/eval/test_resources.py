import json
from threading import Event

import pytest

from ers.eval.resources import (
    ContainerState,
    ResourceSampler,
    ResourceSummary,
    container_states,
    docker_stats_lines,
    oom_killed_containers,
    parse_docker_stats_line,
)


def stats(name, cpu, usage):
    return json.dumps({"Name": name, "CPUPerc": cpu, "MemUsage": usage})


@pytest.mark.parametrize(
    ("usage", "memory"),
    [
        ("512MiB / 4GiB", 512 * 1024**2),
        ("1.5GiB / 16GiB", int(1.5 * 1024**3)),
        ("900kB / 4GiB", 900_000),
        ("0B / 4GiB", 0),
        ("1.24 MB / 4 GiB", 1_240_000),
    ],
)
def test_parse_memory_units(usage, memory):
    sample = parse_docker_stats_line(stats("api", "12.50%", usage))
    assert (sample.name, sample.cpu_percent, sample.mem_bytes) == ("api", 12.5, memory)


@pytest.mark.parametrize(
    "line", ["{}", "bad JSON", stats("c", "NaN%", "0B"), stats("c", "2%", "1bb")]
)
def test_rejects_invalid_samples(line):
    with pytest.raises(ValueError, match="stats"):
        parse_docker_stats_line(line)


def test_sampler_peak_and_mean():
    collected = Event()
    rows = iter(
        [
            [stats("c", "10%", "100MiB / 4GiB"), stats("d", "5%", "2MiB / 4GiB")],
            [stats("c", "30%", "300MiB / 4GiB")],
        ]
    )

    def read_lines():
        batch = next(rows, None)
        if batch is None:
            collected.set()
            return []
        return batch

    with ResourceSampler(interval_s=0.005, read_lines=read_lines) as sampler:
        assert collected.wait(2)
    assert sampler.summary() == {
        "c": ResourceSummary(300 * 1024**2, 20.0, 2),
        "d": ResourceSummary(2 * 1024**2, 5.0, 1),
    }


def test_sampler_reports_a_probe_failure():
    def read_lines():
        raise OSError("Docker unavailable")

    with ResourceSampler(read_lines=read_lines) as sampler:
        pass
    with pytest.raises(OSError, match="Docker unavailable"):
        sampler.summary()


def test_docker_stats_requests_only_selected_containers(monkeypatch):
    requested = []

    def output(*args):
        requested.extend(args)
        return stats("api", "2%", "10MiB / 4GiB")

    monkeypatch.setattr("ers.eval.resources._docker_output", output)
    assert len(docker_stats_lines(["api", "tei"])) == 1
    assert requested == ["stats", "--no-stream", "--format", "{{json .}}", "api", "tei"]


def test_container_state_includes_identity_and_restarts(monkeypatch):
    rows = [{"id": "one", "restarts": 2, "oom_killed": False, "running": True}]
    monkeypatch.setattr("ers.eval.resources._docker_output", lambda *args: json.dumps(rows[0]))
    assert container_states(["api"]) == {"api": ContainerState("one", 2, False, True)}


def test_oom_killed_containers():
    assert oom_killed_containers(["a", "b"], inspect=lambda name: str(name == "b")) == ["b"]


def test_invalid_oom_status_cannot_be_treated_as_healthy():
    with pytest.raises(ValueError, match="a"):
        oom_killed_containers(["a"], inspect=lambda _: "unknown")

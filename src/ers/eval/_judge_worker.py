import sys
from collections import Counter
from functools import wraps
from importlib import import_module
from pathlib import Path
from threading import Lock
from types import ModuleType


def score_benchmark(benchmark: ModuleType) -> int:
    failures: Counter[str] = Counter()
    lock = Lock()

    def watch(name: str):
        operation = getattr(benchmark, name)

        @wraps(operation)
        def run(*args, **kwargs):
            try:
                return operation(*args, **kwargs)
            except Exception:
                with lock:
                    failures[name] += 1
                raise

        return run

    for name in ("validate_single_fact", "strip_answer_citations"):
        setattr(benchmark, name, watch(name))
    benchmark.main()
    if failures:
        counts = ", ".join(f"{name} ({count})" for name, count in sorted(failures.items()))
        print(f"Scorer operations failed. {counts}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    raise SystemExit(score_benchmark(import_module(sys.argv.pop(1))))

"""Common pyperf output and failure reporting for SDK benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable


class BenchmarkFailure(RuntimeError):
    def __init__(self, message: str, results: dict[str, Any]) -> None:
        super().__init__(message)
        self.results = results


@dataclass(frozen=True)
class KnownError:
    error_type: str
    exception_type: type[Exception]
    message_contains: tuple[str, ...] = ()
    reraise: bool = False

    def matches(self, error: Exception) -> bool:
        return isinstance(error, self.exception_type) and (
            not self.message_contains
            or any(message in str(error) for message in self.message_contains)
        )


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_status_benchmark(
    *,
    request_type: str,
    error_count: int,
    error_type: str | None = None,
    exception_class: str | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "name": "benchmark-status",
        "benchmark_error_count": error_count,
        "request_type": request_type,
    }
    if error_type is not None:
        metadata["error_type"] = error_type
    if exception_class is not None:
        metadata["exception_class"] = exception_class
    return {"metadata": metadata, "runs": [{"values": []}]}


def append_status(
    results: dict[str, Any],
    *,
    request_type: str,
    error_count: int,
    error_type: str | None = None,
    exception_class: str | None = None,
) -> None:
    benchmarks = results.get("benchmarks")
    if not isinstance(benchmarks, list):
        raise ValueError("Benchmark results have no benchmarks list")
    benchmarks.append(
        build_status_benchmark(
            request_type=request_type,
            error_count=error_count,
            error_type=error_type,
            exception_class=exception_class,
        )
    )


def run_benchmark(
    request_type: str,
    benchmark: Callable[[], dict[str, Any]],
    *,
    output: Path | None = None,
    archive: Callable[[Path, str], object] | None = None,
    known_errors: tuple[KnownError, ...] = (),
) -> None:
    output_value = output or os.environ.get("CHALK_BENCHMARK_PYPERF_OUTPUT")
    if not output_value:
        raise RuntimeError("CHALK_BENCHMARK_PYPERF_OUTPUT must be set")
    path = Path(output_value)
    path.parent.mkdir(parents=True, exist_ok=True)

    def publish(
        results: dict[str, Any],
        error: Exception | None = None,
        error_type: str | None = None,
    ) -> None:
        append_status(
            results,
            request_type=request_type,
            error_count=int(error is not None),
            error_type=error_type,
            exception_class=type(error).__name__ if error is not None else None,
        )
        path.write_text(json.dumps(results, sort_keys=True))
        if archive is not None:
            archive(path, request_type)

    try:
        results = benchmark()
    except BenchmarkFailure as error:
        publish(error.results, error, "benchmark-failure")
        raise
    except Exception as error:
        known = next((rule for rule in known_errors if rule.matches(error)), None)
        publish(
            {"version": "1.0", "benchmarks": []},
            error,
            known.error_type if known else "unclassified",
        )
        if known is None or known.reraise:
            raise
        print(error, file=sys.stderr)
    else:
        publish(results)

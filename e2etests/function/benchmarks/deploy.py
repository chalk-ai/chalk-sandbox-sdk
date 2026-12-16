"""Measure function deployment through readiness and the first verified response."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import UTC, datetime
import os
from pathlib import Path
import re
from statistics import median
from time import perf_counter
from typing import Any
import uuid

from chalkcompute import Image, RemoteFunction
from e2etests.function.benchmarks.probe import read_image_marker
from e2etests.volume.benchmarks.harness import (
    BenchmarkFailure,
    positive_int,
    run_benchmark,
)

CASE = "function-deploy"


def build_image(nonce: str) -> Image:
    # Change the first RUN before the SDK adds the runtime install.
    return Image.debian_slim().run_commands(
        f"""python -c 'import uuid; print("{nonce}", uuid.uuid4().hex)' > /opt/function-benchmark"""
    )


def measure(
    image: Image, nonce: str, expected_marker: str | None
) -> tuple[str, dict[str, float]]:
    mode = "cold" if expected_marker is None else "warm"
    # Use a new function even when the image is warm.
    name = f"ex-fn-{mode}-{uuid.uuid4().hex[:12]}"
    print(f"Deploying {name}", flush=True)
    fn = RemoteFunction(read_image_marker, image=image, name=name)
    try:
        start = perf_counter()
        fn.deploy()
        ready = perf_counter()
        marker = fn.remote()
        end = perf_counter()
        if not re.fullmatch(rf"{nonce} [0-9a-f]{{32}}", marker):
            raise RuntimeError(f"{name} served the wrong image marker: {marker!r}")
        if expected_marker is not None and marker != expected_marker:
            raise RuntimeError(
                f"{name} rebuilt the marker layer on the warm deployment"
            )
        print(
            f"{name} marker={marker} deploy={ready - start:.3f}s first-call={end - ready:.3f}s",
            flush=True,
        )
        return marker, {
            f"{mode}-deploy": ready - start,
            f"{mode}-first-call": end - ready,
            f"{mode}-deploy-to-response": end - start,
        }
    finally:
        fn.delete()


def benchmark(trials: int) -> dict[str, Any]:
    samples: dict[str, list[float]] = defaultdict(list)

    def results() -> dict[str, Any]:
        return {
            "version": "1.0",
            "metadata": {"workload": CASE, "trials": trials},
            "benchmarks": [
                {
                    "metadata": {"name": name, "unit": "second"},
                    "runs": [{"values": values}],
                }
                for name, values in samples.items()
            ],
        }

    for trial in range(1, trials + 1):
        nonce = uuid.uuid4().hex
        image = build_image(nonce)
        marker = None
        for mode in ("cold", "warm"):
            try:
                marker, timings = measure(image, nonce, marker)
            except Exception as exc:
                raise BenchmarkFailure(
                    f"{mode} trial {trial} failed: {exc}", results()
                ) from exc
            for name, seconds in timings.items():
                samples[name].append(seconds)

    for name, values in samples.items():
        print(f"{name}: median {median(values):.3f}s (n={len(values)})")
    return results()


def cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trials", type=positive_int, default=3, help="Number of cold/warm pairs"
    )
    parser.add_argument("--output", type=Path, help="Local pyperf JSON path")
    args = parser.parse_args(argv)
    output = args.output
    if output is None and not os.environ.get("CHALK_BENCHMARK_PYPERF_OUTPUT"):
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        output = Path("benchmark-results") / f"{CASE}-{timestamp}.json"
    run_benchmark(CASE, lambda: benchmark(args.trials), output=output, archive=False)
    if output is not None:
        print(f"Results: {output}")


if __name__ == "__main__":
    cli()

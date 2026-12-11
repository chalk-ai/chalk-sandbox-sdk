"""OpenTelemetry SDK self-metrics for the span pipeline chalkcompute installs.

The SDK counts spans started, dropped and exported (``otel.sdk.*``). Chalk compares a
process's exported count with the spans its aggregator receives from the same process,
marked by :data:`SDK_METRICS_RESOURCE_ATTRIBUTE`, to count spans lost on the way.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
from typing import Any

SDK_METRICS_RESOURCE_ATTRIBUTE = "chalk.telemetry.sdk_metrics"
"""Resource attribute set to ``"true"`` only by a process that exports SDK self-metrics."""

_SWITCH_ENV_VAR = "OTEL_PYTHON_SDK_INTERNAL_METRICS_ENABLED"
# 1.45.0 counts otel.sdk.processor.span.processed when a span is queued rather than after export.
_MIN_SDK_VERSION = (1, 45, 0)
# Matches OTEL_BSP_SCHEDULE_DELAY on Chalk AI workloads: a killed process hides at most about
# one second of counts.
_EXPORT_INTERVAL_MILLIS = 1000
# Bounds each background push; a push lost to a slow collector is made up by the next one.
_EXPORT_TIMEOUT_MILLIS = 1000


def sdk_metrics_enabled() -> bool:
    """Whether this process should export SDK self-metrics: the switch is on and the SDK counts correctly."""
    # Parsed like the SDK parses it, so the SDK records exactly when we export.
    if os.environ.get(_SWITCH_ENV_VAR, "").strip().lower() != "true":
        return False
    return _sdk_version() >= _MIN_SDK_VERSION


def _sdk_version() -> tuple[int, ...]:
    try:
        version = importlib.metadata.version("opentelemetry-sdk")
    except importlib.metadata.PackageNotFoundError:
        return ()
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    return tuple(int(part) for part in match.groups()) if match else ()


def create_meter_provider(resource: Any, destination: Any) -> Any:
    """A meter provider that pushes cumulative OTLP metrics to ``destination`` every second.

    Pass it explicitly to the tracer provider, span processor and exporter, and never install
    it globally: processors and exporters a customer adds then report to the global provider,
    not into this process's marked series.
    """
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

    from chalkcompute._telemetry_export import create_metric_exporter

    reader = PeriodicExportingMetricReader(
        create_metric_exporter(destination),
        export_interval_millis=_EXPORT_INTERVAL_MILLIS,
        export_timeout_millis=_EXPORT_TIMEOUT_MILLIS,
    )
    # The caller shuts it down after the tracer provider, with a short bound; the SDK's own
    # exit hook would wait up to 30 seconds.
    return MeterProvider(
        resource=resource, metric_readers=[reader], shutdown_on_exit=False
    )

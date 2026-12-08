"""Configure the SDK-owned exporter without changing application logging."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    MetricExporter,
    MetricExportResult,
)
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

logger = logging.getLogger(__name__)


def _grpc_endpoint(signal: str) -> str:
    return (
        os.environ.get(f"OTEL_EXPORTER_OTLP_{signal}_ENDPOINT")
        or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        or "http://localhost:4317"
    )


def _protocol(signal: str) -> str:
    return (
        os.environ.get(f"OTEL_EXPORTER_OTLP_{signal}_PROTOCOL")
        or os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL")
        or "http/protobuf"
    )


def _grpc_channel_options(signal: str) -> tuple[tuple[str, str]] | None:
    return (
        (("grpc.default_authority", "localhost"),)
        if _grpc_endpoint(signal).startswith("unix:")
        else None
    )


def create_span_exporter(*, meter_provider: Any | None) -> SpanExporter:
    """The span exporter; ``meter_provider`` receives its self-metrics (SDK >= 1.45.0 only)."""
    # Older SDKs don't accept the argument.
    metrics = {} if meter_provider is None else {"meter_provider": meter_provider}
    protocol = _protocol("TRACES")
    if protocol == "grpc":
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )

        return _DiagnosticExporter(
            OTLPSpanExporter(channel_options=_grpc_channel_options("TRACES"), **metrics)
        )
    elif protocol == "http/protobuf":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
    else:
        raise ValueError(f"Unsupported OTLP trace protocol: {protocol!r}")
    return _DiagnosticExporter(OTLPSpanExporter(**metrics))


def create_metric_exporter() -> MetricExporter:
    """The exporter for SDK self-metrics, by the same endpoint and protocol rules as spans.

    Cumulative for every instrument, whatever the environment prefers, so a push lost to a
    collector outage is made up by the next one.
    """
    from opentelemetry.sdk.metrics import (
        Counter,
        Histogram,
        ObservableCounter,
        ObservableGauge,
        ObservableUpDownCounter,
        UpDownCounter,
    )

    temporality: dict[type, AggregationTemporality] = {
        kind: AggregationTemporality.CUMULATIVE
        for kind in (
            Counter,
            UpDownCounter,
            Histogram,
            ObservableCounter,
            ObservableUpDownCounter,
            ObservableGauge,
        )
    }
    protocol = _protocol("METRICS")
    if protocol == "grpc":
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
            OTLPMetricExporter,
        )

        return _QuietMetricExporter(
            OTLPMetricExporter(
                channel_options=_grpc_channel_options("METRICS"),
                preferred_temporality=temporality,
            )
        )
    elif protocol == "http/protobuf":
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
            OTLPMetricExporter,
        )
    else:
        raise ValueError(f"Unsupported OTLP metrics protocol: {protocol!r}")
    return _QuietMetricExporter(OTLPMetricExporter(preferred_temporality=temporality))


def _exporter_loggers(exporter: object) -> list[logging.Logger]:
    modules = {type(exporter).__module__}
    modules.update(
        cls.__module__
        for cls in type(exporter).__mro__
        if cls.__module__.startswith("opentelemetry.exporter.otlp.")
    )
    return [logging.getLogger(module) for module in modules]


class _DiagnosticExporter(SpanExporter):
    """Report an outage once, resetting after a successful export."""

    def __init__(self, exporter: SpanExporter) -> None:
        self._exporter = exporter
        self._failed = False
        self._filter = _ExportLogFilter()
        self._loggers = _exporter_loggers(exporter)
        for exporter_logger in self._loggers:
            exporter_logger.addFilter(self._filter)

    def export(self, spans: Any) -> SpanExportResult:
        self._filter.active.value = True
        try:
            result = self._exporter.export(spans)
        except Exception:
            logger.debug("Trace export failed", exc_info=True)
            result = SpanExportResult.FAILURE
        finally:
            self._filter.active.value = False
        if result == SpanExportResult.FAILURE and not self._failed:
            logger.warning(
                "Trace export failed; check the OTLP endpoint and protocol. Function results are unaffected."
            )
        self._failed = result == SpanExportResult.FAILURE
        return result

    def shutdown(self) -> None:
        try:
            self._exporter.shutdown()
        finally:
            for exporter_logger in self._loggers:
                exporter_logger.removeFilter(self._filter)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._exporter.force_flush(timeout_millis)


class _QuietMetricExporter(MetricExporter):
    """Keep metric export failures out of application logs.

    A collector outage is already reported once by the span exporter; a one-second metric
    push would otherwise log on every attempt.
    """

    def __init__(self, exporter: MetricExporter) -> None:
        super().__init__(
            preferred_temporality=exporter._preferred_temporality,
            preferred_aggregation=exporter._preferred_aggregation,
        )
        self._exporter = exporter
        self._filter = _ExportLogFilter()
        self._loggers = _exporter_loggers(exporter)
        for exporter_logger in self._loggers:
            exporter_logger.addFilter(self._filter)

    def export(
        self, metrics_data: Any, timeout_millis: float = 10_000, **kwargs: Any
    ) -> MetricExportResult:
        self._filter.active.value = True
        try:
            return self._exporter.export(
                metrics_data, timeout_millis=timeout_millis, **kwargs
            )
        except Exception:
            logger.debug("Metric export failed", exc_info=True)
            return MetricExportResult.FAILURE
        finally:
            self._filter.active.value = False

    def force_flush(self, timeout_millis: float = 10_000) -> bool:
        return self._exporter.force_flush(timeout_millis)

    def shutdown(self, timeout_millis: float = 30_000, **kwargs: Any) -> None:
        try:
            self._exporter.shutdown(timeout_millis=timeout_millis, **kwargs)
        finally:
            for exporter_logger in self._loggers:
                exporter_logger.removeFilter(self._filter)


class _ExportLogFilter(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self.active = threading.local()

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(self.active, "value", False) and record.levelno >= logging.WARNING:
            logger.debug("%s", record.getMessage(), exc_info=record.exc_info)
            return False
        return True

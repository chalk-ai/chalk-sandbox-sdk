"""Configure the SDK-owned exporter without changing application logging."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, NamedTuple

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


class MetricDestination(NamedTuple):
    """Where the span exporter sends spans, expressed as a metrics endpoint."""

    protocol: str
    endpoint: str


# Connection settings an OTLP exporter reads per signal. The span and metric exporters share
# the generic OTEL_EXPORTER_OTLP_* forms, so they connect alike only when neither signal
# overrides them.
_PER_SIGNAL_CONNECTION_SETTINGS = (
    "HEADERS",
    "CERTIFICATE",
    "CLIENT_KEY",
    "CLIENT_CERTIFICATE",
    "COMPRESSION",
    "INSECURE",
)


def _per_signal_connection_variables() -> list[str]:
    """Environment variables that configure one signal's connection, for traces or metrics."""
    return [
        name
        for signal in ("TRACES", "METRICS")
        for name in (
            *(
                f"OTEL_EXPORTER_OTLP_{signal}_{setting}"
                for setting in _PER_SIGNAL_CONNECTION_SETTINGS
            ),
            # Plugins that build an authenticated session or channel for one signal.
            f"OTEL_PYTHON_EXPORTER_OTLP_HTTP_{signal}_CREDENTIAL_PROVIDER",
            f"OTEL_PYTHON_EXPORTER_OTLP_GRPC_{signal}_CREDENTIAL_PROVIDER",
        )
    ]


def span_metric_destination() -> MetricDestination | None:
    """The metrics endpoint beside the span exporter's destination, or None if it can't be derived.

    The self-metrics must reach the same collector as the spans they count, over the same
    connection. This ignores ``OTEL_EXPORTER_OTLP_METRICS_ENDPOINT``/``_PROTOCOL`` and gives
    up when either signal sets its own headers, TLS files, compression, insecure flag or
    credential provider, or when an HTTP traces endpoint has a path other than ``/v1/traces``.
    """
    if any(os.environ.get(name) for name in _per_signal_connection_variables()):
        return None
    protocol = _protocol("TRACES")
    traces_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    base_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if protocol == "grpc":
        return MetricDestination(protocol, _grpc_endpoint("TRACES"))
    if protocol != "http/protobuf":
        return None
    if traces_endpoint:
        prefix, separator, rest = traces_endpoint.rstrip("/").rpartition("/v1/traces")
        if not separator or rest:
            return None
        return MetricDestination(protocol, f"{prefix}/v1/metrics")
    base = (base_endpoint or "http://localhost:4318").rstrip("/")
    return MetricDestination(protocol, f"{base}/v1/metrics")


def create_metric_exporter(destination: MetricDestination) -> MetricExporter:
    """The exporter for SDK self-metrics, sending to ``destination``.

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
    if destination.protocol == "grpc":
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
            OTLPMetricExporter,
        )

        channel_options = (
            (("grpc.default_authority", "localhost"),)
            if destination.endpoint.startswith("unix:")
            else None
        )
        return _QuietMetricExporter(
            OTLPMetricExporter(
                endpoint=destination.endpoint,
                channel_options=channel_options,
                preferred_temporality=temporality,
            )
        )
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
        OTLPMetricExporter,
    )

    return _QuietMetricExporter(
        OTLPMetricExporter(
            endpoint=destination.endpoint, preferred_temporality=temporality
        )
    )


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
        # PeriodicExportingMetricReader passes its remaining time as ``timeout``.
        timeout_millis = kwargs.pop("timeout", timeout_millis)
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

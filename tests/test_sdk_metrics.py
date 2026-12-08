import http.server
import logging
import threading

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    InMemoryMetricReader,
    MetricExportResult,
)

from chalkcompute import _sdk_metrics, _tracing
from chalkcompute._sdk_metrics import SDK_METRICS_RESOURCE_ATTRIBUTE
from chalkcompute._telemetry_export import create_metric_exporter


@pytest.mark.parametrize(
    ("switch", "version", "enabled"),
    [
        ("true", "1.45.0", True),
        (" TRUE ", "1.46.1", True),
        ("true", "1.44.9", False),
        ("true", "1.45.0rc1", True),
        ("false", "1.45.3", False),
        (None, "1.45.3", False),
        ("yes", "1.45.3", False),
    ],
)
def test_metrics_need_the_switch_and_an_sdk_that_counts_correctly(
    monkeypatch, switch, version, enabled
):
    if switch is None:
        monkeypatch.delenv("OTEL_PYTHON_SDK_INTERNAL_METRICS_ENABLED", raising=False)
    else:
        monkeypatch.setenv("OTEL_PYTHON_SDK_INTERNAL_METRICS_ENABLED", switch)
    monkeypatch.setattr(
        _sdk_metrics.importlib.metadata, "version", lambda _package: version
    )

    assert _sdk_metrics.sdk_metrics_enabled() is enabled


@pytest.mark.parametrize("protocol", ["grpc", "http/protobuf"])
def test_metric_exporter_is_cumulative_for_every_instrument(monkeypatch, protocol):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL", protocol)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE", "delta")
    exporter = create_metric_exporter()
    try:
        assert f".{protocol.split('/')[0]}." in type(exporter._exporter).__module__
        assert set(exporter._preferred_temporality.values()) == {
            AggregationTemporality.CUMULATIVE
        }
    finally:
        exporter.shutdown()


def test_unix_socket_grpc_metric_endpoint_pins_default_authority(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT", "unix:///run/chalk-otel/otlp.sock"
    )
    exporter = create_metric_exporter()
    try:
        assert (
            "grpc.default_authority",
            "localhost",
        ) in exporter._exporter._channel_options
    finally:
        exporter.shutdown()


def test_metric_export_failures_stay_out_of_application_logs(monkeypatch, caplog):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL", "http/protobuf")
    exporter = create_metric_exporter()
    implementation_logger = logging.getLogger(type(exporter._exporter).__module__)

    def failing_export(*_args, **_kwargs):
        implementation_logger.warning("collector unreachable")
        raise ConnectionError("collector unreachable")

    monkeypatch.setattr(exporter._exporter, "export", failing_export)
    try:
        with caplog.at_level(logging.WARNING):
            assert exporter.export(object()) == MetricExportResult.FAILURE
        assert "collector unreachable" not in caplog.text
    finally:
        exporter.shutdown()


@pytest.fixture
def collector():
    """A local OTLP/HTTP endpoint that accepts every export."""

    class Accept(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Accept)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()


@pytest.fixture
def chalk_workload(monkeypatch, collector):
    """The environment Chalk gives an AI workload, with metrics read in memory."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", collector)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_PYTHON_SDK_INTERNAL_METRICS_ENABLED", "true")
    readers = []

    def in_memory_meter_provider(resource):
        reader = InMemoryMetricReader()
        readers.append(reader)
        return MeterProvider(resource=resource, metric_readers=[reader])

    monkeypatch.setattr(_sdk_metrics, "create_meter_provider", in_memory_meter_provider)
    return readers


def _points(reader, name):
    """(resource attributes, point attributes, value) for every data point of ``name``."""
    found = []
    for resource_metrics in reader.get_metrics_data().resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                if metric.name == name:
                    found.extend(
                        (
                            dict(resource_metrics.resource.attributes),
                            dict(point.attributes),
                            point.value,
                        )
                        for point in metric.data.data_points
                    )
    return found


def _end_one_span(provider):
    provider.get_tracer("test").start_span("work").end()
    assert provider.force_flush()


def test_marked_process_counts_the_spans_it_exports(chalk_workload):
    provider, meter_provider = _tracing._build_tracer_provider(1.0)
    try:
        _end_one_span(provider)

        [(resource, point, value)] = _points(
            chalk_workload[0], "otel.sdk.exporter.span.exported"
        )
        assert value == 1
        assert "error.type" not in point
        assert resource[SDK_METRICS_RESOURCE_ATTRIBUTE] == "true"
        assert resource["service.instance.id"]
        assert [
            value for *_, value in _points(chalk_workload[0], "otel.sdk.span.started")
        ] == [1]
    finally:
        provider.shutdown()
        meter_provider.shutdown()


def test_an_exporter_the_customer_adds_does_not_count_as_ours(
    chalk_workload, collector
):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider, meter_provider = _tracing._build_tracer_provider(1.0)
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{collector}/v1/traces"))
    )
    try:
        _end_one_span(provider)

        exported = _points(chalk_workload[0], "otel.sdk.exporter.span.exported")
        assert [value for *_, value in exported] == [1]
        processed = _points(chalk_workload[0], "otel.sdk.processor.span.processed")
        assert len({point["otel.component.name"] for _, point, _ in processed}) == 1
    finally:
        provider.shutdown()
        meter_provider.shutdown()


def test_without_the_switch_spans_are_unmarked_and_no_metrics_are_built(
    chalk_workload, monkeypatch
):
    monkeypatch.setenv("OTEL_PYTHON_SDK_INTERNAL_METRICS_ENABLED", "false")

    provider, meter_provider = _tracing._build_tracer_provider(1.0)
    try:
        assert meter_provider is None
        assert chalk_workload == []
        assert SDK_METRICS_RESOURCE_ATTRIBUTE not in provider.resource.attributes
    finally:
        provider.shutdown()


class _RecordingProvider:
    def __init__(self, name, calls):
        self._name = name
        self._calls = calls

    def force_flush(self, *_args, **_kwargs):
        self._calls.append(f"{self._name}.force_flush")
        return True

    def shutdown(self, *_args, **_kwargs):
        self._calls.append(f"{self._name}.shutdown")


class _TraceApi:
    """The OpenTelemetry trace API with no provider installed yet."""

    def __init__(self, installed=None):
        self.installed = installed
        self.set = None

    def get_tracer_provider(self):
        return self.installed if self.installed is not None else object()

    def set_tracer_provider(self, provider):
        self.set = provider


def test_session_teardown_flushes_spans_then_metrics(monkeypatch):
    calls = []
    provider = _RecordingProvider("spans", calls)
    provider.add_span_processor = lambda _processor: None
    monkeypatch.setattr(_tracing, "_get_trace_api", lambda: _TraceApi(provider))
    monkeypatch.setattr(
        _tracing, "_meter_provider", _RecordingProvider("metrics", calls)
    )

    _tracing.flush_session_tracing()

    assert calls == ["spans.force_flush", "metrics.force_flush"]


def test_exit_shuts_down_spans_before_metrics(chalk_workload, monkeypatch):
    registered = []
    trace_api = _TraceApi()
    monkeypatch.setattr(_tracing, "_provider", None)
    monkeypatch.setattr(_tracing, "_meter_provider", None)
    monkeypatch.setattr(_tracing, "_require_trace_api", lambda: trace_api)
    monkeypatch.setattr(
        _tracing.atexit, "register", lambda fn, *args: registered.append((fn, args))
    )

    _tracing._install_tracer_provider(1.0)
    try:
        # atexit runs handlers last-registered first; the SDK registers its own tracer
        # shutdown too.
        run_order = [fn for fn, _ in reversed(registered)]
        assert run_order.index(trace_api.set.shutdown) < run_order.index(
            _tracing._shutdown_sdk_metrics
        )
        assert (
            _tracing._shutdown_sdk_metrics,
            (_tracing._meter_provider,),
        ) in registered
    finally:
        for fn, args in reversed(registered):
            fn(*args)


def test_an_adopted_provider_gets_no_metrics_of_ours(chalk_workload, monkeypatch):
    calls = []
    installed = _RecordingProvider("runtime", calls)
    installed.add_span_processor = lambda _processor: None
    monkeypatch.setattr(_tracing, "_provider", None)
    monkeypatch.setattr(_tracing, "_meter_provider", None)
    monkeypatch.setattr(_tracing, "_require_trace_api", lambda: _TraceApi(installed))

    _tracing._install_tracer_provider(1.0)

    assert _tracing._provider is installed
    assert _tracing._meter_provider is None
    assert chalk_workload == []


def test_only_our_bounded_shutdown_stops_the_meter_provider(monkeypatch):
    registered = []
    monkeypatch.setattr("atexit.register", lambda fn, *args: registered.append(fn))

    meter_provider = _sdk_metrics.create_meter_provider(Resource.create({}))
    try:
        assert registered == []
    finally:
        meter_provider.shutdown(timeout_millis=100)

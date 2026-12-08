import http.server
import logging
import threading
import time

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    InMemoryMetricReader,
    MetricExporter,
    MetricExportResult,
    PeriodicExportingMetricReader,
)

from chalkcompute import _sdk_metrics, _tracing
from chalkcompute._sdk_metrics import SDK_METRICS_RESOURCE_ATTRIBUTE
from chalkcompute._telemetry_export import (
    _per_signal_connection_variables,
    MetricDestination,
    _QuietMetricExporter,
    create_metric_exporter,
    span_metric_destination,
)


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


@pytest.fixture(autouse=True)
def no_otlp_environment(monkeypatch):
    for name in (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
        "OTEL_EXPORTER_OTLP_METRICS_PROTOCOL",
        *_per_signal_connection_variables(),
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        (
            {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://10.0.0.7:4320"},
            ("http/protobuf", "http://10.0.0.7:4320/v1/metrics"),
        ),
        (
            {
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://collector-a:4318/v1/traces/"
            },
            ("http/protobuf", "http://collector-a:4318/v1/metrics"),
        ),
        (
            {
                "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
                "OTEL_EXPORTER_OTLP_ENDPOINT": "unix:///run/chalk-otel/otlp.sock",
            },
            ("grpc", "unix:///run/chalk-otel/otlp.sock"),
        ),
        (
            {
                "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "grpc",
                "OTEL_EXPORTER_OTLP_ENDPOINT": "http://10.0.0.7:4319",
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://collector-a:4317",
            },
            ("grpc", "http://collector-a:4317"),
        ),
        # Spans to a path with no known metrics equivalent: no metrics, no marker.
        ({"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://collector-a/ingest"}, None),
        ({"OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/json"}, None),
    ],
)
def test_metrics_go_where_the_spans_go(monkeypatch, environment, expected):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert span_metric_destination() == expected


@pytest.mark.parametrize(
    "setting",
    [
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
        "OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_METRICS_COMPRESSION",
        "OTEL_EXPORTER_OTLP_METRICS_INSECURE",
        "OTEL_PYTHON_EXPORTER_OTLP_HTTP_TRACES_CREDENTIAL_PROVIDER",
        "OTEL_PYTHON_EXPORTER_OTLP_GRPC_METRICS_CREDENTIAL_PROVIDER",
    ],
)
def test_a_per_signal_connection_setting_means_no_metrics(monkeypatch, setting):
    """Spans and metrics could connect differently, so the counts might never arrive."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "https://collector-a")
    monkeypatch.setenv(setting, "value")

    assert span_metric_destination() is None


def test_shared_connection_settings_keep_metrics(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "https://collector-a")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=secret")
    monkeypatch.setenv(
        "OTEL_PYTHON_EXPORTER_OTLP_HTTP_CREDENTIAL_PROVIDER", "auth_plugin"
    )

    assert span_metric_destination() == (
        "http/protobuf",
        "https://collector-a/v1/metrics",
    )


def test_metric_overrides_cannot_split_metrics_from_spans(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://10.0.0.7:4320")
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", "http://elsewhere/v1/metrics"
    )
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL", "grpc")

    destination = span_metric_destination()
    exporter = create_metric_exporter(destination)
    try:
        assert destination == ("http/protobuf", "http://10.0.0.7:4320/v1/metrics")
        assert exporter._exporter._endpoint == "http://10.0.0.7:4320/v1/metrics"
    finally:
        exporter.shutdown()


@pytest.mark.parametrize(
    "destination",
    [
        MetricDestination("grpc", "http://10.0.0.7:4319"),
        MetricDestination("http/protobuf", "http://10.0.0.7:4320/v1/metrics"),
    ],
)
def test_metric_exporter_is_cumulative_for_every_instrument(monkeypatch, destination):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE", "delta")
    exporter = create_metric_exporter(destination)
    try:
        protocol = destination.protocol.split("/")[0]
        assert f".{protocol}." in type(exporter._exporter).__module__
        assert set(exporter._preferred_temporality.values()) == {
            AggregationTemporality.CUMULATIVE
        }
    finally:
        exporter.shutdown()


def test_unix_socket_grpc_metric_endpoint_pins_default_authority():
    exporter = create_metric_exporter(
        MetricDestination("grpc", "unix:///run/chalk-otel/otlp.sock")
    )
    try:
        assert (
            "grpc.default_authority",
            "localhost",
        ) in exporter._exporter._channel_options
    finally:
        exporter.shutdown()


def test_metric_export_failures_stay_out_of_application_logs(monkeypatch, caplog):
    exporter = create_metric_exporter(
        MetricDestination("http/protobuf", "http://10.0.0.7:4320/v1/metrics")
    )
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

    def in_memory_meter_provider(resource, _destination):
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


def test_tracing_still_works_when_metric_setup_fails(
    chalk_workload, monkeypatch, collector
):
    def broken_meter_provider(_resource, _destination):
        raise ValueError("invalid compression")

    monkeypatch.setattr(_sdk_metrics, "create_meter_provider", broken_meter_provider)

    provider, meter_provider = _tracing._build_tracer_provider(1.0)
    try:
        assert meter_provider is None
        assert SDK_METRICS_RESOURCE_ATTRIBUTE not in provider.resource.attributes
        _end_one_span(provider)
    finally:
        provider.shutdown()


def test_spans_to_an_unknown_path_are_unmarked(chalk_workload, monkeypatch):
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://collector-a/ingest"
    )

    provider, meter_provider = _tracing._build_tracer_provider(1.0)
    try:
        assert meter_provider is None
        assert chalk_workload == []
        assert SDK_METRICS_RESOURCE_ATTRIBUTE not in provider.resource.attributes
    finally:
        provider.shutdown()


def test_metrics_follow_spans_to_a_customer_collector(monkeypatch, collector):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://10.0.0.7:4320")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", f"{collector}/v1/traces")
    monkeypatch.setenv("OTEL_PYTHON_SDK_INTERNAL_METRICS_ENABLED", "true")
    destinations = []
    monkeypatch.setattr(
        _sdk_metrics,
        "create_meter_provider",
        lambda resource, destination: (
            destinations.append(destination)
            or MeterProvider(resource=resource, metric_readers=[InMemoryMetricReader()])
        ),
    )

    provider, meter_provider = _tracing._build_tracer_provider(1.0)
    try:
        assert destinations == [("http/protobuf", f"{collector}/v1/metrics")]
        assert provider.resource.attributes[SDK_METRICS_RESOURCE_ATTRIBUTE] == "true"
    finally:
        provider.shutdown()
        meter_provider.shutdown()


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


class _StalledCollector(MetricExporter):
    """A metric exporter whose export hangs, like a push to a collector that stopped answering."""

    def __init__(self):
        super().__init__(preferred_temporality={}, preferred_aggregation={})
        self.exporting = threading.Event()
        self.release = threading.Event()
        self.shutdown_timeouts = []

    def export(self, metrics_data, timeout_millis=10_000, **kwargs):
        self.exporting.set()
        self.release.wait(timeout=30)
        return MetricExportResult.SUCCESS

    def force_flush(self, timeout_millis=10_000):
        return True

    def shutdown(self, timeout_millis=30_000, **kwargs):
        self.shutdown_timeouts.append(timeout_millis)


@pytest.fixture
def stalled_meter_provider():
    """A meter provider whose background push is stuck in export."""
    stalled = _StalledCollector()
    reader = PeriodicExportingMetricReader(
        _QuietMetricExporter(stalled),
        export_interval_millis=10,
        export_timeout_millis=1000,
    )
    meter_provider = MeterProvider(
        resource=Resource.create({}), metric_readers=[reader], shutdown_on_exit=False
    )
    meter_provider.get_meter("test").create_counter("work").add(1)
    assert stalled.exporting.wait(timeout=5)
    try:
        yield meter_provider, stalled
    finally:
        stalled.release.set()
        # Stops the reader's thread; a no-op if the test already shut it down.
        reader.shutdown(timeout_millis=1000)
        reader._daemon_thread.join(timeout=2)
        assert not reader._daemon_thread.is_alive()


def test_a_stalled_metric_push_cannot_delay_session_teardown(
    monkeypatch, stalled_meter_provider
):
    meter_provider, _ = stalled_meter_provider
    calls = []
    provider = _RecordingProvider("spans", calls)
    provider.add_span_processor = lambda _processor: None
    monkeypatch.setattr(_tracing, "_get_trace_api", lambda: _TraceApi(provider))
    monkeypatch.setattr(_tracing, "_meter_provider", meter_provider)

    started = time.monotonic()
    _tracing.flush_session_tracing()

    assert time.monotonic() - started < 0.5
    assert calls == ["spans.force_flush"]


def test_exit_returns_within_its_bound_while_a_metric_push_is_stalled(
    stalled_meter_provider,
):
    meter_provider, stalled = stalled_meter_provider

    started = time.monotonic()
    _tracing._shutdown_sdk_metrics(meter_provider)

    assert (
        time.monotonic() - started
        < 2 * _tracing._METRICS_SHUTDOWN_TIMEOUT_MILLIS / 1000
    )
    # The reader passes its remaining time as ``timeout``; the exporter gets it, not 30 s.
    [timeout] = stalled.shutdown_timeouts
    assert timeout <= _tracing._METRICS_SHUTDOWN_TIMEOUT_MILLIS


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

    meter_provider = _sdk_metrics.create_meter_provider(
        Resource.create({}),
        MetricDestination("http/protobuf", "http://10.0.0.7:4320/v1/metrics"),
    )
    try:
        assert registered == []
    finally:
        meter_provider.shutdown(timeout_millis=100)

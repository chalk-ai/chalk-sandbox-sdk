import logging

import pytest
from opentelemetry.sdk.metrics.export import AggregationTemporality, MetricExportResult

from chalkcompute import _sdk_metrics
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

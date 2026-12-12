from __future__ import annotations

from typing import Any, cast
from unittest.mock import MagicMock

import pytest

import chalkcompute._scaling_group as scaling_group_mod
from chalkcompute import ExecutionBackend, NetworkPolicy, ScalingGroup
from chalkcompute._gen.chalk.container.v1 import service_pb as container_pb
from chalkcompute._gen.chalk.scalinggroup.v1 import service_pb as sg_pb
from tests._fakes import ScalingGroupClient


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (None, None),
        (NetworkPolicy(), container_pb.NetworkPolicy()),
        (
            NetworkPolicy(
                allowed_routes=[NetworkPolicy.Route("10.0.0.0/8", ports=[443])],
                denied_routes=["10.1.0.0/16"],
                allowed_hosts={"example.com": []},
            ),
            container_pb.NetworkPolicy(
                allowed_routes=[
                    container_pb.AllowedRoute(
                        route="10.0.0.0/8",
                        port_ranges=[
                            container_pb.PortRange(start_port=443, end_port=443)
                        ],
                    )
                ],
                denied_routes=["10.1.0.0/16"],
                allowed_hosts={"example.com": container_pb.NetworkPolicyRuleList()},
            ),
        ),
    ],
)
def test_scaling_group_deploy_forwards_spec_fields(
    policy: NetworkPolicy | None,
    expected: container_pb.NetworkPolicy | None,
) -> None:
    client = ScalingGroupClient()
    sg = ScalingGroup(
        image="nginx:alpine",
        name="tagged-group",
        tags={"team": "compute"},
        chalk_identity=True,
        network_policy=policy,
    )
    sg._client = cast(Any, client)

    sg.deploy()

    request = client.requests[0]
    assert isinstance(request, sg_pb.CreateScalingGroupRequest)
    assert request.spec is not None and request.spec.container_spec is not None
    assert dict(request.spec.container_spec.tags) == {"team": "compute"}
    assert request.spec.container_spec.has_field("chalk_workload_identity")
    assert request.spec.container_spec.has_field("network_policy") == (
        expected is not None
    )
    assert request.spec.container_spec.network_policy == expected


def test_scaling_group_deploy_forwards_metadata() -> None:
    metadata = {
        "chalk.ai/app-name": "Fraud Explorer",
        "chalk.ai/app-description": "Browse flagged transactions",
        "chalk.ai/app-logo": "https://example.com/logo.png",
    }
    client = ScalingGroupClient()
    sg = ScalingGroup(image="nginx:alpine", name="app-group", metadata=metadata)
    sg._client = cast(Any, client)

    sg.deploy()

    request = client.requests[0]
    assert isinstance(request, sg_pb.CreateScalingGroupRequest)
    assert request.spec is not None
    assert dict(request.spec.metadata) == metadata
    # Metadata is not tags: it must not leak into Kubernetes labels.
    assert request.spec.container_spec is not None
    assert dict(request.spec.container_spec.tags) == {}
    assert sg.info is not None
    assert sg.info.metadata == metadata


def test_scaling_group_deploy_without_metadata_sends_empty_map() -> None:
    client = ScalingGroupClient()
    sg = ScalingGroup(image="nginx:alpine", name="plain-group")
    sg._client = cast(Any, client)

    sg.deploy()

    assert client.requests[0].spec.metadata == {}
    assert sg.info is not None
    assert sg.info.metadata == {}


@pytest.mark.parametrize(
    "metadata", [["chalk.ai/app-name"], {"chalk.ai/app-name": 1}, {1: "x"}]
)
def test_scaling_group_rejects_non_string_metadata(metadata: Any) -> None:
    with pytest.raises(TypeError, match="metadata must be a dict"):
        ScalingGroup(image="nginx:alpine", metadata=metadata)


def test_scaling_group_from_name_reads_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ScalingGroupClient(metadata={"chalk.ai/app-name": "Existing App"})
    monkeypatch.setattr(scaling_group_mod, "ConnectClient", lambda **_: client)

    sg = ScalingGroup.from_name("existing-group")

    assert sg.info is not None
    assert sg.info.metadata == {"chalk.ai/app-name": "Existing App"}


@pytest.mark.parametrize(
    ("json", "data", "expected"),
    [
        ({"hello": "world"}, None, {"hello": "world"}),
        ({"ignored": True}, b"raw", b"raw"),
    ],
)
def test_scaling_group_call_sends_pyqwest_content(
    monkeypatch: pytest.MonkeyPatch,
    json: dict[str, object],
    data: bytes | None,
    expected: object,
) -> None:
    client = ScalingGroupClient()
    sg = ScalingGroup(image="nginx:alpine", name="content-test")
    sg._client = cast(Any, client)
    sg.deploy()
    assert sg.info is not None
    sg.info.web_url = "https://example.com"
    http_client = MagicMock()
    monkeypatch.setattr(scaling_group_mod, "SYNC_HTTP_CLIENT", http_client)

    sg.call("/echo", json=json, data=data)

    assert http_client.execute.call_args.kwargs["content"] == expected


def test_scaling_group_tracing_sets_otel_sampler_env() -> None:
    sg = ScalingGroup(
        image="nginx:alpine", name="traced", env={"APP": "1"}, tracing=True
    )
    assert sg._env == {
        "APP": "1",
        "OTEL_TRACES_SAMPLER": "parentbased_traceidratio",
        "OTEL_TRACES_SAMPLER_ARG": "1.0",
    }


def test_scaling_group_tracing_off_and_default() -> None:
    assert ScalingGroup(image="nginx:alpine", name="off", tracing=False)._env == {
        "OTEL_TRACES_SAMPLER": "always_off"
    }
    assert ScalingGroup(image="nginx:alpine", name="default")._env == {}


@pytest.mark.parametrize(
    "target", [None, ExecutionBackend.ENVIRONMENT, ExecutionBackend.SERVERLESS]
)
def test_scaling_group_deploy_forwards_execution_target(
    target: ExecutionBackend | None,
) -> None:
    client = ScalingGroupClient()
    group = ScalingGroup(image="nginx:alpine", execution_target=target)
    group._client = cast(Any, client)
    group.deploy()

    request = client.requests[0]
    assert isinstance(request, sg_pb.CreateScalingGroupRequest)
    assert request.spec is not None and request.spec.container_spec is not None
    spec = request.spec.container_spec
    assert spec.has_field("execution_target") == (target is not None)
    if target is not None:
        assert (
            spec.execution_target.backend == container_pb.ExecutionBackend[target.name]
        )


def _response(status: int, body: bytes) -> MagicMock:
    response = MagicMock()
    response.status = status
    response.content = body
    return response


_SCALING_UP = (
    b'{"error": "Service Unavailable", "message": "This scaling group is scaling up'
    b' from zero. Please retry in a moment.", "status": 503}'
)
_CONNECT_ERROR = (
    b"upstream connect error or disconnect/reset before headers."
    b" reset reason: connection timeout"
)


def _deployed_group(monkeypatch: pytest.MonkeyPatch, *responses: MagicMock) -> Any:
    client = ScalingGroupClient()
    sg = ScalingGroup(image="nginx:alpine", name="cold-start")
    sg._client = cast(Any, client)
    sg.deploy()
    assert sg.info is not None
    sg.info.web_url = "https://example.com"
    http_client = MagicMock()
    http_client.execute.side_effect = list(responses)
    monkeypatch.setattr(scaling_group_mod, "SYNC_HTTP_CLIENT", http_client)
    monkeypatch.setattr(scaling_group_mod.time, "sleep", lambda _: None)
    return sg, http_client


@pytest.mark.parametrize("body", [_SCALING_UP, _CONNECT_ERROR, b"no healthy upstream"])
def test_scaling_group_call_retries_gateway_unavailable(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    ok = _response(200, b"ok")
    sg, http_client = _deployed_group(
        monkeypatch, _response(503, body), _response(503, body), ok
    )

    assert sg.call("/", json={"x": 1}) is ok
    assert http_client.execute.call_count == 3


def test_scaling_group_call_does_not_retry_app_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_unavailable = _response(503, b"maintenance")
    sg, http_client = _deployed_group(monkeypatch, app_unavailable)

    assert sg.call("/") is app_unavailable
    assert http_client.execute.call_count == 1


def test_scaling_group_call_cold_start_timeout_zero_disables_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unavailable = _response(503, _SCALING_UP)
    sg, http_client = _deployed_group(monkeypatch, unavailable)

    assert sg.call("/", cold_start_timeout=0) is unavailable
    assert http_client.execute.call_count == 1


def test_scaling_group_call_stops_retrying_when_group_unhealthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter(range(0, 1000, 20))
    monkeypatch.setattr(scaling_group_mod.time, "monotonic", lambda: next(clock))
    unavailable = _response(503, _SCALING_UP)
    sg, http_client = _deployed_group(monkeypatch, unavailable, unavailable)
    refresh = MagicMock(return_value=MagicMock(status="Unhealthy"))
    monkeypatch.setattr(sg, "refresh", refresh)

    assert sg.call("/") is unavailable
    assert http_client.execute.call_count == 1
    refresh.assert_called_once()


@pytest.mark.parametrize("old_server", [False, True])
def test_wait_ready_streams_or_polls_on_unimplemented(old_server: bool) -> None:
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    from tests._fakes import FakeConnectClient

    pending = sg_pb.ScalingGroupResponse(id="sg", status="Available")
    ready = sg_pb.ScalingGroupResponse(
        id="sg", status="Available", ready_replicas=1, available_replicas=1
    )
    polls = iter([pending, ready])
    closed = []

    def stream():
        try:
            for state in (pending, ready):
                yield sg_pb.WatchScalingGroupReadinessResponse(scaling_group=state)
        finally:
            closed.append(True)

    def handle(method, request):
        assert request.id == "sg"
        if method == "watch_scaling_group_readiness":
            if old_server:
                raise ConnectError(Code.UNIMPLEMENTED, "older server")
            return stream()
        assert method == "get_scaling_group" and old_server
        return sg_pb.GetScalingGroupResponse(scaling_group=next(polls))

    client = FakeConnectClient(handler=handle)
    group = ScalingGroup._make_empty()
    group._client = cast(Any, client)
    group._scaling_group_id = "sg"
    assert group.wait_ready(timeout=3, poll_interval=0) is group
    assert group._scaling_group_info.ready_replicas == 1
    assert [call.method for call in client.calls] == [
        "watch_scaling_group_readiness",
        *(["get_scaling_group"] * 2 if old_server else []),
    ]
    assert all(0 < call.timeout <= 3 for call in client.calls)
    assert closed == ([] if old_server else [True])


@pytest.mark.parametrize("status", ["ScaledToZero", "Failed"])
def test_deployment_wait_observes_scale_to_zero_and_failure(status: str) -> None:
    from tests._fakes import FakeConnectClient

    def handle(method, request):
        assert method == "watch_scaling_group_readiness"
        state = sg_pb.ScalingGroupResponse(id=request.id, status=status)
        return iter([sg_pb.WatchScalingGroupReadinessResponse(scaling_group=state)])

    group = ScalingGroup._make_empty()
    group._client = cast(Any, FakeConnectClient(handler=handle))
    group._scaling_group_id = "sg"
    if status == "Failed":
        with pytest.raises(scaling_group_mod.ScalingGroupError, match="Failed"):
            group._wait_until_ready(
                timeout=3, poll_interval=0, require_ready_replicas=False
            )
    else:
        group._wait_until_ready(
            timeout=3, poll_interval=0, require_ready_replicas=False
        )
        assert group._scaling_group_info.status == "ScaledToZero"

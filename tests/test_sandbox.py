from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import ANY, MagicMock, patch

import pytest
from chalkcompute import (
    Image,
    NetworkPolicy,
    ResourceDetector,
    Sandbox,
    SandboxSnapshot,
    Secret,
    VolumeCommitPolicy,
)
from connectrpc.client import ConnectClientSync
from connectrpc.code import Code
from connectrpc.codec import proto_binary_codec
from connectrpc.errors import ConnectError as ConnectRpcError
from protobuf import Oneof
from protobuf.wkt import Duration, Timestamp
from chalkcompute._containerspec import ContainerSpec
from chalkcompute._gen.chalk.sandbox.v2 import process_service_pb as process_pb
from chalkcompute._gen.chalk.sandbox.v1 import service_pb as image_pb
from chalkcompute._gen.chalk.sandbox.v2 import service_pb as pb
from chalkcompute._gen.chalk.container.v1 import service_pb as container_pb
from chalkcompute._gen.chalk.sandbox.v2 import snapshot_service_pb as snapshot_pb
from chalkcompute._sandbox import (
    SandboxClient,
    SandboxCreationError,
    SandboxError,
    SandboxNotFoundError,
    SandboxTerminatedError,
    SandboxInfo,
)
from chalkcompute._volume import VolumeMount, VolumeMountType


@pytest.mark.parametrize("next_cursor", [None, ""])
@pytest.mark.parametrize("count", [0, 1])
def test_sandbox_client_list_single_page(count: int, next_cursor: str | None) -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.list_sandboxes.return_value = pb.ListSandboxesResponse(
        sandboxes=[pb.SandboxInfo(id="sandbox-1", status=pb.SandboxStatus.RUNNING)]
        * count,
        next_cursor=next_cursor,
    )
    client._stub = stub
    try:
        sandboxes = client.list()
    finally:
        client.close()

    assert [sandbox.id for sandbox in sandboxes] == ["sandbox-1"] * count
    stub.list_sandboxes.assert_called_once_with(
        pb.ListSandboxesRequest(), headers=client._headers
    )


def test_sandbox_client_list_follows_cursors_through_empty_page() -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.list_sandboxes.side_effect = [
        pb.ListSandboxesResponse(
            sandboxes=[
                pb.SandboxInfo(id=f"sandbox-{i}", status=pb.SandboxStatus.RUNNING)
                for i in range(100)
            ],
            next_cursor="page-2",
        ),
        pb.ListSandboxesResponse(next_cursor="page-3"),
        pb.ListSandboxesResponse(
            sandboxes=[
                pb.SandboxInfo(id="sandbox-100", status=pb.SandboxStatus.TERMINATED)
            ]
        ),
    ]
    client._stub = stub
    try:
        sandboxes = client.list()
    finally:
        client.close()

    assert [sandbox.id for sandbox in sandboxes] == [f"sandbox-{i}" for i in range(101)]
    assert sandboxes[0].status == "running"
    assert sandboxes[-1].status == "terminated"
    calls = stub.list_sandboxes.call_args_list
    assert len(calls) == 3
    assert not calls[0].args[0].has_field("cursor")
    assert [call.args[0].cursor for call in calls[1:]] == ["page-2", "page-3"]
    assert all(call.kwargs == {"headers": client._headers} for call in calls)


@pytest.mark.parametrize("cursors", [["a", "a"], ["a", "b", "a"]])
def test_sandbox_client_list_rejects_cursor_cycles(cursors: list[str]) -> None:
    with SandboxClient() as client:
        stub = MagicMock()
        stub.list_sandboxes.side_effect = [
            pb.ListSandboxesResponse(next_cursor=cursor) for cursor in cursors
        ]
        client._stub = stub
        with pytest.raises(SandboxError, match="repeated pagination cursor"):
            client.list()
        assert stub.list_sandboxes.call_count == len(cursors)


@pytest.mark.parametrize("limit", [0, -1])
def test_sandbox_client_list_limit_without_requests(limit: int) -> None:
    with SandboxClient() as client:
        stub = MagicMock()
        client._stub = stub
        if limit < 0:
            with pytest.raises(ValueError, match="limit must be >= 0"):
                client.list(limit=limit)
        else:
            assert client.list(limit=limit) == []
        stub.list_sandboxes.assert_not_called()


def test_sandbox_client_list_caps_results_and_page_sizes() -> None:
    with SandboxClient() as client:
        stub = MagicMock()
        stub.list_sandboxes.side_effect = [
            pb.ListSandboxesResponse(
                sandboxes=[
                    pb.SandboxInfo(id=f"sandbox-{i}", status=pb.SandboxStatus.RUNNING)
                    for i in range(start, start + 100)
                ],
                next_cursor="next",
            )
            for start in (0, 100)
        ]
        client._stub = stub
        sandboxes = client.list(limit=101)
        assert [sandbox.id for sandbox in sandboxes] == [
            f"sandbox-{i}" for i in range(101)
        ]
        calls = stub.list_sandboxes.call_args_list
        assert len(calls) == 2
        assert [call.args[0].limit for call in calls] == [100, 1]
        assert calls[1].args[0].cursor == "next"


def test_sandbox_list_all_forwards_limit() -> None:
    with patch.object(SandboxClient, "from_env") as from_env:
        client = from_env.return_value
        client.list.return_value = []
        assert Sandbox.list_all(limit=5) == []
        client.list.assert_called_once_with(limit=5)
        client.close.assert_called_once()


class _RecordingSandboxClient:
    _connect = object()

    def __init__(self) -> None:
        self.created_image: str | None = None
        self.create_kwargs: dict[str, object] | None = None

    def _instantiate(self, sandbox: Sandbox, image: str, **kwargs: object) -> None:
        self.created_image = image
        self.create_kwargs = {
            **kwargs,
            "cpu": sandbox._cpu,
            "memory": sandbox._memory,
            "volumes": sandbox._volumes,
        }
        sandbox._id = "sandbox-123"


def test_sandbox_run_builds_image_before_create() -> None:
    client = _RecordingSandboxClient()
    image = Image.debian_slim().run_commands("pip install claude")
    sandbox = Sandbox(
        image=image,
        cpu="2",
        memory="4Gi",
        sandbox_client=client,  # type: ignore[arg-type]
    )

    with patch(
        "chalkcompute._sandbox.build_image", return_value="registry/image:built"
    ) as build:
        sandbox.run(poll_interval=0.25, timeout=30)

    assert client.created_image == "registry/image:built"
    assert client.create_kwargs is not None
    assert client.create_kwargs["cpu"] == "2"
    assert client.create_kwargs["memory"] == "4Gi"
    build.assert_called_once_with(
        client._connect,
        image,
        poll_interval=0.25,
        timeout=30,
    )


class _Stub:
    def __init__(self) -> None:
        self.request: pb.CreateSandboxRequest | None = None

    def get_sandbox(self, request: pb.GetSandboxRequest, **_kwargs: object):
        return pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(
                id=request.id,
                status=pb.SandboxStatus.RUNNING,
                spec=container_pb.ChalkContainerSpec(
                    compute_class=container_pb.ComputeClass.HOST,
                ),
            )
        )

    def create_sandbox(self, request: pb.CreateSandboxRequest, **_kwargs: object):
        self.request = request
        return pb.CreateSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox-123",
                status=pb.SandboxStatus.RUNNING,
                created_at=Timestamp(seconds=1),
            )
        )


@pytest.mark.parametrize("published", [False, True])
def test_create_resolves_only_explicit_named_images(published: bool) -> None:
    lookup = MagicMock()
    lookup.call.return_value = image_pb.GetCustomImageBuildResponse(
        build=image_pb.CustomImageBuildSummary(image_ref="registry/image:pinned")
    )
    stub = MagicMock(wraps=_Stub())
    with patch("chalkcompute._connect.ConnectClient", return_value=lookup):
        image = Image.from_name("analytics:stable") if published else "analytics:stable"
        with SandboxClient() as client:
            client._stub = stub
            client.create(image=image, wait=False)

    stub.create_sandbox.assert_called_once()
    request = stub.create_sandbox.call_args.args[0]
    assert request.source.field == "spec"
    assert request.source.value.has_field("image_name") == published
    assert request.source.value.image_name == ("analytics:stable" if published else "")
    assert request.source.value.image == (
        "registry/image:pinned" if published else "analytics:stable"
    )
    if published:
        lookup.call.assert_called_once()
        assert lookup.call.call_args.args[1].identifier == Oneof(
            "published_name", "analytics:stable"
        )
    else:
        lookup.call.assert_not_called()


class _ErrorAfterBuildStub:
    def create_sandbox(self, request: pb.CreateSandboxRequest, **_kwargs: object):
        return pb.CreateSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox-123",
                status=pb.SandboxStatus.PENDING,
                created_at=Timestamp(seconds=1),
            )
        )

    def get_sandbox(self, request: pb.GetSandboxRequest, **_kwargs: object):
        assert request.id == "sandbox-123"
        return pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox-123",
                status=pb.SandboxStatus.FAILED,
                created_at=Timestamp(seconds=1),
                status_message="pod failed readiness probe: connection refused",
                status_details="Traceback:\n  load_config()\nValueError: invalid",
            )
        )

    def watch_sandbox_readiness(
        self, request: pb.WatchSandboxReadinessRequest, **_kwargs: object
    ):
        assert list(request.ids) == ["sandbox-123"]
        yield pb.WatchSandboxReadinessResponse(
            results=[
                pb.SandboxReadinessResult(
                    id="sandbox-123",
                    status=pb.SandboxStatus.FAILED,
                    status_message="pod failed readiness probe: connection refused",
                )
            ]
        )


class _SucceededDuringCreationStub:
    def create_sandbox(self, request: pb.CreateSandboxRequest, **_kwargs: object):
        return pb.CreateSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox-123",
                status=pb.SandboxStatus.PENDING,
                created_at=Timestamp(seconds=1),
            )
        )

    def watch_sandbox_readiness(
        self, request: pb.WatchSandboxReadinessRequest, **_kwargs: object
    ):
        assert list(request.ids) == ["sandbox-123"]
        assert request.timeout is not None
        assert request.timeout.seconds == 600
        yield pb.WatchSandboxReadinessResponse(
            results=[
                pb.SandboxReadinessResult(
                    id="sandbox-123",
                    status=pb.SandboxStatus.SUCCEEDED,
                    status_message="Exit code 0",
                )
            ]
        )


class _ReadinessSequenceStub:
    def __init__(self, statuses: list[pb.SandboxStatus]) -> None:
        self.statuses = iter(statuses)

    def create_sandbox(self, request: pb.CreateSandboxRequest, **_kwargs: object):
        return pb.CreateSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox-123",
                status=pb.SandboxStatus.PENDING,
                created_at=Timestamp(seconds=1),
            )
        )

    def watch_sandbox_readiness(self, request, **_kwargs: object):
        raise ConnectRpcError(Code.UNIMPLEMENTED, "older server")

    def get_sandbox(self, request: pb.GetSandboxRequest, **_kwargs: object):
        assert request.id == "sandbox-123"
        return pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox-123",
                status=next(self.statuses),
                created_at=Timestamp(seconds=1),
            )
        )


def test_sandbox_client_default_readiness_poll_matches_cli_backoff() -> None:
    statuses = [pb.SandboxStatus.PENDING] * 8 + [pb.SandboxStatus.RUNNING]
    client = SandboxClient()
    client._stub = _ReadinessSequenceStub(statuses)  # type: ignore[assignment]
    try:
        with patch("chalkcompute._sandbox.time.sleep") as sleep:
            sandbox = client.create("python:3.14-slim", timeout=30)
    finally:
        client.close()

    assert sandbox.info is not None
    assert sandbox.info.status == "running"
    delays = [call.args[0] for call in sleep.call_args_list]
    assert delays == pytest.approx(
        [0.025, 0.0375, 0.05625, 0.084375, 0.1265625, 0.18984375, 0.25, 0.25]
    )


def test_sandbox_client_explicit_readiness_poll_interval_is_unchanged() -> None:
    statuses = [pb.SandboxStatus.PENDING] * 3 + [pb.SandboxStatus.RUNNING]
    client = SandboxClient()
    client._stub = _ReadinessSequenceStub(statuses)  # type: ignore[assignment]
    try:
        with patch("chalkcompute._sandbox.time.sleep") as sleep:
            sandbox = client.create("python:3.14-slim", poll_interval=0.1, timeout=30)
    finally:
        client.close()

    assert sandbox.info is not None
    assert [call.args[0] for call in sleep.call_args_list] == [0.1, 0.1, 0.1]


def test_sandbox_run_keeps_default_image_build_poll_interval() -> None:
    client = _RecordingSandboxClient()
    image = Image.debian_slim().run_commands("pip install claude")
    sandbox = Sandbox(image=image, sandbox_client=client)  # type: ignore[arg-type]

    with patch(
        "chalkcompute._sandbox.build_image", return_value="registry/image:built"
    ) as build:
        sandbox.run()

    build.assert_called_once_with(
        client._connect,
        image,
        poll_interval=0.5,
        timeout=600.0,
    )
    assert client.create_kwargs is not None
    assert client.create_kwargs["poll_interval"] is None


def test_sandbox_client_create_sends_image_uri_not_image_spec() -> None:
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        with patch(
            "chalkcompute._sandbox.build_image", return_value="registry/image:built"
        ) as build:
            client.create(
                Image.debian_slim().run_commands("echo hello"),
                wait=False,
            )
    finally:
        client.close()

    assert stub.request is not None
    assert stub.request.source.value.image == "registry/image:built"
    build.assert_called_once()


def test_sandbox_snapshot_wait_restore_and_fork() -> None:
    client = SandboxClient()
    sandbox_stub = MagicMock()
    sandbox_stub.create_sandbox.side_effect = [
        pb.CreateSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="restored-sandbox",
                status=pb.SandboxStatus.RUNNING,
                created_at=Timestamp(seconds=2),
            )
        ),
        pb.CreateSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="forked-sandbox",
                status=pb.SandboxStatus.RUNNING,
                created_at=Timestamp(seconds=3),
            )
        ),
    ]
    client._stub = sandbox_stub  # type: ignore[assignment]

    snapshot_stub = MagicMock()
    in_progress = snapshot_pb.SandboxSnapshot(
        id="snapshot-123",
        sandbox_id="sandbox-123",
        status=snapshot_pb.SandboxSnapshotStatus.IN_PROGRESS,
        created_at=Timestamp(seconds=1),
    )
    completed = snapshot_pb.SandboxSnapshot(
        id="snapshot-123",
        sandbox_id="sandbox-123",
        status=snapshot_pb.SandboxSnapshotStatus.COMPLETED,
        created_at=Timestamp(seconds=1),
        completed_at=Timestamp(seconds=2),
    )
    snapshot_stub.start_sandbox_snapshot.return_value = (
        snapshot_pb.StartSandboxSnapshotResponse(snapshot=in_progress)
    )
    snapshot_stub.get_sandbox_snapshot.side_effect = [
        snapshot_pb.GetSandboxSnapshotResponse(snapshot=completed)
    ]
    client._snapshot_stub = snapshot_stub  # type: ignore[assignment]

    snapshot = client.get("sandbox-123").snapshot()
    restored = snapshot.restore()
    fork = snapshot.restore()

    assert snapshot.status == "completed"
    assert restored.id == "restored-sandbox"
    assert fork.id == "forked-sandbox"
    assert restored.id != fork.id
    assert (
        snapshot_stub.start_sandbox_snapshot.call_args.args[0].sandbox_id
        == "sandbox-123"
    )
    assert snapshot_stub.get_sandbox_snapshot.call_count == 1
    assert sandbox_stub.create_sandbox.call_count == 2
    for call in sandbox_stub.create_sandbox.call_args_list:
        request = call.args[0]
        assert request.source.field == "snapshot_id"
        assert request.source.value == "snapshot-123"


def test_sandbox_snapshot_from_id_and_list_snapshots() -> None:
    client = SandboxClient()
    snapshot_stub = MagicMock()
    first = snapshot_pb.SandboxSnapshot(
        id="snapshot-1",
        sandbox_id="sandbox-123",
        status=snapshot_pb.SandboxSnapshotStatus.COMPLETED,
    )
    second = snapshot_pb.SandboxSnapshot(
        id="snapshot-2",
        sandbox_id="sandbox-123",
        status=snapshot_pb.SandboxSnapshotStatus.COMPLETED,
    )
    snapshot_stub.get_sandbox_snapshot.return_value = (
        snapshot_pb.GetSandboxSnapshotResponse(snapshot=first)
    )
    snapshot_stub.list_sandbox_snapshots.side_effect = [
        snapshot_pb.ListSandboxSnapshotsResponse(
            snapshots=[first], next_cursor="page-2"
        ),
        snapshot_pb.ListSandboxSnapshotsResponse(snapshots=[second]),
    ]
    client._snapshot_stub = snapshot_stub  # type: ignore[assignment]

    hydrated = SandboxSnapshot.from_id("snapshot-1", client=client)
    snapshots = client.list_snapshots("sandbox-123")

    assert hydrated.id == "snapshot-1"
    assert [snapshot.id for snapshot in snapshots] == ["snapshot-1", "snapshot-2"]
    assert snapshot_stub.list_sandbox_snapshots.call_count == 2
    assert (
        snapshot_stub.list_sandbox_snapshots.call_args_list[1].args[0].cursor
        == "page-2"
    )
    assert snapshot_stub.list_sandbox_snapshots.call_args_list[0].args[
        0
    ].filters.sandbox_ids == ["sandbox-123"]
    hydrated.delete()
    assert (
        snapshot_stub.delete_sandbox_snapshot.call_args.args[0].snapshot_id
        == "snapshot-1"
    )


def test_sandbox_suspend_and_restore_refresh_info() -> None:
    client = SandboxClient()
    stub = MagicMock()
    snapshot_stub = MagicMock()
    client._snapshot_stub = snapshot_stub  # type: ignore[assignment]
    snapshot_stub.start_sandbox_snapshot.return_value = (
        snapshot_pb.StartSandboxSnapshotResponse(
            snapshot=snapshot_pb.SandboxSnapshot(
                id="suspension-1",
                sandbox_id="sandbox-123",
                status=snapshot_pb.SandboxSnapshotStatus.PENDING,
            ),
        )
    )
    snapshot_stub.get_sandbox_snapshot.return_value = (
        snapshot_pb.GetSandboxSnapshotResponse(
            snapshot=snapshot_pb.SandboxSnapshot(
                id="suspension-1",
                sandbox_id="sandbox-123",
                status=snapshot_pb.SandboxSnapshotStatus.COMPLETED,
            ),
        )
    )
    stub.get_sandbox.side_effect = [
        pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox-123",
                status=pb.SandboxStatus.SUSPENDED,
                created_at=Timestamp(seconds=1),
            )
        ),
        pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox-123",
                status=pb.SandboxStatus.RUNNING,
                created_at=Timestamp(seconds=1),
            )
        ),
    ]
    client._stub = stub  # type: ignore[assignment]
    sandbox = client.get("sandbox-123")

    sandbox.suspend()
    assert sandbox.info is not None and sandbox.info.status == "suspended"
    sandbox.restore()

    assert sandbox.info is not None and sandbox.info.status == "running"
    stub.suspend_sandbox.assert_not_called()
    request = snapshot_stub.start_sandbox_snapshot.call_args.args[0]
    assert request.sandbox_id == "sandbox-123"
    assert request.idempotency_key
    assert request.leave_running is False
    snapshot_stub.get_sandbox_snapshot.assert_called_once()
    assert (
        snapshot_stub.get_sandbox_snapshot.call_args.args[0].snapshot_id
        == "suspension-1"
    )
    stub.resume_sandbox.assert_called_once_with(
        pb.ResumeSandboxRequest(id="sandbox-123"), headers=client._headers
    )


def test_sandbox_restore_retries_conflict_while_suspended_resource_deletes() -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.resume_sandbox.side_effect = [
        ConnectRpcError(
            Code.UNKNOWN,
            "creating ChalkContainer CR: the server reported a conflict "
            "(post chalkcontainers.meta.k8s.io)",
        ),
        pb.ResumeSandboxResponse(),
    ]
    stub.get_sandbox.return_value = pb.GetSandboxResponse(
        sandbox=pb.SandboxInfo(
            id="sandbox-123",
            status=pb.SandboxStatus.RUNNING,
            created_at=Timestamp(seconds=1),
        )
    )
    client._stub = stub  # type: ignore[assignment]
    sandbox = client.get("sandbox-123")

    with patch("chalkcompute._sandbox.time.sleep") as sleep:
        sandbox.restore()

    assert stub.resume_sandbox.call_count == 2
    sleep.assert_called_once_with(0.25)
    assert sandbox.info is not None and sandbox.info.status == "running"


@pytest.mark.parametrize("use_client_create", [False, True])
def test_sandbox_mixed_env_serializes_secret_references(use_client_create) -> None:
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    env = {
        "GIT_AUTHOR_NAME": "Elliot Marx",
        "SUPER_SECRET_VALUE": Secret.from_chalk_env("TOKEN"),
    }
    secrets = [Secret.from_chalk_env("OTHER")]
    try:
        if use_client_create:
            client.create("ubuntu:latest", env=env, secrets=secrets, wait=False)
        else:
            Sandbox(
                image="ubuntu:latest", env=env, secrets=secrets, sandbox_client=client
            ).run(wait=False)
    finally:
        client.close()

    assert stub.request is not None
    spec = stub.request.source.value
    assert dict(spec.env_vars) == {"GIT_AUTHOR_NAME": "Elliot Marx"}
    assert [ref.source.value for ref in spec.secret_refs] == ["OTHER", "TOKEN"]
    assert dict(spec.secret_refs[1].aliases) == {"TOKEN": "SUPER_SECRET_VALUE"}


@pytest.mark.parametrize("use_client_create", [False, True])
@pytest.mark.parametrize("host_pool_id", [None, "cmg1a2b3c0000q8j9k0l1m2n3o"])
def test_sandbox_host_pool_placement(
    use_client_create: bool, host_pool_id: str | None
) -> None:
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        if use_client_create:
            client.create("ubuntu:latest", host_pool_id=host_pool_id, wait=False)
        else:
            Sandbox(
                image="ubuntu:latest", host_pool_id=host_pool_id, sandbox_client=client
            ).run(wait=False)
    finally:
        client.close()

    assert stub.request is not None
    placement = stub.request.source.value.placement
    if host_pool_id is None:
        assert placement is None
    else:
        assert placement is not None
        assert placement.field == "host_placement"
        assert placement.value.host_pool_id == host_pool_id


@pytest.mark.parametrize("use_client_create", [False, True])
@pytest.mark.parametrize("trace_syscalls", [None, ["openat", "connect"]])
def test_trace_syscalls(
    use_client_create: bool, trace_syscalls: list[str] | None
) -> None:
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    options = {} if trace_syscalls is None else {"trace_syscalls": trace_syscalls}
    try:
        if use_client_create:
            client.create("ubuntu:latest", wait=False, **options)
        else:
            Sandbox(image="ubuntu:latest", sandbox_client=client, **options).run(
                wait=False
            )
    finally:
        client.close()

    assert stub.request is not None
    assert list(stub.request.source.value.trace_syscalls) == (trace_syscalls or [])


def test_sandbox_add_credentials_configures_env_and_network_policy(monkeypatch) -> None:
    def host_bindings(sandbox: Sandbox, host: str) -> dict[str, str | Secret]:
        assert sandbox._network_policy is not None
        return {
            placeholder: secret
            for rule in sandbox._network_policy.allowed_hosts[host]
            for transform in rule.transforms
            for placeholder, secret in transform.headers_secrets.items()
        }

    # A single host and single secret produce one placeholder-backed host binding.
    sandbox = Sandbox(image="ubuntu:latest").add_credentials(
        "api.openai.com", "OPENAI_API_KEY"
    )
    openai_placeholder = sandbox._env["OPENAI_API_KEY"]
    assert openai_placeholder.startswith("__chalk-secret-")
    assert host_bindings(sandbox, "api.openai.com") == {
        openai_placeholder: Secret.from_chalk_env("OPENAI_API_KEY")
    }

    # Multiple hosts and one secret reuse one placeholder across every host.
    sandbox = Sandbox(image="ubuntu:latest").add_credentials(
        ["api.openai.com", "*.openai.com"], "OPENAI_API_KEY"
    )
    openai_placeholder = sandbox._env["OPENAI_API_KEY"]
    for host in ("api.openai.com", "*.openai.com"):
        assert host_bindings(sandbox, host) == {
            openai_placeholder: Secret.from_chalk_env("OPENAI_API_KEY")
        }

    # A single host and multiple secrets produce distinct placeholders on one host.
    sandbox = Sandbox(image="ubuntu:latest").add_credentials(
        "api.example.com",
        "API_KEY",
        Secret.from_local_env("LOCAL_TOKEN"),
    )
    api_placeholder = sandbox._env["API_KEY"]
    local_placeholder = sandbox._env["LOCAL_TOKEN"]
    assert api_placeholder != local_placeholder
    assert host_bindings(sandbox, "api.example.com") == {
        api_placeholder: Secret.from_chalk_env("API_KEY"),
        local_placeholder: Secret.from_local_env("LOCAL_TOKEN"),
    }

    # Multiple hosts and multiple secrets install every binding on every host.
    sandbox = Sandbox(image="ubuntu:latest").add_credentials(
        ["sts.amazonaws.com", "*.amazonaws.com"],
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
    )
    aws_bindings = {
        sandbox._env["AWS_ACCESS_KEY_ID"]: Secret.from_chalk_env("AWS_ACCESS_KEY_ID"),
        sandbox._env["AWS_SECRET_ACCESS_KEY"]: Secret.from_chalk_env(
            "AWS_SECRET_ACCESS_KEY"
        ),
    }
    assert host_bindings(sandbox, "sts.amazonaws.com") == aws_bindings
    assert host_bindings(sandbox, "*.amazonaws.com") == aws_bindings

    # Chaining different credentials onto one host preserves both bindings.
    sandbox = (
        Sandbox(image="ubuntu:latest")
        .add_credentials("api.example.com", "FIRST_KEY")
        .add_credentials("api.example.com", "SECOND_KEY")
    )
    assert host_bindings(sandbox, "api.example.com") == {
        sandbox._env["FIRST_KEY"]: Secret.from_chalk_env("FIRST_KEY"),
        sandbox._env["SECOND_KEY"]: Secret.from_chalk_env("SECOND_KEY"),
    }

    # Chaining one credential onto different hosts reuses its original placeholder.
    sandbox = (
        Sandbox(image="ubuntu:latest")
        .add_credentials("openai.com", "API_KEY")
        .add_credentials("*.openai.com", "API_KEY")
    )
    api_placeholder = sandbox._env["API_KEY"]
    assert host_bindings(sandbox, "openai.com") == {
        api_placeholder: Secret.from_chalk_env("API_KEY")
    }
    assert host_bindings(sandbox, "*.openai.com") == {
        api_placeholder: Secret.from_chalk_env("API_KEY")
    }

    # Existing unrelated env, secrets, and policy entries remain unchanged.
    existing_rule = NetworkPolicy.Rule(
        transforms=[NetworkPolicy.Transformer(headers={"x-existing": "yes"})]
    )
    existing_secret = Secret.from_chalk_env("UNRELATED_SECRET")
    network_policy = NetworkPolicy(
        denied_routes=["169.254.0.0/16"],
        allowed_hosts={"api.example.com": [existing_rule]},
    )
    sandbox = Sandbox(
        image="ubuntu:latest",
        env={"MODE": "test"},
        secrets=[existing_secret],
        network_policy=network_policy,
    ).add_credentials("api.example.com", "API_KEY")
    assert sandbox._env["MODE"] == "test"
    assert sandbox._secrets == [existing_secret]
    assert sandbox._network_policy is network_policy
    assert sandbox._network_policy.denied_routes == ["169.254.0.0/16"]
    assert sandbox._network_policy.allowed_hosts["api.example.com"][0] is existing_rule
    assert host_bindings(sandbox, "api.example.com") == {
        sandbox._env["API_KEY"]: Secret.from_chalk_env("API_KEY")
    }

    # Existing headers_secrets bindings are reused while new bindings are appended.
    existing_placeholder = "some-user-placeholder"
    existing_transform = NetworkPolicy.Transformer(
        headers_secrets={existing_placeholder: Secret.from_chalk_env("EXISTING_KEY")}
    )
    network_policy = NetworkPolicy(
        allowed_hosts={
            "api.example.com": [NetworkPolicy.Rule(transforms=[existing_transform])]
        }
    )
    sandbox = Sandbox(
        image="ubuntu:latest",
        env={"EXISTING_KEY": existing_placeholder},
        network_policy=network_policy,
    ).add_credentials("api.example.com", "EXISTING_KEY", "NEW_KEY")
    assert sandbox._network_policy is network_policy
    assert existing_transform.headers_secrets == {
        existing_placeholder: Secret.from_chalk_env("EXISTING_KEY")
    }
    assert host_bindings(sandbox, "api.example.com") == {
        existing_placeholder: Secret.from_chalk_env("EXISTING_KEY"),
        sandbox._env["NEW_KEY"]: Secret.from_chalk_env("NEW_KEY"),
    }

    # An existing literal env value blocks a credential with the same env name.
    with pytest.raises(
        ValueError, match="environment variable 'API_KEY' is already set"
    ):
        Sandbox(image="ubuntu:latest", env={"API_KEY": "literal"}).add_credentials(
            "api.example.com", "API_KEY"
        )

    # An existing standalone secret blocks a network credential with the same env name.
    with pytest.raises(ValueError, match="already populated by secrets"):
        Sandbox(
            image="ubuntu:latest",
            secrets=[Secret.from_chalk_env("API_KEY")],
        ).add_credentials("api.example.com", "API_KEY")

    # An env-mapped secret alias blocks a network credential using the same alias.
    with pytest.raises(ValueError, match="already populated by secrets"):
        Sandbox(
            image="ubuntu:latest",
            env={"API_KEY": Secret.from_chalk_env("SOURCE_KEY")},
        ).add_credentials("api.example.com", "API_KEY")

    # Re-adding an identical binding to the same host is a no-op.
    sandbox = Sandbox(image="ubuntu:latest").add_credentials(
        "api.example.com", "API_KEY"
    )
    assert sandbox._network_policy is not None
    rule_count = len(sandbox._network_policy.allowed_hosts["api.example.com"])
    sandbox.add_credentials("api.example.com", "API_KEY")
    assert len(sandbox._network_policy.allowed_hosts["api.example.com"]) == rule_count

    # Rebinding one placeholder to a different credential on the same host fails.
    sandbox = Sandbox(image="ubuntu:latest").add_credentials(
        "api.example.com", "API_KEY"
    )
    with pytest.raises(ValueError, match="already bound to a different secret"):
        sandbox.add_credentials(
            "api.example.com",
            Secret.from_chalk_env("OTHER_KEY", alias="API_KEY"),
        )

    # Duplicate hosts in one call are rejected explicitly.
    with pytest.raises(ValueError, match="hosts must not contain duplicates"):
        Sandbox(image="ubuntu:latest").add_credentials(
            ["api.example.com", "api.example.com"], "API_KEY"
        )

    # Duplicate credential env names in one call are rejected explicitly.
    with pytest.raises(ValueError, match="specified more than once"):
        Sandbox(image="ubuntu:latest").add_credentials(
            "api.example.com", "API_KEY", "API_KEY"
        )

    # Local credentials resolve on a copied policy while the original remains reusable.
    monkeypatch.setenv("LOCAL_TOKEN", "secret-value")
    client = _RecordingSandboxClient()
    sandbox = Sandbox(
        image="ubuntu:latest",
        sandbox_client=client,  # type: ignore[arg-type]
    ).add_credentials("api.example.com", Secret.from_local_env("LOCAL_TOKEN"))
    with patch("chalkcompute._secret._upsert_secret") as upsert:
        sandbox.run()
    upsert.assert_called_once_with(client._connect, "LOCAL_TOKEN", "secret-value", ANY)
    assert client.create_kwargs is not None
    resolved_policy = client.create_kwargs["network_policy"]
    assert isinstance(resolved_policy, NetworkPolicy)
    resolved_transform = resolved_policy.allowed_hosts["api.example.com"][0].transforms[
        0
    ]
    assert resolved_transform.headers_secrets == {
        sandbox._env["LOCAL_TOKEN"]: "LOCAL_TOKEN"
    }
    assert host_bindings(sandbox, "api.example.com") == {
        sandbox._env["LOCAL_TOKEN"]: Secret.from_local_env("LOCAL_TOKEN")
    }


def test_sandbox_client_create_default_identity() -> None:
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        client.create("python:3.14-slim", wait=False)
    finally:
        client.close()

    assert stub.request is not None
    assert stub.request.source.value.has_field("chalk_workload_identity")
    assert (
        stub.request.source.value.chalk_workload_identity.mode
        == container_pb.IdentityMode.CREATOR_IDENTITY
    )


def test_sandbox_client_create_sends_resource_detectors() -> None:
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        client.create(
            "python:3.14-slim",
            resource_detectors=[ResourceDetector.GITHUB_PULL_REQUESTS],
            wait=False,
        )
    finally:
        client.close()

    assert stub.request is not None
    detection = stub.request.source.value.resource_detection
    assert detection is not None
    assert list(detection.detectors) == [
        container_pb.ResourceDetector.GITHUB_PULL_REQUESTS
    ]


def test_resource_detector_implicitly_allows_its_hosts() -> None:
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    policy = NetworkPolicy(allowed_hosts={"example.com": []})
    try:
        client.create(
            "python:3.14-slim",
            network_policy=policy,
            resource_detectors=[ResourceDetector.GITHUB_PULL_REQUESTS],
            wait=False,
        )
        client.create(
            "python:3.14-slim",
            resource_detectors=[ResourceDetector.GITHUB_PULL_REQUESTS],
            wait=False,
        )
    finally:
        client.close()

    # The caller's policy is not mutated.
    assert list(policy.allowed_hosts) == ["example.com"]
    assert stub.request is not None
    assert "api.github.com" in stub.request.source.value.network_policy.allowed_hosts


def test_sandbox_client_create_omits_resource_detection_by_default() -> None:
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        client.create("python:3.14-slim", wait=False)
    finally:
        client.close()

    assert stub.request is not None
    assert not stub.request.source.value.has_field("resource_detection")


def test_sandbox_rejects_invalid_resource_detectors() -> None:
    with pytest.raises(TypeError, match="resource_detectors must be a list"):
        Sandbox(
            image="python:3.14-slim",
            resource_detectors=["github_pull_requests"],  # type: ignore[list-item]
        )


def test_sandbox_rejects_non_bool_chalk_identity() -> None:
    with pytest.raises(TypeError, match="chalk_identity must be a bool"):
        Sandbox(
            image="python:3.14-slim",
            chalk_identity="yes",  # type: ignore[arg-type]
        )


def test_sandbox_client_create_defaults_entrypoint_to_sleep_infinity() -> None:
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        sandbox = client.create("python:3.14-slim", wait=False)
    finally:
        client.close()

    assert stub.request is not None
    assert list(stub.request.source.value.entrypoint) == ["sleep", "infinity"]
    assert sandbox.image_uri == "python:3.14-slim"


def test_sandbox_client_create_forwards_container_fields() -> None:
    from chalkcompute import ComputeClass, ContainerSecurityPolicy, KernelPolicy
    from chalkcompute._gen.chalk.container.v1 import service_pb as container_pb

    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        client.create(
            "python:3.14-slim",
            gpu="nvidia-l4",
            port=8080,
            authenticated=True,
            lifetime="30s",
            tags={"team": "compute"},
            compute_class=ComputeClass.HOST,
            security_policy=ContainerSecurityPolicy(
                kernel_policy=KernelPolicy.RESTRICTED
            ),
            wait=False,
        )
    finally:
        client.close()

    assert stub.request is not None
    spec = stub.request.source.value
    assert spec.resources is not None
    assert spec.resources.gpu == "nvidia-l4"
    assert spec.port == 8080
    assert spec.authentication == "AUTHENTICATED"
    assert dict(spec.tags) == {"team": "compute"}
    assert spec.compute_class == container_pb.ComputeClass.HOST
    assert spec.security_policy is not None
    assert spec.has_field("lifetime")


@pytest.fixture
def no_caller_tracing(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """Record, instead of performing, the caller-side tracing setup ``tracing=`` triggers."""
    calls: list[None] = []
    monkeypatch.setattr(
        "chalkcompute._sandbox._request_tracing_intent", lambda: calls.append(None)
    )
    return calls


def _created_env(tracing: object, env: dict[str, str] | None = None) -> dict[str, str]:
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        client.create("python:3.14-slim", env=env, tracing=tracing, wait=False)
    finally:
        client.close()
    assert stub.request is not None
    return dict(stub.request.source.value.env_vars)


def test_sandbox_tracing_true_traces_every_root(no_caller_tracing) -> None:
    env = _created_env(True, env={"APP": "1"})
    assert env == {
        "APP": "1",
        "OTEL_TRACES_SAMPLER": "parentbased_traceidratio",
        "OTEL_TRACES_SAMPLER_ARG": "1.0",
    }
    assert no_caller_tracing == [None]


def test_sandbox_tracing_policy_sets_root_sample_rate(no_caller_tracing) -> None:
    from chalkcompute import TracingPolicy

    env = _created_env(TracingPolicy(sample_rate=0.1))
    assert env["OTEL_TRACES_SAMPLER"] == "parentbased_traceidratio"
    assert env["OTEL_TRACES_SAMPLER_ARG"] == "0.1"
    assert no_caller_tracing == [None]


def test_sandbox_tracing_false_turns_tracing_off(no_caller_tracing) -> None:
    env = _created_env(False)
    assert env["OTEL_TRACES_SAMPLER"] == "always_off"
    assert "OTEL_TRACES_SAMPLER_ARG" not in env
    assert no_caller_tracing == []


def test_sandbox_tracing_default_keeps_platform_sampler(no_caller_tracing) -> None:
    env = _created_env(None, env={"APP": "1"})
    assert env == {"APP": "1"}
    assert no_caller_tracing == []


def test_sandbox_tracing_conflicts_with_explicit_sampler_env(no_caller_tracing) -> None:
    with pytest.raises(ValueError, match="OTEL_TRACES_SAMPLER"):
        Sandbox(
            image="ubuntu:latest",
            env={"OTEL_TRACES_SAMPLER": "always_on"},
            tracing=True,
        )


def test_sandbox_handle_rejects_tracing() -> None:
    with pytest.raises(TypeError, match="cannot be combined"):
        Sandbox(client=SandboxClient(), sandbox_id="sandbox-123", tracing=True)


def test_sandbox_exec_hands_trace_context_to_the_process(monkeypatch) -> None:
    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    monkeypatch.setattr(
        "chalkcompute._sandbox.trace_env",
        lambda: {"TRACEPARENT": traceparent, "BAGGAGE": "session.id=abc"},
    )
    client = SandboxClient()
    stub = _ProcessStub()
    client._process_stub = stub  # type: ignore[assignment]
    client._stub = _Stub()  # type: ignore[assignment]
    try:
        Sandbox(client=client, sandbox_id="sandbox-123").exec(
            "env", env={"APP": "1", "BAGGAGE": "mine=1"}
        )
    finally:
        client.close()

    assert stub.request is not None
    assert dict(stub.request.command.value.env_vars) == {
        "APP": "1",
        "TRACEPARENT": traceparent,
        # The caller's explicit value wins over the propagated one.
        "BAGGAGE": "mine=1",
    }


class _RuntimeStub:
    def __init__(self) -> None:
        self.spec = None

    def execute_python(self, requests, **_kwargs: object):
        from chalkcompute._gen.chalk.sandbox.v1 import runtime_service_pb as runtime_pb

        self.spec = next(requests).message.value
        return iter(
            [
                runtime_pb.ExecutePythonResponse(
                    message=Oneof(
                        "completed",
                        runtime_pb.PythonExecutionCompleted(
                            exit_code=0,
                            outcome=runtime_pb.PythonExecutionOutcome.SUCCEEDED,
                        ),
                    )
                )
            ]
        )


def test_sandbox_execute_python_hands_trace_context_to_the_process(
    monkeypatch,
) -> None:
    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    monkeypatch.setattr(
        "chalkcompute._sandbox.trace_env", lambda: {"TRACEPARENT": traceparent}
    )
    client = SandboxClient()
    stub = _RuntimeStub()
    client._runtime_stub = stub  # type: ignore[assignment]
    try:
        execution = Sandbox(client=client, sandbox_id="sandbox-123").execute_python(
            "print(1)", env={"APP": "1"}
        )
    finally:
        client.close()

    assert execution.succeeded
    assert stub.spec is not None
    assert dict(stub.spec.env) == {"APP": "1", "TRACEPARENT": traceparent}


def test_sandbox_exec_without_a_trace_adds_no_env(monkeypatch) -> None:
    monkeypatch.setattr("chalkcompute._sandbox.trace_env", lambda: {})
    client = SandboxClient()
    stub = _ProcessStub()
    client._process_stub = stub  # type: ignore[assignment]
    client._stub = _Stub()  # type: ignore[assignment]
    try:
        Sandbox(client=client, sandbox_id="sandbox-123").exec("env")
    finally:
        client.close()

    assert stub.request is not None
    assert dict(stub.request.command.value.env_vars) == {}


def test_sandbox_client_create_propagates_backend_error_details() -> None:
    client = SandboxClient()
    client._stub = _ErrorAfterBuildStub()  # type: ignore[assignment]
    try:
        with pytest.raises(SandboxCreationError) as exc_info:
            client.create("python:3.14-slim", poll_interval=0, timeout=30)
    finally:
        client.close()

    error = exc_info.value
    assert str(error) == (
        "Sandbox sandbox-123 entered failed state during creation: "
        "pod failed readiness probe: connection refused\n"
        "Traceback:\n  load_config()\nValueError: invalid"
    )
    assert error.sandbox_id == "sandbox-123"
    assert error.status == "failed"
    assert error.status_message == "pod failed readiness probe: connection refused"
    assert error.status_details == "Traceback:\n  load_config()\nValueError: invalid"
    assert error.build_id is None


def test_sandbox_client_create_accepts_succeeded_during_readiness_wait() -> None:
    client = SandboxClient()
    client._stub = _SucceededDuringCreationStub()  # type: ignore[assignment]
    try:
        sandbox = client.create("python:3.14-slim", poll_interval=0)
    finally:
        client.close()

    assert sandbox.info is not None
    assert sandbox.info.status == "succeeded"


@pytest.mark.parametrize("batch_size", [1, 1000])
def test_wait_until_ready_sends_one_rpc_and_preserves_order(batch_size: int) -> None:
    client = SandboxClient()
    stub = MagicMock()

    def wait(request: pb.WatchSandboxReadinessRequest, **_kwargs: object):
        yield pb.WatchSandboxReadinessResponse(
            results=[
                pb.SandboxReadinessResult(id=id, status=pb.SandboxStatus.RUNNING)
                for id in request.ids
            ]
        )

    stub.watch_sandbox_readiness.side_effect = wait
    client._stub = stub
    ids = [f"sandbox-{index}" for index in range(batch_size)]
    try:
        outcomes = client.wait_until_ready(ids, timeout=30)
    finally:
        client.close()

    assert [outcome.id for outcome in outcomes] == ids
    assert all(outcome.status == "running" for outcome in outcomes)
    stub.watch_sandbox_readiness.assert_called_once()
    assert stub.watch_sandbox_readiness.call_args.kwargs["timeout_ms"] == 30_000


def test_fallback_after_partial_stream_polls_only_pending_ids() -> None:
    client = SandboxClient()
    stub = MagicMock()
    client._stub = stub

    def partial():
        yield pb.WatchSandboxReadinessResponse(
            results=[
                pb.SandboxReadinessResult(
                    id="second", status=pb.SandboxStatus.SUCCEEDED
                )
            ]
        )
        raise ConnectRpcError(Code.UNIMPLEMENTED, "unavailable")

    stub.watch_sandbox_readiness.return_value = partial()
    try:
        with patch.object(
            client,
            "_poll_until_ready",
            return_value=SandboxInfo(id="first", status="running", created_at=""),
        ) as poll:
            results = client.wait_until_ready(["first", "second"])
    finally:
        client.close()
    assert [(r.id, r.status) for r in results] == [
        ("first", "running"),
        ("second", "succeeded"),
    ]
    assert poll.call_count == 1
    assert poll.call_args.args == ("first",)


def test_stream_renews_only_pending_ids_and_keeps_request_order() -> None:
    client = SandboxClient()
    stub = MagicMock()
    client._stub = stub

    def message(id: str):
        return pb.WatchSandboxReadinessResponse(
            results=[pb.SandboxReadinessResult(id=id, status=pb.SandboxStatus.RUNNING)]
        )

    def first():
        yield pb.WatchSandboxReadinessResponse()
        yield message("second")
        raise ConnectRpcError(Code.DEADLINE_EXCEEDED, "watch window elapsed")

    stub.watch_sandbox_readiness.side_effect = [first(), [message("first")]]
    try:
        with patch("chalkcompute._sandbox.time.monotonic", side_effect=[0.0, 600.0]):
            results = client.wait_until_ready(["first", "second"], timeout=900)
    finally:
        client.close()
    assert [row.id for row in results] == ["first", "second"]
    calls = stub.watch_sandbox_readiness.call_args_list
    assert [(list(c.args[0].ids), c.args[0].timeout.seconds) for c in calls] == [
        (["first", "second"], 600),
        (["first"], 300),
    ]
    stub.get_sandbox.assert_not_called()


@pytest.mark.parametrize("received", [[], ["a", "a"], ["other"]])
def test_stream_rejects_incomplete_or_unexpected_results(received: list[str]) -> None:
    client = SandboxClient()
    stub = MagicMock()
    client._stub = stub
    stub.watch_sandbox_readiness.return_value = [
        pb.WatchSandboxReadinessResponse(
            results=[
                pb.SandboxReadinessResult(id=id, status=pb.SandboxStatus.RUNNING)
                for id in received
            ]
        )
    ]
    try:
        with pytest.raises(SandboxError, match="stream"):
            client.wait_until_ready(["a", "b"])
    finally:
        client.close()


@pytest.mark.parametrize(
    ("ids", "timeout", "message"),
    [
        ([], 30, "at least one sandbox id is required"),
        ([""], 30, "sandbox ids must not be empty"),
        (["same", "same"], 30, "sandbox ids must be unique"),
        ([f"sandbox-{index}" for index in range(1001)], 30, "at most 1000"),
        (["sandbox"], 0, "timeout must be greater than zero"),
    ],
)
def test_wait_until_ready_validates_locally(
    ids: list[str], timeout: float, message: str
) -> None:
    client = SandboxClient()
    stub = MagicMock()
    client._stub = stub
    try:
        with pytest.raises(ValueError, match=message):
            client.wait_until_ready(ids, timeout=timeout)
    finally:
        client.close()

    stub.watch_sandbox_readiness.assert_not_called()


def test_wait_until_ready_unimplemented_falls_back_for_whole_batch() -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.watch_sandbox_readiness.side_effect = ConnectRpcError(
        Code.UNIMPLEMENTED, "old server"
    )
    responses = {
        "first": [pb.SandboxStatus.PENDING, pb.SandboxStatus.FAILED],
        "second": [pb.SandboxStatus.RUNNING],
    }

    def get_sandbox(request: pb.GetSandboxRequest, **_kwargs: object):
        status = responses[request.id].pop(0)
        return pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(id=request.id, status=status)
        )

    stub.get_sandbox.side_effect = get_sandbox
    client._stub = stub
    try:
        with patch("chalkcompute._sandbox.time.sleep") as sleep:
            outcomes = client.wait_until_ready(["first", "second"], timeout=30)
    finally:
        client.close()

    assert [outcome.id for outcome in outcomes] == ["first", "second"]
    assert [outcome.status for outcome in outcomes] == ["failed", "running"]
    assert [call.args[0].id for call in stub.get_sandbox.call_args_list] == [
        "first",
        "first",
        "second",
    ]
    sleep.assert_called_once_with(0.5)


def test_poll_until_ready_preserves_legacy_contract() -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.get_sandbox.side_effect = [
        pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(id="sandbox", status=pb.SandboxStatus.PENDING)
        ),
        pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox",
                status=pb.SandboxStatus.SUCCEEDED,
                status_message="completed",
                status_details="details",
            )
        ),
    ]
    client._stub = stub
    try:
        with patch("chalkcompute._sandbox.time.sleep") as sleep:
            info = client._poll_until_ready("sandbox", poll_interval=0.25, timeout=30)
    finally:
        client.close()

    assert isinstance(info, SandboxInfo)
    assert info.id == "sandbox"
    assert info.status == "succeeded"
    assert info.status_message == "completed"
    assert info.status_details == "details"
    sleep.assert_called_once_with(0.25)


def test_wait_until_ready_does_not_cache_unimplemented_capability() -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.watch_sandbox_readiness.side_effect = ConnectRpcError(
        Code.UNIMPLEMENTED, "rolling fleet"
    )
    stub.get_sandbox.return_value = pb.GetSandboxResponse(
        sandbox=pb.SandboxInfo(id="sandbox", status=pb.SandboxStatus.RUNNING)
    )
    client._stub = stub
    try:
        client.wait_until_ready(["sandbox"], timeout=30)
        client.wait_until_ready(["sandbox"], timeout=30)
    finally:
        client.close()

    assert stub.watch_sandbox_readiness.call_count == 2


def test_wait_until_ready_handles_mixed_old_and_new_replicas() -> None:
    client = SandboxClient()
    stub = MagicMock()
    ready = pb.WatchSandboxReadinessResponse(
        results=[
            pb.SandboxReadinessResult(id="sandbox", status=pb.SandboxStatus.RUNNING)
        ]
    )
    stub.watch_sandbox_readiness.side_effect = [
        ConnectRpcError(Code.UNIMPLEMENTED, "old replica"),
        [ready],
    ]
    stub.get_sandbox.return_value = pb.GetSandboxResponse(
        sandbox=pb.SandboxInfo(id="sandbox", status=pb.SandboxStatus.RUNNING)
    )
    client._stub = stub
    try:
        first = client.wait_until_ready(["sandbox"], timeout=30)
        second = client.wait_until_ready(["sandbox"], timeout=30)
    finally:
        client.close()

    assert first == second
    assert stub.watch_sandbox_readiness.call_count == 2
    stub.get_sandbox.assert_called_once()


def test_create_uses_poll_interval_for_unimplemented_fallback() -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.create_sandbox.return_value = pb.CreateSandboxResponse(
        sandbox=pb.SandboxInfo(
            id="sandbox",
            status=pb.SandboxStatus.PENDING,
            created_at=Timestamp(seconds=1),
        )
    )
    stub.watch_sandbox_readiness.side_effect = ConnectRpcError(
        Code.UNIMPLEMENTED, "old server"
    )
    stub.get_sandbox.side_effect = [
        pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(id="sandbox", status=pb.SandboxStatus.PENDING)
        ),
        pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(id="sandbox", status=pb.SandboxStatus.SUCCEEDED)
        ),
    ]
    client._stub = stub
    try:
        with patch("chalkcompute._sandbox.time.sleep") as sleep:
            sandbox = client.create("python:3.14-slim", poll_interval=0)
    finally:
        client.close()

    assert sandbox.info is not None
    assert sandbox.info.status == "succeeded"
    sleep.assert_called_once_with(0)


@pytest.mark.parametrize(
    "code",
    [
        Code.DEADLINE_EXCEEDED,
        Code.CANCELED,
        Code.PERMISSION_DENIED,
        Code.UNAVAILABLE,
        Code.INTERNAL,
        Code.FAILED_PRECONDITION,
    ],
)
def test_wait_until_ready_does_not_fallback_for_other_codes(code: Code) -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.watch_sandbox_readiness.side_effect = ConnectRpcError(code, "failure")
    client._stub = stub
    try:
        with pytest.raises(ConnectRpcError) as exc_info:
            client.wait_until_ready(["sandbox"], timeout=30)
    finally:
        client.close()

    assert exc_info.value.code == code
    stub.get_sandbox.assert_not_called()


def test_wait_until_ready_maps_not_found_without_fallback() -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.watch_sandbox_readiness.side_effect = ConnectRpcError(
        Code.NOT_FOUND, "missing"
    )
    client._stub = stub
    try:
        with pytest.raises(SandboxNotFoundError):
            client.wait_until_ready(["sandbox"], timeout=30)
    finally:
        client.close()

    stub.get_sandbox.assert_not_called()


def test_wait_until_ready_fallback_uses_original_deadline() -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.watch_sandbox_readiness.side_effect = ConnectRpcError(
        Code.UNIMPLEMENTED, "old server"
    )
    client._stub = stub
    try:
        with (
            patch(
                "chalkcompute._sandbox.time.monotonic",
                side_effect=[100.0, 101.0],
            ),
            patch.object(
                client,
                "_poll_until_ready",
                return_value=SandboxInfo(id="sandbox", status="running", created_at=""),
            ) as poll,
        ):
            result = client.wait_until_ready(["sandbox"], timeout=3)
    finally:
        client.close()

    assert result[0].status == "running"
    poll.assert_called_once_with("sandbox", poll_interval=0.5, timeout=2.0)


def test_sandbox_wait_until_ready_hides_singleton_batch() -> None:
    client = SandboxClient()
    stub = MagicMock()
    stub.watch_sandbox_readiness.return_value = [
        pb.WatchSandboxReadinessResponse(
            results=[
                pb.SandboxReadinessResult(
                    id="sandbox-123",
                    status=pb.SandboxStatus.RUNNING,
                )
            ]
        )
    ]
    client._stub = stub
    sandbox = Sandbox(client=client, sandbox_id="sandbox-123")
    sandbox._info = SandboxInfo(id="sandbox-123", status="pending", created_at="")
    try:
        result = sandbox.wait_until_ready(timeout=30)
    finally:
        client.close()

    assert result is sandbox
    assert sandbox.info is not None
    assert sandbox.info.status == "running"
    request = stub.watch_sandbox_readiness.call_args.args[0]
    assert list(request.ids) == ["sandbox-123"]


class _PermissionDeniedOnGetStub:
    def watch_sandbox_readiness(self, request, **kwargs):
        raise ConnectRpcError(Code.UNIMPLEMENTED, "old server")

    def __init__(self) -> None:
        self.terminate_request: pb.TerminateSandboxRequest | None = None

    def create_sandbox(self, request: pb.CreateSandboxRequest, **_kwargs: object):
        return pb.CreateSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox-123",
                status=pb.SandboxStatus.PENDING,
                created_at=Timestamp(seconds=1),
            )
        )

    def get_sandbox(self, request: pb.GetSandboxRequest, **_kwargs: object):
        raise ConnectRpcError(Code.PERMISSION_DENIED, "deploy.read required")

    def terminate_sandbox(self, request: pb.TerminateSandboxRequest, **_kwargs: object):
        self.terminate_request = request
        return pb.TerminateSandboxResponse()


def test_sandbox_id_survives_permission_denied_during_readiness_poll() -> None:
    client = SandboxClient()
    stub = _PermissionDeniedOnGetStub()
    client._stub = stub  # type: ignore[assignment]
    sandbox = Sandbox(image="ubuntu:latest", sandbox_client=client)
    try:
        with pytest.raises(
            SandboxError, match="sandbox-123 was created and is still running"
        ):
            with patch("chalkcompute._sandbox.time.sleep"):
                sandbox.run(poll_interval=0, timeout=30)

        # run() lost the handle before this fix: the id below was None, and
        # terminate() raised "Sandbox is not running" instead of cleaning up.
        assert sandbox.id == "sandbox-123"
        sandbox.terminate()
        assert stub.terminate_request is not None
        assert stub.terminate_request.id == "sandbox-123"
    finally:
        client.close()


def test_sandbox_terminate_reuses_run_client_after_readiness_failure() -> None:
    # Unlike the test above, this sandbox has no sandbox_client= at
    # construction, so run() must resolve one via SandboxClient.from_env().
    # terminate() should reuse that same client rather than resolving a
    # second, differently-authenticated one through _require_client().
    fake_client = SandboxClient()
    fake_client._stub = _PermissionDeniedOnGetStub()  # type: ignore[assignment]
    sandbox = Sandbox(image="ubuntu:latest")

    try:
        with patch.object(
            SandboxClient, "from_env", return_value=fake_client
        ) as from_env:
            with pytest.raises(SandboxError, match="still running"):
                with patch("chalkcompute._sandbox.time.sleep"):
                    sandbox.run(poll_interval=0, timeout=30)

            sandbox.terminate()

        from_env.assert_called_once_with(chalk_client=None)
        assert fake_client._stub.terminate_request is not None
        assert fake_client._stub.terminate_request.id == "sandbox-123"
    finally:
        fake_client.close()


@pytest.mark.parametrize(
    "volume_type", [VolumeMountType.EMPTY_DIR, VolumeMountType.SHARED_MEMORY]
)
def test_sandbox_terminate_ephemeral_mount_does_not_create_volume_client(
    volume_type,
) -> None:
    with SandboxClient() as client:
        stub = MagicMock(wraps=_Stub())
        stub.terminate_sandbox = MagicMock(return_value=pb.TerminateSandboxResponse())
        stub.refresh_sandbox_credentials = MagicMock()
        stub.get_sandbox_credential_refresh_status = MagicMock()
        client._stub = stub
        sandbox = Sandbox(
            image="ubuntu:latest",
            sandbox_client=client,
            volumes=[VolumeMount("scratch", "/tmp", type=volume_type)],
        )
        sandbox.run()

        with patch("chalkcompute._sandbox.VolumeClient.from_connect") as from_connect:
            sandbox.terminate()

        from_connect.assert_not_called()
        stub.terminate_sandbox.assert_called_once_with(
            pb.TerminateSandboxRequest(id="sandbox-123"), headers=client._headers
        )


@pytest.fixture(params=[False, True], ids=["created", "attached"])
def lifecycle_sandbox(
    request: pytest.FixtureRequest,
) -> Iterator[tuple[Sandbox, MagicMock]]:
    with SandboxClient() as client:
        stub = MagicMock(wraps=_Stub())
        stub.terminate_sandbox = MagicMock(return_value=pb.TerminateSandboxResponse())
        stub.refresh_sandbox_credentials = MagicMock()
        stub.get_sandbox_credential_refresh_status = MagicMock()
        client._stub = stub
        sandbox = (
            client.get("sandbox-123")
            if request.param
            else Sandbox(image="ubuntu:latest", sandbox_client=client).run()
        )
        yield sandbox, stub


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    "status, message",
    [
        (pb.SandboxStatus.TERMINATED, "Termination requested"),
        (pb.SandboxStatus.SUCCEEDED, "Process completed"),
    ],
)
def test_sandbox_info_after_terminate_reads_server_metadata(
    lifecycle_sandbox: tuple[Sandbox, MagicMock],
    cached: bool,
    status: pb.SandboxStatus,
    message: str,
) -> None:
    sandbox, stub = lifecycle_sandbox
    if cached:
        sandbox.refresh()
    stub.get_sandbox.reset_mock()
    stub.get_sandbox.return_value = pb.GetSandboxResponse(
        sandbox=pb.SandboxInfo(
            id="sandbox-123",
            status=status,
            created_at=Timestamp(seconds=1),
            name="retained-sandbox",
            status_message=message,
        )
    )

    sandbox.terminate(grace_period_seconds=30)
    sandbox.terminate()
    stub.get_sandbox.assert_not_called()
    stub.terminate_sandbox.assert_called_once_with(
        pb.TerminateSandboxRequest(id="sandbox-123", grace_period=Duration(seconds=30)),
        headers=sandbox._client._headers,
    )

    info = sandbox.info
    assert info is not None
    assert info.id == "sandbox-123"
    assert info.status == status.name.lower()
    assert info.status_message == message
    assert info.name == "retained-sandbox"
    assert info.created_at == "1970-01-01T00:00:01+00:00"
    assert sandbox.info is info
    stub.get_sandbox.assert_called_once_with(
        pb.GetSandboxRequest(id="sandbox-123"), headers=sandbox._client._headers
    )

    refreshed = sandbox.refresh()
    assert refreshed == info
    assert refreshed is not info
    assert stub.get_sandbox.call_count == 2


def test_abandon_commits_after_termination(
    lifecycle_sandbox: tuple[Sandbox, MagicMock],
) -> None:
    sandbox, stub = lifecycle_sandbox
    sandbox.terminate()
    request = stub.terminate_sandbox.call_args.args[0]
    assert request.volume_commit_policy == pb.VolumeCommitPolicy.UNSPECIFIED

    sandbox.terminate(volume_commit_policy=VolumeCommitPolicy.ABANDON)
    request = stub.terminate_sandbox.call_args.args[0]
    assert request.id == "sandbox-123"
    assert request.volume_commit_policy == pb.VolumeCommitPolicy.ABANDON


@pytest.mark.parametrize(
    "code, error, message",
    [
        (Code.PERMISSION_DENIED, SandboxError, "deploy.read required"),
        (Code.NOT_FOUND, SandboxNotFoundError, "Sandbox sandbox-123 not found"),
    ],
)
def test_sandbox_metadata_errors_after_terminate(
    lifecycle_sandbox: tuple[Sandbox, MagicMock],
    code: Code,
    error: type[Exception],
    message: str,
) -> None:
    sandbox, stub = lifecycle_sandbox
    stub.get_sandbox.side_effect = ConnectRpcError(code, "deploy.read required")

    sandbox.terminate()
    stub.get_sandbox.assert_not_called()
    with pytest.raises(error, match=message):
        _ = sandbox.info
    with pytest.raises(error, match=message):
        sandbox.refresh()
    assert all(
        call.args[0].id == "sandbox-123" for call in stub.get_sandbox.call_args_list
    )


@pytest.mark.parametrize(
    "operation", ["exec", "fs", "snapshot", "suspend", "restore", "refresh_credentials"]
)
def test_sandbox_running_operations_after_terminate_report_termination(
    lifecycle_sandbox: tuple[Sandbox, MagicMock], operation: str
) -> None:
    sandbox, stub = lifecycle_sandbox
    sandbox.terminate()

    with pytest.raises(SandboxTerminatedError, match="sandbox-123 has terminated"):
        if operation == "exec":
            sandbox.exec("echo", "hello")
        elif operation == "fs":
            sandbox.fs.read_bytes("/tmp/example")
        else:
            getattr(sandbox, operation)()
    stub.get_sandbox.assert_not_called()


def test_sandbox_failed_termination_preserves_running_handle(
    lifecycle_sandbox: tuple[Sandbox, MagicMock],
) -> None:
    sandbox, stub = lifecycle_sandbox
    previous_info = sandbox.refresh()
    stub.terminate_sandbox.side_effect = ConnectRpcError(
        Code.UNAVAILABLE, "retry later"
    )

    with pytest.raises(ConnectRpcError, match="retry later"):
        sandbox.terminate()
    assert sandbox.id == "sandbox-123"
    assert sandbox.info is previous_info

    stub.terminate_sandbox.side_effect = None
    sandbox.terminate()
    assert stub.terminate_sandbox.call_count == 2


def test_sandbox_metadata_survives_volume_cleanup_failure(
    lifecycle_sandbox: tuple[Sandbox, MagicMock],
) -> None:
    sandbox, stub = lifecycle_sandbox
    sandbox._volumes = [VolumeMount("owned", "/data", type=VolumeMountType.CHALKFS)]
    sandbox._volume_client = MagicMock()
    stub.get_sandbox.return_value = pb.GetSandboxResponse(
        sandbox=pb.SandboxInfo(id="sandbox-123", status=pb.SandboxStatus.TERMINATED)
    )

    with patch(
        "chalkcompute._sandbox.cleanup_owned_volumes",
        side_effect=RuntimeError("cleanup failed"),
    ):
        with pytest.raises(RuntimeError, match="cleanup failed"):
            sandbox.terminate()

    assert sandbox.info is not None and sandbox.info.status == "terminated"
    sandbox.terminate()
    stub.terminate_sandbox.assert_called_once()


@pytest.mark.parametrize("failure_stage", [None, "build", "create", "readiness"])
def test_sandbox_rerun_clears_terminated_metadata(failure_stage: str | None) -> None:
    with SandboxClient() as client:
        stub = MagicMock(wraps=_Stub())
        stub.terminate_sandbox = MagicMock(return_value=pb.TerminateSandboxResponse())
        stub.refresh_sandbox_credentials = MagicMock()
        stub.get_sandbox_credential_refresh_status = MagicMock()
        client._stub = stub
        sandbox = Sandbox(image="ubuntu:latest", sandbox_client=client).run()
        sandbox.terminate()
        stub.get_sandbox.return_value = pb.GetSandboxResponse(
            sandbox=pb.SandboxInfo(id="sandbox-123", status=pb.SandboxStatus.TERMINATED)
        )
        assert sandbox.info is not None and sandbox.info.status == "terminated"
        stub.get_sandbox.reset_mock()

        if failure_stage == "build":
            sandbox._image = Image.debian_slim()
            with patch.object(
                sandbox, "_build_image", side_effect=RuntimeError("build failed")
            ):
                with pytest.raises(RuntimeError, match="build failed"):
                    sandbox.run()
        else:
            stub.create_sandbox.return_value = pb.CreateSandboxResponse(
                sandbox=pb.SandboxInfo(
                    id="sandbox-456",
                    status=pb.SandboxStatus.PENDING
                    if failure_stage == "readiness"
                    else pb.SandboxStatus.RUNNING,
                )
            )
            stub.get_sandbox.return_value = pb.GetSandboxResponse(
                sandbox=pb.SandboxInfo(
                    id="sandbox-456", status=pb.SandboxStatus.RUNNING
                )
            )
            if failure_stage == "create":
                stub.create_sandbox.side_effect = ConnectRpcError(
                    Code.UNAVAILABLE, "retry later"
                )
                with pytest.raises(ConnectRpcError, match="retry later"):
                    sandbox.run()
            elif failure_stage == "readiness":
                stub.watch_sandbox_readiness = MagicMock(
                    side_effect=ConnectRpcError(Code.UNIMPLEMENTED, "old server")
                )
                stub.get_sandbox.side_effect = ConnectRpcError(
                    Code.PERMISSION_DENIED, "deploy.read required"
                )
                with pytest.raises(SandboxError, match="still running"):
                    sandbox.run()
                stub.get_sandbox.side_effect = None
            else:
                sandbox.run()

        if failure_stage in {"build", "create"}:
            assert sandbox.id is None
            assert sandbox.info is None
            stub.get_sandbox.assert_not_called()
        else:
            assert sandbox.id == "sandbox-456"
            assert sandbox.info is not None and sandbox.info.id == "sandbox-456"
            assert sandbox.info.status == "running"
            assert all(
                call.args[0].id == "sandbox-456"
                for call in stub.get_sandbox.call_args_list
            )
            sandbox.terminate()
            assert stub.terminate_sandbox.call_args.args[0].id == "sandbox-456"


class _RerunPermissionDeniedStub:
    def watch_sandbox_readiness(self, request, **kwargs):
        raise ConnectRpcError(Code.UNIMPLEMENTED, "old server")

    def __init__(self) -> None:
        self.create_calls = 0
        self.terminate_calls: list[str] = []

    def create_sandbox(self, request: pb.CreateSandboxRequest, **_kwargs: object):
        self.create_calls += 1
        sandbox_id = f"sandbox-{self.create_calls}"
        status = (
            pb.SandboxStatus.RUNNING
            if self.create_calls == 1
            else pb.SandboxStatus.PENDING
        )
        return pb.CreateSandboxResponse(
            sandbox=pb.SandboxInfo(
                id=sandbox_id, status=status, created_at=Timestamp(seconds=1)
            )
        )

    def get_sandbox(self, request: pb.GetSandboxRequest, **_kwargs: object):
        raise ConnectRpcError(Code.PERMISSION_DENIED, "deploy.read required")

    def terminate_sandbox(self, request: pb.TerminateSandboxRequest, **_kwargs: object):
        self.terminate_calls.append(request.id)
        return pb.TerminateSandboxResponse()


def test_sandbox_terminate_flag_resets_before_a_retried_run() -> None:
    client = SandboxClient()
    stub = _RerunPermissionDeniedStub()
    client._stub = stub  # type: ignore[assignment]
    sandbox = Sandbox(image="ubuntu:latest", sandbox_client=client)
    try:
        sandbox.run()
        assert sandbox.id == "sandbox-1"
        sandbox.terminate()
        assert sandbox.id is None
        assert stub.terminate_calls == ["sandbox-1"]

        with pytest.raises(SandboxError, match="still running"):
            with patch("chalkcompute._sandbox.time.sleep"):
                sandbox.run(poll_interval=0, timeout=30)
        assert sandbox.id == "sandbox-2"

        # Before the fix, _terminated stayed True from the earlier
        # terminate() call (only reset after _instantiate returns), so this
        # silently no-op'd instead of terminating the new sandbox.
        sandbox.terminate()
        assert stub.terminate_calls == ["sandbox-1", "sandbox-2"]
    finally:
        client.close()


class _ProcessStub:
    def __init__(self) -> None:
        self.request: process_pb.OpenSessionRequest | None = None

    def open_session(self, requests, **_kwargs: object):
        self.request = next(requests)
        return iter(
            [
                process_pb.OpenSessionResponse(
                    event=Oneof(
                        "session_attached",
                        process_pb.SessionAttached(session_id="session-123"),
                    )
                ),
                process_pb.OpenSessionResponse(
                    event=Oneof(
                        "output_data",
                        process_pb.OutputData(
                            stream=process_pb.OutputData.Stream.STDOUT,
                            data=b"hello\\n",
                        ),
                    )
                ),
                process_pb.OpenSessionResponse(
                    event=Oneof("process_exited", process_pb.ProcessExited(exit_code=0))
                ),
            ]
        )


def test_sandbox_exec_uses_v2_process_service() -> None:
    client = SandboxClient()
    stub = _ProcessStub()
    client._process_stub = stub  # type: ignore[assignment]
    client._stub = _Stub()  # type: ignore[assignment]
    try:
        result = Sandbox(client=client, sandbox_id="sandbox-123").exec("echo", "hello")
    finally:
        client.close()

    assert result.session_id == "session-123"
    assert result.stdout == b"hello\\n"
    assert result.stderr == b""
    assert result.exit_code == 0
    assert stub.request is not None
    assert stub.request.command.value.sandbox_id == "sandbox-123"
    assert stub.request.command.value.command == "echo"
    assert list(stub.request.command.value.args) == ["hello"]


class _ReattachProcessStub:
    def __init__(self) -> None:
        self.calls = 0

    def open_session(self, requests, **_kwargs: object):
        next(requests)
        self.calls += 1
        if self.calls == 1:
            yield process_pb.OpenSessionResponse(
                seq=1,
                event=Oneof(
                    "session_attached",
                    process_pb.SessionAttached(session_id="session-123"),
                ),
            )
            yield process_pb.OpenSessionResponse(
                seq=2,
                event=Oneof(
                    "output_data",
                    process_pb.OutputData(
                        stream=process_pb.OutputData.Stream.STDOUT,
                        data=b"hello",
                    ),
                ),
            )
            raise ConnectRpcError(Code.UNAVAILABLE, "disconnected")

        yield process_pb.OpenSessionResponse(
            seq=2,
            event=Oneof(
                "output_data",
                process_pb.OutputData(
                    stream=process_pb.OutputData.Stream.STDOUT,
                    data=b"hello",
                ),
            ),
        )
        yield process_pb.OpenSessionResponse(
            seq=3,
            event=Oneof("process_exited", process_pb.ProcessExited(exit_code=0)),
        )


def test_sandbox_reattach() -> None:
    client = SandboxClient()
    client._process_stub = _ReattachProcessStub()  # type: ignore[assignment]
    client._stub = _Stub()  # type: ignore[assignment]
    try:
        with patch("chalkcompute._sandbox.time.sleep"):
            result = Sandbox(client=client, sandbox_id="sandbox-123").exec("echo")
    finally:
        client.close()

    assert result.session_id == "session-123"
    assert result.stdout == b"hello"
    assert result.exit_code == 0


_H2_RESET = object()
_H2_STREAM_END = object()
_H2_RESET_MESSAGE = (
    "client error (SendRequest): http2 error: stream error sent by user: "
    "unexpected internal error encountered"
)


class _H2Transport:
    """Stands in for ``ConnectClientSync._send_request_bidi_stream`` over
    pyqwest/hyper: drains requests on a thread, encodes them, and turns any
    request-side exception into the opaque h2 reset on the response side."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def send(self, requests, ctx):
        self.calls.append(ctx.method.name)
        events: queue.Queue[object] = queue.Queue()

        def drain() -> None:
            codec = proto_binary_codec()
            try:
                for request in requests:
                    codec.encode(request)
                    events.put(request)
                    if (
                        isinstance(request, process_pb.OpenSessionRequest)
                        and request.command.field == "stdin_eof"
                    ):
                        return
            except Exception:
                events.put(_H2_RESET)
                return
            events.put(_H2_STREAM_END)

        threading.Thread(target=drain, daemon=True).start()
        return self._responses(events)

    @staticmethod
    def _responses(events: queue.Queue[object]):
        while True:
            item = events.get(timeout=5)
            if item is _H2_RESET:
                raise ConnectRpcError(Code.UNAVAILABLE, _H2_RESET_MESSAGE)
            if item is _H2_STREAM_END:
                return
            if not isinstance(item, process_pb.OpenSessionRequest):
                continue
            match item.command.field:
                case "new_process" | "attach_session":
                    yield process_pb.OpenSessionResponse(
                        event=Oneof(
                            "session_attached",
                            process_pb.SessionAttached(session_id="session-123"),
                        )
                    )
                case "stdin_eof":
                    yield process_pb.OpenSessionResponse(
                        event=Oneof(
                            "output_data",
                            process_pb.OutputData(
                                stream=process_pb.OutputData.Stream.STDOUT,
                                data=b"hello\n",
                            ),
                        )
                    )
                    yield process_pb.OpenSessionResponse(
                        event=Oneof(
                            "process_exited", process_pb.ProcessExited(exit_code=0)
                        )
                    )
                    return


@contextmanager
def _h2_transport() -> Iterator[_H2Transport]:
    """Patch the transport under every generated stub. Stubs built inside the
    block keep their production ``rpc_interceptors()`` chain; the patch must
    stay active for their calls too, since the chain binds it at construction.
    Retry backoff sleeps are skipped."""
    transport = _H2Transport()

    def send(_client: object, requests, ctx):
        return transport.send(requests, ctx)

    with (
        patch.object(ConnectClientSync, "_send_request_bidi_stream", send),
        patch("chalkcompute._rpc.time.sleep"),
    ):
        yield transport


def _h2_sandbox() -> tuple[SandboxClient, Sandbox]:
    client = SandboxClient()
    client._stub = _Stub()  # type: ignore[assignment]
    return client, Sandbox(client=client, sandbox_id="sandbox-123")


def _list_command_new_process() -> process_pb.OpenSessionRequest:
    return process_pb.OpenSessionRequest(
        command=Oneof(
            "new_process",
            process_pb.NewProcess(sandbox_id="sandbox-123", command=["echo"]),  # type: ignore[arg-type]
        )
    )


def test_sandbox_exec_list_command_raises_type_error_without_rpc() -> None:
    with _h2_transport() as transport:
        client, sandbox = _h2_sandbox()
        try:
            with pytest.raises(TypeError, match=r'exec\("echo", "hello"\)'):
                sandbox.exec(["echo", "hello"])  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="args must be str"):
                sandbox.exec_start("echo", 1)  # type: ignore[arg-type]
        finally:
            client.close()
    assert transport.calls == []


def test_open_session_surfaces_request_encode_error() -> None:
    with _h2_transport() as transport:
        client, _sandbox = _h2_sandbox()
        try:
            responses = client._process_stub.open_session(
                iter([_list_command_new_process()])
            )
            with pytest.raises(TypeError, match="expected string") as exc_info:
                list(responses)
        finally:
            client.close()
    assert isinstance(exc_info.value.__cause__, ConnectRpcError)
    assert exc_info.value.__cause__.code == Code.UNAVAILABLE
    assert transport.calls == ["OpenSession"]


def test_sandbox_exec_request_error_after_attach_does_not_reattach() -> None:
    with _h2_transport() as transport:
        client, sandbox = _h2_sandbox()
        try:
            process = sandbox.exec_start("cat")
            first = next(process.output())
            assert first.session_id == "session-123"
            # write_stdin rejects 123 up front, so enqueue a request that
            # only fails at encode time to exercise the mid-stream path.
            process._request_queue.put(
                process_pb.OpenSessionRequest(
                    command=Oneof("stdin_data", process_pb.StdinData(data=123))  # type: ignore[arg-type]
                )
            )
            process.close_stdin()
            with patch("chalkcompute._sandbox.time.sleep"):
                with pytest.raises(TypeError, match="expected bytes") as exc_info:
                    process.wait()
        finally:
            client.close()
    assert isinstance(exc_info.value.__cause__, ConnectRpcError)
    assert transport.calls == ["OpenSession"]


def test_sandbox_exec_over_h2_transport_happy_path() -> None:
    with _h2_transport() as transport:
        client, sandbox = _h2_sandbox()
        try:
            result = sandbox.exec("echo", "hello")
        finally:
            client.close()
    assert result.stdout == b"hello\n"
    assert result.exit_code == 0
    assert transport.calls == ["OpenSession"]


def test_successful_bidi_stream_encodes_each_message_once() -> None:
    codec_type = type(proto_binary_codec())
    real_encode = codec_type.encode
    encoded: list[object] = []

    def counting_encode(self, message):
        encoded.append(message)
        return real_encode(self, message)

    with _h2_transport(), patch.object(codec_type, "encode", counting_encode):
        client, sandbox = _h2_sandbox()
        try:
            result = sandbox.exec("echo", "hello")
        finally:
            client.close()
    assert result.exit_code == 0
    # new_process + stdin_eof, each encoded only by the transport.
    assert [m.command.field for m in encoded] == ["new_process", "stdin_eof"]


def test_upload_request_iterator_error_surfaces_as_itself() -> None:
    with _h2_transport() as transport:
        client, sandbox = _h2_sandbox()
        try:
            with pytest.raises(TypeError, match="upload chunks must be bytes") as exc:
                sandbox.fs._upload(
                    iter([b"ok", "not-bytes"]),  # type: ignore[list-item]
                    "/tmp/x",
                    mode=None,
                    timeout_secs=None,
                )
        finally:
            client.close()
    assert isinstance(exc.value.__cause__, ConnectRpcError)
    assert transport.calls == ["UploadFile"]


def _h2_container():
    from chalkcompute._container import Container, ContainerSessionClient

    container = Container(image="ubuntu:latest")
    container._container_id = "container-123"
    container._session_client = ContainerSessionClient(
        "localhost:1", credentials=None, metadata=[]
    )
    return container, container._session_client


def test_container_exec_list_command_raises_hint_without_rpc() -> None:
    with _h2_transport() as transport:
        container, session_client = _h2_container()
        try:
            with pytest.raises(
                TypeError,
                match=r'Container\.exec\(\) .*exec\("echo", "hello"\), not exec\(\["echo", "hello"\]\)',
            ):
                container.exec(["echo", "hello"])  # type: ignore[arg-type]
            with pytest.raises(TypeError, match=r"Container\.new_session\(\)"):
                container.new_session(["echo", "hello"])  # type: ignore[arg-type]
        finally:
            session_client.close()
    assert transport.calls == []


def test_container_unary_request_encode_error_after_one_attempt() -> None:
    with _h2_transport() as transport:
        _container, session_client = _h2_container()
        try:
            with pytest.raises(TypeError, match="expected string") as exc_info:
                session_client.exec_command("container-123", ["echo"])  # type: ignore[arg-type]
        finally:
            session_client.close()
    assert isinstance(exc_info.value.__cause__, ConnectRpcError)
    assert transport.calls == ["ExecCommand"]


def test_sandbox_exec_stream_list_command_names_exec_stream() -> None:
    with _h2_transport() as transport:
        client, sandbox = _h2_sandbox()
        try:
            with pytest.raises(
                TypeError, match=r"^Sandbox\.exec_stream\(\) .*exec_stream\("
            ):
                sandbox.exec_stream(["echo", "hello"])  # type: ignore[arg-type]
        finally:
            client.close()
    assert transport.calls == []


def test_sandbox_exec_stream_k8s_raises_at_call() -> None:
    from chalkcompute import ComputeClass

    with _h2_transport() as transport:
        client, sandbox = _h2_sandbox()
        sandbox._compute_class = ComputeClass.K8S
        try:
            with pytest.raises(SandboxError, match="require a HOST compute class"):
                sandbox.exec_stream("ls")
        finally:
            client.close()
    assert transport.calls == []


def test_write_stdin_rejects_non_bytes_at_call() -> None:
    with _h2_transport():
        client, sandbox = _h2_sandbox()
        try:
            process = sandbox.exec_start("cat")
            pending = process._request_queue.qsize()
            with pytest.raises(
                TypeError, match="write_stdin\\(\\) data must be str or bytes, got int"
            ):
                process.write_stdin(123)  # type: ignore[arg-type]
            assert process._request_queue.qsize() == pending
            process.close_stdin()
            process.wait()
        finally:
            client.close()


@pytest.mark.parametrize("buffered", [False, True], ids=["live", "buffered"])
def test_container_session_closes_writer_before_yielding_exit(buffered: bool) -> None:
    from chalkcompute._container import ContainerSession

    response = process_pb.OpenSessionResponse(
        event=Oneof("process_exited", process_pb.ProcessExited(exit_code=0)),
    )
    session = ContainerSession(
        _client=MagicMock(),
        _container_id="container-123",
        _request_queue=queue.Queue(),
        _response_iterator=iter([] if buffered else [response]),
    )
    if buffered:
        session._pending_events.append(
            ContainerSession.ExitedEvent(
                status=ContainerSession.Status(
                    state=ContainerSession.Status.State.EXITED, exit_code=0
                )
            )
        )
    events = session.events()
    assert isinstance(next(events), ContainerSession.ExitedEvent)
    assert session._request_queue.get_nowait() is None


def test_container_session_write_rejects_non_bytes_at_call() -> None:
    from chalkcompute._container import ContainerSession

    request_queue: queue.Queue = queue.Queue()
    session = ContainerSession(
        _client=None,  # type: ignore[arg-type]
        _container_id="container-123",
        _request_queue=request_queue,
        _response_iterator=iter([]),
    )
    with pytest.raises(
        TypeError, match=r"write\(\) data must be str or bytes, got int"
    ):
        session.write(123)  # type: ignore[arg-type]
    assert request_queue.empty()


def test_rpc_span_records_masked_request_error(monkeypatch) -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from chalkcompute import _rpc

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(_rpc, "get_tracer", lambda: provider.get_tracer("test"))

    with _h2_transport():
        client, _sandbox = _h2_sandbox()
        try:
            with pytest.raises(TypeError):
                list(
                    client._process_stub.open_session(
                        iter([_list_command_new_process()])
                    )
                )
        finally:
            client.close()

    (span,) = exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes["rpc.response.status_code"] == "UNKNOWN"
    exception_types = [
        event.attributes["exception.type"]
        for event in span.events
        if event.name == "exception" and event.attributes is not None
    ]
    assert exception_types == ["TypeError"]


class _TerminatedStub:
    def create_sandbox(self, request: pb.CreateSandboxRequest, **_kwargs: object):
        return pb.CreateSandboxResponse(
            sandbox=pb.SandboxInfo(
                id="sandbox-123",
                status=pb.SandboxStatus.TERMINATED,
                created_at=Timestamp(seconds=1),
                status_message="Exit code 0",
            )
        )


def test_terminated_during_creation_includes_status_message() -> None:
    from chalkcompute._sandbox import SandboxTerminatedError

    client = SandboxClient()
    client._stub = _TerminatedStub()  # type: ignore[assignment]
    try:
        with pytest.raises(SandboxTerminatedError, match="Exit code 0"):
            client.create("python:3.14-slim", wait=True)
    finally:
        client.close()


def test_sandbox_id_cleared_when_creation_is_immediately_terminal() -> None:
    from chalkcompute._sandbox import SandboxTerminatedError

    client = SandboxClient()
    client._stub = _TerminatedStub()  # type: ignore[assignment]
    sandbox = Sandbox(image="python:3.14-slim", sandbox_client=client)
    try:
        with pytest.raises(SandboxTerminatedError, match="Exit code 0"):
            sandbox.run()
        # Before the fix, sandbox.id stayed bound to a sandbox the server
        # already reported terminated, so a retried .run() raised "already
        # running" with no way to recover the handle.
        assert sandbox.id is None
        assert sandbox.info is None
    finally:
        client.close()


def test_sandbox_referenced_volume_is_existence_checked() -> None:
    from chalkcompute._volume import VolumeMount

    client = _RecordingSandboxClient()
    sandbox = Sandbox(
        image="ubuntu:latest",
        volumes=[("my-data", "/data")],
        sandbox_client=client,  # type: ignore[arg-type]
    )

    with patch(
        "chalkcompute._sandbox.referenced_volume_mount",
        return_value=VolumeMount(name="my-data", mount_path="/data"),
    ) as resolve:
        sandbox.run()

    resolve.assert_called_once_with(
        client._connect, VolumeMount(name="my-data", mount_path="/data")
    )
    assert client.create_kwargs is not None
    assert client.create_kwargs["volumes"] == [
        VolumeMount(name="my-data", mount_path="/data")
    ]


def test_sandbox_accepts_version_pinned_volume_handle() -> None:
    from chalkcompute._volume import Volume, VolumeMount

    volume = Volume("my-data", client=MagicMock()).at_version(7)
    client = _RecordingSandboxClient()
    sandbox = Sandbox(
        image="ubuntu:latest",
        volumes=[volume],
        sandbox_client=client,  # type: ignore[arg-type]
    )

    with patch(
        "chalkcompute._sandbox.referenced_volume_mount",
        side_effect=lambda _connect, mount: mount,
    ):
        sandbox.run()

    assert volume.version_id == 7
    assert client.create_kwargs is not None
    assert client.create_kwargs["volumes"] == [
        VolumeMount(
            name="my-data",
            mount_path="/volumes/my-data",
            version_id=7,
        )
    ]


def test_sandbox_accepts_writable_forked_volume_handle() -> None:
    from chalkcompute._volume import ForkInfo, Volume, VolumeMount

    volume_client = MagicMock()
    volume_client._create_ref.return_value = ForkInfo(name="sandbox-a", version_id=7)
    volume = Volume("my-data", client=volume_client).at_version(7).fork("sandbox-a")
    client = _RecordingSandboxClient()
    sandbox = Sandbox(
        image="ubuntu:latest",
        volumes=[volume],
        sandbox_client=client,  # type: ignore[arg-type]
    )

    with patch(
        "chalkcompute._sandbox.referenced_volume_mount",
        side_effect=lambda _connect, mount: mount,
    ):
        sandbox.run()

    assert volume.version_id is None
    assert client.create_kwargs is not None
    assert client.create_kwargs["volumes"] == [
        VolumeMount(
            name="my-data",
            mount_path="/volumes/my-data",
            ref_name="sandbox-a",
        )
    ]


def test_version_pinned_mount_is_serialized_to_proto() -> None:
    mount = (
        ContainerSpec(
            image="ubuntu:latest",
            volumes=[VolumeMount(name="my-data", mount_path="/data", version_id=7)],
        )
        .to_proto()
        .volumes[0]
    )

    assert mount.version_id == 7
    assert mount.has_field("version_id")


@pytest.mark.parametrize(
    "version_id, ref, expected_ref",
    [(None, "main", ""), (None, "sandbox-a", "sandbox-a"), (7, "main", "")],
)
def test_sandbox_client_create_serializes_volume_handle_tuple(
    version_id: int | None, ref: str, expected_ref: str
) -> None:
    from chalkcompute import VersionedVolume

    volume = VersionedVolume("code", client=MagicMock(), version_id=version_id, ref=ref)
    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        with patch(
            "chalkcompute._sandbox.referenced_volume_mount",
            side_effect=lambda _connect, mount: mount,
        ) as resolve:
            client.create("ubuntu:latest", volumes=[(volume, "/code")], wait=False)
        resolve.assert_called_once_with(
            ANY,
            VolumeMount(
                "code", "/code", version_id=version_id, ref_name=expected_ref or None
            ),
        )
    finally:
        client.close()

    assert stub.request is not None
    mount = stub.request.source.value.volumes[0]
    assert (mount.name, mount.mount_path, mount.type) == (
        "code",
        "/code",
        "versioned_chalkfs",
    )
    assert mount.version_id == (version_id or 0)
    assert mount.has_field("version_id") == (version_id is not None)
    assert mount.ref_name == expected_ref
    assert mount.has_field("ref_name") == bool(expected_ref)


def test_fork_mount_is_serialized_to_proto() -> None:
    mount = (
        ContainerSpec(
            image="ubuntu:latest",
            volumes=[
                VolumeMount(name="my-data", mount_path="/data", ref_name="sandbox-a")
            ],
        )
        .to_proto()
        .volumes[0]
    )

    assert mount.ref_name == "sandbox-a"
    assert mount.has_field("ref_name")


def test_sandbox_missing_referenced_volume_fails_run() -> None:
    import pytest

    from chalkcompute._volume import VolumeError

    client = _RecordingSandboxClient()
    sandbox = Sandbox(
        image="ubuntu:latest",
        volumes=[("nope", "/data")],
        sandbox_client=client,  # type: ignore[arg-type]
    )

    with patch(
        "chalkcompute._sandbox.referenced_volume_mount",
        side_effect=VolumeError("Referenced volume 'nope' was not found."),
    ):
        with pytest.raises(VolumeError, match="nope"):
            sandbox.run()


@pytest.mark.parametrize("wait", [False, True])
def test_sandbox_uploads_lazy_local_files_without_exec_probe(tmp_path, wait) -> None:
    from chalkcompute._volume import VolumeClient, VolumeMount

    src = tmp_path / "src"
    src.mkdir()
    (src / "main.py").write_text("print('hi')\n")

    client = SandboxClient()
    stub = MagicMock()
    stub.create_sandbox.return_value = pb.CreateSandboxResponse(
        sandbox=pb.SandboxInfo(id="sandbox-123", status=pb.SandboxStatus.PENDING)
    )
    stub.watch_sandbox_readiness.return_value = [
        pb.WatchSandboxReadinessResponse(
            results=[
                pb.SandboxReadinessResult(
                    id="sandbox-123", status=pb.SandboxStatus.RUNNING
                )
            ]
        )
    ]
    client._stub = stub
    image = Image.debian_slim().add_local_dir(str(src), "/app")
    sandbox = Sandbox(
        image=image,
        sandbox_client=client,
    )

    volume_client = MagicMock(spec=VolumeClient)
    volume_client.upload_lazy_files.return_value = [
        VolumeMount(name="sandbox-files-abc", mount_path="/app")
    ]

    try:
        with (
            patch("chalkcompute._sandbox.build_image", return_value="img:built"),
            patch.object(VolumeClient, "from_connect", return_value=volume_client),
            patch.object(
                Sandbox,
                "exec",
                side_effect=AssertionError("Startup must not execute commands"),
            ) as execute,
        ):
            assert sandbox.run(wait=wait) is sandbox
    finally:
        client.close()

    execute.assert_not_called()
    volume_client.upload_lazy_files.assert_called_once_with(
        image, volume_prefix="sandbox-files"
    )
    stub.create_sandbox.assert_called_once()
    spec = stub.create_sandbox.call_args.args[0].source.value
    assert spec.image == "img:built"
    assert [(mount.name, mount.mount_path) for mount in spec.volumes] == [
        ("sandbox-files-abc", "/app")
    ]
    assert sandbox.info is not None
    if wait:
        stub.watch_sandbox_readiness.assert_called_once()
        assert sandbox.info.status == "running"
    else:
        stub.watch_sandbox_readiness.assert_not_called()
        assert sandbox.info.status == "pending"
    stub.get_sandbox.assert_not_called()


@pytest.mark.parametrize("target", [None, "ENVIRONMENT", "SERVERLESS"])
def test_sandbox_client_create_forwards_execution_target(target) -> None:
    from chalkcompute import ExecutionBackend
    from chalkcompute._gen.chalk.container.v1 import service_pb as container_pb

    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        client.create(
            "python:3.14-slim",
            execution_target=ExecutionBackend[target] if target else None,
            wait=False,
        )
    finally:
        client.close()

    assert stub.request is not None
    spec = stub.request.source.value
    assert spec.has_field("execution_target") == (target is not None)
    if target is not None:
        assert spec.execution_target.backend == container_pb.ExecutionBackend[target]


def test_sandbox_client_create_forwards_runtime() -> None:
    from chalkcompute import Runtime
    from chalkcompute._gen.chalk.container.v1 import service_pb as container_pb

    client = SandboxClient()
    stub = _Stub()
    client._stub = stub  # type: ignore[assignment]
    try:
        client.create("python:3.14-slim", runtime=Runtime.RUNC, wait=False)
    finally:
        client.close()

    assert stub.request is not None
    assert stub.request.source.value.runtime == container_pb.Runtime.RUNC


def test_refresh_credentials_polls_same_revision_until_active(
    lifecycle_sandbox: tuple[Sandbox, MagicMock],
) -> None:
    sandbox, stub = lifecycle_sandbox
    stub.refresh_sandbox_credentials.return_value = (
        pb.RefreshSandboxCredentialsResponse(revision="revision-1")
    )
    stub.get_sandbox_credential_refresh_status.side_effect = [
        pb.GetSandboxCredentialRefreshStatusResponse(
            state=pb.CredentialRefreshState.PENDING
        ),
        ConnectRpcError(Code.UNAVAILABLE, "temporarily unavailable"),
        TimeoutError("status read timed out"),
        ConnectionError("connection failed"),
        pb.GetSandboxCredentialRefreshStatusResponse(
            state=pb.CredentialRefreshState.ACTIVE
        ),
    ]
    with patch("chalkcompute._sandbox.time.sleep") as sleep:
        assert sandbox.refresh_credentials() is None
    stub.refresh_sandbox_credentials.assert_called_once()
    assert stub.refresh_sandbox_credentials.call_args.args[
        0
    ] == pb.RefreshSandboxCredentialsRequest(id="sandbox-123")
    assert stub.get_sandbox_credential_refresh_status.call_count == 5
    for call in stub.get_sandbox_credential_refresh_status.call_args_list:
        assert call.args[0] == pb.GetSandboxCredentialRefreshStatusRequest(
            id="sandbox-123", revision="revision-1"
        )
        assert (
            call.kwargs["headers"]
            == stub.refresh_sandbox_credentials.call_args.kwargs["headers"]
        )
        assert 0 < call.kwargs["timeout_ms"] <= 10_000
    assert sleep.call_count == 4
    assert all(call.args[0] == 0.5 for call in sleep.call_args_list)


@pytest.mark.parametrize(
    "state, detail, message",
    [
        (
            pb.CredentialRefreshState.FAILED,
            "listener rejected",
            "failed: listener rejected",
        ),
        (pb.CredentialRefreshState.SUPERSEDED, "", "superseded"),
        (pb.CredentialRefreshState.UNSPECIFIED, "", "unspecified"),
    ],
)
def test_refresh_credentials_reports_terminal_failure(
    lifecycle_sandbox: tuple[Sandbox, MagicMock],
    state: pb.CredentialRefreshState,
    detail: str,
    message: str,
) -> None:
    sandbox, stub = lifecycle_sandbox
    stub.refresh_sandbox_credentials.return_value = (
        pb.RefreshSandboxCredentialsResponse(revision="revision-1")
    )
    stub.get_sandbox_credential_refresh_status.return_value = (
        pb.GetSandboxCredentialRefreshStatusResponse(state=state, error_message=detail)
    )
    with pytest.raises(SandboxError, match=message):
        sandbox.refresh_credentials()
    stub.refresh_sandbox_credentials.assert_called_once()
    stub.get_sandbox_credential_refresh_status.assert_called_once()


def test_refresh_credentials_bounds_polling_by_overall_timeout(
    lifecycle_sandbox: tuple[Sandbox, MagicMock],
) -> None:
    sandbox, stub = lifecycle_sandbox
    stub.refresh_sandbox_credentials.return_value = (
        pb.RefreshSandboxCredentialsResponse(revision="revision-1")
    )
    stub.get_sandbox_credential_refresh_status.return_value = (
        pb.GetSandboxCredentialRefreshStatusResponse(
            state=pb.CredentialRefreshState.PENDING
        )
    )
    with (
        patch("chalkcompute._sandbox.time.monotonic", side_effect=[0.0, 0.5, 0.9, 1.0]),
        patch("chalkcompute._sandbox.time.sleep") as sleep,
    ):
        with pytest.raises(TimeoutError, match="revision-1"):
            sandbox.refresh_credentials(timeout=1.0)
    assert (
        stub.get_sandbox_credential_refresh_status.call_args.kwargs["timeout_ms"] == 500
    )
    assert sleep.call_args.args[0] == pytest.approx(0.1)
    stub.refresh_sandbox_credentials.assert_called_once()


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_refresh_credentials_rejects_invalid_timeout(timeout: float) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        Sandbox().refresh_credentials(timeout=timeout)


def test_refresh_credentials_maps_rpc_errors_without_resubmitting(
    lifecycle_sandbox: tuple[Sandbox, MagicMock],
) -> None:
    sandbox, stub = lifecycle_sandbox
    stub.refresh_sandbox_credentials.side_effect = ConnectRpcError(
        Code.NOT_FOUND, "not found"
    )
    with pytest.raises(SandboxNotFoundError):
        sandbox.refresh_credentials()
    stub.refresh_sandbox_credentials.assert_called_once()
    stub.get_sandbox_credential_refresh_status.assert_not_called()

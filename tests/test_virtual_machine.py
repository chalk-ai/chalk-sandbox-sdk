"""Tests for the Direct VM client against an in-memory server."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from connectrpc.request import RequestContext
from protobuf.wkt import Timestamp

from chalkcompute import (
    VirtualMachine,
    VirtualMachineClient,
    VirtualMachineCustomImage,
    VirtualMachineError,
    VirtualMachineFailedError,
    VirtualMachineNotFoundError,
    VirtualMachinePort,
    VirtualMachinePortError,
    VirtualMachinePortStatus,
    VirtualMachineStatus,
    _rpc,
)
from chalkcompute._gen.chalk.directvm.v1 import service_pb as pb

SPEC: dict[str, Any] = {
    "node_id": "node-1",
    "hostname": "trainer",
    "image": "ubuntu",
    "ssh_public_keys": ["ssh-ed25519 AAAA"],
    "vcpus": 8,
    "memory_gib": 32,
    "disk_gib": 100,
}


class FakeServer:
    """Answers RPCs below the SDK's retries, in place of the network."""

    def __init__(self) -> None:
        self.requests: list[Any] = []
        self.unavailable = 0
        self.statuses: list[pb.VirtualMachineStatus] = []
        self.deleted: set[str] = set()

    # The ConnectClient seam, with real generated clients.
    def stub(self, stub_cls: Callable[..., Any]) -> Any:
        return stub_cls(
            "http://test.invalid", interceptors=(_rpc.RetryInterceptor(), self)
        )

    def call(self, method: Callable[..., Any], request: Any) -> Any:
        return method(request)

    def intercept_unary_sync(
        self, call_next: Callable[..., Any], request: Any, ctx: RequestContext[Any, Any]
    ) -> Any:
        del call_next
        self.requests.append(request)
        if self.unavailable:
            self.unavailable -= 1
            raise ConnectError(Code.UNAVAILABLE, "try again")
        return getattr(self, ctx.method.name)(request)

    def LaunchVirtualMachine(
        self, request: pb.LaunchVirtualMachineRequest
    ) -> pb.LaunchVirtualMachineResponse:
        return pb.LaunchVirtualMachineResponse(
            virtual_machine=pb.VirtualMachine(
                id="vm-1",
                spec=request.spec,
                status=pb.VirtualMachineStatus.PROVISIONING,
            )
        )

    def GetVirtualMachine(
        self, request: pb.GetVirtualMachineRequest
    ) -> pb.GetVirtualMachineResponse:
        if not self.statuses:
            raise ConnectError(Code.NOT_FOUND, "no such virtual machine")
        status = self.statuses[0]
        if len(self.statuses) > 1:
            self.statuses.pop(0)
        return pb.GetVirtualMachineResponse(
            virtual_machine=pb.VirtualMachine(
                id=request.id, status=status, message="a reason"
            )
        )

    def ListVirtualMachines(
        self, request: pb.ListVirtualMachinesRequest
    ) -> pb.ListVirtualMachinesResponse:
        ids, next_page_token = {
            "": (["vm-1", "vm-2"], "page-2"),
            "page-2": (["vm-3"], "page-3"),
            "page-3": (["vm-4"], None),
        }[request.page_token]
        return pb.ListVirtualMachinesResponse(
            virtual_machines=[pb.VirtualMachine(id=vm_id) for vm_id in ids],
            next_page_token=next_page_token,
        )

    def SetVirtualMachinePorts(
        self, request: pb.SetVirtualMachinePortsRequest
    ) -> pb.SetVirtualMachinePortsResponse:
        return pb.SetVirtualMachinePortsResponse(
            virtual_machine=pb.VirtualMachine(
                id=request.id, ports=request.ports, ssh_closed=request.ssh_closed
            )
        )

    def StopVirtualMachine(
        self, request: pb.StopVirtualMachineRequest
    ) -> pb.StopVirtualMachineResponse:
        return pb.StopVirtualMachineResponse(
            virtual_machine=pb.VirtualMachine(
                id=request.id, status=pb.VirtualMachineStatus.STOPPING
            )
        )

    def StartVirtualMachine(
        self, request: pb.StartVirtualMachineRequest
    ) -> pb.StartVirtualMachineResponse:
        return pb.StartVirtualMachineResponse(
            virtual_machine=pb.VirtualMachine(
                id=request.id, status=pb.VirtualMachineStatus.STARTING
            )
        )

    def DeleteVirtualMachine(
        self, request: pb.DeleteVirtualMachineRequest
    ) -> pb.DeleteVirtualMachineResponse:
        if request.id in self.deleted:
            raise ConnectError(Code.NOT_FOUND, "no such virtual machine")
        self.deleted.add(request.id)
        return pb.DeleteVirtualMachineResponse()


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    monkeypatch.setattr(_rpc.time, "sleep", lambda _seconds: None)
    return FakeServer()


@pytest.fixture
def client(server: FakeServer) -> VirtualMachineClient:
    return VirtualMachineClient(connect_client=server)  # type: ignore[arg-type]


def test_launch_reuses_its_request_id_on_retry(
    server: FakeServer, client: VirtualMachineClient
) -> None:
    server.unavailable = 1
    vm = client.launch(**SPEC, gpu_count=8)

    first, retry = server.requests
    assert first.request_id
    assert retry.request_id == first.request_id
    assert vm.id == "vm-1"
    assert vm.status is VirtualMachineStatus.PROVISIONING
    assert vm.gpu_count == 8
    assert vm.ssh_public_keys == ("ssh-ed25519 AAAA",)

    client.launch(**SPEC, gpu_count=8)
    client.launch(**SPEC, gpu_count=8, request_id="mine")
    assert server.requests[2].request_id != first.request_id
    assert server.requests[3].request_id == "mine"


def test_launch_sends_an_explicit_zero_gpu_count(
    server: FakeServer, client: VirtualMachineClient
) -> None:
    client.launch(**SPEC, gpu_count=0)
    assert server.requests[0].spec.has_field("gpu_count")
    assert server.requests[0].spec.gpu_count == 0


def test_launch_rejects_a_bare_key(client: VirtualMachineClient) -> None:
    with pytest.raises(TypeError, match="ssh_public_keys"):
        client.launch(**{**SPEC, "ssh_public_keys": "ssh-ed25519 AAAA"}, gpu_count=0)


def test_launch_with_a_custom_image(
    server: FakeServer, client: VirtualMachineClient
) -> None:
    image = VirtualMachineCustomImage(
        url="https://images.example.com/disk.qcow2", sha256="0a" * 32
    )
    spec: dict[str, Any] = {**SPEC, "image": image}
    assert client.launch(**spec, gpu_count=0).image == image
    assert server.requests[0].spec.image == ""
    client.launch(**SPEC, gpu_count=0)
    assert not server.requests[1].spec.has_field("custom_image")


def test_stop_and_start(server: FakeServer, client: VirtualMachineClient) -> None:
    status = pb.VirtualMachineStatus
    server.statuses = [status.STOPPING, status.STOPPED, status.STARTING, status.RUNNING]
    assert client.stop("vm-1").status is VirtualMachineStatus.STOPPING
    assert client.wait("vm-1").status is VirtualMachineStatus.STOPPED
    assert client.start("vm-1").status is VirtualMachineStatus.STARTING
    assert client.wait("vm-1").status is VirtualMachineStatus.RUNNING


def test_reads_the_port_status(
    server: FakeServer, client: VirtualMachineClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.statuses = [pb.VirtualMachineStatus.RUNNING]
    assert client.get("vm-1").port_status is None
    port_status = pb.PortStatus(
        state=pb.PortState.FAILED,
        applied=[
            pb.Port(protocol=pb.PortProtocol.TCP, public_port=8080, guest_port=80)
        ],
        ssh_open=True,
        errors=[
            pb.PortError(
                protocol=pb.PortProtocol.UDP,
                public_port=5353,
                code=pb.PortErrorCode.IN_USE,
                message="taken",
            )
        ],
    )
    vm = pb.VirtualMachine(id="vm-1", port_status=port_status)
    monkeypatch.setattr(
        server,
        "GetVirtualMachine",
        lambda _request: pb.GetVirtualMachineResponse(virtual_machine=vm),
    )
    assert client.get("vm-1").port_status == VirtualMachinePortStatus(
        state="failed",
        applied=(VirtualMachinePort(guest_port=80, public_port=8080),),
        ssh_open=True,
        errors=(VirtualMachinePortError("udp", 5353, "in_use", "taken"),),
    )


def test_list_reads_every_page(
    server: FakeServer, client: VirtualMachineClient
) -> None:
    assert [vm.id for vm in client.list()] == ["vm-1", "vm-2", "vm-3", "vm-4"]
    assert not server.requests[0].has_field("page_token")
    assert [r.page_token for r in server.requests[1:]] == ["page-2", "page-3"]


def test_set_ports(server: FakeServer, client: VirtualMachineClient) -> None:
    ports = [
        VirtualMachinePort(guest_port=8080),
        VirtualMachinePort(guest_port=53, public_port=5353, protocol="udp"),
    ]
    vm = client.set_ports("vm-1", ports)
    assert server.requests[0].ports == [
        pb.Port(protocol=pb.PortProtocol.TCP, public_port=8080, guest_port=8080),
        pb.Port(protocol=pb.PortProtocol.UDP, public_port=5353, guest_port=53),
    ]
    assert vm.ports[1] == ports[1]
    assert client.set_ports("vm-1", []).ports == ()


def test_set_ports_opens_ssh_unless_it_is_closed(
    server: FakeServer, client: VirtualMachineClient
) -> None:
    assert client.set_ports("vm-1", [], ssh_closed=True).ssh_closed is True
    assert client.set_ports("vm-1", []).ssh_closed is False
    assert [r.ssh_closed for r in server.requests] == [True, False]


def test_delete_again_raises_not_found(client: VirtualMachineClient) -> None:
    client.delete("vm-1")
    with pytest.raises(VirtualMachineNotFoundError, match="vm-1"):
        client.delete("vm-1")


def test_wait_until_running(server: FakeServer, client: VirtualMachineClient) -> None:
    provisioning = pb.VirtualMachineStatus.PROVISIONING
    server.statuses = [provisioning, provisioning, pb.VirtualMachineStatus.RUNNING]
    assert client.wait("vm-1").status is VirtualMachineStatus.RUNNING
    assert len(server.requests) == 3


def test_wait_raises_when_it_fails(
    server: FakeServer, client: VirtualMachineClient
) -> None:
    server.statuses = [
        pb.VirtualMachineStatus.PROVISIONING,
        pb.VirtualMachineStatus.FAILED,
    ]
    with pytest.raises(VirtualMachineFailedError, match="vm-1 failed: a reason") as e:
        client.wait("vm-1")
    assert e.value.virtual_machine.status is VirtualMachineStatus.FAILED


def test_wait_times_out(server: FakeServer, client: VirtualMachineClient) -> None:
    server.statuses = [pb.VirtualMachineStatus.PROVISIONING]
    with pytest.raises(TimeoutError, match="still provisioning after 0s: a reason"):
        client.wait("vm-1", timeout=0)


def test_wait_raises_when_it_is_gone(client: VirtualMachineClient) -> None:
    with pytest.raises(VirtualMachineNotFoundError):
        client.wait("vm-1")


def test_every_status_has_a_public_value() -> None:
    assert {status.name for status in pb.VirtualMachineStatus} == {
        status.name for status in VirtualMachineStatus
    }


def test_reads_stages_and_a_status_newer_than_the_sdk(
    server: FakeServer,
    client: VirtualMachineClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started_at = Timestamp(seconds=1_700_000_000)
    monkeypatch.setattr(
        server,
        "GetVirtualMachine",
        lambda _request: pb.GetVirtualMachineResponse(
            virtual_machine=pb.VirtualMachine(
                id="vm-1",
                status=pb.VirtualMachineStatus(99),
                stages=[
                    pb.Stage(
                        key="start_vm",
                        status=pb.StageStatus.RUNNING,
                        started_at=started_at,
                    )
                ],
            )
        ),
    )
    vm = client.get("vm-1")
    assert vm.status is VirtualMachineStatus.UNSPECIFIED
    (stage,) = vm.stages
    assert (stage.key, stage.status) == ("start_vm", "running")
    assert stage.started_at == started_at.to_datetime()
    assert stage.completed_at is None


def test_object_lifecycle(server: FakeServer, client: VirtualMachineClient) -> None:
    status = pb.VirtualMachineStatus
    server.statuses = [status.RUNNING, status.STOPPED, status.RUNNING]
    vm = VirtualMachine(**SPEC, gpu_count=0, client=client)
    assert vm.id is None
    assert server.requests == []

    assert vm.run() is vm
    assert vm.id == "vm-1"
    assert vm.info.status is VirtualMachineStatus.RUNNING
    assert server.requests[0].spec.has_field("gpu_count")
    assert server.requests[0].spec.ssh_public_keys == ["ssh-ed25519 AAAA"]

    assert vm.stop().info.status is VirtualMachineStatus.STOPPING
    assert vm.wait().info.status is VirtualMachineStatus.STOPPED
    assert vm.start().wait().info.status is VirtualMachineStatus.RUNNING
    port = VirtualMachinePort(guest_port=80, public_port=8080)
    assert vm.set_ports([port], ssh_closed=True).info.ports == (port,)
    assert vm.info.ssh_closed is True
    vm.delete()
    assert server.deleted == {"vm-1"}


def test_object_run_again_after_an_error_reuses_the_request_id(
    server: FakeServer, client: VirtualMachineClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def lost(request: pb.LaunchVirtualMachineRequest) -> None:
        raise ConnectError(Code.INTERNAL, "lost")

    server.statuses = [pb.VirtualMachineStatus.RUNNING]
    vm = VirtualMachine(**SPEC, gpu_count=0, client=client)
    with monkeypatch.context() as m:
        m.setattr(server, "LaunchVirtualMachine", lost)
        with pytest.raises(Exception, match="lost"):
            vm.run()
    assert vm.id is None
    failed = list(server.requests)
    vm.run()
    launch = server.requests[len(failed)]
    assert {request.request_id for request in failed} == {launch.request_id}

    with pytest.raises(VirtualMachineError, match="already been launched"):
        vm.run()


def test_object_keeps_the_id_of_a_launch_that_does_not_finish(
    server: FakeServer, client: VirtualMachineClient
) -> None:
    status = pb.VirtualMachineStatus
    server.statuses = [status.PROVISIONING, status.FAILED]
    vm = VirtualMachine(**SPEC, gpu_count=8, client=client)
    with pytest.raises(TimeoutError):
        vm.run(timeout=0)
    assert vm.id == "vm-1"
    with pytest.raises(VirtualMachineFailedError):
        vm.wait()
    assert vm.info.status is VirtualMachineStatus.FAILED
    vm.delete()

    server.statuses = [status.DELETING]
    with pytest.raises(VirtualMachineError, match="is deleting, not running"):
        VirtualMachine(**SPEC, gpu_count=8, client=client).run()


def test_object_requires_a_launch(client: VirtualMachineClient) -> None:
    vm = VirtualMachine(**SPEC, gpu_count=0, user_data="secret", client=client)
    assert repr(vm) == "VirtualMachine(id=None, status='not launched')"
    calls: list[Callable[[], object]] = [
        lambda: vm.info,
        vm.wait,
        vm.refresh,
        vm.stop,
        vm.start,
        vm.delete,
        lambda: vm.set_ports([]),
    ]
    for call in calls:
        with pytest.raises(VirtualMachineError, match="call .run\\(\\) first"):
            call()


def test_object_from_id_and_list_all(
    server: FakeServer, client: VirtualMachineClient
) -> None:
    server.statuses = [
        pb.VirtualMachineStatus.STARTING,
        pb.VirtualMachineStatus.RUNNING,
    ]
    vm = VirtualMachine.from_id("vm-9", client=client)
    assert (vm.id, vm.info.status) == ("vm-9", VirtualMachineStatus.STARTING)
    assert vm.refresh().status is VirtualMachineStatus.RUNNING
    with pytest.raises(VirtualMachineError, match="already been launched"):
        vm.run()
    assert len(VirtualMachine.list_all(client=client)) == 4

    server.statuses = []
    with pytest.raises(VirtualMachineNotFoundError):
        VirtualMachine.from_id("vm-9", client=client)


def test_object_rejects_a_bare_key() -> None:
    with pytest.raises(TypeError, match="ssh_public_keys"):
        VirtualMachine(**{**SPEC, "ssh_public_keys": "ssh-ed25519 AAAA"}, gpu_count=0)


def test_object_documents_the_private_preview() -> None:
    assert "Private preview" in (VirtualMachine.__doc__ or "")
    assert "Private preview" in (VirtualMachine.__init__.__doc__ or "")

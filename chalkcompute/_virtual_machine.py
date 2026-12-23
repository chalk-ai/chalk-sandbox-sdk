"""Client for Direct VMs (chalk.directvm.v1.DirectVmService).

A Direct VM is a whole virtual machine on a dedicated host, reached over SSH. It is
separate from Chalk containers and sandboxes.

Private preview: this API must be enabled for your environment, and it can change or
be removed in any release.

Usage:
    from chalkcompute import VirtualMachineClient, VirtualMachinePort

    client = VirtualMachineClient()
    vm = client.launch(
        node_id=node_id,
        hostname="trainer",
        image=image,
        ssh_public_keys=[public_key],
        gpu_count=8,
        vcpus=64,
        memory_gib=512,
        disk_gib=1024,
    )
    vm = client.wait(vm.id)
    print(f"ssh -p {vm.port} {vm.username}@{vm.ip}")

    client.set_ports(vm.id, [VirtualMachinePort(guest_port=8080)])
    client.delete(vm.id)
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Literal, TypeVar

from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError

from chalkcompute._connect import ConnectClient, raise_for_rpc_error
from chalkcompute._gen.chalk.directvm.v1 import service_connect as pb_connect
from chalkcompute._gen.chalk.directvm.v1 import service_pb as pb
from chalkcompute._tracing import _instrumented

_RespT = TypeVar("_RespT")

# Defined before VirtualMachineClient, whose ``.list()`` method would otherwise shadow
# the builtin in its annotations.
_VirtualMachines = list["VirtualMachine"]


class VirtualMachineStatus(str, Enum):
    """Lifecycle state of a virtual machine."""

    UNSPECIFIED = "unspecified"
    PROVISIONING = "provisioning"
    RUNNING = "running"
    FAILED = "failed"
    DELETING = "deleting"
    STOPPED = "stopped"
    """The guest powered itself off. It keeps its disk and GPUs until it is deleted."""


@dataclass(frozen=True)
class VirtualMachinePort:
    """A public port that forwards to a port in the guest."""

    guest_port: int
    public_port: int | None = None
    """1024-21999 or 23000-29999. Defaults to ``guest_port``."""
    protocol: Literal["tcp", "udp"] = "tcp"


@dataclass(frozen=True)
class VirtualMachineStage:
    """One step of starting a virtual machine."""

    key: str
    """Such as ``prepare_disk``, ``prepare_gpu``, ``start_vm`` or ``verify_readiness``."""
    status: str
    """``"pending"``, ``"running"``, ``"succeeded"`` or ``"failed"``."""
    started_at: datetime | None
    completed_at: datetime | None


@dataclass(frozen=True)
class VirtualMachine:
    """A virtual machine as the server last reported it.

    ``user_data`` is never returned, because it can hold secrets.
    """

    id: str
    status: VirtualMachineStatus
    message: str
    """Why it failed or is still waiting, or which ports the host could not open."""
    node_id: str
    hostname: str
    image: str
    ssh_public_keys: tuple[str, ...]
    gpu_count: int
    vcpus: int
    memory_gib: int
    disk_gib: int
    ip: str
    """SSH address. Empty until the server assigns one."""
    port: int
    """SSH port, which is not 22."""
    username: str
    """SSH login."""
    ports: tuple[VirtualMachinePort, ...]
    """The public ports that were asked for."""
    ssh_closed: bool
    """Whether the SSH port, ``port``, is closed. It is open by default."""
    stages: tuple[VirtualMachineStage, ...]
    created_at: datetime | None
    ready_at: datetime | None


class VirtualMachineError(Exception):
    """Base exception for virtual machine errors."""


class VirtualMachineNotFoundError(VirtualMachineError):
    """Raised when a virtual machine does not exist or its deletion has finished."""


class VirtualMachineFailedError(VirtualMachineError):
    """Raised when a virtual machine that is being waited for fails."""

    def __init__(self, virtual_machine: VirtualMachine) -> None:
        super().__init__(
            f"Virtual machine {virtual_machine.id} failed: {virtual_machine.message}"
        )
        self.virtual_machine = virtual_machine


class VirtualMachineClient:
    """Launch and manage virtual machines in the active Chalk environment.

    Private preview: this API must be enabled for your environment, and it can change
    or be removed in any release.
    """

    def __init__(self, *, connect_client: ConnectClient | None = None) -> None:
        self._connect = connect_client or ConnectClient()

    @_instrumented("chalkcompute.virtual_machine.launch")
    def launch(
        self,
        *,
        node_id: str,
        hostname: str,
        image: str,
        ssh_public_keys: Sequence[str],
        gpu_count: int,
        vcpus: int,
        memory_gib: int,
        disk_gib: int,
        user_data: str = "",
        request_id: str | None = None,
    ) -> VirtualMachine:
        """Request a virtual machine and return while it is still provisioning.

        Use :meth:`wait` to wait until it is running.

        An environment can have 100 virtual machines, 20 of them provisioning. More
        raises a ``RESOURCE_EXHAUSTED`` error. A virtual machine counts until it is
        deleted, even if it failed.

        Parameters
        ----------
        node_id
            The host to run on.
        hostname
            One lowercase DNS label.
        image
            The name of a boot disk on the host.
        ssh_public_keys
            OpenSSH public keys that may log in. At least one.
        gpu_count
            0, or every GPU on the host.
        user_data
            Optional cloud-init user-data, passed through unchanged.
        request_id
            Makes the launch idempotent: launching again with the same ``request_id``
            and spec returns the first virtual machine. Use a new one for every
            virtual machine. If omitted, one is generated, which covers only this
            call's own retries.
        """
        if isinstance(ssh_public_keys, str):
            raise TypeError("ssh_public_keys must be a sequence of keys, not a string")
        response = self._call(
            self._stub.launch_virtual_machine,
            pb.LaunchVirtualMachineRequest(
                request_id=request_id or str(uuid.uuid4()),
                spec=pb.VirtualMachineSpec(
                    node_id=node_id,
                    hostname=hostname,
                    image=image,
                    ssh_public_keys=list(ssh_public_keys),
                    gpu_count=gpu_count,
                    vcpus=vcpus,
                    memory_gib=memory_gib,
                    disk_gib=disk_gib,
                    user_data=user_data,
                ),
            ),
        )
        return _from_proto(response.virtual_machine)

    @_instrumented("chalkcompute.virtual_machine.get")
    def get(self, virtual_machine_id: str) -> VirtualMachine:
        """Fetch a virtual machine by ID."""
        return self._get(virtual_machine_id)

    @_instrumented("chalkcompute.virtual_machine.list")
    def list(self) -> _VirtualMachines:
        """List all of the environment's virtual machines, ordered by ID."""
        vms: _VirtualMachines = []
        page_token: str | None = None
        while True:
            response = self._call(
                self._stub.list_virtual_machines,
                pb.ListVirtualMachinesRequest(page_token=page_token),
            )
            vms.extend(_from_proto(vm) for vm in response.virtual_machines)
            page_token = response.next_page_token or None
            if page_token is None:
                return vms

    @_instrumented("chalkcompute.virtual_machine.set_ports")
    def set_ports(
        self,
        virtual_machine_id: str,
        ports: Sequence[VirtualMachinePort],
        *,
        ssh_closed: bool = False,
    ) -> VirtualMachine:
        """Set which of a virtual machine's ports are public.

        Each call replaces both ``ports`` and ``ssh_closed``, so a call that omits
        ``ssh_closed`` opens SSH again. The host applies the change shortly after this
        returns. If it could not open a port, the virtual machine's ``message`` says so.

        Parameters
        ----------
        ports
            All of the public ports, apart from the virtual machine's own SSH port. An
            empty list closes them all.
        ssh_closed
            Closes the virtual machine's own SSH port, which is open by default. To move
            SSH instead, also open another port with ``guest_port`` 22.
        """
        response = self._call(
            self._stub.set_virtual_machine_ports,
            pb.SetVirtualMachinePortsRequest(
                id=virtual_machine_id,
                ports=[
                    pb.Port(
                        protocol=pb.PortProtocol[port.protocol.upper()],
                        public_port=port.public_port or port.guest_port,
                        guest_port=port.guest_port,
                    )
                    for port in ports
                ],
                ssh_closed=ssh_closed,
            ),
            virtual_machine_id,
        )
        return _from_proto(response.virtual_machine)

    @_instrumented("chalkcompute.virtual_machine.delete")
    def delete(self, virtual_machine_id: str) -> None:
        """Start destroying a virtual machine and its disk.

        Its status is ``DELETING`` until that finishes. After that, every call for it,
        including another delete, raises :class:`VirtualMachineNotFoundError`.
        """
        self._call(
            self._stub.delete_virtual_machine,
            pb.DeleteVirtualMachineRequest(id=virtual_machine_id),
            virtual_machine_id,
        )

    @_instrumented("chalkcompute.virtual_machine.wait")
    def wait(
        self,
        virtual_machine_id: str,
        *,
        timeout: float = 1200.0,
        poll_interval: float = 5.0,
    ) -> VirtualMachine:
        """Wait until a virtual machine is no longer provisioning, and return it.

        A virtual machine with GPUs normally takes several minutes to start, and longer
        on a host that has just deleted one. One that was stopped or deleted meanwhile
        is returned too, so check ``status`` before you connect.

        Parameters
        ----------
        timeout
            Maximum seconds to wait.
        poll_interval
            Seconds between status polls.

        Raises
        ------
        VirtualMachineFailedError
            If the virtual machine fails.
        TimeoutError
            If it is still provisioning after ``timeout``.
        """
        deadline = time.monotonic() + timeout
        while True:
            vm = self._get(virtual_machine_id)
            if vm.status is VirtualMachineStatus.FAILED:
                raise VirtualMachineFailedError(vm)
            if vm.status is not VirtualMachineStatus.PROVISIONING:
                return vm
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Virtual machine {vm.id} is still provisioning after {timeout}s: "
                    f"{vm.message}"
                )
            time.sleep(min(poll_interval, remaining))

    @property
    def _stub(self) -> pb_connect.DirectVmServiceClientSync:
        return self._connect.stub(pb_connect.DirectVmServiceClientSync)

    def _get(self, virtual_machine_id: str) -> VirtualMachine:
        response = self._call(
            self._stub.get_virtual_machine,
            pb.GetVirtualMachineRequest(id=virtual_machine_id),
            virtual_machine_id,
        )
        return _from_proto(response.virtual_machine)

    def _call(
        self,
        method: Callable[..., _RespT],
        request: Any,
        virtual_machine_id: str = "",
    ) -> _RespT:
        try:
            return self._connect.call(method, request)
        except ConnectRpcError as e:
            raise_for_rpc_error(
                e,
                {
                    Code.NOT_FOUND: (
                        VirtualMachineNotFoundError,
                        f"Virtual machine not found: {virtual_machine_id}",
                    )
                },
            )
            raise


def _from_proto(vm: pb.VirtualMachine | None) -> VirtualMachine:
    if vm is None:
        raise VirtualMachineError("The server returned no virtual machine")
    spec = vm.spec or pb.VirtualMachineSpec()
    return VirtualMachine(
        id=vm.id,
        status=VirtualMachineStatus(_enum_value(vm.status)),
        message=vm.message,
        node_id=spec.node_id,
        hostname=spec.hostname,
        image=spec.image,
        ssh_public_keys=tuple(spec.ssh_public_keys),
        gpu_count=spec.gpu_count,
        vcpus=spec.vcpus,
        memory_gib=spec.memory_gib,
        disk_gib=spec.disk_gib,
        ip=vm.ip,
        port=vm.port,
        username=vm.username,
        ports=tuple(
            VirtualMachinePort(
                guest_port=port.guest_port,
                public_port=port.public_port,
                protocol="udp" if port.protocol == pb.PortProtocol.UDP else "tcp",
            )
            for port in vm.ports
        ),
        ssh_closed=vm.ssh_closed,
        stages=tuple(
            VirtualMachineStage(
                key=stage.key,
                status=_enum_value(stage.status),
                started_at=stage.started_at.to_datetime() if stage.started_at else None,
                completed_at=stage.completed_at.to_datetime()
                if stage.completed_at
                else None,
            )
            for stage in vm.stages
        ),
        created_at=vm.created_at.to_datetime() if vm.created_at else None,
        ready_at=vm.ready_at.to_datetime() if vm.ready_at else None,
    )


def _enum_value(value: pb.VirtualMachineStatus | pb.StageStatus) -> str:
    # A value newer than the generated enum has no name.
    return (value.name or "unspecified").lower()

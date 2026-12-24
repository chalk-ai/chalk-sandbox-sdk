"""Direct VMs (chalk.directvm.v1.DirectVmService).

A Direct VM is a whole virtual machine on a dedicated host, reached over SSH. It is
separate from Chalk containers and sandboxes.

Private preview: this API must be enabled for your environment, and it can change or
be removed in any release.

Usage:
    from chalkcompute import VirtualMachine, VirtualMachinePort

    vm = VirtualMachine(
        node_id=node_id,
        hostname="trainer",
        image=image,
        ssh_public_keys=[public_key],
        gpu_count=8,
        vcpus=64,
        memory_gib=512,
        disk_gib=1024,
    ).run()
    print(f"ssh -p {vm.info.port} {vm.info.username}@{vm.info.ip}")

    vm.set_ports([VirtualMachinePort(guest_port=8080)])
    vm.stop().wait()
    vm.start().wait()
    vm.delete()

:class:`VirtualMachineClient` has the same operations by virtual machine ID.
"""

from __future__ import annotations

import functools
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
_VirtualMachineInfos = list["VirtualMachineInfo"]


class VirtualMachineStatus(str, Enum):
    """Lifecycle state of a virtual machine."""

    UNSPECIFIED = "unspecified"
    PROVISIONING = "provisioning"
    RUNNING = "running"
    FAILED = "failed"
    DELETING = "deleting"
    STOPPED = "stopped"
    """Powered off. It keeps its disk and GPUs until it is deleted."""
    STOPPING = "stopping"
    STARTING = "starting"
    """Then ``RUNNING``, which is before it answers SSH."""


@dataclass(frozen=True)
class VirtualMachineCustomImage:
    """A qcow2 disk to boot instead of an image on the host."""

    url: str
    """A public ``https`` URL on port 443, which serves the file directly."""
    sha256: str
    """Of the file, as 64 hex digits."""


@dataclass(frozen=True)
class VirtualMachinePort:
    """A public port that forwards to a port in the guest."""

    guest_port: int
    public_port: int | None = None
    """1024-21999 or 23000-29999. Defaults to ``guest_port``."""
    protocol: Literal["tcp", "udp"] = "tcp"


@dataclass(frozen=True)
class VirtualMachinePortError:
    """Why the host could not open or close one port."""

    protocol: Literal["tcp", "udp"]
    public_port: int
    code: str
    """``"in_use"`` (another virtual machine has it), ``"not_available"`` (the host uses
    or reserves it), or ``"host_error"`` (usually temporary)."""
    message: str


@dataclass(frozen=True)
class VirtualMachinePortStatus:
    """The port rules that the host has in place, as opposed to those asked for."""

    state: str
    """``"pending"``, ``"applied"`` or ``"failed"``, for the latest ``set_ports``."""
    applied: tuple[VirtualMachinePort, ...]
    """The ports that are open, without the virtual machine's own SSH port."""
    ssh_open: bool
    errors: tuple[VirtualMachinePortError, ...]
    """Set when ``state`` is ``"failed"``. The host then keeps all of its old rules."""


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
class VirtualMachineInfo:
    """A virtual machine as the server last reported it.

    ``user_data`` is never returned, because it can hold secrets.
    """

    id: str
    status: VirtualMachineStatus
    message: str
    """Why it failed, is still waiting, or could not carry out a change."""
    node_id: str
    hostname: str
    image: str | VirtualMachineCustomImage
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
    """The public ports that were asked for. ``port_status`` has those that are open."""
    ssh_closed: bool
    """Whether the SSH port, ``port``, was asked to be closed. It is open by default."""
    port_status: VirtualMachinePortStatus | None
    """``None`` until the host accepts the virtual machine."""
    stages: tuple[VirtualMachineStage, ...]
    created_at: datetime | None
    ready_at: datetime | None


_CHANGING = (
    VirtualMachineStatus.PROVISIONING,
    VirtualMachineStatus.STOPPING,
    VirtualMachineStatus.STARTING,
)


class VirtualMachineError(Exception):
    """Base exception for virtual machine errors."""


class VirtualMachineNotFoundError(VirtualMachineError):
    """Raised when a virtual machine does not exist or its deletion has finished."""


class VirtualMachineFailedError(VirtualMachineError):
    """Raised when a virtual machine that is being waited for fails."""

    def __init__(self, virtual_machine: VirtualMachineInfo) -> None:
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
        image: str | VirtualMachineCustomImage,
        ssh_public_keys: Sequence[str],
        gpu_count: int,
        vcpus: int,
        memory_gib: int,
        disk_gib: int,
        user_data: str = "",
        request_id: str | None = None,
    ) -> VirtualMachineInfo:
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
            The name of a boot disk on the host, or a disk to download. Downloads must
            be enabled for your environment.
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
                    image=image if isinstance(image, str) else "",
                    custom_image=None
                    if isinstance(image, str)
                    else pb.CustomImage(url=image.url, sha256=image.sha256),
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
    def get(self, virtual_machine_id: str) -> VirtualMachineInfo:
        """Fetch a virtual machine by ID."""
        return self._get(virtual_machine_id)

    @_instrumented("chalkcompute.virtual_machine.list")
    def list(self) -> _VirtualMachineInfos:
        """List all of the environment's virtual machines, ordered by ID."""
        vms: _VirtualMachineInfos = []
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
    ) -> VirtualMachineInfo:
        """Set which of a virtual machine's ports are public.

        Each call replaces both ``ports`` and ``ssh_closed``, so a call that omits
        ``ssh_closed`` opens SSH again. The host applies the change shortly after this
        returns, all of it or nothing. Poll ``port_status`` to see which ports are open
        and why others are not.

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

    @_instrumented("chalkcompute.virtual_machine.stop")
    def stop(self, virtual_machine_id: str) -> VirtualMachineInfo:
        """Start shutting a virtual machine down, and keep its disk, addresses and ports.

        A guest that is still running after 90 seconds loses power. Use :meth:`wait` to
        wait until it is ``STOPPED``. It holds its GPUs until it is deleted. One that has
        not launched raises a ``FAILED_PRECONDITION`` error.
        """
        response = self._call(
            self._stub.stop_virtual_machine,
            pb.StopVirtualMachineRequest(id=virtual_machine_id),
            virtual_machine_id,
        )
        return _from_proto(response.virtual_machine)

    @_instrumented("chalkcompute.virtual_machine.start")
    def start(self, virtual_machine_id: str) -> VirtualMachineInfo:
        """Boot a stopped virtual machine from its disk.

        Use :meth:`wait` to wait until it is ``RUNNING``, which is before it answers SSH.
        If it cannot start it is ``STOPPED`` again, with a ``message``. To restart a
        virtual machine, wait until it is ``STOPPED`` first.
        """
        response = self._call(
            self._stub.start_virtual_machine,
            pb.StartVirtualMachineRequest(id=virtual_machine_id),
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
    ) -> VirtualMachineInfo:
        """Wait until a launch, stop or start has finished, and return the virtual machine.

        A virtual machine with GPUs normally takes several minutes to launch, and longer
        on a host that has just deleted one. One that is stopped or being deleted is
        returned too, so check ``status`` before you connect.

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
            If it is still provisioning, stopping or starting after ``timeout``.
        """
        deadline = time.monotonic() + timeout
        while True:
            vm = self._get(virtual_machine_id)
            if vm.status is VirtualMachineStatus.FAILED:
                raise VirtualMachineFailedError(vm)
            if vm.status not in _CHANGING:
                return vm
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Virtual machine {vm.id} is still {vm.status.value} after {timeout}s: "
                    f"{vm.message}"
                )
            time.sleep(min(poll_interval, remaining))

    @property
    def _stub(self) -> pb_connect.DirectVmServiceClientSync:
        return self._connect.stub(pb_connect.DirectVmServiceClientSync)

    def _get(self, virtual_machine_id: str) -> VirtualMachineInfo:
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


class VirtualMachine:
    """A whole virtual machine on a dedicated host, reached over SSH.

    .. warning::
        **Private preview.** Chalk must enable virtual machines for your environment,
        and this API can change or be removed in any release, without a deprecation
        period.

    Constructing one does not create anything. Call :meth:`run` to launch it. It then
    holds its share of the host, including its GPUs, until you call :meth:`delete`:
    stopping it, or losing this object, does not release them.

    Examples
    --------
    >>> from chalkcompute import VirtualMachine
    >>> vm = VirtualMachine(
    ...     node_id="my-node",
    ...     hostname="trainer",
    ...     image="ubuntu-24.04",
    ...     ssh_public_keys=["ssh-ed25519 AAAA... me@example.com"],
    ...     gpu_count=8,
    ...     vcpus=64,
    ...     memory_gib=512,
    ...     disk_gib=1024,
    ... ).run()
    >>> print(f"ssh -p {vm.info.port} {vm.info.username}@{vm.info.ip}")
    >>> vm.delete()
    """

    def __init__(
        self,
        *,
        node_id: str,
        hostname: str,
        image: str | VirtualMachineCustomImage,
        ssh_public_keys: Sequence[str],
        gpu_count: int,
        vcpus: int,
        memory_gib: int,
        disk_gib: int,
        user_data: str = "",
        request_id: str | None = None,
        client: VirtualMachineClient | None = None,
    ) -> None:
        """Configure a virtual machine to be launched by :meth:`run`.

        Private preview: this API must be enabled for your environment, and it can
        change or be removed in any release.

        Parameters
        ----------
        node_id
            The host to run on. Chalk gives you the IDs that your environment can use.
        hostname
            One lowercase DNS label.
        image
            The name of a boot disk on the host, or a disk to download. Downloads must
            be enabled for your environment.
        ssh_public_keys
            OpenSSH public keys that may log in. At least one.
        gpu_count
            0, or every GPU on the host.
        vcpus
            Number of vCPUs.
        memory_gib
            Memory in GiB.
        disk_gib
            Disk size in GiB. At least the size of the image.
        user_data
            Optional cloud-init user-data, passed through unchanged. Do not put
            long-lived secrets in it.
        request_id
            Makes the launch idempotent across processes: launching again with the same
            ``request_id`` and spec returns the first virtual machine. If omitted, one
            is generated for this object, so calling :meth:`run` again after a lost
            connection does not launch a second one.
        client
            Client to use. Defaults to one for the active Chalk environment.
        """
        if isinstance(ssh_public_keys, str):
            raise TypeError("ssh_public_keys must be a sequence of keys, not a string")
        self._client = client or VirtualMachineClient()
        self._id: str | None = None
        self._info: VirtualMachineInfo | None = None
        self._launch: Callable[[], VirtualMachineInfo] | None = functools.partial(
            self._client.launch,
            node_id=node_id,
            hostname=hostname,
            image=image,
            ssh_public_keys=tuple(ssh_public_keys),
            gpu_count=gpu_count,
            vcpus=vcpus,
            memory_gib=memory_gib,
            disk_gib=disk_gib,
            user_data=user_data,
            request_id=request_id or str(uuid.uuid4()),
        )

    @classmethod
    def from_id(
        cls, virtual_machine_id: str, *, client: VirtualMachineClient | None = None
    ) -> VirtualMachine:
        """Attach to an existing virtual machine by ID.

        Raises
        ------
        VirtualMachineNotFoundError
            If it does not exist or its deletion has finished.
        """
        vm = cls.__new__(cls)
        vm._client = client or VirtualMachineClient()
        vm._launch = None
        vm._info = vm._client.get(virtual_machine_id)
        vm._id = vm._info.id
        return vm

    @classmethod
    def list_all(
        cls, *, client: VirtualMachineClient | None = None
    ) -> list[VirtualMachineInfo]:
        """List all of the environment's virtual machines, ordered by ID."""
        return (client or VirtualMachineClient()).list()

    @property
    def id(self) -> str | None:
        """ID that the server assigned. ``None`` until :meth:`run` has launched it."""
        return self._id

    @property
    def info(self) -> VirtualMachineInfo:
        """The virtual machine as of this object's last call.

        Call :meth:`refresh` to fetch the latest state.

        Raises
        ------
        VirtualMachineError
            If it has not been launched.
        """
        self._require_id()
        assert self._info is not None
        return self._info

    @_instrumented("chalkcompute.virtual_machine.run")
    def run(
        self, *, timeout: float = 1200.0, poll_interval: float = 5.0
    ) -> VirtualMachine:
        """Launch the virtual machine and wait until it is running.

        If this raises after the launch was accepted, :attr:`id` is set and the virtual
        machine still exists. Call :meth:`wait` to keep waiting, or :meth:`delete` to
        release its share of the host.

        Parameters
        ----------
        timeout
            Maximum seconds to wait. With GPUs, a launch normally takes several minutes.
        poll_interval
            Seconds between status polls.

        Returns
        -------
        VirtualMachine
            ``self``, to allow chaining.

        Raises
        ------
        VirtualMachineFailedError
            If the launch fails.
        TimeoutError
            If it is still provisioning after ``timeout``.
        """
        if self._launch is None or self._id is not None:
            raise VirtualMachineError(
                f"Virtual machine {self._id} has already been launched"
            )
        self._info = self._launch()
        self._id = self._info.id
        self.wait(timeout=timeout, poll_interval=poll_interval)
        if self.info.status is not VirtualMachineStatus.RUNNING:
            raise VirtualMachineError(
                f"Virtual machine {self._id} is {self.info.status.value}, not running: "
                f"{self.info.message}"
            )
        return self

    def wait(
        self, *, timeout: float = 1200.0, poll_interval: float = 5.0
    ) -> VirtualMachine:
        """Wait until a launch, stop or start has finished.

        This returns whether or not a stop or start succeeded, so check
        ``info.status``. See :meth:`VirtualMachineClient.wait`.
        """
        try:
            self._info = self._client.wait(
                self._require_id(), timeout=timeout, poll_interval=poll_interval
            )
        except VirtualMachineFailedError as e:
            self._info = e.virtual_machine
            raise
        return self

    def refresh(self) -> VirtualMachineInfo:
        """Fetch the latest state from the server."""
        self._info = self._client.get(self._require_id())
        return self._info

    def set_ports(
        self, ports: Sequence[VirtualMachinePort], *, ssh_closed: bool = False
    ) -> VirtualMachine:
        """Set which of the virtual machine's ports are public.

        Each call replaces both ``ports`` and ``ssh_closed``. See
        :meth:`VirtualMachineClient.set_ports`.
        """
        self._info = self._client.set_ports(
            self._require_id(), ports, ssh_closed=ssh_closed
        )
        return self

    def stop(self) -> VirtualMachine:
        """Start shutting down, and keep the disk, addresses, ports and GPUs.

        Use ``vm.stop().wait()`` to wait until it is ``STOPPED``. See
        :meth:`VirtualMachineClient.stop`.
        """
        self._info = self._client.stop(self._require_id())
        return self

    def start(self) -> VirtualMachine:
        """Boot from the disk after a stop.

        Use ``vm.start().wait()`` to wait until it is ``RUNNING``, which is before it
        answers SSH. See :meth:`VirtualMachineClient.start`.
        """
        self._info = self._client.start(self._require_id())
        return self

    def delete(self) -> None:
        """Start destroying the virtual machine and its disk, which cannot be undone.

        See :meth:`VirtualMachineClient.delete`.
        """
        self._client.delete(self._require_id())

    def _require_id(self) -> str:
        if self._id is None:
            raise VirtualMachineError(
                "The virtual machine has not been launched; call .run() first"
            )
        return self._id

    def __repr__(self) -> str:
        status = self._info.status.value if self._info else "not launched"
        return f"VirtualMachine(id={self._id!r}, status={status!r})"


def _from_proto(vm: pb.VirtualMachine | None) -> VirtualMachineInfo:
    if vm is None:
        raise VirtualMachineError("The server returned no virtual machine")
    spec = vm.spec or pb.VirtualMachineSpec()
    return VirtualMachineInfo(
        id=vm.id,
        status=VirtualMachineStatus(_enum_value(vm.status)),
        message=vm.message,
        node_id=spec.node_id,
        hostname=spec.hostname,
        image=VirtualMachineCustomImage(
            url=spec.custom_image.url, sha256=spec.custom_image.sha256
        )
        if spec.custom_image
        else spec.image,
        ssh_public_keys=tuple(spec.ssh_public_keys),
        gpu_count=spec.gpu_count,
        vcpus=spec.vcpus,
        memory_gib=spec.memory_gib,
        disk_gib=spec.disk_gib,
        ip=vm.ip,
        port=vm.port,
        username=vm.username,
        ports=_ports_from_proto(vm.ports),
        ssh_closed=vm.ssh_closed,
        port_status=VirtualMachinePortStatus(
            state=_enum_value(vm.port_status.state),
            applied=_ports_from_proto(vm.port_status.applied),
            ssh_open=vm.port_status.ssh_open,
            errors=tuple(
                VirtualMachinePortError(
                    protocol=_protocol(error.protocol),
                    public_port=error.public_port,
                    code=_enum_value(error.code),
                    message=error.message,
                )
                for error in vm.port_status.errors
            ),
        )
        if vm.port_status
        else None,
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


def _ports_from_proto(ports: Sequence[pb.Port]) -> tuple[VirtualMachinePort, ...]:
    return tuple(
        VirtualMachinePort(
            guest_port=port.guest_port,
            public_port=port.public_port,
            protocol=_protocol(port.protocol),
        )
        for port in ports
    )


def _protocol(value: pb.PortProtocol) -> Literal["tcp", "udp"]:
    return "udp" if value == pb.PortProtocol.UDP else "tcp"


def _enum_value(
    value: pb.VirtualMachineStatus | pb.StageStatus | pb.PortState | pb.PortErrorCode,
) -> str:
    # A value newer than the generated enum has no name.
    return (value.name or "unspecified").lower()

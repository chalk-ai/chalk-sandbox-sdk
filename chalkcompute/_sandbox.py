"""
Python SDK for the Sandbox RPC service.

Usage:
    from chalkcompute import Sandbox

    # Create a sandbox
    sandbox = Sandbox(image="ubuntu:latest").run()
    print(f"Created sandbox: {sandbox.id}")

    # Execute a command and inspect its output
    result = sandbox.exec("python", "-c", "print('hello')")
    print(result.stdout_text)
    print(f"Exit code: {result.exit_code}")

    # Execute with real-time streaming
    for event in sandbox.exec_stream("python", "-c", "import time; [print(i) or time.sleep(1) for i in range(5)]"):
        if event.stdout:
            print(event.stdout, end="")

    # Terminate when done
    sandbox.terminate()
"""

from __future__ import annotations

import copy
import math
import os
import queue
import signal
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, cast

from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError
from connectrpc.protocol import ProtocolType
from protobuf import Oneof
from protobuf.wkt import Duration

from chalkcompute._exec import (
    ExecProcessClient,
    ExecStreamError,
    start_final_status_timeout,
)
from chalkcompute._artifact import ArtifactClient, _artifact_from_proto
from chalkcompute._connect import (
    ConnectError,
    ConnectClient,
    build_image,
    grpc_target_from_url,
    raise_for_rpc_error,
    rpc_address_from_target,
    rpc_error_message,
)
from chalkcompute._containerspec import (
    ComputeClass,
    Runtime,
    ContainerSpec,
    NetworkPolicy,
    ResourceDetector,
    normalize_managed_ssh,
    authentication_to_proto,
)
from chalkcompute._env import normalize_env
from chalkcompute._gen.chalk.arrow.v1 import arrow_pb
from chalkcompute._gen.chalk.sandbox.v1 import runtime_service_pb as runtime_pb
from chalkcompute._gen.chalk.sandbox.v1 import (
    runtime_service_connect as runtime_connect,
)
from chalkcompute._gen.chalk.sandbox.v2 import process_service_pb as process_pb
from chalkcompute._image_build import normalize_image_volumes, selected_image_name
from chalkcompute._gen.chalk.sandbox.v2 import service_pb as pb
from chalkcompute._gen.chalk.sandbox.v2 import service_connect as pb_connect
from chalkcompute._gen.chalk.sandbox.v2 import snapshot_service_pb as snapshot_pb
from chalkcompute._gen.chalk.sandbox.v2 import (
    snapshot_service_connect as snapshot_connect,
)
from chalkcompute._gen.chalk.sandbox.v2 import (
    filesystem_service_connect as filesystem_connect,
)
from chalkcompute._http import HTTP_TRANSPORT_ERRORS, SYNC_HTTP_CLIENT
from chalkcompute._image import Image
from chalkcompute._chalk_identity import (
    ChalkIdentity,
    OIDCTokenFile,
    SandboxGroupLimits,
    split_oidc_token_files,
)
from chalkcompute._naming import stdin_bytes, validate_env, validate_exec_command
from chalkcompute._quota_error import QuotaExceededError, _translate_quota_error
from chalkcompute._remote_function_tracing import (
    TracingPolicy,
    TracingPolicyConfig,
    merge_workload_tracing_env,
    normalize_workload_tracing,
)
from chalkcompute._secret import Secret, SecretScope, resolve_lazy_secrets
from chalkcompute._sandbox_git import SandboxGit
from chalkcompute._rpc import RPC_READ_MAX_BYTES, rpc_interceptors
from chalkcompute._tracing import (
    _instrumented,
    _request_tracing_intent,
    _set_sandbox_span_id,
    trace_env,
)
from chalkcompute._volume import (
    VolumeClient,
    VolumeMountType,
    cleanup_owned_volumes,
    normalize_volume_refs,
    referenced_volume_mount,
)

_DEFAULT_READINESS_POLL_INTERVAL = 0.025
_MAX_READINESS_POLL_INTERVAL = 0.250
_DEFAULT_IMAGE_BUILD_POLL_INTERVAL = 0.5
_RESUME_CONFLICT_RETRY_TIMEOUT_SECONDS = 30.0
_RESUME_CONFLICT_RETRY_INITIAL_DELAY_SECONDS = 0.25
_RESUME_CONFLICT_RETRY_MAX_DELAY_SECONDS = 2.0
_SNAPSHOT_RPC_TIMEOUT_SECONDS = 10.0
_SNAPSHOT_POLL_INTERVAL_SECONDS = 0.5
_CREDENTIAL_REFRESH_POLL_INTERVAL_SECONDS = 0.5
_CREDENTIAL_REFRESH_RPC_TIMEOUT_SECONDS = 10.0

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from typing import Any

    from chalkcompute._artifact import Artifact
    from chalkcompute._containerspec import (
        ContainerSecurityPolicy,
        ExecutionBackend,
        RestartPolicy,
        SSHDest,
    )
    from chalkcompute._remote_function_tracing import _RemoteFunctionTracingPolicy
    from chalkcompute._sandbox_fs import FileUpload, SandboxFileSystem
    from chalkcompute._volume import Volume, VolumeMount

    # Aliases defined before SandboxClient, which has a ``.list()`` method that
    # would otherwise shadow the builtin ``list`` in class-scope name resolution.
    _GrpcMetadata = list[tuple[str, str]]
    _VolumeList = list[tuple[str | Volume, str] | Volume | VolumeMount]
    _SecretList = list[Secret]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class VolumeCommitPolicy(Enum):
    """Managed-host volume publication policy on sandbox termination."""

    ABANDON = "abandon"


class SandboxError(Exception):
    """Base exception for sandbox errors."""

    pass


class _SandboxQuotaExceededError(QuotaExceededError, SandboxError):
    """A quota rejection from a sandbox launch or restore."""


class SandboxNotFoundError(SandboxError):
    """Raised when a sandbox is not found."""

    pass


class SandboxStatusError(SandboxError):
    """Sandbox error carrying the backend's lifecycle status details."""

    def __init__(
        self,
        message: str,
        *,
        sandbox_id: str | None = None,
        status: str | None = None,
        status_message: str | None = None,
        status_details: str | None = None,
        build_id: str | None = None,
    ) -> None:
        self.sandbox_id = sandbox_id
        self.status = status
        self.status_message = status_message
        self.status_details = status_details
        self.build_id = build_id
        super().__init__(message)


class SandboxTerminatedError(SandboxStatusError):
    """Raised when a sandbox has terminated."""


class SandboxBuildError(SandboxStatusError):
    """Raised when a custom sandbox image build fails."""


class SandboxCreationError(SandboxStatusError):
    """Raised when sandbox creation or startup fails."""


class SandboxSnapshotError(SandboxError):
    """Raised when creating or restoring a sandbox snapshot fails."""

    def __init__(
        self,
        message: str,
        *,
        snapshot_id: str | None = None,
        status: str | None = None,
        status_message: str | None = None,
        code: Code | None = None,
    ) -> None:
        self.code = code
        self.snapshot_id = snapshot_id
        self.status = status
        self.status_message = status_message
        super().__init__(message)


class SandboxSnapshotTimeoutError(TimeoutError):
    """Snapshot restoration timed out while waiting for a saved capture."""

    def __init__(self, message: str, *, snapshot_id: str | None = None) -> None:
        self.snapshot_id = snapshot_id
        super().__init__(message)


class ExecError(SandboxError):
    """Raised when command execution fails."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SandboxInfo:
    """Information about a sandbox."""

    id: str
    """Sandbox identifier."""

    status: str
    """Current lifecycle status of the sandbox."""

    created_at: str
    """Timestamp when the sandbox was created."""

    name: str | None = None
    """Optional human-readable name for the sandbox."""

    build_id: str | None = None
    """Optional identifier of the image build associated with this sandbox."""

    status_message: str | None = None
    """Backend-provided explanation for the current lifecycle status."""

    status_details: str | None = None
    """Additional diagnostic output for the current lifecycle status."""

    compute_class: ComputeClass | None = None
    """Backend compute class reported by the sandbox specification."""


@dataclass
class SandboxSnapshot:
    """A point-in-time snapshot of a sandbox's container state.

    Restoring the same snapshot more than once creates independent sandboxes
    from the same saved state.
    """

    id: str
    """Opaque snapshot identifier."""

    source_sandbox_id: str
    """ID of the sandbox from which this snapshot was captured."""

    status: str
    """Snapshot status: ``pending``, ``in_progress``, ``completed``, or ``failed``."""

    created_at: str
    """Timestamp when the snapshot was created."""

    _client: SandboxClient = field(repr=False, compare=False, kw_only=True)
    status_message: str | None = None
    """Backend-provided snapshot status details."""

    completed_at: str | None = None
    """Timestamp when snapshot creation completed, if available."""

    created_by: str | None = None
    """ID of the user or service that created the snapshot, if available."""

    phase: str | None = None
    """Capture stage, for example ``checkpointing``, ``uploading``, or ``publishing``."""

    bytes_completed: int = 0
    """Bytes processed by the upload pipeline; may be buffered or in flight.

    Zero if unavailable. Only ``status == "completed"`` proves durable upload.
    """

    bytes_total: int = 0
    """Total bytes in the reported stage; zero if unavailable."""

    progress_updated_at: str | None = None
    """Timestamp of the last backend progress update, if available."""

    @classmethod
    def from_id(
        cls,
        snapshot_id: str,
        *,
        client: SandboxClient | None = None,
    ) -> SandboxSnapshot:
        """Load an existing snapshot by ID."""
        if client is None:
            client = SandboxClient.from_env()
        return client.get_snapshot(snapshot_id)

    def _refresh(
        self, *, timeout: float = _SNAPSHOT_RPC_TIMEOUT_SECONDS
    ) -> SandboxSnapshot:
        """Refresh status through a bounded read; this never starts another capture."""
        updated = self._client.get_snapshot(self.id, timeout=timeout)
        self.status = updated.status
        self.status_message = updated.status_message
        self.created_at = updated.created_at
        self.completed_at = updated.completed_at
        self.created_by = updated.created_by
        self.phase = updated.phase
        self.bytes_completed = updated.bytes_completed
        self.bytes_total = updated.bytes_total
        self.progress_updated_at = updated.progress_updated_at
        return self

    def _wait(self, *, deadline: float | None = None) -> SandboxSnapshot:
        """Wait for capture completion, optionally within a restore deadline."""
        while True:
            if self.status == "completed":
                return self
            if self.status == "failed" or self.phase == "recovery_required":
                detail = f": {self.status_message}" if self.status_message else ""
                raise SandboxSnapshotError(
                    f"Snapshot {self.id} {self.phase or self.status}{detail}",
                    snapshot_id=self.id,
                    status=self.status,
                    status_message=self.status_message,
                )
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise SandboxSnapshotTimeoutError(
                    f"Timed out waiting to restore snapshot {self.id}; "
                    "capture continues. Restore this snapshot ID later",
                    snapshot_id=self.id,
                )
            try:
                self._refresh(
                    timeout=_SNAPSHOT_RPC_TIMEOUT_SECONDS
                    if remaining is None
                    else min(_SNAPSHOT_RPC_TIMEOUT_SECONDS, remaining)
                )
            except SandboxSnapshotError as exc:
                if exc.code not in (Code.UNAVAILABLE, Code.DEADLINE_EXCEEDED):
                    raise
            if (
                self.status == "completed"
                or self.status == "failed"
                or self.phase == "recovery_required"
            ):
                continue
            delay = _SNAPSHOT_POLL_INTERVAL_SECONDS
            if deadline is not None:
                delay = min(delay, max(0.0, deadline - time.monotonic()))
            time.sleep(delay)

    def restore(
        self,
        *,
        timeout: float = 600.0,
    ) -> Sandbox:
        """Create a new sandbox from this snapshot.

        Calling ``restore`` repeatedly creates independent sandboxes from the
        same point-in-time state.
        """
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be finite and non-negative")
        deadline = time.monotonic() + timeout
        self._wait(deadline=deadline)
        return self._client._restore_snapshot(self.id, deadline=deadline)

    def delete(self) -> None:
        """Delete this saved snapshot."""
        self._client.delete_snapshot(self.id)


@dataclass(frozen=True)
class SandboxReadinessResult:
    """Terminal readiness result for one sandbox in a batch wait."""

    id: str
    status: str
    status_message: str | None = None


@dataclass
class ExecResult:
    """Result of a completed command execution."""

    stdout: bytes
    """Raw bytes written to standard output by the command."""

    stderr: bytes
    """Raw bytes written to standard error by the command."""

    exit_code: int | None
    """Exit code of the process, if it exited normally."""

    signal: int | None = None
    """Signal number that terminated the process, if any."""

    error: str | None = None
    """Error string if execution failed."""

    session_id: str | None = None
    """Execution session ID, when available."""

    @property
    def stdout_text(self) -> str:
        """:attr:`stdout` decoded as UTF-8 (with ``errors="replace"``)."""
        return self.stdout.decode("utf-8", errors="replace")

    @property
    def stderr_text(self) -> str:
        """:attr:`stderr` decoded as UTF-8 (with ``errors="replace"``)."""
        return self.stderr.decode("utf-8", errors="replace")


@dataclass
class ExecEvent:
    """A single event from a streaming exec call."""

    session_id: str | None = None
    """V2 session identifier, set when the process session starts."""

    stdout: str | None = None
    """Stdout text chunk, if this event carries stdout output."""

    stderr: str | None = None
    """Stderr text chunk, if this event carries stderr output."""

    exit_code: int | None = None
    """Exit code of the process, set on the process-exited event."""

    exit_signal: int | None = None
    """Signal number that terminated the process, if any."""

    error_code: str | None = None
    """Error code string, set on error events."""

    error_message: str | None = None
    """Error message string, set on error events."""

    @property
    def is_started(self) -> bool:
        return self.session_id is not None

    @property
    def is_output(self) -> bool:
        return self.stdout is not None or self.stderr is not None

    @property
    def is_exited(self) -> bool:
        return self.exit_code is not None or self.exit_signal is not None

    @property
    def is_error(self) -> bool:
        return self.error_code is not None


@dataclass
class PythonSkippedArtifact:
    """An artifact the execution produced but the server did not persist."""

    name: str
    """The artifact's declared name."""

    reason: str
    """Why the artifact was skipped (e.g. over the byte budget)."""

    byte_size: int = 0
    """Declared size of the skipped artifact, when known."""


@dataclass
class PythonExecution:
    """Result of :meth:`Sandbox.execute_python`."""

    execution_id: str
    """Identifier of this execution; artifacts reference it in their origin."""

    stdout: bytes
    """Raw bytes the source wrote to standard output."""

    stderr: bytes
    """Raw bytes the source wrote to standard error."""

    exit_code: int
    """Exit code of the python process."""

    outcome: str
    """``"succeeded"``, ``"failed"``, ``"timed_out"``, or ``"interrupted"``."""

    error_message: str = ""
    """Failure detail when the execution failed outside the process's own exit."""

    artifacts: list[Artifact] = field(default_factory=list)
    """Artifacts persisted from this execution (captured charts, saved files)."""

    skipped_artifacts: list[PythonSkippedArtifact] = field(default_factory=list)
    """Artifacts the execution produced that were not persisted, with reasons."""

    @property
    def stdout_text(self) -> str:
        """:attr:`stdout` decoded as UTF-8 (with ``errors="replace"``)."""
        return self.stdout.decode("utf-8", errors="replace")

    @property
    def stderr_text(self) -> str:
        """:attr:`stderr` decoded as UTF-8 (with ``errors="replace"``)."""
        return self.stderr.decode("utf-8", errors="replace")

    @property
    def succeeded(self) -> bool:
        return self.outcome == "succeeded"

    @property
    def charts(self) -> list[Artifact]:
        """The chart artifacts captured from the execution's namespace."""
        return [a for a in self.artifacts if a.kind == "chart"]


_PYTHON_OUTCOME_NAMES: dict[int, str] = {
    runtime_pb.PythonExecutionOutcome.SUCCEEDED: "succeeded",
    runtime_pb.PythonExecutionOutcome.FAILED: "failed",
    runtime_pb.PythonExecutionOutcome.TIMED_OUT: "timed_out",
    runtime_pb.PythonExecutionOutcome.INTERRUPTED: "interrupted",
}


@dataclass
class ExecProcess:
    """Handle to a running exec stream, allowing stdin writes and signal sends."""

    _request_queue: queue.Queue = field(repr=False)
    _response_iterator: Iterator[process_pb.OpenSessionResponse] = field(repr=False)
    _sandbox_id: str = field(repr=False)
    _client: SandboxClient = field(repr=False)
    _stdin_closed: bool = field(default=False, repr=False)
    _last_seq: int = field(default=0, repr=False)

    session_id: str | None = None
    """V2 session identifier once the process session starts."""

    def write_stdin(self, data: str | bytes) -> None:
        """Send data to the process's stdin.

        Parameters
        ----------
        data
            Bytes or string to write to stdin. Strings are UTF-8 encoded.
        """
        data = stdin_bytes("write_stdin", data)
        self._request_queue.put(
            process_pb.OpenSessionRequest(
                command=Oneof("stdin_data", process_pb.StdinData(data=data))
            )
        )

    def close_stdin(self) -> None:
        """Signal EOF on stdin."""
        if self._stdin_closed:
            return
        self._stdin_closed = True
        self._request_queue.put(
            process_pb.OpenSessionRequest(
                command=Oneof("stdin_eof", process_pb.StdinEof())
            )
        )

    def send_signal(self, sig: int = signal.SIGTERM) -> None:
        """Send a signal to the process.

        Parameters
        ----------
        sig
            Signal number to send. Defaults to ``SIGTERM``.
        """
        self._request_queue.put(
            process_pb.OpenSessionRequest(
                command=Oneof("signal", process_pb.SessionSignal(signal=sig))
            )
        )

    def output(self) -> Iterator[ExecEvent]:
        """Iterate over output events from the process.

        Yields
        ------
        ExecEvent
            Events describing process start, stdout/stderr chunks,
            process exit, or errors.
        """
        result = ExecResult(
            stdout=b"", stderr=b"", exit_code=None, session_id=self.session_id
        )
        terminal: ExecEvent | None = None
        try:
            for response in self._response_iterator:
                if response.seq:
                    self._last_seq = max(self._last_seq, response.seq)
                event = _response_to_event(response)
                if event.session_id is not None:
                    self.session_id = result.session_id = event.session_id
                if event.is_exited or event.is_error:
                    if event.exit_code is not None:
                        result.exit_code = event.exit_code
                    if event.exit_signal is not None:
                        result.signal = event.exit_signal
                    result.error = event.error_message or result.error
                    self._request_queue.put(None)
                    terminal = event
                    start_final_status_timeout(self._response_iterator)
                    continue
                yield event
        except ConnectRpcError as exc:
            result.error = result.error or exc.message
            raise ExecStreamError(exc, result) from exc
        if terminal is None:
            raise ExecStreamError(
                ConnectRpcError(
                    Code.UNKNOWN, "Exec stream ended before the process completed"
                ),
                result,
            )
        yield terminal

    def wait(self, *, auto_reattach: bool = True) -> ExecResult:
        """Consume all output and return the final result.

        If the response stream is interrupted after the session starts,
        reconnect and replay buffered events by default. Set
        ``auto_reattach=False`` to handle transport disconnects yourself.

        Returns
        -------
        ExecResult
            Aggregated stdout, stderr, exit code, and signal information.
        """
        stdout_parts: list[bytes] = []
        stderr_parts: list[bytes] = []
        exit_code: int | None = None
        exit_signal: int | None = None
        error: str | None = None
        completed = False
        transient_codes = {
            Code.CANCELED,
            Code.UNKNOWN,
            Code.DEADLINE_EXCEEDED,
            Code.RESOURCE_EXHAUSTED,
            Code.ABORTED,
            Code.INTERNAL,
            Code.UNAVAILABLE,
        }

        while not completed:
            try:
                for response in self._response_iterator:
                    if response.seq and response.seq <= self._last_seq:
                        continue
                    if response.seq:
                        self._last_seq = response.seq

                    match response.event:
                        case Oneof(field="session_attached", value=attached):
                            self.session_id = attached.session_id
                        case Oneof(field="output_data", value=od):
                            if od.stream == process_pb.OutputData.Stream.STDOUT:
                                stdout_parts.append(od.data)
                            elif od.stream == process_pb.OutputData.Stream.STDERR:
                                stderr_parts.append(od.data)
                        case Oneof(field="process_exited", value=pe):
                            if pe.has_field("exit_code"):
                                exit_code = pe.exit_code
                            if pe.has_field("signal"):
                                exit_signal = pe.signal
                            completed = True
                        case Oneof(field="process_timed_out", value=timed_out):
                            if timed_out.has_field("exit_code"):
                                exit_code = timed_out.exit_code
                            if timed_out.has_field("signal"):
                                exit_signal = timed_out.signal
                            error = "timed_out: Process timed out"
                            completed = True
                        case Oneof(field="process_failed", value=failed):
                            error = f"process_failed: {failed.message}"
                            completed = True
                        case Oneof(field="error", value=event):
                            error = f"{event.code}: {event.message}"
                            completed = True
                    if completed:
                        self._request_queue.put(None)
                        start_final_status_timeout(self._response_iterator)
            except ConnectRpcError as exc:
                if (
                    completed
                    or not auto_reattach
                    or self.session_id is None
                    or exc.code not in transient_codes
                ):
                    raise ExecStreamError(
                        exc,
                        ExecResult(
                            stdout=b"".join(stdout_parts),
                            stderr=b"".join(stderr_parts),
                            exit_code=exit_code,
                            signal=exit_signal,
                            error=error or exc.message,
                            session_id=self.session_id,
                        ),
                    ) from exc

            if completed:
                self._request_queue.put(None)
                break
            if not auto_reattach or self.session_id is None:
                raise SandboxError("Exec stream ended before the process completed")

            time.sleep(1)
            self._request_queue.put(None)
            request_queue: queue.Queue[process_pb.OpenSessionRequest | None] = (
                queue.Queue()
            )
            request_queue.put(
                process_pb.OpenSessionRequest(
                    command=Oneof(
                        "attach_session",
                        process_pb.AttachSession(
                            sandbox_id=self._sandbox_id,
                            session_id=self.session_id,
                            after_seq=self._last_seq,
                        ),
                    )
                )
            )
            if self._stdin_closed:
                request_queue.put(
                    process_pb.OpenSessionRequest(
                        command=Oneof("stdin_eof", process_pb.StdinEof())
                    )
                )

            def request_iterator() -> Iterator[process_pb.OpenSessionRequest]:
                while True:
                    request = request_queue.get()
                    if request is None:
                        return
                    yield request

            self._request_queue = request_queue
            self._response_iterator = self._client._process_stub.open_session(
                request_iterator(), headers=self._client._headers
            )

        return ExecResult(
            stdout=b"".join(stdout_parts),
            stderr=b"".join(stderr_parts),
            exit_code=exit_code,
            signal=exit_signal,
            error=error,
            session_id=self.session_id,
        )


# ---------------------------------------------------------------------------
# Sandbox handle
# ---------------------------------------------------------------------------


class Sandbox:
    """A managed sandbox backed by the Chalk ``SandboxService``.

    :meth:`SandboxClient.create` constructs and immediately runs a sandbox. To
    configure a :class:`Sandbox` before running it, construct one and pass it
    to :meth:`SandboxClient.run`. Use :meth:`exec` to run commands and
    :meth:`terminate` to shut the sandbox down when you're done.

    Examples
    --------
    >>> from chalkcompute import Image, SandboxClient
    >>> with SandboxClient.from_env() as client:
    ...     sandbox = client.create(
    ...         Image.debian_slim().pip_install(["numpy"]),
    ...     )
    ...     result = sandbox.exec(
    ...         "python",
    ...         "-c",
    ...         "import numpy; print(numpy.__version__)",
    ...     )
    ...     sandbox.terminate()
    >>> result.stdout_text.strip()
    '2.5.1'
    """

    __chalk_type_id__ = "chalkcompute.Sandbox"

    __chalk_arrow_type__ = arrow_pb.ArrowType(
        arrow_type_enum=Oneof(
            "struct",
            arrow_pb.Struct(
                sub_field_types=[
                    arrow_pb.Field(
                        name="sandbox_id",
                        arrow_type=arrow_pb.ArrowType(
                            arrow_type_enum=Oneof("large_utf8", arrow_pb.EmptyMessage())
                        ),
                        nullable=False,
                    )
                ]
            ),
        )
    )

    @staticmethod
    def __chalk_pyarrow_type__() -> Any:
        import pyarrow as pa

        return pa.struct([pa.field("sandbox_id", pa.large_utf8(), nullable=False)])

    def __chalk_serialize__(self) -> Any:
        """Transport the existing sandbox ID, never its credentials or spec."""
        import pyarrow as pa

        return pa.scalar(
            {"sandbox_id": self._require_started()},
            type=self.__chalk_pyarrow_type__(),
        )

    @classmethod
    def __chalk_deserialize__(cls, value: Any) -> Sandbox:
        """Restore a handle without I/O; operations use the receiver's identity."""
        if not value.is_valid or not value.type.equals(cls.__chalk_pyarrow_type__()):
            raise ValueError("Invalid Sandbox Arrow scalar")
        sandbox_id = value["sandbox_id"].as_py()
        if not isinstance(sandbox_id, str) or not sandbox_id.strip():
            raise ValueError("Invalid Sandbox ID")
        return cls(sandbox_id=sandbox_id)

    def __init__(
        self,
        *,
        image: str | Image | None = None,
        name: str | None = None,
        cpu: str | None = None,
        memory: str | None = None,
        gpu: str | None = None,
        env: Mapping[str, str | Secret | OIDCTokenFile] | None = None,
        secrets: list[Secret] | None = None,
        volumes: _VolumeList | None = None,
        port: int | None = None,
        authenticated: bool | None = None,
        entrypoint: list[str] | None = None,
        lifetime: str | None = None,
        security_policy: ContainerSecurityPolicy | None = None,
        network_policy: NetworkPolicy | None = None,
        compute_class: ComputeClass | None = None,
        runtime: Runtime | None = None,
        execution_target: ExecutionBackend | None = None,
        resource_detectors: Sequence[ResourceDetector] | None = None,
        host_pool_id: str | None = None,
        tags: dict[str, str] | None = None,
        restart_policy: RestartPolicy | None = None,
        chalk_identity: bool | ChalkIdentity | None = None,
        group_limits: SandboxGroupLimits | None = None,
        managed_ssh: Mapping[str, SSHDest] | Sequence[SSHDest] | None = None,
        tracing: TracingPolicyConfig | None = None,
        trace_syscalls: Sequence[str] = (),
        chalk_client: Any | None = None,
        sandbox_client: SandboxClient | None = None,
        client: Any | None = None,
        sandbox_id: str | None = None,
    ) -> None:
        """Configure a sandbox to be created by :meth:`run`.

        Parameters
        ----------
        image
            Container image to use, either a string reference such as
            ``"ubuntu:latest"`` or a declarative :class:`Image`. If omitted,
            uses :meth:`Image.sandbox` (Python, Git, SSH, and /workspace).
        name
            Optional DNS-safe sandbox name.
        cpu
            Optional CPU limit, for example ``"2"`` or ``"500m"``.
        memory
            Optional memory limit, for example ``"4Gi"`` or ``"512Mi"``.
        gpu
            Optional GPU request, for example ``"nvidia-l4"``.
        env
            Environment variables as strings or single-value Secret references.
            The mapping key sets the injected name, overriding aliases and prefixes.
            A value may also be an :class:`OIDCTokenFile`, which sets the variable
            to the path of a platform-managed OIDC token file. That requires
            ``chalk_identity=ChalkIdentity(mode="sandbox")``.
        secrets
            Optional :class:`~chalkcompute.Secret` references to inject.
        volumes
            Optional ``Volume`` handles, ``VolumeMount`` specifications, or
            ``(name_or_volume, mount_path)`` pairs to mount into the sandbox.
            Volume handles preserve their selected ref or pinned version.
            Each volume must already exist; :meth:`run` fails if one is missing.
        port
            Optional published port.
        authenticated
            Require a Chalk JWT on the published port when True. False disables
            gateway authentication. Omit to use the server default.
        entrypoint
            Optional command to run as the sandbox container's main process.
        lifetime
            Optional max lifetime as a protobuf duration string
            (for example ``"30s"`` or ``"300s"``).
        security_policy
            Optional :class:`ContainerSecurityPolicy`.
        network_policy
            Optional network egress policy. Reuses the same
            :class:`NetworkPolicy` type accepted by :class:`Container`.
        compute_class
            Optional :class:`ComputeClass` (``K8S`` or ``HOST``).
        runtime
            Runtime for host sandboxes. Not supported for Kubernetes workloads.
        execution_target
            Optional :class:`ExecutionBackend`; defaults to the environment cluster.
        resource_detectors
            Optional :class:`ResourceDetector` values. Each detector inspects
            egress traffic to the hosts it recognizes and records resources the
            sandbox creates, such as GitHub pull requests, against the sandbox.
            The hosts a detector recognizes (for example ``api.github.com``)
            are implicitly added to the sandbox's network policy.
        host_pool_id
            Optional host pool ID to restrict placement of host compute class sandboxes.
            Unstable; subject to change.
        tags
            Optional labels attached to the sandbox spec.
        restart_policy
            Optional restart behavior. Use :attr:`RestartPolicy.NEVER` or
            :attr:`RestartPolicy.ALWAYS`.
        chalk_identity
            Whether to give the sandbox a platform-managed Chalk identity.
            The identity is exposed inside the sandbox through the standard
            ``CHALK_WEB_IDENTITY_TOKEN_FILE`` environment variable.
            When omitted, enables creator identity unless ``CHALK_REMOTE_FUNCTION``
            is set to a nonempty value. Set ``True`` to explicitly enable creator
            identity or ``False`` to disable managed Chalk identity. Pass
            ``ChalkIdentity(mode="sandbox")`` for credentials that identify
            the sandbox itself, which :class:`OIDCTokenFile` requires.
        group_limits
            Root sandbox group limits. Requires
            ``ChalkIdentity(mode="sandbox")``.
        managed_ssh
            Optional SSH destinations: a list of :class:`SSHDest`, each
            reachable by its ``alias`` (default: its ``host``), or a mapping
            of aliases to :class:`SSHDest`. ``SSHDest.github(...)`` sets up
            GitHub. Managed SSH sandboxes run on host compute.
        tracing
            Trace sampling for processes inside the sandbox. ``True`` traces
            every request; a :class:`~chalkcompute.TracingPolicy` sets the
            root sample rate; ``False`` turns tracing off.
        trace_syscalls
            Exact names of Linux syscalls to trace. An empty sequence disables
            syscall tracing.

        sandbox_id
            Existing sandbox ID. With no client, authentication is resolved lazily
            from the receiver's environment on the first operation. This form
            never creates a sandbox and cannot be mixed with image configuration.

        Notes
        -----
        Calling :meth:`run` without a client creates one from the environment.
        Prefer using an explicit :class:`SandboxClient`. Its
        :meth:`SandboxClient.create` method is a shortcut for constructing and
        immediately running a sandbox. For other setup, construct a ``Sandbox``
        and pass it to :meth:`SandboxClient.run`.

        Examples
        --------
        Use the default image with Python, Git, SSH, and ``/workspace``:

        >>> from chalkcompute import Sandbox
        >>> Sandbox()

        Add Python dependencies and upload a local project when the sandbox starts:

        >>> from chalkcompute import Image
        >>> Sandbox(
        ...     image=Image.debian_slim("3.12")
        ...         .pip_install(["pandas", "requests"])
        ...         .add_local_dir("./src", "/workspace/src")
        ...         .workdir("/workspace"),
        ...     cpu="2",
        ...     memory="8Gi",
        ... )

        Configure an API client with a secret and restricted outbound access:

        >>> from chalkcompute import NetworkPolicy, Secret
        >>> Sandbox(
        ...     image=Image.debian_slim().pip_install(["openai"]),
        ...     env={"LOG_LEVEL": "INFO"},
        ...     network_policy=NetworkPolicy(allowed_hosts=["api.openai.com"]),
        ... ).add_credentials("api.openai.com", Secret.from_chalk_env("OPENAI_API_KEY"))

        Mount existing volumes for durable inputs and outputs:

        >>> Sandbox(
        ...     volumes=[("training-data", "/data"), ("results", "/results")],
        ...     cpu="4",
        ...     memory="16Gi",
        ...     lifetime="3600s",
        ... )

        Prepare a coding agent with Claude Code, GitHub CLI, and tmux. Managed
        SSH uses a stored deploy key; resource detection records pull requests:

        >>> from chalkcompute import ComputeClass, ResourceDetector, SSHDest
        >>> Sandbox(
        ...     image=Image.sandbox().with_claude_code().with_gh().with_tmux(),
        ...     compute_class=ComputeClass.HOST,
        ...     managed_ssh=[SSHDest.github("GITHUB_DEPLOY_KEY")],
        ...     resource_detectors=[ResourceDetector.GITHUB_PULL_REQUESTS],
        ...     cpu="2",
        ...     memory="16Gi",
        ... ).add_credentials("api.github.com", "GITHUB_TOKEN").add_credentials(
        ...     "api.anthropic.com", "CLAUDE_CODE_OAUTH_TOKEN",
        ... )

        Request a GPU on a host pool configured with NVIDIA L4 GPUs:

        >>> Sandbox(
        ...     image="nvcr.io/nvidia/pytorch:24.01-py3",
        ...     gpu="nvidia-l4",
        ...     cpu="8",
        ...     memory="64Gi",
        ...     compute_class=ComputeClass.HOST,
        ... )

        Give code inside the sandbox a Chalk identity and trace its requests:

        >>> Sandbox(
        ...     chalk_identity=True,
        ...     tracing=True,
        ...     tags={"project": "agent-evals", "stage": "development"},
        ... )

        These expressions configure sandboxes. Call :meth:`run` on a configured
        sandbox, or pass it to :meth:`SandboxClient.run`, to start it.
        """
        self._client: Any | None = None
        self._id: str | None = None
        self._info: SandboxInfo | None = None
        self._terminated = False
        self._terminated_id: str | None = None
        # Files added with fs.add_file before run(); uploaded once ready.
        self._pending_files: list[FileUpload] = []

        self._image: str | Image | None = None
        self._name: str | None = None
        self._cpu: str | None = None
        self._memory: str | None = None
        self._gpu: str | None = None
        self._env: dict[str, str] = {}
        self._secrets: list[Secret] = []
        # Existence is checked at run() time, not here.
        self._referenced_volumes: list[VolumeMount] = []
        # Populated at run() time: referenced volumes plus any freshly
        # uploaded volumes.
        self._volumes: list[VolumeMount] = []
        self._volume_client: VolumeClient | None = None
        self._port: int | None = None
        self._authenticated = authenticated
        self._entrypoint: list[str] | None = None
        self._lifetime: str | None = None
        self._security_policy: ContainerSecurityPolicy | None = None
        self._network_policy: NetworkPolicy | None = None
        self._compute_class: ComputeClass | None = None
        self._runtime: Runtime | None = None
        self._execution_target: ExecutionBackend | None = None
        self._resource_detectors: tuple[ResourceDetector, ...] = ()
        self._host_pool_id: str | None = None
        self._tags: dict[str, str] = {}
        self._restart_policy: RestartPolicy | None = None
        self._chalk_identity: bool | ChalkIdentity = False
        self._group_limits: SandboxGroupLimits | None = None
        self._oidc_token_files: dict[str, OIDCTokenFile] = {}
        self._managed_ssh: dict[str, SSHDest] = {}
        self._tracing: TracingPolicy | _RemoteFunctionTracingPolicy | None = None
        self._trace_syscalls: tuple[str, ...] = ()
        self._chalk_client: Any | None = None
        self._built_image_uri: str | None = None

        if client is not None or sandbox_id is not None:
            if (
                image is not None
                or name is not None
                or cpu is not None
                or memory is not None
                or gpu is not None
                or env is not None
                or secrets is not None
                or volumes is not None
                or port is not None
                or authenticated is not None
                or entrypoint is not None
                or lifetime is not None
                or security_policy is not None
                or network_policy is not None
                or compute_class is not None
                or runtime is not None
                or execution_target is not None
                or resource_detectors is not None
                or host_pool_id is not None
                or tags is not None
                or restart_policy is not None
                or chalk_identity is not None
                or group_limits is not None
                or managed_ssh is not None
                or tracing is not None
                or trace_syscalls
                or chalk_client is not None
                or sandbox_client is not None
            ):
                raise TypeError(
                    "Sandbox(client=..., sandbox_id=...) cannot be combined with "
                    "Sandbox(image=...) configuration arguments"
                )
            if not isinstance(sandbox_id, str) or not sandbox_id.strip():
                raise ValueError("Sandbox requires a nonempty sandbox_id")
            self._client = client
            self._id = sandbox_id
            return

        if image is None:
            image = Image.sandbox()
        if chalk_identity is None:
            chalk_identity = not os.environ.get("CHALK_REMOTE_FUNCTION")
        env_without_token_files, oidc_token_files = split_oidc_token_files(env)
        env, secrets = normalize_env(
            cast("Mapping[str, str | Secret]", env_without_token_files), secrets
        )
        tracing_policy = normalize_workload_tracing(tracing)
        env = merge_workload_tracing_env(env, tracing_policy)
        image, resolved_volumes = normalize_image_volumes(image, volumes)
        ContainerSpec.validate_fields(
            image=image,
            name=name,
            cpu=cpu,
            memory=memory,
            gpu=gpu,
            env=env,
            entrypoint=entrypoint,
            secrets=secrets,
            port=port,
            lifetime=lifetime,
            security_policy=security_policy,
            network_policy=network_policy,
            compute_class=compute_class,
            runtime=runtime,
            execution_target=execution_target,
            resource_detectors=resource_detectors,
            tags=tags,
            restart_policy=restart_policy,
            chalk_identity=chalk_identity,
            group_limits=group_limits,
            oidc_token_files=oidc_token_files,
            allow_sandbox_identity=True,
            managed_ssh=managed_ssh,
        )

        self._client = sandbox_client
        self._image = image
        self._name = name
        self._cpu = cpu
        self._memory = memory
        self._gpu = gpu
        self._env = dict(env) if env else {}
        self._secrets = list(secrets or [])
        self._referenced_volumes = resolved_volumes
        self._port = port
        self._entrypoint = list(entrypoint) if entrypoint is not None else None
        self._lifetime = lifetime
        self._security_policy = security_policy
        self._network_policy = network_policy
        self._compute_class = compute_class
        self._runtime = runtime
        self._execution_target = execution_target
        self._resource_detectors = tuple(resource_detectors or ())
        self._host_pool_id = host_pool_id
        self._tags = dict(tags or {})
        self._restart_policy = restart_policy
        self._chalk_identity = chalk_identity
        self._group_limits = group_limits
        self._oidc_token_files = oidc_token_files
        self._managed_ssh = normalize_managed_ssh(managed_ssh)
        self._tracing = tracing_policy
        self._trace_syscalls = tuple(trace_syscalls)
        self._chalk_client = chalk_client
        if isinstance(tracing_policy, TracingPolicy):
            # The sandbox joins the caller's trace only if the caller has one.
            _request_tracing_intent()

    @classmethod
    def from_id(cls, sandbox_id: str, *, chalk_client: Any | None = None) -> Sandbox:
        """Attach to an existing sandbox by ID."""
        client = SandboxClient.from_env(chalk_client=chalk_client)
        sandbox = client.get(sandbox_id)
        sandbox.refresh()
        return sandbox

    @classmethod
    def from_name(cls, name: str, *, chalk_client: Any | None = None) -> Sandbox:
        """Attach to an existing sandbox by name."""
        client = SandboxClient.from_env(chalk_client=chalk_client)
        matches = [info for info in client.list() if info.name == name]
        if not matches:
            raise SandboxNotFoundError(f"Sandbox {name!r} was not found")
        sandbox = client.get(matches[0].id)
        sandbox._info = matches[0]
        sandbox._name = name
        return sandbox

    @classmethod
    def list_all(
        cls, *, chalk_client: Any | None = None, limit: int | None = None
    ) -> list[SandboxInfo]:
        """List sandboxes in the current environment, optionally capped by ``limit``."""
        client = SandboxClient.from_env(chalk_client=chalk_client)
        try:
            return client.list(limit=limit)
        finally:
            client.close()

    @property
    def id(self) -> str | None:
        """Opaque sandbox identifier assigned by the service.

        ``None`` until :meth:`run` has created the sandbox.
        """
        return self._id

    @property
    def info(self) -> SandboxInfo | None:
        """The most recently fetched :class:`SandboxInfo` snapshot.

        ``None`` until the sandbox has been started or attached to. If
        :meth:`run` created the sandbox but failed before a snapshot was
        fetched (for example, a readiness check that errored), this fetches
        one now and raises if that fetch itself fails.

        After :meth:`terminate`, the next access fetches the stopped sandbox's
        metadata from the server. Subsequent accesses use that cached snapshot;
        call :meth:`refresh` to fetch it again.
        """
        if self._info is None and (
            self._id is not None or self._terminated_id is not None
        ):
            self._info = self._fetch_info()
        return self._info

    @property
    def image_uri(self) -> str | None:
        """The fully qualified registry URI of the image the sandbox uses.

        Set after :meth:`run` finishes the image build (or, if the sandbox
        was constructed with a string image reference, equal to that
        reference). ``None`` before the sandbox has been started.
        """
        return self._built_image_uri

    def refresh(self) -> SandboxInfo:
        """Force-refresh sandbox info from the server, including after termination."""
        self._info = self._fetch_info()
        return self._info

    def wait_until_ready(self, timeout: float = 300.0) -> Sandbox:
        """Wait until the sandbox is running or reaches another terminal state."""
        client = self._require_client()
        sandbox_id = self._require_started()
        result = client._wait_until_ready_one(sandbox_id, timeout=timeout)
        if self._info is not None:
            self._info = replace(
                self._info,
                status=result.status,
                status_message=result.status_message,
            )
        if result.status == "running":
            return self
        raise _sandbox_creation_error(
            SandboxInfo(
                id=result.id,
                status=result.status,
                created_at="",
                status_message=result.status_message,
            )
        )

    def _fetch_info(self) -> SandboxInfo:
        client = self._require_client()
        sandbox_id = self._id or self._terminated_id
        if sandbox_id is None:
            sandbox_id = self._require_started()
        try:
            resp = client._stub.get_sandbox(
                pb.GetSandboxRequest(id=sandbox_id),
                headers=client._headers,
            )
        except ConnectRpcError as e:
            _handle_rpc_error(e, sandbox_id)
            raise SandboxError(
                f"Checking sandbox {sandbox_id} failed: {rpc_error_message(e)}"
            ) from e
        return _pb_to_sandbox_info(resp.sandbox)

    def mount_volume(self, name: str | Volume, mount_path: str) -> Sandbox:
        """Mount a named volume or volume handle into the sandbox.

        Must be called before the sandbox is run. Returns ``self`` for chaining.

        Examples
        --------
        >>> from chalkcompute import Sandbox, SandboxClient
        >>> sandbox = Sandbox(image="ubuntu:latest")
        >>> sandbox.mount_volume("my-data", "/data")
        >>> with SandboxClient.from_env() as client:
        ...     client.run(sandbox)
        """
        self._referenced_volumes.extend(normalize_volume_refs([(name, mount_path)]))
        return self

    def add_credentials(
        self,
        hosts: str | Sequence[str],
        *credentials: str | Secret,
    ) -> Sandbox:
        """Expose credentials to requests bound for specific hosts.

        String credentials name existing Chalk secrets. Use
        :meth:`Secret.from_local_env` to read a credential from the local
        environment when the sandbox starts.

        The sandbox receives a placeholder in each credential's environment
        variable. Its network policy replaces that placeholder when it appears
        in headers on requests to the supplied hosts.

        Must be called before the sandbox is run. Returns ``self`` for chaining.

        Parameters
        ----------
        hosts
            A host pattern or sequence of host patterns allowed to use the
            credentials.
        credentials
            Existing Chalk secret names or explicit :class:`Secret` references.

        Examples
        --------
        >>> sandbox = (
        ...     Sandbox(image="ubuntu:latest")
        ...     .add_credentials("api.openai.com", "OPENAI_API_KEY")
        ...     .add_credentials(
        ...         ["api.slack.com", "*.slack.com"],
        ...         Secret.from_local_env("SLACK_BOT_TOKEN"),
        ...     )
        ... )
        >>> with SandboxClient.from_env() as client:
        ...     client.run(sandbox)
        """
        if self._id is not None:
            raise SandboxError("Credentials must be added before the sandbox is run.")

        if isinstance(hosts, str):
            normalized_hosts = [hosts]
        elif isinstance(hosts, Sequence):
            normalized_hosts = list(hosts)
        else:
            raise TypeError("hosts must be a string or a sequence of strings")
        if not normalized_hosts:
            raise ValueError("hosts must not be empty")
        for host in normalized_hosts:
            NetworkPolicy._validate_host(host)
        if len(set(normalized_hosts)) != len(normalized_hosts):
            raise ValueError("hosts must not contain duplicates")

        if not credentials:
            raise ValueError("at least one credential is required")

        existing_placeholders = (
            {
                placeholder
                for rules in self._network_policy.allowed_hosts.values()
                for rule in rules
                for transform in rule.transforms
                for placeholder in transform.headers_secrets
            }
            if self._network_policy is not None
            else set()
        )
        bindings: dict[str, tuple[str, Secret]] = {}
        for value in credentials:
            credential = (
                Secret.from_chalk_env(value) if isinstance(value, str) else value
            )
            if not isinstance(credential, Secret):
                raise TypeError("credentials must be secret names or Secret instances")

            if credential._secret_name is not None:
                secret_name = credential._secret_name
                alias = credential._aliases.get(secret_name, secret_name)
                env_var = f"{credential._prefix or ''}{alias}"
            elif credential._local_env_var is not None:
                secret_name = credential._env_var_name or credential._local_env_var
                env_var = secret_name
            else:
                raise ValueError(
                    "credentials must use Secret.from_chalk_env or "
                    "Secret.from_local_env"
                )

            for injected_secret in self._secrets:
                injected_env_vars: list[str] = []
                if injected_secret._secret_name is not None:
                    name = injected_secret._secret_name
                    alias = injected_secret._aliases.get(name, name)
                    injected_env_vars.append(f"{injected_secret._prefix or ''}{alias}")
                elif injected_secret._local_env_var is not None:
                    injected_env_vars.append(
                        injected_secret._env_var_name or injected_secret._local_env_var
                    )
                elif injected_secret._integration_name is not None:
                    injected_env_vars.extend(
                        f"{injected_secret._prefix or ''}"
                        f"{injected_secret._aliases.get(key, key)}"
                        for key in injected_secret._keys
                    )
                if env_var in injected_env_vars:
                    raise ValueError(
                        f"environment variable {env_var!r} is already populated "
                        "by secrets"
                    )
            if env_var in bindings:
                raise ValueError(
                    f"credential environment variable {env_var!r} was specified "
                    "more than once"
                )
            placeholder = self._env.get(env_var)
            if placeholder is None:
                placeholder = f"__chalk-secret-{uuid.uuid4().hex}"
            elif placeholder not in existing_placeholders:
                raise ValueError(f"environment variable {env_var!r} is already set")
            bindings[env_var] = (placeholder, credential)

        credential_env = {
            env_var: placeholder
            for env_var, (placeholder, _credential) in bindings.items()
        }
        validate_env(credential_env)
        self._env.update(credential_env)
        headers_secrets = {
            placeholder: credential for placeholder, credential in bindings.values()
        }
        if self._network_policy is None:
            self._network_policy = NetworkPolicy()
        for host in normalized_hosts:
            rules = self._network_policy.allowed_hosts.setdefault(host, [])
            new_bindings: dict[str, str | Secret] = {}
            for placeholder, credential in headers_secrets.items():
                existing = [
                    transform.headers_secrets[placeholder]
                    for rule in rules
                    for transform in rule.transforms
                    if placeholder in transform.headers_secrets
                ]
                secret_name = (
                    credential._secret_name
                    or credential._env_var_name
                    or credential._local_env_var
                )
                if any(
                    bound != credential and bound != secret_name for bound in existing
                ):
                    raise ValueError(
                        f"credential environment variable for placeholder "
                        f"{placeholder!r} is already bound to a different secret "
                        f"for host {host!r}"
                    )
                if not existing:
                    new_bindings[placeholder] = credential
            if new_bindings:
                rules.append(
                    NetworkPolicy.Rule(
                        transforms=[
                            NetworkPolicy.Transformer(
                                headers_secrets=new_bindings,
                            )
                        ]
                    )
                )
        return self

    @_instrumented("chalkcompute.sandbox.run")
    def run(
        self,
        *,
        wait: bool = True,
        poll_interval: float | None = None,
        timeout: float = 600.0,
    ) -> Sandbox:
        """Create the sandbox and optionally wait until it is ready.

        Parameters
        ----------
        wait
            If ``True``, wait until the sandbox is ready (default ``True``).
        poll_interval
            Used only when the server does not implement the readiness RPC.
            Initial delay between readiness polls. When omitted, polling starts
            at 25ms and backs off by 50% to 250ms. Image builds retain their
            500ms default polling interval.
        timeout
            Maximum seconds to wait for the sandbox to become ready.

        Returns
        -------
        Sandbox
            ``self``, to allow chaining.
        """
        if self._id is not None:
            raise SandboxError(
                "Sandbox is already running. Call .terminate() before calling .run() again."
            )
        if self._image is None:
            raise SandboxError("Sandbox has no image configured.")
        if self._pending_files:
            self._check_session_support()
        if self._pending_files and not wait:
            raise SandboxError(
                "Files added with fs.add_file() are uploaded once the sandbox is "
                "ready; call .run() with wait=True."
            )

        # A new run must never expose metadata from the previous sandbox.
        self._info = None
        self._terminated_id = None
        self._terminated = False
        client = self._client
        if client is None:
            client = SandboxClient.from_env(chalk_client=self._chalk_client)

        image = self._image
        if isinstance(image, Image):
            image = self._build_image(
                client,
                poll_interval=(
                    _DEFAULT_IMAGE_BUILD_POLL_INTERVAL
                    if poll_interval is None
                    else poll_interval
                ),
                timeout=timeout,
            )
        self._built_image_uri = image

        # A missing user-referenced volume fails run().
        connect = self._connect_client(client)
        self._volumes = [
            referenced_volume_mount(connect, mount)
            for mount in self._referenced_volumes
        ]
        # Upload the image's lazy local files (add_local_file / add_local_dir
        # with the default strategy="volume") and mount them alongside.
        lazy_files = (
            self._image.lazy_local_files if isinstance(self._image, Image) else set()
        )
        if lazy_files:
            assert isinstance(self._image, Image)
            self._volume_client = VolumeClient.from_connect(connect)
            self._volumes += self._volume_client.upload_lazy_files(
                self._image,
                volume_prefix="sandbox-files",
            )

        network_policy = copy.deepcopy(self._network_policy)
        for detector in self._resource_detectors:
            for host in detector.hosts:
                if network_policy is None:
                    network_policy = NetworkPolicy()
                network_policy.allowed_hosts.setdefault(host, [])
        policy_secrets: list[Secret] = []
        if network_policy is not None:
            for rules in network_policy.allowed_hosts.values():
                for rule in rules:
                    for transform in rule.transforms:
                        policy_secrets.extend(
                            secret
                            for secret in transform.headers_secrets.values()
                            if isinstance(secret, Secret)
                        )

        scope: SecretScope | None = None
        if any(s.is_lazy for s in (*self._secrets, *policy_secrets)):
            scope_name = self._name or f"sandbox-{uuid.uuid4().hex[:8]}"
            scope = SecretScope.sandbox(scope_name)

        resolved_secrets = self._secrets
        if any(s.is_lazy for s in self._secrets):
            resolved_secrets, _upserted = resolve_lazy_secrets(
                self._secrets, connect, scope=scope
            )
        resolved_credentials: list[tuple[Secret, str]] = []
        if network_policy is not None:
            for rules in network_policy.allowed_hosts.values():
                for rule in rules:
                    for transform in rule.transforms:
                        for placeholder, secret in list(
                            transform.headers_secrets.items()
                        ):
                            if not isinstance(secret, Secret):
                                continue
                            secret_name = next(
                                (
                                    name
                                    for source, name in resolved_credentials
                                    if source == secret
                                ),
                                None,
                            )
                            if secret_name is None:
                                references, _upserted = resolve_lazy_secrets(
                                    [secret], connect, scope=scope
                                )
                                resolved = references[0]
                                if resolved._secret_name is None:
                                    raise ValueError(
                                        "network policy credentials must reference "
                                        "a single Chalk secret"
                                    )
                                secret_name = resolved._secret_name
                                resolved_credentials.append((secret, secret_name))
                            transform.headers_secrets[placeholder] = secret_name
        # Bind the client before polling so a readiness failure can be cleaned up.
        self._client = client
        client._instantiate(
            self,
            image,
            secret_refs=resolved_secrets,
            network_policy=network_policy,
            wait=wait,
            poll_interval=poll_interval,
            timeout=timeout,
        )
        _set_sandbox_span_id(self._id)
        if self._pending_files:
            try:
                self.fs.upload_files(self._pending_files)
            except BaseException as error:
                # The caller may not hold a handle (e.g. client.create()), so
                # don't leave a sandbox running that it cannot clean up.
                sandbox_id = self._id
                try:
                    self.terminate()
                except Exception as cleanup_error:
                    error.add_note(
                        f"Terminating sandbox {sandbox_id} also failed: {cleanup_error}"
                    )
                raise
            self._pending_files.clear()

        return self

    def _require_client(self) -> Any:
        if self._client is None:
            if self._terminated_id is None:
                self._require_started()
            # Deserialized handles bind to the receiver, never the creator's token.
            self._client = SandboxClient.from_env()
        return self._client

    def _require_started(self) -> str:
        if self._terminated:
            raise SandboxTerminatedError(
                f"Sandbox {self._terminated_id} has terminated",
                sandbox_id=self._terminated_id,
                status="terminated",
            )
        if self._id is None:
            raise SandboxError("Sandbox is not running. Call .run() first.")
        return self._id

    def _check_session_support(self) -> None:
        from chalkcompute._containerspec import ComputeClass

        # The API server only opens exec/filesystem sessions on HOST sandboxes.
        # A handle attached by ID has no known class; the server enforces it.
        if self._compute_class == ComputeClass.K8S:
            raise SandboxError(
                "exec, fs, and git operations require a HOST compute class "
                "sandbox; this sandbox uses ComputeClass.K8S."
            )

    def _require_session(self) -> str:
        self._check_session_support()
        return self._require_started()

    @property
    def git(self) -> SandboxGit:
        """Access Git operations inside this running sandbox.

        Returns
        -------
        SandboxGit
            Helpers for cloning, staging, committing, branches, remotes, and
            repository-local configuration. Paths refer to the sandbox filesystem,
            relative to the image working directory or absolute. Custom images
            must include Git; the default sandbox image already includes it.

        Examples
        --------
        >>> sandbox.git.clone("https://github.com/octocat/Hello-World.git", "repo")
        >>> status = sandbox.git.status("repo")
        """
        return SandboxGit(self)

    @property
    def fs(self) -> SandboxFileSystem:
        """Transfer files to and from this running sandbox."""
        from chalkcompute._sandbox_fs import SandboxFileSystem

        return SandboxFileSystem(self)

    @_instrumented("chalkcompute.sandbox.exec")
    def exec(
        self,
        command: str,
        *args: str,
        timeout_secs: int | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        auto_reattach: bool = True,
    ) -> ExecResult:
        """Execute a command and wait for it to complete.

        Parameters
        ----------
        command
            Command binary or script to execute.
        *args
            Arguments to pass to the command.
        timeout_secs
            Optional timeout in seconds.
        workdir
            Optional working directory inside the sandbox.
        env
            Optional environment variables to set for the command.
        auto_reattach
            Reattach and replay buffered output after transient transport
            disconnects for HOST sandboxes. K8S commands use one-shot execution
            and cannot be reattached.

        Returns
        -------
        ExecResult
            Result with stdout/stderr and exit code.
        """
        validate_exec_command("Sandbox.exec", command, args)
        _set_sandbox_span_id(self._id)
        sandbox_id = self._require_started()
        validate_env(env)
        info = self.info
        if info is not None and info.compute_class == ComputeClass.K8S:
            client = self._require_client()
            request = process_pb.ExecCommandRequest(
                sandbox_id=sandbox_id,
                command=command,
                args=list(args),
                env_vars=_with_trace_env(env),
            )
            if workdir is not None:
                request.workdir = workdir
            if timeout_secs is not None:
                request.timeout = Duration(seconds=timeout_secs)
            try:
                response = client._process_stub.exec_command(
                    request, headers=client._headers
                )
            except ConnectRpcError as e:
                _handle_rpc_error(e, sandbox_id)
                raise
            return ExecResult(
                stdout=response.stdout,
                stderr=response.stderr,
                exit_code=response.exit_code,
            )
        process = self.exec_start(
            command,
            *args,
            timeout_secs=timeout_secs,
            workdir=workdir,
            env=env,
        )
        process.close_stdin()
        return process.wait(auto_reattach=auto_reattach)

    def exec_stream(
        self,
        command: str,
        *args: str,
        timeout_secs: int | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> Iterator[ExecEvent]:
        """Execute a command and stream events as they arrive.

        Parameters
        ----------
        command
            Command binary or script to execute.
        *args
            Arguments to pass to the command.
        timeout_secs
            Optional timeout in seconds.
        workdir
            Optional working directory inside the sandbox.
        env
            Optional environment variables to set for the command.

        Yields
        ------
        ExecEvent
            Events for process start, stdout/stderr output, process exit,
            and errors.
        """
        validate_exec_command("Sandbox.exec_stream", command, args)
        self._require_session()

        def events() -> Iterator[ExecEvent]:
            process = self.exec_start(
                command,
                *args,
                timeout_secs=timeout_secs,
                workdir=workdir,
                env=env,
            )
            process.close_stdin()
            yield from process.output()

        return events()

    def exec_start(
        self,
        command: str,
        *args: str,
        timeout_secs: int | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecProcess:
        """Start a command and return an ``ExecProcess`` handle for interactive use.

        The caller can write to stdin, send signals, and iterate output.

        Parameters
        ----------
        command
            Command binary or script to execute.
        *args
            Arguments to pass to the command.
        timeout_secs
            Optional timeout in seconds.
        workdir
            Optional working directory inside the sandbox.
        env
            Optional environment variables to set for the command.

        Returns
        -------
        ExecProcess
            Handle for interacting with the running process.
        """
        validate_exec_command("Sandbox.exec_start", command, args)
        sandbox_id = self._require_session()
        client = self._require_client()
        init = process_pb.NewProcess(
            sandbox_id=sandbox_id,
            command=command,
            args=list(args),
        )
        if workdir is not None:
            init.workdir = workdir
        validate_env(env)
        for k, v in _with_trace_env(env).items():
            init.env_vars[k] = v
        if timeout_secs is not None:
            init.timeout = Duration(seconds=timeout_secs)

        request_queue: queue.Queue[process_pb.OpenSessionRequest | None] = queue.Queue()
        # Send the init message first
        request_queue.put(
            process_pb.OpenSessionRequest(command=Oneof("new_process", init))
        )

        def request_iterator() -> Iterator[process_pb.OpenSessionRequest]:
            while True:
                req = request_queue.get()
                if req is None:
                    return
                yield req

        try:
            response_iterator = client._process_stub.open_session(
                request_iterator(), headers=client._headers
            )
        except ConnectRpcError as e:
            _handle_rpc_error(e, sandbox_id)
            raise

        return ExecProcess(
            _request_queue=request_queue,
            _response_iterator=response_iterator,
            _sandbox_id=sandbox_id,
            _client=client,
        )

    @_instrumented("chalkcompute.sandbox.execute_python")
    def execute_python(
        self,
        source: str,
        *,
        timeout_secs: int | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        capture_charts: bool = True,
        max_artifact_bytes: int | None = None,
    ) -> PythonExecution:
        """Run Python source in the sandbox with structured output capture.

        The server wraps ``source`` in a capture harness that injects a
        ``save_artifact(obj, *, name=None, kind=None, content_type=None)``
        helper into the namespace and, after the source finishes, inspects the
        namespace for plotly/altair figures bound to variables. Everything
        saved or captured is persisted to the Chalk artifact store
        server-side — the sandbox itself never receives credentials — and
        returned as :class:`Artifact` handles.

        Parameters
        ----------
        source
            Python source to execute. Bare final expressions do not print;
            charts are captured regardless of printing.
        timeout_secs
            Optional timeout in seconds for the python process.
        workdir
            Optional working directory inside the sandbox.
        env
            Optional environment variables for the process.
        capture_charts
            Inspect the namespace for plotly/altair figures after execution
            (default ``True``).
        max_artifact_bytes
            Byte budget across all artifacts from this execution; artifacts
            past it are reported in ``skipped_artifacts``.

        Returns
        -------
        PythonExecution
            Buffered stdout/stderr, exit status, and persisted artifacts.
        """
        _set_sandbox_span_id(self._id)
        client = self._require_client()
        sandbox_id = self._require_started()
        spec = runtime_pb.ExecutePythonSpec(
            sandbox_id=sandbox_id,
            source=source,
            capture_charts=capture_charts,
        )
        if timeout_secs is not None:
            spec.timeout_secs = timeout_secs
        if workdir is not None:
            spec.workdir = workdir
        validate_env(env)
        for k, v in _with_trace_env(env).items():
            spec.env[k] = v
        if max_artifact_bytes is not None:
            spec.max_artifact_bytes = max_artifact_bytes

        def request_iterator() -> Iterator[runtime_pb.ExecutePythonRequest]:
            yield runtime_pb.ExecutePythonRequest(message=Oneof("spec", spec))

        artifact_client = ArtifactClient(
            client._address,
            use_tls=client._use_tls,
            metadata=client._metadata,
        )

        execution_id = ""
        stdout: list[bytes] = []
        stderr: list[bytes] = []
        artifacts: list[Artifact] = []
        exit_code = -1
        outcome = "failed"
        error_message = ""
        skipped: list[PythonSkippedArtifact] = []
        try:
            for resp in client._runtime_stub.execute_python(
                request_iterator(), headers=client._headers
            ):
                if resp.message is None:
                    continue
                which = resp.message.field
                message = resp.message.value
                if which == "started":
                    execution_id = message.execution_id
                elif which == "output":
                    if message.stream == runtime_pb.PythonOutput.Stream.STDERR:
                        stderr.append(message.data)
                    else:
                        stdout.append(message.data)
                elif which == "artifact":
                    artifacts.append(_artifact_from_proto(message, artifact_client))
                elif which == "completed":
                    completed = message
                    exit_code = completed.exit_code
                    outcome = _PYTHON_OUTCOME_NAMES.get(completed.outcome, "failed")
                    error_message = completed.error_message
                    skipped = [
                        PythonSkippedArtifact(
                            name=s.name, reason=s.reason, byte_size=s.byte_size
                        )
                        for s in completed.skipped_artifacts
                    ]
        except ConnectRpcError as e:
            _handle_rpc_error(e, sandbox_id)
            raise

        return PythonExecution(
            execution_id=execution_id,
            stdout=b"".join(stdout),
            stderr=b"".join(stderr),
            exit_code=exit_code,
            outcome=outcome,
            error_message=error_message,
            artifacts=artifacts,
            skipped_artifacts=skipped,
        )

    @_instrumented("chalkcompute.sandbox.snapshot")
    def snapshot(self) -> SandboxSnapshot:
        """Capture sandbox state and return a snapshot ready to restore.

        Wait until capture and durable publication complete. Individual requests
        use short deadlines and retry transient failures internally.
        """
        client = self._require_client()
        sandbox_id = self._require_started()
        return client._snapshot(sandbox_id)._wait()

    @_instrumented("chalkcompute.sandbox.refresh_credentials")
    def refresh_credentials(self, *, timeout: float = 60.0) -> None:
        """Refresh proxy credentials from the current scoped secret values.

        Poll until Envoy activates the update. Raise :class:`SandboxError` if
        the update fails or is superseded, or :class:`TimeoutError` if ``timeout``
        seconds elapse. A timeout does not cancel the submitted refresh.
        Already-open connections may continue using the previous credentials.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number")
        client = self._require_client()
        sandbox_id = self._require_started()
        deadline = time.monotonic() + timeout
        try:
            response = client._stub.refresh_sandbox_credentials(
                pb.RefreshSandboxCredentialsRequest(id=sandbox_id),
                headers=client._headers,
                timeout_ms=max(
                    1,
                    math.ceil(
                        min(timeout, _CREDENTIAL_REFRESH_RPC_TIMEOUT_SECONDS) * 1000
                    ),
                ),
            )
        except ConnectRpcError as exc:
            _handle_rpc_error(exc, sandbox_id)
            raise
        revision = response.revision
        if not revision:
            raise SandboxError(
                f"Credential refresh returned no revision for sandbox {sandbox_id}"
            )
        client._wait_for_credential_refresh(sandbox_id, revision, deadline=deadline)

    @_instrumented("chalkcompute.sandbox.suspend")
    def suspend(self) -> None:
        """Suspend this sandbox while preserving its identity for later restore."""
        client = self._require_client()
        sandbox_id = self._require_started()
        snapshot = client._snapshot(sandbox_id, leave_running=False)._wait()
        if self.refresh().status != "suspended":
            raise SandboxSnapshotError(
                f"Snapshot completed but sandbox {sandbox_id} is not suspended",
                snapshot_id=snapshot.id,
            )

    @_instrumented("chalkcompute.sandbox.restore")
    def restore(self) -> None:
        """Restore this suspended sandbox in place, preserving its identity."""
        client = self._require_client()
        sandbox_id = self._require_started()
        deadline = time.monotonic() + _RESUME_CONFLICT_RETRY_TIMEOUT_SECONDS
        retry_delay = _RESUME_CONFLICT_RETRY_INITIAL_DELAY_SECONDS
        while True:
            try:
                with _translate_quota_error(_SandboxQuotaExceededError):
                    client._stub.resume_sandbox(
                        pb.ResumeSandboxRequest(id=sandbox_id),
                        headers=client._headers,
                    )
                break
            except QuotaExceededError:
                raise
            except ConnectRpcError as e:
                if not _is_retryable_resume_conflict(e):
                    _handle_rpc_error(e, sandbox_id)
                    raise

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _handle_rpc_error(e, sandbox_id)
                    raise
                time.sleep(min(retry_delay, remaining))
                retry_delay = min(
                    retry_delay * 2,
                    _RESUME_CONFLICT_RETRY_MAX_DELAY_SECONDS,
                )
        self.refresh()

    @_instrumented("chalkcompute.sandbox.terminate")
    def terminate(
        self,
        grace_period_seconds: int | None = None,
        *,
        volume_commit_policy: VolumeCommitPolicy | None = None,
    ) -> None:
        """Terminate this sandbox.

        Metadata remains available through :attr:`info` and :meth:`refresh`.
        Termination does not fetch metadata or require read permission.

        Parameters
        ----------
        grace_period_seconds
            Optional grace period to allow running processes to shut down.
        volume_commit_policy
            By default, publish pending writes after sandbox processes exit. Use
            :attr:`VolumeCommitPolicy.ABANDON` to interrupt outstanding managed-host
            publication, including after an earlier termination. Buffered writes may be lost.
        """
        _set_sandbox_span_id(self._id)
        policy = {
            None: pb.VolumeCommitPolicy.UNSPECIFIED,
            VolumeCommitPolicy.ABANDON: pb.VolumeCommitPolicy.ABANDON,
        }[volume_commit_policy]
        if self._terminated and policy != pb.VolumeCommitPolicy.ABANDON:
            return
        client = self._require_client()
        sandbox_id = self._terminated_id or self._require_started()
        req = pb.TerminateSandboxRequest(
            id=sandbox_id,
            volume_commit_policy=policy,
            grace_period=Duration(seconds=grace_period_seconds)
            if grace_period_seconds is not None
            else None,
        )
        try:
            client._stub.terminate_sandbox(req, headers=client._headers)
        except ConnectRpcError as e:
            _handle_rpc_error(e, sandbox_id)
            raise
        self._terminated = True
        self._terminated_id = sandbox_id
        self._info = None
        if self._image is not None:
            self._id = None
        if any(mount.type == VolumeMountType.CHALKFS for mount in self._volumes):
            volume_client = self._volume_client or VolumeClient.from_connect(
                self._connect_client(client)
            )
            cleanup_owned_volumes(
                volume_client, self._volumes, self._referenced_volumes
            )
        self._volumes = []
        self._volume_client = None

    def _connect_client(self, client: SandboxClient) -> ConnectClient:
        """Return the authenticated Connect client backing ``client``."""
        return getattr(client, "_connect", None) or ConnectClient(
            chalk_client=self._chalk_client
        )

    def _build_image(
        self,
        client: SandboxClient,
        *,
        poll_interval: float,
        timeout: float,
    ) -> str:
        """Build the configured image and return the resulting image URI."""
        assert isinstance(self._image, Image)
        connect = self._connect_client(client)
        try:
            return build_image(
                connect,
                self._image,
                poll_interval=poll_interval,
                timeout=timeout,
            )
        except ConnectError as e:
            raise SandboxBuildError(str(e)) from e


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


_SandboxInfoList = list[SandboxInfo]
_SandboxSnapshotList = list[SandboxSnapshot]
# Defined before SandboxClient, which has a ``.list()`` method that would
# otherwise shadow the builtin ``list`` in class-scope name resolution.
_StrList = list[str]
_SandboxReadinessResultList = list[SandboxReadinessResult]


def _echoes_oidc_token_files(sandbox_info: Any, expected: int) -> bool:
    """Whether the server's view of the sandbox includes the declared token files."""
    spec = getattr(sandbox_info, "spec", None)
    identity = None if spec is None else spec.chalk_workload_identity
    return identity is not None and len(identity.oidc_token_files) >= expected


class SandboxClient:
    """Client for the Sandbox service."""

    def __init__(
        self,
        target: str = "localhost:50051",
        *,
        credentials: object | None = None,
        use_tls: bool | None = None,
        metadata: _GrpcMetadata | None = None,
        _connect: ConnectClient | None = None,
    ) -> None:
        """Initialize the RPC client.

        Parameters
        ----------
        target
            RPC server address (e.g. ``"localhost:50051"`` or
            ``"https://sandbox.example.com"``).
        credentials
            Backward-compatible TLS signal. The object is not inspected; prefer
            ``use_tls`` for new code.
        use_tls
            Whether to use HTTPS for the ConnectRPC transport. When omitted,
            this remains compatible with the old behavior: passing any
            ``credentials`` object enables TLS.
        metadata
            Optional default metadata to send with every RPC call.
        """
        self._target = target
        self._static_metadata = metadata
        self._connect = _connect
        self._use_tls = credentials is not None if use_tls is None else use_tls
        self._address = rpc_address_from_target(target, use_tls=self._use_tls)
        interceptors = rpc_interceptors()
        self._stub = pb_connect.SandboxServiceClientSync(
            self._address,
            protocol=ProtocolType.GRPC,
            interceptors=interceptors,
            http_client=SYNC_HTTP_CLIENT,
            read_max_bytes=RPC_READ_MAX_BYTES,
        )
        self._snapshot_stub = snapshot_connect.SandboxSnapshotServiceClientSync(
            self._address,
            protocol=ProtocolType.GRPC,
            interceptors=interceptors,
            http_client=SYNC_HTTP_CLIENT,
            read_max_bytes=RPC_READ_MAX_BYTES,
        )
        self._process_stub = ExecProcessClient(
            self._address,
            protocol=ProtocolType.GRPC,
            interceptors=interceptors,
            http_client=SYNC_HTTP_CLIENT,
            read_max_bytes=RPC_READ_MAX_BYTES,
        )
        self._runtime_stub = runtime_connect.SandboxRuntimeServiceClientSync(
            self._address,
            protocol=ProtocolType.GRPC,
            interceptors=interceptors,
            http_client=SYNC_HTTP_CLIENT,
            read_max_bytes=RPC_READ_MAX_BYTES,
        )
        self._filesystem_stub = filesystem_connect.SandboxFilesystemServiceClientSync(
            self._address,
            protocol=ProtocolType.GRPC,
            interceptors=interceptors,
            http_client=SYNC_HTTP_CLIENT,
            read_max_bytes=RPC_READ_MAX_BYTES,
        )

    @classmethod
    def from_env(
        cls,
        *,
        chalk_client: Any | None = None,
    ) -> SandboxClient:
        """Create a ``SandboxClient`` from ambient Chalk credentials."""

        connect = ConnectClient(chalk_client=chalk_client)
        connect._ensure_auth()

        host, use_tls = grpc_target_from_url(connect._api_server or "")

        return cls(
            host,
            use_tls=use_tls,
            metadata=connect._rpc_metadata(),
            _connect=(
                connect
                if getattr(connect, "_uses_web_identity_token", lambda: False)() is True
                else None
            ),
        )

    @property
    def _metadata(self) -> _GrpcMetadata | None:
        if self._connect is not None:
            return self._connect._rpc_metadata()
        return self._static_metadata

    @_metadata.setter
    def _metadata(self, value: _GrpcMetadata | None) -> None:
        self._static_metadata = value

    @property
    def _headers(self) -> dict[str, str]:
        return dict(self._metadata or [])

    def __enter__(self) -> SandboxClient:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP clients."""
        for stub in (
            self._stub,
            self._snapshot_stub,
            self._process_stub,
            self._runtime_stub,
            self._filesystem_stub,
        ):
            close = getattr(stub, "close", None)
            if close is not None:
                close()

    def create(
        self,
        image: str | Image | None = None,
        *,
        name: str | None = None,
        cpu: str | None = None,
        memory: str | None = None,
        gpu: str | None = None,
        env: Mapping[str, str | Secret] | None = None,
        secrets: _SecretList | None = None,
        volumes: _VolumeList | None = None,
        port: int | None = None,
        authenticated: bool | None = None,
        entrypoint: _StrList | None = None,
        lifetime: str | None = None,
        security_policy: ContainerSecurityPolicy | None = None,
        network_policy: NetworkPolicy | None = None,
        compute_class: ComputeClass | None = None,
        runtime: Runtime | None = None,
        execution_target: ExecutionBackend | None = None,
        resource_detectors: Sequence[ResourceDetector] | None = None,
        host_pool_id: str | None = None,
        tags: dict[str, str] | None = None,
        restart_policy: RestartPolicy | None = None,
        chalk_identity: bool | ChalkIdentity | None = None,
        group_limits: SandboxGroupLimits | None = None,
        managed_ssh: Mapping[str, SSHDest] | Sequence[SSHDest] | None = None,
        tracing: TracingPolicyConfig | None = None,
        trace_syscalls: Sequence[str] = (),
        wait: bool = True,
        poll_interval: float | None = None,
        timeout: float = 600.0,
    ) -> Sandbox:
        """Construct and run a sandbox in one call.

        If ``image`` is an ``Image`` spec, this method builds it first and sends
        the resulting image URI to the sandbox service. If ``wait`` is ``True``
        (the default), this method calls ``WatchSandboxReadiness`` until the sandbox
        reaches "ready" (or "error").

        Parameters
        ----------
        image
            Container image to use — either a string reference
            (e.g. ``"ubuntu:latest"``) or a declarative ``Image`` builder.
            If omitted, uses :meth:`Image.sandbox`.
        name
            Optional name for the sandbox.
        cpu
            Optional CPU limit (e.g. ``"1"``, ``"500m"``).
        memory
            Optional memory limit (e.g. ``"512Mi"``, ``"1Gi"``).
        env
            Environment variables as strings or single-value Secret references.
            The mapping key sets the injected name.
        volumes
            Optional ``Volume`` handles, ``VolumeMount`` specifications, or
            ``(name_or_volume, mount_path)`` pairs to mount into the sandbox.
            Volume handles preserve their selected ref or pinned version.
        port
            Optional published port.
        authenticated
            Require a Chalk JWT on the published port when True. False disables
            gateway authentication. Omit to use the server default.
        entrypoint
            Optional command to run as the sandbox container's main process.
        network_policy
            Optional network egress policy. Reuses the same ``NetworkPolicy``
            type accepted by containers.
        resource_detectors
            Optional :class:`ResourceDetector` values. Each detector inspects
            egress traffic to the hosts it recognizes and records resources the
            sandbox creates, such as GitHub pull requests, against the sandbox.
            The hosts a detector recognizes (for example ``api.github.com``)
            are implicitly added to the sandbox's network policy.
        host_pool_id
            Optional host pool ID to restrict placement of host compute class sandboxes.
            Unstable; subject to change.
        restart_policy
            Optional restart behavior. Use ``RestartPolicy.NEVER`` or
            ``RestartPolicy.ALWAYS``.
        chalk_identity
            Whether to give the sandbox a platform-managed Chalk identity.
            The identity is exposed inside the sandbox through the standard
            ``CHALK_WEB_IDENTITY_TOKEN_FILE`` environment variable.
            When omitted, enables creator identity unless ``CHALK_REMOTE_FUNCTION``
            is set to a nonempty value. Set ``True`` to explicitly enable creator
            identity or ``False`` to disable managed Chalk identity. Pass
            ``ChalkIdentity(mode="sandbox")`` for credentials that identify
            the sandbox itself, which :class:`OIDCTokenFile` requires.
        group_limits
            Root sandbox group limits. Requires
            ``ChalkIdentity(mode="sandbox")``.
        managed_ssh
            Optional SSH destinations, as a list of :class:`SSHDest` or a
            mapping of aliases to them. See :class:`Sandbox`.
        tracing
            ``True`` traces every request inside the sandbox, a
            :class:`~chalkcompute.TracingPolicy` sets the root sample rate,
            ``False`` turns tracing off. See :class:`Sandbox`.
        trace_syscalls
            Exact names of Linux syscalls to trace. An empty sequence disables
            syscall tracing.
        wait
            If ``True``, wait until the sandbox is ready (default ``True``).
        poll_interval
            Used only when the server does not implement the readiness RPC.
            Initial delay between readiness polls. When omitted, polling starts
            at 25ms and backs off by 50% to 250ms.
        timeout
            Maximum seconds to wait for the sandbox to become ready
            (default 600).

        Returns
        -------
        Sandbox
            A sandbox handle.
        """
        return self.run(
            Sandbox(
                image=image,
                name=name,
                cpu=cpu,
                memory=memory,
                gpu=gpu,
                env=env,
                secrets=secrets,
                volumes=volumes,
                port=port,
                authenticated=authenticated,
                entrypoint=entrypoint,
                lifetime=lifetime,
                security_policy=security_policy,
                network_policy=network_policy,
                compute_class=compute_class,
                runtime=runtime,
                execution_target=execution_target,
                resource_detectors=resource_detectors,
                host_pool_id=host_pool_id,
                tags=tags,
                restart_policy=restart_policy,
                chalk_identity=chalk_identity,
                group_limits=group_limits,
                managed_ssh=managed_ssh,
                tracing=tracing,
                trace_syscalls=trace_syscalls,
            ),
            wait=wait,
            poll_interval=poll_interval,
            timeout=timeout,
        )

    def run(
        self,
        sandbox: Sandbox,
        *,
        wait: bool = True,
        poll_interval: float | None = None,
        timeout: float = 600.0,
    ) -> Sandbox:
        """Create a configured sandbox using this client.

        Parameters
        ----------
        sandbox
            A configured sandbox that has not been run.
        wait
            If ``True``, wait until the sandbox is ready (default ``True``).
        poll_interval
            Used only when the server does not implement the readiness RPC.
            Initial delay between readiness polls. When omitted, polling starts
            at 25ms and backs off by 50% to 250ms.
        timeout
            Maximum seconds to wait for the sandbox to become ready.

        Returns
        -------
        Sandbox
            The created sandbox.
        """
        if sandbox._id is not None:
            raise SandboxError(
                "Sandbox is already running. Call .terminate() before calling .run() again."
            )
        sandbox._client = self
        return sandbox.run(wait=wait, poll_interval=poll_interval, timeout=timeout)

    @_instrumented("chalkcompute.sandbox.create")
    def _instantiate(
        self,
        sandbox: Sandbox,
        image: str,
        *,
        secret_refs: Sequence[Secret],
        network_policy: NetworkPolicy | None,
        wait: bool,
        poll_interval: float | None,
        timeout: float,
    ) -> None:
        if wait and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be greater than zero")
        spec = ContainerSpec(
            image=image,
            image_name=selected_image_name(sandbox._image),
            name=sandbox._name,
            entrypoint=(
                sandbox._entrypoint
                if sandbox._entrypoint is not None
                else ["sleep", "infinity"]
            ),
            cpu=sandbox._cpu,
            memory=sandbox._memory,
            gpu=sandbox._gpu,
            env=sandbox._env,
            volumes=sandbox._volumes,
            secret_refs=secret_refs,
            port=sandbox._port,
            authentication=authentication_to_proto(sandbox._authenticated),
            lifetime=sandbox._lifetime,
            security_policy=sandbox._security_policy,
            network_policy=network_policy,
            compute_class=sandbox._compute_class,
            runtime=sandbox._runtime,
            execution_target=sandbox._execution_target,
            resource_detectors=sandbox._resource_detectors,
            host_pool_id=sandbox._host_pool_id,
            tags=sandbox._tags,
            restart_policy=sandbox._restart_policy,
            chalk_identity=sandbox._chalk_identity,
            group_limits=sandbox._group_limits,
            oidc_token_files=sandbox._oidc_token_files,
            allow_sandbox_identity=True,
            managed_ssh=sandbox._managed_ssh,
            trace_syscalls=sandbox._trace_syscalls,
        ).to_proto()

        with _translate_quota_error(_SandboxQuotaExceededError):
            resp = self._stub.create_sandbox(
                pb.CreateSandboxRequest(source=Oneof("spec", spec)),
                headers=self._headers,
            )
        if resp.sandbox is None:
            raise SandboxCreationError("CreateSandbox returned no sandbox")
        # Bind the id before polling so a failed poll still leaves the caller a
        # usable handle (e.g. to call .terminate()) instead of an orphaned sandbox.
        sandbox._id = resp.sandbox.id
        _set_sandbox_span_id(resp.sandbox.id)
        if sandbox._oidc_token_files and not _echoes_oidc_token_files(
            resp.sandbox, len(sandbox._oidc_token_files)
        ):
            # A server that predates OIDC token files drops the field and starts a
            # sandbox whose env var points nowhere. Fail loudly instead.
            try:
                self._stub.terminate_sandbox(
                    pb.TerminateSandboxRequest(id=resp.sandbox.id),
                    headers=self._headers,
                )
            except ConnectRpcError as e:
                if e.code not in (Code.NOT_FOUND, Code.FAILED_PRECONDITION):
                    # Cleanup didn't actually succeed, so keep the handle
                    # bound: the caller can still retry .terminate().
                    raise SandboxCreationError(
                        "The Chalk server does not support OIDCTokenFile, and "
                        f"terminating sandbox {resp.sandbox.id} also failed: "
                        f"{rpc_error_message(e)}. The sandbox may still be "
                        "running; call .terminate() to retry."
                    ) from e
            # Terminated above (or already gone), so the handle shouldn't
            # claim to be running.
            sandbox._id = None
            sandbox._info = None
            raise SandboxCreationError(
                "The Chalk server does not support OIDCTokenFile; the sandbox was "
                "terminated. Upgrade the Chalk deployment or remove the OIDCTokenFile "
                "values from env."
            )
        info = _pb_to_sandbox_info(resp.sandbox)

        if wait and info.status == "pending":
            deadline = time.monotonic() + timeout
            result = self._wait_until_ready_one(
                info.id, timeout=timeout, poll_interval=poll_interval
            )
            info = replace(
                info, status=result.status, status_message=result.status_message
            )
            if info.status not in ("running", "succeeded"):
                # Read the full terminal record when possible so create() keeps
                # exposing diagnostics that are not part of the readiness result.
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _sandbox_creation_error(info)
                try:
                    terminal = self._stub.get_sandbox(
                        pb.GetSandboxRequest(id=info.id),
                        headers=self._headers,
                        timeout_ms=max(1, math.ceil(remaining * 1000)),
                    )
                except ConnectRpcError:
                    pass
                else:
                    if terminal.sandbox is not None:
                        detail = _pb_to_sandbox_info(terminal.sandbox)
                        if detail.status == info.status:
                            info = detail
                raise _sandbox_creation_error(info)
        elif wait and info.status in ("failed", "error", "unknown", "terminated"):
            # The server already reached a terminal, non-running state, so
            # the handle shouldn't claim to be running either.
            sandbox._id = None
            sandbox._info = None
            raise _sandbox_creation_error(info)

        # info.id is already sandbox._id, bound above before polling.
        sandbox._info = info

    def wait_until_ready(
        self,
        ids: Iterable[str],
        *,
        timeout: float = 300.0,
    ) -> _SandboxReadinessResultList:
        """Wait for one batch of at most 1,000 sandbox IDs."""
        requested = list(ids)
        if not requested:
            raise ValueError("at least one sandbox id is required")
        if len(requested) > 1000:
            raise ValueError("at most 1000 sandbox ids are allowed")
        if len(set(requested)) != len(requested):
            raise ValueError("sandbox ids must be unique")
        if any(not sandbox_id for sandbox_id in requested):
            raise ValueError("sandbox ids must not be empty")
        return self._wait_until_ready_batch(
            requested, timeout=timeout, poll_interval=0.5
        )

    def _wait_until_ready_batch(
        self,
        requested: _StrList,
        *,
        timeout: float,
        poll_interval: float | None,
    ) -> _SandboxReadinessResultList:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be greater than zero")

        deadline = time.monotonic() + timeout
        remaining = timeout
        pending = dict.fromkeys(requested)
        outcomes: dict[str, SandboxReadinessResult] = {}
        while pending:
            # A server watch lasts at most ten minutes. Larger caller budgets span watches.
            window = min(remaining, 600.0)
            try:
                stream = self._stub.watch_sandbox_readiness(
                    pb.WatchSandboxReadinessRequest(
                        ids=list(pending),
                        timeout=Duration(
                            seconds=int(window), nanos=int((window % 1) * 1_000_000_000)
                        ),
                    ),
                    headers=self._headers,
                    timeout_ms=max(1, math.ceil(window * 1000)),
                )
                for message in stream:
                    for result in message.results:
                        if result.id not in pending:
                            raise SandboxError(
                                "unexpected or duplicate sandbox id in readiness stream"
                            )
                        del pending[result.id]
                        outcomes[result.id] = SandboxReadinessResult(
                            id=result.id,
                            status=result.status.name.lower(),
                            status_message=result.status_message
                            if result.has_field("status_message")
                            else None,
                        )
                if pending:
                    raise SandboxError(
                        "readiness stream ended before every sandbox resolved"
                    )
            except ConnectRpcError as error:
                if error.code == Code.UNIMPLEMENTED:
                    for sandbox_id in pending:
                        budget = deadline - time.monotonic()
                        if budget <= 0:
                            raise SandboxError(
                                "Timed out waiting for sandbox readiness"
                            ) from error
                        try:
                            info = self._poll_until_ready(
                                sandbox_id, timeout=budget, poll_interval=poll_interval
                            )
                        except SandboxStatusError as exc:
                            if exc.status is None:
                                raise
                            outcomes[sandbox_id] = SandboxReadinessResult(
                                sandbox_id, exc.status, exc.status_message
                            )
                        else:
                            outcomes[sandbox_id] = SandboxReadinessResult(
                                sandbox_id, info.status, info.status_message
                            )
                    break
                if error.code != Code.DEADLINE_EXCEEDED or remaining <= window:
                    _handle_readiness_rpc_error(error, requested)
                    raise
                previous = remaining
                remaining = deadline - time.monotonic()
                if previous - remaining < window:
                    _handle_readiness_rpc_error(error, requested)
                    raise
                if remaining <= 0:
                    _handle_readiness_rpc_error(error, requested)
                    raise

        return [outcomes[sandbox_id] for sandbox_id in requested]

    def _poll_until_ready(
        self,
        sandbox_id: str,
        *,
        poll_interval: float | None,
        timeout: float,
    ) -> SandboxInfo:
        """Poll GetSandbox for compatibility with servers without the readiness RPC."""
        deadline = time.monotonic() + timeout
        use_default_backoff = poll_interval is None
        if poll_interval is None:
            poll_interval = _DEFAULT_READINESS_POLL_INTERVAL
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                resp = self._stub.get_sandbox(
                    pb.GetSandboxRequest(id=sandbox_id),
                    headers=self._headers,
                    timeout_ms=max(1, math.ceil(remaining * 1000)),
                )
            except ConnectRpcError as e:
                _handle_rpc_error(e, sandbox_id)
                raise SandboxError(
                    f"Sandbox {sandbox_id} was created and is still running, but "
                    f"checking its readiness failed: {rpc_error_message(e)}"
                ) from e
            if resp.sandbox is None:
                raise SandboxCreationError("GetSandbox returned no sandbox")
            info = _pb_to_sandbox_info(resp.sandbox)
            if info.status in ("running", "succeeded", "suspended"):
                return info
            if info.status in ("failed", "error", "unknown", "terminated"):
                raise _sandbox_creation_error(info)
            time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
            if use_default_backoff:
                poll_interval = min(
                    poll_interval + poll_interval / 2,
                    _MAX_READINESS_POLL_INTERVAL,
                )
        raise SandboxError(
            f"Timed out after {timeout}s waiting for sandbox {sandbox_id} to become ready"
        )

    def _wait_until_ready_one(
        self,
        sandbox_id: str,
        *,
        timeout: float,
        poll_interval: float | None = None,
    ) -> SandboxReadinessResult:
        """Adapt the object-oriented single-sandbox API to the batch RPC."""
        return self._wait_until_ready_batch(
            [sandbox_id], timeout=timeout, poll_interval=poll_interval
        )[0]

    def get(self, id: str) -> Sandbox:
        """Get a sandbox handle by ID.

        Does not validate the sandbox exists until you call a method on it.

        Parameters
        ----------
        id
            Sandbox identifier.

        Returns
        -------
        Sandbox
            A sandbox handle.
        """
        return Sandbox(client=self, sandbox_id=id)

    def list(self, *, limit: int | None = None) -> _SandboxInfoList:
        """List sandboxes, fetching pages until exhausted or ``limit`` is reached.

        Parameters
        ----------
        limit
            Maximum number of results. ``None`` fetches all pages; zero returns
            an empty list without making a request. Must be nonnegative.

        Returns
        -------
        list of SandboxInfo
            One entry per sandbox.

        Raises
        ------
        SandboxError
            The service repeats a pagination cursor before reaching the limit.
        """
        if limit is not None and limit < 0:
            raise ValueError("limit must be >= 0 or None")
        sandboxes: _SandboxInfoList = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while limit is None or len(sandboxes) < limit:
            remaining = None if limit is None else limit - len(sandboxes)
            resp = self._stub.list_sandboxes(
                pb.ListSandboxesRequest(
                    cursor=cursor,
                    limit=None if remaining is None else min(100, remaining),
                ),
                headers=self._headers,
            )
            sandboxes.extend(_pb_to_sandbox_info(s) for s in resp.sandboxes[:remaining])
            if limit is not None and len(sandboxes) >= limit:
                return sandboxes
            cursor = resp.next_cursor or None
            if cursor is None:
                return sandboxes
            if cursor in seen_cursors:
                raise SandboxError(
                    "ListSandboxes returned a repeated pagination cursor"
                )
            seen_cursors.add(cursor)
        return sandboxes

    def _wait_for_credential_refresh(
        self, sandbox_id: str, revision: str, *, deadline: float
    ) -> None:
        """Poll the submitted revision through bounded, retryable status reads."""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out refreshing credentials for sandbox {sandbox_id} (revision {revision}); refresh may still complete"
                )
            try:
                status = self._stub.get_sandbox_credential_refresh_status(
                    pb.GetSandboxCredentialRefreshStatusRequest(
                        id=sandbox_id, revision=revision
                    ),
                    headers=self._headers,
                    timeout_ms=max(
                        1,
                        math.ceil(
                            min(remaining, _CREDENTIAL_REFRESH_RPC_TIMEOUT_SECONDS)
                            * 1000
                        ),
                    ),
                )
            except ConnectRpcError as exc:
                if exc.code not in (Code.UNAVAILABLE, Code.DEADLINE_EXCEEDED):
                    _handle_rpc_error(exc, sandbox_id)
                    raise
            except (TimeoutError, *HTTP_TRANSPORT_ERRORS):
                pass
            else:
                if status.state == pb.CredentialRefreshState.ACTIVE:
                    return
                if status.state != pb.CredentialRefreshState.PENDING:
                    detail = f": {status.error_message}" if status.error_message else ""
                    state = status.state.name.lower().removeprefix(
                        "credential_refresh_state_"
                    )
                    raise SandboxError(
                        f"Credential refresh {revision} for sandbox {sandbox_id} is {state}{detail}"
                    )
            time.sleep(
                min(
                    _CREDENTIAL_REFRESH_POLL_INTERVAL_SECONDS,
                    max(0.0, deadline - time.monotonic()),
                )
            )

    def _snapshot(
        self, sandbox_id: str, *, leave_running: bool | None = None
    ) -> SandboxSnapshot:
        # Build once: transport retries reuse this exact key and request. A lost
        # acknowledgement must never turn into a distinct GPU checkpoint.
        request = snapshot_pb.StartSandboxSnapshotRequest(
            sandbox_id=sandbox_id,
            idempotency_key=str(uuid.uuid4()),
            leave_running=leave_running,
        )
        while True:
            try:
                response = self._snapshot_stub.start_sandbox_snapshot(
                    request,
                    headers=self._headers,
                    timeout_ms=math.ceil(_SNAPSHOT_RPC_TIMEOUT_SECONDS * 1000),
                )
                break
            except ConnectRpcError as exc:
                if exc.code not in (Code.UNAVAILABLE, Code.DEADLINE_EXCEEDED):
                    raise SandboxSnapshotError(
                        f"Snapshot submission failed for sandbox {sandbox_id}: {exc.message}",
                        code=exc.code,
                    ) from exc
            except (TimeoutError, *HTTP_TRANSPORT_ERRORS):
                pass
            time.sleep(_SNAPSHOT_POLL_INTERVAL_SECONDS)
        if response.snapshot is None:
            raise SandboxSnapshotError(
                f"Snapshot submission returned no snapshot for sandbox {sandbox_id}",
            )
        return _pb_to_sandbox_snapshot(response.snapshot, client=self)

    @_instrumented("chalkcompute.sandbox.get_snapshot")
    def get_snapshot(
        self, snapshot_id: str, *, timeout: float = _SNAPSHOT_RPC_TIMEOUT_SECONDS
    ) -> SandboxSnapshot:
        """Get a snapshot handle by ID through a bounded status request."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and greater than zero")
        try:
            response = self._snapshot_stub.get_sandbox_snapshot(
                snapshot_pb.GetSandboxSnapshotRequest(snapshot_id=snapshot_id),
                headers=self._headers,
                timeout_ms=max(1, math.ceil(timeout * 1000)),
            )
        except ConnectRpcError as exc:
            if exc.code not in (Code.UNAVAILABLE, Code.DEADLINE_EXCEEDED):
                _handle_rpc_error(exc, snapshot_id)
            raise SandboxSnapshotError(
                exc.message, snapshot_id=snapshot_id, code=exc.code
            ) from exc
        except (TimeoutError, *HTTP_TRANSPORT_ERRORS) as exc:
            raise SandboxSnapshotError(
                "Snapshot status request failed",
                snapshot_id=snapshot_id,
                code=Code.UNAVAILABLE,
            ) from exc
        if response.snapshot is None:
            raise SandboxSnapshotError(
                f"GetSandboxSnapshot returned no snapshot for ID {snapshot_id}"
            )
        return _pb_to_sandbox_snapshot(response.snapshot, client=self)

    @_instrumented("chalkcompute.sandbox.list_snapshots")
    def list_snapshots(self, sandbox_id: str) -> _SandboxSnapshotList:
        """List every snapshot captured from ``sandbox_id``."""
        if not sandbox_id:
            raise ValueError("sandbox_id must be a non-empty string")

        snapshots: list[SandboxSnapshot] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            try:
                response = self._snapshot_stub.list_sandbox_snapshots(
                    snapshot_pb.ListSandboxSnapshotsRequest(
                        filters=snapshot_pb.ListSandboxSnapshotsFilters(
                            sandbox_ids=[sandbox_id]
                        ),
                        cursor=cursor,
                        limit=100,
                    ),
                    headers=self._headers,
                )
            except ConnectRpcError as e:
                _handle_rpc_error(e, sandbox_id)
                raise

            snapshots.extend(
                _pb_to_sandbox_snapshot(snapshot, client=self)
                for snapshot in response.snapshots
            )
            next_cursor = response.next_cursor
            if not next_cursor:
                return snapshots
            if next_cursor in seen_cursors:
                raise SandboxError(
                    f"ListSandboxSnapshots repeated cursor {next_cursor!r}"
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    @_instrumented("chalkcompute.sandbox.delete_snapshot")
    def delete_snapshot(self, snapshot_id: str) -> None:
        """Delete a saved snapshot by ID."""
        if not snapshot_id:
            raise ValueError("snapshot_id must be a non-empty string")
        try:
            self._snapshot_stub.delete_sandbox_snapshot(
                snapshot_pb.DeleteSandboxSnapshotRequest(snapshot_id=snapshot_id),
                headers=self._headers,
            )
        except ConnectRpcError as e:
            _handle_rpc_error(e, snapshot_id)
            raise

    def _restore_snapshot(
        self,
        snapshot_id: str,
        *,
        deadline: float,
    ) -> Sandbox:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SandboxSnapshotTimeoutError(
                f"Timed out before restoring snapshot {snapshot_id}",
                snapshot_id=snapshot_id,
            )
        sandbox = Sandbox(sandbox_client=self)
        try:
            with _translate_quota_error(_SandboxQuotaExceededError):
                response = self._stub.create_sandbox(
                    pb.CreateSandboxRequest(source=Oneof("snapshot_id", snapshot_id)),
                    headers=self._headers,
                    timeout_ms=max(
                        1,
                        math.ceil(min(_SNAPSHOT_RPC_TIMEOUT_SECONDS, remaining) * 1000),
                    ),
                )
        except ConnectRpcError as e:
            _handle_rpc_error(e, snapshot_id)
            raise
        if response.sandbox is None:
            raise SandboxCreationError(
                f"CreateSandbox returned no sandbox for snapshot {snapshot_id}"
            )

        info = _pb_to_sandbox_info(response.sandbox)
        while info.status not in ("running", "succeeded"):
            if info.status in ("failed", "error", "unknown", "terminated"):
                raise _sandbox_creation_error(info)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SandboxCreationError(
                    f"Sandbox {info.id} was created from snapshot {snapshot_id}, but "
                    "its readiness check timed out. Reconnect to that sandbox ID"
                )
            try:
                status = self._stub.get_sandbox(
                    pb.GetSandboxRequest(id=info.id),
                    headers=self._headers,
                    timeout_ms=max(
                        1,
                        math.ceil(min(_SNAPSHOT_RPC_TIMEOUT_SECONDS, remaining) * 1000),
                    ),
                )
            except ConnectRpcError as exc:
                if exc.code not in (Code.UNAVAILABLE, Code.DEADLINE_EXCEEDED):
                    _handle_rpc_error(exc, info.id)
                    raise
            else:
                if status.sandbox is None:
                    raise SandboxCreationError("GetSandbox returned no sandbox")
                info = _pb_to_sandbox_info(status.sandbox)
                if info.status in (
                    "running",
                    "succeeded",
                    "failed",
                    "error",
                    "unknown",
                    "terminated",
                ):
                    continue
            time.sleep(
                min(
                    _SNAPSHOT_POLL_INTERVAL_SECONDS,
                    max(0.0, deadline - time.monotonic()),
                )
            )

        sandbox._id = info.id
        sandbox._info = info
        return sandbox


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pb_to_sandbox_info(info: pb.SandboxInfo) -> SandboxInfo:
    status = info.status.name.lower()
    return SandboxInfo(
        id=info.id,
        status=status,
        created_at=info.created_at.to_datetime().isoformat()
        if info.created_at is not None
        else "",
        name=info.name or None,
        compute_class=(
            ComputeClass.__members__.get(info.spec.compute_class.name)
            if info.spec is not None and info.spec.compute_class is not None
            else None
        ),
        status_message=(
            info.status_message if info.has_field("status_message") else None
        ),
        status_details=(
            info.status_details if info.has_field("status_details") else None
        ),
    )


def _pb_to_sandbox_snapshot(
    snapshot: snapshot_pb.SandboxSnapshot,
    *,
    client: SandboxClient,
) -> SandboxSnapshot:
    status = snapshot.status.name.lower().removeprefix("sandbox_snapshot_status_")
    return SandboxSnapshot(
        id=snapshot.id,
        source_sandbox_id=snapshot.sandbox_id,
        status=status,
        created_at=(
            snapshot.created_at.to_datetime().isoformat()
            if snapshot.created_at is not None
            else ""
        ),
        status_message=(
            snapshot.status_message if snapshot.has_field("status_message") else None
        ),
        completed_at=(
            snapshot.completed_at.to_datetime().isoformat()
            if snapshot.completed_at is not None
            else None
        ),
        created_by=(snapshot.created_by if snapshot.has_field("created_by") else None),
        phase=(
            snapshot.progress.phase.name.lower().removeprefix("sandbox_snapshot_phase_")
            if snapshot.progress is not None
            else None
        ),
        bytes_completed=(
            snapshot.progress.bytes_completed if snapshot.progress is not None else 0
        ),
        bytes_total=(
            snapshot.progress.bytes_total if snapshot.progress is not None else 0
        ),
        progress_updated_at=(
            snapshot.progress.updated_at.to_datetime().isoformat()
            if snapshot.progress is not None
            and snapshot.progress.updated_at is not None
            else None
        ),
        _client=client,
    )


def _sandbox_creation_error(info: SandboxInfo) -> SandboxStatusError:
    """Build a detailed error from the backend's sandbox status."""
    if info.status == "terminated":
        exc_cls: type[SandboxStatusError] = SandboxTerminatedError
        message = f"Sandbox {info.id} was terminated during creation"
    else:
        exc_cls = SandboxCreationError
        message = f"Sandbox {info.id} entered {info.status} state during creation"
    if info.status_message:
        message = f"{message}: {info.status_message}"
    if info.status_details:
        message = f"{message}\n{info.status_details}"
    return exc_cls(
        message,
        sandbox_id=info.id,
        status=info.status,
        status_message=info.status_message,
        status_details=info.status_details,
        build_id=info.build_id,
    )


def _response_to_event(response: process_pb.OpenSessionResponse) -> ExecEvent:
    match response.event:
        case Oneof(field="session_attached", value=attached):
            return ExecEvent(session_id=attached.session_id)
        case Oneof(field="output_data", value=output):
            text = output.data.decode("utf-8", errors="replace")
            if output.stream == process_pb.OutputData.Stream.STDERR:
                return ExecEvent(stderr=text)
            return ExecEvent(stdout=text)
        case Oneof(field="process_exited", value=process_exited):
            return ExecEvent(
                exit_code=(
                    process_exited.exit_code
                    if process_exited.has_field("exit_code")
                    else None
                ),
                exit_signal=(
                    process_exited.signal
                    if process_exited.has_field("signal")
                    else None
                ),
            )
        case Oneof(field="process_timed_out", value=process_timed_out):
            return ExecEvent(
                exit_code=(
                    process_timed_out.exit_code
                    if process_timed_out.has_field("exit_code")
                    else None
                ),
                exit_signal=(
                    process_timed_out.signal
                    if process_timed_out.has_field("signal")
                    else None
                ),
                error_code="timed_out",
                error_message="Process timed out",
            )
        case Oneof(field="process_failed", value=process_failed):
            return ExecEvent(
                error_code="process_failed",
                error_message=process_failed.message,
            )
        case Oneof(field="error", value=error):
            return ExecEvent(
                error_code=error.code,
                error_message=error.message,
            )
        case _:
            return ExecEvent()


def _with_trace_env(env: dict[str, str] | None) -> dict[str, str]:
    """Add the caller's trace context to a process's env as ``TRACEPARENT`` etc.

    Only when the caller has a valid trace, and never over a key the caller
    set. This is what lets a process inside the sandbox parent its spans to
    the ``exec`` that started it.
    """
    merged = dict(env or {})
    for key, value in trace_env().items():
        merged.setdefault(key, value)
    return merged


def _is_retryable_resume_conflict(error: ConnectRpcError) -> bool:
    """Recognize the transient Kubernetes conflict while a suspended CR is deleting."""
    message = error.message.lower()
    return error.code == Code.ALREADY_EXISTS or (
        "creating chalkcontainer cr" in message
        and "conflict" in message
        and "chalkcontainers.meta.k8s.io" in message
    )


def _handle_rpc_error(e: ConnectRpcError, sandbox_id: str) -> None:
    raise_for_rpc_error(
        e,
        {
            Code.NOT_FOUND: (
                SandboxNotFoundError,
                f"Sandbox {sandbox_id} not found",
            ),
            Code.FAILED_PRECONDITION: (
                SandboxTerminatedError,
                f"Sandbox {sandbox_id} has terminated",
            ),
        },
    )


def _handle_readiness_rpc_error(
    error: ConnectRpcError, sandbox_ids: Sequence[str]
) -> None:
    subject = sandbox_ids[0] if len(sandbox_ids) == 1 else "batch"
    raise_for_rpc_error(
        error,
        {
            Code.NOT_FOUND: (
                SandboxNotFoundError,
                f"Sandbox {subject} not found",
            ),
        },
    )


def connect(target: str = "localhost:50051", **kwargs) -> SandboxClient:
    """Create a new ``SandboxClient``.

    Parameters
    ----------
    target
        RPC server address.
    **kwargs
        Additional keyword arguments forwarded to ``SandboxClient``.

    Returns
    -------
    SandboxClient
        A new client instance.
    """
    return SandboxClient(target, **kwargs)


if __name__ == "__main__":
    import logging

    from chalkcompute._logging import configure_logging

    configure_logging()
    logger = logging.getLogger("chalkcompute._sandbox")
    client = SandboxClient()

    logger.info("Listing sandboxes:")
    sandboxes = client.list()
    for sandbox_info in sandboxes:
        logger.info(
            "  - %s (%s) %s",
            sandbox_info.id,
            sandbox_info.status,
            sandbox_info.name or "",
        )

    if sandboxes:
        sandbox = client.get(id=sandboxes[0].id)
        logger.info("Executing 'echo hello' on sandbox %s:", sandbox.id)
        result = sandbox.exec("echo", "hello")
        logger.info("  stdout: %s", result.stdout_text.rstrip())
        logger.info("  exit_code: %s", result.exit_code)

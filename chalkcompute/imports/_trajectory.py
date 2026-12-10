"""Insert recorded agent trajectories into a Chalk session, and the replay task built on it."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, cast

from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError
from protobuf import Oneof
from protobuf.wkt import Timestamp

from chalkcompute._call_context import (
    _session_id_from_headers,
    _session_id_from_row_metadata,
    get_call_context,
    get_row_metadata,
)
from chalkcompute._connect import ConnectClient
from chalkcompute._gen.chalk.evaluation.v1 import service_connect as evaluation_connect
from chalkcompute._gen.chalk.evaluation.v1 import service_pb as evaluation_pb
from chalkcompute._tracing import _instrumented
from chalkcompute.imports import _json

TrajectoryFormat = Literal["langsmith", "braintrust", "langfuse"]
_FORMATS = ("langsmith", "braintrust", "langfuse")


class TrajectoryImportError(Exception):
    """Raised when a recorded trajectory cannot be inserted or replayed."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class InsertTrajectoryTraceResult:
    """What the server wrote for one inserted trajectory."""

    span_count: int
    """Number of spans inserted."""

    trace_ids: tuple[str, ...]
    """Trace ids (lowercase hex) of the inserted spans, one per recorded trace."""


@_instrumented("chalkcompute.imports.insert_trajectory_trace")
def insert_trajectory_trace(
    session_id: str,
    trajectory: bytes | str | list[dict[str, Any]],
    *,
    format: TrajectoryFormat,
    start_time: datetime | None = None,
    chalk_client: Any | None = None,
) -> InsertTrajectoryTraceResult:
    """Insert one recorded trace into ``session_id`` as spans the server converts.

    ``trajectory`` is the vendor's raw records for one trace: ``bytes`` or ``str``
    of JSON (an array) or JSONL, or a list of record dicts, which is serialized as
    JSONL. ``format`` says which vendor's export it is. ``start_time`` moves the
    trajectory's earliest span to that instant (naive values are read as UTC) and
    keeps every duration; unset keeps the recorded timestamps.

    The call is **not retried**. Whether a failed attempt wrote any spans is not
    known to the caller, so a retry could duplicate them; retry only deliberately.
    """
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id is required")
    if format not in _FORMATS:
        raise ValueError(f"format must be one of {', '.join(_FORMATS)}; got {format!r}")
    payload = _trajectory_bytes(trajectory)

    request = evaluation_pb.InsertTrajectoryTraceRequest(
        session_id=session_id.strip(),
        trajectory=_trajectory_oneof(format, payload),
        start_time=None if start_time is None else _timestamp(start_time),
    )
    connect = ConnectClient(chalk_client=chalk_client)
    stub = connect.stub(evaluation_connect.EvaluationServiceClientSync)
    try:
        # One attempt only: see the docstring.
        response = connect.call(stub.insert_trajectory_trace, request, timeout=300.0)
    except ConnectRpcError as exc:
        status = 404 if exc.code == Code.NOT_FOUND else None
        raise TrajectoryImportError(
            f"insert_trajectory_trace failed: {exc}", status_code=status
        ) from exc
    return InsertTrajectoryTraceResult(
        span_count=response.span_count, trace_ids=tuple(response.trace_ids)
    )


def replay(trajectory: str, trajectory_format: str, recorded_output: str) -> str:
    """Replay task body: insert the recorded trajectory into this call's session, return the output.

    Evaluates an imported run as if the agent had just run: the spans land in the
    row's session, so ``trace`` scorers and the run's metric summary read them, and
    the recorded output is the task's output. Must run inside a function call whose
    caller supplied a session (the evaluation runner does); anywhere else it raises
    :class:`TrajectoryImportError`.

    Deploy it in one line from your own module with
    :func:`chalkcompute.imports.replay_function`::

        replay_task = chalkcompute.imports.replay_function()

    then pass ``replay_task`` as the ``task`` of :meth:`chalkcompute.Evaluation.create`.
    """
    session_id = _session_id_from_row_metadata(
        get_row_metadata()
    ) or _session_id_from_headers(get_call_context())
    if session_id is None:
        raise TrajectoryImportError(
            "replay needs a session id: call it from an evaluation (or a call that "
            "sets the x-chalk-session-id header or __chalk__session_id__ row metadata)"
        )
    insert_trajectory_trace(
        session_id,
        trajectory,
        format=cast(TrajectoryFormat, trajectory_format),  # validated by the insert
        start_time=datetime.now(timezone.utc),
    )
    return recorded_output


def replay_function(**function_kwargs: Any) -> Any:
    """Deploy :func:`replay` as a ``@chalkcompute.function`` defined in the caller's module.

    The function is generated in the calling module, like the scorers in
    :mod:`chalkcompute.scorers`, so the deploy ships that file and the pod imports
    it back. Keyword arguments go to :func:`chalkcompute.function`. Call it at module
    level, once::

        replay_task = chalkcompute.imports.replay_function()
    """
    from chalkcompute._function import function as _function
    from chalkcompute.scorers import _assert_deployable

    _assert_deployable("cc.imports.replay_function")
    frame = sys._getframe(1)
    caller_module = frame.f_globals.get("__name__", "__main__")
    py_name = "chalk_replay_task"
    source = (
        f"def {py_name}(trajectory: str, trajectory_format: str, "
        "recorded_output: str) -> str:\n"
        "    return __chalk_replay__(trajectory, trajectory_format, recorded_output)\n"
    )
    namespace: dict[str, Any] = {"__name__": caller_module, "__chalk_replay__": replay}
    exec(compile(source, frame.f_code.co_filename, "exec"), namespace)
    task = namespace[py_name]
    # Deploys with the evaluation-function defaults (0/1 replicas), like scorers.
    task.__chalk_eval_function__ = True
    deployed = _function(**function_kwargs)(task)
    module = sys.modules.get(caller_module)
    if module is not None:
        # The pod re-imports the module and looks the function up by this name.
        setattr(module, py_name, deployed)
    return deployed


def _trajectory_bytes(trajectory: bytes | str | list[dict[str, Any]]) -> bytes:
    if isinstance(trajectory, (bytes, bytearray)):
        payload = bytes(trajectory)
    elif isinstance(trajectory, str):
        payload = trajectory.encode("utf-8")
    elif isinstance(trajectory, list):
        payload = "\n".join(_json.dumps(record) for record in trajectory).encode(
            "utf-8"
        )
    else:
        raise TypeError("trajectory must be bytes, str or a list of dicts")
    if not payload.strip():
        raise ValueError("trajectory is empty")
    return payload


def _trajectory_oneof(format: str, payload: bytes) -> Any:
    if format == "langsmith":
        return Oneof("langsmith", evaluation_pb.LangSmithTrajectory(runs_json=payload))
    if format == "braintrust":
        return Oneof(
            "braintrust", evaluation_pb.BraintrustTrajectory(rows_json=payload)
        )
    return Oneof(
        "langfuse", evaluation_pb.LangfuseTrajectory(observations_json=payload)
    )


def _timestamp(value: datetime) -> Timestamp:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return Timestamp.from_datetime(value)

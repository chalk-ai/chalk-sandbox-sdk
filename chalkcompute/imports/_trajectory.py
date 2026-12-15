"""Insert recorded agent trajectories into a Chalk session, and the replay task built on it."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, cast

from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError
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
from chalkcompute.imports._loaders import _records
from chalkcompute.imports._langsmith import normalize_langsmith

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
    """Normalize a recorded trace and insert its spans into ``session_id``.

    ``trajectory`` contains one trace's vendor records as UTF-8 JSON, JSONL, or
    a list of dictionaries. ``format`` selects the vendor's adapter.
    ``start_time`` shifts the earliest span to that instant, preserving durations.
    Naive timestamps use UTC. If it is unset, the server uses the request time.

    The call is **not retried**. Whether a failed attempt wrote any spans is not
    known to the caller, so a retry could duplicate them; retry only deliberately.
    """
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id is required")
    request = evaluation_pb.InsertTrajectoryTraceRequest(
        session_id=session_id.strip(),
        trajectory=_normalize_trajectory(trajectory, format),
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


def _normalize_trajectory(
    trajectory: bytes | str | list[dict[str, Any]], format: TrajectoryFormat
) -> evaluation_pb.RecordedTrajectory:
    if format not in _FORMATS:
        raise ValueError(f"format must be one of {', '.join(_FORMATS)}; got {format!r}")
    if isinstance(trajectory, list):
        # The public API accepts values such as datetimes and UUIDs from vendor SDKs.
        records = _records(_json.dumps(trajectory))
    elif isinstance(trajectory, (bytes, bytearray, str)):
        records = _records(trajectory)
    else:
        raise TypeError("trajectory must be bytes, str or a list of dicts")
    if not records:
        raise ValueError("trajectory is empty")

    if format == "langsmith":
        source = evaluation_pb.RecordedTraceSource.LANGSMITH
        spans = normalize_langsmith(records)
    elif format == "braintrust":
        from chalkcompute.imports._braintrust import normalize_braintrust

        source = evaluation_pb.RecordedTraceSource.BRAINTRUST
        spans = normalize_braintrust(records)
    else:
        from chalkcompute.imports._langfuse import normalize_langfuse

        source = evaluation_pb.RecordedTraceSource.LANGFUSE
        spans = normalize_langfuse(records)
    if not spans:
        raise ValueError("trajectory has no replayable spans")
    return evaluation_pb.RecordedTrajectory(source=source, spans=spans)


def _timestamp(value: datetime) -> Timestamp:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return Timestamp.from_datetime(value)

"""Insert recorded agent trajectories into a Chalk session, and the replay task built on it."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from time import monotonic, sleep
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
from chalkcompute._trace import _DEFAULT_TRACE_WAIT_SECONDS, TraceClient, TraceError
from chalkcompute._tracing import _instrumented
from chalkcompute.imports import _json
from chalkcompute.imports._loaders import _records
from chalkcompute.imports._langsmith import normalize_langsmith
from chalkcompute.imports._recorded import recorded_json_decoder

TrajectoryFormat = Literal["langsmith", "braintrust", "langfuse"]
_FORMATS = ("langsmith", "braintrust", "langfuse")
_REPLAY_TIME_ATTRIBUTE = "chalk.evaluation.replay_time_unix_nano"


class TrajectoryImportError(Exception):
    """Raised when a recorded trajectory cannot be inserted or replayed."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class InsertTrajectoryTraceResult:
    """Collector acknowledgment and submitted trace IDs for one trajectory."""

    accepted_span_count: int | None
    """Number of spans accepted by the collector, or None if unknown."""

    trace_ids: tuple[str, ...]
    """Submitted trace IDs (lowercase hex), one per recorded trace."""

    rejected_span_count: int | None = None
    """Number of spans rejected by the collector, or None if unknown."""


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
    The caller must have ``QUERY_OFFLINE`` permission in the run's environment.
    Use the run ID followed by a colon and any nonempty session suffix. The run
    must be unarchived and still accepting tasks, and the replay flag must be enabled.

    The SDK makes one attempt. A failed or unacknowledged attempt may have
    written spans, and another attempt could export the same span IDs again.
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
        accepted_span_count=(
            response.accepted_span_count
            if response.has_field("accepted_span_count")
            else None
        ),
        trace_ids=tuple(response.trace_ids),
        rejected_span_count=(
            response.rejected_span_count
            if response.has_field("rejected_span_count")
            else None
        ),
    )


def replay(trajectory: str, trajectory_format: str, recorded_output: str) -> str:
    """Replay task body: insert the recorded trajectory into this call's session, return the output.

    The recorded spans land in the row's session for ``trace`` scorers and the
    run's metric summary. The session may also contain replay-task instrumentation,
    which can affect whole-session span counts and latency. The evaluation
    supplies the row's session and the task uses its configured credentials.
    After a complete collector acknowledgment, the task waits for the accepted
    spans to be readable in that session. Its credentials need monitoring-read
    permission in addition to the permission to insert. An incomplete
    acknowledgment or a failed visibility check raises :class:`TrajectoryImportError`.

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
            "replay needs a session id from an active evaluation run"
        )
    result = insert_trajectory_trace(
        session_id,
        trajectory,
        format=cast(TrajectoryFormat, trajectory_format),  # validated by the insert
        start_time=datetime.now(timezone.utc),
    )
    if result.accepted_span_count is None or result.rejected_span_count is None:
        raise TrajectoryImportError("The trace collector acknowledgment is unknown")
    if result.rejected_span_count:
        raise TrajectoryImportError(
            f"The trace collector accepted {result.accepted_span_count} spans and "
            f"rejected {result.rejected_span_count} spans"
        )
    if result.accepted_span_count:
        _wait_for_replayed_spans(
            session_id, result.trace_ids, result.accepted_span_count
        )
    return recorded_output


def _wait_for_replayed_spans(
    session_id: str, trace_ids: tuple[str, ...], expected_count: int
) -> None:
    if not trace_ids:
        raise TrajectoryImportError(
            "The trace collector acknowledgment is missing trace IDs"
        )
    accepted_traces = set(trace_ids)
    deadline = monotonic() + _DEFAULT_TRACE_WAIT_SECONDS
    with TraceClient() as client:
        while True:
            try:
                spans = client.list_spans(
                    session_id, attribute_filters={_REPLAY_TIME_ATTRIBUTE: None}
                )
            except TraceError as exc:
                raise TrajectoryImportError(
                    f"Could not read replayed spans: {exc}", status_code=exc.status_code
                ) from exc
            observed_count = len(
                {
                    (span.trace_id, span.span_id)
                    for span in spans
                    if span.trace_id in accepted_traces
                }
            )
            if observed_count >= expected_count:
                return
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TrajectoryImportError(
                    f"Timed out waiting for replayed spans in session {session_id!r}: "
                    f"{observed_count} of {expected_count} accepted spans are readable"
                )
            sleep(min(2.0, remaining))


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
        trajectory = _json.dumps(trajectory)
    elif not isinstance(trajectory, (bytes, bytearray, str)):
        raise TypeError("trajectory must be bytes, str or a list of dicts")
    records = _records(trajectory, decoder=recorded_json_decoder())
    if not records:
        raise ValueError("trajectory is empty")

    if format == "langsmith":
        spans = normalize_langsmith(records)
    elif format == "braintrust":
        from chalkcompute.imports._braintrust import normalize_braintrust

        spans = normalize_braintrust(records)
    else:
        from chalkcompute.imports._langfuse import normalize_langfuse

        spans = normalize_langfuse(records)
    if not spans:
        raise ValueError("trajectory has no replayable spans")
    return evaluation_pb.RecordedTrajectory(spans=spans)


def _timestamp(value: datetime) -> Timestamp:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return Timestamp.from_datetime(value)

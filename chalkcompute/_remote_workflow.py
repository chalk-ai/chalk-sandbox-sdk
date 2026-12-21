"""Start deployed workflows by name and control their runs through the Chalk API.

Every call goes through the API server's workflow run RPCs; the SDK never
connects to the workflow orchestrator itself.
"""

from __future__ import annotations

import copy
import enum
import math
import random
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, TypeVar

from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError
from protobuf.wkt.google.protobuf.struct_pb import Struct, Value

from chalkcompute._async_utils import _has_running_event_loop, _run_in_worker_thread
from chalkcompute._connect import ConnectClient
from chalkcompute._gen.chalk.server.v1 import (
    workflow_orchestrator_connect as wf_connect,
)
from chalkcompute._gen.chalk.server.v1 import workflow_orchestrator_pb as wf_pb
from chalkcompute._http import HTTP_TRANSPORT_ERRORS

_T = TypeVar("_T")

# The server holds GetWorkflowRunResult for at most about this long.
_MAX_WAIT_SECONDS = 60
# Extra RPC deadline on top of the server's hold, for network and queueing.
_RESULT_RPC_MARGIN_SECONDS = 15.0
_RPC_TIMEOUT_SECONDS = 30.0
# The least time one result call gets, however little of the timeout is left.
_MIN_RPC_SECONDS = 5.0
# Until the server honors wait_seconds (CHA-12880) it answers RUNNING at once.
# An answer faster than this is followed by a short sleep so .result() does not
# turn into a tight loop against the API server.
_FAST_ANSWER_SECONDS = 1.0
_FAST_ANSWER_SLEEP_SECONDS = (0.75, 1.25)
# Transient failures (the API server restarting, a dropped connection) are
# retried with full-jitter backoff for up to this long without a deadline.
_TRANSIENT_RETRY_SECONDS = 120.0
_RETRY_INITIAL_BACKOFF_SECONDS = 0.2
_RETRY_MAX_BACKOFF_SECONDS = 5.0


class WorkflowRunStatus(str, enum.Enum):
    """Where a workflow run is in its lifecycle."""

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELED = "CANCELED"
    TERMINATED = "TERMINATED"
    TIMED_OUT = "TIMED_OUT"
    CONTINUED_AS_NEW = "CONTINUED_AS_NEW"


class WorkflowRunError(Exception):
    """Base class for errors about a workflow run.

    ``failure_type`` and ``stack_trace`` are set when the server reports them,
    e.g. the class name and traceback of the exception a task raised.
    """

    def __init__(
        self,
        message: str,
        *,
        workflow_id: str = "",
        run_id: str | None = None,
        failure_message: str = "",
        failure_type: str = "",
        stack_trace: str = "",
    ) -> None:
        super().__init__(message)
        self.workflow_id = workflow_id
        self.run_id = run_id
        self.failure_message = failure_message
        self.failure_type = failure_type
        self.stack_trace = stack_trace


class WorkflowFailedError(WorkflowRunError):
    """The workflow run failed, e.g. because a task raised an exception."""


class WorkflowCanceledError(WorkflowRunError):
    """The workflow run was canceled and closed."""


class WorkflowTerminatedError(WorkflowRunError):
    """The workflow run was terminated."""


class WorkflowTimeoutError(WorkflowRunError, TimeoutError):
    """The run hit its own timeout, or ``.result(timeout=...)`` ran out first.

    When ``.result()``'s own timeout ran out, ``failure_type`` is empty and the
    run may still be running.
    """


class WorkflowAlreadyStartedError(WorkflowRunError):
    """A run with the requested workflow id is open, or the id can't be reused."""


# Keyed by status, which the server sets from how the run closed. failure.type
# is the raised exception's class name, so user code controls it.
_RUN_ERRORS: dict[WorkflowRunStatus, tuple[type[WorkflowRunError], str]] = {
    WorkflowRunStatus.TIMED_OUT: (WorkflowTimeoutError, "timed out"),
    WorkflowRunStatus.CANCELED: (WorkflowCanceledError, "was canceled"),
    WorkflowRunStatus.TERMINATED: (WorkflowTerminatedError, "was terminated"),
}

_IF_RUNNING = {
    "fail": wf_pb.WorkflowIdConflictPolicy.FAIL,
    "return_existing": wf_pb.WorkflowIdConflictPolicy.USE_EXISTING,
}
_IF_CLOSED = {
    "allow": wf_pb.WorkflowIdReusePolicy.ALLOW,
    "reject": wf_pb.WorkflowIdReusePolicy.REJECT,
}


class RemoteWorkflow:
    """A workflow deployed in the current environment, looked up by name.

    Examples
    --------
    >>> handle = RemoteWorkflow.from_name("summarize").defer(doc_id="d-1")
    >>> handle.result()
    """

    def __init__(self, name: str, *, client: ConnectClient) -> None:
        self.name = name
        self._client = client
        self._workflow_id = ""
        self._if_running: Literal["fail", "return_existing"] = "fail"
        self._if_closed: Literal["allow", "reject"] = "allow"
        self._task_queue = ""

    @classmethod
    def from_name(cls, name: str, *, chalk_client: Any | None = None) -> RemoteWorkflow:
        """Refer to a deployed workflow by name. Makes no request."""
        if not name:
            raise ValueError("Pass the name of a deployed workflow.")
        return cls(name, client=ConnectClient(chalk_client=chalk_client))

    def with_options(
        self,
        *,
        workflow_id: str | None = None,
        if_running: Literal["fail", "return_existing"] | None = None,
        if_closed: Literal["allow", "reject"] | None = None,
        _task_queue: str | None = None,
    ) -> RemoteWorkflow:
        """Return a copy that starts runs with these options. None keeps the current value.

        Parameters
        ----------
        workflow_id
            The id to start the run under. Generated by the server by default.
        if_running
            ``"fail"`` (default) makes :meth:`defer` raise
            :class:`WorkflowAlreadyStartedError` when a run with
            ``workflow_id`` is open. ``"return_existing"`` returns a handle to
            that run instead, with ``already_exists`` set; the input passed to
            :meth:`defer` is then ignored.
        if_closed
            ``"allow"`` (default) starts a new run under ``workflow_id`` when an
            earlier one has closed. ``"reject"`` raises
            :class:`WorkflowAlreadyStartedError` instead.
        """
        if if_running is not None and if_running not in _IF_RUNNING:
            raise ValueError(
                f"if_running must be 'fail' or 'return_existing', not {if_running!r}."
            )
        if if_closed is not None and if_closed not in _IF_CLOSED:
            raise ValueError(
                f"if_closed must be 'allow' or 'reject', not {if_closed!r}."
            )
        clone = copy.copy(self)
        if workflow_id is not None:
            clone._workflow_id = workflow_id
        if if_running is not None:
            clone._if_running = if_running
        if if_closed is not None:
            clone._if_closed = if_closed
        if _task_queue is not None:
            clone._task_queue = _task_queue
        return clone

    def defer(self, **input: Any) -> Any:
        """Start a run of this workflow and return a :class:`WorkflowRunHandle`.

        The keyword arguments are the workflow function's input; set start
        options with :meth:`with_options`. Input values must be JSON values:
        ``None``, ``bool``, numbers, ``str``, lists, and dicts with string
        keys. Numbers reach the workflow, and come back in results, as floats.

        Inside a running event loop this returns an awaitable.
        """
        request = self._start_request(input)
        if _has_running_event_loop():
            return _run_in_worker_thread(self._start, request)
        return self._start(request)

    def _start_request(self, input: Mapping[str, Any]) -> wf_pb.StartWorkflowRunRequest:
        """Validate ``input`` and build the start request with this copy's options."""
        return wf_pb.StartWorkflowRunRequest(
            workflow_name=self.name,
            input=Struct.from_python(_json_input(input)),
            workflow_id=self._workflow_id,
            id_conflict_policy=_IF_RUNNING[self._if_running],
            id_reuse_policy=_IF_CLOSED[self._if_closed],
            # Generated once, so a retried start returns the first attempt's run.
            request_id=str(uuid.uuid4()),
            task_queue=self._task_queue,
        )

    def _start(self, request: wf_pb.StartWorkflowRunRequest) -> WorkflowRunHandle:
        stub = self._client.stub(wf_connect.WorkflowOrchestratorServiceClientSync)
        try:
            response = _call_with_retries(
                lambda: self._client.call(
                    stub.start_workflow_run, request, timeout=_RPC_TIMEOUT_SECONDS
                )
            )
        except ConnectRpcError as exc:
            if exc.code != Code.ALREADY_EXISTS:
                raise
            workflow_id = request.workflow_id
            raise WorkflowAlreadyStartedError(
                f"Workflow {self.name!r} wasn't started: a run with id {workflow_id!r} "
                + "already exists. Pass if_running='return_existing' to get a handle "
                + "to the open run, or start with a different workflow_id.",
                workflow_id=workflow_id,
                run_id=None,
                failure_message=exc.message,
            ) from None
        return WorkflowRunHandle(
            response.workflow_id,
            response.run_id or None,
            already_exists=response.already_exists,
            client=self._client,
        )


class WorkflowRunHandle:
    """A run of a deployed workflow, to wait on, check, message or stop.

    Returned by :meth:`RemoteWorkflow.defer`; :meth:`from_id` attaches to a
    run started elsewhere. Each method returns an awaitable inside a running
    event loop.

    Attributes
    ----------
    workflow_id
        The id the run was started under.
    run_id
        The run this handle reads. ``None`` until the first call on a handle
        from :meth:`from_id` without a ``run_id``; that call resolves the
        latest run. When ``.result()`` follows a run that continued as new, it
        moves to the new run. :meth:`send_message`, :meth:`cancel` and
        :meth:`terminate` act on the workflow's latest run, unless
        :meth:`from_id` was given a ``run_id``.
    already_exists
        True when ``if_running="return_existing"`` returned a run that was
        already open, so the input passed to ``defer()`` was ignored.
    """

    def __init__(
        self,
        workflow_id: str,
        run_id: str | None = None,
        *,
        already_exists: bool = False,
        pin_controls: bool = False,
        client: ConnectClient,
    ) -> None:
        self.workflow_id = workflow_id
        self.run_id = run_id
        # Control calls send this run id; empty targets the latest run, so they
        # reach the newest run after a continue-as-new.
        self._control_run_id = (run_id or "") if pin_controls else ""
        self.already_exists = already_exists
        self._client = client

    def __repr__(self) -> str:
        return (
            f"WorkflowRunHandle(workflow_id={self.workflow_id!r}, "
            + f"run_id={self.run_id!r})"
        )

    @classmethod
    def from_id(
        cls,
        workflow_id: str,
        run_id: str | None = None,
        *,
        chalk_client: Any | None = None,
    ) -> WorkflowRunHandle:
        """Attach to an existing run. Makes no request.

        Without ``run_id``, calls act on the workflow's latest run. With it,
        messages, cancels and terminates go to that run only.
        """
        if not workflow_id:
            raise ValueError("Pass the workflow_id of an existing run.")
        return cls(
            workflow_id,
            run_id,
            pin_controls=True,
            client=ConnectClient(chalk_client=chalk_client),
        )

    def _dispatch(self, func: Callable[..., _T], *args: Any) -> Any:
        if _has_running_event_loop():
            return _run_in_worker_thread(func, *args)
        return func(*args)

    def _stub(self) -> wf_connect.WorkflowOrchestratorServiceClientSync:
        return self._client.stub(wf_connect.WorkflowOrchestratorServiceClientSync)

    def _get_result(
        self, wait_seconds: int, deadline: float | None
    ) -> wf_pb.GetWorkflowRunResultResponse:
        stub = self._stub()
        request = wf_pb.GetWorkflowRunResultRequest(
            workflow_id=self.workflow_id,
            run_id=self.run_id or "",
            wait_seconds=wait_seconds,
        )

        def call() -> wf_pb.GetWorkflowRunResultResponse:
            rpc_timeout = wait_seconds + _RESULT_RPC_MARGIN_SECONDS
            if deadline is not None:
                # A hung call must not outlast the caller's timeout by more
                # than one round trip; a short timeout still gets that trip.
                rpc_timeout = max(
                    _MIN_RPC_SECONDS, min(rpc_timeout, deadline - time.monotonic())
                )
            return self._client.call(
                stub.get_workflow_run_result, request, timeout=rpc_timeout
            )

        response = _call_with_retries(call, deadline=deadline)
        if self.run_id is None:
            self.run_id = response.run_id or None
        return response

    def status(self) -> Any:
        """Return the run's :class:`WorkflowRunStatus` without waiting."""
        return self._dispatch(self._status)

    def _status(self) -> WorkflowRunStatus:
        return _status(self._get_result(0, None))

    def result(self, timeout: float | None = None) -> Any:
        """Wait for the run to finish and return the workflow's return value.

        Follows runs that continue as new to the last one.

        Raises
        ------
        WorkflowFailedError, WorkflowCanceledError, WorkflowTerminatedError
            The run closed without completing.
        WorkflowTimeoutError
            The run hit its own timeout, or ``timeout`` seconds passed first.
        """
        if timeout is not None and not timeout >= 0:  # also rejects NaN
            raise ValueError("timeout must be a nonnegative number of seconds.")
        if timeout == math.inf:
            timeout = None
        return self._dispatch(self._result, timeout)

    def _result(self, timeout: float | None) -> Any:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            wait = _MAX_WAIT_SECONDS
            if deadline is not None:
                wait = min(wait, max(0, math.floor(deadline - time.monotonic())))
            started = time.monotonic()
            try:
                response = self._get_result(wait, deadline)
            except _TransientDeadlineError as exc:
                raise self._timeout(timeout) from exc.__cause__
            status = _status(response)
            if status is WorkflowRunStatus.COMPLETED:
                # An unset result means the workflow returned nothing.
                result = response.result
                return (
                    None
                    if result is None or result.kind is None
                    else result.to_python()
                )
            if status is WorkflowRunStatus.CONTINUED_AS_NEW:
                self.run_id = response.next_run_id or None
                continue
            if status is not WorkflowRunStatus.RUNNING:
                raise self._run_error(status, response)
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                raise self._timeout(timeout)
            if now - started < _FAST_ANSWER_SECONDS:
                pause = random.uniform(*_FAST_ANSWER_SLEEP_SECONDS)
                if deadline is not None:
                    pause = min(pause, deadline - now)
                time.sleep(pause)

    def _timeout(self, timeout: float | None) -> WorkflowTimeoutError:
        return WorkflowTimeoutError(
            f"Workflow run {self.workflow_id!r} didn't finish within {timeout:g}s. "
            + "It may still be running; call .result() again to keep waiting.",
            workflow_id=self.workflow_id,
            run_id=self.run_id,
        )

    def _run_error(
        self, status: WorkflowRunStatus, response: wf_pb.GetWorkflowRunResultResponse
    ) -> WorkflowRunError:
        failure = response.failure
        if failure is None:
            failure = wf_pb.WorkflowRunFailure(message=response.failure_message)
        error_type, summary = _RUN_ERRORS.get(status, (WorkflowFailedError, "failed"))
        text = f"Workflow run {self.workflow_id!r} {summary}"
        return error_type(
            f"{text}: {failure.message}" if failure.message else f"{text}.",
            workflow_id=self.workflow_id,
            run_id=response.run_id or self.run_id,
            failure_message=failure.message,
            failure_type=failure.type,
            stack_trace=failure.stack_trace,
        )

    def send_message(self, name: str, payload: Any = None) -> Any:
        """Deliver a named message to the running workflow.

        Returns once the orchestrator has recorded it. ``payload`` must be a
        JSON value. Retries deliver the message once.
        """
        if not name:
            raise ValueError("Pass the message name the workflow waits on.")
        request = wf_pb.SendWorkflowMessageRequest(
            workflow_id=self.workflow_id,
            run_id=self._control_run_id,
            name=name,
            payload=Value.from_python(_json_value(payload, "payload")),
            request_id=str(uuid.uuid4()),
        )
        return self._dispatch(self._call, "send_workflow_message", request)

    def cancel(self, reason: str | None = None) -> Any:
        """Ask the run to stop.

        The workflow sees the cancellation at its next ``await`` and can clean
        up before it closes; ``.result()`` then raises
        :class:`WorkflowCanceledError`.
        """
        request = wf_pb.CancelWorkflowRunRequest(
            workflow_id=self.workflow_id,
            run_id=self._control_run_id,
            reason=reason or "",
        )
        return self._dispatch(self._call, "cancel_workflow_run", request)

    def terminate(self, reason: str | None = None) -> Any:
        """Stop the run immediately, without running any more workflow code.

        For runs that are stuck or ignore :meth:`cancel`. ``.result()`` then
        raises :class:`WorkflowTerminatedError`.
        """
        request = wf_pb.TerminateWorkflowRunRequest(
            workflow_id=self.workflow_id,
            run_id=self._control_run_id,
            reason=reason or "",
        )
        return self._dispatch(self._call, "terminate_workflow_run", request)

    def _call(self, method: str, request: Any) -> None:
        stub = self._stub()
        _call_with_retries(
            lambda: self._client.call(
                getattr(stub, method), request, timeout=_RPC_TIMEOUT_SECONDS
            )
        )


class _TransientDeadlineError(Exception):
    """Transient failures lasted until the caller's deadline."""


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, ConnectRpcError):
        return exc.code in (Code.UNAVAILABLE, Code.DEADLINE_EXCEEDED)
    return isinstance(exc, HTTP_TRANSPORT_ERRORS)


def _call_with_retries(call: Callable[[], _T], *, deadline: float | None = None) -> _T:
    """Run ``call``, retrying transient failures with full-jitter backoff.

    Start and send requests carry a request_id, so a retry after a lost
    response can't start a second run or deliver a message twice. Without ``deadline``,
    retries stop after ``_TRANSIENT_RETRY_SECONDS`` and the last error is
    raised; at ``deadline`` they stop with :class:`_TransientDeadlineError`.
    """
    give_up_at = (
        deadline
        if deadline is not None
        else time.monotonic() + _TRANSIENT_RETRY_SECONDS
    )
    delay = _RETRY_INITIAL_BACKOFF_SECONDS
    while True:
        try:
            return call()
        except Exception as exc:
            if not _is_transient(exc):
                raise
            now = time.monotonic()
            if now >= give_up_at:
                if deadline is not None:
                    raise _TransientDeadlineError() from exc
                raise
            time.sleep(min(random.uniform(0, delay), give_up_at - now))
            delay = min(delay * 2, _RETRY_MAX_BACKOFF_SECONDS)


def _status(response: wf_pb.GetWorkflowRunResultResponse) -> WorkflowRunStatus:
    status = WorkflowRunStatus.__members__.get(response.status.name)
    if status is None:
        raise RuntimeError(
            f"The Chalk API returned an unknown workflow run status ({response.status}). "
            + "Upgrade chalkcompute."
        )
    return status


def _json_input(input: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in input.items():
        _json_value(value, key)
    return dict(input)


def _json_value(value: Any, path: str) -> Any:
    """Check that ``value`` is JSON-shaped; name the offending path if not."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise TypeError(
                f"Workflow input {path!r} is {value!r}, which isn't valid JSON. "
                + "Nothing was sent. Pass a finite number."
            )
        return value
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"Workflow input {path!r} has the key {key!r}; JSON object keys "
                    + "must be strings. Nothing was sent."
                )
            _json_value(item, f"{path}.{key}")
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            _json_value(item, f"{path}[{index}]")
        return value
    raise TypeError(
        f"Workflow input {path!r} is a {type(value).__name__}, which isn't a JSON "
        + "value. Nothing was sent. Convert it to a str, number, bool, list or dict."
    )

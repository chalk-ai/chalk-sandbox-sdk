from __future__ import annotations

import pickle
from types import SimpleNamespace
from typing import Any

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from protobuf.wkt.google.protobuf.struct_pb import Value

import chalkcompute._remote_workflow as rw
from chalkcompute._gen.chalk.server.v1 import workflow_orchestrator_pb as wf_pb
from chalkcompute._remote_workflow import (
    RemoteWorkflow,
    WorkflowAlreadyStartedError,
    WorkflowCanceledError,
    WorkflowFailedError,
    WorkflowRunHandle,
    WorkflowTerminatedError,
    WorkflowTimeoutError,
)
from tests._fakes import FakeConnectClient

_S = wf_pb.WorkflowOrchestratorExecutionStatus


class _Clock:
    """Fake monotonic clock. ``sleep`` and server holds advance it."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(
        rw, "time", SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)
    )
    return clock


def _scripted(*replies: Any, clock: _Clock | None = None, hold: float = 0.0):
    """A FakeConnectClient answering each call with the next reply.

    A reply that is an exception is raised. ``hold`` seconds pass on the
    clock for each answer, as when the server holds a call.
    """
    pending = list(replies)

    def handler(method: str, request: Any) -> Any:
        reply = pending.pop(0)
        if clock is not None:
            clock.now += hold
        if isinstance(reply, Exception):
            raise reply
        return reply

    return FakeConnectClient(handler=handler)


def _result(status: Any, run_id: str = "run-1", **fields: Any):
    return wf_pb.GetWorkflowRunResultResponse(run_id=run_id, status=status, **fields)


def _handle(client: FakeConnectClient, run_id: str | None = None) -> WorkflowRunHandle:
    return WorkflowRunHandle("wf-1", run_id, client=client)  # type: ignore[arg-type]


def test_defer_builds_start_request_and_handle():
    client = _scripted(
        wf_pb.StartWorkflowRunResponse(
            workflow_id="wf-1", run_id="run-1", already_exists=True
        )
    )
    workflow = RemoteWorkflow("summarize", client=client)  # type: ignore[arg-type]

    handle = workflow.with_options(
        workflow_id="wf-1",
        if_running="return_existing",
        if_closed="reject",
        _task_queue="chalkcompute-workflows.wf-summarize",
    ).defer(
        doc_id="d-1",
        pages=[1, 2],
        options={"lang": "en", "draft": None},
    )

    call = client.calls[0]
    assert call.method == "start_workflow_run"
    request = call.request
    assert request.workflow_name == "summarize"
    assert request.input.to_python() == {
        "doc_id": "d-1",
        "pages": [1.0, 2.0],
        "options": {"lang": "en", "draft": None},
    }
    assert request.workflow_id == "wf-1"
    assert request.id_conflict_policy == wf_pb.WorkflowIdConflictPolicy.USE_EXISTING
    assert request.id_reuse_policy == wf_pb.WorkflowIdReusePolicy.REJECT
    assert request.task_queue == "chalkcompute-workflows.wf-summarize"
    assert request.request_id
    assert (handle.workflow_id, handle.run_id, handle.already_exists) == (
        "wf-1",
        "run-1",
        True,
    )


def test_defer_passes_option_names_through_as_input():
    started = wf_pb.StartWorkflowRunResponse(workflow_id="wf-1", run_id="run-1")
    client = _scripted(started, started)
    workflow = RemoteWorkflow("summarize", client=client)  # type: ignore[arg-type]

    workflow.with_options(workflow_id="wf-1").defer(workflow_id="w-9", if_closed="x")
    workflow.defer()

    pinned, plain = (call.request for call in client.calls)
    assert pinned.input.to_python() == {"workflow_id": "w-9", "if_closed": "x"}
    assert pinned.workflow_id == "wf-1"
    assert pinned.id_reuse_policy == wf_pb.WorkflowIdReusePolicy.ALLOW
    # with_options() returns a copy; the original keeps its defaults.
    assert plain.workflow_id == ""


def test_start_retry_reuses_request_id_and_each_start_gets_its_own(clock: _Clock):
    started = wf_pb.StartWorkflowRunResponse(workflow_id="wf-1", run_id="run-1")
    client = _scripted(ConnectError(Code.UNAVAILABLE, "restarting"), started, started)
    workflow = RemoteWorkflow("summarize", client=client)  # type: ignore[arg-type]

    workflow.defer()
    workflow.defer()

    first, retry, second = (call.request.request_id for call in client.calls)
    assert first == retry
    assert second != first


def test_send_message_retry_reuses_request_id(clock: _Clock):
    client = _scripted(
        ConnectError(Code.UNAVAILABLE, "restarting"),
        wf_pb.SendWorkflowMessageResponse(),
    )

    _handle(client, "run-1").send_message("review", {"approved": True})

    first, retry = (call.request for call in client.calls)
    assert first.request_id and first.request_id == retry.request_id
    assert (first.workflow_id, first.name) == ("wf-1", "review")
    assert first.payload.to_python() == {"approved": True}


def test_already_exists_raises_workflow_already_started_without_retrying():
    client = _scripted(ConnectError(Code.ALREADY_EXISTS, "workflow already started"))
    workflow = RemoteWorkflow("summarize", client=client)  # type: ignore[arg-type]

    with pytest.raises(WorkflowAlreadyStartedError) as info:
        workflow.with_options(workflow_id="wf-1").defer()

    assert info.value.workflow_id == "wf-1"
    assert len(client.calls) == 1


def test_non_json_input_is_rejected_before_sending():
    client = _scripted()
    workflow = RemoteWorkflow("summarize", client=client)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="'when'"):
        workflow.defer(when=object())

    assert client.calls == []


def test_result_waits_while_running_and_pins_the_first_run(clock: _Clock):
    client = _scripted(
        _result(_S.RUNNING, run_id="run-1"),
        _result(_S.COMPLETED, run_id="run-1", result=Value.from_python({"n": 3})),
        clock=clock,
        hold=60.0,
    )

    assert _handle(client).result() == {"n": 3.0}

    first, second = (call.request for call in client.calls)
    assert (first.run_id, first.wait_seconds) == ("", 60)
    assert (second.run_id, second.wait_seconds) == ("run-1", 60)
    # A held call that returns RUNNING is followed at once, not after a sleep.
    assert clock.sleeps == []


def test_result_follows_continue_as_new_to_the_next_run(clock: _Clock):
    client = _scripted(
        _result(_S.CONTINUED_AS_NEW, run_id="run-1", next_run_id="run-2"),
        _result(_S.COMPLETED, run_id="run-2", result=Value.from_python("done")),
    )
    handle = _handle(client, "run-1")

    assert handle.result() == "done"

    assert [call.request.run_id for call in client.calls] == ["run-1", "run-2"]
    assert handle.run_id == "run-2"


def test_controls_after_continue_as_new_reach_the_latest_run(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
):
    ok = (
        wf_pb.SendWorkflowMessageResponse(),
        wf_pb.CancelWorkflowRunResponse(),
        wf_pb.TerminateWorkflowRunResponse(),
    )
    client = _scripted(
        _result(_S.CONTINUED_AS_NEW, run_id="run-1", next_run_id="run-2"),
        _result(_S.COMPLETED, run_id="run-2"),
        *ok,
        *ok,
    )
    monkeypatch.setattr(rw, "ConnectClient", lambda chalk_client=None: client)
    handle = _handle(client, "run-1")
    handle.result()

    handle.send_message("review")
    handle.cancel()
    handle.terminate()
    # A run_id passed to from_id is an explicit choice, so it stays pinned.
    pinned = WorkflowRunHandle.from_id("wf-1", "run-1")
    pinned.send_message("review")
    pinned.cancel()
    pinned.terminate()

    controls = [call.request.run_id for call in client.calls[2:]]
    assert controls == ["", "", "", "run-1", "run-1", "run-1"]


def test_instant_running_answers_sleep_about_a_second(clock: _Clock):
    client = _scripted(
        _result(_S.RUNNING),
        _result(_S.RUNNING),
        _result(_S.COMPLETED, result=Value.from_python(1)),
    )

    assert _handle(client).result() == 1.0

    assert len(clock.sleeps) == 2
    assert all(0.5 <= pause <= 1.5 for pause in clock.sleeps)


def test_result_with_zero_or_infinite_timeout_returns_a_finished_run(clock: _Clock):
    done = _result(_S.COMPLETED, result=Value.from_python("ok"))
    client = _scripted(done, done)

    assert _handle(client).result(timeout=0) == "ok"
    assert _handle(client).result(timeout=float("inf")) == "ok"
    # The one call a zero timeout allows still gets a full round trip.
    assert client.calls[0].timeout >= rw._MIN_RPC_SECONDS


def test_result_retries_a_transient_error(clock: _Clock):
    client = _scripted(
        ConnectError(Code.UNAVAILABLE, "restarting"),
        _result(_S.COMPLETED, result=Value.from_python("ok")),
    )

    assert _handle(client).result() == "ok"
    assert len(client.calls) == 2


def test_result_timeout_stops_waiting_at_the_deadline(clock: _Clock):
    client = _scripted(*[_result(_S.RUNNING) for _ in range(10)])
    started = clock.now

    with pytest.raises(WorkflowTimeoutError) as info:
        _handle(client).result(timeout=2.5)

    assert clock.now - started == pytest.approx(2.5)
    assert all(call.request.wait_seconds <= 2 for call in client.calls)
    # A hung call must not run far past the timeout either.
    assert all(call.timeout <= rw._MIN_RPC_SECONDS for call in client.calls)
    assert info.value.failure_type == ""


def test_result_timeout_covers_transient_errors(clock: _Clock):
    client = _scripted(
        *[ConnectError(Code.UNAVAILABLE, "restarting") for _ in range(50)]
    )

    with pytest.raises(WorkflowTimeoutError):
        _handle(client).result(timeout=3)


@pytest.mark.parametrize(
    ("status", "failure", "error"),
    [
        (_S.FAILED, wf_pb.WorkflowRunFailure(type="ValueError"), WorkflowFailedError),
        (_S.TIMED_OUT, wf_pb.WorkflowRunFailure(type="TimedOut"), WorkflowTimeoutError),
        (_S.CANCELED, wf_pb.WorkflowRunFailure(type="Canceled"), WorkflowCanceledError),
        (
            _S.TERMINATED,
            wf_pb.WorkflowRunFailure(type="Terminated"),
            WorkflowTerminatedError,
        ),
        # failure.type is the raised exception's class name; status decides.
        (_S.FAILED, wf_pb.WorkflowRunFailure(type="Canceled"), WorkflowFailedError),
        (
            _S.CANCELED,
            wf_pb.WorkflowRunFailure(type="CancelledError"),
            WorkflowCanceledError,
        ),
        # Older servers send no failure.
        (_S.FAILED, None, WorkflowFailedError),
        (_S.TIMED_OUT, None, WorkflowTimeoutError),
        (_S.CANCELED, None, WorkflowCanceledError),
        (_S.TERMINATED, None, WorkflowTerminatedError),
    ],
)
def test_failure_maps_to_its_error_type(status, failure, error):
    if failure is not None:
        failure.message = "task raised"
        failure.stack_trace = "Traceback ..."
    client = _scripted(
        _result(status, failure=failure, failure_message="task raised"),
    )

    with pytest.raises(error, match="task raised") as info:
        _handle(client).result()

    assert type(info.value) is error
    # Errors raised in a worker process must survive the trip to the parent.
    copy = pickle.loads(pickle.dumps(info.value))
    assert (type(copy), copy.workflow_id, str(copy)) == (
        error,
        "wf-1",
        str(info.value),
    )
    assert info.value.failure_message == "task raised"
    if failure is not None:
        assert info.value.failure_type == failure.type
        assert info.value.stack_trace == "Traceback ..."

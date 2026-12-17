"""Start and control workflow runs through the API server's run RPCs.

Deploys a workflow worker the current way (``deploy_workflow_worker``) and
reaches it through the private ``_task_queue`` until start-by-name routing
(CHA-12260) is live.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import chalkcompute as cc
import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from e2etests._ci_resources import build_scoped_name
from e2etests.conftest import needs_staging

_SOURCE = Path(__file__).with_name("_wf_run_handle.py")
# Covers scaling the worker up from zero replicas.
_RESULT_TIMEOUT = 600.0


@pytest.fixture(scope="module")
def task_queue() -> Iterator[str]:
    name = build_scoped_name("ex-wf-run-handle")
    worker = cc.deploy_workflow_worker(str(_SOURCE), name=name)
    try:
        yield worker.task_queue
    finally:
        cc.ScalingGroup.from_name(name).delete()


def _start(task_queue: str, workflow: str, **input: object) -> cc.WorkflowRunHandle:
    return (
        cc.RemoteWorkflow.from_name(workflow)
        .with_options(_task_queue=task_queue)
        .defer(**input)
    )


@needs_staging
def test_result_returns_the_run_value(task_queue: str) -> None:
    handle = _start(task_queue, "run_handle_echo", value="hi")

    assert handle.result(timeout=_RESULT_TIMEOUT) == {"echo": "hi"}
    attached = cc.WorkflowRunHandle.from_id(handle.workflow_id)
    assert attached.status() is cc.WorkflowRunStatus.COMPLETED
    assert attached.run_id == handle.run_id


@needs_staging
def test_cancel_makes_result_raise_canceled(task_queue: str) -> None:
    handle = _start(task_queue, "run_handle_sleep", seconds=600)

    handle.cancel(reason="e2e cancel")

    with pytest.raises(cc.WorkflowCanceledError):
        handle.result(timeout=_RESULT_TIMEOUT)


@needs_staging
def test_terminate_makes_result_raise_terminated(task_queue: str) -> None:
    handle = _start(task_queue, "run_handle_sleep", seconds=600)

    try:
        handle.terminate(reason="e2e terminate")
    except ConnectError as exc:
        if exc.code == Code.UNIMPLEMENTED:
            handle.cancel(reason="e2e cleanup")
            pytest.skip("TerminateWorkflowRun isn't deployed yet (CHA-12882)")
        raise

    with pytest.raises(cc.WorkflowTerminatedError):
        handle.result(timeout=_RESULT_TIMEOUT)


@needs_staging
def test_held_result_returns_when_the_run_closes(task_queue: str) -> None:
    # Warm the worker so the sleep starts promptly.
    _start(task_queue, "run_handle_echo", value="warm").result(timeout=_RESULT_TIMEOUT)
    handle = _start(task_queue, "run_handle_sleep", seconds=20)

    probe_started = time.monotonic()
    probe = handle._get_result(5, None)
    if probe.status.name == "RUNNING" and time.monotonic() - probe_started < 2:
        handle.cancel(reason="e2e cleanup")
        pytest.skip("The API server ignores wait_seconds (CHA-12880 isn't deployed)")

    calls = 0
    get_result = handle._get_result

    def counting(wait_seconds: int, deadline: float | None):
        nonlocal calls
        calls += 1
        return get_result(wait_seconds, deadline)

    handle._get_result = counting  # type: ignore[method-assign]
    assert handle.result(timeout=_RESULT_TIMEOUT) == "slept"
    # One held call covers the remaining ~15s; polling would take one per second.
    assert calls <= 2

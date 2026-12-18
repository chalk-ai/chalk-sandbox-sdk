"""The Temporal executor against a local Temporal dev server.

Every run waits with a timeout: a task sent to a queue nobody serves hangs
rather than fails.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import timedelta
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from temporalio import activity
from temporalio import workflow as temporal_workflow
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowFailureError
from temporalio.exceptions import (
    ActivityError,
    ApplicationError,
    CancelledError,
    TimeoutError,
)
from temporalio.testing import WorkflowEnvironment

from chalkcompute.workflows._definitions import define_task, define_workflow
from chalkcompute.workflows._temporal import build_task_runner_workflow, create_worker

_RUN_TIMEOUT = 60


# Defined through the internal helpers, not @cc.workflow, so pytest's exit doesn't
# try to deploy them.
def _queue_of_this_attempt() -> str:
    return activity.info().task_queue


routed_where = define_task(_queue_of_this_attempt, retries=0, timeout=None)


async def _local_where() -> str:
    return activity.info().task_queue


local_where = define_task(_local_where, retries=0, timeout=None)


async def _where_tasks_ran() -> list[str]:
    return [await local_where(), *await asyncio.gather(routed_where.submit())]


where_tasks_ran = define_workflow(_where_tasks_ran)

_attempts: dict[str, int] = {}


def _fails_twice(key: str) -> int:
    _attempts[key] = _attempts.get(key, 0) + 1
    if _attempts[key] < 3:
        raise ValueError(f"attempt {_attempts[key]} failed")
    return _attempts[key]


fails_twice = define_task(_fails_twice, retries=2, timeout=None)


def _sleeps(seconds: float) -> None:
    time.sleep(seconds)


sleeps_past_timeout = define_task(_sleeps, retries=0, timeout="1s")


async def _retried_and_timed_out(key: str) -> int:
    attempts = await fails_twice(key)
    await sleeps_past_timeout(3)
    return attempts


retried_and_timed_out = define_workflow(_retried_and_timed_out)


def _sync_until_cancelled(marker: str) -> None:
    Path(marker).write_text("started")
    try:
        while True:
            time.sleep(0.05)
    finally:
        Path(marker).write_text("stopped")


sync_until_cancelled = define_task(_sync_until_cancelled, retries=0, timeout=None)


async def _async_until_cancelled(marker: str) -> None:
    Path(marker).write_text("started")
    try:
        await asyncio.sleep(600)
    finally:
        Path(marker).write_text("stopped")


async_until_cancelled = define_task(_async_until_cancelled, retries=0, timeout=None)


async def _cancellable(marker: str, use_async: bool) -> None:
    if use_async:
        await async_until_cancelled(marker)
    else:
        await sync_until_cancelled(marker)


cancellable = define_workflow(_cancellable)


async def _needs_a_day(day: str) -> str:
    if day == "never":
        raise ValueError("no such day")
    return day


needs_a_day = define_workflow(_needs_a_day)


@pytest.fixture(scope="module")
def temporal() -> Iterator[tuple[asyncio.Runner, Client]]:
    with asyncio.Runner() as runner:
        env = runner.run(WorkflowEnvironment.start_local())
        try:
            yield runner, env.client
        finally:
            runner.run(env.shutdown())


def _queue() -> str:
    return f"chalkcompute-test-{uuid.uuid4()}"


async def _start(client: Client, name: str, task_queue: str, **kwargs: Any) -> Any:
    return await client.start_workflow(
        name, kwargs, id=f"{name}-{uuid.uuid4()}", task_queue=task_queue
    )


async def _wait_for_file(path: Path, content: str) -> None:
    deadline = time.monotonic() + _RUN_TIMEOUT
    while not (path.exists() and path.read_text() == content):
        assert time.monotonic() < deadline, f"{path} never read {content!r}"
        await asyncio.sleep(0.05)


def test_a_routed_task_runs_as_a_child_workflow_on_its_own_queue() -> None:
    cls = build_task_runner_workflow(routed_where)
    definition = temporal_workflow._Definition.from_class(cls)
    assert definition is not None
    assert definition.name == "chalk.task:_queue_of_this_attempt"
    assert definition.sandboxed is False


def test_body_and_task_workers_complete_a_run(temporal, monkeypatch) -> None:
    runner, client = temporal
    body_queue, task_queue = _queue(), _queue()
    monkeypatch.setattr(routed_where, "task_queue", task_queue)

    async def run() -> Any:
        body = create_worker(
            client,
            task_queue=body_queue,
            workflows=[where_tasks_ran],
            tasks=[local_where],
        )
        tasks = create_worker(
            client,
            task_queue=task_queue,
            workflows=[],
            tasks=[routed_where],
            task_runners=[routed_where],
        )
        async with body, tasks:
            handle = await _start(client, "_where_tasks_ran", body_queue)
            return await asyncio.wait_for(handle.result(), _RUN_TIMEOUT)

    assert runner.run(run()) == [body_queue, task_queue]


def test_a_routed_task_fails_when_no_worker_serves_its_queue(
    temporal, monkeypatch
) -> None:
    runner, client = temporal
    body_queue = _queue()
    monkeypatch.setattr(routed_where, "task_queue", _queue())
    monkeypatch.setattr(
        "chalkcompute.workflows._temporal._TASK_WORKER_STARTUP_ALLOWANCE",
        timedelta(seconds=2),
    )
    monkeypatch.setattr(routed_where, "timeout", timedelta(seconds=1))

    async def run() -> None:
        body = create_worker(
            client,
            task_queue=body_queue,
            workflows=[where_tasks_ran],
            tasks=[local_where],
        )
        async with body:
            handle = await _start(client, "_where_tasks_ran", body_queue)
            await asyncio.wait_for(handle.result(), _RUN_TIMEOUT)

    with pytest.raises(WorkflowFailureError):
        runner.run(run())


def test_task_retries_and_timeouts_apply(temporal) -> None:
    runner, client = temporal
    task_queue = _queue()
    key = str(uuid.uuid4())

    async def run() -> None:
        worker = create_worker(
            client,
            task_queue=task_queue,
            workflows=[retried_and_timed_out],
            tasks=[fails_twice, sleeps_past_timeout],
        )
        async with worker:
            handle = await _start(client, "_retried_and_timed_out", task_queue, key=key)
            await asyncio.wait_for(handle.result(), _RUN_TIMEOUT)

    with pytest.raises(WorkflowFailureError) as failure:
        runner.run(run())
    assert _attempts[key] == 3
    cause = failure.value.cause
    assert isinstance(cause, ActivityError) and cause.activity_type == "_sleeps"
    assert isinstance(cause.cause, TimeoutError)


@pytest.mark.parametrize("use_async", [False, True])
def test_a_cancel_reaches_the_running_task(temporal, tmp_path, use_async) -> None:
    runner, client = temporal
    task_queue = _queue()
    marker = tmp_path / "marker"

    async def run() -> Any:
        worker = create_worker(
            client,
            task_queue=task_queue,
            workflows=[cancellable],
            tasks=[sync_until_cancelled, async_until_cancelled],
        )
        async with worker:
            handle = await _start(
                client,
                "_cancellable",
                task_queue,
                marker=str(marker),
                use_async=use_async,
            )
            await _wait_for_file(marker, "started")
            await handle.cancel()
            with pytest.raises(WorkflowFailureError) as failure:
                await asyncio.wait_for(handle.result(), _RUN_TIMEOUT)
            assert isinstance(failure.value.cause, CancelledError)
            return (await handle.describe()).status

    assert runner.run(run()) == WorkflowExecutionStatus.CANCELED
    # The run closed only after the task had stopped.
    assert marker.read_text() == "stopped"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "missing a required argument: 'day'"),
        ({"day": "monday", "region": "west"}, "unexpected keyword argument 'region'"),
    ],
)
def test_input_that_does_not_match_the_parameters_fails_the_run(
    temporal, kwargs, message
) -> None:
    runner, client = temporal
    queue = _queue()

    async def run() -> None:
        async with create_worker(
            client, task_queue=queue, workflows=[needs_a_day], tasks=[]
        ):
            handle = await _start(client, "_needs_a_day", queue, **kwargs)
            await asyncio.wait_for(handle.result(), _RUN_TIMEOUT)

    with pytest.raises(WorkflowFailureError) as failed:
        runner.run(run())
    cause = failed.value.cause
    assert isinstance(cause, ApplicationError)
    assert cause.type == "InvalidWorkflowInput"
    assert message in str(cause)
    assert "(day)" in str(cause)


def test_an_exception_in_the_workflow_body_fails_the_run(temporal) -> None:
    runner, client = temporal
    queue = _queue()

    async def run() -> None:
        async with create_worker(
            client, task_queue=queue, workflows=[needs_a_day], tasks=[]
        ):
            handle = await _start(client, "_needs_a_day", queue, day="never")
            await asyncio.wait_for(handle.result(), _RUN_TIMEOUT)

    with pytest.raises(WorkflowFailureError) as failed:
        runner.run(run())
    assert "no such day" in str(failed.value.cause)

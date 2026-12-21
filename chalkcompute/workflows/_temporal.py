"""The Temporal executor: compiles definitions into Temporal workflows and activities.

Only workflow workers import this module, because it needs ``temporalio``.

A workflow becomes a Temporal workflow whose body runs with a
``_TemporalOrchestrator`` as the current executor, so each task call becomes an
activity. A task served by other workers (``task.task_queue`` set) runs instead as
a ``chalk.task:<name>`` child workflow on their queue: the dataplane scales a group
up while workflows are open on its queue, and a bare activity would not count.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import threading
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import FunctionType
from typing import Any, TypedDict

from temporalio import activity as temporal_activity
from temporalio import workflow as temporal_workflow
from temporalio.client import Client
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError
from temporalio.worker import Worker
from temporalio.workflow import ActivityCancellationType

from chalkcompute.workflows._context import TaskHandle, current_orchestrator_var
from chalkcompute.workflows._definitions import TaskDefinition, WorkflowDefinition

TASK_RUNNER_PREFIX = "chalk.task:"

# Retries belong to tasks. Retrying a whole workflow would re-run its body on any
# task failure.
_NO_WORKFLOW_RETRIES = RetryPolicy(maximum_attempts=1)

# Time a routed task's workers get to scale up from zero, on top of its attempts.
# Past it the call fails, rather than wait forever for workers that never start.
_TASK_WORKER_STARTUP_ALLOWANCE = timedelta(minutes=15)

# How often a running task heartbeats. A heartbeat's reply carries any pending
# cancel, so this also bounds how long a cancelled task keeps running. Keep it at
# or below the worker's heartbeat throttle, which caps how often they're sent.
_MAX_HEARTBEAT_INTERVAL = timedelta(seconds=5)


def _retry_delay(task: TaskDefinition[Any, Any]) -> timedelta:
    return task.retry_delay if task.retry_delay is not None else timedelta(seconds=1)


def _task_retry_policy(task: TaskDefinition[Any, Any]) -> RetryPolicy:
    # A constant delay, as in local runs, so _routed_task_schedule_to_close holds.
    return RetryPolicy(
        maximum_attempts=task.retries + 1,
        initial_interval=_retry_delay(task),
        backoff_coefficient=1.0,
    )


def _routed_task_schedule_to_close(task: TaskDefinition[Any, Any]) -> timedelta:
    return (
        task.timeout * (task.retries + 1)
        + _retry_delay(task) * task.retries
        + _TASK_WORKER_STARTUP_ALLOWANCE
    )


def _start_task_activity(
    task: TaskDefinition[Any, Any],
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
    *,
    schedule_to_close_timeout: timedelta | None = None,
) -> Any:
    return temporal_workflow.start_activity(
        task.name,
        args=[list(args), dict(kwargs)],
        start_to_close_timeout=task.timeout,
        schedule_to_close_timeout=schedule_to_close_timeout,
        heartbeat_timeout=task.heartbeat_timeout,
        retry_policy=_task_retry_policy(task),
        # A cancelled workflow closes only after its running tasks stop, so its
        # `finally` blocks don't race the tasks they clean up after.
        cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
    )


class _TemporalOrchestrator:
    """Turns the task calls of a running Temporal workflow into Temporal work."""

    def _start(
        self,
        task: TaskDefinition[Any, Any],
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if task.task_queue is None:
            return _start_task_activity(task, args, kwargs)
        # Scheduled now, like an activity, so submitted tasks run in parallel.
        return asyncio.ensure_future(
            temporal_workflow.execute_child_workflow(
                f"{TASK_RUNNER_PREFIX}{task.name}",
                args=[list(args), dict(kwargs)],
                task_queue=task.task_queue,
                # The activity inside the child retries; the child doesn't.
                retry_policy=_NO_WORKFLOW_RETRIES,
                # Fails the call when no worker ever serves the queue.
                execution_timeout=_routed_task_schedule_to_close(task),
            )
        )

    def run_task(
        self,
        task: TaskDefinition[Any, Any],
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> Awaitable[Any]:
        return self._start(task, args, kwargs)

    def submit_task(
        self,
        task: TaskDefinition[Any, Any],
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> TaskHandle[Any]:
        return TaskHandle(self._start(task, args, kwargs))


def _workflow_class(name: str, module: str, run: FunctionType) -> type:
    # temporalio rejects a run method whose qualname contains '<locals>', so the
    # class gets a module-level qualname.
    run.__qualname__ = f"{name}.run"
    run.__module__ = module
    cls = type(name, (), {"run": temporal_workflow.run(run)})
    cls.__module__ = module
    return cls


def _check_run_input(name: str, signature: inspect.Signature, kwargs: Any) -> None:
    """Fail the run when its input can't be passed to the workflow function.

    Calling the function with it would raise ``TypeError`` instead, which Temporal
    retries forever as a worker bug.
    """
    parameters = ", ".join(signature.parameters) or "none"
    if not isinstance(kwargs, dict):
        problem = f"it is a JSON {type(kwargs).__name__}, not an object"
    else:
        try:
            signature.bind(**kwargs)
            return
        except TypeError as e:
            problem = str(e)
    raise ApplicationError(
        f"Workflow {name!r} was started with input that doesn't match its "
        + f"parameters: {problem}. No tasks ran. Start it again with a JSON object "
        + f"of its arguments ({parameters}).",
        type="InvalidWorkflowInput",
        non_retryable=True,
    )


def build_workflow_class(definition: WorkflowDefinition[Any, Any]) -> type:
    """Compile a workflow into a Temporal workflow class.

    It runs unsandboxed: Temporal's import sandbox can't replay modules that import
    arbitrary user packages. The body must be deterministic instead, as documented.
    """

    signature = inspect.signature(definition.fn)

    # A run's input is one JSON object of the function's keyword arguments.
    async def run(self: Any, kwargs: dict[str, Any]) -> Any:
        _check_run_input(definition.name, signature, kwargs)
        token = current_orchestrator_var.set(_TemporalOrchestrator())
        try:
            return await definition.fn(**kwargs)
        finally:
            current_orchestrator_var.reset(token)

    cls = _workflow_class(
        f"ChalkWorkflow_{definition.name}", definition.fn.__module__, run
    )
    return temporal_workflow.defn(name=definition.name, sandboxed=False)(cls)


def build_task_runner_workflow(task: TaskDefinition[Any, Any]) -> type:
    """Compile the child workflow that runs a routed task on its own workers' queue."""

    async def run(self: Any, args: list[Any], kwargs: dict[str, Any]) -> Any:
        return await _start_task_activity(
            task,
            args,
            kwargs,
            schedule_to_close_timeout=_routed_task_schedule_to_close(task),
        )

    cls = _workflow_class(f"ChalkTaskRunner_{task.name}", task.fn.__module__, run)
    return temporal_workflow.defn(
        name=f"{TASK_RUNNER_PREFIX}{task.name}", sandboxed=False
    )(cls)


def _heartbeat_interval(task: TaskDefinition[Any, Any]) -> timedelta:
    if task.heartbeat_timeout is None:
        return _MAX_HEARTBEAT_INTERVAL
    return min(task.heartbeat_timeout / 3, _MAX_HEARTBEAT_INTERVAL)


async def _heartbeat_until_cancelled(interval: timedelta) -> None:
    while True:
        await asyncio.sleep(interval.total_seconds())
        temporal_activity.heartbeat()


def _heartbeat_until_stopped(
    context: contextvars.Context, interval: timedelta, stop: threading.Event
) -> None:
    # A thread of its own beside the task's, so a task that never yields still
    # heartbeats. The copied context is the task's, where the activity API works.
    while not stop.wait(interval.total_seconds()):
        try:
            context.run(temporal_activity.heartbeat)
        except RuntimeError:
            # The activity finished between the wait and the heartbeat.
            return


def build_activity(task: TaskDefinition[Any, Any]) -> Callable[..., Any]:
    """Compile a task into a Temporal activity.

    The activity heartbeats for as long as the task runs. That is how a cancel
    reaches the task: an async task gets ``asyncio.CancelledError`` at its next
    await, a sync one ``temporalio.exceptions.CancelledError`` in its thread.
    """
    interval = _heartbeat_interval(task)
    if task.is_async:

        @temporal_activity.defn(name=task.name)
        async def run_async(args: list[Any], kwargs: dict[str, Any]) -> Any:
            beating = asyncio.ensure_future(_heartbeat_until_cancelled(interval))
            try:
                return await task.fn(*args, **kwargs)
            finally:
                beating.cancel()

        return run_async

    @temporal_activity.defn(name=task.name)
    def run_sync(args: list[Any], kwargs: dict[str, Any]) -> Any:
        stop = threading.Event()
        threading.Thread(
            target=_heartbeat_until_stopped,
            args=(contextvars.copy_context(), interval, stop),
            name=f"chalk-task-heartbeat-{task.name}",
            daemon=True,
        ).start()
        try:
            return task.fn(*args, **kwargs)
        finally:
            stop.set()

    return run_sync


class _WorkerShutdownOptions(TypedDict, total=False):
    graceful_shutdown_timeout: timedelta


def create_worker(
    client: Client,
    *,
    task_queue: str,
    workflows: Iterable[WorkflowDefinition[Any, Any]],
    tasks: Iterable[TaskDefinition[Any, Any]],
    task_runners: Iterable[TaskDefinition[Any, Any]] = (),
    max_concurrent_tasks: int = 16,
    graceful_shutdown_timeout: timedelta | None = None,
) -> Worker:
    """A Temporal worker for ``workflows`` and ``tasks``, plus the child workflows
    that run ``task_runners`` routed to this queue."""
    shutdown_options: _WorkerShutdownOptions = (
        {"graceful_shutdown_timeout": graceful_shutdown_timeout}
        if graceful_shutdown_timeout is not None
        else {}
    )
    return Worker(
        client,
        task_queue=task_queue,
        workflows=[
            *(build_workflow_class(w) for w in workflows),
            *(build_task_runner_workflow(t) for t in task_runners),
        ],
        activities=[build_activity(t) for t in tasks],
        activity_executor=ThreadPoolExecutor(max_workers=max_concurrent_tasks),
        # Claim only tasks a thread can start now, so the rest stay free for
        # other workers instead of timing out in this one's queue.
        max_concurrent_activities=max_concurrent_tasks,
        # Applies to tasks without a heartbeat_timeout; see _MAX_HEARTBEAT_INTERVAL.
        default_heartbeat_throttle_interval=_MAX_HEARTBEAT_INTERVAL,
        # An exception from a workflow body fails the run. Temporal would otherwise
        # retry the body forever, waiting for a fixed worker, and a version's code
        # never changes.
        workflow_failure_exception_types=[Exception],
        **shutdown_options,
    )

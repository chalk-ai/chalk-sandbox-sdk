"""The executor a task call goes to, and the in-process one.

A workflow body calls tasks without knowing where it runs. Each call looks up the
executor in ``current_orchestrator_var``: run locally, it is a
``LocalOrchestrator``; in a workflow worker, the Temporal executor.
"""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Awaitable, Callable, Coroutine, Generator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

if TYPE_CHECKING:
    from chalkcompute.workflows._definitions import TaskDefinition

R = TypeVar("R")


class TaskHandle(Generic[R]):
    """A task started with ``task.submit(...)`` inside a workflow.

    Await it for the task's result.
    """

    def __init__(self, awaitable: Awaitable[R]) -> None:
        self._awaitable = awaitable

    def __await__(self) -> Generator[Any, None, R]:
        return self._awaitable.__await__()


class WorkflowOrchestrator(Protocol):
    """Runs the task calls a workflow body makes."""

    def run_task(
        self,
        task: TaskDefinition[Any, Any],
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> Awaitable[Any]: ...

    def submit_task(
        self,
        task: TaskDefinition[Any, Any],
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> TaskHandle[Any]: ...


current_orchestrator_var: contextvars.ContextVar[WorkflowOrchestrator | None] = (
    contextvars.ContextVar("chalkcompute_workflow_orchestrator", default=None)
)


def current_orchestrator() -> WorkflowOrchestrator | None:
    return current_orchestrator_var.get()


async def run_locally(
    fn: Callable[..., Coroutine[Any, Any, Any]],
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
) -> Any:
    """Run a workflow body in this process, with its tasks in this process too."""
    token = current_orchestrator_var.set(LocalOrchestrator())
    try:
        return await fn(*args, **kwargs)
    finally:
        current_orchestrator_var.reset(token)


class LocalOrchestrator:
    """Runs tasks in this process, retrying them as their ``retries`` allow.

    Used when a workflow is awaited directly, as in local runs and tests.
    """

    async def _execute(
        self,
        task: TaskDefinition[Any, Any],
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> Any:
        attempts = task.retries + 1
        last_error: BaseException | None = None
        for attempt in range(attempts):
            try:
                if task.is_async:
                    return await task.fn(*args, **kwargs)
                # In a thread, so other submitted tasks keep running meanwhile, as
                # they do on a worker.
                return await asyncio.to_thread(task.fn, *args, **kwargs)
            except Exception as e:
                last_error = e
                if attempt + 1 < attempts and task.retry_delay is not None:
                    await asyncio.sleep(task.retry_delay.total_seconds())
        assert last_error is not None
        raise last_error

    def run_task(
        self,
        task: TaskDefinition[Any, Any],
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> Awaitable[Any]:
        return self._execute(task, args, kwargs)

    def submit_task(
        self,
        task: TaskDefinition[Any, Any],
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> TaskHandle[Any]:
        return TaskHandle(asyncio.ensure_future(self._execute(task, args, kwargs)))

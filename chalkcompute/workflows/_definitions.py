"""Workflow and task definitions, and the registries a worker serves them from."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Coroutine, Mapping, Sequence
from datetime import timedelta
from types import FunctionType
from typing import Any, Generic, ParamSpec, TypeVar, cast

from chalkcompute.workflows._context import (
    TaskHandle,
    current_orchestrator,
    run_locally,
)

P = ParamSpec("P")
R = TypeVar("R")

_DEFAULT_TASK_TIMEOUT = timedelta(minutes=10)

_DURATION_PART = re.compile(r"(\d+)(ms|w|d|h|m|s)")
_DURATION_UNITS = {
    "w": timedelta(weeks=1),
    "d": timedelta(days=1),
    "h": timedelta(hours=1),
    "m": timedelta(minutes=1),
    "s": timedelta(seconds=1),
    "ms": timedelta(milliseconds=1),
}


def parse_duration(name: str, value: str | timedelta) -> timedelta:
    """Read a duration such as ``"10m"`` or ``"1h30m"``, or a ``timedelta``."""
    if isinstance(value, timedelta):
        duration = value
    elif isinstance(value, str) and re.fullmatch(
        f"(?:{_DURATION_PART.pattern})+", value
    ):
        duration = sum(
            (
                int(n) * _DURATION_UNITS[unit]
                for n, unit in _DURATION_PART.findall(value)
            ),
            timedelta(0),
        )
    else:
        raise ValueError(
            f"{name} must be a duration such as '30s', '10m' or '1h30m', or a "
            + f"timedelta, got {value!r}"
        )
    if duration <= timedelta(0):
        raise ValueError(f"{name} must be greater than 0, got {value!r}")
    return duration


def _location(fn: Callable[..., Any]) -> tuple[str, str]:
    """The file and qualified name a definition comes from."""
    function = cast(FunctionType, fn)
    return function.__code__.co_filename, function.__qualname__


class TaskDefinition(Generic[P, R]):
    """A unit of work a workflow calls.

    Calling a task returns an awaitable of its result. Inside a running workflow
    the call goes to the workflow's executor; outside one, the function runs in
    this process. ``.fn`` is the undecorated function.
    """

    def __init__(
        self,
        fn: Callable[P, Any],
        *,
        name: str,
        retries: int,
        timeout: timedelta,
        retry_delay: timedelta | None = None,
        heartbeat_timeout: timedelta | None = None,
    ) -> None:
        self.fn = fn
        self.name = name
        self.retries = retries
        self.timeout = timeout
        self.retry_delay = retry_delay
        self.heartbeat_timeout = heartbeat_timeout
        self.description = inspect.getdoc(fn)
        # Queue of the workers serving this task when they aren't the workflow's
        # own. A worker sets it at startup from its routes.
        self.task_queue: str | None = None
        self.is_async = inspect.iscoroutinefunction(fn)
        self.filename, self.qualname = _location(fn)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Coroutine[Any, Any, R]:
        orchestrator = current_orchestrator()
        if orchestrator is None:
            return self._call_plain(args, kwargs)
        return self._await(orchestrator.run_task(self, args, kwargs))

    def submit(self, *args: P.args, **kwargs: P.kwargs) -> TaskHandle[R]:
        """Start the task without waiting for it, inside a workflow.

        Await the handle, for example with ``asyncio.gather``, for the result.
        """
        orchestrator = current_orchestrator()
        if orchestrator is None:
            raise RuntimeError(
                f"Task {self.name!r}: .submit() works only inside a @workflow. "
                + "Outside one, call the task directly."
            )
        return orchestrator.submit_task(self, args, kwargs)

    async def _call_plain(self, args: Sequence[Any], kwargs: Mapping[str, Any]) -> R:
        fn = cast("Callable[..., Any]", self.fn)
        if self.is_async:
            return await fn(*args, **kwargs)
        return fn(*args, **kwargs)

    @staticmethod
    async def _await(awaitable: Any) -> R:
        return await awaitable

    def __repr__(self) -> str:
        return f"TaskDefinition({self.name!r})"


class WorkflowDefinition(Generic[P, R]):
    """An async function that calls tasks.

    Awaiting it runs it in this process, with its tasks in this process too.
    """

    def __init__(self, fn: Callable[P, Coroutine[Any, Any, R]], *, name: str) -> None:
        self.fn = fn
        self.name = name
        self.description = inspect.getdoc(fn)
        self.filename, self.qualname = _location(fn)

    async def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        if current_orchestrator() is not None:
            # One workflow awaiting another runs it inline, so its tasks stay
            # task calls of the running workflow.
            return await self.fn(*args, **kwargs)
        return await run_locally(self.fn, args, kwargs)

    def __repr__(self) -> str:
        return f"WorkflowDefinition({self.name!r})"


WORKFLOW_REGISTRY: dict[str, WorkflowDefinition[Any, Any]] = {}
TASK_REGISTRY: dict[str, TaskDefinition[Any, Any]] = {}


def _register(registry: dict[str, Any], entry: Any, kind: str) -> None:
    existing = registry.get(entry.name)
    # Re-running the same definition, as a notebook cell does, replaces it.
    if existing is not None and (existing.qualname, existing.filename) != (
        entry.qualname,
        entry.filename,
    ):
        raise ValueError(
            f"Two {kind}s are named {entry.name!r}: {existing.qualname} in "
            + f"{existing.filename} and {entry.qualname} in {entry.filename}. "
            + "Rename one of the functions."
        )
    registry[entry.name] = entry


def define_task(
    fn: Callable[..., Any], *, retries: int, timeout: str | timedelta | None
) -> TaskDefinition[Any, Any]:
    if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
        raise ValueError(
            f"retries must be a whole number of 0 or more, got {retries!r}"
        )
    definition = TaskDefinition(
        fn,
        name=cast(FunctionType, fn).__name__,
        retries=retries,
        timeout=_DEFAULT_TASK_TIMEOUT
        if timeout is None
        else parse_duration("timeout", timeout),
    )
    _register(TASK_REGISTRY, definition, "task")
    return definition


def define_workflow(
    fn: Callable[..., Coroutine[Any, Any, Any]],
) -> WorkflowDefinition[Any, Any]:
    if not inspect.iscoroutinefunction(fn):
        raise TypeError(
            f"@workflow function {_location(fn)[1]!r} must be 'async def', because "
            + "it awaits its tasks. Put blocking work in a @task, which can be sync."
        )
    definition = WorkflowDefinition(fn, name=cast(FunctionType, fn).__name__)
    _register(WORKFLOW_REGISTRY, definition, "workflow")
    return definition

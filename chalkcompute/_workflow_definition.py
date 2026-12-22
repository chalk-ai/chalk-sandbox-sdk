"""The ``@workflow`` and ``@task`` decorators, and when their deploys happen.

Decorators only register. A workflow deploys on ``.deploy()``, on its first
``.run()`` / ``.defer()``, or at interpreter exit if neither happened: by then
every task it uses has been defined.
"""

from __future__ import annotations

import enum
import functools
import inspect
import multiprocessing
import os
import sys
import threading
import weakref
from collections.abc import Callable, Coroutine, Mapping, Sequence
from concurrent.futures import Future, wait
from dataclasses import KW_ONLY, dataclass, field, replace
from datetime import timedelta
from typing import Any, Generic, Literal, ParamSpec, TypeVar, overload

from chalkcompute._chalk_identity import ChalkIdentity
from chalkcompute._async_utils import _has_running_event_loop, _run_in_worker_thread
from chalkcompute._connect import ConnectClient, ConnectError
from chalkcompute._function import (
    _REMOTE_ENV_VAR,
    _failed_exit_workflow_deployments,
    _normalize_schedule,
)
from chalkcompute._image import Image
from chalkcompute._remote_workflow import RemoteWorkflow, WorkflowRunHandle, _json_input
from chalkcompute._workflow_deployment import (
    DEFAULT_SCHEDULE_NAME,
    Resources,
    get_or_create_workflow,
    prepare_workflow_deployment,
)
from chalkcompute.workflows._definitions import (
    TASK_REGISTRY,
    TaskDefinition,
    WorkflowDefinition,
    define_task,
    define_workflow,
    parse_duration,
)

P = ParamSpec("P")
R = TypeVar("R")

# The server sets this in every workflow worker container.
_WORKER_ENV_VAR = "CHALK_WORKFLOW_WORKER"


@dataclass(frozen=True)
class Schedule:
    """When a workflow runs by itself, and with what.

    Pass one as ``@workflow(schedule=...)``, or several as ``@workflow(schedules=[...])``.

    Parameters
    ----------
    schedule
        A five-field crontab, evaluated in UTC, such as ``"0 6 * * *"``, or a
        duration such as ``"6h"`` or ``"1d"``.
    name
        Names the schedule within the workflow, and labels its runs. Defaults to
        ``"default"``; a workflow's schedules need different names. Chalk checks
        which names it accepts when the workflow is deployed.
    inputs
        The workflow's keyword arguments for every scheduled run. They must be
        JSON values, and cover every parameter without a default.
    timeout
        Maximum duration of each scheduled run, such as ``"2h"``. Defaults to the
        workflow's ``timeout``; with neither, scheduled runs have no time limit.
    overlap
        What a firing does while this schedule's previous run is still open:
        ``"skip"`` (the default) starts nothing, ``"allow_all"`` starts another run.

    Examples
    --------
    >>> import chalkcompute as cc
    >>> @cc.workflow(
    ...     schedule=cc.Schedule("0 6 * * *", inputs={"region": "eu"}, timeout="2h"),
    ... )
    ... async def nightly(region: str) -> int: ...
    """

    schedule: str
    _: KW_ONLY
    name: str | None = None
    inputs: Mapping[str, Any] | None = None
    timeout: str | timedelta | None = None
    overlap: Literal["skip", "allow_all"] | None = None

    def __post_init__(self) -> None:
        normalized = _normalize_schedule(self.schedule, owner="schedule")
        if normalized is None:
            raise TypeError("schedule must be a string")
        object.__setattr__(self, "schedule", normalized)
        # The server owns which names are valid, so they can change without an SDK release.
        if self.name is not None and not isinstance(self.name, str):
            raise TypeError(f"name must be a string, got {type(self.name).__name__}")
        if self.inputs is not None:
            if not isinstance(self.inputs, Mapping) or not all(
                isinstance(key, str) for key in self.inputs
            ):
                raise TypeError(
                    "inputs must be a dict of the workflow's keyword arguments, got "
                    + f"{self.inputs!r}"
                )
            object.__setattr__(self, "inputs", _json_input(self.inputs))
        if self.timeout is not None:
            object.__setattr__(self, "timeout", parse_duration("timeout", self.timeout))
        if self.overlap not in (None, "skip", "allow_all"):
            raise ValueError(
                f"overlap must be 'skip' or 'allow_all', got {self.overlap!r}"
            )


def _resolve_schedules(
    schedule: str | Schedule | None,
    schedules: Sequence[Schedule] | None,
    fn: Callable[..., Any],
) -> tuple[Schedule, ...]:
    """Name ``fn``'s schedules and check that each can start it.

    Checked when the workflow is defined, so a schedule that could never start a
    run fails at import and not at its first firing.
    """
    name = getattr(fn, "__name__", "workflow")
    if schedule is not None and schedules is not None:
        raise TypeError(
            f"Workflow {name!r} sets both schedule= and schedules=. The workflow was "
            + "not defined. Pass one schedule as schedule=, or all of them as schedules=."
        )
    if schedule is not None:
        if isinstance(schedule, str):
            schedule = Schedule(schedule)
        if not isinstance(schedule, Schedule):
            raise TypeError(
                f"Workflow {name!r} schedule must be a string or a Schedule, got "
                + f"{type(schedule).__name__}. The workflow was not defined."
            )
        declared: Sequence[Schedule] = [schedule]
    elif schedules is not None:
        if isinstance(schedules, (str, Schedule)) or not isinstance(
            schedules, Sequence
        ):
            raise TypeError(
                f"Workflow {name!r} schedules must be a list of Schedule, got "
                + f"{type(schedules).__name__}. The workflow was not defined. Pass a "
                + "single schedule as schedule=."
            )
        for item in schedules:
            if not isinstance(item, Schedule):
                example = (
                    f"Schedule({item!r}, name=...)"
                    if isinstance(item, str)
                    else "Schedule(...)"
                )
                raise TypeError(
                    f"Workflow {name!r} schedules must each be a Schedule, got "
                    + f"{type(item).__name__}. The workflow was not defined. Pass "
                    + f"chalkcompute.{example}."
                )
        declared = schedules
    else:
        return ()

    signature = inspect.signature(fn)
    resolved: list[Schedule] = []
    seen: set[str] = set()
    for item in declared:
        if item.name is None:
            item = replace(item, name=DEFAULT_SCHEDULE_NAME)
        assert item.name is not None
        if item.name in seen:
            raise ValueError(
                f"Workflow {name!r} has two schedules named {item.name!r}. The workflow "
                + "was not defined. Give each schedule its own name=."
            )
        seen.add(item.name)
        # Parameters with defaults take them, as in a call.
        try:
            signature.bind(**(item.inputs or {}))
        except TypeError as e:
            parameters = ", ".join(signature.parameters) or "none"
            raise ValueError(
                f"Workflow {name!r} can't run on its schedule {item.name!r}: {e}. "
                + "The workflow was not defined. Set the Schedule's inputs to match "
                + f"its parameters ({parameters})."
            ) from None
        resolved.append(item)
    return tuple(resolved)


@dataclass(frozen=True)
class WorkflowVersionInfo:
    """A deployed version of a workflow."""

    id: str
    """Unique identifier of the workflow version."""

    workflow_name: str
    """Name the workflow is registered under."""

    version: int
    """Version number, counting up from 1 for each workflow."""

    reused_version: bool
    """Whether nothing had changed, so the current version was kept."""

    schedules: Mapping[str, str] = field(default_factory=dict)
    """The workflow's schedules after the deploy: each name and the five-field crontab, in UTC,
    it fires on. Empty without schedules."""


class _DeployState(enum.Enum):
    PENDING = enum.auto()
    DEPLOYING = enum.auto()
    DEPLOYED = enum.auto()
    FAILED = enum.auto()


# Workflows to deploy at exit unless they leave PENDING first. Keyed by name, so
# a redefined workflow replaces the earlier one.
_exit_workflows: dict[str, Workflow[Any, Any]] = {}
_main_pid = os.getpid()
_task_resources: weakref.WeakKeyDictionary[TaskDefinition[Any, Any], Resources] = (
    weakref.WeakKeyDictionary()
)


class Workflow(Generic[P, R]):
    """A function decorated with :func:`workflow`.

    Calling it (``await nightly(day="...")``) runs the workflow and its tasks in
    this process. ``.run()`` and ``.defer()`` run it on Chalk, deploying it first
    if this process hasn't yet.
    """

    def __init__(
        self,
        definition: WorkflowDefinition[P, R],
        resources: Resources,
        schedules: Sequence[Schedule] = (),
        timeout: timedelta | None = None,
    ) -> None:
        self._definition = definition
        self._resources = resources
        self._schedules = tuple(schedules)
        self._timeout = timeout
        self._client = ConnectClient()
        self._lock = threading.Lock()
        self._state = _DeployState.PENDING
        # The latest deploy, in flight or finished. None while PENDING.
        self._deployment: Future[WorkflowVersionInfo] | None = None
        # Containers import this file to run it, and must not deploy it again.
        self._in_container = bool(
            os.environ.get(_WORKER_ENV_VAR) or os.environ.get(_REMOTE_ENV_VAR)
        )
        functools.update_wrapper(self, definition.fn)

    @property
    def name(self) -> str:
        """Name the workflow is registered under."""
        return self._definition.name

    @property
    def fn(self) -> Callable[P, Coroutine[Any, Any, R]]:
        """The undecorated function."""
        return self._definition.fn

    def __repr__(self) -> str:
        return f"Workflow({self.name!r}, {self._state.name.lower()})"

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Coroutine[Any, Any, R]:
        return self._definition(*args, **kwargs)

    def deploy(
        self, *, poll_interval: float = 0.5, build_timeout: float = 600.0
    ) -> WorkflowVersionInfo | None:
        """Deploy the workflow and its tasks, and wait until new runs use them.

        Always asks the server, which keeps the current version when nothing
        changed. Returns the version, or None inside a Chalk container, where
        this does nothing.

        Parameters
        ----------
        poll_interval
            Seconds between checks on an image build, and between retries.
        build_timeout
            Maximum seconds to wait for uploads and image builds.
        """
        if self._in_container:
            return None
        while True:
            with self._lock:
                if self._state is not _DeployState.DEPLOYING:
                    own = self._begin_deploy()
                    break
                in_flight = self._deployment
            assert in_flight is not None
            wait([in_flight])
        return self._finish_deploy(own, poll_interval, build_timeout)

    def _ensure_deployed(self) -> WorkflowVersionInfo:
        """Return this process's deployed version, deploying or waiting for it.

        Callers that arrive during a deploy share it, including its failure. A
        call after a failure tries again.
        """
        own = None
        with self._lock:
            shared = self._deployment
            if shared is None or self._state is _DeployState.FAILED:
                own = shared = self._begin_deploy()
        if own is not None:
            return self._finish_deploy(own)
        return shared.result()

    def _begin_deploy(self) -> Future[WorkflowVersionInfo]:
        """Claim the next deploy. Call with the lock held."""
        self._state = _DeployState.DEPLOYING
        self._deployment = Future()
        return self._deployment

    def _finish_deploy(
        self,
        deployment: Future[WorkflowVersionInfo],
        poll_interval: float = 0.5,
        build_timeout: float = 600.0,
    ) -> WorkflowVersionInfo:
        try:
            version = self._deploy(poll_interval, build_timeout)
        except BaseException as exc:
            with self._lock:
                self._state = _DeployState.FAILED
            deployment.set_exception(exc)
            raise
        with self._lock:
            self._state = _DeployState.DEPLOYED
        deployment.set_result(version)
        return version

    def _deploy(
        self, poll_interval: float, build_timeout: float
    ) -> WorkflowVersionInfo:
        # A worker registers every task its imports define, so deploy them all.
        # Working out which ones the body calls could miss one, and a missed
        # task would run on the workflow's hardware instead of its own.
        tasks = list(TASK_REGISTRY.values())
        ensured = get_or_create_workflow(
            self._client,
            prepare_workflow_deployment(
                self._definition,
                self._resources,
                [(task, _task_resources.get(task, Resources())) for task in tasks],
                schedules=self._schedules,
                timeout=self._timeout,
            ),
            poll_interval=poll_interval,
            timeout=build_timeout,
        )
        version = ensured.version
        if version is None:
            raise ConnectError("GetOrCreateWorkflow response omitted the version")
        return WorkflowVersionInfo(
            id=version.id,
            workflow_name=version.workflow_name,
            version=version.version,
            reused_version=ensured.reused_version,
            schedules={
                active.name: active.cron
                for active in (
                    ensured.workflow.active_schedules if ensured.workflow else []
                )
            },
        )

    def with_options(
        self,
        *,
        workflow_id: str | None = None,
        if_running: Literal["fail", "return_existing"] | None = None,
        if_closed: Literal["allow", "reject"] | None = None,
    ) -> _ConfiguredWorkflow:
        """Return a starter whose ``.defer()`` and ``.run()`` use these options.

        The options are those of :meth:`RemoteWorkflow.with_options`. Runs it
        starts share this workflow's deploy.
        """
        return _ConfiguredWorkflow(
            self,
            RemoteWorkflow(self.name, client=self._client).with_options(
                workflow_id=workflow_id, if_running=if_running, if_closed=if_closed
            ),
        )

    def defer(self, **input: Any) -> Any:
        """Start a run on Chalk and return its :class:`WorkflowRunHandle`.

        Deploys the workflow first if this process hasn't. The run uses the
        version this process deployed, even if someone else deploys meanwhile.
        The keyword arguments are the workflow's input, as for
        :meth:`RemoteWorkflow.defer`; set start options with :meth:`with_options`.

        Chalk imports this file to run it, so put calls that should happen only
        on your machine under ``if __name__ == "__main__":``.

        Inside a running event loop this returns an awaitable.
        """
        return self.with_options().defer(**input)

    def run(self, **input: Any) -> Any:
        """Run the workflow on Chalk and return its result.

        The same as ``.defer(...).result()``.
        """
        return self.with_options().run(**input)

    def _start(
        self, remote: RemoteWorkflow, input: dict[str, Any]
    ) -> WorkflowRunHandle:
        # Built first, so bad input fails before a deploy that can take minutes.
        request = remote._start_request(input)
        if not self._in_container:
            request.workflow_version_id = self._ensure_deployed().id
        return remote._start(request)


class _ConfiguredWorkflow:
    """A :class:`Workflow` with start options, from :meth:`Workflow.with_options`."""

    def __init__(self, workflow: Workflow[Any, Any], remote: RemoteWorkflow) -> None:
        self._workflow = workflow
        self._remote = remote

    def defer(self, **input: Any) -> Any:
        """Start a run with these options. See :meth:`Workflow.defer`."""
        if _has_running_event_loop():
            return _run_in_worker_thread(self._workflow._start, self._remote, input)
        return self._workflow._start(self._remote, input)

    def run(self, **input: Any) -> Any:
        """Run with these options and return the result. See :meth:`Workflow.run`."""
        if _has_running_event_loop():
            return _run_in_worker_thread(self._run, input)
        return self._run(input)

    def _run(self, input: dict[str, Any]) -> Any:
        return self._workflow._start(self._remote, input).result()


def _deploy_pending_workflows() -> None:
    """Deploy workflows that were defined but never deployed or run.

    Failures are printed, and the exit status set, by the reporter that
    ``@function`` deployments use.
    """
    if getattr(sys, "last_value", None) is not None:
        # The script crashed, maybe before defining every task. Deploying what
        # exists could replace a working version with a broken one. Python
        # doesn't record a sys.exit() the same way, so that still deploys.
        return
    if os.getpid() != _main_pid or multiprocessing.parent_process() is not None:
        # Forked and spawned children also end here; the parent deploys.
        return
    for workflow in list(_exit_workflows.values()):
        if workflow._state is not _DeployState.PENDING:
            continue
        try:
            workflow.deploy()
        except BaseException as exc:
            _failed_exit_workflow_deployments.append((workflow.name, workflow.fn, exc))


# Unlike ``atexit``, this runs while Python still allows new threads.
getattr(threading, "_register_atexit")(_deploy_pending_workflows)


@overload
def workflow(fn: Callable[P, Coroutine[Any, Any, R]], /) -> Workflow[P, R]: ...


@overload
def workflow(
    *,
    image: Image | None = None,
    cpu: str | int | float | None = None,
    memory: str | None = None,
    gpu: str | None = None,
    chalk_identity: bool | ChalkIdentity | None = None,
    timeout: str | timedelta | None = None,
    schedule: str | Schedule | None = None,
    schedules: Sequence[Schedule] | None = None,
) -> Callable[[Callable[P, Coroutine[Any, Any, R]]], Workflow[P, R]]: ...


def workflow(
    fn: Callable[..., Coroutine[Any, Any, Any]] | None = None,
    /,
    *,
    image: Image | None = None,
    cpu: str | int | float | None = None,
    memory: str | None = None,
    gpu: str | None = None,
    chalk_identity: bool | ChalkIdentity | None = None,
    timeout: str | timedelta | None = None,
    schedule: str | Schedule | None = None,
    schedules: Sequence[Schedule] | None = None,
) -> Any:
    """Mark an async function as a durable workflow that calls ``@task`` functions.

    Parameters
    ----------
    image
        Image for the workflow's workers, with the packages your code imports.
        Chalk adds the workflow runtime. Defaults to ``Image.debian_slim()``.
    cpu
        CPU request for the workflow's workers, such as ``"2"`` or ``"500m"``.
    memory
        Memory request for the workflow's workers, such as ``"2Gi"``.
    gpu
        GPU for the workflow's workers, such as ``"nvidia-l4"``.
    chalk_identity
        Give the workflow's workers Chalk credentials for the principal that
        deployed it: ``True``, or a :class:`ChalkIdentity`. Code there calls Chalk
        with no other setup. Its tasks inherit it unless they set their own.
    timeout
        Maximum duration of each run, such as ``"4h"``, counted from its start and
        including the time it waits for workers. Unset, runs have no time limit.
    schedule
        Run the workflow on a schedule: a crontab or duration such as ``"3h"``, or
        a :class:`Schedule` with the inputs, timeout and overlap policy of the runs
        it starts. Its inputs must cover every parameter without a default.
    schedules
        Several schedules, each a :class:`Schedule` with its own ``name=``. Pass
        ``schedule=`` or ``schedules=``, not both.

        Schedules come from the code: each deploy sets them, and a schedule
        removed from the code is removed on the next deploy.

    Examples
    --------
    >>> import chalkcompute as cc
    >>> @cc.task(retries=2, timeout="10m")
    ... def fetch(day: str) -> list[int]:
    ...     return [1, 2, 3]
    >>> @cc.workflow
    ... async def nightly(day: str) -> int:
    ...     return len(await fetch(day))
    >>> if __name__ == "__main__":
    ...     nightly.run(day="2026-11-03")

    Run it every three hours, or on two schedules with their own inputs:

    >>> @cc.workflow(schedule="3h")
    ... async def refresh_features() -> None: ...
    >>> @cc.workflow(
    ...     schedules=[
    ...         cc.Schedule("3h", name="incremental", inputs={"mode": "incremental"}),
    ...         cc.Schedule("0 0 * * *", name="full", inputs={"mode": "full"}),
    ...     ],
    ... )
    ... async def refresh(mode: str) -> None: ...
    """
    resources = Resources.create(
        image=image, cpu=cpu, memory=memory, gpu=gpu, chalk_identity=chalk_identity
    )
    run_timeout = None if timeout is None else parse_duration("timeout", timeout)

    def decorator(f: Callable[..., Coroutine[Any, Any, Any]]) -> Workflow[Any, Any]:
        # Checked before registering, so a rejected workflow leaves nothing behind.
        resolved = _resolve_schedules(schedule, schedules, f)
        result = Workflow(define_workflow(f), resources, resolved, run_timeout)
        if not result._in_container:
            _exit_workflows[result.name] = result
        return result

    return decorator if fn is None else decorator(fn)


@overload
def task(fn: Callable[P, Coroutine[Any, Any, R]], /) -> TaskDefinition[P, R]: ...


@overload
def task(fn: Callable[P, R], /) -> TaskDefinition[P, R]: ...


@overload
def task(
    *,
    retries: int = 0,
    timeout: str | timedelta | None = None,
    image: Image | None = None,
    cpu: str | int | float | None = None,
    memory: str | None = None,
    gpu: str | None = None,
    chalk_identity: bool | ChalkIdentity | None = None,
) -> Callable[[Callable[P, Any]], TaskDefinition[P, Any]]: ...


def task(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    retries: int = 0,
    timeout: str | timedelta | None = None,
    image: Image | None = None,
    cpu: str | int | float | None = None,
    memory: str | None = None,
    gpu: str | None = None,
    chalk_identity: bool | ChalkIdentity | None = None,
) -> Any:
    """Mark a function as a task: a unit of work a workflow calls and can retry.

    A task takes the options it leaves unset (``image``, ``cpu``, ``memory``,
    ``gpu`` and ``chalk_identity``) from the workflow. When they then match the
    workflow's, it runs on the workflow's workers. Otherwise it runs on separate
    workers, shared with tasks whose options match its own. Every worker imports the whole file, so import packages that only
    this task's image has inside the task.

    Parameters
    ----------
    retries
        Number of retries after the first failed attempt.
    timeout
        Maximum duration of one attempt, such as ``"10m"``. Defaults to 10 minutes.
    image
        Image for this task's workers.
    cpu
        CPU request for this task's workers, such as ``"2"`` or ``"500m"``.
    memory
        Memory request for this task's workers, such as ``"16Gi"``.
    gpu
        GPU for this task's workers, such as ``"nvidia-l4"``.
    chalk_identity
        Give this task's workers Chalk credentials for the principal that deployed
        the workflow: ``True``, or a :class:`ChalkIdentity`. ``False`` gives them
        none, even when the workflow sets it. Unset, the task inherits the
        workflow's. To keep credentials to the tasks that need them, set it on
        those tasks and not on the workflow.
    """
    resources = Resources.create(
        image=image, cpu=cpu, memory=memory, gpu=gpu, chalk_identity=chalk_identity
    )

    def decorator(f: Callable[..., Any]) -> TaskDefinition[Any, Any]:
        definition = define_task(f, retries=retries, timeout=timeout)
        _task_resources[definition] = resources
        return definition

    return decorator if fn is None else decorator(fn)

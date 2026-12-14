"""Register schedules for a deployed workflow worker through the Chalk API."""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError

from chalkcompute._connect import ConnectClient
from chalkcompute._http import HTTP_TRANSPORT_ERRORS, SYNC_HTTP_CLIENT
from chalkcompute._workflow import WorkflowError

if TYPE_CHECKING:
    from chalk.workflows import WorkflowDefinition


@dataclass(frozen=True)
class WorkflowSchedule:
    """A named schedule to create or update when a workflow worker is deployed.

    ``workflow`` is a decorated workflow from the worker's source or its
    registered name. ``schedule`` is a UTC crontab or Chalk duration string.
    ``inputs`` supplies fixed JSON keyword arguments for every firing.
    ``execution_timeout`` bounds the entire Temporal execution, including
    time spent waiting for the worker. Redeploying a named schedule
    replaces its inputs and timeout, clearing either value if omitted.
    Schedule names are unique within each Chalk environment.
    """

    workflow: WorkflowDefinition[..., Any] | str
    schedule: str
    name: str = field(kw_only=True)
    inputs: Mapping[str, Any] | None = field(default=None, kw_only=True)
    execution_timeout: str | timedelta | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class WorkflowScheduleInfo:
    """A deployed workflow schedule. Status is normally ``PLAY`` or ``PAUSE``.

    ``execution_timeout`` is a duration in seconds, such as ``"90s"``.
    ``task_queue`` is the Temporal queue when returned by the API.
    """

    id: str
    name: str
    workflow_name: str
    schedule: str
    status: str
    task_queue: str | None
    inputs: dict[str, Any] | None
    execution_timeout: str | None


def list_workflow_schedules(
    *, chalk_client: Any | None = None
) -> list[WorkflowScheduleInfo]:
    """List active and paused workflow schedules in the authenticated environment, newest first.

    Returns schedules for all workflows visible to the caller, across workers.
    Uses ambient Chalk credentials by default and follows pagination automatically.
    """
    client = ConnectClient(chalk_client=chalk_client)
    result = []
    for row in _iter_schedules(client):
        spec = row["spec"]
        if "sql" in spec:
            continue
        workflow = spec["workflow"]
        result.append(
            WorkflowScheduleInfo(
                id=row["id"],
                name=row["name"],
                workflow_name=workflow["workflowName"],
                schedule=spec["schedule"],
                status=spec["status"].removeprefix("WORKFLOW_SCHEDULE_CONTROL_STATUS_"),
                task_queue=workflow.get("taskQueue"),
                inputs=workflow.get("inputs"),
                execution_timeout=workflow.get("executionTimeout"),
            )
        )
    return result


@dataclass(frozen=True)
class _PreparedSchedule:
    name: str
    workflow_name: str
    schedule: str
    workflow_options: dict[str, Any] = field(default_factory=dict)


def prepare_workflow_schedules(
    schedules: Sequence[str | WorkflowSchedule] | None, *, source: str, worker_name: str
) -> list[_PreparedSchedule]:
    if schedules is None:
        return []
    if not isinstance(schedules, Sequence) or isinstance(schedules, (str, bytes)):
        raise TypeError(
            "schedules must be a sequence of strings or WorkflowSchedule objects"
        )
    if not schedules:
        return []

    from chalk.workflows import WORKFLOW_REGISTRY, WorkflowDefinition

    source_path = os.path.realpath(source)
    definitions = {
        workflow.name: workflow
        for workflow in WORKFLOW_REGISTRY.values()
        if os.path.realpath(workflow.filename) == source_path
    }
    if isinstance(schedules[0], str):
        if len(schedules) != 1:
            raise ValueError(
                "Use named WorkflowSchedule objects for multiple schedules"
            )
        schedule = schedules[0].strip()
        if not schedule:
            raise ValueError("The schedule must be non-empty")
        if len(definitions) != 1:
            raise ValueError(
                f"Expected one loaded @workflow defined in {source!r}. "
                "Define or import it before deploying, or identify it with WorkflowSchedule."
            )
        (workflow,) = definitions.values()
        try:
            inspect.signature(workflow.fn).bind()
        except TypeError as exc:
            raise ValueError(
                f"Scheduled workflow {workflow.name!r} must be callable without arguments: {exc}"
            ) from exc
        return [_PreparedSchedule(f"{worker_name}.default", workflow.name, schedule)]

    prepared = []
    for entry in schedules:
        if not isinstance(entry, WorkflowSchedule):
            raise TypeError("Each schedule must be a string or a WorkflowSchedule")

        workflow = entry.workflow
        if isinstance(workflow, WorkflowDefinition):
            workflow_name = workflow.name
            if os.path.realpath(workflow.filename) != source_path:
                raise ValueError(
                    f"Workflow {workflow_name!r} is not defined in {source!r}"
                )
        elif isinstance(workflow, str):
            workflow_name = workflow
            workflow = definitions.get(workflow_name)
            if definitions and workflow is None:
                raise ValueError(
                    f"Workflow {workflow_name!r} is not defined in {source!r}"
                )
        else:
            raise TypeError(
                "WorkflowSchedule.workflow must be a decorated workflow or its name"
            )

        if not isinstance(entry.name, str) or not entry.name.strip():
            raise ValueError("WorkflowSchedule.name must be a non-empty string")
        if not workflow_name.strip():
            raise ValueError("WorkflowSchedule.workflow must name a workflow")
        if not isinstance(entry.schedule, str) or not entry.schedule.strip():
            raise ValueError("WorkflowSchedule.schedule must be a non-empty string")

        inputs = _json_inputs(entry.inputs)
        if workflow is not None:
            try:
                inspect.signature(workflow.fn).bind(**(inputs or {}))
            except TypeError as exc:
                raise ValueError(
                    f"Schedule {entry.name!r} inputs do not match workflow {workflow_name!r}: {exc}"
                ) from exc
        prepared.append(
            _PreparedSchedule(
                name=entry.name,
                workflow_name=workflow_name,
                schedule=entry.schedule.strip(),
                workflow_options={
                    "inputs": inputs,
                    "executionTimeout": _duration_json(entry.execution_timeout),
                },
            )
        )

    if len({schedule.name for schedule in prepared}) != len(prepared):
        raise ValueError("Workflow schedule names must be unique")
    if len({schedule.workflow_name for schedule in prepared}) != 1:
        raise ValueError("Schedules for one worker must target the same workflow")
    return prepared


def _json_inputs(inputs: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if inputs is None:
        return None
    if not isinstance(inputs, Mapping):
        raise ValueError("WorkflowSchedule.inputs must map string keys to JSON values")

    def exact_int(value: str) -> int:
        number = int(value)
        if abs(number) > 2**53:
            raise ValueError(
                "integers larger than 2**53 in magnitude must be passed as strings"
            )
        return number

    try:
        values = dict(inputs)
        encoded = json.dumps(values, allow_nan=False)
        _check_json_keys(values)
        # Protobuf Struct stores numbers as doubles. Reject values that could lose precision.
        return json.loads(encoded, parse_int=exact_int)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid WorkflowSchedule.inputs: {exc}") from exc


def _check_json_keys(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            _check_json_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_json_keys(item)


def _duration_json(timeout: str | timedelta | None) -> str | None:
    if timeout is None:
        return None
    if isinstance(timeout, str):
        from chalk.utils.duration import parse_chalk_duration

        timeout = parse_chalk_duration(timeout)
    if not isinstance(timeout, timedelta):
        raise TypeError(
            "execution_timeout must be a Chalk duration string or timedelta"
        )
    if not 1 <= timeout.total_seconds() <= 2**31 - 1:
        raise ValueError("execution_timeout must be between 1 and 2147483647 seconds")
    seconds = timeout.days * 86400 + timeout.seconds
    fraction = f".{timeout.microseconds:06d}" if timeout.microseconds else ""
    return f"{seconds}{fraction}s"


def apply_workflow_schedules(
    client: ConnectClient, task_queue: str, schedules: Sequence[_PreparedSchedule]
) -> None:
    existing = _list_schedules(client, task_queue)
    for schedule in schedules:
        spec = {
            "schedule": schedule.schedule,
            "workflow": {
                "workflowName": schedule.workflow_name,
                "taskQueue": task_queue,
                **schedule.workflow_options,
            },
        }
        current = existing.get(schedule.name)
        if current is None:
            try:
                _call(
                    client,
                    "CreateWorkflowSchedule",
                    {"name": schedule.name, "spec": spec},
                )
                continue
            except ConnectRpcError as exc:
                if exc.code != Code.ALREADY_EXISTS:
                    raise
                # A concurrent deploy could have registered the same schedule after our list.
                current = _list_schedules(client, task_queue).get(schedule.name)
                if current is None:
                    raise WorkflowError(
                        f"Workflow schedule {schedule.name!r} already exists outside task "
                        f"queue {task_queue!r}. Choose a different schedule name."
                    ) from exc
        target = current["spec"].get("workflow", {})
        if target.get("taskQueue") != task_queue:
            raise WorkflowError(
                f"Workflow schedule {schedule.name!r} already targets another task queue. "
                "Choose a different schedule name."
            )
        # Reapplying even unchanged fields lets the server repair a failed cron registration.
        _call(
            client,
            "UpdateWorkflowSchedule",
            {
                "id": current["id"],
                "update": {
                    "spec": {
                        "schedule": schedule.schedule,
                        "workflow": {
                            "workflowName": schedule.workflow_name,
                            **schedule.workflow_options,
                        },
                    }
                },
                # Masked, absent invocation options clear any saved values.
                "updateMask": (
                    "spec.schedule,spec.workflow.workflowName,"
                    "spec.workflow.inputs,spec.workflow.executionTimeout"
                ),
            },
        )


def _list_schedules(
    client: ConnectClient, task_queue: str
) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in _iter_schedules(client, task_queue)}


def _iter_schedules(
    client: ConnectClient, task_queue: str | None = None
) -> Iterator[dict[str, Any]]:
    request: dict[str, Any] = {"limit": 100}
    if task_queue is not None:
        request["filters"] = {"taskQueue": task_queue}
    while True:
        page = _call(client, "ListWorkflowSchedules", request)
        yield from page.get("schedules", [])
        if not (cursor := page.get("nextCursor")):
            return
        request["cursor"] = cursor


def _call(
    client: ConnectClient, method: str, request: dict[str, Any]
) -> dict[str, Any]:
    headers = dict(client._rpc_metadata())
    headers.update(
        {"content-type": "application/json", "connect-protocol-version": "1"}
    )
    host = client._api_server
    assert host is not None
    try:
        response = SYNC_HTTP_CLIENT.post(
            f"{host.rstrip('/')}/chalk.server.v1.WorkflowScheduleService/{method}",
            headers=headers,
            content=json.dumps(request).encode(),
            timeout=30,
        )
    except (TimeoutError, *HTTP_TRANSPORT_ERRORS) as exc:
        raise WorkflowError(f"{method} failed: {exc}") from exc
    try:
        payload = json.loads(response.content)
    except ValueError:
        payload = None
    if response.status != 200:
        error = payload if isinstance(payload, dict) else {}
        code = str(error.get("code", "")).upper()
        message = error.get("message") or f"HTTP {response.status}"
        raise ConnectRpcError(
            Code.__members__.get(code, Code.UNKNOWN), f"{method}: {message}"
        )
    if isinstance(payload, dict):
        if method == "ListWorkflowSchedules":
            if not payload or "schedules" in payload or "nextCursor" in payload:
                return payload
        elif isinstance(payload.get("schedule"), dict):
            return payload
    raise WorkflowError(
        f"{method} returned an unexpected response from the workflow schedule API"
    )

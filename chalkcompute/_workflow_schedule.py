"""Register schedules for a deployed workflow worker through the Chalk API."""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError

from chalkcompute._connect import ConnectClient
from chalkcompute._http import HTTP_TRANSPORT_ERRORS, SYNC_HTTP_CLIENT
from chalkcompute._workflow import WorkflowError


@dataclass(frozen=True)
class _PreparedSchedule:
    name: str
    workflow_name: str
    schedule: str


def prepare_workflow_schedules(
    schedules: Sequence[str] | None, *, source: str, worker_name: str
) -> list[_PreparedSchedule]:
    if schedules is None:
        return []
    if not isinstance(schedules, Sequence) or isinstance(schedules, (str, bytes)):
        raise TypeError("schedules must be a sequence containing one schedule string")
    if not schedules:
        return []
    if len(schedules) != 1:
        raise ValueError("Pass a single schedule string in schedules")
    schedule = schedules[0]
    if not isinstance(schedule, str):
        raise TypeError("The schedule must be a string")
    if not schedule.strip():
        raise ValueError("The schedule must be non-empty")

    from chalk.workflows import WORKFLOW_REGISTRY

    source_path = os.path.realpath(source)
    definitions = [
        workflow
        for workflow in WORKFLOW_REGISTRY.values()
        if os.path.realpath(workflow.filename) == source_path
    ]
    if len(definitions) != 1:
        raise ValueError(
            f"Expected one loaded @workflow defined in {source!r}. "
            "Define or import the workflow before deploying its source file."
        )
    (workflow,) = definitions
    try:
        inspect.signature(workflow.fn).bind()
    except TypeError as exc:
        raise ValueError(
            f"Scheduled workflow {workflow.name!r} must be callable without arguments: {exc}"
        ) from exc
    return [
        _PreparedSchedule(f"{worker_name}.default", workflow.name, schedule.strip())
    ]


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
        # The queue is the stable worker identity, including when its workflow is renamed.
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
    result = {}
    request: dict[str, Any] = {"filters": {"taskQueue": task_queue}, "limit": 100}
    while True:
        page = _call(client, "ListWorkflowSchedules", request)
        result.update(
            (schedule["name"], schedule) for schedule in page.get("schedules", [])
        )
        if not (cursor := page.get("nextCursor")):
            return result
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

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

import chalkcompute as cc
import chalkcompute._workflow_schedule as schedule_mod
from chalkcompute._connect import ConnectClient
from chalkcompute._workflow import WorkflowError
from chalkcompute._workflow_schedule import _PreparedSchedule, apply_workflow_schedules


_QUEUE = "chalkcompute-workflows.wf-score-batch"


@dataclass
class _Response:
    status: int
    content: bytes


def _record_rpc(monkeypatch: pytest.MonkeyPatch, *responses: tuple[int, dict]):
    client = ConnectClient()
    client._api_server = "https://metadata.example.test"
    monkeypatch.setattr(
        client,
        "_rpc_metadata",
        lambda: [
            ("authorization", "Bearer test"),
            ("x-chalk-env-id", "my-env"),
            ("x-chalk-server", "go-api"),
        ],
    )
    calls = []
    pending = iter(responses)

    def post(url: str, *, headers: dict[str, str], content: bytes, timeout: int):
        assert headers["authorization"] == "Bearer test"
        assert headers["x-chalk-env-id"] == "my-env"
        assert headers["x-chalk-server"] == "go-api"
        assert headers["connect-protocol-version"] == "1"
        assert url.startswith(
            "https://metadata.example.test/chalk.server.v1.WorkflowScheduleService/"
        )
        calls.append((url.rsplit("/", 1)[-1], json.loads(content)))
        status, payload = next(pending)
        return _Response(status, json.dumps(payload).encode())

    monkeypatch.setattr(schedule_mod, "SYNC_HTTP_CLIENT", SimpleNamespace(post=post))
    return client, calls


def _desired(
    *,
    workflow_name: str = "score_batch",
    schedule: str = "1m",
    workflow_options: dict[str, Any] | None = None,
) -> _PreparedSchedule:
    return _PreparedSchedule(
        name="nightly",
        workflow_name=workflow_name,
        schedule=schedule,
        workflow_options=workflow_options or {},
    )


def _stored(workflow_name: str = "score_batch") -> dict:
    return {
        "id": "schedule-id",
        "name": "nightly",
        "spec": {
            "status": "WORKFLOW_SCHEDULE_CONTROL_STATUS_PAUSE",
            "workflow": {"workflowName": workflow_name, "taskQueue": _QUEUE},
        },
    }


def test_list_workflow_schedules_across_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    paused = _stored()
    paused["spec"]["schedule"] = "0 6 * * *"
    paused["spec"]["workflow"].update(
        inputs={"batch": [1, None]}, executionTimeout="55.500s"
    )
    active = {
        "id": "other-id",
        "name": "other",
        "spec": {
            "workflow": {"workflowName": "another_workflow"},
            "schedule": "1m",
            "status": "WORKFLOW_SCHEDULE_CONTROL_STATUS_PLAY",
        },
    }
    client, calls = _record_rpc(
        monkeypatch,
        (200, {"schedules": [{"spec": {"sql": {}}}], "nextCursor": "second"}),
        (200, {"schedules": [paused, active]}),
    )
    explicit_client = object()

    def connect(*, chalk_client):
        assert chalk_client is explicit_client
        return client

    monkeypatch.setattr(schedule_mod, "ConnectClient", connect)
    assert cc.list_workflow_schedules(chalk_client=explicit_client) == [
        cc.WorkflowScheduleInfo(
            id="schedule-id",
            name="nightly",
            workflow_name="score_batch",
            schedule="0 6 * * *",
            status="PAUSE",
            task_queue=_QUEUE,
            inputs={"batch": [1, None]},
            execution_timeout="55.500s",
        ),
        cc.WorkflowScheduleInfo(
            id="other-id",
            name="other",
            workflow_name="another_workflow",
            schedule="1m",
            status="PLAY",
            task_queue=None,
            inputs=None,
            execution_timeout=None,
        ),
    ]
    assert calls == [
        ("ListWorkflowSchedules", {"limit": 100}),
        ("ListWorkflowSchedules", {"limit": 100, "cursor": "second"}),
    ]


def test_list_workflow_schedules_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _record_rpc(monkeypatch, (200, {}))
    monkeypatch.setattr(schedule_mod, "ConnectClient", lambda *, chalk_client: client)
    assert cc.list_workflow_schedules() == []


def test_create_workflow_schedule_uses_worker_queue_and_saved_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, calls = _record_rpc(monkeypatch, (200, {}), (200, {"schedule": _stored()}))
    apply_workflow_schedules(
        client,
        _QUEUE,
        [
            _desired(
                workflow_options={
                    "inputs": {"batch": "daily"},
                    "executionTimeout": "7200s",
                }
            )
        ],
    )

    assert calls == [
        ("ListWorkflowSchedules", {"filters": {"taskQueue": _QUEUE}, "limit": 100}),
        (
            "CreateWorkflowSchedule",
            {
                "name": "nightly",
                "spec": {
                    "schedule": "1m",
                    "workflow": {
                        "workflowName": "score_batch",
                        "taskQueue": _QUEUE,
                        "inputs": {"batch": "daily"},
                        "executionTimeout": "7200s",
                    },
                },
            },
        ),
    ]


def test_update_workflow_schedule_preserves_pause_and_id_across_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous = _stored("score_batch_v1")
    previous["spec"]["workflow"].update(inputs={"batch": "old"}, executionTimeout="5s")
    client, calls = _record_rpc(
        monkeypatch,
        (200, {"schedules": [{**_stored(), "name": "other"}], "nextCursor": "page-2"}),
        (200, {"schedules": [previous]}),
        (200, {"schedule": _stored("score_batch_v2")}),
    )
    apply_workflow_schedules(
        client, _QUEUE, [_desired(workflow_name="score_batch_v2", schedule="2m")]
    )

    assert calls[1][1]["cursor"] == "page-2"
    assert calls[2] == (
        "UpdateWorkflowSchedule",
        {
            "id": "schedule-id",
            "update": {
                "spec": {
                    "schedule": "2m",
                    "workflow": {
                        "workflowName": "score_batch_v2",
                    },
                }
            },
            "updateMask": (
                "spec.schedule,spec.workflow.workflowName,"
                "spec.workflow.inputs,spec.workflow.executionTimeout"
            ),
        },
    )
    assert len(calls) == 3


def test_named_schedule_update_can_clear_inputs_and_execution_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, calls = _record_rpc(
        monkeypatch,
        (200, {"schedules": [_stored()]}),
        (200, {"schedule": _stored()}),
    )
    apply_workflow_schedules(
        client,
        _QUEUE,
        [_desired(workflow_options={"inputs": None, "executionTimeout": None})],
    )

    request = calls[-1][1]
    assert request["updateMask"] == (
        "spec.schedule,spec.workflow.workflowName,"
        "spec.workflow.inputs,spec.workflow.executionTimeout"
    )
    assert request["update"]["spec"]["workflow"] == {
        "workflowName": "score_batch",
        "inputs": None,
        "executionTimeout": None,
    }


def test_concurrent_schedule_create_refreshes_and_updates_the_matching_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, calls = _record_rpc(
        monkeypatch,
        (200, {}),
        (409, {"code": "already_exists", "message": "schedule exists"}),
        (200, {"schedules": [_stored()]}),
        (200, {"schedule": _stored()}),
    )
    apply_workflow_schedules(client, _QUEUE, [_desired()])

    assert [method for method, _ in calls] == [
        "ListWorkflowSchedules",
        "CreateWorkflowSchedule",
        "ListWorkflowSchedules",
        "UpdateWorkflowSchedule",
    ]
    assert calls[-1][1]["id"] == "schedule-id"


def test_existing_schedule_on_another_queue_is_not_modified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, calls = _record_rpc(
        monkeypatch,
        (200, {}),
        (409, {"code": "already_exists", "message": "schedule exists"}),
        (200, {}),
    )
    with pytest.raises(WorkflowError, match="already exists outside task queue"):
        apply_workflow_schedules(client, _QUEUE, [_desired()])

    assert all(method != "UpdateWorkflowSchedule" for method, _ in calls)


def test_schedule_api_detects_a_server_without_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _record_rpc(monkeypatch, (200, {"version": "old"}))
    with pytest.raises(WorkflowError, match="unexpected response"):
        apply_workflow_schedules(client, _QUEUE, [_desired()])

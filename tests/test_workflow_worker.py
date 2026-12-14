from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

import chalkcompute as cc
import chalkcompute._scaling_group as scaling_group_mod
import chalkcompute._workflow_worker as workflow_worker_mod
from chalkcompute._gen.chalk.scalinggroup.v1 import service_pb as sg_pb
from chalkcompute._scaling_group import (
    CronScalingTrigger,
    CronScalingWindow,
    ScalingGroup,
)
from chalkcompute._workflow_worker import (
    default_worker_name,
    deploy_workflow_worker,
    script_dependencies,
    worker_requirements,
)
from tests.test_deployment_lifecycle import _ScalingLifecycleClient

_SCRIPT = textwrap.dedent(
    """\
    # /// script
    # requires-python = ">=3.12"
    # dependencies = [
    #   "chalkpy>=2.160",
    #   "chalkcompute",
    #   "numpy",
    # ]
    # ///
    import chalkcompute as cc
    """
)


def test_scaling_group_sends_task_queue_trigger() -> None:
    group = ScalingGroup(
        image="ubuntu:latest",
        name="wf-demo",
        port=None,
        min_replicas=0,
        max_replicas=2,
        workflow_task_queue="chalkcompute-workflows.wf-demo",
    )
    client = _ScalingLifecycleClient()
    group._client = client  # type: ignore[assignment]

    group.deploy()

    request = client.calls[0][1]
    assert (
        request.spec.scaling_spec.task_queue_trigger
        == sg_pb.TaskQueueScalingTrigger(task_queue="chalkcompute-workflows.wf-demo")
    )
    assert request.spec.scaling_spec.min_replicas == 0
    assert not request.spec.scaling_spec.has_field("termination_grace_period_seconds")


def test_scaling_group_omits_trigger_by_default() -> None:
    group = ScalingGroup(image="ubuntu:latest", name="plain")
    client = _ScalingLifecycleClient()
    group._client = client  # type: ignore[assignment]

    group.deploy()

    scaling = client.calls[0][1].spec.scaling_spec
    assert scaling.task_queue_trigger is None
    assert not scaling.has_field("termination_grace_period_seconds")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"workflow_task_queue": ""}, "non-empty"),
        ({"workflow_task_queue": "q'x"}, "quotes"),
        ({"workflow_task_queue": "q", "min_replicas": 1}, "min_replicas=0"),
        (
            {
                "workflow_task_queue": "q",
                "cron_scaling_trigger": CronScalingTrigger(
                    timezone="UTC",
                    windows=[
                        CronScalingWindow(
                            start="0 8 * * *", end="0 9 * * *", desired_replicas=1
                        )
                    ],
                ),
            },
            "cannot be combined",
        ),
    ],
)
def test_scaling_group_rejects_invalid_workflow_task_queue(
    kwargs: dict[str, Any], message: str
) -> None:
    kwargs = {"min_replicas": 0, **kwargs}
    with pytest.raises(ValueError, match=message):
        ScalingGroup(image="ubuntu:latest", name="bad", **kwargs)


def test_script_dependencies_reads_the_pep_723_block() -> None:
    assert script_dependencies(_SCRIPT) == ["chalkpy>=2.160", "chalkcompute", "numpy"]
    assert script_dependencies("import os\n") is None


def test_worker_requirements_adds_the_workflows_extra_and_keeps_pins() -> None:
    assert worker_requirements(_SCRIPT) == [
        "chalkpy[workflows]>=2.160",
        "chalkcompute",
        "numpy",
    ]

    no_chalkpy = '# /// script\n# dependencies = ["requests"]\n# ///\n'
    assert worker_requirements(no_chalkpy) == ["chalkpy[workflows]", "requests"]

    other_extra = (
        '# /// script\n# dependencies = ["chalkpy[runtime]==2.161.0"]\n# ///\n'
    )
    assert worker_requirements(other_extra) == ["chalkpy[workflows]==2.161.0"]


def test_worker_requirements_without_metadata_pins_the_local_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        workflow_worker_mod,
        "_installed_version",
        lambda dist: {"chalkpy": "2.161.0", "chalkcompute": "2.13.0"}[dist],
    )
    assert worker_requirements("from chalk.workflows import workflow\n") == [
        "chalkpy[workflows]==2.161.0"
    ]
    assert worker_requirements("import chalkcompute as cc\n") == [
        "chalkpy[workflows]==2.161.0",
        "chalkcompute==2.13.0",
    ]


def test_default_worker_name_is_a_dns_label() -> None:
    assert default_worker_name("/tmp/Nightly_Scoring.py") == "wf-nightly-scoring"


class _RecordingScalingGroup:
    instances: list[_RecordingScalingGroup] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        _RecordingScalingGroup.instances.append(self)

    def deploy(self) -> _RecordingScalingGroup:
        return self


def test_deploy_workflow_worker_builds_a_task_queue_triggered_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "nightly_scoring.py"
    source.write_text(_SCRIPT)
    client = _ScalingLifecycleClient()
    monkeypatch.setattr(scaling_group_mod, "ConnectClient", lambda **kwargs: client)
    build_image = MagicMock(return_value="workers:built")
    monkeypatch.setattr(scaling_group_mod, "build_image", build_image)
    volume_client = MagicMock(spec=scaling_group_mod.VolumeClient)
    volume_client.upload_lazy_files.return_value = []
    monkeypatch.setattr(
        scaling_group_mod.VolumeClient, "from_connect", lambda _: volume_client
    )
    grace_env = "CHALK_WORKFLOW_WORKER_GRACEFUL_SHUTDOWN_SECONDS"
    env = {"EXTRA": "value", grace_env: "1"}
    worker = deploy_workflow_worker(str(source), max_replicas=3, env=env)

    assert worker.task_queue == "chalkcompute-workflows.wf-nightly-scoring"
    _, request = client.calls[0]
    spec = sg_pb.CreateScalingGroupRequest.from_binary(request.to_binary()).spec
    assert spec is not None
    container = spec.container_spec
    scaling = spec.scaling_spec
    assert container is not None
    assert scaling is not None
    assert container.name == "wf-nightly-scoring"
    assert scaling.task_queue_trigger == sg_pb.TaskQueueScalingTrigger(
        task_queue=worker.task_queue
    )
    assert scaling.min_replicas == 0
    assert scaling.max_replicas == 3
    assert not container.has_field("port")
    assert container.entrypoint == [
        "python",
        "-m",
        "chalk.workflows.worker",
        "/app/nightly_scoring.py",
    ]
    assert (
        container.env_vars[grace_env],
        scaling.termination_grace_period_seconds,
    ) == (
        "10800",
        10860,
    )
    assert container.env_vars["EXTRA"] == "value"
    assert env == {"EXTRA": "value", grace_env: "1"}
    assert container.chalk_workload_identity is None
    image = build_image.call_args.args[1]
    assert (
        image._base_image
        == f"python:{sys.version_info.major}.{sys.version_info.minor}-slim-trixie"
    )
    assert {(f.src, f.dest) for f in image.lazy_local_files} == {
        (str(source), "/app/nightly_scoring.py")
    }


def test_deploy_workflow_worker_passes_chalk_identity_to_the_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "nightly_scoring.py"
    source.write_text(_SCRIPT)
    _RecordingScalingGroup.instances.clear()
    monkeypatch.setattr(workflow_worker_mod, "ScalingGroup", _RecordingScalingGroup)

    deploy_workflow_worker(str(source), chalk_identity=True)

    (group,) = _RecordingScalingGroup.instances
    assert group.kwargs["chalk_identity"] is True


def _register_schedule_workflows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, definitions: str
) -> tuple[Path, dict[str, Any]]:
    workflows = pytest.importorskip("chalk.workflows")
    workflow_definitions = pytest.importorskip("chalk.workflows._definitions")
    registry: dict[str, Any] = {}
    monkeypatch.setattr(workflow_definitions, "WORKFLOW_REGISTRY", registry)
    monkeypatch.setattr(workflows, "WORKFLOW_REGISTRY", registry)

    source = tmp_path / "pipeline.py"
    script = (
        _SCRIPT
        + "from chalk.workflows import workflow\n"
        + textwrap.dedent(definitions)
    )
    source.write_text(script, encoding="utf-8")
    namespace = {"__name__": "pipeline", "__file__": str(source)}
    exec(compile(script, str(source), "exec"), namespace)
    return source, registry


@pytest.fixture
def recording_schedule_deploy(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], object]:
    events: list[str] = []
    transport = object()

    class RecordingScalingGroup(_RecordingScalingGroup):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._client = transport

        def deploy(self) -> RecordingScalingGroup:
            events.append("deploy")
            return self

    monkeypatch.setattr(_RecordingScalingGroup, "instances", [])
    monkeypatch.setattr(workflow_worker_mod, "ScalingGroup", RecordingScalingGroup)
    return events, transport


@pytest.mark.parametrize("schedules", [None, []])
def test_deploy_workflow_worker_without_schedules_does_not_apply_schedules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recording_schedule_deploy: tuple[list[str], object],
    schedules: list[str] | None,
) -> None:
    source = tmp_path / "pipeline.py"
    source.write_text(_SCRIPT, encoding="utf-8")

    def unexpected_schedule_apply(*args: Any) -> None:
        pytest.fail(f"Unexpected schedule registration: {args!r}")

    monkeypatch.setattr(
        workflow_worker_mod, "apply_workflow_schedules", unexpected_schedule_apply
    )

    deploy_workflow_worker(str(source), schedules=schedules)

    events, _ = recording_schedule_deploy
    assert events == ["deploy"]


def test_deploy_workflow_worker_applies_shorthand_to_its_queue_after_deploy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recording_schedule_deploy: tuple[list[str], object],
) -> None:
    source, _ = _register_schedule_workflows(
        tmp_path,
        monkeypatch,
        """
        @workflow
        async def score_batch(batch_id: str = "daily") -> str:
            return batch_id
        """,
    )
    events, transport = recording_schedule_deploy
    chalk_client = object()
    applied: list[str] = []

    def apply(client: Any, task_queue: str, schedules: Any) -> None:
        events.append("apply")
        assert client is transport
        applied.append(task_queue)
        (schedule,) = schedules
        assert schedule.name == "nightly-worker.default"
        assert schedule.workflow_name == "score_batch"
        assert schedule.schedule == "0 6 * * *"

    monkeypatch.setattr(workflow_worker_mod, "apply_workflow_schedules", apply)

    worker = deploy_workflow_worker(
        str(source),
        name="nightly-worker",
        chalk_client=chalk_client,
        schedules=["0 6 * * *"],
    )

    assert events == ["deploy", "apply"]
    assert applied == [worker.task_queue]
    (group,) = _RecordingScalingGroup.instances
    assert group.kwargs["chalk_client"] is chalk_client
    assert group.kwargs["workflow_task_queue"] == worker.task_queue


def test_deploy_workflow_worker_validates_schedule_before_deploying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = _register_schedule_workflows(
        tmp_path,
        monkeypatch,
        """
        @workflow
        async def score_batch(batch_id: str) -> str:
            return batch_id
        """,
    )

    def unexpected_group_creation(**kwargs: Any) -> None:
        pytest.fail(f"Invalid schedules reached worker creation: {kwargs['name']!r}")

    monkeypatch.setattr(workflow_worker_mod, "ScalingGroup", unexpected_group_creation)
    with pytest.raises(ValueError, match="batch_id"):
        deploy_workflow_worker(str(source), schedules=["1h"])
    with pytest.raises(ValueError, match="named WorkflowSchedule"):
        deploy_workflow_worker(str(source), schedules=["1h", "2h"])
    with pytest.raises(TypeError, match="sequence"):
        deploy_workflow_worker(str(source), schedules="1h")
    with pytest.raises(ValueError, match="non-empty"):
        deploy_workflow_worker(str(source), schedules=[" "])

    other_source = tmp_path / "other_pipeline.py"
    other_source.write_text(_SCRIPT, encoding="utf-8")
    with pytest.raises(ValueError, match="other_pipeline.py"):
        deploy_workflow_worker(str(other_source), schedules=["1h"])


def test_deploy_workflow_worker_applies_named_schedules_with_fixed_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recording_schedule_deploy: tuple[list[str], object],
) -> None:
    source, workflows = _register_schedule_workflows(
        tmp_path,
        monkeypatch,
        """
        @workflow
        async def score_batch(batch_id: str) -> str:
            return batch_id
        """,
    )
    prepared: list[Any] = []

    def apply(_client: Any, _task_queue: str, schedules: Any) -> None:
        prepared.extend(schedules)

    monkeypatch.setattr(workflow_worker_mod, "apply_workflow_schedules", apply)

    deploy_workflow_worker(
        str(source),
        schedules=[
            cc.WorkflowSchedule(
                workflows["score_batch"],
                "0 6 * * *",
                name="daily-scores",
                inputs={"batch_id": "daily"},
                execution_timeout="2h",
            ),
            cc.WorkflowSchedule(
                "score_batch",
                "0 6 * * 1",
                name="weekly-scores",
                inputs={"batch_id": "weekly"},
            ),
        ],
    )

    daily, weekly = prepared
    assert (daily.name, daily.workflow_name, daily.schedule) == (
        "daily-scores",
        "score_batch",
        "0 6 * * *",
    )
    assert daily.workflow_options == {
        "inputs": {"batch_id": "daily"},
        "executionTimeout": "7200s",
    }
    assert (weekly.name, weekly.workflow_name) == ("weekly-scores", "score_batch")
    assert weekly.workflow_options == {
        "inputs": {"batch_id": "weekly"},
        "executionTimeout": None,
    }


def test_deploy_workflow_worker_accepts_registered_name_from_unloaded_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recording_schedule_deploy: tuple[list[str], object],
) -> None:
    from datetime import timedelta

    pytest.importorskip("chalk.workflows")
    source = tmp_path / "separate_pipeline.py"
    source.write_text(
        _SCRIPT + 'raise RuntimeError("deploy must not import this file")\n'
    )
    prepared: list[Any] = []

    def apply(_client: Any, _task_queue: str, schedules: Any) -> None:
        prepared.extend(schedules)

    monkeypatch.setattr(workflow_worker_mod, "apply_workflow_schedules", apply)
    deploy_workflow_worker(
        str(source),
        schedules=[
            cc.WorkflowSchedule(
                "score_batch",
                "1m",
                name="daily-scores",
                inputs={"batch_id": "daily"},
                execution_timeout=timedelta(seconds=3, milliseconds=500),
            )
        ],
    )

    (schedule,) = prepared
    assert schedule.workflow_name == "score_batch"
    assert schedule.workflow_options == {
        "inputs": {"batch_id": "daily"},
        "executionTimeout": "3.500000s",
    }


def test_deploy_workflow_worker_validates_named_schedules_before_deploying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, workflows = _register_schedule_workflows(
        tmp_path,
        monkeypatch,
        """
        @workflow
        async def score_batch(batch_id: str) -> str:
            return batch_id

        @workflow
        async def summarize() -> None:
            pass
        """,
    )

    def unexpected_group_creation(**kwargs: Any) -> None:
        pytest.fail(f"Invalid schedules reached worker creation: {kwargs['name']!r}")

    monkeypatch.setattr(workflow_worker_mod, "ScalingGroup", unexpected_group_creation)
    valid = cc.WorkflowSchedule(
        workflows["score_batch"], "1h", name="first", inputs={"batch_id": "daily"}
    )
    other_workflow = cc.WorkflowSchedule(workflows["summarize"], "1h", name="second")
    missing_input = cc.WorkflowSchedule(workflows["score_batch"], "1h", name="third")

    with pytest.raises(ValueError, match="same workflow"):
        deploy_workflow_worker(str(source), schedules=[valid, other_workflow])
    with pytest.raises(ValueError, match="batch_id"):
        deploy_workflow_worker(str(source), schedules=[valid, missing_input])
    with pytest.raises(ValueError, match="score_bacth.*not defined"):
        deploy_workflow_worker(
            str(source),
            schedules=[cc.WorkflowSchedule("score_bacth", "1h", name="typo")],
        )
    with pytest.raises(ValueError, match="JSON object keys must be strings"):
        deploy_workflow_worker(
            str(source),
            schedules=[
                cc.WorkflowSchedule(
                    workflows["score_batch"],
                    "1h",
                    name="invalid-input",
                    inputs={"batch_id": {1: "first", "1": "second"}},
                )
            ],
        )
    other_source = tmp_path / "other_pipeline.py"
    other_source.write_text(_SCRIPT, encoding="utf-8")
    with pytest.raises(ValueError, match="other_pipeline.py"):
        deploy_workflow_worker(str(other_source), schedules=[valid])


def test_scheduled_workflow_worker_rejects_a_name_that_scaling_groups_would_rename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recording_schedule_deploy: tuple[list[str], object],
) -> None:
    source, _ = _register_schedule_workflows(
        tmp_path,
        monkeypatch,
        """
        @workflow
        async def refresh() -> None:
            pass
        """,
    )

    with pytest.raises(ValueError, match="names must be DNS labels"):
        deploy_workflow_worker(str(source), name="nightly_worker", schedules=["1h"])

    events, _ = recording_schedule_deploy
    assert not events


def test_deploy_workflow_worker_reports_schedule_failure_after_deploy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recording_schedule_deploy: tuple[list[str], object],
) -> None:
    source, _ = _register_schedule_workflows(
        tmp_path,
        monkeypatch,
        """
        @workflow
        async def refresh() -> None:
            pass
        """,
    )
    events, _ = recording_schedule_deploy

    def fail_apply(*_args: Any) -> None:
        events.append("apply")
        raise cc.WorkflowError("schedule registration failed")

    monkeypatch.setattr(workflow_worker_mod, "apply_workflow_schedules", fail_apply)

    with pytest.raises(
        cc.WorkflowError, match="was deployed.*schedule registration failed"
    ):
        deploy_workflow_worker(str(source), schedules=["1h"])

    assert events == ["deploy", "apply"]


def test_task_queue_group_sends_chalk_identity() -> None:
    group = ScalingGroup(
        image="ubuntu:latest",
        name="wf-demo",
        port=None,
        min_replicas=0,
        workflow_task_queue="chalkcompute-workflows.wf-demo",
        chalk_identity=True,
    )
    client = _ScalingLifecycleClient()
    group._client = client  # type: ignore[assignment]

    group.deploy()

    assert client.calls[0][1].spec.container_spec.chalk_workload_identity is not None


class _RevisionHistoryClient(_ScalingLifecycleClient):
    """Reports one revision whose uploaded-source volume carries the API's unset-fork value."""

    def call(self, method: Any, request: Any, **kwargs: Any) -> Any:
        if method.name == "list_scaling_group_revisions":
            from chalkcompute._gen.chalk.container.v1 import service_pb as container_pb

            return sg_pb.ListScalingGroupRevisionsResponse(
                revisions=[
                    sg_pb.ScalingGroupRevisionResponse(
                        id="revision-1",
                        scaling_group_id="group-1",
                        spec=sg_pb.ScalingGroupSpec(
                            container_spec=container_pb.ChalkContainerSpec(
                                volumes=[
                                    container_pb.VolumeMount(
                                        name="chalkcompute-sg-files-abc",
                                        mount_path="/app",
                                        ref_name="",
                                    )
                                ]
                            )
                        ),
                    )
                ]
            )
        return super().call(method, request, **kwargs)


def test_owned_volumes_from_revisions_treats_an_empty_fork_as_unset() -> None:
    group = ScalingGroup(image="ubuntu:latest", name="api")
    group._client = _RevisionHistoryClient()  # type: ignore[assignment]
    group._scaling_group_id = "group-1"

    volumes = group._owned_volumes_from_revisions()

    assert volumes["chalkcompute-sg-files-abc"].ref_name is None
    assert volumes["chalkcompute-sg-files-abc"].mount_path == "/app"

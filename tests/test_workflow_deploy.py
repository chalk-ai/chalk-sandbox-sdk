from __future__ import annotations

import asyncio
import importlib
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError as RpcError
from protobuf import Oneof

import chalkcompute as cc
import chalkcompute._function_deployment as function_deployment
import chalkcompute._workflow_definition as wd
import chalkcompute._workflow_deployment as workflow_deployment
from chalkcompute._gen.chalk.container.v1 import service_pb as container_pb
from chalkcompute._gen.chalk.externalfunctioncatalog.v1 import service_pb as function_pb
from chalkcompute._gen.chalk.sandbox.v1 import service_pb as sandbox_pb
from chalkcompute._gen.chalk.server.v1 import workflow_orchestrator_pb as wf_pb
from chalkcompute._gen.chalk.volume.v2 import volume_pb
from chalkcompute._gen.chalk.workflowcatalog.v1 import service_pb as pb
from chalkcompute.workflows._definitions import TASK_REGISTRY, WORKFLOW_REGISTRY
from tests._fakes import FakeConnectClient

_KIND = pb.WorkflowGroupKind


def _complete(**fields: Any) -> pb.GetOrCreateWorkflowResponse:
    version = pb.WorkflowVersion(id="version-1", workflow_name="nightly", version=3)
    return pb.GetOrCreateWorkflowResponse(
        result=Oneof(
            "complete", pb.GetOrCreateWorkflowResult(version=version, **fields)
        )
    )


class _Server:
    """Answers GetOrCreateWorkflow from a script, then ``complete``, and starts runs."""

    def __init__(self) -> None:
        self.replies: list[Any] = []
        self.ensures: list[pb.GetOrCreateWorkflowRequest] = []
        self.starts: list[wf_pb.StartWorkflowRunRequest] = []
        self.ensure_seconds = 0.0
        self.client = FakeConnectClient(handler=self.handle)

    def handle(self, method: str, request: Any) -> Any:
        if method == "get_or_create_workflow":
            # Copied, because the SDK resends the same message object.
            self.ensures.append(type(request).from_binary(request.to_binary()))
            time.sleep(self.ensure_seconds)
            reply = self.replies.pop(0) if self.replies else _complete()
            if isinstance(reply, Exception):
                raise reply
            return reply
        if method == "start_workflow_run":
            self.starts.append(request)
            return wf_pb.StartWorkflowRunResponse(workflow_id="wf-1", run_id="run-1")
        assert method == "get_workflow_run_result"
        return wf_pb.GetWorkflowRunResultResponse(
            run_id="run-1", status=wf_pb.WorkflowOrchestratorExecutionStatus.COMPLETED
        )


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch):
    server = _Server()
    monkeypatch.setattr(wd, "ConnectClient", lambda: server.client)
    # Dev installs are 0.0.0, which workers can't install.
    monkeypatch.setattr(workflow_deployment, "_sdk_version", lambda: "1.2.3")
    monkeypatch.delenv("CHALK_FUNCTION_LOCAL_SDK_WHEEL", raising=False)
    monkeypatch.delenv("CHALK_WORKFLOW_WORKER", raising=False)
    monkeypatch.delenv("CHALK_REMOTE_FUNCTION", raising=False)
    # Don't deploy this file's workflows when pytest exits.
    monkeypatch.setattr(wd, "_exit_workflows", {})
    saved = dict(TASK_REGISTRY), dict(WORKFLOW_REGISTRY)
    TASK_REGISTRY.clear()
    WORKFLOW_REGISTRY.clear()
    yield server
    for registry, entries in zip((TASK_REGISTRY, WORKFLOW_REGISTRY), saved):
        registry.clear()
        registry.update(entries)


def _define(**options: Any) -> Any:
    @cc.workflow(**options)
    async def nightly(day: str = "") -> str:
        return day

    return nightly


def _groups(request: pb.GetOrCreateWorkflowRequest) -> list[tuple[Any, list[str]]]:
    return [(group.kind, list(group.task_names)) for group in request.groups]


def test_tasks_are_grouped_by_spec(server):
    gpu = cc.Image.debian_slim().pip_install(["torch"])

    @cc.task(retries=2, timeout="5m")
    def fetch() -> None: ...

    @cc.task(cpu="1", memory="2048Mi")
    def same_as_workflow() -> None: ...

    @cc.task(cpu="4", gpu="nvidia-l4", image=gpu)
    def train() -> None: ...

    # An equal image built separately, and an equal CPU spelled differently.
    @cc.task(
        cpu="4000m",
        gpu="nvidia-l4",
        image=cc.Image.debian_slim().pip_install(["torch"]),
    )
    def evaluate() -> None: ...

    @cc.task(cpu=2)
    def big() -> None: ...

    _define(cpu="1000m", memory="2Gi").deploy()

    request = server.ensures[0]
    assert _groups(request) == [
        (_KIND.WORKFLOW, []),
        (_KIND.TASK, ["big"]),
        (_KIND.TASK, ["evaluate", "train"]),
    ]
    specs = [group.spec.container_spec for group in request.groups]
    assert [(s.resources.cpu, s.resources.memory, s.resources.gpu) for s in specs] == [
        ("1", "2Gi", ""),
        ("2", "2Gi", ""),
        ("4", "2Gi", "nvidia-l4"),
    ]
    for group, spec in zip(request.groups, specs):
        # The server fills these and rejects a request that sets them.
        assert (spec.image, spec.entrypoint, spec.volumes) == ("", [], [])
        assert (spec.env_vars, spec.name) == ({}, "")
        assert group.spec.scaling_spec.task_queue_trigger is None
    config = {task.name: task for task in request.tasks}["fetch"]
    assert config.max_retries == 2
    assert config.timeout.to_timedelta().total_seconds() == 300


def _identities(request: pb.GetOrCreateWorkflowRequest) -> list[tuple[list[str], Any]]:
    """Each group's tasks and its workers' identity mode, or None without credentials."""
    return [
        (
            list(group.task_names),
            identity.mode
            if (identity := group.spec.container_spec.chalk_workload_identity)
            else None,
        )
        for group in request.groups
    ]


_CREATOR = container_pb.IdentityMode.CREATOR_IDENTITY


def test_a_task_with_chalk_identity_gets_its_own_workers(server):
    @cc.task
    def plain() -> None: ...

    @cc.task(chalk_identity=True)
    def calls_chalk() -> None: ...

    @cc.task(chalk_identity=cc.ChalkIdentity())
    def also_calls_chalk() -> None: ...

    _define().deploy()

    # Only the tasks that asked get credentials, on workers they share.
    assert _identities(server.ensures[0]) == [
        ([], None),
        (["also_calls_chalk", "calls_chalk"], _CREATOR),
    ]


def test_tasks_inherit_the_workflows_chalk_identity(server):
    @cc.task
    def plain() -> None: ...

    @cc.task(cpu="4")
    def big() -> None: ...

    @cc.task(chalk_identity=False)
    def isolated() -> None: ...

    _define(chalk_identity=True).deploy()

    # plain runs on the workflow's workers, big inherits the identity on its own,
    # and isolated opts out onto workers without credentials.
    assert _identities(server.ensures[0]) == [
        ([], _CREATOR),
        (["big"], _CREATOR),
        (["isolated"], None),
    ]


@pytest.mark.parametrize(
    "build",
    [
        lambda: cc.task(chalk_identity=cc.ChalkIdentity(mode="sandbox")),
        lambda: _define(chalk_identity=cc.ChalkIdentity(mode="sandbox")),
    ],
)
def test_workflow_workers_cant_use_sandbox_identity(server, build):
    with pytest.raises(ValueError, match="only supported for sandboxes"):
        build()


def test_chalk_identity_must_be_a_bool_or_chalk_identity(server):
    with pytest.raises(
        TypeError, match="chalk_identity must be a bool or ChalkIdentity"
    ):
        cc.task(chalk_identity="yes")


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"cpu": "lots"}, ValueError),
        ({"cpu": "0"}, ValueError),
        ({"cpu": True}, ValueError),
        ({"memory": 2}, TypeError),
        ({"memory": "512m"}, ValueError),
        ({"gpu": 1}, TypeError),
        ({"image": "python:3.11"}, TypeError),
        ({"image": cc.Image.debian_slim().with_name("trainer")}, ValueError),
    ],
)
def test_invalid_options_fail_at_the_decorator(server, options, error):
    with pytest.raises(error):
        cc.task(**options)
    with pytest.raises(error):
        cc.workflow(**options)


@pytest.mark.parametrize(
    ("value", "normalized"),
    [("1024Mi", "1Gi"), ("1.5Gi", "1536Mi"), ("16G", "16G"), ("1000M", "1G")],
)
def test_equal_memory_amounts_are_spelled_the_same(value, normalized):
    from chalkcompute._workflow_deployment import normalize_memory

    assert normalize_memory(value) == normalized


def test_custom_image_gets_the_runtime_and_keeps_its_files(server, tmp_path):
    (tmp_path / "data.txt").write_text("hello")
    image = (
        cc.Image.debian_slim("3.12")
        .pip_install(["torch"])
        .env({"A": "1"})
        .add_local_file(str(tmp_path / "data.txt"), "/data/data.txt")
    )
    _define(image=image).deploy()

    request = server.ensures[0]
    (group,) = request.groups
    runtime = image.pip_install(["chalkcompute[temporal_worker]==1.2.3"])
    assert group.image == runtime.to_proto()
    assert [mount.mount_path for mount in group.sources] == ["/data"]
    # This file is in the ``tests`` package.
    assert [mount.mount_path for mount in request.sources] == [
        "/__chalk_workflow",
        "/app/tests",
    ]


def test_every_group_installs_the_runtime_at_the_clients_version(server):
    @cc.task(cpu=4)
    def crunch() -> None: ...

    _define(image=cc.Image.debian_slim().pip_install(["numpy"])).deploy()

    (request,) = server.ensures
    assert len(request.groups) == 2
    for group in request.groups:
        assert group.image.steps[-1].step.value.packages == [
            "chalkcompute[temporal_worker]==1.2.3"
        ]


def test_a_dev_build_without_a_wheel_fails_to_deploy(server, monkeypatch):
    monkeypatch.setattr(workflow_deployment, "_sdk_version", lambda: "0.0.0")

    with pytest.raises(cc.WorkflowError, match="CHALK_FUNCTION_LOCAL_SDK_WHEEL"):
        _define().deploy()
    assert server.ensures == []


def test_a_local_wheel_replaces_the_pin(server, tmp_path, monkeypatch):
    wheel = tmp_path / "chalkcompute-0.0.0-cp311-cp311-linux_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "chalkcompute-0.0.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: chalkcompute\nVersion: 0.0.0\n"
            + "Requires-Dist: pyyaml>=6.0.0\n"
            + "Requires-Dist: tomli; python_version < '3.11'\n"
            + "Requires-Dist: temporalio>=1.7,<2 ; extra == 'temporal-worker'\n"
            + "Requires-Dist: torch>=2.5 ; extra == 'weights'\n",
        )
    monkeypatch.setenv("CHALK_FUNCTION_LOCAL_SDK_WHEEL", str(wheel))
    monkeypatch.setattr(workflow_deployment, "_sdk_version", lambda: "0.0.0")
    shipped = _shipped_files(monkeypatch)

    _define().deploy()

    (request,) = server.ensures
    (group,) = request.groups
    install, hook = group.image.steps[-2:]
    assert install.step.value.packages == [
        "pyyaml>=6.0.0",
        "tomli; python_version < '3.11'",
        "temporalio>=1.7,<2",
    ]
    assert "_chalkcompute_dev_wheel.pth" in hook.step.value.commands[0]
    assert shipped[-1][f"/__chalk_workflow/{wheel.name}"] == str(wheel)


def _manifest(files: dict[str, str]) -> dict[str, str]:
    return json.loads(Path(files.pop("/__chalk_workflow/workflow.json")).read_text())


def _shipped_files(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str]]:
    """Record the local files behind each set of source trees."""
    import chalkcompute._workflow_deployment as deployment

    shipped = []
    source_trees = deployment._source_trees

    def record(image: Any) -> Any:
        shipped.append({f.dest: f.src for f in image.lazy_local_files})
        return source_trees(image)

    monkeypatch.setattr(deployment, "_source_trees", record)
    return shipped


_WORKFLOW_SOURCE = """
import chalkcompute as cc

@cc.workflow
async def nightly() -> None: ...
"""


def test_workflow_in_a_package_ships_the_package(server, tmp_path, monkeypatch):
    package = tmp_path / "wfpkg"
    (package / "flows").mkdir(parents=True)
    for path in ("__init__.py", "helpers.py", "flows/__init__.py"):
        (package / path).write_text("")
    (package / "flows" / "nightly.py").write_text(
        "from wfpkg import helpers\n" + _WORKFLOW_SOURCE
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    shipped = _shipped_files(monkeypatch)

    importlib.import_module("wfpkg.flows.nightly").nightly.deploy()

    assert _manifest(shipped[-1]) == {"module": "wfpkg.flows.nightly", "path": "/app"}
    assert set(shipped[-1]) == {
        "/app/wfpkg/__init__.py",
        "/app/wfpkg/helpers.py",
        "/app/wfpkg/flows/__init__.py",
        "/app/wfpkg/flows/nightly.py",
    }
    assert [m.mount_path for m in server.ensures[0].sources] == [
        "/__chalk_workflow",
        "/app/wfpkg",
    ]


def test_loose_script_ships_the_file(server, tmp_path, monkeypatch):
    script = tmp_path / "loose_nightly.py"
    script.write_text(_WORKFLOW_SOURCE)
    (tmp_path / "unrelated.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    shipped = _shipped_files(monkeypatch)

    importlib.import_module("loose_nightly").nightly.deploy()

    assert _manifest(shipped[-1]) == {"module": "loose_nightly", "path": "/app"}
    assert shipped[-1] == {"/app/loose_nightly.py": str(script)}


@pytest.mark.parametrize("filename", ["queue.py", "nightly.pyw", "2nightly.py"])
def test_scripts_workers_cant_import_by_name_fail_to_deploy(server, tmp_path, filename):
    script = tmp_path / filename
    script.write_text(_WORKFLOW_SOURCE)
    loader = importlib.machinery.SourceFileLoader(f"wf_{uuid.uuid4().hex}", str(script))
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_loader(loader.name, loader)
    )
    loader.exec_module(module)

    with pytest.raises(cc.WorkflowError, match="workers can't import by name"):
        module.nightly.deploy()
    assert server.ensures == []


def test_workflow_in_a_package_init_ships_the_package(server, tmp_path, monkeypatch):
    package = tmp_path / "wfinitpkg"
    package.mkdir()
    (package / "__init__.py").write_text(_WORKFLOW_SOURCE)
    (package / "helpers.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    shipped = _shipped_files(monkeypatch)

    importlib.import_module("wfinitpkg").nightly.deploy()

    assert _manifest(shipped[-1]) == {"module": "wfinitpkg", "path": "/app"}
    assert set(shipped[-1]) == {
        "/app/wfinitpkg/__init__.py",
        "/app/wfinitpkg/helpers.py",
    }


@pytest.mark.parametrize(
    "import_line",
    ["import {0}.tasks", "from {0} import tasks", "from {0}.tasks import fetch"],
)
def test_script_importing_tasks_needs_them_in_the_image(
    server, tmp_path, monkeypatch, import_line
):
    package = f"taskpkg{len(import_line)}"
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("")
    (tmp_path / package / "tasks.py").write_text(
        "import chalkcompute as cc\n@cc.task\ndef fetch() -> None: ...\n"
    )
    for name, image in [
        ("bare", "cc.Image.debian_slim()"),
        ("ships", f"cc.Image.debian_slim().add_local_python_source({package!r})"),
        ("installs", f"cc.Image.debian_slim().pip_install([{package!r}])"),
    ]:
        (tmp_path / f"{name}_{package}.py").write_text(
            f"{import_line.format(package)}\n"
            + _WORKFLOW_SOURCE.replace("@cc.workflow", f"@cc.workflow(image={image})")
        )
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(cc.WorkflowError, match="add_local_python_source"):
        importlib.import_module(f"bare_{package}").nightly.deploy()
    assert server.ensures == []

    WORKFLOW_REGISTRY.clear()
    with pytest.warns(UserWarning, match="add_local_python_source"):
        importlib.import_module(f"installs_{package}").nightly.deploy()
    assert len(server.ensures) == 1

    WORKFLOW_REGISTRY.clear()
    importlib.import_module(f"ships_{package}").nightly.deploy()
    (mount,) = server.ensures[1].groups[0].sources
    assert mount.mount_path == f"/app/{package}"


@pytest.mark.parametrize("module", ["wfscripts_nightly", "wfflows.nightly"])
def test_tasks_from_another_package_need_to_be_in_the_image(
    server, tmp_path, monkeypatch, module
):
    common = f"common_{module.split('.')[0]}"
    source, scripts = tmp_path / "src", tmp_path / "scripts"
    for path, text in [
        (source / common / "__init__.py", ""),
        (
            source / common / "tasks.py",
            "import chalkcompute as cc\n@cc.task\ndef fetch() -> None: ...\n",
        ),
        (scripts / "wfflows" / "__init__.py", ""),
        (
            scripts / f"{module.replace('.', '/')}.py",
            f"from {common}.tasks import fetch\n{_WORKFLOW_SOURCE}",
        ),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.syspath_prepend(str(scripts))

    with pytest.raises(cc.WorkflowError, match="add_local_python_source"):
        importlib.import_module(module).nightly.deploy()
    assert server.ensures == []


def test_trailing_slash_mount_still_moves_the_script(server, tmp_path, monkeypatch):
    (tmp_path / "files").mkdir()
    (tmp_path / "files" / "data.txt").write_text("hello")
    files = str(tmp_path / "files")
    image = f"cc.Image.debian_slim().add_local_dir({files!r}, '/app/')"
    (tmp_path / "slash_script.py").write_text(
        _WORKFLOW_SOURCE.replace("@cc.workflow", f"@cc.workflow(image={image})")
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    shipped = _shipped_files(monkeypatch)
    importlib.import_module("slash_script").nightly.deploy()

    assert [m.mount_path for m in server.ensures[0].sources] == [
        "/__chalk_source",
        "/__chalk_workflow",
    ]
    assert _manifest(shipped[-1]) == {
        "module": "slash_script",
        "path": "/__chalk_source",
    }


def test_missing_inputs_uploads_the_listed_trees_and_repeats(
    server, tmp_path, monkeypatch
):
    (tmp_path / "data.txt").write_text("hello")
    image = cc.Image.debian_slim().add_local_file(
        str(tmp_path / "data.txt"), "/data/data.txt"
    )
    uploads = []

    class Volumes:
        @classmethod
        def from_connect(cls, client: Any) -> Volumes:
            return cls()

        def _resolve_prepared(self, name: str, prepared: Any, **_: Any) -> None:
            uploads.append((name, prepared.commit_id))

    import chalkcompute._workflow_deployment as deployment

    monkeypatch.setattr(deployment, "VolumeClient", Volumes)
    workflow = _define(image=image)
    workflow.deploy()
    first = server.ensures.pop()
    wanted = first.sources[0].tree_digest
    (not_wanted,) = (mount.tree_digest for mount in first.groups[0].sources)
    assert wanted != not_wanted

    server.replies = [
        pb.GetOrCreateWorkflowResponse(
            result=Oneof(
                "missing_inputs",
                function_pb.MissingFunctionDeploymentInputs(
                    tree_digests=[wanted],
                    upload_volume=volume_pb.VolumeRef(name="uploads", volume_id="v"),
                ),
            )
        )
    ]
    workflow.deploy()

    assert uploads == [("uploads", wanted)]
    before, after = server.ensures
    assert before == after
    assert before.request_id != first.request_id


def test_pending_image_builds_are_awaited_and_the_call_repeats(server, monkeypatch):
    waited = []

    def wait_for_image_build(client: Any, build_id: str, **_: Any) -> None:
        waited.append(build_id)
        if build_id == "expired":
            raise RpcError(Code.NOT_FOUND, "build record expired")

    monkeypatch.setattr(
        function_deployment, "wait_for_image_build", wait_for_image_build
    )
    builds = [
        pb.PendingWorkflowImageBuild(
            spec_hash=build_id,
            build=sandbox_pb.GetOrBuildCustomImageResponse(build_id=build_id),
        )
        for build_id in ("expired", "build-2")
    ]
    server.replies = [
        pb.GetOrCreateWorkflowResponse(
            result=Oneof(
                "pending_image_builds", pb.PendingWorkflowImageBuilds(builds=builds)
            )
        )
    ]
    _define().deploy()

    assert waited == ["expired", "build-2"]
    before, after = server.ensures
    assert before == after


def test_deploy_returns_the_version(server):
    server.replies = [_complete(reused_version=True)]
    assert _define().deploy() == cc.WorkflowVersionInfo(
        id="version-1", workflow_name="nightly", version=3, reused_version=True
    )


def test_server_errors_are_raised_and_a_later_call_tries_again(server):
    workflow = _define()
    server.replies = [
        RpcError(Code.UNAVAILABLE, "restarting"),
        RpcError(Code.INVALID_ARGUMENT, "bad spec"),
        RpcError(Code.INVALID_ARGUMENT, "still bad"),
    ]
    with pytest.raises(RpcError, match="bad spec"):
        workflow.deploy(poll_interval=0)
    # The transient failure was retried as the same request.
    assert server.ensures[0] == server.ensures[1]
    with pytest.raises(RpcError, match="still bad"):
        workflow.defer()
    assert server.starts == []

    workflow.defer()
    assert len(server.starts) == 1


@pytest.mark.parametrize("deploy_first", [True, False])
def test_runs_share_one_deploy(server, deploy_first):
    workflow = _define()
    if deploy_first:
        workflow.deploy()
    for _ in range(3):
        workflow.run(day="today")

    # Options go to the start; an input with an option's name stays input.
    workflow.with_options(workflow_id="nightly-1", if_closed="reject").defer(
        workflow_id="x"
    )

    assert len(server.ensures) == 1
    assert [s.workflow_version_id for s in server.starts] == ["version-1"] * 4
    assert server.starts[0].input.to_python() == {"day": "today"}
    configured = server.starts[3]
    assert configured.input.to_python() == {"workflow_id": "x"}
    assert configured.workflow_id == "nightly-1"
    assert configured.id_reuse_policy == wf_pb.WorkflowIdReusePolicy.REJECT


def test_run_inside_an_event_loop_is_awaitable(server):
    workflow = _define()

    async def main() -> None:
        await asyncio.gather(workflow.run(), workflow.run())

    asyncio.run(main())
    assert len(server.ensures) == 1
    assert len(server.starts) == 2


def test_bad_input_fails_before_deploying(server):
    with pytest.raises(TypeError, match="isn't a JSON value"):
        _define().run(day=object())
    assert server.ensures == []


@pytest.mark.parametrize("fails", [False, True])
def test_concurrent_runs_share_one_deploy(server, fails):
    workflow = _define()
    server.ensure_seconds = 0.3
    if fails:
        server.replies = [RpcError(Code.INVALID_ARGUMENT, "bad spec")]
    barrier = threading.Barrier(2)
    errors = []

    def run() -> None:
        barrier.wait(timeout=5)
        try:
            workflow.run()
        except RpcError as exc:
            errors.append(exc.message)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert len(server.ensures) == 1
    if fails:
        assert errors == ["bad spec", "bad spec"]
        assert server.starts == []
    else:
        assert [s.workflow_version_id for s in server.starts] == ["version-1"] * 2


@pytest.mark.parametrize("variable", ["CHALK_WORKFLOW_WORKER", "CHALK_REMOTE_FUNCTION"])
def test_containers_never_deploy(server, monkeypatch, variable):
    monkeypatch.setenv(variable, "1")
    workflow = _define()

    assert asyncio.run(workflow(day="today")) == "today"
    assert workflow.deploy() is None
    workflow.run()
    wd._deploy_pending_workflows()

    assert server.ensures == []
    # Started by name, on whichever version is current.
    assert server.starts[0].workflow_version_id == ""
    # The worker finds the workflow in the registry.
    assert "nightly" in WORKFLOW_REGISTRY


def test_old_run_workflow_points_to_run(server):
    with pytest.raises(TypeError, match=r"nightly\.run"):
        cc.run_workflow(_define())


_SCRIPT = """
import os
import chalkcompute as cc
import chalkcompute._workflow_deployment as deployment
from chalkcompute._connect import ConnectClient
from chalkcompute._gen.chalk.workflowcatalog.v1 import service_pb as pb
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from protobuf import Oneof

def call(self, method, request, **kwargs):
    with open(os.environ["CALLS"], "a") as calls:
        calls.write(request.workflow_name + "\\n")
    if os.environ.get("FAIL"):
        raise ConnectError(Code.INVALID_ARGUMENT, "bad spec")
    version = pb.WorkflowVersion(id="version-1", workflow_name="nightly", version=1)
    return pb.GetOrCreateWorkflowResponse(
        result=Oneof("complete", pb.GetOrCreateWorkflowResult(version=version))
    )

class Stub:
    get_or_create_workflow = None

ConnectClient.call = call
# Dev installs are 0.0.0, which workers can't install.
deployment._sdk_version = lambda: "1.2.3"
ConnectClient.stub = lambda self, cls: Stub

@cc.workflow
async def nightly() -> None: ...
"""


_CHILDREN = """
import multiprocessing
if __name__ == "__main__":
    for method in ("fork", "spawn"):
        child = multiprocessing.get_context(method).Process(target=int)
        child.start()
        child.join()
        assert child.exitcode == 0
"""


@pytest.mark.parametrize(
    ("ending", "env", "calls", "exit_code", "stderr"),
    [
        ("", {}, 1, 0, ""),
        ("", {"FAIL": "1"}, 1, 1, "Deployment of workflow 'nightly' failed"),
        ("nightly.deploy()", {}, 1, 0, ""),
        ("", {"CHALK_WORKFLOW_WORKER": "1"}, 0, 0, ""),
        # Only the parent deploys.
        (_CHILDREN, {}, 1, 0, ""),
        # A crash can leave tasks undefined, so nothing is deployed.
        ("raise RuntimeError('crashed')", {}, 0, 1, "crashed"),
    ],
    ids=["defines", "fails", "deployed", "worker", "children", "crashes"],
)
def test_deploy_at_exit(tmp_path, ending, env, calls, exit_code, stderr):
    script = tmp_path / "pipeline.py"
    script.write_text(textwrap.dedent(_SCRIPT) + ending + "\n")
    log = tmp_path / "calls"
    log.touch()
    repo_root = Path(__file__).parents[1]
    environ = {
        key: value
        for key, value in os.environ.items()
        if key
        not in (
            "CHALK_WORKFLOW_WORKER",
            "CHALK_REMOTE_FUNCTION",
            "CHALK_FUNCTION_LOCAL_SDK_WHEEL",
        )
    }
    environ["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root), environ.get("PYTHONPATH", "")]
    )

    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=repo_root,
        env={**environ, "CALLS": str(log), **env},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert log.read_text().splitlines() == ["nightly"] * calls
    assert completed.returncode == exit_code, completed.stderr
    if stderr:
        assert stderr in completed.stderr
    else:
        assert completed.stderr == ""
    if "FAIL" in env:
        assert "bad spec" in completed.stderr


def _schedules_of(server) -> list[pb.WorkflowScheduleConfig]:
    (request,) = server.ensures
    assert request.config is not None
    return list(request.config.schedules)


def _define_scheduled(**options: Any) -> Any:
    """A workflow without parameters, so a schedule needs no inputs."""

    @cc.workflow(**options)
    async def nightly() -> None: ...

    return nightly


def test_a_string_schedule_is_sent_as_the_default_schedule(server):
    version = _define_scheduled(schedule=" 0 6 * * * ").deploy()

    (schedule,) = _schedules_of(server)
    assert schedule.name == "default"
    assert schedule.schedule == "0 6 * * *"
    assert schedule.inputs is None
    assert schedule.execution_timeout is None
    # Unset, so the server applies its default, SKIP.
    assert schedule.overlap_policy == pb.WorkflowScheduleOverlapPolicy.UNSPECIFIED
    # The fake server reports no active schedules.
    assert version.schedules == {}


def test_a_schedule_object_sends_inputs_timeout_and_overlap(server):
    _define(
        schedule=cc.Schedule(
            "6h", inputs={"day": "monday"}, timeout="2h", overlap="allow_all"
        )
    ).deploy()

    (schedule,) = _schedules_of(server)
    assert schedule.name == "default"
    assert schedule.schedule == "6h"
    assert schedule.inputs is not None
    assert schedule.inputs.to_python() == {"day": "monday"}
    assert schedule.execution_timeout is not None
    assert schedule.execution_timeout.to_timedelta().total_seconds() == 7200
    assert schedule.overlap_policy == pb.WorkflowScheduleOverlapPolicy.ALLOW_ALL


def test_several_named_schedules_are_sent(server):
    _define(
        schedules=[
            cc.Schedule("3h", name="incremental", inputs={"day": "today"}),
            cc.Schedule(
                "0 0 * * *", name="full", inputs={"day": "all"}, overlap="skip"
            ),
        ]
    ).deploy()

    incremental, full = _schedules_of(server)
    assert (incremental.name, incremental.schedule) == ("incremental", "3h")
    assert incremental.inputs is not None
    assert incremental.inputs.to_python() == {"day": "today"}
    assert (full.name, full.schedule) == ("full", "0 0 * * *")
    assert full.overlap_policy == pb.WorkflowScheduleOverlapPolicy.SKIP


def test_a_workflows_timeout_bounds_its_runs(server):
    _define(timeout="4h").deploy()
    (request,) = server.ensures
    assert request.config is not None
    assert request.config.execution_timeout is not None
    assert request.config.execution_timeout.to_timedelta().total_seconds() == 4 * 3600


def test_a_workflow_without_a_timeout_sends_none(server):
    _define().deploy()
    (request,) = server.ensures
    assert request.config is not None
    assert request.config.execution_timeout is None


def test_explicit_empty_inputs_are_sent(server):
    _define(schedule=cc.Schedule("3h", inputs={})).deploy()
    (schedule,) = _schedules_of(server)
    assert schedule.inputs is not None
    assert schedule.inputs.to_python() == {}


def test_schedule_names_are_sent_as_given(server):
    # The server decides which names are valid; an empty name isn't the default.
    _define_scheduled(
        schedules=[cc.Schedule("3h", name=" full "), cc.Schedule("1h", name="")]
    ).deploy()
    full, empty = _schedules_of(server)
    assert full.name == " full "
    assert empty.name == ""


def test_a_workflow_without_schedules_sends_none(server):
    _define().deploy()
    assert _schedules_of(server) == []


def test_the_deploy_reports_the_active_schedules(server):
    server.replies.append(
        _complete(
            workflow=pb.Workflow(
                name="nightly",
                active_schedules=[
                    pb.ActiveWorkflowSchedule(name="incremental", cron="0 */3 * * *"),
                    pb.ActiveWorkflowSchedule(name="full", cron="0 0 * * *"),
                ],
            )
        )
    )
    deployed = _define_scheduled(
        schedules=[
            cc.Schedule("3h", name="incremental"),
            cc.Schedule("0 0 * * *", name="full"),
        ]
    ).deploy()
    assert deployed.schedules == {"incremental": "0 */3 * * *", "full": "0 0 * * *"}


def test_a_schedule_whose_inputs_cannot_start_the_workflow_fails_when_defined(server):
    def define(schedule: Any) -> None:
        @cc.workflow(schedule=schedule)
        async def needs_region(region: str, day: str = "") -> str:
            return region + day

    with pytest.raises(ValueError, match=r"missing a required argument: 'region'"):
        define(cc.Schedule("0 6 * * *", inputs={"day": "monday"}))
    with pytest.raises(ValueError, match=r"unexpected keyword argument 'dya'"):
        define(cc.Schedule("0 6 * * *", inputs={"region": "eu", "dya": "monday"}))
    # Nothing was registered or queued to deploy.
    assert "needs_region" not in WORKFLOW_REGISTRY
    assert server.ensures == []

    define(cc.Schedule("0 6 * * *", inputs={"region": "eu"}))
    assert "needs_region" in WORKFLOW_REGISTRY


def test_a_schedule_without_inputs_runs_with_the_parameters_defaults(server):
    # Parameters with defaults take them, as in a call.
    _define(schedule="0 6 * * *").deploy()
    (schedule,) = _schedules_of(server)
    assert schedule.inputs is None

    async def needs_region(region: str) -> str:
        return region

    with pytest.raises(
        ValueError,
        match=r"can't run on its schedule 'full': missing a required argument: 'region'",
    ):
        cc.workflow(
            schedules=[
                cc.Schedule("3h", name="incremental", inputs={"region": "us"}),
                cc.Schedule("0 0 * * *", name="full"),
            ]
        )(needs_region)


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [
        (lambda: cc.Schedule(""), ValueError, "non-empty string"),
        (lambda: cc.Schedule(6), TypeError, "must be a string"),
        (
            lambda: cc.Schedule("6h", overlap="allow"),
            ValueError,
            "'skip' or 'allow_all'",
        ),
        (lambda: cc.Schedule("6h", timeout="soon"), ValueError, "timeout must be"),
        (lambda: cc.Schedule("6h", inputs=["eu"]), TypeError, "inputs must be a dict"),
        (lambda: cc.Schedule("6h", inputs={"at": object()}), TypeError, "isn't a JSON"),
        (
            lambda: cc.Schedule("6h", name=5),
            TypeError,
            "name must be a string, got int",
        ),
        (lambda: _define(timeout="soon"), ValueError, "timeout must be"),
        (
            lambda: _define_scheduled(schedule=6),
            TypeError,
            "a string or a Schedule, got int",
        ),
        (
            lambda: _define_scheduled(schedule="6h", schedules=[cc.Schedule("1h")]),
            TypeError,
            "sets both schedule= and schedules=",
        ),
        (
            lambda: _define_scheduled(schedules=cc.Schedule("6h")),
            TypeError,
            "schedules must be a list of Schedule",
        ),
        (
            lambda: _define_scheduled(schedules=["6h"]),
            TypeError,
            r"chalkcompute\.Schedule\('6h', name=\.\.\.\)",
        ),
        (
            lambda: _define_scheduled(schedules=[cc.Schedule("6h"), cc.Schedule("1h")]),
            ValueError,
            "two schedules named 'default'.*Give each schedule its own name=",
        ),
    ],
)
def test_schedules_are_checked(server, build, error, message):
    with pytest.raises(error, match=message):
        build()


def test_an_empty_schedule_fails_like_a_functions(server):
    with pytest.raises(ValueError) as workflow_error:
        cc.Schedule("")
    with pytest.raises(ValueError) as function_error:

        @cc.function(schedule="")
        def scheduled() -> None: ...

    assert "must be a non-empty string" in str(workflow_error.value)
    assert "must be a non-empty string" in str(function_error.value)

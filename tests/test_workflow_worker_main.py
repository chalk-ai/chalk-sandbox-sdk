"""``python -m chalkcompute.workflows.worker``: startup, and serving a run.

The serving test runs real worker processes against a local Temporal dev server,
with the env the server injects, so it covers the manifest, routes and connection.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from chalkcompute.workflows import worker
from chalkcompute.workflows._definitions import TASK_REGISTRY, WORKFLOW_REGISTRY

_SOURCE = """
from pipelines import helpers
import chalkcompute as cc

@cc.task
def double(x: int) -> int:
    return x * helpers.FACTOR

@cc.task(cpu=2)
async def where(x: int) -> str:
    import asyncio, os, pathlib
    from temporalio import activity
    if os.environ.get("STARTED"):
        pathlib.Path(os.environ["STARTED"]).write_text("started")
        await asyncio.sleep(2)
    return f"{x}@{activity.info().task_queue}"

@cc.workflow
async def nightly(x: int) -> list:
    return [await double(x), await where(x)]

if __name__ == "__main__":
    raise RuntimeError("the deploy block must not run in a worker")
"""


def _write_source(root: Path) -> Path:
    package = root / "app" / "pipelines"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "helpers.py").write_text("FACTOR = 2\n")
    (package / "nightly.py").write_text(textwrap.dedent(_SOURCE))
    manifest = root / "workflow.json"
    manifest.write_text(
        json.dumps({"module": "pipelines.nightly", "path": str(root / "app")})
    )
    return manifest


@pytest.fixture
def isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("CHALK_WORKFLOW_WORKER", "1")
    monkeypatch.setattr(sys, "path", list(sys.path))
    modules = set(sys.modules)
    saved = dict(TASK_REGISTRY), dict(WORKFLOW_REGISTRY)
    TASK_REGISTRY.clear()
    WORKFLOW_REGISTRY.clear()
    yield
    for name in set(sys.modules) - modules:
        del sys.modules[name]
    for registry, entries in zip((TASK_REGISTRY, WORKFLOW_REGISTRY), saved):
        registry.clear()
        registry.update(entries)


def _start(
    manifest: Path, routes: dict[str, str] | None, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """Run main() up to serving, and return the tasks it would serve."""
    served: list[str] = []

    async def fake_serve(tasks, graceful_shutdown) -> None:
        served.extend(task.name for task in tasks)

    monkeypatch.setattr(worker, "serve", fake_serve)
    if routes is None:
        monkeypatch.delenv("CHALK_WORKFLOW_TASK_ROUTES", raising=False)
    else:
        monkeypatch.setenv("CHALK_WORKFLOW_TASK_ROUTES", json.dumps(routes))
    monkeypatch.setenv("CHALK_WORKFLOW_ORCHESTRATOR_TASK_QUEUE", "body-q")
    worker.main(str(manifest))
    return served


def test_startup_imports_the_manifests_module_and_routes_tasks(
    isolated, tmp_path, monkeypatch
) -> None:
    manifest = _write_source(tmp_path)

    # Deploys route every task the deploying process defined, including other
    # workflows' tasks, which this worker never calls.
    routes = {"double": "body-q", "where": "task-q", "elsewhere": "other-q"}
    served = _start(manifest, routes, monkeypatch)

    assert served == ["double"]
    assert "nightly" in WORKFLOW_REGISTRY
    assert TASK_REGISTRY["double"].task_queue is None
    assert TASK_REGISTRY["where"].task_queue == "task-q"


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("no manifest", "workflow manifest is missing or invalid"),
        ("bad manifest", "workflow manifest is missing or invalid"),
        ("import fails", "Importing 'pipelines.nightly'"),
        ("unknown task", "Tasks gone are deployed to this worker, but"),
        ("bad routes", "CHALK_WORKFLOW_TASK_ROUTES must be a JSON object"),
        ("no routes", "CHALK_WORKFLOW_TASK_ROUTES isn't set"),
        ("shadowed", "because another module has the same name"),
        ("bad grace", "GRACEFUL_SHUTDOWN_SECONDS must be a number of seconds"),
    ],
)
def test_startup_failures_exit_non_zero_with_the_reason(
    isolated, tmp_path, monkeypatch, capsys, case, message
) -> None:
    manifest = _write_source(tmp_path)
    routes: dict = {"double": "body-q", "where": "body-q"}
    if case == "no manifest":
        manifest.unlink()
    elif case == "bad manifest":
        manifest.write_text('{"module": 3}')
    elif case == "import fails":
        (tmp_path / "app" / "pipelines" / "helpers.py").write_text("import nope\n")
    elif case == "unknown task":
        routes["gone"] = "body-q"
    elif case == "shadowed":
        # A script named after a module the worker has already imported.
        (tmp_path / "app" / "json.py").write_text(textwrap.dedent(_SOURCE))
        manifest.write_text(
            json.dumps({"module": "json", "path": str(tmp_path / "app")})
        )
    elif case == "bad routes":
        routes = ["double"]  # type: ignore[assignment]
    elif case == "bad grace":
        monkeypatch.setenv("CHALK_WORKFLOW_WORKER_GRACEFUL_SHUTDOWN_SECONDS", "3h")

    with pytest.raises(SystemExit) as exit_info:
        _start(manifest, None if case == "no routes" else routes, monkeypatch)

    assert exit_info.value.code == 1
    assert message in capsys.readouterr().err


def test_an_unreadable_token_file_exits_with_the_reason(
    isolated, tmp_path, monkeypatch, capsys
) -> None:
    manifest = _write_source(tmp_path)
    monkeypatch.setenv("CHALK_WORKFLOW_TASK_ROUTES", '{"double": "body-q"}')
    monkeypatch.setenv("CHALK_WORKFLOW_ORCHESTRATOR_TASK_QUEUE", "body-q")
    monkeypatch.setenv("CHALK_WORKFLOW_ORCHESTRATOR_ADDRESS", "127.0.0.1:1")
    monkeypatch.setenv("CHALK_WORKFLOW_ORCHESTRATOR_TOKEN_FILE", str(tmp_path / "nope"))

    with pytest.raises(SystemExit) as exit_info:
        worker.main(str(manifest))

    assert exit_info.value.code == 1
    assert (
        "Connecting to the orchestrator at 127.0.0.1:1 failed"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("grace", ["10", "0"])
def test_body_and_task_workers_serve_a_run(tmp_path, grace) -> None:
    """Two worker processes, as the server starts them, complete a run, even
    when the task's worker gets SIGTERM while the task runs, if the server's
    grace period lets the task finish."""
    from temporalio.client import WorkflowFailureError
    from temporalio.testing import WorkflowEnvironment

    manifest = _write_source(tmp_path)
    body_queue, task_queue = f"body-{uuid.uuid4()}", f"task-{uuid.uuid4()}"
    routes = json.dumps({"double": body_queue, "where": task_queue})
    started = tmp_path / "started"

    async def run() -> object:
        async with await WorkflowEnvironment.start_local() as env:
            address = env.client.service_client.config.target_host

            def start_worker(queue: str) -> subprocess.Popen[bytes]:
                return subprocess.Popen(
                    [sys.executable, "-c", _RUN_WORKER, str(manifest)],
                    env={
                        **os.environ,
                        "CHALK_WORKFLOW_WORKER": "1",
                        "CHALK_WORKFLOW_TASK_ROUTES": routes,
                        "CHALK_WORKFLOW_ORCHESTRATOR_ADDRESS": address,
                        "CHALK_WORKFLOW_ORCHESTRATOR_NAMESPACE": "default",
                        "CHALK_WORKFLOW_ORCHESTRATOR_INSECURE": "1",
                        "CHALK_WORKFLOW_ORCHESTRATOR_TASK_QUEUE": queue,
                        "STARTED": str(started),
                        "CHALK_WORKFLOW_WORKER_GRACEFUL_SHUTDOWN_SECONDS": grace,
                    },
                )

            workers = [start_worker(body_queue), start_worker(task_queue)]
            try:
                handle = await env.client.start_workflow(
                    "nightly", {"x": 21}, id=str(uuid.uuid4()), task_queue=body_queue
                )
                deadline = time.monotonic() + 60
                while not started.exists():
                    assert time.monotonic() < deadline, "the task never started"
                    await asyncio.sleep(0.05)
                # Like a pod being drained: the running task still finishes,
                # rather than fail with no retry left. The group's replacement
                # pod then completes the task's child workflow.
                drained = workers.pop()
                drained.terminate()
                started.unlink()
                workers.append(start_worker(task_queue))
                try:
                    return await asyncio.wait_for(handle.result(), 60)
                except WorkflowFailureError:
                    return "failed"
                finally:
                    assert drained.wait(timeout=30) == 0
            finally:
                for process in workers:
                    process.terminate()
                for process in workers:
                    # SIGTERM shuts a worker down cleanly.
                    assert process.wait(timeout=30) == 0

    # With no grace the task is cancelled, and with no retries the run fails.
    expected = [42, f"21@{task_queue}"] if grace != "0" else "failed"
    assert asyncio.run(run()) == expected


# The real entry point, reading the manifest from a test path instead of the
# one deploys mount.
_RUN_WORKER = (
    "import sys; from chalkcompute.workflows import worker; worker.main(sys.argv[1])"
)

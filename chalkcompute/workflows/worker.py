"""Serve a deployed workflow's code from one group's task queue.

    python -m chalkcompute.workflows.worker

This is the start command of every group an ``@cc.workflow`` deploy creates. It
needs the ``chalkcompute[temporal_worker]`` extra, which the deploy installs. At
startup it:

1. reads the manifest the deploy shipped with the source, and imports the module
   it names (``CHALK_WORKFLOW_WORKER`` keeps that import from deploying);
2. reads ``CHALK_WORKFLOW_TASK_ROUTES``, the queue serving each task, and the
   ``CHALK_WORKFLOW_ORCHESTRATOR_*`` connection variables;
3. serves the workflows, and the tasks routed to its own queue, until SIGTERM.

Tasks routed to other queues run there, as child workflows. Every group gets the
same routes, so the workflow's group and each task group run the same code.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import math
import os
import signal
import sys
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from chalkcompute.workflows._definitions import (
    TASK_REGISTRY,
    WORKFLOW_REGISTRY,
    TaskDefinition,
)
from chalkcompute.workflows._manifest import MANIFEST_PATH, read_manifest

_logger = logging.getLogger(__name__)

TASK_ROUTES_ENV_VAR = "CHALK_WORKFLOW_TASK_ROUTES"
GRACEFUL_SHUTDOWN_ENV_VAR = "CHALK_WORKFLOW_WORKER_GRACEFUL_SHUTDOWN_SECONDS"
# Fits Kubernetes' default 30s between SIGTERM and SIGKILL, for groups the server
# gives no longer grace period (HOST groups).
_DEFAULT_GRACEFUL_SHUTDOWN = timedelta(seconds=25)


class WorkerStartupError(Exception):
    """The worker can't start; the message says why and what to do."""


def load_module(manifest_path: str) -> str:
    """Import the module the manifest names, so its definitions register."""
    try:
        manifest = read_manifest(manifest_path)
    except ValueError as e:
        raise WorkerStartupError(
            f"The workflow manifest is missing or invalid: {e}. The deploy writes it; "
            + "deploy the workflow again with chalkcompute."
        ) from None
    sys.path.insert(0, manifest.path)
    try:
        importlib.import_module(manifest.module)
    except Exception as e:
        raise WorkerStartupError(
            f"Importing {manifest.module!r} from {manifest.path} failed: "
            + f"{type(e).__name__}: {e}. Add the packages it imports to the image= "
            + "of the workflow and its tasks."
        ) from e
    file = getattr(sys.modules[manifest.module], "__file__", None)
    loaded_from = os.path.abspath(file) if file else ""
    if not loaded_from.startswith(os.path.join(os.path.abspath(manifest.path), "")):
        # Something the worker had already imported has the same name.
        raise WorkerStartupError(
            f"{manifest.module!r} resolved to {loaded_from or 'a built-in module'}, not "
            + f"to the workflow's code in {manifest.path}, because another module has "
            + "the same name. Rename the workflow's file or package."
        )
    if not WORKFLOW_REGISTRY:
        raise WorkerStartupError(
            f"{manifest.module!r} defines no @workflow, so there is nothing to serve."
        )
    return manifest.module


def task_routes() -> dict[str, str]:
    raw = os.getenv(TASK_ROUTES_ENV_VAR)
    if raw is None:
        raise WorkerStartupError(
            f"{TASK_ROUTES_ENV_VAR} isn't set. Chalk sets it in workflow workers; run "
            + "the worker from a deployed workflow."
        )
    try:
        routes = json.loads(raw)
    except ValueError:
        routes = None
    if not isinstance(routes, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in routes.items()
    ):
        raise WorkerStartupError(
            f"{TASK_ROUTES_ENV_VAR} must be a JSON object of task name to task queue, "
            + f"got {raw!r}."
        )
    return routes


def graceful_shutdown() -> timedelta:
    """How long running tasks get to finish after SIGTERM. The server sets it,
    just under the pod's termination grace period."""
    raw = os.getenv(GRACEFUL_SHUTDOWN_ENV_VAR)
    if raw is None:
        return _DEFAULT_GRACEFUL_SHUTDOWN
    try:
        seconds = float(raw)
    except ValueError:
        seconds = -1
    if not (math.isfinite(seconds) and seconds >= 0):
        raise WorkerStartupError(
            f"{GRACEFUL_SHUTDOWN_ENV_VAR} must be a number of seconds, not {raw!r}."
        )
    return timedelta(seconds=seconds)


def route_tasks(
    routes: dict[str, str], own_queue: str
) -> list[TaskDefinition[Any, Any]]:
    """Point each task at the queue serving it, and return those this worker serves.

    A task routed elsewhere that this code doesn't define is never called here:
    the deploy routes every task its process defined, not only this workflow's.
    """
    missing = sorted(
        name
        for name, queue in routes.items()
        if queue == own_queue and name not in TASK_REGISTRY
    )
    if missing:
        raise WorkerStartupError(
            f"Tasks {', '.join(missing)} are deployed to this worker, but the workflow's "
            + "code doesn't define them. Deploy the workflow again from the code you "
            + "want to run."
        )
    served = []
    for name, queue in sorted(routes.items()):
        task = TASK_REGISTRY.get(name)
        if task is None:
            continue
        if queue == own_queue:
            task.task_queue = None
            served.append(task)
        else:
            task.task_queue = queue
    return served


async def serve(
    tasks: Sequence[TaskDefinition[Any, Any]], graceful_shutdown: timedelta
) -> None:
    """Poll this group's queue until SIGTERM or SIGINT."""
    from chalkcompute.workflows._connection import connect, connection_info_from_env
    from chalkcompute.workflows._temporal import create_worker

    try:
        info = connection_info_from_env()
    except ValueError as e:
        raise WorkerStartupError(
            f"The orchestrator connection isn't configured: {e}. Chalk sets these "
            + "variables in workflow workers; run the worker from a deployed workflow."
        ) from None
    async with contextlib.AsyncExitStack() as stack:
        try:
            client = await stack.enter_async_context(connect(info))
        except (OSError, RuntimeError, ValueError) as e:
            raise WorkerStartupError(
                f"Connecting to the orchestrator at {info.address} failed: {e}"
            ) from e
        workflows = list(WORKFLOW_REGISTRY.values())
        # Also serves each of its tasks as the child workflow other groups'
        # workflows start it as.
        worker = create_worker(
            client,
            task_queue=info.task_queue,
            workflows=workflows,
            tasks=tasks,
            task_runners=tasks,
            # Lets running tasks finish when the pod stops; any still running
            # after it are cancelled, and fail unless they have retries left.
            graceful_shutdown_timeout=graceful_shutdown,
        )
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        _logger.info(
            "Serving %d workflow(s) and %d task(s) on task queue %r",
            len(workflows),
            len(tasks),
            info.task_queue,
        )

        async def shut_down_on_signal() -> None:
            await stop.wait()
            _logger.info("Shutting down the workflow worker")
            await worker.shutdown()

        # worker.run() returns once shutdown() completes, and raises on a fatal
        # error, so the process exits non-zero and the replica restarts.
        await asyncio.gather(worker.run(), shut_down_on_signal())


def main(manifest_path: str = MANIFEST_PATH) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        try:
            from chalkcompute.workflows import _temporal  # noqa: F401
        except ImportError as e:
            raise WorkerStartupError(
                f"The workflow runtime isn't installed ({e}). Install "
                + "'chalkcompute[temporal_worker]' in the worker image."
            ) from None
        module = load_module(manifest_path)
        own_queue = os.getenv("CHALK_WORKFLOW_ORCHESTRATOR_TASK_QUEUE", "")
        tasks = route_tasks(task_routes(), own_queue)
        grace = graceful_shutdown()
        _logger.info("Loaded %r", module)
        asyncio.run(serve(tasks, grace))
    except WorkerStartupError as e:
        print(f"Workflow worker failed to start: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

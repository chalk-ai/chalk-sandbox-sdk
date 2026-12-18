from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import textwrap
import threading
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

import pytest

import chalkcompute as cc
from chalkcompute.workflows._context import TaskHandle, current_orchestrator_var
from chalkcompute.workflows._definitions import (
    TASK_REGISTRY,
    WORKFLOW_REGISTRY,
    parse_duration,
)


@pytest.fixture(autouse=True)
def registries(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("CHALK_WORKFLOW_WORKER", raising=False)
    monkeypatch.delenv("CHALK_REMOTE_FUNCTION", raising=False)
    # Don't deploy this file's workflows when pytest exits.
    monkeypatch.setattr("chalkcompute._workflow_definition._exit_workflows", {})
    saved = dict(TASK_REGISTRY), dict(WORKFLOW_REGISTRY)
    TASK_REGISTRY.clear()
    WORKFLOW_REGISTRY.clear()
    yield
    for registry, entries in zip((TASK_REGISTRY, WORKFLOW_REGISTRY), saved):
        registry.clear()
        registry.update(entries)


def test_defining_and_running_locally_never_imports_temporalio() -> None:
    script = textwrap.dedent(
        """
        import asyncio, sys
        sys.modules["temporalio"] = None  # makes `import temporalio` raise
        import chalkcompute as cc

        @cc.task(retries=1, timeout="1m")
        def add(x: int, y: int) -> int:
            return x + y

        @cc.workflow
        async def total(x: int) -> int:
            return await add(x, 1)

        print(asyncio.run(total(1)))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "CHALK_WORKFLOW_WORKER": "1"},
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"


def test_a_task_without_an_executor_runs_in_this_process() -> None:
    @cc.task
    def add(x: int, y: int) -> int:
        return x + y

    @cc.task
    async def negate(x: int) -> int:
        return -x

    assert asyncio.run(add(2, 3)) == 5
    assert asyncio.run(negate(4)) == -4


class _FakeOrchestrator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    async def _result(self) -> str:
        return "from executor"

    def run_task(
        self, task: Any, args: Sequence[Any], kwargs: Mapping[str, Any]
    ) -> Any:
        self.calls.append((task.name, tuple(args), dict(kwargs)))
        return self._result()

    def submit_task(
        self, task: Any, args: Sequence[Any], kwargs: Mapping[str, Any]
    ) -> Any:
        self.calls.append((task.name, tuple(args), dict(kwargs)))
        return TaskHandle(self._result())


def test_a_task_call_goes_to_the_current_executor_instead_of_running() -> None:
    ran: list[int] = []

    @cc.task
    def record(x: int, *, scale: int) -> int:
        ran.append(x)
        return x * scale

    @cc.workflow
    async def body() -> list[str]:
        return [await record(1, scale=2), await record.submit(3, scale=4)]

    fake = _FakeOrchestrator()

    async def run_under_fake() -> list[str]:
        token = current_orchestrator_var.set(fake)
        try:
            # Awaiting a workflow inside a running one runs it inline.
            return await body()
        finally:
            current_orchestrator_var.reset(token)

    assert asyncio.run(run_under_fake()) == ["from executor"] * 2
    assert fake.calls == [
        ("record", (1,), {"scale": 2}),
        ("record", (3,), {"scale": 4}),
    ]
    assert ran == []


def test_a_local_run_retries_tasks_and_runs_submitted_ones_together() -> None:
    attempts: list[int] = []
    both_started = threading.Barrier(2, timeout=10)

    @cc.task(retries=2)
    def flaky() -> int:
        attempts.append(1)
        if len(attempts) < 3:
            raise ValueError("boom")
        return len(attempts)

    @cc.task
    def meet(x: int) -> int:
        # Deadlocks unless both calls run at once.
        both_started.wait()
        return x

    @cc.workflow
    async def nightly() -> list[int]:
        return [await flaky(), *await asyncio.gather(meet.submit(1), meet.submit(2))]

    assert asyncio.run(nightly()) == [3, 1, 2]

    @cc.task(retries=1)
    def always_fails() -> None:
        raise ValueError("nope")

    @cc.workflow
    async def failing() -> None:
        await always_fails()

    with pytest.raises(ValueError, match="nope"):
        asyncio.run(failing())


def test_submit_outside_a_workflow_fails() -> None:
    @cc.task
    def add(x: int) -> int:
        return x

    with pytest.raises(RuntimeError, match="only inside a @workflow"):
        add.submit(1)


def test_definitions_are_checked() -> None:
    with pytest.raises(TypeError, match="must be 'async def'"):

        @cc.workflow
        def not_async() -> None:  # type: ignore[arg-type]
            pass

    @cc.task
    def shared() -> None:
        pass

    def make_other() -> Any:
        @cc.task
        def shared() -> None:
            pass

        return shared

    with pytest.raises(ValueError, match="Two tasks are named 'shared'"):
        make_other()

    with pytest.raises(ValueError, match="retries"):
        cc.task(retries=-1)(lambda: None)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("30s", timedelta(seconds=30)),
        ("1h30m", timedelta(hours=1, minutes=30)),
        ("250ms", timedelta(milliseconds=250)),
        (timedelta(days=2), timedelta(days=2)),
    ],
)
def test_parse_duration(value: Any, expected: timedelta) -> None:
    assert parse_duration("timeout", value) == expected


@pytest.mark.parametrize("value", ["10", "m", "1.5h", "", "0s", timedelta(0), 60])
def test_parse_duration_rejects(value: Any) -> None:
    with pytest.raises(ValueError, match="timeout must be"):
        parse_duration("timeout", value)

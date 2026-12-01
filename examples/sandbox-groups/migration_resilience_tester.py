#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["chalkcompute>=2.14.4", "rich>=13", "connectrpc>=0.12.1"]
# ///
"""Test PostgreSQL migration recovery in a sandbox group with a shared CPU budget.

Requires a Chalk environment secret OPENAI_API_KEY with access to gpt-6.2-sol.

Creates a root sandbox that runs an OpenAI scheduling agent and worker
sandboxes that each run one of eight fixed migration experiments. Each worker
gets a disposable database so a fault such as an immediate PostgreSQL shutdown
can be induced while the control database stays online in another sandbox.
The workers verify transaction state and check that replay leaves exactly one
applied migration.

The group's CPU limit bounds how many experiments the agent can run at once.
The root and each worker reserve half a CPU, so a two-CPU group fits three
workers. The agent discovers the limit through admission and waits for capacity
before launching more experiments.

The run consumes Chalk compute and OpenAI tokens. The launcher terminates the
root and workers on exit.
Set CHALK_API_SERVER if your Chalk environment uses a custom API host.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from threading import Barrier

from chalkcompute import Image, Sandbox, SandboxClient, SandboxGroupLimits
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from _sandbox_group_tui import (
    create_worker,
    emit,
    release_workers,
    root_sandbox,
    run_command,
    run_demo,
    worker_result,
)

SOURCE = Path(__file__).resolve()
RESOURCES = SOURCE.parent / "migration_resilience_tester"
FAULT_PREFIX = "fault-injected: "
GROUP_CPU_LIMIT = "2"
SANDBOX_CPU = "500m"
SCENARIOS = (
    "control",
    "server-crash",
    "lock-timeout",
    "cancel-query",
    "terminate-backend",
    "constraint-error",
    "explicit-rollback",
    "replay-after-commit",
)

# The first three databases stay online together through the fault phase.
# The control checks its startup time after the crash worker recovers.
CRASH_WITNESSES = {"control", "server-crash", "lock-timeout"}
CRASH_WITNESS = Barrier(3, timeout=180)


def run_worker(sandbox: Sandbox, scenario: str, report) -> str:
    if scenario not in SCENARIOS:
        raise ValueError("Unknown migration scenario")
    phases = (
        ("initialize", "postgres-setup.sh"),
        ("exercise", "postgres-experiment.sh"),
        ("verify", "postgres-verify.sh"),
    )
    # Stage the files in /tmp so the unprivileged postgres user can read them.
    for file in ("postgres-env.sh", "migration.sql", *(script for _, script in phases)):
        sandbox.fs.upload_file(RESOURCES / file, f"/tmp/{file}", mode=0o644)

    def report_exercise(phase: str, state: str, detail: str = "") -> None:
        if detail.startswith(FAULT_PREFIX):
            report("Injected fault", "injected", detail.removeprefix(FAULT_PREFIX))
        elif not detail:
            report(phase, state)

    evidence = ""
    for phase, script in phases:
        # The official image contains runuser and an unprivileged postgres user.
        # The SDK's idle entrypoint leaves initdb and startup to this experiment.
        witness = phase == "exercise" and scenario in CRASH_WITNESSES
        if witness:
            CRASH_WITNESS.wait()
        code, output = run_command(
            sandbox,
            report_exercise if phase == "exercise" else report,
            phase,
            "runuser",
            "-u",
            "postgres",
            "--",
            "bash",
            f"/tmp/{script}",
            scenario,
            timeout_secs=120,
            show_output=phase != "verify",
        )
        if witness:
            CRASH_WITNESS.wait()
        lines = output.strip().splitlines()
        if code:
            detail = f": {lines[-1]}" if lines else ""
            raise RuntimeError(f"{phase} failed (exit {code}){detail}")
        if phase == "verify" and lines:
            evidence = lines[-1]
    return evidence


INSTRUCTIONS = """You schedule a queue of PostgreSQL migration experiments.
Launch the next scenario as long as the queue accepts work. When admission
returns RESOURCE_EXHAUSTED, wait for capacity before trying again. Once all
scenarios have launched, wait for their results, then finish. Choose one tool
each turn based on the current queue, worker states, and last scheduling status.
If must_wait is true, choose wait."""

TOOLS = [
    {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "strict": True,
    }
    for name, description in [
        ("launch_next", "Request a worker for the next queued scenario."),
        ("wait", "Wait for a worker result or for released capacity."),
        ("finish", "Finish once every experiment has passed."),
    ]
]


def schedule() -> None:
    from openai import BadRequestError, OpenAI

    emit(
        "root",
        "Group CPU budget",
        "running",
        f"{GROUP_CPU_LIMIT} CPUs total; root and workers each reserve {SANDBOX_CPU} CPU",
    )
    for job in SCENARIOS:
        emit(job, "Await admission", "queued")

    admitted = []
    results = {}
    exhausted = False
    must_wait = False
    status = "ready"
    deadline = time.monotonic() + 900
    with SandboxClient.from_env() as chalk, OpenAI(timeout=45, max_retries=0) as model:
        for turn in range(1, 65):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            for job in admitted:
                result = worker_result(job)
                if result is not None:
                    if not result["ok"]:
                        raise RuntimeError(f"Migration experiment failed: {job}")
                    results[job] = "passed"

            # Standalone requests work without stored responses under Zero Data Retention.
            state = {
                "status": status,
                "queued": SCENARIOS[len(admitted) :],
                "workers": {job: results.get(job, "admitted") for job in admitted},
                "must_wait": must_wait,
            }
            try:
                response = model.responses.create(
                    model="gpt-6.2-sol",
                    instructions=INSTRUCTIONS,
                    input=json.dumps(state),
                    store=False,
                    tools=TOOLS,
                    tool_choice="required",
                    parallel_tool_calls=False,
                    max_output_tokens=1024,
                    timeout=min(45, remaining),
                )
            except BadRequestError as error:
                detail = (
                    error.body.get("message") if isinstance(error.body, dict) else None
                )
                emit(
                    "root",
                    f"OpenAI turn {turn} rejected",
                    "failed",
                    detail or error.message,
                )
                raise SystemExit(1) from error
            (call,) = [item for item in response.output if item.type == "function_call"]
            emit("root", "Agent decision", "running", call.name)

            if call.name == "launch_next" and must_wait:
                status = "wait_required"
            elif call.name == "launch_next" and len(admitted) < len(SCENARIOS):
                job = SCENARIOS[len(admitted)]
                try:
                    # Admission and worker startup overlap so the agent can
                    # keep submitting workers until it hits the CPU ceiling.
                    create_worker(
                        chalk, job, "postgres:16-bookworm", cpu=SANDBOX_CPU, wait=False
                    )
                except ConnectError as error:
                    # Other quotas can also reject a create. Only release the held
                    # workers when Chalk reports exhaustion of the group CPU.
                    reason = error.message.lower()
                    if (
                        error.code != Code.RESOURCE_EXHAUSTED
                        or "sandbox group" not in reason
                        or "cpu" not in reason
                    ):
                        emit(
                            "root",
                            f"Launch {job} failed",
                            "failed",
                            f"{error.code.name}: {error.message}",
                        )
                        raise SystemExit(1) from error
                    status = "RESOURCE_EXHAUSTED"
                    exhausted = must_wait = True
                    emit(
                        "root",
                        "Group CPU limit reached",
                        "blocked",
                        f"Expected {status} at the {GROUP_CPU_LIMIT}-CPU group limit",
                    )
                    release_workers()
                else:
                    admitted.append(job)
                    status = "admitted"
            elif call.name == "launch_next":
                status = "queue_empty"
            elif call.name == "wait":
                if must_wait or len(results) < len(admitted):
                    # Wait for a fresh result when work is pending. Once workers
                    # have reported, give their sandbox terminations time to land.
                    end = min(deadline, time.monotonic() + 25)
                    while time.monotonic() < end:
                        time.sleep(1)
                        if must_wait and len(results) == len(admitted):
                            break
                        if any(
                            worker_result(job) is not None
                            for job in admitted
                            if job not in results
                        ):
                            break
                must_wait = False
                status = "waited"
            elif call.name == "finish" and len(results) == len(SCENARIOS):
                if not exhausted:
                    raise RuntimeError(
                        "All workers admitted without observing the group ceiling"
                    )
                emit(
                    "root",
                    "experiments",
                    "passed",
                    "All eight migration invariants verified",
                )
                return
            elif call.name == "finish":
                status = "experiments_pending"
            else:
                raise RuntimeError("Unexpected scheduling tool")
    raise RuntimeError("Agent reached its turn or time limit")


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = root_sandbox(
        Image.debian_slim("3.12").pip_install(["chalkcompute>=2.14.4", "openai>=1.66"]),
        cpu=SANDBOX_CPU,
        # Allow a fourth descendant request to reach the two-CPU ceiling.
        group_limits=SandboxGroupLimits(max_active_descendants=4, cpu=GROUP_CPU_LIMIT),
    ).add_credentials("api.openai.com", "OPENAI_API_KEY")
    return run_demo(
        "PostgreSQL migration chaos",
        SOURCE,
        root,
        run_worker,
        hold_workers=True,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--root"]:
        schedule()
    else:
        raise SystemExit(main())

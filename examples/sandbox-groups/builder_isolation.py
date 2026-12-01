#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["chalkcompute>=2.14.4", "rich"]
# ///
"""Build a Python wheel in an isolated environment using a sandbox group.

The sandbox group has two members. The publisher sandbox coordinates the
handoff, and the builder sandbox builds the wheel. Package builds execute
code from the package and its build dependencies, so PyPI upload access and
credentials stay with the publisher. A disposable ChalkFS volume carries
the source and wheel between them. The publisher commits a tiny package
fixture to the volume's main ref before it starts the builder with the
same ref mounted. The builder commits its wheel, and the publisher reloads
the ref, checks the expected regular file, and reports its size and SHA-256
digest for a mock PyPI upload.

To demonstrate the isolation, both sandboxes probe PyPI's upload host with an
HTTPS HEAD request and also report whether the PyPI upload token is present.
The publisher has the sandbox-scoped token and can reach the upload host.
The builder's egress allowlist only covers build dependencies, and its environment
has no upload token.

This demo sends no actual artifact or credentials to PyPI.
The two sandboxes and the volume are billable while in use. The controller
terminates the sandboxes before deleting the run's volume and all its versions.
The scoped secret is cleaned up with the publisher.
Set CHALK_API_SERVER if your Chalk environment uses a custom API host.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from chalkcompute import (
    Image,
    Permission,
    Sandbox,
    SandboxClient,
    SandboxGroupLimits,
    Secret,
    VolumeClient,
    VolumeError,
    VolumeMount,
    VolumeNotFoundError,
)

from _sandbox_group_tui import (
    RUN_DIR,
    create_worker,
    emit,
    read_config,
    root_sandbox,
    run_command,
    run_demo,
    wait_for_worker,
)

SOURCE = Path(__file__).resolve()
RESOURCES = SOURCE.parent / "builder_isolation"
TITLE = "Build and stage a wheel"
PYTHON_IMAGE = "python:3.12-slim-trixie"
BUILD_HOSTS = ("pypi.org", "files.pythonhosted.org")
# ChalkFS can vend mount credentials using each sandbox's workload identity.
# These permissions apply to volumes the sandbox has mounted.
MOUNT_PERMISSIONS = (Permission.VOLUME_READ, Permission.VOLUME_WRITE)
PUBLISH_HOST = "upload.pypi.org"
PUBLISH_SECRET = "PYPI_UPLOAD_TOKEN"
MOUNT = Path("/build-handoff")
REF = "main"
WHEEL = "chalk_build_demo-0.1.0-py3-none-any.whl"
STAGE_SOURCE = "stage_source.py"
PROBE_UPLOAD_HOST = "probe_upload_host.py"
BUILD_WHEEL = "build_wheel.py"
INSPECT_WHEEL = "inspect_wheel.py"
CHECK_SECRET_ABSENT = """
import os
import sys

name = sys.argv[1]
if name in os.environ:
    raise SystemExit(f"{name} is present")
"""


def run_builder(sandbox: Sandbox, _job: str, report: Callable[..., None]) -> None:
    for file in (PROBE_UPLOAD_HOST, BUILD_WHEEL):
        sandbox.fs.upload_file(RESOURCES / file, str(RUN_DIR / file))

    report("Probing builder isolation", "running")
    code, output = run_command(
        sandbox,
        lambda *_: None,
        "Publisher secret probe",
        "python",
        "-c",
        CHECK_SECRET_ABSENT,
        PUBLISH_SECRET,
        show_output=False,
    )
    if code:
        raise RuntimeError(f"Publisher secret probe failed: {output.strip()}")
    report("Publisher secret probe", "blocked", f"{PUBLISH_SECRET} absent")

    code, output = run_command(
        sandbox,
        lambda *_: None,
        "Upload host probe",
        "python",
        str(RUN_DIR / PROBE_UPLOAD_HOST),
        PUBLISH_HOST,
        "blocked",
        show_output=False,
    )
    if code:
        raise RuntimeError(f"Expected an HTTPS connection failure\n{output}")
    report("Upload host probe", "blocked", output.strip())

    code, _ = run_command(
        sandbox,
        report,
        "Build wheel",
        "python",
        str(RUN_DIR / BUILD_WHEEL),
        str(MOUNT),
        timeout_secs=180,
        show_output=False,
    )
    if code:
        raise RuntimeError(f"Wheel build failed with exit {code}")
    report("Build wheel", "passed", WHEEL)

    code, output = run_command(
        sandbox,
        report,
        "Commit wheel",
        str(MOUNT / ".chalk-volume/commit"),
        show_output=False,
    )
    if code:
        raise RuntimeError(f"Wheel commit failed\n{output}")
    committed = re.search(r"\bversion (\d+)$", output.strip())
    if committed is None:
        raise RuntimeError(
            f"Wheel commit did not report a ChalkFS volume version: {output}"
        )
    report("Commit wheel", "passed", f"ChalkFS volume version {committed[1]}")


def run_publisher() -> None:
    emit("builder", "Await source commit", "queued")
    volume_name = read_config()["volume_name"]

    def report(phase: str, state: str, detail: str = "") -> None:
        emit("root", phase, state, detail)

    # The publisher is itself executing inside the group root.
    # Its own shell commands access the mounted volume directly.
    def publisher_command(phase: str, *argv: str) -> str:
        report(phase, "running")
        result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        output = result.stdout.strip()
        if result.returncode:
            detail = (result.stdout + result.stderr).strip()
            raise RuntimeError(
                f"{phase} failed with exit {result.returncode}\n{detail}"
            )
        return output

    if not os.environ.get(PUBLISH_SECRET):
        raise RuntimeError(f"{PUBLISH_SECRET} missing from publisher environment")
    report("Publisher secret probe", "passed", f"{PUBLISH_SECRET} present")

    probe = publisher_command(
        "Upload host probe",
        "python",
        str(RUN_DIR / PROBE_UPLOAD_HOST),
        PUBLISH_HOST,
        "reachable",
    )
    report("Upload host probe", "passed", probe)
    publisher_command("Stage source", "python", str(RUN_DIR / STAGE_SOURCE), str(MOUNT))
    report("Stage source", "passed")
    commit = publisher_command("Commit source", str(MOUNT / ".chalk-volume/commit"))
    staged = re.search(r"\bversion (\d+)$", commit)
    if staged is None:
        raise RuntimeError(
            f"Source commit did not report a ChalkFS volume version: {commit}"
        )
    report("Commit source", "passed", f"ChalkFS volume version {staged[1]}")

    with SandboxClient.from_env() as client:
        report("Start builder", "running")
        create_worker(
            client,
            "builder",
            PYTHON_IMAGE,
            hosts=BUILD_HOSTS,
            permissions=MOUNT_PERMISSIONS,
            volumes=[VolumeMount(volume_name, str(MOUNT), ref_name=REF)],
        )
        result = wait_for_worker("builder", timeout=480)
        if not result["ok"]:
            raise RuntimeError(f"Builder failed: {result.get('detail', '')}")

    reload = publisher_command("Reload volume", str(MOUNT / ".chalk-volume/reload"))
    # The mounted control reports the destination version after reloading.
    loaded = re.search(r"(?:\bversion | -> )(\d+)$", reload)
    if loaded is None or int(loaded[1]) <= int(staged[1]):
        raise RuntimeError(f"Reload did not advance past the source version: {reload}")

    report(
        "Reload volume", "passed", f"ChalkFS volume version {staged[1]} → {loaded[1]}"
    )

    inspection = publisher_command(
        "Inspect wheel", "python", str(RUN_DIR / INSPECT_WHEEL), str(MOUNT), WHEEL
    )
    artifact = json.loads(inspection)
    report("Inspect wheel", "passed", inspection)
    report(
        "Ready for mock PyPI upload",
        "passed",
        f"{WHEEL} · ChalkFS volume version {loaded[1]} · "
        f"{artifact['size']} bytes · SHA-256 {artifact['sha256']} · "
        "upload host reachable by publisher, blocked for builder",
    )


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run_id = uuid4().hex
    volume_name = f"group-build-{run_id}"
    with VolumeClient.from_env() as volumes:
        delete_volume = True
        try:
            try:
                # Named v2 volumes use versioned ChalkFS by default.
                volumes.create(volume_name)
            except VolumeError as exc:
                if exc.code == "already_exists":
                    delete_volume = False
                raise

            publisher_image = Image.debian_slim("3.12").pip_install(
                ["chalkcompute>=2.14.4"]
            )
            local_secret = f"CHALK_DEMO_{PUBLISH_SECRET}_{run_id.upper()}"
            root = root_sandbox(
                publisher_image,
                # The sandbox name defines the scope of its generated secret.
                name=f"group-publisher-{run_id}",
                hosts=(*BUILD_HOSTS, PUBLISH_HOST),
                group_limits=SandboxGroupLimits(max_active_descendants=1),
                extra_permissions=(
                    Permission.SANDBOX_READ,
                    Permission.VOLUME_VIEW,
                    *MOUNT_PERMISSIONS,
                ),
                secrets=[
                    Secret.from_local_env(local_secret, env_var_name=PUBLISH_SECRET)
                ],
                volumes=[VolumeMount(volume_name, str(MOUNT), ref_name=REF)],
            )
            # Keep the publisher's scripts and fixture off the shared volume.
            for file in (
                STAGE_SOURCE,
                PROBE_UPLOAD_HOST,
                INSPECT_WHEEL,
                "source/pyproject.toml",
                "source/chalk_build_demo.py",
            ):
                root.fs.add_file(RESOURCES / file, str(RUN_DIR / file))
            os.environ[local_secret] = uuid4().hex
            try:
                return run_demo(
                    TITLE,
                    SOURCE,
                    root,
                    run_builder,
                    config={"volume_name": volume_name},
                )
            finally:
                del os.environ[local_secret]
        finally:
            if delete_volume:
                try:
                    volumes.delete_volume(volume_name)
                except VolumeNotFoundError:
                    pass


if __name__ == "__main__":
    if sys.argv[1:] == ["--root"]:
        try:
            run_publisher()
        except Exception as exc:
            emit("root", "Publisher failed", "failed", str(exc))
            raise SystemExit(1) from exc
    else:
        raise SystemExit(main())

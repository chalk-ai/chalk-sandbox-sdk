#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["chalkcompute>=2.14.4", "rich"]
# ///
"""Limit what package install hooks can reach with per-sandbox egress allowlists.

Creates a controller sandbox that launches four ephemeral worker sandboxes.
Each worker runs one package install under its own egress policy. Because an
install can execute code that fetches binaries from other hosts, the workers
allow package registry and metadata traffic while blocking requests to any
secondary download hosts.

Two workers install semver from npm and packaging from PyPI to show that the
registries are accessible. The other two show how installers handle a blocked
secondary download:

* The mongodb-memory-server postinstall hook tries to fetch MongoDB from
  fastdl.mongodb.org. The npm install can still succeed despite the blocked download.
* The chromedriver-binary wheel build reads Chrome for Testing metadata and
  tries to fetch ChromeDriver from storage.googleapis.com. It needs the binary
  to finish building the wheel.

The workers use public images with npm or uv already installed. This example
uses billable Chalk capacity. The launcher terminates the workers before the
controller, with bounded lifetimes as a fallback.
Set CHALK_API_SERVER if your Chalk environment uses a custom API host.
"""

import argparse
import re
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from chalkcompute import Image, Sandbox, SandboxClient, SandboxGroupLimits

from _sandbox_group_tui import (
    WorkerOutcome,
    create_worker,
    emit,
    root_sandbox,
    run_command,
    run_demo,
    wait_for_worker,
)

SOURCE = Path(__file__).resolve()
WORKER_IMAGES = {
    "node": "node:22-bookworm",
    "python": "ghcr.io/astral-sh/uv:0.9.11-python3.12-trixie",
}
MONGODB_PACKAGE = "mongodb-memory-server@11.0.1"
CHROMEDRIVER_PACKAGE = "chromedriver-binary==154.0.8030.0.0"
DOWNLOAD_URLS = {
    "node": "https://fastdl.mongodb.org/linux/mongodb-linux-x86_64-debian12-8.2.1.tgz",
    "python": (
        "https://storage.googleapis.com/chrome-for-testing-public/"
        "154.0.8030.0/linux64/chromedriver-linux64.zip"
    ),
}
DOWNLOAD_HOSTS = {tool: url.split("/")[2] for tool, url in DOWNLOAD_URLS.items()}

NPM_HOSTS = ("registry.npmjs.org",)
PYPI_HOSTS = ("pypi.org", "files.pythonhosted.org")
WORKER_HOSTS = {
    "node": NPM_HOSTS,
    "python": PYPI_HOSTS,
    "node-unexpected-download": NPM_HOSTS,
    "python-unexpected-download": (*PYPI_HOSTS, "googlechromelabs.github.io"),
}
ROOT_HOSTS = tuple(
    sorted(
        {host for hosts in WORKER_HOSTS.values() for host in hosts}
        | set(DOWNLOAD_HOSTS.values())
    )
)
COMMAND_TIMEOUT = 180


def run_worker(sandbox: Sandbox, job: str, report) -> WorkerOutcome:
    tool, _, scenario = job.partition("-")
    download_host = DOWNLOAD_HOSTS[tool]

    def install_package(
        phase: str, *argv: str, download_diagnostic: str | None = None
    ) -> WorkerOutcome:
        status, output = run_command(
            sandbox,
            report,
            phase,
            *argv,
            timeout_secs=COMMAND_TIMEOUT,
            show_output=download_diagnostic is None,
        )
        lines = [line.strip(" │") for line in output.splitlines() if line.strip(" │")]
        # uv can wrap the exception and URL across several lines.
        diagnostic_text = " ".join(" ".join(lines).split())
        if download_diagnostic and re.search(download_diagnostic, diagnostic_text):
            report(phase, "blocked", f"Download blocked at {download_host}")
        elif status:
            cause = next(
                (
                    line
                    for line in reversed(lines)
                    if re.search(r"\b[\w.]+(?:Error|Exception|Disconnected):", line)
                ),
                lines[-1] if lines else "No installer output",
            )
            report(phase, "failed", f"Exit {status}: {cause}")
        if status:
            return WorkerOutcome("failed", "Package failed to install")
        return WorkerOutcome("passed", "Package installed")

    if tool == "node":
        npm_install = (
            "npm",
            "--prefix",
            "/tmp/npm-package",
            "install",
            "--foreground-scripts",
            "--no-audit",
            "--no-fund",
        )
        if scenario == "unexpected-download":
            return install_package(
                "Install mongodb-memory-server",
                *npm_install,
                MONGODB_PACKAGE,
                download_diagnostic=rf'Download failed for url "https://{re.escape(download_host)}/',
            )
        return install_package("Install semver", *npm_install, "semver@7.6.3")

    pip_install = (
        "uv",
        "pip",
        "install",
        "--python",
        "/usr/local/bin/python3",
        "--default-index",
        "https://pypi.org/simple",
        "--target",
        "/tmp/python-package",
    )
    if scenario == "unexpected-download":
        report("ChromeDriver archive host", "running", download_host)
        # The build wraps URLError with the archive URL. Other connection
        # errors can escape directly from the archive request in setup.py.
        return install_package(
            "Build chromedriver-binary",
            *pip_install,
            CHROMEDRIVER_PACKAGE,
            download_diagnostic=(
                rf"Failed to download chromedriver archive:\s+https://{re.escape(download_host)}/"
                r"|response = urlopen\(url, context=ssl_context\).*"
                r"(?:RemoteDisconnected|ConnectionResetError|ConnectionRefusedError|"
                r"ConnectionAbortedError|TimeoutError|SSLEOFError|ssl\.SSLError):"
            ),
        )
    return install_package("Install packaging", *pip_install, "packaging==24.2")


def run_controller() -> None:
    for tool, url in DOWNLOAD_URLS.items():
        host = DOWNLOAD_HOSTS[tool]
        try:
            with urlopen(Request(url, method="HEAD"), timeout=10) as response:
                emit(
                    "root",
                    "Download host reachable",
                    "running",
                    f"{host}: HTTP {response.status}",
                )
        except (URLError, TimeoutError) as error:
            emit("root", "Download host check", "failed", f"{host}: {error}")
            raise SystemExit(1) from error

    for job in WORKER_HOSTS:
        emit(job, "Await admission", "queued")
    with SandboxClient.from_env() as client:
        # Serialize group admission while workers boot and run independently.
        for job, hosts in WORKER_HOSTS.items():
            image = WORKER_IMAGES[job.split("-", 1)[0]]
            try:
                create_worker(client, job, image, hosts=hosts, wait=False)
            except Exception as error:
                emit("root", f"Start {job} failed", "failed", str(error))
                raise SystemExit(1) from error
            emit(
                "root",
                "Egress allowlist",
                "running",
                f"{job}: {', '.join(sorted(set(hosts)))}",
            )
        results = {job: wait_for_worker(job, timeout=360) for job in WORKER_HOSTS}
        unsuccessful = [job for job, result in results.items() if not result["ok"]]
        if unsuccessful:
            raise RuntimeError(f"Installer workers failed: {', '.join(unsuccessful)}")


def main() -> int:
    if sys.argv[1:] == ["--root"]:
        run_controller()
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = root_sandbox(
        Image.debian_slim("3.12").pip_install(["chalkcompute>=2.14.4"]),
        hosts=ROOT_HOSTS,
        group_limits=SandboxGroupLimits(max_active_descendants=len(WORKER_HOSTS)),
    )
    return run_demo("Installer egress allowlists", SOURCE, root, run_worker)


if __name__ == "__main__":
    raise SystemExit(main())

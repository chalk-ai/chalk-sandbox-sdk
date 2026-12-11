"""Live event display and local supervision for the sandbox group examples."""

import json
import os
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from chalkcompute import (
    ChalkIdentity,
    ComputeClass,
    Image,
    NetworkPolicy,
    OIDCAudiencePolicy,
    Permission,
    Sandbox,
    SandboxClient,
    SandboxGroupLimits,
    SandboxNotFoundError,
    SandboxTerminatedError,
)

RUN_DIR = Path("/tmp/chalk-group-demo")
EVENT_PREFIX = "chalk-demo "
WORKER_START_TIMEOUT = 240
ROOT_SCRIPT = """
import runpy
import sys
from _sandbox_group_tui import emit

sys.argv = ["demo.py", "--root"]
try:
    runpy.run_path("demo.py", run_name="__main__")
except Exception as error:
    emit("root", "Coordinator error", "failed", type(error).__name__)
    sys.exit(1)
"""
Report = Callable[..., None]
STYLES = {
    "queued": ("·", "dim"),
    "starting": ("↗", "cyan"),
    "running": ("●", "bright_cyan"),
    "blocked": ("◆", "yellow"),
    "passed": ("✓", "green"),
    "injected": ("✗", "red"),
    "failed": ("✗", "red"),
}


@dataclass(frozen=True)
class DemoEvent:
    worker: str
    phase: str
    state: str
    detail: str = ""


@dataclass(frozen=True)
class WorkerOutcome:
    """Display the worker's observed result after its work completes."""

    state: Literal["passed", "failed"]
    detail: str


Worker = Callable[[Sandbox, str, Report], WorkerOutcome | str | None]


def terminal_text(text: str) -> str:
    text = re.sub(
        r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)", "", text
    )
    return "".join(char for char in text if char.isprintable())[:240]


@dataclass
class SandboxPane:
    started: float
    updated: float
    egress: str = ""
    history: deque[DemoEvent] = field(default_factory=lambda: deque(maxlen=32))


class Dashboard:
    def __init__(self, title: str) -> None:
        from rich.console import Console

        self.title = title
        self.console = Console()
        self.started = time.monotonic()
        self.panes: dict[str, SandboxPane] = {}
        self.worker_allowlists: dict[str, str] = {}

    def emit(self, event: DemoEvent) -> None:
        event = DemoEvent(
            terminal_text(event.worker),
            terminal_text(event.phase),
            terminal_text(event.state),
            terminal_text(event.detail),
        )
        if not self.console.is_interactive:
            self.console.print(
                f"[{event.state}] {event.worker} | {event.phase} {event.detail}".rstrip(),
                markup=False,
                highlight=False,
            )
            return

        if event.worker == "root" and event.phase == "Egress allowlist":
            job, _, hosts = event.detail.partition(": ")
            self.worker_allowlists[job] = hosts
            return

        now = time.monotonic()
        if event.worker not in self.panes:
            self.panes[event.worker] = SandboxPane(now, now)
        pane = self.panes[event.worker]
        pane.updated = now
        pane.history.append(event)
        if event.phase == "Admitted":
            pane.egress = event.detail

    def render(self):
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        now = time.monotonic()
        headline = Text(
            self.title, "bold bright_cyan", no_wrap=True, overflow="ellipsis"
        )
        headline.append(f"   {now - self.started:5.1f}s", "dim")
        for state, (glyph, style) in STYLES.items():
            count = sum(pane.history[-1].state == state for pane in self.panes.values())
            if count:
                headline.append(f"   {glyph} {count} {state}", style)
        if not self.panes:
            return headline

        width, height = self.console.size
        root = self.panes.get("root") if self.worker_allowlists else None
        panes = [(name, pane) for name, pane in self.panes.items() if pane is not root]
        allowlist_lines = []
        for job, hosts in self.worker_allowlists.items():
            line = Text(f"{job}: ", "bold")
            line.append(hosts)
            allowlist_lines.extend(line.wrap(self.console, max(1, width - 4)))
        # A full-width root panel keeps the allowlists visible through completion.
        root_height = max(8, len(allowlist_lines) + 5) if root is not None else 0
        height -= root_height

        columns = min(len(panes) or 1, max(1, min(3, width // 36)))
        rows = max(1, (len(panes) + columns - 1) // columns)
        if rows * 8 >= height:
            # Prefer narrower panes to clipping entire rows in short terminals.
            columns = min(len(panes) or 1, max(1, min(3, width // 28)))
            rows = max(1, (len(panes) + columns - 1) // columns)
        # Leave room for the worker rows when the root uses several lines for policy.
        min_height = 4 if root is not None else 8
        height = max(min_height, min(20, (height - 1) // rows))
        column_width, extra = divmod(width, columns)
        grid = Table.grid()
        widths = [column_width + (column < extra) for column in range(columns)]
        for pane_width in widths:
            grid.add_column(width=pane_width)

        panels = []
        root_panel = None
        if root is not None:
            panes.append(("root", root))
        for index, (name, pane) in enumerate(panes):
            pane_width = width if pane is root else widths[index % columns]
            pane_height = root_height if pane is root else height
            current = pane.history[-1]
            glyph, style = STYLES[current.state]
            title = Text(name, "bold")
            title.append(f" · {glyph} {current.state}", style)
            elapsed = (
                pane.updated if current.state in {"passed", "failed"} else now
            ) - pane.started
            body = [Text(current.phase, "bold", no_wrap=True, overflow="ellipsis")]
            if pane is root:
                body.append(Text("Worker egress allowlists", "dim"))
                body.extend(allowlist_lines)
            if pane.egress and pane_height >= 7:
                body.append(
                    Text(
                        f"Egress: {pane.egress}",
                        "dim",
                        no_wrap=True,
                        overflow="ellipsis",
                    )
                )
            remaining = pane_height - 2 - len(body)
            recent = []
            # Fit the newest entries first, then display them in chronological order.
            for event in reversed(pane.history):
                if not remaining:
                    break
                command_started = event.state == "running" and not event.detail
                if event is current and not event.detail and not command_started:
                    continue
                marker, event_style = STYLES[event.state]
                line = Text(f"{marker} ", event_style)
                if event.phase != current.phase or not event.detail:
                    line.append(event.phase, event_style if command_started else "dim")
                    if event.detail:
                        line.append(": ")
                line.append(event.detail)
                wrapped = line.wrap(
                    self.console, max(1, pane_width - 4), overflow="fold"
                )
                recent.append(wrapped[:remaining])
                remaining -= len(recent[-1])
            for lines in reversed(recent):
                body.extend(lines)
            panel = Panel(
                Group(*body),
                title=title,
                subtitle=Text(f"{elapsed:.1f}s", "dim"),
                border_style=style,
                height=pane_height,
            )
            if pane is root:
                root_panel = panel
            else:
                panels.append(panel)
        for index in range(0, len(panels), columns):
            grid.add_row(*panels[index : index + columns])
        return (
            Group(headline, root_panel, grid)
            if root_panel is not None
            else Group(headline, grid)
        )


def _write_event(event: dict) -> None:
    # Stdout carries controller events to the local supervisor.
    print(EVENT_PREFIX + json.dumps(event), flush=True)


def emit(worker: str, phase: str, state: str, detail: str = "") -> None:
    _write_event({"worker": worker, "phase": phase, "state": state, "detail": detail})


def root_sandbox(
    image: str | Image,
    *,
    hosts: Sequence[str] = (),
    group_limits: SandboxGroupLimits | None = None,
    extra_permissions: Sequence[Permission] = (),
    **kwargs,
) -> Sandbox:
    api_url = os.environ.get("CHALK_API_SERVER") or "https://api.chalk.ai"
    api_host = urlsplit(api_url).hostname
    if api_host is None:
        raise ValueError("CHALK_API_SERVER must be an absolute URL")
    env = dict(kwargs.pop("env", {}))
    env["CHALK_API_SERVER"] = api_url
    kwargs.setdefault("lifetime", "1200s")
    return Sandbox(
        image=image,
        env=env,
        compute_class=ComputeClass.HOST,
        chalk_identity=ChalkIdentity(
            mode="sandbox",
            permissions=(Permission.SANDBOX_MANAGE, *extra_permissions),
            oidc_audience_policy=OIDCAudiencePolicy.only(()),
        ),
        network_policy=NetworkPolicy(allowed_hosts=sorted({api_host, *hosts})),
        group_limits=group_limits or SandboxGroupLimits(max_active_descendants=4),
        **kwargs,
    )


def create_worker(
    client: SandboxClient,
    job: str,
    image: str | Image,
    *,
    hosts: Sequence[str] = (),
    permissions: Sequence[Permission] = (),
    wait: bool = True,
    **kwargs,
) -> None:
    kwargs.setdefault("lifetime", "900s")
    allowed_hosts = sorted(set(hosts))
    sandbox = Sandbox(
        image=image,
        sandbox_client=client,
        compute_class=ComputeClass.HOST,
        chalk_identity=ChalkIdentity(
            mode="sandbox",
            permissions=permissions,
            oidc_audience_policy=OIDCAudiencePolicy.only(()),
        ),
        network_policy=NetworkPolicy(allowed_hosts=allowed_hosts),
        **kwargs,
    )
    if wait:
        emit(job, "Start sandbox", "starting")
    ready = None
    try:
        sandbox.run(wait=wait, timeout=WORKER_START_TIMEOUT)
        if wait and (info := sandbox.info) is not None and info.status != "running":
            raise RuntimeError(f"Sandbox stopped before the job ran ({info.status})")
        ready = wait
    except Exception as error:
        if wait:
            emit(job, "Start sandbox", "failed", terminal_text(str(error)))
        raise
    finally:
        # An assigned ID remains available for cleanup after a readiness error.
        if sandbox.id:
            if ready is not None:
                emit(
                    job,
                    "Admitted",
                    "starting",
                    ", ".join(allowed_hosts) or "No egress hosts",
                )
            _write_event({"job": job, "sandbox_id": sandbox.id, "ready": ready})
    if sandbox.id is None:
        raise RuntimeError("Child creation did not return a sandbox ID")


def release_workers() -> None:
    _write_event({"release_workers": True})


def read_config() -> dict:
    return json.loads((RUN_DIR / "config.json").read_text())


def worker_result(job: str) -> dict | None:
    try:
        return json.loads((RUN_DIR / "results" / f"{job}.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def wait_for_worker(job: str, timeout: float = 900) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (result := worker_result(job)) is not None:
            return result
        time.sleep(0.25)
    raise TimeoutError(f"No completed worker result for {job}")


def run_command(
    sandbox: Sandbox,
    report: Report,
    phase: str,
    *argv: str,
    timeout_secs: int = 300,
    show_output: bool = True,
) -> tuple[int, str]:
    report(phase, "running")
    output: deque[str] = deque(maxlen=128)
    pending = {"stdout": "", "stderr": ""}
    exit_code = None
    for event in sandbox.exec_stream(*argv, timeout_secs=timeout_secs):
        for stream, chunk in (("stdout", event.stdout), ("stderr", event.stderr)):
            if not chunk:
                continue
            lines = (pending[stream] + chunk).split("\n")
            pending[stream] = lines.pop()[-4096:]
            for line in lines:
                output.append(line[-4096:])
                if show_output and (detail := terminal_text(line)):
                    report(phase, "running", detail)
        if event.error_code:
            raise RuntimeError(f"Sandbox command error ({event.error_code})")
        if event.exit_code is not None:
            exit_code = event.exit_code
        elif event.exit_signal is not None:
            exit_code = 128 + event.exit_signal
    for line in pending.values():
        if line:
            output.append(line)
            if show_output:
                report(phase, "running", terminal_text(line))
    if exit_code is None:
        raise RuntimeError("Sandbox command ended without an exit status")
    return exit_code, "\n".join(output)


def run_demo(
    title: str,
    source: Path,
    root: Sandbox,
    run_worker: Worker,
    *,
    config: dict | None = None,
    hold_workers: bool = False,
) -> int:
    from rich.live import Live

    dashboard = Dashboard(title)
    events: queue.SimpleQueue[DemoEvent | tuple[DemoEvent, threading.Event]] = (
        queue.SimpleQueue()
    )
    stopping = threading.Event()
    can_terminate = threading.Event()
    root_done = threading.Event()
    if not hold_workers:
        can_terminate.set()
    children: dict[str, Sandbox] = {}
    children_lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="chalk-worker")
    succeeded = False
    cleanup_errors: queue.SimpleQueue[str] = queue.SimpleQueue()
    termination_lock = threading.Lock()
    terminated: set[str] = set()

    def terminate(sandbox: Sandbox) -> str | None:
        with termination_lock:
            sandbox_id = sandbox.id
            if sandbox_id is None or sandbox_id in terminated:
                return None
            try:
                sandbox.terminate()
            except (SandboxNotFoundError, SandboxTerminatedError):
                pass
            except Exception as error:
                return type(error).__name__
            terminated.add(sandbox_id)
            return None

    def supervise_worker(child: Sandbox, job: str, ready: bool) -> None:
        def report(phase: str, state: str, detail: str = "") -> None:
            event = DemoEvent(job, phase, state, detail)
            if state == "running" and not detail:
                # Show the phase before the worker starts a potentially silent command.
                rendered = threading.Event()
                events.put((event, rendered))
                while not rendered.wait(0.15):
                    if stopping.is_set():
                        raise RuntimeError("Demo stopped")
            else:
                events.put(event)

        outcome = WorkerOutcome("failed", "Worker did not finish")
        ok = False
        try:
            if not ready:
                deadline = time.monotonic() + WORKER_START_TIMEOUT
                while not stopping.is_set() and time.monotonic() < deadline:
                    status = child.refresh().status
                    if status == "running":
                        break
                    if status in {"failed", "error", "terminated", "succeeded"}:
                        raise RuntimeError(
                            f"Sandbox stopped before the job ran ({status})"
                        )
                    stopping.wait(0.5)
                else:
                    raise TimeoutError("Worker did not become ready")
            summary = run_worker(child, job, report)
            outcome = (
                summary
                if isinstance(summary, WorkerOutcome)
                else WorkerOutcome("passed", summary or "")
            )
            ok = True
        except Exception as error:
            outcome = WorkerOutcome(
                "failed", terminal_text(str(error)) or type(error).__name__
            )
        finally:
            can_terminate.wait()
            if not stopping.is_set():
                if failure := terminate(child):
                    cleanup_errors.put(child.id or job)
                    ok = False
                    outcome = WorkerOutcome(
                        "failed", f"Worker termination failed ({failure})"
                    )
                else:
                    with children_lock:
                        del children[job]
                report("Finished", outcome.state, outcome.detail)
                try:
                    root.fs.write_bytes(
                        str(RUN_DIR / "results" / f"{job}.json"),
                        json.dumps({"ok": ok, "detail": outcome.detail}).encode(),
                        timeout_secs=15,
                    )
                except Exception as error:
                    events.put(
                        DemoEvent(job, "Return result", "failed", type(error).__name__)
                    )

    def drive_root(client: SandboxClient) -> None:
        nonlocal succeeded
        try:
            pending = ""
            exit_code = None
            reported_failure = False
            for event in root.exec_stream(
                "python3",
                "-u",
                "-c",
                ROOT_SCRIPT,
                workdir=str(RUN_DIR),
                timeout_secs=1_100,
            ):
                if event.error_code:
                    raise RuntimeError(
                        f"Coordinator command error ({event.error_code})"
                    )
                if event.exit_code is not None:
                    exit_code = event.exit_code
                if not event.stdout:
                    continue
                lines = (pending + event.stdout).split("\n")
                pending = lines.pop()
                for line in lines:
                    if not line.startswith(EVENT_PREFIX):
                        continue
                    data = json.loads(line.removeprefix(EVENT_PREFIX))
                    if data.get("release_workers"):
                        can_terminate.set()
                    elif "sandbox_id" in data:
                        job = data["job"]
                        child = client.get(data["sandbox_id"])
                        ready = data["ready"]
                        with children_lock:
                            children[job] = child
                            should_start = ready is not None and not stopping.is_set()
                            if should_start:
                                pool.submit(supervise_worker, child, job, ready)
                        if not should_start and (failure := terminate(child)):
                            cleanup_errors.put(child.id or job)
                            events.put(
                                DemoEvent(job, "Cleanup failed", "failed", failure)
                            )
                    else:
                        message = DemoEvent(**data)
                        if message.worker == "root" and message.state == "failed":
                            reported_failure = True
                        events.put(message)
            if exit_code != 0:
                if not reported_failure:
                    raise RuntimeError(f"Coordinator exited with status {exit_code}")
                return
            succeeded = True
        except Exception as error:
            events.put(
                DemoEvent(
                    "root", "Coordinator failed", "failed", terminal_text(str(error))
                )
            )
        finally:
            can_terminate.set()
            root_done.set()

    def drain_events(live: Live | None = None) -> None:
        starts = []
        while True:
            try:
                pending = events.get_nowait()
            except queue.Empty:
                break
            if isinstance(pending, tuple):
                event, rendered = pending
                starts.append(rendered)
            else:
                event = pending
            dashboard.emit(event)
        if live is not None and dashboard.console.is_interactive:
            live.update(dashboard.render(), refresh=True)
        for rendered in starts:
            rendered.set()

    interrupted = False
    with (
        SandboxClient.from_env() as client,
        Live(
            console=dashboard.console,
            auto_refresh=False,
            transient=not dashboard.console.is_interactive,
            redirect_stdout=False,
            redirect_stderr=False,
        ) as live,
    ):
        driver = threading.Thread(target=drive_root, args=(client,), daemon=True)
        try:
            dashboard.emit(DemoEvent("root", "Start coordinator", "starting"))
            if dashboard.console.is_interactive:
                live.update(dashboard.render(), refresh=True)
            root.run(timeout=300)
            root.fs.upload_file(source, str(RUN_DIR / "demo.py"))
            root.fs.upload_file(Path(__file__), str(RUN_DIR / "_sandbox_group_tui.py"))
            root.fs.write_bytes(
                str(RUN_DIR / "config.json"), json.dumps(config or {}).encode()
            )
            dashboard.emit(
                DemoEvent(
                    "root", "Coordinate group", "running", f"Group root {root.id}"
                )
            )
            driver.start()
            while not root_done.wait(0.15):
                drain_events(live)
            drain_events(live)
        except KeyboardInterrupt:
            interrupted = True
            dashboard.emit(DemoEvent("root", "Interrupted", "blocked"))
        except Exception as error:
            dashboard.emit(
                DemoEvent(
                    "root",
                    "Coordinator setup failed",
                    "failed",
                    terminal_text(str(error)),
                )
            )
        finally:
            stopping.set()
            can_terminate.set()
            with children_lock:
                remaining = list(children.items())
            for job, child in reversed(remaining):
                if failure := terminate(child):
                    cleanup_errors.put(child.id or job)
                    dashboard.emit(DemoEvent(job, "Cleanup failed", "failed", failure))
            if failure := terminate(root):
                cleanup_errors.put(root.id or "root")
                dashboard.emit(DemoEvent("root", "Cleanup failed", "failed", failure))
            pool.shutdown(wait=True, cancel_futures=True)
            if driver.ident is not None:
                driver.join(timeout=5)
            drain_events()

        if succeeded and cleanup_errors.empty() and not interrupted:
            dashboard.emit(DemoEvent("root", "Demo complete", "passed"))
        if dashboard.console.is_interactive:
            live.update(dashboard.render())

    if interrupted:
        return 130
    return 0 if succeeded and cleanup_errors.empty() else 1

"""Drive the dashboard's function editor to create a function, and time each stage.

This is a UI-level benchmark: it opens ``/external-functions/new`` in a real
browser, deploys a fresh ``@chalkcompute.function``, calls it once from the Run
panel, and records when each step of that flow happened. Stage boundaries come
from what the page shows. They are the editor's status line ("Building editor
image", "Starting sandbox", ...) and the SDK progress lines streamed into the
deploy log. A few RPCs the page sends fill in the boundaries the UI does not show.

Outputs:

* ``--output``: the full timeline as JSON, including every milestone, RPC, and
  deploy log line with its offset from the Deploy click.
* ``--pyperf-output`` (default ``$CHALK_BENCHMARK_PYPERF_OUTPUT``): one pyperf
  benchmark per stage, for ``.buildkite/run-benchmark.sh`` to upload.

Login modes:

* ``buildkite-oidc`` (CI): mint a one-time code at ``/api/playwright-auth/issue``
  with this job's Buildkite OIDC token and redeem it in the browser. The
  frontend allowlists this pipeline and step key.
* ``chalk-cli`` (local): run ``chalk dashboard --no-browser`` with your own CLI
  login and follow its ``/api/auth/cli-login`` hand-off.

Run it with ``just ui-function-editor-timeline`` or see ``--help``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import secrets
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from playwright.sync_api import BrowserContext, Locator, Page, Request, sync_playwright

DEFAULT_BASE_URL = "https://staging.chalk.dev"
# fraud-template / qa ("ftqa").
DEFAULT_PROJECT_ID = "tmnmau5shs3qe"
DEFAULT_ENVIRONMENT_ID = "tmnmc9beyujew"
DEFAULT_PLAYWRIGHT_EMAIL = "feature-smoke@playwright.chalk.dev"
FUNCTION_NAME_PREFIX = "ui_timeline_"

DEPLOY_TIMEOUT_S = 20 * 60
CALL_TIMEOUT_S = 3 * 60

_RPC_RE = re.compile(r"/(chalk\.[\w.]+Service)/(\w+)$")

# Installed once the editor has loaded. It records (epoch ms, kind, text) for every
# change of the deployment status line and alert, and for each new deploy log line.
_RECORDER_JS = r"""
() => {
  if (window.__chalkTimeline) return;
  const events = [];
  window.__chalkTimeline = events;
  const now = () => performance.timeOrigin + performance.now();
  let lastStatus = null;
  let lastAlert = null;
  let emittedLines = 0;
  let pendingTail = "";
  const scan = () => {
    const section = document.querySelector('section[aria-label="Deployment logs"]');
    const status = section?.querySelector('[role="status"]')?.textContent ?? null;
    if (status !== lastStatus) {
      events.push({ t: now(), kind: "status", text: status });
      lastStatus = status;
    }
    const alert = section?.querySelector('[role="alert"]')?.textContent ?? null;
    if (alert && alert !== lastAlert) {
      events.push({ t: now(), kind: "alert", text: alert });
    }
    lastAlert = alert;
    const log = section?.querySelector('[role="log"]');
    if (!log) return;
    // Exec output arrives as spans that may split a line; the status line is a div.
    const text = Array.from(log.querySelectorAll(":scope > span"))
      .map((span) => span.textContent ?? "")
      .join("");
    const lines = text.split("\n");
    if (lines.length - 1 < emittedLines) {
      // The log was cleared (a new deploy); start over.
      emittedLines = 0;
    }
    // Every line but the last is complete.
    for (; emittedLines < lines.length - 1; emittedLines++) {
      events.push({ t: now(), kind: "log", text: lines[emittedLines] });
    }
    const tail = lines[lines.length - 1];
    if (tail !== pendingTail) {
      pendingTail = tail;
      if (tail.trim()) events.push({ t: now(), kind: "log_partial", text: tail });
    }
  };
  new MutationObserver(scan).observe(document.body, {
    subtree: true,
    childList: true,
    characterData: true,
  });
  scan();
}
"""


@dataclass
class Milestone:
    key: str
    label: str
    t_ms: float


@dataclass
class Recorder:
    rpcs: list[dict[str, Any]] = field(default_factory=list)
    _inflight: dict[int, dict[str, Any]] = field(default_factory=dict)

    def on_request(self, request: Request) -> None:
        match = _RPC_RE.search(request.url.split("?", 1)[0])
        if not match:
            return
        entry = {
            "service": match.group(1),
            "method": match.group(2),
            "start_ms": time.time() * 1000,
        }
        self.rpcs.append(entry)
        self._inflight[id(request)] = entry

    def on_request_done(self, request: Request, ok: bool) -> None:
        entry = self._inflight.pop(id(request), None)
        if entry is None:
            return
        entry["end_ms"] = time.time() * 1000
        entry["ok"] = ok
        if ok:
            response = request.response()
            # Read the status here, while the response is still in hand.
            entry["http_status"] = None if response is None else response.status

    def first_rpc(self, method: str, after_ms: float = 0) -> dict[str, Any] | None:
        return next(
            (
                r
                for r in self.rpcs
                if r["method"] == method and r["start_ms"] >= after_ms
            ),
            None,
        )

    def count_rpc(
        self, method: str, after_ms: float = 0, before_ms: float = float("inf")
    ) -> int:
        return sum(
            1
            for r in self.rpcs
            if r["method"] == method and after_ms <= r["start_ms"] < before_ms
        )


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _section(title: str) -> None:
    # Buildkite renders "--- " lines as collapsible log groups.
    if os.environ.get("BUILDKITE") == "true":
        print(f"--- {title}", flush=True)
    else:
        _log(title)


def _unlock_site_password(page: Page, base_url: str) -> None:
    """Pass the Vercel password wall that protects staging, if it is up."""
    page.goto(base_url + "/")
    field_ = page.locator('input[type="password"]').first
    try:
        field_.wait_for(state="visible", timeout=15_000)
    except Exception:
        return
    password = os.environ.get("CHALK_STAGING_SITE_PASSWORD", "")
    if not password:
        raise RuntimeError(
            f"{base_url} is password protected; set CHALK_STAGING_SITE_PASSWORD."
        )
    field_.fill(password)
    field_.press("Enter")
    field_.wait_for(state="hidden", timeout=30_000)


def _buildkite_oidc_token(audience: str) -> str:
    result = subprocess.run(
        [
            "buildkite-agent",
            "oidc",
            "request-token",
            "--audience",
            audience,
            "--lifetime",
            "60",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    token = result.stdout.strip()
    if not token:
        raise RuntimeError("buildkite-agent returned an empty OIDC token")
    return token


def _redact(value: str) -> None:
    if os.environ.get("BUILDKITE") == "true":
        subprocess.run(
            ["buildkite-agent", "redactor", "add"],
            check=True,
            capture_output=True,
            input=value,
            text=True,
        )


def _login_buildkite_oidc(context: BrowserContext, base_url: str, email: str) -> None:
    endpoint = f"{base_url}/api/playwright-auth/issue"
    token = _buildkite_oidc_token(endpoint)
    _redact(token)
    # context.request shares the browser's cookies, including the site-password cookie.
    issued = context.request.post(
        endpoint,
        data={"email": email},
        headers={"Authorization": f"Bearer {token}"},
    )
    if not issued.ok:
        if '"protection"' in issued.text():
            raise RuntimeError(
                f"Vercel's password wall rejected login issuance (HTTP {issued.status}); "
                "check CHALK_STAGING_SITE_PASSWORD."
            )
        raise RuntimeError(
            f"Playwright login issuance failed with HTTP {issued.status}. The frontend must "
            "allowlist this pipeline, branch, step key, and user "
            "(chalk-private frontend/utils/playwright-auth.ts)."
        )
    code = issued.json().get("code")
    if not isinstance(code, str) or not code:
        raise RuntimeError("Playwright login issuance returned no code")
    _redact(code)
    redeemed = context.request.post(
        f"{base_url}/api/playwright-auth/redeem", data={"code": code}
    )
    if not redeemed.ok:
        raise RuntimeError(
            f"Playwright login redemption failed with HTTP {redeemed.status}"
        )


def _login_chalk_cli(page: Page, base_url: str, chalk_dir: str | None) -> None:
    # CHALK_CLIENT_ID/SECRET in the environment are the service token used for cleanup,
    # and a service token has no dashboard session. Let the CLI use its own login.
    env = {k: v for k, v in os.environ.items() if not k.startswith("CHALK_")}
    result = subprocess.run(
        ["chalk", "dashboard", "--no-browser", "--json"],
        check=True,
        capture_output=True,
        text=True,
        cwd=chalk_dir or None,
        env=env,
    )
    handoff = urlsplit(json.loads(result.stdout)["url"])
    if not handoff.path.endswith("/api/auth/cli-login"):
        raise RuntimeError(
            "chalk dashboard did not return a signed-in link; run `chalk login`."
        )
    # The CLI may know the dashboard under another hostname; the session must land on ours.
    response = page.goto(f"{base_url}{handoff.path}?{handoff.query}")
    if (
        response is None
        or response.status >= 400
        or "/cli-auth-error" in page.url
        or "/login" in page.url
    ):
        status = None if response is None else response.status
        raise RuntimeError(
            f"CLI dashboard hand-off failed (HTTP {status}, landed on {page.url})"
        )


def _run_button(page: Page) -> Locator:
    # The nav rail's "Run" category button shares the accessible name.
    return page.get_by_role("button", name="Run", exact=True).and_(
        page.locator(':not([data-testid^="nav-rail"])')
    )


def _function_source(name: str) -> str:
    return (
        "import chalkcompute\n"
        "\n"
        "\n"
        "@chalkcompute.function()\n"
        f"def {name}(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )


def _delete_function(name: str) -> None:
    import chalkcompute

    try:
        chalkcompute.RemoteFunction.from_name(name).delete()
        _log(f"Deleted function {name}")
    except Exception as exc:  # noqa: BLE001 - cleanup must not mask the run's result
        _log(f"warning: could not delete function {name}: {exc}")


def _sweep_stale_functions(current: str) -> None:
    """Delete functions left behind by earlier runs that died before cleanup."""
    from chalkcompute._connect import ConnectClient
    from chalkcompute._gen.chalk.externalfunctioncatalog.v1 import (
        service_connect as catalog_connect,
    )
    from chalkcompute._gen.chalk.externalfunctioncatalog.v1 import (
        service_pb as catalog_pb,
    )

    client = ConnectClient()
    try:
        stub = client.stub(catalog_connect.ExternalFunctionCatalogServiceClientSync)
        names: list[str] = []
        cursor: str | None = None
        while True:
            response = client.call(
                stub.list_external_functions,
                catalog_pb.ListExternalFunctionsRequest(
                    limit=100, cursor=cursor, search=FUNCTION_NAME_PREFIX
                ),
            )
            names.extend(
                f.name
                for f in response.functions
                if f.name.startswith(FUNCTION_NAME_PREFIX) and f.name != current
            )
            cursor = response.next_cursor or None
            if cursor is None:
                break
    except Exception as exc:  # noqa: BLE001
        _log(f"warning: could not list stale timeline functions: {exc}")
        return
    finally:
        client.close()
    for name in names:
        _delete_function(name)


def _wait_until(predicate: Any, timeout_s: float, what: str, page: Page) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return
        page.wait_for_timeout(250)
    raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for {what}")


def _page_events(page: Page) -> list[dict[str, Any]]:
    return page.evaluate("() => window.__chalkTimeline ?? []")


def _deploy_failure(events: list[dict[str, Any]]) -> str | None:
    alerts = [e["text"] for e in events if e["kind"] == "alert"]
    return alerts[-1] if alerts else None


# Deploy log lines that mark SDK sub-stages, matched against each complete line.
_LOG_MILESTONES: list[tuple[str, str, re.Pattern[str]]] = [
    ("driver_output", "Deploy driver printed its first line", re.compile(r"\S")),
    ("registering", "SDK: registering function", re.compile(r"Registering function")),
    (
        "function_image_build_started",
        "SDK: function image build started",
        re.compile(r"Building image"),
    ),
    (
        "function_image_built",
        "SDK: function image built",
        re.compile(r"Building image\s+\S+\s+built"),
    ),
    (
        "function_registered",
        "SDK: function registered",
        re.compile(r"Function registered"),
    ),
    (
        "waiting_for_readiness",
        "SDK: waiting for readiness",
        re.compile(r"Waiting for readiness"),
    ),
    ("ready", "SDK: scaling group ready", re.compile(r"(?:^|\s)\u2713 Ready\s*$")),
]

# UI status lines (use-editor-sandbox.ts / FunctionDeploymentLogs.tsx).
_STATUS_MILESTONES: list[tuple[str, str, str]] = [
    ("building_editor_image", "UI: building editor image", "Building editor image"),
    ("starting_sandbox", "UI: starting sandbox", "Starting sandbox"),
    ("waiting_for_sandbox", "UI: waiting for sandbox", "Waiting for sandbox"),
    ("deploying_functions", "UI: deploying functions", "Deploying functions"),
]


def _first_event(
    events: list[dict[str, Any]], kind: str, match: Any, after_ms: float
) -> dict[str, Any] | None:
    for event in events:
        if event["kind"] != kind or event["t"] < after_ms or event["text"] is None:
            continue
        text = event["text"]
        if match.search(text) if isinstance(match, re.Pattern) else text == match:
            return event
    return None


def _build_milestones(
    events: list[dict[str, Any]],
    rec: Recorder,
    t_click: float,
    t_deployed: float,
    t_call_click: float | None,
    t_call_done: float | None,
) -> list[Milestone]:
    ms: list[Milestone] = [Milestone("deploy_clicked", "Deploy clicked", t_click)]
    for key, label, text in _STATUS_MILESTONES:
        event = _first_event(events, "status", text, t_click)
        if event is not None:
            ms.append(Milestone(key, label, event["t"]))
    create = rec.first_rpc("CreateSandbox", t_click)
    if create is not None:
        ms.append(
            Milestone(
                "create_sandbox_rpc", "RPC: CreateSandbox sent", create["start_ms"]
            )
        )
    t_deploying = next((m.t_ms for m in ms if m.key == "deploying_functions"), t_click)
    for key, label, pattern in _LOG_MILESTONES:
        event = _first_event(events, "log", pattern, t_deploying)
        if event is not None:
            ms.append(Milestone(key, label, event["t"]))
    load = rec.first_rpc("GetExternalFunctionVersion", t_deploying)
    if load is not None:
        ms.append(
            Milestone(
                "driver_exited",
                "Deploy driver exited (version lookup sent)",
                load["start_ms"],
            )
        )
    ms.append(Milestone("deployed", "UI: deploy finished", t_deployed))
    if t_call_click is not None:
        ms.append(Milestone("call_clicked", "Run Sync clicked", t_call_click))
    if t_call_done is not None:
        ms.append(
            Milestone("call_returned", "UI: first call result shown", t_call_done)
        )
    ms.sort(key=lambda m: m.t_ms)
    return ms


def _stages(milestones: list[Milestone]) -> list[dict[str, Any]]:
    """Each stage runs from one milestone to the next one."""
    stages = []
    for start, end in zip(milestones, milestones[1:]):
        stages.append(
            {
                "name": f"{start.key}__to__{end.key}",
                "from": start.label,
                "to": end.label,
                "seconds": round((end.t_ms - start.t_ms) / 1000, 3),
            }
        )
    return stages


def _summary(milestones: list[Milestone]) -> dict[str, float]:
    at = {m.key: m.t_ms for m in milestones}

    def span(a: str, b: str) -> float | None:
        if a in at and b in at:
            return round((at[b] - at[a]) / 1000, 3)
        return None

    summary = {
        # The coarse phases a person watching the editor sees.
        "editor_image": span("deploy_clicked", "starting_sandbox"),
        "editor_sandbox": span("starting_sandbox", "deploying_functions"),
        "deploy_driver": span("deploying_functions", "driver_exited"),
        "function_image_build": span(
            "function_image_build_started", "function_image_built"
        ),
        "function_readiness": span("waiting_for_readiness", "ready"),
        "load_version": span("driver_exited", "deployed"),
        "deploy_total": span("deploy_clicked", "deployed"),
        "first_call": span("call_clicked", "call_returned"),
        "end_to_end": span("deploy_clicked", "call_returned"),
    }
    return {k: v for k, v in summary.items() if v is not None}


def _pyperf(summary: dict[str, float], metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "metadata": {
            "hostname": socket.gethostname(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "benchmarks": [
            {
                "metadata": {
                    "name": f"function_editor_{name}",
                    "unit": "second",
                    **metadata,
                },
                "runs": [{"values": [seconds]}],
            }
            for name, seconds in summary.items()
        ],
    }


def run(args: argparse.Namespace) -> int:
    base_url = args.base_url.rstrip("/")
    function_name = (
        f"{FUNCTION_NAME_PREFIX}{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"
    )
    artifacts = Path(args.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    rec = Recorder()
    result: dict[str, Any] = {
        "base_url": base_url,
        "project_id": args.project_id,
        "environment_id": args.environment_id,
        "function_name": function_name,
        "login": args.login,
        "buildkite_build_url": os.environ.get("BUILDKITE_BUILD_URL"),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": False,
    }
    exit_code = 1

    if not args.skip_sweep:
        _section(":broom: Delete stale timeline functions")
        _sweep_stale_functions(function_name)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not args.headed)
        context = browser.new_context(viewport={"width": 1600, "height": 1000})
        context.tracing.start(screenshots=True, snapshots=True)
        page = context.new_page()
        page.on("request", rec.on_request)
        page.on("requestfinished", lambda r: rec.on_request_done(r, ok=True))
        page.on("requestfailed", lambda r: rec.on_request_done(r, ok=False))
        events: list[dict[str, Any]] = []
        deployed = False
        t_click: float | None = None
        try:
            _section(":closed_lock_with_key: Sign in to the dashboard")
            _unlock_site_password(page, base_url)
            if args.login == "buildkite-oidc":
                _login_buildkite_oidc(context, base_url, args.email)
            else:
                _login_chalk_cli(page, base_url, args.chalk_dir)

            _section(f":pencil: Open the function editor ({function_name})")
            new_url = (
                f"{base_url}/projects/{quote(args.project_id)}"
                f"/environments/{quote(args.environment_id)}/external-functions/new"
            )
            page.goto(new_url)
            if "/login" in page.url:
                raise RuntimeError(f"Not signed in: {new_url} redirected to {page.url}")
            deploy = page.get_by_role("button", name="Deploy", exact=True)
            deploy.wait_for(timeout=60_000)
            editor = page.get_by_role("textbox", name="Function source", exact=True)
            # Monaco's view layer covers its textarea, so focus it instead of clicking.
            editor.focus()
            editor.press("ControlOrMeta+A")
            page.keyboard.insert_text(_function_source(function_name))
            page.get_by_role("heading", name=f"Function {function_name}").wait_for(
                timeout=30_000
            )
            # The name-availability check is debounced; Deploy enables once it passes.
            _wait_until(deploy.is_enabled, 60, "the Deploy button to enable", page)
            page.evaluate(_RECORDER_JS)

            _section(":rocket: Deploy from the editor")
            t_click = time.time() * 1000
            deploy.click()

            def deploy_done() -> bool:
                events[:] = _page_events(page)
                if (failure := _deploy_failure(events)) is not None:
                    raise RuntimeError(f"Deployment failed: {failure}")
                status_events = [e for e in events if e["kind"] == "status"]
                busy = bool(status_events) and status_events[-1]["text"] is not None
                return (
                    not busy
                    and rec.first_rpc("GetExternalFunctionVersion", t_click) is not None
                    and _run_button(page).is_visible()
                )

            last_printed = 0

            def deploy_done_with_progress() -> bool:
                nonlocal last_printed
                done = deploy_done()
                for event in events[last_printed:]:
                    if event["kind"] in ("status", "log", "alert"):
                        offset = (event["t"] - t_click) / 1000
                        _log(f"+{offset:7.2f}s {event['kind']:>6}: {event['text']}")
                last_printed = len(events)
                return done

            _wait_until(
                deploy_done_with_progress,
                DEPLOY_TIMEOUT_S,
                "the deploy to finish",
                page,
            )
            t_deployed = time.time() * 1000
            deployed = True
            page.screenshot(path=str(artifacts / "deployed.png"), full_page=True)

            _section(":arrow_forward: Call the function from the Run panel")
            # A new function's editor moves to the function's own page once it
            # deploys, which remounts the drawer; open Run only after that.
            page.wait_for_url(
                re.compile(
                    rf"/external-functions/{re.escape(function_name)}(?:[?#]|$)"
                ),
                timeout=60_000,
            )
            page.get_by_role("heading", name=f"Function {function_name}").wait_for()
            page.wait_for_load_state("domcontentloaded")
            run_region = page.get_by_role(
                "region", name=f"Run {function_name}", exact=True
            )
            run_button = _run_button(page)
            run_button.wait_for()
            if run_button.get_attribute("aria-expanded") != "true":
                run_button.click()
            run_region.wait_for(timeout=60_000)
            run_region.get_by_role("spinbutton", name="a", exact=True).fill("3")
            run_region.get_by_role("spinbutton", name="b", exact=True).fill("4")
            t_call_click = time.time() * 1000
            run_region.get_by_role("button", name="Run Sync", exact=True).click()
            run_region.locator("pre").filter(
                has_text=re.compile(r"^\s*7\s*$")
            ).wait_for(timeout=CALL_TIMEOUT_S * 1000)
            t_call_done = time.time() * 1000
            page.screenshot(path=str(artifacts / "called.png"), full_page=True)

            events = _page_events(page)
            milestones = _build_milestones(
                events, rec, t_click, t_deployed, t_call_click, t_call_done
            )
            summary = _summary(milestones)
            image_polls = rec.count_rpc(
                "GetCustomImage",
                t_click,
                next(
                    (m.t_ms for m in milestones if m.key == "starting_sandbox"),
                    float("inf"),
                ),
            )
            result.update(
                ok=True,
                editor_image_rebuilt=image_polls > 0,
                editor_image_build_polls=image_polls,
                summary_seconds=summary,
                milestones=[
                    {
                        "key": m.key,
                        "label": m.label,
                        "offset_s": round((m.t_ms - t_click) / 1000, 3),
                    }
                    for m in milestones
                ],
                stages=_stages(milestones),
            )
            exit_code = 0
        except Exception as exc:  # noqa: BLE001 - recorded, then the run exits non-zero
            result["error"] = f"{type(exc).__name__}: {exc}"
            _log(f"ERROR: {result['error']}")
            try:
                page.screenshot(path=str(artifacts / "failure.png"), full_page=True)
                _log(f"Page URL at failure: {page.url}")
                (artifacts / "failure-aria.txt").write_text(
                    page.locator("body").aria_snapshot()
                )
                events = _page_events(page)
            except Exception:  # noqa: BLE001
                pass
        finally:
            # Offsets are from the Deploy click; before it, from the first recorded event.
            origin = t_click or (events[0]["t"] if events else 0)
            result["events"] = [
                {**e, "offset_s": round((e["t"] - origin) / 1000, 3)}
                for e in events
                if e["kind"] != "log_partial"
            ]
            result["rpcs"] = [
                {**r, "offset_s": round((r["start_ms"] - origin) / 1000, 3)}
                for r in rec.rpcs
            ]
            context.tracing.stop(path=str(artifacts / "trace.zip"))
            context.close()
            browser.close()
            if deployed or not result["ok"]:
                # A failed deploy may still have registered the function.
                _section(":broom: Delete the function")
                _delete_function(function_name)

    Path(args.output).write_text(json.dumps(result, indent=2))
    _log(f"Wrote timeline to {args.output}")
    if result["ok"]:
        _print_report(result)
        pyperf_path = args.pyperf_output or os.environ.get(
            "CHALK_BENCHMARK_PYPERF_OUTPUT"
        )
        if pyperf_path:
            meta = {
                "environment_id": args.environment_id,
                "editor_image_rebuilt": result["editor_image_rebuilt"],
            }
            Path(pyperf_path).write_text(
                json.dumps(_pyperf(result["summary_seconds"], meta))
            )
            _log(f"Wrote pyperf JSON to {pyperf_path}")
    return exit_code


def _print_report(result: dict[str, Any]) -> None:
    _section(":stopwatch: Function editor timeline")
    print(f"{'offset':>9}  milestone")
    for m in result["milestones"]:
        print(f"{m['offset_s']:>8.2f}s  {m['label']}")
    print()
    print(f"{'seconds':>9}  stage")
    for s in result["stages"]:
        print(f"{s['seconds']:>8.2f}s  {s['from']} -> {s['to']}")
    print()
    for name, seconds in result["summary_seconds"].items():
        print(f"{seconds:>8.2f}s  {name}")
    if result["editor_image_rebuilt"]:
        print(
            "\nThe editor image was rebuilt during this run (new chalkcompute release or cache miss)."
        )
    _annotate(result)


def _annotate(result: dict[str, Any]) -> None:
    if os.environ.get("BUILDKITE") != "true":
        return
    rows = "\n".join(
        f"| {s['from']} → {s['to']} | {s['seconds']:.1f}s |" for s in result["stages"]
    )
    totals = ", ".join(
        f"**{k}** {v:.1f}s" for k, v in result["summary_seconds"].items()
    )
    body = (
        "### Function editor timeline\n\n"
        f"{totals}\n\n"
        "| Stage | Duration |\n|---|---|\n"
        f"{rows}\n"
    )
    subprocess.run(
        [
            "buildkite-agent",
            "annotate",
            "--style",
            "info",
            "--context",
            "function-editor-timeline",
        ],
        input=body,
        text=True,
        check=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("CHALK_UI_BASE_URL", DEFAULT_BASE_URL)
    )
    parser.add_argument(
        "--project-id",
        default=os.environ.get("CHALK_UI_PROJECT_ID", DEFAULT_PROJECT_ID),
    )
    parser.add_argument(
        "--environment-id",
        default=os.environ.get("CHALK_ENVIRONMENT_ID", DEFAULT_ENVIRONMENT_ID),
    )
    parser.add_argument(
        "--login",
        choices=("buildkite-oidc", "chalk-cli"),
        default="buildkite-oidc"
        if os.environ.get("BUILDKITE") == "true"
        else "chalk-cli",
    )
    parser.add_argument(
        "--email",
        default=os.environ.get("CHALK_UI_PLAYWRIGHT_EMAIL", DEFAULT_PLAYWRIGHT_EMAIL),
        help="Playwright user to sign in as (buildkite-oidc login only)",
    )
    parser.add_argument(
        "--chalk-dir",
        default=os.environ.get("CHALK_UI_CLI_DIR"),
        help="Directory to run `chalk dashboard` in, to pick its CLI login (chalk-cli login only)",
    )
    parser.add_argument("--output", default="function-editor-timeline.json")
    parser.add_argument("--pyperf-output", default=None)
    parser.add_argument("--artifacts-dir", default="function-editor-timeline-artifacts")
    parser.add_argument(
        "--skip-sweep",
        action="store_true",
        help="Do not delete stale ui_timeline_ functions",
    )
    parser.add_argument("--headed", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())

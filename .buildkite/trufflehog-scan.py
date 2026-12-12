#!/usr/bin/env python3
"""Scan this repository's git history with trufflehog for live (verified) secrets.

Run by `.buildkite/trufflehog.yml` on a schedule. Two modes, chosen by
TRUFFLEHOG_SCAN_MODE:

  recent (default, hourly)
      Fetches every branch, then scans only what changed recently: commits on the
      default branch from the last TRUFFLEHOG_WINDOW_HOURS hours, plus every commit
      unique to a branch whose tip moved in that window (measured from where it
      leaves the default branch). Each commit's *added* lines are written to disk
      without diff prefixes, so multi-line secrets such as PEM keys stay intact, and
      `trufflehog filesystem` scans them. trufflehog's own `--branch` +
      `--since-commit` combination is not used: it silently skips commits.

  full (weekly)
      `trufflehog git --bare` over every commit on every branch.

Only results trufflehog *verified* against the provider fail the build. Results
whose verification errored ("unknown") are listed as a warning. Secret values are
never printed, annotated or uploaded: findings carry the detector name, commit,
path, line and trufflehog's redacted form only.

Exit status: 0 clean, 1 verified secrets found, 2 the scan itself failed.

Environment:
  TRUFFLEHOG_SCAN_MODE      recent | full                      (default recent)
  TRUFFLEHOG_WINDOW_HOURS   recent-mode look-back window       (default 3)
  TRUFFLEHOG_DEFAULT_BRANCH branch everything else is measured against
                            (default $BUILDKITE_PIPELINE_DEFAULT_BRANCH, else main)
  TRUFFLEHOG_REPO_URL       remote to fetch (default $BUILDKITE_REPO)
  TRUFFLEHOG_SEED_BUNDLE    optional gs:// git bundle to seed the clone from, so a
                            fresh agent fetches only the delta
  TRUFFLEHOG_BIN            use this trufflehog binary instead of downloading one
  TRUFFLEHOG_RESULTS        trufflehog --results value (default verified,unknown);
                            add "unverified" to test the pipeline end to end
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

TRUFFLEHOG_VERSION = "3.100.1"
TRUFFLEHOG_SHA256 = {
    "amd64": "b2460688116f29ce33f1afe16d14fef3fa3db928e74ba55a6c9fed392c60ad69",
    "arm64": "017b4f2124199c164579caff85c07839be1c79f6e5908b0f1dd3bccc775c6452",
}

# A branch with more unique commits than this is almost certainly a long-lived
# fork or a mis-based branch; scan only its newest commits so one ref cannot
# blow the hourly budget. The weekly full scan still covers the rest.
MAX_COMMITS_PER_REF = 400
ANNOTATION_ROWS = 50


@dataclass(frozen=True)
class Finding:
    detector: str
    verified: bool
    verification_error: str
    commit: str
    path: str
    line: int
    email: str
    redacted: str
    ref: str


def log(message: str) -> None:
    print(message, flush=True)


def section(title: str) -> None:
    log(f"--- {title}")


def run(args: list[str], *, cwd: Path | None = None, capture: bool = True) -> str:
    result = subprocess.run(
        args,
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout if capture else ""


def git(repo: Path, *args: str) -> str:
    return run(["git", "--git-dir", str(repo), *args])


# --------------------------------------------------------------------------- setup


def install_trufflehog(work: Path) -> str:
    if override := os.environ.get("TRUFFLEHOG_BIN"):
        return override
    machine = platform.machine().lower()
    arch = {
        "x86_64": "amd64",
        "amd64": "amd64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }.get(machine)
    if arch is None:
        raise SystemExit(f"unsupported architecture {machine}")
    name = f"trufflehog_{TRUFFLEHOG_VERSION}_linux_{arch}.tar.gz"
    url = f"https://github.com/trufflesecurity/trufflehog/releases/download/v{TRUFFLEHOG_VERSION}/{name}"
    tarball = work / name
    for attempt in range(4):
        try:
            with (
                urllib.request.urlopen(url, timeout=120) as response,
                open(tarball, "wb") as out,
            ):
                shutil.copyfileobj(response, out)
            break
        except OSError as exc:
            if attempt == 3:
                raise
            log(f"download failed ({exc}); retrying")
            time.sleep(2**attempt)
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    if digest != TRUFFLEHOG_SHA256[arch]:
        raise SystemExit(f"checksum mismatch for {name}: got {digest}")
    with tarfile.open(tarball) as archive:
        member = archive.getmember("trufflehog")
        archive.extract(member, work, filter="data")
    binary = work / "trufflehog"
    binary.chmod(0o755)
    log(run([str(binary), "--version"]).strip() or f"trufflehog {TRUFFLEHOG_VERSION}")
    return str(binary)


def fetch_repo(work: Path, url: str, seed_bundle: str | None) -> Path:
    repo = work / "repo.git"
    if seed_bundle:
        section(":package: Seeding clone from git bundle")
        bundle = work / "seed.bundle"
        try:
            run(["gcloud", "storage", "cp", seed_bundle, str(bundle)], capture=False)
            run(
                ["git", "clone", "--bare", "--quiet", str(bundle), str(repo)],
                capture=False,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            log(f"seed bundle unavailable ({exc}); falling back to a full fetch")
            shutil.rmtree(repo, ignore_errors=True)
        finally:
            bundle.unlink(missing_ok=True)
    if not repo.exists():
        run(["git", "init", "--bare", "--quiet", str(repo)])
    section(":git: Fetching every branch")
    started = time.monotonic()
    run(
        [
            "git",
            "--git-dir",
            str(repo),
            "fetch",
            "--quiet",
            "--prune",
            "--no-tags",
            "--force",
            url,
            "+refs/heads/*:refs/heads/*",
        ],
        capture=False,
    )
    count = len(
        git(repo, "for-each-ref", "--format=%(refname)", "refs/heads/").splitlines()
    )
    log(f"fetched {count} branches in {time.monotonic() - started:.0f}s")
    return repo


# --------------------------------------------------------------------- recent mode


def recent_commits(
    repo: Path, default_branch: str, window_hours: float
) -> dict[str, str]:
    """Commit SHA -> the branch it was selected through."""
    cutoff = int(time.time() - window_hours * 3600)
    default_ref = f"refs/heads/{default_branch}"
    selected: dict[str, str] = {}

    for sha in git(
        repo, "rev-list", "--no-merges", f"--since={cutoff}", default_ref
    ).split():
        selected.setdefault(sha, default_branch)

    refs = git(
        repo, "for-each-ref", "--format=%(committerdate:unix) %(refname)", "refs/heads/"
    )
    moved = []
    for row in refs.splitlines():
        stamp, ref = row.split(" ", 1)
        if ref != default_ref and int(stamp) >= cutoff:
            moved.append(ref)
    log(f"{len(moved)} branches moved in the last {window_hours:g}h")

    for ref in moved:
        shas = git(
            repo,
            "rev-list",
            "--no-merges",
            f"--max-count={MAX_COMMITS_PER_REF}",
            ref,
            f"^{default_ref}",
        ).split()
        for sha in shas:
            selected.setdefault(sha, ref.removeprefix("refs/heads/"))
    return selected


HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def extract_added_lines(
    repo: Path, commits: dict[str, str], out: Path
) -> dict[str, dict]:
    """Write each commit's added lines, per path, under out/<n>. Returns n -> metadata.

    Files are numbered rather than named after their paths so trufflehog never skips
    one for its extension and odd path names cannot escape the directory.
    """
    index: dict[str, dict] = {}
    for sha in commits:
        patch = git(
            repo,
            "show",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--format=",
            "-U0",
            sha,
        )
        for path, lines, line_map in added_lines_by_path(patch):
            name = str(len(index))
            (out / name).write_text(
                "\n".join(lines) + "\n", encoding="utf-8", errors="replace"
            )
            index[name] = {"commit": sha, "path": path, "lines": line_map}
    return index


def added_lines_by_path(patch: str) -> list[tuple[str, list[str], list[int]]]:
    """Split a `git show -U0` patch into (path, added lines, their line numbers)."""
    files: list[tuple[str, list[str], list[int]]] = []
    path: str | None = None
    line_no = 0
    for raw in patch.splitlines():
        if raw.startswith("diff --git "):
            path = None
        elif raw.startswith("+++ "):
            target = raw[4:]
            path = None if target == "/dev/null" else target.removeprefix("b/")
            if path is not None:
                files.append((path, [], []))
        elif match := HUNK.match(raw):
            line_no = int(match.group(1))
        elif raw.startswith("+") and path is not None:
            files[-1][1].append(raw[1:])
            files[-1][2].append(line_no)
            line_no += 1
    return [f for f in files if f[1]]


def scan_recent(
    trufflehog: str, repo: Path, work: Path, default_branch: str, window: float
) -> list[Finding]:
    section(":mag: Selecting recent commits")
    commits = recent_commits(repo, default_branch, window)
    log(f"{len(commits)} commits to scan")
    if not commits:
        return []
    out = work / "added"
    out.mkdir()
    index = extract_added_lines(repo, commits, out)
    log(f"{len(index)} changed files with added lines")
    if not index:
        return []
    emails = {
        sha: git(repo, "log", "-1", "--format=%ae", sha).strip() for sha in commits
    }

    section(":pig: Running trufflehog over added lines")
    findings = []
    for result in run_trufflehog(trufflehog, ["filesystem", str(out)]):
        meta = result.get("SourceMetadata", {}).get("Data", {}).get("Filesystem", {})
        entry = index.get(Path(meta.get("file", "")).name)
        if entry is None:
            log(f"warning: finding in unknown file {meta.get('file')!r}")
            continue
        offset = int(meta.get("line") or 1) - 1
        line_map = entry["lines"]
        line = line_map[offset] if 0 <= offset < len(line_map) else 0
        findings.append(
            to_finding(
                result,
                entry["commit"],
                entry["path"],
                line,
                emails[entry["commit"]],
                commits[entry["commit"]],
            )
        )
    return findings


# ----------------------------------------------------------------------- full mode


def scan_full(trufflehog: str, repo: Path) -> list[Finding]:
    section(":pig: Running trufflehog over the full history of every branch")
    findings = []
    for result in run_trufflehog(trufflehog, ["git", f"file://{repo}", "--bare"]):
        meta = result.get("SourceMetadata", {}).get("Data", {}).get("Git", {})
        findings.append(
            to_finding(
                result,
                meta.get("commit", ""),
                meta.get("file", ""),
                int(meta.get("line") or 0),
                meta.get("email", ""),
                "",
            )
        )
    return findings


# ------------------------------------------------------------------------- shared


def run_trufflehog(trufflehog: str, source: list[str]) -> list[dict]:
    args = [
        trufflehog,
        *source,
        f"--results={os.environ.get('TRUFFLEHOG_RESULTS', 'verified,unknown')}",
        "--json",
        "--no-update",
        "--no-color",
        "--fail-on-scan-errors",
    ]
    started = time.monotonic()
    # stdout carries findings, including raw secret values: keep it off the job log.
    result = subprocess.run(
        args, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    for line in result.stderr.splitlines():
        if '"level":"error"' in line or '"level":"warn"' in line:
            log(scrub_log_line(line))
    if result.returncode not in (0, 183):
        raise SystemExit(f"trufflehog exited {result.returncode}")
    log(f"trufflehog finished in {time.monotonic() - started:.0f}s")
    results = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            results.append(json.loads(line))
    return results


def scrub_log_line(line: str) -> str:
    """trufflehog's log lines are JSON; drop any field that could hold a secret."""
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return line[:300]
    return json.dumps(
        {
            k: v
            for k, v in entry.items()
            if k in ("level", "msg", "error", "source_name", "detector")
        }
    )[:500]


def to_finding(
    result: dict, commit: str, path: str, line: int, email: str, ref: str
) -> Finding:
    redacted = str(result.get("Redacted") or "")
    raw = str(result.get("Raw") or "")
    # Some detectors put the whole credential in Redacted. Never echo more than a
    # short prefix of anything that overlaps the raw value.
    if raw and (raw in redacted or redacted in raw):
        redacted = redacted[:4] + "…" if redacted else ""
    return Finding(
        detector=str(result.get("DetectorName") or result.get("DetectorType")),
        verified=bool(result.get("Verified")),
        verification_error=str(result.get("VerificationError") or ""),
        commit=commit,
        path=path,
        line=line,
        email=email,
        redacted=redacted[:60],
        ref=ref,
    )


def github_base(url: str) -> str | None:
    match = re.search(r"github\.com[:/](.+?)(?:\.git)?$", url)
    return f"https://github.com/{match.group(1)}" if match else None


def md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").replace("`", "'")


def render(findings: list[Finding], verified: bool, repo_url: str) -> str:
    base = github_base(repo_url)
    rows = [
        "| Detector | Commit | Location | Branch | Author | Redacted |",
        "|---|---|---|---|---|---|",
    ]
    for f in findings[:ANNOTATION_ROWS]:
        location = f"{f.path}:{f.line}" if f.line else f.path
        if base and f.commit:
            commit = f"[{f.commit[:10]}]({base}/commit/{f.commit})"
            location = (
                f"[{md_cell(location)}]({base}/blob/{f.commit}/{f.path}#L{f.line})"
            )
        else:
            commit, location = f.commit[:10], md_cell(location)
        detector = (
            f.detector
            if verified
            else f"{f.detector} ({md_cell(f.verification_error)[:80]})"
        )
        rows.append(
            f"| {md_cell(detector)} | {commit} | {location} | {md_cell(f.ref)} | {md_cell(f.email)} | `{md_cell(f.redacted)}` |"
        )
    if len(findings) > ANNOTATION_ROWS:
        rows.append(f"\n…and {len(findings) - ANNOTATION_ROWS} more.")
    return "\n".join(rows)


def annotate(body: str, style: str, context: str) -> None:
    if not os.environ.get("BUILDKITE"):
        log(body)
        return
    subprocess.run(
        ["buildkite-agent", "annotate", "--style", style, "--context", context],
        input=body,
        text=True,
        check=False,
    )


def main() -> int:
    mode = os.environ.get("TRUFFLEHOG_SCAN_MODE", "recent")
    window = float(os.environ.get("TRUFFLEHOG_WINDOW_HOURS", "3"))
    default_branch = (
        os.environ.get("TRUFFLEHOG_DEFAULT_BRANCH")
        or os.environ.get("BUILDKITE_PIPELINE_DEFAULT_BRANCH")
        or "main"
    )
    repo_url = os.environ.get("TRUFFLEHOG_REPO_URL") or os.environ.get("BUILDKITE_REPO")
    if not repo_url:
        raise SystemExit("set TRUFFLEHOG_REPO_URL or BUILDKITE_REPO")
    if mode not in ("recent", "full"):
        raise SystemExit(f"unknown TRUFFLEHOG_SCAN_MODE {mode!r}")

    with tempfile.TemporaryDirectory(prefix="trufflehog-") as tmp:
        work = Path(tmp)
        section(":pig: Installing trufflehog")
        trufflehog = install_trufflehog(work)
        repo = fetch_repo(work, repo_url, os.environ.get("TRUFFLEHOG_SEED_BUNDLE"))
        if mode == "full":
            findings = scan_full(trufflehog, repo)
        else:
            findings = scan_recent(trufflehog, repo, work, default_branch, window)

    # The same secret often appears in several commits; keep every occurrence but
    # sort so one credential's rows sit together.
    findings.sort(key=lambda f: (f.detector, f.redacted, f.commit))
    verified = [f for f in findings if f.verified]
    unknown = [f for f in findings if not f.verified]
    scope = "full history" if mode == "full" else f"commits from the last {window:g}h"

    section(":clipboard: Results")
    log(f"{len(verified)} verified, {len(unknown)} unverifiable")
    if unknown:
        annotate(
            f"**trufflehog: {len(unknown)} possible secrets could not be verified** ({scope}). "
            f"Verification errored, so these may or may not be live.\n\n{render(unknown, False, repo_url)}",
            "warning",
            "trufflehog-unknown",
        )
    if verified:
        annotate(
            f"**trufflehog: {len(verified)} live secrets found** ({scope}). Each was verified "
            "against its provider just now. Revoke or rotate it at the provider, then remove "
            "it from the branch. Deleting the commit alone does not make it safe.\n\n"
            f"{render(verified, True, repo_url)}",
            "error",
            "trufflehog-verified",
        )
        return 1
    annotate(
        f"trufflehog: no live secrets in {scope}.", "success", "trufflehog-verified"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        log(f"scan failed: {exc}")
        sys.exit(2)
    except SystemExit as exc:
        if isinstance(exc.code, str):
            log(f"scan failed: {exc.code}")
            sys.exit(2)
        raise

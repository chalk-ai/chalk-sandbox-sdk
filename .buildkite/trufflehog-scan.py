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

Chalk credentials
      trufflehog has no detector for Chalk's own credentials, so three custom ones
      are added (see CHALK_DETECTORS): service tokens (token-/ts-), user and CLI
      credentials (client-/secret-) and IdP clients (idp-client-/idp-secret-). A
      client ID and secret must appear in the same chunk. trufflehog posts each
      pair to a verifier this script serves on 127.0.0.1, which asks each Chalk API
      host in TRUFFLEHOG_CHALK_API_HOSTS whether the pair is live:
        - token-/client-: a client_credentials exchange at /v1/oauth/token. On
          success the server mints a JWT; the request caps it at one minute and the
          verifier discards it.
        - idp-client-: /idp/token authenticates the client before it reads the
          authorization code, so a request with no code returns invalid_request for
          a valid client and invalid_client otherwise. Nothing is minted.
      A live pair fails the build like any verified secret, and the annotation
      names the host that accepted it and the client ID (not secret) to revoke. A
      pair no host accepts is listed as a warning: usually a fixture.

Internal Chalk secrets
      go-api-server also generates secrets that never leave the platform (see
      INTERNAL_TOKENS): the engine secret, the tenant JWT signing key, the
      NextAuth secret, and signup-link, account-link and signup codes. None can be
      checked without using it for real (minting an engine token, forging a JWT,
      consuming a single-use code), so they are not verified. Instead, any match
      with realistic randomness fails the build as if verified, because these
      must never appear in git and no fixture uses their formats. A low-variety
      match such as engine-000... is listed as a warning.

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
  TRUFFLEHOG_CHALK_API_HOSTS comma-separated Chalk API hosts that verify Chalk
                            credentials (default https://api.chalk.ai,
                            https://api.staging.chalk.dev)
  TRUFFLEHOG_INCLUDE_UNVERIFIED  set to 1 to list unverified third-party matches as
                            warnings too, to test the pipeline end to end
"""

from __future__ import annotations

import dataclasses
import hashlib
import http.server
import itertools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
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

DEFAULT_CHALK_API_HOSTS = "https://api.chalk.ai,https://api.staging.chalk.dev"
# Pairs to try per chunk. A file of many credentials yields every id x secret
# combination; past this, the chunk is a fixture or dump, not a leaked pair.
MAX_CHALK_PAIRS = 16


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
    # Short hash of the raw credential: groups one secret's occurrences without
    # revealing it, and lets people match alerts across runs.
    fingerprint: str = ""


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


# -------------------------------------------------------------- Chalk credentials


@dataclass(frozen=True)
class ChalkDetector:
    name: str  # trufflehog custom detector name; comes back as ExtraData.name
    label: str
    client_id: str  # prefix + 16 random bytes in hex (go-api-server cryptohelpers)
    secret: str  # prefix + 32 random bytes in hex
    endpoint: str  # "oauth" or "idp"

    def pattern(self, prefix: str, hex_chars: int) -> str:
        # RE2 has no lookbehind; the leading class keeps client- from matching inside
        # idp-client- (and secret- inside idp-secret-).
        return rf"(?:^|[^0-9A-Za-z_-])({re.escape(prefix)}[0-9a-f]{{{hex_chars}}})\b"

    @property
    def id_regex(self) -> str:
        return self.pattern(self.client_id, 32)

    @property
    def secret_regex(self) -> str:
        return self.pattern(self.secret, 64)

    def extract(self, values: list[str], prefix: str, hex_chars: int) -> list[str]:
        # Python-side twin of pattern(). It ends with a lookahead rather than \b
        # because trufflehog's Raw runs the ID and secret together
        # ("token-<hex>ts-<hex>").
        pattern = (
            rf"(?<![0-9A-Za-z_-]){re.escape(prefix)}[0-9a-f]{{{hex_chars}}}(?![0-9a-f])"
        )
        found = set()
        for value in values:
            found.update(re.findall(pattern, value))
        return sorted(found)


CHALK_DETECTORS = {
    d.name: d
    for d in (
        # go-api-server/agent/service.go: service tokens.
        ChalkDetector(
            "ChalkServiceToken", "Chalk service token", "token-", "ts-", "oauth"
        ),
        # go-api-server/auth/module.go: user and CLI credentials.
        ChalkDetector(
            "ChalkUserCredential",
            "Chalk user credential",
            "client-",
            "secret-",
            "oauth",
        ),
        # go-api-server/idp/clients.go: IdP (OIDC) clients.
        ChalkDetector(
            "ChalkIdpClient", "Chalk IdP client", "idp-client-", "idp-secret-", "idp"
        ),
    )
}


@dataclass(frozen=True)
class InternalToken:
    name: str  # trufflehog custom detector name; comes back as ExtraData.name
    label: str
    prefix: str
    hex_chars: int

    @property
    def regex(self) -> str:
        return rf"(?:^|[^0-9A-Za-z_-])({re.escape(self.prefix)}[0-9a-f]{{{self.hex_chars}}})\b"

    def extract(self, value: str) -> str:
        pattern = rf"(?<![0-9A-Za-z_-]){re.escape(self.prefix)}[0-9a-f]{{{self.hex_chars}}}(?![0-9a-f])"
        match = re.search(pattern, value)
        return match.group(0) if match else ""


# Every cryptohelpers.GenerateRandomHexStringWithPrefix secret in go-api-server that
# is not covered by CHALK_DETECTORS. sl- (signup-link public ID) is not a secret.
INTERNAL_TOKENS = {
    t.name: t
    for t in (
        # app/kube_bootstrap.go: ENGINE_SECRET, the client secret engines exchange for tokens.
        InternalToken(
            "ChalkEngineSecret", "Chalk engine secret (ENGINE_SECRET)", "engine-", 64
        ),
        # app/kube_bootstrap.go: TENANT_JWT_SECRET, which signs tenant JWTs.
        InternalToken(
            "ChalkTenantJwtSecret",
            "Chalk tenant JWT secret (TENANT_JWT_SECRET)",
            "tenant-",
            64,
        ),
        # app/kube_bootstrap.go: NEXT_AUTH_SECRET, the frontend session signing key.
        InternalToken(
            "ChalkNextAuthSecret",
            "Chalk NextAuth secret (NEXT_AUTH_SECRET)",
            "auth-",
            64,
        ),
        # signuplink/module.go: signup-link access token.
        InternalToken(
            "ChalkSignupLinkToken", "Chalk signup-link access token", "sla-", 64
        ),
        # auth/module.go: account-link code.
        InternalToken("ChalkAccountLinkCode", "Chalk account-link code", "link-", 64),
        # signupcode/code.go: self-service signup code.
        InternalToken("ChalkSignupCode", "Chalk signup code", "sc-", 40),
    )
}
# A real secret of 20+ random bytes uses nearly all 16 hex digits and never repeats
# a short unit. Placeholders do one or the other: 000..., deadbeefdeadbeef...,
# 0123456789abcdef0123... (go-api-server/signupcode/code_test.go).
MIN_DISTINCT_HEX_DIGITS = 10
MAX_PLACEHOLDER_PERIOD = 16


def looks_random(body: str) -> bool:
    if len(set(body)) < MIN_DISTINCT_HEX_DIGITS:
        return False
    for period in range(1, MAX_PLACEHOLDER_PERIOD + 1):
        if len(body) > period and all(
            body[i] == body[i % period] for i in range(len(body))
        ):
            return False
    return True


class ChalkVerifier:
    """Answers trufflehog's custom-detector verify webhook on 127.0.0.1.

    trufflehog POSTs {detector name: {"client_id": [...], "client_secret": [...]}}
    and treats HTTP 200 as verified. The verifier remembers which host accepted
    each client ID so findings can say where to revoke it.
    """

    def __init__(self, hosts: list[str]) -> None:
        self.hosts = hosts
        self.lock = threading.Lock()
        self.cache: dict[tuple[str, str], tuple[str | None, str]] = {}
        self.live: dict[str, str] = {}  # client id -> host that accepted it
        self.errors: dict[str, str] = {}  # client id -> why no host could answer
        self.checks = 0
        verifier = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 (http.server's naming)
                try:
                    body = json.loads(
                        self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    )
                    ok = verifier.handle(self.path.strip("/"), body)
                except Exception as exc:  # never let a bad request kill the scan
                    log(f"chalk verifier: {type(exc).__name__}")
                    ok = False
                self.send_response(200 if ok else 403)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()

    def handle(self, name: str, body: dict) -> bool:
        detector = CHALK_DETECTORS.get(name)
        if detector is None:
            return False
        groups = body.get(name) or next(iter(body.values()), {})
        ids = detector.extract(groups.get("client_id", []), detector.client_id, 32)
        secrets = detector.extract(groups.get("client_secret", []), detector.secret, 64)
        live = False
        for client_id, secret in itertools.islice(
            itertools.product(ids, secrets), MAX_CHALK_PAIRS
        ):
            host, error = self.check(detector, client_id, secret)
            with self.lock:
                if host:
                    self.live[client_id] = host
                    live = True
                elif error:
                    self.errors.setdefault(client_id, error)
        return live

    def check(
        self, detector: ChalkDetector, client_id: str, secret: str
    ) -> tuple[str | None, str]:
        """(host that accepted the pair, or None; error if no host could answer)."""
        key = (client_id, secret)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        errors = []
        answered = False
        host_found = None
        for host in self.hosts:
            try:
                live = self.ask(detector, host, client_id, secret)
            except (OSError, ValueError) as exc:
                errors.append(
                    f"{urllib.parse.urlparse(host).netloc}: {type(exc).__name__}"
                )
                continue
            answered = True
            if live:
                host_found = host
                break
        result = (host_found, "" if answered else "; ".join(errors))
        with self.lock:
            self.cache[key] = result
            self.checks += 1
        return result

    def ask(
        self, detector: ChalkDetector, host: str, client_id: str, secret: str
    ) -> bool:
        if detector.endpoint == "idp":
            url = f"{host}/idp/token"
            data = urllib.parse.urlencode(
                {
                    "grant_type": "authorization_code",
                    "client_id": client_id,
                    "client_secret": secret,
                }
            ).encode()
            content_type = "application/x-www-form-urlencoded"
        else:
            url = f"{host}/v1/oauth/token"
            data = json.dumps(
                {
                    "client_id": client_id,
                    "client_secret": secret,
                    "grant_type": "client_credentials",
                    "expires_at": "1m",
                }
            ).encode()
            content_type = "application/json"
        request = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": content_type,
                "User-Agent": "chalk-trufflehog-scan",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                status, payload = response.status, b""
        except urllib.error.HTTPError as exc:
            status, payload = exc.code, exc.read()
        if detector.endpoint == "idp":
            # Client authentication passed; only the (absent) code was rejected.
            return (
                status == 400
                and json.loads(payload or b"{}").get("error") == "invalid_request"
            )
        if status == 200:
            return True
        if status in (400, 401, 403):
            return False
        raise ValueError(f"HTTP {status}")

    def write_config(self, path: Path) -> Path:
        lines = ["detectors:"]
        for d in CHALK_DETECTORS.values():
            lines += [
                f"  - name: {d.name}",
                f"    keywords: [{json.dumps(d.secret)}]",
                "    regex:",
                f"      client_id: {json.dumps(d.id_regex)}",
                f"      client_secret: {json.dumps(d.secret_regex)}",
                "    verify:",
                f"      - endpoint: http://127.0.0.1:{self.port}/{d.name}",
                "        unsafe: true",
            ]
        for t in INTERNAL_TOKENS.values():
            lines += [
                f"  - name: {t.name}",
                f"    keywords: [{json.dumps(t.prefix)}]",
                "    regex:",
                f"      secret: {json.dumps(t.regex)}",
            ]
        path.write_text("\n".join(lines) + "\n")
        return path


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
    trufflehog: str,
    repo: Path,
    work: Path,
    default_branch: str,
    window: float,
    verifier: ChalkVerifier,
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
    for result in run_trufflehog(trufflehog, ["filesystem", str(out)], verifier):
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
                verifier,
            )
        )
    return findings


# ----------------------------------------------------------------------- full mode


def scan_full(trufflehog: str, repo: Path, verifier: ChalkVerifier) -> list[Finding]:
    section(":pig: Running trufflehog over the full history of every branch")
    findings = []
    for result in run_trufflehog(
        trufflehog, ["git", f"file://{repo}", "--bare"], verifier
    ):
        meta = result.get("SourceMetadata", {}).get("Data", {}).get("Git", {})
        findings.append(
            to_finding(
                result,
                meta.get("commit", ""),
                meta.get("file", ""),
                int(meta.get("line") or 0),
                meta.get("email", ""),
                "",
                verifier,
            )
        )
    return findings


# ------------------------------------------------------------------------- shared


def run_trufflehog(
    trufflehog: str, source: list[str], verifier: ChalkVerifier
) -> list[dict]:
    config = verifier.write_config(
        Path(tempfile.mkdtemp(prefix="trufflehog-config-")) / "chalk-detectors.yaml"
    )
    args = [
        trufflehog,
        *source,
        f"--config={config}",
        # Unverified results are kept only for the Chalk detectors (filtered below):
        # a Chalk-format pair that no host accepts is worth a warning, while
        # unverified third-party matches are mostly noise.
        "--results=verified,unknown,unverified",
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
    log(
        f"trufflehog finished in {time.monotonic() - started:.0f}s; {verifier.checks} Chalk credential checks"
    )
    include_unverified = os.environ.get("TRUFFLEHOG_INCLUDE_UNVERIFIED") == "1"
    results = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        found = json.loads(line)
        if (
            found.get("Verified")
            or found.get("VerificationError")
            or custom_detector_name(found)
            or include_unverified
        ):
            results.append(found)
    return results


def custom_detector_name(result: dict) -> str:
    """The name of one of this script's custom detectors that produced result, or ""."""
    if result.get("DetectorName") != "CustomRegex":
        return ""
    name = str((result.get("ExtraData") or {}).get("name", ""))
    return name if name in CHALK_DETECTORS or name in INTERNAL_TOKENS else ""


def chalk_detector(result: dict) -> ChalkDetector | None:
    return CHALK_DETECTORS.get(custom_detector_name(result))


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
    result: dict,
    commit: str,
    path: str,
    line: int,
    email: str,
    ref: str,
    verifier: ChalkVerifier,
) -> Finding:
    finding = build_finding(result, commit, path, line, email, ref, verifier)
    raw = f"{result.get('DetectorName')}|{custom_detector_name(result)}|{result.get('Raw')}|{result.get('RawV2')}"
    return dataclasses.replace(
        finding, fingerprint=hashlib.sha256(raw.encode()).hexdigest()[:10]
    )


def build_finding(
    result: dict,
    commit: str,
    path: str,
    line: int,
    email: str,
    ref: str,
    verifier: ChalkVerifier,
) -> Finding:
    if detector := chalk_detector(result):
        return chalk_finding(detector, result, commit, path, line, email, ref, verifier)
    if token := INTERNAL_TOKENS.get(custom_detector_name(result)):
        return internal_finding(token, result, commit, path, line, email, ref)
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


def internal_finding(
    token: InternalToken,
    result: dict,
    commit: str,
    path: str,
    line: int,
    email: str,
    ref: str,
) -> Finding:
    secret = token.extract(str(result.get("Raw") or ""))
    body = secret.removeprefix(token.prefix)
    realistic = looks_random(body)
    return Finding(
        detector=f"{token.label}: unverifiable, treat as live"
        if realistic
        else token.label,
        verified=realistic,
        verification_error="" if realistic else "looks like a placeholder",
        commit=commit,
        path=path,
        line=line,
        email=email,
        # Enough to tell two secrets apart and to grep for, nowhere near enough to use.
        redacted=f"{token.prefix}{body[:4]}…" if body else "",
        ref=ref,
    )


def chalk_finding(
    detector: ChalkDetector,
    result: dict,
    commit: str,
    path: str,
    line: int,
    email: str,
    ref: str,
    verifier: ChalkVerifier,
) -> Finding:
    # The client ID is an identifier, not a secret: show it whole so the credential
    # can be found and revoked. The secret is never shown.
    ids = detector.extract([str(result.get("Raw") or "")], detector.client_id, 32)
    client_id = ids[0] if ids else ""
    host = verifier.live.get(client_id, "")
    verified = bool(result.get("Verified")) and bool(host)
    if verified:
        label, error = (
            f"{detector.label} (live on {urllib.parse.urlparse(host).netloc})",
            "",
        )
    else:
        error = verifier.errors.get(client_id) or "rejected by " + ", ".join(
            urllib.parse.urlparse(h).netloc for h in verifier.hosts
        )
        label = detector.label
    return Finding(
        detector=label,
        verified=verified,
        verification_error=error,
        commit=commit,
        path=path,
        line=line,
        email=email,
        redacted=client_id,
        ref=ref,
    )


def github_base(url: str) -> str | None:
    match = re.search(r"github\.com[:/](.+?)(?:\.git)?$", url)
    return f"https://github.com/{match.group(1)}" if match else None


def md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").replace("`", "'")


def group(findings: list[Finding]) -> list[list[Finding]]:
    """One group per distinct credential, largest first."""
    groups: dict[tuple[str, str], list[Finding]] = {}
    for f in findings:
        groups.setdefault((f.detector, f.fingerprint), []).append(f)
    return sorted(groups.values(), key=lambda g: (g[0].detector, -len(g)))


def render(findings: list[Finding], verified: bool, repo_url: str) -> str:
    base = github_base(repo_url)
    rows = [
        "| Detector | Fingerprint | Redacted / client ID | Seen | Example | Authors |",
        "|---|---|---|---|---|---|",
    ]
    groups = group(findings)
    for occurrences in groups[:ANNOTATION_ROWS]:
        f = occurrences[0]
        location = f"{f.path}:{f.line}" if f.line else f.path
        if base and f.commit:
            example = (
                f"[{md_cell(location)}]({base}/blob/{f.commit}/{f.path}#L{f.line})"
            )
        else:
            example = md_cell(location)
        if f.ref:
            example += f" on {md_cell(f.ref)}"
        commits = {o.commit for o in occurrences}
        files = {o.path for o in occurrences}
        seen = f"{len(occurrences)}× in {len(commits)} commits, {len(files)} files"
        authors = sorted({o.email for o in occurrences if o.email})
        author_cell = ", ".join(md_cell(a) for a in authors[:3]) + (
            f" +{len(authors) - 3}" if len(authors) > 3 else ""
        )
        detector = (
            f.detector
            if verified
            else f"{f.detector} [{md_cell(f.verification_error)[:80]}]"
        )
        redacted = f"`{md_cell(f.redacted)}`" if f.redacted else ""
        rows.append(
            f"| {md_cell(detector)} | `{f.fingerprint}` | {redacted} | {seen} | {example} | {author_cell} |"
        )
    if len(groups) > ANNOTATION_ROWS:
        rows.append(f"\n…and {len(groups) - ANNOTATION_ROWS} more credentials.")
    return "\n".join(rows)


def summarize(findings: list[Finding]) -> None:
    counts: dict[str, int] = {}
    for occurrences in group(findings):
        counts[occurrences[0].detector] = counts.get(occurrences[0].detector, 0) + 1
    for detector, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        log(f"  {count:4d}  {detector}")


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
        hosts = os.environ.get("TRUFFLEHOG_CHALK_API_HOSTS") or DEFAULT_CHALK_API_HOSTS
        verifier = ChalkVerifier(
            [h.strip().rstrip("/") for h in hosts.split(",") if h.strip()]
        )
        try:
            if mode == "full":
                findings = scan_full(trufflehog, repo, verifier)
            else:
                findings = scan_recent(
                    trufflehog, repo, work, default_branch, window, verifier
                )
        finally:
            verifier.close()

    # The same secret often appears in several commits; keep every occurrence but
    # sort so one credential's rows sit together.
    findings.sort(key=lambda f: (f.detector, f.redacted, f.commit))
    verified = [f for f in findings if f.verified]
    unknown = [f for f in findings if not f.verified]
    scope = "full history" if mode == "full" else f"commits from the last {window:g}h"

    section(":clipboard: Results")
    log(
        f"{len(verified)} verified occurrences ({len(group(verified))} distinct credentials), "
        f"{len(unknown)} unverifiable ({len(group(unknown))} distinct)"
    )
    summarize(verified)
    if unknown:
        annotate(
            f"**trufflehog: {len(group(unknown))} possible secrets could not be confirmed live** "
            f"({len(unknown)} occurrences, {scope}). "
            "Either verification errored, or a Chalk-format credential was rejected by every Chalk "
            "API host checked (usually a fixture). The reason is in brackets.\n\n"
            f"{render(unknown, False, repo_url)}",
            "warning",
            "trufflehog-unknown",
        )
    if verified:
        annotate(
            f"**trufflehog: {len(group(verified))} live secrets found** "
            f"({len(verified)} occurrences, {scope}). Each was either "
            "verified against its provider just now, or is an internal Chalk secret that cannot "
            "be checked and must be treated as live. Revoke or rotate it at the provider (for "
            "internal secrets, in the deployment that owns it), then remove it from the branch. "
            "Deleting the commit alone does not make it safe.\n\n"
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

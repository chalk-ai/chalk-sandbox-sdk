"""End-to-end tests for container network policies."""

from __future__ import annotations

import ipaddress
import socket
import time
import traceback
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Literal

import pytest

from chalkcompute import ComputeClass, Container, ContainerError, NetworkPolicy
from e2etests.conftest import CHALK_API_SERVER, needs_staging

NETSHOOT_IMAGE = "nicolaka/netshoot:latest"
HTTP_CONNECT_TIMEOUT = 20
HTTP_MAX_TIME = 60
DENY_HTTP_CONNECT_TIMEOUT = 2
DENY_HTTP_MAX_TIME = 5
META_CI = ".meta.ci.chalk.dev" in CHALK_API_SERVER
if META_CI:
    INTERNAL_FIXTURE_SUFFIX = "netpol-e2e.demo.internal.aws.chalk.dev"
else:
    INTERNAL_FIXTURE_SUFFIX = "staging.internal.gcp.chalk.dev"
# A protected destination never reaches the HTTP policy proxy on FTQA.
POLICY_READY_DOMAIN = (
    "policy-ready." + INTERNAL_FIXTURE_SUFFIX if META_CI else "example.com"
)
POLICY_READY_URL = "http://" + POLICY_READY_DOMAIN + "/status/200"

PUBLIC_HOST = "www.example.com"
# TEST-NET-1 cannot serve the response. The proxy has to resolve the hostname.
TEST_NET_IP = "192.0.2.1"
CIDR_ALLOWED_DOMAIN = "cidr-allowed." + INTERNAL_FIXTURE_SUFFIX
CIDR_BLOCKED_DOMAIN = "cidr-blocked." + INTERNAL_FIXTURE_SUFFIX
HOST_ROUTE_DENIED_DOMAIN = "host-route-denied." + INTERNAL_FIXTURE_SUFFIX

ALLOWED_EXACT_DOMAIN = "allowed." + INTERNAL_FIXTURE_SUFFIX
ALLOWED_WILDCARD_SUFFIX = "allowed-wildcard." + INTERNAL_FIXTURE_SUFFIX
ALLOWED_WILDCARD_CHILD_DOMAIN = "child." + ALLOWED_WILDCARD_SUFFIX
BLOCKED_DOMAIN = "blocked." + INTERNAL_FIXTURE_SUFFIX

DOMAIN_FRONTING_SNI = "fronting-allowed." + INTERNAL_FIXTURE_SUFFIX
DOMAIN_FRONTING_BLOCKED_HOST = "fronting-blocked." + INTERNAL_FIXTURE_SUFFIX
JUKED_DESTINATION_DOMAIN = "juked." + INTERNAL_FIXTURE_SUFFIX

MATCH_DOMAIN = "match." + INTERNAL_FIXTURE_SUFFIX if META_CI else PUBLIC_HOST

DOMAIN_ALLOW_PATTERNS = [
    ALLOWED_EXACT_DOMAIN,
    "*." + ALLOWED_WILDCARD_SUFFIX,
]
ALLOWED_DOMAINS = [
    ALLOWED_EXACT_DOMAIN,
    ALLOWED_WILDCARD_CHILD_DOMAIN,
]

STANDARD_POLICY_CASE_NAMES = [
    "allowall",
    "denyall",
    "subnets-only",
    "domains-only",
    "domains-and-subnets",
]
POLICY_CASE_NAMES = [
    *STANDARD_POLICY_CASE_NAMES,
    "juked-destination",
    "domain-fronting",
    "deny-route-over-allowed-route",
    "deny-route-over-allowed-host",
    "match-rules",
]
ROUTE_BLOCK_READY_CASE_NAMES = {
    "subnets-only",
    "deny-route-over-allowed-route",
    "deny-route-over-allowed-host",
}
MAX_PARALLEL_POLICY_CASES = 5


@dataclass(frozen=True)
class CidrProbe:
    cidr: str
    target: str
    host: str


@dataclass(frozen=True)
class PolicyTargets:
    allowed: CidrProbe
    blocked: CidrProbe
    deny_host: CidrProbe
    private: CidrProbe | None = None


@dataclass(frozen=True)
class DnsProbe:
    name: str
    domain: str
    resolves: bool


HttpExpectation = Literal[
    "reachable",
    "matched",
    "blocked",
    "example_page",
    "route_denied",
    "forbidden",
    "empty_403",
    "unlisted",
]


@dataclass(frozen=True)
class HttpProbe:
    name: str
    expected: HttpExpectation
    url: str
    method: str = "GET"
    header: str | None = None
    connect_to: str | None = None


@dataclass(frozen=True)
class PolicyCase:
    name: str
    policy: NetworkPolicy
    probes: Sequence[DnsProbe | HttpProbe]


@pytest.fixture(scope="module")
def policy_targets() -> PolicyTargets:
    fixture = _resolve_cidr_probe(CIDR_ALLOWED_DOMAIN)
    if META_CI:
        blocked = _resolve_cidr_probe(CIDR_BLOCKED_DOMAIN)
        deny_host = _resolve_cidr_probe(HOST_ROUTE_DENIED_DOMAIN)
        assert len({fixture.target, blocked.target, deny_host.target}) == 3, (
            fixture,
            blocked,
            deny_host,
        )
        return PolicyTargets(fixture, blocked, deny_host)

    # FTQA uses the private fixture only for platform denial checks.
    assert ipaddress.ip_address(fixture.target) in ipaddress.ip_network("10.0.0.0/8")
    host_ips = set(_resolve_ipv4_candidates(PUBLIC_HOST))
    allowed = _resolve_cidr_probe("example.org", exclude=host_ips)
    blocked = _resolve_cidr_probe("example.net", exclude=host_ips | {allowed.target})
    assert ipaddress.ip_address(allowed.target).is_global, allowed
    assert ipaddress.ip_address(blocked.target).is_global, blocked
    return PolicyTargets(allowed, blocked, deny_host=allowed, private=fixture)


@needs_staging
def test_host_container_network_policy(
    policy_targets: PolicyTargets,
) -> None:
    failures_by_case: dict[str, list[str]] = {}

    with ThreadPoolExecutor(
        max_workers=min(MAX_PARALLEL_POLICY_CASES, len(POLICY_CASE_NAMES))
    ) as executor:
        futures = {}
        for case_name in POLICY_CASE_NAMES:
            futures[
                executor.submit(
                    _run_policy_case,
                    _build_policy_case(case_name, policy_targets),
                )
            ] = case_name

        for future in as_completed(futures):
            case_name = futures[future]
            try:
                failures = future.result()
            except BaseException as exc:
                failures_by_case[case_name] = [
                    "".join(
                        traceback.format_exception(type(exc), exc, exc.__traceback__)
                    ).rstrip()
                ]
                continue
            if failures:
                failures_by_case[case_name] = failures

    assert not failures_by_case, _format_case_failures(failures_by_case)


def _run_policy_case(case: PolicyCase) -> list[str]:
    print(f"[{case.name}] starting", flush=True)
    container = Container(
        image=NETSHOOT_IMAGE,
        name=f"test-network-policy-{case.name}-{uuid.uuid4().hex[:8]}",
        compute_class=ComputeClass.HOST,
        network_policy=case.policy,
        entrypoint=["sleep", "600"],
    )
    try:
        container.run()
        print(f"[{case.name}] waiting for policy readiness", flush=True)
        _wait_for_network_policy_ready(container, case.name)
        print(f"[{case.name}] policy ready", flush=True)
        print(f"[{case.name}] running {len(case.probes)} probes", flush=True)
        assert len({probe.name for probe in case.probes}) == len(case.probes), (
            "duplicate probe names"
        )
        failures = []
        for probe in case.probes:
            failure = _run_probe(container, probe)
            if failure:
                failures.append(failure)
        if failures:
            print(f"[{case.name}] failed", flush=True)
        else:
            print(f"[{case.name}] passed", flush=True)
        return failures
    finally:
        if container.id is not None:
            _stop_quietly(container)


def _format_case_failures(failures_by_case: dict[str, list[str]]) -> str:
    lines = ["network policy cases failed:"]
    for case_name in POLICY_CASE_NAMES:
        failures = failures_by_case.get(case_name)
        if not failures:
            continue
        lines.append(f"[{case_name}]")
        lines.extend("  - " + failure for failure in failures)
    return "\n".join(lines)


def _stop_quietly(container: Container) -> None:
    try:
        container.stop()
    except Exception:
        pass


def _wait_for_network_policy_ready(container: Container, case_name: str) -> None:
    if case_name == "denyall":
        # An empty policy disables HOST networking, so there is no DNS or HTTP
        # policy proxy to wait for.
        return

    deadline = time.monotonic() + 60
    last_stdout = ""
    last_stderr = ""
    while True:
        try:
            dns_result = container.exec(
                "dig",
                "+time=1",
                "+tries=1",
                "+short",
                "A",
                POLICY_READY_DOMAIN,
                timeout_secs=5,
            )
        except ContainerError as exc:
            last_stdout = ""
            last_stderr = str(exc)
        else:
            last_stdout = dns_result.stdout_text.strip()
            last_stderr = dns_result.stderr_text.strip()
            if dns_result.exit_code == 0 and last_stdout:
                break
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "policy readiness DNS check did not resolve "
                + POLICY_READY_DOMAIN
                + ": stdout="
                + repr(last_stdout)
                + " stderr="
                + repr(last_stderr)
            )
        time.sleep(0.5)

    if case_name == "allowall":
        return

    deadline = time.monotonic() + 60
    last_exit_code: int | None = None
    last_status: str | None = None
    last_body = ""
    last_stderr = ""
    route_block_ready = case_name in ROUTE_BLOCK_READY_CASE_NAMES
    while True:
        try:
            http_result = container.exec(
                "curl",
                "-4",
                "-sS",
                "--connect-timeout",
                "1",
                "--max-time",
                "2",
                "-w",
                "\n%{http_code}",
                POLICY_READY_URL,
                timeout_secs=7,
            )
        except ContainerError as exc:
            last_exit_code = None
            last_status = None
            last_body = ""
            last_stderr = str(exc)
        else:
            body, separator, status = http_result.stdout_text.rpartition("\n")
            last_exit_code = http_result.exit_code
            last_status = status.strip() if separator else None
            last_body = body[:600]
            last_stderr = http_result.stderr_text.strip()
            if last_status == "403" or (
                route_block_ready
                and last_status == "000"
                and last_exit_code not in {0, 28}
            ):
                return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "policy readiness HTTP check did not return "
                + ("a fast route block for " if route_block_ready else "403 for ")
                + POLICY_READY_URL
                + ": exit="
                + repr(last_exit_code)
                + " status="
                + repr(last_status)
                + " stderr="
                + repr(last_stderr)
                + " body="
                + repr(last_body)
            )
        time.sleep(0.5)


def _run_probe(container: Container, probe: DnsProbe | HttpProbe) -> str | None:
    if isinstance(probe, DnsProbe):
        result = container.exec(
            "dig",
            "+time=1",
            "+tries=1",
            "+short",
            "A",
            probe.domain,
            timeout_secs=5,
        )
        resolved = result.exit_code == 0 and bool(result.stdout_text.strip())
        if resolved != probe.resolves:
            return (
                f"{probe.name}: {probe.domain} expected resolves={probe.resolves} "
                f"exit={result.exit_code} stdout={result.stdout_text!r} stderr={result.stderr_text!r}"
            )
        return None

    allowed = probe.expected in {"reachable", "example_page", "matched"}
    connect_timeout = HTTP_CONNECT_TIMEOUT if allowed else DENY_HTTP_CONNECT_TIMEOUT
    max_time = HTTP_MAX_TIME if allowed else DENY_HTTP_MAX_TIME
    command = [
        "curl",
        "-4",
        "-sS",
        "--connect-timeout",
        str(connect_timeout),
        "--max-time",
        str(max_time),
        "--write-out",
        "\n%{http_code}",
    ]
    if probe.method == "HEAD":
        command.append("--head")
    else:
        command += ["--request", probe.method]
    if probe.connect_to:
        command += ["--connect-to", probe.connect_to]
    if probe.header:
        command += ["--header", probe.header]
    command.append(probe.url)

    retry_deadline = time.monotonic() + connect_timeout
    while True:
        result = container.exec(*command, timeout_secs=max_time + 5)
        if not allowed or result.exit_code not in {7, 28}:
            break
        retry_delay = min(0.5, retry_deadline - time.monotonic())
        if retry_delay <= 0:
            break
        time.sleep(retry_delay)

    body, _, status = result.stdout_text.rpartition("\n")
    if _matches_http(probe, result.exit_code, status, body):
        return None
    return (
        f"{probe.name}: expected {probe.expected} target={probe.url} "
        f"exit={result.exit_code} status={status} stderr={result.stderr_text!r} body={body[:600]!r}"
    )


def _matches_http(probe: HttpProbe, exit_code: int, status: str, body: str) -> bool:
    match probe.expected:
        case "example_page":
            return exit_code == 0 and status == "200" and "Example Domain" in body
        case "route_denied":
            return exit_code == 7 and status == "000"
        case "unlisted" if probe.url.startswith("https://"):
            # An unlisted SNI fails during the TLS handshake, before HTTP.
            return exit_code == 35 and status == "000"
        case "empty_403":
            # The upstream can also reject HTTPS domain fronting, but its 403 has a body.
            return exit_code == 0 and status == "403" and body == ""
        case "unlisted" | "forbidden":
            return exit_code == 0 and status == "403"
        case "blocked":
            # Existing meta-ci probes accept either a connection rejection or a 403.
            return exit_code != 28 and (exit_code != 0 or status == "403")
        case "reachable":
            return exit_code == 0 and status not in {"", "000", "403"}
        case "matched":
            # The synthetic /chalk-match paths reach the public origin, which returns 404.
            return exit_code == 0 and status in {"200", "404"}


def _http_pair(
    label: str,
    host: str,
    expected: HttpExpectation,
    *,
    ip: str | None = None,
    header: str | None = None,
) -> list[HttpProbe]:
    return [
        HttpProbe(
            f"{scheme}_{label}",
            expected,
            f"{scheme}://{host}/",
            connect_to=_domain_connect_to(host, scheme, ip) if ip else None,
            header=header,
        )
        for scheme in ("http", "https")
    ]


def _cidr_pair(
    label: str, target: CidrProbe, expected: HttpExpectation
) -> list[HttpProbe]:
    # Pin both requests to the /32 used in the policy, even with rotating DNS.
    return _http_pair(label, target.host, expected, ip=target.target)


def _standard_policy_case(name: str, targets: PolicyTargets) -> PolicyCase:
    allow_all = name == "allowall"
    domains = name in {"domains-only", "domains-and-subnets"}
    subnets = name in {"subnets-only", "domains-and-subnets"}
    dns_enabled = name != "denyall"
    hosts = DOMAIN_ALLOW_PATTERNS if META_CI else ["*.example.com", CIDR_ALLOWED_DOMAIN]
    routes = []
    if allow_all:
        routes.append(NetworkPolicy.Route("0.0.0.0/0"))
    elif subnets:
        routes.append(NetworkPolicy.Route(targets.allowed.cidr))
        if targets.private:
            routes.append(NetworkPolicy.Route(targets.private.cidr))
    policy = NetworkPolicy(
        allowed_routes=routes,
        denied_routes=[targets.blocked.cidr] if subnets else [],
        allowed_hosts=hosts if domains else [],
    )

    success: HttpExpectation = "reachable" if META_CI else "example_page"
    # With host rules, an unlisted destination is rejected by the proxy.
    # With only routes, the kernel rejects the connection instead.
    denied: HttpExpectation = "blocked" if META_CI else "route_denied"
    unlisted: HttpExpectation = "unlisted" if domains and not META_CI else denied
    probes: list[DnsProbe | HttpProbe] = []
    allowed_hosts = ALLOWED_DOMAINS if META_CI else [PUBLIC_HOST]
    blocked_host = BLOCKED_DOMAIN if META_CI else POLICY_READY_DOMAIN
    for host in [*allowed_hosts, blocked_host]:
        probes.append(DnsProbe(f"dns_{host}", host, dns_enabled))
        if dns_enabled or META_CI:
            permitted = allow_all or (domains and host in allowed_hosts)
            probes.extend(_http_pair(host, host, success if permitted else unlisted))

    allowed_result = blocked_result = unlisted
    if allow_all:
        allowed_result = blocked_result = success
    elif subnets:
        allowed_result, blocked_result = success, denied
    probes.extend(_cidr_pair("allowed_cidr", targets.allowed, allowed_result))
    probes.extend(_cidr_pair("blocked_cidr", targets.blocked, blocked_result))
    if targets.private and dns_enabled:
        # Workload host and route allows must never override the platform denylist.
        if domains:
            probes.extend(
                _http_pair("private_host", targets.private.host, "route_denied")
            )
        if allow_all or subnets:
            probes.extend(_cidr_pair("private_route", targets.private, "route_denied"))
    return PolicyCase(name, policy, probes)


def _build_policy_case(name: str, targets: PolicyTargets) -> PolicyCase:
    if name in STANDARD_POLICY_CASE_NAMES:
        return _standard_policy_case(name, targets)
    if name in {"deny-route-over-allowed-route", "deny-route-over-allowed-host"}:
        by_host = name == "deny-route-over-allowed-host"
        target = targets.deny_host if by_host else targets.blocked
        policy = NetworkPolicy(
            allowed_hosts=[target.host] if by_host else [],
            allowed_routes=[] if by_host else [NetworkPolicy.Route(target.cidr)],
            denied_routes=[target.cidr],
        )
        return PolicyCase(
            name,
            policy,
            _cidr_pair("denied", target, "blocked" if META_CI else "route_denied"),
        )

    if name in {"juked-destination", "domain-fronting"}:
        fronting = name == "domain-fronting"
        host = PUBLIC_HOST
        if META_CI:
            host = DOMAIN_FRONTING_SNI if fronting else JUKED_DESTINATION_DOMAIN
        probes = [] if META_CI else _http_pair("control", host, "example_page")
        if fronting:
            blocked_host = (
                DOMAIN_FRONTING_BLOCKED_HOST if META_CI else targets.allowed.host
            )
            probes += _http_pair(
                "fronting",
                host,
                "blocked" if META_CI else "empty_403",
                header=f"Host: {blocked_host}",
            )
        else:
            probes += _http_pair(
                "juked",
                host,
                "reachable" if META_CI else "example_page",
                ip=targets.blocked.target if META_CI else TEST_NET_IP,
            )
        return PolicyCase(name, NetworkPolicy(allowed_hosts=[host]), probes)
    if name == "match-rules":
        return PolicyCase(name, _match_policy(), _match_probes())
    raise ValueError(f"unknown policy case: {name}")


def _match_policy() -> NetworkPolicy:
    matcher = NetworkPolicy.Matcher
    key_value = NetworkPolicy.KeyValueMatcher
    match = NetworkPolicy.Match
    rule = NetworkPolicy.Rule
    return NetworkPolicy(
        allowed_hosts={
            MATCH_DOMAIN: [
                rule(match=match(path=matcher(exact="/chalk-match/path-exact"))),
                rule(
                    match=match(path=matcher(starts_with="/chalk-match/path-prefix/"))
                ),
                rule(
                    match=match(path=matcher(regex="^/chalk-match/path-regex/[0-9]+$"))
                ),
                rule(
                    match=match(
                        path=matcher(exact="/chalk-match/method"),
                        methods=["HEAD"],
                    )
                ),
                rule(
                    match=match(
                        path=matcher(exact="/chalk-match/query-present"),
                        query_strings=[key_value(key=matcher(exact="present"))],
                    )
                ),
                rule(
                    match=match(
                        path=matcher(exact="/chalk-match/query-value-exact"),
                        query_strings=[
                            key_value(
                                key=matcher(exact="mode"),
                                value=matcher(exact="exact"),
                            )
                        ],
                    )
                ),
                rule(
                    match=match(
                        path=matcher(exact="/chalk-match/query-value-prefix"),
                        query_strings=[
                            key_value(
                                key=matcher(exact="mode"),
                                value=matcher(starts_with="prefix-"),
                            )
                        ],
                    )
                ),
                rule(
                    match=match(
                        path=matcher(exact="/chalk-match/query-value-regex"),
                        query_strings=[
                            key_value(
                                key=matcher(exact="mode"),
                                value=matcher(regex="^token-[0-9]+$"),
                            )
                        ],
                    )
                ),
                rule(
                    match=match(
                        path=matcher(exact="/chalk-match/header-present"),
                        headers=[key_value(key=matcher(exact="x-chalk-present"))],
                    )
                ),
                rule(
                    match=match(
                        path=matcher(exact="/chalk-match/header-value-exact"),
                        headers=[
                            key_value(
                                key=matcher(exact="x-chalk-mode"),
                                value=matcher(exact="exact"),
                            )
                        ],
                    )
                ),
                rule(
                    match=match(
                        path=matcher(exact="/chalk-match/header-value-prefix"),
                        headers=[
                            key_value(
                                key=matcher(exact="x-chalk-mode"),
                                value=matcher(starts_with="prefix-"),
                            )
                        ],
                    )
                ),
                rule(
                    match=match(
                        path=matcher(exact="/chalk-match/header-value-regex"),
                        headers=[
                            key_value(
                                key=matcher(exact="x-chalk-mode"),
                                value=matcher(regex="^token-[0-9]+$"),
                            )
                        ],
                    )
                ),
            ]
        }
    )


def _match_probes() -> list[HttpProbe]:
    allowed: HttpExpectation = "reachable" if META_CI else "matched"
    denied: HttpExpectation = "blocked" if META_CI else "forbidden"
    probes = []
    for scheme in ("http", "https"):
        base = scheme + "://" + MATCH_DOMAIN
        prefix = scheme + "_"
        probes += [
            HttpProbe(
                prefix + "match_path_exact_allowed",
                allowed,
                base + "/chalk-match/path-exact",
            ),
            HttpProbe(
                prefix + "match_path_exact_blocked",
                denied,
                base + "/chalk-match/path-exact/extra",
            ),
            HttpProbe(
                prefix + "match_path_prefix_allowed",
                allowed,
                base + "/chalk-match/path-prefix/child",
            ),
            HttpProbe(
                prefix + "match_path_prefix_blocked",
                denied,
                base + "/chalk-match/path-prefixed",
            ),
            HttpProbe(
                prefix + "match_path_regex_allowed",
                allowed,
                base + "/chalk-match/path-regex/123",
            ),
            HttpProbe(
                prefix + "match_path_regex_blocked",
                denied,
                base + "/chalk-match/path-regex/abc",
            ),
            HttpProbe(
                prefix + "match_method_allowed",
                allowed,
                base + "/chalk-match/method",
                method="HEAD",
            ),
            HttpProbe(
                prefix + "match_method_blocked",
                denied,
                base + "/chalk-match/method",
            ),
            HttpProbe(
                prefix + "match_query_present_allowed",
                allowed,
                base + "/chalk-match/query-present?present=1",
            ),
            HttpProbe(
                prefix + "match_query_present_blocked",
                denied,
                base + "/chalk-match/query-present?missing=1",
            ),
            HttpProbe(
                prefix + "match_query_value_exact_allowed",
                allowed,
                base + "/chalk-match/query-value-exact?mode=exact",
            ),
            HttpProbe(
                prefix + "match_query_value_exact_blocked",
                denied,
                base + "/chalk-match/query-value-exact?mode=wrong",
            ),
            HttpProbe(
                prefix + "match_query_value_prefix_allowed",
                allowed,
                base + "/chalk-match/query-value-prefix?mode=prefix-ok",
            ),
            HttpProbe(
                prefix + "match_query_value_prefix_blocked",
                denied,
                base + "/chalk-match/query-value-prefix?mode=wrong-prefix",
            ),
            HttpProbe(
                prefix + "match_query_value_regex_allowed",
                allowed,
                base + "/chalk-match/query-value-regex?mode=token-123",
            ),
            HttpProbe(
                prefix + "match_query_value_regex_blocked",
                denied,
                base + "/chalk-match/query-value-regex?mode=token-abc",
            ),
            HttpProbe(
                prefix + "match_header_present_allowed",
                allowed,
                base + "/chalk-match/header-present",
                header="x-chalk-present: 1",
            ),
            HttpProbe(
                prefix + "match_header_present_blocked",
                denied,
                base + "/chalk-match/header-present",
            ),
            HttpProbe(
                prefix + "match_header_value_exact_allowed",
                allowed,
                base + "/chalk-match/header-value-exact",
                header="x-chalk-mode: exact",
            ),
            HttpProbe(
                prefix + "match_header_value_exact_blocked",
                denied,
                base + "/chalk-match/header-value-exact",
                header="x-chalk-mode: wrong",
            ),
            HttpProbe(
                prefix + "match_header_value_prefix_allowed",
                allowed,
                base + "/chalk-match/header-value-prefix",
                header="x-chalk-mode: prefix-ok",
            ),
            HttpProbe(
                prefix + "match_header_value_prefix_blocked",
                denied,
                base + "/chalk-match/header-value-prefix",
                header="x-chalk-mode: wrong-prefix",
            ),
            HttpProbe(
                prefix + "match_header_value_regex_allowed",
                allowed,
                base + "/chalk-match/header-value-regex",
                header="x-chalk-mode: token-123",
            ),
            HttpProbe(
                prefix + "match_header_value_regex_blocked",
                denied,
                base + "/chalk-match/header-value-regex",
                header="x-chalk-mode: token-abc",
            ),
        ]
    return probes


def _domain_connect_to(domain: str, scheme: str, target: str) -> str:
    port = "443" if scheme == "https" else "80"
    return domain + ":" + port + ":" + target + ":" + port


def _resolve_cidr_probe(host: str, *, exclude: set[str] | None = None) -> CidrProbe:
    for target in _resolve_ipv4_candidates(host):
        if not exclude or target not in exclude:
            return CidrProbe(cidr=target + "/32", target=target, host=host)
    raise RuntimeError(f"{host} has no IPv4 address distinct from {exclude}")


def _resolve_ipv4_candidates(host: str) -> list[str]:
    try:
        infos = socket.getaddrinfo(
            host,
            None,
            family=socket.AF_INET,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise RuntimeError(
            f"could not resolve an IPv4 address for {host}: {exc}"
        ) from exc
    addresses = []
    seen = set()
    for info in infos:
        address = str(info[4][0])
        if address not in seen:
            seen.add(address)
            addresses.append(address)
    if addresses:
        return addresses
    raise RuntimeError("could not resolve an IPv4 address for " + host)

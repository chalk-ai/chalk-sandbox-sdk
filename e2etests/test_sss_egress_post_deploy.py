"""Live SSS HOST egress checks for GCP staging."""

import ipaddress
import socket
import uuid

import pytest

from chalkcompute import (
    ComputeClass,
    ExecutionBackend,
    NetworkPolicy,
    Sandbox,
    SandboxClient,
)
from e2etests.conftest import needs_staging

NETSHOOT_IMAGE = "nicolaka/netshoot:latest"
INTERNAL_FIXTURE = "cidr-allowed.staging.internal.gcp.chalk.dev"


@needs_staging
def test_sss_host_direct_egress() -> None:
    fixture_ip = socket.gethostbyname(INTERNAL_FIXTURE)
    assert not ipaddress.ip_address(fixture_ip).is_global, fixture_ip

    client = SandboxClient.from_env()
    sandbox = Sandbox(
        image=NETSHOOT_IMAGE,
        name=f"sss-egress-direct-{uuid.uuid4().hex[:8]}",
        compute_class=ComputeClass.HOST,
        execution_target=ExecutionBackend.SERVERLESS,
        network_policy=NetworkPolicy(allowed_routes=[NetworkPolicy.Route("0.0.0.0/0")]),
    )
    try:
        client.run(sandbox, timeout=300)
        for scheme, port in (("http", 80), ("https", 443)):
            result = sandbox.exec(
                "curl",
                "-4",
                "-ksS",
                "--connect-timeout",
                "3",
                "--max-time",
                "6",
                "--connect-to",
                f"{INTERNAL_FIXTURE}:{port}:{fixture_ip}:{port}",
                f"{scheme}://{INTERNAL_FIXTURE}/status/200",
                timeout_secs=12,
            )
            assert result.exit_code not in (0, 28), (
                scheme,
                result.stdout_text,
                result.stderr_text,
            )

        public = sandbox.exec(
            "curl",
            "-4",
            "-fsS",
            "--connect-timeout",
            "10",
            "--max-time",
            "20",
            "https://www.example.com/",
            timeout_secs=25,
        )
        assert public.exit_code == 0, public.stderr_text

        # The cluster's built-in Service would resolve if HOST DNS used kube-dns.
        # Require a negative DNS response so a timeout or SERVFAIL cannot pass.
        cluster_dns = sandbox.exec(
            "dig",
            "+time=5",
            "+tries=2",
            "+noall",
            "+comments",
            "A",
            "kubernetes.default.svc.cluster.local.",
            timeout_secs=12,
        )
        assert cluster_dns.exit_code == 0, cluster_dns.stderr_text
        assert "status: NXDOMAIN," in cluster_dns.stdout_text, cluster_dns.stdout_text
    finally:
        if sandbox.id is not None:
            sandbox.terminate()
        client.close()


@needs_staging
@pytest.mark.parametrize(
    "backend", [ExecutionBackend.SERVERLESS, ExecutionBackend.ENVIRONMENT]
)
def test_sss_host_forwarding_to_internal_fixture(backend: ExecutionBackend) -> None:
    public_ip = socket.gethostbyname("www.example.com")
    assert ipaddress.ip_address(public_ip).is_global, public_ip

    client = SandboxClient.from_env()
    sandbox = Sandbox(
        image=NETSHOOT_IMAGE,
        name=f"sss-egress-forward-{uuid.uuid4().hex[:8]}",
        compute_class=ComputeClass.HOST,
        execution_target=backend,
        network_policy=NetworkPolicy(
            allowed_hosts={
                INTERNAL_FIXTURE: [],
                "example.org": [],
                "www.example.com": [
                    NetworkPolicy.Rule(
                        match=NetworkPolicy.Match(
                            path=NetworkPolicy.Matcher(exact="/forward-control")
                        ),
                        forward_url="https://example.org/",
                    ),
                    NetworkPolicy.Rule(
                        forward_url=f"http://{INTERNAL_FIXTURE}/status/200"
                    ),
                ],
            }
        ),
    )
    try:
        client.run(sandbox, timeout=300)
        # Both backends must resolve the fixture before the proxy filters its private IP.
        dns = sandbox.exec("dig", "+short", "A", INTERNAL_FIXTURE, timeout_secs=12)
        assert (
            dns.exit_code == 0
            and socket.gethostbyname(INTERNAL_FIXTURE) in dns.stdout_text.splitlines()
        ), dns.stdout_text
        # The unrewritten path returns the same example page with status 404.
        forwarded = sandbox.exec(
            "curl",
            "-4fsS",
            "--max-time",
            "20",
            "--write-out",
            "\n%{http_code}",
            "http://www.example.com/forward-control",
            timeout_secs=25,
        )
        body, _, status = forwarded.stdout_text.rpartition("\n")
        assert (
            forwarded.exit_code == 0 and status == "200" and "Example Domain" in body
        ), (
            status,
            forwarded.stderr_text,
            forwarded.stdout_text[:200],
        )
        for url, connect_to in (
            (
                f"http://{INTERNAL_FIXTURE}/status/200",
                f"{INTERNAL_FIXTURE}:80:{public_ip}:80",
            ),
            ("http://www.example.com/status/200", None),
        ):
            command = [
                "curl",
                "-4",
                "-sS",
                "--connect-timeout",
                "3",
                "--max-time",
                "6",
                "--write-out",
                "\n%{http_code}",
            ]
            if connect_to is not None:
                command.extend(("--connect-to", connect_to))
            # Envoy filters protected addresses from upstream DNS results.
            result = sandbox.exec(*command, url, timeout_secs=12)
            assert result.exit_code == 0 and result.stdout_text.endswith("\n503"), (
                url,
                result.stdout_text,
                result.stderr_text,
            )

        public = sandbox.exec(
            "curl",
            "-4",
            "-fsS",
            "--connect-timeout",
            "10",
            "--max-time",
            "20",
            "https://example.org/",
            timeout_secs=25,
        )
        assert public.exit_code == 0, public.stderr_text
    finally:
        if sandbox.id is not None:
            sandbox.terminate()
        client.close()

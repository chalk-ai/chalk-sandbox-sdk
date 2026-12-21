from __future__ import annotations

from typing import Any, cast
from unittest.mock import MagicMock

import pytest

import chalkcompute._scaling_group as scaling_group_mod
from chalkcompute import ScalingGroup
from chalkcompute._gen.chalk.scalinggroup.v1 import service_pb as sg_pb
from tests._fakes import ScalingGroupClient


@pytest.mark.parametrize(
    ("auth_kwargs", "expected"),
    [
        ({}, None),
        ({"authenticated": False}, "UNAUTHENTICATED"),
        ({"authenticated": True}, "AUTHENTICATED"),
    ],
)
def test_scaling_group_deploy_serializes_authentication(
    auth_kwargs: dict[str, bool], expected: str | None
) -> None:
    client = ScalingGroupClient()
    sg = ScalingGroup(
        image="nginx:alpine",
        name="auth-test",
        **auth_kwargs,
    )
    sg._client = cast(Any, client)

    sg.deploy()

    request = client.requests[0]
    assert isinstance(request, sg_pb.CreateScalingGroupRequest)
    assert request.spec is not None and request.spec.container_spec is not None
    spec = request.spec.container_spec
    assert spec.has_field("authentication") == (expected is not None)
    assert (spec.authentication or None) == expected


def test_authenticated_scaling_group_call_adds_chalk_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ScalingGroupClient()
    sg = ScalingGroup(
        image="nginx:alpine",
        name="auth-test",
        authenticated=True,
    )
    sg._client = cast(Any, client)
    sg.deploy()
    assert sg.info is not None
    sg.info.web_url = "https://example.com"
    original_headers = {"X-Test": "value"}
    http_client = MagicMock()
    monkeypatch.setattr(scaling_group_mod, "SYNC_HTTP_CLIENT", http_client)

    sg.call("health", method="GET", headers=original_headers)

    assert http_client.execute.call_args.args == ("GET", "https://example.com/health")

    assert http_client.execute.call_args.kwargs["headers"] == {
        "X-Test": "value",
        "Authorization": "Bearer test-token",
    }
    assert original_headers == {"X-Test": "value"}
    assert client.ensure_auth_calls == 1


def test_scaling_group_call_preserves_explicit_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ScalingGroupClient()
    sg = ScalingGroup(
        image="nginx:alpine",
        name="auth-test",
        authenticated=True,
    )
    sg._client = cast(Any, client)
    sg.deploy()
    assert sg.info is not None
    sg.info.web_url = "https://example.com"
    http_client = MagicMock()
    monkeypatch.setattr(scaling_group_mod, "SYNC_HTTP_CLIENT", http_client)

    sg.call(headers={"authorization": "Bearer caller-token"})

    assert http_client.execute.call_args.kwargs["headers"] == {
        "authorization": "Bearer caller-token"
    }
    assert client.ensure_auth_calls == 0


def test_from_name_recovers_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ScalingGroupClient(authentication="AUTHENTICATED")
    monkeypatch.setattr(
        scaling_group_mod,
        "ConnectClient",
        lambda chalk_client=None: client,
    )

    sg = ScalingGroup.from_name("existing-group")

    assert sg._authenticated is True


def test_deploy_uses_server_auth_without_overriding_redeploy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ScalingGroupClient(
        authentication="authenticated", web_url="https://example.com"
    )
    sg = ScalingGroup(image="nginx:alpine", name="auth-test", min_replicas=0)
    sg._client = cast(Any, client)
    http = MagicMock()
    monkeypatch.setattr(scaling_group_mod, "SYNC_HTTP_CLIENT", http)

    sg.deploy().call()
    assert http.execute.call_args.kwargs["headers"] == {
        "Authorization": "Bearer test-token"
    }

    client.authentication = "UNAUTHENTICATED"
    sg.deploy().call()
    update = client.requests[-1]
    assert isinstance(update, sg_pb.UpdateScalingGroupRequest)
    assert not update.spec.container_spec.has_field("authentication")
    assert http.execute.call_args.kwargs["headers"] is None


def test_refresh_stops_sending_token_when_auth_is_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ScalingGroupClient(web_url="https://example.com")
    sg = ScalingGroup(
        image="nginx:alpine", name="auth-test", authenticated=True, min_replicas=0
    )
    sg._client = cast(Any, client)
    http = MagicMock()
    monkeypatch.setattr(scaling_group_mod, "SYNC_HTTP_CLIENT", http)

    sg.deploy()
    # An older client disabled auth by omitting it from the container spec.
    sg.refresh()
    sg.call()
    assert http.execute.call_args.kwargs["headers"] is None
    assert client.ensure_auth_calls == 0

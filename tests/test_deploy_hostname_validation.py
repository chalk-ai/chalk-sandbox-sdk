"""Only legacy deployments derive and validate a hostname locally."""

import pytest

from chalkcompute._function import RemoteFunction


def test_legacy_deploy_rejects_overlong_derived_hostname(monkeypatch):
    monkeypatch.delenv("CHALK_FUNCTION_GROUP_ALLOCATION_ENVIRONMENTS", raising=False)
    fn = RemoteFunction._make_empty()
    fn._client._env_id = "test-env"
    fn._explicit_name = "a" * 60  # label "test-env-" + 60 = 69 > 63

    # match= keeps this red if deploy() reaches the build and fails for another reason.
    with pytest.raises(ValueError, match="too long"):
        fn.deploy()


def test_automatic_deploy_bypasses_local_hostname_check(monkeypatch):
    from chalkcompute._function_deployment import function_group_name

    monkeypatch.setattr(
        "chalkcompute._function_deployment.sanitize_dns_label",
        lambda *_: pytest.fail("local name derivation"),
    )
    assert function_group_name("A" * 100, "test-env", automatic=True) is None


def test_opt_in_uses_the_authenticated_environment(monkeypatch):
    from chalkcompute._function_deployment import use_catalog_group_names

    class Client:
        _env_id = None

        def _ensure_auth(self):
            self._env_id = "verified-env"

    client = Client()
    monkeypatch.delenv("CHALK_FUNCTION_GROUP_ALLOCATION_ENVIRONMENTS", raising=False)
    assert not use_catalog_group_names(client)
    assert client._env_id is None
    monkeypatch.setenv("CHALK_FUNCTION_GROUP_ALLOCATION_ENVIRONMENTS", "verified-env-2")
    assert not use_catalog_group_names(client)
    monkeypatch.setenv("CHALK_FUNCTION_GROUP_ALLOCATION_ENVIRONMENTS", "verified-env")
    assert use_catalog_group_names(client)

from __future__ import annotations

import sys
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from chalkcompute import _online_eval, _tracing
from chalkcompute._call_context import (
    get_call_context,
    reset_call_scope,
    set_call_scope,
)


def test_queued_scorer_signs_only_trusted_gateway_attempts(monkeypatch):
    def new_http_client(**kwargs):
        return SimpleNamespace(**kwargs)

    monkeypatch.setitem(
        sys.modules, "openai", SimpleNamespace(DefaultHttpxClient=new_http_client)
    )
    parent = "00-f10c607403153b12f938f15c8942d4e7-0dd6a7dcdd8acc0b-01"
    seed = bytes([0x42] * 32)
    scope = set_call_scope(
        {
            "traceparent": "00-673a961cc500acc5cf45b3860fb2b393-0dd6a7dcdd8acc0b-01",
            "x-chalk-online-eval-traceparent": parent,
            _online_eval.CERTIFICATE: "test-certificate",
            _online_eval.SIGNING_SEED: seed.hex(),
        },
        None,
    )
    try:
        with _tracing.get_tracer().start_as_current_span(
            "direct_scorer_ai_span"
        ) as span:
            assert not span.is_recording()
        assert _online_eval.SIGNING_SEED not in get_call_context()
        assert _online_eval.client_options("https://other.invalid/v1/router") == {}
        base = "https://api.chalk.ai/v1/router/v1"
        hook = _online_eval.client_options(base)["http_client"].event_hooks["request"][
            0
        ]
        request = SimpleNamespace(method="POST", url=f"{base}/embeddings", headers={})
        hook(request)
        nonce = request.headers[_online_eval.NONCE]
        message = f"chalk.online-eval.v1\nPOST\n/v1/embeddings\n{parent}\n{nonce}"
        assert request.headers[_online_eval.CERTIFICATE] == "test-certificate"
        assert _online_eval.SIGNING_SEED not in request.headers
        Ed25519PrivateKey.from_private_bytes(seed).public_key().verify(
            bytes.fromhex(request.headers[_online_eval.SIGNATURE]), message.encode()
        )

        hook(request)
        assert request.headers[_online_eval.NONCE] != nonce
        request.url = "https://other.invalid/v1/embeddings"
        hook(request)
        assert _online_eval.CERTIFICATE not in request.headers
        assert _online_eval.SIGNATURE not in request.headers
    finally:
        reset_call_scope(scope)
    assert _online_eval.client_options(base) == {}

from __future__ import annotations

import asyncio

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from openai import AsyncOpenAI, OpenAI

from chalkcompute import _online_eval, _tracing
from chalkcompute._call_context import (
    get_call_context,
    reset_call_scope,
    set_call_scope,
)


def test_custom_scorer_signs_gateway_attempts_and_strips_proof_on_redirect():
    parent = "00-f10c607403153b12f938f15c8942d4e7-0dd6a7dcdd8acc0b-01"
    key = Ed25519PrivateKey.from_private_bytes(bytes([0x42] * 32))
    base = "https://api.chalk.ai/v1/router/v1"
    nonces = set()

    def handler(request):
        if request.url.host != "api.chalk.ai":
            assert _online_eval.CERTIFICATE not in request.headers
            assert _online_eval.NONCE not in request.headers
            assert _online_eval.SIGNATURE not in request.headers
        elif _online_eval.origin.get() is not None:
            nonce = request.headers[_online_eval.NONCE]
            assert nonce not in nonces
            nonces.add(nonce)
            message = f"chalk.online-eval.v1\nPOST\n/v1/embeddings\n{parent}\n{nonce}"
            assert request.headers[_online_eval.CERTIFICATE] == "test-certificate"
            assert _online_eval.SIGNING_SEED not in request.headers
            assert request.headers["traceparent"] == parent
            key.public_key().verify(
                bytes.fromhex(request.headers[_online_eval.SIGNATURE]), message.encode()
            )
            return httpx.Response(
                307, headers={"location": "https://other.invalid/v1/embeddings"}
            )
        else:
            assert _online_eval.CERTIFICATE not in request.headers

        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"index": 0, "object": "embedding", "embedding": [0.5]}],
                "model": "test-model",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    transport = httpx.MockTransport(handler)
    with OpenAI(
        api_key="test",
        base_url=base,
        http_client=httpx.Client(transport=transport, follow_redirects=True),
    ) as client:
        client.embeddings.create(model="test-model", input="ordinary")
        scope = set_call_scope(
            {
                "traceparent": "00-673a961cc500acc5cf45b3860fb2b393-0dd6a7dcdd8acc0b-01",
                "x-chalk-online-eval-traceparent": parent,
                _online_eval.CERTIFICATE: "test-certificate",
                _online_eval.SIGNING_SEED: (bytes([0x42]) * 32).hex(),
            },
            None,
        )
        try:
            with _tracing.get_tracer().start_as_current_span(
                "direct_scorer_ai_span"
            ) as span:
                assert not span.is_recording()
            assert _online_eval.SIGNING_SEED not in get_call_context()
            client.embeddings.create(model="test-model", input="eval")
            client.embeddings.create(model="test-model", input="eval again")

            async def score() -> None:
                async with AsyncOpenAI(
                    api_key="test",
                    base_url=base,
                    http_client=httpx.AsyncClient(
                        transport=transport, follow_redirects=True
                    ),
                ) as async_client:
                    await async_client.embeddings.create(
                        model="test-model", input="eval"
                    )

            asyncio.run(score())
        finally:
            reset_call_scope(scope)
        client.embeddings.create(model="test-model", input="ordinary again")
    assert len(nonces) == 3


def test_preserves_explicit_gateway_api_version(monkeypatch):
    monkeypatch.setenv("CHALK_API_SERVER", "https://api.example.invalid")
    key = Ed25519PrivateKey.from_private_bytes(bytes([0x42]) * 32)
    parent = "00-f10c607403153b12f938f15c8942d4e7-0dd6a7dcdd8acc0b-01"
    path = "/v1beta/models/test:generateContent"

    def handler(request):
        nonce = request.headers[_online_eval.NONCE]
        message = f"chalk.online-eval.v1\nPOST\n{path}\n{parent}\n{nonce}"
        key.public_key().verify(
            bytes.fromhex(request.headers[_online_eval.SIGNATURE]), message.encode()
        )
        return httpx.Response(200)

    scope = set_call_scope(
        {
            "traceparent": parent,
            _online_eval.CERTIFICATE: "test-certificate",
            _online_eval.SIGNING_SEED: (bytes([0x42]) * 32).hex(),
        },
        None,
    )
    try:
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            client.post("https://api.example.invalid/v1/router" + path)
    finally:
        reset_call_scope(scope)

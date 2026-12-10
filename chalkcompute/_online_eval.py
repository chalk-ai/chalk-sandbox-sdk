"""Request signing for model calls made during an authenticated online eval."""

from __future__ import annotations

import os
import secrets
from contextvars import ContextVar
from typing import Any
from urllib.parse import urlsplit

CERTIFICATE = "x-chalk-online-eval-certificate"
SIGNING_SEED = "x-chalk-online-eval-signing-seed"
NONCE = "x-chalk-online-eval-nonce"
SIGNATURE = "x-chalk-online-eval-signature"

origin: ContextVar[tuple[str, str, str] | None] = ContextVar(
    "chalk_online_eval_signing_context", default=None
)


def client_options(
    base_url: str | None, *, metadata_api: str | None = None
) -> dict[str, Any]:
    credentials = origin.get()
    if credentials is None or base_url is None:
        return {}

    base = base_url.rstrip("/")
    trusted = {"https://api.chalk.ai/v1/router"}
    api_server = (metadata_api or os.environ.get("CHALK_API_SERVER", "")).rstrip("/")
    if urlsplit(api_server).scheme == "https":
        trusted.add(api_server + "/v1/router")
    if base not in trusted and base.removesuffix("/v1") not in trusted:
        return {}

    # These libraries are installed in scorer images, outside the SDK's public dependencies.
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (  # ty: ignore[import-not-found]
        Ed25519PrivateKey,
    )
    from openai import DefaultHttpxClient  # ty: ignore[import-not-found]

    certificate, seed, invocation_parent = credentials
    try:
        key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(seed))
    except ValueError:
        return {}

    router = urlsplit(base)

    def sign(request: Any) -> None:
        # The HTTP client calls this for every attempt, including redirects and retries.
        for name in (CERTIFICATE, NONCE, SIGNATURE):
            request.headers.pop(name, None)
        target = urlsplit(str(request.url))
        if (target.scheme, target.netloc) != (router.scheme, router.netloc):
            return
        if not target.path.startswith(router.path + "/"):
            return

        endpoint = target.path[len(router.path) :].removeprefix("/v1/")
        canonical_path = "/v1/" + endpoint.lstrip("/")
        parent = request.headers.get("traceparent", "")
        if parent[3:35] != invocation_parent[3:35]:
            parent = invocation_parent
        nonce = secrets.token_hex(16)
        message = f"chalk.online-eval.v1\n{request.method}\n{canonical_path}\n{parent}\n{nonce}"
        request.headers["traceparent"] = parent
        request.headers[CERTIFICATE] = certificate
        request.headers[NONCE] = nonce
        request.headers[SIGNATURE] = key.sign(message.encode()).hex()

    return {"http_client": DefaultHttpxClient(event_hooks={"request": [sign]})}

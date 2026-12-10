"""Sign Model Gateway requests made by Python HTTPX clients during online evals."""

from __future__ import annotations

import os
import secrets
from contextvars import ContextVar
from threading import Lock
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    import httpx

CERTIFICATE = "x-chalk-online-eval-certificate"
SIGNING_SEED = "x-chalk-online-eval-signing-seed"
NONCE = "x-chalk-online-eval-nonce"
SIGNATURE = "x-chalk-online-eval-signature"

origin: ContextVar[tuple[str, str, str] | None] = ContextVar(
    "chalk_online_eval_signing_context", default=None
)
_install_lock = Lock()
_installed = False


def _sign(request: httpx.Request) -> None:
    credentials = origin.get()
    if credentials is None:
        return

    # HTTPX copies request headers on redirects. Clear the previous proof even
    # when the new destination is outside the Gateway.
    for name in (CERTIFICATE, NONCE, SIGNATURE):
        request.headers.pop(name, None)
    target = urlsplit(str(request.url))
    api_server = urlsplit(os.environ.get("CHALK_API_SERVER", "").rstrip("/"))
    prefix, separator, endpoint = target.path.partition("/v1/router/")
    gateway = (target.scheme, target.netloc, prefix)
    trusted = {("https", "api.chalk.ai", "")}
    if api_server.scheme == "https":
        trusted.add((api_server.scheme, api_server.netloc, api_server.path))
    if not separator or gateway not in trusted:
        return
    # Use the path the metadata-plane router proxy forwards.
    version = endpoint.split("/", 1)[0]
    path = f"/{endpoint}" if version in ("v1", "v1beta") else f"/v1/{endpoint}"
    destination = request.headers.get("x-chalk-env-id") or os.environ.get(
        "CHALK_ENVIRONMENT_ID", ""
    )
    if path == "/v1/systemone" and not destination:
        return

    from chalkcompute._native import sign_online_eval_request

    certificate, seed, invocation_parent = credentials
    parent = request.headers.get("traceparent", "")
    if parent[3:35] != invocation_parent[3:35]:
        parent = invocation_parent
    nonce = secrets.token_hex(16)
    message = f"chalk.online-eval.v1\n{request.method}\n{path}\n{parent}\n{nonce}"
    if path == "/v1/systemone":
        message += f"\n{destination}"
    request.headers["traceparent"] = parent
    request.headers[CERTIFICATE] = certificate
    request.headers[NONCE] = nonce
    request.headers[SIGNATURE] = sign_online_eval_request(
        bytes.fromhex(seed), message.encode()
    ).hex()


def install_httpx_signing() -> None:
    """Install a context-scoped hook at the send point for each redirect attempt."""
    global _installed
    with _install_lock:
        if _installed:
            return

        # Local deployment overlays can omit dependencies unused by the function.
        try:
            import httpx
        except ModuleNotFoundError as exc:
            if exc.name != "httpx":
                raise
            return

        # Clients can be constructed before the scorer invocation. Hook the
        # per-attempt methods so those clients get a fresh proof on each send.
        send = httpx.Client._send_single_request
        send_async = httpx.AsyncClient._send_single_request

        def signed_send(self: httpx.Client, request: httpx.Request) -> httpx.Response:
            _sign(request)
            return send(self, request)

        async def signed_send_async(
            self: httpx.AsyncClient, request: httpx.Request
        ) -> httpx.Response:
            _sign(request)
            return await send_async(self, request)

        httpx.Client._send_single_request = signed_send
        httpx.AsyncClient._send_single_request = signed_send_async
        _installed = True

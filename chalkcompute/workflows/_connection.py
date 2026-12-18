"""How a workflow worker reaches the orchestrator, from the env the server injects.

A shared orchestrator authenticates every call with a projected Kubernetes
service-account token, in the file ``CHALK_WORKFLOW_ORCHESTRATOR_TOKEN_FILE``
names. The kubelet rewrites the file before the token expires, so the worker
re-reads it every minute and puts the new token on the connection.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from temporalio.client import Client

_logger = logging.getLogger(__name__)

ADDRESS_ENV_VAR = "CHALK_WORKFLOW_ORCHESTRATOR_ADDRESS"
NAMESPACE_ENV_VAR = "CHALK_WORKFLOW_ORCHESTRATOR_NAMESPACE"
TASK_QUEUE_ENV_VAR = "CHALK_WORKFLOW_ORCHESTRATOR_TASK_QUEUE"
INSECURE_ENV_VAR = "CHALK_WORKFLOW_ORCHESTRATOR_INSECURE"
TOKEN_FILE_ENV_VAR = "CHALK_WORKFLOW_ORCHESTRATOR_TOKEN_FILE"

# The token contract requires a re-read at least every 5 minutes.
_TOKEN_FILE_REREAD_SECONDS = 60.0


@dataclass(frozen=True)
class ConnectionInfo:
    address: str
    namespace: str
    task_queue: str
    use_tls: bool
    token_file: str | None


def connection_info_from_env() -> ConnectionInfo:
    """Read the orchestrator variables, raising ``ValueError`` naming any missing."""
    missing = [
        name for name in (ADDRESS_ENV_VAR, TASK_QUEUE_ENV_VAR) if not os.getenv(name)
    ]
    if missing:
        raise ValueError(f"{' and '.join(missing)} must be set")
    return ConnectionInfo(
        address=os.environ[ADDRESS_ENV_VAR],
        namespace=os.getenv(NAMESPACE_ENV_VAR) or "default",
        task_queue=os.environ[TASK_QUEUE_ENV_VAR],
        use_tls=os.getenv(INSECURE_ENV_VAR) not in ("1", "true"),
        token_file=os.getenv(TOKEN_FILE_ENV_VAR) or None,
    )


class TokenFile:
    """A token read from a file that something else (the kubelet) keeps current."""

    def __init__(self, path: str) -> None:
        self._path = path
        try:
            self.token = self._read()
        except (OSError, ValueError) as e:
            raise ValueError(
                f"the orchestrator token in {TOKEN_FILE_ENV_VAR} can't be read: {e}"
            ) from e

    def _read(self) -> str:
        with open(self._path, encoding="utf-8") as f:
            token = f.read().strip()
        if not token:
            raise ValueError(f"{self._path} is empty")
        return token

    def refresh(self) -> bool:
        """Re-read the file. Returns whether the token changed."""
        token = self._read()
        changed = token != self.token
        self.token = token
        return changed


async def keep_token_fresh(client: Client, token: TokenFile) -> None:
    """Re-read ``token`` until cancelled, putting each new one on ``client``.

    Setting ``rpc_metadata`` replaces the headers of the connection the client and
    its workers share, so every later call, worker polls included, carries it.
    """
    while True:
        await asyncio.sleep(_TOKEN_FILE_REREAD_SECONDS)
        try:
            if await asyncio.to_thread(token.refresh):
                client.rpc_metadata = {
                    **client.rpc_metadata,
                    "authorization": f"Bearer {token.token}",
                }
        except Exception as e:
            # The current token may still be valid; try again next time.
            _logger.warning(
                "Keeping the current orchestrator token; re-reading it failed: %s", e
            )


@contextlib.asynccontextmanager
async def connect(info: ConnectionInfo) -> AsyncGenerator[Client]:
    """Connect to the orchestrator, keeping its token fresh while open."""
    token = TokenFile(info.token_file) if info.token_file else None
    client = await Client.connect(
        info.address,
        namespace=info.namespace,
        tls=info.use_tls,
        rpc_metadata={"authorization": f"Bearer {token.token}"} if token else {},
    )
    if token is None:
        yield client
        return
    refresher = asyncio.create_task(keep_token_fresh(client, token))
    try:
        yield client
    finally:
        refresher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await refresher

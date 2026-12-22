"""Deferred result collection shared by function and model SDK handles."""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from chalkcompute._async_utils import _has_running_event_loop, _run_in_worker_thread
from chalkcompute._function_error import (
    CallCancelledError,
    decode_remote_error,
    remote_error_from_exception,
)

if TYPE_CHECKING:
    from chalkcompute._remote_call_client import RemoteCallClient, RemoteCallPollResult

logger = logging.getLogger(__name__)

# Without a result deadline, stop re-polling once the polling connection has
# been unavailable for this long.
_POLL_UNAVAILABLE_TIMEOUT = 60.0
# Cap on the jittered re-poll backoff while the polling connection is down.
# It matches the native client's poll backoff cap, so an outage never polls
# faster than a healthy running call.
_POLL_UNAVAILABLE_MAX_BACKOFF = 5.0


def _remote_call_error_message(error: BaseException) -> str:
    """Return a best-effort transport error string without assuming error type."""
    details = None
    details_fn = getattr(error, "details", None)
    if callable(details_fn):
        try:
            details = details_fn()
        except Exception:
            details = None
    message = str(error)
    if details:
        message = f"{message} {details}"
    return message


def _is_stale_remote_call_error_message(message: str | None) -> bool:
    if decode_remote_error(message, "") is not None:
        return False
    if not message:
        return False
    lower = message.lower()
    if "transport error:" in lower:
        return True
    if "grpc status:" not in lower and "rpcerror" not in lower:
        return False
    return any(
        marker in lower
        for marker in (
            "unavailable",
            "fd shutdown",
            "goaway",
            "connection reset",
            "connection refused",
            "delayed connect error",
            "upstream connect error",
            "broken pipe",
            "connection closed",
        )
    )


def _is_stale_remote_call_error(error: BaseException) -> bool:
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError as ConnectRpcError

    from chalkcompute._remote_call_client import (
        RemoteCallStatusError,
        RemoteCallTransportError,
        RemoteCallUnavailableError,
    )

    if isinstance(error, RemoteCallStatusError):
        return False
    if (
        isinstance(error, Exception)
        and remote_error_from_exception(error, "") is not None
    ):
        return False
    if isinstance(error, (RemoteCallTransportError, RemoteCallUnavailableError)):
        return True
    if isinstance(error, ConnectRpcError) and error.code == Code.UNAVAILABLE:
        return True
    code_fn = getattr(error, "code", None)
    if callable(code_fn):
        try:
            code = code_fn()
            if getattr(code, "name", None) == "UNAVAILABLE":
                return True
        except Exception:
            pass
    return _is_stale_remote_call_error_message(_remote_call_error_message(error))


class _RemoteCallHandle:
    """Read one queued call. Subclasses supply transport and result semantics."""

    _call_kind = "Remote call"

    def __init__(self, name: str, call_id: str) -> None:
        self._name = name
        self._call_id = call_id
        self._cursor = ""
        self._poll_count = 0
        self._last_status = "unknown"
        self._cancelled = False
        self._lifecycle_lock = threading.RLock()
        self._chunks: list[bytes] = []

    def _cancel_call(self) -> Any:
        raise NotImplementedError

    def _read_poll(
        self, deadline: float | None, *, retry_stale: bool
    ) -> RemoteCallPollResult:
        raise NotImplementedError

    def _expired(self) -> Exception:
        raise NotImplementedError

    def _failure(self, message: str | None) -> Exception:
        raise NotImplementedError

    @property
    def call_id(self) -> str:
        return self._call_id

    def cancel(self) -> Any:
        """Cancel this Stream-backed call before a consumer acquires it.

        Successful repeats are idempotent. An acquired call that has not finished
        raises gRPC FAILED_PRECONDITION and continues executing. A completed or
        failed call returns its existing status instead; in that case,
        ``result.is_cancelled`` is ``False``.
        Inside an event loop, await the returned coroutine.
        """
        if _has_running_event_loop():
            return _run_in_worker_thread(self._sync_cancel)
        return self._sync_cancel()

    def _sync_cancel(self) -> Any:
        with self._lifecycle_lock:
            result = self._cancel_call()
            if result.is_cancelled:
                self._record_cancellation()
            return result

    def _record_cancellation(self) -> None:
        self._cancelled = True
        self._chunks.clear()

    def _raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise CallCancelledError(f"{self._call_kind} {self._call_id} was cancelled")

    def _poll_once(
        self, deadline: float | None, *, retry_stale: bool
    ) -> RemoteCallPollResult:
        result = self._read_poll(deadline, retry_stale=retry_stale)
        self._cursor = result.cursor
        self._poll_count = result.poll_count
        self._last_status = result.status_name
        if result.is_cancelled:
            self._record_cancellation()
        return result

    def _poll_for_result(self, deadline: float | None) -> RemoteCallPollResult:
        """Poll once, re-polling the same cursor while the connection is down.

        Polling only reads results after the cursor, so a retry cannot
        execute the call again. Retries stop at ``deadline``, or after
        ``_POLL_UNAVAILABLE_TIMEOUT`` of unavailability without one. Each
        retry is a single attempt after a fully jittered backoff, so handles
        collected together do not retry in lockstep.
        """
        from chalkcompute._rpc import (
            RPC_RETRY_BACKOFF_MULTIPLIER,
            RPC_RETRY_INITIAL_BACKOFF_SECONDS,
        )

        unavailable_since: float | None = None
        delay = RPC_RETRY_INITIAL_BACKOFF_SECONDS
        while True:
            self._raise_if_cancelled()
            try:
                # This loop owns retries; an extra immediate attempt per
                # iteration would only add traffic during an outage.
                return self._poll_once(deadline, retry_stale=False)
            except TimeoutError as exc:
                if deadline is not None and time.monotonic() >= deadline:
                    raise self._timeout_error(self._last_status) from exc
                raise
            except Exception as exc:
                if not _is_stale_remote_call_error(exc):
                    raise
                now = time.monotonic()
                if unavailable_since is None:
                    unavailable_since = now
                wait = random.uniform(0.0, delay)
                if deadline is not None:
                    if now >= deadline:
                        raise self._timeout_error(self._last_status) from exc
                    wait = min(wait, deadline - now)
                elif now - unavailable_since >= _POLL_UNAVAILABLE_TIMEOUT:
                    raise
                logger.debug(
                    "Polling call %s for %r failed; re-polling in %.1fs: %s",
                    self._call_id,
                    self._name,
                    wait,
                    exc,
                )
                time.sleep(wait)
                if deadline is not None and time.monotonic() >= deadline:
                    raise self._timeout_error(self._last_status) from exc
                delay = min(
                    delay * RPC_RETRY_BACKOFF_MULTIPLIER, _POLL_UNAVAILABLE_MAX_BACKOFF
                )

    def _timeout_error(self, last_status: str) -> TimeoutError:
        return TimeoutError(
            f"{self._call_kind} {self._call_id} ({self._name!r}) timed out "
            f"(last status: {last_status})"
        )

    def _raise_if_terminal(
        self, result: RemoteCallPollResult, deadline: float | None
    ) -> bool:
        """Raise failures or timeouts; return whether the call completed."""
        if result.is_expired:
            self._chunks.clear()
            raise self._expired()

        if result.is_cancelled:
            raise CallCancelledError(f"{self._call_kind} {self._call_id} was cancelled")

        if result.is_failed:
            self._chunks.clear()
            raise self._failure(result.error_message) from None

        if result.is_completed:
            return True

        if deadline is not None and time.monotonic() >= deadline:
            raise self._timeout_error(result.status_name)

        return False

    def _collect(self, timeout: float | None) -> list[bytes]:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            result = self._poll_for_result(deadline)
            self._raise_if_cancelled()
            # The cursor has advanced. Keep these chunks if a later read times out.
            self._chunks.extend(result.chunks)
            if self._raise_if_terminal(result, deadline):
                chunks, self._chunks = self._chunks, []
                return chunks


class _ModelCallHandle(_RemoteCallHandle):
    """Internal chalkpy adapter. Keep model decoding and exceptions in chalkpy."""

    _call_kind = "Model call"

    def __init__(
        self,
        get_queue_client: Callable[[], RemoteCallClient],
        queue_name: str,
        call_id: str,
        *,
        decode: Callable[[list[bytes]], Any],
        error_type: type[Exception],
    ) -> None:
        super().__init__(queue_name, call_id)
        self._get_queue_client = get_queue_client
        self._decode = decode
        self._error_type = error_type
        self._done = False
        self._result: Any = None
        self._error: Exception | None = None

    def _read_poll(
        self, deadline: float | None, *, retry_stale: bool
    ) -> RemoteCallPollResult:
        # Resolve the client on every attempt so credentials can refresh.
        return self._get_queue_client().poll_next(
            self._call_id, self._cursor, self._poll_count
        )

    def _cancel_call(self) -> Any:
        return self._get_queue_client().cancel(self._call_id)

    def _expired(self) -> Exception:
        return self._failure("Model call results have expired")

    def _failure(self, message: str | None) -> Exception:
        self._error = self._error_type(message or f"Model call {self._call_id} failed")
        return self._error

    def get(self, timeout: float | None = None) -> Any:
        """Block for one model result, including inside a running event loop."""
        self._raise_if_cancelled()
        if self._error is not None:
            raise self._error
        if not self._done:
            chunks = self._collect(timeout)
            try:
                self._result = self._decode(chunks)
            except Exception as exc:
                # A completed cursor cannot be read again to recover decoding failures.
                self._error = exc
                raise
            self._done = True
        return self._result

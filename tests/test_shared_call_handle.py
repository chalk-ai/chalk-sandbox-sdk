"""Exercise the shared cursor with a queue client."""

from unittest.mock import Mock, call

import pytest

from chalkcompute import CallCancelledError
from chalkcompute._call_handle import _RemoteCallHandle
from chalkcompute._remote_call_client import (
    RemoteCallCancelResult,
    RemoteCallNotFoundError,
    RemoteCallPollResult,
    RemoteCallUnavailableError,
)


class ModelError(RuntimeError):
    pass


def handle(client: Mock) -> _RemoteCallHandle:
    return _RemoteCallHandle(
        "queue",
        "id",
        poll=lambda cursor, count, deadline, retry: client.poll_next(
            "id", cursor, count
        ),
        cancel=lambda: client.cancel("id"),
        failure=lambda message: ModelError(message or "failed"),
        decode=lambda chunks: chunks,
    )


def poll(status: str, data: bytes = b"") -> RemoteCallPollResult:
    return RemoteCallPollResult(0, status, [data], "cursor", None, 1)


def test_model_resume_after_timeout_and_transport_interruption(monkeypatch):
    monkeypatch.setattr("chalkcompute._call_handle.time.sleep", lambda _: None)
    client = Mock()
    client.poll_next.side_effect = [
        poll("running", b"a"),
        poll("running", b"a"),
        RemoteCallUnavailableError("connection dropped"),
        poll("completed", b"b"),
    ]
    model = handle(client)
    with pytest.raises(TimeoutError, match="queue"):
        model.get(0)
    assert model.get(None) == [b"a", b"b"]
    # The second read starts over, then retries the interrupted poll in place.
    assert client.poll_next.call_args_list == [
        call("id", "", 0),
        call("id", "", 0),
        call("id", "cursor", 1),
        call("id", "cursor", 1),
    ]
    client.enqueue.assert_not_called()


@pytest.mark.parametrize("status", ["expired", "failed", "cancelled"])
def test_terminal_status_stops_collection(status):
    client = Mock()
    client.poll_next.return_value = poll(status)
    model = handle(client)
    with pytest.raises(
        CallCancelledError if status == "cancelled" else ModelError, match=status
    ):
        model.get(None)
    client.poll_next.assert_called_once()


def test_model_cancel_during_backoff(monkeypatch):
    client = Mock()
    model = handle(client)
    client.poll_next.side_effect = RemoteCallUnavailableError("connection dropped")
    client.cancel.return_value = RemoteCallCancelResult(0, "cancelled")
    monkeypatch.setattr(
        "chalkcompute._call_handle.time.sleep", lambda _: model.cancel()
    )
    with pytest.raises(CallCancelledError):
        model.get(None)
    client.poll_next.assert_called_once()
    client.cancel.assert_called_once_with("id")


def test_model_missing_call_preserves_transport_error():
    client = Mock()
    client.poll_next.side_effect = RemoteCallNotFoundError("not retained")
    with pytest.raises(RemoteCallNotFoundError):
        handle(client).get(None)
    client.poll_next.assert_called_once()

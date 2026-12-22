"""Exercise the model adapter without requiring an unreleased chalkpy."""

from unittest.mock import Mock, call

import pytest

from chalkcompute import CallCancelledError
from chalkcompute._call_handle import _ModelCallHandle
from chalkcompute._remote_call_client import (
    RemoteCallCancelResult,
    RemoteCallNotFoundError,
    RemoteCallPollResult,
    RemoteCallUnavailableError,
)


class ModelError(RuntimeError):
    pass


def handle(client: Mock) -> _ModelCallHandle:
    return _ModelCallHandle(lambda: client, "model:queue", "id", error_type=ModelError)


def poll(status: str, data: bytes = b"") -> RemoteCallPollResult:
    return RemoteCallPollResult(0, status, [data], "cursor", None, 1)


def test_model_resume_after_timeout_and_transport_interruption(monkeypatch):
    monkeypatch.setattr("chalkcompute._call_handle.time.sleep", lambda _: None)
    client = Mock()
    client.poll_next.side_effect = [
        poll("running", b"a"),
        RemoteCallUnavailableError("connection dropped"),
        poll("completed", b"b"),
    ]
    model = handle(client)
    with pytest.raises(TimeoutError, match="model:queue"):
        model._collect(0)
    assert model._collect(None) == [b"a", b"b"]
    assert client.poll_next.call_args_list == [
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
        model._collect(None)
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
        model._collect(None)
    client.poll_next.assert_called_once()
    client.cancel.assert_called_once_with("id")


def test_model_missing_call_preserves_transport_error():
    client = Mock()
    client.poll_next.side_effect = RemoteCallNotFoundError("not retained")
    with pytest.raises(RemoteCallNotFoundError):
        handle(client)._collect(None)
    client.poll_next.assert_called_once()

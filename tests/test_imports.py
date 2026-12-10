"""Tests for chalkcompute.imports: loaders, insert_trajectory_trace and replay."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError
from connectrpc.method import IdempotencyLevel, MethodInfo
from connectrpc.request import Headers, RequestContext

from chalkcompute import imports
from chalkcompute._call_context import reset_call_scope, set_call_scope
from chalkcompute._rpc import RetryInterceptor
from chalkcompute._gen.chalk.evaluation.v1 import service_pb as evaluation_pb
from chalkcompute.imports import _trajectory
from tests._fakes import FakeMethod, StubbedConnectClient


def _jsonl(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines()]


# Synthetic exports shaped like the vendors', with invented content.
LANGSMITH_RUNS = [
    {
        "id": "a",
        "trace_id": "t1",
        "parent_run_id": None,
        "name": "agent",
        "inputs": {"q": "hi"},
        "outputs": {"output": "hello"},
    },
    {"id": "a1", "trace_id": "t1", "parent_run_id": "a", "name": "llm"},
    {"id": "a2", "trace_id": "t1", "parent_run_id": "a1", "name": "tool"},
    {
        "id": "b",
        "trace_id": "t2",
        "parent_run_id": None,
        "name": "agent",
        "inputs": {"q": "bye"},
        "outputs": None,
    },
]
BRAINTRUST_ROWS = [
    {
        "span_id": "r1",
        "root_span_id": "r1",
        "span_parents": None,
        "input": "hi",
        "output": "hello",
        "scores": {"Fact Check": 0.5, "skipped": None},
    },
    {"span_id": "c1", "root_span_id": "r1", "span_parents": ["r1"]},
    {
        "span_id": "r2",
        "root_span_id": "r2",
        "span_parents": [],
        "input": {"q": 1},
        "output": {"a": 2},
    },
]
LANGFUSE_OBS = [
    {
        "id": "o1",
        "traceId": "T1",
        "parentObservationId": None,
        "input": '{"q": "hi"}',
        "output": '"hello"',
    },
    {"id": "o2", "traceId": "T1", "parentObservationId": "o1"},
    {
        "id": "o3",
        "traceId": "T2",
        "parentObservationId": None,
        "input": "",
        "output": "",
    },
]


def test_langsmith_one_row_per_root_with_its_own_subtree() -> None:
    """Catches rows that mix two traces' runs, or that drop child runs from `trajectory`."""
    rows = imports.rows_from_langsmith_runs(LANGSMITH_RUNS)
    assert [r["vendor_trace_id"] for r in rows] == ["t1", "t2"]
    first = rows[0]
    assert json.loads(first["input"]) == {"q": "hi"}
    assert first["recorded_output"] == json.dumps({"output": "hello"})
    assert [r["id"] for r in _jsonl(first["trajectory"])] == ["a", "a1", "a2"]
    assert first["trajectory_format"] == "langsmith"
    # A recorded None output is an empty string, not the text "null".
    assert rows[1]["recorded_output"] == ""


def test_langsmith_accepts_jsonl_and_attaches_feedback_to_the_root() -> None:
    """Catches feedback landing on child runs, and JSONL text not being parsed."""
    text = "\n".join(json.dumps(r) for r in LANGSMITH_RUNS)
    feedback = [
        {"run_id": "a", "key": "Reward!", "score": 1},
        {"run_id": "a1", "key": "ignored_child", "score": 0},
    ]
    rows = imports.rows_from_langsmith_runs(text.encode(), feedback=feedback)
    assert len(rows) == 2
    assert rows[0]["vendor_score_reward"] == 1.0
    assert "vendor_score_ignored_child" not in rows[0]
    assert not any(k.startswith("vendor_score_") for k in rows[1])


def test_langsmith_trace_with_multiple_roots_yields_a_row_per_root() -> None:
    """Catches a second root (or an orphan whose parent is missing) vanishing from the dataset."""
    runs = [
        {"id": "r1", "trace_id": "t", "parent_run_id": None, "inputs": {"n": 1}},
        {"id": "c1", "trace_id": "t", "parent_run_id": "r1"},
        {"id": "r2", "trace_id": "t", "parent_run_id": None, "inputs": {"n": 2}},
        {"id": "orphan", "trace_id": "t", "parent_run_id": "not-exported"},
    ]
    rows = imports.rows_from_langsmith_runs(runs)
    assert len(rows) == 3
    assert [[r["id"] for r in _jsonl(row["trajectory"])] for row in rows] == [
        ["r1", "c1"],
        ["r2"],
        ["orphan"],
    ]


def test_braintrust_groups_spans_by_root_and_slugs_scores() -> None:
    """Catches span rows becoming rows of their own, and score names breaking column names."""
    rows = imports.rows_from_braintrust_rows(BRAINTRUST_ROWS)
    assert [r["vendor_trace_id"] for r in rows] == ["r1", "r2"]
    assert rows[0]["input"] == '"hi"'
    assert rows[0]["recorded_output"] == "hello"
    assert [s["span_id"] for s in _jsonl(rows[0]["trajectory"])] == ["r1", "c1"]
    assert rows[0]["vendor_score_fact_check"] == 0.5
    assert "vendor_score_skipped" not in rows[0]
    assert rows[1]["recorded_output"] == json.dumps({"a": 2})


def test_braintrust_trace_with_two_parentless_spans_yields_two_rows() -> None:
    """Catches a trace with several roots collapsing into one row."""
    spans = [
        {"span_id": "x", "root_span_id": "x", "span_parents": None, "input": 1},
        {"span_id": "y", "root_span_id": "x", "span_parents": None, "input": 2},
    ]
    rows = imports.rows_from_braintrust_rows(spans)
    assert [r["input"] for r in rows] == ["1", "2"]
    assert {r["vendor_trace_id"] for r in rows} == {"x"}


def test_langfuse_uses_export_json_text_and_trace_fallback() -> None:
    """Catches double-encoding of Langfuse's JSON text, and ignoring `traces`/`scores`."""
    traces = [{"id": "T2", "input": {"q": "fallback"}, "output": "fell back"}]
    scores = [{"traceId": "T1", "name": "calm", "value": 0.7}]
    rows = imports.rows_from_langfuse_observations(LANGFUSE_OBS, traces, scores=scores)
    assert [r["vendor_trace_id"] for r in rows] == ["T1", "T2"]
    assert rows[0]["input"] == '{"q": "hi"}'
    assert rows[0]["recorded_output"] == "hello"
    assert [o["id"] for o in _jsonl(rows[0]["trajectory"])] == ["o1", "o2"]
    assert rows[0]["vendor_score_calm"] == 0.7
    assert json.loads(rows[1]["input"]) == {"q": "fallback"}
    assert rows[1]["recorded_output"] == "fell back"


def test_loaders_never_emit_reserved_columns() -> None:
    """Catches a vendor score named `output` or `trace` colliding with runtime columns."""
    runs = [{"id": "a", "trace_id": "t", "parent_run_id": None}]
    feedback = [
        {"run_id": "a", "key": "output", "score": 1},
        {"run_id": "a", "key": "trace", "score": 1},
    ]
    (row,) = imports.rows_from_langsmith_runs(runs, feedback=feedback)
    assert {"output", "trace"}.isdisjoint(row)
    assert not any(k.startswith("__chalk") for k in row)


def test_upload_rejects_reserved_columns_before_any_network() -> None:
    """Catches hand-built rows with an `output` column reaching the evaluation runtime."""
    with pytest.raises(ValueError, match="reserved"):
        imports.upload_import_dataset([{"input": "x", "output": "y"}], name="d")


class _FakeConnect(StubbedConnectClient):
    instances: list[_FakeConnect] = []
    outcomes: list[Any] = []

    def __init__(self, *, chalk_client: Any | None = None) -> None:
        self.calls: list[tuple[str, Any]] = []
        _FakeConnect.instances.append(self)

    def call(self, method: FakeMethod, request: Any, **_kwargs: Any) -> Any:
        self.calls.append((method.name, request))
        outcome = _FakeConnect.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture
def rpc(monkeypatch: pytest.MonkeyPatch) -> type[_FakeConnect]:
    _FakeConnect.instances = []
    _FakeConnect.outcomes = []
    monkeypatch.setattr(_trajectory, "ConnectClient", _FakeConnect)
    return _FakeConnect


def _ok(span_count: int = 3) -> evaluation_pb.InsertTrajectoryTraceResponse:
    return evaluation_pb.InsertTrajectoryTraceResponse(
        span_count=span_count, trace_ids=["abc"]
    )


def test_insert_builds_the_request_for_each_format(rpc: type[_FakeConnect]) -> None:
    """Catches a trajectory sent in the wrong oneof arm, or list input not sent as JSONL."""
    start = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    cases: list[tuple[str, str, str]] = [
        ("langsmith", "langsmith", "runs_json"),
        ("braintrust", "braintrust", "rows_json"),
        ("langfuse", "langfuse", "observations_json"),
    ]
    for fmt, arm, field in cases:
        rpc.outcomes.append(_ok())
        result = imports.insert_trajectory_trace(
            "sess-1",
            [{"a": 1}, {"b": 2}],
            format=fmt,
            start_time=start,  # type: ignore[arg-type]
        )
        assert result.span_count == 3 and result.trace_ids == ("abc",)
        name, request = rpc.instances[-1].calls[0]
        assert name == "insert_trajectory_trace"
        assert request.session_id == "sess-1"
        assert request.trajectory.field == arm
        assert getattr(request.trajectory.value, field) == b'{"a": 1}\n{"b": 2}'
        assert request.start_time.to_datetime() == start


def test_insert_passes_bytes_and_str_through_and_leaves_start_time_unset(
    rpc: type[_FakeConnect],
) -> None:
    """Catches re-encoding of caller JSON, and inventing a start_time the caller did not ask for."""
    rpc.outcomes += [_ok(), _ok()]
    imports.insert_trajectory_trace("s", b'[{"x":1}]', format="braintrust")
    imports.insert_trajectory_trace("s", '{"y":2}', format="langsmith")
    first, second = (i.calls[0][1] for i in rpc.instances)
    assert first.trajectory.value.rows_json == b'[{"x":1}]'
    assert second.trajectory.value.runs_json == b'{"y":2}'
    assert first.start_time is None


@pytest.mark.parametrize(
    ("session", "trajectory", "fmt"),
    [("", "{}", "langsmith"), ("s", "  ", "langsmith"), ("s", "{}", "otel")],
)
def test_insert_rejects_bad_arguments_without_calling(
    rpc: type[_FakeConnect], session: str, trajectory: str, fmt: str
) -> None:
    """Catches an empty session, empty trajectory or unknown format reaching the server."""
    with pytest.raises(ValueError):
        imports.insert_trajectory_trace(session, trajectory, format=fmt)  # type: ignore[arg-type]
    assert not rpc.instances or not rpc.instances[0].calls


def test_insert_trajectory_trace_is_not_retried_by_the_retry_interceptor() -> None:
    """Catches UNAVAILABLE retries, which would insert spans twice after a lost response."""
    ctx = RequestContext(
        method=MethodInfo(
            name="InsertTrajectoryTrace",
            service_name="chalk.evaluation.v1.EvaluationService",
            input=object,
            output=object,
            idempotency_level=IdempotencyLevel.UNKNOWN,
        ),
        http_method="POST",
        request_headers=Headers(),
    )
    attempts: list[object] = []

    def call_next(request: object, _ctx: object) -> object:
        attempts.append(request)
        raise ConnectRpcError(Code.UNAVAILABLE, "response lost")

    with pytest.raises(ConnectRpcError):
        RetryInterceptor().intercept_unary_sync(call_next, "req", ctx)
    assert attempts == ["req"]


def test_replay_inserts_into_the_calls_session_and_returns_output_unchanged(
    rpc: type[_FakeConnect],
) -> None:
    """Catches a replay that drops the session, forgets `start_time=now`, or alters the output."""
    rpc.outcomes.append(_ok())
    token = set_call_scope({"x-chalk-session-id": "sess-9"}, None)
    try:
        before = datetime.now(timezone.utc)
        out = imports.replay('{"id": "a"}', "langsmith", "  recorded\n")
    finally:
        reset_call_scope(token)
    assert out == "  recorded\n"
    request = rpc.instances[0].calls[0][1]
    assert request.session_id == "sess-9"
    assert request.trajectory.field == "langsmith"
    assert before <= request.start_time.to_datetime() <= datetime.now(timezone.utc)


def test_replay_reads_session_from_row_metadata(rpc: type[_FakeConnect]) -> None:
    """Catches batched rows (session in row metadata, not headers) failing as session-less."""
    rpc.outcomes.append(_ok())
    token = set_call_scope({}, b'{"__chalk__session_id__": "row-sess"}')
    try:
        imports.replay("{}", "braintrust", "o")
    finally:
        reset_call_scope(token)
    assert rpc.instances[0].calls[0][1].session_id == "row-sess"


def test_replay_without_a_session_raises_and_inserts_nothing(
    rpc: type[_FakeConnect],
) -> None:
    """Catches a silent no-op (or a session-less insert) when replay runs outside an evaluation."""
    with pytest.raises(imports.TrajectoryImportError, match="session"):
        imports.replay("{}", "langsmith", "o")
    assert not rpc.instances


def test_replay_function_refuses_strip_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a strip-mode deploy of a module that raises NameError on import."""
    from chalkcompute import scorers

    monkeypatch.setattr(scorers, "should_strip_source", lambda: True)
    with pytest.raises(scorers.FunctionBuildError, match="replay_function"):
        imports.replay_function()


def test_replay_function_deploys_as_an_evaluation_function(no_deploy: None) -> None:
    """Catches a replay task deployed with ordinary-function replicas instead of 0/1."""
    task = imports.replay_function()
    assert getattr(task._func, "__chalk_eval_function__", False) is True

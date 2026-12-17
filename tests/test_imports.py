"""Tests for chalkcompute.imports: loaders, insert_trajectory_trace and replay."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, cast
from uuid import UUID

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError
from connectrpc.method import IdempotencyLevel, MethodInfo
from connectrpc.request import Headers, RequestContext

from chalkcompute import _trace, imports
from chalkcompute._call_context import reset_call_scope, set_call_scope
from chalkcompute._gen.chalk.evaluation.v1 import service_pb as evaluation_pb
from chalkcompute._gen.chalk.server.v1 import trace_pb
from chalkcompute._rpc import RetryInterceptor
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

    def close(self) -> None:
        pass


@pytest.fixture
def rpc(monkeypatch: pytest.MonkeyPatch) -> type[_FakeConnect]:
    _FakeConnect.instances = []
    _FakeConnect.outcomes = []
    monkeypatch.setattr(_trajectory, "ConnectClient", _FakeConnect)
    monkeypatch.setattr(_trace, "ConnectClient", _FakeConnect)
    return _FakeConnect


def _ok(accepted_span_count: int = 3) -> evaluation_pb.InsertTrajectoryTraceResponse:
    return evaluation_pb.InsertTrajectoryTraceResponse(
        accepted_span_count=accepted_span_count,
        rejected_span_count=0,
        trace_ids=["abc"],
    )


REPLAY_LANGSMITH_RUN = {
    "id": "langsmith-root",
    "trace_id": "langsmith-trace",
    "start_time": "2026-01-02 03:04:05.123456789",
    "name": "agent",
}
REPLAY_BRAINTRUST_ROW = {
    "span_id": "braintrust-root",
    "root_span_id": "braintrust-trace",
    "metrics": {"start": 1767323045.25},
    "span_attributes": {"name": "agent"},
}
REPLAY_LANGFUSE_OBSERVATION = {
    "id": "langfuse-root",
    "traceId": "langfuse-trace",
    "startTime": "2026-01-02T03:04:05.125Z",
    "name": "agent",
}


@pytest.mark.parametrize(
    ("fmt", "record", "source_id_key", "nanos"),
    [
        (
            "langsmith",
            REPLAY_LANGSMITH_RUN,
            "langsmith.run_id",
            123456789,
        ),
        (
            "braintrust",
            REPLAY_BRAINTRUST_ROW,
            "braintrust.span_id",
            250000000,
        ),
        (
            "langfuse",
            REPLAY_LANGFUSE_OBSERVATION,
            "langfuse.observation_id",
            125000000,
        ),
    ],
)
def test_insert_builds_the_request_for_each_format(
    rpc: type[_FakeConnect],
    fmt: _trajectory.TrajectoryFormat,
    record: dict[str, Any],
    source_id_key: str,
    nanos: int,
) -> None:
    start = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    rpc.outcomes.append(_ok())
    result = imports.insert_trajectory_trace(
        "sess-1", [record], format=fmt, start_time=start
    )
    assert result.accepted_span_count == 3
    assert result.rejected_span_count == 0
    assert result.trace_ids == ("abc",)
    name, request = rpc.instances[-1].calls[0]
    assert name == "insert_trajectory_trace"
    request = evaluation_pb.InsertTrajectoryTraceRequest.from_binary(
        request.to_binary()
    )
    assert request.session_id == "sess-1"
    assert request.trajectory is not None
    (span,) = request.trajectory.spans
    assert isinstance(span, trace_pb.ChalkSpan)
    assert span.span_id == span.attributes[source_id_key] == f"{fmt}-root"
    assert span.operation_name == "agent"
    assert span.kind == trace_pb.ChalkSpanKind.INTERNAL
    assert span.status is not None
    assert span.status.code == trace_pb.ChalkStatusCode.OK
    assert span.attributes["openinference.span.kind"] == "AGENT"
    assert not span.resource_attributes
    assert "session.id" not in span.attributes
    assert span.trace_id == f"{fmt}-trace"
    assert span.start_time is not None
    assert span.start_time.seconds == 1767323045
    assert span.start_time.nanos == nanos
    assert request.start_time is not None
    assert request.start_time.to_datetime() == start


def test_insert_normalizes_utf8_json_and_jsonl_and_leaves_start_time_unset(
    rpc: type[_FakeConnect],
) -> None:
    rpc.outcomes += [_ok(), _ok()]
    raw = json.dumps(REPLAY_BRAINTRUST_ROW)
    imports.insert_trajectory_trace("s", f"[{raw}]".encode(), format="braintrust")
    imports.insert_trajectory_trace("s", raw + "\n", format="braintrust")
    first, second = (i.calls[0][1] for i in rpc.instances)
    assert first.trajectory == second.trajectory
    assert first.start_time is None
    assert second.start_time is None


def test_insert_normalizes_ordered_model_content_and_usage(
    rpc: type[_FakeConnect],
) -> None:
    run = {
        **REPLAY_LANGSMITH_RUN,
        "run_type": "llm",
        "prompt_tokens": 0,
        "extra": {"metadata": {"ls_provider": "provider", "ls_model_name": "model"}},
        "inputs": {
            "messages": [[{"id": ["HumanMessage"], "kwargs": {"content": "prompt"}}]],
        },
        "outputs": {
            "content": [
                {"type": "reasoning", "text": "reason"},
                {"type": "text", "text": "text"},
                {
                    "type": "tool-call",
                    "toolCallId": "call",
                    "toolName": "search",
                    "input": {"limit": 9},
                },
            ],
            "usage_metadata": {
                "input_tokens": 20,
                "output_tokens": 7,
                "total_tokens": 27,
                "input_token_details": {"cache_read": 3},
            },
        },
    }
    rpc.outcomes.append(_ok())
    imports.insert_trajectory_trace("s", [run], format="langsmith")
    (span,) = rpc.instances[0].calls[0][1].trajectory.spans
    assert span.kind == trace_pb.ChalkSpanKind.CLIENT
    attrs = span.attributes
    assert attrs["openinference.span.kind"] == "LLM"
    assert attrs["llm.provider"] == "provider"
    assert attrs["llm.model_name"] == "model"
    assert attrs["llm.input_messages.0.message.role"] == "user"
    assert attrs["llm.input_messages.0.message.content"] == "prompt"
    assert attrs["llm.output_messages.0.message.reasoning"] == "reason"
    assert attrs["llm.output_messages.0.message.content"] == "text"
    call = "llm.output_messages.0.message.tool_calls.0.tool_call"
    assert attrs[f"{call}.id"] == "call"
    assert attrs[f"{call}.function.name"] == "search"
    assert attrs[f"{call}.function.arguments"] == '{"limit":9}'
    assert attrs["llm.token_count.prompt"] == "0"
    assert attrs["llm.token_count.completion"] == "7"
    assert attrs["llm.token_count.total"] == "27"
    assert attrs["llm.token_count.prompt_details.cache_read"] == "3"


@pytest.mark.parametrize("fmt", ["langsmith", "braintrust", "langfuse"])
@pytest.mark.parametrize(
    ("fields", "encoded_value", "mime"),
    [
        ({}, None, None),
        ({"arg": None}, "null", "application/json"),
        ({"arg": ""}, "", "text/plain"),
        ({"arg": []}, "[]", "application/json"),
        ({"arg": {}}, "{}", "application/json"),
        ({"arg": "null"}, "null", "text/plain"),
        ({"arg": {"b": 2, "a": 1}}, '{"a":1,"b":2}', "application/json"),
    ],
)
def test_tool_argument_encoding_and_presence_across_adapters(
    rpc: type[_FakeConnect],
    fmt: _trajectory.TrajectoryFormat,
    fields: dict[str, Any],
    encoded_value: str | None,
    mime: str | None,
) -> None:
    # Chat Completions and Responses encode arguments as JSON text. Vercel and
    # standalone spans supply decoded application values.
    arg_fields = {"arguments": json.dumps(fields["arg"])} if "arg" in fields else {}
    if fmt == "langsmith":
        tool = {
            **REPLAY_LANGSMITH_RUN,
            "id": "tool",
            "run_type": "tool",
            **(
                {
                    "inputs": {"args": fields["arg"]},
                    "outputs": {"result": fields["arg"]},
                }
                if "arg" in fields
                else {}
            ),
        }
        model = {
            **REPLAY_LANGSMITH_RUN,
            "id": "model",
            "run_type": "llm",
            "outputs": {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call",
                                    "function": {"name": "search", **arg_fields},
                                }
                            ]
                        }
                    }
                ]
            },
        }
    elif fmt == "braintrust":
        tool = {
            **REPLAY_BRAINTRUST_ROW,
            "span_id": "tool",
            "span_attributes": {"type": "tool"},
            **({"input": fields["arg"], "output": fields["arg"]} if fields else {}),
        }
        model = {
            **REPLAY_BRAINTRUST_ROW,
            "span_id": "model",
            "span_attributes": {"type": "llm"},
            "output": [{"type": "function_call", "call_id": "call", **arg_fields}],
        }
    else:
        tool = {
            **REPLAY_LANGFUSE_OBSERVATION,
            "id": "tool",
            "type": "TOOL",
            **({"input": fields["arg"], "output": fields["arg"]} if fields else {}),
        }
        model = {
            **REPLAY_LANGFUSE_OBSERVATION,
            "id": "model",
            "type": "GENERATION",
            "output": {
                "content": [
                    {
                        "type": "tool-call",
                        "toolCallId": "call",
                        **({"input": fields["arg"]} if fields else {}),
                    }
                ]
            },
        }
    rpc.outcomes.append(_ok(2))
    imports.insert_trajectory_trace("s", [tool, model], format=fmt)
    request = rpc.instances[0].calls[0][1]
    decoded = evaluation_pb.InsertTrajectoryTraceRequest.from_binary(
        request.to_binary()
    )
    assert decoded.trajectory is not None
    tool_attrs, model_attrs = (span.attributes for span in decoded.trajectory.spans)
    call_key = "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"
    if fields:
        args = (
            json.dumps(fields["arg"])
            if isinstance(fields["arg"], str)
            else encoded_value
        )
        assert tool_attrs["tool.arguments"] == model_attrs[call_key] == args
        assert tool_attrs["input.value"] == tool_attrs["output.value"] == encoded_value
        assert tool_attrs["tool.result"] == encoded_value
        assert tool_attrs["input.mime_type"] == tool_attrs["output.mime_type"] == mime
    else:
        assert "tool.arguments" not in tool_attrs
        assert "tool.result" not in tool_attrs
        assert "input.value" not in tool_attrs
        assert "input.mime_type" not in tool_attrs
        assert "output.value" not in tool_attrs
        assert "output.mime_type" not in tool_attrs
        assert call_key not in model_attrs


@pytest.mark.parametrize("number", ["NaN", "1e400"])
@pytest.mark.parametrize(
    ("fmt", "model", "embedded"),
    [
        (
            "braintrust",
            {**REPLAY_BRAINTRUST_ROW, "span_attributes": {"type": "llm"}},
            "[NUMBER]",
        ),
        (
            "langfuse",
            {**REPLAY_LANGFUSE_OBSERVATION, "type": "GENERATION"},
            '{"value":NUMBER}',
        ),
    ],
)
def test_embedded_non_json_model_input_remains_literal_text(
    rpc: type[_FakeConnect],
    fmt: _trajectory.TrajectoryFormat,
    model: dict[str, Any],
    embedded: str,
    number: str,
) -> None:
    literal = embedded.replace("NUMBER", number)
    rpc.outcomes.append(_ok(1))
    imports.insert_trajectory_trace("s", [{**model, "input": literal}], format=fmt)
    request = rpc.instances[0].calls[0][1]
    (span,) = request.trajectory.spans
    assert span.attributes["input.value"] == literal
    assert span.attributes["input.mime_type"] == "text/plain"
    assert span.attributes["llm.input_messages.0.message.content"] == literal


@pytest.mark.parametrize("number", ["NaN", "1e400"])
def test_insert_rejects_nonfinite_record_cost_before_calling(
    rpc: type[_FakeConnect], number: str
) -> None:
    valid = {**REPLAY_LANGSMITH_RUN, "run_type": "llm", "total_cost": "NUMBER"}
    raw = json.dumps(valid).replace('"NUMBER"', number)
    rpc.outcomes.append(_ok(1))
    with pytest.raises(ValueError, match="JSON value|finite float range"):
        imports.insert_trajectory_trace("s", raw, format="langsmith")
    assert not rpc.instances


def test_insert_only_backfills_tool_results_within_the_same_trace(
    rpc: type[_FakeConnect],
) -> None:
    traces = [
        {
            "span_id": trace,
            "root_span_id": trace,
            "metrics": {"start": 1767323045.0},
            "span_attributes": {"type": "task"},
        }
        for trace in ("with-result", "other")
    ]
    tools = [
        {
            "span_id": f"{trace['span_id']}-tool",
            "root_span_id": trace["root_span_id"],
            "span_parents": [trace["span_id"]],
            "metrics": {"start": 1767323046.0},
            "span_attributes": {"type": "tool", "name": "search"},
            "metadata": {"tool.call_id": "same-call"},
        }
        for trace in traces
    ]
    model = {
        "span_id": "model",
        "root_span_id": "with-result",
        "span_parents": ["with-result"],
        "metrics": {"start": 1767323047.0},
        "span_attributes": {"type": "llm"},
        "input": [
            {
                "type": "function_call_output",
                "call_id": "same-call",
                "output": {"count": 4},
            }
        ],
    }
    rpc.outcomes.append(_ok())
    imports.insert_trajectory_trace("s", [*traces, *tools, model], format="braintrust")
    encoded = rpc.instances[0].calls[0][1].trajectory
    by_id = {span.span_id: span for span in encoded.spans}
    assert by_id["with-result-tool"].attributes["tool.result"] == '{"count":4}'
    assert "output.value" not in by_id["with-result-tool"].attributes
    assert "tool.result" not in by_id["other-tool"].attributes


@pytest.mark.parametrize(
    ("session", "trajectory", "fmt"),
    [("", "{}", "langsmith"), ("s", "  ", "langsmith"), ("s", "{}", "otel")],
)
def test_insert_rejects_bad_arguments_without_calling(
    rpc: type[_FakeConnect], session: str, trajectory: str, fmt: str
) -> None:
    """Catches an empty session, empty trajectory or unknown format reaching the server."""
    with pytest.raises(ValueError):
        imports.insert_trajectory_trace(
            session, trajectory, format=cast(_trajectory.TrajectoryFormat, fmt)
        )
    assert not rpc.instances or not rpc.instances[0].calls


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("parent_run_id", 42),
        ("end_time", 42),
        ("inputs", ["not an object"]),
        ("outputs", "not an object"),
        ("extra", True),
        ("dotted_order", 42),
        ("prompt_tokens", True),
        ("total_cost", "0.01"),
        ("tags", ["ok", 42]),
    ],
)
def test_insert_rejects_malformed_langsmith_run_fields(
    rpc: type[_FakeConnect], field: str, bad_value: Any
) -> None:
    run = {**REPLAY_LANGSMITH_RUN, field: bad_value}
    rpc.outcomes.append(_ok())
    with pytest.raises(ValueError, match=field):
        imports.insert_trajectory_trace("s", [run], format="langsmith")
    assert not rpc.instances


@pytest.mark.parametrize(
    ("fmt", "record", "field", "bad_value"),
    [
        ("braintrust", REPLAY_BRAINTRUST_ROW, "span_parents", "root"),
        ("braintrust", REPLAY_BRAINTRUST_ROW, "span_parents", ["root", 1]),
        ("langfuse", REPLAY_LANGFUSE_OBSERVATION, "parentObservationId", 1),
        ("langfuse", REPLAY_LANGFUSE_OBSERVATION, "endTime", 1),
    ],
)
def test_insert_rejects_malformed_vendor_parent_or_end(
    rpc: type[_FakeConnect],
    fmt: _trajectory.TrajectoryFormat,
    record: dict[str, Any],
    field: str,
    bad_value: Any,
) -> None:
    rpc.outcomes.append(_ok())
    with pytest.raises(ValueError, match=field):
        imports.insert_trajectory_trace("s", [{**record, field: bad_value}], format=fmt)
    assert not rpc.instances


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


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"accepted_span_count": 8, "rejected_span_count": 2}, (8, 2)),
        ({"accepted_span_count": 0, "rejected_span_count": 10}, (0, 10)),
        ({}, (None, None)),
        ({"accepted_span_count": 10}, (10, None)),
    ],
)
def test_insert_exposes_partial_and_unknown_acknowledgment(
    rpc: type[_FakeConnect],
    counts: dict[str, int],
    expected: tuple[int | None, int | None],
) -> None:
    response = evaluation_pb.InsertTrajectoryTraceResponse(trace_ids=["abc"], **counts)
    rpc.outcomes.append(
        evaluation_pb.InsertTrajectoryTraceResponse.from_binary(response.to_binary())
    )
    result = imports.insert_trajectory_trace(
        "s", [REPLAY_BRAINTRUST_ROW], format="braintrust"
    )
    assert (result.accepted_span_count, result.rejected_span_count) == expected
    assert result.trace_ids == ("abc",)
    assert len(rpc.instances[0].calls) == 1


@pytest.mark.parametrize(
    ("counts", "error"),
    [
        (
            {"accepted_span_count": 8, "rejected_span_count": 2},
            "accepted 8 spans and rejected 2 spans",
        ),
        ({}, "acknowledgment is unknown"),
        ({"accepted_span_count": 1}, "acknowledgment is unknown"),
    ],
)
def test_replay_fails_before_returning_output_on_a_partial_or_unknown_acknowledgment(
    rpc: type[_FakeConnect], counts: dict[str, int], error: str
) -> None:
    rpc.outcomes.append(
        evaluation_pb.InsertTrajectoryTraceResponse(
            accepted_span_count=counts.get("accepted_span_count"),
            rejected_span_count=counts.get("rejected_span_count"),
        )
    )
    token = set_call_scope({"x-chalk-session-id": "sess-9"}, None)
    try:
        with pytest.raises(imports.TrajectoryImportError, match=error):
            imports.replay(json.dumps(REPLAY_LANGSMITH_RUN), "langsmith", "recorded")
    finally:
        reset_call_scope(token)
    assert len(rpc.instances[0].calls) == 1


def test_replay_inserts_into_the_calls_session_and_returns_output_unchanged(
    rpc: type[_FakeConnect],
) -> None:
    """Catches a replay that drops the session, forgets `start_time=now`, or alters the output."""
    rpc.outcomes.extend(
        [
            _ok(1),
            trace_pb.ListSpanResponse(
                spans=[trace_pb.ChalkSpan(trace_id="abc", span_id="root")]
            ),
        ]
    )
    token = set_call_scope({"x-chalk-session-id": "sess-9"}, None)
    try:
        before = datetime.now(timezone.utc)
        out = imports.replay(
            json.dumps(REPLAY_LANGSMITH_RUN), "langsmith", "  recorded\n"
        )
    finally:
        reset_call_scope(token)
    assert out == "  recorded\n"
    request = rpc.instances[0].calls[0][1]
    assert request.session_id == "sess-9"
    assert (
        request.trajectory.spans[0].attributes["langsmith.run_id"] == "langsmith-root"
    )
    assert before <= request.start_time.to_datetime() <= datetime.now(timezone.utc)


def test_replay_waits_for_accepted_spans_to_be_readable(
    rpc: type[_FakeConnect], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_trajectory, "sleep", lambda _: None, raising=False)
    attributes = {"chalk.evaluation.replay_time_unix_nano": "1"}
    root = trace_pb.ChalkSpan(trace_id="abc", span_id="root", attributes=attributes)
    child = trace_pb.ChalkSpan(trace_id="abc", span_id="child", attributes=attributes)
    foreign = trace_pb.ChalkSpan(trace_id="xyz", span_id="other", attributes=attributes)
    rpc.outcomes.extend(
        [
            _ok(2),
            trace_pb.ListSpanResponse(),
            trace_pb.ListSpanResponse(spans=[root, root, foreign]),
            trace_pb.ListSpanResponse(spans=[root, child]),
        ]
    )
    recording = [
        REPLAY_LANGSMITH_RUN,
        {**REPLAY_LANGSMITH_RUN, "id": "child", "parent_run_id": "langsmith-root"},
    ]
    token = set_call_scope({}, b'{"__chalk__session_id__": "run:row"}')
    try:
        assert (
            imports.replay(json.dumps(recording), "langsmith", "recorded") == "recorded"
        )
    finally:
        reset_call_scope(token)

    calls = [call for client in rpc.instances for call in client.calls]
    assert [method for method, _ in calls] == ["insert_trajectory_trace"] + [
        "list_span"
    ] * 3
    for _, request in calls[1:]:
        assert request.query == 'session:"run:row"'
        assert [item.key for item in request.attribute_filters] == list(attributes)


def test_replay_reads_session_from_row_metadata(rpc: type[_FakeConnect]) -> None:
    """Catches batched rows (session in row metadata, not headers) failing as session-less."""
    rpc.outcomes.extend(
        [
            _ok(1),
            trace_pb.ListSpanResponse(
                spans=[trace_pb.ChalkSpan(trace_id="abc", span_id="root")]
            ),
        ]
    )
    token = set_call_scope({}, b'{"__chalk__session_id__": "row-sess"}')
    try:
        imports.replay(json.dumps(REPLAY_BRAINTRUST_ROW), "braintrust", "o")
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


def test_langfuse_trace_with_several_top_level_observations_is_one_row() -> None:
    """Catches one row per parentless observation, each copying the trace's scores."""
    observations = [
        {"id": f"g{n}", "traceId": "T", "startTime": f"2026-01-01T00:00:0{n}Z"}
        for n in (3, 1, 2)
    ] + [{"id": "child", "traceId": "T", "parentObservationId": "g1"}]
    traces = [{"id": "T", "input": {"q": "hi"}, "output": "bye"}]
    scores = [{"traceId": "T", "name": "quality", "value": 0.8}]
    (row,) = imports.rows_from_langfuse_observations(
        observations, traces, scores=scores
    )
    assert [o["id"] for o in _jsonl(row["trajectory"])] == ["g3", "g1", "g2", "child"]
    assert json.loads(row["input"]) == {"q": "hi"}
    assert row["recorded_output"] == "bye"
    assert row["vendor_score_quality"] == 0.8


def test_langfuse_falls_back_to_the_earliest_top_level_observation() -> None:
    """Catches the trace-less fallback taking a later or nested observation's input."""
    observations = [
        {
            "id": "late",
            "traceId": "T",
            "startTime": "2026-01-01T00:00:09Z",
            "input": '"b"',
        },
        {
            "id": "early",
            "traceId": "T",
            "startTime": "2026-01-01T00:00:01Z",
            "input": '"a"',
        },
        {
            "id": "nested",
            "traceId": "T",
            "parentObservationId": "early",
            "startTime": "2026-01-01T00:00:00Z",
            "input": '"c"',
        },
    ]
    (row,) = imports.rows_from_langfuse_observations(observations)
    assert row["input"] == '"a"'


def test_records_rejects_non_object_items_with_a_clear_error() -> None:
    """Catches `dict("abc")` raising an unhelpful ValueError for a list of strings."""
    with pytest.raises(TypeError, match="JSON object"):
        imports.rows_from_langsmith_runs(["abc", "def"])  # ty: ignore[invalid-argument-type]


def test_records_unwraps_data_envelope_and_accepts_a_single_record() -> None:
    """Catches a top-level object being iterated as its keys, or a one-record export rejected."""
    envelope = json.dumps({"data": LANGSMITH_RUNS})
    assert len(imports.rows_from_langsmith_runs(envelope)) == 2
    single = json.dumps({"id": "a", "trace_id": "t", "parent_run_id": None})
    rows = imports.rows_from_langsmith_runs(single + "\n")
    assert [r["vendor_trace_id"] for r in rows] == ["t"]
    with pytest.raises(TypeError):
        imports.rows_from_langsmith_runs("42")
    with pytest.raises(TypeError):
        imports.rows_from_langsmith_runs('"abc"')


def test_json_encoder_stringifies_unknown_types() -> None:
    """Catches Decimal/Enum values in vendor exports raising TypeError."""
    from decimal import Decimal

    from chalkcompute.imports import _json

    assert json.loads(_json.dumps({"cost": Decimal("1.50")})) == {"cost": "1.50"}


def test_records_accepts_pretty_printed_json() -> None:
    """Catches parsing only one-line JSONL, so indented exports failed."""
    as_array = json.dumps(LANGSMITH_RUNS, indent=2)
    as_objects = "\n".join(json.dumps(r, indent=2) for r in LANGSMITH_RUNS)
    for text in (as_array, as_objects):
        assert [
            r["vendor_trace_id"] for r in imports.rows_from_langsmith_runs(text)
        ] == [
            "t1",
            "t2",
        ]


def test_repeated_score_keys_are_averaged() -> None:
    """Catches last-wins when annotators repeat a key or two names map to one column."""
    runs = [{"id": "a", "trace_id": "t", "parent_run_id": None}]
    feedback = [
        {"run_id": "a", "key": "ok", "score": 1},
        {"run_id": "a", "key": "ok", "score": 0},
        {"run_id": "a", "key": "OK!", "score": 0},
    ]
    (row,) = imports.rows_from_langsmith_runs(runs, feedback=feedback)
    assert row["vendor_score_ok"] == pytest.approx(1 / 3)
    spans = [
        {
            "span_id": "r",
            "root_span_id": "r",
            "scores": {"Fact Check": 1, "fact-check": 0, "fact check": 0},
        }
    ]
    (bt,) = imports.rows_from_braintrust_rows(spans)
    assert bt["vendor_score_fact_check"] == pytest.approx(1 / 3)


def test_datetimes_and_uuids_are_encoded_in_the_payload_and_in_rows(
    rpc: type[_FakeConnect],
) -> None:
    """Catches TypeError on datetimes/UUIDs, and a space-separated (non-RFC3339) time."""
    when = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    ident = UUID("12345678-1234-5678-1234-567812345678")
    record = {
        **REPLAY_LANGSMITH_RUN,
        "id": ident,
        "start_time": when,
        "inputs": {"id": ident, "when": when},
    }
    rpc.outcomes.append(_ok())
    imports.insert_trajectory_trace("s", [record], format="langsmith")
    (span,) = rpc.instances[0].calls[0][1].trajectory.spans
    assert span.span_id == "12345678-1234-5678-1234-567812345678"
    assert span.start_time.to_datetime() == when
    assert json.loads(span.attributes["input.value"]) == {
        "id": "12345678-1234-5678-1234-567812345678",
        "when": "2026-01-02T03:04:05+00:00",
    }
    (row,) = imports.rows_from_langsmith_runs(
        [{"id": "a", "trace_id": "t", "parent_run_id": None, "started": when}]
    )
    assert _jsonl(row["trajectory"])[0]["started"] == "2026-01-02T03:04:05+00:00"

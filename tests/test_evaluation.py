from __future__ import annotations

import uuid
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal

import pyarrow as pa
import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError

from chalkcompute._evaluation import (
    DatasetRevisionRef,
    Evaluation,
    EvaluationClient,
    EvaluationError,
    EvaluationNotFoundError,
    EvaluationRunExecutionMode,
    EvaluationRunFailedError,
    EvaluationRunStatus,
    EvaluationScorerResult,
    EvaluationSuite,
    SqlExpression,
)
from chalkcompute import scorers
from chalkcompute._arrow_serde import arrow_encoder_for_annotation
from chalkcompute._function import FunctionVersionInfo, RemoteFunction, _build_schemas
from chalkcompute._gen.chalk.evaluation.v1 import service_pb as evaluation_pb
from chalkcompute._gen.chalk.protosql.v1 import sql_service_pb as sql_pb
from tests._fakes import FakeMethod, StubbedConnectClient


def _message(message_type: type[Any], payload: Mapping[str, Any]) -> Any:
    return message_type.from_json(json.dumps(payload))


class _FakeConnectClient(StubbedConnectClient):
    def __init__(self, responses: Mapping[str, list[Any]]) -> None:
        self._responses = {method: list(values) for method, values in responses.items()}
        self.calls: list[tuple[str, Any]] = []

    def call(self, method: FakeMethod, request: Any, **_kwargs: Any) -> Any:
        self.calls.append((method.name, request))
        try:
            outcome = self._responses[method.name].pop(0)
        except (KeyError, IndexError) as exc:
            raise AssertionError(f"unexpected RPC call: {method.name}") from exc
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _remote_function(
    version_id: str, *, name: str, has_local_function: bool = True
) -> RemoteFunction:
    function = RemoteFunction._make_empty()
    function._has_local_func = has_local_function
    function._func_name = name
    function._version_info = FunctionVersionInfo(
        id=version_id,
        function_name=name,
        version=2,
        scaling_group_name=f"sg-{name}",
    )
    return function


def _evaluation_dict() -> dict[str, Any]:
    return {
        "id": "eval-1",
        "teamId": "team-1",
        "environmentId": "env-1",
        "name": "Support quality",
        "suiteId": "suite-1",
        "datasetId": "dataset-1",
        "datasetRevisionId": "revision-1",
        "taskFunctionVersionId": "fn-task-v2",
        "scorers": [
            {
                "id": "scorer-1",
                "spec": {
                    "function": {"functionVersionId": "fn-score-v2"},
                },
            }
        ],
        "metadata": {"suite": "release"},
        "createdBy": "user-1",
        "createdAt": "2026-08-14T18:22:00Z",
    }


def _suite_dict() -> dict[str, Any]:
    return {
        "id": "suite-1",
        "teamId": "team-1",
        "environmentId": "env-1",
        "name": "Release",
        "createdBy": "user-1",
        "createdAt": "2026-08-18T21:00:00Z",
    }


def _run_dict(
    status: str,
    *,
    error_message: str | None = None,
    result: bool = False,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "id": "run-1",
        "teamId": "team-1",
        "environmentId": "env-1",
        "evaluationId": "eval-1",
        "status": status,
        "metadata": {"git_sha": "abc123"},
        "createdAt": "2026-08-14T18:23:00Z",
    }
    if error_message is not None:
        value["errorMessage"] = error_message
    if result:
        value.update(
            {
                "completedAt": "2026-08-14T18:24:00Z",
                "resultDatasetId": "result-dataset",
                "resultDatasetRevisionId": "result-revision",
            }
        )
    return value


def test_scorer_result_declares_arrow_contract_and_roundtrips() -> None:
    result = EvaluationScorerResult(
        score=1,
        metadata={"total_span_count": 12, "llm_span_count": 3},
    )

    def scorer() -> EvaluationScorerResult:
        return result

    _, output_schema = _build_schemas(scorer)
    result_field = output_schema.columns[0]
    assert result_field.arrow_type.has_field("struct")
    fields = result_field.arrow_type.arrow_type_enum.value.sub_field_types
    assert [field.name for field in fields] == ["score", "metadata"]
    assert fields[0].arrow_type.has_field("float64")
    assert fields[0].nullable is False
    assert fields[1].arrow_type.has_field("large_utf8")
    assert fields[1].nullable is True

    encoded = result.__chalk_serialize__()
    assert isinstance(encoded, pa.StructScalar)
    assert encoded.as_py() == {
        "score": 1.0,
        "metadata": '{"llm_span_count":3,"total_span_count":12}',
    }
    assert EvaluationScorerResult.__chalk_deserialize__(encoded) == result


def test_scorer_result_list_declares_arrow_contract_and_encodes_empty_list() -> None:
    def scorer() -> list[EvaluationScorerResult]:
        return []

    _, output_schema = _build_schemas(scorer)
    result_type = output_schema.columns[0].arrow_type
    assert result_type.has_field("large_list")
    item_field = result_type.arrow_type_enum.value.field_type
    assert item_field.nullable is False
    assert [
        field.name
        for field in item_field.arrow_type.arrow_type_enum.value.sub_field_types
    ] == [
        "score",
        "metadata",
    ]

    encoder = arrow_encoder_for_annotation(list[EvaluationScorerResult])
    assert encoder is not None
    encoded = encoder([])
    assert isinstance(encoded, pa.LargeListScalar)
    assert encoded.as_py() == []
    assert encoded.type.value_type.equals(
        EvaluationScorerResult.__chalk_pyarrow_type__()
    )


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan"), float("inf")])
def test_scorer_result_rejects_invalid_scores(score: float) -> None:
    with pytest.raises(ValueError):
        EvaluationScorerResult(score=score)


def test_scorer_result_rejects_non_json_metadata() -> None:
    with pytest.raises(TypeError, match="JSON-serializable"):
        EvaluationScorerResult(score=0.5, metadata={"unsupported": object()})


def test_create_pins_direct_function_versions() -> None:
    connect = _FakeConnectClient(
        {
            "create_evaluation": [
                _message(
                    evaluation_pb.CreateEvaluationResponse,
                    {"evaluation": _evaluation_dict()},
                )
            ]
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    task = _remote_function("fn-task-v2", name="support-answer")
    scorer = _remote_function("fn-score-v2", name="brand-alignment")

    evaluation = client.create(
        "  Support quality  ",
        dataset=DatasetRevisionRef("dataset-1", "revision-1"),
        task=task,
        scorers=[scorer],
        metadata={"suite": "release"},
        suite_id="  suite-1  ",
    )

    assert evaluation.id == "eval-1"
    assert evaluation.dataset_id == "dataset-1"
    assert evaluation.dataset_revision_id == "revision-1"
    assert evaluation.task_function_version_id == "fn-task-v2"
    assert evaluation.suite_id == "suite-1"
    assert evaluation.scorers[0].function_version_id == "fn-score-v2"
    assert evaluation.created_at is not None
    assert evaluation.created_at.isoformat() == "2026-08-14T18:22:00+00:00"
    assert len(connect.calls) == 1
    method, request = connect.calls[0]
    assert method == "create_evaluation"
    assert isinstance(request, evaluation_pb.CreateEvaluationRequest)
    assert request.name == "Support quality"
    assert request.dataset_id == "dataset-1"
    assert request.dataset_revision_id == "revision-1"
    assert request.task_function_version_id == "fn-task-v2"
    assert request.suite_id == "suite-1"
    assert request.scorers[0].implementation is not None
    assert request.scorers[0].implementation.value.function_version_id == "fn-score-v2"
    assert json.loads(request.metadata.to_json()) == {"suite": "release"}


def test_create_sends_sql_scorers_alongside_function_scorers() -> None:
    evaluation_dict = _evaluation_dict()
    evaluation_dict["scorers"].append(
        {
            "id": "scorer-2",
            "spec": {
                "sqlExpression": {
                    "name": "Exact match",
                    "expression": '"output" = "expected"',
                }
            },
        }
    )
    connect = _FakeConnectClient(
        {
            "create_evaluation": [
                _message(
                    evaluation_pb.CreateEvaluationResponse,
                    {"evaluation": evaluation_dict},
                )
            ]
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    evaluation = client.create(
        "Support quality",
        dataset=DatasetRevisionRef("dataset-1", "revision-1"),
        task=_remote_function("fn-task-v2", name="support-answer"),
        scorers=[
            _remote_function("fn-score-v2", name="brand-alignment"),
            SqlExpression("  Exact match  ", '  "output" = "expected"  '),
        ],
    )

    _, request = connect.calls[0]
    assert request.scorers[0].implementation.field == "function"
    assert request.scorers[1].implementation.field == "sql_expression"
    assert request.scorers[1].implementation.value.name == "Exact match"
    assert request.scorers[1].implementation.value.expression == '"output" = "expected"'
    # The scorer comes back as its expression, with no function version.
    assert evaluation.scorers[1].sql_name == "Exact match"
    assert evaluation.scorers[1].sql_expression == '"output" = "expected"'
    assert evaluation.scorers[1].function_version_id is None
    assert evaluation.scorers[0].sql_expression is None


@pytest.mark.parametrize(
    ("name", "expression"),
    [
        ("", "1.0"),
        ("   ", "1.0"),
        ("???", "1.0"),
        ("grade", ""),
        ("grade", "1.0; DROP TABLE t"),
        ("grade", "1" * 4001),
    ],
)
def test_sql_scorer_rejects_what_the_server_would(name: str, expression: str) -> None:
    with pytest.raises(ValueError):
        SqlExpression(name, expression)


def test_scorers_sql_names_a_hand_written_expression() -> None:
    assert scorers.sql("Exact", '"output" = "expected"') == SqlExpression(
        "Exact", '"output" = "expected"'
    )


def test_create_and_list_suites() -> None:
    connect = _FakeConnectClient(
        {
            "create_evaluation_suite": [
                _message(
                    evaluation_pb.CreateEvaluationSuiteResponse,
                    {"suite": _suite_dict()},
                )
            ],
            "list_evaluation_suites": [
                _message(
                    evaluation_pb.ListEvaluationSuitesResponse,
                    {"suites": [_suite_dict()]},
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    created = client.create_suite("  Release  ")
    suites = client.list_suites()

    assert isinstance(created, EvaluationSuite)
    assert created.id == "suite-1"
    assert created.name == "Release"
    assert created.created_at is not None
    assert created.created_at.isoformat() == "2026-08-18T21:00:00+00:00"
    assert suites == [created]
    create_request = connect.calls[0][1]
    list_request = connect.calls[1][1]
    assert isinstance(create_request, evaluation_pb.CreateEvaluationSuiteRequest)
    assert create_request.name == "Release"
    assert isinstance(list_request, evaluation_pb.ListEvaluationSuitesRequest)


def test_suite_handle_filters_evaluations_and_runs() -> None:
    connect = _FakeConnectClient(
        {
            "list_evaluation_suites": [
                _message(
                    evaluation_pb.ListEvaluationSuitesResponse,
                    {"suites": [_suite_dict()]},
                )
            ],
            "list_evaluations": [
                _message(
                    evaluation_pb.ListEvaluationsResponse,
                    {"evaluations": [_evaluation_dict()]},
                )
            ],
            "list_evaluation_runs": [
                _message(
                    evaluation_pb.ListEvaluationRunsResponse,
                    {"evaluationRuns": [_run_dict("EVALUATION_RUN_STATUS_SUCCEEDED")]},
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    suite = client.list_suites()[0]

    evaluations = list(suite.evaluations(limit=1))
    runs = list(suite.runs(limit=1))

    assert [evaluation.id for evaluation in evaluations] == ["eval-1"]
    assert [run.id for run in runs] == ["run-1"]
    evaluations_request = connect.calls[1][1]
    runs_request = connect.calls[2][1]
    assert isinstance(evaluations_request, evaluation_pb.ListEvaluationsRequest)
    assert evaluations_request.suite_id == "suite-1"
    assert isinstance(runs_request, evaluation_pb.ListEvaluationRunsRequest)
    assert runs_request.suite_id == "suite-1"


def test_create_accepts_chalkpy_shaped_revision_and_reference_handles() -> None:
    @dataclass
    class Revision:
        dataset_id: uuid.UUID
        revision_id: uuid.UUID

    dataset_id = uuid.uuid4()
    revision_id = uuid.uuid4()
    response = _evaluation_dict()
    response["datasetId"] = str(dataset_id)
    response["datasetRevisionId"] = str(revision_id)
    connect = _FakeConnectClient(
        {
            "create_evaluation": [
                _message(
                    evaluation_pb.CreateEvaluationResponse,
                    {"evaluation": response},
                )
            ]
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    evaluation = client.create(
        "Referenced functions",
        dataset=Revision(dataset_id, revision_id),
        task=_remote_function(
            "fn-task-v2", name="support-answer", has_local_function=False
        ),
        scorers=[
            _remote_function(
                "fn-score-v2", name="brand-alignment", has_local_function=False
            )
        ],
    )

    assert evaluation.dataset == DatasetRevisionRef(str(dataset_id), str(revision_id))
    request = connect.calls[0][1]
    assert isinstance(request, evaluation_pb.CreateEvaluationRequest)
    assert request.dataset_id == str(dataset_id)
    assert request.dataset_revision_id == str(revision_id)


def test_create_resolves_dataset_name_to_latest_revision() -> None:
    connect = _FakeConnectClient(
        {
            "create_evaluation": [
                _message(
                    evaluation_pb.CreateEvaluationResponse,
                    {"evaluation": _evaluation_dict()},
                )
            ]
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    evaluation = client.create(
        "Latest goldens",
        dataset=DatasetRevisionRef(dataset_name="  support-goldens  "),
        task=_remote_function("fn-task-v2", name="support-answer"),
        scorers=[_remote_function("fn-score-v2", name="brand-alignment")],
    )

    assert evaluation.dataset == DatasetRevisionRef("dataset-1", "revision-1")
    request = connect.calls[0][1]
    assert isinstance(request, evaluation_pb.CreateEvaluationRequest)
    assert request.dataset_name == "support-goldens"
    assert not request.has_field("dataset_id")
    assert not request.has_field("dataset_revision_id")
    assert not request.has_field("suite_id")


def test_dataset_revision_ref_rejects_name_with_revision_ids() -> None:
    with pytest.raises(ValueError, match="either dataset_name"):
        DatasetRevisionRef(
            dataset_id="dataset-1",
            revision_id="revision-1",
            dataset_name="support-goldens",
        )


def test_create_rejects_undeployed_function_without_rpc() -> None:
    connect = _FakeConnectClient({})
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    with pytest.raises(EvaluationError, match=r"not deployed; call \.deploy\(\)"):
        client.create(
            "Undeployed",
            dataset=DatasetRevisionRef("dataset-1", "revision-1"),
            task=RemoteFunction._make_empty(),
            scorers=[_remote_function("fn-score-v2", name="score")],
        )

    assert connect.calls == []


def test_create_rejects_bare_callable() -> None:
    connect = _FakeConnectClient({})
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="task must be a RemoteFunction"):
        client.create(
            "Bare callable",
            dataset=DatasetRevisionRef("dataset-1", "revision-1"),
            task=lambda value: value,  # type: ignore[arg-type]
            scorers=[_remote_function("fn-score-v2", name="score")],
        )


def test_run_waits_until_success_and_exposes_result_dataset() -> None:
    connect = _FakeConnectClient(
        {
            "create_evaluation": [
                _message(
                    evaluation_pb.CreateEvaluationResponse,
                    {"evaluation": _evaluation_dict()},
                )
            ],
            "create_evaluation_run": [
                _message(
                    evaluation_pb.CreateEvaluationRunResponse,
                    {"evaluationRun": _run_dict("EVALUATION_RUN_STATUS_PENDING")},
                )
            ],
            "get_evaluation_run": [
                _message(
                    evaluation_pb.GetEvaluationRunResponse,
                    {"evaluationRun": _run_dict("EVALUATION_RUN_STATUS_RUNNING")},
                ),
                _message(
                    evaluation_pb.GetEvaluationRunResponse,
                    {
                        "evaluationRun": _run_dict(
                            "EVALUATION_RUN_STATUS_SUCCEEDED", result=True
                        )
                    },
                ),
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    evaluation = client.create(
        "Support quality",
        dataset=DatasetRevisionRef("dataset-1", "revision-1"),
        task=_remote_function("fn-task-v2", name="task"),
        scorers=[_remote_function("fn-score-v2", name="score")],
    )

    run = evaluation.run(metadata={"git_sha": "abc123"}).wait(poll_interval=0)

    assert run.status is EvaluationRunStatus.SUCCEEDED
    assert run.is_terminal
    assert run.result_dataset == DatasetRevisionRef("result-dataset", "result-revision")
    assert [method for method, _request in connect.calls] == [
        "create_evaluation",
        "create_evaluation_run",
        "get_evaluation_run",
        "get_evaluation_run",
    ]
    run_request = connect.calls[1][1]
    assert isinstance(run_request, evaluation_pb.CreateEvaluationRunRequest)
    assert run_request.evaluation_id == "eval-1"
    assert json.loads(run_request.metadata.to_json()) == {"git_sha": "abc123"}


def _create_run_client(
    run: dict[str, Any],
) -> tuple[_FakeConnectClient, EvaluationClient, Evaluation]:
    connect = _FakeConnectClient(
        {
            "get_evaluation": [
                _message(
                    evaluation_pb.GetEvaluationResponse,
                    {"evaluation": _evaluation_dict()},
                )
            ],
            "create_evaluation_run": [
                _message(
                    evaluation_pb.CreateEvaluationRunResponse,
                    {"evaluationRun": run},
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    return connect, client, client.get("eval-1")


def test_run_omits_execution_mode_by_default() -> None:
    connect, _, evaluation = _create_run_client(
        _run_dict("EVALUATION_RUN_STATUS_PENDING")
    )

    run = evaluation.run()

    run_request = connect.calls[-1][1]
    assert isinstance(run_request, evaluation_pb.CreateEvaluationRunRequest)
    assert "executionMode" not in json.loads(run_request.to_json())
    assert run.execution_mode is EvaluationRunExecutionMode.UNSPECIFIED


@pytest.mark.parametrize(
    "execution_mode", [EvaluationRunExecutionMode.WORKFLOW, "workflow"]
)
def test_run_sends_explicit_workflow_mode(
    execution_mode: EvaluationRunExecutionMode | Literal["workflow"],
) -> None:
    connect, _, evaluation = _create_run_client(
        {
            **_run_dict("EVALUATION_RUN_STATUS_PENDING"),
            "executionMode": "EVALUATION_RUN_EXECUTION_MODE_WORKFLOW",
        }
    )

    run = evaluation.run(execution_mode=execution_mode)

    run_request = connect.calls[-1][1]
    assert isinstance(run_request, evaluation_pb.CreateEvaluationRunRequest)
    assert (
        run_request.execution_mode == evaluation_pb.EvaluationRunExecutionMode.WORKFLOW
    )
    assert json.loads(run_request.to_json())["executionMode"] == (
        "EVALUATION_RUN_EXECUTION_MODE_WORKFLOW"
    )
    assert run.execution_mode is EvaluationRunExecutionMode.WORKFLOW


@pytest.mark.parametrize(
    "execution_mode", [EvaluationRunExecutionMode.ON_READ, "on_read"]
)
@pytest.mark.parametrize(
    "assigned_mode",
    [EvaluationRunExecutionMode.ON_READ, EvaluationRunExecutionMode.WORKFLOW],
)
@pytest.mark.parametrize("use_handle", [True, False], ids=["handle", "client"])
def test_run_warns_for_explicit_on_read_and_returns_assigned_mode(
    execution_mode: EvaluationRunExecutionMode | Literal["on_read"],
    assigned_mode: EvaluationRunExecutionMode,
    use_handle: bool,
) -> None:
    connect, client, evaluation = _create_run_client(
        {
            **_run_dict("EVALUATION_RUN_STATUS_PENDING"),
            "executionMode": f"EVALUATION_RUN_EXECUTION_MODE_{assigned_mode.name}",
        }
    )

    with pytest.warns(FutureWarning, match='"on_read" is deprecated') as caught:
        if use_handle:
            run = evaluation.run(execution_mode=execution_mode)
        else:
            run = client.run("eval-1", execution_mode=execution_mode)

    assert len(caught) == 1
    assert [method for method, _ in connect.calls] == [
        "get_evaluation",
        "create_evaluation_run",
    ]
    run_request = connect.calls[-1][1]
    assert isinstance(run_request, evaluation_pb.CreateEvaluationRunRequest)
    assert (
        run_request.execution_mode == evaluation_pb.EvaluationRunExecutionMode.ON_READ
    )
    assert json.loads(run_request.to_json())["executionMode"] == (
        "EVALUATION_RUN_EXECUTION_MODE_ON_READ"
    )
    assert run.execution_mode is assigned_mode


@pytest.mark.parametrize("execution_mode", ["unspecified", "eventually"])
def test_run_rejects_invalid_execution_mode(execution_mode: str) -> None:
    connect, _, evaluation = _create_run_client(
        _run_dict("EVALUATION_RUN_STATUS_PENDING")
    )

    with pytest.raises(ValueError, match="execution_mode"):
        evaluation.run(execution_mode=execution_mode)  # type: ignore[arg-type]

    assert [method for method, _request in connect.calls] == ["get_evaluation"]


def test_wait_raises_typed_error_for_failed_run() -> None:
    connect = _FakeConnectClient(
        {
            "get_evaluation_run": [
                _message(
                    evaluation_pb.GetEvaluationRunResponse,
                    {
                        "evaluationRun": _run_dict(
                            "EVALUATION_RUN_STATUS_FAILED",
                            error_message="scorer timed out",
                        )
                    },
                )
            ]
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    run = client.get_run("run-1")

    with pytest.raises(EvaluationRunFailedError, match="scorer timed out") as raised:
        run.wait()

    assert raised.value.run is run


def _evaluation_result_run(status: str) -> evaluation_pb.GetEvaluationRunResponse:
    run = _run_dict(f"EVALUATION_RUN_STATUS_{status}")
    if status not in {"PENDING", "FAILED", "CANCELED"}:
        run["sqlQueryId"] = "sql-query-1"
    return _message(evaluation_pb.GetEvaluationRunResponse, {"evaluationRun": run})


def _result_page(
    partition: int, *, rows: list[int] | None = None, complete: bool = False
) -> sql_pb.ReadSqlQueryResultsResponse:
    data = b""
    if rows:
        batch = pa.record_batch({"row_id": rows})
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, batch.schema) as writer:
            writer.write_batch(batch)
        data = sink.getvalue().to_pybytes()
    return sql_pb.ReadSqlQueryResultsResponse(
        progress=sql_pb.SqlQueryResultProgress(
            attempt_id="attempt-1",
            partitions=partition,
            completed=sql_pb.SqlQueryStreamCompleted() if complete else None,
        ),
        arrow_ipc=data,
        page_rows=len(rows or []),
        next_partition=partition,
    )


def _mock_result_poll_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds: float) -> None:
        clock.now += seconds

    monkeypatch.setattr(
        "chalkcompute._evaluation.time",
        SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep),
    )


def test_iter_result_batches_yields_live_pages_and_drains_after_sql_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_result_poll_clock(monkeypatch)
    connect = _FakeConnectClient(
        {
            "get_evaluation_run": [
                _evaluation_result_run(status)
                for status in (
                    "PENDING",
                    "RUNNING",
                    "RUNNING",
                    "FINALIZING",
                    "SUCCEEDED",
                )
            ],
            "read_sql_query_results": [
                ConnectRpcError(Code.NOT_FOUND, "results are not available yet"),
                _result_page(1, rows=[101, 102]),
                _result_page(1),
                _result_page(2, rows=[103], complete=True),
                _result_page(2, complete=True),
                _result_page(2, complete=True),
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    run = client.get_run("run-1")
    batches = run.iter_result_batches(batch_size=2)

    assert next(batches).to_pylist() == [{"row_id": 101}, {"row_id": 102}]
    assert [method for method, _ in connect.calls].count("get_evaluation_run") == 3
    assert [batch.to_pylist() for batch in batches] == [[{"row_id": 103}]]
    requests = [
        req for method, req in connect.calls if method == "read_sql_query_results"
    ]
    assert [(req.attempt_id, req.partition, req.row_offset) for req in requests] == [
        ("", 0, 0),
        ("", 0, 0),
        ("attempt-1", 1, 0),
        ("attempt-1", 1, 0),
        ("attempt-1", 2, 0),
        ("attempt-1", 2, 0),
    ]
    assert all(
        req.operation_id == "sql-query-1" and req.max_rows == 2 for req in requests
    )


@pytest.mark.parametrize("status", ["FAILED", "CANCELED"])
def test_iter_result_batches_reports_terminal_failure_after_live_rows(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    _mock_result_poll_clock(monkeypatch)
    connect = _FakeConnectClient(
        {
            "get_evaluation_run": [
                _evaluation_result_run(state)
                for state in ("PENDING", "RUNNING", status)
            ],
            "read_sql_query_results": [_result_page(1, rows=[101]), _result_page(1)],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    batches = client.get_run("run-1").iter_result_batches()

    assert next(batches).num_rows == 1
    with pytest.raises(EvaluationRunFailedError) as raised:
        next(batches)
    assert raised.value.run.status.value == status.lower()


def test_iter_result_batches_surfaces_sql_attempt_change() -> None:
    connect = _FakeConnectClient(
        {
            "get_evaluation_run": [
                _evaluation_result_run("RUNNING"),
                _evaluation_result_run("RUNNING"),
            ],
            "read_sql_query_results": [
                _result_page(1, rows=[101]),
                ConnectRpcError(Code.FAILED_PRECONDITION, "SQL execution retried"),
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    batches = client.get_run("run-1").iter_result_batches()

    assert next(batches).num_rows == 1
    with pytest.raises(EvaluationError, match="SQL execution retried"):
        next(batches)
    assert connect.calls[-1][1].attempt_id == "attempt-1"


def test_closing_result_iterator_does_not_cancel_the_run() -> None:
    connect = _FakeConnectClient(
        {
            "get_evaluation_run": [_evaluation_result_run("RUNNING")] * 2,
            "read_sql_query_results": [_result_page(1, rows=[101])],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    batches = client.get_run("run-1").iter_result_batches()

    assert next(batches).num_rows == 1
    batches.close()
    assert [method for method, _ in connect.calls] == [
        "get_evaluation_run",
        "get_evaluation_run",
        "read_sql_query_results",
    ]


def test_iter_result_batches_times_out_waiting_for_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_result_poll_clock(monkeypatch)
    connect = _FakeConnectClient(
        {"get_evaluation_run": [_evaluation_result_run("PENDING")] * 2}
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    with pytest.raises(TimeoutError, match="run-1"):
        next(client.get_run("run-1").iter_result_batches(timeout=0.5))
    assert [method for method, _ in connect.calls] == ["get_evaluation_run"] * 2


def test_get_maps_not_found_to_typed_error() -> None:
    connect = _FakeConnectClient(
        {"get_evaluation": [ConnectRpcError(Code.NOT_FOUND, "evaluation not found")]}
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    with pytest.raises(EvaluationNotFoundError, match="evaluation not found"):
        client.get("missing")


def test_list_evaluations_pages_and_honors_limit() -> None:
    second = _evaluation_dict()
    second["id"] = "eval-2"
    connect = _FakeConnectClient(
        {
            "list_evaluations": [
                _message(
                    evaluation_pb.ListEvaluationsResponse,
                    {
                        "evaluations": [_evaluation_dict()],
                        "nextCursor": "next-page",
                    },
                ),
                _message(
                    evaluation_pb.ListEvaluationsResponse,
                    {"evaluations": [second]},
                ),
            ]
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    evaluations = list(client.list(limit=2))

    assert [evaluation.id for evaluation in evaluations] == ["eval-1", "eval-2"]
    first_request = connect.calls[0][1]
    second_request = connect.calls[1][1]
    assert isinstance(first_request, evaluation_pb.ListEvaluationsRequest)
    assert isinstance(second_request, evaluation_pb.ListEvaluationsRequest)
    assert first_request.limit == 2 and not first_request.has_field("cursor")
    assert second_request.limit == 1 and second_request.cursor == "next-page"


def test_metadata_must_be_json_serializable() -> None:
    connect = _FakeConnectClient({})
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="JSON-serializable"):
        client.create(
            "Invalid metadata",
            dataset=DatasetRevisionRef("dataset-1", "revision-1"),
            task=_remote_function("fn-task-v2", name="task"),
            scorers=[_remote_function("fn-score-v2", name="score")],
            metadata={"bad": object()},
        )


def test_run_and_rescore_append_without_copying_the_definition() -> None:
    sql = {
        "id": "added-1",
        "spec": {"sqlExpression": {"name": "Exact", "expression": "output = expected"}},
    }
    judge = {"id": "added-2", "spec": {"function": {"functionVersionId": "fn-judge"}}}
    trial = {
        **_run_dict("EVALUATION_RUN_STATUS_SUCCEEDED", result=True),
        "addedScorers": [sql],
    }
    rescored = {**trial, "id": "run-2", "addedScorers": [sql, judge]}
    connect = _FakeConnectClient(
        {
            "get_evaluation": [
                _message(
                    evaluation_pb.GetEvaluationResponse,
                    {"evaluation": _evaluation_dict()},
                )
            ],
            "create_evaluation_run": [
                _message(
                    evaluation_pb.CreateEvaluationRunResponse, {"evaluationRun": trial}
                )
            ],
            "rescore_evaluation_run": [
                _message(
                    evaluation_pb.RescoreEvaluationRunResponse,
                    {"evaluationRun": rescored},
                ),
                _message(
                    evaluation_pb.RescoreEvaluationRunResponse,
                    {"evaluationRun": {**rescored, "id": "run-3"}},
                ),
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    evaluation = client.get("eval-1")
    run = evaluation.run(add_scorers=[SqlExpression("Exact", "output = expected")])
    assert run.added_scorers[0].sql_name == "Exact"
    second = run.rescore(
        add_scorers=[_remote_function("fn-judge", name="judge")],
        metadata={"why": "trial"},
    )
    assert second.evaluation_id == run.evaluation_id == evaluation.id
    assert second.added_scorers[0] == run.added_scorers[0]
    assert second.added_scorers[1].function_version_id == "fn-judge"
    assert second.rescore().added_scorers == second.added_scorers
    assert [method for method, _ in connect.calls] == [
        "get_evaluation",
        "create_evaluation_run",
        "rescore_evaluation_run",
        "rescore_evaluation_run",
    ]
    assert json.loads(connect.calls[1][1].to_json()) == {
        "evaluationId": "eval-1",
        "addScorers": [sql["spec"]],
    }
    assert json.loads(connect.calls[2][1].to_json()) == {
        "evaluationRunId": run.id,
        "addScorers": [judge["spec"]],
        "metadata": {"why": "trial"},
    }
    assert json.loads(connect.calls[3][1].to_json()) == {"evaluationRunId": second.id}


def test_add_scorers_rejects_empty_and_conflicting_requests_before_rpc() -> None:
    connect = _FakeConnectClient(
        {
            "get_evaluation_run": [
                _message(
                    evaluation_pb.GetEvaluationRunResponse,
                    {"evaluationRun": _run_dict("EVALUATION_RUN_STATUS_SUCCEEDED")},
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    run = client.get_run("run-1")
    new = [SqlExpression("Exact", "output = expected")]
    with pytest.raises(ValueError, match="at least one"):
        client.run("eval-1", add_scorers=[])
    with pytest.raises(ValueError, match="at least one"):
        run.rescore(add_scorers=[])
    with pytest.raises(ValueError, match="add_scorers"):
        run.rescore(add_scorers=new, scorers=new)
    with pytest.raises(ValueError, match="add_scorers"):
        run.rescore(add_scorers=new, evaluation="eval-1")
    with pytest.raises(ValueError, match="name applies only"):
        run.rescore(add_scorers=new, name="new")
    with pytest.raises(ValueError, match="add_scorers"):
        client.rescore("run-1", evaluation_id="eval-1", add_scorers=new)
    assert len(connect.calls) == 1


def test_add_scorers_reports_the_run_id_if_server_ignores_the_field() -> None:
    payload = {"evaluationRun": _run_dict("EVALUATION_RUN_STATUS_PENDING")}
    connect = _FakeConnectClient(
        {
            "create_evaluation_run": [
                _message(evaluation_pb.CreateEvaluationRunResponse, payload)
            ],
            "rescore_evaluation_run": [
                _message(evaluation_pb.RescoreEvaluationRunResponse, payload)
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    new = [SqlExpression("Exact", "output = expected")]
    with pytest.raises(EvaluationError, match="run-1.*add_scorers"):
        client.run("eval-1", add_scorers=new)
    with pytest.raises(EvaluationError, match="run-1.*add_scorers"):
        client.rescore("run-0", add_scorers=new)


def test_rescore_detects_loss_of_inherited_scorers() -> None:
    trial = {
        **_run_dict("EVALUATION_RUN_STATUS_SUCCEEDED"),
        "addedScorers": [
            {"id": "judge", "spec": {"function": {"functionVersionId": "judge-v1"}}}
        ],
    }
    connect = _FakeConnectClient(
        {
            "get_evaluation_run": [
                _message(
                    evaluation_pb.GetEvaluationRunResponse, {"evaluationRun": trial}
                )
            ],
            "rescore_evaluation_run": [
                _message(
                    evaluation_pb.RescoreEvaluationRunResponse,
                    {
                        "evaluationRun": {
                            **_run_dict("EVALUATION_RUN_STATUS_PENDING"),
                            "id": "run-2",
                        }
                    },
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    run = client.get_run("run-1")
    with pytest.raises(EvaluationError, match="run-2.*run-1"):
        run.rescore()


def test_rescore_with_new_scorers_creates_a_sibling_evaluation() -> None:
    rescored_evaluation = {
        **_evaluation_dict(),
        "id": "eval-2",
        "name": "Support quality (rescored)",
        "scorers": [
            {"id": "scorer-2", "spec": {"function": {"functionVersionId": "fn-new-v1"}}}
        ],
    }
    connect = _FakeConnectClient(
        {
            "get_evaluation_run": [
                _message(
                    evaluation_pb.GetEvaluationRunResponse,
                    {
                        "evaluationRun": _run_dict(
                            "EVALUATION_RUN_STATUS_SUCCEEDED", result=True
                        )
                    },
                )
            ],
            "get_evaluation": [
                _message(
                    evaluation_pb.GetEvaluationResponse,
                    {"evaluation": _evaluation_dict()},
                )
            ],
            "create_evaluation": [
                _message(
                    evaluation_pb.CreateEvaluationResponse,
                    {"evaluation": rescored_evaluation},
                )
            ],
            "rescore_evaluation_run": [
                _message(
                    evaluation_pb.RescoreEvaluationRunResponse,
                    {
                        "evaluationRun": {
                            **_run_dict("EVALUATION_RUN_STATUS_PENDING"),
                            "id": "run-2",
                            "evaluationId": "eval-2",
                        }
                    },
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    run = client.get_run("run-1")

    rescored = run.rescore(
        scorers=[_remote_function("fn-new-v1", name="new_score")],
        metadata={"why": "new scorer"},
    )

    assert rescored.id == "run-2"
    assert rescored.evaluation_id == "eval-2"
    assert [name for name, _ in connect.calls] == [
        "get_evaluation_run",
        "get_evaluation",
        "create_evaluation",
        "rescore_evaluation_run",
    ]
    create_request = connect.calls[2][1]
    # Same dataset revision, task and suite; only the scorers change.
    assert create_request.name == "Support quality (rescored)"
    assert create_request.dataset_id == "dataset-1"
    assert create_request.dataset_revision_id == "revision-1"
    assert create_request.task_function_version_id == "fn-task-v2"
    assert create_request.suite_id == "suite-1"
    assert [
        spec.implementation.value.function_version_id
        for spec in create_request.scorers
        if spec.implementation is not None
    ] == ["fn-new-v1"]
    rescore_request = connect.calls[3][1]
    assert rescore_request.evaluation_run_id == "run-1"
    assert rescore_request.evaluation_id == "eval-2"
    assert json.loads(rescore_request.metadata.to_json()) == {"why": "new scorer"}


def test_rescore_defaults_to_the_runs_own_evaluation() -> None:
    connect = _FakeConnectClient(
        {
            "rescore_evaluation_run": [
                _message(
                    evaluation_pb.RescoreEvaluationRunResponse,
                    {"evaluationRun": _run_dict("EVALUATION_RUN_STATUS_PENDING")},
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    client.rescore("run-1")

    request = connect.calls[0][1]
    assert request.evaluation_run_id == "run-1"
    assert "evaluationId" not in json.loads(request.to_json())


def test_evaluation_rescore_scores_another_run_into_itself() -> None:
    connect = _FakeConnectClient(
        {
            "get_evaluation": [
                _message(
                    evaluation_pb.GetEvaluationResponse,
                    {"evaluation": _evaluation_dict()},
                )
            ],
            "rescore_evaluation_run": [
                _message(
                    evaluation_pb.RescoreEvaluationRunResponse,
                    {"evaluationRun": _run_dict("EVALUATION_RUN_STATUS_PENDING")},
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    evaluation = client.get("eval-1")

    evaluation.rescore("run-0")

    request = connect.calls[1][1]
    assert request.evaluation_run_id == "run-0"
    assert request.evaluation_id == "eval-1"


def test_rescore_rejects_conflicting_arguments_without_rpc() -> None:
    connect = _FakeConnectClient(
        {
            "get_evaluation_run": [
                _message(
                    evaluation_pb.GetEvaluationRunResponse,
                    {"evaluationRun": _run_dict("EVALUATION_RUN_STATUS_SUCCEEDED")},
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]
    run = client.get_run("run-1")

    with pytest.raises(ValueError, match="only one of scorers or evaluation"):
        run.rescore(
            scorers=[_remote_function("fn-new-v1", name="new_score")],
            evaluation="eval-2",
        )
    with pytest.raises(ValueError, match="name applies only"):
        run.rescore(name="renamed")
    assert len(connect.calls) == 1


def test_rescore_raises_when_the_server_ignores_the_target_evaluation() -> None:
    connect = _FakeConnectClient(
        {
            "rescore_evaluation_run": [
                _message(
                    evaluation_pb.RescoreEvaluationRunResponse,
                    {"evaluationRun": _run_dict("EVALUATION_RUN_STATUS_PENDING")},
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=connect)  # type: ignore[arg-type]

    with pytest.raises(EvaluationError, match="does not support rescoring"):
        client.rescore("run-0", evaluation_id="eval-2")


def test_archive_evaluation_uses_attached_client_and_returns_archive_metadata() -> None:
    raw = _evaluation_dict()
    raw["archiveStatus"] = {
        "archivedAt": "2026-10-30T12:00:00Z",
        "archivedBy": "user-1",
    }
    transport = _FakeConnectClient(
        {
            "get_evaluation": [
                _message(
                    evaluation_pb.GetEvaluationResponse,
                    {"evaluation": _evaluation_dict()},
                )
            ],
            "archive_evaluation": [
                _message(evaluation_pb.ArchiveEvaluationResponse, {"evaluation": raw})
            ],
        }
    )
    client = EvaluationClient(connect_client=transport)
    original = client.get("eval-1")
    archived = original.archive()
    assert archived.id == original.id
    assert archived.archived_at is not None
    assert archived.archived_by == "user-1"
    assert original.archived_at is None
    assert archived._client is client
    assert transport.calls[-1][0] == "archive_evaluation"
    assert transport.calls[-1][1].evaluation_id == "eval-1"


def test_archive_run_uses_attached_client() -> None:
    transport = _FakeConnectClient(
        {
            "get_evaluation_run": [
                _message(
                    evaluation_pb.GetEvaluationRunResponse,
                    {"evaluationRun": _run_dict("EVALUATION_RUN_STATUS_RUNNING")},
                )
            ],
            "archive_evaluation_run": [
                evaluation_pb.ArchiveEvaluationRunResponse(evaluation_run_id="run-1")
            ],
        }
    )
    run = EvaluationClient(connect_client=transport).get_run("run-1")
    assert run.archive() is None
    assert run.status == EvaluationRunStatus.RUNNING
    assert transport.calls[-1][0] == "archive_evaluation_run"
    assert transport.calls[-1][1].evaluation_run_id == "run-1"


@pytest.mark.parametrize("method", ["archive", "archive_run"])
def test_archive_rejects_empty_ids(method: str) -> None:
    transport = _FakeConnectClient({})
    with pytest.raises(ValueError, match="is required"):
        getattr(EvaluationClient(connect_client=transport), method)("  ")
    assert transport.calls == []


@pytest.mark.parametrize(
    ("method", "rpc"),
    [("archive", "archive_evaluation"), ("archive_run", "archive_evaluation_run")],
)
def test_archive_translates_not_found(method: str, rpc: str) -> None:
    transport = _FakeConnectClient({rpc: [ConnectRpcError(Code.NOT_FOUND, "missing")]})
    with pytest.raises(EvaluationNotFoundError):
        getattr(EvaluationClient(connect_client=transport), method)("missing")


def test_archive_requires_evaluation_in_response() -> None:
    transport = _FakeConnectClient(
        {"archive_evaluation": [evaluation_pb.ArchiveEvaluationResponse()]}
    )
    with pytest.raises(EvaluationError, match="returned no evaluation"):
        EvaluationClient(connect_client=transport).archive("eval-1")


def test_archive_suite_returns_new_handle_and_archive_metadata() -> None:
    transport = _FakeConnectClient(
        {
            "create_evaluation_suite": [
                _message(
                    evaluation_pb.CreateEvaluationSuiteResponse,
                    {"suite": {"id": "suite-1", "name": "Release"}},
                )
            ],
            "archive_evaluation_suite": [
                _message(
                    evaluation_pb.ArchiveEvaluationSuiteResponse,
                    {
                        "suite": {
                            "id": "suite-1",
                            "name": "Release",
                            "archiveStatus": {
                                "archivedAt": "2026-11-05T12:00:00Z",
                                "archivedBy": "user-1",
                            },
                        }
                    },
                )
            ],
        }
    )
    client = EvaluationClient(connect_client=transport)
    original = client.create_suite("Release")
    archived = original.archive()
    assert archived.id == original.id
    assert archived.archived_at is not None
    assert archived.archived_by == "user-1"
    assert original.archived_at is None
    assert archived._client is client
    assert transport.calls[-1][0] == "archive_evaluation_suite"
    assert transport.calls[-1][1].suite_id == original.id


def test_archive_suite_validates_id_and_response() -> None:
    transport = _FakeConnectClient(
        {"archive_evaluation_suite": [evaluation_pb.ArchiveEvaluationSuiteResponse()]}
    )
    client = EvaluationClient(connect_client=transport)
    with pytest.raises(ValueError, match="suite_id"):
        client.archive_suite(" ")
    assert transport.calls == []
    with pytest.raises(EvaluationError, match="returned no suite"):
        client.archive_suite("suite-1")


def test_archive_suite_translates_not_found() -> None:
    transport = _FakeConnectClient(
        {"archive_evaluation_suite": [ConnectRpcError(Code.NOT_FOUND, "missing")]}
    )
    with pytest.raises(EvaluationNotFoundError):
        EvaluationClient(connect_client=transport).archive_suite("missing")


def test_online_evaluation_crud_pins_judge_and_uses_saved_revision(
    monkeypatch: pytest.MonkeyPatch, no_deploy: Any
) -> None:
    import chalkcompute as cc

    @dataclass
    class Grade:
        score: float

    judge = scorers.llm_judge(
        Grade, model="model", inputs=("input_value", "output_value")
    )
    assert isinstance(judge, RemoteFunction)
    judge._version_info = FunctionVersionInfo(
        id="judge-v2", function_name="grade", version=2, scaling_group_name="sg-grade"
    )
    predicate = "openinference_span_kind = 'LLM'"
    raw = {
        "id": "online-1",
        "environmentId": "env-1",
        "revision": "1",
        "spec": {
            "name": "Online quality",
            "scope": "EVALUATOR_SCOPE_SPAN",
            "predicate": {"sqlExpression": predicate},
            "sampleRate": 0.05,
            "enabled": True,
            "scorers": [
                {
                    "name": "grade",
                    "spec": {"function": {"functionVersionId": "judge-v2"}},
                }
            ],
            "metadata": {"owner": "ml"},
        },
    }
    updated_raw = {
        **raw,
        "revision": "2",
        "spec": {
            **raw["spec"],
            "enabled": False,
            "sampleRate": 1.0,
            "predicate": {"sqlExpression": ""},
        },
    }
    connect = _FakeConnectClient(
        {
            "create_online_evaluator": [
                _message(
                    evaluation_pb.CreateOnlineEvaluatorResponse,
                    {"onlineEvaluator": raw},
                )
            ],
            "get_online_evaluator": [
                _message(
                    evaluation_pb.GetOnlineEvaluatorResponse, {"onlineEvaluator": raw}
                ),
                _message(
                    evaluation_pb.GetOnlineEvaluatorResponse,
                    {"onlineEvaluator": updated_raw},
                ),
                ConnectRpcError(Code.NOT_FOUND, "online evaluator not found"),
            ],
            "update_online_evaluator": [
                _message(
                    evaluation_pb.UpdateOnlineEvaluatorResponse,
                    {"onlineEvaluator": updated_raw},
                ),
                ConnectRpcError(
                    Code.ABORTED, "online evaluator was updated concurrently"
                ),
                _message(
                    evaluation_pb.UpdateOnlineEvaluatorResponse,
                    {
                        "onlineEvaluator": {
                            **updated_raw,
                            "revision": "3",
                            "spec": {**updated_raw["spec"], "name": "Renamed"},
                        }
                    },
                ),
            ],
            "delete_online_evaluator": [
                evaluation_pb.DeleteOnlineEvaluatorResponse(
                    online_evaluator_id="online-1"
                )
            ],
        }
    )
    monkeypatch.setattr("chalkcompute._evaluation.ConnectClient", lambda **_: connect)

    created = cc.OnlineEvaluation.create(
        " Online quality ",
        predicate=f"  {predicate}  ",
        sample_rate=0.05,
        scorers=[judge],
    )
    assert not hasattr(created, "revision")
    create_request = connect.calls[-1][1]
    assert create_request.spec.sample_rate == 0.05
    assert create_request.spec.name == "Online quality"
    assert create_request.spec.scope is cc.EvaluatorScope.SPAN
    assert create_request.spec.predicate.sql_expression == predicate
    assert (
        create_request.spec.scorers[0].spec.implementation.value.function_version_id
        == "judge-v2"
    )

    saved = cc.OnlineEvaluation.from_id(created.id)
    assert saved.scope is cc.EvaluatorScope.SPAN
    assert saved.predicate == predicate
    assert saved.scorers == (
        cc.EvaluationScorer(id="grade", function_version_id="judge-v2"),
    )
    updated = saved.update(
        name=" Online quality ", enabled=False, predicate="  ", sample_rate=1.0
    )
    update_request = connect.calls[-1][1]
    assert update_request.spec.sample_rate == 1.0
    assert update_request.spec.name == "Online quality"
    assert update_request.expected_revision == 1
    assert update_request.spec.predicate.sql_expression == ""
    assert update_request.spec.enabled is False
    assert update_request.spec.metadata.to_json() == '{"owner":"ml"}'
    assert (
        update_request.spec.scorers[0].spec.implementation.value.function_version_id
        == "judge-v2"
    )
    assert saved.predicate == predicate
    with pytest.raises(EvaluationError, match="concurrently") as stale:
        saved.update(enabled=False)
    assert stale.value.status_code == 409
    assert connect.calls[-1][1].expected_revision == 1

    reread = saved.refresh()
    assert reread.predicate == ""
    assert reread.enabled is False
    assert reread.scorers == saved.scorers

    reread.update(name="Renamed")
    retry = connect.calls[-1][1]
    assert retry.expected_revision == 2
    assert retry.spec.name == "Renamed"
    assert retry.spec.enabled is False
    assert retry.spec.predicate.sql_expression == ""
    updated.delete()
    assert connect.calls[-1][1].online_evaluator_id == updated.id
    with pytest.raises(EvaluationNotFoundError) as missing:
        cc.OnlineEvaluation.from_id(updated.id)
    assert missing.value.status_code == 404


@pytest.mark.parametrize("lazy", [True, False])
def test_list_online_evaluations_paginates_with_enabled_filter(
    monkeypatch: pytest.MonkeyPatch,
    lazy: bool,
) -> None:
    import chalkcompute as cc

    def evaluator(evaluator_id: str) -> evaluation_pb.OnlineEvaluator:
        return evaluation_pb.OnlineEvaluator(
            id=evaluator_id,
            revision=1,
            spec=evaluation_pb.OnlineEvaluatorSpec(
                name="Span quality",
                scope=cc.EvaluatorScope.SPAN,
                enabled=False,
            ),
        )

    connect = _FakeConnectClient(
        {
            "list_online_evaluators": [
                evaluation_pb.ListOnlineEvaluatorsResponse(
                    online_evaluators=[evaluator("newer")], next_cursor="page-2"
                ),
                evaluation_pb.ListOnlineEvaluatorsResponse(
                    online_evaluators=[evaluator("older")], next_cursor="page-3"
                ),
            ],
        }
    )
    monkeypatch.setattr("chalkcompute._evaluation.ConnectClient", lambda **_: connect)

    if lazy:
        iterator = cc.OnlineEvaluation.filter_by(enabled=False).limit(2).iter()
        assert connect.calls == []
        assert next(iterator).id == "newer"
        assert len(connect.calls) == 1
        assert [evaluation.id for evaluation in iterator] == ["older"]
    else:
        evaluations = cc.OnlineEvaluation.list(enabled=False, limit=2)
        assert isinstance(evaluations, list)
        assert [evaluation.id for evaluation in evaluations] == ["newer", "older"]

    first, second = (request for _, request in connect.calls)
    assert first.limit == 2
    assert first.cursor == ""
    assert second.limit == 1
    assert second.cursor == "page-2"
    assert first.filters.to_json() == '{"enabled":false}'
    assert second.filters.to_json() == '{"enabled":false}'


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("name", None, TypeError),
        ("predicate", None, TypeError),
        ("sample_rate", None, TypeError),
        ("scorers", None, TypeError),
        ("enabled", None, TypeError),
        ("sample_rate", 0.0, ValueError),
        ("sample_rate", -0.01, ValueError),
        ("sample_rate", 1.01, ValueError),
        ("sample_rate", float("nan"), ValueError),
        ("sample_rate", float("inf"), ValueError),
        ("sample_rate", True, TypeError),
        ("sample_rate", "1", TypeError),
        ("enabled", 1, TypeError),
        ("name", "  ", ValueError),
        ("predicate", 1, TypeError),
        ("predicate", "é" * 2001, ValueError),
        ("scorers", [], ValueError),
        (
            "scorers",
            [SqlExpression("score", "1"), SqlExpression("score", "2")],
            ValueError,
        ),
    ],
)
def test_invalid_online_edits_fail_before_rpc(
    field: str, value: Any, error: type[Exception]
) -> None:
    raw = evaluation_pb.OnlineEvaluator(
        id="id", revision=1, spec=evaluation_pb.OnlineEvaluatorSpec(name="Quality")
    )
    connect = _FakeConnectClient(
        {
            "get_online_evaluator": [
                evaluation_pb.GetOnlineEvaluatorResponse(online_evaluator=raw)
            ]
        }
    )
    client = EvaluationClient(connect_client=connect)
    saved = client.get_online("id")
    create_args = {
        "name": "Quality",
        "scorers": [SqlExpression("quality", "1")],
        field: value,
    }
    expected = (
        r"^use enabled=False to disable scoring instead of sample_rate 0\.0$"
        if field == "sample_rate" and value == 0.0
        else field.rstrip("s")
    )
    with pytest.raises(error, match=expected):
        client.create_online(**create_args)
    with pytest.raises(error, match=expected):
        saved.update(**{field: value})
    assert len(connect.calls) == 1


def test_online_create_forwards_distinct_scorer_names_and_sql_predicate() -> None:
    names = ["A-b", "a_b", "é", *(f"score_{i}" for i in range(30))]
    predicate = "output_value = ';'"
    raw = evaluation_pb.OnlineEvaluator(
        id="id", spec=evaluation_pb.OnlineEvaluatorSpec()
    )
    connect = _FakeConnectClient(
        {
            "create_online_evaluator": [
                evaluation_pb.CreateOnlineEvaluatorResponse(online_evaluator=raw)
            ]
        }
    )
    EvaluationClient(connect_client=connect).create_online(
        "Quality",
        scorers=[SqlExpression(name, "1") for name in names],
        predicate=predicate,
    )
    spec = connect.calls[0][1].spec
    assert [scorer.name for scorer in spec.scorers] == names
    assert spec.predicate.sql_expression == predicate


def test_online_update_validates_retained_spec_fields() -> None:
    raw = evaluation_pb.OnlineEvaluator(
        id="id", spec=evaluation_pb.OnlineEvaluatorSpec(name="Quality", sample_rate=2.0)
    )
    connect = _FakeConnectClient(
        {
            "get_online_evaluator": [
                evaluation_pb.GetOnlineEvaluatorResponse(online_evaluator=raw)
            ]
        }
    )
    saved = EvaluationClient(connect_client=connect).get_online("id")
    with pytest.raises(ValueError, match="sample_rate"):
        saved.update(name="Renamed")
    assert saved.name == "Quality"
    assert [method for method, _ in connect.calls] == ["get_online_evaluator"]


@pytest.mark.parametrize("scope", list(evaluation_pb.EvaluatorScope))
def test_create_online_forwards_scope(scope: evaluation_pb.EvaluatorScope) -> None:
    raw = evaluation_pb.OnlineEvaluator(
        id="id", spec=evaluation_pb.OnlineEvaluatorSpec(scope=scope)
    )
    connect = _FakeConnectClient(
        {
            "create_online_evaluator": [
                evaluation_pb.CreateOnlineEvaluatorResponse(online_evaluator=raw)
            ]
        }
    )
    client = EvaluationClient(connect_client=connect)
    client.create_online(
        "Quality", scope=scope, scorers=[SqlExpression("quality", "1")]
    )
    assert connect.calls[0][1].spec.scope == scope


def test_online_lookup_and_iteration_validate_before_rpc() -> None:
    connect = _FakeConnectClient({})
    client = EvaluationClient(connect_client=connect)
    for operation in (client.get_online, client.delete_online):
        with pytest.raises(ValueError, match="evaluation_id"):
            operation("  ")
    for limit in (True, 1.5):
        with pytest.raises(TypeError, match="limit"):
            list(client.iter_online(limit=limit))
    with pytest.raises(ValueError, match="limit"):
        list(client.iter_online(limit=-1))
    with pytest.raises(TypeError, match="enabled"):
        list(client.iter_online(enabled="yes"))
    assert list(client.iter_online(limit=0)) == []
    assert connect.calls == []


def test_online_evaluation_lookup_is_reusable(monkeypatch: pytest.MonkeyPatch) -> None:
    import chalkcompute as cc

    rows = [
        evaluation_pb.OnlineEvaluator(
            id=str(i), spec=evaluation_pb.OnlineEvaluatorSpec()
        )
        for i in range(3)
    ]
    connect = _FakeConnectClient(
        {
            "list_online_evaluators": [
                evaluation_pb.ListOnlineEvaluatorsResponse(
                    online_evaluators=rows[:2], next_cursor="more"
                ),
                evaluation_pb.ListOnlineEvaluatorsResponse(online_evaluators=rows),
            ]
        }
    )
    supplied_client = object()

    def connect_for_client(*, chalk_client):
        assert chalk_client is supplied_client
        return connect

    monkeypatch.setattr("chalkcompute._evaluation.ConnectClient", connect_for_client)
    paused = cc.OnlineEvaluation.filter_by(enabled=False, chalk_client=supplied_client)
    assert list(paused.limit(0).iter()) == []
    assert connect.calls == []
    assert [row.id for row in paused.limit(2).iter()] == ["0", "1"]
    assert [row.id for row in paused.iter()] == ["0", "1", "2"]
    assert all(request.filters.enabled is False for _, request in connect.calls)

"""Versioned evaluation definitions and runs.

Evaluations bind a completed Chalk dataset revision to one deployed task
function version and one or more deployed scorer function versions.  Creating
an evaluation persists that immutable definition; :meth:`Evaluation.run`
queues a separate execution of it.

Online evaluations bind one or more scorers to incoming telemetry in a Chalk
environment.  An enabled evaluation scores a sample of spans that match its
predicate.  :meth:`OnlineEvaluation.update` returns the updated definition.

The task and scorers may be handles returned directly by
``@chalkcompute.function`` or references created with
``RemoteFunction.from_name`` / ``RemoteFunction.from_id``.  In either case,
decorated handles wait for their automatic background deployment when their
version is read. Evaluation creation never silently deploys an imperative,
undeployed ``RemoteFunction``.
"""

from __future__ import annotations

import builtins
import json
import math
import time
import warnings
from collections.abc import Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, Protocol

from connectrpc.code import Code
from connectrpc.errors import ConnectError as ConnectRpcError
from protobuf import Oneof
from protobuf.wkt import struct_pb

from chalkcompute._gen.chalk.arrow.v1 import arrow_pb
from chalkcompute._connect import ConnectClient
from chalkcompute._function import DeployedFunction, FunctionVersionInfo, RemoteFunction
from chalkcompute._gen.chalk.evaluation.v1 import service_connect as evaluation_connect
from chalkcompute._gen.chalk.evaluation.v1 import service_pb as evaluation_pb
from chalkcompute._gen.chalk.evaluation.v1.service_pb import EvaluatorScope
from chalkcompute._gen.chalk.protosql.v1 import sql_service_connect, sql_service_pb
from chalkcompute._tracing import _instrumented

if TYPE_CHECKING:
    import pyarrow as pa


class EvaluationError(Exception):
    """Base exception for evaluation SDK operations."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class EvaluationNotFoundError(EvaluationError):
    """Raised when an evaluation or evaluation run does not exist."""


def _scorer_result_pyarrow_type() -> Any:
    import pyarrow as pa

    return pa.struct(
        [
            pa.field("score", pa.float64(), nullable=False),
            pa.field("metadata", pa.large_utf8(), nullable=True),
        ]
    )


@dataclass(frozen=True)
class EvaluationScorerResult:
    """The score and optional row-level metadata returned by a scorer function.

    Annotating a ``@chalkcompute.function`` with this return type installs its
    Arrow struct contract automatically. Scorer functions must return an
    ``EvaluationScorerResult`` instance rather than an untyped dictionary.
    """

    score: float
    """Normalized score in the inclusive range ``[0, 1]``."""

    metadata: Mapping[str, Any] | None = None
    """Optional JSON-serializable metadata retained with the scored row."""

    __chalk_arrow_type__ = arrow_pb.ArrowType(
        arrow_type_enum=Oneof(
            "struct",
            arrow_pb.Struct(
                sub_field_types=[
                    arrow_pb.Field(
                        name="score",
                        arrow_type=arrow_pb.ArrowType(
                            arrow_type_enum=Oneof("float64", arrow_pb.EmptyMessage())
                        ),
                        nullable=False,
                    ),
                    arrow_pb.Field(
                        name="metadata",
                        arrow_type=arrow_pb.ArrowType(
                            arrow_type_enum=Oneof("large_utf8", arrow_pb.EmptyMessage())
                        ),
                        nullable=True,
                    ),
                ],
            ),
        )
    )
    __chalk_pyarrow_type__ = staticmethod(_scorer_result_pyarrow_type)

    def __post_init__(self) -> None:
        if isinstance(self.score, bool):
            raise TypeError("score must be a number")
        try:
            score = float(self.score)
        except (TypeError, ValueError) as exc:
            raise TypeError("score must be a number") from exc
        if not math.isfinite(score):
            raise ValueError("score must be finite")
        if not 0 <= score <= 1:
            raise ValueError("score must be between 0 and 1")
        object.__setattr__(self, "score", score)

        if self.metadata is not None:
            metadata = _metadata_dict(self.metadata)
            try:
                json.dumps(metadata, allow_nan=False)
            except ValueError as exc:
                raise TypeError("metadata must be JSON-serializable") from exc
            object.__setattr__(self, "metadata", metadata)

    def __chalk_serialize__(self) -> Any:
        """Encode this result as the Arrow struct registered in the catalog."""
        import pyarrow as pa

        metadata = None
        if self.metadata is not None:
            metadata = json.dumps(
                self.metadata,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        return pa.scalar(
            {"score": self.score, "metadata": metadata},
            type=_scorer_result_pyarrow_type(),
        )

    @classmethod
    def __chalk_deserialize__(cls, value: Any) -> EvaluationScorerResult:
        """Decode an Arrow scorer-result struct returned by Chalk Compute."""
        raw = value.as_py()
        metadata = raw.get("metadata")
        return cls(
            score=raw["score"],
            metadata=None if metadata is None else json.loads(metadata),
        )


class DatasetRevisionLike(Protocol):
    """Structural type accepted for ChalkPy dataset revisions."""

    @property
    def dataset_id(self) -> object:
        """Dataset identifier exposed by the revision handle."""
        ...

    @property
    def revision_id(self) -> object:
        """Revision identifier exposed by the revision handle."""
        ...


class DatasetNameLike(Protocol):
    """Structural type accepted for references to the latest dataset revision."""

    @property
    def dataset_name(self) -> object:
        """Dataset name whose latest revision should be resolved."""
        ...


@dataclass(frozen=True)
class DatasetRevisionRef:
    """A reference to a specific revision or a dataset's latest revision."""

    dataset_id: str | None = None
    """Dataset identifier. Must be paired with ``revision_id``."""

    revision_id: str | None = None
    """Completed dataset revision identifier. Must be paired with ``dataset_id``."""

    dataset_name: str | None = None
    """Dataset whose latest revision should be resolved when reading or evaluating."""

    def __post_init__(self) -> None:
        dataset_id = self.dataset_id.strip() if self.dataset_id is not None else None
        revision_id = self.revision_id.strip() if self.revision_id is not None else None
        dataset_name = (
            self.dataset_name.strip() if self.dataset_name is not None else None
        )
        if dataset_name is not None:
            if not dataset_name:
                raise ValueError("dataset_name is required")
            if dataset_id is not None or revision_id is not None:
                raise ValueError(
                    "pass either dataset_name or dataset_id and revision_id, not both"
                )
            object.__setattr__(self, "dataset_name", dataset_name)
            return
        if not dataset_id:
            raise ValueError("dataset_id is required")
        if not revision_id:
            raise ValueError("revision_id is required")
        object.__setattr__(self, "dataset_id", dataset_id)
        object.__setattr__(self, "revision_id", revision_id)


# The server's own bound on a scorer expression; mirrored so an oversized
# expression fails here rather than after a round trip.
_MAX_SQL_EXPRESSION_LENGTH = 4000


@dataclass(frozen=True)
class SqlExpression:
    """A scorer whose score is a Chalk SQL expression, evaluated in the run's query.

    The expression is a select item over the evaluation's own columns: every
    dataset column by name, plus ``output``, the task's result for the row. It
    must yield a number, and unlike a function scorer it deploys nothing and
    carries no metadata.
    """

    name: str
    expression: str

    def __post_init__(self) -> None:
        name = self.name.strip()
        if not name:
            raise ValueError("SqlExpression: name is required")
        if not any(character.isalnum() for character in name):
            raise ValueError(
                f"SqlExpression: name must contain a letter or digit, not {self.name!r}"
            )
        expression = self.expression.strip()
        if not expression:
            raise ValueError("SqlExpression: expression is required")
        if len(expression) > _MAX_SQL_EXPRESSION_LENGTH:
            raise ValueError(
                f"SqlExpression: expression is longer than "
                f"{_MAX_SQL_EXPRESSION_LENGTH} characters"
            )
        if ";" in expression:
            raise ValueError(
                "SqlExpression: expression is one select item, so it may not contain ';'"
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "expression", expression)


@dataclass(frozen=True)
class EvaluationScorer:
    """A versioned scorer attached to an evaluation."""

    id: str
    """Evaluation-local scorer identifier."""

    function_version_id: str | None = None
    """Remote function version backing the scorer, when function-backed."""

    builtin_id: str | None = None
    """Immutable built-in scorer identifier, when built-in."""

    sql_name: str | None = None
    """Scorer name, when the scorer is a Chalk SQL expression."""

    sql_expression: str | None = None
    """The Chalk SQL expression, when the scorer is one."""


class EvaluationRunStatus(str, Enum):
    """Lifecycle state of an evaluation run."""

    UNSPECIFIED = "unspecified"
    PENDING = "pending"
    RUNNING = "running"
    FINALIZING = "finalizing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELED = "canceled"


class EvaluationRunExecutionMode(str, Enum):
    """How the server drives a run's SQL query and score summary to completion."""

    UNSPECIFIED = "unspecified"
    ON_READ = "on_read"
    """An on-read run advances when it is read. Deprecated as a run input."""
    WORKFLOW = "workflow"
    """A workflow on the environment's workflow orchestrator watches the run's SQL
    job and computes its summary. Requires the environment to have a workflow
    orchestrator."""


_TERMINAL_RUN_STATUSES = frozenset(
    {
        EvaluationRunStatus.SUCCEEDED,
        EvaluationRunStatus.FAILED,
        EvaluationRunStatus.CANCELED,
    }
)


@dataclass
class EvaluationSuite:
    """A named collection of evaluations and their runs."""

    id: str
    name: str
    team_id: str | None = None
    environment_id: str | None = None
    created_by: str | None = None
    created_at: datetime | None = None
    _client: EvaluationClient | None = field(default=None, repr=False, compare=False)

    archived_at: datetime | None = None
    archived_by: str | None = None

    def archive(self) -> EvaluationSuite:
        """Hide this suite and its evaluations and runs, preserving datasets."""
        return self._require_client().archive_suite(self.id)

    @classmethod
    def create(cls, name: str, *, chalk_client: Any | None = None) -> EvaluationSuite:
        """Create an evaluation suite in the active environment."""
        return EvaluationClient(chalk_client=chalk_client).create_suite(name)

    @classmethod
    def list_all(cls, *, chalk_client: Any | None = None) -> list[EvaluationSuite]:
        """List the evaluation suites in the active environment."""
        return EvaluationClient(chalk_client=chalk_client).list_suites()

    def evaluations(self, *, limit: int | None = None) -> Iterator[Evaluation]:
        """Iterate the evaluations in this suite, newest first."""
        return self._require_client().list(suite_id=self.id, limit=limit)

    def runs(self, *, limit: int | None = None) -> Iterator[EvaluationRun]:
        """Iterate the evaluation runs in this suite, newest first."""
        return self._require_client().list_runs(suite_id=self.id, limit=limit)

    def _require_client(self) -> EvaluationClient:
        if self._client is None:
            raise EvaluationError(
                "EvaluationSuite has no attached client. Fetch or create it through "
                "EvaluationClient."
            )
        return self._client


@dataclass
class Evaluation:
    """A persisted, immutable evaluation definition."""

    id: str
    name: str
    dataset: DatasetRevisionRef
    task_function_version_id: str
    scorers: tuple[EvaluationScorer, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    team_id: str | None = None
    environment_id: str | None = None
    created_by: str | None = None
    created_at: datetime | None = None
    suite_id: str | None = None
    _client: EvaluationClient | None = field(default=None, repr=False, compare=False)
    archived_at: datetime | None = None
    archived_by: str | None = None

    @property
    def dataset_id(self) -> str:
        """Dataset identifier pinned by this evaluation."""
        if self.dataset.dataset_id is None:
            raise EvaluationError("evaluation response did not include a dataset_id")
        return self.dataset.dataset_id

    @property
    def dataset_revision_id(self) -> str:
        """Dataset revision identifier pinned by this evaluation."""
        if self.dataset.revision_id is None:
            raise EvaluationError(
                "evaluation response did not include a dataset_revision_id"
            )
        return self.dataset.revision_id

    @classmethod
    def create(
        cls,
        name: str,
        *,
        dataset: DatasetRevisionRef | DatasetRevisionLike | DatasetNameLike,
        task: DeployedFunction,
        scorers: Sequence[DeployedFunction | SqlExpression],
        metadata: Mapping[str, Any] | None = None,
        suite_id: str | None = None,
        chalk_client: Any | None = None,
    ) -> Evaluation:
        """Create an evaluation from deployed function handles.

        ``task`` and every function scorer must already be deployed. Handles
        returned by ``@chalkcompute.function`` meet this requirement because
        resolving their version waits for the decorator's background deployment.
        A :class:`SqlExpression` deploys nothing and is sent as its expression.
        """
        return EvaluationClient(chalk_client=chalk_client).create(
            name,
            dataset=dataset,
            task=task,
            scorers=scorers,
            metadata=metadata,
            suite_id=suite_id,
        )

    @classmethod
    def from_id(
        cls, evaluation_id: str, *, chalk_client: Any | None = None
    ) -> Evaluation:
        """Attach to an existing evaluation by identifier."""
        return EvaluationClient(chalk_client=chalk_client).get(evaluation_id)

    def archive(self) -> Evaluation:
        """Archive this definition and return its updated representation.

        Hides the evaluation and its runs from lists without deleting datasets
        or canceling running work. The existing handle is not mutated.
        """
        return self._require_client().archive(self.id)

    def refresh(self) -> Evaluation:
        """Return the latest server representation of this evaluation."""
        return self._require_client().get(self.id)

    def run(
        self,
        *,
        add_scorers: Sequence[DeployedFunction | SqlExpression] | None = None,
        metadata: Mapping[str, Any] | None = None,
        execution_mode: EvaluationRunExecutionMode
        | Literal["on_read", "workflow"]
        | None = None,
    ) -> EvaluationRun:
        """Queue a run of this evaluation and return its handle.

        ``add_scorers`` appends deployed functions or SQL expressions for this
        run only. Later runs still use the evaluation's original scorers.

        ``execution_mode`` selects how the server drives the run to completion.
        When it is omitted, the server uses ``"workflow"`` if the environment
        can reach a workflow orchestrator, and ``"on_read"`` otherwise.
        Explicit ``"on_read"`` is deprecated. Omit ``execution_mode`` to let
        the server choose. The returned run reports the mode it was assigned.
        """
        return self._require_client().run(
            self.id,
            add_scorers=add_scorers,
            metadata=metadata,
            execution_mode=execution_mode,
        )

    def runs(self, *, limit: int | None = None) -> Iterator[EvaluationRun]:
        """Iterate this evaluation's runs, newest first."""
        return self._require_client().list_runs(evaluation_id=self.id, limit=limit)

    def rescore(
        self,
        run: EvaluationRun | str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> EvaluationRun:
        """Rescore a finished run under this evaluation.

        Both evaluations must use the same dataset revision. Chalk reuses the
        saved outputs when the run used this task. A different task or an
        experiment that substituted another model causes the task to run again.
        """
        run_id = run.id if isinstance(run, EvaluationRun) else run
        return self._require_client().rescore(
            run_id, evaluation_id=self.id, metadata=metadata
        )

    def _require_client(self) -> EvaluationClient:
        if self._client is None:
            raise EvaluationError(
                "Evaluation has no attached client. Fetch or create it through "
                "EvaluationClient."
            )
        return self._client


class _IgnoreUpdate:
    """Distinguishes an omitted field from an explicitly supplied None."""

    __slots__ = ()


_IGNORE_UPDATE = _IgnoreUpdate()


def _validate_online_lookup(enabled: bool | None, limit: int | None) -> None:
    if enabled is not None and not isinstance(enabled, bool):
        raise TypeError("enabled must be a bool or None")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int)):
        raise TypeError("limit must be an integer or None")
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0 or None")


@dataclass(frozen=True, kw_only=True)
class OnlineEvaluationLookup:
    """Reusable lookup for online evaluations. Pages are fetched during iteration."""

    _enabled: bool | None = None
    _limit: int | None = None
    _chalk_client: Any | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        _validate_online_lookup(self._enabled, self._limit)

    def filter_by(self, *, enabled: bool | None) -> OnlineEvaluationLookup:
        """Return a lookup with the specified enabled-state filter.

        Args:
            enabled: True for enabled evaluations, False for paused ones, or None for both.
        """
        return replace(self, _enabled=enabled)

    def limit(self, count: int | None) -> OnlineEvaluationLookup:
        """Return a lookup with a new total limit across all pages.

        Args:
            count: Maximum number of matches. Zero yields none and None removes the limit.
        """
        return replace(self, _limit=count)

    def iter(self) -> Iterator[OnlineEvaluation]:
        """Yield matching evaluations newest first, fetching pages as needed."""
        if self._limit == 0:
            return
        yield from EvaluationClient(chalk_client=self._chalk_client).iter_online(
            enabled=self._enabled, limit=self._limit
        )


@dataclass(frozen=True)
class OnlineEvaluation:
    """A handle to a saved online evaluation. An enabled evaluation scores a sample of spans from environment telemetry that match its predicate.."""

    id: str
    """Identifier of the saved evaluation."""

    _revision: int = field(repr=False)
    environment_id: str
    """Identifier of the environment that owns this evaluation."""

    _spec: evaluation_pb.OnlineEvaluatorSpec = field(repr=False)
    _client: EvaluationClient = field(repr=False, compare=False)

    @property
    def name(self) -> str:
        """Display name of the saved evaluation."""
        return self._spec.name

    @property
    def scope(self) -> EvaluatorScope:
        """Unit of telemetry that the scorers evaluate."""
        return self._spec.scope

    @property
    def predicate(self) -> str:
        """Chalk SQL condition selecting spans. An empty string matches all spans."""
        predicate = self._spec.predicate
        return "" if predicate is None else predicate.sql_expression

    @property
    def sample_rate(self) -> float:
        """Fraction of matching spans selected for scoring, in (0.0, 1.0]. A rate of 1.0 selects every match."""
        return self._spec.sample_rate

    @property
    def scorers(self) -> tuple[EvaluationScorer, ...]:
        """Scorers configured for this evaluation."""
        return tuple(_scorer_from_proto(scorer) for scorer in self._spec.scorers)

    @property
    def enabled(self) -> bool:
        """Whether the evaluation is enabled for sampling."""
        return self._spec.enabled

    @classmethod
    def create(
        cls,
        name: str,
        *,
        scope: EvaluatorScope = EvaluatorScope.SPAN,
        predicate: str = "",
        sample_rate: float = 1.0,
        scorers: Sequence[DeployedFunction | SqlExpression],
        enabled: bool = True,
        chalk_client: Any | None = None,
    ) -> OnlineEvaluation:
        """Save a definition over the active environment's ingested telemetry.

        Args:
            name: Nonempty display name for the evaluation.
            scope: Telemetry unit to score. UNSPECIFIED defaults to SPAN.
            predicate: Chalk SQL condition over telemetry columns. An empty string matches all spans.
            sample_rate: Fraction of matching spans to sample, in (0.0, 1.0].
                A rate of 1.0 selects every match.
            scorers: Uniquely named deployed functions or Chalk SQL expressions used to score
                matching spans.
            enabled: Whether to enable sampling for this evaluation.
            chalk_client: Chalk client to use. Defaults to the active client.

        Returns:
            A handle to the saved evaluation.
        """
        return EvaluationClient(chalk_client=chalk_client).create_online(
            name,
            scope=scope,
            predicate=predicate,
            sample_rate=sample_rate,
            scorers=scorers,
            enabled=enabled,
        )

    @classmethod
    def from_id(
        cls, evaluation_id: str, *, chalk_client: Any | None = None
    ) -> OnlineEvaluation:
        """Fetch the latest saved definition of an online evaluation by identifier.

        Args:
            evaluation_id: Nonempty identifier of the saved online evaluation.
            chalk_client: Chalk client to use. Defaults to the active client.

        Returns:
            A handle to the latest saved definition.

        Raises:
            EvaluationNotFoundError: The evaluation does not exist in this environment.
        """
        return EvaluationClient(chalk_client=chalk_client).get_online(evaluation_id)

    @classmethod
    def filter_by(
        cls, *, enabled: bool | None, chalk_client: Any | None = None
    ) -> OnlineEvaluationLookup:
        """Build a lookup filtered by enabled state.

        Args:
            enabled: True for enabled evaluations, False for paused ones, or None for both.
            chalk_client: Chalk client to use. Defaults to the active client.
        """
        return OnlineEvaluationLookup(_enabled=enabled, _chalk_client=chalk_client)

    @classmethod
    def limit(
        cls, count: int | None, *, chalk_client: Any | None = None
    ) -> OnlineEvaluationLookup:
        """Build a lookup with a total limit across all pages.

        Args:
            count: Maximum number of matches. Zero yields none and None includes all matches.
            chalk_client: Chalk client to use. Defaults to the active client.
        """
        return OnlineEvaluationLookup(_limit=count, _chalk_client=chalk_client)

    @classmethod
    def iter(cls, *, chalk_client: Any | None = None) -> Iterator[OnlineEvaluation]:
        """Yield all online evaluations newest first, fetching pages as needed.

        Args:
            chalk_client: Chalk client to use. Defaults to the active client.
        """
        return OnlineEvaluationLookup(_chalk_client=chalk_client).iter()

    @classmethod
    def list(
        cls,
        *,
        enabled: bool | None = None,
        limit: int | None = None,
        chalk_client: Any | None = None,
    ) -> builtins.list[OnlineEvaluation]:
        """Collect matching online evaluations into a list.

        Args:
            enabled: True for enabled evaluations, False for paused ones, or None for both.
            limit: Maximum total across pages. Zero returns no matches and None includes all matches.
            chalk_client: Chalk client to use. Defaults to the active client.

        Returns:
            Matching evaluation handles in a list, newest first.
        """
        lookup = OnlineEvaluationLookup(
            _enabled=enabled, _limit=limit, _chalk_client=chalk_client
        )
        return list(lookup.iter())

    def refresh(self) -> OnlineEvaluation:
        """Return a new handle containing the latest saved state."""
        return self._client.get_online(self.id)

    def update(
        self,
        *,
        name: str | _IgnoreUpdate = _IGNORE_UPDATE,
        predicate: str | _IgnoreUpdate = _IGNORE_UPDATE,
        sample_rate: float | _IgnoreUpdate = _IGNORE_UPDATE,
        scorers: Sequence[DeployedFunction | SqlExpression]
        | _IgnoreUpdate = _IGNORE_UPDATE,
        enabled: bool | _IgnoreUpdate = _IGNORE_UPDATE,
    ) -> OnlineEvaluation:
        """Save changes and return an updated handle.

        Omit a field to keep its saved value.

        Args:
            name: New nonempty display name.
            predicate: Replacement Chalk SQL condition. An empty string clears the filter.
            sample_rate: Replacement sampling fraction in (0.0, 1.0]. A rate of 1.0 selects every match.
            scorers: Replacement set of uniquely named deployed functions or Chalk SQL expressions.
            enabled: True to resume sampling or False to pause it.

        Returns:
            A new handle containing the saved changes.

        Raises:
            EvaluationError: A stale update conflicts with a newer edit (status 409).
                Call :meth:`refresh`, review the latest state, and retry on the returned handle.
        """
        spec = evaluation_pb.OnlineEvaluatorSpec.from_binary(self._spec.to_binary())
        if not isinstance(name, _IgnoreUpdate):
            spec.name = name.strip() if isinstance(name, str) else name
        if not isinstance(predicate, _IgnoreUpdate):
            if spec.predicate is None:
                spec.predicate = evaluation_pb.OnlineEvaluatorPredicate()
            spec.predicate.sql_expression = (
                predicate.strip() if isinstance(predicate, str) else predicate
            )
        if not isinstance(sample_rate, _IgnoreUpdate):
            spec.sample_rate = sample_rate
        if not isinstance(enabled, _IgnoreUpdate):
            spec.enabled = enabled
        if not isinstance(scorers, _IgnoreUpdate):
            spec.scorers = _online_scorers_to_proto(scorers)
        _validate_online_evaluator_spec(spec)
        return self._client._update_online(self.id, self._revision, spec)

    def delete(self) -> None:
        """Delete this online evaluation."""
        self._client.delete_online(self.id)


@dataclass
class EvaluationRun:
    """A queued or completed execution of an evaluation."""

    id: str
    evaluation_id: str
    status: EvaluationRunStatus
    metadata: dict[str, Any] = field(default_factory=dict)
    team_id: str | None = None
    environment_id: str | None = None
    created_by: str | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    result_dataset_id: str | None = None
    result_dataset_revision_id: str | None = None
    error_message: str | None = None
    execution_mode: EvaluationRunExecutionMode = EvaluationRunExecutionMode.UNSPECIFIED
    """How the server drives this run to completion."""
    _client: EvaluationClient | None = field(default=None, repr=False, compare=False)
    _sql_query_id: str | None = field(default=None, repr=False, compare=False)
    added_scorers: tuple[EvaluationScorer, ...] = ()
    """Scorers beyond the evaluation defaults, including inherited additions."""

    @property
    def is_terminal(self) -> bool:
        """Whether this run has reached a terminal state."""
        return self.status in _TERMINAL_RUN_STATUSES

    @property
    def result_dataset(self) -> DatasetRevisionRef | None:
        """Result dataset revision produced by a successful run, if available."""
        if self.result_dataset_id and self.result_dataset_revision_id:
            return DatasetRevisionRef(
                dataset_id=self.result_dataset_id,
                revision_id=self.result_dataset_revision_id,
            )
        return None

    @classmethod
    def from_id(
        cls, evaluation_run_id: str, *, chalk_client: Any | None = None
    ) -> EvaluationRun:
        """Attach to an existing evaluation run by identifier."""
        return EvaluationClient(chalk_client=chalk_client).get_run(evaluation_run_id)

    def archive(self) -> None:
        """Hide this run from lists and clear its baseline flag.

        Does not cancel execution or delete the result dataset.
        """
        self._require_client().archive_run(self.id)

    def refresh(self) -> EvaluationRun:
        """Return the latest server representation of this run."""
        return self._require_client().get_run(self.id)

    def wait(
        self,
        *,
        timeout: float | None = 600.0,
        poll_interval: float = 2.0,
        raise_on_failure: bool = True,
    ) -> EvaluationRun:
        """Wait for this run to finish and return its final representation.

        Parameters
        ----------
        timeout
            Maximum seconds to wait. ``None`` waits indefinitely.
        poll_interval
            Seconds between status polls.
        raise_on_failure
            Raise :class:`EvaluationRunFailedError` for failed or canceled
            runs.  Set to ``False`` to inspect the terminal handle directly.
        """
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be >= 0 or None")
        if poll_interval < 0:
            raise ValueError("poll_interval must be >= 0")

        deadline = None if timeout is None else time.monotonic() + timeout
        current = self
        while not current.is_terminal:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Evaluation run {self.id!r} did not finish within {timeout}s"
                    )
                time.sleep(min(poll_interval, remaining))
            else:
                time.sleep(poll_interval)
            current = current.refresh()

        if raise_on_failure and current.status in {
            EvaluationRunStatus.FAILED,
            EvaluationRunStatus.CANCELED,
        }:
            raise EvaluationRunFailedError(current)
        return current

    def iter_result_batches(
        self,
        *,
        batch_size: int = 200,
        poll_interval: float = 2.0,
        timeout: float | None = 600.0,
    ) -> Generator[pa.RecordBatch, None, None]:
        """Yield committed result rows as PyArrow record batches, including during the run.

        Install the ``chalkcompute[sql]`` extra to use this method. Each batch has
        at most ``batch_size`` rows (1–8192). The iterator polls every
        ``poll_interval`` seconds when waiting for more rows or for the run to
        finish. ``timeout`` is the iteration deadline in seconds, or ``None``
        to wait indefinitely. Closing the iterator leaves the run active.

        Rows are provisional until the run succeeds. A failed or canceled run
        raises :class:`EvaluationRunFailedError`. If SQL retries, the old cursor
        is invalidated and the iterator raises :class:`EvaluationError`; discard
        the previously yielded rows before reading from the new attempt.
        """
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or not 1 <= batch_size <= 8192
        ):
            raise ValueError("batch_size must be an integer between 1 and 8192")
        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("poll_interval must be positive and finite")
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be positive and finite or None")

        import pyarrow as pa

        client = self._require_client()
        deadline = None if timeout is None else time.monotonic() + timeout

        def time_remaining() -> float:
            remaining = math.inf if deadline is None else deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out reading results for evaluation run {self.id!r}"
                )
            return remaining

        current: EvaluationRun | None = None
        next_refresh = 0.0
        operation_id = ""
        attempt_id = ""
        cursor = (0, 0)
        while True:
            if current is None or (
                not current.is_terminal and time.monotonic() >= next_refresh
            ):
                current = client._get_run(self.id, timeout=min(time_remaining(), 30.0))
                next_refresh = time.monotonic() + poll_interval
                if current.status in {
                    EvaluationRunStatus.FAILED,
                    EvaluationRunStatus.CANCELED,
                }:
                    raise EvaluationRunFailedError(current)

            page = None
            query_id = current._sql_query_id
            if query_id:
                if attempt_id and operation_id != query_id:
                    raise EvaluationError(
                        "The evaluation SQL query changed. Discard the previous query's rows."
                    )
                operation_id = query_id
                page = client._read_result_page(
                    sql_service_pb.ReadSqlQueryResultsRequest(
                        operation_id=operation_id,
                        attempt_id=attempt_id,
                        partition=cursor[0],
                        row_offset=cursor[1],
                        max_rows=batch_size,
                    ),
                    timeout=min(time_remaining(), 30.0),
                )
            if page is None:
                if current.is_terminal:
                    raise EvaluationError(
                        f"No SQL results are available for evaluation run {self.id!r}"
                    )
            else:
                progress = page.progress
                if progress is None or not progress.attempt_id:
                    raise EvaluationError("SQL result page is missing attempt progress")
                if attempt_id and attempt_id != progress.attempt_id:
                    raise EvaluationError(
                        "Evaluation SQL retried. Discard the previous attempt's rows."
                    )
                attempt_id = progress.attempt_id
                completed = progress.completed
                if completed is not None and completed.errors:
                    if current.is_terminal:
                        raise EvaluationError(
                            "The evaluation SQL result contains execution errors"
                        )
                else:
                    next_cursor = (page.next_partition, page.next_row_offset)
                    if next_cursor > cursor:
                        cursor = next_cursor
                        if page.page_rows:
                            with pa.ipc.open_stream(page.arrow_ipc) as reader:
                                yield from reader
                        continue
                    if (
                        next_cursor != cursor
                        or page.page_rows
                        or cursor[0] < progress.partitions
                    ):
                        raise EvaluationError("SQL result cursor did not advance")
                    if completed is not None and current.is_terminal:
                        return

            time.sleep(min(poll_interval, time_remaining()))

    def rescore(
        self,
        *,
        add_scorers: Sequence[DeployedFunction | SqlExpression] | None = None,
        scorers: Sequence[DeployedFunction | SqlExpression] | None = None,
        evaluation: Evaluation | str | None = None,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> EvaluationRun:
        """Queue a new run that reuses saved outputs and compatible scores.

        By default, keep this run's evaluation and all its scorers. Pass
        ``add_scorers`` to append scorers to the new run under the same
        evaluation. For example, ``run.rescore(add_scorers=[judge]).wait()``.

        Pass ``scorers`` to create a new evaluation with a complete
        replacement scorer list, the same
        dataset revision, task and suite, and ``name`` (default:
        ``"<evaluation name> (rescored)"``). Alternatively, pass ``evaluation``
        to use the defaults of an existing evaluation on the same dataset revision.
        ``metadata`` belongs to the new run.

        Chalk reruns the task if the target task differs or the source run
        used an experiment model instead. It calls new or changed scorers
        and retries failed rows of reusable function scorers. Call ``wait()``
        on the returned run to wait for completion.
        """
        client = self._require_client()
        if add_scorers is not None and (scorers is not None or evaluation is not None):
            raise ValueError(
                "add_scorers cannot be combined with scorers or evaluation"
            )
        if scorers is not None and evaluation is not None:
            raise ValueError("pass only one of scorers or evaluation")
        if name is not None and scorers is None:
            raise ValueError("name applies only when scorers are given")
        evaluation_id: str | None
        if scorers is not None:
            source = client.get(self.evaluation_id)
            evaluation_id = client._create(
                name if name is not None else f"{source.name} (rescored)",
                dataset=source.dataset,
                task_function_version_id=source.task_function_version_id,
                scorers=scorers,
                metadata=None,
                suite_id=source.suite_id,
            ).id
        elif isinstance(evaluation, Evaluation):
            evaluation_id = evaluation.id
        else:
            evaluation_id = evaluation
        run = client.rescore(
            self.id,
            evaluation_id=evaluation_id,
            add_scorers=add_scorers,
            metadata=metadata,
        )
        if evaluation_id is None and self.added_scorers:
            inherited = run.added_scorers[: len(self.added_scorers)]
            if inherited != self.added_scorers:
                raise EvaluationError(
                    f"Run {run.id!r} was queued without the additions from run {self.id!r}. "
                    "Check the run before retrying and verify that the server supports add_scorers."
                )
        return run

    def _require_client(self) -> EvaluationClient:
        if self._client is None:
            raise EvaluationError(
                "EvaluationRun has no attached client. Fetch or create it through "
                "EvaluationClient."
            )
        return self._client


class EvaluationRunFailedError(EvaluationError):
    """Raised when an evaluation run being waited on or read fails or is canceled."""

    def __init__(self, run: EvaluationRun) -> None:
        detail = run.error_message or f"run entered {run.status.value} state"
        super().__init__(f"Evaluation run {run.id!r} did not succeed: {detail}")
        self.run = run


class EvaluationClient:
    """Client for creating evaluation definitions and managing their runs."""

    def __init__(
        self,
        *,
        chalk_client: Any | None = None,
        connect_client: ConnectClient | None = None,
    ) -> None:
        if chalk_client is not None and connect_client is not None:
            raise ValueError("pass only one of chalk_client or connect_client")
        self._connect = connect_client or ConnectClient(chalk_client=chalk_client)

    @_instrumented("chalkcompute.online_evaluation.create")
    def create_online(
        self,
        name: str,
        *,
        scope: EvaluatorScope = EvaluatorScope.SPAN,
        predicate: str = "",
        sample_rate: float = 1.0,
        scorers: Sequence[DeployedFunction | SqlExpression],
        enabled: bool = True,
    ) -> OnlineEvaluation:
        """Persist an online evaluation in the active environment.

        Args:
            name: Nonempty display name for the evaluation.
            scope: Telemetry unit to score. UNSPECIFIED defaults to SPAN.
            predicate: Chalk SQL condition over telemetry columns. An empty string matches all spans.
            sample_rate: Fraction of matching spans to sample, in (0.0, 1.0].
                A rate of 1.0 selects every match.
            scorers: Uniquely named deployed functions or Chalk SQL expressions used to score
                matching spans.
            enabled: Whether to enable sampling for this evaluation.

        Returns:
            A handle to the saved evaluation.
        """
        predicate_spec = evaluation_pb.OnlineEvaluatorPredicate()
        spec = evaluation_pb.OnlineEvaluatorSpec(
            scope=scope,
            predicate=predicate_spec,
            scorers=_online_scorers_to_proto(scorers),
        )
        # Keyword construction treats None as omission. Assignment preserves it for validation.
        spec.name = name.strip() if isinstance(name, str) else name
        predicate_spec.sql_expression = (
            predicate.strip() if isinstance(predicate, str) else predicate
        )
        spec.sample_rate = sample_rate
        spec.enabled = enabled
        _validate_online_evaluator_spec(spec)
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.create_online_evaluator,
            evaluation_pb.CreateOnlineEvaluatorRequest(spec=spec),
        )
        return _online_evaluation_from_proto(response.online_evaluator, self)

    @_instrumented("chalkcompute.online_evaluation.get")
    def get_online(self, evaluation_id: str) -> OnlineEvaluation:
        """Fetch the latest saved definition of an online evaluation.

        Args:
            evaluation_id: Nonempty identifier of the saved online evaluation.

        Returns:
            A handle to the latest saved definition.

        Raises:
            EvaluationNotFoundError: The evaluation does not exist in this environment.
        """
        if not isinstance(evaluation_id, str):
            raise TypeError("evaluation_id must be a string")
        evaluation_id = evaluation_id.strip()
        if not evaluation_id:
            raise ValueError("evaluation_id must not be empty")
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.get_online_evaluator,
            evaluation_pb.GetOnlineEvaluatorRequest(online_evaluator_id=evaluation_id),
            not_found_subject=f"Online evaluation not found: {evaluation_id}",
        )
        return _online_evaluation_from_proto(response.online_evaluator, self)

    @_instrumented("chalkcompute.online_evaluation.list")
    def iter_online(
        self, *, enabled: bool | None = None, limit: int | None = None
    ) -> Iterator[OnlineEvaluation]:
        """Iterate online evaluations in the active environment, newest first.

        Args:
            enabled: True for enabled evaluations, False for paused ones, or None for both.
            limit: Maximum total across pages. Zero returns no matches and None includes all matches.

        Yields:
            Matching evaluation handles, fetching pages as needed.
        """
        _validate_online_lookup(enabled, limit)
        remaining = limit
        cursor: str | None = None
        filters = (
            evaluation_pb.ListOnlineEvaluatorsFilters(enabled=enabled)
            if enabled is not None
            else None
        )
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        while remaining is None or remaining > 0:
            response = self._call(
                stub.list_online_evaluators,
                evaluation_pb.ListOnlineEvaluatorsRequest(
                    limit=min(remaining, 100) if remaining is not None else 100,
                    cursor=cursor,
                    filters=filters,
                ),
            )
            for raw in response.online_evaluators:
                yield _online_evaluation_from_proto(raw, self)
                if remaining is not None:
                    remaining -= 1
                    if remaining <= 0:
                        return
            cursor = response.next_cursor or None
            if cursor is None:
                return

    @_instrumented("chalkcompute.online_evaluation.update")
    def _update_online(
        self,
        evaluation_id: str,
        revision: int,
        spec: evaluation_pb.OnlineEvaluatorSpec,
    ) -> OnlineEvaluation:
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.update_online_evaluator,
            evaluation_pb.UpdateOnlineEvaluatorRequest(
                online_evaluator_id=evaluation_id, expected_revision=revision, spec=spec
            ),
            not_found_subject=f"Online evaluation not found: {evaluation_id}",
        )
        return _online_evaluation_from_proto(response.online_evaluator, self)

    @_instrumented("chalkcompute.online_evaluation.delete")
    def delete_online(self, evaluation_id: str) -> None:
        """Delete an online evaluation by identifier.

        Args:
            evaluation_id: Nonempty identifier of the saved online evaluation.

        Raises:
            EvaluationNotFoundError: The evaluation does not exist in this environment.
        """
        if not isinstance(evaluation_id, str):
            raise TypeError("evaluation_id must be a string")
        evaluation_id = evaluation_id.strip()
        if not evaluation_id:
            raise ValueError("evaluation_id must not be empty")
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        self._call(
            stub.delete_online_evaluator,
            evaluation_pb.DeleteOnlineEvaluatorRequest(
                online_evaluator_id=evaluation_id
            ),
            not_found_subject=f"Online evaluation not found: {evaluation_id}",
        )

    @_instrumented("chalkcompute.evaluation_suite.create")
    def create_suite(self, name: str) -> EvaluationSuite:
        """Create an evaluation suite in the active environment."""
        name = name.strip()
        if not name:
            raise ValueError("name is required")
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.create_evaluation_suite,
            evaluation_pb.CreateEvaluationSuiteRequest(name=name),
        )
        if response.suite is None:
            raise EvaluationError("CreateEvaluationSuite returned no suite")
        return _evaluation_suite_from_proto(response.suite, self)

    @_instrumented("chalkcompute.evaluation_suite.list")
    def list_suites(self) -> builtins.list[EvaluationSuite]:
        """List the evaluation suites in the active environment."""
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.list_evaluation_suites,
            evaluation_pb.ListEvaluationSuitesRequest(),
        )
        return [_evaluation_suite_from_proto(raw, self) for raw in response.suites]

    @_instrumented("chalkcompute.evaluation_suite.archive")
    def archive_suite(self, suite_id: str) -> EvaluationSuite:
        """Archive a suite and hide its evaluations and runs from lists.

        Preserves datasets and running work. Default cannot be archived.
        Repeated calls succeed; the original handle is not mutated.
        """
        suite_id = suite_id.strip()
        if not suite_id:
            raise ValueError("suite_id is required")
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.archive_evaluation_suite,
            evaluation_pb.ArchiveEvaluationSuiteRequest(suite_id=suite_id),
            not_found_subject=f"Evaluation suite {suite_id!r} not found",
        )
        if response.suite is None:
            raise EvaluationError("ArchiveEvaluationSuite returned no suite")
        return _evaluation_suite_from_proto(response.suite, self)

    @_instrumented("chalkcompute.evaluation.archive")
    def archive(self, evaluation_id: str) -> Evaluation:
        """Archive a definition without deleting its runs or datasets.

        Archived definitions and their runs are omitted from lists, but remain
        accessible by ID. Repeating the operation succeeds.
        """
        evaluation_id = evaluation_id.strip()
        if not evaluation_id:
            raise ValueError("evaluation_id is required")
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.archive_evaluation,
            evaluation_pb.ArchiveEvaluationRequest(evaluation_id=evaluation_id),
            not_found_subject=f"Evaluation {evaluation_id!r} not found",
        )
        if response.evaluation is None:
            raise EvaluationError("ArchiveEvaluation returned no evaluation")
        return _evaluation_from_proto(response.evaluation, self)

    @_instrumented("chalkcompute.evaluation_run.archive")
    def archive_run(self, evaluation_run_id: str) -> None:
        """Archive a run without canceling it or deleting its result dataset.

        Clears the run's baseline flag. Repeating the operation succeeds.
        """
        evaluation_run_id = evaluation_run_id.strip()
        if not evaluation_run_id:
            raise ValueError("evaluation_run_id is required")
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        self._call(
            stub.archive_evaluation_run,
            evaluation_pb.ArchiveEvaluationRunRequest(
                evaluation_run_id=evaluation_run_id
            ),
            not_found_subject=f"Evaluation run {evaluation_run_id!r} not found",
        )

    @_instrumented("chalkcompute.evaluation.create")
    def create(
        self,
        name: str,
        *,
        dataset: DatasetRevisionRef | DatasetRevisionLike | DatasetNameLike,
        task: DeployedFunction,
        scorers: Sequence[DeployedFunction | SqlExpression],
        metadata: Mapping[str, Any] | None = None,
        suite_id: str | None = None,
    ) -> Evaluation:
        """Persist an evaluation pinned to deployed function versions."""
        return self._create(
            name,
            dataset=dataset,
            task_function_version_id=_get_remote_function_version(task, role="task").id,
            scorers=scorers,
            metadata=metadata,
            suite_id=suite_id,
        )

    def _create(
        self,
        name: str,
        *,
        dataset: DatasetRevisionRef | DatasetRevisionLike | DatasetNameLike,
        task_function_version_id: str,
        scorers: Sequence[DeployedFunction | SqlExpression],
        metadata: Mapping[str, Any] | None,
        suite_id: str | None,
    ) -> Evaluation:
        name = name.strip()
        if not name:
            raise ValueError("name is required")
        dataset_ref = _resolve_dataset_revision(dataset)
        scorer_specs = _scorer_specs(scorers)
        metadata_dict = _metadata_dict(metadata)
        suite_id = _optional_id(suite_id, name="suite_id")
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.create_evaluation,
            evaluation_pb.CreateEvaluationRequest(
                name=name,
                dataset_name=dataset_ref.dataset_name or "",
                dataset_id=dataset_ref.dataset_id or "",
                dataset_revision_id=dataset_ref.revision_id or "",
                task_function_version_id=task_function_version_id,
                scorers=scorer_specs,
                metadata=(
                    None
                    if metadata is None
                    else struct_pb.Struct.from_json(json.dumps(metadata_dict))
                ),
                suite_id=suite_id,
            ),
        )
        if response.evaluation is None:
            raise EvaluationError("CreateEvaluation returned no evaluation")
        return _evaluation_from_proto(response.evaluation, self)

    @_instrumented("chalkcompute.evaluation.get")
    def get(self, evaluation_id: str) -> Evaluation:
        """Fetch an evaluation by identifier."""
        evaluation_id = evaluation_id.strip()
        if not evaluation_id:
            raise ValueError("evaluation_id is required")
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.get_evaluation,
            evaluation_pb.GetEvaluationRequest(evaluation_id=evaluation_id),
            not_found_subject=f"Evaluation not found: {evaluation_id}",
        )
        if response.evaluation is None:
            raise EvaluationError("GetEvaluation returned no evaluation")
        return _evaluation_from_proto(response.evaluation, self)

    @_instrumented("chalkcompute.evaluation.list")
    def list(
        self, *, suite_id: str | None = None, limit: int | None = None
    ) -> Iterator[Evaluation]:
        """Iterate unarchived evaluations, optionally filtered by suite."""
        suite_id = _optional_id(suite_id, name="suite_id")
        if limit is not None and limit < 0:
            raise ValueError("limit must be >= 0 or None")
        remaining = limit
        cursor: str | None = None
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        while remaining is None or remaining > 0:
            response = self._call(
                stub.list_evaluations,
                evaluation_pb.ListEvaluationsRequest(
                    limit=min(remaining, 100) if remaining is not None else 100,
                    cursor=cursor,
                    suite_id=suite_id,
                ),
            )
            for raw in response.evaluations:
                evaluation = _evaluation_from_proto(raw, self)
                yield evaluation
                if remaining is not None:
                    remaining -= 1
                    if remaining <= 0:
                        return
            cursor = response.next_cursor or None
            if cursor is None:
                return

    @_instrumented("chalkcompute.evaluation.run")
    def run(
        self,
        evaluation_id: str,
        *,
        add_scorers: Sequence[DeployedFunction | SqlExpression] | None = None,
        metadata: Mapping[str, Any] | None = None,
        execution_mode: EvaluationRunExecutionMode
        | Literal["on_read", "workflow"]
        | None = None,
    ) -> EvaluationRun:
        """Queue a run for an existing evaluation.

        ``add_scorers`` appends deployed functions or SQL expressions for this
        run only. Later runs still use the evaluation's original scorers.

        ``execution_mode`` selects how the server drives the run to completion.
        When it is omitted, the server uses ``"workflow"`` if the environment
        can reach a workflow orchestrator, and ``"on_read"`` otherwise.
        Explicit ``"on_read"`` is deprecated. Omit ``execution_mode`` to let
        the server choose. The returned run reports the mode it was assigned.
        """
        evaluation_id = evaluation_id.strip()
        if not evaluation_id:
            raise ValueError("evaluation_id is required")
        execution_mode_pb = (
            None
            if execution_mode is None
            else _run_execution_mode_to_proto(execution_mode)
        )
        if execution_mode_pb == evaluation_pb.EvaluationRunExecutionMode.ON_READ:
            warnings.warn(
                'Execution mode "on_read" is deprecated. Omit execution_mode to let Chalk choose.',
                FutureWarning,
                stacklevel=3,
            )
        additions = [] if add_scorers is None else _scorer_specs(add_scorers)
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.create_evaluation_run,
            evaluation_pb.CreateEvaluationRunRequest(
                add_scorers=additions,
                evaluation_id=evaluation_id,
                metadata=(
                    None
                    if metadata is None
                    else struct_pb.Struct.from_json(
                        json.dumps(_metadata_dict(metadata))
                    )
                ),
                execution_mode=execution_mode_pb,
            ),
        )
        if response.evaluation_run is None:
            raise EvaluationError("CreateEvaluationRun returned no run")
        return self._submitted_run(response.evaluation_run, additions)

    @_instrumented("chalkcompute.evaluation_run.rescore")
    def rescore(
        self,
        evaluation_run_id: str,
        *,
        add_scorers: Sequence[DeployedFunction | SqlExpression] | None = None,
        evaluation_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> EvaluationRun:
        """Rescore a finished run under its evaluation or ``evaluation_id``.

        Omit ``evaluation_id`` to keep the run's scorers and optionally append
        ``add_scorers``. An explicit target uses its own default scorers.
        The target must use the same dataset revision. Chalk reuses saved
        outputs when the run used the target task and runs that task otherwise.
        """
        evaluation_run_id = evaluation_run_id.strip()
        if not evaluation_run_id:
            raise ValueError("evaluation_run_id is required")
        evaluation_id = _optional_id(evaluation_id, name="evaluation_id")
        if evaluation_id is not None and add_scorers is not None:
            raise ValueError("add_scorers cannot be combined with evaluation_id")
        additions = [] if add_scorers is None else _scorer_specs(add_scorers)
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.rescore_evaluation_run,
            evaluation_pb.RescoreEvaluationRunRequest(
                add_scorers=additions,
                evaluation_run_id=evaluation_run_id,
                evaluation_id=evaluation_id,
                metadata=(
                    None
                    if metadata is None
                    else struct_pb.Struct.from_json(
                        json.dumps(_metadata_dict(metadata))
                    )
                ),
            ),
            not_found_subject=(
                f"Evaluation run or evaluation not found: {evaluation_run_id}"
            ),
        )
        if response.evaluation_run is None:
            raise EvaluationError("RescoreEvaluationRun returned no run")
        run = self._submitted_run(response.evaluation_run, additions)
        # A server that predates evaluation_id ignores it and scores with the
        # run's own evaluation's scorers, which is not what was asked for.
        if evaluation_id is not None and run.evaluation_id != evaluation_id:
            raise EvaluationError(
                f"RescoreEvaluationRun recorded run {run.id!r} under evaluation "
                f"{run.evaluation_id!r} rather than {evaluation_id!r}; the server "
                "does not support rescoring into another evaluation"
            )
        return run

    def _submitted_run(
        self,
        raw: evaluation_pb.EvaluationRun,
        additions: Sequence[evaluation_pb.EvaluationScorerSpec],
    ) -> EvaluationRun:
        # An older server may queue the run while ignoring the new field.
        if additions and [
            item.spec for item in raw.added_scorers[-len(additions) :]
        ] != list(additions):
            raise EvaluationError(
                f"Run {raw.id!r} was queued without confirming the requested scorers. "
                "Check the run before retrying and verify that the server supports add_scorers."
            )
        return _evaluation_run_from_proto(raw, self)

    @_instrumented("chalkcompute.evaluation_run.get")
    def get_run(self, evaluation_run_id: str) -> EvaluationRun:
        """Fetch an evaluation run by identifier."""
        return self._get_run(evaluation_run_id)

    def _get_run(
        self, evaluation_run_id: str, *, timeout: float = 30.0
    ) -> EvaluationRun:
        evaluation_run_id = evaluation_run_id.strip()
        if not evaluation_run_id:
            raise ValueError("evaluation_run_id is required")
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        response = self._call(
            stub.get_evaluation_run,
            evaluation_pb.GetEvaluationRunRequest(evaluation_run_id=evaluation_run_id),
            not_found_subject=f"Evaluation run not found: {evaluation_run_id}",
            timeout=timeout,
        )
        if response.evaluation_run is None:
            raise EvaluationError("GetEvaluationRun returned no run")
        return _evaluation_run_from_proto(response.evaluation_run, self)

    def _read_result_page(
        self, request: sql_service_pb.ReadSqlQueryResultsRequest, *, timeout: float
    ) -> sql_service_pb.ReadSqlQueryResultsResponse | None:
        stub = self._connect.stub(sql_service_connect.SqlServiceClientSync)
        try:
            return self._connect.call(
                stub.read_sql_query_results, request, timeout=timeout
            )
        except ConnectRpcError as exc:
            if exc.code == Code.NOT_FOUND:
                return None
            raise EvaluationError(
                f"Reading evaluation results failed: {exc}",
                status_code=_http_status_for_code(exc.code),
            ) from exc

    @_instrumented("chalkcompute.evaluation_run.list")
    def list_runs(
        self,
        *,
        evaluation_id: str | None = None,
        suite_id: str | None = None,
        limit: int | None = None,
    ) -> Iterator[EvaluationRun]:
        """Iterate unarchived runs whose evaluations are also unarchived.

        Optionally filter by evaluation or suite.
        """
        if evaluation_id is not None and not evaluation_id.strip():
            raise ValueError("evaluation_id must not be empty")
        suite_id = _optional_id(suite_id, name="suite_id")
        if limit is not None and limit < 0:
            raise ValueError("limit must be >= 0 or None")
        remaining = limit
        cursor: str | None = None
        stub = self._connect.stub(evaluation_connect.EvaluationServiceClientSync)
        while remaining is None or remaining > 0:
            response = self._call(
                stub.list_evaluation_runs,
                evaluation_pb.ListEvaluationRunsRequest(
                    evaluation_id=(
                        None if evaluation_id is None else evaluation_id.strip()
                    ),
                    limit=min(remaining, 100) if remaining is not None else 100,
                    cursor=cursor,
                    suite_id=suite_id,
                ),
            )
            for raw in response.evaluation_runs:
                run = _evaluation_run_from_proto(raw, self)
                yield run
                if remaining is not None:
                    remaining -= 1
                    if remaining <= 0:
                        return
            cursor = response.next_cursor or None
            if cursor is None:
                return

    def _call(
        self,
        method: Any,
        request: Any,
        *,
        not_found_subject: str | None = None,
        timeout: float = 30.0,
    ) -> Any:
        try:
            return self._connect.call(method, request, timeout=timeout)
        except ConnectRpcError as exc:
            status_code = _http_status_for_code(exc.code)
            if exc.code == Code.NOT_FOUND and not_found_subject is not None:
                if str(exc):
                    not_found_subject = f"{not_found_subject}: {exc}"
                raise EvaluationNotFoundError(
                    not_found_subject, status_code=status_code
                ) from exc
            raise EvaluationError(
                f"{getattr(method, '__name__', 'evaluation RPC')} failed: {exc}",
                status_code=status_code,
            ) from exc


def _resolve_dataset_revision(
    dataset: DatasetRevisionRef | DatasetRevisionLike | DatasetNameLike,
) -> DatasetRevisionRef:
    if isinstance(dataset, DatasetRevisionRef):
        return dataset
    dataset_id = getattr(dataset, "dataset_id", None)
    revision_id = getattr(dataset, "revision_id", None)
    if dataset_id is not None and revision_id is not None:
        return DatasetRevisionRef(
            dataset_id=str(dataset_id),
            revision_id=str(revision_id),
        )
    dataset_name = getattr(dataset, "dataset_name", None)
    if dataset_name is not None:
        return DatasetRevisionRef(dataset_name=str(dataset_name))
    raise TypeError(
        "dataset must be a DatasetRevisionRef, expose dataset_id and revision_id "
        "attributes, or expose a dataset_name attribute"
    )


def _scorer_specs(
    scorers: Sequence[DeployedFunction | SqlExpression],
) -> list[evaluation_pb.EvaluationScorerSpec]:
    specs = [
        _scorer_spec(scorer, role=f"scorer {index}")
        for index, scorer in enumerate(scorers)
    ]
    if not specs:
        raise ValueError("at least one scorer is required")
    return specs


def _scorer_spec(
    scorer: DeployedFunction | SqlExpression, *, role: str
) -> evaluation_pb.EvaluationScorerSpec:
    """One scorer as the wire spec: a pinned function version, or an expression."""
    if isinstance(scorer, SqlExpression):
        return evaluation_pb.EvaluationScorerSpec(
            implementation=Oneof(
                "sql_expression",
                evaluation_pb.SqlExpressionScorer(
                    name=scorer.name, expression=scorer.expression
                ),
            )
        )
    return _make_scorer_spec(_get_remote_function_version(scorer, role=role).id)


def _make_scorer_spec(version_id: str) -> evaluation_pb.EvaluationScorerSpec:
    return evaluation_pb.EvaluationScorerSpec(
        implementation=Oneof(
            "function", evaluation_pb.FunctionScorer(function_version_id=version_id)
        )
    )


def _validate_online_evaluator_spec(spec: evaluation_pb.OnlineEvaluatorSpec) -> None:
    """Check the types and values of the outgoing evaluation definition."""
    if not isinstance(spec.name, str):
        raise TypeError("name must be a string")
    if not isinstance(spec.enabled, bool):
        raise TypeError("enabled must be a bool")
    if not spec.name:
        raise ValueError("name must not be empty")

    if spec.has_field("sample_rate"):
        if isinstance(spec.sample_rate, bool) or not isinstance(
            spec.sample_rate, (float, int)
        ):
            raise TypeError("sample_rate must be a number")
        if spec.sample_rate == 0:
            raise ValueError(
                "use enabled=False to disable scoring instead of sample_rate 0.0"
            )
        if not 0 < spec.sample_rate <= 1:
            raise ValueError("sample_rate must be greater than 0.0 and at most 1.0")

    if spec.predicate is not None:
        if not isinstance(spec.predicate.sql_expression, str):
            raise TypeError("predicate must be a SQL expression string")
        predicate = spec.predicate.sql_expression
        if len(predicate.encode()) > _MAX_SQL_EXPRESSION_LENGTH:
            raise ValueError(
                f"predicate must be at most {_MAX_SQL_EXPRESSION_LENGTH} bytes"
            )

    if not spec.scorers:
        raise ValueError("at least one scorer is required")
    if len({scorer.name for scorer in spec.scorers}) != len(spec.scorers):
        raise ValueError("scorer names must be unique")


def _online_scorers_to_proto(
    scorers: Sequence[DeployedFunction | SqlExpression],
) -> list[evaluation_pb.OnlineEvaluatorScorer]:
    if not isinstance(scorers, Sequence) or isinstance(scorers, (str, bytes)):
        raise TypeError(
            "scorers must be a sequence of deployed functions or SQL expressions"
        )
    specs = []
    for index, scorer in enumerate(scorers):
        if isinstance(scorer, SqlExpression):
            name = scorer.name
            spec = _scorer_spec(scorer, role=f"scorer {index}")
        else:
            version = _get_remote_function_version(scorer, role=f"scorer {index}")
            name = version.function_name
            spec = _make_scorer_spec(version.id)
        specs.append(evaluation_pb.OnlineEvaluatorScorer(name=name, spec=spec))
    return specs


def _get_remote_function_version(
    function: DeployedFunction, *, role: str
) -> FunctionVersionInfo:
    if not isinstance(function, RemoteFunction):
        raise TypeError(
            f"{role} must be a RemoteFunction returned by @chalkcompute.function, "
            "RemoteFunction.from_name()/from_id(), or a SqlExpression"
        )
    version_info = function.version_info
    if version_info is None:
        raise EvaluationError(
            f"{role} function {function!r} is not deployed; call .deploy() before "
            "creating the evaluation"
        )
    return version_info


def _metadata_dict(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    value = dict(metadata)
    if any(not isinstance(key, str) for key in value):
        raise TypeError("metadata keys must be strings")
    try:
        json.dumps(value)
    except (TypeError, ValueError) as exc:
        raise TypeError("metadata must be JSON-serializable") from exc
    return value


def _optional_id(value: str | None, *, name: str) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _evaluation_suite_from_proto(
    raw: evaluation_pb.EvaluationSuite, client: EvaluationClient
) -> EvaluationSuite:
    return EvaluationSuite(
        id=raw.id,
        name=raw.name,
        team_id=raw.team_id or None,
        environment_id=raw.environment_id or None,
        created_by=raw.created_by or None,
        created_at=None if raw.created_at is None else raw.created_at.to_datetime(),
        archived_at=(
            raw.archive_status.archived_at.to_datetime()
            if raw.archive_status is not None
            and raw.archive_status.archived_at is not None
            else None
        ),
        archived_by=raw.archive_status.archived_by
        if raw.archive_status is not None
        else None,
        _client=client,
    )


def _online_evaluation_from_proto(
    raw: evaluation_pb.OnlineEvaluator | None, client: EvaluationClient
) -> OnlineEvaluation:
    if raw is None or raw.spec is None:
        raise EvaluationError(
            "response did not include an online evaluation definition"
        )
    return OnlineEvaluation(
        id=raw.id,
        environment_id=raw.environment_id,
        _revision=raw.revision,
        _spec=raw.spec,
        _client=client,
    )


def _evaluation_from_proto(
    raw: evaluation_pb.Evaluation, client: EvaluationClient
) -> Evaluation:
    scorers = tuple(_scorer_from_proto(value) for value in raw.scorers)
    return Evaluation(
        id=raw.id,
        name=raw.name,
        dataset=DatasetRevisionRef(
            dataset_id=raw.dataset_id,
            revision_id=raw.dataset_revision_id,
        ),
        task_function_version_id=raw.task_function_version_id,
        scorers=scorers,
        metadata=_struct_dict(raw.metadata),
        suite_id=raw.suite_id or None,
        team_id=raw.team_id or None,
        environment_id=raw.environment_id or None,
        created_by=raw.created_by or None,
        created_at=None if raw.created_at is None else raw.created_at.to_datetime(),
        archived_at=(
            raw.archive_status.archived_at.to_datetime()
            if raw.archive_status is not None
            and raw.archive_status.archived_at is not None
            else None
        ),
        archived_by=raw.archive_status.archived_by
        if raw.archive_status is not None
        else None,
        _client=client,
    )


def _scorer_from_proto(
    raw: evaluation_pb.EvaluationScorer | evaluation_pb.OnlineEvaluatorScorer,
) -> EvaluationScorer:
    scorer_id = (
        raw.name if isinstance(raw, evaluation_pb.OnlineEvaluatorScorer) else raw.id
    )
    implementation = None if raw.spec is None else raw.spec.implementation
    return EvaluationScorer(
        id=scorer_id,
        function_version_id=(
            implementation.value.function_version_id or None
            if implementation is not None and implementation.field == "function"
            else None
        ),
        builtin_id=(
            implementation.value.id or None
            if implementation is not None and implementation.field == "builtin"
            else None
        ),
        sql_name=(
            implementation.value.name or None
            if implementation is not None and implementation.field == "sql_expression"
            else None
        ),
        sql_expression=(
            implementation.value.expression or None
            if implementation is not None and implementation.field == "sql_expression"
            else None
        ),
    )


def _evaluation_run_from_proto(
    raw: evaluation_pb.EvaluationRun, client: EvaluationClient
) -> EvaluationRun:
    return EvaluationRun(
        id=raw.id,
        evaluation_id=raw.evaluation_id,
        status=_parse_run_status(raw.status),
        metadata=_struct_dict(raw.metadata),
        team_id=raw.team_id or None,
        environment_id=raw.environment_id or None,
        created_by=raw.created_by or None,
        created_at=None if raw.created_at is None else raw.created_at.to_datetime(),
        started_at=None if raw.started_at is None else raw.started_at.to_datetime(),
        completed_at=(
            None if raw.completed_at is None else raw.completed_at.to_datetime()
        ),
        result_dataset_id=raw.result_dataset_id or None,
        result_dataset_revision_id=raw.result_dataset_revision_id or None,
        error_message=raw.error_message or None,
        execution_mode=_parse_run_execution_mode(raw.execution_mode),
        added_scorers=tuple(_scorer_from_proto(scorer) for scorer in raw.added_scorers),
        _client=client,
        _sql_query_id=raw.sql_query_id or None,
    )


def _run_execution_mode_to_proto(
    value: EvaluationRunExecutionMode | str,
) -> evaluation_pb.EvaluationRunExecutionMode:
    try:
        mode = EvaluationRunExecutionMode(value)
    except ValueError as exc:
        raise ValueError(
            f"execution_mode must be 'on_read' or 'workflow', got {value!r}"
        ) from exc
    if mode is EvaluationRunExecutionMode.UNSPECIFIED:
        raise ValueError("execution_mode must be 'on_read' or 'workflow'")
    return evaluation_pb.EvaluationRunExecutionMode[mode.name]


def _parse_run_execution_mode(
    value: evaluation_pb.EvaluationRunExecutionMode,
) -> EvaluationRunExecutionMode:
    # A mode added on the server after this SDK was built reads as unspecified
    # rather than failing the whole run lookup.
    try:
        return EvaluationRunExecutionMode(value.name.lower())
    except (AttributeError, ValueError):
        return EvaluationRunExecutionMode.UNSPECIFIED


def _parse_run_status(value: evaluation_pb.EvaluationRunStatus) -> EvaluationRunStatus:
    try:
        return EvaluationRunStatus(value.name.lower())
    except ValueError as exc:
        raise EvaluationError(f"unknown evaluation run status: {value}") from exc


def _struct_dict(value: struct_pb.Struct | None) -> dict[str, Any]:
    if value is None:
        return {}
    parsed = json.loads(value.to_json())
    if not isinstance(parsed, dict):
        raise EvaluationError("evaluation response contained invalid metadata")
    return parsed


def _http_status_for_code(code: Code) -> int | None:
    return {
        Code.INVALID_ARGUMENT: 400,
        Code.UNAUTHENTICATED: 401,
        Code.PERMISSION_DENIED: 403,
        Code.NOT_FOUND: 404,
        Code.ALREADY_EXISTS: 409,
        Code.ABORTED: 409,
        Code.RESOURCE_EXHAUSTED: 429,
        Code.INTERNAL: 500,
        Code.UNAVAILABLE: 503,
    }.get(code)

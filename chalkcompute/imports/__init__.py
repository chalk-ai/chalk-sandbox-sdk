"""Evaluate recorded agent runs exported from LangSmith, Braintrust or Langfuse.

1. Load an export into dataset rows and upload them
   (:func:`rows_from_langsmith_runs`, :func:`rows_from_braintrust_rows`,
   :func:`rows_from_langfuse_observations`, :func:`upload_import_dataset`).
2. Deploy the replay task: ``replay_task = chalkcompute.imports.replay_function()``.
3. ``Evaluation.create(..., dataset=revision, task=replay_task, scorers=...)``.

A second evaluation on the same dataset with your own task compares a re-run
against the recorded originals. See ``docs/evaluation-imports.md``.
"""

from chalkcompute.imports._loaders import (
    rows_from_braintrust_rows,
    rows_from_langfuse_observations,
    rows_from_langsmith_runs,
    upload_import_dataset,
)
from chalkcompute.imports._trajectory import (
    InsertTrajectoryTraceResult,
    TrajectoryImportError,
    insert_trajectory_trace,
    replay,
    replay_function,
)

__all__ = [
    "InsertTrajectoryTraceResult",
    "TrajectoryImportError",
    "insert_trajectory_trace",
    "replay",
    "replay_function",
    "rows_from_braintrust_rows",
    "rows_from_langfuse_observations",
    "rows_from_langsmith_runs",
    "upload_import_dataset",
]

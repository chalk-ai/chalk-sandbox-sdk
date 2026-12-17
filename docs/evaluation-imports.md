# Evaluating imported agent traces

`chalkcompute.imports` scores agent runs you recorded elsewhere (LangSmith,
Braintrust or Langfuse), re-runs the same inputs with your own task, and lets you
compare both with the same scorers, including `trace` scorers.

Each dataset row holds one recorded trace. A deployed **replay task** inserts the
row's recorded spans into the session the evaluation called it under
and returns the recorded output after the collector acknowledges every span.
The replay task anchors the earliest span to the current time and preserves
relative start times and durations. Trace scorers and the evaluation summary
can read spans across the recording's timeline. The row's session may also
contain replay-task instrumentation, so whole-session span counts and latency
can include that overhead. To score only the imported spans, select spans whose
`resource_attributes["service.name"]` is `chalk-trajectory-replay`.

## 1. Load and upload rows

```python
import chalkcompute as cc

rows = cc.imports.rows_from_langsmith_runs(runs, feedback=feedback)
# or cc.imports.rows_from_braintrust_rows(rows)
# or cc.imports.rows_from_langfuse_observations(observations, traces, scores=scores)
dataset = cc.imports.upload_import_dataset(rows, name="support-agent-recorded")
```

Run the loading, upload and evaluation steps under `if __name__ == "__main__":` (see the full module
below). The replay pod imports your module, and anything at module level would run
again there.

One row per root trace (Langfuse: one row per trace). Columns:

| column | contents |
| --- | --- |
| `input` | JSON string of the root input |
| `recorded_output` | root output; JSON text if it was not a string, empty if none |
| `trajectory` | the trace's vendor records as JSONL, which the SDK normalizes before replay |
| `trajectory_format` | `langsmith`, `braintrust` or `langfuse` |
| `vendor_trace_id` | the vendor's trace id |
| `vendor_score_<name>` | the vendor's feedback or score, when the export has it |

A LangSmith or Braintrust trace with several roots (spans whose parent is not in the
export) becomes one row per root, each with only that root's subtree. A Langfuse trace
is always one row with all its observations; its input, output and scores come from
the trace record, falling back to the earliest top-level observation for input and
output. Scores that repeat a key for one row are averaged.

Loaders accept a list of record dicts, a JSON array, JSONL or pretty-printed JSON text,
or an API response `{"data": [...]}`. Any other single JSON object is one record (a
one-run LangSmith or one-row Braintrust export); a lone scalar or string raises `TypeError`.

## 2. Deploy the replay task

In your own module, once:

```python
replay_task = cc.imports.replay_function()
```

Enable `evaluation_trace_replay_enabled` for the environment before running the
evaluation. The flag is off by default. The task uses its configured credentials
and the session the evaluation supplies for its row. The task requires
`MONITORING_READ` to check that the collector's accepted spans are readable by
scorers before it returns the recorded output. A partial or unknown acknowledgment,
read failure, or visibility timeout raises `TrajectoryImportError` and fails the row.

## 3. Evaluate the recordings

```python
import chalkcompute as cc

replay_task = cc.imports.replay_function()

if __name__ == "__main__":
    rows = cc.imports.rows_from_langsmith_runs(runs, feedback=feedback)
    dataset = cc.imports.upload_import_dataset(rows, name="support-agent-recorded")
    baseline = cc.Evaluation.create(
        "support-agent-recorded",
        dataset=dataset,
        task=replay_task,
        scorers=[my_scorer, my_trace_scorer],
    )
    baseline.run()
```

## 4. Re-run and compare

Create a second evaluation on the same dataset with your own task, for example the
agent with mocked tools, and the same scorers. Its task takes the `input` column.
Compare the two evaluations' scores.

`insert_trajectory_trace(session_id, trajectory, format=...)` is the underlying call.
The caller needs `QUERY_OFFLINE` permission in the run's environment. The
destination session has the form `<evaluation run id>:<nonempty suffix>`. An
authorized caller can select any suffix of an unarchived run before finalization
begins. The SDK normalizes vendor records into Chalk spans. A request can include up to 4,096
spans and 8 MiB of serialized data, and each recording can cover up to 24 hours.
If supplied, `start_time` must fall between five minutes before the run was created
and five minutes after the request time. It defaults to the request time.

The result exposes the collector's `accepted_span_count` and
`rejected_span_count`. Both are `None` when the acknowledgment is unknown.
`trace_ids` lists submitted trace IDs. The SDK makes one attempt because a failed
or unacknowledged attempt may already have written spans. Retrying can export
the same span IDs again, and trace readers may see duplicates.

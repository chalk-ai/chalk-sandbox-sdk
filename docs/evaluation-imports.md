# Evaluating imported agent traces

`chalkcompute.imports` scores agent runs you recorded elsewhere (LangSmith,
Braintrust or Langfuse), re-runs the same inputs with your own task, and lets you
compare both with the same scorers, including `trace` scorers.

Each dataset row holds one recorded trace. A deployed **replay task** inserts the
row's recorded spans into the session the evaluation called it under
(`InsertTrajectoryTrace`, with `start_time` set to now) and returns the recorded
output. Scorers see the spans and the output as if the agent had just run.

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

The task must run under an evaluation, which supplies the session. Called anywhere
else it raises `TrajectoryImportError`.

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
The SDK normalizes vendor records into typed spans before sending them to Chalk.
The SDK makes one attempt because a failed attempt may already have written spans.

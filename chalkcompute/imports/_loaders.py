"""Turn LangSmith, Braintrust and Langfuse exports into evaluation dataset rows.

One row per root trace. Each row holds what the replay task needs to re-emit the
recorded spans (``trajectory``, ``trajectory_format``) and what scorers need to
grade the run (``input``, ``recorded_output``, optional ``vendor_score_<name>``).
A trace with several roots (spans whose parent is absent from the export) yields
one row per root, each carrying only that root's subtree.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

from chalkcompute._connect import ConnectClient
from chalkcompute._dataset import DatasetClient
from chalkcompute._evaluation import DatasetRevisionRef

_SCORE_PREFIX = "vendor_score_"
_SCORE_SLUG = re.compile(r"[^0-9a-z]+")
# Names the evaluation runtime owns in a dataset row.
_RESERVED_COLUMNS = frozenset({"output", "trace"})


def rows_from_langsmith_runs(
    runs: Iterable[Mapping[str, Any]] | str | bytes,
    *,
    feedback: Iterable[Mapping[str, Any]] | str | bytes | None = None,
) -> list[dict[str, Any]]:
    """Rows from a LangSmith run export (list of run dicts, or JSON/JSONL text).

    A run's tree is linked by ``parent_run_id``; traces are grouped by ``trace_id``.
    ``feedback`` (LangSmith feedback records with ``run_id``, ``key`` and ``score``)
    adds ``vendor_score_<key>`` to the row of the root run it names.
    """
    scores: dict[str, dict[str, float]] = {}
    for item in _records(feedback) if feedback is not None else []:
        _add_score(scores, item.get("run_id"), item.get("key"), item.get("score"))
    return _rows(
        _records(runs),
        id_of=lambda r: _text(r.get("id")),
        parent_of=lambda r: _text(r.get("parent_run_id")),
        trace_of=lambda r: _text(r.get("trace_id")) or _text(r.get("id")),
        input_of=lambda r: r.get("inputs"),
        output_of=lambda r: r.get("outputs"),
        scores_of=lambda r: scores.get(_text(r.get("id")), {}),
        fmt="langsmith",
        vendor_id=lambda root, trace: trace,
    )


def rows_from_braintrust_rows(
    rows: Iterable[Mapping[str, Any]] | str | bytes,
) -> list[dict[str, Any]]:
    """Rows from Braintrust ``project_logs`` or experiment rows (one record per span).

    Spans are grouped by ``root_span_id`` and linked by ``span_parents``. Scores come
    from the root span's ``scores`` mapping.
    """

    def first_parent(span: Mapping[str, Any]) -> str:
        parents = span.get("span_parents") or []
        return _text(parents[0]) if parents else ""

    def scores_of(span: Mapping[str, Any]) -> dict[str, float]:
        found: dict[str, dict[str, float]] = {}
        raw = span.get("scores")
        for name, value in raw.items() if isinstance(raw, Mapping) else []:
            _add_score(found, "r", name, value)
        return found.get("r", {})

    return _rows(
        _records(rows),
        id_of=lambda r: _text(r.get("span_id")),
        parent_of=first_parent,
        trace_of=lambda r: _text(r.get("root_span_id")) or _text(r.get("span_id")),
        input_of=lambda r: r.get("input"),
        output_of=lambda r: r.get("output"),
        scores_of=scores_of,
        fmt="braintrust",
        vendor_id=lambda root, trace: trace,
    )


def rows_from_langfuse_observations(
    observations: Iterable[Mapping[str, Any]] | str | bytes,
    traces: Iterable[Mapping[str, Any]] | str | bytes | None = None,
    *,
    scores: Iterable[Mapping[str, Any]] | str | bytes | None = None,
) -> list[dict[str, Any]]:
    """Rows from Langfuse observations, grouped by ``traceId``.

    ``traces`` (Langfuse trace records) supplies a root's input and output when the
    root observation recorded none. ``scores`` (Langfuse score records naming a trace
    by ``traceId`` or ``subject.id``) adds ``vendor_score_<name>``. Langfuse exports
    inputs and outputs as JSON text; that text is used as is.
    """
    by_trace = {_text(t.get("id")): t for t in _records(traces)} if traces else {}
    found: dict[str, dict[str, float]] = {}
    for item in _records(scores) if scores is not None else []:
        subject = item.get("subject")
        trace_id = item.get("traceId") or (
            subject.get("id") if isinstance(subject, Mapping) else None
        )
        _add_score(found, trace_id, item.get("name"), item.get("value"))

    def input_of(obs: Mapping[str, Any]) -> Any:
        value = _present(obs.get("input"))
        if value is None:
            value = (by_trace.get(_text(obs.get("traceId"))) or {}).get("input")
        return _Json(value)

    def output_of(obs: Mapping[str, Any]) -> Any:
        value = _present(obs.get("output"))
        if value is None:
            value = (by_trace.get(_text(obs.get("traceId"))) or {}).get("output")
        return _Json(value)

    return _rows(
        _records(observations),
        id_of=lambda r: _text(r.get("id")),
        parent_of=lambda r: _text(r.get("parentObservationId")),
        trace_of=lambda r: _text(r.get("traceId")),
        input_of=input_of,
        output_of=output_of,
        scores_of=lambda r: found.get(_text(r.get("traceId")), {}),
        fmt="langfuse",
        vendor_id=lambda root, trace: trace,
    )


def upload_import_dataset(
    rows: list[dict[str, Any]],
    *,
    name: str,
    chalk_client: Any | None = None,
) -> DatasetRevisionRef:
    """Upload loader rows as a dataset and return the revision ``Evaluation.create`` takes.

    Uses :meth:`chalkcompute.DatasetClient.upload`; ``vendor_score_*`` columns are
    float64 and every other column is a string.
    """
    import pyarrow as pa

    if not rows:
        raise ValueError("rows is empty")
    columns: list[str] = []
    for row in rows:
        for column in row:
            if column in _RESERVED_COLUMNS or column.startswith("__chalk"):
                raise ValueError(f"{column!r} is reserved by the evaluation runtime")
            if column not in columns:
                columns.append(column)
    fields = [
        pa.field(c, pa.float64() if c.startswith(_SCORE_PREFIX) else pa.string())
        for c in columns
    ]
    table = pa.Table.from_pylist(rows, schema=pa.schema(fields))
    client = DatasetClient(connect_client=ConnectClient(chalk_client=chalk_client))
    return client.upload(name, table)


# ---------------------------------------------------------------------------


class _Json:
    """A value that is already JSON text when it is a string (Langfuse)."""

    def __init__(self, value: Any) -> None:
        self.value = value


def _rows(
    records: list[dict[str, Any]],
    *,
    id_of: Any,
    parent_of: Any,
    trace_of: Any,
    input_of: Any,
    output_of: Any,
    scores_of: Any,
    fmt: str,
    vendor_id: Any,
) -> list[dict[str, Any]]:
    traces: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        traces.setdefault(trace_of(record), []).append(record)

    rows: list[dict[str, Any]] = []
    for trace_id, spans in traces.items():
        ids = {id_of(s) for s in spans}
        children: dict[str, list[dict[str, Any]]] = {}
        roots: list[dict[str, Any]] = []
        for span in spans:
            parent = parent_of(span)
            if parent and parent in ids and parent != id_of(span):
                children.setdefault(parent, []).append(span)
            else:
                roots.append(span)
        for root in roots:
            subtree = _subtree(root, children, id_of)
            row: dict[str, Any] = {
                "input": _json_text(input_of(root)),
                "recorded_output": _output_text(output_of(root)),
                "trajectory": "\n".join(
                    json.dumps(s, ensure_ascii=False, default=str) for s in subtree
                ),
                "trajectory_format": fmt,
                "vendor_trace_id": vendor_id(root, trace_id),
            }
            for name, value in scores_of(root).items():
                row[_SCORE_PREFIX + name] = value
            rows.append(row)
    return rows


def _subtree(
    root: dict[str, Any], children: dict[str, list[dict[str, Any]]], id_of: Any
) -> list[dict[str, Any]]:
    """The root and its descendants, breadth first."""
    result = [root]
    seen = {id(root)}
    for span in result:  # grows while iterating
        for child in children.get(id_of(span), []):
            if id(child) not in seen:
                seen.add(id(child))
                result.append(child)
    return result


def _add_score(
    store: dict[str, dict[str, float]], owner: Any, name: Any, value: Any
) -> None:
    owner_id = _text(owner)
    number = _number(value)
    if not owner_id or not isinstance(name, str) or number is None:
        return
    slug = _SCORE_SLUG.sub("_", name.lower()).strip("_") or "unnamed"
    store.setdefault(owner_id, {})[slug] = number


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _json_text(value: Any) -> str:
    if isinstance(value, _Json):
        value = value.value
        if isinstance(value, str):
            try:
                json.loads(value)
                return value
            except ValueError:
                pass
    return json.dumps(value, ensure_ascii=False, default=str)


def _output_text(value: Any) -> str:
    if isinstance(value, _Json):
        value = value.value
        if isinstance(value, str):
            try:
                decoded = json.loads(value)
            except ValueError:
                return value
            return decoded if isinstance(decoded, str) else value
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _present(value: Any) -> Any:
    return None if value in (None, "") else value


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _records(data: Any) -> list[dict[str, Any]]:
    if data is None:
        return []
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode("utf-8")
    if isinstance(data, str):
        text = data.strip()
        if not text:
            return []
        if text.startswith("["):
            parsed = json.loads(text)
        else:
            parsed = [json.loads(line) for line in text.splitlines() if line.strip()]
        data = parsed
    records = [dict(item) for item in data]
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("each record must be a JSON object")
    return records

"""Turn LangSmith, Braintrust and Langfuse exports into evaluation dataset rows.

One row per root trace (Langfuse: one row per trace). Each row holds what the replay task needs to re-emit the
recorded spans (``trajectory``, ``trajectory_format``) and what scorers need to
grade the run (``input``, ``recorded_output``, optional ``vendor_score_<name>``).
A LangSmith or Braintrust trace with several roots (spans whose parent is absent
from the export) yields one row per root, each carrying only that root's subtree.
A Langfuse trace yields one row holding all of its observations.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Iterable, Mapping
from typing import Any

from chalkcompute._connect import ConnectClient
from chalkcompute._dataset import DatasetClient
from chalkcompute._evaluation import DatasetRevisionRef
from chalkcompute.imports import _json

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
    scores: dict[str, dict[str, list[float]]] = {}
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

    def scores_of(span: Mapping[str, Any]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        raw = span.get("scores")
        for name, value in raw.items() if isinstance(raw, Mapping) else []:
            _put_score(found, name, value)
        return found

    return _rows(
        _records(rows),
        id_of=lambda r: _text(r.get("span_id")),
        parent_of=first_parent,
        trace_of=lambda r: _text(r.get("root_span_id")) or _text(r.get("span_id")),
        input_of=lambda r: r.get("input"),
        output_of=lambda r: r.get("output"),
        scores_of=scores_of,
        fmt="braintrust",
    )


def rows_from_langfuse_observations(
    observations: Iterable[Mapping[str, Any]] | str | bytes,
    traces: Iterable[Mapping[str, Any]] | str | bytes | None = None,
    *,
    scores: Iterable[Mapping[str, Any]] | str | bytes | None = None,
) -> list[dict[str, Any]]:
    """Rows from Langfuse observations: one row per ``traceId``, holding all its observations.

    ``traces`` (Langfuse trace records) supplies the row's input and output; when a
    trace has no record, or the record has none, the earliest top-level observation
    (one with no parent in the export) supplies it. ``scores`` (Langfuse score
    records naming a trace by ``traceId`` or ``subject.id``) adds
    ``vendor_score_<name>``. Langfuse exports inputs and outputs as JSON text; that
    text is used as is.
    """
    by_trace = {_text(t.get("id")): t for t in _records(traces)} if traces else {}
    found: dict[str, dict[str, list[float]]] = {}
    for item in _records(scores) if scores is not None else []:
        subject = item.get("subject")
        trace_id = item.get("traceId") or (
            subject.get("id") if isinstance(subject, Mapping) else None
        )
        _add_score(found, trace_id, item.get("name"), item.get("value"))

    grouped: dict[str, list[dict[str, Any]]] = {}
    for obs in _records(observations):
        grouped.setdefault(_text(obs.get("traceId")), []).append(obs)

    rows: list[dict[str, Any]] = []
    for trace_id, spans in grouped.items():
        ids = {_text(o.get("id")) for o in spans}
        top_level = [
            o
            for o in spans
            if _text(o.get("parentObservationId")) not in ids
            or _text(o.get("parentObservationId")) == _text(o.get("id"))
        ]
        # Missing start times sort last; min() keeps the first of equal keys, so ties keep export order.
        earliest = min(
            top_level or spans,
            key=lambda o: (not o.get("startTime"), _text(o.get("startTime"))),
        )
        record = by_trace.get(trace_id) or {}
        value_in = _present(record.get("input"))
        value_out = _present(record.get("output"))
        rows.append(
            _row(
                input_value=_Json(
                    value_in if value_in is not None else earliest.get("input")
                ),
                output_value=_Json(
                    value_out if value_out is not None else earliest.get("output")
                ),
                spans=spans,
                fmt="langfuse",
                trace_id=trace_id,
                scores=found.get(trace_id, {}),
            )
        )
    return rows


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
            rows.append(
                _row(
                    input_value=input_of(root),
                    output_value=output_of(root),
                    spans=subtree,
                    fmt=fmt,
                    trace_id=trace_id,
                    scores=scores_of(root),
                )
            )
    return rows


def _row(
    *,
    input_value: Any,
    output_value: Any,
    spans: list[dict[str, Any]],
    fmt: str,
    trace_id: str,
    scores: Mapping[str, list[float]],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "input": _json_text(input_value),
        "recorded_output": _output_text(output_value),
        "trajectory": "\n".join(_json.dumps(s) for s in spans),
        "trajectory_format": fmt,
        "vendor_trace_id": trace_id,
    }
    for name, values in scores.items():
        # Several annotators on one key, or two names slugging to one column.
        row[_SCORE_PREFIX + name] = statistics.fmean(values)
    return row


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
    store: dict[str, dict[str, list[float]]], owner: Any, name: Any, value: Any
) -> None:
    owner_id = _text(owner)
    if owner_id:
        _put_score(store.setdefault(owner_id, {}), name, value)


def _put_score(scores: dict[str, list[float]], name: Any, value: Any) -> None:
    """Add one score to ``scores``; repeated keys accumulate and are averaged per row."""
    number = _number(value)
    if not isinstance(name, str) or number is None:
        return
    slug = _SCORE_SLUG.sub("_", name.lower()).strip("_") or "unnamed"
    scores.setdefault(slug, []).append(number)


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
    return _json.dumps(value)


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
    return _json.dumps(value)


def _present(value: Any) -> Any:
    return None if value in (None, "") else value


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _records(
    data: Any, *, decoder: json.JSONDecoder | None = None
) -> list[dict[str, Any]]:
    if data is None:
        return []
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode("utf-8")
    if isinstance(data, str):
        data = _parse_json_text(data, decoder=decoder)
    if isinstance(data, Mapping):
        data = _unwrap_envelope(data)
    elif not isinstance(data, list):
        raise TypeError(
            f"expected a JSON array or object of records; got {type(data).__name__}"
        )
    records: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, Mapping):
            raise TypeError(
                f"each record must be a JSON object; got {type(item).__name__}"
            )
        records.append(dict(item))
    return records


def _parse_json_text(text: str, *, decoder: json.JSONDecoder | None = None) -> Any:
    """A JSON array, or one or more JSON values in sequence (JSONL or pretty-printed)."""
    if decoder is None:
        decoder = json.JSONDecoder()
    values: list[Any] = []
    index = 0
    while True:
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        value, index = decoder.raw_decode(text, index)
        values.append(value)
    if len(values) == 1:
        return values[0]  # an array, or a lone object for the caller to unwrap
    return values


def _unwrap_envelope(data: Mapping[str, Any]) -> Any:
    """A ``{"data": [...]}`` envelope yields its array; any other object is one record."""
    inner = data.get("data")
    if isinstance(inner, list):
        return inner
    return [data]

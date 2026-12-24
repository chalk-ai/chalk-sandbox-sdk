"""Normalize Braintrust span rows for trajectory replay."""

from __future__ import annotations

from typing import Any

from chalkcompute._gen.chalk.server.v1 import trace_pb as pb
from chalkcompute.imports._recorded import (
    MISSING,
    TimedSpan,
    ToolResults,
    canonical_call_id,
    input_messages,
    number,
    object_field,
    output_messages,
    recorded_span,
    set_model_attributes,
    set_tool_attributes,
    sort_and_backfill,
    string,
    text_or_json,
    unix_timestamp,
)


def normalize_braintrust(records: list[dict[str, Any]]) -> list[pb.ChalkSpan]:
    """Map Braintrust project log or experiment rows to chronological replay spans."""
    timed_spans: list[TimedSpan] = []
    for row in records:
        attributes = object_field(row.get("span_attributes"))
        span_type = string(attributes, "type")
        if span_type == "score":
            continue

        span_id = string(row, "span_id", "id")
        trace_id = string(row, "root_span_id")
        if not span_id or not trace_id:
            raise ValueError("Braintrust span rows require a span ID and root span ID")
        parents = row.get("span_parents")
        if parents is not None and (
            not isinstance(parents, list)
            or any(
                parent is not None and not isinstance(parent, str) for parent in parents
            )
        ):
            raise ValueError(
                "Braintrust span_parents must be a list of strings or nulls"
            )
        # The export's first parent is the link we send in the typed span.
        if parents and not parents[0]:
            raise ValueError(
                "The first Braintrust parent span ID must be a nonempty string"
            )
        parent_id = parents[0] if parents else None

        metrics = object_field(row.get("metrics"))
        start = number(metrics, "start")
        if start is None:
            raise ValueError("Braintrust span rows require a numeric metrics.start")
        end = number(metrics, "end")
        start_time = unix_timestamp(start)
        end_time = unix_timestamp(end) if end is not None else None

        metadata = object_field(row.get("metadata"))
        name = string(attributes, "name")
        input_data = row.get("input", MISSING)
        output_data = row.get("output", MISSING)
        if span_type == "llm":
            kind = "LLM"
        elif span_type == "tool" or string(metadata, "tool.name"):
            kind = "TOOL"
        else:
            kind = "CHAIN" if parent_id else "AGENT"

        error = row.get("error")
        span = recorded_span(
            source="braintrust",
            trace_id=trace_id,
            span_id=span_id,
            parent_id=parent_id,
            name=name,
            start_time=start_time,
            end_time=end_time,
            error="" if error is None else text_or_json(error),
            input_data=input_data,
            output_data=output_data,
            metadata=row.get("metadata", MISSING),
            tags=row.get("tags", MISSING),
            source_kind=span_type,
            kind=kind,
        )
        tool_results: ToolResults = {}
        if kind == "LLM":
            _set_model(span, metadata, metrics, input_data, output_data, tool_results)
        elif kind == "TOOL":
            set_tool_attributes(
                span.attributes,
                name=string(metadata, "tool.name", "tool_name") or name,
                call_id=string(
                    metadata, "tool.call_id", "gen_ai.tool.call.id", "tool_call_id"
                )
                or canonical_call_id(metadata),
                arguments=input_data,
                result=output_data,
            )
        timed_spans.append(((start_time.seconds, start_time.nanos), span, tool_results))

    if not timed_spans:
        raise ValueError("Braintrust trajectory has no spans")
    return sort_and_backfill(timed_spans)


def _set_model(
    span: pb.ChalkSpan,
    metadata: dict[str, Any],
    metrics: dict[str, Any],
    input_data: Any,
    output_data: Any,
    tool_results: ToolResults,
) -> None:
    # Braintrust's counts take precedence over Responses API usage and Harbor metadata.
    legacy = object_field(metadata.get("metrics"))
    usage = object_field(metadata.get("usage"))
    input_details = object_field(usage.get("input_tokens_details"))
    output_details = object_field(usage.get("output_tokens_details"))

    def first_count(*values: int | float | None) -> int | None:
        return next((int(count) for count in values if count is not None), None)

    set_model_attributes(
        span,
        provider=string(metadata, "provider", "gen_ai.provider.name"),
        model=string(
            metadata,
            "gen_ai.response.model",
            "gen_ai.request.model",
            "model",
            "model_name",
        ),
        parameters=metadata.get("openai_params")
        or metadata.get("params", metadata.get("openai_params", MISSING)),
        input_messages=input_messages(input_data),
        output_messages=output_messages(output_data),
        prompt_tokens=first_count(
            number(metrics, "prompt_tokens"),
            number(usage, "input_tokens"),
            number(legacy, "prompt_tokens"),
        ),
        completion_tokens=first_count(
            number(metrics, "completion_tokens"),
            number(usage, "output_tokens"),
            number(legacy, "completion_tokens"),
        ),
        total_tokens=first_count(
            number(metrics, "tokens"), number(usage, "total_tokens")
        ),
        cache_read_tokens=first_count(
            number(metrics, "prompt_cached_tokens"),
            number(input_details, "cached_tokens"),
            number(legacy, "cached_tokens"),
        ),
        cache_write_tokens=first_count(
            number(metrics, "prompt_cache_creation_tokens"),
            number(input_details, "cache_write_tokens"),
        ),
        reasoning_tokens=first_count(
            number(metrics, "completion_reasoning_tokens"),
            number(output_details, "reasoning_tokens"),
        ),
        total_cost=next(
            (
                cost
                for cost in (
                    number(metrics, "estimated_cost"),
                    number(legacy, "cost_usd"),
                    number(metadata, "llm.cost.total"),
                )
                if cost is not None
            ),
            None,
        ),
        tool_results=tool_results,
    )

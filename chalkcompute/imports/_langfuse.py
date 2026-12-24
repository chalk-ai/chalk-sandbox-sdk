"""Normalize Langfuse observations for trajectory replay."""

from __future__ import annotations

from typing import Any

from chalkcompute._gen.chalk.server.v1 import trace_pb as pb
from chalkcompute.imports._recorded import (
    MISSING,
    TimedSpan,
    ToolResults,
    canonical_call_id,
    input_messages,
    iso_timestamp,
    load_json_text,
    number,
    object_field,
    output_messages,
    recorded_span,
    set_model_attributes,
    set_tool_attributes,
    sort_and_backfill,
    string,
)


_OPERATION_TYPES = {"AGENT", "RETRIEVER", "EMBEDDING", "EVALUATOR", "GUARDRAIL"}


def normalize_langfuse(records: list[dict[str, Any]]) -> list[pb.ChalkSpan]:
    """Map Langfuse API or exported observations to chronological replay spans."""
    if not records:
        raise ValueError("Langfuse trajectory has no observations")

    timed_spans: list[TimedSpan] = []
    for observation in records:
        span_id = string(observation, "id")
        trace_id = string(observation, "traceId")
        if not span_id or not trace_id:
            raise ValueError("Langfuse observations require an ID and trace ID")

        start_time = iso_timestamp(string(observation, "startTime"))
        end = observation.get("endTime")
        if end is not None and not isinstance(end, str):
            raise ValueError("Langfuse endTime must be a timestamp string or null")
        end_time = iso_timestamp(end) if end else None
        parent_id = observation.get("parentObservationId")
        if parent_id is not None and not isinstance(parent_id, str):
            raise ValueError("Langfuse parentObservationId must be a string or null")
        name = string(observation, "name")
        metadata = object_field(observation.get("metadata"))
        input_data = _decode_exported_value(observation.get("input", MISSING))
        output_data = _decode_exported_value(observation.get("output", MISSING))

        source_kind = string(observation, "type")
        span_type = source_kind.upper()
        metadata_kind = string(metadata, "kind")
        if span_type in _OPERATION_TYPES:
            kind = span_type
        elif span_type == "GENERATION" or (
            span_type != "TOOL" and metadata_kind == "llm"
        ):
            kind = "LLM"
        elif span_type == "TOOL" or metadata_kind == "tool":
            kind = "TOOL"
        else:
            kind = "CHAIN" if parent_id else "AGENT"

        error = ""
        if string(observation, "level") == "ERROR":
            error = string(observation, "statusMessage") or "error"
        span = recorded_span(
            source="langfuse",
            trace_id=trace_id,
            span_id=span_id,
            parent_id=parent_id,
            name=name,
            start_time=start_time,
            end_time=end_time,
            error=error,
            input_data=input_data,
            output_data=output_data,
            metadata=observation.get("metadata", MISSING),
            source_kind=source_kind,
            kind=kind,
        )
        tool_results: ToolResults = {}
        if kind == "LLM":
            _set_model(
                span,
                observation,
                input_data,
                output_data,
                tool_results if source_kind == "GENERATION" else None,
            )
        elif kind == "TOOL":
            set_tool_attributes(
                span.attributes,
                name=string(metadata, "attributes.tool.name") or name,
                call_id=canonical_call_id(metadata),
                arguments=input_data,
                result=output_data,
            )
        timed_spans.append(((start_time.seconds, start_time.nanos), span, tool_results))

    return sort_and_backfill(timed_spans)


def _decode_exported_value(data: Any) -> Any:
    if isinstance(data, str):
        candidate = data.strip()
        if candidate.startswith(("{", "[", '"')):
            try:
                return load_json_text(candidate)
            except ValueError:
                pass
    return data


def _set_model(
    span: pb.ChalkSpan,
    observation: dict[str, Any],
    input_data: Any,
    output_data: Any,
    tool_results: ToolResults | None,
) -> None:
    usage = object_field(observation.get("usageDetails")) or object_field(
        observation.get("usage")
    )
    cache_read = number(
        usage, "input_cached_tokens", "input_cache_read", "cache_read_input_tokens"
    )
    cache_write = number(usage, "input_cache_creation", "cache_creation_input_tokens")
    prompt = number(usage, "input", "promptTokens")
    completion = number(usage, "output", "completionTokens")
    total = number(usage, "total", "totalTokens")
    reasoning = number(usage, "output_reasoning_tokens", "reasoning_tokens")

    # Langfuse reports cached input and detailed output counts separately from their bases.
    if prompt is not None:
        prompt += (cache_read or 0) + (cache_write or 0)
    if completion is not None:
        completion += sum(
            number(usage, key) or 0 for key in usage if key.startswith("output_")
        )
    cost = number(object_field(observation.get("costDetails")), "total")
    if cost is None:
        cost = number(observation, "totalCost")

    set_model_attributes(
        span,
        model=string(observation, "model"),
        parameters=observation.get("modelParameters", MISSING),
        input_messages=input_messages(input_data),
        output_messages=output_messages(output_data),
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        reasoning_tokens=reasoning,
        total_cost=cost,
        tool_results=tool_results,
    )

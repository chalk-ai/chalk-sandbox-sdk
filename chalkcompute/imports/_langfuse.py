"""Normalize Langfuse observations for trajectory replay."""

from __future__ import annotations

import json
from typing import Any

from protobuf import Oneof

from chalkcompute._gen.chalk.evaluation.v1 import service_pb as pb
from chalkcompute.imports._recorded import (
    backfill_tool_results,
    canonical_call_id,
    input_messages,
    iso_timestamp,
    json_object,
    number,
    object_field,
    output_messages,
    string,
    value,
)


_OPERATION_TYPES = {
    "AGENT": pb.RecordedOperationKind.AGENT,
    "RETRIEVER": pb.RecordedOperationKind.RETRIEVER,
    "EMBEDDING": pb.RecordedOperationKind.EMBEDDING,
    "EVALUATOR": pb.RecordedOperationKind.EVALUATOR,
    "GUARDRAIL": pb.RecordedOperationKind.GUARDRAIL,
}


def normalize_langfuse(records: list[dict[str, Any]]) -> list[pb.RecordedSpan]:
    """Map Langfuse API or exported observations to chronological replay spans."""
    if not records:
        raise ValueError("Langfuse trajectory has no observations")

    timed_spans: list[tuple[tuple[int, int], pb.RecordedSpan]] = []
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
        input_data = _decode_exported_value(observation.get("input"))
        output_data = _decode_exported_value(observation.get("output"))
        input_value, output_value = value(input_data), value(output_data)

        source_kind = string(observation, "type")
        span_type = source_kind.upper()
        metadata_kind = string(metadata, "kind")
        kind = _OPERATION_TYPES.get(span_type)
        if span_type == "GENERATION" or (
            kind is None and span_type != "TOOL" and metadata_kind == "llm"
        ):
            details = Oneof(
                "model_call", _model_call(observation, input_data, output_data)
            )
        elif span_type == "TOOL" or (kind is None and metadata_kind == "tool"):
            details = Oneof(
                "tool_call",
                pb.RecordedToolCall(
                    call_id=canonical_call_id(metadata),
                    name=string(metadata, "attributes.tool.name") or name,
                    arguments=input_value,
                    result=output_value,
                ),
            )
        else:
            details = Oneof(
                "operation",
                pb.RecordedOperation(
                    kind=kind
                    or (
                        pb.RecordedOperationKind.CHAIN
                        if parent_id
                        else pb.RecordedOperationKind.AGENT
                    )
                ),
            )

        error = None
        if string(observation, "level") == "ERROR":
            error = string(observation, "statusMessage") or "error"
        span = pb.RecordedSpan(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_id or None,
            name=name,
            start_time=start_time,
            end_time=end_time,
            error_message=error,
            details=details,
            input=input_value,
            output=output_value,
            metadata=json_object(metadata),
            source_kind=source_kind,
        )
        timed_spans.append(((start_time.seconds, start_time.nanos), span))

    spans = [span for _, span in sorted(timed_spans, key=lambda item: item[0])]
    backfill_tool_results(
        [
            span
            for span in spans
            if span.source_kind == "GENERATION"
            or (span.details is not None and span.details.field == "tool_call")
        ]
    )
    return spans


def _decode_exported_value(data: Any) -> Any:
    if isinstance(data, str):
        candidate = data.strip()
        if candidate.startswith(("{", "[", '"')):
            try:
                return json.loads(candidate)
            except ValueError:
                pass
    return data


def _model_call(
    observation: dict[str, Any], input_data: Any, output_data: Any
) -> pb.RecordedModelCall:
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

    return pb.RecordedModelCall(
        model=string(observation, "model"),
        invocation_parameters=json_object(observation.get("modelParameters")),
        input_messages=input_messages(input_data),
        output_messages=output_messages(output_data),
        usage=pb.RecordedTokenUsage(
            input_tokens=int(prompt) if prompt is not None else None,
            output_tokens=int(completion) if completion is not None else None,
            total_tokens=int(total) if total is not None else None,
            cache_read_input_tokens=int(cache_read) if cache_read is not None else None,
            cache_write_input_tokens=int(cache_write)
            if cache_write is not None
            else None,
            reasoning_output_tokens=int(reasoning) if reasoning is not None else None,
        ),
        total_cost=cost,
    )

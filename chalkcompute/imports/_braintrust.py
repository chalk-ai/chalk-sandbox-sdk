"""Normalize Braintrust span rows for trajectory replay."""

from __future__ import annotations

import json
from typing import Any

from protobuf import Oneof

from chalkcompute._gen.chalk.evaluation.v1 import service_pb as pb
from chalkcompute.imports._recorded import (
    backfill_tool_results,
    canonical_call_id,
    input_messages,
    json_object,
    number,
    object_field,
    output_messages,
    string,
    unix_timestamp,
    value,
)


def normalize_braintrust(records: list[dict[str, Any]]) -> list[pb.RecordedSpan]:
    """Map Braintrust project log or experiment rows to chronological replay spans."""
    timed_spans: list[tuple[tuple[int, int], pb.RecordedSpan]] = []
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
        input_data, output_data = row.get("input"), row.get("output")
        input_value, output_value = value(input_data), value(output_data)
        if span_type == "llm":
            details = Oneof(
                "model_call", _model_call(metadata, metrics, input_data, output_data)
            )
        elif span_type == "tool" or string(metadata, "tool.name"):
            details = Oneof(
                "tool_call",
                pb.RecordedToolCall(
                    name=string(metadata, "tool.name", "tool_name") or name,
                    call_id=string(
                        metadata, "tool.call_id", "gen_ai.tool.call.id", "tool_call_id"
                    )
                    or canonical_call_id(metadata),
                    arguments=input_value,
                    result=output_value,
                ),
            )
        else:
            kind = (
                pb.RecordedOperationKind.CHAIN
                if parent_id
                else pb.RecordedOperationKind.AGENT
            )
            details = Oneof("operation", pb.RecordedOperation(kind=kind))

        error = row.get("error")
        if error is not None and not isinstance(error, str):
            error = json.dumps(
                error, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            )
        tags = row.get("tags")
        span = pb.RecordedSpan(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_id,
            name=name,
            start_time=start_time,
            end_time=end_time,
            error_message=error or None,
            details=details,
            input=input_value,
            output=output_value,
            metadata=json_object(metadata),
            tags=tags if isinstance(tags, list) else None,
            source_kind=span_type,
        )
        timed_spans.append(((start_time.seconds, start_time.nanos), span))

    if not timed_spans:
        raise ValueError("Braintrust trajectory has no spans")
    spans = [span for _, span in sorted(timed_spans, key=lambda item: item[0])]
    backfill_tool_results(
        [
            span
            for span in spans
            if span.source_kind == "llm"
            or (span.details is not None and span.details.field == "tool_call")
        ]
    )
    return spans


def _model_call(
    metadata: dict[str, Any],
    metrics: dict[str, Any],
    input_data: Any,
    output_data: Any,
) -> pb.RecordedModelCall:
    # Braintrust's counts take precedence over Responses API usage and Harbor metadata.
    legacy = object_field(metadata.get("metrics"))
    usage = object_field(metadata.get("usage"))
    input_details = object_field(usage.get("input_tokens_details"))
    output_details = object_field(usage.get("output_tokens_details"))

    def first_count(*values: int | float | None) -> int | None:
        return next((int(count) for count in values if count is not None), None)

    return pb.RecordedModelCall(
        provider=string(metadata, "provider", "gen_ai.provider.name"),
        model=string(
            metadata,
            "gen_ai.response.model",
            "gen_ai.request.model",
            "model",
            "model_name",
        ),
        invocation_parameters=json_object(
            object_field(metadata.get("openai_params"))
            or object_field(metadata.get("params"))
        ),
        input_messages=input_messages(input_data),
        output_messages=output_messages(output_data),
        usage=pb.RecordedTokenUsage(
            input_tokens=first_count(
                number(metrics, "prompt_tokens"),
                number(usage, "input_tokens"),
                number(legacy, "prompt_tokens"),
            ),
            output_tokens=first_count(
                number(metrics, "completion_tokens"),
                number(usage, "output_tokens"),
                number(legacy, "completion_tokens"),
            ),
            total_tokens=first_count(
                number(metrics, "tokens"), number(usage, "total_tokens")
            ),
            cache_read_input_tokens=first_count(
                number(metrics, "prompt_cached_tokens"),
                number(input_details, "cached_tokens"),
                number(legacy, "cached_tokens"),
            ),
            cache_write_input_tokens=first_count(
                number(metrics, "prompt_cache_creation_tokens"),
                number(input_details, "cache_write_tokens"),
            ),
            reasoning_output_tokens=first_count(
                number(metrics, "completion_reasoning_tokens"),
                number(output_details, "reasoning_tokens"),
            ),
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
    )

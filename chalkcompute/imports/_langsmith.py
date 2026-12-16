"""Convert a LangSmith run export to the SDK's typed replay request."""

from __future__ import annotations

from typing import Any, cast

from protobuf.wkt import Timestamp

from chalkcompute._gen.chalk.server.v1 import trace_pb as pb
from chalkcompute.imports._recorded import (
    ContentBlock,
    MISSING,
    RecordedMessage,
    chat_output_messages,
    iso_timestamp,
    nested_objects,
    number,
    object_field,
    parse_message,
    recorded_span,
    set_model_attributes,
    set_tool_attributes,
    string,
    text_or_json,
)


def _set_model(
    span: pb.ChalkSpan,
    run: dict[str, Any],
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    extra: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    if "messages" in inputs:
        prompt = [parse_message(item) for item in nested_objects(inputs["messages"])]
    elif isinstance(prompts := inputs.get("prompts"), list):
        prompt = [
            RecordedMessage(
                role="user",
                blocks=[ContentBlock("text", text_or_json(item))],
            )
            for item in prompts
        ]
    else:
        prompt = []
    completion, finish_reason = chat_output_messages(outputs)
    params = object_field(extra.get("invocation_params"))
    usage = object_field(outputs.get("usage_metadata")) or object_field(
        metadata.get("usage_metadata")
    )
    input_details = object_field(usage.get("input_token_details"))
    output_details = object_field(usage.get("output_token_details"))

    counts = {}
    for field, source_key in (
        ("input_tokens", "prompt_tokens"),
        ("output_tokens", "completion_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        count = number(run, source_key)
        counts[field] = count if count is not None else number(usage, field)
    set_model_attributes(
        span,
        provider=string(metadata, "ls_provider"),
        model=string(metadata, "ls_model_name", "model_name")
        or string(params, "model"),
        input_messages=prompt,
        output_messages=completion,
        finish_reason=finish_reason,
        parameters=extra.get("invocation_params", MISSING),
        prompt_tokens=counts["input_tokens"],
        completion_tokens=counts["output_tokens"],
        total_tokens=counts["total_tokens"],
        cache_read_tokens=number(input_details, "cache_read"),
        cache_write_tokens=number(input_details, "cache_write"),
        reasoning_tokens=number(output_details, "reasoning"),
        prompt_cost=number(run, "prompt_cost"),
        completion_cost=number(run, "completion_cost"),
        total_cost=number(run, "total_cost"),
    )


def _validate_run_fields(run: dict[str, Any]) -> None:
    # The import envelope uses concrete types. Application data inside its objects
    # remains flexible, and null envelope fields are absent values.
    fields = (
        (
            (
                "id",
                "trace_id",
                "parent_run_id",
                "name",
                "run_type",
                "start_time",
                "end_time",
                "status",
                "dotted_order",
            ),
            (str,),
            "a string",
        ),
        (("inputs", "outputs", "extra"), (dict,), "an object"),
        (
            (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "prompt_cost",
                "completion_cost",
                "total_cost",
            ),
            (int, float),
            "a number",
        ),
    )
    for names, accepted, expected in fields:
        for field in names:
            item = run.get(field)
            if item is not None and type(item) not in accepted:
                raise ValueError(f"LangSmith {field} must be {expected} or null")

    tags = run.get("tags")
    if tags is not None and (
        not isinstance(tags, list)
        or any(tag is not None and not isinstance(tag, str) for tag in tags)
    ):
        raise ValueError("LangSmith tags must be a list of strings or nulls")


def _normalize_run(run: dict[str, Any]) -> pb.ChalkSpan:
    _validate_run_fields(run)
    span_id = string(run, "id")
    parent_id = string(run, "parent_run_id")
    name = string(run, "name")
    run_type = string(run, "run_type")
    kind = run_type.lower()
    inputs = object_field(run.get("inputs"))
    outputs = object_field(run.get("outputs"))
    extra = object_field(run.get("extra"))
    metadata = object_field(extra.get("metadata"))
    raw_error = run.get("error")
    error_message = "" if raw_error is None else text_or_json(raw_error)
    if not error_message and string(run, "status").lower() == "error":
        error_message = "run status is error"

    try:
        start = iso_timestamp(string(run, "start_time"), naive_utc=True)
        raw_end = string(run, "end_time")
        end = iso_timestamp(raw_end, naive_utc=True) if raw_end else None
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"LangSmith run {span_id!r} has an invalid timestamp"
        ) from error

    span_input = run.get("inputs", MISSING)
    span_output = run.get("outputs", MISSING)
    if kind == "tool":
        if "args" in inputs:
            span_input = inputs["args"]
        elif len(inputs) == 1 and "input" in inputs:
            span_input = inputs["input"]
        if len(outputs) == 1:
            span_output = next(iter(outputs.values()))
    inference_kind = {
        "llm": "LLM",
        "tool": "TOOL",
        "retriever": "RETRIEVER",
        "embedding": "EMBEDDING",
    }.get(kind, "CHAIN" if parent_id else "AGENT")

    tags = run.get("tags", MISSING)
    span = recorded_span(
        source="langsmith",
        trace_id=string(run, "trace_id"),
        span_id=span_id,
        parent_id=parent_id,
        name=name,
        start_time=start,
        end_time=end,
        error=error_message,
        input_data=span_input,
        output_data=span_output,
        metadata=extra.get("metadata", MISSING),
        tags=[tag or "" for tag in tags] if isinstance(tags, list) else tags,
        source_kind=run_type,
        kind=inference_kind,
    )
    if kind == "llm":
        _set_model(span, run, inputs, outputs, extra, metadata)
    elif kind == "tool":
        set_tool_attributes(
            span.attributes,
            name=string(metadata, "toolName") or string(inputs, "toolName") or name,
            call_id=string(metadata, "toolCallId")
            or string(inputs, "toolCallId", "tool_call_id"),
            arguments=span_input,
            result=span_output,
        )
    return span


def normalize_langsmith(records: list[dict[str, Any]]) -> list[pb.ChalkSpan]:
    spans = [(_normalize_run(run), string(run, "dotted_order")) for run in records]
    # _normalize_run requires a start time for every span.
    spans.sort(
        key=lambda pair: (cast(Timestamp, pair[0].start_time).to_nanos(), pair[1])
    )
    return [span for span, _ in spans]

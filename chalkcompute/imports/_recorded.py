"""Shared parsing and OpenInference attributes for recorded spans."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

from protobuf.wkt import Timestamp

from chalkcompute._gen.chalk.server.v1 import trace_pb as pb

MISSING = object()


@dataclass
class ContentBlock:
    kind: Literal["text", "reasoning", "data", "tool_call"]
    value: Any
    call_id: str = ""
    name: str = ""


@dataclass
class RecordedMessage:
    role: str
    blocks: list[ContentBlock]
    name: str = ""
    tool_call_id: str = ""


def object_field(data: Any) -> dict[str, Any]:
    return data if isinstance(data, dict) else {}


def string(data: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        item = data.get(key)
        if isinstance(item, str) and item:
            return item
    return ""


def number(data: Mapping[str, Any], *keys: str) -> int | float | None:
    for key in keys:
        item = data.get(key)
        if type(item) in (int, float):
            return item
    return None


def iso_timestamp(raw: str, *, naive_utc: bool = False) -> Timestamp:
    if naive_utc:
        if raw[10:11] == " ":
            raw = raw[:10] + "T" + raw[11:]
        time_part = raw[10:]
        if (
            not time_part.endswith("Z")
            and "+" not in time_part
            and "-" not in time_part
        ):
            raw += "Z"
    # The protobuf parser retains nanoseconds, including offsets.
    return Timestamp.from_json(json.dumps(raw))


def unix_timestamp(seconds: float) -> Timestamp:
    whole = math.floor(seconds)
    return Timestamp(seconds=whole, nanos=int((seconds - whole) * 1_000_000_000))


def canonical_call_id(metadata: Mapping[str, Any]) -> str:
    _, separator, suffix = string(metadata, "canonical_span_id").rpartition(":")
    return suffix if separator and suffix.startswith("call") else ""


_JSON_ESCAPES = str.maketrans(
    {
        "<": r"\u003c",
        ">": r"\u003e",
        "&": r"\u0026",
        "\u2028": r"\u2028",
        "\u2029": r"\u2029",
    }
)


def json_string(data: Any) -> str:
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).translate(_JSON_ESCAPES)


def text_or_json(data: Any) -> str:
    return data if isinstance(data, str) else json_string(data)


def _reject_nonfinite(value: str) -> NoReturn:
    raise ValueError(f"{value} is not a JSON value")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number is outside the finite float range")
    return number


def recorded_json_decoder() -> json.JSONDecoder:
    return json.JSONDecoder(parse_float=_finite_float, parse_constant=_reject_nonfinite)


def load_json_text(data: str) -> Any:
    return recorded_json_decoder().decode(data)


def json_arguments(data: Any) -> Any:
    """Decode a field known to contain JSON text, retaining invalid text."""
    if isinstance(data, str):
        try:
            return load_json_text(data)
        except ValueError:
            pass
    return data


def _text(text: str) -> ContentBlock:
    return ContentBlock("text", text)


def _data(data: Any) -> ContentBlock:
    return _text(data) if isinstance(data, str) else ContentBlock("data", data)


def _reasoning(text: str) -> ContentBlock:
    return ContentBlock("reasoning", text)


def _tool_call(call_id: str, name: str, arguments: Any) -> ContentBlock:
    return ContentBlock("tool_call", arguments, call_id=call_id, name=name)


def _recorded_tool_call(call: Mapping[str, Any]) -> ContentBlock:
    call_id = string(call, "call_id", "tool_call_id", "toolCallId", "id")
    if isinstance(function := call.get("function"), dict):
        return _tool_call(
            call_id,
            string(function, "name"),
            json_arguments(function.get("arguments", MISSING)),
        )
    arguments = (
        json_arguments(call["arguments"])
        if "arguments" in call
        else call.get("input", call.get("args", MISSING))
    )
    return _tool_call(
        call_id, string(call, "name", "function_name", "toolName"), arguments
    )


_LANGCHAIN_ROLES = {
    "HumanMessage": "user",
    "HumanMessageChunk": "user",
    "AIMessage": "assistant",
    "AIMessageChunk": "assistant",
    "SystemMessage": "system",
    "SystemMessageChunk": "system",
    "ToolMessage": "tool",
    "ToolMessageChunk": "tool",
    "FunctionMessage": "tool",
}


def parse_message(record: dict[str, Any]) -> RecordedMessage:
    """Read a chat message from OpenAI, Vercel, or a LangChain export."""
    if isinstance(kwargs := record.get("kwargs"), dict):
        message = parse_message(kwargs)
        class_path = record.get("id")
        if (
            not message.role
            and isinstance(class_path, list)
            and class_path
            and isinstance(class_path[-1], str)
        ):
            message.role = _LANGCHAIN_ROLES.get(class_path[-1], "")
        return message

    role = string(record, "role", "type")
    role = {"human": "user", "ai": "assistant"}.get(role, role)
    tool_call_id = string(record, "tool_call_id", "toolCallId")
    blocks: list[ContentBlock] = []
    content = record.get("content", MISSING)
    if isinstance(content, list):
        if not content:
            blocks.append(_data(content))
        for part in content:
            kind = string(object_field(part), "type")
            if kind in ("text", "input_text", "output_text"):
                if "text" in part:
                    blocks.append(_data(part["text"]))
            elif kind in ("reasoning", "thinking"):
                blocks.append(_reasoning(string(part, "text", "thinking")))
            elif kind in ("tool-call", "tool_use"):
                blocks.append(_recorded_tool_call(part))
            elif kind in ("tool-result", "tool_result"):
                tool_call_id = tool_call_id or string(part, "toolCallId", "tool_use_id")
                result = part.get("output", part.get("content", MISSING))
                if result is not MISSING:
                    blocks.append(_data(result))
            else:
                blocks.append(_data(part))
    elif content is not MISSING:
        blocks.append(_data(content))

    if isinstance(calls := record.get("tool_calls"), list):
        blocks.extend(
            _recorded_tool_call(call) for call in calls if isinstance(call, dict)
        )

    return RecordedMessage(
        role=role,
        name=string(record, "name"),
        tool_call_id=tool_call_id,
        blocks=blocks,
    )


def chat_output_messages(
    output: dict[str, Any],
) -> tuple[list[RecordedMessage], str]:
    """Read a chat completion, LangChain generation batch, or Vercel response."""
    messages: list[RecordedMessage] = []
    finish_reason = ""
    if isinstance(choices := output.get("choices"), list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if isinstance(message := choice.get("message"), dict):
                messages.append(parse_message(message))
            finish_reason = finish_reason or string(choice, "finish_reason")
    elif isinstance(generations := output.get("generations"), list):
        for generation in nested_objects(generations):
            message = generation.get("message")
            messages.append(
                parse_message(message)
                if isinstance(message, dict)
                else RecordedMessage(
                    role="assistant",
                    blocks=[_data(generation["text"])] if "text" in generation else [],
                )
            )
            finish_reason = finish_reason or string(
                object_field(generation.get("generation_info")), "finish_reason"
            )
    elif "content" in output:
        message = parse_message(output)
        message.role = message.role or "assistant"
        messages.append(message)
        finish_reason = string(output, "finishReason", "finish_reason")
    return messages, finish_reason


def nested_objects(data: Any) -> Iterator[dict[str, Any]]:
    """Yield objects in a possibly batched LangChain message or generation list."""
    if isinstance(data, dict):
        yield data
    elif isinstance(data, list):
        for item in data:
            yield from nested_objects(item)


def _item_message(item: dict[str, Any]) -> RecordedMessage:
    kind = string(item, "type")
    if kind == "function_call":
        return RecordedMessage(role="assistant", blocks=[_recorded_tool_call(item)])
    if kind == "function_call_output":
        result = item.get("output", MISSING)
        return RecordedMessage(
            role="tool",
            tool_call_id=string(item, "call_id"),
            blocks=[] if result is MISSING else [_data(result)],
        )
    if kind == "reasoning":
        summary = item.get("summary")
        return RecordedMessage(
            role="assistant",
            blocks=[
                _reasoning(string(part, "text"))
                for part in (summary if isinstance(summary, list) else [])
                if isinstance(part, dict)
            ],
        )
    return parse_message(item)


def input_messages(data: Any) -> list[RecordedMessage]:
    if isinstance(data, str):
        if data.lstrip().startswith("["):
            try:
                decoded = load_json_text(data)
            except ValueError:
                pass
            else:
                if isinstance(decoded, list):
                    return input_messages(decoded)
        return [RecordedMessage(role="user", blocks=[_text(data)])] if data else []
    if isinstance(data, list):
        messages = []
        for item in data:
            if isinstance(item, dict):
                messages.append(_item_message(item))
            else:
                messages.extend(input_messages(item))
        return messages
    if isinstance(data, dict):
        instructions = string(data, "instructions")
        messages = (
            [RecordedMessage(role="system", blocks=[_text(instructions)])]
            if instructions
            else []
        )
        for key in ("messages", "input"):
            if key in data:
                return messages + input_messages(data[key])
        return [*messages, _item_message(data)]
    return []


def output_messages(data: Any) -> list[RecordedMessage]:
    if isinstance(data, str):
        return [RecordedMessage(role="assistant", blocks=[_text(data)])] if data else []
    if isinstance(data, list):
        return [_item_message(item) for item in data if isinstance(item, dict)]
    if not isinstance(data, dict):
        return []
    if isinstance(items := data.get("output"), list):
        return output_messages(items)
    messages, _ = chat_output_messages(data)
    if messages:
        return messages
    blocks = []
    if message := string(data, "message"):
        blocks.append(_text(message))
    if isinstance(calls := data.get("tool_calls"), list):
        blocks.extend(
            _recorded_tool_call(call) for call in calls if isinstance(call, dict)
        )
    return [RecordedMessage(role="assistant", blocks=blocks)] if blocks else []


def _tool_response(blocks: list[ContentBlock]) -> Any:
    content = [block for block in blocks if block.kind in ("text", "data")]
    if len(content) == 1:
        return content[0].value
    if content:
        return "\n".join(text_or_json(block.value) for block in content)
    return MISSING


Source = Literal["langsmith", "braintrust", "langfuse"]
_PROVENANCE = {
    "langsmith": ("langsmith.run_id", "langsmith.trace_id", "langsmith.run_type"),
    "braintrust": (
        "braintrust.span_id",
        "braintrust.root_span_id",
        "braintrust.span_type",
    ),
    "langfuse": (
        "langfuse.observation_id",
        "langfuse.trace_id",
        "langfuse.observation_type",
    ),
}


def _set_text(attributes: dict[str, str], key: str, value: str) -> None:
    if value:
        attributes[key] = value


def _set_value(attributes: dict[str, str], key: str, data: Any) -> None:
    if data is not MISSING:
        attributes[key + ".value"] = text_or_json(data)
        attributes[key + ".mime_type"] = (
            "text/plain" if isinstance(data, str) else "application/json"
        )


def recorded_span(
    *,
    source: Source,
    span_id: str,
    trace_id: str,
    parent_id: str | None,
    name: str,
    start_time: Timestamp,
    end_time: Timestamp | None,
    error: str,
    source_kind: str,
    kind: str,
    input_data: Any,
    output_data: Any,
    metadata: Any,
    tags: Any = MISSING,
) -> pb.ChalkSpan:
    attributes = {"openinference.span.kind": kind}
    for key, identifier in zip(
        _PROVENANCE[source], (span_id, trace_id, source_kind), strict=True
    ):
        _set_text(attributes, key, identifier)
    _set_value(attributes, "input", input_data)
    _set_value(attributes, "output", output_data)
    if metadata is not MISSING:
        attributes["metadata"] = json_string(metadata)
    if tags is not MISSING:
        attributes["tag.tags"] = json_string(tags)
    if kind == "AGENT":
        _set_text(attributes, "agent.name", name)

    return pb.ChalkSpan(
        span_id=span_id,
        trace_id=trace_id,
        parent_span_id=parent_id or None,
        operation_name=name,
        start_time=start_time,
        end_time=end_time,
        status=pb.ChalkSpanStatus(
            code=pb.ChalkStatusCode.ERROR if error else pb.ChalkStatusCode.OK,
            description=error or None,
        ),
        kind=pb.ChalkSpanKind.CLIENT if kind == "LLM" else pb.ChalkSpanKind.INTERNAL,
        attributes=attributes,
    )


def set_tool_attributes(
    attributes: dict[str, str], *, name: str, call_id: str, arguments: Any, result: Any
) -> None:
    _set_text(attributes, "tool.name", name)
    _set_text(attributes, "tool.call_id", call_id)
    if arguments is not MISSING:
        attributes["tool.arguments"] = json_string(arguments)
    if result is not MISSING:
        attributes["tool.result"] = text_or_json(result)


def _set_messages(
    attributes: dict[str, str],
    direction: str,
    messages: list[RecordedMessage],
    results: dict[tuple[str, str], Any] | None,
    trace_id: str,
) -> None:
    for index, message in enumerate(messages):
        prefix = f"llm.{direction}_messages.{index}.message"
        attributes[prefix + ".role"] = message.role or "unknown"
        _set_text(attributes, prefix + ".name", message.name)
        _set_text(attributes, prefix + ".tool_call_id", message.tool_call_id)
        text: list[str] = []
        reasoning: list[str] = []
        call_index = 0
        for block in message.blocks:
            if block.kind == "tool_call":
                key = f"{prefix}.tool_calls.{call_index}.tool_call"
                call_index += 1
                _set_text(attributes, key + ".id", block.call_id)
                attributes[key + ".type"] = "function"
                _set_text(attributes, key + ".function.name", block.name)
                if block.value is not MISSING:
                    attributes[key + ".function.arguments"] = json_string(block.value)
            elif block.kind == "reasoning":
                reasoning.append(block.value)
            else:
                text.append(text_or_json(block.value))
        if text:
            attributes[prefix + ".content"] = "\n".join(text)
        if reasoning:
            attributes[prefix + ".reasoning"] = "\n".join(reasoning)
        if results is not None and message.role == "tool" and message.tool_call_id:
            result = _tool_response(message.blocks)
            if result is not MISSING:
                results.setdefault((trace_id, message.tool_call_id), result)


def set_model_attributes(
    span: pb.ChalkSpan,
    *,
    input_messages: list[RecordedMessage],
    output_messages: list[RecordedMessage],
    model: str,
    parameters: Any,
    provider: str = "",
    finish_reason: str = "",
    prompt_tokens: int | float | None = None,
    completion_tokens: int | float | None = None,
    total_tokens: int | float | None = None,
    cache_read_tokens: int | float | None = None,
    cache_write_tokens: int | float | None = None,
    reasoning_tokens: int | float | None = None,
    prompt_cost: int | float | None = None,
    completion_cost: int | float | None = None,
    total_cost: int | float | None = None,
    tool_results: dict[tuple[str, str], Any] | None = None,
) -> None:
    attributes = span.attributes
    attributes["llm.system"] = provider or "unknown"
    _set_text(attributes, "llm.provider", provider)
    _set_text(attributes, "llm.model_name", model)
    _set_text(attributes, "llm.finish_reason", finish_reason)
    if parameters is not MISSING:
        attributes["llm.invocation_parameters"] = json_string(parameters)
    _set_messages(attributes, "input", input_messages, tool_results, span.trace_id)
    _set_messages(attributes, "output", output_messages, None, span.trace_id)
    for key, count in (
        ("prompt", prompt_tokens),
        ("completion", completion_tokens),
        ("total", total_tokens),
        ("prompt_details.cache_read", cache_read_tokens),
        ("prompt_details.cache_write", cache_write_tokens),
        ("completion_details.reasoning", reasoning_tokens),
    ):
        if count is not None:
            attributes["llm.token_count." + key] = str(int(count))
    for key, cost in (
        ("prompt", prompt_cost),
        ("completion", completion_cost),
        ("total", total_cost),
    ):
        if cost is not None:
            attributes["llm.cost." + key] = str(float(cost)).removesuffix(".0")


ToolResults = dict[tuple[str, str], Any]
TimedSpan = tuple[tuple[int, int], pb.ChalkSpan, ToolResults]


def sort_and_backfill(timed_spans: list[TimedSpan]) -> list[pb.ChalkSpan]:
    timed_spans.sort(key=lambda item: item[0])
    results: ToolResults = {}
    for _, _, span_results in timed_spans:
        for key, result in span_results.items():
            results.setdefault(key, result)

    # An explicit result, including null, takes precedence over a model message.
    spans = [span for _, span, _ in timed_spans]
    for span in spans:
        attrs = span.attributes
        call_id = attrs.get("tool.call_id")
        if call_id and "tool.result" not in attrs:
            key = (span.trace_id, call_id)
            if key in results:
                attrs["tool.result"] = text_or_json(results[key])
    return spans

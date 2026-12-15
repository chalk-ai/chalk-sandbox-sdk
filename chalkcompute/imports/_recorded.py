"""Normalize provider messages into the replay RPC's shared vocabulary."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from typing import Any, cast

from protobuf import Oneof
from protobuf.wkt import Struct, Timestamp, Value

from chalkcompute._gen.chalk.evaluation.v1 import service_pb as pb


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


def value(data: Any) -> Value | None:
    return None if data is None else Value.from_python(data)


def json_object(data: Any) -> Struct | None:
    fields = object_field(data)
    return Struct.from_python(fields) if fields else None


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


def text_or_json(data: Any) -> str:
    if isinstance(data, str):
        return data
    if data is None:
        return ""
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _text(text: str) -> pb.RecordedContentBlock:
    return pb.RecordedContentBlock(content=Oneof("text", text))


def _data(data: Any) -> pb.RecordedContentBlock:
    if data is None or isinstance(data, str):
        return _text(data or "")
    return pb.RecordedContentBlock(content=Oneof("data", Value.from_python(data)))


def _reasoning(text: str) -> pb.RecordedContentBlock:
    return pb.RecordedContentBlock(content=Oneof("reasoning", text))


def _tool_call(
    call_id: str, name: str, arguments: Value | None
) -> pb.RecordedContentBlock:
    call = pb.RecordedMessageToolCall(call_id=call_id, name=name, arguments=arguments)
    return pb.RecordedContentBlock(content=Oneof("tool_call", call))


def _recorded_tool_call(call: Mapping[str, Any]) -> pb.RecordedContentBlock:
    return _tool_call(
        string(call, "call_id", "tool_call_id", "id"),
        string(call, "name", "function_name"),
        value(call.get("arguments")),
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


def parse_message(record: dict[str, Any]) -> pb.RecordedMessage:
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
    blocks: list[pb.RecordedContentBlock] = []
    content = record.get("content")
    if isinstance(content, list):
        for part in content:
            kind = string(object_field(part), "type")
            if kind in ("text", "input_text", "output_text"):
                blocks.append(_text(string(part, "text")))
            elif kind in ("reasoning", "thinking"):
                blocks.append(_reasoning(string(part, "text", "thinking")))
            elif kind in ("tool-call", "tool_use"):
                blocks.append(
                    _tool_call(
                        string(part, "toolCallId", "id"),
                        string(part, "toolName", "name"),
                        Value.from_python(part.get("input")),
                    )
                )
            elif kind in ("tool-result", "tool_result"):
                tool_call_id = tool_call_id or string(part, "toolCallId", "tool_use_id")
                blocks.append(_data(part.get("output", part.get("content"))))
            else:
                blocks.append(_data(part))
    elif content is not None:
        blocks.append(_data(content))

    calls = record.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            if isinstance(function, dict):
                name = string(function, "name")
                arguments = value(function.get("arguments"))
            else:
                name = string(call, "name")
                arguments = Value.from_python(call.get("args"))
            blocks.append(_tool_call(string(call, "id"), name, arguments))

    return pb.RecordedMessage(
        role=role,
        name=string(record, "name"),
        tool_call_id=tool_call_id,
        blocks=blocks,
    )


def chat_output_messages(
    output: dict[str, Any],
) -> tuple[list[pb.RecordedMessage], str]:
    """Read a chat completion, LangChain generation batch, or Vercel response."""
    messages: list[pb.RecordedMessage] = []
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
                else pb.RecordedMessage(
                    role="assistant", blocks=[_text(string(generation, "text"))]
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


def _item_message(item: dict[str, Any]) -> pb.RecordedMessage:
    kind = string(item, "type")
    if kind == "function_call":
        return pb.RecordedMessage(role="assistant", blocks=[_recorded_tool_call(item)])
    if kind == "function_call_output":
        return pb.RecordedMessage(
            role="tool",
            tool_call_id=string(item, "call_id"),
            blocks=[_data(item.get("output"))],
        )
    if kind == "reasoning":
        summary = item.get("summary")
        return pb.RecordedMessage(
            role="assistant",
            blocks=[
                _reasoning(string(part, "text"))
                for part in (summary if isinstance(summary, list) else [])
                if isinstance(part, dict)
            ],
        )
    return parse_message(item)


def input_messages(data: Any) -> list[pb.RecordedMessage]:
    if isinstance(data, str):
        if data.lstrip().startswith("["):
            try:
                decoded = json.loads(data)
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(decoded, list):
                    return input_messages(decoded)
        return [pb.RecordedMessage(role="user", blocks=[_text(data)])] if data else []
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
            [pb.RecordedMessage(role="system", blocks=[_text(instructions)])]
            if instructions
            else []
        )
        for key in ("messages", "input"):
            if key in data:
                return messages + input_messages(data[key])
        return [*messages, _item_message(data)]
    return []


def output_messages(data: Any) -> list[pb.RecordedMessage]:
    if isinstance(data, str):
        return (
            [pb.RecordedMessage(role="assistant", blocks=[_text(data)])] if data else []
        )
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
    return [pb.RecordedMessage(role="assistant", blocks=blocks)] if blocks else []


def _tool_response(blocks: list[pb.RecordedContentBlock]) -> Value:
    content = [
        block.content
        for block in blocks
        if block.content is not None and block.content.field in ("text", "data")
    ]
    if len(content) == 1 and content[0].field == "data":
        return content[0].value
    return Value.from_python(
        "\n".join(
            part.value
            if part.field == "text"
            else text_or_json(cast(Value, part.value).to_python())
            for part in content
        )
    )


def backfill_tool_results(spans: list[pb.RecordedSpan]) -> None:
    # Tool call IDs can collide across imported traces, so search the matching trace only.
    results: dict[tuple[str, str], Value] = {}
    missing: list[tuple[tuple[str, str], pb.RecordedToolCall]] = []
    for span in spans:
        details = span.details
        if details is None:
            continue
        if details.field == "model_call":
            for message in details.value.input_messages:
                if message.role == "tool" and message.tool_call_id:
                    key = (span.trace_id, message.tool_call_id)
                    if key not in results:
                        results[key] = _tool_response(message.blocks)
        elif details.field == "tool_call":
            tool = details.value
            if tool.result is None and tool.call_id:
                missing.append(((span.trace_id, tool.call_id), tool))
    for key, tool in missing:
        if key in results:
            tool.result = results[key]

"""Map an OpenTelemetry OTLP JSON export into the normalized trace model.

Targets raw OTLP traces that never passed through Langfuse. Uses the
OTLP JSON field names (camelCase) and the GenAI semantic-convention
attributes ``gen_ai.operation.name``, ``gen_ai.agent.name`` and
``gen_ai.tool.name``. The GenAI agent attributes are still provisional in
the OTel spec, so this parser is tied to today's attribute names and
should be re-checked when that spec changes.

Delegation text is not captured: input and output are None, so any metric
that needs handoff text reports N/A rather than guessing.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import suppress
from typing import Any

from aixeval.ingest.trace import Span, text_or_none, validate_spans


AGENT_NAME_ATTR = "gen_ai.agent.name"
OPERATION_ATTR = "gen_ai.operation.name"
TOOL_NAME_ATTR = "gen_ai.tool.name"
# What OpenInference calls the kind of a step, and the tool it ran.
OI_KIND_ATTR = "openinference.span.kind"
OI_TOOL_NAME_ATTR = "tool.name"
# The name Google ADK gives to an extra step that it logs after parallel calls.
# Each of those calls has a step of its own, so this one is no call.
MERGED_TOOLS = "(merged tools)"
# The same convention names a tool span "execute_tool <tool name>".
_TOOL_SPAN_PREFIX = "execute_tool "
# Where a model's reply holds the tools it asks for, in the formats we have seen.
_CALL_KEYS = ("tool_calls", "function_call", "functionCall")
_CALL_TYPES = ("tool_use", "tool_call", "tool-call", "function_call")
# Why a model stopped, when it was to ask for a tool.
_ASKED_REASONS = ("tool_calls", "tool_call", "tool_use", "function_call")
_KIND_BY_OPERATION: dict[str, str] = {
    "invoke_agent": "agent",
    "execute_tool": "tool",
    "chat": "llm",
    "generate_content": "llm",
}
_STATUS_BY_CODE: dict[str, str | None] = {
    "STATUS_CODE_UNSET": None,
    "STATUS_CODE_OK": "ok",
    "STATUS_CODE_ERROR": "error",
    "0": None,
    "1": "ok",
    "2": "error",
}


def parse_otel_trace(payload: dict[str, Any]) -> list[Span]:
    """Return the normalized spans for one OTLP JSON trace, validated.

    Rejects payloads that contain more than one trace id, since one run is
    one trace.
    """
    resource_spans = payload.get("resourceSpans")
    if not isinstance(resource_spans, list):
        msg = "OTLP payload has no resourceSpans list"
        raise ValueError(msg)
    raw_spans = [
        span
        for resource in resource_spans
        for scope in _list(resource.get("scopeSpans"))
        for span in _list(scope.get("spans"))
    ]
    trace_ids = {span.get("traceId") for span in raw_spans if isinstance(span, dict)}
    if len(trace_ids) > 1:
        msg = f"OTLP payload holds {len(trace_ids)} trace ids; one run is one trace"
        raise ValueError(msg)

    spans: list[Span] = []
    for raw in raw_spans:
        spans.extend(_spans_from(raw))
    validate_spans(spans)
    return spans


def _spans_from(raw: object) -> list[Span]:
    if not isinstance(raw, dict):
        msg = "OTLP span must be an object"
        raise ValueError(msg)
    span_id = raw.get("spanId")
    if not isinstance(span_id, str) or not span_id:
        msg = "OTLP span has no spanId"
        raise ValueError(msg)
    attrs = _attributes(raw.get("attributes"))
    operation = attrs.get(OPERATION_ATTR)
    kind = _KIND_BY_OPERATION.get(operation, "other") if isinstance(operation, str) else "other"
    if kind == "other" and ran_tool(attrs):
        kind = "tool"
    if kind == "tool" and attrs.get(TOOL_NAME_ATTR) == MERGED_TOOLS:
        kind = "other"
    agent = attrs.get(AGENT_NAME_ATTR) if kind == "agent" and isinstance(attrs.get(AGENT_NAME_ATTR), str) else None
    parent = raw.get("parentSpanId")
    parent_id = parent if isinstance(parent, str) and parent else None

    spans = [
        Span(
            id=span_id,
            kind=kind,
            parent_id=parent_id,
            agent=agent,
            status=_status(raw.get("status")),
            source_type=operation if isinstance(operation, str) else raw.get("name"),
            start=text_or_none(raw.get("startTimeUnixNano")),
            end=text_or_none(raw.get("endTimeUnixNano")),
            tool=_tool_name(attrs, raw.get("name")) if kind == "tool" else None,
            asked_tools=asked_tools(attrs) if kind != "tool" else (),
            name=text_or_none(raw.get("name")) or None,
        )
    ]
    for index, event in enumerate(_list(raw.get("events"))):
        if isinstance(event, dict) and isinstance(event.get("name"), str):
            spans.append(
                Span(
                    id=f"{span_id}:event:{index}",
                    kind="event",
                    parent_id=span_id,
                    source_type=event["name"],
                    start=text_or_none(event.get("timeUnixNano")),
                    name=event["name"] or None,
                )
            )
    return spans


def ran_tool(attrs: Mapping[str, object]) -> bool:
    """Say whether a step's attributes show that it ran a tool.

    Some frameworks log a tool call as a plain step, and only an attribute
    tells. A tool's name alone is no proof on a step of another kind: BeeAI
    puts it on its agent steps too.
    """
    operation, kind = attrs.get(OPERATION_ATTR), attrs.get(OI_KIND_ATTR)
    if operation or kind:
        return operation == "execute_tool" or kind == "TOOL"
    return bool(attrs.get(TOOL_NAME_ATTR))


def asked_tools(attrs: Mapping[str, object]) -> tuple[str, ...]:
    """Return the tools that a model asked for, as the attributes of its step tell.

    Many logs leave out the reply and only say why the model stopped. "" then
    stands for a tool without a name.
    """
    calls = {key: value for key, value in attrs.items() if key.startswith("llm.output_messages.")}
    names = [name for key, name in calls.items() if key.endswith(".function.name") and isinstance(name, str)]
    with suppress(ValueError):
        names += called_names(json.loads(str(attrs.get("gen_ai.output.messages"))))
    reasons = attrs.get("gen_ai.response.finish_reasons")
    is_asking = isinstance(reasons, list) and any(reason in _ASKED_REASONS for reason in reasons)
    return tuple(names) or (("",) if is_asking else ())


def called_names(value: object) -> Iterator[str]:
    """Yield the names of the tools asked for in a model's reply."""
    if isinstance(value, list):
        for part in value:
            yield from called_names(part)
    elif isinstance(value, dict):
        found: list[object] = [value] if value.get("type") in _CALL_TYPES else []
        for key in _CALL_KEYS:
            calls = value.get(key)
            found += calls if isinstance(calls, list) else [calls]
        for call in found:
            named = call.get("function", call) if isinstance(call, dict) else None
            name = named.get("name") if isinstance(named, dict) else None
            if isinstance(name, str) and name:
                yield name
        for key, part in value.items():
            if key not in _CALL_KEYS:
                yield from called_names(part)


def _tool_name(attrs: dict[str, Any], span_name: object) -> str | None:
    """Return the tool attribute, falling back to the span-name convention."""
    name = attrs.get(TOOL_NAME_ATTR) or attrs.get(OI_TOOL_NAME_ATTR)
    if isinstance(name, str) and name:
        return name
    if isinstance(span_name, str) and span_name.startswith(_TOOL_SPAN_PREFIX):
        return span_name.removeprefix(_TOOL_SPAN_PREFIX) or None
    return None


def _attributes(raw: object) -> dict[str, Any]:
    """Flatten OTLP's ``[{key, value: {stringValue}}]`` list into a dict.

    A list of texts is kept too. Other values are dropped.
    """
    result: dict[str, Any] = {}
    for item in _list(raw):
        if not isinstance(item, dict) or not isinstance(item.get("key"), str):
            continue
        value = item.get("value")
        if isinstance(value, dict) and isinstance(value.get("stringValue"), str):
            result[item["key"]] = value["stringValue"]
        elif isinstance(value, dict) and isinstance(value.get("arrayValue"), dict):
            texts = [
                part.get("stringValue") for part in _list(value["arrayValue"].get("values")) if isinstance(part, dict)
            ]
            result[item["key"]] = [text for text in texts if isinstance(text, str)]
    return result


def _status(raw: object) -> str | None:
    if not isinstance(raw, dict):
        return None
    code = raw.get("code")
    if isinstance(code, int | str):
        return _STATUS_BY_CODE.get(str(code))
    return None


def _list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []

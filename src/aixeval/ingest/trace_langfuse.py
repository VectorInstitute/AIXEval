"""Map a Langfuse export's observations into the normalized trace model.

Field names are the ones verified against real exports: ``type``,
``name``, ``id``, ``parentObservationId``, ``level``, ``statusMessage``,
``input``, ``output``, ``startTime``, ``endTime``. An agent's or a tool's
name is the logged OpenTelemetry attribute, or else the step's own name,
which is all the Langfuse SDK writes.

Not every framework logs a tool call with the type ``TOOL``. In public
example logs Agno, BeeAI, Koog and LangGraph use a plain ``SPAN``. Such a
step counts as a tool call when its attributes say so (``ran_tool``) or when
it has the name of a tool that a model asked for.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from aixeval.ingest.langfuse import outside_text
from aixeval.ingest.trace import RETRIEVER_TYPE, Span, text_or_none, validate_spans
from aixeval.ingest.trace_otel import (
    AGENT_NAME_ATTR,
    MERGED_TOOLS,
    OI_KIND_ATTR,
    OI_TOOL_NAME_ATTR,
    OPERATION_ATTR,
    TOOL_NAME_ATTR,
    called_names,
    ran_tool,
)


_TOOL_NAME_ATTRS = (TOOL_NAME_ATTR, OI_TOOL_NAME_ATTR)
_TOOL_RUN = "execute_tool "
# A step name that only says that an agent ran, maybe with the agent's name after it.
_AGENT_RUN = re.compile(r"(?:agent_run|invoke_agent|agent run)(?:\s+\[(.*)\]|\s+(.*))?")
_KIND_BY_TYPE: dict[str, str] = {
    "AGENT": "agent",
    "TOOL": "tool",
    "GENERATION": "llm",
    "EVENT": "event",
    "GUARDRAIL": "event",
}
_STATUS_BY_LEVEL: dict[str, str] = {"ERROR": "error", "DEFAULT": "ok"}
# A call that the model's provider ran itself has no step. These are its marks in a
# reply from OpenAI's Responses API, then Anthropic's Messages API, then LangChain.
_PROVIDER_TYPES = (
    "web_search_call",
    "file_search_call",
    "code_interpreter_call",
    "image_generation_call",
    "mcp_call",
    "server_tool_use",
    "mcp_tool_use",
    "server_tool_call",
)


def parse_langfuse_trace(payload: dict[str, Any]) -> list[Span]:
    """Return the normalized spans for one Langfuse export, validated.

    The trace's own ``input`` says what the run was asked, so it comes before
    the input of a step with no parent.
    """
    observations = payload.get("observations")
    if not isinstance(observations, list):
        msg = "Langfuse payload has no observations list"
        raise ValueError(msg)
    run_input = outside_text(payload.get("input"))
    replies = [item.get("output") for item in observations if _kind(item, set()) == "llm"]
    asked = set(called_names(replies))
    # A tool logged as one needs no guess, and a step around it is no second call.
    asked -= {_tool_name(item) for item in observations if _kind(item, set()) == "tool"}
    spans = [_span(item, run_input, asked) for item in observations]
    validate_spans(spans)
    return spans


def _span(item: object, run_input: str | None, asked: set[str]) -> Span:
    if not isinstance(item, dict):
        msg = "Langfuse observation must be an object"
        raise ValueError(msg)
    span_id = item.get("id")
    if not isinstance(span_id, str) or not span_id:
        msg = "Langfuse observation has no id"
        raise ValueError(msg)
    observation_type = item.get("type")
    level = item.get("level")
    kind = _kind(item, asked)
    # For an event-kind span, Langfuse's own type values ("EVENT"/"GUARDRAIL")
    # only ever say "this is an event": the specific kind (fault_injected,
    # guardrail check outcome, etc.) lives in the observation's name, same
    # convention OTel's span-event "name" field already uses. Every other
    # kind keeps source_type=type, unchanged.
    source_type = _event_name(item) if kind == "event" else observation_type
    is_call = kind == "tool" or observation_type == RETRIEVER_TYPE
    parent_id = text_or_none(item.get("parentObservationId"))
    return Span(
        id=span_id,
        kind=kind,
        parent_id=parent_id,
        agent=_agent_name(item) if kind == "agent" else None,
        status=_STATUS_BY_LEVEL.get(level) if isinstance(level, str) else None,
        source_type=source_type if isinstance(source_type, str) else None,
        input=text_or_none(item.get("input")),
        output=text_or_none(item.get("output")),
        start=text_or_none(item.get("startTime")),
        end=text_or_none(item.get("endTime")),
        has_input=item.get("input") not in (None, ""),
        has_output=item.get("output") not in (None, ""),
        tool=_tool_name(item) if kind == "tool" else None,
        name=text_or_none(item.get("name")) or None,
        guardrail=observation_type == "GUARDRAIL",
        arguments=_arguments(item.get("input")) if is_call else None,
        result=_result(item.get("output")) if is_call else None,
        asked=(run_input if parent_id is None else None) or _given(item, kind),
        asked_tools=_asked_tools(item, kind),
        provider_calls=_provider_calls(item) if kind == "llm" else (),
        error=text_or_none(item.get("statusMessage")) if level == "ERROR" else None,
    )


def _kind(item: object, asked: set[str]) -> str:
    """Return the step's kind. ``asked`` are the tools whose step is not known yet."""
    if not isinstance(item, dict) or _tool_name(item) == MERGED_TOOLS:
        return "other"
    observation_type = item.get("type")
    kind = _KIND_BY_TYPE.get(observation_type, "other") if isinstance(observation_type, str) else "other"
    if kind != "other" or observation_type == RETRIEVER_TYPE:
        return kind
    is_call = text_or_none(item.get("name")) in asked or (_is_marked(item) and _tool_name(item) is not None)
    return "tool" if is_call else kind


def _is_marked(item: dict[str, Any]) -> bool:
    return ran_tool({name: _attribute(item, name) for name in (OPERATION_ATTR, OI_KIND_ATTR, TOOL_NAME_ATTR)})


def _asked_tools(item: dict[str, Any], kind: str) -> tuple[str, ...]:
    """Return the tools this step shows were called, when it is not that call itself.

    A model's reply names the tools it asks for. BeeAI splits one call into
    steps such as ``tool.search.wikipedia.start-12``, and none names the tool.
    """
    if kind == "llm":
        return tuple(called_names(item.get("output")))
    return ("",) if kind == "other" and _is_marked(item) else ()


def _provider_calls(item: dict[str, Any]) -> tuple[Span, ...]:
    """Return the tool calls in a model's reply that the model's provider ran itself."""
    parts = [part for part in _objects(item.get("output")) if part.get("type") in _PROVIDER_TYPES]
    found = {str(part.get("id") or position): part for position, part in enumerate(parts)}
    return tuple(_provider_call(item, call_id, part) for call_id, part in found.items())


def _provider_call(item: dict[str, Any], call_id: str, part: dict[str, Any]) -> Span:
    """Return one of those calls. OpenAI names only the kind of tool, except for MCP."""
    given = part.get("input") or part.get("arguments") or part.get("args")
    given = given or {key: part[key] for key in ("action", "queries", "code") if key in part} or None
    result = part.get("output") or part.get("outputs") or part.get("results")
    return Span(
        id=f"{item['id']}:{call_id}",
        kind="tool",
        parent_id=item["id"],
        status="error" if part.get("error") or part.get("status") == "failed" else "ok",
        start=text_or_none(item.get("startTime")),
        tool=text_or_none(part.get("name")) or part["type"].removesuffix("_call"),
        input=text_or_none(given),
        arguments=_arguments(given),
        output=text_or_none(result),
        result=_result(result),
    )


def _objects(value: object) -> Iterator[dict[str, Any]]:
    """Yield every object inside a logged value."""
    if isinstance(value, dict):
        yield value
        value = list(value.values())
    for part in value if isinstance(value, list) else ():
        yield from _objects(part)


def _given(item: dict[str, Any], kind: str) -> str | None:
    """Return everything a step was given but the agent's own words.

    OpenAI's Responses API repeats the agent's instructions in the output.
    """
    output = item.get("output")
    instructions = output.get("instructions") if kind == "llm" and isinstance(output, dict) else None
    return outside_text(instructions, item.get("input"))


def _arguments(value: object) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _result(value: object) -> object:
    """Return a result that is not text. Langfuse's API turns JSON text into objects."""
    return None if isinstance(value, str) else value


def _agent_name(item: dict[str, Any]) -> str | None:
    """Return the agent's name, or None when the step only says that an agent ran."""
    name = (text_or_none(item.get("name")) or "").strip()
    run = _AGENT_RUN.fullmatch(name)
    return _attribute(item, AGENT_NAME_ATTR) or ((run[1] or run[2]) if run else name) or None


def _tool_name(item: dict[str, Any]) -> str | None:
    """Return the tool's name, without the ``execute_tool`` some logs put before it.

    None when a plain step is marked as a tool but nothing says which one: its
    own name can be anything.
    """
    name = text_or_none(item.get("name")) or ""
    if item.get("type") != "TOOL" and _attribute(item, OI_KIND_ATTR) == "TOOL" and not name.startswith(_TOOL_RUN):
        name = ""
    return _attribute(item, *_TOOL_NAME_ATTRS) or name.removeprefix(_TOOL_RUN) or None


def _attribute(item: dict[str, Any], *names: str) -> str | None:
    """Return the first of these OpenTelemetry attributes that is in the metadata.

    Langfuse keeps them under ``attributes``. Some exports have one flat key
    for each instead, such as ``attributes.gen_ai.agent.name``.
    """
    metadata = item.get("metadata")
    if not isinstance(metadata, dict):
        return None
    nested = metadata.get("attributes")
    for name in names:
        value = (nested.get(name) if isinstance(nested, dict) else None) or metadata.get(f"attributes.{name}")
        if isinstance(value, str) and value:
            return value
    return None


def _event_name(item: dict[str, Any]) -> str | None:
    """Return an event span's own name, e.g. ``"fault_injected"``/``"guardrail"``."""
    name = item.get("name")
    return name if isinstance(name, str) and name else None

"""Map a Langfuse export's observations into the normalized trace model.

Field names are the ones verified against real exports: ``type``,
``name``, ``id``, ``parentObservationId``, ``level``, ``statusMessage``,
``input``, ``output``, ``startTime``, ``endTime``. An agent's name is the
logged OpenTelemetry attribute, or else the step's own name, which is all
the Langfuse SDK writes.
"""

from __future__ import annotations

import re
from typing import Any

from aixeval.ingest.trace import Span, text_or_none, validate_spans
from aixeval.ingest.trace_otel import AGENT_NAME_ATTR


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


def parse_langfuse_trace(payload: dict[str, Any]) -> list[Span]:
    """Return the normalized spans for one Langfuse export, validated."""
    observations = payload.get("observations")
    if not isinstance(observations, list):
        msg = "Langfuse payload has no observations list"
        raise ValueError(msg)
    spans = [_span(item) for item in observations]
    validate_spans(spans)
    return spans


def _span(item: object) -> Span:
    if not isinstance(item, dict):
        msg = "Langfuse observation must be an object"
        raise ValueError(msg)
    span_id = item.get("id")
    if not isinstance(span_id, str) or not span_id:
        msg = "Langfuse observation has no id"
        raise ValueError(msg)
    observation_type = item.get("type")
    level = item.get("level")
    kind = _KIND_BY_TYPE.get(observation_type, "other") if isinstance(observation_type, str) else "other"
    # For an event-kind span, Langfuse's own type values ("EVENT"/"GUARDRAIL")
    # only ever say "this is an event": the specific kind (fault_injected,
    # guardrail check outcome, etc.) lives in the observation's name, same
    # convention OTel's span-event "name" field already uses. Every other
    # kind keeps source_type=type, unchanged.
    source_type = _event_name(item) if kind == "event" else observation_type
    return Span(
        id=span_id,
        kind=kind,
        parent_id=text_or_none(item.get("parentObservationId")),
        agent=_agent_name(item) if kind == "agent" else None,
        status=_STATUS_BY_LEVEL.get(level) if isinstance(level, str) else None,
        source_type=source_type if isinstance(source_type, str) else None,
        input=text_or_none(item.get("input")),
        output=text_or_none(item.get("output")),
        start=text_or_none(item.get("startTime")),
        end=text_or_none(item.get("endTime")),
        has_input=item.get("input") not in (None, ""),
        has_output=item.get("output") not in (None, ""),
        name=text_or_none(item.get("name")) or None,
    )


def _agent_name(item: dict[str, Any]) -> str | None:
    """Return the agent's name, or None when the step only says that an agent ran."""
    name = (text_or_none(item.get("name")) or "").strip()
    run = _AGENT_RUN.fullmatch(name)
    return _attribute(item, AGENT_NAME_ATTR) or ((run[1] or run[2]) if run else name) or None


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

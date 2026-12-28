"""Map a Patronus/TRAIL-shaped export into the normalized trace model.

Verified against a real export: one top-level span per trace, with
the real run nested under ``child_spans``, not a flat span list like
Langfuse or raw OTLP. Span kind comes from
``span_attributes["openinference.span.kind"]``; the top-level ``span_kind``
field is always ``"Internal"`` and carries no information.

No agent identity: OpenInference has no dedicated agent-name attribute, and
this export's framework (``smolagents``) only puts a sub-agent's name in its
own prompt text or in the parent's ``smolagents.managed_agents.*.name``
attribute; neither is a general rule. ``agent`` is left ``None`` here
rather than guessed; a framework-specific extractor could be added later if
needed.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from aixeval.ingest.trace import Span, text_or_none, validate_spans
from aixeval.ingest.trace_otel import asked_tools


_KIND_BY_OI_KIND: dict[str, str] = {
    "AGENT": "agent",
    "LLM": "llm",
    "TOOL": "tool",
    "GUARDRAIL": "event",
}
_STATUS_BY_CODE: dict[str, str] = {"Ok": "ok", "Error": "error"}
_OI_KIND_ATTR = "openinference.span.kind"
_INPUT_ATTR = "input.value"
_OUTPUT_ATTR = "output.value"
_TOOL_NAME_ATTR = "tool.name"
# How long a step took, such as "PT1M48.75S".
_DURATION = re.compile(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?")
_SECONDS = (86400, 3600, 60, 1)


def parse_patronus_trace(payload: dict[str, Any]) -> list[Span]:
    """Return the normalized spans for one Patronus/TRAIL export, validated."""
    roots = payload.get("spans")
    if not isinstance(roots, list) or not roots:
        msg = "Patronus payload has no spans list"
        raise ValueError(msg)
    spans: list[Span] = []
    for root in roots:
        _walk(root, spans)
    validate_spans(spans)
    return spans


def _walk(raw: object, spans: list[Span]) -> None:
    if not isinstance(raw, dict):
        msg = "Patronus span must be an object"
        raise ValueError(msg)
    span_id = raw.get("span_id")
    if not isinstance(span_id, str) or not span_id:
        msg = "Patronus span has no span_id"
        raise ValueError(msg)
    attrs = raw.get("span_attributes")
    attrs = attrs if isinstance(attrs, dict) else {}
    oi_kind = attrs.get(_OI_KIND_ATTR)
    kind = _KIND_BY_OI_KIND.get(oi_kind, "other") if isinstance(oi_kind, str) else "other"
    status_code = raw.get("status_code")

    spans.append(
        Span(
            id=span_id,
            kind=kind,
            parent_id=text_or_none(raw.get("parent_span_id")),
            agent=None,
            status=_STATUS_BY_CODE.get(status_code) if isinstance(status_code, str) else None,
            source_type=oi_kind if isinstance(oi_kind, str) else text_or_none(raw.get("span_name")),
            input=text_or_none(attrs.get(_INPUT_ATTR)),
            output=text_or_none(attrs.get(_OUTPUT_ATTR)),
            start=text_or_none(raw.get("timestamp")),
            end=_end(text_or_none(raw.get("timestamp")), text_or_none(raw.get("duration"))),
            tool=_tool_name(attrs, raw.get("span_name")) if kind == "tool" else None,
            asked_tools=asked_tools(attrs) if kind != "tool" else (),
            name=text_or_none(raw.get("span_name")) or None,
            guardrail=oi_kind == "GUARDRAIL",
            error=text_or_none(raw.get("status_message")) if status_code == "Error" else None,
        )
    )
    for child in raw.get("child_spans") or []:
        _walk(child, spans)


def _end(start: str | None, duration: str | None) -> str | None:
    """Return when a step ended: the log holds its start and how long it took."""
    took = _DURATION.fullmatch(duration or "")
    if took is None:
        return None
    seconds = sum(float(part or 0) * size for part, size in zip(took.groups(), _SECONDS, strict=True))
    try:
        return (datetime.fromisoformat(start or "") + timedelta(seconds=seconds)).isoformat()
    except (ValueError, OverflowError):
        return None


def _tool_name(attrs: dict[str, Any], span_name: object) -> str | None:
    """Return OpenInference's tool-name attribute, falling back to the span's name."""
    return text_or_none(attrs.get(_TOOL_NAME_ATTR)) or text_or_none(span_name) or None

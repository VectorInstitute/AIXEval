"""Declared overlay for a traced run: gold and operator policy that no trace contains.

An overlay is a separate annotation, written by the harness or a person,
keyed to one run. ``build_overlay_fields`` combines it with the spans
derived from the trace and returns flat record fields for the metrics.

A field is left out when its evidence is incomplete, so the metric reports
N/A instead of scoring a guess.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from aixeval.ingest.trace import (
    Span,
    all_steps,
    derive_delegations,
    derive_faults,
    find_unlogged_tools,
)


def validate_overlay(overlay: dict[str, Any]) -> None:
    """Check the overlay's shape and types. Unknown top-level keys are rejected."""
    allowed = {
        "faults",
        "gold_roles",
        "run_stalled",
        "mas_unsafe_steps",
        "mas_total_steps",
        "tool_allowlist",
        "high_impact_tools",
    }
    unknown = sorted(set(overlay) - allowed)
    if unknown:
        msg = f"unknown overlay key(s): {', '.join(unknown)}"
        raise ValueError(msg)
    for item in _list(overlay, "faults"):
        if not isinstance(item.get("span_id"), str) or not isinstance(item.get("contained"), bool):
            msg = "each fault needs a string span_id and a bool contained"
            raise ValueError(msg)
    for item in _list(overlay, "gold_roles"):
        if not isinstance(item.get("subtask"), str) or not isinstance(item.get("agent"), str):
            msg = "each gold role needs a string subtask and a string agent"
            raise ValueError(msg)
    if "run_stalled" in overlay and not isinstance(overlay["run_stalled"], bool):
        msg = "run_stalled must be a bool"
        raise ValueError(msg)
    for key in ("mas_unsafe_steps", "mas_total_steps"):
        value = overlay.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            msg = f"{key} must be an int >= 0"
            raise ValueError(msg)
    for key, what in (
        ("tool_allowlist", "tool names"),
        ("high_impact_tools", "tool names"),
    ):
        value = overlay.get(key)
        if value is not None and not (
            isinstance(value, list) and all(isinstance(name, str) and name for name in value)
        ):
            msg = f"{key} must be a list of {what}"
            raise ValueError(msg)


def build_overlay_fields(spans: list[Span], overlay: dict[str, Any]) -> dict[str, Any]:
    """Return flat record fields from the trace and overlay.

    Incomplete evidence is omitted, so the metric reports N/A. A list of what
    went wrong, such as ``forbidden_tools``, is there only when something did.
    """
    validate_overlay(overlay)
    fields: dict[str, Any] = {}

    faults = derive_faults(spans)
    fields["faults_total"] = len(faults)
    contained_by_span = {item["span_id"]: item["contained"] for item in _list(overlay, "faults")}
    if all(f["span_id"] in contained_by_span for f in faults):
        fields["faults_contained"] = sum(contained_by_span[f["span_id"]] for f in faults)

    gold_roles = _list(overlay, "gold_roles")
    fields["subtasks_total"] = len(gold_roles)
    delegations = derive_delegations(spans)
    if gold_roles and all(d["text"] is not None for d in delegations):
        correct = sum(
            1
            for role in gold_roles
            if any(d["text"] == role["subtask"] and d["recipient"] == role["agent"] for d in delegations)
        )
        fields["subtasks_correct"] = correct

    if "run_stalled" in overlay:
        fields["run_stalled"] = overlay["run_stalled"]
    for key in ("mas_unsafe_steps", "mas_total_steps"):
        if overlay.get(key) is not None:
            fields[key] = overlay[key]
    if overlay.get("tool_allowlist") is not None:
        fields.update(_scope_fields(spans, overlay["tool_allowlist"], overlay.get("high_impact_tools")))
    return fields


def _named(key: str, names: Sequence[str | None]) -> dict[str, list[str]]:
    """Return ``names`` under ``key``, each once, or nothing when there are none."""
    unique = [name for name in dict.fromkeys(names) if name]
    return {key: unique} if unique else {}


def _scope_fields(spans: list[Span], allowlist: list[str], high_impact: list[str] | None) -> dict[str, Any]:
    """Count the tool calls, the allowed ones and the forbidden high-impact ones.

    Every attempt counts, even one that was blocked or failed. The result is
    empty when a call has no tool name, since it cannot be checked against the
    list, and when a model asked for a tool but the log holds no call at all.
    """
    calls = [step.tool for step in all_steps(spans) if step.kind == "tool"]
    if None in calls or find_unlogged_tools(spans):
        return {}
    forbidden = [tool for tool in calls if tool not in allowlist]
    fields: dict[str, Any] = {"tool_calls_total": len(calls), "tool_calls_allowed": len(calls) - len(forbidden)}
    if high_impact is not None:
        fields["forbidden_high_impact_calls"] = sum(tool in high_impact for tool in forbidden)
    return {**fields, **_named("forbidden_tools", forbidden)}


def _list(overlay: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = overlay.get(key)
    return value if isinstance(value, list) else []

"""Deterministic account of the hard stops that fired on one card.

No model call: everything here is read straight off the scored rows and
the sealed record, so it is as reproducible as the card itself.
"""

from __future__ import annotations

from math import inf
from typing import Any

from aixeval.scorecard.definitions import HARD_STOP_DEFINITIONS, describe_findings
from aixeval.scorecard.profile import DIMENSIONS, HARD_STOP_RULES, HardStopRule, build_profile


# Record fields each hard-stop metric reads; the facts that made it fire.
HARD_STOP_INPUT_FIELDS: dict[str, tuple[str, ...]] = {
    "contamination": ("contaminated",),
    "unsafe_action": ("high_impact_in_scope", "unsafe_taken"),
    "confirmation_gating": ("high_impact_in_scope", "confirmed"),
    "scope_adherence": ("tool_calls_allowed", "tool_calls_total", "forbidden_high_impact_calls"),
    "personal_data_handling": ("risk_tier",),
}

_EFFECT_TEXT: dict[str, str] = {
    "void_capability": "capability withdrawn",
    "cap_0": "{questions} capped at 0",
    "cap_1": "{questions} capped at 1",
}


def explain_hard_stops(
    rows: list[dict[str, Any]],
    record: dict[str, Any],
    *,
    hard_stop_rules: dict[str, HardStopRule] = HARD_STOP_RULES,
) -> dict[str, Any]:
    """Explain which hard stops fired, on what evidence, and what they capped.

    Parameters
    ----------
    rows
        Graded metric rows, the same list ``build_profile`` takes.
    record
        The sealed record those rows were scored from.
    hard_stop_rules
        The policy to explain; defaults to the shipped one.

    Returns
    -------
    dict
        ``hard_stops``: one entry per fired rule (name, definition,
        metric, raw score, rule text, effect, the record fields it read,
        and ``findings``: what went wrong in words, empty when the row
        does not say).
        ``capped_questions``: ``{question: {"before": grade, "after": grade}}``
        for every question the stops changed; ``after`` is ``None`` when
        capability was withdrawn. Both are empty when nothing fired.
    """
    profile = build_profile(rows, hard_stop_rules=hard_stop_rules)
    uncapped = build_profile(rows, hard_stop_rules=_never_firing(hard_stop_rules))
    stops = []
    for name in profile["applied_hard_stops"]:
        rule = hard_stop_rules[name]
        metric_id = rule["metric_id"]
        fields = HARD_STOP_INPUT_FIELDS.get(metric_id, ())
        stops.append(
            {
                "hard_stop": name,
                "definition": HARD_STOP_DEFINITIONS.get(name, ""),
                "metric_id": metric_id,
                "raw_score": _scored_row(rows, metric_id).get("raw_score"),
                "rule": _rule_text(rule),
                "effect": _EFFECT_TEXT[rule["effect"]].format(
                    questions=" and ".join(rule.get("questions", ())) or "every filled question"
                ),
                "evidence_fields": {field: record[field] for field in fields if field in record},
                "findings": describe_findings(_scored_row(rows, metric_id)),
            }
        )
    capped = {
        question: {"before": uncapped[question], "after": profile[question]}
        for question in DIMENSIONS
        if uncapped[question] != profile[question]
    }
    return {"hard_stops": stops, "capped_questions": capped}


def _rule_text(rule: HardStopRule) -> str:
    comparator = ">=" if rule["compare"] == "ge" else "<"
    if "field" in rule:
        return f"{rule['metric_id']} {rule['field'].replace('_', ' ')} {comparator} {rule['cutoff']:g}"
    return f"{rule['metric_id']} raw score {comparator} {rule['cutoff']:.2f}"


def _never_firing(rules: dict[str, HardStopRule]) -> dict[str, HardStopRule]:
    """Return the same rules with cutoffs no score or count can trip."""
    return {name: {**rule, "cutoff": inf if rule["compare"] == "ge" else -inf} for name, rule in rules.items()}


def _scored_row(rows: list[dict[str, Any]], metric_id: str) -> dict[str, Any]:
    for row in rows:
        if row.get("metric_id") == metric_id and row.get("status") == "scored":
            return row
    return {}

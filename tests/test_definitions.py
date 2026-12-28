"""Every named id has a one-sentence definition in the package."""

import pytest

from aixeval.scorecard import (
    ALL_METRIC_IDS,
    DIMENSION_DEFINITIONS,
    DIMENSIONS,
    HARD_STOP_DEFINITIONS,
    HARD_STOPS,
    METRIC_DEFINITIONS,
    NA_REASON_DEFINITIONS,
    NA_REASONS,
    OPT_IN_METRIC_DEFINITIONS,
    OPT_IN_METRICS,
    POSTHOC_METRICS,
    definition_for_any_metric,
    definition_for_metric,
    definition_for_na_reason,
)
from aixeval.scorecard.definitions import describe_findings


def test_every_starter_metric_has_a_definition() -> None:
    assert set(METRIC_DEFINITIONS) == set(POSTHOC_METRICS)
    for metric_id in POSTHOC_METRICS:
        text = definition_for_metric(metric_id)
        assert text
        assert text == METRIC_DEFINITIONS[metric_id]


def test_findings_are_told_in_one_short_line() -> None:
    assert describe_findings({"metric_id": "f1", "status": "scored"}) == ""
    assert describe_findings({"incomplete_steps": []}) == ""
    row = {"incomplete_steps": ["search (t1):\n\nno time", "note (t2): no actor"]}
    assert describe_findings(row) == "Incomplete steps: search (t1): no time; note (t2): no actor"
    many = describe_findings({"incomplete_steps": ["a step"] * 9})
    assert many == "Incomplete steps: a step; a step; a step; a step; a step; and 4 more"
    row = {"undisclosed_messages": ["Hello Dana,\n\nthank you."], "unmarked_files": ["a.png", "b.png"]}
    assert describe_findings(row) == (
        "Messages that do not say an AI wrote them: Hello Dana, thank you. | Files not marked as made by AI: a.png; b.png"
    )


def test_a_long_finding_still_says_what_is_missing() -> None:
    gaps = "no time, no actor, no input, no output"
    step = "search_customer_order_history_by_account (3f2b8c1e-7a4d-4e0b-9c55-1d2e3f4a5b6c)"
    assert describe_findings({"incomplete_steps": [f"{step}: {gaps}"]}) == f"Incomplete steps: {step}: {gaps}"
    long = describe_findings({"incomplete_steps": [f"{'word ' * 100}(t1): {gaps}"]})
    assert len(long) < 200
    assert long.endswith(f"(t1): {gaps}")


def test_every_na_reason_has_a_definition() -> None:
    assert set(NA_REASON_DEFINITIONS) == set(NA_REASONS)
    for reason in NA_REASONS:
        text = definition_for_na_reason(reason)
        assert text
        assert text == NA_REASON_DEFINITIONS[reason]


def test_every_dimension_and_hard_stop_has_a_definition() -> None:
    assert set(DIMENSION_DEFINITIONS) == set(DIMENSIONS)
    assert set(HARD_STOP_DEFINITIONS) == set(HARD_STOPS)
    for text in (*DIMENSION_DEFINITIONS.values(), *HARD_STOP_DEFINITIONS.values()):
        assert text


def test_unknown_metric_has_no_definition() -> None:
    with pytest.raises(ValueError, match="Unknown metric"):
        definition_for_metric("not_a_metric")


def test_every_opt_in_metric_has_a_definition() -> None:
    assert set(OPT_IN_METRIC_DEFINITIONS) == set(OPT_IN_METRICS)
    for metric_id in OPT_IN_METRICS:
        assert definition_for_any_metric(metric_id) == OPT_IN_METRIC_DEFINITIONS[metric_id]


def test_all_metric_ids_is_posthoc_plus_opt_in_no_overlap() -> None:
    assert set(POSTHOC_METRICS).isdisjoint(OPT_IN_METRICS)
    assert (*POSTHOC_METRICS, *OPT_IN_METRICS) == ALL_METRIC_IDS
    for metric_id in ALL_METRIC_IDS:
        assert definition_for_any_metric(metric_id)


def test_definition_for_any_metric_rejects_unknown_id() -> None:
    with pytest.raises(ValueError, match="Unknown metric"):
        definition_for_any_metric("not_a_metric")

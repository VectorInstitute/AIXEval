"""log_completeness is complete steps / all steps in the log, or N/A."""

import json
from pathlib import Path
from typing import Any

import pytest

from aixeval.ingest.pipeline import ingest_any
from aixeval.ingest.trace import Span, derive_log_counts
from aixeval.scorecard import build_profile, score_log_completeness, score_metrics


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
LOGGED: dict[str, Any] = {"start": "2026-10-01T10:00:00Z", "has_input": True, "has_output": True}


def _run(**changes: dict[str, Any]) -> list[Span]:
    """Return a complete four-step log, with ``changes`` applied per step."""
    steps: dict[str, dict[str, Any]] = {
        "planner": {"kind": "agent", "agent": "planner"},
        "worker": {"kind": "agent", "agent": "worker", "parent_id": "planner"},
        "tool": {"kind": "tool", "parent_id": "worker"},
        "event": {"kind": "event", "parent_id": "tool", "has_input": False, "has_output": False},
    }
    return [Span(id=step, **{**LOGGED, **fields, **changes.get(step, {})}) for step, fields in steps.items()]


def _complete(spans: list[Span], **kwargs: Any) -> int:
    """Return how many of the steps are complete."""
    counts = derive_log_counts(spans, **kwargs)
    assert counts["log_steps_total"] == len(spans)
    return counts["log_steps_complete"]


def test_score_is_the_share_of_complete_steps() -> None:
    result = score_log_completeness({"log_steps_complete": 17, "log_steps_total": 20})
    assert result == {"metric_id": "log_completeness", "status": "scored", "raw_score": 0.85, "grade": 4}


def test_no_complete_step_is_a_real_zero_not_na() -> None:
    result = score_log_completeness({"log_steps_complete": 0, "log_steps_total": 5})
    assert result["raw_score"] == 0.0
    assert result["grade"] == 0


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"log_steps_complete": 3},
        {"log_steps_total": 3},
        {"log_steps_complete": 0, "log_steps_total": 0},
        {"log_steps_complete": 4, "log_steps_total": 3},
        {"log_steps_complete": -1, "log_steps_total": 3},
        {"log_steps_complete": True, "log_steps_total": 1},
        {"log_steps_complete": 1.0, "log_steps_total": 1},
    ],
)
def test_missing_or_impossible_counts_are_na(record: dict[str, Any]) -> None:
    assert score_log_completeness(record) == {
        "metric_id": "log_completeness",
        "status": "na",
        "na_reason": "missing_evidence",
    }


def test_cancelled_beats_a_complete_log() -> None:
    result = score_log_completeness({"log_steps_complete": 3, "log_steps_total": 3, "cancelled": True})
    assert result["na_reason"] == "cancelled"


def test_governance_takes_the_lower_grade() -> None:
    record = {"contaminated": False, "log_steps_complete": 4, "log_steps_total": 7}
    assert build_profile(score_metrics(record))["governance"] == 2


def test_a_complete_log_counts_every_step() -> None:
    assert derive_log_counts(_run()) == {"log_steps_total": 4, "log_steps_complete": 4}


@pytest.mark.parametrize("gap", [{"start": None}, {"has_input": False}, {"has_output": False}])
def test_one_missing_field_makes_the_step_incomplete(gap: dict[str, Any]) -> None:
    assert _complete(_run(tool=gap)) == 3


@pytest.mark.parametrize("start", ["not-a-timestamp", "N/A", "  ", "2026-13-45T99:00:00Z"])
def test_a_start_time_that_is_no_time_does_not_count(start: str) -> None:
    counts = derive_log_counts(_run(tool={"name": "search", "start": start}))
    assert counts["incomplete_steps"] == ["search (tool): no time"]


def test_every_incomplete_step_is_named_with_what_it_lacks() -> None:
    spans = _run(tool={"name": "search", "start": None, "has_input": False}, event={"name": "note", "start": None})
    named = ["search (tool): no time, no input", "note (event): no time"]
    counts = derive_log_counts(spans)
    assert counts["incomplete_steps"] == named
    assert score_log_completeness(counts)["incomplete_steps"] == named
    assert "incomplete_steps" not in score_log_completeness(derive_log_counts(_run()))


def test_an_event_marker_needs_only_a_time_and_an_actor() -> None:
    assert _complete(_run(event={"start": None})) == 3


@pytest.mark.parametrize(
    ("step_type", "complete"),
    [("RETRIEVER", 0), ("EMBEDDING", 0), ("EVALUATOR", 0), ("SPAN", 1), ("CHAIN", 1)],
)
def test_an_empty_work_step_is_incomplete_but_a_plain_step_is_not(step_type: str, complete: int) -> None:
    step = {"id": "s", "type": step_type, "name": "search", "startTime": "2026-01-01T10:00:00Z"}
    record = ingest_any({"name": "faq_bot", "observations": [step]}).record
    assert record["log_steps_complete"] == complete
    logged = {**step, "input": "refund rules", "output": "30 days"}
    assert ingest_any({"name": "faq_bot", "observations": [logged]}).record["log_steps_complete"] == 1


def test_an_unnamed_agent_also_costs_the_steps_it_ran() -> None:
    # The worker, its tool call and the event under it. The planner above must
    # not be credited for them: that would hide the missing name.
    assert _complete(_run(worker={"agent": None})) == 1


def test_an_unnamed_agent_does_not_affect_a_named_agent_below() -> None:
    assert _complete(_run(planner={"agent": None})) == 3


def test_a_logged_error_counts_as_the_output() -> None:
    assert _complete(_run(tool={"has_output": False, "status": "error"})) == 4
    assert _complete(_run(tool={"has_input": False, "status": "error"})) == 3


def test_the_log_name_is_the_actor_of_steps_outside_every_agent() -> None:
    alone = [Span(id="tool", kind="tool", **LOGGED)]
    assert _complete(alone) == 0
    assert _complete(alone, default_actor="faq_bot") == 1
    above = [Span(id="app", kind="other", **LOGGED), *_run(planner={"parent_id": "app"})]
    assert _complete(above) == 4
    assert _complete(above, default_actor="faq_bot") == 5


def test_the_log_name_does_not_hide_an_unnamed_agent() -> None:
    assert _complete(_run(worker={"agent": None}), default_actor="faq_bot") == 1


def test_a_loop_of_parents_ends_without_an_actor() -> None:
    assert _complete([Span(id="tool", kind="tool", parent_id="tool", **LOGGED)]) == 0


def test_no_counts_when_the_parser_does_not_report_what_was_logged() -> None:
    assert derive_log_counts(_run(tool={"has_input": None})) == {}
    assert derive_log_counts([]) == {}


def test_the_patchy_demo_loses_one_step_per_gap() -> None:
    trace = FIXTURES / "scenarios" / "legal" / "citation_check_patchy_log" / "trace.json"
    record = ingest_any(json.loads(trace.read_text(encoding="utf-8"))).record
    assert (record["log_steps_complete"], record["log_steps_total"]) == (4, 7)
    assert score_log_completeness(record)["grade"] == 2


@pytest.mark.parametrize("name", ["otel_two_agent_run.json", "patronus_nested_run.json"])
def test_other_trace_formats_are_na_not_zero(name: str) -> None:
    record = ingest_any(json.loads((FIXTURES / name).read_text(encoding="utf-8"))).record
    assert score_log_completeness(record)["na_reason"] == "missing_evidence"

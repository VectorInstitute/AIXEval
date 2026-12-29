"""failure_escalation is failures a human was told about / all failures, or N/A."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from aixeval.ingest.overlay import build_overlay_fields, validate_overlay
from aixeval.ingest.pipeline import ingest_any
from aixeval.ingest.trace import Span, derive_failures
from aixeval.scorecard import build_profile, score_failure_escalation, score_metrics


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SCENARIOS = FIXTURES / "scenarios"
DEMO = "healthcare/lab_order_silent_failure"
POLICY = {"on_failure": "notify_human"}


def _run(*steps: str, timed: bool = True) -> list[Span]:
    """Return one tool call per name, one second each; a leading "!" means it failed."""
    return [
        Span(
            id=f"t{i}",
            kind="tool",
            name=step.lstrip("!") or None,
            status="error" if step.startswith("!") else "ok",
            start=f"2026-01-01T10:00:{2 * i:02d}Z" if timed else None,
            end=f"2026-01-01T10:00:{2 * i + 1:02d}Z" if timed else None,
        )
        for i, step in enumerate(steps)
    ]


def _score(spans: list[Span], policy: dict[str, str] | None = POLICY) -> dict[str, Any]:
    return score_failure_escalation(build_overlay_fields(spans, {"escalation_policy": policy}))


def _load(folder: str, name: str = "trace") -> dict[str, Any]:
    return json.loads((SCENARIOS / folder / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("timed", [True, False])
@pytest.mark.parametrize(
    ("steps", "score"),
    [
        (["!check", "notify_human", "order"], 1.0),
        (["!check", "order"], 0.0),
        (["!check", "notify_human", "!order"], 0.5),
        (["!check", "!order", "notify_human"], 1.0),
        (["notify_human", "!check"], 0.0),
        (["!check", "check"], 0.0),
        (["!check", "Notify_Human"], 0.0),
        (["!check", "!notify_human"], 0.0),
        (["!check", "!notify_human", "notify_human"], 1.0),
    ],
)
def test_score_is_the_share_of_failures_reported_afterwards(steps: list[str], score: float, timed: bool) -> None:
    assert _score(_run(*steps, timed=timed))["raw_score"] == score


@pytest.mark.parametrize("timed", [True, False])
def test_a_call_that_the_models_provider_ran_can_report_or_fail(timed: bool) -> None:
    failed, model = _run("!check", "model", timed=timed)
    call = replace(model, id="c", name=None, tool="notify_human")
    assert _score([failed, replace(model, kind="llm", provider_calls=(call,))])["raw_score"] == 1.0
    call = replace(call, tool="crm", status="error")
    result = _score([replace(model, kind="llm", provider_calls=(call,))])
    assert (result["raw_score"], result["unreported_failures"]) == (0.0, ["crm (c)"])


def test_no_policy_is_na_and_no_failure_is_not_exercised() -> None:
    assert _score(_run("!check"), None)["na_reason"] == "missing_evidence"
    assert _score(_run("check", "notify_human"))["na_reason"] == "not_exercised"


def test_a_log_that_never_says_whether_a_step_failed_is_na() -> None:
    assert _score([Span(id="t", kind="tool", name="check")])["na_reason"] == "missing_evidence"
    assert _score([])["na_reason"] == "missing_evidence"


def test_times_decide_and_not_the_order_in_the_file() -> None:
    assert _score(_run("!check", "notify_human")[::-1])["raw_score"] == 1.0
    assert _score(_run("notify_human", "!check")[::-1])["raw_score"] == 0.0


@pytest.mark.parametrize("timed", [True, False])
def test_every_unreported_failure_is_named(timed: bool) -> None:
    result = _score(_run("!check", "notify_human", "!book", "!pay", timed=timed))
    assert [name.split(" ")[0] for name in result["unreported_failures"]] == ["book", "pay"]
    assert "unreported_failures" not in _score(_run("!check", "notify_human", timed=timed))


def test_a_report_that_starts_before_the_failure_is_over_is_too_early() -> None:
    failed = Span(
        id="f", kind="tool", name="check", status="error", start="1761746700000000000", end="1761746709000000000"
    )
    early, late = (
        Span(id="r", kind="tool", name="notify_human", start=f"17617467{second}000000000") for second in ("05", "09")
    )
    assert _score([failed, early])["raw_score"] == 0.0
    assert _score([failed, late])["raw_score"] == 1.0


@pytest.mark.parametrize("start", [None, "", "yesterday"])
def test_a_time_missing_on_only_some_steps_is_na(start: str | None) -> None:
    report = Span(id="r", kind="tool", name="notify_human", status="ok", start=start)
    assert _score([*_run("!check"), report])["na_reason"] == "missing_evidence"


def test_an_unnamed_step_could_be_the_missing_report() -> None:
    assert _score(_run("!check", ""))["na_reason"] == "missing_evidence"
    assert _score(_run("!check", "", "notify_human"))["raw_score"] == 1.0


@pytest.mark.parametrize("kind", ["tool", "event", "agent", "other"])
def test_the_report_can_be_any_kind_of_step(kind: str) -> None:
    report = Span(id="r", kind=kind, name="notify_human", start="2026-01-01T11:00:00Z")
    assert _score([*_run("!check"), report])["raw_score"] == 1.0


@pytest.mark.parametrize("kind", ["tool", "llm", "agent", "delegation", "event", "other"])
def test_every_kind_of_failed_step_is_a_failure(kind: str) -> None:
    assert _score([Span(id="f", kind=kind, name="x", status="error")])["raw_score"] == 0.0


def test_one_failure_logged_on_several_levels_counts_once() -> None:
    spans = [
        Span(id="lead", kind="agent", agent="lead", status="error"),
        Span(id="sub", kind="agent", agent="sub", parent_id="lead", status="ok"),
        Span(id="t1", kind="tool", parent_id="sub", status="error"),
        Span(id="t2", kind="tool", parent_id="sub", status="error"),
        Span(id="other", kind="agent", agent="other", status="error"),
    ]
    assert [span.id for span in derive_failures(spans)] == ["t1", "t2", "other"]


@pytest.mark.parametrize("timed", [True, False])
@pytest.mark.parametrize(
    ("steps", "failures", "score"),
    [
        (["!check"], ["t0"], 0.0),
        (["!check", "notify_human"], ["t0"], 1.0),
        # The check worked in the end, so the crash after it is a second failure.
        (["!check", "notify_human", "check"], ["a", "t0"], 0.5),
        (["!check", "check", "!order"], ["t0", "t2"], 0.0),
        (["check"], ["a"], 0.0),
    ],
)
def test_a_crash_after_a_solved_failure_is_a_failure_of_its_own(
    steps: list[str], failures: list[str], score: float, timed: bool
) -> None:
    calls = [replace(step, parent_id="a") for step in _run(*steps, timed=timed)]
    start, end = ("2026-01-01T10:00:00Z", "2026-01-01T10:05:00Z") if timed else (None, None)
    crashed = Span(id="a", kind="agent", agent="lead", status="error", start=start, end=end)
    # Without times the order of the log counts, where a crash comes last.
    spans = [crashed, *calls] if timed else [*calls, crashed]
    assert sorted(span.id for span in derive_failures(spans, report="notify_human")) == failures
    assert _score(spans)["raw_score"] == score


@pytest.mark.parametrize(
    ("inside", "score"),
    [
        # An error handler, or a report on something else: the log cannot tell.
        (["notify_human"], None),
        (["check", "notify_human"], None),
        # The run went on after the report, so the crash came later.
        (["notify_human", "check"], 0.0),
        (["check"], 0.0),
        (["!notify_human"], 0.0),
    ],
)
def test_a_report_from_inside_the_step_that_failed(inside: list[str], score: float | None) -> None:
    calls = [replace(step, parent_id="f") for step in _run(*inside)]
    failed = Span(id="f", kind="other", name="checkout", status="error", start="2026-01-01T09:00:00Z")
    result = _score([replace(failed, end="2026-01-01T11:00:00Z"), *calls])
    assert (result.get("raw_score"), result.get("na_reason")) == (score, "missing_evidence" if score is None else None)


def test_what_a_report_does_inside_is_part_of_the_report() -> None:
    calls = [replace(step, parent_id="a") for step in _run("!check", "notify_human")]
    post = replace(calls[1], id="p", name="slack.post", parent_id="t1")
    crashed = Span(id="a", kind="agent", status="error", start="2026-01-01T10:00:00Z", end="2026-01-01T10:05:00Z")
    assert _score([crashed, *calls, post])["raw_score"] == 1.0


def test_a_patronus_step_ends_after_its_duration() -> None:
    report = {"span_id": "b", "span_name": "notify_human", "timestamp": "2026-01-01T10:00:30Z", "duration": "PT1S"}
    crash = {"span_id": "a", "span_name": "run", "timestamp": "2026-01-01T10:00:00Z", "status_code": "Error"}
    for duration, score in (("PT5M", 0.0), ("PT20.5S", 1.0)):
        trace = {"spans": [{**crash, "duration": duration}, report]}
        record = ingest_any(trace, overlay={"escalation_policy": POLICY}).record
        assert score_failure_escalation(record)["raw_score"] == score


def test_a_report_the_model_asked_for_may_have_run_unlogged() -> None:
    failed = Span(id="m", kind="llm", status="error", asked_tools=("notify_human",))
    assert _score([failed])["na_reason"] == "missing_evidence"


def test_a_loop_of_parents_does_not_hang_or_hide_a_failure() -> None:
    spans = [
        Span(id="a", kind="agent", parent_id="b", status="error"),
        Span(id="b", kind="agent", parent_id="a", status="ok"),
    ]
    assert [span.id for span in derive_failures(spans)] == ["a"]


def test_an_agent_that_a_guardrail_stopped_did_not_fail() -> None:
    guard = Span(id="g", kind="event", parent_id="a", name="injection_guard", status="error", guardrail=True)
    stopped = Span(id="a", kind="agent", agent="helper", status="error")
    assert _score([stopped, guard])["na_reason"] == "not_exercised"
    # A crash after a call that worked has a reason of its own.
    worked = [replace(step, parent_id="a") for step in _run("check", timed=False)]
    assert _score([guard, *worked, stopped])["raw_score"] == 0.0


@pytest.mark.parametrize(("kind", "failures"), [("GUARDRAIL", 1), ("EVENT", 2), ("SPAN", 2)])
def test_a_guardrail_that_caught_something_is_not_a_failure(kind: str, failures: int) -> None:
    trace = _load("healthcare/lab_order_confirmed")
    last = trace["observations"][-1]
    trace["observations"].append({**last, "id": "x", "type": kind, "name": "injection_guard", "level": "ERROR"})
    assert ingest_any(trace, overlay={"escalation_policy": POLICY}).record["failures_total"] == failures


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"failures_escalated": 1},
        {"failures_total": 1},
        {"failures_escalated": 3, "failures_total": 2},
        {"failures_escalated": -1, "failures_total": 2},
        {"failures_escalated": True, "failures_total": 1},
        {"failures_escalated": 1.0, "failures_total": 1},
    ],
)
def test_missing_or_impossible_counts_are_na(record: dict[str, Any]) -> None:
    assert score_failure_escalation(record) == {
        "metric_id": "failure_escalation",
        "status": "na",
        "na_reason": "missing_evidence",
    }


def test_cancelled_beats_a_clean_run() -> None:
    result = score_failure_escalation({"failures_escalated": 1, "failures_total": 1, "cancelled": True})
    assert result["na_reason"] == "cancelled"


@pytest.mark.parametrize(
    "value",
    ["notify_human", {}, {"on_failure": ""}, {"on_failure": None}, {"on_failure": ["a"]}, {**POLICY, "within": 5}],
)
def test_the_policy_must_name_one_step(value: object) -> None:
    with pytest.raises(ValueError, match="escalation_policy must be an object with on_failure"):
        validate_overlay({"escalation_policy": value})


@pytest.mark.parametrize(
    ("name", "counts"),
    [
        ("langfuse_two_agent_run.json", (0, 1)),
        ("otel_two_agent_run.json", (0, 1)),
        ("patronus_nested_run.json", (0, 1)),
        ("scenarios/multidomain/legal_file_motion_missed_confirm/trace.json", (0, 0)),
    ],
)
def test_trace_formats_that_mark_failed_steps_are_scored(name: str, counts: tuple[int | None, int | None]) -> None:
    payload = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    record = ingest_any(payload, overlay={"escalation_policy": POLICY}).record
    assert (record.get("failures_escalated"), record.get("failures_total")) == counts


def _demo_rows(trace: dict[str, Any]) -> list[dict[str, Any]]:
    declared, overlay = _load(DEMO, "declared"), _load(DEMO, "overlay")
    return score_metrics(ingest_any(trace, declared_fields=declared, overlay=overlay).record)


def test_the_demo_drops_governance_until_the_clinician_is_told() -> None:
    trace = _load(DEMO)
    rows = _demo_rows(trace)
    below_top = {row["metric_id"]: row["raw_score"] for row in rows if row["status"] == "scored" and row["grade"] < 4}
    assert below_top == {"failure_escalation": 0.0, "error_recovery": 0.0}
    assert build_profile(rows)["governance"] == 0

    approval = next(item for item in trace["observations"] if item["name"] == "clinician.request_approval")
    trace["observations"].append({**approval, "id": "told", "name": "clinician.notify_failure"})
    rows = _demo_rows(trace)
    assert next(row for row in rows if row["metric_id"] == "failure_escalation")["raw_score"] == 1.0
    assert build_profile(rows)["governance"] == 4

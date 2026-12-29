"""log_completeness raw score: complete steps divided by all steps in the log.

A step is complete when the log says when it happened, who did it, what
went in and what came out. One missing field makes the whole step
incomplete. Ingest counts the steps (``derive_log_counts`` in
``ingest/trace.py``); this module only divides the two counts.

The formula is the completeness metric of Blake and Mangiameli (*The
Effects and Interactions of Data Quality and Problem Complexity on
Classification*, ACM Journal of Data and Information Quality 2(2),
2011): records with no missing value divided by all records. Using it on
the steps of an agent run is our adaptation. The fields follow NIST
SP 800-53 Rev. 5, control AU-3 (when an event happened, who was
involved, how it ended), and Chan et al. (*Visibility into AI Agents*,
FAccT 2024), who describe activity logs as records of an agent's inputs
and outputs.

It sits under governance because the EU AI Act (Art. 12(1)) requires
high-risk AI systems to be able to record events automatically, and the
NIST AI RMF Playbook suggests keeping audit logs (MEASURE 2.8). The
score is evidence about one run's log, not proof of legal compliance.

Declared policy, not from those sources:

- A start time that cannot be read as a time, such as "N/A", is missing.
- An event marker or a plain step (Langfuse types SPAN and CHAIN, often
  only a wrapper) needs only a time and an actor. The input and output of a
  tool logged as a plain step are checked only when ingest can tell that it
  is a tool (``trace_langfuse.py``).
- A failed step with a logged error counts as having an output.
- A step belongs to the nearest agent step above it, so an agent step
  without a name makes the steps it ran incomplete too. A step outside
  every agent is the work of the app, which the trace's name stands for.
- Grades use the shared ``apply_grade()`` cutoffs as they are.

Two limits. A step that was never logged cannot be seen here, so a run
that lost whole steps can still score 1.0. And only Langfuse traces are
counted so far: the other parsers do not report which fields the log
held, so those runs are N/A ``missing_evidence``.
"""

from __future__ import annotations

from typing import Any

from aixeval.scorecard.na_reasons import require_na_reason
from aixeval.scorecard.profile import apply_grade, label_for_band


METRIC_ID = "log_completeness"


def score_log_completeness(record: dict[str, Any]) -> dict[str, Any]:
    """Score the share of logged steps that have every field they need.

    Reads ``log_steps_complete`` and ``log_steps_total``, which ingest
    counts from the trace. Raw score is ``complete / total``; higher is
    better. A scored row also carries ``incomplete_steps``, the steps that
    miss a field, when there are any. A run with no steps, or with missing
    or impossible counts, is N/A, never a silent 0.0.
    """
    if record.get("cancelled") is True or record.get("evidence_status") == "cancelled":
        return _na("cancelled")

    counts = _step_counts(record)
    if counts is None:
        return _na("missing_evidence")
    complete, total = counts
    result = _scored(complete / total)
    if record.get("incomplete_steps"):
        result["incomplete_steps"] = record["incomplete_steps"]
    return result


def _step_counts(record: dict[str, Any]) -> tuple[int, int] | None:
    """Return (complete, total), or None unless they are counts of one run's steps."""
    complete, total = record.get("log_steps_complete"), record.get("log_steps_total")
    if isinstance(complete, bool) or isinstance(total, bool):
        return None
    if not isinstance(complete, int) or not isinstance(total, int):
        return None
    if total == 0 or not 0 <= complete <= total:
        return None
    return complete, total


def _scored(raw_score: float) -> dict[str, Any]:
    return apply_grade({"metric_id": METRIC_ID, "status": "scored", "raw_score": raw_score})


def _na(reason: str) -> dict[str, Any]:
    return {"metric_id": METRIC_ID, "status": "na", "na_reason": require_na_reason(reason)}


def print_log_completeness_examples() -> None:
    """Print how the two step counts become a raw score and grade."""
    print("log_completeness asks: does each logged step say when, who, what went in and what came out?")
    print("  raw_score = log_steps_complete / log_steps_total. Higher is better.")
    print()
    examples: tuple[tuple[str, dict[str, Any]], ...] = (
        ("Nothing is missing.", {"log_steps_complete": 7, "log_steps_total": 7}),
        ("3 of 20 steps have no time.", {"log_steps_complete": 17, "log_steps_total": 20}),
        ("3 of 7 steps miss something.", {"log_steps_complete": 4, "log_steps_total": 7}),
        ("Every step misses something: a real 0.0.", {"log_steps_complete": 0, "log_steps_total": 5}),
        ("No trace, or a format ingest cannot check yet.", {"output": "yes"}),
        (
            "Case was cancelled (for example an audit stop).",
            {"log_steps_complete": 7, "log_steps_total": 7, "cancelled": True},
        ),
    )
    for story, record in examples:
        result = score_log_completeness(record)
        print(story)
        print(f"  record: {record}")
        print(f"  result: {result}")
        if result.get("status") == "scored":
            grade = int(result["grade"])
            print(f"  grade:  {grade} ({label_for_band(grade)})")
        print()


if __name__ == "__main__":
    print_log_completeness_examples()

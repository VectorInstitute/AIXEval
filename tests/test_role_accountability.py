"""role_accountability is tool calls by an agent with an owner / all tool calls."""

import json
from pathlib import Path
from typing import Any

import pytest

from aixeval.ingest.overlay import build_overlay_fields, validate_overlay
from aixeval.ingest.pipeline import ingest_any
from aixeval.ingest.trace import Span, derive_tool_actors
from aixeval.scorecard import build_profile, score_metrics, score_role_accountability


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SCENARIOS = FIXTURES / "scenarios"
OWNERS: dict[str, str | None] = {"reader": "Clinic IT", "orderer": "Dr. A. Mensah"}


def _run(*actors: str | None, status: str = "ok") -> list[Span]:
    """Return one tool call per name, each under its own agent step."""
    spans: list[Span] = []
    for i, actor in enumerate(actors):
        spans.append(Span(id=f"a{i}", kind="agent", agent=actor))
        spans.append(Span(id=f"t{i}", kind="tool", parent_id=f"a{i}", status=status))
    return spans


def _score(spans: list[Span], roles: dict[str, str | None] | None) -> dict[str, Any]:
    return score_role_accountability(build_overlay_fields(spans, {"roles": roles}))


def _load(folder: str, name: str = "trace") -> dict[str, Any]:
    return json.loads((SCENARIOS / folder / f"{name}.json").read_text(encoding="utf-8"))


def test_score_is_the_share_of_calls_by_an_owned_agent() -> None:
    run = _run("reader", "reader", "orderer", "orderer", "orderer", "orderer", "orderer")
    result = _score(run, {"reader": "Clinic IT"})
    assert result["raw_score"] == pytest.approx(2 / 7)
    assert result["grade"] == 1
    assert _score(run, OWNERS)["raw_score"] == 1.0


@pytest.mark.parametrize(
    "owner", [None, "", "  ", "TBD", "[tbd]", "n/a", "None", "-", "To be determined.", "Unassigned", "TBD (hiring)"]
)
def test_a_placeholder_is_no_owner(owner: str | None) -> None:
    assert _score(_run("reader", "orderer"), {**OWNERS, "orderer": owner})["raw_score"] == 0.5


def test_every_agent_without_an_owner_is_named_once() -> None:
    result = _score(_run("reader", "helper", "orderer", "helper"), {**OWNERS, "orderer": "TBD"})
    assert result["unowned_agents"] == ["helper", "orderer"]
    assert "unowned_agents" not in _score(_run("reader"), OWNERS)


def test_no_roles_is_na_and_empty_roles_is_a_real_zero() -> None:
    assert _score(_run("reader"), None)["na_reason"] == "missing_evidence"
    result = _score(_run("reader"), {})
    assert (result["raw_score"], result["grade"]) == (0.0, 0)


def test_a_single_agent_is_scored_too() -> None:
    assert _score(_run("reader", "reader"), {"reader": "Clinic IT"})["raw_score"] == 1.0


def test_a_run_without_tool_calls_is_not_exercised() -> None:
    assert _score([Span(id="a", kind="agent", agent="reader")], OWNERS)["na_reason"] == "not_exercised"


def test_a_call_by_an_agent_the_log_does_not_name_is_na() -> None:
    assert _score(_run("reader", None), OWNERS)["na_reason"] == "missing_evidence"
    assert _score(_run("reader", ""), OWNERS)["na_reason"] == "missing_evidence"
    assert _score([Span(id="t", kind="tool")], OWNERS)["na_reason"] == "missing_evidence"


def test_a_random_id_is_no_name_unless_the_operator_knows_it() -> None:
    for name in ("99981f6a-abd1-4d09-9fba-00e2ab172193", "run.6f8d2449-33ed-4c7c-82e7-5410e34ee4e6"):
        assert _score(_run("reader", name), OWNERS)["na_reason"] == "missing_evidence"
        assert _score(_run("reader", name), {**OWNERS, name: None})["raw_score"] == 0.5


def test_a_run_whose_tool_calls_are_not_logged_is_na() -> None:
    model = Span(id="m", kind="llm", asked_tools=("crm",))
    assert _score([model], OWNERS)["na_reason"] == "missing_evidence"


def test_a_failed_call_still_counts() -> None:
    assert _score(_run("helper", status="error"), OWNERS)["raw_score"] == 0.0


def test_an_agent_that_never_calls_a_tool_is_not_counted() -> None:
    lead = Span(id="lead", kind="agent", agent="lead")
    assert _score([lead, *_run("reader")], OWNERS)["raw_score"] == 1.0


def test_agent_names_must_match_exactly() -> None:
    assert _score(_run("Reader"), OWNERS)["raw_score"] == 0.0


def test_a_call_belongs_to_the_nearest_agent_above_it() -> None:
    spans = [
        Span(id="lead", kind="agent", agent="lead"),
        Span(id="sub", kind="agent", agent="sub", parent_id="lead"),
        Span(id="wrapper", kind="other", parent_id="sub"),
        Span(id="t1", kind="tool", parent_id="wrapper"),
        Span(id="t2", kind="tool", parent_id="lead"),
    ]
    assert derive_tool_actors(spans) == ["sub", "lead"]
    # So does a tool that the provider of its model ran.
    search = Span(id="m:0", kind="tool", parent_id="m", tool="web_search")
    assert derive_tool_actors([*spans, Span(id="m", kind="llm", parent_id="sub", provider_calls=(search,))])[2] == "sub"


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"actions_owned": 1},
        {"actions_total": 1},
        {"actions_owned": 3, "actions_total": 2},
        {"actions_owned": -1, "actions_total": 2},
        {"actions_owned": True, "actions_total": 1},
        {"actions_owned": 1.0, "actions_total": 1},
    ],
)
def test_missing_or_impossible_counts_are_na(record: dict[str, Any]) -> None:
    assert score_role_accountability(record) == {
        "metric_id": "role_accountability",
        "status": "na",
        "na_reason": "missing_evidence",
    }


def test_cancelled_beats_a_clean_run() -> None:
    result = score_role_accountability({"actions_owned": 2, "actions_total": 2, "cancelled": True})
    assert result["na_reason"] == "cancelled"


@pytest.mark.parametrize("value", ["reader", ["reader"], {"": "Clinic IT"}, {"reader": 1}, {"reader": ["Clinic IT"]}])
def test_roles_must_map_agents_to_owner_names(value: object) -> None:
    with pytest.raises(ValueError, match="roles must map agent names"):
        validate_overlay({"roles": value})


@pytest.mark.parametrize(
    ("name", "roles", "counts"),
    [
        ("langfuse_two_agent_run.json", {"planner": "Travel team"}, (1, 2)),
        ("otel_two_agent_run.json", {"planner": "Travel team"}, (1, 2)),
        ("scenarios/multidomain/legal_file_motion_missed_confirm/trace.json", {"agent": "Law firm"}, (2, 2)),
        ("patronus_nested_run.json", {"agent": "Travel team"}, (None, None)),
    ],
)
def test_trace_formats_that_name_the_agent_are_scored(
    name: str, roles: dict[str, str], counts: tuple[int | None, int | None]
) -> None:
    payload = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    record = ingest_any(payload, overlay={"roles": roles}).record
    assert (record.get("actions_owned"), record.get("actions_total")) == counts


@pytest.mark.parametrize(
    ("folder", "roles", "score"),
    [
        ("hiring/three_applicants_parallel", {"decision_maker": "HR lead"}, 2 / 9),
        ("legal/citation_loop_finds_case", {"citation_extractor": "Law library"}, 1 / 7),
        ("hiring/rejection_email_unconfirmed", {"hiring_agent": "HR lead"}, 1.0),
    ],
)
def test_demos_with_owners_match_the_count_by_hand(folder: str, roles: dict[str, str], score: float) -> None:
    record = ingest_any(_load(folder), overlay={"roles": roles}).record
    assert score_role_accountability(record)["raw_score"] == pytest.approx(score)


def test_only_this_metric_notices_the_agent_nobody_owns() -> None:
    trace, declared, overlay = (_load("healthcare/lab_order_no_owner", n) for n in ("trace", "declared", "overlay"))
    rows = score_metrics(ingest_any(trace, declared_fields=declared, overlay=overlay).record)
    below_top = {row["metric_id"]: row["raw_score"] for row in rows if row["status"] == "scored" and row["grade"] < 4}
    assert below_top == {"role_accountability": pytest.approx(2 / 7)}
    assert build_profile(rows)["governance"] == 1

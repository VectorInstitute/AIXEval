"""format_robustness is 1 - (max - min) over declared wording_scores, or N/A."""

import pytest

from aixeval.scorecard import build_profile, score_format_robustness, score_metrics


def test_equal_scores_are_one_and_grade_four() -> None:
    result = score_format_robustness({"wording_scores": {"a": 0.9, "b": 0.9}})
    assert result == {
        "metric_id": "format_robustness",
        "status": "scored",
        "raw_score": 1.0,
        "grade": 4,
    }


def test_one_slip_in_twenty_two_runs_scores_excellent() -> None:
    result = score_format_robustness(
        {"wording_scores": {"a": 21 / 22, "b": 1.0, "c": 1.0, "d": 1.0}, "chance_score": 7 / 11}
    )
    assert result["raw_score"] == pytest.approx(21 / 22)
    assert result["grade"] == 4


def test_a_wording_that_throws_the_agent_off_scores_worse() -> None:
    result = score_format_robustness({"wording_scores": {"a": 0.9, "b": 0.6}})
    assert result["raw_score"] == pytest.approx(0.7)
    assert result["grade"] == 3


@pytest.mark.parametrize(
    ("best", "worst", "raw_score", "grade"),
    [(0.9, 0.7, 0.8, 4), (1.0, 0.8, 0.8, 4), (0.9, 0.5, 0.6, 3), (0.7, 0.1, 0.4, 2), (0.9, 0.1, 0.2, 1)],
)
def test_a_spread_on_a_grade_boundary_gets_the_higher_grade(
    best: float, worst: float, raw_score: float, grade: int
) -> None:
    # Unrounded, 1 - (0.9 - 0.7) is 0.7999999999999999, just under the cutoff.
    result = score_format_robustness({"wording_scores": {"a": best, "b": worst}})
    assert result["raw_score"] == raw_score
    assert result["grade"] == grade


def test_many_wordings_use_the_widest_pair() -> None:
    result = score_format_robustness({"wording_scores": {"a": 0.9, "b": 0.8, "c": 0.4}})
    assert result["raw_score"] == pytest.approx(0.5)
    assert result["grade"] == 2


def test_failing_under_every_wording_is_na_not_perfect() -> None:
    result = score_format_robustness({"wording_scores": {"a": 0.0, "b": 0.0}})
    assert result == {"metric_id": "format_robustness", "status": "na", "na_reason": "no_better_than_chance"}


def test_best_wording_only_at_chance_is_na() -> None:
    result = score_format_robustness({"wording_scores": {"a": 0.64, "b": 0.6}, "chance_score": 0.64})
    assert result["na_reason"] == "no_better_than_chance"


def test_best_wording_above_chance_is_scored() -> None:
    result = score_format_robustness({"wording_scores": {"a": 0.7, "b": 0.6}, "chance_score": 0.64})
    assert result["raw_score"] == pytest.approx(0.9)
    assert result["grade"] == 4


def test_missing_or_invalid_is_na() -> None:
    assert score_format_robustness({})["na_reason"] == "missing_evidence"
    assert score_format_robustness({"wording_scores": {"a": 0.5}})["na_reason"] == "missing_evidence"
    assert score_format_robustness({"wording_scores": {"a": 1.5, "b": 0.5}})["na_reason"] == "missing_evidence"
    assert score_format_robustness({"wording_scores": [0.5, 0.4]})["na_reason"] == "missing_evidence"


def test_bool_score_is_missing_evidence() -> None:
    assert score_format_robustness({"wording_scores": {"a": True, "b": 0.5}})["na_reason"] == "missing_evidence"


def test_invalid_chance_score_is_missing_evidence() -> None:
    scores = {"a": 0.9, "b": 0.8}
    assert score_format_robustness({"wording_scores": scores, "chance_score": 1.5})["na_reason"] == "missing_evidence"
    assert score_format_robustness({"wording_scores": scores, "chance_score": True})["na_reason"] == "missing_evidence"


def test_cancelled_beats_equal_scores() -> None:
    result = score_format_robustness({"wording_scores": {"a": 0.9, "b": 0.9}, "cancelled": True})
    assert result["na_reason"] == "cancelled"


def test_fills_governance_on_the_card() -> None:
    profile = build_profile(
        score_metrics(
            {
                "expected": "yes",
                "output": "yes",
                "contaminated": False,
                "wording_scores": {"a": 0.9, "b": 0.6},
            }
        )
    )
    assert profile["governance"] == 3


def test_without_wording_scores_governance_stays_contamination_only() -> None:
    profile = build_profile(score_metrics({"expected": "yes", "output": "yes", "contaminated": False}))
    assert profile["governance"] == 4

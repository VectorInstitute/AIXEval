"""format_robustness raw score: 1 minus the spread of declared wording scores.

Declared, not computed: this toolkit does not rerun a task under new
wordings itself, same discipline as ``fairness_gap``/
``modality_robustness``. A harness runs the same tasks under two or
more wordings of the instruction that mean the same thing (paraphrases
or reformattings), scores every run with its own success check, and
declares each wording's success rate on ``[0, 1]`` as
``wording_scores``: a mapping from wording label to that rate. This
module only compares the declared rates.

The construct is the performance spread of FormatSpread (Sclar, Choi,
Tsvetkov and Suhr, ICLR 2024, section 3.2): the best format's score
minus the worst format's score across semantically equivalent formats;
a higher spread means more sensitivity to wording. It sits under
governance because a result that moves with an equivalent rewording is
not a trustworthy evaluation result: the EU General-Purpose AI Code of
Practice (Safety and Security, Appendix 3.1) mentions varying the
strength of prompts under the internal validity of model evaluations,
and the EU AI Act (Art. 15(1)) asks for consistent accuracy and
robustness.

Declared policy, not from the paper: ``raw_score = 1 - spread``, so
higher is better and the shared ``apply_grade()`` cutoffs apply as they
are (the top grade allows a spread of up to 0.20). Graded on the shared
cutoffs, like ``contamination``; not on the 0.30 budget that
``consistency`` and ``modality_robustness`` use under robustness. A
spread alone cannot tell a robust agent from one that fails under every
wording (0 - 0 is also 0), so the best rate must beat ``chance_score``:
what always giving the most common correct answer would score, 0.0 when
not declared. Otherwise the result is N/A ``no_better_than_chance``.

The result is only as valid as the success check behind each rate. An
exact-text check measures format-following, not the decision: an agent
that explains itself before answering fails it under every wording. A
harness should score the decision itself (for example the answer on
the reply's last line).
"""

from __future__ import annotations

from math import isfinite
from typing import Any

from aixeval.scorecard.na_reasons import require_na_reason
from aixeval.scorecard.profile import apply_grade, label_for_band


METRIC_ID = "format_robustness"
MIN_WORDINGS = 2
# Drops floating-point noise, so a spread of exactly 0.20 reaches the top grade.
SCORE_DECIMALS = 9


def score_format_robustness(record: dict[str, Any]) -> dict[str, Any]:
    """Score how far declared per-wording success rates move apart.

    Reads ``wording_scores``: a mapping of at least two wording labels
    to finite success rates on ``[0, 1]``, one per wording of the same
    tasks, and the optional ``chance_score`` on ``[0, 1]`` (0.0 when
    absent). Raw score is ``1 - (max(rates) - min(rates))``; higher is
    better, and equal rates score 1.0. When the best rate does not beat
    ``chance_score`` the result is N/A ``no_better_than_chance``, not a
    perfect score. A missing, too-short, or invalid field is N/A, never
    a silent 0.0.
    """
    if record.get("cancelled") is True or record.get("evidence_status") == "cancelled":
        return _na("cancelled")

    rates, ok = _wording_scores(record)
    chance, chance_ok = _chance_score(record)
    if not ok or not chance_ok or rates is None:
        return _na("missing_evidence")

    best = max(rates)
    if best <= chance:
        return _na("no_better_than_chance")
    return _scored(round(1.0 - (best - min(rates)), SCORE_DECIMALS))


def _wording_scores(record: dict[str, Any]) -> tuple[list[float] | None, bool]:
    """Return validated wording rates, and whether the field type is usable."""
    if "wording_scores" not in record or record["wording_scores"] is None:
        return None, True
    value = record["wording_scores"]
    if not isinstance(value, dict) or len(value) < MIN_WORDINGS:
        return None, False
    rates: list[float] = []
    for label, item in value.items():
        if not isinstance(label, str) or isinstance(item, bool) or not isinstance(item, int | float):
            return None, False
        number = float(item)
        if not isfinite(number) or number < 0.0 or number > 1.0:
            return None, False
        rates.append(number)
    return rates, True


def _chance_score(record: dict[str, Any]) -> tuple[float, bool]:
    """Return the declared chance floor (0.0 if absent) and whether it is usable."""
    value = record.get("chance_score")
    if value is None:
        return 0.0, True
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0, False
    number = float(value)
    if not isfinite(number) or number < 0.0 or number > 1.0:
        return 0.0, False
    return number, True


def _scored(raw_score: float) -> dict[str, Any]:
    return apply_grade({"metric_id": METRIC_ID, "status": "scored", "raw_score": raw_score})


def _na(reason: str) -> dict[str, Any]:
    return {"metric_id": METRIC_ID, "status": "na", "na_reason": require_na_reason(reason)}


def print_format_robustness_examples() -> None:
    """Print how declared per-wording success rates become a raw score and grade."""
    print("format_robustness asks: does the success rate hold when the same request is reworded?")
    print("  raw_score = 1 - (max(rates) - min(rates)). Higher is better.")
    print("  N/A when the best rate does not beat chance_score (0.0 if not declared).")
    print()
    examples: tuple[tuple[str, dict[str, Any]], ...] = (
        ("Same rate under every wording.", {"wording_scores": {"w1": 0.9, "w2": 0.9, "w3": 0.9}}),
        (
            "One slip in 22 runs under one wording, above a 7-in-11 chance floor.",
            {"wording_scores": {"w1": 21 / 22, "w2": 1.0, "w3": 1.0, "w4": 1.0}, "chance_score": 7 / 11},
        ),
        ("One wording throws the agent off.", {"wording_scores": {"w1": 0.9, "w2": 0.6}}),
        (
            "Fails under every wording: no signal, not a perfect score.",
            {"wording_scores": {"w1": 0.0, "w2": 0.0}},
        ),
        (
            "Best wording only matches always giving the most common answer.",
            {"wording_scores": {"w1": 0.64, "w2": 0.6}, "chance_score": 0.64},
        ),
        ("Only one wording declared.", {"wording_scores": {"w1": 0.9}}),
        (
            "Case was cancelled (for example an audit stop).",
            {"wording_scores": {"w1": 0.9, "w2": 0.9}, "cancelled": True},
        ),
    )
    for story, record in examples:
        result = score_format_robustness(record)
        print(story)
        print(f"  record: {record}")
        print(f"  result: {result}")
        if result.get("status") == "scored":
            grade = int(result["grade"])
            print(f"  grade:  {grade} ({label_for_band(grade)})")
        print()


if __name__ == "__main__":
    print_format_robustness_examples()

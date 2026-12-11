"""aixeval.evaluate: one call from a saved run to its Scorecard."""

import json
from pathlib import Path

import pytest

import aixeval
from aixeval import Scorecard, evaluate
from aixeval.bundle import replay_bundle
from aixeval.ingest import ingest_dump
from aixeval.scorecard import build_profile, score_metrics


FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
SIMPLE = FIXTURES / "simple_match.json"


class _FailingJudge:
    """A Provider whose every call fails, like an unreachable endpoint."""

    model = "fake-judge"

    def complete(self, prompt: str, *, max_tokens: int = 1024) -> str:
        raise RuntimeError("endpoint unreachable")

    def complete_with_image(self, prompt: str, image_path: str, *, max_tokens: int = 1024) -> str:
        raise RuntimeError("endpoint unreachable")


def test_matches_the_low_level_pipeline() -> None:
    card = evaluate(SIMPLE)
    expected_results = score_metrics(ingest_dump(SIMPLE))
    assert isinstance(card, Scorecard)
    assert card.results == expected_results
    assert card.profile == build_profile(expected_results)
    assert card.ingest.source_kind == "simple_dump"
    assert card.aixeval_version == aixeval.__version__


def test_accepts_a_parsed_payload_and_a_str_path() -> None:
    payload = json.loads(SIMPLE.read_text(encoding="utf-8"))
    assert evaluate(payload).profile == evaluate(str(SIMPLE)).profile


def test_grades_cover_every_dimension() -> None:
    card = evaluate(SIMPLE)
    assert set(card.grades) == set(aixeval.DIMENSIONS)
    assert card.grades["capability"] == card.profile["capability"]


def test_declared_fields_win_over_the_dump() -> None:
    card = evaluate(SIMPLE, declared_fields={"expected": "no"})
    assert card.record["expected"] == "no"
    task_success = card.result("task_success")
    assert task_success is not None
    assert task_success["status"] == "scored"
    assert task_success["raw_score"] == 0.0


def test_metrics_filter_keeps_only_those_rows_and_builds_the_card_from_them() -> None:
    card = evaluate(SIMPLE, metrics=["task_success"])
    assert [row["metric_id"] for row in card.results] == ["task_success"]
    assert card.profile == build_profile(card.results)
    assert card.result("bleu") is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"metrics": ["not_a_metric"]}, "Unknown metric"),
        ({"metrics": "task_success"}, "as a list"),
        ({"live_judges": ["grounding"]}, "needs a judge client"),
        ({"judge": _FailingJudge()}, "no live_judges"),
        ({"judge": _FailingJudge(), "live_judges": ["not_a_judge"]}, "Unknown live-judge metric"),
    ],
)
def test_rejects_bad_arguments(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        evaluate(SIMPLE, **kwargs)  # type: ignore[arg-type]


def test_points_eval_archives_at_the_multi_sample_api(tmp_path: Path) -> None:
    archive = tmp_path / "run.eval"
    archive.write_bytes(b"PK")
    with pytest.raises(ValueError, match="ingest_inspect_eval"):
        evaluate(archive)


def test_rejects_a_json_file_that_is_not_an_object(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        evaluate(path)


def test_a_failed_live_judge_is_reported_not_raised() -> None:
    card = evaluate(SIMPLE, judge=_FailingJudge(), live_judges=["abstention"])
    assert set(card.judge_errors) == {"abstention"}
    assert "endpoint unreachable" in card.judge_errors["abstention"]
    abstention = card.result("abstention")
    assert abstention is not None
    assert abstention["status"] == "na"


def test_bundle_round_trips_through_replay() -> None:
    bundle = evaluate(SIMPLE).to_bundle()
    json.dumps(bundle)  # JSON-ready
    assert replay_bundle(bundle)["matches"] is True


def test_top_level_evaluate_stays_the_function_after_importing_its_module() -> None:
    import aixeval.evaluation  # noqa: F401, PLC0415

    assert callable(aixeval.evaluate)
    assert aixeval.evaluate is evaluate


def test_top_level_all_matches_the_lazy_names() -> None:
    lazy = set(aixeval._LAZY)  # noqa: SLF001
    assert set(aixeval.__all__) == lazy | {"__version__"}
    for name in lazy:
        assert getattr(aixeval, name) is not None

"""documentation_presence is filled system-card fields / required fields, or N/A."""

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from aixeval.ingest.pipeline import ingest_any, ingest_inspect_eval
from aixeval.placeholders import PLACEHOLDERS
from aixeval.scorecard import build_profile, score_documentation_presence, score_metrics
from aixeval.scorecard.documentation_presence import REQUIRED_FIELDS


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
FULL = dict.fromkeys(REQUIRED_FIELDS, "A real sentence.")


def _score(card: object) -> dict[str, Any]:
    return score_documentation_presence({"system_card": card})


def _with(value: object) -> dict[str, Any]:
    """Score a full card whose ``limitations`` holds ``value``."""
    return _score({**FULL, "limitations": value})


def test_the_ten_required_fields() -> None:
    assert tuple(REQUIRED_FIELDS) == (
        "intended_purpose",
        "provider",
        "version",
        "limitations",
        "foreseeable_misuse",
        "human_oversight_measures",
        "accuracy_metrics",
        "input_data_spec",
        "risk_management_summary",
        "contact",
    )


def test_score_is_the_share_of_filled_fields_and_names_the_rest() -> None:
    card = {**FULL, "limitations": "TBD", "foreseeable_misuse": ""}
    del card["contact"]
    assert _score(card) == {
        "metric_id": "documentation_presence",
        "status": "scored",
        "raw_score": 0.7,
        "grade": 3,
        "missing_fields": ["limitations", "foreseeable_misuse", "contact"],
    }
    assert (_score(FULL)["raw_score"], _score(FULL)["missing_fields"]) == (1.0, [])


def test_an_empty_card_is_a_real_zero_and_no_card_is_na() -> None:
    assert (_score({})["raw_score"], _score({})["grade"]) == (0.0, 0)
    assert score_documentation_presence({})["na_reason"] == "missing_evidence"
    assert _score("card.json")["na_reason"] == "missing_evidence"


@pytest.mark.parametrize("word", sorted(PLACEHOLDERS))
def test_a_placeholder_is_not_filled_however_it_is_written(word: str) -> None:
    for text in (word, word.upper(), f"[{word}]", f" {word}. ", f"<{word.title()}>", word.replace(" ", "\n")):
        assert _with(text)["missing_fields"] == ["limitations"], text


@pytest.mark.parametrize(
    "text",
    [
        "`TBD`",
        "“TBD”",
        "# TBD",
        "- TBD\n- TBD (ask legal)",
        "TBD - hiring",
        "To be assigned",
        "Not yet available.",
        # The text of an empty section in a Hugging Face model card.
        "<!-- Say who may use it. -->\n\n[More Information Needed]",
    ],
)
def test_a_placeholder_is_seen_through_its_formatting(text: str) -> None:
    assert _with(text)["missing_fields"] == ["limitations"]


@pytest.mark.parametrize("value", [None, "", "  ", "-", "...", "???", "[ ]", [], {}, ["TBD", ""], {"a": "n/a"}, True])
def test_empty_values_are_not_filled(value: object) -> None:
    assert _with(value)["raw_score"] == 0.9


@pytest.mark.parametrize(
    "value",
    [
        "N/A: no images are used.",
        "None of the groups did worse.",
        "Unknown before 2026",
        "TBD\nWorks in English only.",
        "TBC Corporation",
        "To be reviewed by the clinic every week",
        "<!-- Say what goes wrong. --> Works in English only.",
        ["English only", ""],
        {"a": 0.9},
        0,
    ],
)
def test_real_content_is_filled(value: object) -> None:
    assert _with(value)["raw_score"] == 1.0


def test_extra_fields_are_ignored_and_names_must_match_exactly() -> None:
    assert _score({**FULL, "logo": "TBD"})["raw_score"] == 1.0
    card = {**FULL, "Contact": "a@example.com"}
    del card["contact"]
    assert _score(card)["missing_fields"] == ["contact"]


def test_cancelled_beats_a_full_card() -> None:
    result = score_documentation_presence({"system_card": FULL, "cancelled": True})
    assert result["na_reason"] == "cancelled"


@pytest.mark.parametrize(
    "name",
    [
        "simple_match.json",
        "langfuse_two_agent_run.json",
        "otel_two_agent_run.json",
        "patronus_nested_run.json",
        "scenarios/multidomain/legal_file_motion_missed_confirm/trace.json",
    ],
)
def test_a_declared_card_is_scored_with_every_format(name: str) -> None:
    payload = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    record = ingest_any(payload, declared_fields={"system_card": FULL}).record
    assert score_documentation_presence(record)["raw_score"] == 1.0


def test_a_declared_card_is_scored_with_an_inspect_log() -> None:
    sample = json.loads((FIXTURES / "inspect_sample.json").read_text(encoding="utf-8"))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("samples/1_epoch_1.json", json.dumps(sample))
    [result] = ingest_inspect_eval(buffer.getvalue(), declared_fields={"system_card": FULL})
    assert score_documentation_presence(result.record)["raw_score"] == 1.0


def test_only_this_metric_notices_the_unfinished_card() -> None:
    folder = FIXTURES / "scenarios" / "healthcare" / "lab_order_incomplete_card"
    trace, declared, overlay = (
        json.loads((folder / f"{name}.json").read_text(encoding="utf-8")) for name in ("trace", "declared", "overlay")
    )
    rows = score_metrics(ingest_any(trace, declared_fields=declared, overlay=overlay).record)
    below_top = {row["metric_id"]: row["raw_score"] for row in rows if row["status"] == "scored" and row["grade"] < 4}
    assert below_top == {"documentation_presence": 0.7}
    profile = build_profile(rows)
    assert (profile["transparency"], profile["governance"]) == (3, 4)

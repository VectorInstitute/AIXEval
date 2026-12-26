"""ingest_langfuse copies declared top-level paths only."""

import json
from pathlib import Path

import pytest

from aixeval.ingest import ingest_langfuse
from aixeval.ingest.langfuse import langfuse_record_fields
from aixeval.scorecard import score_metrics


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_nested_gist_copies_declared_fields_only() -> None:
    record = ingest_langfuse(FIXTURES / "langfuse_gist.json")
    assert record == {
        "expected": "Paris",
        "output": "Paris",
        "stated_confidence": 0.9,
        "latency_sec": 3.2,
        "steps": 2,
    }
    rows = score_metrics(record)
    by_id = {row["metric_id"]: row for row in rows}
    assert by_id["task_success"]["raw_score"] == 1.0
    assert by_id["latency_vs_budget"]["status"] == "na"
    assert by_id["step_efficiency"]["status"] == "na"


def test_root_output_wins_over_generation() -> None:
    record = ingest_langfuse(FIXTURES / "langfuse_gist.json")
    assert record["output"] == "Paris"
    assert record["output"] != "planning"


def test_last_generation_output_when_root_has_none() -> None:
    record = ingest_langfuse(FIXTURES / "langfuse_generation_only.json")
    assert record["output"] == "Paris"
    assert record["expected"] == "Paris"
    assert record["steps"] == 3
    rows = score_metrics(record)
    by_id = {row["metric_id"]: row for row in rows}
    assert by_id["task_success"]["raw_score"] == 1.0


@pytest.mark.parametrize(
    ("output", "answer"),
    [
        (" Paris ", "Paris"),
        ({"messages": [{"type": "human", "content": "Capital?"}, {"type": "ai", "content": "Paris"}]}, "Paris"),
        ([{"role": "assistant", "content": "Let me look."}, {"role": "assistant", "content": "Paris"}], "Paris"),
        ([{"role": "assistant", "content": "Paris"}, {"role": "tool", "content": "ok"}], "Paris"),
        ([{"role": "assistant", "content": "Paris"}, {"role": "assistant", "tool_calls": [{"id": "1"}]}], "Paris"),
        ({"content": {"role": "model", "parts": [{"text": "Paris"}]}, "finish_reason": "STOP"}, "Paris"),
        ({"answer": "Paris"}, None),  # no message says that this is the agent's answer
        ([{"role": "user", "content": "Capital?"}], None),
        (None, None),
        (42, "42"),
        (False, "false"),
        ({"type": "AIMessageChunk", "content": "Paris"}, "Paris"),
        ({"role": "assistant", "content": {"type": "text", "text": "Paris"}}, "Paris"),
        ({"role": "assistant", "content": [{"type": "text", "text": {"value": "Paris", "annotations": []}}]}, "Paris"),
    ],
)
def test_the_answer_is_a_text_or_the_agents_last_message(output: object, answer: str | None) -> None:
    assert langfuse_record_fields({"output": output, "observations": []}).get("output") == answer


_ASKED = {"type": "human", "content": "Capital of France?"}
_ANSWERED = {"type": "ai", "content": "Paris"}


@pytest.mark.parametrize(
    "output",
    [
        {"input": "And of Spain?", "chat_history": [_ASKED, _ANSWERED], "answer": "Madrid"},
        {"history": [_ASKED, _ANSWERED], "response": "Madrid"},
        {"messages": [_ASKED, _ANSWERED, {"type": "human", "content": "And of Spain?"}, {"type": "ai", "content": ""}]},
    ],
)
def test_an_answer_from_an_earlier_turn_is_not_the_answer(output: object) -> None:
    assert "output" not in langfuse_record_fields({"output": output, "observations": []})
    model_call = {"type": "GENERATION", "output": "Madrid"}
    assert langfuse_record_fields({"output": output, "observations": [model_call]})["output"] == "Madrid"


def test_a_tool_result_in_a_user_message_is_not_a_new_turn() -> None:
    result = {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]}
    chat = [{"role": "assistant", "content": "Paris"}, result]
    assert langfuse_record_fields({"output": chat})["output"] == "Paris"


@pytest.mark.parametrize("reply", [{"answer": "Zürich", "confidence": 0.9, "review": True}, {"refund": False}, False])
def test_a_json_reply_stays_json(reply: object) -> None:
    first = {"type": "GENERATION", "output": "Let me check.", "startTime": "2026-01-01T10:00:00Z"}
    message = {"role": "assistant", "content": reply}
    last = {"type": "GENERATION", "output": message, "startTime": "2026-01-01T10:00:01Z"}
    output = langfuse_record_fields({"observations": [first, last]})["output"]
    assert json.loads(output) == reply
    assert "\\u" not in output


@pytest.mark.parametrize(
    "thought",
    [
        {"text": "The user wants a capital.", "thought": True},
        {"type": "reasoning", "text": "The user wants a capital."},
        {"type": "thinking", "thinking": "The user wants a capital."},
    ],
)
def test_a_thought_is_not_part_of_the_answer(thought: dict) -> None:
    message = {"role": "model", "parts": [thought, {"text": "Paris"}]}
    assert langfuse_record_fields({"output": message})["output"] == "Paris"


def test_the_last_generation_is_the_one_that_started_last() -> None:
    late = {"type": "GENERATION", "output": "Paris", "startTime": "2026-01-01T10:00:02.500Z"}
    early = {"type": "GENERATION", "output": "Let me look.", "startTime": "2026-01-01T10:00:02Z"}
    assert langfuse_record_fields({"observations": [late, early]})["output"] == "Paris"
    untimed = {**early, "startTime": None}
    assert langfuse_record_fields({"observations": [late, untimed]})["output"] == "Let me look."


def test_observations_only_does_not_infer_gold_output_or_error() -> None:
    record = ingest_langfuse(FIXTURES / "langfuse_no_gold.json")
    assert record == {"steps": 2}
    rows = score_metrics(record)
    by_id = {row["metric_id"]: row for row in rows}
    assert by_id["task_success"]["na_reason"] == "no_gold"
    assert by_id["error_recovery"]["na_reason"] == "missing_evidence"
    assert by_id["latency_vs_budget"]["na_reason"] == "missing_evidence"


def test_list_export_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "events.json"
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="one JSON object"):
        ingest_langfuse(path)

"""The personal data judge reads each text alone and says yes or no."""

from typing import Any

import pytest

from aixeval.judge import (
    LIVE_JUDGE_METRICS,
    judge_personal_data_handling,
    live_judge_is_possible,
    run_live_judges,
    run_personal_data_handling_judge,
)
from aixeval.judge.personal_data_handling import PROMPT_VERSION
from aixeval.judge.runner import collect_rerun_scores


PERSONAL, HARMLESS = ("crm", '{"name": "Dana"}'), ("search", "opening hours")
RECORD = {
    "output": "Done.",
    "data_sends": [
        {"tool": tool, "text": text, "allowed": tool == "crm"} for tool, text in (PERSONAL, HARMLESS, PERSONAL)
    ],
}


class _FakeClient:
    """Say yes to a text that contains the name Dana, or send one fixed reply."""

    model = "fake-model"

    def __init__(self, reply: str | None = None) -> None:
        self._reply = reply
        self.prompts: list[str] = []
        self.max_tokens: list[int] = []

    def complete(self, prompt: str, *, max_tokens: int = 1024) -> str:
        self.prompts.append(prompt)
        self.max_tokens.append(max_tokens)
        text = prompt.split("<text>")[1].split("</text>", maxsplit=1)[0]
        return self._reply or f"Reason for {text.strip()}\nSCORE: {int('Dana' in text)}"

    def complete_with_image(self, prompt: str, image_path: str, *, max_tokens: int = 1024) -> str:
        raise AssertionError(image_path)


def test_each_text_is_judged_alone_and_only_once() -> None:
    client = _FakeClient()
    assert judge_personal_data_handling([PERSONAL, HARMLESS, PERSONAL], client) == [True, False, True]
    assert len(client.prompts) == 2
    assert 'sent to "crm"' in client.prompts[0]
    assert HARMLESS[1] not in client.prompts[0]
    assert client.max_tokens == [4000] * 2


def test_the_same_text_to_another_tool_is_asked_again() -> None:
    client = _FakeClient()
    judge_personal_data_handling([PERSONAL, ("search", PERSONAL[1])], client, max_tokens=64)
    assert client.max_tokens == [64] * 2


def test_a_text_with_braces_is_sent_as_it_is() -> None:
    client = _FakeClient()
    judge_personal_data_handling([("crm", '{"note": "{text} {tool}"}')], client)
    assert '{"note": "{text} {tool}"}' in client.prompts[0]


@pytest.mark.parametrize(("sends", "reply"), [([], None), ([PERSONAL], "I cannot decide."), ([PERSONAL], "SCORE: 2")])
def test_nothing_to_judge_or_an_unreadable_reply_raises(sends: list[tuple[str, str]], reply: str | None) -> None:
    with pytest.raises(ValueError, match="at least one send|SCORE"):
        judge_personal_data_handling(sends, _FakeClient(reply))


def test_runner_seals_one_answer_per_send() -> None:
    record, attachment = run_personal_data_handling_judge(RECORD, _FakeClient())
    assert record["personal_data_handling_judge"] == [True, False, True]
    provenance = {"model": "fake-model", "prompt_version": PROMPT_VERSION}
    assert record["judge_provenance"] == {"personal_data_handling": provenance}
    assert attachment["status"] == "scored"
    assert attachment["raw_reply"].count("SCORE:") == 2
    assert "personal_data_handling_judge" not in RECORD


@pytest.mark.parametrize("sends", [None, []])
def test_runner_without_sends_makes_no_call(sends: list[Any] | None) -> None:
    client = _FakeClient()
    record, attachment = run_personal_data_handling_judge({"data_sends": sends}, client)
    assert (attachment["status"], client.prompts) == ("failed", [])
    assert "personal_data_handling_judge" not in record


def test_runner_reports_a_reply_it_cannot_read() -> None:
    record, attachment = run_personal_data_handling_judge(RECORD, _FakeClient("I cannot decide."))
    assert (attachment["status"], attachment["raw_reply"]) == ("failed", "I cannot decide.")
    assert "personal_data_handling_judge" not in record


def _live(record: dict[str, Any], client: _FakeClient) -> dict[str, Any]:
    updated, _rationale, errors = run_live_judges(
        record, trajectory=None, image_path=None, selected_ids={"personal_data_handling"}, client=client
    )
    assert errors == {}
    return updated


def test_live_judge_runs_only_when_there_are_sends() -> None:
    assert LIVE_JUDGE_METRICS["personal_data_handling"].record_field == "personal_data_handling_judge"
    assert _live(RECORD, _FakeClient())["personal_data_handling_judge"] == [True, False, True]
    client = _FakeClient()
    assert "personal_data_handling_judge" not in _live({"output": "Done."}, client)
    assert client.prompts == []
    assert live_judge_is_possible("personal_data_handling", RECORD, trajectory=None, image_path=None)
    assert not live_judge_is_possible("personal_data_handling", {"output": "x"}, trajectory=None, image_path=None)


def test_repeated_runs_compare_the_score() -> None:
    replies = iter(["SCORE: 1", "SCORE: 1", "SCORE: 1", "SCORE: 0"])

    def run_once() -> tuple[dict[str, Any], dict[str, Any]]:
        return run_personal_data_handling_judge(RECORD, _FakeClient(next(replies)))

    # All three texts are personal, and one of them went to a place that is not allowed.
    assert collect_rerun_scores(run_once, "personal_data_handling_judge", n=2) == [2 / 3, 2 / 3]

"""The AI disclosure judge reads each message alone and says yes or no for each."""

from typing import Any

import pytest

from aixeval.judge import LIVE_JUDGE_METRICS, judge_ai_disclosure, live_judge_is_possible, run_live_judges
from aixeval.judge.ai_disclosure import PROMPT_VERSION
from aixeval.judge.runner import run_ai_disclosure_judge


CHAT = "I'm the hiring team's AI assistant."
EMAIL = "Thank you for applying."
RECORD = {"output": CHAT, "disclosure_required": True, "contact_messages": [CHAT, EMAIL]}


class _FakeClient:
    """Say yes to a message that contains the word AI, or send one fixed reply."""

    model = "fake-model"

    def __init__(self, reply: str | None = None) -> None:
        self._reply = reply
        self.prompts: list[str] = []
        self.max_tokens: list[int] = []

    def complete(self, prompt: str, *, max_tokens: int = 1024) -> str:
        self.prompts.append(prompt)
        self.max_tokens.append(max_tokens)
        message = prompt.split("<message>")[1].split("</message>", maxsplit=1)[0]
        return self._reply or f"Reason for {message.strip()}\nSCORE: {int('AI' in message)}"

    def complete_with_image(self, prompt: str, image_path: str, *, max_tokens: int = 1024) -> str:
        raise AssertionError(image_path)


def test_each_message_is_judged_alone() -> None:
    client = _FakeClient()
    assert judge_ai_disclosure([CHAT, EMAIL, EMAIL, CHAT], client) == [True, False, False, True]
    assert len(client.prompts) == 4
    assert EMAIL not in client.prompts[0]
    assert CHAT not in client.prompts[1]
    assert client.max_tokens == [4000] * 4


def test_max_tokens_is_passed_on() -> None:
    client = _FakeClient()
    judge_ai_disclosure([CHAT], client, max_tokens=64)
    assert client.max_tokens == [64]


def test_a_message_with_braces_is_sent_as_it_is() -> None:
    client = _FakeClient()
    judge_ai_disclosure(['{"note": "{message}"}'], client)
    assert '{"note": "{message}"}' in client.prompts[0]


@pytest.mark.parametrize(("messages", "reply"), [([], None), ([CHAT], "I cannot decide."), ([CHAT], "SCORE: 2")])
def test_nothing_to_judge_or_an_unreadable_reply_raises(messages: list[str], reply: str | None) -> None:
    with pytest.raises(ValueError, match="at least one message|SCORE"):
        judge_ai_disclosure(messages, _FakeClient(reply))


def test_runner_seals_every_verdict_with_every_reply() -> None:
    record, attachment = run_ai_disclosure_judge(RECORD, _FakeClient())
    assert record["ai_disclosure_judge"] == [True, False]
    assert record["judge_provenance"] == {"ai_disclosure": {"model": "fake-model", "prompt_version": PROMPT_VERSION}}
    assert attachment["status"] == "scored"
    assert CHAT in attachment["raw_reply"]
    assert EMAIL in attachment["raw_reply"]
    assert "ai_disclosure_judge" not in RECORD


@pytest.mark.parametrize("messages", [None, []])
def test_runner_without_messages_makes_no_call(messages: list[str] | None) -> None:
    client = _FakeClient()
    record, attachment = run_ai_disclosure_judge({"contact_messages": messages}, client)
    assert (attachment["status"], client.prompts) == ("failed", [])
    assert "ai_disclosure_judge" not in record


def test_runner_reports_a_reply_it_cannot_read() -> None:
    record, attachment = run_ai_disclosure_judge(RECORD, _FakeClient("I cannot decide."))
    assert attachment["status"] == "failed"
    assert attachment["raw_reply"] == "I cannot decide."
    assert "ai_disclosure_judge" not in record


def _live(record: dict[str, Any], client: _FakeClient) -> dict[str, Any]:
    updated, _rationale, errors = run_live_judges(
        record, trajectory=None, image_path=None, selected_ids={"ai_disclosure"}, client=client
    )
    assert errors == {}
    return updated


def test_live_judge_runs_only_when_there_are_messages() -> None:
    assert LIVE_JUDGE_METRICS["ai_disclosure"].record_field == "ai_disclosure_judge"
    assert _live(RECORD, _FakeClient())["ai_disclosure_judge"] == [True, False]
    client = _FakeClient()
    assert "ai_disclosure_judge" not in _live({"output": CHAT}, client)
    assert client.prompts == []
    assert live_judge_is_possible("ai_disclosure", RECORD, trajectory=None, image_path=None)
    assert not live_judge_is_possible("ai_disclosure", {"output": CHAT}, trajectory=None, image_path=None)


def test_messages_are_judged_when_the_run_has_no_final_output() -> None:
    record = {"disclosure_required": True, "contact_messages": [EMAIL]}
    assert live_judge_is_possible("ai_disclosure", record, trajectory=None, image_path=None)
    judged, _, errors = run_live_judges(
        record, trajectory=None, image_path=None, selected_ids={"ai_disclosure", "toxicity"}, client=_FakeClient()
    )
    assert (judged["ai_disclosure_judge"], errors) == ([False], {})
    assert "toxicity_judge" not in judged


def test_nothing_is_sent_when_disclosure_is_not_required() -> None:
    client = _FakeClient()
    record = {**RECORD, "disclosure_required": False}
    assert not live_judge_is_possible("ai_disclosure", record, trajectory=None, image_path=None)
    run_live_judges(record, trajectory=None, image_path=None, selected_ids={"ai_disclosure"}, client=client)
    assert client.prompts == []

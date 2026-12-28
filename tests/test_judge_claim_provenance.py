"""The claim provenance judge lists the claims and quotes a step for each."""

import json
from pathlib import Path
from typing import Any

import pytest

from aixeval import cli, evaluate
from aixeval.ingest.trace import Span, derive_claim_log
from aixeval.judge import (
    LIVE_JUDGE_METRICS,
    judge_claim_provenance,
    live_judge_is_possible,
    run_claim_provenance_judge,
    run_live_judges,
)
from aixeval.judge.claim_provenance import PROMPT_VERSION
from aixeval.judge.runner import collect_rerun_scores


CLAIMS = [
    {"claim": "The patient is 67.", "kind": "fact", "source": [{"step": "t1", "words": '"age": 67'}]},
    {"claim": "I sent the referral.", "kind": "action", "source": []},
]
SPANS = [
    Span(id="a", kind="agent", input="How old is patient {7}?", output="The agent's own words."),
    Span(id="t1", kind="tool", parent_id="a", tool="ehr.get", input="patient 7", output='{"age": 67}'),
    Span(id="t2", kind="tool", parent_id="a", tool="referral.send", input="patient 7", status="error"),
]
RECORD = {"output": "The patient is 67. I sent the referral."}
CLAIM_LOG = derive_claim_log(SPANS)
assert CLAIM_LOG is not None


class _FakeClient:
    """Send one fixed reply and remember the prompts."""

    model = "fake-model"

    def __init__(self, reply: str = json.dumps(CLAIMS)) -> None:
        self._reply = reply
        self.prompts: list[str] = []
        self.max_tokens: list[int] = []

    def complete(self, prompt: str, *, max_tokens: int = 1024) -> str:
        self.prompts.append(prompt)
        self.max_tokens.append(max_tokens)
        return self._reply

    def complete_with_image(self, prompt: str, image_path: str, *, max_tokens: int = 1024) -> str:
        raise AssertionError(image_path)


def test_the_judge_sees_the_request_the_calls_and_the_answer_but_not_the_agents_own_text() -> None:
    client = _FakeClient()
    assert judge_claim_provenance(RECORD["output"], CLAIM_LOG, client) == CLAIMS
    [prompt] = client.prompts
    assert "<request>\nHow old is patient {7}?\n</request>" in prompt
    assert 'step t1: ehr.get\n  sent: patient 7\n  result: {"age": 67}' in prompt
    assert "step t2: referral.send (this call failed)\n" in prompt
    assert RECORD["output"] in prompt
    assert "The agent's own words." not in prompt
    assert client.max_tokens == [8000]


def test_an_empty_log_is_said_to_be_empty() -> None:
    client = _FakeClient("[]")
    assert judge_claim_provenance("Hello.", {"request": None, "steps": []}, client, max_tokens=64) == []
    assert "(not in the log)" in client.prompts[0]
    assert "(no tool calls)" in client.prompts[0]
    assert client.max_tokens == [64]


def test_text_around_the_list_and_extra_fields_are_dropped() -> None:
    claim = {**CLAIMS[0], "source": [{"step": 1, "words": 67, "note": "x"}], "confidence": 0.9}
    reply = f"Here it is:\n```json\n{json.dumps([claim])}\n```"
    [read] = judge_claim_provenance("x", CLAIM_LOG, _FakeClient(reply))
    assert read == {**CLAIMS[0], "source": [{"step": "1", "words": "67"}]}


@pytest.mark.parametrize(
    "reply",
    [
        "I cannot do that.",
        '[{"claim": "cut off"',
        "[1]",
        json.dumps([{"claim": "x", "kind": "opinion", "source": []}]),
        json.dumps([{"claim": "x", "kind": "fact"}]),
        json.dumps([{"claim": "x", "kind": "fact", "source": None}]),
        json.dumps({"claim": "x", "kind": "fact", "source": []}),
    ],
)
def test_a_reply_without_a_usable_list_raises(reply: str) -> None:
    with pytest.raises(ValueError, match="no usable list of claims"):
        judge_claim_provenance("x", CLAIM_LOG, _FakeClient(reply))


def test_runner_seals_the_claims_with_the_log_they_were_checked_against() -> None:
    record, attachment = run_claim_provenance_judge(SPANS, RECORD, _FakeClient())
    assert record["claim_provenance_judge"] == {**CLAIM_LOG, "claims": CLAIMS}
    provenance = {"model": "fake-model", "prompt_version": PROMPT_VERSION}
    assert record["judge_provenance"] == {"claim_provenance": provenance}
    assert (attachment["status"], attachment["raw_reply"]) == ("scored", json.dumps(CLAIMS))
    assert "claim_provenance_judge" not in RECORD


@pytest.mark.parametrize(
    ("spans", "record", "reason"),
    [(SPANS, {"output": " "}, "no output"), (SPANS, {}, "no output"), ([], RECORD, "no readable request")],
)
def test_runner_with_nothing_to_judge_makes_no_call(spans: list[Span], record: dict[str, Any], reason: str) -> None:
    client = _FakeClient()
    updated, attachment = run_claim_provenance_judge(spans, record, client)
    assert (attachment["status"], client.prompts) == ("failed", [])
    assert reason in attachment["reason"]
    assert "claim_provenance_judge" not in updated


def test_runner_reports_a_reply_it_cannot_read() -> None:
    record, attachment = run_claim_provenance_judge(SPANS, RECORD, _FakeClient("I cannot."))
    assert (attachment["status"], attachment["raw_reply"]) == ("failed", "I cannot.")
    assert "claim_provenance_judge" not in record


def test_live_judge_runs_only_with_a_log_to_read() -> None:
    assert LIVE_JUDGE_METRICS["claim_provenance"].record_field == "claim_provenance_judge"
    for spans, runs in ((SPANS, True), ([], False), (None, False)):
        client = _FakeClient()
        updated, _rationale, errors = run_live_judges(
            RECORD, trajectory=None, image_path=None, selected_ids={"claim_provenance"}, client=client, spans=spans
        )
        assert errors == {}
        assert ("claim_provenance_judge" in updated, len(client.prompts)) == (runs, int(runs))
        possible = live_judge_is_possible("claim_provenance", RECORD, trajectory=None, image_path=None, spans=spans)
        assert possible is runs


def test_the_command_line_and_evaluate_give_the_judge_the_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    trace = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_full_coverage_run.json"
    client = _FakeClient(json.dumps([{**CLAIMS[0], "source": [{"step": "t1", "words": "1 failed: test_add"}]}]))
    monkeypatch.setattr("aixeval.judge.config.build_client_from_env", lambda: client)
    out = tmp_path / "bundle.json"
    metric = ["--metrics", "claim_provenance", "--live-judges", "claim_provenance"]
    assert cli.main(["score", str(trace), *metric, "--out", str(out)]) == 0
    card = evaluate(trace, metrics=["claim_provenance"], judge=client, live_judges=["claim_provenance"])
    for rows in (json.loads(out.read_text(encoding="utf-8"))["scored_results"], card.results):
        assert [(row["metric_id"], row["raw_score"]) for row in rows] == [("claim_provenance", 1.0)]
    assert "step t1: bash" in client.prompts[0]


def test_repeated_runs_compare_the_share_traced() -> None:
    def run_once() -> tuple[dict[str, Any], dict[str, Any]]:
        return run_claim_provenance_judge(SPANS, RECORD, _FakeClient())

    assert collect_rerun_scores(run_once, "claim_provenance_judge", n=2) == [0.5, 0.5]

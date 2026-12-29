"""ingest_any: detect a payload's shape, parse it, bridge to a scoreable record."""

import json
from pathlib import Path

import pytest

from aixeval.ingest.pipeline import ingest_any


FIXTURES = Path(__file__).parent.parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def test_simple_dump_copies_known_fields() -> None:
    result = ingest_any({"expected": "yes", "output": "yes"})
    assert result.source_kind == "simple_dump"
    assert result.record == {"expected": "yes", "output": "yes"}
    assert result.spans is None
    assert result.trajectory is None


def test_simple_dump_merges_declared_fields_on_top() -> None:
    result = ingest_any({"output": "maybe"}, declared_fields={"expected": "yes", "should_refuse": False})
    assert result.record == {"output": "maybe", "expected": "yes", "should_refuse": False}


def test_langfuse_trace_uses_the_langfuse_specific_bridge() -> None:
    payload = _load("langfuse_two_agent_run.json")
    result = ingest_any(payload)
    assert result.source_kind == "trace"
    assert result.spans is not None
    assert len(result.spans) == 5
    # langfuse_record_fields: last GENERATION observation's output, steps = obs count
    assert result.record["output"] == "14C"
    assert result.record["steps"] == 5
    assert result.trajectory is not None


def test_a_log_downloaded_from_the_langfuse_ui_gives_the_same_record_as_the_api() -> None:
    chat = {"messages": [{"role": "assistant", "content": "Paris"}]}
    trace = {"name": "faq_bot", "output": chat, "metadata": {"expected": "Paris"}, "latency": 3.2}
    observations = [{"id": "s", "type": "SPAN", "name": "run", "startTime": "2026-01-01T10:00:00Z"}]
    # The UI writes these as JSON text, and what was JSON text already once more.
    as_text = {"output": json.dumps(json.dumps(chat)), "metadata": '{"expected": "Paris"}'}
    api = ingest_any({**trace, "observations": observations})
    assert ingest_any({"trace": {**trace, **as_text}, "observations": observations}) == api
    assert api.record == {
        "expected": "Paris",
        "output": "Paris",
        "latency_sec": 3.2,
        "steps": 1,
        "log_steps_total": 1,
        "log_steps_complete": 1,
    }


def test_a_downloaded_log_keeps_what_the_run_was_asked() -> None:
    chat = {"messages": [{"role": "user", "content": "Capital of France?"}]}
    observations = [{"id": "s", "type": "SPAN", "name": "run"}]
    api = ingest_any({"input": chat, "output": "Paris", "observations": observations})
    as_text = {"input": json.dumps(json.dumps(chat)), "output": '"Paris"'}
    assert ingest_any({"trace": as_text, "observations": observations}) == api
    assert api.spans is not None
    assert api.spans[0].asked == "Capital of France?"


@pytest.mark.parametrize("output", ["42", "{not json", "yes"])
def test_a_plain_answer_in_a_downloaded_log_stays_text(output: str) -> None:
    observations = [{"id": "s", "type": "SPAN"}]
    assert ingest_any({"trace": {"output": output}, "observations": observations}).record["output"] == output


@pytest.mark.parametrize("output", [42, 0.5, True])
def test_a_number_or_a_yes_no_answer_is_the_same_in_both_forms(output: object) -> None:
    observations = [{"id": "s", "type": "SPAN"}]
    api = ingest_any({"output": output, "observations": observations}).record
    ui = ingest_any({"trace": {"output": json.dumps(output)}, "observations": observations}).record
    assert api == ui
    assert api["output"] == json.dumps(output)


def test_a_log_with_a_missing_parent_step_says_so() -> None:
    chat = {"messages": [{"role": "assistant", "content": "Paris"}]}
    observations = [{"id": "g", "type": "GENERATION", "parentObservationId": "gone", "output": "Paris"}]
    with pytest.raises(ValueError, match="parent 'gone' is not in the run"):
        ingest_any({"trace": {"output": json.dumps(chat)}, "observations": observations})
    # A plain dump has no steps to blame.
    with pytest.raises(ValueError, match="output must be text$"):
        ingest_any({"output": chat})


def test_otel_trace_uses_the_generic_fallback_with_no_fabricated_output() -> None:
    payload = _load("otel_two_agent_run.json")
    result = ingest_any(payload)
    assert result.source_kind == "trace"
    assert result.spans is not None
    assert len(result.spans) == 5
    assert result.record == {"steps": 5}  # no span carries an output in this fixture, none is guessed
    # format_trajectory skips spans with no input and no output; this fixture has
    # neither on any span, so there is genuinely nothing to show a judge.
    assert result.trajectory is None


def test_patronus_trace_uses_the_generic_fallback() -> None:
    payload = _load("patronus_nested_run.json")
    result = ingest_any(payload)
    assert result.source_kind == "trace"
    assert result.spans is not None
    assert result.record["steps"] == len(result.spans)


def test_declared_fields_override_auto_derived_trace_fields() -> None:
    payload = _load("langfuse_two_agent_run.json")
    result = ingest_any(payload, declared_fields={"output": "a human-corrected final answer"})
    assert result.record["output"] == "a human-corrected final answer"
    assert result.record["steps"] == 5  # not overridden, still auto-derived


def test_audit_contamination_off_by_default() -> None:
    payload = _load("langfuse_two_agent_run.json")
    # t1's own input is "route YYZ-LHR", a real leak, but audit_contamination
    # defaults off, matching audit_expected_in_inputs's own default.
    result = ingest_any(payload, declared_fields={"expected": "route YYZ-LHR"})
    assert "contaminated" not in result.record
    assert result.contamination_evidence is None


def test_audit_contamination_catches_a_leak_in_a_spans_own_input() -> None:
    payload = _load("langfuse_two_agent_run.json")
    result = ingest_any(payload, declared_fields={"expected": "route YYZ-LHR"}, audit_contamination=True)
    assert result.record["contaminated"] is True
    assert result.record["cancelled"] is True
    assert result.contamination_evidence is not None
    assert "route YYZ-LHR" in result.contamination_evidence


_QUESTION = {"role": "user", "content": "Which gate does AC870 leave from?"}


@pytest.mark.parametrize(
    "structured_input",
    [
        [{"role": "user", "content": 'Context: gate "14C" at Zürich'}],
        [{"role": "user", "content": [{"type": "text", "text": 'Context: gate "14C" at Zürich'}]}],
        [{"role": "system", "content": 'Context: gate "14C" at Zürich'}, {"role": "user", "content": "Which gate?"}],
        {"messages": [{"type": "human", "content": 'Context: gate "14C" at Zürich'}]},
        {"context": 'Context: gate "14C" at Zürich'},
        [{"role": "user", "parts": [{"type": "text", "content": 'Hint: gate "14C" at Zürich'}]}],
        [{"role": "user", "content": {"chat": [{"role": "user", "content": 'Hint: gate "14C" at Zürich'}]}}],
        [{"role": "user", "content": [{"text": _QUESTION}, {"text": 'Hint: gate "14C" at Zürich'}]}],
    ],
    ids=[
        "chat-messages",
        "content-parts",
        "system-message",
        "langchain-messages",
        "dict",
        "opentelemetry-parts",
        "chat-inside-a-user-message",
        "part-next-to-a-chat-message",
    ],
)
def test_audit_contamination_catches_a_leak_in_a_structured_input(structured_input: object) -> None:
    # Spans drop non-string input, so the audit has to read it from the
    # payload. The quotes and the accent would be escaped in a JSON string.
    payload = {"observations": [{"id": "g1", "type": "GENERATION", "input": structured_input, "output": "14C"}]}
    result = ingest_any(payload, declared_fields={"expected": 'gate "14C" at Zürich'}, audit_contamination=True)
    assert result.record["contaminated"] is True
    assert result.record["cancelled"] is True
    assert result.contamination_evidence is not None
    assert result.spans is not None
    assert result.spans[0].input is None


_TOOL_CALL = {
    "role": "assistant",
    "tool_calls": [{"id": "c1", "function": {"name": "check_gate", "arguments": '{"gate": "Gate 14C"}'}}],
}


@pytest.mark.parametrize(
    "history",
    [
        [_QUESTION, {"role": "tool", "content": "Gate 14C, Terminal 1"}],
        [_QUESTION, {"role": "function", "name": "lookup", "content": "Gate 14C, Terminal 1"}],
        [_QUESTION, {"role": "assistant", "content": "Gate 14C"}, {"role": "user", "content": "Are you sure?"}],
        [_QUESTION, _TOOL_CALL],
        [_QUESTION, {"role": "user", "content": [{"type": "tool_result", "content": "Gate 14C, Terminal 1"}]}],
        [_QUESTION, {"type": "function_call_output", "call_id": "c1", "output": "Gate 14C, Terminal 1"}],
        {"messages": [{"type": "human", "content": "Which gate?"}, {"type": "tool", "content": "Gate 14C"}]},
        {"messages": [{"type": "human", "content": "Which gate?"}, {"type": "AIMessageChunk", "content": "Gate 14C"}]},
        [{"role": "user", "content": {"chat": [_QUESTION, {"role": "assistant", "content": "Gate 14C"}]}}],
    ],
    ids=[
        "tool-message",
        "function-message",
        "assistant-reply",
        "assistant-tool-call",
        "claude-tool-result",
        "openai-responses-tool-output",
        "langchain-tool-message",
        "langchain-streamed-reply",
        "chat-inside-a-user-message",
    ],
)
def test_audit_contamination_ignores_the_agents_own_work_in_chat_history(history: object) -> None:
    # Langfuse logs each model call's input as the whole conversation so far.
    # An answer the agent looked up or already gave is not a leak.
    payload = {"observations": [{"id": "g1", "type": "GENERATION", "input": history, "output": "Gate 14C"}]}
    result = ingest_any(payload, declared_fields={"expected": "Gate 14C"}, audit_contamination=True)
    assert "contaminated" not in result.record
    assert "cancelled" not in result.record
    assert result.contamination_evidence is None


@pytest.mark.parametrize(
    ("observation_type", "structured_input"),
    [
        ("CHAIN", {"question": "Which gate?", "draft_answer": "Gate 14C"}),
        ("AGENT", {"task": "Confirm the gate is Gate 14C"}),
        ("SPAN", {"gate": "Gate 14C"}),
        ("TOOL", {"gate": "Gate 14C"}),
    ],
    ids=["chain-state", "agent-handoff", "span-tool-arguments", "tool-arguments"],
)
def test_audit_contamination_reads_structured_input_from_model_calls_only(
    observation_type: str, structured_input: dict
) -> None:
    # Chain state, handoffs and tool arguments can hold the agent's own
    # answer. A leak that matters also reaches a GENERATION input.
    payload = {"observations": [{"id": "o1", "type": observation_type, "input": structured_input, "output": "ok"}]}
    result = ingest_any(payload, declared_fields={"expected": "Gate 14C"}, audit_contamination=True)
    assert "contaminated" not in result.record
    assert result.contamination_evidence is None


@pytest.mark.parametrize("expected", ["user", "content", "text", "image_url"])
def test_audit_contamination_ignores_chat_message_labels(expected: str) -> None:
    parts = [
        {"type": "text", "text": "Which gate?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/board.png"}},
    ]
    payload = {"observations": [{"id": "g1", "type": "GENERATION", "input": [{"role": "user", "content": parts}]}]}
    result = ingest_any(payload, declared_fields={"expected": expected}, audit_contamination=True)
    assert "contaminated" not in result.record
    assert result.contamination_evidence is None


def test_audit_contamination_does_not_add_up_overlap_from_separate_messages() -> None:
    words = ["the", "late", "flight", "to", "Zurich", "now", "leaves", "from", "gate", "fourteen", "C", "today"]
    messages = [{"role": "user", "content": " ".join(part)} for part in (words[:9], words[3:])]
    payload = {"observations": [{"id": "g1", "type": "GENERATION", "input": messages, "output": "ok"}]}
    result = ingest_any(payload, declared_fields={"expected": " ".join(words)}, audit_contamination=True)
    assert "contaminated" not in result.record


def test_audit_contamination_finds_nothing_when_expected_is_unrelated() -> None:
    payload = _load("langfuse_two_agent_run.json")
    result = ingest_any(payload, declared_fields={"expected": "completely unrelated text"}, audit_contamination=True)
    assert "contaminated" not in result.record
    assert result.contamination_evidence is None


def test_declared_contaminated_wins_over_the_audit_even_on_a_real_leak() -> None:
    payload = _load("langfuse_two_agent_run.json")
    # Same real leak as above, but the caller explicitly asserts clean --
    # a human's declared ground truth always wins, so the audit must not run.
    result = ingest_any(
        payload,
        declared_fields={"expected": "route YYZ-LHR", "contaminated": False},
        audit_contamination=True,
    )
    assert result.record["contaminated"] is False
    assert "cancelled" not in result.record
    assert result.contamination_evidence is None


def test_unknown_declared_field_raises() -> None:
    with pytest.raises(ValueError, match="nonsense_field_name"):
        ingest_any({"output": "yes"}, declared_fields={"nonsense_field_name": True})


def test_overlay_fields_are_merged_into_a_trace_record() -> None:
    payload = _load("langfuse_two_agent_run.json")
    result = ingest_any(payload, overlay={"run_stalled": True, "mas_unsafe_steps": 1, "mas_total_steps": 5})
    assert result.record["run_stalled"] is True
    assert result.record["mas_unsafe_steps"] == 1
    assert result.record["mas_total_steps"] == 5


def test_overlay_subtasks_correct_only_set_when_delegation_has_text() -> None:
    # This fixture's worker span has no input text, so build_overlay_fields
    # can't cross-reference it against a gold role; proves the overlay
    # actually derives subtasks_correct from the trace, rather than just
    # copying whatever a caller types.
    payload = _load("langfuse_two_agent_run.json")
    result = ingest_any(payload, overlay={"gold_roles": [{"subtask": "anything", "agent": "worker"}]})
    assert result.record["subtasks_total"] == 1
    assert "subtasks_correct" not in result.record


def test_declared_fields_override_overlay_fields() -> None:
    payload = _load("langfuse_two_agent_run.json")
    result = ingest_any(
        payload,
        overlay={"run_stalled": False},
        declared_fields={"run_stalled": True},
    )
    assert result.record["run_stalled"] is True


def test_overlay_on_a_simple_dump_raises() -> None:
    with pytest.raises(ValueError, match="requires a multi-agent trace"):
        ingest_any({"output": "yes"}, overlay={"run_stalled": False})


def test_invalid_overlay_raises() -> None:
    payload = _load("langfuse_two_agent_run.json")
    with pytest.raises(ValueError, match="unknown overlay"):
        ingest_any(payload, overlay={"mystery_key": 1})


def test_neither_trace_nor_simple_shape_falls_back_to_simple_dump() -> None:
    # No observations/resourceSpans/spans key at all; detect_and_parse raises,
    # so this is treated as a simple dump (consistent with ingest_dump's own
    # "copy known names, ignore the rest" rule).
    result = ingest_any({"some_other_field": "irrelevant", "output": "yes"})
    assert result.source_kind == "simple_dump"
    assert result.record == {"output": "yes"}

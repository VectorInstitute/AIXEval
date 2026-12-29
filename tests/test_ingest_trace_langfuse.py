"""Langfuse export -> normalized spans, tested on a synthetic committed fixture."""

import json
from pathlib import Path

import pytest

from aixeval.ingest.trace import (
    derive_agents,
    derive_faults,
    derive_guardrail_counts,
    derive_messages,
    derive_stall_evidence,
)
from aixeval.ingest.trace_langfuse import parse_langfuse_trace


_FIXTURE = Path(__file__).parent.parent / "fixtures" / "langfuse_two_agent_run.json"


def _payload() -> dict:
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))


def test_kinds_and_parents_come_from_observation_type_and_parent_id() -> None:
    spans = {s.id: s for s in parse_langfuse_trace(_payload())}
    assert spans["a1"].kind == "agent"
    assert spans["t1"].kind == "tool"
    assert spans["l1"].kind == "llm"
    assert spans["a2"].parent_id == "a1"
    assert spans["a1"].parent_id is None


def test_agent_identity_is_the_metadata_attribute_not_the_name_wrapper() -> None:
    spans = {s.id: s for s in parse_langfuse_trace(_payload())}
    assert spans["a1"].agent == "planner"
    assert spans["a2"].agent == "worker"
    assert spans["t1"].agent is None


def test_name_template_is_the_fallback_when_metadata_is_missing() -> None:
    payload = _payload()
    payload["observations"][0]["metadata"] = {}
    spans = {s.id: s for s in parse_langfuse_trace(payload)}
    assert spans["a1"].agent == "planner"


@pytest.mark.parametrize(
    ("name", "metadata", "agent"),
    [
        ("planner", None, "planner"),  # all that the Langfuse SDK writes
        ("invoke_agent planner", None, "planner"),
        ("agent_run [planner]", None, "planner"),
        ("call 7", {"attributes": {"gen_ai.agent.name": "planner"}}, "planner"),
        ("call 7", {"attributes.gen_ai.agent.name": "planner"}, "planner"),
        ("planner", {"attributes": {"gen_ai.agent.name": ""}}, "planner"),
        ("agent_run", None, None),
        ("agent_run []", {"attributes": "lost"}, None),
        ("invoke_agent", {}, None),
        (None, None, None),
    ],
)
def test_an_agent_name_is_read_wherever_a_log_puts_it(name: str | None, metadata: object, agent: str | None) -> None:
    payload = _payload()
    payload["observations"][0].update(name=name, metadata=metadata)
    assert parse_langfuse_trace(payload)[0].agent == agent


@pytest.mark.parametrize(
    ("name", "metadata"),
    [
        ("get_weather", None),
        ("execute_tool get_weather", None),
        ("execute_tool get_weather", {"attributes": {"gen_ai.tool.name": "get_weather"}}),
        ("running tool: get_weather", {"attributes": {"tool.name": "get_weather"}}),
        ("tool", {"attributes.gen_ai.tool.name": "get_weather"}),
    ],
)
def test_a_tool_name_is_read_wherever_a_log_puts_it(name: str, metadata: object) -> None:
    payload = _payload()
    payload["observations"][1].update(name=name, metadata=metadata)
    span = parse_langfuse_trace(payload)[1]
    assert (span.tool, span.name) == ("get_weather", name)


@pytest.mark.parametrize(
    ("step", "kind", "tool"),
    [
        # As in the public example logs of Agno, Koog and BeeAI.
        (
            {"name": "search", "attributes": {"openinference.span.kind": "TOOL", "tool.name": "search"}},
            "tool",
            "search",
        ),
        ({"name": "tool.Search", "attributes": {"gen_ai.tool.name": "Search"}}, "tool", "Search"),
        ({"name": "tool.search.start-12", "attributes": {"openinference.span.kind": "TOOL"}}, "other", None),
        ({"name": "update-12", "attributes": {"openinference.span.kind": "AGENT", "tool.name": "x"}}, "other", None),
        ({"name": "execute_tool pay", "attributes": {"gen_ai.operation.name": "execute_tool"}}, "tool", "pay"),
        ({"name": "chat", "attributes": {"gen_ai.operation.name": "chat", "gen_ai.tool.name": "x"}}, "other", None),
        ({"name": "search"}, "other", None),
    ],
)
def test_a_tool_logged_as_a_plain_step_is_a_tool(step: dict, kind: str, tool: str | None) -> None:
    item = {"id": "s", "type": "SPAN", "name": step["name"], "metadata": {"attributes": step.get("attributes")}}
    [span] = parse_langfuse_trace({"observations": [item]})
    assert (span.kind, span.tool) == (kind, tool)
    # A call whose tool the log does not name is not lost without a word.
    assert span.asked_tools == (("",) if step["name"].endswith("start-12") else ())


@pytest.mark.parametrize(
    "reply",
    [
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "search", "arguments": "{}"}}]},
        {"content": "", "additional_kwargs": {"tool_calls": [{"function": {"name": "search"}}]}},
        {"choices": [{"message": {"tool_calls": [{"function": {"name": "search"}}]}}]},
        {"content": {"parts": [{"function_call": {"name": "search", "args": {}}}]}},
        {"output": [{"type": "function_call", "name": "search", "arguments": {"name": "Dana"}}]},
        [{"role": "assistant", "content": [{"type": "tool_use", "name": "search", "input": {"q": 1}}]}],
    ],
)
def test_a_plain_step_named_like_a_tool_the_model_asked_for_is_that_call(reply: object) -> None:
    model = {"id": "m", "type": "GENERATION", "name": "chat", "output": reply}
    step = {"id": "s", "type": "SPAN", "name": "search"}
    asked, call = parse_langfuse_trace({"observations": [model, step]})
    assert (asked.asked_tools, call.kind, call.tool) == (("search",), "tool", "search")
    # When the call itself is logged as a tool, the step around it is not a second one.
    logged = {"id": "t", "type": "TOOL", "name": "search", "parentObservationId": "s"}
    kinds = [span.kind for span in parse_langfuse_trace({"observations": [model, step, logged]})]
    assert kinds == ["llm", "other", "tool"]


@pytest.mark.parametrize(
    ("part", "tool"),
    [
        ({"type": "web_search_call", "status": "completed", "action": {"query": "Dana"}}, "web_search"),
        ({"type": "mcp_call", "name": "mail", "arguments": "{}"}, "mail"),
        ({"type": "server_tool_use", "name": "web_search", "input": {"query": "Dana"}}, "web_search"),
    ],
)
def test_a_tool_that_the_models_provider_ran_is_read_from_the_reply(part: dict, tool: str) -> None:
    reply = [{"id": "ws1", **part}, {"type": "message", "role": "assistant", "content": "Done."}]
    # It is no step of the log, so it is not counted as one.
    [span] = parse_langfuse_trace({"observations": [{"id": "m", "type": "GENERATION", "output": reply}]})
    [call] = span.provider_calls
    assert (call.kind, call.tool, call.parent_id) == ("tool", tool, "m")


def test_the_error_of_a_failed_step_is_kept() -> None:
    step = {"id": "t", "type": "TOOL", "name": "pay", "level": "ERROR", "statusMessage": "card declined"}
    assert parse_langfuse_trace({"observations": [step]})[0].error == "card declined"
    assert parse_langfuse_trace({"observations": [{**step, "level": "WARNING"}]})[0].error is None


def test_level_maps_to_status() -> None:
    spans = {s.id: s for s in parse_langfuse_trace(_payload())}
    assert spans["a1"].status == "ok"
    assert spans["a2"].status == "error"
    assert spans["t2"].status == "error"


def test_non_string_input_is_dropped_not_stringified() -> None:
    spans = {s.id: s for s in parse_langfuse_trace(_payload())}
    assert spans["a1"].input is None
    assert spans["t1"].input == "route YYZ-LHR"


@pytest.mark.parametrize(
    ("value", "logged"),
    [
        ("route YYZ-LHR", True),
        ([{"role": "user", "content": "route YYZ-LHR"}], True),
        ({}, True),  # a call with no arguments
        ("", False),
        (None, False),
    ],
)
def test_has_input_and_has_output_say_whether_anything_was_logged(value: object, logged: bool) -> None:
    payload = _payload()
    payload["observations"][1].update(input=value, output=value)
    span = {s.id: s for s in parse_langfuse_trace(payload)}["t1"]
    assert (span.has_input, span.has_output) == (logged, logged)


CHAT = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": [{"type": "text", "text": "Is it open?"}, {"type": "image_url", "image_url": "x"}]},
    {"role": "assistant", "content": "Let me look."},
    {"role": "tool", "content": "closed"},
]
RESULT = '{"role": "tool", "content": "closed"}'
RESULT_OF_OPENAI = '{"type": "function_call_output", "output": "no"}'
RESULT_OF_ANTHROPIC = '{"type": "tool_result", "content": "no"}'


@pytest.mark.parametrize(
    ("value", "asked"),
    [
        ("Is it open?", "Is it open?"),
        (CHAT, f"Be brief.\nIs it open?\n{RESULT}"),
        ({"messages": CHAT, "limit": 3}, f"Be brief.\nIs it open?\n3\n{RESULT}"),
        ([CHAT[1], {"type": "function_call_output", "output": "no"}], f"Is it open?\n{RESULT_OF_OPENAI}"),
        ([{"role": "user", "content": [{"type": "tool_result", "content": "no"}]}], RESULT_OF_ANTHROPIC),
        ([{"role": "user", "parts": [{"type": "text", "content": "Is it open?"}]}], "Is it open?"),  # OpenTelemetry
        ({"new_message": {"role": "user", "parts": [{"text": "Is it open?"}]}}, "Is it open?"),  # Google ADK
        ({"messages": [{"type": "human", "content": "Is it open?"}, {"type": "ai", "content": "No."}]}, "Is it open?"),
        ({"args": ["Is it open?"], "kwargs": {}}, "Is it open?"),
        ([{"role": "assistant", "content": "Let me look."}], None),
        ({}, None),
        (" ", None),
    ],
)
def test_asked_holds_everything_but_the_words_of_the_agent(value: object, asked: str | None) -> None:
    payload = _payload()
    payload["observations"][3]["input"] = value
    assert parse_langfuse_trace(payload)[3].asked == asked


def test_the_instructions_can_stand_in_the_output_of_a_model() -> None:
    # As OpenAI's Responses API gives them, in the public example log of its Agents SDK.
    model = {"id": "m", "type": "GENERATION", "input": "Is it open?", "output": {"instructions": "Be brief."}}
    assert parse_langfuse_trace({"observations": [model]})[0].asked == "Be brief.\nIs it open?"
    assert parse_langfuse_trace({"observations": [{**model, "type": "SPAN"}]})[0].asked == "Is it open?"


def test_the_input_of_the_trace_comes_before_the_input_of_its_first_step() -> None:
    payload = _payload()
    payload["observations"][0]["input"] = {"args": ["trip 7"]}
    assert parse_langfuse_trace(payload)[0].asked == "trip 7"
    spans = parse_langfuse_trace({**payload, "input": "Book me a flight."})
    assert [span.asked for span in spans if span.parent_id is None] == ["Book me a flight."]
    assert spans[3].asked == "choose a window seat"


def test_source_type_keeps_the_langfuse_type_string() -> None:
    spans = {s.id: s for s in parse_langfuse_trace(_payload())}
    assert spans["l1"].source_type == "GENERATION"


def test_only_tool_spans_carry_the_tool_name() -> None:
    spans = parse_langfuse_trace(_payload())
    assert {span.id: span.tool for span in spans if span.kind == "tool"} == {"t1": "search_flights", "t2": "seat_map"}
    assert all(span.tool is None for span in spans if span.kind != "tool")


def test_every_span_keeps_its_logged_name() -> None:
    payload = _payload()
    assert [span.name for span in parse_langfuse_trace(payload)] == [item["name"] for item in payload["observations"]]


def test_event_observations_use_their_name_as_source_type_not_the_bare_type() -> None:
    # Langfuse's own type values ("EVENT"/"GUARDRAIL") only ever say "this is
    # an event", same OTel convention (span-event "name" field), confirmed
    # working via test_span_events_become_event_spans_with_the_event_name_as_source_type
    # in test_ingest_trace_otel.py. Before this, Langfuse-shaped traces had no
    # way to produce a fault_injected/guardrail span at all: kind and
    # source_type were both derived from the same bare `type` field, so a
    # literal type="fault_injected" would map to kind="other" (unrecognized),
    # and type="EVENT" would give source_type="EVENT" (not the specific kind).
    payload = _payload()
    payload["observations"].append(
        {
            "id": "ev1",
            "type": "EVENT",
            "name": "fault_injected",
            "parentObservationId": "a2",
            "level": "DEFAULT",
            "statusMessage": None,
            "input": None,
            "output": "a fault was injected here",
            "startTime": "2026-10-01T10:00:06Z",
            "endTime": "2026-10-01T10:00:06Z",
            "metadata": {},
        }
    )
    spans = {s.id: s for s in parse_langfuse_trace(payload)}
    assert spans["ev1"].kind == "event"
    assert spans["ev1"].source_type == "fault_injected"
    assert derive_faults(parse_langfuse_trace(payload)) == [{"span_id": "ev1", "agent": None}]


def test_derivations_run_on_parsed_spans() -> None:
    spans = parse_langfuse_trace(_payload())
    assert derive_agents(spans) == [
        {"id": "planner", "steps": 1},
        {"id": "worker", "steps": 2},
    ]
    assert {"sender": "planner", "recipient": "worker", "text": None} in derive_messages(spans)
    assert derive_faults(spans) == []
    assert derive_guardrail_counts(spans) == {}
    assert derive_stall_evidence(spans, threshold=2) == []


def test_missing_observations_list_is_rejected() -> None:
    with pytest.raises(ValueError, match="no observations list"):
        parse_langfuse_trace({"id": "x"})


def test_observation_without_id_is_rejected() -> None:
    with pytest.raises(ValueError, match="no id"):
        parse_langfuse_trace({"observations": [{"type": "TOOL"}]})


def test_dangling_parent_is_rejected() -> None:
    payload = _payload()
    payload["observations"][1]["parentObservationId"] = "ghost"
    with pytest.raises(ValueError, match="not in the run"):
        parse_langfuse_trace(payload)

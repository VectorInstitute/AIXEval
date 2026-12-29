"""OTLP JSON -> normalized spans, tested on a synthetic committed fixture.

The same two-agent run is also in fixtures/langfuse_two_agent_run.json.
Both parsers should give the same derivations for it.
"""

import json
from pathlib import Path

import pytest

from aixeval.ingest.trace import (
    derive_agents,
    derive_faults,
    derive_messages,
)
from aixeval.ingest.trace_langfuse import parse_langfuse_trace
from aixeval.ingest.trace_otel import parse_otel_trace


_FIXTURES = Path(__file__).parent.parent / "fixtures"


def _otel_payload() -> dict:
    return json.loads((_FIXTURES / "otel_two_agent_run.json").read_text(encoding="utf-8"))


def _langfuse_payload() -> dict:
    return json.loads((_FIXTURES / "langfuse_two_agent_run.json").read_text(encoding="utf-8"))


def test_kinds_and_parents_follow_the_genai_operation_name() -> None:
    spans = {s.id: s for s in parse_otel_trace(_otel_payload())}
    assert spans["a1a1a1a1a1a1a1a1"].kind == "agent"
    assert spans["t1t1t1t1t1t1t1t1"].kind == "tool"
    assert spans["l1l1l1l1l1l1l1l1"].kind == "llm"
    assert spans["a2a2a2a2a2a2a2a2"].parent_id == "a1a1a1a1a1a1a1a1"
    assert spans["a1a1a1a1a1a1a1a1"].parent_id is None


def test_agent_identity_is_the_gen_ai_agent_name_attribute() -> None:
    spans = {s.id: s for s in parse_otel_trace(_otel_payload())}
    assert spans["a1a1a1a1a1a1a1a1"].agent == "planner"
    assert spans["a2a2a2a2a2a2a2a2"].agent == "worker"
    assert spans["t1t1t1t1t1t1t1t1"].agent is None


def test_spans_and_events_keep_their_logged_names() -> None:
    payload = _otel_payload()
    payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["events"] = [{"name": "pii_filter"}]
    names = [span.name for span in parse_otel_trace(payload)]
    assert names[:3] == ["invoke_agent planner", "pii_filter", "execute_tool search_flights"]


def test_tool_name_is_the_attribute_or_else_the_span_name() -> None:
    payload = _otel_payload()
    tool = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][1]
    names = {span.id: span.tool for span in parse_otel_trace(payload)}
    assert names["t1t1t1t1t1t1t1t1"] == "search_flights"
    assert names["a1a1a1a1a1a1a1a1"] is None
    tool["name"] = "lookup"
    assert {span.id: span.tool for span in parse_otel_trace(payload)}["t1t1t1t1t1t1t1t1"] is None
    tool["attributes"].append({"key": "gen_ai.tool.name", "value": {"stringValue": "find_flights"}})
    assert {span.id: span.tool for span in parse_otel_trace(payload)}["t1t1t1t1t1t1t1t1"] == "find_flights"


@pytest.mark.parametrize(
    ("attributes", "tool"),
    [
        ({"openinference.span.kind": "TOOL", "tool.name": "pay"}, "pay"),
        ({"openinference.span.kind": "TOOL"}, None),
        ({"gen_ai.tool.name": "pay"}, "pay"),
    ],
)
def test_a_tool_step_without_an_operation_name_is_a_tool(attributes: dict[str, str], tool: str | None) -> None:
    listed = [{"key": key, "value": {"stringValue": value}} for key, value in attributes.items()]
    step = {"traceId": "t", "spanId": "s", "name": "step", "attributes": listed}
    [span] = parse_otel_trace({"resourceSpans": [{"scopeSpans": [{"spans": [step]}]}]})
    assert (span.kind, span.tool) == ("tool", tool)


@pytest.mark.parametrize(
    ("attributes", "asked"),
    [
        ({"gen_ai.response.finish_reasons": ["tool_calls"]}, ("",)),
        ({"gen_ai.response.finish_reasons": ["stop"]}, ()),
        (
            {
                "gen_ai.response.finish_reasons": ["tool_use"],
                "gen_ai.output.messages": '[{"role": "assistant", "parts": [{"type": "tool_call", "name": "pay"}]}]',
            },
            ("pay",),
        ),
        ({"llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "pay"}, ("pay",)),
        ({"gen_ai.output.messages": "cut off ["}, ()),
    ],
)
def test_a_model_step_says_that_it_asked_for_a_tool(attributes: dict[str, object], asked: tuple[str, ...]) -> None:
    def write(value: object) -> dict[str, object]:
        if isinstance(value, list):
            return {"arrayValue": {"values": [write(item) for item in value]}}
        return {"stringValue": value}

    listed = [{"key": key, "value": write(value)} for key, value in attributes.items()]
    operation = {"key": "gen_ai.operation.name", "value": write("chat")}
    step = {"traceId": "t", "spanId": "s", "name": "chat", "attributes": [operation, *listed]}
    [span] = parse_otel_trace({"resourceSpans": [{"scopeSpans": [{"spans": [step]}]}]})
    assert span.asked_tools == asked


def test_the_extra_step_google_adk_logs_for_parallel_calls_is_no_call() -> None:
    names = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "(merged tools)"}
    listed = [{"key": key, "value": {"stringValue": value}} for key, value in names.items()]
    step = {"traceId": "t", "spanId": "s", "name": "execute_tool (merged)", "attributes": listed}
    [span] = parse_otel_trace({"resourceSpans": [{"scopeSpans": [{"spans": [step]}]}]})
    assert (span.kind, span.tool) == ("other", None)


def test_status_codes_map_to_ok_and_error() -> None:
    spans = {s.id: s for s in parse_otel_trace(_otel_payload())}
    assert spans["a1a1a1a1a1a1a1a1"].status == "ok"
    assert spans["a2a2a2a2a2a2a2a2"].status == "error"


def test_delegation_text_is_left_empty_not_guessed() -> None:
    spans = parse_otel_trace(_otel_payload())
    assert all(s.input is None and s.output is None for s in spans if s.kind == "agent")


def test_span_events_become_event_spans_with_the_event_name_as_source_type() -> None:
    payload = _otel_payload()
    worker = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][2]
    worker["events"] = [{"name": "fault_injected", "timeUnixNano": "1788280805500000000"}]
    spans = parse_otel_trace(payload)
    assert derive_faults(spans) == [{"span_id": "a2a2a2a2a2a2a2a2:event:0", "agent": None}]


def test_otel_and_langfuse_give_the_same_derivations_for_the_same_run() -> None:
    otel = parse_otel_trace(_otel_payload())
    langfuse = parse_langfuse_trace(_langfuse_payload())
    assert derive_agents(otel) == derive_agents(langfuse)
    assert derive_messages(otel) == derive_messages(langfuse)


def test_two_trace_ids_in_one_payload_are_rejected() -> None:
    payload = _otel_payload()
    payload["resourceSpans"][0]["scopeSpans"][0]["spans"][1]["traceId"] = "ffffffffffffffffffffffffffffffff"
    with pytest.raises(ValueError, match="one run is one trace"):
        parse_otel_trace(payload)


def test_missing_resource_spans_is_rejected() -> None:
    with pytest.raises(ValueError, match="no resourceSpans"):
        parse_otel_trace({})

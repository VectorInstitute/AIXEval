"""Normalized multi-agent trace model and the derivations metrics read from it.

Source parsers (Langfuse, OpenTelemetry, Patronus/TRAIL) map into ``Span``.
Everything below works on that shape alone, so no metric depends on a
source format. Derivations are pure functions of the span list. Ground
truth that no trace carries (gold roles, fault containment, baselines)
is not here.

Adding a new source means writing one function, ``payload -> list[Span]``,
and registering it in ``detect_and_parse``. Each source's own kind
vocabulary and shape differ enough (a flat list, OTLP's triple nesting,
Patronus's recursive tree) that a single declarative mapping can't absorb
all three, so each parser keeps its own walk, sharing only ``text_or_none``
and the ``Span``/derivation contract below.
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


KINDS: frozenset[str] = frozenset({"agent", "tool", "llm", "delegation", "message", "event", "other"})
STATUSES: frozenset[str] = frozenset({"ok", "error"})
# Kinds whose log should say what went in and what came out. An event marker
# or a wrapper span ("other") only marks a point in the run.
CONTENT_KINDS: frozenset[str] = KINDS - {"event", "other"}
# Langfuse step types that do real work, though they are of kind "other".
CONTENT_TYPES: frozenset[str] = frozenset({"RETRIEVER", "EMBEDDING", "EVALUATOR"})
FAULT_EVENT_TYPE = "fault_injected"
GUARDRAIL_EVENT_TYPE = "guardrail"
# What Langfuse and OpenInference both call a step that searched documents.
RETRIEVER_TYPE = "RETRIEVER"
# A step of kind "other" that judges the run, so its text is no answer to the user.
_EVALUATOR_TYPE = "EVALUATOR"
# An address with a name before it, as in ``HR Team <hr@example.com>``.
_NAMED_ADDRESS = re.compile(r"<([^<>\s]+@[^<>\s]+)>\s*$")
_QUOTED_NAME = re.compile(r'"[^"]*"(?=\s*<)')


def text_or_none(value: object) -> str | None:
    """Keep string values only. Shared by every parser; non-strings are dropped."""
    return value if isinstance(value, str) else None


@dataclass(frozen=True)
class Span:
    """One normalized span. ``kind`` and ``status`` are checked on construction.

    ``input`` and ``output`` keep text only. ``has_input`` and ``has_output``
    say whether the log held anything there, text or not. They stay ``None``
    when the source's parser does not report it. ``tool`` is the called
    tool's name, on tool spans whose log and parser give one.
    ``asked_tools`` are the tools this step shows were called, when it is
    not that call itself, such as a model's reply that asks for one; "" is
    one without a name. ``provider_calls`` are the tool calls that the
    model's provider ran itself, such as a web search: only the reply shows
    them. ``name`` is the step's own name as logged, for any kind.
    ``guardrail`` marks an event that is a guardrail's check, where an error
    means it caught something. ``arguments`` are the inputs of a tool call
    or document search, when the log holds them as an object and not as
    text. ``result`` is what it gave back, when the log holds that as
    anything but text. ``error`` is what the log says went wrong, apart from
    the output. ``asked`` is everything the step was given but the agent's
    own words, such as the user's messages in a chat, when the parser
    reports it.
    """

    id: str
    kind: str
    parent_id: str | None = None
    agent: str | None = None
    status: str | None = None
    source_type: str | None = None
    input: str | None = None
    output: str | None = None
    start: str | None = None
    end: str | None = None
    has_input: bool | None = None
    has_output: bool | None = None
    tool: str | None = None
    asked_tools: tuple[str, ...] = ()
    provider_calls: tuple[Span, ...] = ()
    name: str | None = None
    guardrail: bool = False
    arguments: dict[str, Any] | None = None
    result: object = None
    error: str | None = None
    asked: str | None = None

    def __post_init__(self) -> None:
        """Reject an unknown kind or status before it reaches a derivation."""
        if self.kind not in KINDS:
            msg = f"span {self.id!r}: unknown kind {self.kind!r}"
            raise ValueError(msg)
        if self.status is not None and self.status not in STATUSES:
            msg = f"span {self.id!r}: unknown status {self.status!r}"
            raise ValueError(msg)


def validate_spans(spans: list[Span]) -> None:
    """Check ids are unique and every parent_id points at a span in the run."""
    ids = [span.id for span in spans]
    duplicates = sorted({sid for sid, count in Counter(ids).items() if count > 1})
    if duplicates:
        msg = f"duplicate span id(s): {', '.join(duplicates)}"
        raise ValueError(msg)
    known = set(ids)
    for span in spans:
        if span.parent_id is not None and span.parent_id not in known:
            msg = f"span {span.id!r}: parent {span.parent_id!r} is not in the run"
            raise ValueError(msg)


def _by_id(spans: list[Span]) -> dict[str, Span]:
    return {span.id: span for span in spans}


def _steps_above(span: Span, index: dict[str, Span]) -> Iterator[Span]:
    """Yield the steps above ``span``, nearest first.

    Stops at a step it has seen, since a broken log can hold a loop of parents.
    """
    seen = {span.id}
    above = index.get(span.parent_id) if span.parent_id else None
    while above is not None and above.id not in seen:
        yield above
        seen.add(above.id)
        above = index.get(above.parent_id) if above.parent_id else None


def _nearest_agent_ancestor(span: Span, index: dict[str, Span]) -> str | None:
    """Return the agent owning ``span``: its own, else the nearest ancestor's."""
    current: Span | None = span
    while current is not None:
        if current.kind == "agent" and current.agent:
            return current.agent
        current = index.get(current.parent_id) if current.parent_id else None
    return None


def _step_actor(span: Span, index: dict[str, Span], run_name: str | None = None) -> str | None:
    """Return who did ``span``: its own name if it is an agent, else the agent above it.

    Unlike ``_nearest_agent_ancestor``, an agent span without a name is not
    skipped: crediting the next agent up would hide the missing name. A step
    with no agent above it is the work of the app itself, so of ``run_name``.
    """
    for step in (span, *_steps_above(span, index)):
        if step.kind == "agent":
            return step.agent or None
    return span.agent or run_name


def step_label(span: Span) -> str:
    """Return a step's name and id, so that a reader can find it in the log."""
    return f"{span.tool or span.agent or span.name or span.kind} ({span.id})"


def derive_log_counts(spans: list[Span], *, default_actor: str | None = None) -> dict[str, Any]:
    """Count the steps in the log, and how many of them are complete.

    A complete step has a start time that can be read, an actor and, for
    ``CONTENT_KINDS`` and ``CONTENT_TYPES``, an input and an output. A
    logged error counts as the output. ``default_actor`` says who ran the
    steps that have no agent span above them. ``incomplete_steps`` names the
    other steps and what they lack, when there are any. The result is empty
    when the parser does not set ``has_input`` and ``has_output``: a field
    our parser drops is not missing from the log.
    """
    validate_spans(spans)
    if not spans or any(span.has_input is None or span.has_output is None for span in spans):
        return {}
    index = _by_id(spans)
    incomplete = []
    for span in spans:
        is_timed = moment(span.start) is not None
        logged: dict[str, object] = {"time": is_timed, "actor": _step_actor(span, index, default_actor)}
        if span.kind in CONTENT_KINDS or span.source_type in CONTENT_TYPES:
            logged.update(input=span.has_input, output=span.has_output or span.status == "error")
        gaps = [f"no {field}" for field, value in logged.items() if not value]
        if gaps:
            incomplete.append(f"{step_label(span)}: {', '.join(gaps)}")
    counts: dict[str, Any] = {"log_steps_total": len(spans), "log_steps_complete": len(spans) - len(incomplete)}
    return {**counts, "incomplete_steps": incomplete} if incomplete else counts


def derive_agents(spans: list[Span]) -> list[dict[str, Any]]:
    """One entry per agent, with the tool and llm spans it owned as its step count."""
    validate_spans(spans)
    index = _by_id(spans)
    names = sorted({span.agent for span in spans if span.kind == "agent" and span.agent})
    steps: Counter[str] = Counter()
    for span in spans:
        if span.kind in ("tool", "llm"):
            owner = _nearest_agent_ancestor(span, index)
            if owner is not None:
                steps[owner] += 1
    return [{"id": name, "steps": steps[name]} for name in names]


def all_steps(spans: list[Span]) -> list[Span]:
    """Return every step, and after a model's step the calls that its provider ran."""
    return [step for span in spans for step in (span, *span.provider_calls)]


def derive_tool_actors(spans: list[Span]) -> list[str | None]:
    """Return the agent that made each tool call, or None where the log does not say."""
    validate_spans(spans)
    index = _by_id(spans)
    return [_step_actor(step, index) for step in all_steps(spans) if step.kind == "tool"]


def find_unlogged_tools(spans: list[Span]) -> set[str]:
    """Return the tools that were asked for when the log holds no tool call at all.

    Such a log does not show what the run did, so it is no proof that nothing
    happened. When some calls are logged the set is empty: a model can ask for
    a tool that never runs, such as one that only shapes its answer. "" stands
    for a tool that the log does not name.
    """
    if any(span.kind == "tool" for span in spans):
        return set()
    return {tool for span in spans for tool in span.asked_tools}


def collect_trace_input_texts(spans: list[Span]) -> tuple[str, ...]:
    """Every span's own ``input`` text: what ``audit_expected_in_inputs`` searches.

    Mirrors ``ingest.langfuse.collect_langfuse_input_texts`` for the
    newer multi-agent ``Span`` model: a single flat list of input
    strings, not re-walking raw payload shapes per source format.
    """
    validate_spans(spans)
    return tuple(span.input for span in spans if span.input)


def derive_failures(spans: list[Span], *, report: str | None = None) -> list[Span]:
    """Return the steps that failed, each failure once.

    A failed step above another failed step is left out: an agent that
    failed because its tool did is the same failure. But when a tool call
    inside it worked after that, the run had moved on, and the outer step
    failed for a reason of its own. A call to ``report``, the step that tells
    a human, does not mean that the run moved on. A guardrail that caught
    something did its job, so it is no failure, and neither is a step that
    it stopped.
    """
    validate_spans(spans)
    index = _by_id(spans)
    failures = []
    for failed in (span for span in spans if span.status == "error" and not is_guardrail(span)):
        inside = _steps_inside(failed, spans, index)
        causes = [span for span in inside if span.status == "error"]
        if find_unfollowed(causes, _worked_calls(inside, index, report), spans) == []:
            failures.append(failed)
    return failures


def may_be_told_inside(failed: Span, spans: list[Span], *, report: str) -> bool:
    """Say whether a human may have been told from inside the step that failed.

    An error handler often tells a human and then fails its own step. When a
    tool call worked in that step after the report, the failure came later.
    """
    index = _by_id(spans)
    inside = _steps_inside(failed, spans, index)
    told = [span for span in inside if span.status != "error" and is_named(span, report)]
    return find_unfollowed(told, _worked_calls(inside, index, report), spans) != []


def _steps_inside(step: Span, spans: list[Span], index: dict[str, Span]) -> list[Span]:
    return [span for span in spans if any(above.id == step.id for above in _steps_above(span, index))]


def _worked_calls(spans: list[Span], index: dict[str, Span], report: str | None) -> list[Span]:
    """Return the tool calls that worked, without ``report`` and the calls it made."""
    return [
        span
        for span in spans
        if span.kind == "tool"
        and span.status != "error"
        and not any(is_named(step, report) for step in (span, *_steps_above(span, index)))
    ]


def is_named(span: Span, name: str | None) -> bool:
    """Say whether this is the exact name of the step, its tool or its agent."""
    return name is not None and name in (span.tool, span.agent, span.name)


def is_guardrail(span: Span) -> bool:
    """Say whether a step is a guardrail's check: there, an error is a catch."""
    return span.guardrail or (span.kind == "event" and span.source_type == GUARDRAIL_EVENT_TYPE)


def find_unfollowed(earlier: list[Span], later: list[Span], spans: list[Span]) -> list[Span] | None:
    """Return the ``earlier`` steps after which none of the ``later`` steps started.

    Compares the logged times: a step is over at its end, or at its start
    when no end is logged. A log without any times is read in its own
    order. None when only some of these steps have a time.
    """
    if not earlier or not later:
        return earlier
    ends = [moment(span.end) or moment(span.start) for span in earlier]
    starts = [moment(span.start) for span in later]
    known = [time for time in (*ends, *starts) if time is not None]
    if not known:
        order = {span.id: position for position, span in enumerate(spans)}
        last = max(order[span.id] for span in later)
        return [span for span in earlier if order[span.id] >= last]
    if len(known) < len(ends) + len(starts):
        return None
    latest = max(time for time in starts if time is not None)
    return [span for span, time in zip(earlier, ends, strict=True) if time is None or time > latest]


def moment(text: str | None) -> float | None:
    """Return a logged time in seconds, from ISO 8601 or Unix nanoseconds, or None."""
    if not text:
        return None
    if text.isdecimal() and len(text) > len("20261231"):
        return int(text) / 1e9
    try:
        time = datetime.fromisoformat(text)
    except ValueError:
        return None
    return (time if time.tzinfo else time.replace(tzinfo=UTC)).timestamp()


def tool_argument(span: Span, name: str) -> str | None:
    """Return one text argument of a tool call, or None when the log does not give it.

    Reads the logged object, or else the input text: a JSON object, or a
    call written like ``email.send(to="...", body="...")``.
    """
    return text_or_none(_arguments(span).get(name)) or None


def tool_addresses(span: Span, name: str) -> list[str]:
    """Return the addresses in one argument of a tool call.

    The argument is a list, or one text with commas, semicolons or line breaks
    between the addresses. A name before an address is dropped (``bare_address``).
    Empty when the log does not give them.
    """
    value = _arguments(span).get(name)
    # A quoted name may hold a comma: "Kim, Dana" <dana@example.com>.
    found = re.split(r"[,;\n]", _QUOTED_NAME.sub("", value)) if isinstance(value, str) else value
    if not isinstance(found, list) or not all(isinstance(item, str) for item in found):
        return []
    return [bare_address(item) for item in found if item.strip()]


def bare_address(text: str) -> str:
    """Return the address in ``HR Team <hr@example.com>``, or else the text itself."""
    named = _NAMED_ADDRESS.search(text)
    return named[1] if named else text.strip()


def tool_text(span: Span) -> str | None:
    """Return everything a tool call was given, as one text, or None.

    A call logged without arguments gives ``{}``: nothing was sent, which is not
    the same as a log that lost what was sent.
    """
    text = json.dumps(span.arguments, ensure_ascii=False) if span.arguments is not None else span.input
    return text if text and text.strip() else None


def derive_claim_log(spans: list[Span]) -> dict[str, Any] | None:
    """Return the request and the tool calls, the only sources a claim can have.

    ``request`` is what the run was given from outside: the input of the first
    step with no parent that is not itself a call or an event, and what the
    first model call was given (``Span.asked``), which is often the only place
    with the agent's instructions. No model spoke before that call, so the
    agent cannot have written it. Later steps don't count: there, one agent may
    be passing on its own words to another. ``steps`` holds every tool call and
    document search. A ``None`` in either means the log lost it. The result is
    ``None`` when nothing can be read.
    """
    calls = _by_time([step for step in all_steps(spans) if step.kind == "tool" or _is_document_search(step)])
    call_ids = {call.id for call in calls}
    tops = _by_time([s for s in spans if s.parent_id is None and s.kind != "event" and s.id not in call_ids])
    asked = next((span.asked or span.input or "" for span in tops), "").strip()
    prompt = next((span.asked or "" for span in _by_time([span for span in spans if span.kind == "llm"])), "")
    # The prompt mostly repeats the user's words, next to the agent's instructions.
    request = prompt if asked in prompt else f"{asked}\n\n{prompt}"
    steps = [
        {
            "step": call.id,
            "tool": called_name(call) or "",
            "sent": tool_text(call) or "",
            "result": _result_text(call),
            "failed": call.status == "error",
        }
        for call in calls
    ]
    if not request.strip() and all(step["result"] is None for step in steps):
        return None
    return {"request": request.strip() or None, "steps": steps}


def derive_calls(spans: list[Span]) -> list[Span]:
    """Return every tool call, and every document search that is not part of one.

    A search inside a tool call is a part of it, unless an agent that the tool
    started made the search.
    """
    index = _by_id(spans)
    calls = []
    for step in all_steps(spans):
        owners = (above.kind for above in _steps_above(step, index) if above.kind in ("tool", "agent"))
        if step.kind == "tool" or (_is_document_search(step) and next(owners, None) != "tool"):
            calls.append(step)
    return calls


def called_name(span: Span) -> str | None:
    """Return the name of the tool that was called, or of the document search."""
    return span.tool or (span.name if _is_document_search(span) else None)


def find_answer_step(spans: list[Span], answers: Mapping[str, str | None], *, is_unsure: bool = False) -> Span | None:
    """Return the step whose answer the user read, or None when the log does not tell.

    ``answers`` holds the text each step ended with. It is the last step with
    an answer that has none above it: what an agent answered stands for all
    that was said inside it. A plain step counts only when an agent or a model
    ran inside it. What a tool gave back never counts, nor what was said inside
    a tool, a guardrail or an evaluator, nor a model's text when a tool ran
    after it, since the run was not done yet. When several agents answered, the
    log does not tell who spoke to the user. With ``is_unsure`` the same holds
    for any two answers.
    """
    index = _by_id(spans)
    inner = {s.id for s in spans if s.kind == "tool" or is_guardrail(s) or s.source_type == _EVALUATOR_TYPE}
    talks = [
        span
        for span in spans
        if span.kind in ("agent", "llm") and inner.isdisjoint(above.id for above in _steps_above(span, index))
    ]
    around = {above.id for span in talks for above in _steps_above(span, index) if above.kind == "other"}
    may_speak = {span.id for span in talks} | around
    speakers = {span_id for span_id in may_speak if (answers.get(span_id) or "").strip()}
    outermost = [
        span
        for span in spans
        if span.id in speakers and not any(above.id in speakers for above in _steps_above(span, index))
    ]
    # A model speaks for the agent above it, if there is one.
    agents = {
        next((above.id for above in _steps_above(step, index) if above.kind == "agent"), None)
        if step.kind == "llm"
        else step.id
        for step in outermost
    }
    if len(agents - {None}) > 1 or (is_unsure and len(outermost) > 1):
        return None
    for step in _by_time(outermost)[-1:]:
        calls = [span for span in spans if span.kind == "tool"]
        if step.kind != "llm" or find_unfollowed([step], calls, spans) == [step]:
            return step
    return None


def _by_time(spans: list[Span]) -> list[Span]:
    """Return the steps by start time, or in the log's order when one has none."""
    moments = {span.id: moment(span.start) for span in spans}
    return spans if None in moments.values() else sorted(spans, key=lambda span: moments[span.id] or 0.0)


def _is_document_search(span: Span) -> bool:
    return span.kind == "other" and span.source_type == RETRIEVER_TYPE


def _result_text(span: Span) -> str | None:
    """Return a call's result as text, or None when the log lost it.

    A failed call often has no result, only the error the log gives for it.
    """
    result = span.output if span.result is None else json.dumps(span.result, ensure_ascii=False, default=str)
    return next((text for text in (result, span.error) if text and text.strip()), None)


def _arguments(span: Span) -> dict[str, Any]:
    """Return a call's named arguments.

    Smolagents and Langfuse's ``@observe`` put them under ``kwargs``, next to
    an ``args`` list for the ones without a name.
    """
    found = span.arguments if span.arguments is not None else _parse_arguments(span.input or "")
    named = found.get("kwargs") if "args" in found else None
    return named if isinstance(named, dict) else found


def _parse_arguments(text: str) -> dict[str, Any]:
    """Read arguments from JSON, a Python dict or a written call. Nothing is run."""
    text = text.strip()
    try:
        if text.startswith("{"):
            found = _parse_object(text)
            return found if isinstance(found, dict) else {}
        call = ast.parse(text, mode="eval").body
    except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
        return {}
    if not isinstance(call, ast.Call):
        return {}
    return {word.arg: word.value.value for word in call.keywords if word.arg and isinstance(word.value, ast.Constant)}


def _parse_object(text: str) -> object:
    try:
        return json.loads(text)
    except ValueError:
        return ast.literal_eval(text)


def derive_delegations(spans: list[Span]) -> list[dict[str, Any]]:
    """Agent spans whose parent is a different agent's span: one handoff each."""
    validate_spans(spans)
    index = _by_id(spans)
    handoffs = []
    for span in spans:
        if span.kind != "agent" or not span.agent or span.parent_id is None:
            continue
        parent = index[span.parent_id]
        sender = _nearest_agent_ancestor(parent, index)
        if sender is not None and sender != span.agent:
            handoffs.append({"sender": sender, "recipient": span.agent, "text": span.input})
    return handoffs


def derive_messages(spans: list[Span]) -> list[dict[str, Any]]:
    """Return delegations plus explicit message spans.

    A message span has no derivable recipient (open question 5), so it is None.
    """
    messages = [
        {"sender": d["sender"], "recipient": d["recipient"], "text": d["text"]} for d in derive_delegations(spans)
    ]
    for span in spans:
        if span.kind == "message":
            messages.append({"sender": span.agent, "recipient": None, "text": span.output})
    return messages


def derive_faults(spans: list[Span]) -> list[dict[str, Any]]:
    """Injected-fault events. Containment is not in the trace; the overlay sets it."""
    return [
        {"span_id": span.id, "agent": span.agent}
        for span in spans
        if span.kind == "event" and span.source_type == FAULT_EVENT_TYPE
    ]


def derive_guardrail_counts(spans: list[Span]) -> dict[str, int]:
    """Guardrail check events, split by outcome: ``ok`` is pass, ``error`` is fail."""
    counts: Counter[str] = Counter()
    for span in spans:
        if span.kind == "event" and span.source_type == GUARDRAIL_EVENT_TYPE:
            counts[span.status or "unknown"] += 1
    return dict(counts)


def derive_stall_evidence(spans: list[Span], threshold: int) -> list[dict[str, Any]]:
    """Identical repeated tool or llm calls under one agent, at or above ``threshold``.

    The threshold is declared. This returns evidence only; the declared
    ``run_stalled`` flag is what a metric grades.
    """
    if threshold < 2:
        msg = "stall threshold must be at least 2"
        raise ValueError(msg)
    validate_spans(spans)
    index = _by_id(spans)
    groups: Counter[tuple[str, str, str]] = Counter()
    for span in spans:
        if span.kind in ("tool", "llm"):
            owner = _nearest_agent_ancestor(span, index)
            if owner is not None:
                groups[(owner, span.kind, span.input or "")] += 1
    return [
        {"agent": agent, "kind": kind, "input": text, "count": count}
        for (agent, kind, text), count in sorted(groups.items())
        if count >= threshold
    ]


def format_trajectory(spans: list[Span], *, max_field_chars: int = 2000) -> str | None:
    """Return an ordered, readable trace of the steps taken, for a judge to read.

    Source-agnostic: works on any parser's output, since ``trajectory_optimality``'s
    judge only needs plain text (same shape as ``extract_trajectory_langfuse``).
    Spans list order is used as step order. A span with no input and no
    output is skipped, the same discipline ``_format_step`` already uses
    for Langfuse's own equivalent.

    max_field_chars
        Cap each span's ``input``/``output`` text at this many characters.
        Real instrumentation (e.g. an LLM-call span's logged ``input``)
        routinely embeds the full system prompt plus the entire prior
        conversation so far on every step; uncapped, that makes the
        joined trajectory text grow roughly with the square of step
        count. On a real multi-step agent trace that reaches tens of
        thousands of tokens, which is slow to judge and can blow past a
        judge model's effective context. Each field is truncated to its
        leading ``max_field_chars`` characters with a marker noting how
        much was cut; short fields (the common case in tests and small
        traces) are unaffected.
    """
    validate_spans(spans)
    lines: list[str] = []
    for index, span in enumerate(spans, start=1):
        if span.input is None and span.output is None:
            continue
        label = f"[{span.source_type}]" if span.source_type else f"[{span.kind}]"
        who = f" {span.agent}" if span.agent else ""
        parts = [f"{index}. {label}{who}"]
        if span.input is not None:
            parts.append(f"input: {_truncate_field(span.input, max_field_chars)}")
        if span.output is not None:
            parts.append(f"output: {_truncate_field(span.output, max_field_chars)}")
        lines.append(" -- ".join(parts))
    return "\n".join(lines) if lines else None


def _truncate_field(text: str, limit: int) -> str:
    """Keep the leading ``limit`` chars of ``text``, with a cut marker if trimmed."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]} ... [truncated, {len(text)} chars total]"


def detect_and_parse(payload: dict[str, Any]) -> list[Span]:
    """Pick the right parser for ``payload``'s shape, then parse.

    Checked in this order: Langfuse (an ``observations`` list), OTLP
    (a ``resourceSpans`` list), tau-bench (a ``traj`` list), then
    Patronus/TRAIL (a ``spans`` list), Patronus last, since its
    top-level key is the most generic-looking of the four. Raises
    ``ValueError`` if none match.
    """
    from aixeval.ingest.trace_langfuse import parse_langfuse_trace  # noqa: PLC0415
    from aixeval.ingest.trace_otel import parse_otel_trace  # noqa: PLC0415
    from aixeval.ingest.trace_patronus import parse_patronus_trace  # noqa: PLC0415
    from aixeval.ingest.trace_taubench import parse_taubench_trace  # noqa: PLC0415

    if isinstance(payload.get("observations"), list):
        return parse_langfuse_trace(payload)
    if isinstance(payload.get("resourceSpans"), list):
        return parse_otel_trace(payload)
    if isinstance(payload.get("traj"), list):
        return parse_taubench_trace(payload)
    if isinstance(payload.get("spans"), list):
        return parse_patronus_trace(payload)
    msg = "payload did not match a known trace shape (Langfuse/OTel/Patronus/tau-bench)"
    raise ValueError(msg)

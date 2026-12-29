"""Map a Langfuse-shaped JSON file onto a sealed record. File only. No SDK."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from aixeval.ingest.load import load_json_object
from aixeval.ingest.record import validate_record
from aixeval.ingest.trace import Span, find_answer_step, moment, text_or_none


# Who a chat message comes from. The other roles (tool, function) hold results.
_USER_ROLES = frozenset({"user", "human"})
_GIVEN_ROLES = _USER_ROLES | {"system", "developer"}
_AGENT_ROLES = frozenset({"assistant", "ai", "AIMessageChunk", "model"})
_MESSAGE_KEYS = frozenset({"content", "parts", "tool_calls", "function_call"})
# LangChain logs a message's role under ``type``, with these names.
_LANGCHAIN_TYPES = frozenset({"human", "system", "ai", "AIMessageChunk", "tool", "function"})
# Where LangChain keeps earlier turns, next to the new answer.
_HISTORY_KEYS = frozenset({"chat_history", "history"})
# How a part of a message says that it is a tool's result: by its type, or by Gemini's
# and Bedrock's key for it.
_RESULT_TYPE = re.compile(r".*(?:tool.result|call_output|call_response)")
_RESULT_KEYS = frozenset({"function_response", "functionResponse", "toolResult"})


def ingest_langfuse(path: Path) -> dict[str, Any]:
    """Copy a few declared Langfuse paths. Do not guess gold or flags.

    Declared copies:

    - ``expected``: top-level or ``metadata.expected`` (our name only)
    - ``output``: top-level ``output``; if it holds no answer, the last
      observation with ``type`` GENERATION whose ``output`` does. An
      answer is a string, a number, true or false, or what the agent
      said last in a chat, after the user's last message
    - ``stated_confidence``: ``metadata.stated_confidence``
    - ``latency_sec``: top-level ``latency`` (Langfuse seconds)
    - ``steps``: number of ``observations`` if that field is a list

    Vendor scores, ERROR levels, and ``gold`` are ignored. Missing stays
    missing. No live API.
    """
    return validate_record(langfuse_record_fields(lift_trace_fields(load_json_object(path))))


def lift_trace_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a Langfuse log with the trace's own fields at the top level.

    Langfuse's API gives them there. A log downloaded from its UI keeps them
    under ``trace``, with input, output and metadata written as JSON text.
    Any other payload comes back as it is.
    """
    trace = payload.get("trace")
    if not isinstance(trace, dict) or not isinstance(payload.get("observations"), list):
        return payload
    written = {key: _read_json(trace.get(key)) for key in ("input", "output", "metadata")}
    return {**trace, **written, **{key: value for key, value in payload.items() if key != "trace"}}


def _read_json(value: object) -> object:
    """Undo JSON text. The download writes a value as text up to twice."""
    for _ in range(2):
        try:
            found = json.loads(value) if isinstance(value, str) else None
        except ValueError:
            break
        if not isinstance(found, str | dict | list):
            break
        value = found
    return value


def collect_langfuse_input_texts(payload: dict[str, Any]) -> list[str]:
    """Strings an audit may search: root ``input`` and each observation ``input``.

    A dict or list is JSON-encoded so a gold phrase inside structured
    input can still match. ``output`` fields are not collected.
    """
    texts: list[str] = []
    _append_input_text(texts, payload.get("input"))
    observations = payload.get("observations")
    if isinstance(observations, list):
        for item in observations:
            if isinstance(item, dict):
                _append_input_text(texts, item.get("input"))
    return texts


def _append_input_text(texts: list[str], value: object) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            texts.append(stripped)
        return
    if isinstance(value, dict | list):
        texts.append(json.dumps(value, default=str))


def langfuse_record_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Public: also reused by ``ingest.pipeline.ingest_any`` for Langfuse payloads."""
    record: dict[str, Any] = {}
    metadata = payload.get("metadata")
    meta = metadata if isinstance(metadata, dict) else {}

    expected = _optional_str(payload.get("expected")) or _optional_str(meta.get("expected"))
    if expected is not None:
        record["expected"] = expected

    output = _answer(payload.get("output"))
    observations = payload.get("observations")
    obs_list = observations if isinstance(observations, list) else []
    if output is None:
        output = _last_generation_output(obs_list)
    if output is not None:
        record["output"] = output

    confidence = meta.get("stated_confidence")
    if confidence is not None:
        record["stated_confidence"] = confidence

    latency = payload.get("latency")
    if latency is not None:
        record["latency_sec"] = latency

    if obs_list:
        record["steps"] = len(obs_list)
    return record


def _last_generation_output(observations: list[object]) -> str | None:
    """Last GENERATION span with an answer. Not SPAN/CHAIN.

    By start time, since a real export is not in order. In file order when
    one of them has no start time.
    """
    found: list[tuple[float | None, str]] = []
    for item in observations:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if not isinstance(kind, str) or kind.strip().upper() != "GENERATION":
            continue
        text = _answer(item.get("output"))
        if text is not None:
            found.append((moment(text_or_none(item.get("startTime"))), text))
    if all(start is not None for start, _ in found):
        found.sort(key=lambda answer: answer[0] or 0.0)
    return found[-1][1] if found else None


def _answer(value: object) -> str | None:
    """Return a logged output as text: a plain value, or the agent's reply in a chat."""
    return _reply(value) if isinstance(value, dict | list) else _optional_str(_as_text(value))


def _reply(value: object) -> str | None:
    """Return what the agent said last in a chat, or None if the user spoke after it.

    Earlier turns under ``_HISTORY_KEYS`` are left out: they hold old answers.
    """
    replies: list[str | None] = []
    if isinstance(value, dict):
        role = _message_role(value)
        if role is not None:
            return _said(value) if role in _AGENT_ROLES else None
        replies = [_reply(item) for key, item in value.items() if key not in _HISTORY_KEYS]
    elif isinstance(value, list):
        for item in _messages(value):
            replies = [] if _is_request(item) else [*replies, _reply(item)]
    return next((reply for reply in reversed(replies) if reply), None)


def _is_request(item: object) -> bool:
    """Say whether this is a user's message, and not only a tool's result."""
    if not isinstance(item, dict) or _message_role(item) not in _USER_ROLES:
        return False
    parts = item.get("content", item.get("parts"))
    files = [part for part in parts if _part_text(part) is None] if isinstance(parts, list) else []
    return any(text.strip() for text in given_texts(item)) or not all(_is_tool_result(part) for part in files)


def _is_tool_result(item: object) -> bool:
    """Say whether a chat message, or a part of one, is what a tool gave back."""
    if not isinstance(item, dict):
        return False
    role = _message_role(item)
    if role is not None:
        return role in ("tool", "function")
    return not _RESULT_KEYS.isdisjoint(item) or _RESULT_TYPE.fullmatch(str(item.get("type"))) is not None


def _said(message: dict[str, Any]) -> str | None:
    """Return the text of an agent's message, without its tool calls and thoughts."""
    content = message.get("content", message.get("parts"))
    if isinstance(content, dict) and ("parts" in content or content.get("type") == "text"):
        content = content.get("parts", [content])
    if not isinstance(content, list):
        return _optional_str(_as_text(content))
    texts = [_as_text(_part_text(part)) for part in content]
    return _optional_str("\n".join(text for text in texts if text))


def _as_text(value: object) -> str | None:
    """Return a value the agent wrote as text.

    A log downloaded from the Langfuse UI holds a JSON reply as an object, so
    that is written as JSON again. OpenAI's Assistants API wraps a text in an
    object with its annotations.
    """
    if isinstance(value, dict) and value.keys() == {"value", "annotations"}:
        value = value["value"]
    return value if value is None or isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def given_texts(value: object) -> Iterator[str]:
    """Yield each text in a logged input that came from outside the run.

    Langfuse logs a model call's input as the whole conversation so far. Of
    chat messages only the user's and the system's count, not the agent's
    own replies or tool results, also when a message holds another chat. Any
    other text or number counts. Dict keys are never yielded.
    """
    if isinstance(value, dict):
        role = _message_role(value)
        if role is None:
            for item in value.values():
                yield from given_texts(item)
        elif role in _GIVEN_ROLES:
            content = value.get("content", value.get("parts"))
            for part in [_part_text(part) for part in content] if isinstance(content, list) else [content]:
                yield from given_texts(part)
    elif isinstance(value, list):
        for item in _messages(value):
            yield from given_texts(item)
    elif isinstance(value, str):
        yield value
    elif isinstance(value, int | float) and not isinstance(value, bool):
        yield str(value)


def replies_langfuse(payload: dict[str, Any], spans: list[Span]) -> list[str]:
    """Return every text the user read, in order, or nothing when the log does not tell.

    That is the trace's own chat: its input and output. When the trace has no
    output that we can read, it is what its last top step answered
    (``find_answer_step``).
    """
    replies = _chat_replies(payload.get("input"), payload.get("output"))
    if replies:
        return replies
    items = {item["id"]: item for item in payload["observations"]}
    answers = {span_id: _answer(item.get("output")) for span_id, item in items.items()}
    step = find_answer_step(spans, answers, is_unsure=payload.get("output") not in (None, ""))
    if step is None:
        return []
    # What a model was given is a prompt and not the user's chat.
    given = None if step.kind == "llm" else items[step.id].get("input")
    return _chat_replies(given, items[step.id].get("output"))


def _chat_replies(given: object, output: object) -> list[str]:
    """Return the agent's replies in a chat, whose last one is ``output``.

    ``output`` can be only the last reply or, as in LangGraph, the whole chat.
    Any other text in it, such as a supervisor's, was not read by the user.
    """
    answer = _answer(output)
    if answer is None:
        return []
    chat = _find_chat(output, skipped=_HISTORY_KEYS)
    if any(_message_role(message) in _USER_ROLES for message in chat):
        return _turn_replies(chat)
    return [*_turn_replies(_find_chat(given)), answer]


def _turn_replies(chat: list[dict[str, Any]]) -> list[str]:
    """Return the last text of the agent before each new message from the user.

    What it wrote before a tool ran is not its reply: the turn went on.
    """
    replies: list[str] = []
    said: str | None = None
    for message in chat:
        role = _message_role(message)
        if role in _AGENT_ROLES:
            said = _answer(message) or said
        elif _is_request(message):
            replies += [said] if said else []
            said = None
        elif role not in _GIVEN_ROLES or role in _USER_ROLES:  # a tool's result
            said = None
    return [*replies, said] if said else replies


def _find_chat(value: object, *, skipped: frozenset[str] = frozenset()) -> list[dict[str, Any]]:
    """Return the first list of chat messages in a logged value, or an empty list.

    What an object holds under one of the ``skipped`` keys is not read.
    """
    if isinstance(value, dict):
        if _message_role(value) is not None:
            return [value]
        value = [item for key, item in value.items() if key not in skipped]
    if not isinstance(value, list):
        return []
    messages = [item for item in value if isinstance(item, dict) and _message_role(item) is not None]
    return messages or next((chat for item in value if (chat := _find_chat(item, skipped=skipped))), [])


def outside_text(*values: object) -> str | None:
    """Return everything in these logged inputs but the agent's own words, or None.

    In a chat that is what the user and the system said, and then what tools
    gave back, each as JSON.
    """
    texts = [text for value in values for text in (*given_texts(value), *_tool_results(value))]
    return "\n".join(texts) if any(text.strip() for text in texts) else None


def _tool_results(value: object) -> Iterator[str]:
    """Yield each tool result in a logged chat.

    LangChain logs the list of tools in the same way. The agent did not write
    that either.
    """
    if _is_tool_result(value):
        yield json.dumps(value, ensure_ascii=False, default=str)
    elif isinstance(value, dict | list):
        for part in value.values() if isinstance(value, dict) else value:
            yield from _tool_results(part)


def _messages(items: list[object]) -> list[object]:
    """Return the chat messages in a list, or the whole list if it holds none."""
    return [item for item in items if isinstance(item, dict) and _message_role(item) is not None] or items


def _message_role(value: dict[str, Any]) -> str | None:
    """Return a chat message's role, or ``None`` if ``value`` is not one."""
    role = value.get("role")
    if isinstance(role, str) and not _MESSAGE_KEYS.isdisjoint(value):
        return role
    kind = value.get("type")
    if isinstance(kind, str) and kind in _LANGCHAIN_TYPES and "content" in value:
        return kind
    return None


def _part_text(part: object) -> object:
    """Return what one part of a message says.

    None for a tool call, a tool result or a thought. A text part keeps its
    text under ``text``, or under ``content`` in the OpenTelemetry convention.
    Gemini marks a thought with ``thought``.
    """
    if not isinstance(part, dict):
        return part
    if part.get("thought") is True or part.get("type") in ("reasoning", "thinking"):
        return None
    return part.get("text", part.get("content") if part.get("type") == "text" else None)


def _optional_str(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def print_ingest_langfuse_examples() -> None:
    """Print how a Langfuse-shaped object becomes a sealed record."""
    print("ingest_langfuse copies declared paths only. No API. No guessed gold.")
    print()
    gist = {
        "output": "yes",
        "latency": 2.5,
        "metadata": {"expected": "yes"},
        "observations": [{"id": "o1"}, {"id": "o2"}],
    }
    record = validate_record(langfuse_record_fields(gist))
    print(f"  file:   {gist}")
    print(f"  record: {record}")


if __name__ == "__main__":
    print_ingest_langfuse_examples()

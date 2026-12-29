"""Tell real content from a placeholder such as "TBD". Used by ingest and scorecard."""

from __future__ import annotations

import re


PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "coming soon",
        "more information needed",
        "n / a",
        "n.a",
        "n/a",
        "na",
        "no owner",
        "nobody",
        "none",
        "not applicable",
        "not available",
        "not provided",
        "not specified",
        "null",
        "pending",
        "placeholder",
        "t.b.d",
        "tba",
        "tbc",
        "tbd",
        "to be added",
        "to be confirmed",
        "to be determined",
        "to do",
        "todo",
        "unassigned",
        "undecided",
        "unknown",
        "vacant",
    }
)
# "To be assigned", "Not yet available".
_NOT_YET = re.compile(r"to be \w+|not (?:yet )?(?:assigned|available|decided|defined|known)")
# A line such as "TBD (hiring)" or "TBD: ask legal". "TBC Corporation" is a name.
_TBD_NOTE = re.compile(r"\W*tb[acd]\s*[-(:,;–—].*", re.IGNORECASE)
# Model card templates put their instructions in comments like this.
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# Stripped from both ends first, so "[TBD]", "# TBD" and "-" are caught too.
_EDGES = " .,:;!?*_-–—…[](){}<>\"'`“”‘’#•|~"


def is_filled(value: object) -> bool:
    """Say whether a value says something other than a placeholder.

    A placeholder counts as empty only when it is all the text says, or all
    that each of its lines says. A list or mapping is filled when any item in
    it is. A number counts; a bare true or false says nothing.
    """
    if isinstance(value, str):
        text = _COMMENT.sub("", value)
        lines = text.splitlines()
        return not _is_placeholder(text) and not all(_is_placeholder(x) or _TBD_NOTE.match(x) for x in lines)
    if isinstance(value, dict):
        return any(is_filled(item) for item in value.values())
    if isinstance(value, list):
        return any(is_filled(item) for item in value)
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_placeholder(text: str) -> bool:
    text = " ".join(text.split()).strip(_EDGES).casefold()
    return not text or text in PLACEHOLDERS or _NOT_YET.fullmatch(text) is not None

"""Turn a missing optional dependency into an install hint naming its extra."""

from __future__ import annotations

from typing import NoReturn


def raise_missing_extra(exc: ModuleNotFoundError, *, package: str | tuple[str, ...], extra: str) -> NoReturn:
    """Re-raise ``exc`` with an ``aixeval[extra]`` hint when ``package`` is missing.

    Only rewrites the error when the missing module is one of ``package``
    (or a parent/child of one). Anything else, such as a broken transitive
    dependency inside an installed package, is re-raised unchanged so the
    hint never points at the wrong fix.

    Parameters
    ----------
    exc
        The error caught around the optional import.
    package
        The importable module(s) the extra provides, e.g. ``"google.genai"``.
    extra
        The ``aixeval`` extra that installs it, e.g. ``"gemini"``.

    Raises
    ------
    ModuleNotFoundError
        Always: either the rewritten error (chained to ``exc``) or ``exc``.
    """
    missing = exc.name or ""
    packages = (package,) if isinstance(package, str) else package
    matched = next(
        (
            p
            for p in packages
            if missing and (missing == p or p.startswith(missing + ".") or missing.startswith(p + "."))
        ),
        None,
    )
    if matched is None:
        raise exc
    msg = (
        f"{matched!r} is not installed. Install the {extra!r} extra: "
        f"pip install 'aixeval[{extra}]' (or: uv add 'aixeval[{extra}]')."
    )
    raise ModuleNotFoundError(msg, name=exc.name) from exc

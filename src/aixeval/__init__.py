"""AIXeval: posthoc scorecard for saved agent runs.

Start here::

    from aixeval import evaluate

    card = evaluate("run.json", declared_fields={"expected": "Paris"})
    card.grades  # {"capability": 4, "robustness": None, ...}

With a live judge::

    from aixeval import build_client, evaluate

    judge = build_client("openai_compatible", "gpt-oss-120b")
    card = evaluate("trace.json", judge=judge, live_judges=["grounding"])

Public API: the names below, plus the ``__all__`` of ``aixeval.ingest``,
``aixeval.scorecard``, ``aixeval.judge``, ``aixeval.bundle`` and
``aixeval.reband``. Anything else, including ``aixeval.ui``, may change
without notice. Names load on first use, so ``import aixeval`` is cheap.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any


__version__ = "0.2.0"

if TYPE_CHECKING:
    from aixeval.evaluation import Scorecard, evaluate
    from aixeval.ingest.pipeline import IngestResult, ingest_any
    from aixeval.judge.config import available_providers, build_client, build_client_from_env
    from aixeval.judge.provider import Provider
    from aixeval.scorecard.metrics import ALL_METRIC_IDS, score_metrics
    from aixeval.scorecard.profile import DIMENSIONS, build_profile

_LAZY: dict[str, str] = {
    "ALL_METRIC_IDS": "aixeval.scorecard.metrics",
    "DIMENSIONS": "aixeval.scorecard.profile",
    "IngestResult": "aixeval.ingest.pipeline",
    "Provider": "aixeval.judge.provider",
    "Scorecard": "aixeval.evaluation",
    "available_providers": "aixeval.judge.config",
    "build_client": "aixeval.judge.config",
    "build_client_from_env": "aixeval.judge.config",
    "build_profile": "aixeval.scorecard.profile",
    "evaluate": "aixeval.evaluation",
    "ingest_any": "aixeval.ingest.pipeline",
    "score_metrics": "aixeval.scorecard.metrics",
}

__all__ = [
    "ALL_METRIC_IDS",
    "DIMENSIONS",
    "IngestResult",
    "Provider",
    "Scorecard",
    "__version__",
    "available_providers",
    "build_client",
    "build_client_from_env",
    "build_profile",
    "evaluate",
    "ingest_any",
    "score_metrics",
]


def __getattr__(name: str) -> Any:
    """Load a public name on first access (PEP 562)."""
    module_name = _LAZY.get(name)
    if module_name is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the lazy public names alongside the loaded ones."""
    return sorted({*globals(), *_LAZY})

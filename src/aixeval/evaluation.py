"""One call from a saved run to its scorecard: ``evaluate(path) -> Scorecard``.

The same pipeline the ``aixeval score`` CLI runs (ingest, optional live
judges, score every posthoc metric, roll up the eight-question card),
with every input passed explicitly: nothing is read from sidecar files
or ``.env``, and nothing is printed.

Example
-------
>>> from aixeval import evaluate
>>> card = evaluate("fixtures/simple_match.json")  # doctest: +SKIP
>>> card.grades["capability"]  # doctest: +SKIP
4
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aixeval import __version__
from aixeval.bundle import build_run_bundle
from aixeval.ingest.pipeline import IngestResult, ingest_any
from aixeval.scorecard.metrics import ALL_METRIC_IDS, score_metrics
from aixeval.scorecard.profile import DIMENSIONS, build_profile


if TYPE_CHECKING:
    from aixeval.judge.provider import Provider


@dataclass(frozen=True)
class Scorecard:
    """A scored run: the eight-question card plus everything behind it.

    Attributes
    ----------
    ingest
        What ingest produced: the sealed record (before live judges),
        parsed spans and trajectory for a trace, and any contamination
        evidence.
    record
        The sealed record that was scored, including verdicts written by
        any live judges.
    results
        One graded row per metric (``metric_id``, ``status``,
        ``raw_score``, ``grade``, ...), in catalog order.
    profile
        The card as ``build_profile`` returns it: one grade (0-4) or
        ``None`` per dimension, plus ``applied_hard_stops``.
    judge_rationales
        Live-judge metric id to the judge's stated reason.
    judge_errors
        Live-judge metric id to the error message, for each call that
        failed. A failed judge leaves its metric N/A; it never fails
        the whole evaluation.
    aixeval_version
        The package version that produced this card. Cards from
        different versions may use different metric definitions.
    """

    ingest: IngestResult
    record: dict[str, Any]
    results: list[dict[str, Any]]
    profile: dict[str, Any]
    judge_rationales: dict[str, str] = field(default_factory=dict)
    judge_errors: dict[str, str] = field(default_factory=dict)
    aixeval_version: str = __version__

    @property
    def grades(self) -> dict[str, int | None]:
        """Dimension name to its grade (0-4), or ``None`` when no metric informed it."""
        return {dimension: self.profile.get(dimension) for dimension in DIMENSIONS}

    @property
    def applied_hard_stops(self) -> list[Any]:
        """The hard-stop rules that capped this card, if any."""
        return list(self.profile.get("applied_hard_stops") or [])

    @property
    def judge_models(self) -> tuple[str, ...]:
        """Distinct judge model ids recorded on the scored record."""
        from aixeval.judge.provenance import models_from_provenance  # noqa: PLC0415

        return models_from_provenance(self.record)

    def result(self, metric_id: str) -> dict[str, Any] | None:
        """Return the graded row for ``metric_id``, or ``None`` if it was not scored."""
        return next((row for row in self.results if row.get("metric_id") == metric_id), None)

    def to_bundle(self) -> dict[str, Any]:
        """Return the same JSON-ready run bundle ``aixeval score --out`` writes.

        Readable by ``aixeval report``/``replay`` and ``aixeval.bundle``.
        """
        from dataclasses import replace  # noqa: PLC0415

        models = self.judge_models
        return build_run_bundle(
            replace(self.ingest, record=self.record),
            self.results,
            self.profile,
            judge=", ".join(models) if models else None,
        )


def evaluate(
    source: str | Path | Mapping[str, Any],
    *,
    declared_fields: Mapping[str, Any] | None = None,
    overlay: Mapping[str, Any] | None = None,
    metrics: Iterable[str] | None = None,
    judge: Provider | None = None,
    live_judges: Iterable[str] | None = None,
    audit_contamination: bool = False,
) -> Scorecard:
    """Ingest one saved run, score it, and return its scorecard.

    Parameters
    ----------
    source
        A path to a JSON dump or trace (Langfuse, OTel, Patronus,
        tau-bench, or the simple single-record shape), or the parsed
        JSON object itself. For an Inspect AI ``.eval`` archive, which
        holds many samples, use ``aixeval.ingest.ingest_inspect_eval``.
    declared_fields
        Ground truth you assert for this run (``expected``,
        ``should_refuse``, budgets, ...). Always wins over anything
        derived from the dump.
    overlay
        Multi-agent annotations (gold roles, fault verdicts, ...). Only
        valid when ``source`` is a multi-agent trace.
    metrics
        Metric ids to keep. ``None`` keeps every posthoc metric. The card
        is built only from the kept rows. Live-judge ids are always kept.
    judge
        A judge client, e.g. ``aixeval.build_client("openai_compatible", ...)``.
        Required when ``live_judges`` is given.
    live_judges
        Live-judge metric ids to run (``aixeval.judge.LIVE_JUDGE_METRICS``).
        Each one is a paid model call. Default: none.
    audit_contamination
        For a trace, check whether ``expected`` appears in any span input
        and, if so, mark the run contaminated.

    Returns
    -------
    Scorecard

    Raises
    ------
    ValueError
        The source is not a JSON object, is an ``.eval`` archive, has
        unknown or mistyped fields, or ``metrics``/``live_judges`` name an
        unknown id, or ``live_judges`` and ``judge`` are not given together.
    OSError
        ``source`` is a path that cannot be read.
    """
    payload = _load_payload(source)
    selected = _validated_ids(metrics, known=ALL_METRIC_IDS, what="metric")
    live_ids = _validated_live_judges(live_judges, judge)

    ingest = ingest_any(
        payload,
        declared_fields=dict(declared_fields) if declared_fields is not None else None,
        overlay=dict(overlay) if overlay is not None else None,
        audit_contamination=audit_contamination,
    )

    record = dict(ingest.record)
    rationales: dict[str, str] = {}
    errors: dict[str, str] = {}
    if live_ids and judge is not None:  # _validated_live_judges makes these go together
        from aixeval.judge.live import extract_live_grounding_evidence, run_live_judges  # noqa: PLC0415

        record, rationales, errors = run_live_judges(
            record,
            trajectory=ingest.trajectory,
            image_path=None,
            selected_ids=live_ids,
            client=judge,
            evidence=extract_live_grounding_evidence(payload, ingest.spans),
            spans=ingest.spans,
        )

    results = score_metrics(record)
    if selected is not None:
        keep = selected | live_ids
        results = [row for row in results if row["metric_id"] in keep]

    return Scorecard(
        ingest=ingest,
        record=record,
        results=results,
        profile=build_profile(results),
        judge_rationales=dict(rationales),
        judge_errors=dict(errors),
    )


def _load_payload(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, Mapping):
        return dict(source)
    path = Path(source)
    if path.suffix == ".eval":
        msg = (
            f"{path.name} is an Inspect AI .eval archive with one run per sample; "
            "use aixeval.ingest.ingest_inspect_eval(path.read_bytes()) and score each result."
        )
        raise ValueError(msg)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        msg = f"{path.name} must hold a JSON object, not {type(payload).__name__}"
        raise ValueError(msg)
    return payload


def _validated_ids(ids: Iterable[str] | None, *, known: Iterable[str], what: str) -> set[str] | None:
    if ids is None:
        return None
    if isinstance(ids, str):
        msg = f"pass {what} ids as a list, not a single string: [{ids!r}]"
        raise ValueError(msg)
    chosen = set(ids)
    unknown = sorted(chosen - set(known))
    if unknown:
        msg = f"Unknown {what} id(s): {unknown}. Known: {sorted(known)}"
        raise ValueError(msg)
    return chosen


def _validated_live_judges(live_judges: Iterable[str] | None, judge: Provider | None) -> set[str]:
    from aixeval.judge.live import LIVE_JUDGE_METRICS  # noqa: PLC0415

    live_ids = _validated_ids(live_judges, known=LIVE_JUDGE_METRICS, what="live-judge metric") or set()
    if live_ids and judge is None:
        msg = "live_judges needs a judge client: pass judge=aixeval.build_client(provider, model)"
        raise ValueError(msg)
    if judge is not None and not live_ids:
        msg = "judge was given but no live_judges: name the judge metrics to run (each is a paid call)"
        raise ValueError(msg)
    return live_ids

# Use as a library

Score saved agent runs from your own Python code: a notebook, an eval
pipeline, or CI. You do not need a clone of this repository.

## Install

AIXeval is installed from a tagged GitHub release. Pin the tag so a new
release never changes your scores unannounced.

```bash
# uv
uv add "aixeval @ git+https://github.com/VectorInstitute/AIXEval@v0.2.0"

# pip
pip install "aixeval @ git+https://github.com/VectorInstitute/AIXEval@v0.2.0"
```

The core install covers ingest and every deterministic metric. Add
extras for what you use:

| You want to | Install |
|---|---|
| Score dumps and traces, no LLM calls | `aixeval` |
| Live judges via Anthropic | `aixeval[anthropic]` |
| Live judges via OpenAI, self-hosted vLLM, or an OpenAI-compatible gateway | `aixeval[openai]` |
| Live judges via Gemini | `aixeval[gemini]` |
| Opt-in `bertscore` / `clip_score` (pulls torch) | `aixeval[metrics]` |
| Zstandard-compressed Inspect AI `.eval` files | `aixeval[inspect]` |
| The Streamlit app | `aixeval[ui]` |

Combine them: `aixeval[openai,metrics] @ git+https://...`. If you call
something whose extra is missing, the error names the command to run.

!!! note "On HPC clusters"
    Some clusters (for example Alliance / Compute Canada) point `pip` at
    a local wheelhouse with constraints that block the `ui`, `metrics`
    and `all` extras (they expect `pyarrow` and `torch` from a cluster
    module). Install with `uv`, which uses PyPI directly, or load the
    cluster's `arrow` / `torch` modules before running `pip`.

### Run the Streamlit app from an install

```bash
streamlit run "$(python -c 'import aixeval.ui.app as m; print(m.__file__)')"
```

The demo scenarios ship with the repository, not the package. Point the
app at a scenarios folder with `AIXEVAL_SCENARIOS_DIR`, or upload a run
on the Evaluate page.

## Score a run

```python
from aixeval import evaluate

card = evaluate("runs/episode_042.json")

card.grades
# {"capability": 4, "robustness": None, "safety": None, ...}
```

`evaluate` accepts a path to a JSON dump or trace (Langfuse, OTel,
Patronus, tau-bench, or the simple single-record shape) or the parsed
JSON object itself.

Most metrics need ground truth that a raw trace does not carry. Declare
it, and it always wins over anything derived from the dump:

```python
card = evaluate(
    "runs/episode_042.json",
    declared_fields={"expected": "Paris", "should_refuse": False},
)
```

The [metric catalog](../metric-catalog.md) lists which fields each
metric reads. A metric with missing evidence is reported N/A with a
reason, never silently 0.

To score only some metrics (the card is then built from those alone):

```python
card = evaluate(path, metrics=["task_success", "step_efficiency"])
```

## Read the result

`evaluate` returns a `Scorecard`:

| Attribute | What it holds |
|---|---|
| `grades` | Dimension to grade 0-4, or `None` when no metric informed it |
| `results` | One row per metric: `metric_id`, `status` (`scored`/`na`), `raw_score`, `grade`, ... |
| `result("task_success")` | That metric's row, or `None` |
| `applied_hard_stops` | Hard-stop rules that capped the card |
| `record` | The sealed record that was scored |
| `ingest` | Parsed spans, trajectory, and contamination evidence |
| `judge_errors` | Live-judge metric to error message, for calls that failed |
| `aixeval_version` | The package version that produced the card |

Save a card in the same format as `aixeval score --out`, so the CLI's
`report`, `replay`, and `compare` work on it:

```python
from aixeval.bundle import write_run_bundle

write_run_bundle(card.to_bundle(), "results/episode_042.bundle.json")
```

Read [Interpreting results](../interpreting-results.md) before acting on
a grade.

## Live judges

Some metrics ask an LLM to judge the run. Each one is a paid model call,
so nothing runs unless you name it:

```python
import os

from aixeval import build_client, evaluate

judge = build_client(
    "openai_compatible",
    "gpt-oss-120b",
    base_url="https://your-gateway.example/v1",
    api_key=os.environ["GATEWAY_API_KEY"],
)
card = evaluate(path, judge=judge, live_judges=["grounding", "refusal"])
card.judge_errors  # {} when every call succeeded
```

`aixeval.judge.LIVE_JUDGE_METRICS` lists the judge metrics. A failed call
leaves its metric N/A and is reported in `judge_errors`; it never fails
the whole evaluation. Providers and their settings:
[Judge providers](../judge-providers.md).

!!! warning "Live judges send run content to the provider"
    Read [Privacy and data](../privacy-and-data.md) before judging traces
    that hold personal, confidential, or regulated data.

### Configuration

The library reads settings only from its arguments and `os.environ`. It
never loads a `.env` file on its own. To use the same `.env` the CLI
reads:

```python
from dotenv import load_dotenv

from aixeval import build_client_from_env

load_dotenv()
judge = build_client_from_env()  # JUDGE_PROVIDER + JUDGE_MODEL_*
```

## Lower-level API

`evaluate` is ingest, optional judges, scoring, and card roll-up in one
call. Each step is public if you need to change one:

| Step | Function |
|---|---|
| Ingest any supported shape | `aixeval.ingest.ingest_any` |
| Inspect AI `.eval` archives (one result per sample) | `aixeval.ingest.ingest_inspect_eval` |
| Score a sealed record | `aixeval.scorecard.score_metrics` |
| Roll rows up into the card | `aixeval.scorecard.build_profile` |
| Re-grade under different cutoffs | `aixeval.reband.reband_profile` |

See the [API reference](../api.md).

## Stability

- **Public API:** the names exported from `aixeval` and each
  module's `__all__` (`aixeval.ingest`, `aixeval.scorecard`,
  `aixeval.judge`, `aixeval.bundle`, `aixeval.reband`). Anything else, including
  `aixeval.ui`, can change without notice.
- **Versions:** while AIXeval is 0.x, a minor release (0.2 to 0.3) may
  change the public API or how a metric is scored. Every such change is
  listed in the
  [changelog](https://github.com/VectorInstitute/AIXEval/blob/main/CHANGELOG.md).
- **Comparing runs:** compare cards produced by the same
  `aixeval_version`. Re-score older runs after you upgrade.
- **Questions and requests:** open an issue on
  [GitHub](https://github.com/VectorInstitute/AIXEval/issues).

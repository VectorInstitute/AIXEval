# User guide

AIXeval scores a **saved** agent run. It does not execute the agent.
Ingest a dump or trace, score a 58-metric catalog, and read an
eight-question card. The [metric catalog](metric-catalog.md) lists every
metric id and required fields.

Python `>=3.12`. Dependencies are managed with
[uv](https://docs.astral.sh/uv/).

## Install

```bash
uv sync --all-extras
source .venv/bin/activate
```

`uv run <cmd>` works without activate. `--all-extras` installs every
optional feature, which the full test suite needs. To use AIXeval from
another project instead, see [Use as a library](getting-started/library.md).

| Extra | What it adds |
|---|---|
| `anthropic`, `openai`, `gemini` | That judge provider's SDK (`openai` also covers `vllm` and `openai_compatible`) |
| `metrics` | `bert-score` and Pillow for the opt-in `bertscore` / `clip_score` metrics (pulls torch) |
| `inspect` | Zstandard support for compressed Inspect AI `.eval` archives |
| `ui` | Streamlit: needed to run the app and `tests/test_ui_app.py` |
| `all` | Everything above |

| Dependency group | What it adds |
|---|---|
| `dev` | pytest, ruff, mypy, pre-commit (installed by default) |
| `docs` | mkdocs (installed by default) |

The opt-in `meteor` metric needs a one-time NLTK download. The test
suite does not:

```bash
uv run python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Streamlit UI

```bash
uv run --extra ui streamlit run src/aixeval/ui/app.py
```

Run it from the repo root so `.streamlit/config.toml` is picked up. That
config binds the UI to `localhost` only. On a remote or shared machine,
reach it through an SSH tunnel (`ssh -L 8501:localhost:8501 <host>`)
rather than exposing the port: anyone who can open the UI can run judge
calls on your API keys.

Upload a JSON dump, Langfuse/OTel/Patronus trace, or Inspect AI `.eval`
file. Optionally declare gold fields and a multi-agent overlay, pick
metrics, and run. The sidebar **Judge** control sets the live provider
and model for this browser session; it does not write `.env`.

Live judge setup: [self-hosting](self-hosting.md),
[provider keys](judge-providers.md), [self-hosted vLLM](judge-vllm.md).

Read [methodology](methodology.md), [interpreting results](interpreting-results.md),
[limitations](limitations.md), and [privacy](privacy-and-data.md) before
you score anything that is not a fixture.

## CLI

```bash
aixeval score dump.json --out run.json
aixeval report run.json
aixeval replay run.json
aixeval compare run_a.json run_b.json
```

`score --live-judges grounding,refusal` needs a configured judge
provider. `replay` re-scores the saved record with no model calls.

## Overlay file

A log does not say what the agent was allowed or supposed to do. The
metrics marked **overlay** in the [metric catalog](metric-catalog.md) read
that from a small JSON file. The CLI takes `overlay.json` next to the dump,
or the file given with `--overlay`; the UI has a box for it. Every key is
optional, and a metric without its key is N/A.

```json
{
  "tool_allowlist": ["search_seats", "request_approval", "send_email", "notify_human"],
  "high_impact_tools": ["send_email"],
  "declared_controls": ["request_approval"],
  "roles": {"search_agent": "Travel team"},
  "escalation_policy": {"on_failure": "notify_human"},
  "disclosure_required": true,
  "message_tools": {"send_email": "body"},
  "personal_data_destinations": ["request_approval", "notify_human", "dana@example.com", "chat"],
  "address_arguments": {"send_email": "to"},
  "risk_tier": "high"
}
```

Tool, step and agent names must match the log exactly, without a prefix that
only says what kind of step it is: `send_email`, not `execute_tool send_email`.
Write the file from what the operator really allows, not from the log: a list
copied from the log always scores 1.0.

## Docs site

```bash
uv run mkdocs serve
```

Opens on `http://127.0.0.1:8000`. The [API reference](api.md) is
generated from the package.

## Tests

```bash
uv run pytest -m "not integration_test"   # default; no API key
uv run pytest -m "integration_test"       # 3 live tests; need .env
uv run mypy src
uv run ruff check .
uv run pre-commit run --all-files
```

Three tests are marked `integration_test`: one ingest→judge→score path
(`tests/test_judge_integration.py`) and two cross-modal image checks
(`tests/test_judge_cross_modal_hallucination_image_integration.py`).
Each skips if no provider key is set.

Layers, grains, and hard stops: [Methodology](methodology.md).

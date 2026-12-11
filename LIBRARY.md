# AIXeval as a library

Branch: `feat/library-api` · Target release: **v0.2.0** · Status: ready for review, not yet merged or tagged

## Why

AIXeval already worked as a CLI and a Streamlit app, but using it from
another project was awkward:

- Every install pulled all three LLM SDKs and torch (through `bert-score`),
  even for someone who only wanted to score a dump.
- There was no single entry point. You had to know how `ingest_dump`,
  `score_metrics` and `build_profile` fit together.
- Library code loaded `.env` behind the caller's back, changing their
  `os.environ` on import or client construction.
- Results were untyped dicts, with no stated public API.

This branch makes AIXeval something anyone can `uv add` into a
notebook, pipeline or CI job and use with one call.

## Using it

Install a pinned tag. Pick the extras you need:

```bash
uv add "aixeval[openai] @ git+https://github.com/VectorInstitute/AIXEval@v0.2.0"
```

| Extra | Adds |
|---|---|
| *(none)* | Ingest and every deterministic metric |
| `anthropic`, `openai`, `gemini` | That judge provider's SDK (`openai` also covers `vllm` and `openai_compatible`) |
| `metrics` | Opt-in `bertscore` / `clip_score` (pulls torch) |
| `inspect` | Zstandard-compressed Inspect AI `.eval` files |
| `ui` | The Streamlit app |
| `all` | Everything |

Score a run:

```python
from aixeval import evaluate

card = evaluate("run.json", declared_fields={"expected": "yes"})
card.grades                 # {"capability": 4, "robustness": None, ...}
card.result("task_success") # one graded row
card.to_bundle()            # same format as `aixeval score --out`
```

With a live judge (each judge metric is one paid call, and none run unless named):

```python
from aixeval import build_client, evaluate

judge = build_client("openai_compatible", "gpt-oss-120b", base_url="https://<gateway>/v1", api_key="...")
card = evaluate("trace.json", judge=judge, live_judges=["grounding", "refusal"])
card.judge_errors           # {} when every call succeeded
```

The library does not read `.env`. Either pass settings to `build_client`,
or call `dotenv.load_dotenv()` and then `build_client_from_env()`.

For our team's model proxy, use the `openai_compatible` provider. The
proxy URL and key are shared internally, not in this public repo. Set
`OPENAI_COMPATIBLE_SEND_TEMPERATURE=0`, because the proxy rejects an
explicit temperature for some models.

Full user docs: [`docs/getting-started/library.md`](docs/getting-started/library.md).

## What changed

| Area | Change | Main files |
|---|---|---|
| Dependencies | Provider SDKs, `bert-score` and `zipfile-zstd` became extras. `ui` moved from a dependency group to an extra. Unused `langfuse` and `opentelemetry-api` removed | `pyproject.toml`, `uv.lock` |
| Imports on demand | `import aixeval` and `import aixeval.judge` load no provider SDK. A missing extra raises `ModuleNotFoundError` naming the install command | `_optional.py`, `judge/__init__.py`, `judge/config.py`, the client modules, `bertscore.py`, `clip_score.py`, `trace_inspect.py` |
| Configuration | `.env` is loaded only by the CLI and the UI, from the launch directory. `build_client(..., api_key=, base_url=)` | `judge/config.py`, `cli.py`, `ui/app.py`, client constructors |
| New provider | `openai_compatible` for any hosted OpenAI Chat Completions gateway | `judge/openai_compatible_client.py` |
| Entry point | `aixeval.evaluate()` returns a frozen `Scorecard`. Top-level names load on first use | `evaluation.py`, `__init__.py` |
| Public API | `py.typed`; `__all__` added to `bundle` and `reband`; `ingest_inspect_eval` exported from `aixeval.ingest` | `py.typed`, `bundle.py`, `reband.py`, `ingest/__init__.py` |
| CI | New `minimal-install` job installs the built wheel with no extras and smoke-tests it. The unit-test job no longer passes the removed `--group ui` | `.github/workflows/unit_tests.yml` |
| Docs | New library page; provider docs, `.env.example`, install commands, API reference, CHANGELOG | `docs/`, `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md` |

## Breaking changes and migration

| Who | What breaks | Fix |
|---|---|---|
| Anyone installing the package | Provider SDKs and torch are no longer installed by default | Install the extra you use, or `aixeval[all]` for the old set |
| Python callers relying on `.env` | `build_client_from_env()` and friends no longer read `.env` | Call `dotenv.load_dotenv()` first, or pass `api_key=` / `base_url=` |
| Contributors | `uv sync --dev` no longer installs what the tests import | `uv sync --all-extras` |
| Anyone running the UI | `uv run --group ui ...` fails, because the group is gone | `uv run --extra ui streamlit run src/aixeval/ui/app.py` |

CLI and UI users who launch from the folder holding their `.env` see no change.

## Design decisions

- **Install from git tags, not PyPI.** PyPI publishing was turned off on
  purpose. A tag pin needs no new infrastructure, and it locks the
  metric definitions a team's scores depend on.
- **A generic `openai_compatible` provider, not a Vector-named one.**
  The old demo `VectorClient` was `VLLMClient` with a different URL and
  key. The generic provider works for any gateway, keeps internal URLs
  out of the public repo, and replaces the Vector-specific temperature
  rule with one setting. `vllm` is unchanged.
- **No `.env` in library code.** A library should not change its caller's
  process environment. The CLI and UI now use
  `find_dotenv(usecwd=True)`, which finds the `.env` in the launch
  directory. Before, `.env` was searched for relative to the installed
  package's location, which only worked by accident in a source checkout.
- **`evaluate()` takes `judge` and `live_judges` together, or neither.**
  Judge calls cost money and send data to a provider, so none ever runs
  implicitly.
- **`evaluate()` reads no sidecar files.** The CLI picks up
  `declared.json`, `overlay.json` and `scenario.json` next to a dump.
  The library takes those as arguments instead.
- **`Scorecard` wraps the existing dicts, it doesn't replace them.**
  `results` and `profile` keep their current shape, so bundles, reband
  and replay are unaffected. Fully typed result rows are Phase 2.
- **The module is `evaluation.py`, not `evaluate.py`.** A submodule
  with the same name as the `evaluate` function would shadow it on the
  package once anything imported the module.
- **Security pins stay in core.** Small packages such as `requests` and
  `urllib3` keep their version floors, so a teammate's existing
  environment is upgraded past known CVEs.

## Verification

Checked against the built sdist and wheel (the wheel built from the
sdist, as `pip install git+...` does), installed into fresh
environments and run from outside the repo:

| Check | Result |
|---|---|
| Unit tests | 1141 pass (1106 on `main`). They also pass with a deliberately misleading `.env` in the working directory |
| `ruff`, `mypy src`, strict docs build, pre-commit hooks | Clean |
| Each extra in a fresh environment (`core`, `anthropic`, `openai`, `gemini`, `inspect`, `ui`) | `evaluate()` works. Exactly the expected providers build; the rest name their extra |
| Streamlit app from an installed `[ui]` | Renders with no errors |
| Python 3.13 | Works |
| CLI from the wheel: `score`, `report`, `replay`, `reband`, `compare` | All work; bad input gives a one-line error. `.env` is read from the launch directory |
| Inspect `.eval`, Zstandard and Deflate archives | Read with `[inspect]`; without it, Zstandard gives the install hint and Deflate still reads |
| `pip` (not uv) resolving `aixeval[all]` from PyPI | Resolves (124 packages, torch 2.15) |
| `pip-audit` on the locked environment | No known vulnerabilities |
| Artifact contents | No `.env`, keys, caches or editor folders; licence and NOTICE included |
| Live call through the team proxy via `openai_compatible` | Connection and a full `evaluate()` live judge both work, including a Claude model with `OPENAI_COMPATIBLE_SEND_TEMPERATURE=0` |

Problems found and fixed during verification:

- `from aixeval.judge import *` failed without every provider SDK. The
  lazy client classes are now kept out of `__all__` (still importable
  by name).
- With protobuf installed (it comes with Streamlit) but not
  `google-genai`, the Gemini import raised a bare `ImportError` with no
  install hint. It now imports `google.genai` by full path.
- `VLLM_BASE_URL=` left blank, as `.env.example` ships it, produced an
  empty URL. Blank now means the localhost default. This bug was already
  on `main`.
- `filelock` 4.2.10 has 30 published CVEs. The floor is now 4.3.0 (locked
  at 4.4.2). Also already on `main`, where CI's pip-audit job will fail too.

Known limitation: on Alliance / Compute Canada clusters, the site `pip`
config uses a local wheelhouse with constraints that block the `ui`,
`metrics` and `all` extras. Use `uv` there, as the docs recommend.
Installing from a git tag can only be tested once the tag exists; the
same build path (sdist, then wheel) was tested instead.

## Suggested review order

The branch reads best as four commits or PRs:

1. Extras and imports on demand (`pyproject.toml`, `uv.lock`, `_optional.py`, client modules, `judge/__init__.py`)
2. Configuration and the new provider (`judge/config.py`, `openai_compatible_client.py`, `cli.py`, `ui/app.py`, `tests/test_judge_config.py`)
3. Entry point and public API (`evaluation.py`, `__init__.py`, `py.typed`, the `__all__` additions, `tests/test_evaluate.py`)
4. CI, docs, and the version bump

## Release checklist

- [ ] Merge to `main`
- [ ] Move the CHANGELOG `[Unreleased]` entries to `[0.2.0]` with the date
- [ ] Update `CITATION.cff` (`version`, `date-released`, and the preferred-citation `version`)
- [ ] Tag `v0.2.0` (the release workflow attaches the wheel and sdist)
- [ ] Share the install line and the internal proxy settings with the team

## What's next

**Phase 2, once people are using it**
- Typed result objects in place of raw dict rows.
- Record the package version and metric-catalog version in every run
  bundle, so `compare_bundles` can warn when comparing across versions.
- A way for users to register their own metrics and ingest formats
  through Python entry points, without forking. Only worth building
  when someone asks for it.
- An internal package index, or turning PyPI back on, if installing from
  git becomes a nuisance.

**Phase 3, only if there's demand:** the shared HTTP service stubbed in
`aixeval.serve`, for people who won't run Python.

## Open questions

- Should `evaluate()` accept Inspect `.eval` archives directly and return
  one card per sample? Today it points callers at `ingest_inspect_eval`.
- Do we want a one-release deprecation warning for the `.env` change
  instead of a clean break? That only matters if there are Python callers
  outside the team.

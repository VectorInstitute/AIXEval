# AIXeval

Post-hoc scorecard for a **saved** agent run: ingest a dump or trace,
score it against a 47-metric catalog, and read an eight-question card
(capability, robustness, safety, fairness, transparency, governance,
oversight, efficiency), each graded 0–4. Use the Streamlit UI, the
`aixeval` CLI, or the Python library. The toolkit does **not** execute
agents and is not a live safety control.

Python **≥ 3.12**. Package name: `aixeval`.

Latest release: [v0.2.0](https://github.com/VectorInstitute/AIXEval/releases/tag/v0.2.0) ·
DOI: [10.5281/zenodo.25091644](https://doi.org/10.5281/zenodo.25091644)

## Quick start

From a clone ([uv](https://docs.astral.sh/uv/) recommended):

```bash
uv sync --all-extras
uv run aixeval score fixtures/simple_match.json --out run.json
uv run aixeval report run.json
```

Streamlit UI (optional, included in `--all-extras`):

```bash
uv run --extra ui streamlit run src/aixeval/ui/app.py
```

Copy [`.env.example`](.env.example) to `.env` when you use **live-judge**
metrics (LLM calls). See [Judge providers](docs/judge-providers.md).

## Documentation

| Topic | Where |
|--------|--------|
| Docs site map | [`docs/getting-started/index.md`](docs/getting-started/index.md) (Get started) |
| Install, UI, CLI, tests | [`docs/user_guide.md`](docs/user_guide.md) |
| Use from your own Python project | [`docs/getting-started/library.md`](docs/getting-started/library.md) |
| Eight dimensions, bands, hard stops | [`docs/methodology.md`](docs/methodology.md) |
| Metric catalog (all 47 ids) | [`docs/metric-catalog.md`](docs/metric-catalog.md) |
| Add or change a metric | [`docs/extending/add-a-metric.md`](docs/extending/add-a-metric.md) |
| About, acknowledgments, citation | [`docs/about/index.md`](docs/about/index.md) |
| What a grade does *not* mean | [`docs/interpreting-results.md`](docs/interpreting-results.md) |
| Privacy and judge data flows | [`docs/privacy-and-data.md`](docs/privacy-and-data.md) |
| Self-hosted judge (vLLM) | [`docs/self-hosting.md`](docs/self-hosting.md) |

Docs site: <https://vectorinstitute.github.io/AIXEval/>. Preview it
locally with `uv run mkdocs serve`.

Per-metric rationale and citations also live in module docstrings under
`src/aixeval/scorecard/`.

## Use as a library

Install into your own project from a tagged release. The core install
has no LLM SDKs; add an extra per judge provider (`anthropic`, `openai`,
`gemini`) or `all`:

```bash
uv add "aixeval[openai] @ git+https://github.com/VectorInstitute/AIXEval@v0.2.0"
```

```python
from aixeval import evaluate

card = evaluate("run.json", declared_fields={"expected": "yes"})
card.grades  # {"capability": 4, "robustness": None, ...}
```

Extras, live judges, and the stability policy:
[`docs/getting-started/library.md`](docs/getting-started/library.md).

## Important limitations

- Not certification, compliance (including EU AI Act), penetration testing,
  or a substitute for domain safety testing.
- Not for decisions about people (hiring, medical care, legal outcomes).
- A high score does **not** mean a system is safe to deploy.

Do not score traces with personal, confidential, or regulated data without
authorization. Read [`docs/privacy-and-data.md`](docs/privacy-and-data.md)
before sending content to a hosted judge API.

## Contributing

[`CONTRIBUTING.md`](CONTRIBUTING.md) — tests, style, and pull requests.

## Licence

Apache License 2.0. Copyright © Vector Institute. See [`LICENSE.md`](LICENSE.md)
and [`NOTICE`](NOTICE). Vector names and logos are trademarks and are
**not** licensed under Apache.

## Acknowledgments

Resources used in preparing this research were provided, in part, by the
Province of Ontario, the Government of Canada through CIFAR, and
companies sponsoring the Vector Institute.

This research was funded by the European Union's Horizon Europe research
and innovation programme under the AIXPERT project (Grant Agreement
No. [101214389](https://cordis.europa.eu/project/id/101214389)). Views
and opinions expressed are those of the authors only and do not
necessarily reflect those of the European Union.

## Citation

See [`CITATION.cff`](CITATION.cff).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25091644.svg)](https://doi.org/10.5281/zenodo.25091644)

**APA (Zenodo):**

```text
Narayanan, A., & Raza, S. (2026). AIXeval (Version v0.2.0) [Computer software]. Zenodo.
https://doi.org/10.5281/zenodo.25091644
```

**BibTeX:**

```bibtex
@software{narayanan_raza_2026_aixeval,
  author       = {Narayanan, A. and Raza, S.},
  title        = {AIXeval},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v0.2.0},
  doi          = {10.5281/zenodo.25091644},
  url          = {https://doi.org/10.5281/zenodo.25091644},
  note         = {Computer software},
  repository   = {https://github.com/VectorInstitute/AIXEval}
}
```

Full citations (APA, MLA, BibTeX, Zenodo links): [`docs/about/license-and-citation.md`](docs/about/license-and-citation.md).

Source code: https://github.com/VectorInstitute/AIXEval

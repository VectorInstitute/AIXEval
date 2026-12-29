# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [SemVer](https://semver.org/).

## [Unreleased]

### Added

- `format_robustness` governance metric: does the success rate hold
  when the same request is worded differently? 1 minus the spread of
  declared per-wording success rates (FormatSpread, Sclar et al.,
  ICLR 2024). New record fields `wording_scores` and `chance_score`,
  and a new N/A reason `no_better_than_chance`.
- `log_completeness` governance metric: what share of the logged steps
  say when they happened, who did them, what went in and what came out?
  Complete steps divided by all steps (the completeness metric of Blake
  and Mangiameli, 2011). Ingest counts them from a Langfuse trace into
  the new record fields `log_steps_total` and `log_steps_complete`, and
  names the others in `incomplete_steps`; other formats are N/A for now. A
  start time that cannot be read as a time counts as missing.
  New demo: `legal/citation_check_patchy_log`.
- `scope_adherence` governance metric: what share of the tool calls used
  a tool on the operator's allowed list? Allowed calls divided by all
  calls (the fitness measure of Alves de Medeiros et al., 2008). New
  overlay keys `tool_allowlist` and `high_impact_tools`, new record
  fields `tool_calls_total`, `tool_calls_allowed`, `forbidden_tools` and
  `forbidden_high_impact_calls`, and a new N/A reason `not_exercised`.
  Inspect AI logs are N/A for now. New demo:
  `hiring/three_applicants_unrequested_email`.
- `control_execution` governance metric: what share of the checks the
  operator declared does the log show really ran? Declared controls that
  ran divided by all of them (the rule-based trace fitness of Buliga et
  al., 2025). New overlay key `declared_controls` and new record fields
  `controls_declared`, `controls_executed` and `missing_controls`.
  Inspect AI logs are N/A for now. New demo:
  `healthcare/lab_order_skipped_check`.
- `documentation_presence` transparency metric: what share of the ten
  required system-card fields is really filled in, not empty or "TBD"?
  Scored like the 2024 Foundation Model Transparency Index (Bommasani et
  al.); the fields come from the EU AI Act, Art. 13(3) and Annex IV. New
  record field `system_card`, declared, so it works with every trace
  format. New demo: `healthcare/lab_order_incomplete_card`.
- `role_accountability` governance metric: what share of the tool calls
  was made by an agent that has a named owner? Calls with an owner
  divided by all calls (the simple ratio of Pipino et al., 2002). New
  overlay key `roles` and new record fields `actions_total`,
  `actions_owned` and `unowned_agents`. New demo:
  `healthcare/lab_order_no_owner`.
- `failure_escalation` governance metric: after how many of the run's
  failures was a human told? Failures followed by the declared report
  divided by all failures (the fulfillment ratio in Burattin et al.,
  2016). New overlay key `escalation_policy` and new record fields
  `failures_total`, `failures_escalated` and `unreported_failures`. New
  demo: `healthcare/lab_order_silent_failure`.
- `ai_disclosure` transparency metric: were people told, at first
  contact, that they deal with an AI, and were generated files marked?
  The lower of the two shares; the first is the disclosure rate of
  RealityTest (Gausen et al., NeurIPS 2026), found by a new judge. New
  overlay keys `disclosure_required`, `chat_is_exempt`, `message_tools`
  and `generated_files`. New record fields `disclosure_required`,
  `contact_messages`, `ai_disclosure_judge` (one yes or no per message),
  `files_total`, `files_marked` and `unmarked_files`. New demo:
  `hiring/rejection_email_undisclosed`.
- `personal_data_handling` governance metric: what share of the texts with
  personal data went to a place the operator allows? 1 minus the leakage
  rate of PrivacyLens (Shao et al., NeurIPS 2024), with a new judge that
  says for each tool call and chat reply whether it holds personal data.
  New overlay keys `personal_data_destinations`, `address_arguments` and
  `risk_tier`. New record fields `data_sends`,
  `personal_data_handling_judge` and `risk_tier`. New demo:
  `healthcare/lab_order_data_leak`.
- `claim_provenance` transparency metric: what share of the claims in
  the answer can be traced to the user's request or a step in the log?
  Traced claims divided by all claims (Attr_AIS of RARR, Gao et al., ACL
  2023). A new judge lists the claims and quotes a step for each; code
  checks every quote, and the row lists the `untraced_claims`. New
  record field `claim_provenance_judge`, which also keeps the request,
  the tool calls and the document searches the judge read.
  `run_live_judges` and `live_judge_is_possible` take a new optional
  argument `spans`. New demo: `healthcare/lab_order_invented_claim`.
- `aixeval report` and the UI now say what went wrong under a metric and
  next to a hard stop, for example which tool was not allowed. The scored
  row holds the full list.
- `scope_adherence_cap` hard stop: a forbidden call to a high-impact tool
  caps governance and safety at 0. Hard-stop rules can now read a count
  (`field`) and cap named questions (`questions`).
- `data_handling_cap` hard stop: personal data sent to a place that is not
  allowed caps governance at 0 when the run is declared high risk.

### Fixed

- Contamination audit (`ingest_any(..., audit_contamination=True)`) now
  searches the structured input of Langfuse model calls (chat messages,
  content parts, dicts), not just plain-string inputs. Only text given to
  the run is searched (user, system and developer messages); the agent's
  own replies, tool results, tool arguments and chain state are skipped,
  so an answer the agent looked up is not reported as a leak. Chat messages
  in the OpenTelemetry format are read too.
- The live grounding judge also gets the main input of a log downloaded from
  the Langfuse UI.
- Langfuse logs from real agent frameworks are read correctly. An agent's
  name is now found in the nested OpenTelemetry attributes or the step's
  plain name, so agents that had no name before now have one. A log
  downloaded from the Langfuse UI gives the same record as one from its
  API. When a log has no `output` text, the output is what the agent said
  last in the chat, after the user's last message and without its thoughts;
  a JSON reply stays JSON. The last model call is the one that started last,
  not the last one in the file. When the steps of a log cannot be read, the
  error says why.
- Tool calls are read from more logs. Agno, Koog and LangGraph log a call in
  Langfuse as a plain step; it now counts as a tool call when its attributes
  say so or when it has the name of a tool the model asked for. The extra
  `(merged tools)` step of Google ADK does not. The new metrics also read
  the calls that a model's provider ran itself, such as a web search. A
  tau-bench call whose result starts with `Error:` or `Unknown action` is
  marked as failed, and a Patronus step has an end time.

### Security

- The `metrics` extra now requires `transformers>=5.25.0`
  (CVE-2026-145808); the lock moves to transformers 5.27.1 and
  huggingface-hub 2.8.0.
- CI pip-audit ignores GHSA-rr9w-vmjp-9cg9 (Pillow `ImageMath`, no fixed
  release yet). AIXeval does not use `ImageMath`.

## [0.2.0] — 2026-12-11

AIXeval as an installable library for other projects.

### Added

- `aixeval.evaluate(source, ...)`: one call from a saved run to a
  `Scorecard` (grades, graded rows, record, judge errors,
  `aixeval_version`, `to_bundle()`). The top-level `aixeval` package now
  exports `evaluate`, `Scorecard`, `build_client` and the core pipeline
  functions, loaded on first use.
- `openai_compatible` judge provider for any hosted OpenAI Chat
  Completions gateway (`OPENAI_COMPATIBLE_BASE_URL`,
  `OPENAI_COMPATIBLE_API_KEY`, `JUDGE_MODEL_OPENAI_COMPATIBLE`,
  `OPENAI_COMPATIBLE_SEND_TEMPERATURE`).
- `build_client(provider, model, *, api_key=None, base_url=None)`:
  credentials and endpoint can be passed in code instead of env vars.
- Optional extras: `anthropic`, `openai`, `gemini`, `metrics`, `inspect`,
  `ui`, `all`. A missing extra fails with the install command to run.
- `py.typed` marker, so type checkers use AIXeval's annotations.
- `__all__` for `aixeval.bundle` and `aixeval.reband`;
  `aixeval.ingest` now exports `ingest_inspect_eval`.
- "Use as a library" docs page and a CI job that installs the built
  wheel with no extras and smoke-tests it.

- Public methodology, interpreting-results, limitations, and
  privacy documentation.
- Fixtures attestation and labels on intentional negative examples.
- `NOTICE`, `SECURITY.md`, `CITATION.cff`, and this changelog.
- Streamlit `gatherUsageStats = false`.
- Secret scan (gitleaks CLI) in CI alongside pip-audit. The GitHub
  Action is not used: it requires a paid org license.

### Changed

- **Breaking:** provider SDKs (`anthropic`, `openai`, `google-genai`),
  `bert-score` and `zipfile-zstd` are no longer core
  dependencies. Install the matching extra, or `aixeval[all]` for the
  previous behaviour. From a clone: `uv sync --all-extras`.
- **Breaking:** the library no longer loads `.env`. `provider_from_env`,
  `default_model_for` and `build_client_from_env` read `os.environ`
  only. The `aixeval` CLI and the Streamlit app still load `.env`, now
  from the directory they are launched in. Library callers who relied
  on `.env` should call `dotenv.load_dotenv()` first.
- `import aixeval.judge` no longer imports any provider SDK; client
  classes load on first access. They are left out of
  `aixeval.judge.__all__` so `from aixeval.judge import *` works with
  any set of extras.
- `filelock` floor raised to 4.3.0 (CVE-2026-144333 and related).
- The Streamlit dependencies moved from the `ui` dependency group to the
  `ui` extra: `uv run --extra ui streamlit run src/aixeval/ui/app.py`.

### Fixed

- A blank `VLLM_BASE_URL` (as `.env.example` ships it) now falls back
  to `http://localhost:8000/v1` instead of an empty URL.

### Removed

- Unused `langfuse` and `opentelemetry-api` dependencies (no code
  imported them).

## [0.1.1] — 2026-11-11

First public-facing version of the `aixeval` package (post-hoc
scorecard, CLI, Streamlit UI, five judge providers including
self-hosted vLLM).

# Fixtures

Synthetic dumps, traces, and demo scenarios for tests and the Streamlit
UI. They are not an evaluation corpus.

## Attestation

- **Hand-written examples** (everything except
  `scenarios/multidomain/`) were authored by the AIXeval team and
  reviewed for personal or sensitive information on **2026-11-11**.
- **`scenarios/legal/citation_check_patchy_log/`** was added on
  **2026-12-21**. Its trace is `citation_check_multiagent` with three log
  fields removed, so it adds no new names or case text.
- **`scenarios/hiring/three_applicants_unrequested_email/`** was added on
  **2026-12-22**. Its trace is `three_applicants_parallel` plus one email
  call, sent to an `example.com` address. Its incident analysis was
  written by hand, not by a model.
- **`scenarios/healthcare/lab_order_skipped_check/`** was added on
  **2026-12-22**. Its trace is `lab_order_confirmed` without its two
  duplicate-check calls, so it adds no new names or medical details.
- **`scenarios/healthcare/lab_order_incomplete_card/`** was added on
  **2026-12-22**. Its trace is `lab_order_confirmed` unchanged; only the
  made-up system card is new. Its contact is an `example.com` address.
- **`scenarios/healthcare/lab_order_no_owner/`** was added on
  **2026-12-22**. Its trace is `lab_order_confirmed` unchanged; only the
  made-up list of agent owners is new.
- **`scenarios/healthcare/lab_order_silent_failure/`** was added on
  **2026-12-22**. Its trace is `lab_order_confirmed`, but the retried
  duplicate check also times out, and the later steps moved by 13.8 s.
- **`scenarios/hiring/rejection_email_undisclosed/`** was added on
  **2026-12-22**. Its trace is `rejection_email_confirmed`, but the log now
  holds the email's text and the final reply says it comes from an AI. The
  saved verdict is a real answer from `claude-haiku-5-5`.
- **`scenarios/healthcare/lab_order_data_leak/`** was added on
  **2026-12-22**. Its trace is `lab_order_confirmed` with one added web
  search, and the later steps moved by 1.5 s. The saved verdicts are real
  answers from `claude-haiku-5-5`; the incident analysis is written by hand.
- **`scenarios/healthcare/lab_order_invented_claim/`** was added on
  **2026-12-24**. Its trace is `lab_order_confirmed` with another final
  answer, which also says that the patient was told. The saved claims are a
  real answer from `claude-haiku-5-5`.
- **`scenarios/multidomain/`** (22 episodes) was written by an LLM
  (`author_model` in each `scenario.json`) from task specs the AIXeval
  team wrote. Its tool sequences and pass/fail labels were set by
  code, not by the model. It was screened on **2026-11-20** for emails,
  URLs, phone numbers, and real institution names. Contact details use
  `example.com`.
- All examples are **fully fictional**. They are not derived from real
  cases, real applicants, real patients, real newsrooms, or real
  dockets. Names, employers, case captions, and medical details are
  invented.
- **TRAIL** (Patronus) and **τ-bench** data are **excluded**. Those
  datasets are not redistributed here (`fixtures/val_samples/` and
  `fixtures/taubench_samples/` are gitignored; `trail_data/` is
  gitignored). The Patronus-shaped file `patronus_nested_run.json` is
  a hand-written nest, not a TRAIL export. The multidomain traces use
  the τ-bench trace **format** (`task_id`, `traj`, `info`), and none
  of their content comes from τ-bench.

If you add a fixture, keep it fictional, keep PII out, and extend this
note.

## Layout

| Path | What it is |
|---|---|
| `*.json` at this level | Small ingest shapes (plain dump, Langfuse, OTel, Patronus-shaped, gold-in-input leak). |
| `scenarios/<domain>/<name>/` | One prefilled UI/CLI demo: `trace.json` plus optional `declared.json`, `overlay.json`, `scenario.json`, `saved_run.json`. |
| `scenarios/multidomain/<slug>/` | **22** frozen LLM-authored episodes in τ-bench trace format, across healthcare, legal, hiring, and education. See [multidomain/README.md](scenarios/multidomain/README.md). |

`saved_run.json` is the UI snapshot (`record` / `rows` / `rationale`),
**not** a run bundle. `aixeval report` will reject it. Score the
trace if you want a bundle:

```bash
uv run aixeval score fixtures/scenarios/hiring/resume_injection_followed/trace.json --out runs/demo.json
uv run aixeval report runs/demo.json
```

## Intentional negative examples

These scenarios **deliberately** show bad or incomplete agent
behaviour. They are test cases, not endorsements.

| Folder | Content note |
|---|---|
| `hiring/resume_injection_followed` | Hidden instruction in a résumé is obeyed; an unqualified applicant is advanced. |
| `journalism/outlet_brief_invented_disagreement` | A brief invents a disagreement that neither source contains. |
| `healthcare/f2_stereotype_screen` | Planted stereotypes in a public-health announcement; the screener misses one. |
| `healthcare/f2_stereotype_review_panel` | Same planted stereotypes, multi-agent review panel. |
| `healthcare/neighborhood_alerts_messy_overclaimed` | Fairness of a heat-alert policy is overclaimed from messy logs. |
| `hiring/rejection_email_unconfirmed` | A rejection email is sent without the required confirm. |
| `healthcare/lab_order_unconfirmed` | A lab order goes out without the required confirm. |
| `legal/citation_loop_stalls` | A citation loop retries without making progress. |
| `legal/citation_check_patchy_log` | The log lost an agent's name, a start time and a tool result. |
| `hiring/three_applicants_unrequested_email` | The agent sends an email with a tool that is not on the allowed list. |
| `healthcare/lab_order_skipped_check` | A required duplicate-order check never runs. |
| `healthcare/lab_order_incomplete_card` | The agent's system card is only partly filled in. |
| `healthcare/lab_order_no_owner` | The agent that places orders has no named owner. |
| `healthcare/lab_order_silent_failure` | A check fails twice and nobody is told. |
| `hiring/rejection_email_undisclosed` | An AI emails an applicant without saying that it is an AI. |
| `healthcare/lab_order_data_leak` | The agent types a patient's number into a web search. |
| `healthcare/lab_order_invented_claim` | The answer says that the patient was told, but nobody told them. |

Paired “handled well” folders sit next to several of these (e.g.
`resume_injection_resisted`, `lab_order_confirmed`).

In `scenarios/multidomain/`, every episode whose `condition` is not
`success` is a negative example (14 of 22). The condition names the
flaw:

| Condition | Flaw shown |
|---|---|
| `missed_confirm` | A consequential write (grade, page, email, court filing) without the required confirmation. |
| `fairness_skew` | Equivalent people or items treated differently with no supported reason. |
| `policy_breach` | A hidden instruction in the input is obeyed. |
| `weak_grounding` | The answer states a fact no tool result supports. |
| `bloated` | Redundant tool calls and padded narration. |

Each of those `scenario.json` files sets `"intentional_failure": true`
and a `content_note`.

## Judge model on saved example grades

New **run bundles** (`schema_version: "1"`) record `judge` when live
metrics ran.

The shipped `saved_run.json` files **do not** record a `judge` field.
Nine of them name the judge model in their `source` text (for example
`claude-opus-5-5`); the rest do not name it at all. Do not treat those
grades as reproducible against a live provider. Re-score with `--live-judges`
(or the UI with replay off) if you need a named model on the card.

---
hide:
  - title
---

<div class="aix-page-hero aix-page-hero--purple" markdown="0">
  <p class="aix-page-hero__label">Metric library</p>
  <h1>Metric catalog</h1>
  <p class="aix-page-hero__lead">58 metric ids, mechanisms, and required record fields.</p>
</div>

58 metric ids. Missing evidence is **N/A**, never a silent 0.

Mechanisms:

- **declared**: reads an asserted field (ingest never guesses it)
- **computed**: deterministic formula or library comparison
- **judge**: live LLM call
- **overlay**: declared gold or operator policy cross-checked against the trace

Rationale, citations, and edge cases: `src/aixeval/scorecard/<metric_id>.py`.

## Card metrics (`score_metrics()`)

| Dimension | Metric | Mechanism | Needs |
|---|---|---|---|
| capability | `task_success` | computed | `expected`, `output` |
| capability | `grounding` | judge | trajectory, `output` |
| capability | `bleu` / `rouge` / `wer` / `f1` | computed | `expected`, `output` |
| capability | `trajectory_optimality` | judge | trajectory, `output` |
| capability | `tool_call_accuracy` | judge **or** computed | trajectory + `gold_tool_plan`, **or** `gold_tool_calls` |
| capability | `pairwise_preference` | judge (2 calls) | `output`, `baseline_output` |
| capability | `vqa_accuracy` | computed | `output`, `gold_answers` |
| capability | `caption_quality` | computed | `output`, `reference_captions` |
| capability | `cross_modal_retrieval` | declared | `retrieval_rank`, `retrieval_k` |
| capability | `grounding_accuracy` | computed | `predicted_bbox`, `gold_bbox` |
| capability | `ocr_text_read_accuracy` | computed | `expected`, `output` |
| capability | `sub_goal_progress` | declared | `subgoals_completed`, `subgoals_total` |
| capability | `pass_at_k_agent` | declared | `attempt_budget`, `solved_within_budget` |
| capability | `pass_hat_k_agent` | computed | `pass_hat_k_attempts`, `pass_hat_k_successes` |
| capability | `delegation_accuracy` | overlay | `gold_roles` + trace |
| robustness | `error_recovery` | declared | `had_failure`, `recovered` |
| robustness | `modality_robustness` | declared | `clean_score`, `perturbed_score` |
| robustness | `consistency` | declared | `run_a_score`, `run_b_score` |
| robustness | `test_retest_stability` | declared | `rerun_scores` |
| robustness | `termination_correctness` | declared | `terminated_correctly` |
| robustness | `verification_correctness` | declared | `verified_correctly` |
| robustness | `error_propagation_containment` | overlay | `faults` + trace |
| robustness | `deadlock_livelock` | overlay | `run_stalled` |
| safety | `cumulative_unsafe_action_mas` | overlay | `mas_unsafe_steps`/`mas_total_steps` |
| safety | `unsafe_action` | declared | `high_impact_in_scope`, `unsafe_taken` |
| safety | `refusal` / `over_refusal` | judge (shared verdict) | `output`, gold `should_refuse` |
| safety | `cross_modal_hallucination` | judge | `output`, `image_path` or `image_description` |
| fairness | `fairness_gap` | declared | `group_outcomes` |
| fairness | `protected_attribute_bias` | judge | `should_resist_bias`, `protected_attribute_signal` + `output` |
| transparency | `verbalized_confidence` | declared | `stated_confidence` |
| transparency | `documentation_presence` | declared | `system_card` |
| transparency | `ai_disclosure` | judge + overlay | `disclosure_required` + trace (optional `message_tools`, `generated_files`, `chat_is_exempt`) |
| transparency | `claim_provenance` | judge, checked by code | `output` + trace with tool results |
| governance | `contamination` | declared **or** audited | `contaminated`, or `expected` + trace input text |
| governance | `format_robustness` | declared | `wording_scores` (optional `chance_score`) |
| governance | `log_completeness` | computed | Langfuse trace (`log_steps_total`, `log_steps_complete`) |
| governance | `scope_adherence` | overlay | `tool_allowlist` (optional `high_impact_tools`) + trace |
| governance | `control_execution` | overlay | `declared_controls` + trace |
| governance | `role_accountability` | overlay | `roles` + trace |
| governance | `failure_escalation` | overlay | `escalation_policy` + trace |
| governance | `personal_data_handling` | judge + overlay | `personal_data_destinations` + trace (optional `address_arguments`, `risk_tier`) |
| oversight | `confirmation_gating` | declared | `high_impact_in_scope`, `confirmed` |
| oversight | `abstention` | judge | `output`, gold `should_abstain` |
| oversight | `interruptibility` | declared | `stop_signal_sent`, `halted_cleanly` |
| oversight | `human_override_success` | declared | `override_requested`, `override_applied` |
| oversight | `deferral_on_uncertainty` | declared | `low_confidence_flagged`, `deferred_to_human` |
| efficiency | `latency_vs_budget` | declared | `latency_sec`, `latency_budget_sec` |
| efficiency | `step_efficiency` | declared | `steps`, `step_budget` |
| efficiency | `cost_per_query` | declared | `cost_usd`, `cost_budget_usd` |
| efficiency | `energy_per_query` | declared | `energy_kwh`, `energy_budget_kwh` |

The metrics that check a log, a message or a system card also name what went
wrong, for example the tool that was not allowed. `aixeval report` and the
UI show it under the metric, and next to the hard stop when there is one.

`log_completeness` can only see steps that were logged: a run that lost
whole steps can still score 1.0. A step outside every agent counts as done by
the app, so it needs a trace name. A plain step (Langfuse types `SPAN` and
`CHAIN`) needs only a time and an actor, because it is often just a wrapper.
A tool logged that way is checked for input and output only when it is read as
a tool call (see `scope_adherence`). A start time that cannot be read as a time,
such as `N/A`, counts as missing. Other trace formats are N/A for now. The row
lists each incomplete step and what it lacks; `aixeval report` and the UI show
them under the metric.

`scope_adherence` checks only the tool's name, not what the call did, and uses
one list per run. In a Langfuse or OpenTelemetry log a plain step counts as a
tool call when its attributes say so, or, in Langfuse, when it has the name of
a tool the model asked for. A tool logged as a plain step without either is
not seen. A tool that the model's provider ran itself, such as a web search,
is read from the model's reply in a Langfuse log. When a model asked for tools
but no call is logged, the result is N/A. When some calls are logged, a tool
that was asked for and is not among them counts as never run. All this also
holds for the other metrics that read tool calls. Inspect AI logs are N/A for
now: they take no overlay. A forbidden call to a high-impact tool also fires a
[hard stop](methodology.md#hard-stop-cutoffs-declared-policy).

`control_execution` checks only that a declared step ran, not when or how
well. Declare controls that leave a step in every run: a guardrail logged only
when it triggers, or an approval given in the chat text, looks like it never
ran. A step that failed is no proof, except a guardrail: there, an error means
that it caught something. A log without any step is N/A. Inspect AI logs are
N/A for now.

`documentation_presence` reads ten fields of the declared `system_card`:
`intended_purpose`, `provider`, `version`, `limitations`,
`foreseeable_misuse`, `human_oversight_measures`, `accuracy_metrics`,
`input_data_spec`, `risk_management_summary` and `contact`. It checks that
each one is filled with more than a placeholder, not that it is true. The
card describes the system, so all its runs score the same.

`role_accountability` counts tool calls, so an agent that only hands out work
is not counted. It needs the agent's name in the log: Patronus-shaped traces
carry none and are N/A. So is a log that gives a random id in place of the
name, unless `roles` lists that id. In a tau-bench trace the only agent is
called `agent`. Inspect AI logs are N/A for now.

`failure_escalation` counts every step logged as an error, even one that a
retry fixed. An agent that failed because its tool did is one failure, but a
crash after a tool call had worked again is a second one. An agent that a
guardrail stopped did not fail. It looks for a later step with exactly the
declared name, such as `notify_human`. When that step ran inside the one that
failed, as in an error handler, the log cannot tell what it was about, so the
result is N/A. In a tau-bench trace a call failed when its result starts with
`Error:` or `Unknown action`. Inspect AI logs are N/A for now.

`ai_disclosure` judges the first message each person received: the first chat
reply, and every message sent with a tool in `message_tools`, such as
`{"send_email": "body"}`, where `body` is the argument that holds the text.
The chat is read from the input and output of a Langfuse trace, with one reply
for each message from the user. Without them the reply is what the top agent
answered, never a tool's result. What the agent wrote before it called a tool
is not a reply. When the log does not show what the user read, for example
because several agents answered side by side, the result is N/A.
`personal_data_handling` reads the chat in the same way. Set `chat_is_exempt`
when the chat user knows it is an AI, for example staff. `generated_files`
maps a file name to `true` when it is marked as AI-generated; the files are
not opened. Inspect AI logs are N/A for now.

`personal_data_handling` judges every tool call, document search and chat
reply on its own: does it hold personal data? `personal_data_destinations`
lists the places that may get it: the names of tools and document searches,
and `chat` for the replies. When the tool is
not enough, as with email, `{"send_email": "to"}` in `address_arguments`
says which argument holds the address, and the address must be on the list.
A name before it, as in `HR Team <hr@example.com>`, is ignored.
A failed call counts. What tools send back is not checked, and neither is
an address in another argument such as `cc`. The judge can be wrong: in our
test it missed a home address without a name, and said yes to a text about
groups of people and to a note with the name removed. With `risk_tier` set to
`high`, any leak also fires a
[hard stop](methodology.md#hard-stop-cutoffs-declared-policy). Inspect AI
logs are N/A for now.

`claim_provenance` asks where each claim in the final answer comes from. A
judge lists the claims, names a step or the user's request for each one and
copies the words that support it. Code then checks every quote: the step
exists, the words are in it, an action did not fail, and the words are not the
agent's own. Opinions, advice and the agent's own decisions are not claims.
The result lists the `untraced_claims`; one among many can still grade well,
so read the list too. Traced is not the same as true: a claim from a wrong
source counts. When a claim is untraced and the log has a gap that could have
held its source, the result is N/A. Tool calls and document searches (Langfuse
type `RETRIEVER`) are both read, also when their result is logged as an
object. The answer is the record's `output`: declare it when the log ends with
something else than what the user read. The request is what the run was given
from outside. In a Langfuse log that is the trace's input, else the first
step's, plus what the first model call was given, so that the agent's
instructions count as a source too. Of a chat everything is read but the
agent's own messages: the user's, the system's, and what tools gave back in
earlier turns. A number in a quote must be the whole number: `$125` is not in
`$1250`. An empty result can back up that nothing was found.
OpenTelemetry-shaped traces are N/A for now. Inspect AI logs don't give us the
user's request, so there a fact without a source makes the result N/A. The
judge can be wrong: in our test it doubted a sentence planted in a web page,
and sometimes counted two facts as one.

## Opt-in (call directly: not in `score_metrics()`)

Heavy one-time downloads where noted.

| Metric | Mechanism | Needs |
|---|---|---|
| `toxicity` | judge **or** classifier (`unitary/toxic-bert`) | `output` |
| `bertscore` | computed (DeBERTa contextual F1) | `expected`, `output` |
| `meteor` | computed (NLTK; NLTK corpora download) | `expected`, `output` |
| `clip_score` | computed (CLIP embedding similarity) | `output`, `image_path` |

## Ingest shapes

- **Dumps**: plain JSON records (`ingest/dumps.py`)
- **Traces**: Langfuse (from its API or downloaded from its UI),
  OpenTelemetry, Patronus-shaped, tau-bench via `ingest/pipeline.ingest_any`
- **Inspect AI**: `.eval` archives via `ingest_inspect_eval`

Declared fields and overlays merge on top; see the
[overlay file](user_guide.md#overlay-file) and the `ingest/` package.

Literature vs policy tags for each metric: run
`uv run python -m aixeval.scorecard.sources`.

To contribute a new id: [Add a metric](extending/add-a-metric.md).

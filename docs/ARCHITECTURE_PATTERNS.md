# Architecture patterns

Alexandria uses small, practical versions of familiar design patterns. These
are descriptions of boundaries that already exist, not requirements to add
frameworks, interfaces, or Java-style class hierarchies.

## Find the implementation behind an entry point

Callers can still import a familiar module after a split. For example,
`app/project.py` exposes `group_into_chunks`, but its definition lives in
`app/orsted_chunk_builder.py`. Follow the import to change the implementation.
For a test double, patch the name where the caller looks it up.

| Start here | Follow the call |
| --- | --- |
| `app/routers/script.py` | The router includes `app/routers/ruijerd_script_*.py`. Uploads and generation have separate handlers. The shared helpers in `app/ruijerd_*.py` handle source import, recovery, and batch jobs. |
| `app/three_pass_generate.py` | `app/sylphiette_*.py` plans and runs the passes. `app/pass_quality.py` imports `app/roxy_*.py` for checks. `app/dialogue_spans.py` imports `app/aisha_*.py` for quote and dash conventions. |
| `app/routers/editor.py` | Chunk edits stay here. The included `app/routers/ariel_*.py` routers handle batch audio, exports, reports, and delivery. Their shared helpers live in `app/ariel_*.py`. |
| `app/book_state_transaction.py` | `ensure_book_state` takes the book lock. The `app/ghislaine_*.py` modules check file identity, record the journal, exchange files, recover, and clean up. |
| `app/static/index.html` | The browser runs classic scripts in order. Load `app-core.js` before `app-eris-*.js` and `app-kishirika-*.js` before `app-workbench.js`. |

The [full module map](../codebase-analysis-docs/CODEBASE_KNOWLEDGE.md#split-modules)
lists the other entry points and the files they import.

## Provider and voice selection

| Pattern | Implementation | Boundary |
| --- | --- | --- |
| Adapter | `app/llm_provider.py`, `app/tts.py`, `app/attribution_adapter.py` | Provider-specific clients, TTS backends, and served LoRA adapters are checked or used through app-level operations. |
| Strategy | `app/tts.py`, `app/attribution_prompt_variants.py` | Voice categories, narrator strategies, prompt variants, and local/remote inference select one behavior while preserving the caller contract. |
| Failover | `app/llm_provider.py` | `FailoverClient` switches once to the configured secondary profile and stays there for the remainder of a run. |

Keep these decisions centralized. A new caller should use the existing
resolver or provider helper instead of reimplementing local/remote or voice
classification logic.

## Work pipelines and task control

| Pattern | Implementation | Boundary |
| --- | --- | --- |
| Pipeline | `app/generate_script.py`, `app/review_script.py`, `app/project.py` | The entry points use `app/badigadi_*.py` for model calls, `app/cliff_*.py` for review checkpoints, and `app/orsted_*.py` for chunk and chapter plans. |
| State | `app/core.py` (`process_state`) | Long-running work exposes running, paused, cancelled, failed, and completed state to routes and status views. |
| Command | `app/core.py` and task routers | Start, pause, resume, and cancel operations act on a registered task rather than directly exposing worker internals. |
| Facade | `app/project.py` (`ProjectManager`) | Project loading, chunk rendering, timeline assembly, and export are presented as higher-level operations. |

Register long-running work in `process_state`. For a background request,
`reserve_background_task` calls `claim_gpu_task` and binds the pending claim
to the request. CPU-only work still needs a claim to prevent duplicate starts.
When a path needs both locks, take the book lock before the GPU mutex.
See the [script admission diagram](../codebase-analysis-docs/assets/task-admission.mmd).

## Safety boundaries

- `claim_gpu_task` performs the atomic final GPU-lock check; a preliminary
  status check is not sufficient because two requests can race.
- Adapter verification treats an endpoint that cannot answer
  `/lora-adapters` as **unknown**, not proof that the adapter is absent.
- Retry and failover decisions must remain bounded and consistent. A normal-
  looking fallback result must never hide a provider or configuration error.
- Batch routing must preserve voice-specific configuration. Dynamic narrator
  selection and ensembles are kept out of incompatible shared batch paths.

## When not to add a pattern

Do not add a factory, event bus, dependency-injection framework, ORM/repository
layer, or abstract class merely to match a catalog entry. Add an abstraction
only when a second real implementation or a repeated, testable decision makes
the existing boundary difficult to maintain.

The pattern names are useful vocabulary for design discussion; the existing
Python modules and flat-file storage remain the source of truth.

## Verification

Relevant regression coverage includes:

- `app/tests/test_attribution_adapter.py`
- `app/tests/test_profile_failover.py`
- `app/tests/test_llm_provider.py`
- `app/tests/test_multi_process_state.py`
- `app/tests/test_runtime_regressions.py`

When changing one of these boundaries, run the focused tests first and then
`./ready.sh` before committing.

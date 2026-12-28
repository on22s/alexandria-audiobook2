# Development Guide for Pinokio Projects

## Architecture and Development Rules

These rules apply to every task in this project unless explicitly overridden.
The rules that guard irreversible or shared things are 9 (safety nets), 22
(killing processes), 23 (running scripts), 24 (the live checkout) and 27
(copyrighted text). Take care there; elsewhere use judgment.
The `### Rule N` headings are the canonical set; their numbering is historical
and has gaps (there is no Rule 5, and Rules 24-27 were appended later out of
numeric order). Cross-references elsewhere use these exact numbers, so do not
renumber them.

### Rule 1: Think Before Coding
State assumptions explicitly. If uncertain, ask rather than guess.
Push back when a simpler approach exists. Stop when confused.
In an unattended delegated run, nobody can answer. State the assumption in
your report and continue, unless the answer would change what gets built;
then stop and report the question.

### Rule 2: Simplicity First
Minimum code that solves the problem. Nothing speculative.
No features beyond what was asked. No abstractions for single-use code.

### Rule 3: Surgical Changes
Touch only what you must. Clean up only your own mess.
Don't "improve" adjacent code, comments, or formatting. Match existing style.

### Rule 4: Goal-Driven Execution
Define success criteria. Loop until verified.
Don't follow steps. Define success and iterate independently.

### Rule 6: Read Before You Write
Before adding code, read exports, immediate callers, shared utilities.
If unsure why code is structured a certain way, ask (in an unattended
delegated run, follow Rule 1).

### Rule 7: Know Where You Are
Don't continue from a state you can't describe back. Stop and restate it.
When you hand off or finish, say what was done, what's verified, and what's
left.

### Rule 8: Fail Loud
"Completed" is wrong if anything was skipped silently.
"Tests pass" is wrong if any were skipped.
Default to surfacing uncertainty, not hiding it.

### Rule 9: Protect Safety Nets
Don't remove or weaken caches, limits, or retries to make something faster or
simpler (e.g. `check_global_gpu_lock`, VRAM-headroom checks, `project.py`'s
worker-stepdown retry/`gc.collect()` loops in `_run_round`/`generate_batch`).
If one seems to be in the way, explain why before touching it and confirm
first.

### Rule 10: Decide Before You Retry
Before retrying a failed call (e.g. an LLM request through `_make_llm_client`,
or a step in `review_batch`'s retry loop), decide on ONE consistent policy for
interpreting the error and follow it on every attempt. Don't read error bodies
differently or change interpretation between retries of the same failure.

### Rule 11: Context Awareness in Debugging
In a long debugging session, don't re-suggest a fix that was already tried and
rejected earlier in the conversation. If stuck, say so explicitly and ask for
new information rather than cycling through the same options.

### Rule 12: Verify Functionality, Not Just Return Values
Tests must exercise real edge cases and failure modes, not just confirm a
function returns a placeholder or non-error value. Before calling a test
sufficient, state what behavior it actually verifies.

### Rule 13: Respect Architectural Styles
Don't introduce a paradigm that isn't already used in the codebase (e.g. a
frontend framework into `app/static/index.html`'s vanilla-JS SPA, or an ORM/
database into the flat-JSON `scripts/`/`voice_library.json` storage model)
without confirming first.

### Rule 14: Plan Before Implementing
For non-trivial work (new features, multi-file changes, anything with more
than one reasonable approach, or any architectural decision), explore the
codebase and write the plan before writing or editing code. Skip this only
for trivial, single-obvious-fix changes (typos, one-line bugfixes, a single
function with already-fully-specified requirements). If unsure which
category a task falls into, plan.

- **Interactive session:** use the `EnterPlanMode` tool and get explicit
  approval via `ExitPlanMode` before editing.
- **Delegated, unattended run (a brief from the orchestrator):** nobody is
  there to approve. Write the plan first, in your report or before your
  first edit, and then proceed. Approval is granted once the plan is
  written; the scorer checks the work against it.

### Rule 15: Single Source of Dispatch, Never Parallel Copies
If the same decision (e.g. "is this endpoint local or remote?", "what counts
as ideal settings?") is needed in more than one file or function, write ONE
function that answers it and make every caller use that function. Two
independently-maintained checks *will* drift. This happened in this repo:
`app.py`'s optimize route and `review_script.py`'s self-heal once computed
"is remote" via two different formulas and silently disagreed once
`llm_mode`/`base_url` drifted apart (fixed by consolidating into
`lmstudio_settings.is_remote_llm`).

### Rule 16: Verb-First Names Signal Side Effects
Function names should start with a verb that tells the reader whether it
mutates anything: `get_`/`is_` = pure read, `ensure_`/`apply_`/`save_` = has
a side effect (reload, write, heal). Never let a `get_`-named function
quietly mutate state. Matches the existing pattern in `lmstudio_settings.py`
(`get_current_status` vs. `ensure_ideal_settings` vs.
`apply_remote_lmstudio_settings`). Keep new functions consistent with it.

This verb list isn't exhaustive. In the frontend (`app/static/index.html` and
the modules under `app/static/js/`), `render*` (DOM-paint, e.g.
`renderAll`/`renderCastMembers`), `on*` (DOM event handler, matching the HTML
`onchange`/`onclick` attribute it's wired to), and `open*` (reveal/populate a
UI section) are established side-effect-signaling conventions, just as clear
as `ensure_`/`apply_`/`save_`. Don't flag or rename a function for using one
of these instead.

### Rule 17: No Dual-Purpose Parameters
A function argument is either input or output, never both. If a function
needs to report a result, return a new value. Don't mutate the
dict/object you were handed (e.g. a `config`/`status` dict). Mutating a
passed-in argument in place hides the side effect from the caller and makes
data flow hard to trace.

Does not apply to: (a) objects intentionally shared and mutated live across
concurrent readers (e.g. `process_state[task_name]` entries, which
status-polling routes read while a background task is still writing to the
same dict; Rule 9 protects this, replacing the mutation with a returned
copy would break every concurrent reader holding the old reference); (b)
callback parameters whose documented contract is to mutate their argument
(e.g. `project.py`'s `_modify_chunk(index, mutator)`, where `mutator`'s whole job
is to mutate the chunk it's given, inside one held lock, for atomicity); or
(c) a function loading, mutating, and saving its own local variable with no
cross-function handoff at all (not a dual-purpose-*parameter* case, since
there's no boundary being crossed).

### Rule 18: Always Brace Single-Line Blocks in JS
In the frontend's vanilla JS (`app/static/index.html` and `app/static/js/*.js`),
always use `{ }` for `if`/`for`/`while`, even one-liners. Prevents the classic
bug where a one-line body silently grows to two lines and the second line
falls outside the block.

### Rule 19: Mark Measurements Apart From Inferences, and Never Assert Absence

Two failure modes, one root: treating something I produced as something I
found.

**(a) A number from a script and a sentence connecting numbers are different
claims.** The number is reproducible; the sentence is an inference and is
wrong far more often. State which is which. Do not let a measured figure lend
its authority to the story told around it: "attribution is 25.8%" and
"segmentation is the biggest problem" are not the same kind of statement, and
the second was false while the first was exact. Before summarising across
results, re-read the artifacts rather than the earlier summary; a summary of a
summary is where per-book numbers get attached to the wrong book.

**(b) Never claim a resource, dataset, option or avenue does not exist without
searching for it.** "You would have to label that yourself", "there is no
corpus for this", "the method space is exhausted" are claims about the world,
not about the work, and they cost more than a wrong number because they stop
the search. If the sentence being written is "the only way is for you to…",
that is the trigger to go and look first.

Both were violated repeatedly on 2026-08-03: a stratified table was read off
the wrong novel and interpreted at length; generalisation was described as
blocked on hand-labelling for two days when PDNC had 28 annotated public-domain
novels; and non-English testing was called a dead end shortly before Chinese
WP/JY turned up, Apache-2.0, with the correct task shape.

### Rule 20: A Local Ref Is a Cache, Not Evidence

`git checkout -b <name> origin/main` uses whatever your **local**
`origin/main` happens to be. It does not consult the network. Branch from a
ref last fetched hours ago and everything downstream is wrong in ways that
look like other problems.

**Always `git fetch origin main` immediately before branching.** Do it immediately,
not at the start of the session.

Cost twice on 2026-08-07: one branch came out stacked on unmerged work (10
commits instead of 1, so its PR carried other branches' unmerged commits), and
another lacked a fix already on main, so the same bug was hit and "fixed"
again, shipping a duplicate of an upstream change.

The same reflex applies to every claim about remote state:

- **PR merged?** `gh pr view N --json state,mergedAt`. Never infer it from
  what you remember doing, from a local branch still existing, or from the
  absence of a notification. Asserting "#265 isn't merged" when it had merged
  four hours earlier took one command to disprove.
- **Push landed?** `git ls-remote`, not a `git push` whose output was piped
  away.
- **Branch base sane?** `git log --oneline origin/main..HEAD`. More commits
  than you wrote means the base was stale.

Same family as Rule 19: check the artifact, not the process that was supposed
to produce it. The committed blob, not the command's exit code. The output
file, not `pgrep`.

### Rule 21: Validate the Instrument Before You Trust 5,000 Readings

Rule 19 separates a measured number from the story told around it. This one is
about the layer under that: **the scorer is itself a judgement call**, and an
unchecked one is not a measurement, however many digits it prints.

`measure_respellings.kana_overlap` asked whether each of a word's kana appeared
*anywhere* in the transcript, in any order. タナカ scored a perfect 1.0 against
a transcript holding タ, ナ and カ in three unrelated words. Of 768 terms
scoring 1.0, only 51% contained the word; the rest were the exact
mispronunciations the lexicon exists to catch (`フタバ` becoming フォータバー,
`セイイチ` becoming セイチー) counted as successes. It ran over 5,880 terms and
reported respelling rescuing **38%** of badly-pronounced words. It rescues
**13%**.

Nothing procedural caught this, and nothing procedural could: the run was
checkpointed, provenance-stamped, GPU-locked, fail-loud, one artifact per run.
All of that governs *how* a measurement is taken. None of it asks whether the
question is the right one.

**Before a metric is run at scale, hand-check it on cases where the answer is
already known (including cases it should REJECT) and keep them as tests.**
`app/tests/test_respelling_scoring.py` is the shape: every fixture is a real
transcript, the failures are the four that fooled the old scorer, and one test
asserts the *old* scorer fails them, so the fixtures cannot quietly stop
discriminating.

Two corollaries, both paid for the same day:

- **A fix is verified by the artifact changing, not by its test passing.** The
  lexicon reach fix had a green unit test and was completely inert. The
  regenerated file came back byte-identical, verdict for verdict, which is the
  only reason the second bug was found.
- **A fallback that returns a plausible value is the dangerous kind.** An
  `except` that records the failure into the artifact is fine and there are 30
  of those here. An `except` that hands back a normal-looking answer turns a
  configuration error into thousands of individually believable non-results.
  `back_matter_language` swallowed a `ModuleNotFoundError` and reported "no
  translator's note" 5,224 times, which is how an entire corpus came to be
  labelled Japanese.

### Rule 22: Never Match a Process by Its Command Line

`pkill -f <pattern>` matches **every** command line containing the pattern,
including the shell that is running `pkill`, whose own command line contains
it. It kills the working shell (exit 144), usually in the middle of cleaning
something up, and it looks like the target died rather than the caller.

- **Kill by PID.** `pgrep -a` first, read the list, then `kill <pid>`. If a
  whole tree must go, `kill -TERM -<pgid>` on the process group.
- `pkill -x <name>` (exact name, no `-f`) is safe: `pkill -x llama-server`
  cannot match a shell. Prefer it whenever the target is a real binary.
- The same self-match ruins *detection*: `pgrep -f "gpu_job.sh $name"` inside
  `gpu_pause.sh` reported the status command as the running job until it
  excluded `$$` and `$PPID`. If a check uses `-f`, it must exclude itself.

### Rule 23: Never Edit a Running Script; Replace It by Rename

Bash reads a script **incrementally, by byte offset**, so rewriting the file
under a running shell makes it resume at whatever offset it had reached, in a
different file. On 2026-08-18 editing a chain that was mid-run killed it with
`syntax error near unexpected token 'done'`, a token the file did not contain,
and cost **an hour of idle GPU**.

- Chains: copy to a new name (`foo_20260818b.sh`) and launch that. Never edit
  the one that is running.
- `gpu_job.sh`, `gpu_pause.sh` and anything else a live job re-executes: write
  a temp file and `os.replace()`/`mv` it. Rename swaps the inode, so a running
  process keeps reading the old one. `shutil.copyfile` and `open(p, "w")`
  truncate **in place** and are the unsafe forms.
- This applies to the middle of a session, not just to overnight runs: the GPU
  queue is usually holding one of these files open.

### Rule 26: Derived Files Are Never Merged; They Are Rebuilt

Git rebuilds them. `.gitattributes` marks every derived file `merge=ours`, so a
merge takes this side instead of stopping, and the `post-merge` / `post-rewrite`
hooks rebuild it from the merged tree and commit the result. Merging and
rebasing a branch that touched an index now needs nothing typed at all.

Run `./ready.sh` once in any new checkout or worktree. It installs both
halves, which are **local git config and therefore not cloned**:
`core.hooksPath=.githooks` and `merge.ours.driver=true`.

Three ways this failed silently while looking perfectly correct, all measured
the day it was built, all now pinned by `app/tests/test_derived_file_hooks.py`:

- **`.gitignore` has a `.*` rule**, which swallowed `.gitattributes`. `git add
  -A` reported nothing wrong, the file was never committed, and merges went on
  conflicting with no visible cause. A `!.gitattributes` negation holds it open.
- **Hooks inherit `GIT_DIR`.** In a worktree, that inherited `GIT_DIR` has no
  `GIT_WORK_TREE` beside it, so `git rev-parse --show-toplevel` *fails*. The
  helper exited on its first line behind a `|| exit 0` and printed nothing. It
  now unsets the inherited git environment first.
- **`MERGE_HEAD` still exists while `post-merge` runs.** A guard that skipped
  "mid-operation" therefore disabled the hook on every merge, so the safety check
  reintroduced the exact failure it guarded. Test whether HEAD is a branch
  instead; a rebase detaches it, which is the case that actually matters.

Each produced a clean, quiet, successful merge carrying a stale index. **Verify
this class of thing by the artifact (does the merged index name the artifact
that was just merged in?), never by the exit code** ([[Rule 20]]).

A custom merge driver that regenerates cannot replace this scheme: git runs
merge drivers *before* the other side's files reach the working tree, so it
rebuilds from a tree missing exactly what is being merged.

`./resolve_generated.sh` survives for what the hooks cannot reach: a checkout
where nobody ran the installer, and `GOALS.md`, which carries real prose and so
must never be given a merge driver.

### Rule 26a: What `resolve_generated.sh` Still Refuses

The fallback keeps one behaviour that the hooks do not have, and it is the
important one: **it refuses when anything outside the derived set is
conflicted.** On 2026-08-20 one branch moved goal 1.2 to Part II while another
added evidence to it in Part I; regenerating would have silently discarded one
side. A real conflict still needs reading. Two things it must keep doing, both
learned by getting them wrong:

- Operate on the repository you are **standing in** (`git rev-parse
  --show-toplevel`), not the one the script lives in. Taking it from `$0` made
  it report "nothing is conflicted" while a real conflict sat in front of you.
- Do not require the interpreter until it actually regenerates, so the refusal
  works in a checkout with no venv rather than exiting for the wrong reason.

### Rule 25: Run `./ready.sh` Before Committing, Not the Verifier After

Four CI failures in two days, none of them a code fault. Every one was a
generated file that had not been regenerated before the commit: the structural
audit twice, the legacy attribution audit, the results index, and the unit test
inventory. Each cost a four-minute round trip to learn something a two-second
local command already knew.

The verifier checks all five. The failure is one of ORDER (verify, then edit,
then commit), so the fix is a single command that regenerates FIRST and checks
second:

```
./ready.sh          # regenerate, show what moved, then run the verifier
```

- It regenerates rather than only reporting staleness, because the next thing
  anyone types after "the index is stale" is the regenerate command.
- It asks `--check`, not `git diff`, whether the indexes are current.
  `RESULTS_INDEX.md` embeds its generation time **to the minute**, so it shows
  a diff on every regeneration whether or not the data moved; a first version
  of this script refused to proceed on exactly that churn. The `--check`
  commands compare the data and are what CI runs, so they decide. It still
  lists the files to stage, but a timestamp-only `RESULTS_INDEX.md` diff is
  noise and does not block anything.
- It finds `app/env` in the main checkout when run from a worktree, which is
  where development happens under [[Rule 24]] and where there is no venv.

`verify_release.py` on its own is still right for "is this tree good?". It is
the wrong tool for "am I ready to commit?", which is what kept going wrong.

### Rule 24: Edit in a Worktree; the Queue Runs From the Live Tree

`gpu_job.sh` refuses any job from a dirty tree, correctly: evidence produced
from uncommitted code cannot be reproduced. But the queue runs from THIS
checkout, so every minute spent editing here is a minute the queue cannot
start anything.

On one day, more queued jobs were refused for `uncommitted changes` than were
run.

- **Develop in `git coworktree add <scratch>/dev -b <branch> origin/main`**
  (it shares blocks on Btrfs). Where `git coworktree` is not installed, use
  `git worktree add`, which takes the same arguments. Run tests there, commit
  there, push and PR from there.
- **Keep the live checkout on `main` and clean**, and `git pull --ff-only`
  between stages. It exists to run the queue, not to hold work in progress.
- Never `git checkout` another branch in the live tree while a chain runs: the
  chain reads its scripts and experiment code from these files by path, and
  swapping them mid-run is Rule 23 by another route.
- The exception is a one-line fix to something the *running* chain needs. Then
  commit it immediately. An edit that sits uncommitted for ten minutes costs
  whatever the queue would have started in those ten minutes.

Two related habits this replaces: launching a chain before committing (a chain
whose first stage is refused in 0s reaches its summary in minutes and exits,
leaving the card idle), and treating `rc=3` as a failure. `rc=3` is the identity
gate's VERDICT, and counting the 18 of them as failures overstated the queue's
failure rate by about 38%.

### Rule 27: Nothing Copyrighted Leaves the Machine

Text from a work we do not have the right to republish, and anything that exists only because of that text, must not
appear in a commit, PR, issue, comment, release note, published artifact or model card. That covers passages and line
excerpts; per-line labels, outputs or PoCs that quote them; EPUB or text files; and gold or silver label files whose rows
carry the source line.

- **Evidence has to be reproducible from the repo.** Published numbers come from what is checked in, or from
  public-domain or explicitly licensed text. A number measured only on local copyrighted material can be reported in the
  conversation, but a PR, issue, RECIPES row or card says nothing more specific than "measured on a local set that is not in
  the repo", and prefers a public-domain equivalent when one exists.
- **Tests and fixtures use synthetic sentences or public-domain text,** never a passage lifted from a book we do not have
  the right to publish.
- **Check before you push.** Before opening or editing a PR, issue or doc, read the diff and the description for titles used
  as evidence, quoted lines, and paths to local-only data. Remove them, and say so in the PR.

Why: on 2026-10-04 a PR description and a RECIPES rule cited a measurement taken on a local light-novel set. No reviewer
could reproduce it, and it put copyrighted material into a public repo as evidence. It was removed in the same PR.

## This project: Alexandria Audiobook2

A FastAPI app (`app/app.py`, title "Alexandria Audiobook") for multi-voice AI
audiobook generation on Qwen3-TTS: LLM-annotate a script, assign a voice per
character, generate audio per chunk, and export to MP3/Audacity/M4B. The
frontend is a single-page app (no build step): `app/static/index.html` holds
the markup and loads 73 scripts from `app/static/js/` in order.
Core 5-step flow: Setup, Script,
Voices, Editor, and Result, plus Designer/Dataset/Training/Preparer/Voice Lab
tabs.

### Key files
The module counts below describe `2b97cc1bf`. Search by symbol for current locations.
See the [module map](codebase-analysis-docs/CODEBASE_KNOWLEDGE.md#split-modules)
for entry points and their helpers.

- `RECIPES.md`: the training/serving settings that produced working
  results, each with its evidence and the look-alike failure. **Read it before
  copying any recipe out of a `training_meta.json`.** That file records what
  a run used, not whether it worked (a 5e-6 runaway was copied from one on
  2026-09-13). `app/tests/test_recipes.py` refuses chains that train with an
  unlisted learning rate.
- `app/app.py` creates the FastAPI app and registers 19 routers. The 364
  route decorators span 29 modules in `app/routers/`. Add endpoints there.
  `script.py` includes six `ruijerd_script_*.py` routers. `editor.py` defines
  chunk routes and includes five `ariel_*.py` routers.
- `app/core.py` owns `process_state`, task claims, and the GPU lock.
  `app/perugius_*.py` handles helpers such as ETA parsing and review formatting.
- `app/static/index.html` sets the load order for the classic scripts.
  `app-core.js` precedes `app-eris-*.js`. The `app-kishirika-*.js` scripts
  load before `app-workbench.js`.
- `app/three_pass_generate.py` coordinates `app/sylphiette_*.py`. See
  `app/pass_quality.py` and `app/roxy_*.py` for quality checks, and
  `app/dialogue_spans.py` and `app/aisha_*.py` for dialogue conventions.
- `app/generate_script.py` imports `app/badigadi_*.py` for model calls,
  source chunks, JSON repair, and artifacts. `app/review_script.py` uses
  `app/cliff_*.py` for source order, speaker deduplication, and checkpoints.
- `app/generate_personas.py` and `app/elinalise_*.py` handle personas.
  `app/find_nicknames.py` detects aliases.
- `app/tts.py` defines `TTSEngine` and audio timeline helpers.
  `app/project.py` owns rendering and exports. `app/orsted_*.py` groups
  chunks, identifies chapter headings, and plans chapter exports.
- `app/book_state_transaction.py` uses `app/ghislaine_*.py` for file
  identity, journals, exchanges, cleanup, and recovery.
- `alexandria_preparer_rocm_compatible.py` imports `zanoba_*.py`.
  `alexandria_alignment.py` imports `nanahoshi_*.py`. Both groups live
  at the repository root.
- `app/train_lora.py`: single-dataset LoRA training (UI Training tab).
- `app/utils.py`: shared helpers: `atomic_json_write`, `safe_load_json`,
  `file_lock`, `secure_filename`.
- `app/tests/`: the whole unit suite, plus `unit_test_inventory.json` and the
  script-style live API suite `test_api.py`. It is a **package**: `__init__.py`
  must stay, because `unittest discover` walks past a plain directory and
  prints "Ran 0 tests ... OK". Test modules import app code by bare name
  (`import tts`) and import each other by package path
  (`from tests.test_support import ...`). Anything a test reads off disk is
  `Path(__file__).parent.parent`, not `.parent`.

### On-disk data (relative to project root)
- `annotated_script.json` / `voice_config.json`: the "active" book and its
  voice assignments (`SCRIPT_PATH` / `VOICE_CONFIG_PATH` in `app/core.py`).
- `scripts/{name}.json` + `scripts/{name}.voice_config.json`: saved-book
  library (`SCRIPTS_DIR`), managed via `/api/scripts/*`.
- `voice_library.json`: reusable "casts" (character-to-voice mappings) applied
  to one book (`/api/voice_library/apply`) or many saved books at once
  (`/apply_bulk`).
- `character_aliases.json`, `chunks.json`, `reports/`, `logs/api/`.

### Concurrency model: `process_state` + GPU lock
Every long-running task (script gen, review, persona, audio, LoRA training,
dataset gen/builder, preparer, voicelab, nicknames, ...) has an entry in
`process_state` (`app/core.py`) tracking
`running`/`logs`/`cancel`/`paused`/etc. New background tasks must register
there and call `check_global_gpu_lock(name, *, cpu_only=False, llm_on_gpu=None)`
(`app/core.py`) before starting GPU/LLM work. It
raises a 400 (it does not return a value) after two distinct admission checks:

- **Same task:** reject if the task being started is already running
  (`error.task.already_running`). "Running" includes an owned claim in the
  pending/started/cleanup_failed phase, not just a `running` flag.
- **Cross task:** reject if any task returned by `gpu_lock_conflicts`
  (`app/core.py`) is running (`error.task.gpu_busy`).

`gpu_lock_conflicts` returns an empty set (no cross-task conflicts) when the
new task passes `cpu_only=True` or is one of the six CPU-only members of
`NON_GPU_TASKS` (`app/core.py`): `audacity_export`,
`m4b_export`, `drift_check`, `outlier_check`, `chapter_export`,
`readalong_sidecar`. The same-task check still applies to those tasks. Otherwise
the candidates are the other members of `GPU_TASKS` (all `process_state` keys
minus those six), minus any task holding an owned `cpu_only` claim. `voices`
(`suggest_voices`) is deliberately in `GPU_TASKS`, not excluded, since it runs
local LLM inference. `drift_check` is exempt because its ECAPA scorer pins CPU;
`readaloud_epub` is not exempt. Its chunk-timing worker claims `cpu_only=True`
while Qwen GPU inference claims through the lock, and the device is pinned at
admission so a worker cannot auto-upgrade (#1844).

Which candidates actually conflict depends on LLM placement.
`llm_is_on_this_gpu()` reads the profile's `on_this_gpu`, else whether its
endpoint is local, and treats a config-read failure as on-GPU (conservative).

- **On this GPU:** every remaining candidate conflicts, giving the full VRAM lock.
- **Off this GPU:** the classes split. `LLM_TASKS` in `app/core.py` include
  `speaker_review`, `report_explanation`, `script`, `batch_script`,
  `review`, `batch_review`, `persona`, `voices`, `nicknames`, `cast_list`. They
  conflict only with each other for the endpoint; every other GPU task
  conflicts only with non-LLM tasks for the card. A hosted-API or CPU-served
  LLM can therefore annotate while the card renders audio, and an audio job
  can run while that LLM annotates.

**Lock order: book transaction lock, then GPU mutex (`core._gpu_lock`).**
The Designer manifest lock (`file_lock(DESIGNED_VOICES_MANIFEST)`) comes before
both: the clip-file sweep takes the book, library and saved-book locks under it,
so never take the manifest lock while holding a book lock
(`test_the_manifest_lock_is_never_taken_under_a_book_lock`).
`start_script_generation` in `app/routers/ruijerd_script_generation.py`
holds `ensure_book_state(DATA_DIR)` across its
`reserve_background_task("script", defer_process_state=True)` claim, so any path that needs both must
take the book journal first. Chunk edits do this in `editor._apply_chunk_edit`;
their per-row operations re-enter the already-held admission through
`book_state_transaction.reuse_book_state` rather than taking the journal again
(`file_lock` is not re-entrant). Never acquire `_gpu_lock` and then wait on a
book journal, as that inverts the two paths and stalls generation until the
edit's book-lock timeout. `_deleted_chunk_receipts` uses its own leaf RLock,
held only around the dict itself, so readers snapshot it without taking either
ordered lock. Book contention and damaged journals are reported without local
paths: `TimeoutError` is a retryable 409 (`BOOK_STATE_BUSY_DETAIL`), while
`BookTransactionError` is a server-side 500 (`BookTransactionError.DETAIL`);
the deliberate `recover=False` refusal stays a 409.

### Voice Lab pipeline
"Voice Lab" (audiobook to named LoRA voice). The stage scripts live in
`tools/voice_lab/`. Stages: preparer (UI tab), then dedup
(`tools/voice_lab/voice_analysis.py --phase dedup`, not in UI), then LoRA training
(`tools/voice_lab/batch_train_lora.py`, UI only does one dataset), then profiling
(`tools/voice_lab/voice_profiler.py`, not in UI), then naming
(`tools/voice_lab/name_voices.py`, pure stdlib). See `tools/voice_lab/` for
the full set of stage scripts.

The Voice Lab's `rocm_python` defaults to the running interpreter since
2026-09-11; `app/env` carries the whole stage stack except `llama_cpp`, which
the profile stage needs as a HIP build (`~/Desktop/llama_build/build_llama_rocm.sh`
with `PY=` pointed at `app/env`; never the PyPI wheel, it is CPU-only). The
sibling `alexandria-audiobook.git` env is no longer required for anything. Verified 2026-07-14: do not repeat the old claim that `app/env`
"has no torch/librosa/peft", it is false:
- `app/env` HAS torch 2.10.0+rocm7.0 (GPU works on the 9070 XT), librosa 0.11.0,
  peft 0.18.1, transformers, pandas, scipy, soundfile. (`app/env` in these
  bullets means THIS repo's env. The sibling `rocm_python` env runs its own,
  older torch (2.7.0+rocm6.3, verified 2026-07-19). The two are not in sync
  and don't need to be.)
- `app/env` HAS **speechbrain, umap, matplotlib, seaborn** since 2026-09-11
  (`requirements.txt`), so the ECAPA worker and the dedup stage run in-repo;
  `voice_reference.get_speaker_model_python` is the one resolver and prefers
  the running interpreter.
- `batch_train_lora.py` imports no third-party module at top level (it drives
  `app/train_lora.py` via `--python`); all stages now run under `app/env`.
- `llama_cpp` 0.3.23 (profile stage) is in `app/env` as the HIP build for
  gfx1201, built 2026-09-11 from `~/Desktop/llama_build/llama-cpp-python` with
  that folder's `build_llama_rocm.sh` (`PY=` pointed at `app/env`); it loads
  Qwen3-14B Q4_K_M fully on the 9070 XT at ~32 tok/s. It is deliberately NOT in
  `requirements.txt`: the PyPI wheel is CPU-only and would overwrite it, so a
  fresh install must run the build script once (the Voice Lab preflight
  reports `llama_cpp` missing until then).

### Debugging LLM calls, concurrency, and remote (Thunder) runs

Distinct from "Troubleshooting with logs" near the bottom of this file (that
section is about *launcher* script runs: `install.js`/`start.js`). These are
the app's own runtime logs, for review/script-gen/concurrency issues:

- For a background task, check `logs/api/<task>-latest.log` first.
  `app/core.py` creates task logs such as `batch_review-latest.log`.
  For LLM test or optimization failures, see `llm_test-latest.log` and
  `llm_optimize-latest.log` in the same directory. The failure diagnostics
  in `app/julie_llm_diagnostics.py` write those logs.
- `logs/review_responses.log` (+ `.bak` rotation): every LLM request/response
  for review and script generation, written by `call_llm_for_entries` in
  `app/badigadi_llm.py`: `finish_reason`, token counts, and elapsed time
  (`took Xs`). `find_nicknames.py`'s chunk loop logs its own timing the same
  way.
- Live job, no file reads needed: `GET /api/status/eta` (generic progress/ETA
  for whatever's running) and `GET /api/status/<task_name>` (e.g.
  `batch_review`: full log + per-book status). Poll these for an in-flight
  run instead of tailing files.

What to check before assuming something's a bug:
- `llm_bench.ensure_cached_or_benchmarked_concurrency` logs an environment
  fingerprint (hostname, GPU name+backend, LM Studio's actual `parallel`/
  `context_length` via `lmstudio_settings.get_lmstudio_status` /
  `get_remote_lmstudio_status`) on every cache miss. If `parallel<=1`,
  concurrency can't help there *by design*: `lmstudio_settings.IDEAL_SETTINGS`
  intentionally pins local to `parallel: 1` for VRAM safety. That's the
  existing safety trade-off (Rule 9), not a bug to fix.
- The cached `concurrency`/`concurrency_for` in config.json's `llm_local`/
  `llm_remote` can go stale after a model/endpoint change. Check
  `concurrency_for` matches the current `base_url::model_name` before
  trusting a cached number.
- Remote (SSH, via `llm_remote_ssh`) command output always has a decorative
  banner ahead of the real output. Parse the *last* non-empty line, never
  assume clean stdout (see `lmstudio_settings.get_remote_lmstudio_status` /
  `get_remote_gpu_name_and_backend`). Multi-statement SSH commands must be
  passed as ONE pre-quoted argv element (`"bash -lc " + shlex.quote(cmd)`).
  Passing `"bash", "-lc", cmd` as separate argv lets `ssh` re-join them with
  bare spaces and breaks `;`-separated commands.
- A remote LM Studio that reports "running" can still be unreachable via the
  forwarding URL if it's not loaded with `--bind 0.0.0.0`.
- There is no automatic Thunder-balance/cost check anywhere in this app (no
  billing API integration). The `confirmIfRemote()` prompt in
  `app/static/js/app-core.js` (with split siblings `app/static/js/app-eris-*.js`,
  shown before `batch_review`/batch script-gen starts)
  is the deliberate, simpler stand-in. It warns about cost, it doesn't
  compute it.

### Inspecting live slow or stuck jobs with py-spy

When logs and `/api/status/eta` do not show where a running job spends its time,
use `py-spy` (pinned in `app/requirements-debug.txt`, installed outside
`app/env`). It attaches from outside the process without restarting the job or
changing its code. By default, `py-spy` briefly pauses the job for each sample.
The job resumes after each pause and can run to completion. If the job must
keep running during sampling, add `--nonblocking` to `dump` or `record`.
With this option, `py-spy` may occasionally miss a sample or report a partial stack.

Find the target PID safely by reading the process list (never match a command
line with `pgrep -f` or `pkill -f`, per Rule 22):

```bash
pgrep -a python
```

Set `pid` to the numeric PID of the AA2 process you want to inspect.
For each recording, `umask 077 && mktemp -d` inside a subshell creates a fresh
private directory that you own with mode `0700`, without changing your shell's
umask. Under a restrictive outer umask such as `0177`, bare `mktemp -d` creates
mode `0600` without execute permission, which blocks access to the capture
path. The unique path prevents overwrites and keeps other users from reading
the stack traces even if the SVG has mode `0644` in shared `/tmp`.

```bash
pid=12345

# Quick snapshot of every thread's current stack ("stuck or slow?")
py-spy dump --pid "$pid"

# Flame graph over 60 seconds without restarting the job (3 seconds works for a smoke check)
out_dir="$(umask 077 && mktemp -d)" &&
  py-spy record --pid "$pid" --duration 60 -o "$out_dir/profile.svg"
```

On Linux, check `cat /proc/sys/kernel/yama/ptrace_scope` before attaching.
Verified on Linux with `py-spy 0.4.4` and `ptrace_scope=1`: attaching with
`py-spy dump --pid "$pid"` or `py-spy record --pid "$pid"` from another
terminal, from a sibling command in the same shell, or against a detached
`systemd-run --user` process fails with exit 1 (`Permission Denied`), because
`ptrace_scope=1` restricts tracing to ancestor processes unless the target calls
`prctl(PR_SET_PTRACER, ...)`.

To attach to an already-running non-descendant AA2 job on Linux when
`ptrace_scope=1`, preserve the host's Yama `ptrace` policy (do not lower
`kernel.yama.ptrace_scope`). Use authorized elevated permission with an
administrator-verified `py-spy` binary at a trusted absolute path (for example,
`/usr/local/bin/py-spy`) via `sudo` or `CAP_SYS_PTRACE`. Never forward a
user-writable `PATH` into `sudo`. Create the private directory as the operator
before running the profiler with `sudo`. We did not run these elevated commands
during verification.

```bash
pid=12345
sudo /usr/local/bin/py-spy dump --pid "$pid"
out_dir="$(umask 077 && mktemp -d)" &&
  sudo /usr/local/bin/py-spy record --pid "$pid" --duration 60 -o "$out_dir/profile.svg"
```

Two unprivileged paths work even with `ptrace_scope=1` (both verified with exit
0 on Linux). First, launch a disposable repro or smoke run as a child of
`py-spy record` so `py-spy` is the parent process. A duration-limited spawn
(`--duration`) terminates the spawned child process when the timer expires,
so reserve timed spawns for disposable smoke or repro runs.
Omit `--duration` if the spawned command should run to completion.
For an existing job, use `--pid`. When the timer expires, `py-spy` detaches
and leaves the job running.

For unit tests, run from the repository root with `PYTHONPATH=.:app` so root
packages such as `alexandria_alignment` resolve (in a git worktree without a
local `app/env`, set `PY` to the main checkout's `app/env/bin/python`):

```bash
PY=app/env/bin/python

# Disposable duration-limited smoke run (terminates the child if still running at 3 s)
out_dir="$(umask 077 && mktemp -d)" &&
  PYTHONPATH=.:app py-spy record --duration 3 -o "$out_dir/profile.svg" -- \
    "$PY" -m unittest tests.test_script_preflight

# Omit --duration to let a spawned command run to completion
out_dir="$(umask 077 && mktemp -d)" &&
  PYTHONPATH=.:app py-spy record -o "$out_dir/profile.svg" -- \
    "$PY" -m unittest tests.test_script_preflight
```

Second, inside the subshell or script that launched a direct child, replace the
parent shell process with `exec` so `py-spy` inherits the parent PID and
captures the child's stack.

```bash
pid=12345  # or pid="$!" right after launching the direct child with &
exec py-spy dump --pid "$pid"
```

### Report an ETA without being asked

When a GPU/LLM job is running, **give the ETA in the same message that reports
its status**: starting it, checking on it, or answering anything about it.
Don't wait to be asked, and don't answer "it's running" alone.

**The machine is on US Central (America/Chicago: CST in winter, CDT in
summer), so quote local time**, not UTC. The queue log is in UTC and needs
converting. `date '+%I:%M %p %Z'` is the check.

**Measure the rate, don't recall it.** Every job here writes timestamps; derive
the per-unit rate from the ones already finished in *this* run rather than from
the table below, which is a sanity check and a first estimate, not the answer:

```bash
# per-item rate from the queue log, for any stage name
grep -E "(START|OK) <stage>" ab_test_runtime/logs/gpu_jobq.log
# progress inside a resumable run
python -c "import json;d=json.load(open('<artifact>'));print(d['completed'],'/',d['requested'])"
# adapter-level timing when the artifact has no counter
ls -l --time-style=+%H:%M:%S <work>/*/adapter/adapter_model.safetensors
```

First estimate, measured 2026-08-16 on the RX 9070 XT, one job at a time under
the GPU lock:

| work | rate | note |
|---|---|---|
| LoRA retrain, one adapter | **~5.4 min** | tight: 13 of 14 inside 5.1–6.2 |
| identity gate, one adapter | **~2.0–2.7 min** | |
| ASR arm, 10 clips, whisper base | **~36 s** | |
| ASR arm, 50 clips, whisper base | **~4 min** | |
| ASR arm, 50 clips, large-v3 | **~5 min** | 3.1 GB model |
| full unit suite, unsharded (CPU) | **~1 hr** | At least 18,000 tests. A full unsharded `ready.sh` run took about an hour in December 2026. That measurement is not from the 08-16 runs. Run one shard instead. |
| release verifier, quick (CPU) | **~2 min** | |
| `voice_compare_view`, 4 lines (CPU) | **~1–2 min** | matplotlib, no GPU |

**Report the spread, not just the midpoint**, and say which number is measured
and which is guessed. A stage nobody has run before has no rate, and saying so
is better than averaging something unrelated. An outlier that spans a restart
is restart overhead, not a slow item; exclude it and say you did.

**CPU work runs alongside GPU work.** Only `gpu_job.sh` stages take the lock,
so rendering views, writing probes, running the suite and re-scoring stored
artifacts all proceed while the card is busy. Prefer scheduling that way over
waiting.

## Default mode: maintain an existing app

Most work in these repos is normal software engineering on an **existing**
app under `PINOKIO_HOME/api/<project>/app/` (or `PINOKIO_HOME/plugin/<project>/`):
reading code, fixing bugs, adding features, running tests, and code review
(use the `/code-review` and `/code_review20` skills for review work). Treat
it like any other codebase. The Pinokio-specific rules below only apply when
a task actually touches **launcher files** at the project root (`install.js`,
`start.js`, `update.js`, `reset.js`, `pinokio.js`, `pinokio.json`).

- Don't mix the two: launcher-only tasks shouldn't touch `app/` logic, and
  `app/` development shouldn't touch launcher files, unless the user asks for
  both.
- Before editing launcher files, check `pinokio.js` to see which scripts are
  actually wired into the UI. Don't create a redundant one for something an
  existing script already does.
- No separate "stop" script is ever needed. Pinokio can natively stop
  anything it started.

## Launcher work (install.js / start.js / update.js / reset.js / pinokio.js)

- **Check examples first.** `/home/fakemitch/pinokio/prototype/system/examples`
  has working scripts for nearly every pattern. Imitate the closest match
  instead of guessing syntax. Full API/syntax reference:
  `/home/fakemitch/pinokio/prototype/PINOKIO.md`; CLI reference:
  `/home/fakemitch/pinokio/prototype/PTERM.md`. Don't assume API syntax;
  check these before writing it.
- **Standard server `start.js`:**
  ```javascript
  module.exports = {
    daemon: true,  // required so the shell survives after run[] finishes
    run: [{
      method: "shell.run",
      params: {
        venv: "env", path: "app", message: ["python app.py"],
        on: [{ event: "/(http:\\/\\/\\S+)/", done: true }]
      }
    }, {
      // input.event is the regex match from the previous step;
      // [1] is the first capture group. Sets the URL pinokio.js opens.
      method: "local.set", params: { url: "{{input.event[1]}}" }
    }]
  }
  ```
  Always copy this capture-block shape (see `system/examples/mochi/start.js`)
  and use the most generic regex that matches the server's printed URL.
- **Creating a brand-new launcher project** (not the usual case here): resolve
  `PINOKIO_HOME` first: `~/.pinokio/config.json` (`home`), else
  `GET http://127.0.0.1:42000/pinokio/home` (`path`), else `$PINOKIO_HOME`.
  App launchers live at `PINOKIO_HOME/api/<name>`, plugins at
  `PINOKIO_HOME/plugin/<name>`. Ask before picking a folder name; never default
  to the current workspace without confirming the destination.

### Best practices for launcher edits
- **Ports/IP:** never hardcode a port. Use `{{port}}` (save with `local.set`
  if reused across steps). Bind servers to `127.0.0.1`/`localhost`, not `0.0.0.0`.
  If an app picks its own free port (e.g. Gradio), don't pass `--port` at all.
- **Flags:** minimize them. Use `python app.py`, not `python app.py --port 8610`,
  unless a flag is the only way to get the desired behavior.
- **Python deps:** install via the `venv` attribute using
  `uv pip install -r requirements.txt`, even if the project's own docs say
  pip/poetry. For global binaries prefer `conda`, then `brew` (Mac-only).
- **Commands:** resolve with `{{which('cmd')}}` / `shell: "{{which('bash')}}"`
  rather than assuming `PATH`. `pterm which <cmd>` is for *debugging* only;
  never hardcode its output into a script.
- `path` in `shell.run` is always relative to the script file's own directory.
- AI/local-model launchers: `install.js` needs `requires: { bundle: "ai" }`
  even when also using `torch.js` (for xformers/triton/sageattention/etc).
- `.gitignore` anything generated at install/run time (cloned repos,
  downloads, databases, env files, benchmark output).
- Don't change `pinokio.json`'s `version` field. For an icon, ask before
  pulling one from the project's GitHub `avatar_url`.
- Stay cross-platform: avoid OS-specific commands; use the `platform`/`arch`/
  `gpu`/`exists()`/`running()`/`which()` template helpers, or declare
  platform/arch/gpu limits in `pinokio.json` if a limitation is unavoidable.
  Avoid Docker; prefer native per-platform install/launch steps.

## Retrofitting an already-working ad-hoc setup
If the user got something working through ad-hoc commands and now wants a
launcher for it: capture the exact steps that worked (clones, package
commands, env vars, model downloads, ports, working dirs, fixes) and convert
*that* into `install.js`/`start.js`/etc. Don't restart from scratch or
silently take a different approach. Replace machine-specific paths/ports/cache
locations with `{{...}}` template expressions so another machine can reproduce
the result; verify from as clean a state as practical.

## Troubleshooting with logs
(This is about *launcher* runs. For the app's own LLM/concurrency/remote
runtime logs, see "Debugging LLM calls, concurrency, and remote (Thunder)
runs" above.) Check `logs/api/` (launcher script runs), `logs/dev/` (AI coding tool
sessions), `logs/shell/` (direct terminal use) before debugging a launcher
issue (`latest` for the current problem, timestamped files for history).
(Path is `pinokio/logs/` if a `pinokio/` subfolder exists, else `logs/` at
project root.)

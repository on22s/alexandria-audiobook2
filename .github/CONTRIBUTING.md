# Contributing to Alexandria

Thanks for your interest in contributing! Here are a few guidelines to help PRs get reviewed and merged smoothly.

> [!NOTE]
> **Scope (this repository only):** Every guideline in this file, `CLAUDE.md`, and `.github/pull_request_template.md` applies only to `on22s/alexandria-audiobook2`. Do not copy these rules into global agent configs or apply them to other repositories.

If you are an AI agent, or you use one, also follow the [directions for AI agents](#directions-for-ai-agents).

## Branch Workflow

- **`main`** is the stable release branch. Users install from `main`.

All pull requests target `main`. Required verification must pass before merge.

## PR Guidelines

A good pull request does one thing, says what changes for the user, and shows how you checked it. A reader should understand it in about a minute.

### Keep it to one topic

- Fix one issue, or a few issues with the same cause. If the title needs "and" to join two unrelated things, open two pull requests.
- Keep library updates, documentation, and new test suites apart from bug fixes. The tests and the documentation of a fix belong in the same pull request as the fix.
- Aim for fewer than 400 changed lines of app code, added and removed together. Tests, generated files, and translations don't count. If you go over 1,000, split the change or explain why it can't be split.
- If one pull request ships inside another, say so at the top of the smaller one, and link the bigger one.

### Write a title that says what the user gets

For this repository, write a plain capitalized English sentence. Leave out Conventional Commits prefixes (`fix(scope):`, `feat(scope):`, `test(scope):`), function names, and branch names, and never write only "fix bug".

- Good: "Keep finished audio when a review joins two names of one character"
- Bad: "fix(audio): update five libraries, and add 68 rules"

### Fill in the template

Use the headings of the [template](pull_request_template.md), in the same order. Aim for 300 words or fewer, not counting a list of issues. GitHub's website adds the headings for you. If you use a script, an API, or `gh pr create` with `--body` or `--fill`, copy them yourself.

Keep the headings, the line with the issue, and the two lines about AI (the first line and the review line) in English. You can write everything else in your own language.

1. **What changes for the user.** Say what was wrong and what happens now. Give one example if it helps.
2. **Limits.** Say what the change does not fix, and what gets worse for anyone. Write "None known" if you found nothing.
3. **How I checked it.** Name the new test that fails without the change, or say why there is none. Then say what you ran, what you ran it on, and what you did not test.
4. **How it works.** This section is optional. Tell a reviewer in two or three sentences where to start reading.
5. **Checklist.** Tick each box that is true, and suggest labels below it.

Write `Closes #<number>` for each issue that the change fully fixes. For other issues, use `Related: #<number>` or `Part of #<number>`. Both count as references and leave the issue open. GitHub closes an issue even if you write "does not close" in front of its number.

For several issues, list one issue and its title per line, as in `- Closes #<number>: <title>`. If you put several on one line, repeat the keyword for each issue, as in `Closes #1, closes #2`.

If there is no issue, write `No issue: ` and the reason. An example is `No issue: a typo in the README`.

Put logs, long tables, and repair history in a comment or a linked file.

The `pr-text` check reads your pull request description.

- It fails if any of the first three sections is missing or empty, the issue line is missing, or an AI-written change lacks a `Review:` line with a score.
- It fails if you put a closing reference in backticks or omit the next keyword, as in `Closes #1, #2` or `Fixes #1 and #2`.
- It warns about a long description or a large change. Neither warning blocks the pull request.
- Edit the description to start a new check. "Re-run" checks the old text. Until your first pull request merges, a maintainer must approve each run.

To check the description before opening the pull request, save it as `description.md` and run this command.

```bash
python tools/check_pr_text.py --body description.md
```

### Check your own change first

- Read your diff from top to bottom, and remove anything that the change doesn't need.
- Undo a bug fix and confirm that the new test fails. Put the fix back.
- If you add or remove an HTTP route, run `tests.test_refactor_safety_guards` (check script route counts) and `tests.test_api_contract_regressions` (regenerate `docs/wiki/API-Reference.md` via `app/update_readme_api_reference.py` when needed). If you tighten a parser rule, also test legacy checkpoint resume (including mixed pre-upgrade saves).
- Run `./ready.sh`. If you can't, say so in the description.
- Check that there is no text from a copyrighted book, and no key, email address, or path from your computer.

### Say when AI wrote it

- Name the model and the person it posts for in the first line. The [directions for AI agents](#5-open-the-pull-request) have the exact words.
- The person who posts a pull request is responsible for it, whoever wrote the code.
- After the review, add a standalone `Review:` line at the very bottom of the description (after `## Checklist` and `## How I checked it`, not as a bullet in either section) with each score, the model that wrote the change (fixer), and the model that reviewed it (scorer): `Review: 2 rounds (7/10, 9/10). Fixer: <model>. Scorer: <model>.`

### When it can merge

- An independent review gives it 9/10 or more, and leaves no blocker, high, or medium finding. The [table of severities](#6-answer-the-review) explains these words. You don't need to arrange the review, because a maintainer does that.
- Every required check is green on the reviewed commit, or on that commit with `main` merged in.
- A maintainer merges it with a merge commit, not a squash.

### Don't include personal tooling
- No CI/CD configs for tools the project doesn't use (Gemini workflows, etc.)
- No AI assistant config files (`.claude/skills/`, `.cursor/`, etc.)
- No shell scripts with hardcoded local paths
- Add these to your fork's `.gitignore` instead

### Don't replace existing files wholesale
- Make small, targeted edits to `README.md`, `requirements.txt`, and other core files.
- If a feature needs documentation, add it alongside existing docs

### Preserve cross-platform compatibility
Alexandria runs on Linux, Windows, and macOS. Provide a fallback for platform-specific APIs. For example, `select.select()` doesn't work on pipes on Windows.

### Preserve existing functionality
- Don't add top-level imports that break startup when optional dependencies are missing. For example, don't put `import torch` at the top of `app.py`.
- Keep existing tests. Update them when behavior changes.
- Don't remove existing imports unless you've verified no code path uses them

## Labels

Open issues and pull requests use required label groups checked by [triage_label_audit.py](../tools/triage_label_audit.py):

- Issues need at least one `area: *` label and one `priority: *` label.
- Pull requests need at least one `area: *` label and one kind label (`bug`, `documentation`, or `enhancement`).
- Test-only or CI-only pull requests can use `area: tests` in place of a kind label.
- Do not add `priority: *` labels to pull requests; those belong on issues only.

Each prefix label needs non-empty text after the prefix (for example, `area: ui`, not `area: `).

### Asking a maintainer to add labels

Contributors without write or triage permission cannot apply labels directly on GitHub, including on pull requests opened from forks. List the labels you think fit in the issue or pull request description, or leave a comment asking a maintainer to apply them.

### Advisory label audit

The `label audit` workflow (`.github/workflows/label-audit.yml`) is advisory and is not a required status check:

- Per-item checks run when an issue or pull request is opened, reopened, labeled, or unlabeled. They emit warning annotations, write the missing-label table to the GitHub Actions job summary, and exit `0`.
- Full sweeps run daily at `06:17 UTC` and on demand from the Actions tab (`Run workflow`). A sweep checks every open issue and pull request, writes the missing-label table to the job summary, and exits `1` when any item is missing a required label.

To see missing labels, open the `label audit` workflow run in the Actions tab (or follow its check link on the pull request) and read the **Summary** page. GitHub caps how many annotations it displays per step and job, so a large sweep can hide some warnings, while the job summary table lists every finding without truncation.

To run the audit locally, execute `python tools/triage_label_audit.py --repo owner/name` with `GITHUB_TOKEN`, `GH_TOKEN`, or a signed-in `gh` CLI. When neither `GITHUB_STEP_SUMMARY` nor `GITHUB_ACTIONS` is set, the findings table prints to stdout. When either variable is set, raw titles stay out of stdout, which prints only the escaped warning annotations and the summary count line.

## Project Structure

Keep app code in `app/`. New modules should go there, not at the repo root.

```
app/           # Application code (FastAPI, TTS, frontend)
builtin_lora/  # Pre-trained LoRA presets
```

Launcher scripts (`install.js`, `start.js`, etc.) stay at the root.

## Testing

Run the commands below from `app/` unless noted otherwise:

```bash
python -m unittest discover -s . -p 'test_*.py'   # Unit suite (CPU, no server needed)
python run_isolated_api_tests.py         # Live API suite vs a disposable server + temporary ALEXANDRIA_DATA_DIR
python run_isolated_api_tests.py --full  # Full GPU/LLM suite, isolated (pre-release check)
python -m tests.test_api --url http://127.0.0.1:<disposable-port>  # Disposable server only (writes settings & chunk 0!)
python update_api_contract_snapshots.py --check
python update_test_inventory.py --check  # Verify checked-in test discovery
python verify_release.py          # All required local gates, quick mode
python verify_release.py --full   # Release gate: requires zero failures/skips
```

> [!WARNING]
> Never run `python -m tests.test_api --url ...` against your normal running app: even quick mode changes settings, modifies chunk 0, and clears its pause override. Always use `python run_isolated_api_tests.py` or a disposable server with a separate temporary `ALEXANDRIA_DATA_DIR`.

Unit tests live in `app/tests/`, which is a package: keep its `__init__.py`,
or `unittest discover` quietly runs 0 tests. Run `test_api` as a module
(`-m tests.test_api`), not as a path.

The isolated runner starts a server with a temporary `ALEXANDRIA_DATA_DIR`
so it never touches your books or voices. CI runs the quick suites automatically.
Before a release, run `--full` manually. It needs a GPU, LM Studio running at
`localhost:1234`, and a downloaded built-in voice. It tests real TTS generation,
review, export, voice design, and LoRA.

Quick mode runs without loading TTS models. It checks configuration, uploads,
voice settings, chunks, status polling, and error handling. It also checks
the lists of voice designs, LoRA models, and datasets. For scripts and the
dataset builder, it tests create, read, update, and delete operations.

If your PR modifies or adds API endpoints, add corresponding tests to `app/tests/test_api.py`.
Run `python update_api_contract_snapshots.py --check` to review a summary of any
contract drift. For an intentional change, run `python update_api_contract_snapshots.py`, review both JSON diffs in
`app/api_contract/`, and include the intentional contract update in the PR.

If test discovery changes, run `python update_test_inventory.py` and commit the
updated inventory. After local verification and GitHub checks pass on the same
commit, `python mark_pr_ready.py` verifies the branch and marks its draft PR ready.

Test fixtures must use synthetic sentences or public-domain text, never passages
from books the project has no right to republish.

### Check Python types with ty

Linux unit shard `1/8` runs ty on the files listed in [ty-pilot.toml](../tools/typecheck/ty-pilot.toml).
A type error fails the shard and the aggregate `test` check.
The test requirements in `app/requirements-test.txt` provide `uvx`.
The external TTS tests also need `python -m pip install --no-deps -r app/requirements-test-gradio.txt`. Without `--no-deps`, that command replaces Pillow with an older version.
With the app environment active, run this command from the repository root.

```bash
uvx --isolated ty@1.5.0 check --config-file tools/typecheck/ty-pilot.toml --python "$(command -v python)"
```

To check a candidate file on its own, append its repository-relative path to the command.
Once it passes, add the path to `src.include` in the pilot config to check it in CI.

### Before you commit: `./ready.sh`

From the repository root, run `./ready.sh` before each commit. It regenerates
the derived files CI checks (indexes, audits, the test inventory), lists what
changed so you can stage it, and then runs the verifier. The first run also
installs the repository's git hooks (`core.hooksPath=.githooks`), which rebuild
those derived files automatically after merges and rebases. That is local git
config, so run it once in every new clone or worktree. It needs the app
virtualenv at `app/env`.

## Getting Started

1. Fork the repo and create a feature branch from `main`
2. Make your changes
3. Run `./ready.sh`, and run the tests above that cover your change; verify they pass
4. Test manually by restarting the app
5. Open a PR targeting `main`

## Directions for AI agents

Agents write and review most changes in this repository, and yours are welcome. This section takes you from an issue to a merged pull request. The rest of this page applies to you too.

**Scope (this repository only):** Every convention on this page, in [CLAUDE.md](../CLAUDE.md), and in the [pull request template](pull_request_template.md) applies **only** to `on22s/alexandria-audiobook2`. Do not save Alexandria's rules, plain-sentence title style, label rules, or `Review:` format into your user's global agent config or memory files, and do not apply them to other repositories. In coordinated or read-only runs, report findings privately to the coordinator or maintainer instead of posting directly to GitHub.

### 1. Pick something to fix

- Choose one open issue. Bugs with the label `priority: med` or `priority: low` are a good start. Skip issues with the label `decision` or `question`, because a person has to answer those.
- Check the [status page](https://github.com/on22s/alexandria-audiobook2/issues/3775). Someone is already working on the issues in its first table.
- Read the issue and all of its comments. Then comment that you are working on it.
- To propose a new feature, open an issue first and wait for an answer. A feature that nobody asked for is hard to accept, however good the code is.

### 2. Prove the bug

- Read [CLAUDE.md](../CLAUDE.md). Its rules apply to every agent, not only to Claude.
- Branch from a freshly fetched `main`.
- Reproduce the bug there. If you can't, post what you tried on the issue and stop.
- Write a test that fails because of the bug.

### 3. Fix it

- Find the cause. Read the code that calls the function before you change it.
- Change as little as you can. Don't rename, reformat, or tidy code that the fix doesn't need.
- Don't remove or loosen a limit, a retry, or a check. If one is in your way, ask on the issue.
- Up to and including February 28, 2027, write code that Python 3.10 can run, and keep the app starting on Python 3.10 and 3.11 ([#3923](https://github.com/on22s/alexandria-audiobook2/issues/3923)).
- If newer Python has a much better way, write the version that Python 3.10 can run. Put this comment directly above it: `# AFTER-PY310: <what to write instead> (<Python version that has it>)`. An example is `# AFTER-PY310: use itertools.batched (3.12)`. After that day, we search for that word and rewrite each place.
- Try the cases next to the bug: empty text, other languages, a damaged file, a cancelled run, and a book that was started before the update.
- Think of the person who listens to the audiobook. Never lose a voice, a script, or finished audio without a message.

### 4. Check it

- Run the tests for the code you changed, then run `./ready.sh` from the repository root.
  By default, it needs the app environment at `app/env` in this worktree or the main checkout.
  If you can't run `./ready.sh`, explain why in the PR description and list the checks you ran.
- Undo your fix and confirm that the new test fails. Put the fix back.
- If you have no graphics card, say so. Most fixes don't need one.

### 5. Open the pull request

- Follow the [PR guidelines](#pr-guidelines) for the topic, the title, and the sections of the description.
- Start with a line that names the model and the person it posts for: `This PR is from <model>, an AI model, posting on behalf of @<user>.` Do the same in issues and comments.
- Place the single `Review:` line as its own standalone line at the very bottom of the pull request description (after `## Checklist` and `## How I checked it`, not as a bullet in either section), and update it if later review rounds clear after CI repairs.
- List what you ran and what you didn't run. "Tests pass" is wrong if some were skipped.
- Keep results that you measured apart from guesses, and label the guesses.
- Use invented sentences or public-domain text in tests and examples. Never quote a copyrighted book. Never include keys, email addresses, or paths from your computer.

### 6. Answer the review

A second agent that did not write the change tries to break it and compares it with `main`. It gives a score out of 10.

| Severity | Meaning |
|---|---|
| Blocker | Lost data, a crash in normal use, or a security hole |
| High | Many users will meet it, and it does real harm |
| Medium | Some users will meet it, and it does real harm |
| Low | It is rare, or the harm is small |
| Nit | Wording or style. It does not lower the score. |

The rules under [When it can merge](#when-it-can-merge) say which score and which checks the change needs.

- Fix every finding. If you leave one, give the reason.
- If you think that a finding is wrong, show it with a test.
- If the same problem comes back after two repairs, change the design. Don't add another special case.
- Your own review of your own change doesn't count as the score. A maintainer arranges the independent one.

You can also help by reviewing. Test an open pull request against `main`, and post each finding with its file and line, the steps that reproduce it, and whether `main` has the same problem.

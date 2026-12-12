#!/usr/bin/env bash
# Regenerate everything CI checks, then run the verifier. Use before committing.
#
# WHY THIS EXISTS. Four CI failures in two days, every one of them a generated
# file that was not regenerated before the commit: the structural audit twice,
# the legacy attribution audit, the results index, and the unit test inventory.
# None was a code fault. Each cost a four-minute round trip to learn something
# a two-second local command knew.
#
# The verifier already checks all five. The failure is one of ORDER - verify,
# then edit, then commit - so this does the regeneration FIRST and the checking
# second, in one step, leaving nothing to remember.
#
# It regenerates rather than only checking, deliberately: a check tells you the
# index is stale, and the next thing anyone types is the regenerate command.
#
# It also INSTALLS the git hooks, which is what stopped this being a thing to
# remember at all: merges and rebases now rebuild these files by themselves,
# and this script became the safety net rather than the mechanism.
set -uo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
# The shared generator resolves its checkout from the current directory.
# Keep it, the hook installer and the verifier on this script's checkout even
# when ready.sh is invoked by absolute path from another Git repository.
cd "$REPO" || exit 1
# HOOKS FIRST. The derived-file hooks and the merge driver they need are LOCAL
# git config, so a fresh checkout or a new worktree does not have them and the
# conflicts come straight back. Installing here is idempotent and means the
# habit that already exists - run ./ready.sh - is the whole setup.
"$REPO/tools/install_git_hooks.sh" >/dev/null 2>&1 || \
    echo "   (could not enable git hooks; run tools/install_git_hooks.sh)" >&2

echo "== regenerating what CI checks =="
# ONE COPY of the list and the commands, in tools/regen_derived.sh. This script,
# resolve_generated.sh and both hooks all call it; four hand-maintained copies
# of "which files are derived" is exactly the drift Rule 15 is about.
"$REPO/tools/regen_derived.sh" || exit 1
python="$("$REPO/tools/regen_derived.sh" --python)"

# The verifier owns the evidence gates. ready.sh has just regenerated every
# derived file, so it marks those gates skipped instead of checking again;
# CI and an explicit --check-evidence still run them.

# A BRAND-NEW ARTIFACT WILL GO STALE THE MOMENT YOU COMMIT IT, ONCE.
# collect_results records the commit each artifact was generated at, and that
# commit cannot exist until the artifact is committed. So the first commit of
# any new artifact writes an empty SHA, the index is immediately stale by that
# one field, and CI fails on it. Twice on 2026-08-21 (#396, #397), each a
# four-minute round trip to learn something knowable here.
#
# Nothing can be regenerated to fix this before the commit exists, so this
# WARNS rather than refusing, and says what to run afterwards.
#
# IT MUST SIT ABOVE THE UNSTAGED GATE. That gate exits 2, and adding an
# artifact ALWAYS changes an index, so the gate always fires on the same run -
# a first version of this sat below it and never printed when it mattered.
new_artifacts=$(git -C "$REPO" diff --cached --name-only --diff-filter=A \
    -- 'ab_test_runtime/experiments/*.json')
if [ -n "$new_artifacts" ]; then
    echo
    echo "== newly added artifacts: one follow-up commit will be needed =="
    printf '%s\n' "$new_artifacts" | sed 's/^/   /'
    echo
    echo "   These carry no generating commit yet, so the index goes stale as"
    echo "   soon as you commit. Immediately AFTER committing, run:"
    echo "       $python tools/audit/collect_results.py && git add RESULTS_INDEX.md results_index.csv"
    echo "       git commit -m 'Record the commit that produced <artifact>'"
fi

echo
echo "== anything regenerated must be staged =="
# --check VALIDATES THE WORKING TREE, NOT THE COMMIT. This script regenerates
# first, so --check then passes against files that may never be staged - and
# #352 failed CI on a stale unit_test_inventory.json for exactly that reason,
# the PR that adds this script failing the thing it exists to prevent.
#
# The strict form was dropped earlier because RESULTS_INDEX.md embedded a
# minute-resolution timestamp and therefore always differed. #349 made it
# record the date, so regenerating twice in one day produces no diff and this
# can refuse again.
#
# The list comes from tools/regen_derived.sh and the check from
# tools/stage_derived.sh, the same pair the hooks use. A hand-kept list here
# once covered all of ab_test_runtime/audit and, without --ignored, missed a
# new derived file there when a local exclude hid the directory.
derived=$("$REPO/tools/regen_derived.sh" --paths) || {
    echo "NOT READY: cannot read the derived file list." >&2
    exit 2
}
derived_paths=()
while IFS= read -r path; do
    path="${path%$'\r'}"
    if [ -n "${path//[[:space:]]/}" ]; then
        derived_paths+=("$path")
    fi
done <<< "$derived"
if [ "${#derived_paths[@]}" -eq 0 ]; then
    echo "NOT READY: the derived file list is empty." >&2
    exit 2
fi
unstaged=$("$REPO/tools/stage_derived.sh" --list ready "${derived_paths[@]}") || {
    echo "NOT READY: cannot inspect derived-file staging state." >&2
    exit 2
}
if [ -n "$unstaged" ]; then
    printf '%s\n' "$unstaged" | sed 's/^/   /'
    echo
    echo "NOT READY: regeneration changed these and they are not staged."
    add_flag=""
    # shellcheck disable=SC2086
    if git -C "$REPO" check-ignore --no-index -q -- $unstaged 2>/dev/null; then
        add_flag="-f "
    fi
    echo "   git add ${add_flag}-- $(printf '%s ' $unstaged)"
    exit 2
fi
echo "   nothing unstaged"

echo
echo "== Ruff =="
"$python" app/ruff_gate.py || exit 1

echo
echo "== release verifier =="
( cd "$REPO/app" && "$python" verify_release.py --skip-evidence-recheck --local-units "$@" )

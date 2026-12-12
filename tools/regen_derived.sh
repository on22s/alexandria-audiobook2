#!/usr/bin/env bash
# Regenerate every derived file in this repository. THE ONE COPY.
#
# WHY THIS FILE EXISTS AT ALL. The same list - which files are derived, which
# command rebuilds each, and where the interpreter is - was written out
# separately in ready.sh and in resolve_generated.sh, and the git hooks would
# have made a third and fourth copy. Rule 15: two independently maintained
# answers to one question drift, and this particular question is the one that
# has failed CI five times. Everything that regenerates now calls this.
#
# It is deliberately silent about POLICY. It does not stage, commit, check, or
# refuse; it rebuilds and reports what moved. ready.sh decides whether a moved
# file blocks a commit, the hooks decide whether to stage it, and
# resolve_generated.sh decides whether a conflict was safe to resolve this way.
set -uo pipefail

case "$#:${1:-}" in
    0:|1:--quiet|1:--paths|1:--python|1:--metadata) ;;
    *)
        echo "Usage: regen_derived.sh [--quiet|--paths|--python|--metadata]" >&2
        exit 2
        ;;
esac

# DROP THE GIT ENVIRONMENT A HOOK WOULD HAND US, before anything runs git.
# Hooks export GIT_DIR - in a worktree, one with no GIT_WORK_TREE beside it -
# and every git command below inherits it. MEASURED 2026-08-20: in that state
# update_test_inventory.py's `git ls-files` returns nothing, so the inventory
# regenerates EMPTY of the very module just staged, and its own --check then
# cheerfully agrees, printing "Unit test inventory matches discovery" over a
# file CI rejects. A fallback that returns a plausible answer is the dangerous
# kind ([[Rule 21]]); this is that failure with a git environment instead of a
# missing import. Unsetting here covers every caller at once, which is the
# reason this file exists ([[Rule 15]]).
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_PREFIX

REPO="$(git rev-parse --show-toplevel 2>/dev/null)"
[ -n "${REPO:-}" ] || { echo "not inside a git repository" >&2; exit 1; }

# THE DERIVED SET, and the only place it is written down. `--paths` prints it
# so callers can stage or diff exactly these without keeping their own copy.
derived_paths() {
    cat <<'PATHS'
RESULTS_INDEX.md
results_index.csv
LEGACY_ATTRIBUTION_AUDIT_2026-08-05.md
ab_test_runtime/audit/artifact_structural_audit.json
ab_test_runtime/audit/legacy_attribution_audit.json
ab_test_runtime/audit/goal_evidence_audit.json
app/tests/unit_test_inventory.json
app/static/i18n/ui.en.json
PATHS
}

if [ "${1:-}" = "--paths" ]; then derived_paths; exit 0; fi

# THE VENV LIVES IN THE MAIN CHECKOUT. Rule 24 puts development in a worktree,
# which has no app/env because it is not tracked, and a bare python3 gets a
# ModuleNotFoundError halfway through - which reads as a broken branch and is
# not one. Ask git where the main checkout is and borrow its interpreter.
#
# AA2_PYTHON is the one explicit override: a PATH to an interpreter, never a
# shell command. A machine can legitimately keep a reusable interpreter outside
# app/env (on Windows, the venv's Scripts/python.exe). An override that silently
# fell back would hide a misconfigured path until a regeneration failed halfway
# through ([[Rule 21]]), so a bad value fails here, before anything runs.
if [ -n "${AA2_PYTHON:-}" ]; then
    python="$AA2_PYTHON"
    if [ ! -f "$python" ] || [ ! -x "$python" ]; then
        echo "regen_derived: AA2_PYTHON is not an executable file: $python" >&2
        echo "regen_derived: set it to an interpreter path, not a shell command" >&2
        exit 2
    fi
    case "$python" in
        /*|[A-Za-z]:[\\/]*) ;;
        *) python="$(cd -- "$(dirname -- "$python")" && pwd -P)/$(basename -- "$python")" ;;
    esac
else
    # Preserve POSIX first. Windows venvs keep the interpreter in Scripts/.
    python="$REPO/app/env/bin/python"
    [ -x "$python" ] || python="$REPO/app/env/Scripts/python.exe"
    if [ ! -x "$python" ]; then
        # Preserve every byte of the path: `worktree list --porcelain` prints
        # `worktree <path>`, and this workspace's paths contain spaces. The
        # previous `awk '{print $2}'` cut such a path at the first space and
        # pointed at a checkout that does not exist.
        main_checkout=$(git -C "$REPO" worktree list --porcelain 2>/dev/null)
        case "$main_checkout" in
            worktree\ *)
                main_checkout=${main_checkout#worktree }
                main_checkout=${main_checkout%%$'\n'*}
                python="$main_checkout/app/env/bin/python"
                [ -x "$python" ] || python="$main_checkout/app/env/Scripts/python.exe"
                ;;
        esac
    fi
    [ -x "$python" ] || {
        echo "regen_derived: no interpreter (AA2_PYTHON unset; looked for app/env/bin/python and app/env/Scripts/python.exe here and in the main checkout)" >&2
        exit 1; }
fi

# `--python` prints the resolved interpreter and stops. ready.sh needs it for
# the --check pass, and resolving it in a second place is how the worktree
# fallback above would end up existing twice and drifting once.
if [ "${1:-}" = "--python" ]; then echo "$python"; exit 0; fi
# Combined query for callers that need both shared answers. No generators run.
if [ "${1:-}" = "--metadata" ]; then
    printf '%s\n' "$python"
    derived_paths
    exit 0
fi

quiet=0
[ "${1:-}" = "--quiet" ] && quiet=1
say() { [ "$quiet" = 1 ] || echo "$@"; }

if [ -f "$REPO/GOALS.md" ] && grep -q 'met goals begin at line [0-9]' "$REPO/GOALS.md"; then
    "$python" - "$REPO/GOALS.md" <<'PY' || exit 1
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
original = path.read_bytes()
lines = original.splitlines(keepends=True)
line = next((index for index, content in enumerate(lines, 1)
             if content.startswith(b"# Part II")), None)
if line is not None and len(lines) >= 30:
    lines[29] = re.sub(rb"met goals begin at line [0-9]+",
                       b"met goals begin at line " + str(line).encode("ascii"), lines[29])
    updated = b"".join(lines)
    if updated != original:
        path.write_bytes(updated)
PY
    say "   GOALS.md line pointer"
fi

for script in audit_experiment_artifacts audit_legacy_attribution collect_results; do
    ( cd "$REPO" && "$python" "$REPO/tools/audit/$script.py" >/dev/null 2>&1 ) || {
        echo "regen_derived: $script FAILED" >&2; exit 1; }
    say "   $script"
done
# A dirty pre-commit audit depends on its parent. A squash drops private
# parents even when --check can still find them locally. If origin/main is
# missing or does not contain the parent, rebuild for a clean commit proof.
goal_audit="$REPO/app/experiments/goal_evidence_audit.py"
(
    cd "$REPO" || exit 1
    if [ -f "$goal_audit" ] && "$python" "$goal_audit" --check; then
        origin=$("$python" - <<'PY'
import json

with open("ab_test_runtime/audit/goal_evidence_audit.json", encoding="utf-8") as audit:
    git = json.load(audit)["provenance"]["git"]
if git.get("dirty") is False:
    print("clean")
elif git.get("dirty") is True:
    print(git["commit"])
PY
        ) || origin=""
        if [ "$origin" = clean ] ||
           { [ -n "$origin" ] && git merge-base --is-ancestor "$origin" refs/remotes/origin/main; }; then
            exit 0
        fi
    fi
    "$python" "$goal_audit"
) >/dev/null 2>&1 || {
    echo "regen_derived: goal_evidence_audit FAILED" >&2; exit 1; }
say "   goal evidence audit"
( cd "$REPO" && "$python" "$REPO/tools/i18n/extract_ui_catalog.py" ) || {
    echo "regen_derived: extract_ui_catalog FAILED" >&2; exit 1; }
say "   ui english catalog"
( cd "$REPO/app" && "$python" update_test_inventory.py >/dev/null ) || {
    echo "regen_derived: update_test_inventory FAILED" >&2; exit 1; }
say "   unit test inventory"

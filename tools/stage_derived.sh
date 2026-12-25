#!/usr/bin/env bash
# Stage the derived files whose working copy differs from the index. THE ONE
# COPY of this step: tools/regen_derived_commit.sh (post-merge, post-rewrite),
# .githooks/pre-commit, resolve_generated.sh and ready.sh all call it. Three
# hand-kept copies of this loop had already drifted in one review round
# ([[Rule 15]]).
#
# Usage: stage_derived.sh [--list] <caller> <path>...
#   --list    print the paths that need staging and stage nothing
#   <caller>  the prefix for error messages, so a reader knows which hook failed
#   <path>    exact paths from tools/regen_derived.sh --paths, plus GOALS.md
#             when resolve_generated.sh has verified a pointer-only conflict
#
# Prints each path it staged (or, with --list, would stage), one per line.
# Exits 0 on success, 1 when git fails, 2 on a usage error. The caller decides
# what a failure means: a hook cannot fail a merge, pre-commit can stop a commit.
#
# WHICH INDEX: the one in GIT_INDEX_FILE, or the default when it is unset. This
# script drops the rest of the inherited git environment but keeps that one on
# purpose. pre-commit passes the index of the commit being made, which is how
# `git commit -a` gets the rebuilt files.
#
# WHY EACH FLAG:
#  - --ignored=traditional --untracked-files=all: with /ab_test_runtime/ in a
#    local .git/info/exclude, a NEW derived file there is ignored. `matching`
#    folds it to `!! ab_test_runtime/`, which matches no registered path, so it
#    would never be staged.
#  - --no-renames: a rename prints `old -> new` and would match nothing.
#  - git add -f: an exclude rule makes plain `git add` refuse the whole call,
#    tracked files included. -f is safe only because every path is an exact
#    registered derived path, never a glob or a directory.
# Source this file to fill derived_paths from --paths or the path part of
# --metadata. Keep spaces inside names and accept Git Bash CRLF output.
read_derived_paths() {
    local path
    derived_paths=()
    while IFS= read -r path; do
        path="${path%$'\r'}"
        if [ -n "${path//[[:space:]]/}" ]; then
            derived_paths+=("$path")
        fi
    done <<< "$1"
    [ "${#derived_paths[@]}" -gt 0 ]
}

# The goal audit fingerprints every top-level Python file on disk. A hook
# must not publish the fingerprint of edits missing from its own index.
check_experiment_index() {
    local untracked sources=':(glob)app/experiments/*.py'
    if ! git diff --quiet -- "$sources" ||
       ! untracked=$(git ls-files --others -- "$sources") || [ -n "$untracked" ]; then
        echo "$1: cannot verify app/experiments against the index. Stage or set aside local Python changes before rebuilding." >&2
        return 1
    fi
}
if [ "${BASH_SOURCE[0]}" != "$0" ]; then return 0; fi

set -uo pipefail
unset GIT_DIR GIT_WORK_TREE GIT_PREFIX

list_only=0
if [ "${1:-}" = "--list" ]; then
    list_only=1
    shift
fi
if [ "$#" -lt 2 ]; then
    echo "Usage: stage_derived.sh [--list] <caller> <path>..." >&2
    exit 2
fi
caller="$1"
shift

REPO="$(git rev-parse --show-toplevel)" || {
    echo "$caller: not inside a git repository" >&2
    exit 1
}
status_tmp=$(mktemp) || {
    echo "$caller: could not create temporary status file" >&2
    exit 1
}
cleanup_status_tmp() { rm -f "$status_tmp"; }
trap cleanup_status_tmp EXIT
trap 'cleanup_status_tmp; trap - INT; kill -INT $$' INT
trap 'cleanup_status_tmp; trap - TERM; kill -TERM $$' TERM
trap 'cleanup_status_tmp; trap - HUP; kill -HUP $$' HUP
GIT_LITERAL_PATHSPECS=1 git -C "$REPO" status --porcelain=v1 -z --no-renames --ignored=traditional --untracked-files=all -- "$@" >"$status_tmp" || {
    echo "$caller: could not inspect derived changes; git status failed (its error is above)" >&2
    exit 1
}

# Column 2 is the working tree against the index. A blank there means the
# index already holds this file, so there is nothing to stage.
# `-z` disables quoting and escapes so spaces and special bytes match literally.
to_stage=()
while IFS= read -r -d '' line; do
    if [ -z "$line" ] || [ "${line:1:1}" = " " ]; then
        continue
    fi
    changed_path="${line:3}"
    for allowed in "$@"; do
        if [ "$changed_path" = "$allowed" ] && [ ! -d "$REPO/$changed_path" ]; then
            to_stage+=("$changed_path")
            break
        fi
    done
done <"$status_tmp"
cleanup_status_tmp

if [ "${#to_stage[@]}" -eq 0 ]; then
    exit 0
fi
if [ "$list_only" = 0 ]; then
    GIT_LITERAL_PATHSPECS=1 git -C "$REPO" add -f -- "${to_stage[@]}" || {
        echo "$caller: could not stage derived files; git add failed (its error is above)" >&2
        exit 1
    }
fi
printf '%s\n' "${to_stage[@]}"

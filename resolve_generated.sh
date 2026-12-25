#!/usr/bin/env bash
# Resolve a merge whose only conflicts are in generated files, by regenerating.
#
# WHY. Five pull requests in one morning came back CONFLICTING, every one of
# them on the same handful of DERIVED files - RESULTS_INDEX.md,
# results_index.csv, ab_test_runtime/audit/*.json, and GOALS.md's
# "met goals begin at line N" pointer. None was a disagreement about content.
# Any merge into a branch that regenerated an index conflicts with any other
# branch that regenerated it, because both rewrote the same lines.
#
# These files cannot simply be untracked: goal 6.3 requires the committed index
# to describe the committed artifacts. So the fix is not to stop generating
# them, it is to make resolving them a single command instead of a five-command
# dance done from memory at the end of a long session.
#
# MOSTLY OBSOLETE SINCE 2026-08-20. .gitattributes now marks these files
# merge=ours and the post-merge/post-rewrite hooks rebuild them, so an ordinary
# merge no longer conflicts on them at all. This stays for the cases the hooks
# cannot reach: a checkout where tools/install_git_hooks.sh was never run, and
# GOALS.md, which carries real prose and so cannot be given a merge driver.
#
# It REFUSES if anything outside the generated set is conflicted, because those
# are real disagreements and resolving them by regeneration would silently
# discard one side. That happened for real on 2026-08-20: one branch moved goal
# 1.2 to Part II while another added evidence to it in Part I, and taking
# either side alone would have lost work.
set -uo pipefail

# THE REPO YOU ARE STANDING IN, not where this script happens to live. Taking
# it from $0 meant running the script from another checkout silently inspected
# THIS one and reported "nothing is conflicted" while a real conflict sat
# unresolved in front of you - which is worse than not having the script.
REPO="$(git rev-parse --show-toplevel 2>/dev/null)"
[ -n "${REPO:-}" ] || { echo "not inside a git repository" >&2; exit 1; }

conflicted=$(git -C "$REPO" diff --name-only --diff-filter=U) || exit 1
[ -n "$conflicted" ] || { echo "nothing is conflicted"; exit 0; }

# Derive the generated set from tools/regen_derived.sh --paths (Rule 15),
# which answers without an interpreter so real-conflict refusal works in any
# checkout (Rule 26a).
paths=$("$REPO/tools/regen_derived.sh" --paths) || {
    echo "resolve_generated: could not read derived file paths" >&2
    exit 1
}
source "$REPO/tools/stage_derived.sh" || exit 1
if ! read_derived_paths "$paths"; then
    echo "resolve_generated: derived file paths were empty" >&2
    exit 1
fi

real_paths=()
while IFS= read -r entry; do
    entry="${entry%$'\r'}"
    [ -n "$entry" ] || continue
    is_derived=0
    for derived in "${derived_paths[@]}"; do
        if [ "$entry" = "$derived" ]; then
            is_derived=1
            break
        fi
    done
    if [ "$is_derived" = 0 ]; then
        real_paths+=("$entry")
    fi
done <<< "$conflicted"

real=""
if [ "${#real_paths[@]}" -gt 0 ]; then
    real=$(printf '%s\n' "${real_paths[@]}")
fi
# GOALS.md is a special case: it conflicts on a DERIVED line number that a test
# recomputes, but it also carries real prose. Only its pointer hunk is safe.
goals_only_pointer=0
if printf '%s\n' "$real" | grep -Fqx -- "GOALS.md"; then
    cr=$'\r'
    hunks=$(grep -c '^<<<<<<<' "$REPO/GOALS.md" || true)
    closes=$(grep -c '^>>>>>>>' "$REPO/GOALS.md" || true)
    seps=$(grep -c '^=======' "$REPO/GOALS.md" || true)
    bases=$(grep -c '^|||||||' "$REPO/GOALS.md" || true)
    left=$(sed -n '/^<<<<<<< /,/^=======/p' "$REPO/GOALS.md" \
           | sed '1d;$d')
    right=$(sed -n '/^=======/,/^>>>>>>> /p' "$REPO/GOALS.md" \
            | sed '1d;$d')
    left_normalized=$(printf '%s\n' "$left" \
        | sed -E 's/(met goals begin at line )[0-9]+/\1N/')
    right_normalized=$(printf '%s\n' "$right" \
        | sed -E 's/(met goals begin at line )[0-9]+/\1N/')
    if [ "$hunks" = "1" ] \
            && [ "$closes" = "1" ] \
            && [ "$seps" = "1" ] \
            && [ "$bases" = "0" ] \
            && grep -qE "^<<<<<<< HEAD${cr}?$" "$REPO/GOALS.md" \
            && grep -qE "^=======${cr}?$" "$REPO/GOALS.md" \
            && grep -qE "^>>>>>>> " "$REPO/GOALS.md" \
            && { ! tail -n 1 "$REPO/GOALS.md" | grep -qE '^>>>>>>> ' || [ "$(tail -c 1 "$REPO/GOALS.md" | wc -l)" -eq 1 ]; } \
            && [ "$(printf '%s\n' "$left" | wc -l)" -eq 1 ] \
            && [ "$(printf '%s\n' "$right" | wc -l)" -eq 1 ] \
            && printf '%s\n' "$left" | grep -q 'met goals begin at line' \
            && [ "$left_normalized" = "$right_normalized" ]; then
        goals_only_pointer=1
        real=$(printf '%s\n' "$real" | grep -Fvx -- "GOALS.md" || true)
    fi
fi

if [ -n "$(printf '%s' "$real" | tr -d '[:space:]')" ]; then
    echo "REFUSING: these conflicts are not generated files and need a human:"
    printf '%s\n' "$real" | sed 's/^/   /'
    exit 2
fi

if [ "$goals_only_pointer" = 1 ]; then
    python=$("$REPO/tools/regen_derived.sh" --python) || exit 1
    python="${python%$'\r'}"
    [ -n "$python" ] || { echo "resolve_generated: interpreter path was empty" >&2; exit 1; }
    derived_paths+=("GOALS.md")
    echo "resolving GOALS.md's line pointer (recomputed below)"
    "$python" - "$REPO/GOALS.md" <<'PYEOF' || exit 2
import re, sys
path = sys.argv[1]
text = open(path, encoding="utf-8").read()
text, count = re.subn(
    r"^<<<<<<< HEAD\n(.*?)^=======\n.*?^>>>>>>> [^\n]*\n",
    lambda m: m.group(1),
    text,
    flags=re.M | re.S,
)
if count != 1 or re.search(
    r"^(?:<<<<<<<|=======|>>>>>>>|\|\|\|\|\|\|\|)(?:[ \t\r]|$)", text, re.M
):
    print("REFUSING: conflict markers remain in GOALS.md", file=sys.stderr)
    sys.exit(2)
open(path, "w", encoding="utf-8").write(text)
PYEOF
fi

# Only needed now. The refusal above must work in any checkout, including one
# with no venv - otherwise a real conflict exits with "no interpreter found",
# which is the wrong reason.
echo "regenerating"
"$REPO/tools/regen_derived.sh" || exit 1

marker_files=()
for derived_path in "${derived_paths[@]}"; do
    if [ -f "$REPO/$derived_path" ] \
            && grep -qE '^(<<<<<<<|=======|>>>>>>>|\|\|\|\|\|\|\|)([[:space:]]|$)' "$REPO/$derived_path"; then
        marker_files+=("$derived_path")
    fi
done
if [ "${#marker_files[@]}" -gt 0 ]; then
    echo "REFUSING: conflict markers remain in generated files:" >&2
    printf '%s\n' "${marker_files[@]}" | sed 's/^/   /' >&2
    exit 2
fi

"$REPO/tools/stage_derived.sh" resolve_generated "${derived_paths[@]}" >/dev/null || exit 1

still=$(git -C "$REPO" diff --name-only --diff-filter=U) || exit 1
if [ -n "$still" ]; then
    echo "STILL CONFLICTED:" >&2
    printf '%s\n' "$still" | sed 's/^/   /' >&2
    exit 2
fi
echo
echo "resolved. verify with ./ready.sh, then: git commit --no-edit"

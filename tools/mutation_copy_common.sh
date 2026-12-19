# Shared tracked-file copy helpers for tools/mutation_changed.sh and
# tools/mutation_check.sh (Rule 15). Source this file from bash; do not run it.

# copy_tracked_repo_files <src_root> <dst_repo> <tracked_list> <python_bin> <fail_fn>
# Copy only Git-tracked files (including working-tree edits) from src_root into
# dst_repo, skipping runtime/user data and large non-code trees. Calls fail_fn
# on any fatal error.
copy_tracked_repo_files() {
    local src_root=$1 dst_repo=$2 tracked_list=$3 python_bin=$4 fail_fn=$5
    local f dir
    git -C "$src_root" ls-files -z > "$tracked_list" || "$fail_fn" "cannot list tracked files"
    while IFS= read -r -d '' f; do
        # Runtime/user data stays out even in the impossible case that an ignore
        # rule was broken and one of these paths is tracked (Rule 27). The large
        # data/asset trees have no Python imports from the test suite;
        # tools/listening_lab is 6.8 MB of JavaScript assets.
        case "$f" in
            app/env/*|app/venv/*|app/.venv/*|app/uploads/*|app/logs/*| \
            app/output_audio/*|app/output_audio_cloned/*| \
            ab_test_runtime/*|docs/*|codebase-analysis-docs/*|run_chains/*| \
            fork-adoption-evidence/*|reports/*|.github/*|.githooks/*| \
            .claude/*|tools/listening_lab/*) continue ;;
        esac
        # Both test -e and git ls-files --deleted can mistake a permission
        # error for a deletion. Confirm ENOENT before skipping a tracked path.
        if [ ! -e "$src_root/$f" ] && [ ! -L "$src_root/$f" ]; then
            "$python_bin" -c '
import os, sys
try:
    os.lstat(sys.argv[1])
except FileNotFoundError:
    sys.exit(0)
sys.exit(1)
' "$src_root/$f" || "$fail_fn" "cannot copy tracked file: $f"
            continue
        fi
        dir=$(dirname "$f")
        [ "$dir" = . ] || mkdir -p "$dst_repo/$dir"
        cp -a "$src_root/$f" "$dst_repo/$f" || "$fail_fn" "cannot copy tracked file: $f"
    done < "$tracked_list"
}

# _copy_named_tracked_files <src_root> <dst_repo> <prefix_regex> <test_module>...
# Copy small tracked files matching <prefix_regex> named literally by the
# selected test modules.
_copy_named_tracked_files() {
    local src_root=$1 dst_repo=$2 pattern=$3
    shift 3
    local t test_file ref dir
    for t in "$@"; do
        test_file=$src_root/app/tests/${t#tests.}.py
        [ -f "$test_file" ] || continue
        while IFS= read -r ref; do
            [ -f "$src_root/$ref" ] || continue
            git -C "$src_root" ls-files --error-unmatch -- "$ref" >/dev/null 2>&1 || continue
            dir=$(dirname "$ref")
            [ "$dir" = . ] || mkdir -p "$dst_repo/$dir"
            cp -p "$src_root/$ref" "$dst_repo/$ref"
        done < <(grep -oE "$pattern" "$test_file" | sort -u)
    done
}

# copy_named_ab_test_runtime_files <src_root> <dst_repo> <test_module>...
# Copy small tracked ab_test_runtime/ data files named literally by the
# selected test modules, without copying the full ~1 GB ab_test_runtime tree.
copy_named_ab_test_runtime_files() {
    local src_root=$1 dst_repo=$2
    shift 2
    _copy_named_tracked_files "$src_root" "$dst_repo" 'ab_test_runtime/[A-Za-z0-9_./-]+' "$@"
}

# copy_named_github_files <src_root> <dst_repo> <test_module>...
# Copy small tracked .github/ files named literally by the selected test
# modules (for example workflow YAML checked by tools/ unit tests).
copy_named_github_files() {
    local src_root=$1 dst_repo=$2
    shift 2
    _copy_named_tracked_files "$src_root" "$dst_repo" '\.github/[A-Za-z0-9_./-]+' "$@"
}

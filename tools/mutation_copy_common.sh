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
        # tools/listening_lab is 6.8 MB of JavaScript assets. .github/ is small
        # and stays in: tests list its workflows or build their paths (#4575).
        case "$f" in
            # test_speech_verification_faults reads this archive in the baseline (#4598).
            docs/benchmarks/raw/speech-verification-1434-20261024/results.jsonl) ;;
            app/env/*|app/venv/*|app/.venv/*|app/uploads/*|app/logs/*| \
            app/output_audio/*|app/output_audio_cloned/*| \
            ab_test_runtime/*|docs/*|codebase-analysis-docs/*|run_chains/*| \
            fork-adoption-evidence/*|reports/*|.githooks/*| \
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

# is_safe_repo_rel_path <rel>
# Return 0 only for canonical relative paths without traversal or control chars.
is_safe_repo_rel_path() {
    local ref=$1
    [ -n "$ref" ] || return 1
    case "$ref" in
        /*|-*|*/|*\\*|*$'\n'*|*$'\r'*|*$'\t'*) return 1 ;;
    esac
    case "/$ref/" in
        */../*|*/./*|*//*) return 1 ;;
    esac
    return 0
}

# path_has_symlink_component <root> <rel>
# Return 0 if any path component of <rel> beneath <root> is a symlink, else 1.
path_has_symlink_component() {
    local cur=$1 rest=$2 part
    while [ -n "$rest" ]; do
        case "$rest" in
            */*) part=${rest%%/*}; rest=${rest#*/} ;;
            *) part=$rest; rest="" ;;
        esac
        cur=$cur/$part
        if [ -L "$cur" ]; then
            return 0
        fi
    done
    return 1
}

# is_tracked_regular_file <src_root> <rel>
# Return 0 only when <rel> is a canonical relative path to a regular file
# tracked at mode 100644/100755 (stage 0) with no symlink at the path or any
# parent directory beneath <src_root>.
is_tracked_regular_file() {
    local src_root=$1 ref=$2 entry
    is_safe_repo_rel_path "$ref" || return 1
    ! path_has_symlink_component "$src_root" "$ref" || return 1
    [ -f "$src_root/$ref" ] || return 1
    entry=$(git -C "$src_root" --literal-pathspecs ls-files -s -- "$ref" 2>/dev/null) || return 1
    case "$entry" in
        *$'\n'*) return 1 ;;
        100644\ *" 0"$'\t'"$ref"|100755\ *" 0"$'\t'"$ref") return 0 ;;
        *) return 1 ;;
    esac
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
            is_tracked_regular_file "$src_root" "$ref" || continue
            ! path_has_symlink_component "$dst_repo" "$ref" || continue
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

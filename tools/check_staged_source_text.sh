#!/usr/bin/env bash
# Refuse private book text in the index that Git is about to commit.
# Usage: check_staged_source_text.sh REPO   (called by the Git hooks)
root="$1"
gate="$root/tools/audit/check_tracked_source_text.py"
[ -f "$gate" ] || exit 0
unset GIT_DIR GIT_WORK_TREE GIT_PREFIX
for candidate in "$(env -u GIT_INDEX_FILE "$root/tools/regen_derived.sh" --python 2>/dev/null)" python3 python; do
  if [ -n "$candidate" ] && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
    if "$candidate" "$gate" --staged --repo "$root"; then
      exit 0
    fi
    echo "commit refused: the files above hold book text or speaker labels without a recorded source." >&2
    exit 1
  fi
done
echo "NOT verified: private text in staged files (no Python 3.10 or newer found). CI runs this check." >&2
exit 0

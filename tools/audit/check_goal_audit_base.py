"""Check whether a verified goal audit can survive a squash onto the PR base."""
import json
import subprocess
import sys
from pathlib import Path


def is_goal_audit_safe_to_squash(base):
    path = Path("ab_test_runtime/audit/goal_evidence_audit.json")
    try:
        git = json.loads(path.read_bytes())["provenance"]["git"]
        commit = git["commit"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    # A clean record survives a squash only through its commit proof.
    if git.get("dirty") is False and isinstance(git.get("harness_commit_proof"), dict):
        return True
    if git.get("dirty") not in (True, False) or not isinstance(commit, str):
        return False
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", "--", commit, f"refs/remotes/origin/{base}"]
    ).returncode == 0


if __name__ == "__main__":
    if not is_goal_audit_safe_to_squash(sys.argv[1]):
        sys.exit(f"Cannot verify that the goal audit will survive a squash onto origin/{sys.argv[1]}. "
                 f"Run ./ready.sh in a clean tree and commit the rebuilt audit, or merge origin/{sys.argv[1]} locally.")

"""Verify the current pull request and mark it ready for review."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent


def get_origin_repo(origin_url):
    """Extract owner/repository from a GitHub origin URL."""
    match = re.search(r"github\.com[/:]([^/]+)/([^/]+?)(?:\.git)?$", origin_url)
    if not match:
        raise ValueError("origin is not a recognizable GitHub repository URL")
    return f"{match.group(1)}/{match.group(2)}"


def get_readiness_errors(pr, head_sha):
    """Return reasons a pull request must not be marked ready."""
    errors = []
    if not pr.get("isDraft"):
        errors.append("pull request is already ready for review")
    if pr.get("headRefOid") != head_sha:
        errors.append("local HEAD does not match the pull request head")
    if pr.get("mergeable") != "MERGEABLE":
        errors.append("pull request is not mergeable")
    if pr.get("mergeStateStatus") != "CLEAN":
        errors.append(f"merge state is {pr.get('mergeStateStatus') or 'unknown'}, not CLEAN")
    checks = pr.get("statusCheckRollup") or []
    if not checks:
        errors.append("pull request has no reported checks")
    for check in checks:
        name = check.get("name") or check.get("context") or "unnamed check"
        status = str(check.get("status") or "").upper()
        conclusion = str(check.get("conclusion") or "").upper()
        if status != "COMPLETED" or conclusion != "SUCCESS":
            errors.append(f"check {name!r} has not completed successfully")
    return errors


def run(command, cwd=REPO_DIR):
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True)


def get_newest_checks(check_runs, workflow_runs):
    """Keep the newest run of each check, and add the newest run of each workflow.

    A check is its name plus the workflow and event that made it, or plus its suite if another app made it.
    If the order is unknown (no suite, no start time, or the same start time), every run stays.
    """
    workflows = {item.get("check_suite_id"): ((item["workflow_id"], item["event"]), item["run_number"])
                 for item in workflow_runs}
    repeats = {}
    for check in check_runs:
        suite = (check.get("check_suite") or {}).get("id")
        started = check.get("started_at") if suite else None
        origin, number = workflows.get(suite, (suite, 0))
        repeats.setdefault((check.get("name"), origin), []).append((number, started or "", check))
    checks = []
    for runs in repeats.values():
        # The job of an older workflow run can start last. The job of the newest workflow run counts too.
        last, newest = max(started for _, started, _ in runs), max(run[:2] for run in runs)
        checks.extend(check for number, started, check in runs if started in ("", last) or (number, started) == newest)
    # A waiting workflow run has no check runs yet, so it has to count itself. GitHub also requires the newest
    # run of a workflow. A cancelled one has no result and counts only if there is no other.
    latest = {}
    for item in sorted(workflow_runs, key=lambda item: (item["conclusion"] != "cancelled", item["run_number"])):
        latest[item["workflow_id"], item["event"]] = {**item, "name": f"workflow {item.get('name')}"}
    return checks + list(latest.values())


def get_head_checks(repository, head_sha):
    """Read every page, and return the newest check runs and the latest legacy status per context."""
    checks = []
    runs = {"check_runs": [], "workflow_runs": []}
    # `filter=latest` compares completion times, and a repeated run that is still going has none.
    for resource, path, field in (("check-runs", f"commits/{head_sha}/check-runs?filter=all", "check_runs"),
                                  ("workflow runs", f"actions/runs?head_sha={head_sha}", "workflow_runs"),
                                  ("statuses", f"commits/{head_sha}/statuses", None)):
        result = run(["gh", "api", f"repos/{repository}/{path}", "--paginate", "--slurp"])
        if result.returncode:
            raise RuntimeError(f"could not inspect head {resource}: {result.stderr.strip()}")
        try:
            pages = json.loads(result.stdout)
            if not isinstance(pages, list) or not pages:
                raise ValueError("expected a nonempty array of response pages")
            seen_contexts = set()
            for page in pages:
                if field:
                    if not isinstance(page, dict):
                        raise ValueError(f"expected a {resource} response object")
                    records = page.get(field)
                else:
                    records = page
                if not isinstance(records, list) or any(not isinstance(item, dict) for item in records):
                    raise ValueError("expected an array of check/status objects")
                if field:
                    runs[field].extend(records)
                    continue
                # GitHub returns statuses newest first, including across pages.
                for item in records:
                    context = item.get("context")
                    if not isinstance(context, str) or not context:
                        raise ValueError("legacy status is missing its context")
                    if context in seen_contexts:
                        continue
                    seen_contexts.add(context)
                    state = str(item.get("state") or "").upper()
                    checks.append({"context": context,
                                   "status": "COMPLETED" if state == "SUCCESS" else "PENDING",
                                   "conclusion": state})
        except (ValueError, TypeError) as error:
            raise RuntimeError(f"could not decode head {resource}: {error}") from error
    try:
        return get_newest_checks(**runs) + checks
    except (AttributeError, KeyError, TypeError) as error:
        raise RuntimeError(f"could not compare head check runs: {error!r}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="GitHub owner/repository; defaults to origin")
    args = parser.parse_args(argv)

    dirty = run(["git", "status", "--porcelain", "--untracked-files=all"])
    if dirty.returncode or dirty.stdout.strip():
        print("Refusing: tracked or untracked worktree changes are present.", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="alexandria-ready-") as tmp:
        verifier = subprocess.run(
            [sys.executable, "verify_release.py", "--json-report", str(Path(tmp) / "report.json")],
            cwd=APP_DIR,
        )
        if verifier.returncode:
            print("Refusing: local release verification failed.", file=sys.stderr)
            return 1

    head = run(["git", "rev-parse", "HEAD"])
    branch = run(["git", "branch", "--show-current"])
    origin = run(["git", "remote", "get-url", "origin"])
    if head.returncode or branch.returncode or not branch.stdout.strip() or origin.returncode:
        print("Refusing: could not resolve Git state.", file=sys.stderr)
        return 1
    try:
        repository = args.repo or get_origin_repo(origin.stdout.strip())
    except ValueError as exc:
        print(f"Refusing: {exc}.", file=sys.stderr)
        return 1

    view = run([
        "gh", "pr", "view", branch.stdout.strip(), "--repo", repository, "--json",
        "url,isDraft,headRefOid,mergeable,mergeStateStatus",
    ])
    if view.returncode:
        print(f"Refusing: could not inspect pull request: {view.stderr.strip()}", file=sys.stderr)
        return 1
    pr = json.loads(view.stdout)
    try:
        pr["statusCheckRollup"] = get_head_checks(repository, pr["headRefOid"])
    except RuntimeError as error:
        print(f"Refusing: {error}.", file=sys.stderr)
        return 1
    errors = get_readiness_errors(pr, head.stdout.strip())
    if errors:
        for error in errors:
            print(f"Refusing: {error}.", file=sys.stderr)
        return 1

    ready = run(["gh", "pr", "ready", pr["url"], "--repo", repository])
    if ready.returncode:
        print(f"Could not mark pull request ready: {ready.stderr.strip()}", file=sys.stderr)
        return 1
    print(ready.stdout.strip() or f"Marked {pr['url']} ready for review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Regenerate the structural experiment-artifact audit."""
import argparse
import collections
import glob
import hashlib
import json
import math
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP = os.path.join(REPO, "app")
sys.path.insert(0, APP)
from experiments.manifest import (completeness, unanswered_arms,  # noqa: E402
                                  validate_stored_summary)
EXPERIMENT_DIR = os.path.join(REPO, "ab_test_runtime", "experiments")
DEFAULT_OUT = os.path.join(
    REPO, "ab_test_runtime", "audit", "artifact_structural_audit.json")
MAX_JSON_DEPTH = 100


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _reject_nonfinite_constant(token):
    raise ValueError(f"Non-finite JSON constant: {token}")


def _parse_finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float: {token}")
    return value


def _json_nesting_exceeds(value, max_depth=MAX_JSON_DEPTH):
    """Return whether nested dicts/lists exceed ``max_depth`` iteratively."""
    stack = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, dict):
            depth += 1
            if depth > max_depth:
                return True
            for item in current.values():
                if isinstance(item, (dict, list)):
                    stack.append((item, depth))
        elif isinstance(current, list):
            depth += 1
            if depth > max_depth:
                return True
            for item in current:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth))
    return False


def _load_json_file(path, *, max_depth=MAX_JSON_DEPTH):
    """Decode a UTF-8 JSON file with bounded container depth and finite floats."""
    with open(path, encoding="utf-8") as handle:
        try:
            doc = json.load(
                handle,
                parse_constant=_reject_nonfinite_constant,
                parse_float=_parse_finite_float,
            )
        except RecursionError as exc:
            raise ValueError(
                f"JSON nesting depth exceeds {max_depth}"
            ) from exc
    if _json_nesting_exceeds(doc, max_depth):
        raise ValueError(f"JSON nesting depth exceeds {max_depth}")
    return doc


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# What a counts-only summary may still say about the run behind its scores.
SCORE_RUN_FIELDS = ("experiment", "model", "env_tag", "host", "backend", "ctx", "parallel", "kv",
                    "seed", "dirty", "commit", "elapsed_s", "finished", "endpoint")


def _is_numbers_only(value):
    if isinstance(value, dict):
        return all(_is_numbers_only(item) for item in value.values())
    return type(value) in (int, float, bool)


def get_score_groups(doc):
    """Validate and return historical count-only score groups, or None."""
    if not isinstance(doc, dict) or "score_groups" not in doc:
        return None
    counts = doc.get("counts")
    groups = doc.get("score_groups")
    run = doc.get("run", {})
    if (not isinstance(run, dict) or not set(run) <= set(SCORE_RUN_FIELDS)
            or any(not isinstance(v, str) or len(v.split()) > 4 or len(v) > 200 for v in run.values())):
        raise ValueError("invalid run details")
    if not all(_is_numbers_only(doc.get(key, {})) for key in ("summary", "strict")):
        raise ValueError("invalid summary numbers")
    if (set(doc) - {"run", "summary", "strict"} != {"counts", "score_groups"} or not isinstance(groups, list)
            or not groups or not isinstance(counts, dict)
            or set(counts) != {"rows", "correct", "answered"}
            or any(type(v) is not int or v < 0 for v in counts.values())
            or counts["answered"] > counts["rows"]):
        raise ValueError("invalid score summary")
    seen = set()
    for group in groups:
        if (not isinstance(group, dict)
                or set(group) != {"book", "arm", "n", "correct", "accuracy_pct"}
                or any(not isinstance(group[k], str) or not group[k].strip()
                       for k in ("book", "arm"))):
            raise ValueError("invalid score group")
        key = group["book"], group["arm"]
        n, correct = group["n"], group["correct"]
        if (key in seen or type(n) is not int or n <= 0 or type(correct) is not int
                or not 0 <= correct <= n or type(group["accuracy_pct"]) not in (int, float)
                or group["accuracy_pct"] != round(correct / n * 100, 1)):
            raise ValueError("duplicate or inconsistent score group")
        seen.add(key)
    if (sum(g["n"] for g in groups) != counts["rows"]
            or sum(g["correct"] for g in groups) != counts["correct"]):
        raise ValueError("score groups disagree with totals")
    return groups


def classify_artifact(path):
    row = {"artifact": os.path.basename(path), "bytes": None, "sha256": None}
    try:
        row["bytes"] = os.path.getsize(path)
        row["sha256"] = file_sha256(path)
        doc = _load_json_file(path)
    except (OSError, ValueError, RecursionError) as exc:
        # "unknown", not null: an unreadable file is one whose completeness
        # cannot be determined, which is exactly what unknown means. A null
        # here would be a fourth state that no reader handles.
        row.update({"identity_contract": None, "seed": None, "status": None,
                    "has_rows": False, "classification": "exploratory",
                    "completeness": "unknown",
                    "reason": f"unreadable JSON: {type(exc).__name__}"})
        return row
    if not isinstance(doc, dict):
        reason = ("top-level list, no embedded identity"
                  if isinstance(doc, list)
                  else "top-level non-object, no embedded identity")
        row.update({"classification": "exploratory",
                    "completeness": "unknown",
                    "reason": reason})
        return row

    # WAS THIS RUN FINISHED? The index is where someone looks before citing a
    # number, and until now a run killed at 1129 of 1200 terms was
    # indistinguishable here from one that completed. Same question as the
    # chains and the scorers ask, one definition (Rule 15).
    row["completeness"] = completeness(doc)
    row["stored_summary_problems"] = validate_stored_summary(doc)
    # A DEAD RUN IS INDEXED, NOT REFUSED. Recorded rather than raised, because
    # an artifact whose summary follows perfectly from rows that hold no
    # predictions is a real thing that happened and belongs in the index -
    # unlike a summary that contradicts its rows, which cannot be checked at
    # all. Making these fatal blocked every regeneration over five historical
    # artifacts and would have pushed someone into deleting them.
    row["arms_that_generated_nothing"] = unanswered_arms(doc)

    provenance = doc.get("provenance")
    meta = doc.get("meta")
    # has_rows USED TO MEAN "there is a rows key of list type", which is true
    # of an EMPTY list - so an artifact recording no answers at all reported
    # has_rows=true. It now means what it says, and it looks under BOTH names
    # the artifacts in this directory use: the experiment contract calls the
    # list `rows`, the measurement scripts call it `results`, and checking only
    # one would call 1,129 measured terms "empty".
    records = doc.get("rows")
    if not isinstance(records, list):
        records = doc.get("results")
    row.update({"seed": doc.get("seed") if isinstance(doc.get("counts"), dict) else None, "status": doc.get("status"),
                "row_count": len(records) if isinstance(records, list) else None,
                "has_rows": bool(isinstance(records, list) and records)})
    groups = get_score_groups(doc)
    if groups:
        row.update({"score_group_count": len(groups), "row_count": doc["counts"]["rows"],
                    "identity_contract": "none", "classification": "exploratory",
                    "reason": "Historical counts only. Source rows are private."})
    elif isinstance(provenance, dict):
        git = _as_dict(provenance.get("git"))
        args = _as_dict(provenance.get("args"))
        raw_commit = git.get("commit")
        commit = raw_commit if isinstance(raw_commit, str) else None
        harness_sha256 = git.get("harness_sha256")
        row.update({"identity_contract": "tts_provenance",
                    "seed": provenance.get("seed", args.get("seed")),
                    # WHEN the run happened, from the same block that already
                    # supplies seed, commit and dirty. Its absence was not a
                    # design choice: "when was this measured" could only be
                    # answered by opening each artifact, and the 374 without a
                    # provenance block have no answer at all - which is worth
                    # seeing in the audit rather than discovering per file.
                    "written": provenance.get("written"),
                    "commit": commit, "dirty": git.get("dirty")})
        if (commit and isinstance(harness_sha256, str)
                and len(harness_sha256) == 64):
            row.update({"classification": "supported_structure",
                        "reason": "embedded provenance and identifiable harness"})
        else:
            row.update({"classification": "exploratory",
                        "reason": "embedded provenance is incomplete"})
    elif isinstance(meta, dict):
        git = _as_dict(meta.get("git"))
        raw_commit = git.get("commit")
        commit = raw_commit if isinstance(raw_commit, str) else None
        row.update({"identity_contract": "experiment_meta",
                    "seed": meta.get("seed"), "commit": commit,
                    # Same field, other contract: experiment metadata calls it
                    # `written` too, so both paths report it identically.
                    "written": meta.get("written"),
                    "dirty": git.get("dirty")})
        if commit:
            row.update({"classification": "provisional",
                        "reason": "older metadata contract; semantic/manual review required"})
        else:
            row.update({"classification": "exploratory",
                        "reason": "metadata present without commit identity"})
    else:
        row.update({"identity_contract": "none",
                    "classification": "exploratory",
                    "reason": "no embedded provenance or experiment metadata"})

    return row


def tracked_state(path, repo=None):
    """-> "tracked" | "untracked" | "unknown". The one place that answers this.

    `repo` is which repository to ask, and callers in other modules must pass
    their own: audit_legacy_attribution resolves gold paths against ITS REPO,
    which tests patch. Silently asking this module's repo instead answered a
    question nobody had asked, and reported a temp-dir fixture as untracked.

    Any checked-in index that consults an untracked input encodes local state
    and disagrees with CI the moment it is regenerated - which is how both
    index gates broke on PR #340, in two different files, for the same reason
    (Rule 15).

    "UNKNOWN IS A THIRD ANSWER" and must not be spelled "untracked", the same
    distinction gpu_job.sh's tree_state makes for the same reason. A temp
    directory, a source export or a container without git cannot answer the
    question, and collapsing that into "untracked" would make an audit run
    outside a repository silently ignore every gold fixture it was handed -
    reporting nothing wrong while checking nothing at all.
    """
    try:
        result = subprocess.run(["git", "ls-files", "--error-unmatch", "--", path],
                                cwd=repo or REPO, capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if result.returncode == 0:
        return "tracked"
    stderr = result.stderr.decode("utf-8", "replace").lower()
    # git distinguishes these itself: "did not match any file(s) known to git"
    # is an answer; "not a git repository" is a refusal to answer.
    if "not a git repository" in stderr or "outside repository" in stderr:
        return "unknown"
    return "untracked"


def indexable_artifacts(experiment_dir=EXPERIMENT_DIR):
    """Artifact paths that belong in a CHECKED-IN index: the tracked ones.

    A committed index is a claim about what evidence exists for everyone. An
    artifact sitting untracked on one machine is precisely the evidence nobody
    else can see, so indexing it makes the index unreproducible: CI checks out
    the committed files, regenerates, and disagrees. That is not hypothetical -
    it failed PR #340 with six local artifacts in the index, and it would have
    failed again after every run of the overnight queue.

    The same separation DVC makes structurally: a stage declares `deps`
    (inputs, the script included) and `outs`, and dvc.lock hashes the two
    separately, so a rewritten output can never be mistaken for a changed
    input. We have no dvc.lock, so "is it in the repository" stands in for
    "can anyone but this machine see it" - which is the question a committed
    index is actually asking.

    If Git cannot establish the tracked set, refuse to regenerate. Treating
    unknown membership as tracked would publish machine-local evidence into
    the checked-in index, including during a transient Git failure.
    """
    on_disk = sorted(glob.glob(os.path.join(experiment_dir, "*.json")))
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--", experiment_dir],
            cwd=REPO, capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("Cannot determine tracked artifact membership: Git failed") from error
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(
            f"Cannot determine tracked artifact membership: Git exited {result.returncode}: {detail}")
    tracked = {os.path.basename(name)
               for name in result.stdout.decode("utf-8").split("\0") if name}
    keep = [p for p in on_disk if os.path.basename(p) in tracked]
    skipped = [os.path.basename(p) for p in on_disk
               if os.path.basename(p) not in tracked]
    return keep, skipped


def build_audit(experiment_dir=EXPERIMENT_DIR):
    paths, _ = indexable_artifacts(experiment_dir)
    artifacts = [classify_artifact(path) for path in paths]
    inconsistent = [row for row in artifacts
                    if row.get("stored_summary_problems")]
    if inconsistent:
        details = "; ".join(
            f"{row['artifact']}: {', '.join(row['stored_summary_problems'])}"
            for row in inconsistent[:5])
        raise ValueError(
            f"{len(inconsistent)} artifact(s) have summaries inconsistent "
            f"with their rows: {details}")
    dead = {row["artifact"]: row["arms_that_generated_nothing"]
            for row in artifacts if row.get("arms_that_generated_nothing")}
    summary = dict(collections.Counter(
        row["classification"] for row in artifacts))
    summary["artifacts_that_generated_nothing"] = len(dead)
    return {
        "scope": "structural audit only; classifications do not validate scientific conclusions",
        "summary": summary, "artifacts": artifacts}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    audit = build_audit()
    _, untracked = indexable_artifacts()
    if untracked:
        # Reported, never indexed. Silence here would mean an artifact could
        # be produced, cited in conversation, and never noticed as missing
        # from the record.
        print(f"note: {len(untracked)} artifact(s) on disk are untracked and "
              f"therefore not indexed; commit them to have them counted:",
              file=sys.stderr)
        for name in untracked[:10]:
            print(f"  {name}", file=sys.stderr)
    if args.check:
        try:
            current = _load_json_file(args.out)
        except (OSError, ValueError, RecursionError) as exc:
            raise SystemExit(f"structural audit is unreadable: {exc}") from exc
        if current != audit:
            raise SystemExit("structural audit is stale; regenerate it")
        print(f"structural audit is current ({len(audit['artifacts'])} artifacts)")
        return
    from utils import atomic_json_write
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    atomic_json_write(audit, args.out, newline="\n", allow_nonatomic_fallback=False)
    print(f"wrote {len(audit['artifacts'])} artifacts to {args.out}")


if __name__ == "__main__":
    main()

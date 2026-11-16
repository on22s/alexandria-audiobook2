"""What is each goal's evidence actually worth? Read from the audit, per goal.

WHY. The structural audit classifies all 480 artifacts and nobody reads it. It
reports that only 108 carry embedded provenance and an identifiable harness;
198 carry no provenance or metadata at all; 202 cannot even say whether the
tree was dirty when they were written. RESULTS_INDEX.md states the consequence
in its own header - "the numbers are inspectable but the run is not
reproducible from its recorded commit" - and draws the distinction that
matters, between INSPECTABLE and CITABLE.

None of that reaches the place the numbers are actually quoted. GOALS.md names
artifacts and reports figures; the audit knows what those artifacts are worth;
the two have never been put side by side. So a goal can read as settled while
resting on a file that cannot say what produced it, and nothing says so.

This joins them. For every goal that names an artifact, it reports the
classification the audit already assigned, and flags the goals whose evidence
is weakest.

WHAT IT DOES NOT DO. Judge whether a conclusion is right. The audit's own scope
line is explicit - "structural audit only; classifications do not validate
scientific conclusions" - and this inherits that limit exactly. A goal resting
entirely on `supported_structure` artifacts can still be wrong; one resting on
`exploratory` ones can still be right. What this measures is whether the
evidence could be checked by someone else, which is a different question and
the one nobody was asking.

A GOAL NAMING NO ARTIFACT IS NOT SCORED, and that is itself reported: goal 2.7
quotes figures (0.404 -> 0.503) without naming the file they come from, so a
filename join cannot see it. Those are listed separately rather than counted as
having no evidence.
"""
import argparse
import collections
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'app'))

# Weakest first, so a goal's worst evidence is what gets reported.
RANK = ["exploratory", "provisional", "supported_structure",
        "supported_measurement"]


def _provenance_error(value):
    if isinstance(value, dict):
        return "error" in value or any(_provenance_error(v)
                                       for v in value.values())
    if isinstance(value, list):
        return any(_provenance_error(v) for v in value)
    return False


def _same_except_write_time(existing, document):
    """Keep an identical audit's verified clean origin across ref-only changes."""
    if not isinstance(existing, dict) or not isinstance(document, dict):
        return False
    old = existing.get("provenance")
    new = document.get("provenance")
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    if _provenance_error(old) or _provenance_error(new):
        return False
    old_body = {k: v for k, v in existing.items() if k != "provenance"}
    new_body = {k: v for k, v in document.items() if k != "provenance"}
    if old_body != new_body:
        return False
    old_stable = {k: v for k, v in old.items() if k != "written"}
    new_stable = {k: v for k, v in new.items() if k != "written"}
    if old_stable == new_stable:
        return True
    old_git, new_git = old.get("git"), new.get("git")
    if not isinstance(old_git, dict) or not isinstance(new_git, dict):
        return False
    if old_git.get("dirty") is not False or new_git.get("dirty") is not False:
        return False
    ignored = {"commit", "branch"}
    has_proofs = "harness_commit_proof" in old_git and "harness_commit_proof" in new_git
    if has_proofs:
        ignored.add("harness_commit_proof")
    old_stable["git"] = {k: v for k, v in old_git.items() if k not in ignored}
    new_stable["git"] = {k: v for k, v in new_git.items() if k not in ignored}
    if old_stable != new_stable:
        return False
    from experiments.provenance import check_harness_provenance
    return all(check_harness_provenance(value)[0] == "verified"
               for value in ((old, new) if has_proofs else (old,)))


def load_audit(path):
    """-> {artifact basename: (classification, dirty, commit)}"""
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    return {row["artifact"]: (row.get("classification"), row.get("dirty"),
                              row.get("commit"))
            for row in document.get("artifacts", [])}


def parse_goals(path):
    """-> [(number, title, [artifact names cited])] in file order."""
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    goals, current = [], None
    for line in lines:
        heading = re.match(r"^### (\d+\.\d+)\s+(.*)", line)
        if heading:
            current = {"number": heading.group(1), "title": heading.group(2),
                       "cited": []}
            goals.append(current)
            continue
        if current is None:
            continue
        # HYPHENS COUNT. The first pattern was [a-z0-9_]+, which cannot see
        # any artifact whose name carries a model or endpoint - and that is
        # most of them: pdnc_evidence__pilot__local-llamacpp.json,
        # closed_set__local_series_0103__mistralai__magistral-small__local-llamacpp.json.
        # Citations were added to goal 1.3 on 2026-08-18 and the audit went on
        # reporting "cites none", which reads as missing evidence rather than
        # as a scanner that cannot spell.
        current["cited"] += re.findall(r"`([A-Za-z0-9_.-]+\.json)`", line)
    for goal in goals:
        goal["cited"] = sorted(set(goal["cited"]))
    return goals


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--goals", default=os.path.join(REPO, "GOALS.md"))
    ap.add_argument("--audit", default=os.path.join(
        REPO, "ab_test_runtime", "audit", "artifact_structural_audit.json"))
    ap.add_argument("--out", default=os.path.join(
        # audit/, NOT experiments/. This file is an INDEX of the experiments,
        # and writing it into the directory being indexed made the structural
        # audit stale the instant refresh_indexes finished: step 1 indexed
        # experiments/, step 4 then added a tracked file to experiments/, so
        # `--check` failed on a tree nobody had touched. An index must not be
        # an input to itself.
        REPO, "ab_test_runtime", "audit", "goal_evidence_audit.json"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    audit = load_audit(args.audit)
    goals = parse_goals(args.goals)
    if not goals:
        raise SystemExit("no goals found; refusing to report an empty audit")
    if not audit:
        raise SystemExit("structural audit contains no artifacts; nothing was checked")

    rows, unscored = [], []
    for goal in goals:
        if not goal["cited"]:
            unscored.append(goal)
            continue
        found = [(name,) + audit[name] for name in goal["cited"] if name in audit]
        # A goal may name a fixture, a config or the lexicon rather than an
        # experiment artifact - goal 5.2 cites pronunciation.json, which is the
        # thing being built, not evidence about it. Those are not "missing from
        # the audit", they were never in its scope, and calling them missing
        # would manufacture a problem.
        missing = [name for name in goal["cited"]
                   if name not in audit
                   and os.path.exists(os.path.join(
                       REPO, "ab_test_runtime", "experiments", name))]
        out_of_scope = [name for name in goal["cited"]
                        if name not in audit
                        and not os.path.exists(os.path.join(
                            REPO, "ab_test_runtime", "experiments", name))]
        classes = [c for _, c, _, _ in found if c]
        worst = min(classes, key=lambda c: RANK.index(c)
                    if c in RANK else -1) if classes else None
        rows.append({
            "goal": goal["number"], "title": goal["title"],
            "cited": len(goal["cited"]),
            "not_in_audit": missing,
            "not_experiment_artifacts": out_of_scope,
            "weakest_evidence": worst,
            "classifications": dict(collections.Counter(classes)),
            "dirty_artifacts": sum(1 for _, _, d, _ in found if d is True),
            "unknown_source_state": sum(1 for _, _, d, _ in found if d is None),
            "no_commit": sum(1 for _, _, _, c in found if not c),
            "artifacts": [{"name": n, "classification": c, "dirty": d,
                           "commit": (c2 or "")[:8]} for n, c, d, c2 in found],
        })

    document = {
        "note": "structural only; inherits the audit's scope - classifications "
                "do not validate scientific conclusions. Measures whether a "
                "goal's evidence could be checked by someone else.",
        "goals_scored": len(rows),
        "goals_citing_no_artifact": [g["number"] for g in unscored],
        "rows": rows,
    }
    try:
        from experiments.provenance import provenance
        document["provenance"] = provenance(__file__, args)
    except Exception as exc:                                    # noqa: BLE001
        document["provenance"] = {"error": str(exc)[:120]}
    if args.check:
        try:
            with open(args.out, encoding="utf-8") as handle:
                current = json.load(handle)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"goal evidence audit is unreadable: {exc}") from exc
        from experiments.provenance import check_harness_provenance
        status, detail = check_harness_provenance(
            current.get("provenance"), require_current=True)
        if status != "verified":
            raise SystemExit(
                f"goal evidence audit stored provenance is provenance-{status}: "
                f"{detail}; regenerate it")
        # Provenance describes the regeneration, not the indexed data.
        current.pop("provenance", None)
        document.pop("provenance", None)
        if current != document:
            raise SystemExit("goal evidence audit is stale; regenerate it")
        print(f"goal evidence audit is current ({len(rows)} goals)")
        return 0

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    try:
        with open(args.out, encoding="utf-8") as handle:
            existing = json.load(handle)
    except (OSError, ValueError):
        existing = None
    kept = _same_except_write_time(existing, document)
    if not kept:
        with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(document, handle, indent=1, ensure_ascii=False)

    order = {c: i for i, c in enumerate(RANK)}
    rows.sort(key=lambda r: (order.get(r["weakest_evidence"], -1), r["goal"]))
    print(f"{len(rows)} goals cite an artifact; "
          f"{len(unscored)} cite none\n")
    print(f"  {'goal':6}{'weakest':22}{'cited':>6}{'dirty':>7}{'unknown':>8}"
          f"{'no commit':>11}  title")
    for r in rows:
        print(f"  {r['goal']:6}{str(r['weakest_evidence']):22}{r['cited']:>6}"
              f"{r['dirty_artifacts']:>7}{r['unknown_source_state']:>8}"
              f"{r['no_commit']:>11}  {r['title'][:38]}")
    if unscored:
        print(f"\n  cite no artifact by name (a filename join cannot see their "
              f"evidence): {', '.join(g['number'] for g in unscored)}")
    print(f"\n{'kept' if kept else 'wrote'} {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Build a counts-only ledger for scores changed by a gold alias correction.

Historical artifacts remain immutable in their local copies, while tracked
repository files retain counts only under Rule 27. This reads the tracked
counts-only summaries, validates each one against the matching local private
rows under ``--source-root``, recomputes correctness using the supplied gold
alias groups, and writes a fresh ledger containing relative paths, numbered
arms, and counts only.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import sys

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(APP)
sys.path.insert(0, APP)
from experiments.private_data_guard import (  # noqa: E402
    ensure_private_output_path,
    require_private_json,
)
from experiments.provenance import provenance  # noqa: E402
from experiments.scoring import alias_groups, same_speaker  # noqa: E402
from utils import atomic_json_write  # noqa: E402

FRESH_LEDGER_SCOPE = (
    "built partly from local inputs not in the repository; "
    "tracked relative paths and counts only"
)


def tracked_json_paths(repo: str | Path) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "ab_test_runtime/*.json", "ab_test_runtime/**/*.json"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    return [os.path.join(str(repo), p.decode()) for p in result.stdout.split(b"\0") if p]


def rescore_document(
    path: str | Path,
    groups: list[set[str]],
    expected_name: str,
    *,
    counts: dict[str, int] | None = None,
) -> dict | None:
    document = require_private_json(
        path,
        require_list_key="rows",
        label="private alias-rescore rows",
    )
    rows = document["rows"]
    if counts is not None:
        actual_rows = len(rows)
        actual_correct = sum(bool(row.get("correct")) for row in rows if isinstance(row, dict))
        actual_answered = sum(
            1
            for row in rows
            if isinstance(row, dict)
            and row.get("predicted") is not None
            and str(row["predicted"]).strip()
        )
        if (
            actual_rows != counts["rows"]
            or actual_correct != counts["correct"]
            or actual_answered != counts["answered"]
        ):
            raise ValueError(
                f"Private rows in {path} do not match the published counts "
                f"(expected {counts}, got rows={actual_rows}, correct={actual_correct}, answered={actual_answered})"
            )
    by_arm = collections.defaultdict(
        lambda: {"rows": 0, "old_correct": 0, "new_correct": 0, "changed": 0}
    )
    changed = 0
    for row in rows:
        if not isinstance(row, dict) or row.get("expected") != expected_name:
            continue
        arm = str(row.get("arm") or "<missing>")
        now = bool(row.get("predicted")) and same_speaker(
            row.get("expected"), row.get("predicted"), groups
        )
        values = by_arm[arm]
        values["rows"] += 1
        values["old_correct"] += bool(row.get("correct"))
        values["new_correct"] += now
        if now != bool(row.get("correct")):
            values["changed"] += 1
            changed += 1
    if not changed:
        return None
    return {"changed_row_evaluations": changed, "arms": dict(sorted(by_arm.items()))}


def build(
    repo: str | Path,
    fixture_path: str | Path,
    expected_name: str,
    source_root: str | Path,
) -> dict:
    fixture = require_private_json(fixture_path, label="alias-rescore gold fixture")
    groups = alias_groups(fixture)
    if not any(expected_name in group for group in groups):
        raise ValueError("The correction must name a declared alias in the supplied fixture")
    artifacts = []
    source_base = Path(source_root)
    for path in tracked_json_paths(repo):
        try:
            with open(path, encoding="utf-8") as handle:
                summary = json.load(handle)
        except (OSError, ValueError):
            continue
        counts = summary.get("counts") if isinstance(summary, dict) else None
        if not isinstance(counts, dict) or not {"rows", "correct", "answered"} <= counts.keys():
            continue
        relative = os.path.relpath(path, repo).replace(os.sep, "/")
        private_path = source_base / relative
        result = rescore_document(
            private_path,
            groups,
            expected_name,
            counts=counts,
        )
        if result:
            artifacts.append(
                {
                    "artifact": relative,
                    "changed_row_evaluations": result["changed_row_evaluations"],
                    "arms": {
                        f"arm_{i}": values
                        for i, values in enumerate(result["arms"].values(), 1)
                    },
                }
            )
    artifacts.sort(key=lambda row: row["artifact"])
    return {
        "scope": FRESH_LEDGER_SCOPE,
        "artifacts_changed": len(artifacts),
        "row_evaluations_changed": sum(r["changed_row_evaluations"] for r in artifacts),
        "artifacts": artifacts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--fixture",
        required=True,
        help="local gold fixture carrying the alias groups (kept outside Git)",
    )
    parser.add_argument(
        "--expected-name",
        required=True,
        help="expected speaker label to rescore against the alias groups",
    )
    parser.add_argument(
        "--source-root",
        required=True,
        help="local directory mirroring the original private JSON rows",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(
            REPO, "ab_test_runtime", "audit", "alias_correction_rescore_current.json"
        ),
    )
    parser.add_argument(
        "--receipt",
        default=None,
        help="optional private receipt path outside tracked repository files",
    )
    args = parser.parse_args(argv)
    if args.receipt is not None:
        ensure_private_output_path(args.receipt, repo=REPO)
    result = build(REPO, args.fixture, args.expected_name, args.source_root)
    atomic_json_write(result, args.out)
    if args.receipt is not None:
        receipt = {
            "ledger_out": os.path.relpath(args.out, REPO).replace(os.sep, "/"),
            "artifacts_changed": result["artifacts_changed"],
            "row_evaluations_changed": result["row_evaluations_changed"],
            "provenance": provenance(__file__, args),
        }
        atomic_json_write(receipt, args.receipt)
    print(
        f"{result['artifacts_changed']} artifacts; "
        f"{result['row_evaluations_changed']} row evaluations changed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

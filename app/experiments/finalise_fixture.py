"""Convert a filled labelling bundle into a private gold fixture.

Separate from `make_fixture` so that sampling and conversion cannot share a
random seed by accident, and so re-running the sampler can never overwrite
labels that have already been done by hand.

Refuses to write a fixture with blank labels, refuses to overwrite a damaged
existing private fixture, and refuses to write raw rows to any Git-tracked or
non-ignored repository path (Rule 27).
"""
from __future__ import annotations

import collections
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from experiments.private_data_guard import (  # noqa: E402
    ensure_private_output_path,
    get_private_output_path,
    require_private_json,
)
from utils import atomic_json_write  # noqa: E402


def get_default_bundle_path(book: str, *, repo: Path = REPO) -> Path:
    return Path(repo) / "ab_test_runtime" / "fixtures_draft" / f"labelling_bundle__{book}.json"


def get_default_output_path(book: str, *, repo: Path = REPO) -> Path:
    return get_private_output_path(f"fixtures/attribution_gold_{book}_provisional.json", repo=repo)


def finalise(
    book: str,
    bundle_path: str | Path,
    out_path: str | Path,
    *,
    judge: str = "frontier-model (single judge, provisional)",
    repo: Path = REPO,
) -> dict:
    """Convert *bundle_path* into a private gold fixture at *out_path*."""
    target = ensure_private_output_path(out_path, repo=repo)
    bundle = require_private_json(
        bundle_path,
        require_list_key="entries",
        label="labelling bundle",
    )
    blank = [e["id"] for e in bundle["entries"] if not (e.get("expected_speaker") or "").strip()]
    if blank:
        raise SystemExit(
            f"{len(blank)} of {len(bundle['entries'])} entries are unlabelled, "
            f"first is {blank[0]}. Fill them or drop them from the bundle; a fixture "
            "with blanks scores every run against nothing."
        )

    segmenter_errors = [
        e for e in bundle["entries"]
        if (e.get("expected_speaker") or "").upper() == "NOT_DIALOGUE"
    ]
    entries = []
    for n, e in enumerate([x for x in bundle["entries"] if x not in segmenter_errors], 1):
        entries.append(
            {
                "id": e["id"],
                "book": book,
                "entry_index": n,
                "line": e["line"],
                "expected_speaker": e["expected_speaker"].strip().upper(),
                "judged_by": judge,
                "reasoning": (e.get("note") or "").strip() or None,
            }
        )

    fixture = {
        "description": (
            f"Hand-labelled attribution gold for {book}. Sampled uniformly from "
            "spoken, non-deterministic, textually unique segments; labelled "
            "without seeing any model output, so it can be used to measure "
            "model accuracy."
        ),
        "book": book,
        "source_run": bundle.get("source_run"),
        "sampling": {
            "seed": bundle.get("seed"),
            "count": len(entries),
            "context_segments": bundle.get("context_segments"),
        },
        "entries": entries,
        "aliases": bundle.get("aliases", []),
        "provisional": True,
    }

    if target.exists():
        try:
            previous = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Refusing to overwrite unreadable existing private fixture {target}: {exc}"
            ) from exc
        if not isinstance(previous, dict):
            raise ValueError(
                f"Refusing to overwrite malformed existing private fixture {target}"
            )
        for key, value in previous.items():
            if key in ("entries", "sampling", "description", "book", "judged_by"):
                continue
            if key == "aliases":
                groups = [set(g) for g in (fixture.get("aliases") or [])]
                for group in value or []:
                    members = set(group)
                    for existing in groups:
                        if existing & members:
                            existing |= members
                            break
                    else:
                        groups.append(members)
                fixture["aliases"] = [sorted(g) for g in groups]
                continue
            fixture.setdefault(key, value)

    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(fixture, str(target))

    counts = collections.Counter(x["expected_speaker"] for x in entries)
    if segmenter_errors:
        print(
            f"dropped {len(segmenter_errors)}/{len(bundle['entries'])} rows marked "
            f"NOT_DIALOGUE = {len(segmenter_errors) / len(bundle['entries']) * 100:.1f}% "
            "segmenter error rate on spoken segments"
        )
    print(f"wrote {target}: {len(entries)} entries, {len(counts)} distinct speakers")
    return fixture


def main() -> int:
    book = os.environ.get("EXPERIMENT_BOOK", "seriesd3")
    judge = os.environ.get("EXPERIMENT_JUDGE", "frontier-model (single judge, provisional)")
    bundle = os.environ.get("EXPERIMENT_BUNDLE", str(get_default_bundle_path(book)))
    out = os.environ.get("EXPERIMENT_OUT", str(get_default_output_path(book)))
    finalise(book, bundle, out, judge=judge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

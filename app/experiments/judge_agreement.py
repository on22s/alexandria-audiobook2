"""Compare two independent judge passes and emit the rows they disagree on.

An automated regex over adjacent speech tags cannot separate speaker mentions
from addressee mentions, so a second independent judge pass is needed to
estimate fixture agreement and build an adjudication queue.

WHAT THIS REPORTS

  agreement       on rows where both judges named someone, after alias
                  expansion
  category splits where one judge said NOT_DIALOGUE / UNNAMED / UNKNOWN and
                  the other named a speaker
  the queue       every disagreeing row, with both answers and stated reasons

Agreement uses ``scoring.same_speaker`` and the private fixture's alias groups
from the same private path ``finalise_fixture.py`` writes to. Raw private
disagreements are written only to a gitignored or external output path.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from experiments.finalise_fixture import get_default_output_path as get_private_fixture_path  # noqa: E402
from experiments.private_data_guard import (  # noqa: E402
    PrivateInputUnavailableError,
    ensure_private_output_path,
    get_private_output_path,
    require_private_json,
)
from experiments.scoring import alias_groups, same_speaker  # noqa: E402
from experiments.stats import clopper_pearson  # noqa: E402
from utils import atomic_json_write  # noqa: E402

J = str(REPO / "ab_test_runtime" / "judgements") + os.sep
BOOKS = {
    "seriesb03": "attribution_gold_seriesb03_provisional.json",
    "setcx18": "attribution_gold_setcx18_provisional.json",
    "seriesa16": "attribution_gold_seriesa16_provisional.json",
    "seriesd3": "attribution_gold_seriesd3_provisional.json",
}
SPECIAL = {"NOT_DIALOGUE", "UNNAMED", "UNKNOWN"}
A_SUFFIX = os.environ.get("EXPERIMENT_A", "_wide")
B_SUFFIX = os.environ.get("EXPERIMENT_B", "_openai")
OUT = os.environ.get(
    "EXPERIMENT_OUT",
    str(get_private_output_path("judgements/disagreements.json", repo=REPO)),
)


def parse(path: str | Path) -> list[dict]:
    raw = require_private_json(path, label=f"judge reply {Path(path).name}")
    if isinstance(raw, dict):
        raw = next((v for v in raw.values() if isinstance(v, list)), None)
        if raw is None:
            raise PrivateInputUnavailableError(
                f"Private judge reply {path} does not contain a list of judgements."
            )
    if not isinstance(raw, list):
        raise PrivateInputUnavailableError(
            f"Private judge reply {path} must be a JSON list or object containing a list."
        )
    return [
        {**x, "speaker": x.get("speaker") or x.get("ANSWER")}
        for x in raw
        if isinstance(x, dict) and "id" in x
    ]


def load(book: str, suffix: str, *, judgements_dir: str | Path = J) -> dict[str, dict]:
    out: dict[str, dict] = {}
    pattern = os.path.join(str(judgements_dir), f"{book}{suffix}", "reply_*.json")
    for path in sorted(glob.glob(pattern)):
        for item in parse(path):
            speaker = (item.get("speaker") or "").strip().upper()
            if speaker:
                out[item["id"]] = {
                    "speaker": speaker,
                    "why": (item.get("reasoning") or "").strip(),
                }
    return out


def resolve_fixture_path(
    book: str,
    *,
    repo: Path = REPO,
    fixture_path: str | Path | None = None,
) -> Path:
    """Resolve the active private fixture produced by ``finalise_fixture``."""
    if fixture_path is not None:
        return Path(fixture_path)
    return get_private_fixture_path(book, repo=repo)


def compare(
    book: str,
    goldfile: str | None = None,
    *,
    judgements_dir: str | Path = J,
    fixture_path: str | Path | None = None,
    a_suffix: str = A_SUFFIX,
    b_suffix: str = B_SUFFIX,
    repo: Path = REPO,
) -> dict | None:
    a = load(book, a_suffix, judgements_dir=judgements_dir)
    b = load(book, b_suffix, judgements_dir=judgements_dir)
    if not b:
        return None
    resolved_fixture = resolve_fixture_path(book, repo=repo, fixture_path=fixture_path)
    fixture_doc = require_private_json(
        resolved_fixture,
        reject_synthetic=True,
        label=f"private fixture for {book}",
    )
    groups = alias_groups(fixture_doc)
    shared = sorted(set(a) & set(b))
    named = [
        i for i in shared
        if a[i]["speaker"] not in SPECIAL and b[i]["speaker"] not in SPECIAL
    ]
    agree = [i for i in named if same_speaker(a[i]["speaker"], b[i]["speaker"], groups)]
    category = [
        i for i in shared
        if (a[i]["speaker"] in SPECIAL) != (b[i]["speaker"] in SPECIAL)
    ]
    both_special = [
        i for i in shared
        if a[i]["speaker"] in SPECIAL
        and b[i]["speaker"] in SPECIAL
        and a[i]["speaker"] != b[i]["speaker"]
    ]
    rows = []
    for i in shared:
        if i in agree or a[i]["speaker"] == b[i]["speaker"]:
            continue
        rows.append(
            {
                "id": i,
                "book": book,
                "a": a[i]["speaker"],
                "a_why": a[i]["why"],
                "b": b[i]["speaker"],
                "b_why": b[i]["why"],
                "kind": (
                    "category"
                    if i in category
                    else "both-special"
                    if i in both_special
                    else "name"
                ),
            }
        )
    lo, hi = clopper_pearson(len(agree), max(len(named), 1))
    return {
        "book": book,
        "shared": len(shared),
        "named": len(named),
        "agree": len(agree),
        "lo": lo,
        "hi": hi,
        "category": len(category),
        "both_special": len(both_special),
        "rows": rows,
    }


def main() -> int:
    target = ensure_private_output_path(OUT, repo=REPO)
    print(f"comparing {A_SUFFIX.lstrip('_')} against {B_SUFFIX.lstrip('_')}\n")
    print(
        f"  {'book':18}{'shared':>8}{'both named':>12}{'agree':>16}"
        f"{'category':>10}{'queue':>7}"
    )
    everything = []
    for book, goldfile in BOOKS.items():
        r = compare(book, goldfile)
        if r is None:
            continue
        pct = r["agree"] / max(r["named"], 1) * 100
        print(
            f"  {book:18}{r['shared']:8d}{r['named']:12d}"
            f"{r['agree']:6d} ({pct:4.1f}%){r['category']:10d}{len(r['rows']):7d}"
        )
        everything.extend(r["rows"])
    if not everything:
        raise PrivateInputUnavailableError(
            "No local private judgement replies were available to compare."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write({"rows": everything}, str(target))
    print(f"\nwrote {len(everything)} disagreements to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

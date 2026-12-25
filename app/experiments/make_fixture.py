"""Sample lines from an unlabelled book and build a private hand-labelling bundle.

No model guesses are shown to the labeller. The bundle carries the surrounding
passage, target line, and roster only, and is written exclusively to a
gitignored or external private path (Rule 27).
"""
from __future__ import annotations

import collections
import json
import os
from pathlib import Path
import random
import re
import sys

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from experiments.private_data_guard import (  # noqa: E402
    ensure_private_output_path,
    get_private_output_path,
    require_private_file,
    require_private_json,
)
from utils import atomic_json_write  # noqa: E402


def norm(t: str | None) -> str:
    return re.sub(r"\W+", "", t or "").lower()


def build_bundle(
    book: str,
    *,
    checkpoint_path: str | Path,
    source_path: str | Path,
    out_path: str | Path,
    count: int = 120,
    seed: int = 20260728,
    context: int = 12,
    from_gold: str | Path | None = None,
    repo: Path = REPO,
) -> dict:
    """Sample lines from local checkpoint/source and write a private bundle."""
    target = ensure_private_output_path(out_path, repo=repo)
    require_private_file(checkpoint_path, label="three-pass checkpoint")
    require_private_file(source_path, label="source book text")

    from generation_checkpoint_deltas import load_generation_delta_checkpoint
    from three_pass_generate import build_roster, get_deterministic_named_entry

    cp = load_generation_delta_checkpoint(str(checkpoint_path))
    seg = cp["segmented"]
    src = Path(source_path).read_text(encoding="utf-8")
    roster = sorted(
        {r.upper() for r in build_roster([e for e in (cp.get("named") or []) if e], src)}
    )

    occurrences = collections.Counter(norm(e.get("text")) for e in seg)
    eligible = [
        i
        for i, e in enumerate(seg)
        if e.get("type") != "NARRATOR"
        and get_deterministic_named_entry(e) is None
        and occurrences[norm(e.get("text"))] == 1
        and (e.get("text") or "").strip()
    ]

    if from_gold:
        prior = require_private_json(from_gold, require_list_key="entries", label="prior gold fixture")
        index_of = {norm(e.get("text")): i for i, e in enumerate(seg)}
        picked, ids, unlocatable = [], {}, 0
        for entry in prior["entries"]:
            key = norm(entry.get("line"))
            if occurrences[key] != 1 or key not in index_of:
                unlocatable += 1
                continue
            position = index_of[key]
            picked.append(position)
            ids[position] = entry["id"]
        picked.sort()
        inherited_aliases = prior.get("aliases", [])
        print(
            f"{book}: re-judging {len(picked)} lines from "
            f"{os.path.basename(str(from_gold))} ({unlocatable} skipped), roster {len(roster)}"
        )
    else:
        inherited_aliases = []
        rng = random.Random(seed)
        picked = sorted(rng.sample(eligible, min(count, len(eligible))))
        ids = {i: f"{book}-{i:05d}" for i in picked}
        print(f"{book}: {len(eligible)} eligible lines, sampling {len(picked)}, roster {len(roster)}")

    def passage(index: int, width: int) -> list[dict]:
        return [
            {"type": seg[j].get("type"), "text": seg[j].get("text"), "target": j == index}
            for j in range(max(0, index - width), min(len(seg), index + 1 + width))
        ]

    bundle = {
        "book": book,
        "seed": seed,
        "context_segments": context,
        "roster": roster,
        "instructions": (
            "For each item, read the passage and say who speaks the highlighted line. "
            "Use a name from the roster where one fits, UNKNOWN when genuinely "
            "underdetermined, and NOT_DIALOGUE when the segment is not spoken."
        ),
        "relabel_of": os.path.basename(str(from_gold)) if from_gold else None,
        "aliases": inherited_aliases,
        "entries": [
            {
                "id": ids[i],
                "segment_index": i,
                "line": seg[i].get("text"),
                "passage": passage(i, context),
                "expected_speaker": "",
            }
            for i in picked
        ],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(bundle, str(target))
    print(f"wrote {target}")
    return bundle


def main() -> int:
    matrix_dir = Path(
        os.environ.get(
            "EXPERIMENT_MATRIX_DIR",
            str(REPO / "ab_test_runtime" / "results" / "matrix_20260725-115148"),
        )
    )
    input_run = os.environ.get("EXPERIMENT_INPUT_RUN", "qwen3.5-9b-uncensored-hauhaucs-aggressive")
    book = os.environ.get("EXPERIMENT_BOOK", "seriesd3")
    count = int(os.environ.get("EXPERIMENT_COUNT", "120"))
    from_gold = os.environ.get("EXPERIMENT_FROM_GOLD", "") or None
    seed = int(os.environ.get("EXPERIMENT_SEED", "20260728"))
    context = int(os.environ.get("EXPERIMENT_CONTEXT", "12"))
    out = os.environ.get(
        "EXPERIMENT_OUT",
        str(Path(REPO) / "ab_test_runtime" / "fixtures_draft" / f"labelling_bundle__{book}.json"),
    )
    checkpoint_path = matrix_dir / input_run / book / "result.json.threepass_checkpoint.json"
    source_path = matrix_dir / "inputs" / f"{book}.txt"
    build_bundle(
        book,
        checkpoint_path=checkpoint_path,
        source_path=source_path,
        out_path=out,
        count=count,
        seed=seed,
        context=context,
        from_gold=from_gold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

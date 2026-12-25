"""Check whether per-line age tracks a time-skip timeline across chapters.

The timeline maps chapter numbers to expected age bands and verifies:
  1. The protagonist's modal age_group per chapter stays within one band of the
     timeline in >= 80% of spoken chapters.
  2. The settled Voices summary grows older with no reversal of 2+ bands.
  3. No character with >= 10 lines reverses by 2+ bands more than once.
  4. Post-prologue protagonist lines labelled adult or older are reported.

Supply protagonist names via ``--protagonist`` (or ``protagonist=...`` in
``score_run``); private book names stay outside the repository (Rule 27).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from experiments.private_data_guard import (  # noqa: E402
    ensure_private_output_path,
    require_private_file,
)
from experiments.provenance import provenance  # noqa: E402
from speaker_traits import (  # noqa: E402
    AGE_GROUP_NAMES,
    get_age_distance,
    get_speaker_trait_summary,
)
from utils import atomic_json_write  # noqa: E402

DEFAULT_PROTAGONIST = ("PROTAGONIST",)
TIMELINE = {
    0: ("adult",),
    1: ("infant",),
    2: ("infant",),
    3: ("toddler",),
    4: ("toddler", "young_child"),
    5: ("young_child",),
    6: ("young_child",),
    7: ("young_child",),
    8: ("child",),
    9: ("child",),
    10: ("child",),
    11: ("child",),
}
MIN_CHAPTER_SHARE = 0.8
MIN_LINES_FOR_FLICKER = 10


def get_chapters(entries):
    """-> chapter number per entry (0 = prologue), from chapter headings."""
    chapter, out = 0, []
    for entry in entries:
        headings = re.findall(r"Chapter (\d+):", entry.get("text") or "")
        if len(headings) == 1 and entry.get("speaker") == "NARRATOR":
            chapter = int(headings[0])
        out.append(chapter)
    return out


def is_protagonist(speaker, protagonist=DEFAULT_PROTAGONIST):
    value = (speaker or "").upper()
    names = tuple(str(name).upper() for name in protagonist if str(name).strip())
    return any(value == name or value.startswith(name + " ") for name in names)


def get_flips(ages):
    """A -> B -> A reversals of 2+ bands in one character's known ages."""
    runs = [age for age in ages if age != "unknown"]
    collapsed = [age for i, age in enumerate(runs) if i == 0 or age != runs[i - 1]]
    return sum(
        1
        for a, b, c in zip(collapsed, collapsed[1:], collapsed[2:], strict=False)
        if a == c and get_age_distance(a, b) >= 2
    )


def score_run(entries, *, protagonist=DEFAULT_PROTAGONIST):
    chapters = get_chapters(entries)
    by_chapter = collections.defaultdict(list)
    lines_by_speaker = collections.defaultdict(list)
    adult_after_prologue = 0
    for entry, chapter in zip(entries, chapters, strict=True):
        if "speaker_age_group" not in entry:
            continue
        lines_by_speaker[entry["speaker"]].append(entry)
        if is_protagonist(entry["speaker"], protagonist):
            by_chapter[chapter].append(entry["speaker_age_group"])
            if chapter > 0 and entry["speaker_age_group"] in ("adult", "middle_aged", "elderly"):
                adult_after_prologue += 1
    per_chapter = {}
    for chapter, ages in sorted(by_chapter.items()):
        known = [a for a in ages if a != "unknown"]
        modal = collections.Counter(known).most_common(1)[0][0] if known else "unknown"
        expected = TIMELINE.get(chapter, ())
        within = modal != "unknown" and any(get_age_distance(modal, e) <= 1 for e in expected)
        per_chapter[chapter] = {
            "lines": len(ages),
            "modal": modal,
            "expected": list(expected),
            "within_one_band": within,
        }
    protagonist_lines = [
        e for s, lines in lines_by_speaker.items() if is_protagonist(s, protagonist) for e in lines
    ]
    summary = get_speaker_trait_summary(protagonist_lines) or {"states": []}
    states = [s["age_group"] for s in summary["states"]]
    grew = any(
        AGE_GROUP_NAMES.index(b) > AGE_GROUP_NAMES.index(a)
        for a, b in zip(states, states[1:], strict=False)
        if "unknown" not in (a, b)
    )
    fell = any(
        AGE_GROUP_NAMES.index(a) - AGE_GROUP_NAMES.index(b) >= 2
        for a, b in zip(states, states[1:], strict=False)
        if "unknown" not in (a, b)
    )
    flips = {
        s: get_flips([e["speaker_age_group"] for e in lines])
        for s, lines in lines_by_speaker.items()
        if len(lines) >= MIN_LINES_FOR_FLICKER
    }
    scored = [c for c in per_chapter.values() if c["modal"] != "unknown"]
    share = sum(c["within_one_band"] for c in scored) / len(scored) if scored else 0.0
    return {
        "per_chapter": per_chapter,
        "chapter_share": round(share, 3),
        "protagonist_states": summary["states"],
        "grew": grew,
        "fell_two_bands": fell,
        "flips": flips,
        "adult_lines_after_prologue": adult_after_prologue,
        "checks": {
            "1_timeline": share >= MIN_CHAPTER_SHARE,
            "2_growth": grew and not fell,
            "3_no_flicker": all(n <= 1 for n in flips.values()),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, help="a script / checkpoint JSON")
    parser.add_argument("--protagonist", nargs="+", required=True,
                        help="protagonist speaker label(s) to score against the timeline")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    out_target = ensure_private_output_path(args.output, repo=REPO)
    from generation_checkpoint_deltas import load_generation_delta_checkpoint

    runs = []
    for path in args.run:
        require_private_file(path, label="time-skip run checkpoint")
        data = load_generation_delta_checkpoint(path)
        entries = [e for e in (data.get("named") if isinstance(data, dict) else data) or [] if e]
        runs.append({"run": os.path.basename(path), **score_run(entries, protagonist=args.protagonist)})
    verdict = all(all(r["checks"].values()) for r in runs)
    doc = {
        "runs": runs,
        "per_state_voices_supported": verdict,
        "provenance": provenance(__file__, args),
    }
    out_target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(doc, str(out_target))
    print(
        json.dumps(
            {
                "verdict": verdict,
                "runs": [
                    {
                        k: r[k]
                        for k in (
                            "run",
                            "chapter_share",
                            "protagonist_states",
                            "flips",
                            "adult_lines_after_prologue",
                            "checks",
                        )
                    }
                    for r in runs
                ],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

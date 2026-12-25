"""Where do chapter headings fall in each gold book's segmented entries, and
which attribution windows would a chapter-aware chunker change?

Issue #522 (section 10) asks the chunker to prefer chapter boundaries. The
product's attribution pass reads the segmented entries in fixed windows of
25, so a heading can land anywhere inside a window and the model sees the end
of one chapter and the start of the next as one passage. This writes, per
book, the entry indices where a window should be forced to start:

- `chapter`: entries whose text starts with a heading. Heading styles are per
  book (there is no shared convention across the four gold books), so the
  regexes are listed here rather than guessed from `Chapter N`.
- `control`: the SAME number of cuts at seeded random non-heading entries.
  Any cut shifts the phase of every later window, and window composition
  moves scores on its own; the control separates "cut at a chapter" from
  "cut somewhere".

Feed the file to lora_serving_eval.py --window-cuts with --cut-arm chapter
or control; the fixed-stride run is the baseline.
"""
import argparse
import json
import os
import random
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "app"))
sys.path.insert(0, os.path.join(REPO, "app", "experiments"))

# Verified against the segmented entries on 2026-09-14: setcx18's "Chapter N:"
# lines survive segmentation only on the copyright page; its real chapter
# starts are absorbed into narration entries, so it contributes no cut.
# Book-specific heading regexes for private volumes are passed via --headings-json.
HEADINGS = {
    "setcx18": r"^Chapter \d+:",
    "seriesa16": r"^(■|-{5,})[ \t]*(\n|$)",
}


def heading_indices(seg, pattern):
    """Entries whose text STARTS with a heading. A heading buried later in a
    narration entry cannot start a window without re-segmenting the book, so
    it is left alone (and counted by nobody)."""
    rx = re.compile(pattern)
    return [i for i, e in enumerate(seg) if i and rx.match(e.get("text") or "")]


def control_indices(n, k, exclude, seed):
    rng = random.Random(seed)
    pool = [i for i in range(1, n) if i not in exclude]
    return sorted(rng.sample(pool, min(k, len(pool))))


def main():
    from lora_serving_eval import load_book, make_windows, norm
    from experiments.private_data_guard import ensure_private_output_path
    from experiments.provenance import provenance
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--books", nargs="+", default=list(HEADINGS))
    ap.add_argument("--headings-json", help="optional JSON mapping book -> heading regex")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input-dir", help="as lora_serving_eval: corrected <book>.txt")
    ap.add_argument("--checkpoint-dir", help="as lora_serving_eval: corrected checkpoints")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ensure_private_output_path(args.out)
    headings = dict(HEADINGS)
    if args.headings_json:
        with open(args.headings_json, encoding="utf-8") as fh:
            headings.update(json.load(fh))
    doc = {"books": {}, "provenance": provenance(__file__, args)}
    for book in args.books:
        if book not in headings:
            ap.error(f"no heading regex configured for {book!r}; pass --headings-json")
        gold, src, seg, roster, want = load_book(book, args.input_dir, args.checkpoint_dir)
        heads = heading_indices(seg, headings[book])
        control = control_indices(len(seg), len(heads), set(heads), args.seed)
        gold_idx = [i for i, e in enumerate(seg) if norm(e.get("text")) in want]
        fixed = {i: tuple(w) for w in make_windows(len(seg), args.batch_size) for i in w}
        info = {"entries": len(seg), "gold_rows": len(gold_idx), "pattern": headings[book],
                "chapter": heads, "control": control}
        for arm in ("chapter", "control"):
            wins = {i: tuple(w) for w in make_windows(len(seg), args.batch_size, info[arm]) for i in w}
            info[f"{arm}_windows"] = len(set(wins.values()))
            info[f"{arm}_gold_rows_moved"] = sum(1 for i in gold_idx if wins[i] != fixed[i])
            info[f"{arm}_gold_rows_within_{args.batch_size}_after_cut"] = sum(
                1 for i in gold_idx if any(0 <= i - c < args.batch_size for c in info[arm]))
        info["fixed_windows"] = len(set(fixed.values()))
        doc["books"][book] = info
        print(f"{book}: {len(heads)} heading cuts; windows fixed {info['fixed_windows']} "
              f"chapter {info['chapter_windows']} control {info['control_windows']}; "
              f"gold rows within {args.batch_size} entries after a cut: "
              f"chapter {info[f'chapter_gold_rows_within_{args.batch_size}_after_cut']} "
              f"control {info[f'control_gold_rows_within_{args.batch_size}_after_cut']} of {len(gold_idx)}")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)


if __name__ == "__main__":
    main()

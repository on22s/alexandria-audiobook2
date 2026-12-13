"""Build window25 training rows for the reversed nine/19 PDNC book split."""
import argparse
import ast
import csv
import json
from pathlib import Path
import random
import sys

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from attribution_prompt_variants import MICHEL2_INSTRUCTION, MICHEL2_SYSTEM, surround_passage
from experiments.provenance import file_sha256
from three_pass_generate import build_window_surround

# Keep the 2026-09-24 builder's segmentation and split. The archived script
# reverses the characters in the evidence before each passage. Here both
# sides read forward and wrap speech in restored quotes, as the servers do.
WINDOW = 25
SURROUND = 2000
MAX_NARRATION = 1200
TRAIN_BOOKS = {
    "Emma", "MansfieldPark", "NorthangerAbbey", "Persuasion",
    "PrideAndPrejudice", "SenseAndSensibility", "TheAwakening",
    "TheSignOfTheFour", "TheSunAlsoRises",
}
SPECIAL = {"UNKNOWN", "UNKNOWABLE", "UNNAMED", "NOT_DIALOGUE"}


def get_narration_chunks(text):
    text = text.strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    out = []
    for p in paragraphs or [text]:
        while len(p) > MAX_NARRATION:
            cut = p.rfind(" ", 0, MAX_NARRATION)
            if cut < MAX_NARRATION // 2:
                cut = MAX_NARRATION
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            out.append(p)
    return out


def get_character_data(folder):
    labels, roster = {}, []
    with (folder / "character_info.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            canonical = (row.get("Main Name") or "").strip().upper()
            if not canonical:
                continue
            try:
                aliases = ast.literal_eval(row.get("Aliases") or "[]")
            except (SyntaxError, ValueError):
                aliases = []
            forms = [canonical] + [str(x).strip().upper() for x in aliases]
            labels.update({form: canonical for form in forms if form})
            roster.append((canonical, tuple(sorted({x for x in forms if x != canonical}))))
    return labels, sorted(set(roster))


def get_source_entries(folder):
    labels, roster = get_character_data(folder)
    source = (folder / "novel_text.txt").read_text(encoding="utf-8")
    all_quotes = []
    with (folder / "quotation_info.csv").open(encoding="utf-8-sig", newline="") as handle:
        for ordinal, row in enumerate(csv.DictReader(handle)):
            speaker = labels.get((row.get("speaker") or "").strip().upper())
            if not speaker or speaker in SPECIAL:
                continue
            try:
                spans = ast.literal_eval(row.get("quoteByteSpans") or "[]")
                start = min(int(x[0]) for x in spans)
                end = max(int(x[1]) for x in spans)
            except (SyntaxError, ValueError, TypeError, IndexError):
                continue
            quote = (row.get("quoteText") or "").strip()
            if quote and 0 <= start < end <= len(source):
                all_quotes.append((start, end, ordinal, quote, speaker))
    entries, positions, cursor = [], {}, 0
    for start, end, ordinal, quote, speaker in sorted(all_quotes):
        if start < cursor:  # nested/overlapping source quotation: don't invent a span.
            continue
        entries.extend({"type": "NARRATOR", "text": text} for text in get_narration_chunks(source[cursor:start]))
        positions[ordinal] = len(entries)
        entries.append({"type": "SPOKEN", "text": quote, "speaker": speaker})
        cursor = end
    entries.extend({"type": "NARRATOR", "text": text} for text in get_narration_chunks(source[cursor:]))
    return entries, positions, roster


def get_roster_line(roster):
    return ", ".join(
        canonical + (f" (also: {', '.join(aliases)})" if aliases else "")
        for canonical, aliases in roster
    ) or "(none yet)"


def make_example(book, entries, start, roster):
    window = entries[start:start + WINDOW]
    if not any(entry["type"] == "SPOKEN" for entry in window):
        return None
    # The app skips entries that do not fit its budget. Format first so the
    # training cut can fall inside the farthest entry without leaving a gap.
    context = build_window_surround(entries, range(start, start + len(window)), sys.maxsize)
    before = context["before"][-SURROUND:]
    after = context["after"][:SURROUND]

    marked, targets = [], []
    for n, entry in enumerate(window):
        marked.append({"n": n, "type": entry["type"], "text": entry["text"]})
        targets.append({"n": n,
                        "speaker": entry["speaker"] if entry["type"] == "SPOKEN"
                        else "NARRATOR"})

    passage = surround_passage({"entries": marked, "before": before, "after": after})
    user = f"ROSTER: {get_roster_line(roster)}\n\n{passage}\n\n{MICHEL2_INSTRUCTION}"
    return {"book": "pdnc_" + book, "system": MICHEL2_SYSTEM, "user": user,
            "completion": json.dumps(targets, ensure_ascii=False)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdnc', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    pdnc = Path(args.pdnc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    all_books = {p.name for p in (pdnc / 'data').iterdir()
                 if (p / 'quotation_info.csv').is_file()}
    assert len(all_books) == 28 and TRAIN_BOOKS <= all_books
    evaluation_books = sorted(all_books - TRAIN_BOOKS)
    assert len(evaluation_books) == 19
    rows, hashes, coverage = [], {}, {}
    rng = random.Random(20260924)
    for book in sorted(TRAIN_BOOKS):
        folder = pdnc / 'data' / book
        with (folder / 'quotation_info.csv').open(encoding='utf-8-sig') as handle:
            count = sum(1 for _ in csv.DictReader(handle))
        indexes = set(rng.sample(range(count), min(200, count)))
        entries, positions, roster = get_source_entries(folder)
        starts = sorted({positions[i] // WINDOW * WINDOW for i in indexes if i in positions})
        examples = [example for start in starts
                    if (example := make_example(book, entries, start, roster))]
        assert examples, book
        for example in examples:
            targets = json.loads(example['completion'])
            assert targets and [t['n'] for t in targets] == list(range(len(targets)))
            assert all(t['speaker'] for t in targets)
        rows.extend(examples)
        coverage[book] = len(examples)
        hashes[book] = {name: file_sha256(folder / name) for name in
                        ('novel_text.txt', 'quotation_info.csv', 'character_info.csv')}
    assert {r['book'].removeprefix('pdnc_') for r in rows} == TRAIN_BOOKS
    data = out / 'train_windows.jsonl'
    data.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    manifest = {'train_books': sorted(TRAIN_BOOKS), 'evaluation_books': evaluation_books,
                'coverage': coverage, 'examples': len(rows), 'data_sha256': file_sha256(data),
                'builder_sha256': file_sha256(__file__), 'seed': 20260924,
                'source_sha256': hashes, 'quote_samples_per_book': 200,
                'prompt_contract': 'michel2_full window25 surround2000 forward quoted',
                'limitation': 'Books are held out; authors are not guaranteed disjoint.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

"""Measure proper-noun pronunciation and consistency across ordinary prose.

Two arms distinguish TTS mispronunciation from ASR mismatch:

    with_name      the line as written
    substituted    the same line with the proper noun swapped for a common
                   English name of similar length and syllable count

Name lists and raw per-line outputs stay outside Git under Rule 27. Supply the
substitution mapping from a local JSON file (``--substitutes-file``) and write
raw outputs only to a gitignored or external destination.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import statistics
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


def compile_literal_name_pattern(name: str) -> re.Pattern[str]:
    """Match *name* literally with word-character boundaries on both sides.

    Uses ``(?<!\\w)...(?!\\w)`` rather than ``\\b`` so names containing
    parentheses or trailing punctuation match literally without regex injection
    or boundary failure.
    """
    return re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")


def select_consistency_lines(
    chunks: list[dict],
    target: str,
    limit: int,
    *,
    classify_fn=None,
) -> list[dict]:
    """Select up to *limit* ordinary-prose chunks containing *target* literally."""
    if not target:
        return []
    if classify_fn is None:
        from experiments.prose_vs_nonprose import classify
        classify_fn = classify
    pattern = compile_literal_name_pattern(target)
    selected: list[dict] = []
    for chunk in chunks:
        text = chunk.get("text") or ""
        if 60 <= len(text) <= 200 and pattern.search(text) and classify_fn(text) == "prose":
            selected.append(chunk)
            if len(selected) >= limit:
                break
    return selected


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--script", default=str(REPO / "chunks.json"))
    ap.add_argument("--voice-config", default=str(REPO / "voice_config.json"))
    ap.add_argument("--config", default=str(APP / "config.json"))
    ap.add_argument("--substitutes-file", required=True,
                    help="local JSON object mapping proper nouns to English substitutes")
    ap.add_argument("--speaker", default="NARRATOR")
    ap.add_argument("--lines", type=int, default=24)
    ap.add_argument("--consistency-name", required=True,
                    help="name rendered across several lines for acoustic consistency")
    ap.add_argument("--consistency-lines", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out-dir", default=str(get_private_output_path("proper_noun_audio", repo=REPO)))
    ap.add_argument(
        "--out",
        default=str(get_private_output_path("experiments/proper_noun_pronunciation.json", repo=REPO)),
    )
    args = ap.parse_args(argv)

    out_target = ensure_private_output_path(args.out, repo=REPO)
    substitutes = require_private_json(args.substitutes_file, label="proper-noun substitutes map")
    if not isinstance(substitutes, dict) or not substitutes:
        raise SystemExit("--substitutes-file must be a non-empty JSON object")
    chunks = require_private_json(args.script, label="script chunks")
    if not isinstance(chunks, list):
        raise SystemExit("--script must contain a JSON list of chunks")

    ordered = sorted((str(k) for k in substitutes), key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(k) for k in ordered) + r")(?!\w)")

    from experiments.prose_vs_nonprose import classify

    picked = []
    for c in chunks:
        t = (c.get("text") or "").strip()
        if not (60 <= len(t) <= 200) or classify(t) != "prose":
            continue
        if c.get("speaker") != args.speaker:
            continue
        if pattern.search(t):
            picked.append(c)
        if len(picked) >= args.lines:
            break
    if not picked:
        sys.exit("no prose lines with a proper noun found")

    raw_vc = require_private_json(args.voice_config, label="voice config")
    vc = raw_vc.get("characters") if isinstance(raw_vc.get("characters"), dict) else raw_vc
    voice = dict(vc.get(args.speaker) or {})
    voice["seed"] = str(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    from tts import TTSEngine
    from experiments.generation import GenerationFailed, render
    from experiments.tts_output_validation import transcribe, validate

    engine = TTSEngine(json.loads(Path(args.config).read_text(encoding="utf-8")))
    rows, skipped = [], []
    for i, c in enumerate(picked, 1):
        original = c["text"]
        names = sorted(set(pattern.findall(original)))
        swapped = pattern.sub(lambda m: substitutes[m.group(1)], original)
        arms = {"with_name": original, "substituted": swapped}
        got = {}
        try:
            for arm, text in arms.items():
                wav = os.path.join(args.out_dir, f"{i:02d}_{arm}.wav")
                render(engine, text, "", args.speaker, vc, voice, wav)
                got[arm] = validate(text, transcribe(wav))
        except (GenerationFailed, OSError, RuntimeError, ValueError) as exc:
            skipped.append({"line": i, "error": str(exc)[:120]})
            continue
        row = {"line": i, "names": names, "text": original, "substituted_text": swapped}
        for arm in arms:
            v = got[arm]
            row[arm] = {
                "errors": v["errors"],
                "words": v["words"],
                "failed": v["failed"],
                "wer": v["errors"] / max(v["words"], 1),
            }
        heard = " ".join(str(got["with_name"].get("heard_words") or [])).lower()
        row["name_heard"] = all(n.lower() in heard for n in names) if heard else None
        rows.append(row)

    if not rows:
        sys.exit("nothing generated")

    summary = {
        arm: {
            "failed": sum(r[arm]["failed"] for r in rows),
            "n": len(rows),
            "wer": statistics.mean(r[arm]["wer"] for r in rows),
        }
        for arm in ("with_name", "substituted")
    }
    only_name = sum(1 for r in rows if r["with_name"]["failed"] and not r["substituted"]["failed"])
    only_sub = sum(1 for r in rows if r["substituted"]["failed"] and not r["with_name"]["failed"])

    target = args.consistency_name
    cons_lines = select_consistency_lines(chunks, target, args.consistency_lines, classify_fn=classify)
    consistency = {"name": target, "lines": len(cons_lines), "files": []}
    for j, c in enumerate(cons_lines):
        wav = os.path.join(args.out_dir, f"consistency_{j:02d}.wav")
        try:
            render(engine, c["text"], "", args.speaker, vc, voice, wav)
            consistency["files"].append(os.path.relpath(wav, REPO))
        except (GenerationFailed, OSError, RuntimeError, ValueError) as exc:
            consistency.setdefault("errors", []).append(str(exc)[:100])

    out = {
        "seed": args.seed,
        "speaker": args.speaker,
        "substitutes": substitutes,
        "summary": summary,
        "fails_only_with_name": only_name,
        "fails_only_with_substitute": only_sub,
        "rows": rows,
        "skipped": skipped,
        "consistency": consistency,
    }
    try:
        from experiments.provenance import provenance
        out["provenance"] = provenance(__file__, args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        out["provenance"] = {"error": str(exc)[:120]}
    out_target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(out, str(out_target))
    print(f"wrote {out_target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

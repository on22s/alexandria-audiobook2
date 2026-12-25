"""Read judge JSON replies back into a private labelling bundle.

Refuses missing or extra ids, conflicting duplicate replies, and any attempt to
write into a Git-tracked or non-ignored repository file (Rule 27).
"""
from __future__ import annotations

import collections
import glob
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
    get_private_output_path,
    require_private_json,
)
from utils import atomic_json_write  # noqa: E402


def parse(path: str | Path) -> list[dict]:
    """Return a list of judgement dicts from raw or markdown-fenced JSON."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", raw, re.S)
    if fence:
        raw = fence.group(1).strip()
    try:
        data = json.loads(raw)
    except ValueError:
        start, end = raw.find("["), raw.rfind("]")
        if start < 0 or end < 0:
            raise SystemExit(f"{path}: no JSON array found")
        data = json.loads(raw[start : end + 1])
    if isinstance(data, dict):
        rows = next((v for v in data.values() if isinstance(v, list)), None)
        if rows is None:
            raise SystemExit(f"{path}: object reply with no list of rows")
        data = rows
    out = []
    for item in data:
        if not isinstance(item, dict) or "id" not in item:
            raise SystemExit(f"{path}: row without an id: {str(item)[:120]}")
        speaker = item.get("speaker")
        if speaker is None:
            speaker = item.get("ANSWER") or item.get("answer")
        if speaker is None:
            raise SystemExit(f"{path}: row {item['id']} has no speaker/ANSWER")
        out.append({**item, "speaker": speaker})
    return out


def ingest(
    book: str,
    bundle_path: str | Path,
    replies_dir: str | Path,
    *,
    out_path: str | Path | None = None,
    repo: Path = REPO,
) -> dict:
    """Merge judge replies into *bundle_path* and write to a private destination."""
    target = ensure_private_output_path(out_path if out_path is not None else bundle_path, repo=repo)
    bundle = require_private_json(
        bundle_path,
        require_list_key="entries",
        label="labelling bundle",
    )
    by_id = {e["id"]: e for e in bundle["entries"]}

    seen: dict[str, dict] = {}
    duplicates: list[str] = []
    files = sorted(glob.glob(os.path.join(str(replies_dir), "reply_*.json")))
    if not files:
        raise SystemExit(f"no reply_*.json under {replies_dir}")
    for path in files:
        for item in parse(path):
            ident = item.get("id")
            if ident not in by_id:
                raise SystemExit(f"{path}: id {ident!r} is not in the bundle")
            if ident in seen:
                before = (seen[ident].get("speaker") or "").strip().upper()
                now = (item.get("speaker") or "").strip().upper()
                if before != now:
                    raise SystemExit(
                        f"{path}: id {ident!r} judged twice and the answers disagree: "
                        f"{before!r} vs {now!r}"
                    )
                duplicates.append(ident)
                continue
            seen[ident] = item

    missing = [i for i in by_id if i not in seen]
    if missing:
        raise SystemExit(
            f"{len(missing)} items unjudged, first {missing[0]}. "
            "Re-run the prompt covering them."
        )

    counts = collections.Counter()
    for ident, item in seen.items():
        speaker = str(item.get("speaker") or "").strip().upper() or "UNKNOWN"
        entry = by_id[ident]
        entry["expected_speaker"] = speaker
        entry["confident"] = bool(item.get("confident"))
        entry["note"] = (item.get("reasoning") or item.get("why") or "").strip() or None
        if item.get("alias"):
            entry["alias"] = str(item["alias"]).strip().upper()
        counts[speaker if speaker in ("UNKNOWN", "NOT_DIALOGUE") else "named"] += 1
        if not entry["confident"]:
            counts["not_confident"] += 1

    pairs = sorted(
        {
            (e["expected_speaker"], e["alias"])
            for e in bundle["entries"]
            if e.get("alias") and e["alias"] != e["expected_speaker"]
        }
    )
    existing = [set(group) for group in bundle.get("aliases", [])]
    for canonical, other in pairs:
        for group in existing:
            if canonical in group or other in group:
                group.update({canonical, other})
                break
        else:
            existing.append({canonical, other})
    bundle["aliases"] = [sorted(group) for group in existing]

    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(bundle, str(target))
    print(f"{book}: {len(seen)} judgements merged into {target}")
    return bundle


def main() -> int:
    book = os.environ.get("EXPERIMENT_BOOK", "setcx18")
    bundle = os.environ.get(
        "EXPERIMENT_BUNDLE",
        str(Path(REPO) / "ab_test_runtime" / "fixtures_draft" / f"labelling_bundle__{book}.json"),
    )
    replies = os.environ.get(
        "EXPERIMENT_REPLIES",
        str(Path(REPO) / "ab_test_runtime" / "fixtures_draft" / f"judge_prompts__{book}"),
    )
    out = os.environ.get("EXPERIMENT_OUT")
    ingest(book, bundle, replies, out_path=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

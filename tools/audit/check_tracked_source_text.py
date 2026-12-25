#!/usr/bin/env python3
"""Gate refusing tracked files that carry private book text or raw private rows.

Enforces Rule 27 structurally without embedding private book titles or names:
1. Forbidden private-data paths (distill training/routing dumps, listening HTML
   views, local-only scratch folders, raw corpora) must never be tracked.
2. Tracked JSON/JSONL files under data/artifact directories must either come
   from a recorded public-domain/permissively-licensed corpus, belong to the
   closed pending-owner licence manifest, carry ``"synthetic": true`` (with
   valid digests where required), or contain counts/metadata only (no raw text,
   transcripts, prompts, reasoning, or per-line speaker/alias rows).
3. ``pronunciation.json`` may not ship empty placeholder names.
4. ``ab_test_runtime/audit/alias_correction_rescore*.json`` may hold counts and
   relative paths only.
5. Private experiment ``.log`` summaries may not hold raw passages or outputs.

Run as:
  python tools/audit/check_tracked_source_text.py --check   # all tracked files
  python tools/audit/check_tracked_source_text.py --staged  # pre-commit index
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[2]
PENDING_MANIFEST_PATH = Path(__file__).resolve().parent / "pending_licence_files.json"

DATA_PREFIXES = (
    "ab_test_runtime/",
    "app/fixtures/",
    "app/experiments/",
    "docs/benchmarks/raw/",
)

FORBIDDEN_EXACT_PREFIXES = (
    "ab_test_runtime/distill/train__",
    "ab_test_runtime/distill/routed__",
    "ab_test_runtime/ln_teacher_routed/",
    "ab_test_runtime/local_only/",
    "ab_test_runtime/local_gold/",
)

PRIVATE_LOG_PREFIXES = (
    "ab_test_runtime/experiments/adaptive_split_floor_12h_20260813/",
    "ab_test_runtime/experiments/source_span_set7_corrected_20260813/",
    "ab_test_runtime/experiments/targeted_missing_repair_7h_20260814/",
    "ab_test_runtime/experiments/three_pass_seriesb25_20260815/",
    "ab_test_runtime/experiments/three_pass_seriesb_full_20260815/",
    "ab_test_runtime/experiments/unseen_three_pass_20260815/",
    "ab_test_runtime/judgements/",
)

# Public-domain, permissively licensed, or synthetic data sources documented in
# THIRD_PARTY_NOTICES.md and ab_test_runtime/corpora/PROVENANCE.md.
PUBLIC_OR_SYNTHETIC_EXACT_PATHS = frozenset({
    "app/fixtures/alice_pd_listening.json",
    "app/fixtures/voice_presentation_733.json",
    "app/experiments/crossbook_normalization_fixture.json",
    "app/experiments/homograph_words.json",
    "app/experiments/fixtures/dialogue_continuity_drift.json",
    "app/experiments/fixtures/dialogue_continuity_dry_config.json",
    "app/experiments/fixtures/dialogue_continuity_dry_voices.json",
    "app/experiments/fixtures/dialogue_continuity_passage.json",
    "ab_test_runtime/experiments/clone_vs_lora_seeded.json",
    "ab_test_runtime/experiments/crossbook_normalization.json",
    "ab_test_runtime/experiments/crossbook_normalization_pilot.json",
    "ab_test_runtime/experiments/duration_outlier_analysis.json",
    "ab_test_runtime/experiments/homograph_probe.json",
    "ab_test_runtime/experiments/voice_data_saturation.json",
    "ab_test_runtime/experiments/voice_data_saturation_seeded.json",
    "ab_test_runtime/evidence/thunder_20260929/tts_verified_20260929_1832.json",
    "docs/benchmarks/raw/speech-verification-1434-20261024/results.jsonl",
})

PUBLIC_OR_SYNTHETIC_PREFIXES = (
    "docs/benchmarks/raw/cpu-speaker-windows-20261022/",
    "ab_test_runtime/experiments/reference_spread__",
    "ab_test_runtime/experiments/ljspeech_",
    "ab_test_runtime/experiments/kokoro_",
    "ab_test_runtime/experiments/aishell3_",
    "ab_test_runtime/experiments/hifitts_",
    "ab_test_runtime/experiments/dracor_",
    "ab_test_runtime/experiments/aozora_",
    "ab_test_runtime/experiments/libritts_",
    "ab_test_runtime/experiments/alice_",
    "ab_test_runtime/experiments/chinese_attribution",
    "ab_test_runtime/experiments/expected_prosody",
    "ab_test_runtime/experiments/longref__",
)

# Keys whose non-empty string values represent source text, transcripts, model
# outputs, or per-line speaker labels when present in data rows/records.
RAW_TEXT_STR_KEYS = frozenset({
    "text",
    "line",
    "context",
    "passage",
    "passage_before",
    "passage_after",
    "quote",
    "raw_response",
    "reasoning",
    "thinking",
    "prompt",
    "transcript",
    "chapter_title",
    "expected",
    "expected_speaker",
    "predicted",
    "speaker",
    "reference_text",
    "utterance",
    "sentence",
})

RAW_NONEMPTY_COLLECTION_KEYS = frozenset({
    "aliases",
    "phonetic_aliases",
    "previews",
})

ROW_CONTAINER_KEYS = frozenset({
    "rows",
    "entries",
    "results",
    "segments",
    "messages",
    "passages",
    "clips",
    "samples",
    "cases",
    "items",
    "chapters",
    "sets",
    "pairs",
    "probes",
    "chunks",
    "utterances",
    "records",
    "comparisons",
})

METADATA_SKIP_KEYS = frozenset({
    "provenance",
    "meta",
    "summary",
    "counts",
    "score_groups",
    "strict",
    "note",
    "notes",
    "description",
    "scope",
    "selection_rule",
    "limitations",
    "verdict",
    "registered_prediction",
    "what",
    "why_it_matters",
})

LOCAL_HOME_PATH_RE = re.compile(
    r"(?:/home/(?!ubuntu/)[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|/run/media/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\|Desktop[/\\](?:books|gold lns))",
    re.IGNORECASE,
)


def load_pending_licence_files(manifest_path: Path = PENDING_MANIFEST_PATH) -> frozenset[str]:
    """Load the closed set of undecided-licence paths awaiting owner decision."""
    if not manifest_path.is_file():
        return frozenset()
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for entry in (doc.get("corpora") or {}).values():
        for rel in entry.get("files") or ():
            out.add(str(rel))
    return frozenset(out)


def is_public_or_licensed_path(rel_posix: str) -> bool:
    if rel_posix in PUBLIC_OR_SYNTHETIC_EXACT_PATHS:
        return True
    if rel_posix.startswith(PUBLIC_OR_SYNTHETIC_PREFIXES):
        return True
    if rel_posix.startswith("ab_test_runtime/experiments/"):
        low = PurePosixPath(rel_posix).name.lower()
        if any(
            tok in low
            for tok in ("ljspeech", "kokoro", "aishell", "hifitts", "dracor", "aozora", "libritts", "alice_pd")
        ):
            return True
    return False


def find_raw_source_field(document: Any, _path_keys: tuple[str, ...] = ()) -> str | None:
    """Return the first offending raw-text or label field path in *document*, or None."""
    if isinstance(document, dict):
        for key, value in document.items():
            if key in METADATA_SKIP_KEYS:
                continue
            if key in RAW_TEXT_STR_KEYS and isinstance(value, str) and value.strip():
                if key == "speaker" and value.strip().upper() == "NARRATOR":
                    continue
                if not _path_keys or any(pk in ROW_CONTAINER_KEYS for pk in _path_keys):
                    return ".".join((*_path_keys, key))
            if key in RAW_NONEMPTY_COLLECTION_KEYS and isinstance(value, (list, dict)) and value:
                return ".".join((*_path_keys, key))
            if isinstance(value, (dict, list)):
                found = find_raw_source_field(value, (*_path_keys, key))
                if found is not None:
                    return found
    elif isinstance(document, list):
        for item in document:
            found = find_raw_source_field(item, _path_keys)
            if found is not None:
                return found
    return None


def _check_nonprose_probes(document: Any) -> list[str]:
    problems: list[str] = []
    if not isinstance(document, dict) or document.get("synthetic") is not True:
        return ["nonprose_category_probes.json must declare synthetic=true"]
    probes = document.get("probes")
    controls = document.get("controls")
    if not isinstance(probes, list) or not probes:
        return ["nonprose_category_probes.json must contain a non-empty probes list"]
    if not isinstance(controls, list) or not controls:
        return ["nonprose_category_probes.json must contain a non-empty controls list"]
    probe_shas: set[str] = set()
    for idx, item in enumerate(probes):
        if not isinstance(item, dict):
            problems.append(f"nonprose_category_probes.json probes[{idx}] must be an object")
            continue
        text = " ".join((item.get("text") or "").split())
        expected = item.get("source_sha256")
        actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if not isinstance(expected, str) or actual != expected:
            problems.append(f"nonprose_category_probes.json probes[{idx}] sha256 mismatch")
        else:
            probe_shas.add(actual)
    for idx, item in enumerate(controls):
        if not isinstance(item, dict):
            problems.append(f"nonprose_category_probes.json controls[{idx}] must be an object")
            continue
        text = " ".join((item.get("text") or "").split())
        expected = item.get("source_sha256")
        actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if not isinstance(expected, str) or actual != expected:
            problems.append(f"nonprose_category_probes.json controls[{idx}] sha256 mismatch")
        if item.get("probe_sha256") not in probe_shas:
            problems.append(f"nonprose_category_probes.json controls[{idx}] references unknown probe_sha256")
    return problems


def _check_pitch_profile_passages(document: Any) -> list[str]:
    problems: list[str] = []
    if not isinstance(document, dict) or document.get("synthetic") is not True:
        return ["pitch_profile_passages.json must declare synthetic=true"]
    passages = document.get("passages")
    if not isinstance(passages, list) or not passages:
        return ["pitch_profile_passages.json must contain a non-empty passages list"]
    for idx, item in enumerate(passages):
        if not isinstance(item, dict):
            problems.append(f"pitch_profile_passages.json passages[{idx}] must be an object")
            continue
        text = item.get("text")
        expected = item.get("source_sha256")
        if not isinstance(text, str) or not isinstance(expected, str):
            problems.append(f"pitch_profile_passages.json passages[{idx}] missing text/source_sha256")
            continue
        actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if actual != expected:
            problems.append(f"pitch_profile_passages.json passages[{idx}] sha256 mismatch")
    return problems


def _check_local_home_paths(document: Any, rel_posix: str) -> list[str]:
    raw = json.dumps(document, ensure_ascii=False)
    if LOCAL_HOME_PATH_RE.search(raw):
        return [f"{rel_posix}: contains a local machine home/books path"]
    return []


def inspect_json_document(
    rel_posix: str,
    document: Any,
    *,
    pending_licence_files: frozenset[str] = frozenset(),
) -> list[str]:
    """Validate one parsed JSON document at *rel_posix* against Rule 27."""
    problems: list[str] = []

    if rel_posix == "pronunciation.json":
        if not isinstance(document, dict):
            return ["pronunciation.json must be a JSON object"]
        names = document.get("names")
        if isinstance(names, dict):
            empty_count = sum(1 for v in names.values() if v is None or (isinstance(v, str) and not v.strip()))
            if empty_count:
                problems.append(
                    f"pronunciation.json contains {empty_count} empty placeholder name(s)"
                )
        return problems

    if rel_posix.startswith("ab_test_runtime/audit/alias_correction_rescore") and rel_posix.endswith(".json"):
        if not isinstance(document, dict):
            return [f"{rel_posix}: must be a JSON object"]
        if "correction" in document:
            problems.append(f"{rel_posix}: must not expose private speaker labels in 'correction'")
        artifacts = document.get("artifacts")
        if isinstance(artifacts, list) and any(isinstance(a, dict) and "changed_ids" in a for a in artifacts):
            problems.append(f"{rel_posix}: must not expose private row IDs in 'changed_ids'")
        problems.extend(_check_local_home_paths(document, rel_posix))
        return problems

    if rel_posix.startswith("ab_test_runtime/unseen_holdout/") and rel_posix.endswith("/holdout.json"):
        found = find_raw_source_field(document)
        if found is not None:
            problems.append(f"{rel_posix}: holdout still contains raw field {found!r}")
        return problems

    if rel_posix == "app/experiments/nonprose_category_probes.json":
        problems.extend(_check_nonprose_probes(document))
        problems.extend(_check_local_home_paths(document, rel_posix))
        return problems

    if rel_posix == "app/experiments/pitch_profile_passages.json":
        problems.extend(_check_pitch_profile_passages(document))
        problems.extend(_check_local_home_paths(document, rel_posix))
        return problems

    if rel_posix == "app/experiments/pitch_profile_source_chunks.json":
        if not isinstance(document, list) or not document:
            return [f"{rel_posix}: must be a non-empty list of synthetic chunks"]
        if any(not isinstance(item, dict) or item.get("synthetic") is not True for item in document):
            return [f"{rel_posix}: every source chunk must declare synthetic=true"]
        problems.extend(_check_local_home_paths(document, rel_posix))
        return problems

    if rel_posix in pending_licence_files:
        return []

    if is_public_or_licensed_path(rel_posix):
        return []

    if rel_posix.startswith(("ab_test_runtime/audit/", "app/fixtures/", "app/experiments/", "docs/benchmarks/raw/")):
        problems.extend(_check_local_home_paths(document, rel_posix))
    elif isinstance(document, dict) and "roots" in document:
        problems.extend(_check_local_home_paths(document.get("roots"), rel_posix))

    if rel_posix.startswith("app/fixtures/") and PurePosixPath(rel_posix).name.startswith("attribution_gold"):
        if not isinstance(document, dict) or document.get("synthetic") is not True:
            problems.append(
                f"{rel_posix}: private-book fixture must be synthetic (synthetic=true) or in pending licence list"
            )
            return problems
        return problems

    if rel_posix.startswith("app/fixtures/") and PurePosixPath(rel_posix).name.startswith("adjudication_"):
        if isinstance(document, dict) and document.get("synthetic") is True:
            return problems
        found = find_raw_source_field(document)
        if found is not None:
            problems.append(
                f"{rel_posix}: adjudication fixture must be counts-only or synthetic=true (found {found!r})"
            )
        return problems

    if isinstance(document, dict) and document.get("synthetic") is True:
        return problems

    # Validate score_groups if present on a counts-only summary.
    if isinstance(document, dict) and "score_groups" in document:
        sys.path.insert(0, str(REPO))
        from tools.audit.audit_experiment_artifacts import get_score_groups
        try:
            get_score_groups(document)
        except ValueError as exc:
            problems.append(f"{rel_posix}: invalid score_groups summary ({exc})")

    found = find_raw_source_field(document)
    if found is not None:
        problems.append(
            f"{rel_posix}: tracked file contains raw source/label field {found!r} "
            "without a recorded public-domain/licensed source or synthetic=true marker"
        )
    return problems


def inspect_path_bytes(
    rel_posix: str,
    raw_bytes: bytes | None,
    *,
    pending_licence_files: frozenset[str] = frozenset(),
) -> list[str]:
    """Validate one tracked/staged file path and its bytes."""
    if rel_posix.startswith(FORBIDDEN_EXACT_PREFIXES):
        return [f"{rel_posix}: forbidden private-data path must stay untracked and gitignored"]

    if rel_posix.startswith("ab_test_runtime/views/") and rel_posix.endswith(".html"):
        return [f"{rel_posix}: rendered private listening HTML must stay untracked and gitignored"]

    if rel_posix.startswith("ab_test_runtime/corpora/") and rel_posix != "ab_test_runtime/corpora/PROVENANCE.md":
        return [f"{rel_posix}: downloaded corpus files must stay untracked"]

    if rel_posix.lower().endswith(".epub") and not rel_posix.startswith("tools/fuzz/corpus/epub_raw/"):
        return [f"{rel_posix}: tracked EPUB files outside synthetic fuzz corpus are forbidden"]

    if raw_bytes is None:
        return []

    if rel_posix.startswith(PRIVATE_LOG_PREFIXES) and rel_posix.endswith(".log"):
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        if len(lines) > 40 or any(len(line) > 220 for line in lines):
            return [
                f"{rel_posix}: private experiment log has {len(lines)} lines; "
                "must be reduced to counts-only summary"
            ]
        return []

    if rel_posix == "pronunciation.json" or rel_posix.startswith(DATA_PREFIXES):
        if rel_posix.endswith(".jsonl"):
            if is_public_or_licensed_path(rel_posix) or rel_posix in pending_licence_files:
                return []
            return [f"{rel_posix}: tracked JSONL in data directory must be a recorded public/licensed corpus"]
        if rel_posix.endswith(".json"):
            try:
                document = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return []
            return inspect_json_document(
                rel_posix,
                document,
                pending_licence_files=pending_licence_files,
            )
    return []


def _git_clean_env(*, keep_index: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    drop = ("GIT_DIR", "GIT_WORK_TREE", "GIT_PREFIX") if keep_index else (
        "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX"
    )
    for key in drop:
        env.pop(key, None)
    return env


def _is_relevant_path(rel_posix: str) -> bool:
    return (
        rel_posix == "pronunciation.json"
        or rel_posix.startswith(DATA_PREFIXES)
        or rel_posix.startswith(FORBIDDEN_EXACT_PREFIXES)
        or rel_posix.lower().endswith(".epub")
    )


def check_repository(repo: Path = REPO, *, manifest_path: Path | None = None) -> list[str]:
    """Scan every tracked file in *repo* and return all Rule 27 violations."""
    mpath = manifest_path if manifest_path is not None else (repo / "tools/audit/pending_licence_files.json")
    pending = load_pending_licence_files(mpath)
    res = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repo,
        check=True,
        capture_output=True,
        env=_git_clean_env(keep_index=False),
    )
    problems: list[str] = []
    for raw_name in res.stdout.split(b"\0"):
        if not raw_name:
            continue
        rel_posix = raw_name.decode("utf-8", errors="surrogateescape")
        if not _is_relevant_path(rel_posix):
            continue
        full = repo / rel_posix
        if full.is_symlink() or not full.is_file():
            # Still check forbidden path rules for symlinks, but skip reading bytes.
            problems.extend(inspect_path_bytes(rel_posix, None, pending_licence_files=pending))
            continue
        raw_bytes = full.read_bytes()
        problems.extend(inspect_path_bytes(rel_posix, raw_bytes, pending_licence_files=pending))
    return problems


def check_staged(repo: Path = REPO, *, manifest_path: Path | None = None) -> list[str]:
    """Scan every staged (added/copied/modified/renamed) blob in Git's index."""
    mpath = manifest_path if manifest_path is not None else (repo / "tools/audit/pending_licence_files.json")
    pending = load_pending_licence_files(mpath)
    env = _git_clean_env(keep_index=True)
    res = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        cwd=repo,
        check=True,
        capture_output=True,
        env=env,
    )
    problems: list[str] = []
    for raw_name in res.stdout.split(b"\0"):
        if not raw_name:
            continue
        rel_posix = raw_name.decode("utf-8", errors="surrogateescape")
        if not _is_relevant_path(rel_posix):
            continue
        # Check staged mode to skip symlinks (120000).
        ls = subprocess.run(
            ["git", "ls-files", "--stage", "--", rel_posix],
            cwd=repo,
            check=True,
            capture_output=True,
            env=env,
        )
        mode = ls.stdout.decode("utf-8", errors="replace").split(" ", 1)[0]
        if mode == "120000":
            problems.extend(inspect_path_bytes(rel_posix, None, pending_licence_files=pending))
            continue
        blob = subprocess.run(
            ["git", "show", f":{rel_posix}"],
            cwd=repo,
            check=True,
            capture_output=True,
            env=env,
        ).stdout
        problems.extend(inspect_path_bytes(rel_posix, blob, pending_licence_files=pending))
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", "--all", action="store_true", dest="check_all",
                      help="scan every tracked file in the repository (default)")
    mode.add_argument("--staged", action="store_true",
                      help="scan only files staged in the Git index (for pre-commit)")
    parser.add_argument("--repo", default=str(REPO), help="repository root to check")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    problems = check_staged(repo) if args.staged else check_repository(repo)
    if problems:
        print(
            f"tracked source-text gate FAILED ({len(problems)} violation(s)):",
            file=sys.stderr,
        )
        for item in problems[:50]:
            print(f"  - {item}", file=sys.stderr)
        if len(problems) > 50:
            print(f"  ... ({len(problems) - 50} more)", file=sys.stderr)
        return 1
    scope = "staged files" if args.staged else "tracked files"
    print(f"tracked source-text gate passed ({scope}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

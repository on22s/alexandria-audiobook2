#!/usr/bin/env python3
"""Gate refusing tracked files that carry private book text or raw private rows.

Enforces Rule 27 structurally without embedding private book titles or names:
1. Forbidden private-data paths (distill training/routing dumps, listening HTML
   views, local-only scratch folders, raw corpora) must never be tracked.
2. A data file (any format) in a data folder that holds prose or speaker labels
   needs a record: its source and licence in ``tracked_text_sources.json``, the
   closed pending-owner licence list, or ``"synthetic": true``. Files checked by
   hand are listed there with their hash, so a later change is checked again.
   Everything else may hold numbers, codes and our own notes only.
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
import fnmatch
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
SOURCE_REGISTER = "tools/audit/tracked_text_sources.json"

DATA_PREFIXES = (
    "ab_test_runtime/",
    "app/fixtures/",
    "app/experiments/",
    "docs/benchmarks/raw/",
)

# The app's own working files hold the text of the book in use.
FORBIDDEN_BOOK_FILES = ("scripts/*.json", "annotated_script.json", "voice_config.json", "chunks.json",
                        "character_aliases.json", "voice_library.json")

# Code, notes for people, and sound or picture files are read by other checks.
UNREAD_SUFFIXES = frozenset(
    ".py .sh .js .c .h .cpp .patch .md .jinja .toml .yml .yaml .cfg .wav .mp3 .m4b .flac .png .jpg .svg "
    ".gitkeep .gitignore".split())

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

PRIVATE_LOG_HEADER = "# Private experiment log reduced to counts only"

# Keys under which this project writes its own notes.
OWN_TEXT_KEYS = frozenset("""
    provenance note notes description scope selection_rule limitations limits verdict registered_prediction what
    why why_it_matters contamination instrument instruments ecapa_error error errors status caveat caveats method
    metric rule reason hypothesis model_format trained_on rater licence license dispute_note calibration_rule
    primary_go_rule purpose decision conclusion warning warnings warnings_text finding findings_note validation
    environment command argv
""".split())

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
    "content",
    "instruct",
    "hyp",
    "gold",
    "pred",
    "before",
    "after",
    "window",
    "response",
    "reference",
})
LABEL_KEYS = frozenset({"speaker", "expected", "predicted", "gold", "pred", "line", "context",
                        "window", "reference", "before", "after", "response", "prompt"})
# A code, not a name or a sentence: michel2, af_heart, L12, 0.42, NARRATOR.
HARMLESS_LABEL_RE = re.compile(r"[a-z0-9_.:/+=-]*|[A-Z]{1,3}[0-9]+|NARRATOR|UNKNOWN|UNNAMED|SYSTEM|NOT_DIALOGUE|PASS|FAIL|NONE")
WORD_RE = re.compile(r"[^\W\d_]{2,}")
CJK_RE = re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]")

RAW_NONEMPTY_COLLECTION_KEYS = frozenset({
    "aliases",
    "phonetic_aliases",
    "previews",
})

# Counts per answer: here the speaker names are the keys.
LABEL_COUNT_KEYS = frozenset({"answers"})

LOCAL_HOME_PATH_RE = re.compile(
    r"(?:/home/(?!ubuntu/)[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|/run/media/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\|Desktop[/\\])",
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


class SourceRegister:
    """The recorded sources, and the files compared with the private books, with their hash."""

    def __init__(self, repo: Path = REPO):
        target = repo / SOURCE_REGISTER
        document = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
        self.patterns = [p for entry in (document.get("sources") or {}).values() for p in entry.get("paths") or ()]
        self.exact = frozenset(self.patterns)
        self.globs = [p for p in self.patterns if "*" in p]
        self.reviewed = document.get("reviewed") or {}

    def allows(self, rel_posix: str, raw_bytes: bytes | None = None) -> bool:
        if rel_posix in self.exact or any(fnmatch.fnmatchcase(rel_posix, p) for p in self.globs):
            return True
        expected = self.reviewed.get(rel_posix)
        return (expected is not None and raw_bytes is not None
                and hashlib.sha256(raw_bytes).hexdigest().startswith(expected))


def is_prose(value: str) -> bool:
    """Five words with a lower-case letter, or six characters of a script without spaces."""
    if len(value) < 6:
        return False
    if not value.isascii() and len(CJK_RE.findall(value)) >= 6:
        return True
    if value.count(" ") + value.count("\n") < 4:
        return False
    plain = " ".join(word for word in value.split() if "/" not in word and "_" not in word and "=" not in word)
    return sum(1 for word in WORD_RE.findall(plain) if not word.isupper()) >= 5


def find_raw_source_field(document: Any, _path_keys: tuple[str, ...] = ()) -> str | None:
    """Return the first field path in *document* that holds prose or a speaker label, or None."""
    if isinstance(document, dict):
        for key, value in document.items():
            path = (*_path_keys, str(key))
            if key in OWN_TEXT_KEYS:
                continue
            if is_prose(str(key)):
                return ".".join((*_path_keys, "<key>"))
            if key in RAW_NONEMPTY_COLLECTION_KEYS and isinstance(value, (list, dict)) and value:
                return ".".join(path)
            if key in LABEL_COUNT_KEYS and isinstance(value, dict) and not all(
                    HARMLESS_LABEL_RE.fullmatch(str(name)) for name in value):
                return ".".join((*path, "<key>"))
            for item in value if isinstance(value, list) else (value,):
                if isinstance(item, str) and key in RAW_TEXT_STR_KEYS and item.strip():
                    if key not in LABEL_KEYS or not HARMLESS_LABEL_RE.fullmatch(item.strip()):
                        return ".".join(path)
            found = find_raw_source_field(value, path)
            if found is not None:
                return found
    elif isinstance(document, list):
        for item in document:
            found = find_raw_source_field(item, _path_keys)
            if found is not None:
                return found
    elif isinstance(document, str) and is_prose(document):
        return ".".join(_path_keys) or "<text>"
    return None


def find_raw_text_line(text: str) -> str | None:
    """The same question for a file that is not one JSON document."""
    for number, line in enumerate(text.splitlines(), 1):
        try:
            found = find_raw_source_field(json.loads(line)) if line[:1] in "{[" else None
        except ValueError:
            found = None
        if found is not None or is_prose(line):
            return f"line {number}"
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
    register: SourceRegister | None = None,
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

    if (register or SourceRegister()).allows(rel_posix):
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
            f"{rel_posix}: raw source/label field {found!r} holds text or a name. If the text is public, add the file "
            f"with its source and licence to {SOURCE_REGISTER}; if it is made up, add \"synthetic\": true; "
            "if it is from a private book, keep it in ab_test_runtime/local_only/ and commit counts"
        )
    return problems


def inspect_path_bytes(
    rel_posix: str,
    raw_bytes: bytes | None,
    *,
    pending_licence_files: frozenset[str] = frozenset(),
    register: SourceRegister | None = None,
) -> list[str]:
    """Validate one tracked/staged file path and its bytes."""
    register = register or SourceRegister()
    if any(fnmatch.fnmatchcase(rel_posix, pattern) for pattern in FORBIDDEN_BOOK_FILES):
        return [f"{rel_posix}: the app's own book files must stay untracked"]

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
        lines = [line for line in lines if not line.startswith(PRIVATE_LOG_HEADER)]
        found = None if register.allows(rel_posix, raw_bytes) else find_raw_text_line("\n".join(lines))
        return [] if found is None else [f"{rel_posix}: private experiment log holds text; commit counts only"]

    if rel_posix != "pronunciation.json" and not rel_posix.startswith(DATA_PREFIXES):
        return []
    suffix = PurePosixPath(rel_posix).suffix.lower()
    if suffix in UNREAD_SUFFIXES or rel_posix in pending_licence_files or register.allows(rel_posix, raw_bytes):
        return []
    try:
        text = raw_bytes.decode("utf-8-sig")
        if "\0" in text:
            raise ValueError("binary")
    except ValueError:
        return [f"{rel_posix}: this data file cannot be read as text; record it in {SOURCE_REGISTER}"]
    if suffix == ".json":
        try:
            document = json.loads(text)
        except ValueError:
            pass  # a damaged file is read line by line
        else:
            return inspect_json_document(rel_posix, document, pending_licence_files=pending_licence_files,
                                         register=register)
    found = find_raw_text_line(text)
    if found is None:
        return []
    return [f"{rel_posix}: {found} holds text. Record its source and licence in {SOURCE_REGISTER}, or keep the "
            "file in ab_test_runtime/local_only/"]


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
        or any(fnmatch.fnmatchcase(rel_posix, pattern) for pattern in FORBIDDEN_BOOK_FILES)
    )


def check_repository(repo: Path = REPO, *, manifest_path: Path | None = None) -> list[str]:
    """Scan every tracked file in *repo* and return all Rule 27 violations."""
    mpath = manifest_path if manifest_path is not None else (repo / "tools/audit/pending_licence_files.json")
    pending = load_pending_licence_files(mpath)
    register = SourceRegister(repo)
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
            problems.extend(inspect_path_bytes(rel_posix, None, pending_licence_files=pending, register=register))
            continue
        raw_bytes = full.read_bytes()
        problems.extend(inspect_path_bytes(rel_posix, raw_bytes, pending_licence_files=pending, register=register))
    return problems


def check_staged(repo: Path = REPO, *, manifest_path: Path | None = None) -> list[str]:
    """Scan every staged (added/copied/modified/renamed) blob in Git's index."""
    mpath = manifest_path if manifest_path is not None else (repo / "tools/audit/pending_licence_files.json")
    pending = load_pending_licence_files(mpath)
    register = SourceRegister(repo)
    env = _git_clean_env(keep_index=True)
    res = subprocess.run(
        ["git", "diff", "--cached", "--raw", "--no-renames", "--no-abbrev", "--diff-filter=ACMT", "-z"],
        cwd=repo,
        check=True,
        capture_output=True,
        env=env,
    )
    fields = res.stdout.split(b"\0")
    staged = []
    for header, raw_name in zip(fields[::2], fields[1::2], strict=False):
        _old_mode, mode, _old_id, blob_id, _status = header.split()
        rel_posix = raw_name.decode("utf-8", errors="surrogateescape")
        if _is_relevant_path(rel_posix):
            staged.append((rel_posix, mode, blob_id))
    blobs = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=repo,
        check=True,
        capture_output=True,
        env=env,
        input=b"".join(blob_id + b"\n" for _rel, mode, blob_id in staged if mode.startswith(b"100")),
    ).stdout
    problems: list[str] = []
    position = 0
    for rel_posix, mode, _blob_id in staged:
        raw_bytes = None
        if mode.startswith(b"100"):  # a link or a submodule has no text to read
            end = blobs.index(b"\n", position)
            size = int(blobs[position:end].split()[2])
            raw_bytes = blobs[end + 1:end + 1 + size]
            position = end + 2 + size
        problems.extend(inspect_path_bytes(rel_posix, raw_bytes, pending_licence_files=pending, register=register))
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

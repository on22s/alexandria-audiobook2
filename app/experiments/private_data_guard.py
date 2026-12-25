"""Single source of truth for private experiment output routing and input checks.

Rule 27 forbids committing passages, per-line speaker rows, or character names
from private books into the public repository. Earlier cleanup rounds failed
repeatedly because dozens of scripts chose their own output paths and read
counts-only summaries as if raw rows were still present.

This module centralizes both boundaries:

1. ``ensure_private_output_path`` / ``get_private_output_path``: raw private
   rows, fixtures, drafts, and rendered listening pages may only be written to
   a path outside the Git checkout or to a gitignored path (defaulting under
   ``ab_test_runtime/local_only/``). Any tracked path or non-ignored in-repo
   path is refused before a byte is written.
2. ``require_private_json`` / ``require_private_file``: scripts that cannot run
   without private local inputs fail loudly with a clear message instead of
   crashing with ``KeyError`` or silently scoring zero rows.
"""
from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

REPO = Path(__file__).resolve().parents[2]
PRIVATE_OUTPUT_SUBDIR = Path("ab_test_runtime") / "local_only"
SOURCE_REGISTER = Path("tools") / "audit" / "tracked_text_sources.json"
PENDING_REGISTER = Path("tools") / "audit" / "pending_licence_files.json"


class PrivateOutputPathError(ValueError):
    """Raised when a writer tries to send raw private rows to a tracked path."""


class PrivateInputUnavailableError(FileNotFoundError):
    """Raised when a script needs a local private file absent from Git."""


def is_counts_only_summary(document: Any) -> bool:
    """Return True when *document* is a counts-only summary without raw rows."""
    if not isinstance(document, dict):
        return False
    if document.get("local_only") is True:
        return True
    if "counts" in document and isinstance(document.get("counts"), dict):
        for key in ("rows", "results", "entries", "samples", "passages", "sets"):
            value = document.get(key)
            if isinstance(value, list) and value:
                return False
        return True
    return False


def load_source_patterns(repo: str | Path = REPO) -> tuple[str, ...]:
    """Repository paths and globs whose text has a recorded source and licence."""
    patterns: list[str] = []
    for register, group, key in ((SOURCE_REGISTER, "sources", "paths"),
                                 (PENDING_REGISTER, "corpora", "files")):
        target = Path(repo) / register
        if target.is_file():
            document = json.loads(target.read_text(encoding="utf-8"))
            for entry in (document.get(group) or {}).values():
                patterns.extend(entry.get(key) or ())
    return tuple(patterns)


def is_registered_path(rel_posix: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(rel_posix, pattern) for pattern in patterns)


def is_public_input(path: str | Path, *, repo: str | Path = REPO) -> bool:
    """True when *path* is in the source register or its JSON says ``"synthetic": true``.

    A word in a file name proves nothing, so the name is never read.
    """
    target = Path(path)
    for candidate in (target,) if target.is_absolute() else (target, Path(repo) / target, Path(repo) / "app" / target):
        resolved = candidate.resolve()
        if not resolved.is_file():
            continue
        if _is_within(resolved, Path(repo).resolve()) and is_registered_path(
                resolved.relative_to(Path(repo).resolve()).as_posix(), load_source_patterns(repo)):
            return True
        try:
            document = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(document, dict) and document.get("synthetic") is True
    return False


def _find_git_root(start: Path) -> Path | None:
    """Locate the enclosing Git checkout root for *start*, if any."""
    probe = start if start.is_dir() else start.parent
    for candidate in (probe, *probe.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _git_clean_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX"):
        env.pop(key, None)
    env["LC_ALL"] = "C"  # Git translates its messages
    return env


def _is_git_tracked(repo_root: Path, rel_posix: str) -> bool:
    try:
        res = subprocess.run(
            ["git", "--literal-pathspecs", "ls-files", "--error-unmatch", "--", rel_posix],
            cwd=repo_root,
            capture_output=True,
            timeout=10,
            env=_git_clean_env(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PrivateOutputPathError(
            f"Cannot verify whether {rel_posix!r} is tracked by Git: {exc}"
        ) from exc
    if res.returncode == 0:
        return True
    if res.returncode == 1:
        return False
    stderr = res.stderr.decode("utf-8", errors="replace").lower()
    raise PrivateOutputPathError(
        f"Cannot verify tracked state of {rel_posix!r}: {stderr.strip() or f'exit {res.returncode}'}"
    )


def _is_git_ignored(repo_root: Path, rel_posix: str) -> bool:
    """True when the repository's own .gitignore covers the path.

    A rule in .git/info/exclude or in the user's global ignore file holds on one
    PC only, and ``git add -f`` commits results over it. An empty
    Git folder beside the real files leaves the tracked rules alone.
    """
    try:
        with tempfile.TemporaryDirectory(prefix="aa2-ignore-") as empty:
            subprocess.run(["git", "init", "-q", "--bare", "--template=", empty],
                           check=True, capture_output=True, timeout=10, env=_git_clean_env())
            res = subprocess.run(
                ["git", f"--git-dir={empty}", f"--work-tree={repo_root}", "-c", f"core.excludesFile={os.devnull}",
                 "check-ignore", "--no-index", "-q", "--", rel_posix],
                cwd=repo_root,
                capture_output=True,
                timeout=10,
                env=_git_clean_env(),
            )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PrivateOutputPathError(
            f"Cannot verify whether {rel_posix!r} is gitignored: {exc}"
        ) from exc
    if res.returncode == 0:
        return True
    if res.returncode == 1:
        return False
    stderr = res.stderr.decode("utf-8", errors="replace").strip()
    raise PrivateOutputPathError(
        f"Cannot verify gitignore status of {rel_posix!r}: {stderr or f'exit {res.returncode}'}"
    )


def get_private_output_path(name: str | Path, *, repo: str | Path | None = None) -> Path:
    """Return the default gitignored output path under ``ab_test_runtime/local_only/``."""
    base = Path(repo).resolve() if repo is not None else REPO
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise PrivateOutputPathError(
            f"Private output name must be a safe relative path, got {name!r}"
        )
    return base / PRIVATE_OUTPUT_SUBDIR / rel


def ensure_private_output_path(
    path: str | Path,
    *,
    repo: str | Path | None = None,
    allow_public_source: bool = False,
) -> Path:
    """Validate that *path* cannot overwrite a tracked file or leak private data into Git.

    Returns the normalized ``Path`` when allowed; raises ``PrivateOutputPathError``
    otherwise.

    Rules:
    - Paths outside any Git checkout (for example temporary directories or an
      external private folder) are allowed.
    - Inside a Git checkout, a tracked file (directly, through a symlink or
      through a hard link) or a non-ignored path is refused unless
      ``allow_public_source=True`` (explicitly marked public-domain/licensed or
      synthetic output).
    """
    raw = Path(path)
    logical = raw if raw.is_absolute() else (Path.cwd() / raw)
    # Normalize '..' without collapsing the final symlink yet so we check BOTH
    # the symlink path itself and its resolved target.
    logical_norm = Path(os.path.normpath(str(logical)))
    resolved = logical_norm.resolve()
    if allow_public_source:
        return logical_norm

    candidates: list[tuple[Path, Path]] = []
    explicit_repo = Path(repo).resolve() if repo is not None else None
    for candidate in (logical_norm, resolved):
        root = explicit_repo if (explicit_repo is not None and _is_within(candidate, explicit_repo)) else _find_git_root(candidate)
        if root is not None:
            root_resolved = root.resolve()
            if _is_within(candidate, root_resolved):
                candidates.append((root_resolved, candidate))
            elif _is_within(candidate, root):
                candidates.append((root, candidate))

    seen: set[tuple[Path, str]] = set()
    for root, candidate in candidates:
        rel_posix = candidate.relative_to(root).as_posix()
        key = (root, rel_posix)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file() and candidate.stat().st_nlink > 1:
            raise PrivateOutputPathError(
                f"Refusing to write raw private output to {rel_posix!r}: the file has a second "
                "hard link, which can be a tracked file. Delete it or choose another name."
            )
        if _is_git_tracked(root, rel_posix):
            raise PrivateOutputPathError(
                f"Refusing to write raw private output to Git-tracked path {rel_posix!r}. "
                f"Write to a gitignored path under {PRIVATE_OUTPUT_SUBDIR.as_posix()}/ "
                "or outside the repository. For public text, record the input file and its "
                f"licence in {SOURCE_REGISTER.as_posix()} or mark it \"synthetic\": true."
            )
        if not _is_git_ignored(root, rel_posix):
            raise PrivateOutputPathError(
                f"Refusing to write raw private output to non-ignored repository path {rel_posix!r}. "
                f"Write to a gitignored path under {PRIVATE_OUTPUT_SUBDIR.as_posix()}/ "
                "or outside the repository. For public text, record the input file and its "
                f"licence in {SOURCE_REGISTER.as_posix()} or mark it \"synthetic\": true."
            )
    return logical_norm


def require_private_file(path: str | Path, *, label: str | None = None) -> Path:
    """Return *path* if it exists on disk, or stop loudly explaining it is local-only."""
    target = Path(path)
    if not target.is_file():
        desc = f"{label} ({target})" if label else str(target)
        raise PrivateInputUnavailableError(
            f"Private input is not available: {desc}. "
            "Private book text and raw local datasets are kept out of Git under Rule 27; "
            "supply the local file path explicitly to run this script."
        )
    return target


def require_private_json(
    path: str | Path,
    *,
    required_keys: tuple[str, ...] = (),
    require_list_key: str | None = None,
    reject_synthetic: bool = False,
    label: str | None = None,
) -> Any:
    """Load a private JSON input or stop loudly if missing, counts-only, or incomplete."""
    target = require_private_file(path, label=label)
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        desc = f"{label} ({target})" if label else str(target)
        raise PrivateInputUnavailableError(f"Private input is unreadable: {desc}: {exc}") from exc

    desc = f"{label} ({target})" if label else str(target)
    if is_counts_only_summary(document):
        raise PrivateInputUnavailableError(
            f"Private rows are not in the public repository: {desc} holds counts only. "
            "Supply a local private copy explicitly to run this script."
        )
    if reject_synthetic and isinstance(document, dict) and document.get("synthetic") is True:
        raise PrivateInputUnavailableError(
            f"Private fixture is not in the public repository: {desc} is synthetic. "
            "Supply a local private fixture explicitly to run this script."
        )
    if require_list_key is not None:
        if not isinstance(document, dict) or not isinstance(document.get(require_list_key), list) or not document[require_list_key]:
            raise PrivateInputUnavailableError(
                f"Private input {desc} does not contain a non-empty {require_list_key!r} list."
            )
    if required_keys:
        if not isinstance(document, dict):
            raise PrivateInputUnavailableError(
                f"Private input {desc} must be a JSON object with keys {list(required_keys)}."
            )
        missing = [key for key in required_keys if key not in document]
        if missing:
            raise PrivateInputUnavailableError(
                f"Private input {desc} is missing required key(s): {', '.join(missing)}."
            )
    return document

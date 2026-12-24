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

import json
import os
from pathlib import Path
import subprocess
from typing import Any

REPO = Path(__file__).resolve().parents[2]
PRIVATE_OUTPUT_SUBDIR = Path("ab_test_runtime") / "local_only"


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
    return env


def _is_git_tracked(repo_root: Path, rel_posix: str) -> bool:
    try:
        res = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", rel_posix],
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
    stderr = res.stderr.decode("utf-8", errors="replace").lower()
    if "did not match any file" in stderr:
        return False
    raise PrivateOutputPathError(
        f"Cannot verify tracked state of {rel_posix!r}: {stderr.strip() or f'exit {res.returncode}'}"
    )


def _is_git_ignored(repo_root: Path, rel_posix: str) -> bool:
    try:
        res = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", "--", rel_posix],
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
    - Inside a Git checkout, any tracked file (directly or through a symlink)
      is always refused.
    - Inside a Git checkout, a non-ignored path is refused unless
      ``allow_public_source=True`` (explicitly marked public-domain/licensed or
      synthetic output).
    """
    raw = Path(path)
    logical = raw if raw.is_absolute() else (Path.cwd() / raw)
    # Normalize '..' without collapsing the final symlink yet so we check BOTH
    # the symlink path itself and its resolved target.
    logical_norm = Path(os.path.normpath(str(logical)))
    resolved = logical_norm.resolve()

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
        if _is_git_tracked(root, rel_posix):
            raise PrivateOutputPathError(
                f"Refusing to write raw private output to Git-tracked path {rel_posix!r}. "
                f"Write to a gitignored path under {PRIVATE_OUTPUT_SUBDIR.as_posix()}/ "
                "or outside the repository."
            )
        if not allow_public_source and not _is_git_ignored(root, rel_posix):
            raise PrivateOutputPathError(
                f"Refusing to write raw private output to non-ignored repository path {rel_posix!r}. "
                f"Write to a gitignored path under {PRIVATE_OUTPUT_SUBDIR.as_posix()}/ "
                "or outside the repository."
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

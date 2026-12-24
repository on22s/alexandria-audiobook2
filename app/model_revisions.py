"""Single source of pinned Hugging Face model revisions for the app."""
from contextlib import suppress
from functools import lru_cache
import json
import os
from pathlib import Path
import re

_REVISIONS_PATH = Path(__file__).resolve().parent / "model_revisions.json"
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


@lru_cache(maxsize=1)
def get_model_revisions():
    """Return a copy of the validated {repo_id: 40-hex commit SHA} mapping."""
    raw = json.loads(_REVISIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("model_revisions.json must be a JSON object")
    validated = {}
    for repo_id, revision in raw.items():
        if not isinstance(repo_id, str) or not repo_id.strip():
            raise ValueError(f"Invalid model repo id in model_revisions.json: {repo_id!r}")
        if not isinstance(revision, str) or not _COMMIT_RE.fullmatch(revision):
            raise ValueError(f"Invalid commit revision for {repo_id!r}: {revision!r}")
        validated[repo_id] = revision
    return validated


def get_model_revision(repo_id):
    """Return the pinned 40-hex commit SHA for `repo_id`, or None if unpinned."""
    if not isinstance(repo_id, str) or not repo_id:
        return None
    return get_model_revisions().get(repo_id)


def download_model_snapshot(repo_id, **options):
    """Download `repo_id` at its fixed revision and return its folder.

    Offline, an app version without fixed revisions and mlx-audio look for the revision that
    the cache calls `main`. A download by commit does not write that name, so this does.
    """
    from huggingface_hub import snapshot_download

    revision = get_model_revision(repo_id)
    # A repo without a fixed revision gets its newest one, as from_pretrained does.
    folder = snapshot_download(repo_id=repo_id, **({"revision": revision} if revision else {}), **options)  # nosec B615
    snapshots = Path(folder).parent
    main = snapshots.parent / "refs" / "main"
    if revision and snapshots.name == "snapshots" and not main.exists():
        part = main.with_name(f"main.{os.getpid()}.tmp")
        try:
            main.parent.mkdir(exist_ok=True)
            # A full disk must not leave an empty name: mlx-audio takes it for a model.
            part.write_text(revision, encoding="utf-8")
            part.replace(main)
        except OSError as error:
            with suppress(OSError):
                part.unlink()
            print(f"  Could not name the downloaded model revision: {type(error).__name__}")
    return folder


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()

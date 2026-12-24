"""Prepare and verify pinned Whisper source and model assets safely."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from subprocess_ownership import run_owned_capture

GIT_PROBE_TIMEOUT_SECONDS = 20
GIT_FETCH_TIMEOUT_SECONDS = 600


def _load_assets(root):
    return json.loads((Path(root) / "whisper_assets.json").read_text(encoding="utf-8"))


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_git(args, *, timeout=GIT_PROBE_TIMEOUT_SECONDS):
    result = run_owned_capture(["git", *args], timeout=timeout, text=True)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        suffix = f": {detail}" if detail else ""
        raise ValueError(f"Git command failed while preparing whisper.cpp{suffix}")
    return result


def _fetch_and_checkout(source, repo, commit, *, add_remote):
    if add_remote:
        _run_git(["-C", str(source), "remote", "add", "origin", repo])
    _run_git(["-C", str(source), "fetch", "--depth", "1", "origin", commit],
             timeout=GIT_FETCH_TIMEOUT_SECONDS)
    _run_git(["-C", str(source), "checkout", "--detach", "FETCH_HEAD"],
             timeout=GIT_FETCH_TIMEOUT_SECONDS)


def prepare_whisper_source(root):
    """Ensure whisper.cpp is at the pinned commit without deleting user work.

    Returns 'ready' when already complete (no network fetch), 'cloned' for a
    fresh checkout, or 'recovered' when finishing an interrupted init/fetch.
    """
    root = Path(root)
    assets = _load_assets(root)
    source = root / "whisper.cpp"
    repo = assets["source_repo"]
    commit = assets["source_commit"]

    if source.is_symlink():
        raise ValueError(
            "Whisper source path whisper.cpp is a symbolic link; remove or move it and rerun Install."
        )

    if not source.exists():
        _run_git(["init", str(source)])
        _fetch_and_checkout(source, repo, commit, add_remote=True)
        return "cloned"

    if not source.is_dir():
        raise ValueError(
            "Whisper source path whisper.cpp is not a folder; remove or move it and rerun Install."
        )

    if not (source / ".git").exists():
        if any(source.iterdir()):
            raise ValueError(
                "Whisper source folder whisper.cpp is not a git checkout and contains files; "
                "remove or move it if you have no changes there and rerun Install."
            )
        _run_git(["init", str(source)])
        _fetch_and_checkout(source, repo, commit, add_remote=True)
        return "cloned"

    head_result = run_owned_capture(["git", "-C", str(source), "rev-parse", "--verify", "HEAD"],
                                    timeout=GIT_PROBE_TIMEOUT_SECONDS, text=True)
    if head_result.returncode == 0:
        if head_result.stdout.strip() != commit:
            raise ValueError(
                "Whisper source commit differs from its pinned release; "
                "remove or restore whisper.cpp and rerun Install."
            )
        diff = run_owned_capture(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--"],
                                 timeout=GIT_PROBE_TIMEOUT_SECONDS)
        if diff.returncode != 0:
            raise ValueError('Whisper source contains tracked changes; restore it before building.')
        return "ready"

    if head_result.returncode != 0:
        entries = [entry.name for entry in source.iterdir() if entry.name != '.git']
        if entries:
            raise ValueError(
                "Whisper source folder whisper.cpp is incomplete and contains files; "
                "remove it if you have no changes there and rerun Install."
            )
        remote_result = run_owned_capture(
            ["git", "-C", str(source), "remote", "get-url", "origin"],
            timeout=GIT_PROBE_TIMEOUT_SECONDS, text=True,
        )
        if remote_result.returncode != 0:
            add_remote = True
        elif remote_result.stdout.strip() == repo:
            add_remote = False
        else:
            raise ValueError(
                "Whisper source folder whisper.cpp points to a different git remote; "
                "remove or move it and rerun Install."
            )
        _fetch_and_checkout(source, repo, commit, add_remote=add_remote)
        return "recovered"


def prepare_whisper_model(root):
    """Return 'ready' if the pinned model matches its checksum, else 'download'."""
    root = Path(root)
    assets = _load_assets(root)
    model = root / "models" / "whisper.cpp" / assets["model_filename"]
    if model.is_symlink():
        raise ValueError(
            "Whisper model path is a symbolic link; remove or move it and rerun Install."
        )
    if model.is_file():
        if _sha256_file(model) == assets['model_sha256']:
            return 'ready'
        return "download"
    if model.exists():
        raise ValueError(
            "Whisper model path is not a regular file; remove or move it and rerun Install."
        )
    return "download"


def prepare_whisper_assets(root):
    source_status = prepare_whisper_source(root)
    model_status = prepare_whisper_model(root)
    return {"source_status": source_status, "model_status": model_status}


def verify_whisper_assets(root):
    root = Path(root)
    assets = _load_assets(root)
    source = root / "whisper.cpp"
    if source.is_symlink():
        raise ValueError(
            "Whisper source path whisper.cpp is a symbolic link; remove or move it and rerun Install."
        )
    if not source.exists():
        raise ValueError("Whisper source folder whisper.cpp is missing; rerun Install.")
    if not source.is_dir() or not (source / ".git").exists():
        raise ValueError(
            "Whisper source folder whisper.cpp is not a git checkout; remove or move it and rerun Install."
        )
    result = run_owned_capture(["git", "-C", str(source), "rev-parse", "HEAD"],
                               timeout=GIT_PROBE_TIMEOUT_SECONDS, text=True)
    if result.returncode != 0:
        raise ValueError(
            'Whisper source folder whisper.cpp has no checked-out commit '
            '(an earlier install stopped partway); rerun Install.'
        )
    if result.stdout.strip() != assets["source_commit"]:
        raise ValueError("Whisper source commit differs from its pinned release; reinstall the source.")
    if run_owned_capture(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--"],
                         timeout=GIT_PROBE_TIMEOUT_SECONDS).returncode != 0:
        raise ValueError("Whisper source contains tracked changes; restore it before building.")
    model = root / "models" / "whisper.cpp" / assets["model_filename"]
    digest = _sha256_file(model)
    if digest != assets["model_sha256"]:
        raise ValueError("Whisper model checksum mismatch; remove the invalid model and rerun Install.")
    return {"source_commit": assets["source_commit"], "model_sha256": digest}


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        if args == ["--prepare"]:
            status = prepare_whisper_assets(root)
            print(f"whisper_source_status: {status['source_status']}")
            print(f"whisper_model_status: {status['model_status']}")
            return 0
        if not args:
            print(json.dumps(verify_whisper_assets(root)))
            return 0
        raise ValueError("Usage: verify_whisper_assets.py [--prepare]")
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

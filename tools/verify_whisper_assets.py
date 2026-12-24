"""Prepare and verify pinned Whisper source and model assets safely."""
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from subprocess_ownership import run_owned_capture

GIT_PROBE_TIMEOUT_SECONDS = 20
# Only this script makes this folder. The name is as long as "whisper.cpp", so no
# file in it gets a longer path than Windows allows, and .gitignore covers it.
UNFINISHED_SOURCE = ".whispertmp"
# All that 'git init', 'remote add' and 'fetch' write. A branch, a stash, an index
# or a hook of the user is not in the list.
_STOPPED_FETCH_FILE = re.compile(
    r"HEAD|config|description|FETCH_HEAD|shallow(_\w+)?|[^/]+\.lock|info/exclude|hooks/[^/]+\.sample|objects/.+")
_JUNCTION_TAG = 0xA0000003


def _load_assets(root):
    return json.loads((Path(root) / "whisper_assets.json").read_text(encoding="utf-8"))


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_git_step(step, *args):
    """Show git's own progress and set no time limit: a slow download still moves, and Stop ends it.

    Git must not clean up in the background: it would still use the folder while it gets its name."""
    result = subprocess.run(["git", "-c", "maintenance.auto=false", "-c", "gc.auto=0", *args])
    if result.returncode != 0:
        raise ValueError(
            f"'git {step}' for whisper.cpp stopped with code {result.returncode}; its own message is above. "
            "Check the internet connection and the free disk space, then click Install again."
        )


def _is_link(path):
    """True for a Windows junction too, which is_symlink() does not report."""
    # AFTER-PY310: use os.path.isjunction (3.12)
    return os.path.islink(path) or getattr(os.lstat(path), "st_reparse_tag", 0) == _JUNCTION_TAG


def _repeat_while_busy(action):
    """Another program can use the files for a moment: a virus scanner on Windows, or a git that still ends."""
    for wait_seconds in (0.5, 1, 2, 4, 8):
        try:
            return action()
        except OSError:
            time.sleep(wait_seconds)
    return action()


def _delete_folder(folder):
    if not os.path.lexists(folder):
        return
    if _is_link(folder) or not folder.is_dir():
        raise ValueError(f"{folder} is not a folder that Install made; rename or delete it and click Install again.")

    def delete():
        # Git makes its object files read-only, and Windows refuses to delete those.
        for parent, _folders, files in os.walk(folder):
            for name in files:
                path = os.path.join(parent, name)
                if not os.path.islink(path):
                    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
        if folder.exists():
            shutil.rmtree(folder)

    _repeat_while_busy(delete)


def _fetch_source(root, source, repo, commit):
    """Only a finished checkout gets the name whisper.cpp, so a stop at any moment blocks nothing."""
    unfinished = root / UNFINISHED_SOURCE
    _delete_folder(unfinished)
    _run_git_step("init", "init", "--quiet", str(unfinished))
    _run_git_step("remote", "-C", str(unfinished), "remote", "add", "origin", repo)
    _run_git_step("fetch", "-C", str(unfinished), "fetch", "--progress", "--depth", "1", "origin", commit)
    _run_git_step("checkout", "-C", str(unfinished), "checkout", "--detach", "FETCH_HEAD")
    _repeat_while_busy(lambda: os.rename(unfinished, source))


def _is_stopped_fetch(source):
    """True if the folder holds only what an older Install left when it was stopped before the checkout."""
    if _is_link(source) or not source.is_dir() or any(entry.name != ".git" for entry in source.iterdir()):
        return False
    git = source / ".git"
    if not os.path.lexists(git):
        return True
    if _is_link(git) or not git.is_dir():
        return False
    return all(_STOPPED_FETCH_FILE.fullmatch((Path(parent) / name).relative_to(git).as_posix())
               for parent, _folders, files in os.walk(git) for name in files)


def _has_other_remote(source, repo):
    """Read the file: git itself would climb to Alexandria's own repository when .git is incomplete."""
    config = source / ".git" / "config"
    if not config.is_file():
        return False
    lines = config.read_text(encoding="utf-8", errors="replace").splitlines()
    urls = [value.strip() for name, _, value in (line.partition("=") for line in lines) if name.strip() == "url"]
    return any(url != repo for url in urls)


def _get_source_problem(source, commit):
    """-> why whisper.cpp is not the unchanged pinned checkout, or None. A link to one is as good."""
    if not source.is_dir():
        return "is a link to a folder that is missing" if _is_link(source) else "is not a folder"
    if not (source / ".git").exists():
        return "is not a git checkout"
    git = ["git", "-C", str(source), "--git-dir=.git"]
    head = run_owned_capture([*git, "rev-parse", "--verify", "HEAD"], timeout=GIT_PROBE_TIMEOUT_SECONDS, text=True)
    if head.returncode != 0:
        return "has no checked-out commit, because an earlier Install was stopped"
    if head.stdout.strip() != commit:
        return "is a checkout whose commit differs from the pinned release"
    if run_owned_capture([*git, "diff", "--quiet", "HEAD", "--"], timeout=GIT_PROBE_TIMEOUT_SECONDS).returncode != 0:
        return "contains tracked changes"
    return None


def _raise_source_problem(source, problem):
    raise ValueError(
        f"The Whisper source {source} {problem}. Install does not change it, because it may hold your own work. "
        "Rename it, or delete it if you don't need it, and click Install again."
    )


def prepare_whisper_source(root):
    """Ensure whisper.cpp is at the pinned commit without deleting user work.

    Returns 'ready' when already complete (no network fetch), 'cloned' for a
    fresh checkout, or 'recovered' when it replaced an interrupted one.
    """
    root = Path(root)
    assets = _load_assets(root)
    source = root / "whisper.cpp"
    repo, commit = assets["source_repo"], assets["source_commit"]
    status = "cloned"
    if os.path.lexists(source):
        if not _is_stopped_fetch(source):
            problem = _get_source_problem(source, commit)
            if problem:
                _raise_source_problem(source, problem)
            return "ready"
        if _has_other_remote(source, repo):
            _raise_source_problem(source, "points to a different git remote")
        status = "recovered"
        _delete_folder(source)
    _fetch_source(root, source, repo, commit)
    return status


def _is_stopped_download(model, assets):
    """True if the file can be the beginning of the pinned model, which the download then continues."""
    if _is_link(model) or not model.is_file() or model.stat().st_size >= assets["model_size"]:
        return False
    header = bytes.fromhex(assets["model_header"])
    with model.open("rb") as handle:
        return header.startswith(handle.read(len(header)))


def prepare_whisper_model(root):
    """Return 'ready' if the pinned model matches its checksum, else 'download'."""
    root = Path(root)
    assets = _load_assets(root)
    model = root / "models" / "whisper.cpp" / assets["model_filename"]
    if model.is_file() and _sha256_file(model) == assets["model_sha256"]:
        return "ready"
    if not os.path.lexists(model) or _is_stopped_download(model, assets):
        return "download"
    raise ValueError(
        f"{model} is not the Whisper model that Alexandria uses (checksum mismatch). "
        "Rename it, or delete it if you don't need it, and click Install again."
    )


def prepare_whisper_assets(root):
    source_status = prepare_whisper_source(root)
    model_status = prepare_whisper_model(root)
    return {"source_status": source_status, "model_status": model_status}


def verify_whisper_assets(root):
    root = Path(root)
    assets = _load_assets(root)
    source = root / "whisper.cpp"
    if not os.path.lexists(source):
        raise ValueError("Whisper source folder whisper.cpp is missing; click Install.")
    problem = _get_source_problem(source, assets["source_commit"])
    if problem:
        _raise_source_problem(source, problem)
    model = root / "models" / "whisper.cpp" / assets["model_filename"]
    digest = _sha256_file(model)
    if digest != assets["model_sha256"]:
        raise ValueError(
            f"Whisper model checksum mismatch: {model} is damaged or incomplete. Delete it and click Install again.")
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
    except ValueError as error:
        message = str(error)
    except (OSError, subprocess.SubprocessError) as error:
        message = f"{error}. Close other programs that use the Alexandria folder, then click Install again."
    # Pinokio stops the Install at the word "Error:" in the window, not at the exit code.
    print(f"Error: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

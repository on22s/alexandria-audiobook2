"""Standard-library-only build identities for benchmark worker probes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path, PureWindowsPath
import platform
import stat
import subprocess

from runtime_info import get_runtime_info

# Include stage workers and their root helpers, including legacy worker locations.
BENCHMARK_SOURCE_PATHS = ("app", ":(top,glob)*.py", "tools/voice_lab")
UNTRACKED_HASH_CHUNK_BYTES = 64 * 1024
MAX_UNTRACKED_FILE_BYTES = 16 * 1024 * 1024
MAX_UNTRACKED_TOTAL_BYTES = 64 * 1024 * 1024
_NAME_SURROGATE_TAG_BIT = 0x20000000
_SUPPORTS_DIR_FD = (
    os.name != "nt"
    and os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks
    and os.readlink in os.supports_dir_fd
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
)


def _stat_no_follow(path, *, dir_fd: int | None = None) -> os.stat_result:
    """Stat an entry without following symlinks, using dir_fd when supplied."""
    if dir_fd is not None:
        return os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
    return os.lstat(path)


def _is_link_stat(info: os.stat_result) -> bool:
    """Return True for symlinks and Windows name-surrogate reparse points."""
    return bool(
        stat.S_ISLNK(info.st_mode)
        or (getattr(info, "st_reparse_tag", 0) & _NAME_SURROGATE_TAG_BIT)
    )


def _display_relative_path(raw_path: bytes) -> str:
    return raw_path.decode("utf-8", "replace")


def _parse_untracked_paths(stdout: bytes | str) -> list[bytes]:
    if isinstance(stdout, bytes):
        entries = stdout.split(b"\x00") if b"\x00" in stdout else stdout.splitlines()
        return sorted(entry for entry in entries if entry)
    entries = stdout.split("\x00") if "\x00" in stdout else stdout.splitlines()
    return sorted(entry.encode("utf-8", "surrogateescape") for entry in entries if entry)


def _split_relative_parts(raw_path: bytes) -> tuple[list[bytes], bool]:
    display = _display_relative_path(raw_path)
    if not raw_path or b"\x00" in raw_path or raw_path.startswith(b"/"):
        raise ValueError(f"invalid untracked benchmark path: {display}")
    had_trailing_slash = raw_path.endswith(b"/")
    trimmed = raw_path[:-1] if had_trailing_slash else raw_path
    if not trimmed:
        raise ValueError(f"invalid untracked benchmark path: {display}")
    parts = trimmed.split(b"/")
    if any(part in (b"", b".", b"..") for part in parts):
        raise ValueError(f"invalid untracked benchmark path: {display}")
    if os.name == "nt" and (b"\\" in trimmed or PureWindowsPath(display).drive):
        raise ValueError(f"invalid untracked benchmark path: {display}")
    return parts, had_trailing_slash


def _stream_hash_open_fd(
    fd: int,
    expected_stat: os.stat_result,
    display_path: str,
    max_file_bytes: int,
    remaining_total_bytes: int,
) -> tuple[int, bytes]:
    """Verify an opened descriptor is a bounded regular file and stream-hash it."""
    try:
        try:
            opened = os.fstat(fd)
        except OSError as error:
            raise ValueError(
                f"untracked benchmark file could not be read: {display_path}"
            ) from error
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError(
                f"untracked benchmark entry is not a regular file: {display_path}"
            )
        if expected_stat.st_ino and (
            opened.st_dev != expected_stat.st_dev
            or opened.st_ino != expected_stat.st_ino
        ):
            raise ValueError(
                f"untracked benchmark file changed during identity scan: {display_path}"
            )
        if opened.st_size > max_file_bytes:
            raise ValueError(
                f"untracked benchmark file exceeds {max_file_bytes}-byte limit: {display_path}"
            )
        if opened.st_size > remaining_total_bytes:
            raise ValueError(
                f"untracked benchmark files exceed total size limit: {display_path}"
            )
        handle = os.fdopen(fd, "rb")
        fd = -1
    finally:
        if fd >= 0:
            os.close(fd)

    file_digest = hashlib.sha256()
    file_bytes = 0
    budget = min(max_file_bytes, remaining_total_bytes)
    with handle:
        while True:
            chunk_limit = min(UNTRACKED_HASH_CHUNK_BYTES, budget - file_bytes + 1)
            try:
                chunk = handle.read(chunk_limit)
            except OSError as error:
                raise ValueError(
                    f"untracked benchmark file could not be read: {display_path}"
                ) from error
            if not chunk:
                break
            file_bytes += len(chunk)
            if file_bytes > max_file_bytes:
                raise ValueError(
                    f"untracked benchmark file exceeds {max_file_bytes}-byte limit: {display_path}"
                )
            if file_bytes > remaining_total_bytes:
                raise ValueError(
                    f"untracked benchmark files exceed total size limit: {display_path}"
                )
            file_digest.update(chunk)
    return file_bytes, file_digest.digest()


def _resolve_untracked_leaf(
    root_dir: str | os.PathLike[str],
    root_fd: int | None,
    parts: list[bytes],
    display: str,
) -> tuple[bytes | Path, int | None]:
    """Traverse intermediate directories without following symlinks or junctions."""
    if root_fd is not None:
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        parent_fd = root_fd
        try:
            for segment in parts[:-1]:
                try:
                    next_fd = os.open(segment, dir_flags, dir_fd=parent_fd)
                except OSError as error:
                    raise ValueError(
                        f"untracked benchmark directory could not be traversed safely: {display}"
                    ) from error
                if parent_fd != root_fd:
                    os.close(parent_fd)
                parent_fd = next_fd
            return parts[-1], parent_fd
        except BaseException:
            if parent_fd != root_fd:
                os.close(parent_fd)
            raise

    try:
        decoded_parts = [
            part.decode("utf-8") if os.name == "nt" else os.fsdecode(part)
            for part in parts
        ]
    except UnicodeDecodeError as error:
        raise ValueError(f"invalid untracked benchmark path: {display}") from error

    cursor = Path(root_dir)
    for segment in decoded_parts[:-1]:
        cursor = cursor / segment
        try:
            inter_info = _stat_no_follow(cursor)
        except OSError as error:
            raise ValueError(
                f"untracked benchmark directory could not be traversed safely: {display}"
            ) from error
        if _is_link_stat(inter_info) or not stat.S_ISDIR(inter_info.st_mode):
            raise ValueError(
                f"untracked benchmark directory could not be traversed safely: {display}"
            )
    return cursor / decoded_parts[-1], None


def _read_untracked_entry(
    root_dir: str | os.PathLike[str],
    root_fd: int | None,
    raw_path: bytes,
    parts: list[bytes],
    had_trailing_slash: bool,
    remaining_total_bytes: int,
) -> tuple[bytes, bytes, int] | None:
    """Inspect and hash one untracked entry without following symlinks or blocking."""
    display = _display_relative_path(raw_path)
    leaf, parent_fd = _resolve_untracked_leaf(root_dir, root_fd, parts, display)
    try:
        try:
            info = _stat_no_follow(leaf, dir_fd=parent_fd)
        except OSError as error:
            raise ValueError(
                f"untracked benchmark entry changed or could not be read: {display}"
            ) from error

        if _is_link_stat(info):
            try:
                if isinstance(leaf, bytes):
                    target: bytes | str = os.readlink(leaf, dir_fd=parent_fd) if parent_fd is not None else os.readlink(leaf)
                else:
                    target = os.readlink(leaf, dir_fd=parent_fd) if parent_fd is not None else os.readlink(leaf)
            except OSError as error:
                raise ValueError(
                    f"untracked benchmark symlink changed or could not be read: {display}"
                ) from error
            if isinstance(target, bytes):
                target_bytes = target
            elif os.name == "nt":
                target_bytes = target.encode("utf-8", "surrogateescape")
            else:
                target_bytes = os.fsencode(target)
            return b"symlink", target_bytes, 0

        if stat.S_ISDIR(info.st_mode):
            return None

        if had_trailing_slash or not stat.S_ISREG(info.st_mode):
            raise ValueError(
                f"untracked benchmark entry is not a regular file or symlink: {display}"
            )

        if info.st_size > MAX_UNTRACKED_FILE_BYTES:
            raise ValueError(
                f"untracked benchmark file exceeds {MAX_UNTRACKED_FILE_BYTES}-byte limit: {display}"
            )
        if info.st_size > remaining_total_bytes:
            raise ValueError(
                f"untracked benchmark files exceed total size limit: {display}"
            )

        file_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            fd = os.open(leaf, file_flags, dir_fd=parent_fd) if parent_fd is not None else os.open(leaf, file_flags)
        except OSError as error:
            raise ValueError(
                f"untracked benchmark file changed or could not be opened safely: {display}"
            ) from error

        file_bytes, content_digest = _stream_hash_open_fd(
            fd, info, display, MAX_UNTRACKED_FILE_BYTES, remaining_total_bytes
        )
        if parent_fd is None:
            # A parent swapped for a link since the first walk would have led outside.
            _resolve_untracked_leaf(root_dir, None, parts, display)
            try:
                after_info = _stat_no_follow(leaf)
            except OSError as error:
                raise ValueError(
                    f"untracked benchmark file changed during identity scan: {display}"
                ) from error
            if _is_link_stat(after_info) or (
                info.st_ino
                and (after_info.st_dev != info.st_dev or after_info.st_ino != info.st_ino)
            ):
                raise ValueError(
                    f"untracked benchmark file changed during identity scan: {display}"
                )
        return b"file", content_digest, file_bytes
    finally:
        if parent_fd is not None and parent_fd != root_fd:
            os.close(parent_fd)


def _get_local_worktree_identity(root_dir):
    """Fingerprint tracked edits and untracked benchmark source used by a run."""
    with ThreadPoolExecutor(max_workers=3) as probes:
        status_probe = probes.submit(
            subprocess.run,
            ["git", "-C", str(root_dir), "status", "--porcelain=v1", "--", *BENCHMARK_SOURCE_PATHS],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=20, check=False,
        )
        diff_probe = probes.submit(
            subprocess.run,
            ["git", "-C", str(root_dir), "diff", "--binary", "HEAD", "--", *BENCHMARK_SOURCE_PATHS],
            capture_output=True, timeout=20, check=False,
        )
        untracked_probe = probes.submit(
            subprocess.run,
            ["git", "-C", str(root_dir), "ls-files", "-z", "--others", "--exclude-standard",
             "--", *BENCHMARK_SOURCE_PATHS],
            capture_output=True, timeout=20, check=False,
        )
        status = status_probe.result()
        diff = diff_probe.result()
        untracked = untracked_probe.result()
    if status.returncode or diff.returncode or untracked.returncode:
        raise ValueError("local git worktree could not be identified")

    digest = hashlib.sha256()

    def add_field(value: bytes) -> None:
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)

    status_bytes = status.stdout.encode("utf-8") if isinstance(status.stdout, str) else status.stdout
    diff_bytes = diff.stdout.encode("utf-8") if isinstance(diff.stdout, str) else diff.stdout
    add_field(status_bytes)
    add_field(diff_bytes)

    untracked_paths = _parse_untracked_paths(untracked.stdout)
    if untracked_paths:
        total_untracked_bytes = 0
        root_fd: int | None = None
        if _SUPPORTS_DIR_FD:
            try:
                root_fd = os.open(
                    os.fsencode(root_dir),
                    os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0),
                )
            except OSError as error:
                raise ValueError("local git worktree could not be identified") from error
        try:
            for raw_path in untracked_paths:
                parts, had_trailing_slash = _split_relative_parts(raw_path)
                entry = _read_untracked_entry(
                    root_dir, root_fd, raw_path, parts, had_trailing_slash,
                    MAX_UNTRACKED_TOTAL_BYTES - total_untracked_bytes,
                )
                if entry is None:
                    continue
                kind, payload, file_bytes = entry
                total_untracked_bytes += file_bytes
                add_field(kind)
                add_field(raw_path)
                if kind == b"file":
                    add_field(file_bytes.to_bytes(8, "big"))
                add_field(payload)
        finally:
            if root_fd is not None:
                os.close(root_fd)

    return {"dirty": bool(status.stdout.strip()), "sha256": digest.hexdigest()}


def get_benchmark_runtime_observations(root_dir):
    """Observe this interpreter and actual Git checkout without importing ML."""
    runtime = get_runtime_info(str(root_dir))
    revision = subprocess.run(
        ["git", "-C", str(root_dir), "rev-parse", "HEAD"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=20, check=False,
    )
    if revision.returncode:
        raise ValueError("benchmark worker git revision could not be identified")
    return {"hostname": platform.node(), "python_version": runtime["python"],
            "platform": runtime["platform"], "packages": runtime["packages"],
            "git_commit": revision.stdout.strip(),
            "worktree": _get_local_worktree_identity(root_dir)}

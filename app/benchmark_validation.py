"""Shared read-only validation for benchmark execution inputs."""

import os
from pathlib import PureWindowsPath
import posixpath
import re
from utils import is_path_inside
from lora_evidence import get_file_sha256
from speaker_identity import get_normalized_speaker_label


_SSH_ALIAS_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,254}\Z")
_DIGEST_TOKEN_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")


def _has_control_or_nul(value: str) -> bool:
    """Return True if value contains NUL or any ASCII control character."""
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def validate_benchmark_ssh_alias(ssh_alias) -> str:
    """Require a literal SSH host alias safe against ssh/scp option or URI injection."""
    if not isinstance(ssh_alias, str) or not _SSH_ALIAS_RE.fullmatch(ssh_alias):
        raise ValueError(
            "Invalid SSH host alias: use a Host name from ~/.ssh/config, without user@ or a port")
    return ssh_alias


def validate_remote_digest_token(digest, description="benchmark digest") -> str:
    """Require an ASCII digest token safe for remote staging paths under SFTP and legacy scp."""
    if not isinstance(digest, str) or not _DIGEST_TOKEN_RE.fullmatch(digest):
        raise ValueError(f"{description} must be an ASCII alphanumeric digest token")
    return digest


def validate_benchmark_relative_path(name, *, allow_dot=False, allow_backslash=True,
                                     description="benchmark path") -> str:
    """Require a relative path with no drive, UNC, root, traversal, or control chars.

    "./clip.wav", "wavs//clip.wav" and "dataset/" name the same file as their plain
    form and cannot leave the root, so they stay valid, as they are for training.
    """
    if not isinstance(name, str) or not name or _has_control_or_nul(name):
        raise ValueError(f"{description} must be a safe relative path")
    if os.path.isabs(name) or name.startswith(("/", "\\")):
        raise ValueError(f"{description} must be a safe relative path")
    win_path = PureWindowsPath(name)
    if win_path.drive or win_path.root:
        raise ValueError(f"{description} must be a safe relative path")
    if not allow_backslash and "\\" in name:
        raise ValueError(f"{description} must be a safe relative path")
    normalized = name.replace("\\", "/") if allow_backslash else name
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if ".." in parts or (not parts and not allow_dot):
        raise ValueError(f"{description} must be a safe relative path")
    return name


def validate_remote_posix_path(path, *, description="remote path") -> str:
    """Require a normalized absolute POSIX path with no traversal, backslash, or control chars."""
    if (not isinstance(path, str) or not path
            or _has_control_or_nul(path) or "\\" in path
            or not path.startswith("/")
            or any(part in ("", ".", "..") for part in path[1:].split("/"))
            or posixpath.normpath(path) != path):
        raise ValueError(f"{description} must be a clean absolute POSIX path")
    return path


def get_remote_staging_path(remote_root, relative_path) -> str:
    """Join a validated POSIX staging root and relative path without allowing escape."""
    validate_remote_posix_path(remote_root, description="remote staging root")
    validate_benchmark_relative_path(
        relative_path, allow_dot=False, allow_backslash=False,
        description="remote staging path",
    )
    remote_path = posixpath.normpath(posixpath.join(remote_root, relative_path))
    if not remote_path.startswith(remote_root + "/"):
        raise ValueError("remote staging path escapes its staging root")
    return remote_path


def get_benchmark_file_path(root, name, *, allow_absolute=False):
    """Resolve an existing fixture file without allowing it outside its root."""
    if not isinstance(name, str) or not name or _has_control_or_nul(name):
        raise ValueError("benchmark file is outside the project or missing")
    if not allow_absolute:
        try:
            validate_benchmark_relative_path(
                name, allow_dot=False, allow_backslash=True, description="benchmark file"
            )
        except ValueError as exc:
            raise ValueError("benchmark file is outside the project or missing") from exc
    path = os.path.realpath(os.path.join(root, name))
    if not is_path_inside(path, root) or not os.path.isfile(path):
        raise ValueError("benchmark file is outside the project or missing")
    return path


def get_benchmark_directory_path(root, name, *, allow_absolute=False):
    """Resolve an existing fixture directory within its invocation root."""
    if not isinstance(name, str) or not name or _has_control_or_nul(name):
        raise ValueError("benchmark directory is outside the project or missing")
    if not allow_absolute:
        try:
            validate_benchmark_relative_path(
                name, allow_dot=True, allow_backslash=True, description="benchmark directory"
            )
        except ValueError as exc:
            raise ValueError("benchmark directory is outside the project or missing") from exc
    path = os.path.realpath(os.path.join(root, name))
    if not is_path_inside(path, root) or not os.path.isdir(path):
        raise ValueError("benchmark directory is outside the project or missing")
    return path


def get_benchmark_verified_file_path(root, name, expected_sha256, description, *, allow_absolute=False):
    """Resolve a contained fixture file and verify its declared byte identity."""
    path = get_benchmark_file_path(root, name, allow_absolute=allow_absolute)
    if get_file_sha256(path) != expected_sha256:
        raise ValueError(f"{description} hash changed")
    return path


def get_benchmark_training_audio_path(root, relative):
    """Apply the existing training member-name policy and shared containment."""
    if (not isinstance(relative, str) or not relative or os.path.isabs(relative)
            or os.path.normpath(relative).split(os.sep)[0] == '..'):
        raise ValueError(f"unsafe training audio path: {relative!r}")
    try:
        return get_benchmark_file_path(root, relative)
    except ValueError as exc:
        raise ValueError(f"unsafe training audio path: {relative!r}") from exc


def get_benchmark_archive_audio_path(root, name):
    """Keep portable dedup ZIP member names unchanged and contained."""
    if (not isinstance(name, str) or not name
            or _has_control_or_nul(name)
            or any(char in name for char in ("\\", ":"))
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError(f"unsafe dedup audio member name: {name!r}")
    return get_benchmark_file_path(root, name)


def get_benchmark_artifact_name(name, description="benchmark artifact"):
    """Require one literal path component using the existing TTS name policy."""
    if (not isinstance(name, str) or not name or name in (".", "..")
            or _has_control_or_nul(name)
            or any(char in name for char in ("/", "\\", ":"))):
        raise ValueError(f"{description} must be a literal filename or directory name")
    return name


def get_benchmark_output_path(root, name):
    """Resolve a named output without following an existing destination symlink."""
    name = get_benchmark_artifact_name(name)
    root = os.path.realpath(root)
    path = os.path.join(root, name)
    if os.path.islink(path) or not is_path_inside(path, root):
        raise ValueError("benchmark output path is a symlink or outside the output root")
    return path


def get_adapter_artifact_path(adapter_path, filename):
    """Resolve a fixture artifact without escaping its local or staged adapter."""
    try:
        validate_benchmark_relative_path(
            filename, allow_dot=False, allow_backslash=False,
            description="LoRA adapter artifact path",
        )
    except ValueError as exc:
        raise ValueError("LoRA adapter artifact path is outside the adapter or invalid") from exc
    artifact_path = os.path.realpath(os.path.join(adapter_path, filename))
    if not is_path_inside(artifact_path, adapter_path) or not os.path.isfile(artifact_path):
        raise ValueError(f"LoRA adapter artifact is outside the adapter or missing: {filename}")
    return artifact_path


def get_lora_training_sample_count(value):
    """Return the existing positive-integer training calibration count."""
    if not isinstance(value, int) or value < 1:
        raise ValueError("LoRA training sample_count must be positive")
    return value


def get_lora_training_entries(entries, sample_count):
    """Select the complete admitted workload before staging or launching training."""
    count = get_lora_training_sample_count(sample_count)
    if any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("LoRA training metadata entries must be objects")
    if len(entries) < count:
        raise ValueError("LoRA training dataset has too few samples")
    return entries[:count]


def validate_persona_speakers(speakers):
    """Require at least one speaker before persona discovery or scoring."""
    if (not isinstance(speakers, list) or not speakers
            or any(not isinstance(speaker, str) or not get_normalized_speaker_label(speaker)
                   for speaker in speakers)):
        raise ValueError("persona speakers must be non-empty strings")

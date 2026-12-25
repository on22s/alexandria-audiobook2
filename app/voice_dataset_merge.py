"""Deterministic, provenance-preserving merges for confirmed voice datasets."""

import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import zipfile
import zlib

import numpy as np
import soundfile as sf
from alexandria_zip_publication import ensure_zip_sources_readable

from archive_utils import read_zip_member_bounded
from dataset_metadata import get_training_reference_relative_path

MERGE_VERSION = 7
MAX_METADATA_BYTES = 16 * 1024 * 1024
# The merge writes one provenance row (about 240 to 300 bytes) per clip into its own manifest,
# so this limit must hold a whole narrator or the merge is rebuilt on every run.
MAX_MERGE_MANIFEST_BYTES = MAX_METADATA_BYTES
MAX_REF_TEXT_BYTES = 1 * 1024 * 1024
MAX_AUDIO_MEMBER_BYTES = 64 * 1024 * 1024
MAX_JSON_DEPTH = 64
TEMP_PREFIX = ".merge-"
# zipfile passes on each decompressor's own error. A build can lack lzma, and only 3.14 has zstd.
DAMAGED_ARCHIVE_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) + tuple(
    getattr(module, name) for module, name in ((getattr(zipfile, "lzma", None), "LZMAError"),
                                               (getattr(zipfile, "zstd", None), "ZstdError")) if module)


def _reject_nonfinite_json(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def _parse_finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {raw}")
    return value


def _ensure_json_depth(value, max_depth: int = MAX_JSON_DEPTH) -> None:
    stack = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, dict):
            if depth >= max_depth:
                raise ValueError("JSON nesting depth exceeds limit")
            for child in current.values():
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))
        elif isinstance(current, list):
            if depth >= max_depth:
                raise ValueError("JSON nesting depth exceeds limit")
            for child in current:
                if isinstance(child, (dict, list)):
                    stack.append((child, depth + 1))


def _loads_json_strict(text: str):
    try:
        value = json.loads(
            text,
            parse_constant=_reject_nonfinite_json,
            parse_float=_parse_finite_float,
        )
    except (json.JSONDecodeError, RecursionError, ValueError) as error:
        raise ValueError(str(error)) from error
    _ensure_json_depth(value)
    return value


def _validate_zip_member_name(name, label: str = "archive member") -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if "\x00" in name or "\\" in name:
        raise ValueError(f"{label} must be a safe relative archive path: {name!r}")
    if len(name) >= 2 and name[1] == ":":
        raise ValueError(f"{label} must be a safe relative archive path: {name!r}")
    if any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"{label} must not escape archive root: {name!r}")
    return name


def _read_zip_member(archive: zipfile.ZipFile, name: str, max_bytes: int,
                     *, label: str = "archive member") -> bytes:
    _validate_zip_member_name(name, label=label)
    member = archive.getinfo(name)
    file_type = stat.S_IFMT(member.external_attr >> 16)
    if file_type not in (0, stat.S_IFREG):
        raise ValueError(f"{label} {name!r} is not a regular file")
    return read_zip_member_bounded(archive, name, max_bytes)


def _is_valid_source_records(records) -> bool:
    if not isinstance(records, list):
        return False
    for record in records:
        if not isinstance(record, dict) or set(record) != {"path", "fingerprint"}:
            return False
        if not isinstance(record["path"], str):
            return False
        fingerprint = record["fingerprint"]
        if (not isinstance(fingerprint, dict)
                or set(fingerprint) != {"size", "mtime_ns", "sha256"}):
            return False
        if (type(fingerprint["size"]) is not int
                or type(fingerprint["mtime_ns"]) is not int
                or not isinstance(fingerprint["sha256"], str)):
            return False
    return True


def _get_validated_audio_filepath(entry: dict, entry_index: int) -> str:
    original_path = entry.get("audio_filepath")
    if original_path is None or original_path == "":
        raise ValueError(f"metadata entry {entry_index} has no audio_filepath")
    return _validate_zip_member_name(
        original_path, label=f"metadata entry {entry_index} audio_filepath",
    )


def _get_validated_ref_audio(entry: dict, entry_index: int) -> str | None:
    # The trainer reads an empty value as "no reference" (dataset_metadata.py).
    if entry.get("ref_audio") in (None, ""):
        return None
    return _validate_zip_member_name(
        entry["ref_audio"], label=f"metadata entry {entry_index} ref_audio",
    )


def _fsync_file(path: Path) -> None:
    """Flush a written file to storage before atomic publication."""
    flags = os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"staged merge archive is not a regular file: {path.name}")
        os.fsync(fd)
    finally:
        os.close(fd)


def _sync_directory_best_effort(directory: Path) -> None:
    """Best-effort directory fsync after os.replace on POSIX filesystems."""
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(directory, flags)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def get_source_fingerprint(handle) -> dict:
    """Identify opened bytes without changing the archive reader's position."""
    digest = hashlib.sha256()
    position = handle.tell()
    try:
        handle.seek(0)
        stat = os.fstat(handle.fileno())
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    finally:
        handle.seek(position)
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "sha256": digest.hexdigest()}


def get_file_fingerprint(path: Path) -> dict:
    with path.open("rb") as handle:
        return get_source_fingerprint(handle)


def get_pcm_hash(wav_bytes: bytes) -> str:
    try:
        audio, sample_rate = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    except (RuntimeError, OSError, ValueError) as exc:
        raise ValueError("dataset contains unsupported or malformed audio") from exc
    return get_decoded_pcm_hash(audio, sample_rate)


def get_decoded_pcm_hash(audio, sample_rate) -> str:
    """Identify decoded rate, frame/channel shape and interleaved samples."""
    # Hash the same interleaved little-endian samples without two PCM-sized
    # byte copies. Ensure C order for decoded buffers with unusual strides.
    pcm = np.ascontiguousarray(audio, dtype="<f4")
    digest = hashlib.sha256(f"{sample_rate}:{pcm.shape[0]}:{pcm.shape[1]}:".encode("ascii"))
    digest.update(memoryview(pcm))
    return digest.hexdigest()


def get_source_records(paths: list[Path]) -> list[dict]:
    with ensure_zip_sources_readable(paths):
        return _get_source_records_locked(paths)


def _get_source_records_locked(paths: list[Path]) -> list[dict]:
    return [{"path": str(path.resolve()), "fingerprint": get_file_fingerprint(path)}
            for path in sorted(paths, key=lambda item: str(item))]


def is_reusable_merge(destination: Path, sources: list[dict]) -> bool:
    try:
        if destination.is_symlink() or not destination.is_file():
            return False
        with zipfile.ZipFile(destination) as archive:
            raw = _read_zip_member(
                archive, "merge_manifest.json", MAX_MERGE_MANIFEST_BYTES,
                label="merge_manifest.json",
            )
        manifest = _loads_json_strict(raw.decode("utf-8-sig"))
        if not isinstance(manifest, dict):
            return False
        version = manifest.get("version")
        manifest_sources = manifest.get("sources")
        return (type(version) is int
                and version == MERGE_VERSION
                and _is_valid_source_records(manifest_sources)
                and manifest_sources == sources)
    except (OSError, KeyError, ValueError, *DAMAGED_ARCHIVE_ERRORS):
        return False


def _load_metadata(archive: zipfile.ZipFile, name: str = "metadata.jsonl") -> list[dict]:
    try:
        raw = _read_zip_member(archive, name, MAX_METADATA_BYTES, label=name)
    except KeyError as error:
        raise ValueError(f"source archive has no {name}") from error
    raw = raw.removeprefix(b"\xef\xbb\xbf")
    try:
        # Split the bytes: str.splitlines() also splits at U+2028, U+2029 and U+0085,
        # which JSON allows inside a sentence (#3816).
        lines = [line.decode("utf-8") for line in raw.splitlines()]
    except UnicodeDecodeError as error:
        raise ValueError(f"source archive {name} is not valid UTF-8") from error
    entries = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            entry = _loads_json_strict(line)
        except ValueError as error:
            raise ValueError(f"source archive {name} is invalid JSON on line {line_number}: {error}") from error
        if not isinstance(entry, dict):
            raise ValueError(f"source archive {name} line {line_number} must be a JSON object")
        entries.append(entry)
    return entries


def _get_reference_pair(source, relative):
    """Pair the selected audio with evidence from its owning archive only."""
    entries = _load_metadata(source)
    entry_paths = [_get_validated_audio_filepath(entry, index) for index, entry in enumerate(entries)]
    for index, entry in enumerate(entries):
        _get_validated_ref_audio(entry, index)
    names = set(source.namelist())
    if "train/metadata.jsonl" in names:
        training = _load_metadata(source, "train/metadata.jsonl")
        for index, entry in enumerate(training):
            audio_filepath = entry.get("audio_filepath")
            if audio_filepath not in (None, ""):
                _validate_zip_member_name(
                    audio_filepath, label=f"train metadata entry {index} audio_filepath",
                )
            elif entry.get("audio") not in (None, ""):
                _validate_zip_member_name(
                    entry["audio"], label=f"train metadata entry {index} audio",
                )
            else:
                raise ValueError(f"train metadata entry {index} has no audio_filepath")
            _get_validated_ref_audio(entry, index)
    else:
        training = [entry for entry, path in zip(entries, entry_paths, strict=True)
                    if not path.startswith("val/")]
    try:
        reference = _read_zip_member(
            source, relative, MAX_AUDIO_MEMBER_BYTES, label="reference audio",
        )
    except KeyError as error:
        raise ValueError(f"metadata reference audio is missing: {relative}") from error
    reference_hash = get_pcm_hash(reference)
    effective = (get_training_reference_relative_path(training, "ref.wav" in names)
                 if training else ("ref.wav" if "ref.wav" in names else None))
    is_effective = effective == relative
    if not is_effective and effective is not None:
        try:
            effective_bytes = _read_zip_member(
                source, effective, MAX_AUDIO_MEMBER_BYTES, label="training reference audio",
            )
        except KeyError as error:
            raise ValueError(f"metadata reference audio is missing: {effective}") from error
        is_effective = get_pcm_hash(effective_bytes) == reference_hash
    if is_effective and "ref_text.txt" in names:
        raw_text = _read_zip_member(
            source, "ref_text.txt", MAX_REF_TEXT_BYTES, label="ref_text.txt",
        )
        try:
            text = raw_text.decode("utf-8-sig").strip()
        except UnicodeDecodeError as error:
            raise ValueError("source archive ref_text.txt is not valid UTF-8") from error
        if text:
            return reference, text
    for entry, entry_path in zip(entries, entry_paths, strict=True):
        try:
            entry_audio = _read_zip_member(
                source, entry_path, MAX_AUDIO_MEMBER_BYTES, label="metadata audio",
            )
        except KeyError as error:
            raise ValueError(f"metadata audio is missing: {entry_path}") from error
        if get_pcm_hash(entry_audio) == reference_hash:
            text = entry.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("selected reference has no matching transcript")
            return reference, text
    # Keep the trainer's documented legacy fallback within its own source.
    if is_effective and training and isinstance(training[0].get("text"), str) and training[0]["text"].strip():
        return reference, training[0]["text"]
    raise ValueError("selected reference has no source-owned transcript")


def merge_voice_datasets(paths: list[Path], destination: Path, *, expected_inputs=None) -> dict:
    """Merge within one admitted source generation, retaining the existing merge policy."""
    with ensure_zip_sources_readable(paths, expected_inputs, destination):
        return _merge_voice_datasets_locked(paths, destination)


def _merge_voice_datasets_locked(paths: list[Path], destination: Path) -> dict:
    """Atomically merge confirmed same-speaker ZIPs, removing exact PCM duplicates."""
    if not paths:
        raise ValueError("at least one source archive is required")
    if destination.is_symlink():
        raise ValueError("merge destination must not be a symlink")
    sources = _get_source_records_locked(paths)
    if is_reusable_merge(destination, sources):
        return {"status": "reused", "destination": str(destination)}

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    seen_pcm = {}
    seen_transcripts = {}
    merged_metadata = []
    provenance = []
    duplicate_count = 0
    reference_paths = {}
    root_reference = None
    first_training_reference = None
    reference_sources = contextlib.ExitStack()
    try:
        # A fixed short prefix keeps temp names well under 255 bytes for any
        # valid destination filename while remaining unique across concurrent runs.
        with tempfile.NamedTemporaryFile(
            prefix=TEMP_PREFIX, suffix=".tmp", dir=destination.parent,
            delete=False,
        ) as temporary_handle:
            temporary = Path(temporary_handle.name)
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as output:
            for source_index, source_path in enumerate(sorted(paths, key=lambda item: str(item))):
                source = None
                try:
                    source = zipfile.ZipFile(source_path)
                    if get_source_fingerprint(source.fp) != sources[source_index]["fingerprint"]:
                        raise ValueError("source archive changed before copying samples")
                    if root_reference is None and "ref.wav" in source.namelist():
                        root_reference = (source, "ref.wav")
                        reference_sources.callback(source.close)
                    for entry_index, entry in enumerate(_load_metadata(source)):
                        original_path = _get_validated_audio_filepath(entry, entry_index)
                        ref_audio = _get_validated_ref_audio(entry, entry_index)
                        try:
                            wav_bytes = _read_zip_member(
                                source, original_path, MAX_AUDIO_MEMBER_BYTES,
                                label="metadata audio",
                            )
                        except KeyError as error:
                            raise ValueError(f"metadata audio is missing: {original_path}") from error
                        pcm_hash = get_pcm_hash(wav_bytes)
                        if pcm_hash in seen_pcm:
                            if entry.get("text") != seen_transcripts[pcm_hash]:
                                raise ValueError(
                                    f"Conflicting transcripts for duplicate audio: {source_path}:{original_path} "
                                    f"duplicates {seen_pcm[pcm_hash]}")
                            duplicate_count += 1
                            provenance.append({"source_zip": str(source_path),
                                               "source_audio": original_path,
                                               "duplicate_of": seen_pcm[pcm_hash]})
                            continue
                        partition = "val" if original_path.startswith("val/") else "train"
                        if partition == "train" and first_training_reference is None:
                            first_training_reference = (source, ref_audio or original_path)
                            reference_sources.callback(source.close)
                        output_path = f"{partition}/s{source_index:03d}_{entry_index:06d}.wav"
                        output.writestr(output_path, wav_bytes)
                        merged_entry = dict(entry)
                        merged_entry["audio_filepath"] = output_path
                        if ref_audio is not None:
                            if ref_audio == original_path:
                                merged_entry["ref_audio"] = output_path
                            else:
                                key = (source_index, ref_audio)
                                if key not in reference_paths:
                                    try:
                                        ref_bytes = _read_zip_member(
                                            source, ref_audio, MAX_AUDIO_MEMBER_BYTES,
                                            label="metadata reference audio",
                                        )
                                    except KeyError as error:
                                        raise ValueError(f"metadata reference audio is missing: {ref_audio}") from error
                                    get_pcm_hash(ref_bytes)
                                    reference_paths[key] = f"references/s{source_index:03d}_{len(reference_paths):06d}.wav"
                                    output.writestr(reference_paths[key], ref_bytes)
                                merged_entry["ref_audio"] = reference_paths[key]
                        merged_metadata.append(merged_entry)
                        seen_pcm[pcm_hash] = output_path
                        seen_transcripts[pcm_hash] = entry.get("text")
                        provenance.append({"output_audio": output_path,
                                           "source_zip": str(source_path),
                                           "source_audio": original_path})
                except DAMAGED_ARCHIVE_ERRORS as error:
                    raise ValueError("source archive changed or contains malformed members") from error
                finally:
                    # Only these two possible owners stay open through selection.
                    # Their original ZIP member index and FD survive a path replacement.
                    if source is not None and not any(
                        reference is not None and reference[0] is source
                        for reference in (root_reference, first_training_reference)
                    ):
                        source.close()
            if not merged_metadata:
                raise ValueError("source archives contain no unique audio entries")
            train = [entry for entry in merged_metadata if entry["audio_filepath"].startswith("train/")]
            val = [entry for entry in merged_metadata if entry["audio_filepath"].startswith("val/")]
            for name, entries in (("metadata.jsonl", merged_metadata),
                                  ("train/metadata.jsonl", train),
                                  ("val/metadata.jsonl", val)):
                if entries:
                    output.writestr(name, "".join(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n"
                                                   for entry in entries))
            selected_reference = root_reference
            if train and get_training_reference_relative_path(train, root_reference is not None) != "ref.wav":
                selected_reference = first_training_reference
            if selected_reference is not None:
                try:
                    reference, reference_text = _get_reference_pair(*selected_reference)
                except DAMAGED_ARCHIVE_ERRORS as error:
                    raise ValueError("source archive changed or contains malformed reference members") from error
                if root_reference is not None:
                    output.writestr("ref.wav", reference)
                output.writestr("ref_text.txt", reference_text)
            manifest = {"version": MERGE_VERSION, "sources": sources,
                        "unique_clip_count": len(merged_metadata),
                        "duplicate_clip_count": duplicate_count,
                        "provenance": provenance}
            output.writestr("merge_manifest.json",
                            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False))
        reference_sources.close()
        _fsync_file(temporary)
        if _get_source_records_locked(paths) != sources:
            raise ValueError("source archive changed during merge; destination was not replaced")
        os.replace(temporary, destination)
        _sync_directory_best_effort(destination.parent)
    finally:
        try:
            reference_sources.close()
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return {"status": "merged", "destination": str(destination),
            "unique_clip_count": len(merged_metadata), "duplicate_clip_count": duplicate_count}

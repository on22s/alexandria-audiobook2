from json_depth import CONFIG_MAX_JSON_DEPTH, loads_bounded
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import uuid
from typing import Any, List, Optional, Literal
from urllib.parse import unquote

from core import BoundedJSONRoute
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, SecretStr, model_validator

from core import (
    BASE_DIR,
    AppError,
    CONFIG_PATH,
    PREPARER_OUTPUT_DIR,
    PREPARER_SCRIPT_PATH,
    ROOT_DIR,
    UPLOADS_DIR,
    _load_voicelab_config,
    _revalidate_voicelab_paths,
    _run_claimed_background_task,
    _save_upload_limited,
    _send_signal_tree,
    _stream_subprocess_to_logs,
    _validate_voicelab_path,
    check_disk_space,
    check_global_gpu_lock,
    claim_gpu_task, reserve_background_task, register_claimed_background_task,
    release_gpu_task_claim,
    process_state, set_running_task_flag,
)
from utils import secure_filename
from diagnostics import redact_text
from review_startup import get_safe_file_name
from preparer_numeric_settings import (validate_preparer_numeric_booleans,
                                       validate_preparer_numeric_settings)
from preparer_enrichment_settings import validate_preparer_enrichment_settings
from alexandria_alignment import SOURCE_EXTENSIONS, SourceFileRefusal, get_source_extension, load_text_source
from alexandria_run_manifest import get_file_identity, list_unfinished_work, write_json_atomic
from alexandria_zip_publication import (JOURNAL_SUFFIX, MANIFEST_SUFFIX, ensure_recovered_zip_folder,
                                       ensure_zip_archive_readable, ensure_zip_family_readable,
                                       get_zip_archive_family, is_complete_dataset_zip_locked, ZipPublicationError)


router = APIRouter(route_class=BoundedJSONRoute)
logger = logging.getLogger("AlexandriaUI")


def _get_preparer_name_key(value: str) -> str:
    """Comparison key for names that live on a case-insensitive filesystem.

    Windows treats ``book.zip`` and ``Book.zip`` as the same file; POSIX does
    not. ``os.path.normcase`` encodes exactly that difference, so every
    preparer name/path comparison goes through this one function (Rule 15).
    """
    return os.path.normcase(value)


def _reject_nul_filename(value: str, detail: str = "Invalid filename.") -> str:
    """Reject a NUL byte in a user-supplied name before any path is built.

    A percent-encoded NUL survives URL decoding. Letting it reach realpath or
    Path.stat raises ValueError (POSIX) or a masked 500 (Windows), so every
    preparer route that accepts a filename passes it through this one gate.
    """
    if "\0" in value:
        raise HTTPException(status_code=400, detail=detail)
    return value


def _get_preparer_config_error_detail(error: Exception) -> str:
    """Summarise a config validation failure without echoing rejected input.

    Pydantic's ``errors()`` includes the offending ``input`` and ``ctx`` can
    embed it too, so only ``loc`` (the field) and ``msg`` (the reason) are used.
    ``redact_text`` is a final belt-and-braces pass over the assembled summary.
    """
    get_errors = getattr(error, "errors", None)
    errors = get_errors(include_input=False) if callable(get_errors) else []
    parts = []
    for item in errors:
        loc = ".".join(str(part) for part in item.get("loc", ()) if part != "__root__")
        msg = str(item.get("msg", "")).strip()
        if loc and msg:
            parts.append(f"{loc}: {msg}")
        elif msg:
            parts.append(msg)
    return redact_text("; ".join(parts)) if parts else "malformed configuration"


class _PreparerZipResponse(FileResponse):
    async def __call__(self, scope, receive, send):
        try:
            with ensure_zip_archive_readable(self.path):
                return await super().__call__(scope, receive, send)
        except ZipPublicationError as error:
            logger.error("Preparer ZIP publication check failed for %s: %s", self.path, error)
            raise AppError(
                409,
                "The dataset ZIP could not be published safely; check the server log and retry.",
                key="error.preparer.zip_unavailable",
            ) from error


def publish_preparer_uploads(staged, schedule):
    """Publish claimed uploads together; restore prior files if scheduling fails."""
    backups = {}
    published = []
    try:
        for final_path, tmp_path in staged.items():
            if os.path.exists(final_path):
                backup = f"{final_path}.previous.{uuid.uuid4().hex}"
                os.replace(final_path, backup)
                backups[final_path] = backup
            try:
                os.replace(tmp_path, final_path)
            except BaseException:
                if final_path in backups:
                    os.replace(backups.pop(final_path), final_path)
                raise
            published.append(final_path)
        schedule()
    except BaseException:
        for final_path in reversed(published):
            os.remove(final_path)
            if final_path in backups:
                os.replace(backups.pop(final_path), final_path)
        raise
    finally:
        for tmp_path in staged.values():
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass
            except OSError:
                logger.exception("Could not remove staged preparer upload %s", tmp_path)
    for backup in backups.values():
        try:
            os.remove(backup)
        except OSError:
            logger.exception("Could not remove prior preparer upload %s", backup)

PREPARER_ENV_PYTHON = os.path.join(
    ROOT_DIR,
    "preparer_env",
    "Scripts" if os.name == "nt" else "bin",
    "python.exe" if os.name == "nt" else "python",
)


class PreparerQualityConfig(BaseModel):
    audio_channel: Literal["mix", "left", "right"] = "mix"
    min_confidence: float = 0.85
    min_snr: int = 25

    @model_validator(mode="before")
    @classmethod
    def reject_numeric_booleans(cls, values):
        if isinstance(values, dict):
            validate_preparer_numeric_booleans(values)
        return values

    @model_validator(mode="after")
    def validate_numeric_settings(self):
        validate_preparer_numeric_settings(self.model_dump())
        return self


class PreparerSettings(PreparerQualityConfig):
    """Every setting that does not belong to one book. A new one here holds for a single start and for a batch (#3963)."""
    model: Optional[str] = None
    fallback_model: Optional[str] = None
    chunk_size: float = 10.0
    lang: str = "en"
    resume: bool = False
    force: bool = False
    skip_annotation: bool = False
    # Optimization: LLM annotation batch size (3 = ~25% faster)
    batch_size: int = 1
    # LLM enrichment
    enrich_with_llm: bool = False
    allow_cpu_fallback: bool = False
    llm_model_path: Optional[str] = None
    enrich_speaker_attribution: bool = False
    enrich_narration_style: bool = False
    enrich_emotional_tone: bool = False
    diarize: bool = False
    auto_detect_speakers: bool = False
    hf_token: Optional[SecretStr] = None
    # Quality filtering
    min_chunk_duration: float = 2.0


class PreparerConfig(PreparerSettings):
    audio_filename: str
    source_filename: Optional[str] = None
    output_filename: str = "alexandria_dataset.zip"
    source_threshold: float = 0.65
    keep_unaligned: bool = False
    source_start: Optional[int] = None
    source_start_text: Optional[str] = None
    no_auto_anchor: bool = False


class BatchPreparerTask(BaseModel):
    audio_channel: Optional[Literal["mix", "left", "right"]] = None
    preview_token: str = ""
    audio_filename: str
    output_filename: str

class BatchPreparerRequest(PreparerSettings):
    tasks: List[BatchPreparerTask] = Field(min_length=1)


# ── Preparer ─────────────────────────────────────────────────────────────────

def _resolve_preparer_interpreter() -> str:
    """Return the interpreter to run the preparer with, or raise 503.

    Prefer the preparer's isolated environment. The Voice Lab interpreter is
    retained as a compatibility fallback for installations that predate it.
    """
    override = os.environ.get("ALEXANDRIA_PREPARER_PYTHON", "")
    interpreter = override or (
        PREPARER_ENV_PYTHON
        if os.path.isfile(PREPARER_ENV_PYTHON)
        else _load_voicelab_config()["rocm_python"]
    )
    if not os.path.exists(PREPARER_SCRIPT_PATH):
        logger.error("Preparer script is missing at %s", PREPARER_SCRIPT_PATH)
        raise AppError(
            503,
            "Preparer is not installed; re-run Install.",
            key="error.preparer.missing_script",
        )
    if not os.path.isfile(interpreter):
        logger.error(
            "Preparer interpreter is missing: override=%r preparer_env=%s interpreter=%s",
            override, PREPARER_ENV_PYTHON, interpreter,
        )
        raise AppError(
            503,
            "Preparer needs an interpreter with torch and llama-cpp; re-run Install to create preparer_env.",
            key="error.preparer.missing_runtime",
        )
    _validate_voicelab_path(interpreter, "preparer_python")
    return interpreter


def get_preparer_diarization_args(diarize: bool,
                                  auto_detect_speakers: bool) -> List[str]:
    if diarize:
        return ["--diarize"]
    if auto_detect_speakers:
        return ["--auto-detect-speakers"]
    return []


def get_preparer_subprocess_env(hf_token: Optional[SecretStr]) -> dict:
    env = os.environ.copy()
    if hf_token:
        env["HF_TOKEN"] = hf_token.get_secret_value()
    return env


def ensure_preparer_diarization_token(diarize: bool,
                                      auto_detect_speakers: bool,
                                      hf_token: Optional[SecretStr]) -> None:
    if ((diarize or auto_detect_speakers)
            and not hf_token and not os.environ.get("HF_TOKEN")):
        raise HTTPException(
            status_code=400,
            detail=(
                "Speaker diarization requires a Hugging Face token with "
                "Community-1 access."
            ),
        )


def _ensure_preparer_non_diarization_settings(config: PreparerSettings) -> None:
    if config.skip_annotation:
        raise HTTPException(status_code=400, detail="Skip annotation is not implemented.")
    if config.enrich_with_llm:
        if not config.llm_model_path:
            raise HTTPException(status_code=400, detail="LLM model path is required for enrichment.")
        try:
            validate_preparer_enrichment_settings(config.model_dump())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error


def _ensure_preparer_model(config: PreparerSettings) -> None:
    if not (config.model or "").strip():
        raise AppError(
            400,
            "Enter the path of the primary GGUF model under Advanced. The Preparer needs it for every book.",
            key="error.preparer.missing_model",
        )


def ensure_preparer_settings(config: PreparerSettings) -> None:
    """Refuse settings that no book can run with, before any upload is kept or any process starts."""
    _ensure_preparer_non_diarization_settings(config)
    ensure_preparer_diarization_token(
        config.diarize, config.auto_detect_speakers, config.hf_token)
    _ensure_preparer_model(config)


def get_missing_preparer_packages(interpreter: str) -> Optional[List[str]]:
    """Ask the Python that will run the Preparer (#3829). None means no answer, and that stops nothing."""
    try:
        result = subprocess.run([interpreter, os.path.join(BASE_DIR, "preparer_speaker_packages.py")],
                                capture_output=True, text=True, timeout=20, check=True,
                                env=get_preparer_subprocess_env(None))
        missing = loads_bounded(result.stdout)
        return missing if isinstance(missing, list) else None
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        logger.warning("The packages of the Preparer's Python are unknown: %s", error)
        return None


async def ensure_preparer_speaker_packages(config: PreparerSettings, interpreter: str) -> None:
    """Refuse speaker detection that must fail. The page can be older than the environment."""
    if ((config.diarize or config.auto_detect_speakers)
            and await asyncio.to_thread(get_missing_preparer_packages, interpreter)):
        raise AppError(
            503,
            "Speaker detection is not available: the Preparer does not have all the packages for it (pyannote.audio "
            "and intervaltree). On Linux with an AMD card, click Update in Pinokio to add them. On other computers, "
            "the installer cannot add them yet. Leave Speaker Diarization off.",
            key="error.preparer.missing_speaker_packages",
        )


async def ensure_preparer_can_start(config: PreparerSettings) -> str:
    """Refuse a start that must fail and return the resolved interpreter once.

    Request-only errors fail with 400 before resolving the interpreter or
    probing speaker packages. When diarization is requested, missing packages
    come before the token, which would not help (#3829).
    """
    if not (config.diarize or config.auto_detect_speakers):
        ensure_preparer_settings(config)
        return _resolve_preparer_interpreter()
    _ensure_preparer_non_diarization_settings(config)
    _ensure_preparer_model(config)
    interpreter = _resolve_preparer_interpreter()
    await ensure_preparer_speaker_packages(config, interpreter)
    ensure_preparer_diarization_token(
        config.diarize, config.auto_detect_speakers, config.hf_token)
    return interpreter


def _get_preparer_path_error(interpreter: str, config: PreparerSettings) -> Optional[HTTPException]:
    return _revalidate_voicelab_paths(
        (interpreter, "preparer_python"),
        (config.model, "model"),
        (config.fallback_model, "fallback_model"),
        (config.llm_model_path, "llm_model_path"),
    )


def get_preparer_command(interpreter: str, config: PreparerSettings, audio_path: str, output_path: str,
                         *, audio_channel: str, resume: bool) -> List[str]:
    """Build the command for one book, for a single start and for each book of a batch (Rule 15)."""
    cmd = [interpreter, "-u", PREPARER_SCRIPT_PATH,
           "--audio", audio_path,
           "--output", output_path,
           "--lang", config.lang,
           "--min-confidence", str(config.min_confidence),
           "--min-snr", str(config.min_snr),
           "--chunk-size", str(config.chunk_size),
           "--min-chunk-duration", str(config.min_chunk_duration),
           "--batch-size", str(config.batch_size)]
    if audio_channel != "mix":
        cmd.extend(["--audio-channel", audio_channel])
    if resume:
        cmd.append("--resume")
    if config.force:
        cmd.append("--force")
    if config.model:
        cmd.extend(["--model", config.model])
    if config.fallback_model:
        cmd.extend(["--fallback-model", config.fallback_model])
    if config.enrich_with_llm:
        cmd.append("--enrich-with-llm")
        if config.allow_cpu_fallback:
            cmd.append("--allow-cpu-fallback")
        if config.llm_model_path:
            cmd.extend(["--llm-model-path", config.llm_model_path])
        if config.enrich_speaker_attribution:
            cmd.append("--enrich-speaker-attribution")
        if config.enrich_narration_style:
            cmd.append("--enrich-narration-style")
        if config.enrich_emotional_tone:
            cmd.append("--enrich-emotional-tone")
    cmd.extend(get_preparer_diarization_args(
        config.diarize, config.auto_detect_speakers))
    return cmd


def _list_unfinished_work() -> list:
    # The page runs the Preparer in app/, the commands in the guides run it in the project folder.
    return [work for folder in (BASE_DIR, ROOT_DIR)
            for work in list_unfinished_work(os.path.join(folder, "dataset_temp"))]


def _has_unfinished_work(audio_path: str) -> bool:
    works = _list_unfinished_work()
    if not works:
        return False
    identity = {"audio": get_file_identity(audio_path)}
    return any(work.is_from(identity) for work in works)


_MAX_VOLUME_MANIFEST_BYTES = 1024 * 1024
_BATCH_RECEIPT_SUFFIX = ".batch.json"
_MAX_OUTPUT_COLLISIONS = 1000


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Fail closed when a JSON object contains duplicate keys."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_json_constant(token: str) -> object:
    """Fail closed on NaN, Infinity, or -Infinity constants in JSON manifests."""
    raise ValueError(f"Non-finite JSON constant: {token}")


def _is_reparse_point(info: os.stat_result) -> bool:
    """Return True when lstat reports a Windows symlink, junction, or reparse point."""
    return bool(
        getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _read_regular_file_bounded(
    path: str, max_bytes: int | None = None
) -> bytes | None:
    """Read a regular file without following symlinks or blocking on FIFOs.

    Returns None (fail closed) on symlinks, Windows reparse points, FIFOs,
    directories, files exceeding max_bytes, or any OS read error.
    """
    limit = _MAX_VOLUME_MANIFEST_BYTES if max_bytes is None else max_bytes
    try:
        lstat_info = os.lstat(path)
    except OSError:
        return None
    if (
        stat.S_ISLNK(lstat_info.st_mode)
        or _is_reparse_point(lstat_info)
        or not stat.S_ISREG(lstat_info.st_mode)
        or lstat_info.st_size > limit
    ):
        return None
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd: int | None = None
    try:
        fd = os.open(path, flags)
        fstat_info = os.fstat(fd)
        if not stat.S_ISREG(fstat_info.st_mode) or fstat_info.st_size > limit:
            return None
        if not hasattr(os, "O_NOFOLLOW"):
            after_info = os.lstat(path)
            if (
                stat.S_ISLNK(after_info.st_mode)
                or _is_reparse_point(after_info)
                or not stat.S_ISREG(after_info.st_mode)
                or fstat_info.st_dev != lstat_info.st_dev
                or after_info.st_dev != lstat_info.st_dev
                or (
                    (lstat_info.st_ino or fstat_info.st_ino or after_info.st_ino)
                    and (
                        fstat_info.st_ino != lstat_info.st_ino
                        or after_info.st_ino != lstat_info.st_ino
                    )
                )
            ):
                return None
        with os.fdopen(fd, "rb") as stream:
            fd = None
            raw = stream.read(limit + 1)
    except OSError:
        return None
    finally:
        if fd is not None:
            os.close(fd)
    if len(raw) > limit:
        return None
    return raw


def _is_valid_manifest_entry_name(name: str) -> bool:
    """Match alexandria_zip_publication filename validation without path separators."""
    if not name or "\0" in name or "/" in name or "\\" in name or name in (".", ".."):
        return False
    try:
        return bool(os.fsencode(name))
    except UnicodeEncodeError:
        return False


def _is_entry_symlink_or_reparse(entry: os.DirEntry[str]) -> bool:
    """Return True when a directory entry is a symlink, reparse point, or unreadable."""
    try:
        if entry.is_symlink():
            return True
        if hasattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT"):
            return _is_reparse_point(entry.stat(follow_symlinks=False))
    except OSError:
        return True
    return False


def _read_manifest_volume_keys(
    manifest_path: str,
    owner_name: str,
    *,
    max_bytes: int | None = None,
) -> tuple[str, list[tuple[str, str]]] | None:
    """Read and validate one *.volumes.json manifest without following symlinks.

    Returns (owner_key, [(volume_key, raw_volume), ...]) with keys normalized
    through _get_preparer_name_key while enforcing exact-case family rules
    matching alexandria_zip_publication._get_names, or None (fail closed) when
    the file is missing, non-regular, symlinked, unreadable, oversized,
    corrupt, deeply nested, or schema-invalid.
    """
    if not _is_valid_manifest_entry_name(owner_name):
        return None
    raw = _read_regular_file_bounded(manifest_path, max_bytes=max_bytes)
    if raw is None:
        return None
    try:
        text = raw.decode("utf-8")
        document = loads_bounded(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json_constant,
        )
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(document, dict):
        return None
    volumes = document.get("volumes")
    if not isinstance(volumes, list) or not volumes:
        return None
    raw_owner_path = Path(owner_name)
    raw_owner_stem, raw_owner_suffix = raw_owner_path.stem, raw_owner_path.suffix
    owner_key = _get_preparer_name_key(owner_name)
    if not raw_owner_stem or not Path(owner_key).stem:
        return None
    volume_entries: list[tuple[str, str]] = []
    seen_keys: set[str] = set()
    for volume in volumes:
        if not isinstance(volume, str) or not _is_valid_manifest_entry_name(volume):
            return None
        if (
            not volume.endswith(raw_owner_suffix)
            or not (volume == owner_name or volume.startswith(raw_owner_stem + "_"))
        ):
            return None
        volume_key = _get_preparer_name_key(volume)
        if volume_key in seen_keys:
            return None
        seen_keys.add(volume_key)
        volume_entries.append((volume_key, volume))
    return owner_key, volume_entries


def _get_preparer_output_inventory(output_dir: str) -> tuple[set[str], dict[str, str]]:
    """Scan output_dir for existing output entries and unambiguous manifest ownership.

    Returns (existing_files, volume_owners) with every key normalized via
    _get_preparer_name_key. Corrupt, unreadable, symlinked, reparse-point,
    FIFO, oversized, schema-invalid, exact-case-mismatched, or conflicting
    entries are omitted from volume_owners so name collision checks fail closed.
    """
    existing_files: set[str] = set()
    if not os.path.isdir(output_dir):
        return existing_files, {}
    parsed_manifests: list[tuple[str, list[tuple[str, str]]]] = []
    invalid_owners: list[tuple[str, str]] = []
    journal_owners: list[tuple[str, str]] = []
    symlink_keys: set[str] = set()
    disk_exact_names: dict[str, set[str]] = {}
    try:
        with os.scandir(output_dir) as entries:
            for e in entries:
                entry_key = _get_preparer_name_key(e.name)
                is_manifest = (
                    len(e.name) > len(MANIFEST_SUFFIX)
                    and _get_preparer_name_key(e.name[-len(MANIFEST_SUFFIX):]) == MANIFEST_SUFFIX
                )
                is_exact_manifest = (
                    len(e.name) > len(MANIFEST_SUFFIX)
                    and e.name.endswith(MANIFEST_SUFFIX)
                )
                is_journal = (
                    len(e.name) > len(JOURNAL_SUFFIX)
                    and _get_preparer_name_key(e.name[-len(JOURNAL_SUFFIX):]) == JOURNAL_SUFFIX
                )
                if is_manifest or is_journal:
                    existing_files.add(entry_key)
                elif _is_entry_symlink_or_reparse(e):
                    existing_files.add(entry_key)
                    symlink_keys.add(entry_key)
                else:
                    try:
                        if not e.is_dir(follow_symlinks=False):
                            existing_files.add(entry_key)
                            disk_exact_names.setdefault(entry_key, set()).add(e.name)
                    except OSError:
                        existing_files.add(entry_key)
                        symlink_keys.add(entry_key)
                if is_journal:
                    j_owner_key = _get_preparer_name_key(e.name[:-len(JOURNAL_SUFFIX)])
                    j_owner_stem = Path(j_owner_key).stem
                    if j_owner_stem:
                        journal_owners.append((j_owner_key, j_owner_stem))
                    continue
                if not is_manifest:
                    continue
                owner_name = e.name[:-len(MANIFEST_SUFFIX)]
                parsed = (
                    _read_manifest_volume_keys(e.path, owner_name)
                    if is_exact_manifest
                    else None
                )
                if parsed is not None:
                    parsed_manifests.append(parsed)
                else:
                    inv_owner_key = _get_preparer_name_key(owner_name)
                    inv_owner_stem = Path(inv_owner_key).stem
                    if inv_owner_stem:
                        invalid_owners.append((inv_owner_key, inv_owner_stem))
    except OSError:
        return existing_files, {}
    claims: dict[str, set[str]] = {}
    claimed_raw_names: dict[tuple[str, str], str] = {}
    for owner_key, volume_entries in parsed_manifests:
        for volume_key, raw_volume in volume_entries:
            claims.setdefault(volume_key, set()).add(owner_key)
            claimed_raw_names[(volume_key, owner_key)] = raw_volume
    ambiguous_owners = {
        owner
        for owners_set in claims.values()
        if len(owners_set) > 1
        for owner in owners_set
    }

    def _matches_owner_prefix(volume_key: str, other_key: str, other_stem: str) -> bool:
        return volume_key == other_key or Path(volume_key).stem.startswith(other_stem + "_")

    volume_owners = {
        volume_key: owner_key
        for volume_key, owners_set in claims.items()
        if len(owners_set) == 1
        and not (owners_set & ambiguous_owners)
        and volume_key not in symlink_keys
        for owner_key in (next(iter(owners_set)),)
        if owner_key not in symlink_keys
        and (
            volume_key not in disk_exact_names
            or claimed_raw_names[(volume_key, owner_key)] in disk_exact_names[volume_key]
        )
        and not any(
            _matches_owner_prefix(volume_key, inv_key, inv_stem)
            for inv_key, inv_stem in invalid_owners
        )
        and not any(
            j_key != owner_key and _matches_owner_prefix(volume_key, j_key, j_stem)
            for j_key, j_stem in journal_owners
        )
    }
    return existing_files, volume_owners


def _is_output_name_used(
    name: str,
    files: set[str],
    volume_owners: dict[str, str] | None = None,
) -> bool:
    """Say whether a new dataset must not take this name.

    ``files`` has the comparison key of every relevant entry in the folder, and
    ``volume_owners`` maps each unambiguously manifested volume key to its
    owning dataset key. A dataset of several volumes has no file with its own
    name, only "book_vol01.zip" and so on. The Preparer would replace them, or
    refuse the name at the end of its work (see apply_zip_volume_set). A ZIP
    listed in another valid dataset's manifest, such as "book_2_vol01.zip",
    does not block "book.zip" unless a multi-volume "book.zip" could generate
    that exact volume name ("book_vol01.zip"). Any unmanifested, corrupt, or
    ambiguously owned file fails closed.
    """
    key = _get_preparer_name_key(name)
    base, suffix = os.path.splitext(key)
    owners = volume_owners or {}
    if key in files or key + JOURNAL_SUFFIX in files or key + _BATCH_RECEIPT_SUFFIX in files:
        return True
    if key + MANIFEST_SUFFIX in files and key not in owners.values():
        return True
    owner_of_key = owners.get(key)
    if owner_of_key is not None and owner_of_key != key:
        return True
    suffix_len = len(suffix)
    return any(
        other.startswith(base + "_")
        and other.endswith(suffix)
        and not other.endswith(".json")
        and (
            owners.get(other) is None
            or owners[other] == key
            or re.fullmatch(
                r"_vol\d+",
                (other[:-suffix_len] if suffix_len else other)[len(base):],
            )
            is not None
        )
        for other in files
    )


def _get_batch_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _get_batch_inputs(request: BatchPreparerRequest, audio_path: str, channel: str, output: str) -> dict[str, str]:
    """Keep credentials, upload tokens, other books and restart controls out of the receipt."""
    settings = request.model_dump(exclude={"tasks", "hf_token", "force", "resume"})
    settings["audio_channel"] = channel
    if not os.path.isfile(audio_path):
        raise OSError("Expected a regular audio file")
    return {"format": "preparer-batch-v1", "audio_sha256": get_file_identity(audio_path)["sha256"],
            "settings_sha256": _get_batch_digest([_get_preparer_name_key(output), settings])}


def _get_batch_receipt(output: Path, snapshot: dict, inputs: dict[str, str]) -> dict[str, str]:
    """Bind the receipt to the exact list of volumes and their bytes, even after a valid ZIP replaces one."""
    volumes = {name: get_file_identity(output.parent / name)["sha256"] for name in snapshot["files"]}
    digest = _get_batch_digest([inputs, _get_preparer_name_key(output.name), snapshot["manifest"], volumes])
    return {**inputs, "dataset_sha256": digest}


def _save_batch_receipt(output: Path, inputs: dict[str, str], audio_path: str) -> bool:
    """Certify a successful run only while the complete published dataset is locked."""
    try:
        if not os.path.isfile(audio_path) or get_file_identity(audio_path)["sha256"] != inputs["audio_sha256"]:
            return False
        with ensure_zip_family_readable(output) as snapshot:
            if not snapshot["files"] or not all(is_complete_dataset_zip_locked(output.parent / name)
                                                for name in snapshot["files"]):
                return False
            write_json_atomic(_get_batch_receipt(output, snapshot, inputs), str(output) + _BATCH_RECEIPT_SUFFIX)
            return True
    except (OSError, ValueError, RecursionError) as error:
        logger.warning("Could not save Preparer batch receipt: %s", error)
        return False


def _get_batch_output_names(name: str):
    yield name
    base, ext = os.path.splitext(name)
    for counter in range(1, _MAX_OUTPUT_COLLISIONS + 1):
        yield f"{base}_{counter}{ext}"


def _get_finished_batch_output(name: str, inputs: dict[str, str], files: set[str],
                               owners: dict[str, str], chosen: set[str]) -> str | None:
    """Look past gaps in numbered outputs. A receipt never supplies a path to open."""
    for candidate in _get_batch_output_names(name):
        key = _get_preparer_name_key(candidate)
        if key in chosen or key + _BATCH_RECEIPT_SUFFIX not in files:
            continue
        output = Path(PREPARER_OUTPUT_DIR, candidate)
        raw = _read_regular_file_bounded(str(output) + _BATCH_RECEIPT_SUFFIX, 1024)
        if not raw:
            continue
        try:
            record = loads_bounded(raw, object_pairs_hook=_reject_duplicate_json_keys)
            if not isinstance(record, dict) or any(record.get(k) != v for k, v in inputs.items()):
                continue
            if key + MANIFEST_SUFFIX in files and key not in owners.values():
                continue
            with ensure_zip_family_readable(output) as snapshot:
                if not snapshot["files"] or (snapshot["manifest"] and any(
                        owners.get(_get_preparer_name_key(volume)) != key for volume in snapshot["files"])):
                    continue
                # These bytes passed the dataset and CRC checks when the receipt was written.
                if record == _get_batch_receipt(output, snapshot, inputs):
                    return candidate
        except (OSError, ValueError, RecursionError):
            continue
    return None


def _get_safe_name_with_ending(value: str, endings: tuple[str, ...]) -> str:
    """Make a safe file name that keeps one of these endings. secure_filename() cuts a long name and its ending."""
    name = secure_filename(value)
    folded = value.rstrip(". ").lower()  # secure_filename() removes these at the end too.
    ending = next((ending for ending in endings if folded.endswith(ending)), "")
    return name + ending if name and not name.lower().endswith(ending) else name


def _get_dataset_file_name(value: str) -> str:
    """Make a safe file name for a dataset.

    Without ".zip", the page does not list the dataset, and the user cannot download it.
    """
    return _get_safe_name_with_ending(value, (".zip",))


def _get_unfinished_work_hint() -> str:
    """Tell a user without disk space how much of it unfinished work uses. Full paths stay out of the reply."""
    size_mb = sum(work.get_size_mb() for work in _list_unfinished_work())
    if not size_mb:
        return ""
    return (f" Unfinished Preparer work uses {size_mb:,} MB in the folders named dataset_temp*, in app/ and in the "
            "project folder. You can delete the folders of books that you don't need.")


@router.post("/api/preparer/start")
async def preparer_start(
    background_tasks: BackgroundTasks,
    config_json: str = Form(...),
    audio_file: Optional[UploadFile] = File(None),
    source_file: Optional[UploadFile] = File(None),
    preview_token: str = Form(""),
):
    """Upload audio (and optionally a source EPUB/TXT) and run the preparer
    to generate a voice training dataset."""
    try:
        config = PreparerConfig(**loads_bounded(config_json, max_depth=CONFIG_MAX_JSON_DEPTH))
    except Exception as e:
        # Pydantic echoes the offending input, which may be an absolute host
        # path. Keep that in the log; the body gets only field + reason.
        detail = _get_preparer_config_error_detail(e)
        logger.warning("Invalid preparer config: %s", e)
        raise AppError(
            422,
            f"Preparer configuration is invalid: {detail}. Check your settings and try again.",
            key="error.preparer.invalid_config",
            values={"detail": detail},
        ) from e
    interpreter = await ensure_preparer_can_start(config)
    check_global_gpu_lock("preparer")

    has_space, free_gb = check_disk_space(ROOT_DIR, 2.0)
    if not has_space:
        raise HTTPException(status_code=400, detail=(
            f"Insufficient disk space ({free_gb} GB free, 2 GB required).{_get_unfinished_work_hint()}"))

    audio_filename = secure_filename(_reject_nul_filename(config.audio_filename, "Invalid audio filename"))
    if not audio_filename:
        raise HTTPException(status_code=400, detail="Invalid audio filename")
    output_filename = _get_dataset_file_name(_reject_nul_filename(config.output_filename, "Invalid output filename"))
    if not output_filename:
        raise HTTPException(status_code=400, detail="Invalid output filename")
    # Claim, stage, then publish. Two overlapping starts with the same filename
    # used to overwrite each other's upload before either held the task. The
    # published name stays `<filename>`: the batch route looks uploads up by
    # that name and a re-run of the same book replaces its previous copy
    # instead of leaving another 20 GB file behind.
    audio_path = os.path.join(UPLOADS_DIR, audio_filename)
    source_path = None
    if source_file is not None:
        source_filename = _get_safe_name_with_ending(_reject_nul_filename(
            config.source_filename or source_file.filename or "", "Invalid source filename"), SOURCE_EXTENSIONS)
        if not source_filename:
            raise HTTPException(status_code=400, detail="Invalid source filename")
        source_path = os.path.join(UPLOADS_DIR, source_filename)
        if _get_preparer_name_key(source_path) == _get_preparer_name_key(audio_path):
            raise HTTPException(status_code=400, detail="Audio and source uploads must use different filenames.")
        try:
            source_extension = get_source_extension(source_filename)
        except SourceFileRefusal as error:
            raise AppError(
                400,
                "Supported source text formats are EPUB (.epub), TXT (.txt) and Markdown (.md).",
                key="error.preparer.unsupported_source_format",
            ) from error
    staged = {audio_path: f"{audio_path}.upload.{uuid.uuid4().hex}"}
    claim_id = reserve_background_task("preparer")
    try:
        # Check the source first. Moving a previewed upload uses up its preview, so a refusal would lose the audio.
        if source_file is not None:
            staged[source_path] = f"{source_path}.upload.{uuid.uuid4().hex}"
            await _save_upload_limited(source_file, staged[source_path], 512 * 1024**2)
            if source_extension != ".epub":
                try:
                    # The run reads the source only after the transcription, which can take hours.
                    await asyncio.to_thread(load_text_source, staged[source_path])
                except SourceFileRefusal as error:
                    raise AppError(
                        400,
                        "The source text could not be decoded. Save it as UTF-8 text and try again.",
                        key="error.preparer.unreadable_source_text",
                    ) from error
        if isinstance(preview_token, str) and preview_token:
            from audio_channel_staging import AudioChannelStaging
            try:
                await asyncio.to_thread(AudioChannelStaging(UPLOADS_DIR).move_stage,
                                        preview_token, staged[audio_path], "preparer")
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
        elif audio_file is not None:
            await _save_upload_limited(audio_file, staged[audio_path], 20 * 1024**3)
        else:
            raise HTTPException(status_code=400, detail="Select an audio file.")
    except BaseException:
        try:
            for tmp_path in staged.values():
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        finally:
            release_gpu_task_claim("preparer", claim_id, pending_only=True)
        raise

    def _run():
        state: dict[str, Any] = process_state["preparer"]
        state["running"] = True
        state["logs"] = []
        state["status"] = "running"
        state["output_file"] = None
        state["artifacts"] = []
        state["process"] = None

        # Re-validate immediately before exec, not just synchronously above -
        # background_tasks.add_task defers this whole closure until after the
        # HTTP response is sent, leaving a window where preparer_python (or a
        # model/fallback_model/llm_model_path pointed inside an
        # upload/generated-content directory) could be repointed before the
        # subprocess below actually starts.
        e = _get_preparer_path_error(interpreter, config)
        if e:
            state["status"] = "failed"
            state["running"] = False
            state["logs"].append(f"Aborted: {e.detail}")
            return

        cmd = get_preparer_command(
            interpreter, config, audio_path, os.path.join(PREPARER_OUTPUT_DIR, output_filename),
            audio_channel=config.audio_channel, resume=config.resume)
        # Source-alignment options only make sense with a source file.
        if source_path:
            cmd.extend(["--source", source_path,
                        "--source-threshold", str(config.source_threshold)])
            if config.keep_unaligned:
                cmd.append("--keep-unaligned")
            if config.source_start is not None:
                cmd.extend(["--source-start", str(config.source_start)])
            if config.source_start_text:
                cmd.extend(["--source-start-text", config.source_start_text])
            if config.no_auto_anchor:
                cmd.append("--no-auto-anchor")

        rc, _ = _stream_subprocess_to_logs(
            cmd, BASE_DIR, state,
            env=get_preparer_subprocess_env(config.hf_token))

        if state.get("cancel"):
            state["status"] = "cancelled"
            state["logs"].append("Preparer cancelled.")
        elif rc == 0:
            state["status"] = "done"
            state["output_file"] = output_filename
            state["artifacts"] = [{
                "artifact_path": os.path.join(PREPARER_OUTPUT_DIR, output_filename),
                "kind": "voice_dataset",
                "source_paths": [path for path in (audio_path, source_path) if path],
                "config_path": CONFIG_PATH,
            }]
            state["logs"].append("Preparer completed successfully.")
        else:
            state["status"] = "failed"
            state["logs"].append(f"Preparer failed (exit code {rc}).")

        state["running"] = False
        state["process"] = None

    try:
        publish_preparer_uploads(
            staged, lambda: register_claimed_background_task(
                background_tasks, "preparer", claim_id, _run_claimed_background_task, "preparer", _run))
    except BaseException:
        release_gpu_task_claim("preparer", claim_id, pending_only=True)
        raise
    return {"status": "started"}


def _apply_preparer_cancel(task_name, idle_detail):
    state: dict[str, Any] = process_state[task_name]
    if not state["running"]:
        raise HTTPException(status_code=400, detail=idle_detail)
    set_running_task_flag(state, "cancel")
    proc = state.get("process")
    if proc and proc.poll() is None:
        try:
            _send_signal_tree(proc, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
    return {"status": "cancel_requested"}


@router.post("/api/preparer/cancel")
async def preparer_cancel():
    return _apply_preparer_cancel("preparer", "No preparer is currently running.")


# A POST, because it starts a program: request_origin.py lets any website send a GET.
@router.post("/api/preparer/speaker_packages")
def preparer_speaker_packages():
    """Say which packages for speaker detection the Preparer lacks. null means that this is unknown."""
    return {"missing": get_missing_preparer_packages(_resolve_preparer_interpreter())}


@router.get("/api/preparer/list")
async def preparer_list_outputs():
    """List completed dataset ZIP files available for download."""
    files = []
    if not os.path.exists(PREPARER_OUTPUT_DIR):
        return {"files": files}
    for fname in sorted(os.listdir(PREPARER_OUTPUT_DIR)):
        if not fname.lower().endswith(".zip"):
            continue
        fpath = os.path.join(PREPARER_OUTPUT_DIR, fname)
        try:
            with ensure_zip_archive_readable(fpath):
                entry = {
                    "filename": fname,
                    "size_mb": round(os.path.getsize(fpath) / (1024 * 1024), 1),
                    "modified": os.path.getmtime(fpath),
                }
        except (OSError, ZipPublicationError):
            # File vanished between listdir and stat (concurrent delete) - skip it.
            continue
        files.append(entry)
    return {"files": files}


@router.get("/api/preparer/download/{filename:path}")
async def preparer_download(filename: str):
    """Download a generated dataset ZIP."""
    # Reject a percent-encoded NUL before realpath/stat can raise ValueError
    # (POSIX) or a masked 500 through get_zip_archive_family (Windows).
    filename = _reject_nul_filename(filename)
    root = os.path.realpath(PREPARER_OUTPUT_DIR)
    file_path = os.path.realpath(os.path.join(PREPARER_OUTPUT_DIR, filename))
    if not file_path.startswith(root + os.sep) and file_path != root:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    if not file_path.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only dataset ZIP files can be downloaded.")
    if os.path.exists(file_path) and not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="File not found.")
    try:
        with ensure_zip_family_readable(get_zip_archive_family(file_path)):
            pass
    except FileNotFoundError:
        pass
    except ZipPublicationError as error:
        # ZipPublicationError messages embed absolute paths; keep those in the
        # server log and return one static, keyed refusal.
        logger.error("Preparer ZIP family check failed for %s: %s", file_path, error)
        raise AppError(
            409,
            "The dataset ZIP could not be published safely; check the server log and retry.",
            key="error.preparer.zip_unavailable",
        ) from error
    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="File not found.")
    return _PreparerZipResponse(file_path, media_type="application/zip", filename=os.path.basename(file_path))


@router.post("/api/preparer/batch/start")
async def preparer_batch_start(request: BatchPreparerRequest, background_tasks: BackgroundTasks):
    """Process previously uploaded audio files sequentially."""
    return await _start_preparer_batch(request, background_tasks)


@router.post("/api/preparer/batch/upload_start")
async def preparer_batch_upload_start(
    background_tasks: BackgroundTasks,
    config_json: str = Form(...),
    audio_files: Optional[List[UploadFile]] = File(None),
):
    """Reserve the batch before staging and publishing selected files."""
    try:
        request = BatchPreparerRequest(**loads_bounded(config_json, max_depth=CONFIG_MAX_JSON_DEPTH))
    except (TypeError, ValueError) as exc:
        # Same redaction as the single-book route: validation errors can echo
        # absolute paths supplied in the config.
        detail = _get_preparer_config_error_detail(exc)
        logger.warning("Invalid batch preparer config: %s", exc)
        raise AppError(
            422,
            f"Preparer configuration is invalid: {detail}. Check your settings and try again.",
            key="error.preparer.invalid_config",
            values={"detail": detail},
        ) from exc
    return await _start_preparer_batch(request, background_tasks, audio_files or [])


async def _start_preparer_batch(request, background_tasks, audio_files=None):
    """Use one admission, upload-publication and dispatch path for both clients."""
    for task in request.tasks:
        _reject_nul_filename(task.audio_filename, "Invalid audio filename")
        _reject_nul_filename(task.output_filename, "Invalid output filename")
    interpreter = await ensure_preparer_can_start(request)
    check_global_gpu_lock("batch_preparer")

    has_space, free_gb = check_disk_space(ROOT_DIR, 5.0)
    if not has_space:
        raise HTTPException(status_code=400, detail=(
            f"Insufficient disk space ({free_gb} GB free, 5 GB recommended).{_get_unfinished_work_hint()}"))

    staged = {}
    stage_sources = audio_files is not None or any(task.preview_token for task in request.tasks)
    upload_tasks = [task for task in request.tasks if not task.preview_token]
    if stage_sources:
        if len(audio_files or []) != len(upload_tasks):
            raise HTTPException(status_code=400, detail="Each batch task requires one audio upload.")
        names = set()
        uploads = iter(audio_files or [])
        for task in request.tasks:
            if task.preview_token:
                from audio_channel_staging import AudioChannelStaging
                try:
                    metadata = await asyncio.to_thread(AudioChannelStaging(UPLOADS_DIR).ensure_stage_metadata,
                                                       task.preview_token, "preparer")
                    upload_name = metadata["filename"]
                except ValueError as error:
                    raise HTTPException(status_code=400, detail=str(error)) from error
            else:
                upload_name = next(uploads).filename
            filename = secure_filename(task.audio_filename)
            # A browser sends a double quote in a file name as %22.
            if not filename or filename not in (secure_filename(upload_name), secure_filename(unquote(upload_name or ""))):
                raise HTTPException(status_code=400, detail="Batch task and audio upload filenames must match.")
            key = _get_preparer_name_key(filename)
            if key in names:
                raise HTTPException(status_code=400, detail="Batch audio uploads must use distinct filenames.")
            names.add(key)
    claim_id = reserve_background_task("batch_preparer")
    if stage_sources:
        try:
            uploads = iter(audio_files or [])
            for task in request.tasks:
                path = os.path.join(UPLOADS_DIR, secure_filename(task.audio_filename))
                staged[path] = f"{path}.upload.{uuid.uuid4().hex}"
                if task.preview_token:
                    from audio_channel_staging import AudioChannelStaging
                    try:
                        await asyncio.to_thread(AudioChannelStaging(UPLOADS_DIR).move_stage,
                                                task.preview_token, staged[path], "preparer")
                    except ValueError as error:
                        raise HTTPException(status_code=400, detail=str(error)) from error
                else:
                    await _save_upload_limited(next(uploads), staged[path], 20 * 1024**3)
        except BaseException:
            try:
                for tmp_path in staged.values():
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
            finally:
                release_gpu_task_claim("batch_preparer", claim_id, pending_only=True)
            raise

    def _run():
        state: dict[str, Any] = process_state["batch_preparer"]
        state["running"] = True
        logs = [f"Starting batch of {len(request.tasks)} tasks..."]
        tasks = [{"audio": get_safe_file_name(t.audio_filename), "status": "pending"} for t in request.tasks]
        state["logs"] = logs
        state["tasks"] = tasks
        state["current_task_idx"] = -1

        chosen_outputs = set()

        for i, task in enumerate(request.tasks):
            if state["cancel"]:
                logs.append("Batch cancelled.")
                break

            state["current_task_idx"] = i
            tasks[i]["status"] = "running"

            safe_audio_label = get_safe_file_name(task.audio_filename)
            audio_filename = secure_filename(task.audio_filename)
            audio_path = os.path.join(UPLOADS_DIR, audio_filename) if audio_filename else None
            if not audio_path or not os.path.exists(audio_path):
                logs.append(f"[{i+1}/{len(request.tasks)}] Skipping — audio not found: {safe_audio_label}")
                tasks[i]["status"] = "failed"
                continue

            logs.append(f"--- [{i+1}/{len(request.tasks)}] {safe_audio_label} ---")

            # Sanitize output filename to prevent path traversal
            safe_output_label = (
                "(empty)" if not (task.output_filename or "").strip()
                else get_safe_file_name(task.output_filename)
            )
            safe_output = _get_dataset_file_name(task.output_filename)
            if not safe_output:
                logs.append(
                    f"[{i+1}] Skipping — invalid output filename: {safe_output_label}")
                tasks[i]["status"] = "failed"
                continue

            # A stop can interrupt the exchange of the ZIP files. Until that is settled, no name beside them can be used.
            for error in ensure_recovered_zip_folder(PREPARER_OUTPUT_DIR):
                logger.error("Preparer ZIP recovery failed: %s", error)

            channel = task.audio_channel or request.audio_channel
            try:
                inputs = _get_batch_inputs(request, audio_path, channel, safe_output)
                existing_outputs, volume_owners = _get_preparer_output_inventory(PREPARER_OUTPUT_DIR)
                if not request.force:
                    finished = _get_finished_batch_output(
                        safe_output, inputs, existing_outputs, volume_owners, chosen_outputs)
                    if finished:
                        chosen_outputs.add(_get_preparer_name_key(finished))
                        tasks[i]["status"] = "done"
                        logs.append(f"[{i+1}] Skipping {safe_audio_label}. The dataset is already complete.")
                        continue
                # --resume stops a book that has nothing to go on with, and a batch also has new books.
                resume = request.resume and _has_unfinished_work(audio_path)
            except OSError as error:
                logger.error("Preparer batch audio cannot be read: %s", error)
                logs.append(f"[{i+1}] Failed (the audio file cannot be read): {safe_audio_label}")
                tasks[i]["status"] = "failed"
                continue

            # Ensure unique filename across directory and current batch
            for chosen_key in chosen_outputs:
                if (
                    chosen_key not in existing_outputs
                    and chosen_key + MANIFEST_SUFFIX not in existing_outputs
                ):
                    existing_outputs.add(chosen_key)
                    volume_owners.setdefault(chosen_key, chosen_key)
            for candidate in _get_batch_output_names(safe_output):
                if (_get_preparer_name_key(candidate) not in chosen_outputs
                        and not _is_output_name_used(candidate, existing_outputs, volume_owners)):
                    break
            else:
                logs.append(f"[{i+1}] Skipping — too many filename collisions for: {safe_output_label}")
                tasks[i]["status"] = "failed"
                continue
            safe_output = candidate
            if request.resume and not resume:
                logs.append(f"[{i+1}] No unfinished work for this book. It starts from the beginning.")
            if state["cancel"]:
                tasks[i]["status"] = "cancelled"
                break
            # Revalidate before every launch. Paths can change while earlier books run or we hash a large file.
            e = _get_preparer_path_error(interpreter, request)
            if e:
                logs.append(f"Aborted: {e.detail}")
                tasks[i]["status"] = "failed"
                break
            output = os.path.join(PREPARER_OUTPUT_DIR, safe_output)
            cmd = get_preparer_command(interpreter, request, audio_path, output, audio_channel=channel, resume=resume)

            rc, _ = _stream_subprocess_to_logs(
                cmd, BASE_DIR, state, log_prefix=f"[{i+1}] ",
                env=get_preparer_subprocess_env(request.hf_token))

            if state.get("cancel"):
                tasks[i]["status"] = "cancelled"
                break
            elif rc == 0:
                chosen_outputs.add(_get_preparer_name_key(safe_output))
                if not _save_batch_receipt(Path(output), inputs, audio_path):
                    logs.append(f"[{i+1}] Preparer could not save a verified record. "
                                "A later batch will prepare this book again.")
                tasks[i]["status"] = "done"
                logs.append(f"[{i+1}] Done: {safe_audio_label}")
            else:
                tasks[i]["status"] = "failed"
                logs.append(f"[{i+1}] Failed (exit {rc}): {safe_audio_label}")

        state["running"] = False
        logs.append("Batch processing finished.")

    try:
        schedule = lambda: register_claimed_background_task(
            background_tasks, "batch_preparer", claim_id, _run_claimed_background_task, "batch_preparer", _run)
        if staged:
            publish_preparer_uploads(staged, schedule)
        else:
            schedule()
    except BaseException:
        if claim_id is not None:
            release_gpu_task_claim("batch_preparer", claim_id, pending_only=True)
        raise
    finally:
        for tmp_path in staged.values():
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    return {"status": "started", "task_count": len(request.tasks)}


@router.post("/api/preparer/batch/cancel")
async def preparer_batch_cancel():
    return _apply_preparer_cancel("batch_preparer", "No batch preparer is currently running.")

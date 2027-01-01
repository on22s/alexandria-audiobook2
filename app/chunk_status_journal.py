"""Durable per-UID render updates; callers hold the chunks-file lock."""
from chunk_json import decode_script_json, encode_compact_json as _get_json_bytes
from json_depth import JSONDepthError
import copy
from collections import Counter
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import hashlib
import json
import logging
import os
from pathlib import Path
import stat
import sys
import time
from typing import Any
import uuid
import weakref

from adapter_publication import save_adapter_publication_bytes, sync_adapter_directory
from audio_take_history import _ensure_metadata_depth
from take_retention import (KEY as RETAINED_TAKE_KEY, get_retained_audio_paths,
    get_retained_take_bytes, MAX_BOOK_RECEIPT_BYTES)

FIELDS = frozenset(("status", "_prior_done", "audio_path", "audio_revision", "take", "error", "drift", "outlier", "pronunciation_receipt", "synthesis_receipt",
                    "speech_verification", "speech_verification_failure", "speech_verification_recheck", "speech_retry_attempts", "take_publication", RETAINED_TAKE_KEY))
logger = logging.getLogger(__name__)
_MAX_CHUNK_STATE_BYTES = 512 * 1024**2
_MAX_JOURNAL_GENERATION = (1 << 63) - 1
_MAX_GENERATION_BYTES = 4096


def get_chunk_status_journal_path(chunks_path):
    return os.fspath(chunks_path) + ".status.jsonl"


def get_chunk_audio_key(chunks_path, audio_path):
    """Compare persisted audio aliases using their actual filesystem target."""
    if not isinstance(audio_path, str) or not audio_path:
        return None
    return os.path.normcase(os.path.realpath(os.path.join(
        os.path.dirname(os.path.abspath(chunks_path)), audio_path)))


def is_active_script_output(data_dir, output_path):
    """Whether a destination replaces the active script rather than a copy.

    Compare the parent directories without following the final entry:
    publication replaces a destination symlink itself.
    """
    parent, name = os.path.split(output_path)
    if os.path.normcase(name) != "annotated_script.json":
        return False
    parent = parent or os.curdir
    try:
        return os.path.samefile(parent, data_dir)
    except FileNotFoundError:
        return (os.path.normcase(os.path.realpath(parent))
                == os.path.normcase(os.path.realpath(data_dir)))


def get_chunk_state_file_version(path):
    """Return the no-follow file version, or None only for a missing file."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ValueError("Chunk status file is unreadable; saved progress was preserved") from error
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Chunk status file is not a regular file; saved progress was preserved")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _decode_json(raw, what):
    """One decoder boundary: malformed or deeply nested data is a ValueError.

    JSON decoding of a hostile record can raise RecursionError (a deeply
    nested object) or UnicodeDecodeError as well as JSONDecodeError. Readers
    of this journal all map ValueError to an actionable conflict, so every
    decode must converge here instead of leaking RecursionError into FastAPI
    startup or a route.
    """
    try:
        return decode_script_json(raw)
    except RecursionError as error:
        raise JSONDepthError(f"Chunk status {what} is too deeply nested; saved progress was preserved") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Chunk status {what} is invalid") from error


def _ensure_supported_depth(value, what):
    """Bound shape before any recursive copy, using the shared depth rule.

    A record can decode successfully yet still overflow ``copy.deepcopy`` or
    a response encoder. Refuse it here so every reader converges on the same
    actionable JSONDepthError instead of leaking RecursionError from a later step.
    """
    try:
        _ensure_metadata_depth(value)
    except ValueError as error:
        raise JSONDepthError(f"Chunk status {what} is too deeply nested") from error


def capture_chunk_state_file(path, *, what, limit=_MAX_CHUNK_STATE_BYTES):
    """Read one bounded snapshot/journal through the confined, nonblocking seam.

    Returns the exact bytes, or None for a genuinely absent path. A FIFO,
    alias, oversized or changed-while-reading file is a controlled ValueError:
    a reader never blocks on a writerless FIFO while holding a book lock and
    never creates or replaces the file it was asked to inspect.
    """
    _, raw = _capture_chunk_state(path, what=what, limit=limit, include_bytes=True)
    return raw


def _capture_chunk_state(path, *, what, include_bytes, limit=_MAX_CHUNK_STATE_BYTES):
    """Return the confined file's digest and, only for replay, its bytes."""
    from project_scope_files import capture_scope_file
    path = Path(os.path.abspath(path))
    try:
        proof, raw = capture_scope_file(os.fspath(path.parent), path.name,
                                        limit=limit, include_bytes=include_bytes)
    except (ValueError, FileNotFoundError) as error:
        raise ValueError(
            f"Chunk status {what} is unreadable or not a bounded regular file") from error
    return proof['sha256'], raw


def _get_cache_version(path):
    version = get_chunk_state_file_version(path)
    if version is None or sys.platform != "win32":
        return version
    # Windows stat reports creation time. Also require native ChangeTime.
    from utils import get_file_cache_token
    return (*version, get_file_cache_token(path))


def _is_racy(version, checked_at_ns):
    # Use the start of the last verification, not just the current clock. An
    # undetected edit in the same tick must not age into a trusted cache hit.
    if version is None:
        return False
    if sys.platform == "win32":
        from utils import is_file_cache_token_trusted
        if not is_file_cache_token_trusted(version[5], checked_at_ns):
            return True
    return (max(version[3:5]) >= checked_at_ns - 1_000_000_000
            or time.time_ns() < checked_at_ns)


class _JournalWatch:
    """Avoid rehashing a growing log while every append keeps its stat recent.

    A Linux file watch supplements matching stat data between locked writes.
    Any unexpected event, lost watch or unavailable API falls back to reading
    the file. Compaction always checks the bytes independently of this hint.
    """
    def __init__(self, path):
        import ctypes
        library = ctypes.CDLL(None)
        initialize = library.inotify_init1
        watch = library.inotify_add_watch
        self.fd = initialize(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            raise OSError("Journal watch unavailable")
        self.close = weakref.finalize(self, os.close, self.fd)
        # IN_MODIFY | IN_ATTRIB | IN_DELETE_SELF | IN_MOVE_SELF | IN_DONT_FOLLOW
        if watch(self.fd, os.fsencode(path), 0x2 | 0x4 | 0x400 | 0x800 | 0x02000000) < 0:
            self.close()
            raise OSError("Journal watch unavailable")

    def check(self, *, appended=False):
        try:
            # An inode watch has no name. Consume at most the single IN_MODIFY
            # from our own append. Further events invalidate the next hit.
            event = os.read(self.fd, 16)
        except BlockingIOError:
            return not appended
        except OSError:
            return False
        return appended and int.from_bytes(event[4:8], sys.byteorder) == 0x2


class ChunkStatusJournal:
    """Cache only a verified snapshot plus fsynced transitions, bound to a book."""
    recovery_voice_files: ContextVar[tuple[ExitStack, dict[tuple, str]] | None] = ContextVar(
        "recovery_voice_files", default=None)

    @classmethod
    @contextmanager
    def recovery_scan(cls, *, reuse=False):
        """Keep protected readers through the last status write of one Cancel or restart."""
        if reuse and cls.recovery_voice_files.get() is not None:
            yield
            return
        with ExitStack() as readers:
            hashes = {}
            token = cls.recovery_voice_files.set((readers, hashes))
            try:
                yield
            finally:
                cls.recovery_voice_files.reset(token)
                hashes.clear()

    def __init__(self, chunks_path, book_identity):
        self.snapshot = Path(chunks_path)
        self.path = Path(get_chunk_status_journal_path(chunks_path))
        # The number of the last journal. It outlives every journal, so the name
        # is hidden: git and the run information ignore it.
        self._generation_path = self.path.with_name(f".{self.path.name}.generation")
        self.book_identity = copy.deepcopy(book_identity)
        # Every method that uses one of the values typed Any loads the files first.
        self._versions: Any = None
        self._checked_at_ns = 0
        self._journal_watch = None
        self._snapshot_sha256 = None
        self._journal_hash: Any = None
        # The part that a repair keeps: no torn bytes, no unpublished compaction.
        self._kept_hash: Any = None
        self._kept_size = 0
        self._journal_start: Any = None
        self._rows: Any = None
        self._by_uid: Any = None
        self._uid_index: Any = None
        self._audio_references: Any = None
        self._sequence = 0
        self._prefix = None
        self._compacted = False
        self._adopted_restart = False

    @staticmethod
    def get_row_for_save(row):
        """Expire recovery evidence when the render ends, including on a full edit.

        An update can set a field but not remove one. Restoring a take from
        before its line had a counter therefore sets ``take`` to None, and the
        key is dropped here if the row's own receipt was made without it.
        """
        if "_prior_done" in row and row.get("status") != "generating":
            row = row.copy()
            del row["_prior_done"]
        if row.get("take", 0) is None:
            proof = row.get("take_publication")
            dependencies = proof.get("dependencies") if isinstance(proof, dict) else None
            if isinstance(dependencies, dict):
                from project import get_chunk_generation_inputs
                from synthesis_recovery_identity import get_recovery_digest
                first = {key: value for key, value in row.items() if key != "take"}
                if get_recovery_digest(get_chunk_generation_inputs(first)) == dependencies.get("inputs_sha256"):
                    return first
        return row

    class RecoveryChanged(Exception):
        """The selected voice or recording changed before the status write."""

        def __init__(self, indices):
            super().__init__("Interrupted recording changed before recovery")
            self.indices = indices

    @staticmethod
    def get_recovery_fields(manager, row, chunks, journal):
        """Return fields and an optional final check for this locked UID transition."""
        from publication_chunks import get_interrupted_chunk_statuses, get_prior_done_evidence
        from timeline_anchors import build_uid_index, resolve_timeline_anchors

        starting = row.get("status") != "generating"
        # Null rules out recovery, even with an old publication proof. A
        # missing key identifies renders started before we recorded this.
        fallback = {"_prior_done": None} if starting else {"status": "pending"}
        if starting and row.get("status") != "done":
            return fallback, None
        if journal is None:
            positions = build_uid_index(chunks)
        else:
            # get_row has just loaded both under the same file lock.
            chunks, positions = journal._rows, journal._uid_index
        try:
            index = positions[row["uid"]]
            if starting:
                voices = resolve_timeline_anchors(manager.get_voice_config_for_update(), uid_index=positions)
                return {"_prior_done": get_prior_done_evidence(manager, row, index, voices)}, None
            decisions = get_interrupted_chunk_statuses(manager, chunks, only_index=index, uid_index=positions)
            return {"status": decisions[index]}, decisions.ensure_current if decisions[index] == "done" else None
        except (ArithmeticError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError):
            # Unavailable evidence prevents restoration, never a fresh render.
            return fallback, None

    def _get_versions(self):
        return _get_cache_version(self.snapshot), _get_cache_version(self.path)

    def _matches_cached_content(self, versions, *, compact):
        snapshot, journal = versions
        if compact or _is_racy(snapshot, self._checked_at_ns):
            digest, _ = _capture_chunk_state(self.snapshot, what="snapshot", include_bytes=False)
            if digest != self._snapshot_sha256:
                return False
        if compact or _is_racy(journal, self._checked_at_ns):
            if not compact and self._journal_watch is not None:
                if self._journal_watch.check():
                    return True
                self._journal_watch = None
            digest, _ = _capture_chunk_state(self.path, what="journal", include_bytes=False)
            return digest == (self._journal_hash.hexdigest() if self._journal_hash is not None else None)
        return True

    def _load(self, *, compact=False):
        if compact and self._adopted_restart:
            raise ValueError("Chunk status files changed outside this journal")
        checked_at_ns = time.time_ns()
        versions = self._get_versions()
        cached = versions == self._versions
        self._versions = None
        if not cached or not self._matches_cached_content(versions, compact=compact):
            self._journal_watch = None
            raw = capture_chunk_state_file(self.snapshot, what="snapshot")
            if raw is None:
                raise ValueError("Chunk status snapshot is missing while a journal is retained")
            journal = capture_chunk_state_file(self.path, what="journal")
            self._load_bytes(raw, journal, compact=compact)
        if versions != self._get_versions():
            self._rows = None
            raise ValueError("Chunk status files changed while reading")
        self._versions = versions
        self._checked_at_ns = checked_at_ns

    def get_rows_from_bytes(self, snapshot_bytes, journal_bytes, *, compact=False):
        """Replay caller-bound immutable file snapshots using the native rules."""
        self._versions = None
        self._load_bytes(snapshot_bytes, journal_bytes, compact=compact)
        if not compact:
            self._adopted_restart = False
        return copy.deepcopy(self._rows)

    def _load_bytes(self, raw, journal, *, compact=False):
        rows = _decode_json(raw, "snapshot")
        _ensure_supported_depth(rows, "snapshot")
        if (not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)
                or any(not isinstance(row.get("uid"), str) or not row["uid"] for row in rows)
                or len({row["uid"] for row in rows}) != len(rows)):
            raise ValueError("Chunk status snapshot requires unique nonempty UIDs")
        by_uid = {row["uid"]: row for row in rows}
        sequence, prefix, compacted = 0, None, False
        start: Any = None
        digest = hashlib.sha256(raw).hexdigest()
        if journal is not None:
            complete = journal[:journal.rfind(b"\n") + 1]
            lines = complete.splitlines()
            if not lines:
                raise ValueError("Chunk status journal has no committed header")
            records = [_decode_json(line, "journal record") for line in lines]
            for record in records:
                _ensure_supported_depth(record, "journal record")
            header = records.pop(0)
            if (not isinstance(header, dict) or header.get("version") != 1
                    or header.get("book_identity") != self.book_identity):
                raise ValueError("Chunk status journal book identity mismatch")
            start = self._get_journal_start(header)
            targets = [record.get("snapshot_sha256") for record in records
                       if isinstance(record, dict) and record.get("type") == "compact"]
            compacted = bool(targets and digest == targets[-1])
            if digest != header.get("snapshot_sha256") and not compacted:
                raise ValueError("Chunk status snapshot changed outside its journal")
            for record in records:
                if not isinstance(record, dict) or record.get("sequence") != sequence + 1:
                    raise ValueError("Invalid chunk status journal sequence")
                sequence += 1
                if record.get("type") == "compact":
                    if record is not records[-1] or not isinstance(record.get("snapshot_sha256"), str):
                        raise ValueError("Invalid chunk status compaction record")
                    if not compacted:
                        logger.warning("Chunk status compaction was not published: %s", self.path)
                        prefix = b"\n".join(lines[:-1]) + b"\n"
                        sequence -= 1
                    continue
                changes, uid = record.get("changes"), record.get("uid")
                if (record.get("type") != "update" or not isinstance(uid, str)
                        or not isinstance(changes, dict) or not changes
                        or not set(changes).issubset(FIELDS)):
                    raise ValueError("Invalid chunk status update record")
                if not compacted:
                    if uid not in by_uid:
                        raise ValueError("Chunk status journal UID is missing")
                    by_uid[uid] = self.get_row_for_save({**by_uid[uid], **changes})
            if complete != journal:
                logger.warning("Ignoring uncommitted trailing chunk status bytes: %s", self.path)
                if prefix is None:
                    prefix = complete
        # Replaying a valid v1 edit does not authorize replacing it with rows
        # from an earlier read. Keep the last fsynced or cold-loaded pair
        # pinned, including across get_rows_from_bytes and failed rechecks.
        journal_hash = hashlib.sha256(journal) if journal is not None else None
        if compact and self._adopted_restart:
            raise ValueError("Chunk status files changed outside this journal")
        adopted_restart = False
        adopted_compaction = False
        if compact and self._snapshot_sha256 is not None and (
                digest != self._snapshot_sha256 or (journal_hash is None) != (self._journal_hash is None)):
            raise ValueError("Chunk status files changed outside this journal")
        if self._journal_hash is not None and journal_hash is None:
            adopted_compaction = True
        if self._journal_hash is not None and journal_hash is not None:
            same = journal_hash.digest() == self._journal_hash.digest()
            published = digest == self._snapshot_sha256
            # A second app writer may have changed the files under the chunk
            # lock. Replay can adopt what that writer leaves. A stale
            # compaction cannot adopt it on behalf of its caller's rows.
            if not compact:
                if not same:
                    known = memoryview(journal)[:self._kept_size]
                    same = hashlib.sha256(known).digest() == self._kept_hash.digest()
                # The compact record after our bytes names this snapshot.
                published = published or compacted
                if self._is_later_journal(start):
                    # That writer compacted our journal and started this one.
                    # The header check above ties it to this snapshot.
                    same = published = True
                    adopted_restart = True
            if not (same and published):
                raise ValueError("Chunk status files changed outside this journal")
        rows = list(by_uid.values())
        self._rows, self._by_uid = rows, by_uid
        # Status deltas cannot move lines. Rebuild once per snapshot, never
        # copy every row to resolve a voice timeline for a single UID.
        self._uid_index = {uid: index for index, uid in enumerate(by_uid)}
        self._audio_references = Counter(
            get_chunk_audio_key(self.snapshot, path) for row in rows
            for path in (row.get("audio_path"), *get_retained_audio_paths(row)))
        self._retained_bytes = sum(get_retained_take_bytes(row) for row in rows)
        if self._retained_bytes > MAX_BOOK_RECEIPT_BYTES:
            raise ValueError('Retained prior-take metadata exceeds its book limit.')
        self._sequence, self._prefix, self._compacted = sequence, prefix, compacted
        self._snapshot_sha256 = digest
        self._journal_hash = journal_hash
        self._kept_hash = hashlib.sha256(prefix) if prefix is not None else journal_hash
        self._kept_size = len(prefix if prefix is not None else journal or b"")
        self._journal_start = start
        if adopted_restart or adopted_compaction:
            self._adopted_restart = True
        if adopted_restart:
            logger.info(
                "Adopted restarted chunk status journal %s (generation %s)",
                self.path.name,
                start[3] if start[3] is not None else "legacy",
            )

    def get_rows(self):
        self._load()
        self._adopted_restart = False
        return copy.deepcopy(self._rows)

    def get_row(self, uid):
        self._load()
        return copy.deepcopy(self._by_uid.get(uid))

    def is_audio_path_referenced(self, audio_path):
        self._load()
        return self._audio_references[get_chunk_audio_key(self.snapshot, audio_path)] > 0

    @staticmethod
    def _is_token(value):
        # The app writes hex. ASCII also proves that an epoch can be saved again.
        return type(value) is str and bool(value) and value.isascii()

    @staticmethod
    def _is_generation(value):
        return type(value) is int and 1 <= value <= _MAX_JOURNAL_GENERATION

    @classmethod
    def _get_journal_start(cls, header):
        """Tell one journal from the next. Older app versions write no ID, epoch or generation."""
        raw_id = header.get("journal_id")
        journal_id = raw_id if cls._is_token(raw_id) else None
        epoch = header.get("journal_epoch")
        generation = header.get("journal_generation")
        if (journal_id is None or not cls._is_token(epoch)
                or not cls._is_generation(generation)):
            epoch = generation = None
        return header.get("snapshot_sha256"), journal_id, epoch, generation

    def _is_later_journal(self, start):
        """Tell the journal that replaced ours from an older one that was restored.

        The snapshot cannot show this. A compaction can publish the bytes it
        started from, and a restore can replace or touch that file as well.
        Times cannot show it either, because the clock can repeat or go back.
        A different epoch means the counter was lost or replaced, so generation
        numbers across epochs cannot be ordered.
        """
        old_snapshot, old_id, old_epoch, old_generation = self._journal_start
        snapshot, journal_id, epoch, generation = start
        if old_id is not None and journal_id == old_id:
            return False
        if old_generation is None:
            return generation is not None or snapshot != old_snapshot
        return epoch == old_epoch and generation > old_generation

    def _get_saved_generation(self):
        """Read the last journal's epoch and number, or (None, 0) if missing or damaged.

        This file holds no saved progress, so damage here must not block a
        save. A missing or damaged counter returns no epoch so the next journal
        starts a fresh epoch and never reuses numbers from an older journal.
        """
        try:
            version = get_chunk_state_file_version(self._generation_path)
            if version is None:
                return None, 0
            flags = (os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                     | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
            fd = os.open(self._generation_path, flags)
            try:
                info = os.fstat(fd)
                if (not stat.S_ISREG(info.st_mode)
                        or (info.st_dev, info.st_ino) != version[:2]
                        or info.st_size > _MAX_GENERATION_BYTES):
                    raise ValueError("Chunk status journal counter is invalid")
                parts, total = [], 0
                while True:
                    block = os.read(fd, _MAX_GENERATION_BYTES + 1 - total)
                    if not block:
                        break
                    total += len(block)
                    if total > _MAX_GENERATION_BYTES:
                        raise ValueError("Chunk status journal counter is invalid")
                    parts.append(block)
                raw = b"".join(parts)
            finally:
                os.close(fd)
            saved = _decode_json(raw, "journal counter")
            if (isinstance(saved, dict) and self._is_token(saved.get("epoch"))
                    and self._is_generation(saved.get("generation"))):
                return saved["epoch"], saved["generation"]
        except (OSError, ValueError):
            pass
        logger.warning("Replacing a damaged chunk journal counter: %s", self._generation_path)
        return None, 0

    def _save_generation(self, epoch, generation):
        save_adapter_publication_bytes(
            str(self._generation_path),
            _get_json_bytes({"epoch": epoch, "generation": generation}) + b"\n")

    def _ensure_generation_saved(self):
        """Record our journal's epoch and number before that journal is deleted."""
        epoch, generation = self._journal_start[2], self._journal_start[3]
        if generation is None:
            return
        saved_epoch, saved_generation = self._get_saved_generation()
        if saved_epoch != epoch or saved_generation < generation:
            if saved_epoch is not None and saved_epoch != epoch:
                logger.warning(
                    "Restoring chunk journal counter epoch to match active journal: %s",
                    self._generation_path)
            self._save_generation(epoch, generation)

    def _save_journal(self, data, *, start=None):
        self._versions = None
        self._journal_watch = None
        save_adapter_publication_bytes(str(self.path), data)
        self._journal_hash = self._kept_hash = hashlib.sha256(data)
        self._kept_size = len(data)
        if start is not None:
            self._journal_start = start
        self._versions = self._get_versions()

    def ensure_writable(self, *, compact=False):
        """Preserve a torn journal before repairing; finish published compaction."""
        self._load(compact=compact)
        if self._prefix is not None:
            backup = self.path.with_name(self.path.name + ".torn-" + uuid.uuid4().hex)
            save_adapter_publication_bytes(str(backup), self.path.read_bytes())
            self._save_journal(self._prefix)
            self._prefix = None
        if self._compacted:
            self._ensure_generation_saved()
            self._versions = None
            self.path.unlink()
            sync_adapter_directory(str(self.path.parent))
            self._compacted = False
            self._sequence = 0
        if not self.path.exists():
            # A compaction can publish the snapshot it started from. Then only
            # the ID and generation tell another manager this is the next
            # journal, not an edit or an older one. Save the number first, so
            # no later journal can get it again.
            epoch, generation = self._get_saved_generation()
            if epoch is None or generation >= _MAX_JOURNAL_GENERATION:
                epoch, generation = uuid.uuid4().hex, 1
            else:
                generation += 1
            self._save_generation(epoch, generation)
            header = {"version": 1, "book_identity": self.book_identity,
                      "snapshot_sha256": self._snapshot_sha256,
                      "journal_id": uuid.uuid4().hex, "journal_epoch": epoch,
                      "journal_generation": generation}
            self._save_journal(_get_json_bytes(header) + b"\n",
                               start=self._get_journal_start(header))

    def _append(self, record, before_append=None):
        record = dict(record, sequence=self._sequence + 1)
        payload = _get_json_bytes(record) + b"\n"
        armed = False
        if self._journal_watch is None and sys.platform == "linux":
            try:
                self._journal_watch = _JournalWatch(self.path)
                armed = True
            except (AttributeError, ImportError, OSError):
                pass  # Stream recent journals when the kernel cannot watch them.
        snapshot, journal = self._versions
        self._versions = None  # a failed append must force recovery on the next read
        with self.path.open("ab") as handle:
            # Opening the append stream is the last potentially blocking
            # preparation. Serialization performs no durable mutation, so the
            # caller's guard runs here, after the descriptor exists and
            # immediately before the first observable write (R2/R5/F01).
            if before_append is not None:
                before_append()
            if self._get_versions() != (snapshot, journal):
                raise ValueError("Chunk status files changed outside this journal")
            watch = self._journal_watch
            watch_changed = watch is not None and not watch.check()
            if (watch_changed
                    or (watch is None or armed) and _is_racy(journal, self._checked_at_ns)):
                digest, _ = _capture_chunk_state(self.path, what="journal", include_bytes=False)
                if digest != self._journal_hash.hexdigest():
                    raise ValueError("Chunk status files changed outside this journal")
            handle.write(payload)
            handle.flush()
            # Consume the append event before the blocking sync. An event
            # during sync must invalidate the prefix even when stat collides.
            own_event = watch is not None and watch.check(appended=True)
            after_write = _get_cache_version(self.path)
            os.fsync(handle.fileno())
        versions = self._get_versions()
        current = versions[1]
        if (versions[0] != snapshot or current is None or current[:2] != journal[:2]
                or current[2] != journal[2] + len(payload)):
            raise ValueError("Chunk status files changed outside this journal")
        updated_hash = self._journal_hash.copy()
        updated_hash.update(payload)
        if watch is None:
            uncertain = _is_racy(current, self._checked_at_ns)
        else:
            uncertain = not own_event or not watch.check()
        if current != after_write or uncertain:
            self._journal_watch = None
            digest, _ = _capture_chunk_state(self.path, what="journal", include_bytes=False)
            if digest != updated_hash.hexdigest():
                raise ValueError("Chunk status files changed outside this journal")
        self._journal_hash = updated_hash
        if record["type"] == "update":
            self._kept_hash, self._kept_size = updated_hash, current[2]
        self._sequence += 1
        self._versions = versions

    def apply_update(self, uid, changes, before_append=None):
        self.ensure_writable()
        if (uid not in self._by_uid or not isinstance(changes, dict) or not changes
                or not set(changes).issubset(FIELDS)):
            raise ValueError("Invalid chunk status update")
        previous = self._by_uid[uid]
        updated = self.get_row_for_save({**previous, **copy.deepcopy(changes)})
        retained_bytes = self._retained_bytes - get_retained_take_bytes(previous) + get_retained_take_bytes(updated)
        if retained_bytes > MAX_BOOK_RECEIPT_BYTES:
            raise ValueError('Prior-take metadata is full. Disable automatic history before editing more lines.')
        before_paths = (previous.get('audio_path'), *get_retained_audio_paths(previous))
        after_paths = (updated.get('audio_path'), *get_retained_audio_paths(updated))
        self._append({"type": "update", "uid": uid, "changes": changes},
                     before_append=before_append)
        for path in before_paths:
            key = get_chunk_audio_key(self.snapshot, path)
            self._audio_references[key] -= 1
            if not self._audio_references[key]: del self._audio_references[key]
        for path in after_paths:
            self._audio_references[get_chunk_audio_key(self.snapshot, path)] += 1
        self._retained_bytes = retained_bytes
        # Keep the shared object in the ordered rows and the UID index.
        previous.clear()
        previous.update(updated)
        return copy.deepcopy(updated)

    def save_compacted(self, rows, save_snapshot=None, before_replace=None):
        """Journal the target hash before atomically replacing the snapshot."""
        payload = json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        target = hashlib.sha256(payload).hexdigest()
        self.ensure_writable(compact=True)
        self._ensure_generation_saved()
        versions = self._versions

        def check_before_append():
            # A caller-supplied guard can run arbitrary code after validation.
            # Recheck its inputs before even the compact record becomes durable.
            if before_replace is not None:
                before_replace()
                if not self._matches_cached_content(versions, compact=True):
                    raise ValueError("Chunk status files changed outside this journal")
            if self._get_versions() != versions:
                raise ValueError("Chunk status files changed outside this journal")

        skipped_compact = target == self._snapshot_sha256
        if skipped_compact:
            # A matching digest would make recovery skip the journal before
            # publication. Keep replay active until the journal is removed.
            self._versions = None
            check_before_append()
            published_from = versions
        else:
            self._append({"type": "compact", "snapshot_sha256": target}, before_append=check_before_append)
            published_from = self._versions
            self._versions = None
        journal_version = published_from[1]

        def check_before_replace(*, verify_content=True):
            if before_replace is not None:
                before_replace()
            if (not self._matches_cached_content(published_from, compact=verify_content)
                    or self._get_versions() != published_from):
                raise ValueError("Chunk status files changed outside this journal")

        if save_snapshot is None:
            save_adapter_publication_bytes(
                str(self.snapshot), payload,
                before_replace=lambda: check_before_replace(
                    verify_content=before_replace is not None or skipped_compact))
        else:
            save_snapshot(rows, check_before_replace=check_before_replace)
        self._snapshot_sha256 = target
        current_journal = _get_cache_version(self.path)
        if current_journal != journal_version:
            raise ValueError("Chunk status files changed outside this journal")
        if self._journal_watch is not None:
            if not self._journal_watch.check():
                raise ValueError("Chunk status files changed outside this journal")
        elif skipped_compact or _is_racy(current_journal, self._checked_at_ns):
            digest, _ = _capture_chunk_state(self.path, what="journal", include_bytes=False)
            if (digest != self._journal_hash.hexdigest()
                    or _get_cache_version(self.path) != journal_version):
                raise ValueError("Chunk status files changed outside this journal")
        self._journal_watch = None
        self.path.unlink()
        self._journal_hash = None
        sync_adapter_directory(str(self.path.parent))

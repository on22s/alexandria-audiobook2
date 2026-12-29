"""Bounded, explicit immutable snapshots; chunk metadata alone selects audio."""
from contextlib import contextmanager, ExitStack
import copy
import errno
import hashlib
import json
from json_depth import JSONDepthError, loads_bounded
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import threading
import time
import uuid

from adapter_publication import sync_adapter_directory
from audio_generation_owner import AudioGenerationCancelled
from audio_validation import GeneratedAudioError, validate_wav_container
from file_access import FileAliasError, TakeCopyError
from utils import file_lock
from take_metadata_pool import compact_metadata, expand_metadata

MAX_RECORDS = 4096
MAX_LINE_RECORDS = 16
MAX_AUDIO_BYTES = 64 * 1024**2
MAX_PAYLOAD_BYTES = 1024**3
MAX_MANIFEST_BYTES = 16 * 1024**2
MAX_RECORD_BYTES = 128 * 1024
MAX_METADATA_DEPTH = 64
RETIRED_HISTORY_DIR = 'retired_take_history'
MAX_RETIRED_BUNDLES = 512
_VERSION = re.compile(r'[0-9a-f]{32}')
_PENDING_BUNDLE = re.compile(r'^\.pending-([0-9a-f]{32})$')
_DIGEST = re.compile(r'[0-9a-f]{64}')
_SUFFIXES = {'.wav', '.mp3', '.flac', '.ogg'}
# A pending bundle that recovery had to leave in place is looked at again after
# this many seconds (or immediately if its folder/manifest stat changes), rather
# than paying recovery I/O on every book operation. Warnings are logged once per
# process start for each (bundle, reason).
_PENDING_RETRY_SECONDS = 60.0
_DEFERRED_PENDING_LOCK = threading.Lock()
_DEFERRED_PENDING: dict[tuple[str, str, int], tuple[float, tuple | None, frozenset[str]]] = {}


def _get_pending_stat_signature(entry):
    """Cheap stat-only fingerprint of a pending bundle and its manifest."""
    try:
        dir_info = os.lstat(entry)
    except OSError:
        return None
    dir_sig = (dir_info.st_mode, dir_info.st_ino, dir_info.st_mtime_ns, dir_info.st_ctime_ns)
    if not stat.S_ISDIR(dir_info.st_mode):
        return (dir_sig, None)
    try:
        man_info = os.lstat(entry / 'manifest.json')
        man_sig = (man_info.st_mode, man_info.st_ino, man_info.st_size,
                   man_info.st_mtime_ns, man_info.st_ctime_ns)
    except OSError as exc:
        man_sig = ('errno', exc.errno)
    return (dir_sig, man_sig)


def _get_deferred_pending_snapshot():
    with _DEFERRED_PENDING_LOCK:
        return dict(_DEFERRED_PENDING)


def _is_deferred_pending_entry(key, entry, snapshot, now):
    state = snapshot.get(key)
    if state is None:
        return False
    retry_at, saved_sig, _logged = state
    if now >= retry_at or saved_sig is None:
        return False
    return _get_pending_stat_signature(entry) == saved_sig


def _defer_pending_bundle(key, signature, *, retry_once=False, until_restart=False, spent=0.0, log=None, tag=None, message=None, args=()):
    """Defer a kept pending bundle for _PENDING_RETRY_SECONDS and log at most once per start.

    After a try that took `spent` seconds the wait is at least 100 times as long:
    comparing a long book's audio must not hold the book again every minute."""
    should_log = False
    with _DEFERRED_PENDING_LOCK:
        if len(_DEFERRED_PENDING) >= 1024 and key not in _DEFERRED_PENDING:
            _DEFERRED_PENDING.clear()
        existing = _DEFERRED_PENDING.get(key)
        logged = existing[2] if existing is not None else frozenset()
        if tag is not None and tag not in logged:
            logged = logged | {tag}
            should_log = True
        first_transient = retry_once and existing is None
        retry_at = 0.0 if first_transient else float('inf') if until_restart else time.monotonic() + max(_PENDING_RETRY_SECONDS, 100 * spent)
        _DEFERRED_PENDING[key] = (retry_at, signature, logged)
    if should_log and log is not None and message is not None:
        log.warning(message, *args)


def _clear_deferred_pending_bundle(key):
    with _DEFERRED_PENDING_LOCK:
        _DEFERRED_PENDING.pop(key, None)


class TakeAudioOutsideSnapshotBounds(ValueError):
    """Valid output may be ineligible for bounded optional take evidence."""


class TakeFileChangedError(ValueError):
    """A file changed while it was read, so what was read is not the take."""


def _is_missing_file_error(error):
    return isinstance(error, (FileNotFoundError, NotADirectoryError))


def _get_real_open_error(path, error):
    """A folder that may not be opened is refused as if it were a link (ValueError). -> the real reason then."""
    if isinstance(error, ValueError):
        try:
            path.lstat()
        except PermissionError as refused:
            return refused
        except (OSError, ValueError):
            pass
    return error


def _encode(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('ascii')


def _ensure_metadata_depth(value):
    # JSON's parser can accept nesting which later deepcopy/response encoding
    # cannot. Admit bounded structure before any recursive record operation.
    # Iterator frames use memory proportional to depth, not record breadth.
    frames = [iter((value,))]
    deepest = 0
    while frames:
        try:
            item = next(frames[-1])
        except StopIteration:
            frames.pop()
            continue
        if type(item) is dict:
            children = iter(item.values())
        elif type(item) is list:
            children = iter(item)
        else:
            continue
        if len(frames) > MAX_METADATA_DEPTH:
            raise ValueError('Take history metadata is too deeply nested; existing audio was preserved.')
        deepest = max(deepest, len(frames))
        frames.append(children)
    return deepest


def _version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _ensure_plain_path(path, root):
    from direct_path_admission import is_plain_path
    path = Path(os.path.abspath(path))
    if not is_plain_path(path) or not is_plain_path(root):
        raise FileAliasError('Take history does not accept file or directory aliases.')
    # Admitted administrator aliases (#1659) resolve away; compare canonical forms.
    path = Path(os.path.realpath(path))
    try:
        parts = path.relative_to(os.path.realpath(root)).parts
    except ValueError as error:
        raise ValueError('Take audio must stay inside the project.') from error
    return path


def _open_regular(path, root, limit, *, allow_empty=False, opener=None,
                  allow_hardlinks=False, file_description=None):
    path = _ensure_plain_path(path, root)
    before = path.lstat()
    if (not stat.S_ISREG(before.st_mode) or before.st_nlink < 1
            or (not allow_hardlinks and before.st_nlink != 1)
            or not (0 if allow_empty else 1) <= before.st_size <= limit):
        raise ValueError((file_description or 'Take history')
                         + ' needs a nonempty, bounded regular file'
                         + ('.' if allow_hardlinks else ' without hard links.'))
    if opener is None:
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
        try:
            stream = os.fdopen(fd, 'rb')
        except BaseException:
            os.close(fd)
            raise
    else:
        stream = opener(path)
    try:
        fd = stream.fileno()
        if _version(os.fstat(fd)) != _version(before):
            raise TakeFileChangedError((file_description or 'Take') + ' file changed while opening.')
        return stream, before
    except BaseException:
        stream.close()
        raise


def _check_cancelled(cancel_check):
    if cancel_check is not None and cancel_check():
        raise AudioGenerationCancelled()


def _hash(stream, limit, *, cancel_check=None):
    from audio_source_io import read_bounded_audio_hash
    return read_bounded_audio_hash(stream, limit, lambda: _check_cancelled(cancel_check))


def _is_unreadable(path, root):
    """Read the whole recording once more. -> True if that fails too."""
    try:
        with _open_regular(path, root, MAX_AUDIO_BYTES, allow_hardlinks=True)[0] as stream:
            _hash(stream, MAX_AUDIO_BYTES)
    except OSError:
        return True
    except ValueError as error:
        return isinstance(_get_real_open_error(path, error), OSError)  # else it can be read, but it changed
    return False


def _decode(stream, *, cancel_check=None, source_path=None):
    import numpy as np
    import soundfile as sf
    try:
        _check_cancelled(cancel_check)
        validate_wav_container(stream, 'Take snapshot',
                               cancel_check=lambda: _check_cancelled(cancel_check))
    except GeneratedAudioError as error:
        raise ValueError(str(error)) from error
    stream.seek(0)
    with sf.SoundFile(stream, closefd=False) as audio:
        rate, channels, expected = audio.samplerate, audio.channels, audio.frames
        if not 0 < rate <= 192000 or channels not in (1, 2) or not 0 < expected <= rate * 600:
            raise TakeAudioOutsideSnapshotBounds('Take snapshots support mono/stereo audio of at most ten minutes.')
        if audio.format == 'MP3':
            from audio_pcm_decode import decode_audio_pcm
            if source_path is None:
                raise ValueError('MPEG validation needs its admitted seekable source path.')
            return decode_audio_pcm(stream, source_path, frames=expected,
                sample_rate=rate, channels=channels, source_limit=MAX_AUDIO_BYTES,
                check_active=lambda: _check_cancelled(cancel_check),
                cancellation_errors=(AudioGenerationCancelled,))
        frames = 0
        while True:
            _check_cancelled(cancel_check)
            block = audio.read(65536, dtype='float32', always_2d=True)
            if not len(block):
                break
            frames += len(block)
            if frames > expected or not np.isfinite(block).all():
                raise ValueError('Take audio has invalid or non-finite decoded samples.')
        if frames != expected:
            raise ValueError('Take audio is truncated.')
    return dict(frames=frames, sample_rate=rate, channels=channels)


class AudioTakeHistory:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.directory = self.root / 'take_history'
        self.retired_directory = self.root / RETIRED_HISTORY_DIR
        self.manifest = self.directory / 'manifest.json'
        self.pending = self.directory / 'manifest.pending'
        self._compact_records = {}

    @contextmanager
    def _locked(self, *, cancel_check=None):
        _check_cancelled(cancel_check)
        _ensure_plain_path(self.directory, self.root)
        self.directory.mkdir(exist_ok=True)
        lock = Path(str(self.manifest) + '.lock')
        _ensure_plain_path(lock, self.root)
        if lock.exists() and (not lock.is_file() or lock.stat().st_nlink != 1):
            raise ValueError('Take history lock must be a regular owned file.')
        with ExitStack() as stack:
            if cancel_check is None:
                stack.enter_context(file_lock(str(self.manifest)))
            else:
                # Never hold an audio task mutex while waiting or copying. The
                # callback may briefly reacquire it to admit the owning task.
                deadline = time.monotonic() + 10
                while True:
                    _check_cancelled(cancel_check)
                    try:
                        stack.enter_context(file_lock(str(self.manifest), timeout=0))
                    except TimeoutError:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise
                        time.sleep(min(.05, remaining))
                    else:
                        break
            _check_cancelled(cancel_check)
            for path in (self.manifest, self.pending):
                _ensure_plain_path(path, self.root)
                if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
                    raise ValueError('Take history metadata must be a regular owned file.')
                if path == self.pending and path.exists() and path.stat().st_size > MAX_MANIFEST_BYTES:
                    raise ValueError('Interrupted take metadata exceeds its size limit; it was preserved.')
            yield self._load()

    def _load(self):
        if not self.manifest.exists():
            return {'version': 1, 'records': []}
        stream, info = _open_regular(self.manifest, self.root, MAX_MANIFEST_BYTES)
        with stream:
            # Allocate for the admitted extent, rather than16MiB on every small
            # list. One extra byte and the version checks still refuse growth.
            data = stream.read(info.st_size + 1)
            if len(data) != info.st_size or _version(os.fstat(stream.fileno())) != _version(info):
                raise ValueError('Take metadata changed while reading; it was preserved.')
        if _version(_ensure_plain_path(self.manifest, self.root).stat()) != _version(info):
            raise ValueError('Take metadata changed while reading; it was preserved.')
        return self.parse_manifest_bytes(data)

    def parse_manifest_bytes(self, data, *, cancel_check=None):
        """Validate an already captured manifest without rereading its path."""
        _check_cancelled(cancel_check)
        if not isinstance(data, bytes) or len(data) > MAX_MANIFEST_BYTES:
            raise ValueError('Take history manifest exceeds its size limit.')
        try:
            document = loads_bounded(data, max_depth=MAX_METADATA_DEPTH)
        except (JSONDepthError, RecursionError) as error:
            raise ValueError('Take history manifest is too deeply nested; existing audio was preserved.') from error
        if type(document) is dict and document.get('version') == 3:
            document = expand_metadata(document, encode=_encode, max_records=MAX_RECORDS,
                                       max_record_bytes=MAX_RECORD_BYTES,
                                       max_manifest_bytes=MAX_MANIFEST_BYTES,
                                       check_depth=_ensure_metadata_depth)
        for _ in self._iter_validated_record_bytes(document):
            _check_cancelled(cancel_check)
        _check_cancelled(cancel_check)
        return document

    def _validate(self, document):
        for _ in self._iter_validated_record_bytes(document):
            pass
        return document

    def _iter_validated_record_bytes(self, document):
        depth = _ensure_metadata_depth(document)
        if (type(document) is not dict or set(document) != {'version', 'records'}
                or type(document['version']) is not int or document['version'] not in (1, 2) or type(document['records']) is not list
                or len(document['records']) > MAX_RECORDS):
            raise ValueError('Take history manifest is invalid; existing audio was preserved.')
        seen, counts, total = set(), {}, 0
        for row in document['records']:
            if type(row) is not dict:
                raise ValueError('Take history record is invalid; existing audio was preserved.')
            raw = _encode(row)
            if (len(raw) > MAX_RECORD_BYTES
                    or type(row.get('version')) is not str or not _VERSION.fullmatch(row['version'])
                    or type(row.get('sha256')) is not str or not _DIGEST.fullmatch(row['sha256'])
                    or type(row.get('book_token')) is not str or not _DIGEST.fullmatch(row['book_token'])
                    or type(row.get('uid')) is not str or not 0 < len(row['uid']) <= 128
                    or row.get('state') not in ('pending', 'ready', 'deleted', 'purging')
                    or type(row.get('protected')) is not bool
                    or type(row.get('captured')) is not dict
                    or type(row.get('created')) not in (int, float) or not 0 <= row['created'] <= 253402300799
                    or type(row.get('bytes')) is not int or not 0 < row['bytes'] <= MAX_AUDIO_BYTES
                    or type(row.get('suffix')) is not str or row['suffix'] not in _SUFFIXES
                    or row['version'] in seen):
                raise ValueError('Take history record is invalid; existing audio was preserved.')
            seen.add(row['version']); total += row['bytes']
            key = (row['book_token'], row['uid']); counts[key] = counts.get(key, 0) + 1
            yield raw, depth
        if total > MAX_PAYLOAD_BYTES or any(n > MAX_LINE_RECORDS for n in counts.values()):
            raise ValueError('Take history exceeds its storage limits; existing audio was preserved.')

    def _save(self, document, *, pooled=True):
        fingerprints, depth = [], 0
        for raw, depth in self._iter_validated_record_bytes(document):
            fingerprints.append(hashlib.sha256(raw).digest())
        data = _encode(document)
        if len(data) > MAX_MANIFEST_BYTES:
            raise ValueError('Take history metadata is full. Remove an unneeded snapshot before saving another.')
        current_records = {}
        # Compact record wrappers add one level. Preserve deeply nested valid
        # legacy records in their original representation rather than widening
        # the parser/deepcopy bound or retaining an unreadable candidate.
        if pooled and depth < MAX_METADATA_DEPTH:
            minimum_saving = max(4096, (len(data) + 19) // 20)
            candidate = compact_metadata(document, encode=_encode, minimum_saving=minimum_saving,
                                         fingerprints=tuple(fingerprints), previous_records=self._compact_records)
            if candidate is not None and len(data) - len(candidate.encoded) >= minimum_saving:
                data, current_records = candidate.encoded, candidate.records
        # One declared, bounded pending name can be overwritten after interruption.
        # Its bytes never authorize payload creation until the manifest replaces.
        _ensure_plain_path(self.pending, self.root)
        fd = os.open(self.pending, os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        try:
            stream = os.fdopen(fd, 'w+b')
        except BaseException:
            os.close(fd)
            raise
        with stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_MANIFEST_BYTES:
                raise ValueError('Interrupted take metadata is unsupported; it was preserved.')
            stream.truncate(0)
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.replace(self.pending, self.manifest)
        sync_adapter_directory(str(self.directory))
        # Only one successfully published snapshot is retained. Cached content
        # is immutable bytes/tuples and is never an admission or validation gate.
        self._compact_records = current_records

    def apply_metadata_format(self, *, pooled):
        """Explicit reversible metadata conversion under the archive lock."""
        if type(pooled) is not bool:
            raise ValueError('Choose compact or expanded take metadata.')
        with self._locked() as document:
            if not self.manifest.exists():
                raise ValueError('There is no saved take metadata to convert.')
            self._ensure_inventory(document)
            self._save(document, pooled=pooled)

    def enable_automatic_format(self, *, cancel_check=None):
        """Fence older manual-only writers before any automatic hold is saved."""
        with self._locked(cancel_check=cancel_check) as document:
            self._ensure_inventory(document)
            if document['version'] == 1:
                document['version'] = 2
                self._save(document)

    def verify_retained(self, version, sha256, book_token, uid, captured, *, cancel_check=None):
        """Verify a committed predecessor without reopening a reused source slot."""
        with self._locked(cancel_check=cancel_check) as document:
            if document['version'] != 2:
                raise ValueError('Automatic take history requires its newer archive format.')
            row = self._find(document, version, sha256, book_token, uid)
            if row['state'] != 'ready' or row['captured'] != captured:
                raise ValueError('Retained predecessor changed. Inspect take history before retrying.')
            with self._open_verified(row, cancel_check=cancel_check):
                _check_cancelled(cancel_check)
            return {**self._summary(row), 'path': self._path(row).relative_to(self.root).as_posix()}

    def _path(self, row):
        return self.directory / (row['version'] + row['suffix'])

    def _ensure_inventory(self, document):
        expected = {'manifest.json', 'manifest.pending', 'manifest.json.lock'} | {self._path(row).name for row in document['records']}
        for path in self.directory.iterdir():
            if path.name not in expected:
                raise ValueError('Unknown take history files were preserved. Inspect the archive before changing it.')
            _ensure_plain_path(path, self.root)
            if not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError('Take history contains an unsupported file.')

    @staticmethod
    def _summary(row):
        from take_publication import KEY, validate_take_publication
        from speech_verification_receipt import get_archived_speech_evidence
        result = {key: copy.deepcopy(row.get(key)) for key in (
            'version', 'book_token', 'book_label', 'uid', 'sha256', 'bytes', 'state',
            'protected', 'created', 'take', 'audio_revision', 'shape')}
        captured = row['captured']
        result['text'] = captured.get('text', '')[:160] if isinstance(captured.get('text'), str) else ''
        result['speaker'] = captured.get('speaker', '')[:128] if isinstance(captured.get('speaker'), str) else ''
        # A metadata hint only. Current dependencies and actual bytes are
        # checked exclusively by the explicit restoration worker.
        try:
            result['has_restore_evidence'] = validate_take_publication({
                'uid':row['uid'], 'audio_revision':row.get('audio_revision'), KEY:captured.get(KEY)}) is not None
        except ValueError:
            result['has_restore_evidence'] = False
        result['speech_evidence'] = get_archived_speech_evidence(
            captured.get('speech_verification'), captured.get('generation_inputs'), row['uid'],
            row.get('audio_revision'), row['book_token'], {'sha256': row['sha256'], 'size': row['bytes']})
        return result

    @staticmethod
    def _retired_summary(row, bundle):
        summary = AudioTakeHistory._summary(row)
        summary['has_restore_evidence'] = False
        summary['read_only'] = True
        summary['bundle_id'] = row['bundle_id']
        summary['retired_reason'] = bundle['reason']
        return summary

    def _validate_retired_manifest(self, document, expected_bundle_id):
        _ensure_metadata_depth(document)
        expected_keys = {'version', 'bundle_id', 'read_only', 'created', 'reason',
                         'book_token', 'book_label', 'records'}
        if (type(document) is not dict or set(document) != expected_keys
                or type(document['version']) is not int or document['version'] != 1
                or document['read_only'] is not True
                or type(document['bundle_id']) is not str
                or document['bundle_id'] != expected_bundle_id
                or not _VERSION.fullmatch(document['bundle_id'])
                or type(document['book_token']) is not str
                or not _DIGEST.fullmatch(document['book_token'])
                or type(document['book_label']) is not str
                or type(document['reason']) is not str or not document['reason']
                or type(document['created']) not in (int, float)
                or not 0 <= document['created'] <= 253402300799
                or type(document['records']) is not list
                or len(document['records']) > MAX_RECORDS):
            raise ValueError('Retired take history bundle manifest is invalid.')
        seen, total = set(), 0
        for row in document['records']:
            if type(row) is not dict:
                raise ValueError('Retired take history record is invalid.')
            raw = _encode(row)
            if (len(raw) > MAX_RECORD_BYTES
                    or type(row.get('version')) is not str or not _VERSION.fullmatch(row['version'])
                    or row.get('bundle_id') != expected_bundle_id
                    or type(row.get('sha256')) is not str or not _DIGEST.fullmatch(row['sha256'])
                    or row.get('book_token') != document['book_token']
                    or type(row.get('uid')) is not str or not 0 < len(row['uid']) <= 128
                    or row.get('state') != 'retired'
                    or row.get('read_only') is not True
                    or row.get('protected') is not True
                    or type(row.get('captured')) is not dict
                    or type(row.get('created')) not in (int, float)
                    or not 0 <= row['created'] <= 253402300799
                    or type(row.get('bytes')) is not int or not 0 < row['bytes'] <= MAX_AUDIO_BYTES
                    or type(row.get('suffix')) is not str or row['suffix'] not in _SUFFIXES
                    or row['version'] in seen):
                raise ValueError('Retired take history record is invalid.')
            seen.add(row['version'])
            total += row['bytes']
        if total > MAX_PAYLOAD_BYTES:
            raise ValueError('Retired take history bundle exceeds its storage limits.')
        return document

    def _load_retired_bundles(self):
        if not os.path.lexists(self.retired_directory):
            return []
        _ensure_plain_path(self.retired_directory, self.root)
        if not self.retired_directory.is_dir():
            return []
        candidates = []
        for entry in self.retired_directory.iterdir():
            if not _VERSION.fullmatch(entry.name):
                continue
            try:
                mtime_ns = entry.lstat().st_mtime_ns
            except OSError:
                mtime_ns = 0
            candidates.append((mtime_ns, entry.name, entry))
        # Scan newest candidates first with a generous DoS cap, then select the
        # newest MAX_RETIRED_BUNDLES deterministically by (created, bundle_id).
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        bundles = []
        for _mtime_ns, _name, entry in candidates[:MAX_RETIRED_BUNDLES * 4]:
            try:
                bundle_dir = _ensure_plain_path(entry, self.root)
                if not bundle_dir.is_dir():
                    continue
                manifest_path = bundle_dir / 'manifest.json'
                stream, info = _open_regular(manifest_path, self.root, MAX_MANIFEST_BYTES)
                with stream:
                    data = stream.read(info.st_size + 1)
                    if len(data) != info.st_size or _version(os.fstat(stream.fileno())) != _version(info):
                        continue
                document = self._validate_retired_manifest(loads_bounded(data, max_depth=MAX_METADATA_DEPTH), entry.name)
            except (OSError, ValueError, RecursionError):
                logging.getLogger(__name__).warning('Skipping unreadable retired take bundle %s.', entry.name)
                continue
            bundles.append((bundle_dir, document))
        bundles.sort(key=lambda item: (item[1]['created'], item[1]['bundle_id']))
        return bundles[-MAX_RETIRED_BUNDLES:]

    @contextmanager
    def _retired_lock(self):
        _ensure_plain_path(self.retired_directory, self.root)
        self.retired_directory.mkdir(exist_ok=True)
        lock_target = self.retired_directory / '.retired_history'
        lock_file = Path(str(lock_target) + '.lock')
        _ensure_plain_path(lock_file, self.root)
        if os.path.lexists(lock_file):
            lock_info = lock_file.lstat()
            if not stat.S_ISREG(lock_info.st_mode) or lock_info.st_nlink != 1:
                raise ValueError('Retired take history lock must be a regular owned file.')
        with file_lock(str(lock_target)):
            yield

    def _find_retired(self, version, sha256, book_token=None, uid=None):
        if (type(version) is not str or not _VERSION.fullmatch(version)
                or type(sha256) is not str or not _DIGEST.fullmatch(sha256)):
            return None, None
        for bundle_dir, document in reversed(self._load_retired_bundles()):
            for row in document['records']:
                if (row['version'] == version and row['sha256'] == sha256
                        and (book_token is None or row['book_token'] == book_token)
                        and (uid is None or row['uid'] == uid)):
                    return bundle_dir, row
        return None, None

    def stage_retired_takes(self, rows, book_token, *, book_label='', reason='book_change', same_book=False):
        """Stage a fsynced read-only retired-take bundle in .pending-<id> before commit.

        TakeCopyError if a take that is there could not be copied (#3956). A
        missing file, a file without playable audio and a take above the limits
        are left out with a warning: there is nothing to copy, or no try helps.
        With `same_book` that also goes for a file that can't be read twice: one
        bad file must not refuse a finished review of the book (#3100)."""
        if type(book_token) is not str or not _DIGEST.fullmatch(book_token):
            raise ValueError('Invalid retired take book token.')
        candidates = []
        for row in rows or ():
            if (not isinstance(row, dict) or row.get('status') != 'done'
                    or type(row.get('audio_path')) is not str or not row['audio_path']
                    or type(row.get('uid')) is not str or not 0 < len(row['uid']) <= 128):
                continue
            if Path(row['audio_path']).suffix.lower() not in _SUFFIXES:
                continue
            candidates.append(row)
        if not candidates:
            return None
        from take_retention import get_captured_take
        created = time.time()
        bundle_id = f'{int(created * 1_000_000):016x}{uuid.uuid4().hex[:16]}'
        safe_label = str(book_label or '')[:256]
        safe_reason = str(reason or 'book_change')[:64]
        log, current = logging.getLogger(__name__), None
        with _explain_take_copy_errors((OSError, TakeFileChangedError), lambda: current), self._retired_lock():
            staging = self.retired_directory / f'.pending-{bundle_id}'
            _ensure_plain_path(staging, self.root)
            staging.mkdir()
            try:
                records, seen = [], 0
                total_bytes = 0
                skeleton = dict(
                    version=1, bundle_id=bundle_id, read_only=True, created=created,
                    reason=safe_reason, book_token=book_token, book_label=safe_label,
                    records=[],
                )
                running_manifest_bytes = len(_encode(skeleton))
                for row in candidates:
                    if len(records) >= MAX_RECORDS:
                        break
                    rel_audio = current = row['audio_path']
                    suffix = Path(rel_audio).suffix.lower()
                    source_path = self.root / rel_audio
                    try:
                        # A second name for the file is no danger: it is only read here.
                        stream, info = _open_regular(source_path, self.root, MAX_AUDIO_BYTES, allow_hardlinks=True)
                    except TakeFileChangedError:
                        raise
                    except (OSError, ValueError) as opening:
                        error = _get_real_open_error(source_path, opening)
                        if (isinstance(error, OSError) and not _is_missing_file_error(error)
                                and not (same_book and _is_unreadable(source_path, self.root))):
                            raise error from None  # It has the real reason; `opening` may only say "link".
                        log.warning('Skipping retired take %s: audio unavailable.', row.get('uid'))
                        seen += 1
                        continue
                    with stream:
                        original = _version(os.fstat(stream.fileno()))
                        try:
                            digest, size = _hash(stream, MAX_AUDIO_BYTES)
                        except ValueError as error:
                            raise TakeFileChangedError('Retired take changed during copying.') from error
                        except OSError:
                            if not (same_book and _is_unreadable(source_path, self.root)):
                                raise
                            log.warning('Skipping retired take %s: audio unavailable.', row.get('uid'))
                            seen += 1
                            continue
                        if total_bytes + size > MAX_PAYLOAD_BYTES:
                            break
                        version = uuid.uuid4().hex
                        target = staging / (version + suffix)
                        stream.seek(0)
                        with target.open('xb') as output:
                            while True:
                                block = stream.read(1024**2)
                                if not block:
                                    break
                                if output.tell() + len(block) > size:
                                    raise TakeFileChangedError('Retired take changed during copying.')
                                output.write(block)
                            output.flush()
                            os.fsync(output.fileno())
                        if _version(os.fstat(stream.fileno())) != original:
                            raise TakeFileChangedError('Retired take changed during copying.')
                        with _open_regular(target, self.root, MAX_AUDIO_BYTES)[0] as copied:
                            if _hash(copied, MAX_AUDIO_BYTES) != (digest, size):
                                raise TakeFileChangedError('Retired take copy digest mismatch.')
                            try:
                                shape = _decode(copied, source_path=target)
                            except (ValueError, RuntimeError) as error:
                                if isinstance(error.__cause__, OSError):
                                    raise error.__cause__ from None
                                shape = None
                        if shape is None:
                            target.unlink()
                            log.warning('Skipping retired take %s: audio verification failed.', row.get('uid'))
                            seen += 1
                            continue
                    raw_take = row.get('take')
                    safe_take = raw_take if type(raw_take) is int and raw_take >= 0 else None
                    raw_rev = row.get('audio_revision')
                    safe_rev = raw_rev[:256] if isinstance(raw_rev, str) else None
                    try:
                        captured = json.loads(_encode(get_captured_take(row)))
                        if len(_encode(captured)) > MAX_RECORD_BYTES - 2048:
                            raise ValueError('Captured metadata exceeds limit.')
                    except (TypeError, ValueError, RecursionError):
                        raw_text = row.get('text', '')
                        raw_speaker = row.get('speaker', '')
                        captured = {
                            'text': raw_text[:4096] if isinstance(raw_text, str) else '',
                            'speaker': raw_speaker[:256] if isinstance(raw_speaker, str) else '',
                            'take': safe_take,
                            'audio_revision': safe_rev,
                            'provenance': 'retired book-change snapshot',
                        }
                    record = dict(
                        version=version, bundle_id=bundle_id, book_token=book_token,
                        book_label=safe_label, uid=row['uid'], sha256=digest, bytes=size,
                        suffix=suffix, state='retired', read_only=True, protected=True,
                        created=created, captured=captured, take=safe_take,
                        audio_revision=safe_rev, shape=shape,
                    )
                    try:
                        _ensure_metadata_depth(record)
                        encoded_record = _encode(record)
                        if len(encoded_record) > MAX_RECORD_BYTES:
                            raise ValueError('Retired take record exceeds size limit.')
                    except (TypeError, ValueError, RecursionError):
                        target.unlink()
                        log.warning('Skipping retired take %s: metadata invalid or exceeds limit.', row.get('uid'))
                        seen += 1
                        continue
                    added_manifest_bytes = len(encoded_record) + (1 if records else 0)
                    if running_manifest_bytes + added_manifest_bytes > MAX_MANIFEST_BYTES:
                        target.unlink()
                        break
                    records.append(record)
                    seen += 1
                    running_manifest_bytes += added_manifest_bytes
                    total_bytes += size
                current = None
                if seen < len(candidates):
                    log.warning('The retired take history is full: %d of %d takes are not in it.',
                                len(candidates) - seen, len(candidates))
                if not records:
                    shutil.rmtree(staging, ignore_errors=True)
                    return None
                document = dict(
                    version=1, bundle_id=bundle_id, read_only=True, created=created,
                    reason=safe_reason, book_token=book_token, book_label=safe_label,
                    records=records,
                )
                self._validate_retired_manifest(document, bundle_id)
                manifest_bytes = _encode(document)
                if len(manifest_bytes) > MAX_MANIFEST_BYTES:
                    raise ValueError('Retired take history manifest exceeds its size limit.')
                manifest_path = staging / 'manifest.json'
                fd = os.open(manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
                try:
                    out = os.fdopen(fd, 'wb')
                except BaseException:
                    os.close(fd)
                    raise
                with out:
                    out.write(manifest_bytes)
                    out.flush()
                    os.fsync(out.fileno())
                sync_adapter_directory(str(staging))
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        summary = dict(
            bundle_id=bundle_id, book_token=book_token, book_label=safe_label,
            reason=safe_reason, created=created, read_only=True,
            records=[self._retired_summary(r, document) for r in document['records']],
        )
        return _StagedRetiredBundle(self, staging, self.retired_directory / bundle_id, bundle_id, summary)

    def archive_retired_takes(self, rows, book_token, *, book_label='', reason='book_change'):
        """Atomically archive retired selected takes into one read-only bundle."""
        staged = self.stage_retired_takes(rows, book_token, book_label=book_label, reason=reason)
        if staged is None:
            return None
        try:
            return staged.commit()
        except BaseException:
            staged.abort()
            raise

    @staticmethod
    def _is_plain_pending_dir(entry, root):
        info = entry.lstat()
        reparse = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
        if (stat.S_ISLNK(info.st_mode)
                or (reparse and getattr(info, 'st_file_attributes', 0) & reparse)
                or not stat.S_ISDIR(info.st_mode)):
            return False
        _ensure_plain_path(entry, root)
        return True

    @staticmethod
    def _is_plain_regular_child(child):
        child_info = child.lstat()
        reparse = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
        if (stat.S_ISLNK(child_info.st_mode)
                or (reparse and getattr(child_info, 'st_file_attributes', 0) & reparse)
                or not stat.S_ISREG(child_info.st_mode)):
            return None
        return child_info

    @staticmethod
    def _is_manifest_confirmed_missing(pending_dir):
        """True only when pending_dir is readable and manifest.json is proven absent (ENOENT)."""
        manifest_path = pending_dir / 'manifest.json'
        try:
            os.lstat(manifest_path)
            return False
        except FileNotFoundError as exc:
            if exc.errno != errno.ENOENT:
                return False
        except OSError:
            return False
        try:
            names = {child.name for child in pending_dir.iterdir()}
        except OSError:
            return False
        return 'manifest.json' not in names

    @staticmethod
    def _is_copy_of_live(child, live_path, root):
        """True when child is the live file, or its first part (a crash cuts the last copy short)."""
        with _open_regular(child, root, MAX_AUDIO_BYTES, allow_empty=True)[0] as copy, \
                _open_regular(live_path, root, MAX_AUDIO_BYTES)[0] as live:
            while block := copy.read(1024**2):
                if live.read(len(block)) != block:
                    return False
        return True

    @classmethod
    def _get_live_sources(cls, children, root, active_rows):
        """-> [(child, version, live path, live version)] proving no child holds the only copy, else None."""
        child_infos = []
        for child in children:
            if child.name == 'manifest.json':
                return None
            info = cls._is_plain_regular_child(child)
            if info is None:
                return None
            child_infos.append((child, info))
        if not child_infos:
            return []
        hidden = {(info.st_dev, info.st_ino) for _, info in child_infos}
        rows = active_rows() if callable(active_rows) else active_rows
        live = {}
        for row in rows if isinstance(rows, list) else []:
            name = row.get('audio_path') if isinstance(row, dict) and row.get('status') == 'done' else None
            if type(name) is str and name:
                try:
                    info, played = os.lstat(root / name), os.stat(root / name)
                except (OSError, ValueError):
                    continue
                if (played.st_dev, played.st_ino) in hidden:
                    return None  # this line plays the hidden file itself
                live.setdefault(info.st_size, []).append((root / name, _version(info)))
        by_digest = {}

        def get_digest(path):
            with _open_regular(path, root, MAX_AUDIO_BYTES)[0] as stream:
                return _hash(stream, MAX_AUDIO_BYTES)[0]

        def get_live_with_digest(size):
            # Many takes have the same length: read each live take once, not once for each copy.
            if size not in by_digest:
                found = by_digest[size] = {}
                for item in live[size]:
                    try:
                        found.setdefault(get_digest(item[0]), item)
                    except (OSError, ValueError):
                        continue
            return by_digest[size]

        proof, cut = [], False
        for child, info in child_infos:
            try:
                if info.st_size in live:
                    source = get_live_with_digest(info.st_size).get(get_digest(child))
                elif cut:
                    # Only the file being written when the app stopped can be short.
                    return None
                else:
                    cut = True
                    source = next((item for size, items in live.items() if size > info.st_size
                                   for item in items if cls._is_copy_of_live(child, item[0], root)), None)
                if source is None:
                    return None
            except (OSError, ValueError):
                return None
            proof.append((child, _version(info), *source))
        return proof

    @classmethod
    def _remove_copies_of_live(cls, entry, root, active_rows, *, has_manifest):
        """Remove a .pending-<id> folder while the live takes still hold all its audio -> False if they don't.

        The manifest goes first: a removal that stops half way leaves a folder
        without a manifest, never a listed bundle with holes."""
        manifest = entry / 'manifest.json'
        children = [child for child in sorted(entry.iterdir()) if child != manifest]
        proof = cls._get_live_sources(children, root, active_rows)
        if proof is None:
            return False

        def ensure_unchanged(child, version, live_path, live_version):
            if not has_manifest and os.path.lexists(manifest):
                raise ValueError('Pending retired bundle manifest appeared before removal.')
            if _version(child.lstat()) != version or _version(live_path.lstat()) != live_version:
                raise ValueError('Pending retired bundle or its live take changed before removal.')

        for item in proof:
            ensure_unchanged(*item)
        if has_manifest:
            manifest.unlink()
        for item in proof:
            ensure_unchanged(*item)
            item[0].unlink()
        entry.rmdir()
        return True

    def _pending_defer_key(self, entry):
        return (os.path.realpath(str(self.retired_directory)), entry.name, entry.lstat().st_ino)

    def has_pending_retired_bundles(self, *, include_deferred: bool = False):
        """Return True when retired_take_history contains any actionable .pending-<id> entry."""
        if not os.path.lexists(self.retired_directory):
            return False
        _ensure_plain_path(self.retired_directory, self.root)
        if not self.retired_directory.is_dir():
            return False
        try:
            entries = list(self.retired_directory.iterdir())
        except OSError:
            return False
        retired_real = os.path.realpath(str(self.retired_directory))
        snapshot = _get_deferred_pending_snapshot()
        now = time.monotonic()
        for entry in entries:
            if not _PENDING_BUNDLE.fullmatch(entry.name):
                continue
            if not include_deferred:
                try:
                    key = (retired_real, entry.name, entry.lstat().st_ino)
                except OSError:
                    return True
                if _is_deferred_pending_entry(key, entry, snapshot, now):
                    continue
            return True
        return False

    def _read_pending_retired_manifest(self, pending_dir, bundle_id):
        manifest_path = pending_dir / 'manifest.json'
        stream, info = _open_regular(manifest_path, self.root, MAX_MANIFEST_BYTES)
        with stream:
            data = stream.read(info.st_size + 1)
            if len(data) != info.st_size or _version(os.fstat(stream.fileno())) != _version(info):
                raise ValueError('Pending retired bundle manifest changed while reading.')
        return self._validate_retired_manifest(loads_bounded(data, max_depth=MAX_METADATA_DEPTH), bundle_id)

    def reconcile_pending_retired_bundles(self, *, active_book_token=None, active_rows=None, load_active_rows=None):
        """Commit or clean up crash-leftover .pending-<id> retired bundles (#3913).

        Caller holds the book-operation lock after book recovery finishes.
        A bundle with a readable manifest is committed atomically, even if one
        of its files is damaged or extra files exist (opening a take verifies
        its digest). Only folders proven to have no manifest (crash during copy
        before manifest write) whose every byte is still in a live take, and
        duplicates whose every take is live with identical content verified
        right before unlink, are removed.
        """
        result: dict[str, list[str]] = {'committed': [], 'discarded': [], 'removed_incomplete': []}
        if not self.has_pending_retired_bundles():
            return result
        log = logging.getLogger(__name__)
        changed = False
        rows_loaded = active_rows is not None
        cached_rows = active_rows

        def get_active_rows():
            nonlocal rows_loaded, cached_rows
            if not rows_loaded:
                rows_loaded = True
                if load_active_rows is not None:
                    cached_rows = load_active_rows()
            return cached_rows

        with self._retired_lock():
            try:
                entries = sorted(self.retired_directory.iterdir(), key=lambda item: item.name)
            except OSError as error:
                log.warning('Could not list retired take history for recovery: %s', error)
                return result
            snapshot = _get_deferred_pending_snapshot()
            now = time.monotonic()
            for entry in entries:
                match = _PENDING_BUNDLE.fullmatch(entry.name)
                if not match:
                    continue
                bundle_id = match.group(1)
                try:
                    defer_key = self._pending_defer_key(entry)
                    if _is_deferred_pending_entry(defer_key, entry, snapshot, now):
                        continue
                    sig = _get_pending_stat_signature(entry)
                    if not self._is_plain_pending_dir(entry, self.root):
                        _defer_pending_bundle(
                            defer_key, sig, log=log, tag='non_dir',
                            message='Skipping non-directory pending retired bundle %s.', args=(entry.name,))
                        continue
                except (OSError, ValueError):
                    log.warning('Skipping invalid pending retired bundle %s.', entry.name)
                    continue
                try:
                    document = self._read_pending_retired_manifest(entry, bundle_id)
                except (OSError, ValueError, RecursionError) as error:
                    # The manifest is written last, before the book changes.
                    # Delete only when manifest.json is proven absent (ENOENT)
                    # on a readable directory; any other error keeps the folder.
                    if not self._is_manifest_confirmed_missing(entry):
                        _defer_pending_bundle(
                            defer_key, _get_pending_stat_signature(entry),
                            retry_once=isinstance(error, OSError),
                            log=log, tag='unreadable_manifest',
                            message='Keeping unreadable pending retired bundle %s: %s', args=(entry.name, error))
                        continue
                    started = time.monotonic()
                    try:
                        removed = self._remove_copies_of_live(entry, self.root, get_active_rows, has_manifest=False)
                    except (OSError, ValueError) as rm_error:
                        _defer_pending_bundle(
                            defer_key, _get_pending_stat_signature(entry), log=log, tag='manifestless_kept',
                            spent=time.monotonic() - started,
                            message='Could not remove manifestless pending retired bundle %s: %s',
                            args=(entry.name, rm_error))
                        continue
                    if removed:
                        _clear_deferred_pending_bundle(defer_key)
                        result['removed_incomplete'].append(bundle_id)
                        changed = True
                    else:
                        # Time does not change this answer, so don't compare all its audio every minute.
                        _defer_pending_bundle(
                            defer_key, _get_pending_stat_signature(entry), until_restart=True,
                            log=log, tag='manifestless_kept',
                            message='Keeping pending retired bundle %s without a manifest: it holds audio that no live take has.',
                            args=(entry.name,))
                    continue
                final_dir = self.retired_directory / bundle_id
                try:
                    os.lstat(final_dir)
                except FileNotFoundError as exc:
                    if exc.errno != errno.ENOENT:
                        _defer_pending_bundle(
                            defer_key, _get_pending_stat_signature(entry), log=log, tag='target_stat',
                            message='Keeping pending retired bundle %s: cannot inspect target (%s).',
                            args=(entry.name, exc))
                        continue
                except OSError as exc:
                    _defer_pending_bundle(
                        defer_key, _get_pending_stat_signature(entry), log=log, tag='target_stat',
                        message='Keeping pending retired bundle %s: cannot inspect target (%s).',
                        args=(entry.name, exc))
                    continue
                else:
                    _defer_pending_bundle(
                        defer_key, _get_pending_stat_signature(entry), log=log, tag='target_exists',
                        message='Skipping pending retired bundle %s because target already exists.',
                        args=(entry.name,))
                    continue
                if active_book_token and document['book_token'] == active_book_token:
                    # The switch never happened. While every copy is still live there is nothing to list.
                    started = time.monotonic()
                    try:
                        removed = self._remove_copies_of_live(entry, self.root, get_active_rows, has_manifest=True)
                    except (OSError, ValueError) as rm_error:
                        _defer_pending_bundle(
                            defer_key, _get_pending_stat_signature(entry),
                            retry_once=True, spent=time.monotonic() - started,
                            log=log, tag='duplicate_failed',
                            message='Keeping pending retired bundle %s: duplicate verification failed (%s).',
                            args=(entry.name, rm_error))
                        continue
                    if removed:
                        _clear_deferred_pending_bundle(defer_key)
                        result['discarded'].append(bundle_id)
                        changed = True
                        continue
                try:
                    os.replace(entry, final_dir)
                except OSError as error:
                    _defer_pending_bundle(
                        defer_key, _get_pending_stat_signature(entry), log=log, tag='replace_failed',
                        message='Could not commit pending retired bundle %s (will retry): %s',
                        args=(entry.name, error))
                    continue
                _clear_deferred_pending_bundle(defer_key)
                result['committed'].append(bundle_id)
                changed = True
            if changed:
                sync_adapter_directory(str(self.retired_directory))
        return result

    def list_retired_bundles(self, book_token=None, uid=None):
        """List committed read-only retired-take history bundles, newest first."""
        result = []
        for _bundle_dir, document in reversed(self._load_retired_bundles()):
            if book_token is not None and document['book_token'] != book_token:
                continue
            matched = [r for r in document['records'] if uid is None or r['uid'] == uid]
            if not matched:
                continue
            result.append(dict(
                bundle_id=document['bundle_id'],
                book_token=document['book_token'],
                book_label=document['book_label'],
                reason=document['reason'],
                created=document['created'],
                read_only=True,
                records=[self._retired_summary(r, document) for r in matched],
            ))
        return result

    def list(self, book_token=None, uid=None, offset=0):
        with self._locked() as document:
            records = document['records']
            selected = [self._summary(r) for r in reversed(records)
                        if (book_token is None or r['book_token'] == book_token)
                        and (uid is None or r['uid'] == uid)]
            usage = dict(records=len(records), bytes=sum(r['bytes'] for r in records),
                         max_records=MAX_RECORDS, max_bytes=MAX_PAYLOAD_BYTES,
                         max_line_records=MAX_LINE_RECORDS)
        retired = []
        for _bundle_dir, bundle_doc in reversed(self._load_retired_bundles()):
            if book_token is not None and bundle_doc['book_token'] != book_token:
                continue
            for r in reversed(bundle_doc['records']):
                if uid is None or r['uid'] == uid:
                    retired.append(self._retired_summary(r, bundle_doc))
        if retired:
            combined = sorted(selected + retired, key=lambda item: item.get('created', 0), reverse=True)
        else:
            combined = selected
        return dict(records=combined[offset:offset + 50],
                    total=len(combined), next_offset=offset + 50 if len(combined) > offset + 50 else None,
                    usage=usage,
                    notice='Snapshots retain originating metadata. Browsing alone does not establish current restoration eligibility or change selection.')

    def capture(self, path, book_token, uid, captured, *, book_label='',
                expected_source_version=None, expected_source_sha256=None, cancel_check=None):
        """Snapshot admitted bytes, optionally fenced to an earlier file and digest.

        Windows predecessor admission requires a digest because ctime records
        creation, not changes. Legacy unarchived receipts fail closed there.
        Caller keeps book/source identity stable. A cancellation callback may
        return true or raise its owner's cancellation exception; it must not be
        called under a nonreentrant owner mutex. Interrupted copies stay charged.
        """
        _check_cancelled(cancel_check)
        if expected_source_version is not None:
            if (type(expected_source_version) not in (tuple, list)
                    or len(expected_source_version) != 5
                    or any(type(value) is not int for value in expected_source_version)):
                raise ValueError('Invalid predecessor file version.')
            expected_source_version = tuple(expected_source_version)
        if expected_source_sha256 is not None and (
                type(expected_source_sha256) is not str or not _DIGEST.fullmatch(expected_source_sha256)):
            raise ValueError('Invalid predecessor content digest.')
        if sys.platform == 'win32' and expected_source_version is not None and expected_source_sha256 is None:
            raise ValueError('Prior take lacks content evidence. Disable automatic history and regenerate this line; existing audio was preserved.')
        if type(book_token) is not str or not _DIGEST.fullmatch(book_token) or type(uid) is not str or not 0 < len(uid) <= 128:
            raise ValueError('Invalid take snapshot target.')
        # JSON round-trip makes an owned, finite, bounded record before reservation.
        captured = json.loads(_encode(captured))
        if len(_encode(captured)) > MAX_RECORD_BYTES - 2048:
            raise ValueError('This take has too much recorded metadata to snapshot.')
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix not in _SUFFIXES:
            raise ValueError('This audio format cannot be saved in take history.')
        with self._locked(cancel_check=cancel_check) as document, _open_regular(path, self.root, MAX_AUDIO_BYTES)[0] as source:
            self._ensure_inventory(document)
            original = _version(os.fstat(source.fileno()))
            if expected_source_version is not None and original != expected_source_version:
                raise ValueError('Prior take changed since its metadata was captured; existing files were preserved.')
            digest, size = _hash(source, MAX_AUDIO_BYTES, cancel_check=cancel_check)
            if expected_source_sha256 is not None and digest != expected_source_sha256:
                raise ValueError('Prior take changed since its metadata was captured; existing files were preserved.')
            if _version(os.fstat(source.fileno())) != original or _version(path.stat()) != original:
                raise ValueError('Selected take changed while hashing.')
            for row in document['records']:
                if (row['book_token'], row['uid'], row['sha256'], row.get('captured')) == (book_token, uid, digest, captured):
                    if row['state'] != 'ready':
                        raise ValueError('This snapshot is deleted or incomplete. Undo or remove it before saving it again.')
                    # A damaged existing copy must never masquerade as a successful save.
                    with self._open_verified(row, cancel_check=cancel_check):
                        _check_cancelled(cancel_check)
                        return self._summary(row)
            rows = document['records']
            if (len(rows) >= MAX_RECORDS or sum(r['bytes'] for r in rows) + size > MAX_PAYLOAD_BYTES
                    or sum((r['book_token'], r['uid']) == (book_token, uid) for r in rows) >= MAX_LINE_RECORDS):
                raise ValueError('Take history is full. Deleted and incomplete copies still count; permanently remove an unneeded snapshot.')
            row = dict(version=uuid.uuid4().hex, book_token=book_token, uid=uid,
                       book_label=str(book_label)[:256], sha256=digest, bytes=size, suffix=suffix,
                       state='pending', protected=False, created=time.time(), captured=captured,
                       take=captured.get('take'), audio_revision=captured.get('audio_revision'))
            _check_cancelled(cancel_check)
            rows.append(row)
            self._save(document)  # Charged before creating any artifact bytes.
            target = self._path(row)
            source.seek(0)
            _check_cancelled(cancel_check)
            with target.open('xb') as output:
                while True:
                    _check_cancelled(cancel_check)
                    block = source.read(1024**2)
                    if not block:
                        break
                    if output.tell() + len(block) > size:
                        raise ValueError('Selected take changed during copying.')
                    output.write(block)
                output.flush(); os.fsync(output.fileno())
            sync_adapter_directory(str(self.directory))
            if (_version(os.fstat(source.fileno())) != original or
                    _version(_ensure_plain_path(path, self.root).stat()) != original):
                raise ValueError('Selected take changed during copying; incomplete snapshot was preserved.')
            with _open_regular(target, self.root, MAX_AUDIO_BYTES)[0] as copied:
                copied_version = _version(os.fstat(copied.fileno()))
                if _hash(copied, MAX_AUDIO_BYTES, cancel_check=cancel_check) != (digest, size):
                    raise ValueError('Snapshot bytes do not match the selected take.')
                try:
                    row['shape'] = _decode(copied, cancel_check=cancel_check, source_path=target)
                except AudioGenerationCancelled:
                    raise
                except RuntimeError as error:
                    raise ValueError('Saved take cannot be decoded; the incomplete snapshot was preserved.') from error
                if (_version(os.fstat(copied.fileno())) != copied_version or
                        _version(_ensure_plain_path(target, self.root).stat()) != copied_version):
                    raise ValueError('Snapshot changed during decoding; incomplete copy was preserved.')
            _check_cancelled(cancel_check)
            row['state'] = 'ready'
            self._save(document)
            return self._summary(row)

    def _open_verified_path(self, path, row, *, cancel_check=None):
        stream, info = _open_regular(path, self.root, MAX_AUDIO_BYTES)
        try:
            if _hash(stream, MAX_AUDIO_BYTES, cancel_check=cancel_check) != (row['sha256'], row['bytes']):
                raise ValueError('Saved take bytes changed; snapshot was preserved for inspection.')
            if _version(os.fstat(stream.fileno())) != _version(info):
                raise ValueError('Saved take changed while verifying.')
            stream.seek(0)
            return stream
        except BaseException:
            stream.close()
            raise

    def _open_verified(self, row, *, cancel_check=None):
        return self._open_verified_path(self._path(row), row, cancel_check=cancel_check)

    @staticmethod
    def _find(document, version, sha256, book_token=None, uid=None):
        for row in document['records']:
            if (row['version'] == version and row['sha256'] == sha256
                    and (book_token is None or row['book_token'] == book_token)
                    and (uid is None or row['uid'] == uid)):
                return row
        raise ValueError('Saved snapshot changed or no longer exists. Refresh history.')

    def open(self, version, sha256, *, book_token=None, uid=None):
        with self._locked() as document:
            try:
                row = self._find(document, version, sha256, book_token, uid)
            except ValueError:
                row = None
            if row is not None:
                if row['state'] != 'ready':
                    raise ValueError('Undo deletion or finish the snapshot before auditioning it.')
                return self._open_verified(row), row['bytes'], row['suffix']
        bundle_dir, retired_row = self._find_retired(version, sha256, book_token, uid)
        if retired_row is not None:
            path = bundle_dir / (retired_row['version'] + retired_row['suffix'])
            return self._open_verified_path(path, retired_row), retired_row['bytes'], retired_row['suffix']
        raise ValueError('Saved snapshot changed or no longer exists. Refresh history.')

    def open_for_restore(self, version, sha256, book_token, uid, *, cancel_check=None):
        """Pin verified bytes and originating metadata under the archive lock."""
        with self._locked(cancel_check=cancel_check) as document:
            if document['version'] == 2:
                try:
                    row = self._find(document, version, sha256, book_token, uid)
                except ValueError:
                    row = None
                if row is not None:
                    if row['state'] != 'ready':
                        raise ValueError('Only a complete, undeleted snapshot can be restored.')
                    return copy.deepcopy(row), self._open_verified(row, cancel_check=cancel_check)
            version_supported = document['version'] == 2
        _bundle_dir, retired_row = self._find_retired(version, sha256)
        if retired_row is not None:
            if retired_row['book_token'] != book_token:
                raise ValueError('Retired take belongs to another book and cannot be restored here.')
            raise ValueError('Retired take is read-only and remains available for audition.')
        if not version_supported:
            raise ValueError('This archive has no supported restoration evidence.')
        raise ValueError('Saved snapshot changed or no longer exists. Refresh history.')

    def change(self, version, sha256, action, is_referenced, *, book_token=None, uid=None):
        """Caller keeps current chunk references locked throughout mutation."""
        with self._locked() as document:
            self._ensure_inventory(document)
            try:
                row = self._find(document, version, sha256, book_token, uid)
            except ValueError:
                row = None
            if row is not None:
                path = self._path(row)
                if action in ('delete', 'purge') and (row['protected'] or is_referenced(path)):
                    raise ValueError('Current, referenced or protected take snapshots cannot be removed.')
                if action in ('protect', 'unprotect') and row['state'] == 'ready':
                    row['protected'] = action == 'protect'
                elif action == 'delete' and row['state'] == 'ready':
                    row['state'] = 'deleted'
                elif action == 'undo' and row['state'] == 'deleted':
                    with self._open_verified(row):
                        pass
                    row['state'] = 'ready'
                elif action == 'purge' and row['state'] in ('pending', 'deleted', 'purging'):
                    # Persist cleanup intent before unlink. Death after unlink leaves a
                    # charged, retryable receipt, never unaccounted artifact bytes.
                    row['state'] = 'purging'; self._save(document)
                    if path.exists():
                        stream, info = _open_regular(path, self.root, MAX_AUDIO_BYTES, allow_empty=True)
                        stream.close()
                        if _version(path.stat()) != _version(info):
                            raise ValueError('Snapshot changed before permanent removal.')
                        path.unlink(); sync_adapter_directory(str(self.directory))
                    document['records'].remove(row)
                else:
                    raise ValueError('This action is unavailable for the current snapshot state.')
                self._save(document)
                return dict(version=version, action=action)
        _bundle_dir, retired_row = self._find_retired(version, sha256, book_token, uid)
        if retired_row is not None:
            raise ValueError('Retired take bundles are read-only and cannot be modified.')
        raise ValueError('Saved snapshot changed or no longer exists. Refresh history.')


@contextmanager
def _explain_take_copy_errors(kinds, get_take=lambda: None):
    """Turn a failed copy into TakeCopyError. A lock that stays taken keeps its own answer."""
    try:
        yield
    except (TakeCopyError, TimeoutError):
        raise
    except kinds as error:
        take = get_take()
        logging.getLogger(__name__).warning('Could not copy the finished recordings (%s): %s', take or 'history', error)
        raise TakeCopyError(error, take) from error


def _get_live_takes_proof(root):
    """-> digests of the two files that say which takes the open book plays, or None if one can't be read."""
    from chunk_status_journal import get_chunk_status_journal_path
    chunks, proof = Path(root) / 'chunks.json', []
    try:
        for path in (chunks, Path(get_chunk_status_journal_path(chunks))):
            try:
                with _open_regular(path, root, sys.maxsize, allow_empty=True)[0] as stream:
                    proof.append(_hash(stream, sys.maxsize))
            except FileNotFoundError:
                proof.append(None)
    except (OSError, ValueError):
        return None
    return proof


def _is_switch_undone(root, proof):
    """True only if the old book surely still plays all its takes."""
    from book_state_transaction import has_book_transaction
    try:
        return proof is not None and not has_book_transaction(root) and _get_live_takes_proof(root) == proof
    except OSError:
        return False


@contextmanager
def preserve_retired_takes(root, rows, book_token, *, book_label='', reason='book_change', same_book=False):
    """Copy the takes that a book switch retires, run the switch, then list the copy.

    TakeCopyError comes before the switch. After an error in the switch the copy
    goes away only if the old book is surely back (#3956). Otherwise it stays as
    .pending-<id>, and `reconcile_pending_retired_bundles` lists it at the next
    start, or removes it if the old book still plays every take."""
    root = Path(os.path.abspath(root))
    proof = staged = None
    if rows:
        proof = _get_live_takes_proof(root)
        with _explain_take_copy_errors((OSError, ValueError, RecursionError)):
            staged = AudioTakeHistory(root).stage_retired_takes(
                rows, book_token, book_label=book_label, reason=reason, same_book=same_book)
    if staged is None:
        yield
        return
    try:
        yield
    except BaseException:
        if _is_switch_undone(root, proof):
            staged.abort()
        else:
            logging.getLogger(__name__).warning(
                'The book change may have taken effect. The copy of the older takes stays in %s.', staged.staging.name)
        raise
    try:
        staged.commit()
    except (OSError, ValueError) as error:
        logging.getLogger(__name__).warning(
            'The older takes are copied but not listed yet (%s). The next start lists them.', error)


class _StagedRetiredBundle:
    """Fsynced .pending-<bundle_id> retired bundle ready for atomic commit or abort."""

    def __init__(self, history, staging, final_dir, bundle_id, summary):
        self.history = history
        self.staging = staging
        self.final_dir = final_dir
        self.bundle_id = bundle_id
        self.summary = summary
        self._committed = False

    def commit(self):
        if self._committed:
            return self.summary
        with self.history._retired_lock():
            os.replace(self.staging, self.final_dir)
            sync_adapter_directory(str(self.history.retired_directory))
        self._committed = True
        return self.summary

    def abort(self):
        if not self._committed:
            shutil.rmtree(self.staging, ignore_errors=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Convert existing take metadata without changing audio selection.')
    parser.add_argument('project_directory', help='Project data directory containing take_history/')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--compact-metadata', action='store_true')
    mode.add_argument('--expand-metadata', action='store_true')
    args = parser.parse_args()
    AudioTakeHistory(args.project_directory).apply_metadata_format(pooled=args.compact_metadata)
    print('Metadata saved. Compact storage is used only when it produces a substantial saving.')

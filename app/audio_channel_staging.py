"""Private, expiring uploaded sources shared by channel previews and import."""
from json_depth import loads_bounded
from contextlib import contextmanager
import errno
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import time
import uuid

from utils import atomic_json_write, file_lock

STAGE_SECONDS = 1800
MAX_STAGES = 8
MAX_METADATA_BYTES = 64 * 1024
VALID_PURPOSES = ('clone', 'preparer')
TOKEN = re.compile(r'[0-9a-f]{32}\Z')

_EXPIRED_OR_REMOVED_ERROR = 'Audio preview expired or was removed. Select the file again.'
_CORRUPT_METADATA_ERROR = 'Audio preview metadata is corrupt or missing. Select the file again.'
_INVALID_STAGE_ERROR = 'Audio preview is invalid. Select the file again.'
_INVALID_FILE_ERROR = 'Audio preview file is invalid. Select the file again.'
_INVALID_STORAGE_ERROR = 'Audio preview storage is invalid.'
_META_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, 'O_NOFOLLOW', 0)
    | getattr(os, 'O_NONBLOCK', 0)
    | getattr(os, 'O_BINARY', 0)
)
_USE_DIR_FD = (
    os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and hasattr(os, 'O_DIRECTORY')
    and hasattr(os, 'O_NOFOLLOW')
)


def _reject_json_constant(value):
    raise ValueError(f'Unsupported JSON constant: {value}')


def _ensure_valid_utf8_str(value, message):
    try:
        value.encode('utf-8')
    except UnicodeEncodeError as error:
        raise ValueError(message) from error


def _validate_stage_filename(filename):
    if not isinstance(filename, (str, os.PathLike)):
        raise ValueError('Invalid audio filename.')
    raw_name = os.fspath(filename)
    if not isinstance(raw_name, str) or '\x00' in raw_name:
        raise ValueError('Invalid audio filename.')
    _ensure_valid_utf8_str(raw_name, 'Invalid audio filename.')
    clean_name = Path(raw_name).name
    if (not clean_name or not clean_name.strip() or clean_name in ('.', '..')
            or '/' in clean_name or '\\' in clean_name):
        raise ValueError('Invalid audio filename.')
    return clean_name, Path(clean_name).suffix.lower()


def _parse_metadata_bytes(raw):
    try:
        data = loads_bounded(raw.decode('utf-8'), parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as error:
        raise ValueError(_CORRUPT_METADATA_ERROR) from error
    if not isinstance(data, dict):
        raise ValueError(_CORRUPT_METADATA_ERROR)
    filename = data.get('filename')
    purpose = data.get('purpose')
    created = data.get('created')
    if (not isinstance(filename, str) or not filename.strip()
            or '\x00' in filename or '/' in filename or '\\' in filename
            or filename in ('.', '..')):
        raise ValueError(_CORRUPT_METADATA_ERROR)
    _ensure_valid_utf8_str(filename, _CORRUPT_METADATA_ERROR)
    if not isinstance(purpose, str) or purpose not in VALID_PURPOSES:
        raise ValueError(_CORRUPT_METADATA_ERROR)
    if isinstance(created, bool) or not isinstance(created, (int, float)):
        raise ValueError(_CORRUPT_METADATA_ERROR)
    try:
        created_float = float(created)
    except OverflowError as error:
        raise ValueError(_CORRUPT_METADATA_ERROR) from error
    if not math.isfinite(created_float) or created_float < 0:
        raise ValueError(_CORRUPT_METADATA_ERROR)
    return {'filename': filename, 'purpose': purpose, 'created': created_float}


def _read_metadata_fd(fd):
    try:
        with os.fdopen(fd, 'rb') as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_METADATA_BYTES:
                raise ValueError(_CORRUPT_METADATA_ERROR)
            raw = handle.read(MAX_METADATA_BYTES + 1)
    except OSError as error:
        raise ValueError(_CORRUPT_METADATA_ERROR) from error
    if len(raw) > MAX_METADATA_BYTES:
        raise ValueError(_CORRUPT_METADATA_ERROR)
    return _parse_metadata_bytes(raw)


def _stat_source_state(directory, source_name, *, dir_fd=None):
    try:
        if dir_fd is not None:
            info = os.stat(source_name, dir_fd=dir_fd, follow_symlinks=False)
        else:
            info = os.lstat(directory / source_name)
    except FileNotFoundError:
        return 'missing'
    except OSError:
        return 'invalid'
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        return 'invalid'
    return 'ok'


class AudioChannelStaging:
    def __init__(self, root):
        self.root = Path(root) / '.audio-channel-previews'

    def get_directory(self, token):
        if not isinstance(token, str) or not TOKEN.fullmatch(token):
            raise ValueError('Invalid audio preview handle.')
        return self.root / token

    def _read_stage(self, directory):
        if _USE_DIR_FD:
            try:
                dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            except FileNotFoundError as error:
                raise ValueError(_EXPIRED_OR_REMOVED_ERROR) from error
            except OSError as error:
                if error.errno in (errno.ENOTDIR, errno.ELOOP):
                    raise ValueError(_INVALID_STAGE_ERROR) from error
                raise ValueError(_CORRUPT_METADATA_ERROR) from error
            try:
                try:
                    meta_fd = os.open('metadata.json', _META_OPEN_FLAGS, dir_fd=dir_fd)
                except OSError as error:
                    raise ValueError(_CORRUPT_METADATA_ERROR) from error
                metadata = _read_metadata_fd(meta_fd)
                source_name = 'source' + Path(metadata['filename']).suffix.lower()
                source_state = _stat_source_state(directory, source_name, dir_fd=dir_fd)
                return metadata, directory / source_name, source_state
            finally:
                os.close(dir_fd)

        try:
            dir_info = os.lstat(directory)
        except FileNotFoundError as error:
            raise ValueError(_EXPIRED_OR_REMOVED_ERROR) from error
        except OSError as error:
            raise ValueError(_CORRUPT_METADATA_ERROR) from error
        if stat.S_ISLNK(dir_info.st_mode) or not stat.S_ISDIR(dir_info.st_mode):
            raise ValueError(_INVALID_STAGE_ERROR)
        meta_path = directory / 'metadata.json'
        try:
            meta_info = os.lstat(meta_path)
        except OSError as error:
            raise ValueError(_CORRUPT_METADATA_ERROR) from error
        if stat.S_ISLNK(meta_info.st_mode) or not stat.S_ISREG(meta_info.st_mode):
            raise ValueError(_CORRUPT_METADATA_ERROR)
        try:
            meta_fd = os.open(meta_path, _META_OPEN_FLAGS)
        except OSError as error:
            raise ValueError(_CORRUPT_METADATA_ERROR) from error
        metadata = _read_metadata_fd(meta_fd)
        source_name = 'source' + Path(metadata['filename']).suffix.lower()
        source_state = _stat_source_state(directory, source_name)
        return metadata, directory / source_name, source_state

    def _is_stage_expired(self, directory):
        try:
            dir_info = os.lstat(directory)
        except OSError:
            return False
        if stat.S_ISLNK(dir_info.st_mode) or not stat.S_ISDIR(dir_info.st_mode):
            return False
        now = time.time()
        try:
            metadata, _, _ = self._read_stage(directory)
        except ValueError:
            metadata = None
        if metadata is not None and metadata['created'] <= now + STAGE_SECONDS:
            return now - metadata['created'] > STAGE_SECONDS
        return now - dir_info.st_mtime > STAGE_SECONDS

    def remove_expired(self):
        if self.root.is_symlink() or (self.root.exists() and not self.root.is_dir()):
            raise ValueError(_INVALID_STORAGE_ERROR)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        for directory in list(self.root.iterdir()):
            if not TOKEN.fullmatch(directory.name):
                continue
            if not self._is_stage_expired(directory):
                continue
            with file_lock(str(self.root / ('channel-' + directory.name[0])), timeout=100):
                if self._is_stage_expired(directory):
                    shutil.rmtree(directory, ignore_errors=True)

    def create_stage(self, filename, purpose):
        if purpose not in VALID_PURPOSES:
            raise ValueError('Unknown audio preview purpose.')
        clean_name, suffix = _validate_stage_filename(filename)
        metadata = {'filename': clean_name, 'purpose': purpose, 'created': time.time()}
        encoded_size = len(json.dumps(metadata, indent=2, ensure_ascii=False).encode('utf-8'))
        # Allow a few bytes for platform line endings (CRLF on Windows).
        if encoded_size + 8 > MAX_METADATA_BYTES:
            raise ValueError('Invalid audio filename.')
        self.remove_expired()
        with file_lock(str(self.root / '.create')):
            if sum(p.is_dir() for p in self.root.iterdir()) >= MAX_STAGES:
                raise ValueError('Too many pending audio uploads. Close an earlier preview or wait for expiry.')
            token = uuid.uuid4().hex
            directory = self.root / token
            directory.mkdir(mode=0o700)
            try:
                atomic_json_write(metadata, str(directory / 'metadata.json'), allow_nonatomic_fallback=False)
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
            return token, directory / ('source' + suffix)

    @contextmanager
    def open_stage(self, token, purpose=None):
        directory = self.get_directory(token)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ValueError(_EXPIRED_OR_REMOVED_ERROR)
        with file_lock(str(self.root / ('channel-' + directory.name[0])), timeout=100):
            metadata, path, source_state = self._read_stage(directory)
            now = time.time()
            if metadata['created'] > now + STAGE_SECONDS:
                raise ValueError(_CORRUPT_METADATA_ERROR)
            if now - metadata['created'] > STAGE_SECONDS:
                shutil.rmtree(directory, ignore_errors=True)
                raise ValueError('Audio preview expired. Select the file again.')
            if purpose is not None and metadata['purpose'] != purpose:
                raise ValueError('Audio upload was prepared for a different operation.')
            if source_state == 'missing':
                raise ValueError('Audio upload has not completed.')
            if source_state != 'ok':
                raise ValueError(_INVALID_FILE_ERROR)
            yield path, metadata

    def ensure_stage_metadata(self, token, purpose):
        with self.open_stage(token, purpose) as (_, metadata):
            return dict(metadata)

    def copy_stage(self, token, destination, purpose):
        with self.open_stage(token, purpose) as (path, metadata):
            shutil.copyfile(path, destination)
            return dict(metadata)

    def remove_stage(self, token):
        directory = self.get_directory(token)
        if self.root.is_symlink() or not self.root.is_dir():
            return
        with file_lock(str(self.root / ('channel-' + directory.name[0])), timeout=100):
            try:
                info = os.lstat(directory)
            except FileNotFoundError:
                return
            except OSError as error:
                raise ValueError(_INVALID_STAGE_ERROR) from error
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise ValueError(_INVALID_STAGE_ERROR)
            shutil.rmtree(directory)

    def move_stage(self, token, destination, purpose):
        with self.open_stage(token, purpose) as (path, metadata):
            os.replace(path, destination)
            return dict(metadata)

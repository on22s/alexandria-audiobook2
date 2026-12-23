"""Run ownership and phase-artifact validation for the Alexandria preparer.

The corpus tools also share their pair-row validator here: both corpus CLIs
already depend on this module, so copying one of them needs no extra file.
"""

import hashlib
import errno
import json
import os
import re
import tempfile
import subprocess
import sys
from pathlib import Path

from alexandria_file_lock import acquire_exclusive_file_lock


MANIFEST_NAME = '.run_manifest.json'
GENERATED_NAMES = frozenset({
    'asr_segments.json', 'audio_24k_scratch.wav', 'enriched_segments.json',
    'asr_chunks_for_enrich.json', 'diarization.json', 'metadata.jsonl',
    '.source', MANIFEST_NAME,
})
SAMPLE_NAME = re.compile(r'sample_[0-9]+\.wav\Z')
LOCK_ENV = 'ALEXANDRIA_PREPARER_LOCK_FD'
LOCK_HANDLE_ENV = 'ALEXANDRIA_PREPARER_LOCK_HANDLE'


class RunStateError(ValueError):
    """A preparer run cannot safely reuse its working directory."""


def _ensure_app_modules_importable():
    app_dir = str(Path(__file__).resolve().parent / 'app')
    if app_dir not in sys.path:
        sys.path.append(app_dir)


def is_link_or_junction(path):
    """Ask the app's check. The import waits until here, so a copied corpus CLI needs no extra file."""
    _ensure_app_modules_importable()
    from link_check import is_link_or_junction as is_app_link_or_junction
    return is_app_link_or_junction(path)


def acquire_run_lock(temp_dir):
    """Lock the shared work directory across the parent and its phase children."""
    lock_path = Path(temp_dir).absolute().with_name('.alexandria_preparer.lock')
    inherited = os.environ.get(LOCK_ENV)
    converted = False
    if os.name == 'nt' and os.environ.get(LOCK_HANDLE_ENV) is not None:
        import msvcrt
        try:
            inherited = msvcrt.open_osfhandle(int(os.environ[LOCK_HANDLE_ENV]), os.O_RDWR)
        except (OSError, ValueError) as error:
            raise RunStateError('Invalid inherited preparer handle') from error
        converted = True
    if inherited is not None:
        try:
            fd = int(inherited)
            actual = os.fstat(fd)
            expected = lock_path.stat()
        except (OSError, ValueError) as error:
            if converted:
                os.close(fd)
            raise RunStateError('Invalid inherited preparer lock') from error
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
            if converted:
                os.close(fd)
            raise RunStateError('Inherited preparer lock points at another file')
        return fd
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        acquire_exclusive_file_lock(fd)
    except OSError as error:
        os.close(fd)
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise RunStateError('Another preparer run owns dataset_temp') from error
        raise
    return fd


def run_phase_with_lock(command, descriptor):
    """Borrow the parent's lock through an explicitly inherited native handle."""
    environment = dict(os.environ)
    if os.name != 'nt':
        environment[LOCK_ENV] = str(descriptor)
        return subprocess.run(command, pass_fds=(descriptor,), env=environment)
    import msvcrt
    _ensure_app_modules_importable()
    from windows_subprocess_owner import start_windows_owned_subprocess
    duplicate = os.dup(descriptor)
    process = None
    try:
        handle = msvcrt.get_osfhandle(duplicate)
        os.set_handle_inheritable(handle, True)
        environment.pop(LOCK_ENV, None)
        environment[LOCK_HANDLE_ENV] = str(handle)
        process = start_windows_owned_subprocess(command, env=environment,
                                                inherited_handles=[handle])
        return subprocess.CompletedProcess(command, process.wait())
    finally:
        if process is not None:
            process._alexandria_control.close()
            process.wait()
        os.close(duplicate)


def get_file_identity(path):
    resolved = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with resolved.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': str(resolved), 'sha256': digest.hexdigest()}


def get_run_identity(args):
    """Read content and effective options once per process, before phase reuse."""
    options = {name: value for name, value in vars(args).items()
               if name not in {'phase', 'resume', 'hf_token', 'audio', 'source'}
               and (name not in {'alignment_report', 'summary_output'} or value is not None)}
    if options.get('audio_channel') == 'mix':
        options.pop('audio_channel')
    return {
        'audio': get_file_identity(args.audio),
        'source': get_file_identity(args.source) if args.source else None,
        'options': options,
    }


class CorpusPairError(ValueError):
    """A corpus pair row the corpus tools cannot use, carrying its audio."""

    def __init__(self, message, audio=None):
        super().__init__(message)
        self.audio = audio


def validate_corpus_pair(pair):
    """Return (audio, source) for a usable pair or raise CorpusPairError.

    The dry-run pre-scan and the corpus runner both classify pairs here so
    their reports cannot disagree about which pairs are usable.
    """
    if not isinstance(pair, dict):
        raise CorpusPairError('pair must be an object')
    audio = pair.get('audio')
    row_audio = audio if isinstance(audio, str) and audio else None
    if row_audio is None:
        raise CorpusPairError('pair audio must be a nonempty path string', row_audio)
    try:
        source = pair['source']
    except KeyError:
        raise CorpusPairError("'source'", row_audio) from None
    if source is not None and not isinstance(source, str):
        raise CorpusPairError('pair source must be a path string or null', row_audio)
    return row_audio, source


def sync_run_directory(path):
    """Sync a published directory on platforms supporting directory descriptors."""
    if os.name == 'nt':
        return
    directory_fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def write_json_atomic(data, path):
    """Replace one generated JSON artifact only after serialization succeeds."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8',
                                         dir=destination.parent,
                                         prefix=f'.{destination.name}.',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
        sync_run_directory(destination.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def get_manifest(temp_dir):
    path = Path(temp_dir) / MANIFEST_NAME
    if not path.exists():
        return None
    try:
        manifest = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise RunStateError(f'Unreadable run manifest {path}: {error}') from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get('artifacts'), dict):
        raise RunStateError(f'Invalid run manifest structure: {path}')
    return manifest


def _is_generated_name(name):
    return name in GENERATED_NAMES or SAMPLE_NAME.fullmatch(name) is not None


def _refuse_foreign_work_link(directory):
    """Refuse a linked work directory, unless a junction leads to a folder of this tool.

    A new run deletes the generated files in this directory. A junction is also the
    only way to keep it on another drive. So a junction can stay if the folder has
    a run manifest, or has no files that a run deletes.
    """
    if os.path.islink(directory):
        raise RunStateError(f'Work directory must not be a symlink: {directory}')
    if not is_link_or_junction(directory):
        return
    if not directory.is_dir():
        raise RunStateError(
            f'Work directory {directory} is a junction to a folder that this tool cannot open. '
            'Connect its drive, or remove the junction, then start again.')
    if (directory / MANIFEST_NAME).is_file():
        return
    if any(_is_generated_name(child.name) for child in directory.iterdir()):
        raise RunStateError(
            f'Work directory {directory} is a junction to a folder with a dataset that this tool cannot identify. '
            'A new run would delete that dataset. Move those files to another folder, or remove the junction, '
            'then start again.')


def _delete_generated_files(directory):
    """Delete the files of a run, its manifest last.

    A file can be open in another program. The manifest then still shows that
    the remaining files belong to this tool, and the next run can start.
    """
    generated = [child for child in directory.iterdir() if _is_generated_name(child.name)]
    for child in sorted(generated, key=lambda child: child.name == MANIFEST_NAME):
        if child.is_dir() and not child.is_symlink():
            raise RunStateError(f'Generated path is unexpectedly a directory: {child}')
        child.unlink()


def ensure_run_manifest(temp_dir, identity, *, fresh):
    """Start a fresh run or require an exact manifest match on resume/phase use."""
    directory = Path(temp_dir)
    _refuse_foreign_work_link(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if fresh:
        _delete_generated_files(directory)
        manifest = {'identity': identity, 'artifacts': {}}
        write_json_atomic(manifest, directory / MANIFEST_NAME)
        return manifest
    manifest = get_manifest(directory)
    if manifest is None:
        raise RunStateError(f'No run manifest in {directory}; rerun without --resume')
    if manifest.get('identity') != identity:
        raise RunStateError('Input content or processing options changed; '
                            'start a fresh run without --resume')
    return manifest


def cleanup_run_artifacts(temp_dir, identity):
    """Remove only this run's generated files after successful orchestration."""
    ensure_run_manifest(temp_dir, identity, fresh=False)
    directory = Path(temp_dir)
    _delete_generated_files(directory)
    # rmdir() would remove the junction itself, so the next book would use the first drive again.
    if not is_link_or_junction(directory) and not any(directory.iterdir()):
        directory.rmdir()


def _valid_artifact_shape(name, data):
    if name in {'asr', 'enriched'}:
        return (isinstance(data, dict) and
                isinstance(data.get('detected_lang'), str) and
                isinstance(data.get('word_segments'), list) and
                all(isinstance(word, dict) and 'word' in word
                    for word in data['word_segments']))
    if name == 'diarization':
        return isinstance(data, list) and all(isinstance(turn, dict) for turn in data)
    return False


def is_verified_artifact(temp_dir, identity, name, path):
    """True only for a completed, unchanged artifact with the right shape."""
    manifest = ensure_run_manifest(temp_dir, identity, fresh=False)
    record = manifest['artifacts'].get(name)
    if not isinstance(record, dict):
        return False
    artifact = Path(path)
    try:
        if str(artifact.resolve(strict=True)) != record.get('path'):
            return False
        if get_file_identity(artifact)['sha256'] != record.get('sha256'):
            return False
        if name == 'scratch':
            return True
        data = json.loads(artifact.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return _valid_artifact_shape(name, data)


def validate_scratch_path(temp_dir, identity, path):
    """Refuse pre-existing caller files and symlinks before writing scratch."""
    if os.path.islink(path) or (os.path.lexists(path) and not is_verified_artifact(
            temp_dir, identity, 'scratch', path)):
        raise RunStateError(f'Scratch audio is not owned by this run: {path}')


def mark_artifact_complete(temp_dir, identity, name, path):
    """Record a fully written phase artifact after checking its actual bytes."""
    artifact = Path(path)
    if name != 'scratch':
        data = json.loads(artifact.read_text(encoding='utf-8'))
        if not _valid_artifact_shape(name, data):
            raise RunStateError(f'Invalid {name} artifact: {artifact}')
    manifest = ensure_run_manifest(temp_dir, identity, fresh=False)
    updated = dict(manifest)
    updated['artifacts'] = dict(manifest['artifacts'])
    artifact_identity = get_file_identity(artifact)
    if name == 'asr':
        old = updated['artifacts'].get('asr')
        if old is None or old.get('sha256') != artifact_identity['sha256']:
            updated['artifacts'].pop('enriched', None)
    updated['artifacts'][name] = artifact_identity
    write_json_atomic(updated, Path(temp_dir) / MANIFEST_NAME)


def get_sample_path(temp_dir, name):
    """Resolve only generated sample basenames inside the run directory."""
    if not isinstance(name, str) or not SAMPLE_NAME.fullmatch(name):
        raise RunStateError(f'Invalid sample audio filename: {name!r}')
    path = Path(temp_dir) / name
    if path.is_symlink():
        raise RunStateError(f'Sample audio must not be a symlink: {path}')
    return path

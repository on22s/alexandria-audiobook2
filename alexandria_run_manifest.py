"""Run ownership and phase-artifact validation for the Alexandria preparer.

The corpus tools also share their pair-row validator here: both corpus CLIs
already depend on this module, so copying one of them needs no extra file.
"""

from contextlib import suppress
from dataclasses import dataclass
import hashlib
import errno
from itertools import count
import json
import os
import re
import shutil
import tempfile
import subprocess
import sys
from pathlib import Path

from alexandria_file_lock import (acquire_exclusive_file_lock, check_lock_directory,
                                  is_regular_lock_file, open_lock_file)


MANIFEST_NAME = '.run_manifest.json'
GENERATED_NAMES = frozenset({
    'asr_segments.json', 'audio_24k_scratch.wav', 'enriched_segments.json',
    'asr_chunks_for_enrich.json', 'diarization.json', 'metadata.jsonl',
    '.source', MANIFEST_NAME,
})
SAMPLE_NAME = re.compile(r'sample_[0-9]+\.wav\Z')
WORK_NAMES = frozenset({'metadata.jsonl', 'asr_segments.json', 'enriched_segments.json'})
# A killed run leaves these folders behind, with a decoded copy of the audio.
STALE_FOLDER_PREFIXES = ('alexandria_asr_', 'alexandria_diarization_prefix_')
# The page starts the Preparer in app/, the commands in the guides start it one folder up.
START_FOLDERS = (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'app')
LOCK_ENV = 'ALEXANDRIA_PREPARER_LOCK_FD'
LOCK_HANDLE_ENV = 'ALEXANDRIA_PREPARER_LOCK_HANDLE'


class RunStateError(ValueError):
    """A preparer run cannot safely reuse its working directory."""


ZIP_NAME_MAX_BYTES = 255
# Longest sibling created around an output basename B during publication is
# write_json_atomic()'s temp file for the journal:
# ".{B}.volumes.pending.json.{8 random chars}.tmp" (1 + 21 + 1 + 8 + 4 = 35 bytes).
# That also covers ".{B}.volumes-stage-{8}" (+24), "{B}.volumes.pending.json"
# (+21), ".{B}.volumes.lock" (+14), "{B}.volumes.json" (+13), and ".{B}.tmp" (+5).
ZIP_OUTPUT_SIDECAR_OVERHEAD_BYTES = 35
ZIP_VOLUME_LOCK_OVERHEAD_BYTES = 14  # ".{V}.volumes.lock"
ZIP_MAX_BASENAME_BYTES = ZIP_NAME_MAX_BYTES - ZIP_OUTPUT_SIDECAR_OVERHEAD_BYTES
ZIP_MAX_LOCKED_BASENAME_BYTES = ZIP_NAME_MAX_BYTES - ZIP_VOLUME_LOCK_OVERHEAD_BYTES
ZIP_TRUNCATION_HASH_LEN = 10
ZIP_TRUNCATED_OUTPUT_TARGET_BYTES = (
    ZIP_MAX_BASENAME_BYTES - (1 + ZIP_TRUNCATION_HASH_LEN + len("_vol999"))
)


def truncate_utf8_bytes(text, max_bytes):
    """Return the longest UTF-8-valid prefix of text fitting within max_bytes.

    os.fsencode() also accepts a file name that is not valid UTF-8, for example from an old ZIP or CD.
    """
    if max_bytes <= 0:
        return ""
    encoded = os.fsencode(text)
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def bound_zip_output_path(output_path):
    """Bound an output ZIP basename so its publication sidecars fit within 255 UTF-8 bytes.

    Output paths whose basename already fits within ZIP_MAX_BASENAME_BYTES are returned unchanged.
    """
    parent, basename = os.path.split(output_path)
    if len(os.fsencode(basename)) <= ZIP_MAX_BASENAME_BYTES:
        return output_path
    output_ref = Path(basename)
    stem, ext = output_ref.stem, output_ref.suffix
    ext_bytes = len(os.fsencode(ext))
    if ZIP_MAX_BASENAME_BYTES - ext_bytes < ZIP_TRUNCATION_HASH_LEN:
        raise RunStateError(f"ZIP output filename extension is too long: {basename}")
    target_bytes = max(ZIP_TRUNCATED_OUTPUT_TARGET_BYTES, ext_bytes + ZIP_TRUNCATION_HASH_LEN)
    digest = hashlib.sha256(os.fsencode(basename)).hexdigest()[:ZIP_TRUNCATION_HASH_LEN]
    prefix_budget = target_bytes - ext_bytes - 1 - ZIP_TRUNCATION_HASH_LEN
    prefix = truncate_utf8_bytes(stem, prefix_budget).rstrip("_-")
    new_basename = f"{prefix}_{digest}{ext}" if prefix else f"{digest}{ext}"
    return os.path.join(parent, new_basename) if parent else new_basename


def _ensure_app_modules_importable():
    app_dir = str(Path(__file__).resolve().parent / 'app')
    if app_dir not in sys.path:
        sys.path.append(app_dir)


def is_link_or_junction(path):
    """Ask the app's check. The import waits until here, so a copied corpus CLI needs no extra file."""
    _ensure_app_modules_importable()
    from link_check import is_link_or_junction as is_app_link_or_junction
    return is_app_link_or_junction(path)


def load_json_record(path):
    """Read a record that is saved again later. Python 3.14 reads deeper nesting than it can write (#4134)."""
    _ensure_app_modules_importable()
    from json_depth import loads_bounded
    return loads_bounded(path.read_text(encoding='utf-8'))


def acquire_run_lock(temp_dir):
    """Lock the shared work directory across the parent and its phase children."""
    lock_path = Path(temp_dir).absolute().with_name('.alexandria_preparer.lock')
    check_lock_directory(lock_path.parent)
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
            expected = lock_path.lstat()
        except (OSError, ValueError) as error:
            if converted:
                os.close(fd)
            raise RunStateError('Invalid inherited preparer lock') from error
        if (not is_regular_lock_file(actual) or not is_regular_lock_file(expected)
                or (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino)):
            if converted:
                os.close(fd)
            raise RunStateError('Inherited preparer lock points at another file')
        return fd
    fd = open_lock_file(lock_path)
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
               if name not in {'phase', 'resume', 'force', 'hf_token', 'audio', 'source'}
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
    digest = hashlib.sha256(os.fsencode(destination.name)).hexdigest()[:12]
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8',
                                         dir=destination.parent,
                                         prefix=f'.{digest}.',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, allow_nan=False)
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
        manifest = load_json_record(path)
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
    changes = get_run_changes(manifest.get('identity'), identity)
    if changes:
        raise RunStateError(f'Input content or processing options changed ({", ".join(changes)}); '
                            'start a fresh run without --resume')
    return manifest


def get_run_changes(saved, current):
    """Name the inputs and options that differ. Saved work goes on only if there are none.

    The contents of a file count, not its name, so a renamed or moved book keeps its work.
    The report and the packing of the finished ZIP have no effect on the work.
    """
    if saved == current:
        return []
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return ['identity']

    def get_parts(identity):
        parts = {name: value for name, value in identity.items() if name != 'options'}
        for name in ('audio', 'source'):
            if isinstance(parts.get(name), dict):
                parts[name] = parts[name].get('sha256')
        options = identity.get('options')
        parts.update(options if isinstance(options, dict) else {'options': options})
        for name in ('output', 'summary_output', 'val_split', 'zip_max_files'):
            parts.pop(name, None)
        return parts

    before, now, missing = get_parts(saved), get_parts(current), object()
    return sorted(name for name in before.keys() | now.keys()
                  if before.get(name, missing) != now.get(name, missing))


@dataclass(slots=True)
class SavedWork:
    """A folder with clips, metadata or a finished transcription. identity is None if its owner is unknown."""
    path: Path
    identity: dict | None
    clips: int

    def is_from(self, identity):
        return self.identity is not None and self.identity['audio']['sha256'] == identity['audio']['sha256']

    def is_same_run(self, identity):
        return self.identity is not None and not get_run_changes(self.identity, identity)

    def get_label(self):
        return self.identity['audio'].get('path') if self.identity else 'a book without a readable record'

    def get_size_mb(self):
        size = 0
        for folder, _, names in os.walk(self.path):
            for name in names:
                with suppress(OSError):
                    size += os.lstat(os.path.join(folder, name)).st_size
        return -(-size // 1024 ** 2)


def get_saved_work(directory):
    """Return the work in a run folder, or None if a new run there loses nothing."""
    directory = Path(directory).absolute()
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        return None
    except OSError:
        return SavedWork(directory, None, 0)  # It can hold work, so no run may delete it.
    if not os.access(directory, os.R_OK | os.W_OK | os.X_OK):
        return SavedWork(directory, None, 0)  # Its names can be read, but no run can work in it.
    try:
        manifest = get_manifest(directory) or {}
    except (RunStateError, OSError):
        manifest = {}
    clips = sum(SAMPLE_NAME.fullmatch(name) is not None for name in names)
    if not clips and WORK_NAMES.isdisjoint(names) and {'asr', 'enriched'}.isdisjoint(manifest.get('artifacts', ())):
        return None
    identity = manifest.get('identity')
    audio = identity.get('audio') if isinstance(identity, dict) else None
    sha256 = audio.get('sha256') if isinstance(audio, dict) else None
    known = isinstance(sha256, str) and sha256.isalnum()
    options = identity.get('options') if known else None
    if isinstance(options, dict) and options.get('alignment_report'):
        return None  # A pre-scan's result is its report. No other run can use its transcription.
    return SavedWork(directory, identity if known else None, clips)


def list_kept_work(temp_dir):
    """Return the unfinished work that waits beside this run folder."""
    folder = Path(temp_dir).absolute()
    try:
        paths = sorted(path for path in folder.parent.iterdir() if path.name.startswith(folder.name + '_kept_'))
    except OSError:
        return []
    return [work for path in paths if path.is_dir() and not is_link_or_junction(path)
            and (work := get_saved_work(path)) is not None]


def list_unfinished_work(temp_dir):
    """Return the work in this run folder and the work that waits beside it."""
    return [work for work in (get_saved_work(temp_dir), *list_kept_work(temp_dir)) if work is not None]


def get_unfinished_work_lines(temp_dir):
    """Say where unfinished work is, how much disk space it uses, and that the user can delete it."""
    works = list_unfinished_work(temp_dir)
    if not works:
        return []
    sizes = [work.get_size_mb() for work in works]
    return [f'Unfinished work uses {sum(sizes):,} MB of disk space:',
            *(f'  {size:,} MB in {work.path}: {work.get_label()}' for size, work in zip(sizes, works, strict=True)),
            'Each book goes on when it runs again with the same settings. '
            "You can delete the folders of books that you don't need."]


def _remove_empty_folder(directory):
    """Remove a run folder without files. A junction, and a folder that is a drive of its own, stay for the next book."""
    if not is_link_or_junction(directory) and not any(directory.iterdir()):
        with suppress(OSError):
            directory.rmdir()


def _delete_stale_folders(directory):
    """Delete the decoded audio of a killed run, about 2 GB for a book of 10 hours. The caller holds the run lock."""
    if directory.is_dir() and not is_link_or_junction(directory):
        try:
            children = list(directory.iterdir())
        except OSError:
            return  # It cannot be read, so it is moved aside as it is.
        for child in children:
            if child.name.startswith(STALE_FOLDER_PREFIXES) and not is_link_or_junction(child):
                shutil.rmtree(child, ignore_errors=True)


def _clear_run_folder(directory):
    """Delete what this tool wrote, and the folder too if nothing else is in it. A junction stays."""
    _delete_generated_files(directory)
    (directory / 'rejected_chunks.jsonl').unlink(missing_ok=True)
    _delete_stale_folders(directory)
    _remove_empty_folder(directory)


def _copy_run_folder(source, target):
    """Bring work from another drive. A stop leaves the source complete, and an unfinished copy that is not used."""
    partial = target.with_name(f'.{target.name}_alexandria_copying')  # Not a name that a user gives to a backup.
    unneeded = shutil.ignore_patterns('audio_24k_scratch.wav', *(prefix + '*' for prefix in STALE_FOLDER_PREFIXES))
    try:
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(source, partial, ignore=unneeded)
        for folder, _, names in os.walk(partial):  # Wait until the disk has it all: the original is deleted next.
            for name in names:
                with suppress(PermissionError), open(os.path.join(folder, name), 'rb+') as stream:
                    os.fsync(stream.fileno())  # A read-only file is a user's own, and its original stays.
            sync_run_directory(folder)
        os.rename(partial, target)
        sync_run_directory(target.parent)
    except OSError as error:
        shutil.rmtree(partial, ignore_errors=True)
        if isinstance(error, shutil.Error) and isinstance(error.args[0], list) and error.args[0]:
            # copytree() goes on after an error and lists every file: 1 MB of text for a book on a full disk.
            raise OSError(f'{len(error.args[0])} files could not be copied, the first one: {error.args[0][0][-1]}') from None
        raise
    with suppress(RunStateError, OSError):
        _clear_run_folder(source)


def _move_run_folder(source, target, *, copy=False):
    try:
        try:
            os.rename(source, target)
        except OSError as error:
            if not copy or error.errno != errno.EXDEV:
                raise
            _copy_run_folder(source, target)
    except OSError as error:
        raise RunStateError(f'Cannot move the unfinished work in {source} to {target} ({error}). Close the programs '
                            'that use this folder, or move its files to another folder, then start again.') from error
    sync_run_directory(target.parent)


def _move_work_aside(directory, work):
    """Rename the run folder, so that it does not stop the next book (#3901)."""
    owner = work.identity['audio']['sha256'][:12] if work and work.identity else 'unknown'
    names = (f'{directory.name}_kept_{owner}' + (f'_{number}' if number > 1 else '') for number in count(1))
    kept = next(path for name in names if not os.path.lexists(path := directory.with_name(name)))
    _move_run_folder(directory, kept)
    if work and work.identity:
        # The annotation phase makes this large file again from the audio.
        with suppress(OSError):
            (kept / 'audio_24k_scratch.wav').unlink(missing_ok=True)
    return SavedWork(kept, work.identity if work else None, work.clips if work else 0)


def ensure_own_work(temp_dir, identity, *, also=None, resume=False, force=False, again=False):
    """Bring this run's unfinished work into temp_dir and move all other work out of the way.

    Return whether there is work to go on with, and what to tell the user. The caller holds the
    run lock. Nothing is deleted without force, and force deletes only the work of this audio.
    With again, the user repeats a finished phase: the old work waits, so that it cannot mix with the new.
    also is a second identity whose work can go on. The caller reads the record to see which one was found.
    Each move is one rename: after a stop at any point, the next start finds the work of every book.
    """
    directory = Path(temp_dir).absolute()
    if os.path.islink(directory):
        raise RunStateError(f'Work directory must not be a symlink: {directory}')
    messages, locks = [], []

    def is_own(work):
        return work.is_same_run(identity) or (also is not None and work.is_same_run(also))

    _delete_stale_folders(directory)
    try:
        waiting = list_kept_work(directory)
        for start in START_FOLDERS:
            other = start / directory.name
            if other.parent == directory.parent.resolve():
                continue
            waiting += list_kept_work(other)
            if other.is_dir() and not is_link_or_junction(other):
                try:
                    locks.append(acquire_run_lock(other))
                except (RunStateError, OSError):
                    continue  # A run uses it now.
                if (work := get_saved_work(other)) is not None:
                    waiting.append(work)
        here = get_saved_work(directory)
        found, unwanted = None, []
        if force:
            unwanted = [work for work in (here, *waiting) if work is not None and work.is_from(identity)]
            here = None if here in unwanted else here
            waiting = [work for work in waiting if work not in unwanted]
        elif again:
            pass
        elif here is not None and is_own(here):
            found = here
        else:
            own = [work for work in waiting if is_own(work)]
            # A stopped --force can leave a record without files. It must not win over a finished transcription.
            found = max(own, key=lambda work: (work.clips, (work.path / 'asr_segments.json').is_file(),
                                               work.is_same_run(identity)), default=None)
        if resume and found is None:
            return False, messages  # ensure_run_manifest() says what is missing. Nothing has moved.
        if found is not here and is_link_or_junction(directory):
            raise RunStateError(
                f'{directory} is a link, so this tool cannot rename it. '
                + (f'It holds the unfinished work of {here.get_label()}. Finish that book first, or move those files '
                   'to another folder.' if here is not None else
                   f'The unfinished work of this book is in {found.path}. Move those files into the linked folder.'))
        for work in unwanted:
            _clear_run_folder(work.path)
            messages.append(f'--force: deleted the unfinished work of this book in {work.path}.')
        if here is not None and found is not here:
            kept = _move_work_aside(directory, here)
            waiting.append(kept)
            if not kept.is_from(identity):
                messages.append(f'The unfinished work of {kept.get_label()} waits in {kept.path}. '
                                + ('It goes on when that book runs again with the same settings.' if kept.identity
                                   else 'This tool cannot go on with it.'))
        if found is not None:
            if found is not here:
                if directory.exists():
                    _clear_run_folder(directory)
                if directory.exists():
                    _move_work_aside(directory, None)  # Files that this tool did not write.
                _move_run_folder(found.path, directory, copy=True)
                waiting.remove(found)
            messages.append(f'Found unfinished work of this book in {found.path} and going on with it. To start over '
                            f'instead, stop, then use --force or delete {directory}.')
        used = identity if found is None else found.identity
        for work in waiting:
            if work.is_same_run(used):
                messages.append(f'Not used: {work.path} also holds unfinished work of this book (clips: {work.clips}).')
            elif work.is_from(identity):
                messages.append(f'Not used: {work.path} holds unfinished work of this book with other settings '
                                f'({", ".join(get_run_changes(work.identity, used))}). It has {work.clips} clips. '
                                'To go on with it, use those settings.')
            elif work.identity is None and f"_kept_{identity['audio']['sha256'][:12]}" in work.path.name:
                messages.append(f'Not used: {work.path} belongs to this book, but its record cannot be read.')
        if kept_here := list_kept_work(directory):
            messages.append(f'Unfinished work uses {sum(work.get_size_mb() for work in kept_here):,} MB in '
                            f'{len(kept_here)} folder(s) named {directory}_kept_*. '
                            "You can delete the folders of books that you don't need.")
        return found is not None, messages
    finally:
        for descriptor in locks:
            os.close(descriptor)


def cleanup_run_artifacts(temp_dir, identity):
    """Remove only this run's generated files after successful orchestration."""
    ensure_run_manifest(temp_dir, identity, fresh=False)
    directory = Path(temp_dir)
    _delete_generated_files(directory)
    _remove_empty_folder(directory)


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
        # The folder can move (see ensure_own_work), so only the name must be the same.
        if artifact.name != os.path.basename(str(record.get('path'))):
            return False
        if get_file_identity(artifact)['sha256'] != record.get('sha256'):
            return False
        if name == 'scratch':
            return True
        data = json.loads(artifact.read_text(encoding='utf-8'))
    except (OSError, ValueError, RecursionError):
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
        try:
            data = json.loads(artifact.read_text(encoding='utf-8'))
        except RecursionError as error:
            raise RunStateError(f'Invalid {name} artifact: {artifact}') from error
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

"""Run ownership and phase-artifact validation for the Alexandria preparer.

The corpus tools also share their pair-row validator here: both corpus CLIs
already depend on this module, so copying one of them needs no extra file.
"""

from dataclasses import dataclass, field
import errno
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from alexandria_file_lock import acquire_exclusive_file_lock


MANIFEST_NAME = '.run_manifest.json'
GENERATED_NAMES = frozenset({
    'asr_segments.json', 'audio_24k_scratch.wav', 'enriched_segments.json',
    'asr_chunks_for_enrich.json', 'diarization.json', 'metadata.jsonl',
    '.source', MANIFEST_NAME,
})
UNFINISHED_WORK_FILES = frozenset({
    'metadata.jsonl',
    'asr_segments.json',
    'enriched_segments.json',
})
DISPOSABLE_EXTRA_NAMES = frozenset({'rejected_chunks.jsonl'})
SAMPLE_NAME = re.compile(r'sample_[0-9]+\.wav\Z')
LOCK_ENV = 'ALEXANDRIA_PREPARER_LOCK_FD'
LOCK_HANDLE_ENV = 'ALEXANDRIA_PREPARER_LOCK_HANDLE'
_IDENTITY_IGNORED_OPTIONS = frozenset({'output'})


@dataclass(slots=True)
class WorkDirState:
    exists: bool
    is_link: bool
    unreadable: bool
    has_work: bool
    audio_path: str | None
    audio_sha256: str | None
    manifest_valid: bool
    manifest_identity: dict | None = None


@dataclass(slots=True)
class PrepareWorkResult:
    resume: bool
    restored_from: str | None = None
    kept_other_dir: str | None = None
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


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


def normalize_work_audio_path(audio_path: str | os.PathLike[str]) -> str:
    """Canonical comparison key for audio paths across POSIX and Windows casing."""
    raw = os.fspath(audio_path)
    try:
        resolved = str(Path(raw).resolve())
    except OSError:
        resolved = os.path.abspath(raw)
    return os.path.normcase(resolved)


def _file_identities_match(saved, current) -> bool:
    if saved == current:
        return True
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    if saved.get('sha256') != current.get('sha256'):
        return False
    saved_path = saved.get('path')
    current_path = current.get('path')
    if not isinstance(saved_path, str) or not isinstance(current_path, str):
        return False
    return os.path.normcase(saved_path) == os.path.normcase(current_path)


def identities_match(saved, current) -> bool:
    """True when two run identities represent the same input content and processing options.

    Ignores output filename differences (so work kept by a batch run can be resumed by
    the standalone Preparer or Web UI, and vice versa) and normalizes path case on Windows.
    """
    if saved == current:
        return True
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    if not _file_identities_match(saved.get('audio'), current.get('audio')):
        return False
    if saved.get('source') is None and current.get('source') is None:
        pass
    elif not _file_identities_match(saved.get('source'), current.get('source')):
        return False
    saved_opts = saved.get('options')
    current_opts = current.get('options')
    if not isinstance(saved_opts, dict) or not isinstance(current_opts, dict):
        return saved_opts == current_opts
    filtered_saved = {k: v for k, v in saved_opts.items() if k not in _IDENTITY_IGNORED_OPTIONS}
    filtered_current = {k: v for k, v in current_opts.items() if k not in _IDENTITY_IGNORED_OPTIONS}
    return filtered_saved == filtered_current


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


def _is_disposable_name(name):
    return _is_generated_name(name) or name in DISPOSABLE_EXTRA_NAMES


def format_bytes_human(num_bytes: int) -> str:
    """Format byte counts concisely in MB or GB for user logs."""
    if num_bytes >= 1024 ** 3:
        return f'{num_bytes / (1024 ** 3):.2f} GB'
    return f'{num_bytes / (1024 ** 2):.1f} MB'


def get_directory_size_bytes(path: str | os.PathLike[str]) -> int:
    """Sum regular-file sizes inside a directory without following symlinks."""
    total = 0
    stack = [Path(path)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def get_kept_work_dir(temp_dir: str | os.PathLike[str], audio_path: str | os.PathLike[str]) -> str:
    """Where the unfinished work of this audio file waits while other books run."""
    normalized = normalize_work_audio_path(audio_path)
    digest = hashlib.sha256(os.fsencode(normalized)).hexdigest()[:12]
    return f'{os.fspath(temp_dir)}_kept_{digest}'


def get_unfinished_work_info(
    temp_dir: str | os.PathLike[str],
    *,
    is_link_fn=None,
) -> WorkDirState:
    """Inspect a run directory and classify whether it holds unfinished work."""
    directory = Path(temp_dir)
    check_link = is_link_fn or is_link_or_junction
    if not os.path.lexists(directory):
        return WorkDirState(
            exists=False, is_link=False, unreadable=False, has_work=False,
            audio_path=None, audio_sha256=None, manifest_valid=False,
        )
    link_flag = bool(os.path.islink(directory) or check_link(directory))
    try:
        with os.scandir(directory) as entries:
            has_files = any(
                entry.name in UNFINISHED_WORK_FILES
                or SAMPLE_NAME.fullmatch(entry.name) is not None
                for entry in entries
            )
    except OSError:
        return WorkDirState(
            exists=True, is_link=link_flag, unreadable=True, has_work=True,
            audio_path=None, audio_sha256=None, manifest_valid=False,
        )
    manifest_path = directory / MANIFEST_NAME
    if not os.path.lexists(manifest_path):
        return WorkDirState(
            exists=True, is_link=link_flag, unreadable=False, has_work=has_files,
            audio_path=None, audio_sha256=None, manifest_valid=False,
        )
    try:
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return WorkDirState(
            exists=True, is_link=link_flag, unreadable=False, has_work=has_files,
            audio_path=None, audio_sha256=None, manifest_valid=False,
        )
    if not isinstance(data, dict):
        return WorkDirState(
            exists=True, is_link=link_flag, unreadable=False, has_work=has_files,
            audio_path=None, audio_sha256=None, manifest_valid=False,
        )
    identity = data.get('identity')
    audio = identity.get('audio') if isinstance(identity, dict) else None
    audio_path = audio.get('path') if isinstance(audio, dict) else None
    audio_sha = audio.get('sha256') if isinstance(audio, dict) and isinstance(audio.get('sha256'), str) else None
    artifacts = data.get('artifacts')
    if not isinstance(audio_path, str) or not audio_path or not isinstance(artifacts, dict):
        return WorkDirState(
            exists=True, is_link=link_flag, unreadable=False, has_work=has_files,
            audio_path=None, audio_sha256=None, manifest_valid=False,
        )
    has_work = has_files or 'asr' in artifacts or 'enriched' in artifacts
    return WorkDirState(
        exists=True,
        is_link=link_flag,
        unreadable=False,
        has_work=has_work,
        audio_path=audio_path,
        audio_sha256=audio_sha,
        manifest_valid=True,
        manifest_identity=identity,
    )


def get_unfinished_work(temp_dir) -> tuple[bool, str | None]:
    """Return (has_work, recorded_audio_path) for a run directory."""
    state = get_unfinished_work_info(temp_dir)
    return state.has_work, state.audio_path


def list_kept_work_dirs(temp_dir: str | os.PathLike[str]) -> list[dict]:
    """List sibling dataset_temp_kept_* directories with their sizes and owners."""
    base = Path(temp_dir).absolute()
    parent = base.parent
    prefix = f'{base.name}_kept_'
    found: list[dict] = []
    try:
        with os.scandir(parent) as entries:
            names = sorted(entry.name for entry in entries if entry.name.startswith(prefix))
    except OSError:
        return found
    for name in names:
        candidate = parent / name
        state = get_unfinished_work_info(candidate)
        size_bytes = 0 if (state.is_link or state.unreadable) else get_directory_size_bytes(candidate)
        found.append({
            'path': str(candidate),
            'name': name,
            'size_bytes': size_bytes,
            'audio_path': state.audio_path,
            'audio_sha256': state.audio_sha256,
            'has_work': state.has_work,
            'is_link': state.is_link,
            'unreadable': state.unreadable,
        })
    return found


def format_kept_work_summary(temp_dir: str | os.PathLike[str]) -> list[str]:
    """Build user-facing lines describing kept work folders and their disk usage."""
    kept_dirs = list_kept_work_dirs(temp_dir)
    if not kept_dirs:
        return []
    total_bytes = sum(item['size_bytes'] for item in kept_dirs)
    lines = [
        f'Kept unfinished work folders ({len(kept_dirs)}, total {format_bytes_human(total_bytes)}):',
    ]
    for item in kept_dirs:
        owner = item['audio_path'] or 'unknown audio'
        size_label = 'unreadable' if item['unreadable'] else format_bytes_human(item['size_bytes'])
        lines.append(f"  - {item['path']} ({size_label}) — {owner}")
    lines.append(
        'These resume automatically when their book runs again; '
        'you can safely delete any kept folder for a book you will not resume to free disk space.'
    )
    return lines


def find_matching_content_kept_dirs(
    temp_dir: str | os.PathLike[str],
    audio_sha256: str | None,
    *,
    exclude_path: str | None = None,
    extra_temp_dirs: tuple[str | os.PathLike[str], ...] = (),
) -> list[dict]:
    """Find kept work directories holding the same audio content under another path or folder."""
    if not audio_sha256:
        return []
    excluded = normalize_work_audio_path(exclude_path) if exclude_path else None
    seen_paths: set[str] = set()
    matches: list[dict] = []
    for probe in (temp_dir, *extra_temp_dirs):
        for item in list_kept_work_dirs(probe):
            norm_item = normalize_work_audio_path(item['path'])
            if norm_item in seen_paths or (excluded and norm_item == excluded):
                continue
            seen_paths.add(norm_item)
            if item['has_work'] and item['audio_sha256'] == audio_sha256:
                matches.append(item)
    return matches


def _clear_disposable_dir(
    target: Path,
    *,
    allow_work: bool,
    require_empty_after: bool,
    is_link_fn=None,
) -> None:
    """Remove generated files from a directory and optionally remove the directory itself.

    Never follows symlinks or junctions, never deletes unrelated user files, and refuses
    unreadable directories before deleting anything.
    """
    check_link = is_link_fn or is_link_or_junction
    if not os.path.lexists(target):
        return
    if os.path.islink(target) or check_link(target):
        raise RunStateError(f'{target} is a link or junction')
    state = get_unfinished_work_info(target, is_link_fn=check_link)
    if state.unreadable:
        raise PermissionError(f'{target} cannot be read')
    if state.has_work and not allow_work:
        raise FileExistsError(f'{target} holds work too')
    children = list(target.iterdir())
    if require_empty_after:
        unrelated = [child.name for child in children if not _is_disposable_name(child.name)]
        if unrelated:
            raise OSError(
                errno.ENOTEMPTY,
                f'{target} contains unrelated files ({unrelated[0]})',
            )
    _delete_generated_files(target)
    for extra in DISPOSABLE_EXTRA_NAMES:
        (target / extra).unlink(missing_ok=True)
    if not any(target.iterdir()):
        os.rmdir(target)
    sync_run_directory(target.parent)


def _rename_work_dir_locked(
    source: Path,
    target: Path,
    *,
    is_link_fn=None,
) -> None:
    """Atomically rename source -> target while the caller holds the run lock."""
    check_link = is_link_fn or is_link_or_junction
    if os.path.islink(source) or check_link(source):
        raise RunStateError(f'{source} is a link or junction')
    if os.path.lexists(target):
        _clear_disposable_dir(
            target,
            allow_work=False,
            require_empty_after=True,
            is_link_fn=check_link,
        )
    os.rename(source, target)
    sync_run_directory(target.parent)


def prepare_work_directory(
    temp_dir: str | os.PathLike[str],
    audio_path: str | os.PathLike[str],
    *,
    force: bool = False,
    audio_sha256: str | None = None,
    run_identity: dict | None = None,
    lock_fd: int | None = None,
    acquire_lock_fn=None,
    is_link_fn=None,
    extra_hint_temp_dirs: tuple[str | os.PathLike[str], ...] = (),
) -> PrepareWorkResult:
    """Prepare dataset_temp for audio_path under one held preparer run lock.

    Enforces all three invariants atomically:
    1. Clips, metadata, and finished transcriptions are never deleted without force=True.
    2. Another book's unfinished work is moved to dataset_temp_kept_<id> instead of blocking.
    3. This book's kept work is restored into dataset_temp and resumed.
    """
    work_path = Path(temp_dir)
    check_link = is_link_fn or is_link_or_junction
    lock_fn = acquire_lock_fn or acquire_run_lock
    result = PrepareWorkResult(resume=False)

    owned_fd = None
    if lock_fd is None:
        try:
            owned_fd = lock_fn(temp_dir)
        except (RunStateError, OSError) as error:
            info = get_unfinished_work_info(work_path, is_link_fn=check_link)
            if info.has_work:
                label = info.audio_path or 'an earlier run'
                raise RunStateError(
                    f'{work_path} holds the unfinished work of {label} and cannot be moved now ({error}). '
                    'Finish that run first, or move the folder away, or use --force to delete that work.'
                ) from error
            raise RunStateError(f'{work_path} is in use ({error}). Finish that run first.') from error
    try:
        cur = get_unfinished_work_info(work_path, is_link_fn=check_link)
        kept_path = Path(get_kept_work_dir(temp_dir, audio_path))
        kept = get_unfinished_work_info(kept_path, is_link_fn=check_link)
        norm_audio = normalize_work_audio_path(audio_path)
        norm_cur = normalize_work_audio_path(cur.audio_path) if cur.audio_path else None

        cur_is_own = cur.has_work and norm_cur == norm_audio
        cur_is_other = cur.has_work and norm_cur is not None and norm_cur != norm_audio
        cur_is_unknown = cur.has_work and norm_cur is None
        cur_label = cur.audio_path or 'an earlier run'

        if cur.unreadable:
            raise RunStateError(
                f'{work_path} cannot be read and may hold unfinished work. '
                'Fix folder permissions or move the folder away before retrying.'
            )
        if os.path.islink(work_path):
            raise RunStateError(f'Work directory must not be a symlink: {work_path}')
        if cur.is_link:
            # Windows junction to another drive: never rename the junction itself.
            if not force:
                if cur_is_other or cur_is_unknown:
                    raise RunStateError(
                        f'{work_path} is a link or junction holding the unfinished work of {cur_label} '
                        'and cannot be moved. Finish that book first, move its contents away, '
                        'or use --force to delete that work.'
                    )
                if kept.exists and (kept.is_link or kept.unreadable or kept.has_work):
                    raise RunStateError(
                        f'{work_path} is a link or junction and cannot restore kept work from {kept_path}. '
                        'Move or remove one of the folders, or use --force to discard kept work.'
                    )
            else:
                if kept.is_link or kept.unreadable:
                    raise RunStateError(
                        f'Kept work folder {kept_path} cannot be cleared safely (link or unreadable).'
                    )
                if kept.exists:
                    if kept.has_work:
                        size_str = format_bytes_human(get_directory_size_bytes(kept_path))
                        result.warnings.append(
                            f'--force deletes the kept unfinished work of {audio_path} in {kept_path} ({size_str})'
                        )
                    _clear_disposable_dir(
                        kept_path, allow_work=True, require_empty_after=False, is_link_fn=check_link
                    )
                if cur.has_work:
                    result.warnings.append(
                        f'--force deletes the unfinished work of {cur_label} in {work_path}'
                    )
                return result

        if kept.is_link or kept.unreadable:
            raise RunStateError(
                f'Kept work folder {kept_path} cannot be read or is a link. '
                'Fix permissions or remove that entry before retrying.'
            )

        if force:
            if kept.exists:
                if kept.has_work:
                    size_str = format_bytes_human(get_directory_size_bytes(kept_path))
                    result.warnings.append(
                        f'--force deletes the kept unfinished work of {audio_path} in {kept_path} ({size_str})'
                    )
                _clear_disposable_dir(
                    kept_path, allow_work=True, require_empty_after=False, is_link_fn=check_link
                )
            if cur.has_work:
                result.warnings.append(
                    f'--force deletes the unfinished work of {cur_label} in {work_path}'
                )
            return result

        # force == False below
        if cur_is_unknown:
            raise RunStateError(
                f'{work_path} holds the unfinished work of an earlier run without a usable owner manifest. '
                'Finish that run first, move the folder away, or use --force to delete that work.'
            )

        def _resolve_sha256() -> str | None:
            nonlocal audio_sha256
            if audio_sha256 is not None:
                return audio_sha256
            if run_identity and isinstance(run_identity.get('audio'), dict):
                audio_sha256 = run_identity['audio'].get('sha256')
                return audio_sha256
            try:
                audio_sha256 = get_file_identity(audio_path)['sha256']
            except OSError:
                return None
            return audio_sha256

        def _identity_conflict_message(saved_state: WorkDirState, location: Path) -> str | None:
            sha = _resolve_sha256()
            if sha and saved_state.audio_sha256 and saved_state.audio_sha256 != sha:
                size_str = format_bytes_human(get_directory_size_bytes(location))
                return (
                    f'Audio file {audio_path} changed since unfinished work was saved in {location} ({size_str}). '
                    'Restore the original audio to resume, delete that folder, or use --force to discard that work and start fresh.'
                )
            if run_identity is not None and saved_state.manifest_identity is not None:
                if not identities_match(saved_state.manifest_identity, run_identity):
                    size_str = format_bytes_human(get_directory_size_bytes(location))
                    return (
                        f'Processing options or source changed since unfinished work was saved in {location} ({size_str}). '
                        'Rerun with the matching options to resume, delete that folder, or use --force to discard that work and start fresh.'
                    )
            return None

        if cur_is_own:
            if kept.has_work:
                cur_size = format_bytes_human(get_directory_size_bytes(work_path))
                kept_size = format_bytes_human(get_directory_size_bytes(kept_path))
                raise RunStateError(
                    f'Unfinished work for {audio_path} exists in both {work_path} ({cur_size}) '
                    f'and {kept_path} ({kept_size}). Remove one folder or use --force to start fresh.'
                )
            if kept.exists:
                _clear_disposable_dir(
                    kept_path, allow_work=False, require_empty_after=False, is_link_fn=check_link
                )
            conflict = _identity_conflict_message(cur, work_path)
            if conflict:
                # Move the edited book's old work aside so another book in the batch is not blocked.
                if not cur.is_link and not kept.exists:
                    try:
                        _rename_work_dir_locked(work_path, kept_path, is_link_fn=check_link)
                        conflict = conflict.replace(str(work_path), str(kept_path))
                    except (RunStateError, OSError):
                        pass
                raise RunStateError(conflict)
            result.resume = True
            return result

        if cur_is_other:
            # Check for a conflict on this book's kept work before moving the other book away.
            if kept.has_work:
                conflict = _identity_conflict_message(kept, kept_path)
                if conflict:
                    raise RunStateError(conflict)
            other_kept = Path(get_kept_work_dir(temp_dir, cur.audio_path))
            try:
                _rename_work_dir_locked(work_path, other_kept, is_link_fn=check_link)
            except (RunStateError, OSError) as error:
                raise RunStateError(
                    f'{work_path} holds the unfinished work of {cur.audio_path} and cannot be moved now ({error}). '
                    'Finish that book first, or move the folder away, or use --force to delete that work.'
                ) from error
            size_str = format_bytes_human(get_directory_size_bytes(other_kept))
            result.kept_other_dir = str(other_kept)
            result.warnings.append(
                f'Kept the unfinished work of {cur.audio_path} in {other_kept} ({size_str}). '
                'It resumes automatically when that book runs again, or you can delete that folder to free disk space.'
            )

        # Now dataset_temp holds no work (absent, empty, or manifest-only).
        if kept.has_work:
            conflict = _identity_conflict_message(kept, kept_path)
            if conflict:
                raise RunStateError(conflict)
            _rename_work_dir_locked(kept_path, work_path, is_link_fn=check_link)
            size_str = format_bytes_human(get_directory_size_bytes(work_path))
            result.resume = True
            result.restored_from = str(kept_path)
            result.notes.append(
                f'Restored kept unfinished work for {audio_path} from {kept_path} ({size_str}) into {work_path}.'
            )
            return result

        if kept.exists:
            _clear_disposable_dir(
                kept_path, allow_work=False, require_empty_after=False, is_link_fn=check_link
            )

        # Helpful hint if another kept folder has the same audio bytes (renamed/moved or other CWD).
        if list_kept_work_dirs(temp_dir) or any(list_kept_work_dirs(d) for d in extra_hint_temp_dirs):
            same_content = find_matching_content_kept_dirs(
                temp_dir,
                _resolve_sha256(),
                exclude_path=str(kept_path),
                extra_temp_dirs=extra_hint_temp_dirs,
            )
            for item in same_content:
                old_owner = item['audio_path'] or 'an earlier path'
                size_str = format_bytes_human(item['size_bytes'])
                result.notes.append(
                    f'Note: unfinished work for the same audio content exists in {item["path"]} ({size_str}, '
                    f'recorded for {old_owner}). Starting fresh for {audio_path}; '
                    'rename or run from the original path to resume that kept folder, or delete it to free disk space.'
                )
        return result
    finally:
        if owned_fd is not None:
            os.close(owned_fd)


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
    if not identities_match(manifest.get('identity'), identity):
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
        record_path = record.get('path')
        if (not isinstance(record_path, str)
                or os.path.normcase(str(artifact.resolve(strict=True))) != os.path.normcase(record_path)):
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

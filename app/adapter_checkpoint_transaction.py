"""Recoverable whole-directory checkpoint generations under shared root admission."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import uuid

from adapter_artifacts import validate_adapter_artifacts
from audio_validation import validate_generated_audio, validate_finite_audio_values
from adapter_publication import (CHECKPOINT_SWAP_JOURNAL, get_adapter_bundle_sha256,
                                 get_adapter_checkpoint_generation_journal,
                                 get_adapter_publication_recovery_command, get_adapter_publication_owner,
                                 save_adapter_publication_bytes, sync_adapter_directory,
                                 sync_adapter_tree)
from link_check import is_link_or_junction
from lora_evidence import GENERATION_FILES, get_adapter_generation_sha256, get_file_sha256
from utils import file_lock
from voice_manifest import get_resolved_adapter_path_locked


class AdapterReferenceError(ValueError):
    """A fixed reference refusal safe to include in the profiler log."""


class UnsafeAdapterDirectoryError(ValueError):
    """The adapter directory itself is unsafe, regardless of the state of the adapter list."""


def get_adapter_checkpoint_journal(adapter_dir):
    return get_adapter_checkpoint_generation_journal(adapter_dir)


def _get_adapter_path(adapter_dir):
    adapter = Path(os.path.abspath(adapter_dir))
    if is_link_or_junction(adapter) or not adapter.parent.is_dir() or adapter.name in ('', '.', '..'):
        raise UnsafeAdapterDirectoryError('Unsafe adapter checkpoint directory')
    if adapter.exists() and not adapter.is_dir():
        raise UnsafeAdapterDirectoryError('Adapter checkpoint must be a directory')
    return adapter.parent.resolve() / adapter.name


def _move(source, target):
    os.replace(source, target)
    sync_adapter_directory(source.parent)
    if target.parent != source.parent:
        sync_adapter_directory(target.parent)


def _save_journal(adapter, data):
    save_adapter_publication_bytes(str(get_adapter_checkpoint_journal(adapter)),
                                   json.dumps(data, sort_keys=True).encode())


def _require_bundle(path, digest):
    if is_link_or_junction(path) or not path.is_dir() or get_adapter_bundle_sha256(path) != digest:
        raise ValueError('Adapter generation is missing or changed; recovery evidence retained')


def _finish(adapter, workspace):
    if workspace.exists():
        shutil.rmtree(workspace)
        sync_adapter_directory(adapter.parent)
    get_adapter_checkpoint_journal(adapter).unlink()
    sync_adapter_directory(adapter.parent)



def _require_manifest_file(path, digests):
    if path.is_symlink() or not path.is_file() or get_file_sha256(str(path)) not in digests:
        raise ValueError('Adapter manifest is missing or changed; recovery evidence retained')


def _get_checkpoint_manifest(adapter, workspace, data):
    manifest_data = data.get('manifest')
    if manifest_data is None:
        return None
    if (not isinstance(manifest_data, dict) or manifest_data.get('name') != 'manifest.json'
            or not all(re.fullmatch(r'[0-9a-f]{64}', str(manifest_data.get(key)))
                       for key in ('old_sha256', 'new_sha256'))):
        raise ValueError('Invalid adapter manifest recovery journal')
    manifest = adapter.parent / 'manifest.json'
    if data['phase'] in ('committed', 'recovered'):
        key = 'new_sha256' if data['phase'] == 'committed' else 'old_sha256'
        _require_manifest_file(manifest, {manifest_data[key]})
    else:
        _require_manifest_file(manifest, {manifest_data['old_sha256'], manifest_data['new_sha256']})
        _require_manifest_file(workspace / 'manifest.original', {manifest_data['old_sha256']})
        staged = workspace / 'manifest.next'
        if os.path.lexists(staged):
            _require_manifest_file(staged, {manifest_data['new_sha256']})
    return manifest


def recover_adapter_checkpoint_locked(adapter_dir):
    """Restore an uncommitted generation or finish committed cleanup; root lock held."""
    adapter = _get_adapter_path(adapter_dir)
    journal = get_adapter_checkpoint_journal(adapter)
    if not os.path.lexists(journal):
        return False
    if journal.is_symlink():
        raise ValueError('Unsafe adapter checkpoint journal')
    data = json.loads(journal.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Invalid adapter checkpoint journal')
    name = data.get('workspace')
    if (data.get('version') != 1 or data.get('adapter') != adapter.name
            or data.get('phase') not in ('publishing', 'committed', 'recovered')
            or not isinstance(name, str) or not re.fullmatch(r'\.checkpoint-generation-[0-9a-f]{32}', name)
            or not isinstance(data.get('existed'), bool)
            or not re.fullmatch(r'[0-9a-f]{64}', str(data.get('new_sha256')))
            or (data['existed'] and not re.fullmatch(r'[0-9a-f]{64}', str(data.get('old_sha256'))))):
        raise ValueError('Invalid adapter checkpoint journal')
    workspace = adapter.parent / name
    if is_link_or_junction(workspace):
        raise ValueError('Unsafe adapter recovery workspace')
    manifest = _get_checkpoint_manifest(adapter, workspace, data)
    if data['phase'] in ('committed', 'recovered'):
        if data['phase'] == 'committed':
            _require_bundle(adapter, data['new_sha256'])
        elif data['existed']:
            _require_bundle(adapter, data['old_sha256'])
        elif adapter.exists():
            raise ValueError('Unexpected adapter after recovery')
        _finish(adapter, workspace)
        return True
    if not workspace.is_dir():
        raise ValueError('Adapter recovery workspace is missing')
    prepared = workspace / 'prepared'
    if prepared.exists() or is_link_or_junction(prepared):
        _require_bundle(prepared, data['new_sha256'])
    previous, rejected = workspace / 'previous', workspace / 'rejected'
    if rejected.exists() or is_link_or_junction(rejected):
        _require_bundle(rejected, data['new_sha256'])
    if previous.exists() or is_link_or_junction(previous):
        if not data['existed']:
            raise ValueError('Unexpected original adapter generation')
        _require_bundle(previous, data['old_sha256'])
    # Validate every owned generation before moving anything.
    if data['existed']:
        if not previous.exists():
            _require_bundle(adapter, data['old_sha256'])
        elif adapter.exists():
            _require_bundle(adapter, data['new_sha256'])
    elif adapter.exists():
        _require_bundle(adapter, data['new_sha256'])
    if (previous.exists() or not data['existed']) and adapter.exists():
        if rejected.exists():
            raise ValueError('Unexpected duplicate adapter generation')
        _move(adapter, rejected)
    if previous.exists():
        _move(previous, adapter)
    if manifest is not None:
        save_adapter_publication_bytes(str(manifest), (workspace / 'manifest.original').read_bytes(),
                                       mode=(workspace / 'manifest.original').stat().st_mode)
    data['phase'] = 'recovered'
    _save_journal(adapter, data)
    _finish(adapter, workspace)
    return True


@contextlib.contextmanager
def ensure_adapter_checkpoint(adapter_dir, timeout=10):
    """Hold the stable family lock and recover before any generation reads/writes."""
    adapter = _get_adapter_path(adapter_dir)
    with file_lock(str(adapter.parent / 'manifest.json'), timeout=timeout):
        # A naming journal can contain intermediate registry/directory state.
        if get_adapter_publication_owner(str(adapter.parent)):
            command = get_adapter_publication_recovery_command(str(adapter.parent))
            raise ValueError('Adapter publication recovery required: ' + command)
        adapter = _get_adapter_path(get_resolved_adapter_path_locked(str(adapter)))
        command = get_adapter_publication_recovery_command(str(adapter.parent),
                                                          ignore_checkpoint_journal=get_adapter_checkpoint_journal(adapter))
        if command:
            raise ValueError('Adapter publication recovery required: ' + command)
        if os.path.lexists(adapter / CHECKPOINT_SWAP_JOURNAL):
            raise ValueError('Legacy checkpoint-swap recovery is required first')
        recover_adapter_checkpoint_locked(adapter)
        yield adapter


def validate_adapter_checkpoint_generation(adapter_dir):
    """Validate serving artifacts and their declared weight/reference identities."""
    adapter = Path(adapter_dir)
    for filename in GENERATION_FILES:
        path = adapter / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError('Adapter serving artifact must be a regular file: ' + filename)
    validate_adapter_artifacts(str(adapter), require_training_meta=True)
    meta = json.loads((adapter / 'training_meta.json').read_text(encoding='utf-8'))
    json.dumps(meta, allow_nan=False)
    if meta.get('checkpoint_sha256') != get_file_sha256(str(adapter / 'adapter_model.safetensors')):
        raise ValueError('Adapter metadata does not identify its weights')
    if not isinstance(meta.get('ref_sample_text'), str) or not meta['ref_sample_text'].strip():
        raise ValueError('Adapter reference text is missing')
    if 'reference_audio_sha256' in meta and meta['reference_audio_sha256'] != get_file_sha256(str(adapter / 'ref_sample.wav')):
        raise ValueError('Adapter metadata does not identify its reference audio')
    import soundfile as sf
    validate_generated_audio(str(adapter / 'ref_sample.wav'), 'adapter reference')
    info = sf.info(str(adapter / 'ref_sample.wav'))
    if info.frames <= 0 or info.samplerate <= 0 or info.channels != 1:
        raise ValueError('Adapter reference must be nonempty mono audio')
    with sf.SoundFile(str(adapter / 'ref_sample.wav')) as audio:
        for block in audio.blocks(blocksize=65536):
            validate_finite_audio_values(block, 'adapter reference')
    return meta


def get_adapter_serving_metadata(adapter_dir, max_metadata_bytes=None):
    """Read the serving transcript and verify any declared artifact identities."""
    adapter = Path(adapter_dir)
    with (adapter / 'training_meta.json').open('rb') as handle:
        if max_metadata_bytes is not None and os.fstat(handle.fileno()).st_size > max_metadata_bytes:
            raise AdapterReferenceError('Adapter metadata exceeds the byte limit')
        content = handle.read() if max_metadata_bytes is None else handle.read(max_metadata_bytes + 1)
    if max_metadata_bytes is not None and len(content) > max_metadata_bytes:
        raise AdapterReferenceError('Adapter metadata exceeds the byte limit')
    meta = json.loads(content.decode('utf-8'))
    if not isinstance(meta, dict) or not isinstance(meta.get('ref_sample_text'), str) or not meta['ref_sample_text'].strip():
        raise ValueError('ref_sample_text missing from training_meta.json')
    if 'checkpoint_sha256' in meta and meta['checkpoint_sha256'] != get_file_sha256(str(adapter / 'adapter_model.safetensors')):
        raise ValueError('Adapter metadata does not match its weights')
    if 'reference_audio_sha256' in meta and meta['reference_audio_sha256'] != get_file_sha256(str(adapter / 'ref_sample.wav')):
        raise ValueError('Adapter metadata does not match its reference audio')
    return meta


@contextlib.contextmanager
def ensure_adapter_generation_snapshot(adapter_dir, *, validate=False):
    """Capture serving bytes under admission, then release before slow model loads."""
    with tempfile.TemporaryDirectory(prefix='alexandria-lora-generation-') as temporary:
        with ensure_adapter_checkpoint(adapter_dir) as adapter:
            if validate:
                validate_adapter_checkpoint_generation(adapter)
            generation = get_adapter_generation_sha256(adapter)
            for name in GENERATION_FILES:
                shutil.copy2(adapter / name, Path(temporary) / name)
            if get_adapter_generation_sha256(temporary) != generation:
                raise ValueError('Adapter generation changed during snapshot capture')
        yield temporary, generation


_PREVIEW_STEM = 'preview_sample'
DEFAULT_LORA_PREVIEW = f'{_PREVIEW_STEM}.wav'
PREVIEW_SIGNATURE_SUFFIX = '.generation'


def get_lora_preview_file_name(voice):
    """Use a suffix so non-English voices never reuse legacy English previews."""
    language = voice.training_language
    return DEFAULT_LORA_PREVIEW if language == 'english' else f'{_PREVIEW_STEM}_{language}.wav'


def is_lora_preview_file_name(name):
    name = os.path.normcase(name)
    return name == DEFAULT_LORA_PREVIEW or (name.startswith(f'{_PREVIEW_STEM}_') and name.endswith('.wav'))


def get_lora_preview_signature(preview_path, generation):
    """Bind the checkpoint to this WAV, so a torn pair is always a miss."""
    info = os.lstat(preview_path)
    version = (os.path.basename(preview_path), info.st_dev, info.st_ino, info.st_size,
               info.st_mtime_ns, info.st_ctime_ns)
    return hashlib.sha256(json.dumps((generation, version)).encode()).hexdigest().encode()


def save_lora_preview_signature(preview_path, generation):
    save_adapter_publication_bytes(os.fspath(preview_path) + PREVIEW_SIGNATURE_SUFFIX,
                                   get_lora_preview_signature(preview_path, generation))


def _warn_preview_cleanup(message):
    print(f'WARNING: {message}', file=sys.stderr)


def clear_lora_preview_cache(adapter_dir, *, warn=_warn_preview_cleanup):
    """Discard the previous checkpoint's previews, leaving nested bundles alone."""
    if is_link_or_junction(adapter_dir):
        raise UnsafeAdapterDirectoryError('Cannot clear previews through a linked adapter directory')
    with os.scandir(adapter_dir) as entries:
        for entry in entries:
            name = os.path.normcase(entry.name).removesuffix(PREVIEW_SIGNATURE_SUFFIX)
            if is_lora_preview_file_name(name):
                # Unlink a cache link itself, including a dangling one, never its target.
                try:
                    if entry.is_symlink() or entry.is_file(follow_symlinks=False):
                        os.unlink(entry.path)
                except FileNotFoundError:
                    pass
                except OSError as error:
                    warn(f'Could not clear LoRA preview {entry.name}: {error}')


def apply_adapter_checkpoint_locked(adapter_dir, writer, manifest_entries=None, *, warn=_warn_preview_cleanup):
    """Writer populates a private staged directory; caller holds ensure_ admission.

    Preserves auxiliary artifacts. Serving files are validated before any live move.
    """
    adapter = _get_adapter_path(adapter_dir)
    if os.path.lexists(get_adapter_checkpoint_journal(adapter)):
        raise ValueError('Adapter checkpoint recovery is required first')
    workspace = adapter.parent / ('.checkpoint-generation-' + uuid.uuid4().hex)
    workspace.mkdir()
    prepared = workspace / 'prepared'
    try:
        manifest = adapter.parent / 'manifest.json'
        manifest_data = None
        if manifest_entries is not None:
            if not isinstance(manifest_entries, list):
                raise ValueError('Adapter manifest entries must be a list')
            _require_manifest_file(manifest, {get_file_sha256(str(manifest))})
            original_manifest = manifest.read_bytes()
            new_manifest = json.dumps(manifest_entries, indent=2, ensure_ascii=False, allow_nan=False).encode()
            save_adapter_publication_bytes(str(workspace / 'manifest.original'), original_manifest,
                                           mode=manifest.stat().st_mode)
            save_adapter_publication_bytes(str(workspace / 'manifest.next'), new_manifest,
                                           mode=manifest.stat().st_mode)
            manifest_data = {'name':'manifest.json',
                             'old_sha256':hashlib.sha256(original_manifest).hexdigest(),
                             'new_sha256':hashlib.sha256(new_manifest).hexdigest()}
        existed = adapter.exists()
        old_digest = get_adapter_bundle_sha256(adapter) if existed else None
        if existed:
            for filename in (*GENERATION_FILES, 'README.md'):
                if (adapter / filename).is_symlink():
                    raise ValueError('Unsafe writable checkpoint artifact: ' + filename)
            shutil.copytree(adapter, prepared, symlinks=True)
            # Promotion, rollback, legacy recovery and retraining all replace this
            # generation. A failed publication keeps the live previews intact.
            clear_lora_preview_cache(prepared, warn=warn)
        else:
            prepared.mkdir()
        writer(str(prepared))
        validate_adapter_checkpoint_generation(prepared)
        sync_adapter_tree(str(prepared))
        if existed:
            _require_bundle(adapter, old_digest)
        elif adapter.exists() or is_link_or_junction(adapter):
            raise ValueError('Adapter target appeared during staging')
        data = {'version':1, 'adapter':adapter.name, 'workspace':workspace.name,
                'phase':'publishing', 'existed':existed, 'old_sha256':old_digest,
                'new_sha256':get_adapter_bundle_sha256(prepared)}
        if manifest_data is not None:
            _require_manifest_file(manifest, {manifest_data['old_sha256']})
            data['manifest'] = manifest_data
        _save_journal(adapter, data)
        if existed:
            _move(adapter, workspace / 'previous')
        _move(prepared, adapter)
        if manifest_data is not None:
            _move(workspace / 'manifest.next', manifest)
        data['phase'] = 'committed'
        _save_journal(adapter, data)
        _finish(adapter, workspace)
        return get_adapter_generation_sha256(adapter)
    except BaseException:
        if os.path.lexists(get_adapter_checkpoint_journal(adapter)):
            recover_adapter_checkpoint_locked(adapter)
        elif workspace.exists():
            shutil.rmtree(workspace)
        raise


def save_adapter_checkpoint(adapter_dir, writer, manifest_entries=None):
    with ensure_adapter_checkpoint(adapter_dir) as adapter:
        return apply_adapter_checkpoint_locked(adapter, writer, manifest_entries=manifest_entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recover-output', required=True)
    args = parser.parse_args()
    adapter = Path(os.path.abspath(args.recover_output))
    if not (adapter.parent / 'manifest.json').is_file() and not os.path.lexists(get_adapter_checkpoint_journal(adapter)):
        print('No recovery pending. No manifest or checkpoint journal for this output. Check --recover-output.',
              file=sys.stderr)
        return 1
    with ensure_adapter_checkpoint(adapter):
        print('Adapter checkpoint recovery finished')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()

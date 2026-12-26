"""Strict, dependency-free reads for standalone Voice Lab manifest writers."""
from contextlib import ExitStack, contextmanager
import copy
import hashlib
import io
import os
import re
import stat

from json_depth import CONFIG_MAX_JSON_DEPTH, STATE_MAX_JSON_DEPTH, load_bounded


def get_voice_manifest(path):
    """Read a list of object rows without filtering or changing legacy fields."""
    # Match core._load_manifest: a list that the library accepts must stay
    # readable here, or one deep row hides every voice.
    data = load_bounded(path, max_depth=CONFIG_MAX_JSON_DEPTH, encoding="utf-8")
    if not isinstance(data, list):
        raise ValueError("manifest must contain a JSON list")
    for index, row in enumerate(data, 1):
        if not isinstance(row, dict):
            raise ValueError(f"manifest row {index} must be a JSON object")
    return data


def validate_adapter_name(value):
    if (not isinstance(value, str) or not value or value in (".", "..")
            or "/" in value or "\\" in value or "\0" in value or os.path.basename(value) != value):
        raise ValueError(f"unsafe adapter name: {value!r}")


def get_adapter_id_alias_map(manifest):
    """Resolve historical IDs directly to one current ID, without alias chains."""
    if not isinstance(manifest, list):
        raise ValueError('manifest must contain a JSON list')
    mapping = {}
    for row in manifest:
        if not isinstance(row, dict):
            raise ValueError('adapter manifest row must be an object')
        current = row.get('id')
        validate_adapter_name(current)
        aliases = row.get('previous_ids', [])
        if not isinstance(aliases, list):
            raise ValueError('previous_ids must be a list of adapter IDs')
        for name in [current, *aliases]:
            validate_adapter_name(name)
            key = os.path.normcase(name)
            if key in mapping:
                raise ValueError(f'duplicate adapter ID or alias: {name}')
            mapping[key] = current
    return mapping


def get_resolved_adapter_id(adapter_id, manifest):
    validate_adapter_name(adapter_id)
    return get_adapter_id_alias_map(manifest).get(os.path.normcase(adapter_id), adapter_id)


def get_adapter_id_map_locked(models_dir):
    """Read the single alias source; caller holds publication admission."""
    if os.path.lexists(os.path.join(models_dir, ADAPTER_ID_ALIASES_FILE)):
        return get_adapter_alias_registry(models_dir)
    manifest_path = os.path.join(models_dir, 'manifest.json')
    if os.path.isfile(manifest_path):
        return get_adapter_id_alias_map([row for row in get_voice_manifest(manifest_path) if 'id' in row])
    return {}


def get_resolved_adapter_path_locked(adapter_path):
    """Read the canonical path; caller holds root admission and fences publication."""
    root = os.path.dirname(os.path.abspath(adapter_path))
    name = os.path.basename(adapter_path)
    validate_adapter_name(name)
    resolved = get_adapter_id_map_locked(root).get(os.path.normcase(name), name)
    return os.path.join(root, resolved)


def get_adapter_identity_ids_locked(models_dir, adapter_id):
    """Return current and historical storage IDs for one voice without mutation."""
    validate_adapter_name(adapter_id)
    mapping = get_adapter_id_map_locked(models_dir)
    current = mapping.get(os.path.normcase(adapter_id), adapter_id)
    return [current, *sorted(old for old, target in mapping.items()
                            if os.path.normcase(target) == os.path.normcase(current)
                            and os.path.normcase(old) != os.path.normcase(current))]


def get_resolved_adapter_path(adapter_path):
    """Resolve persisted paths; serving must resolve again inside snapshot admission."""
    from utils import file_lock
    from adapter_publication import get_adapter_publication_recovery_command
    root = os.path.dirname(os.path.abspath(adapter_path))
    if not os.path.isdir(root):
        return adapter_path
    with file_lock(os.path.join(root, 'manifest.json')):
        pending = get_adapter_publication_recovery_command(root)
        if pending:
            raise ValueError(f'adapter publication recovery is required: run {pending}')
        return get_resolved_adapter_path_locked(adapter_path)


def get_adapter_identity_read_recovery_command(models_dir):
    """Only naming/promotion can change ID mapping; checkpoint status stays readable."""
    from adapter_publication import get_adapter_publication_owner, get_adapter_publication_recovery_command
    return (get_adapter_publication_recovery_command(models_dir)
            if get_adapter_publication_owner(models_dir) else None)


def get_resolved_adapter_manifest_rows_locked(models_dir, manifest):
    """Copy metadata onto canonical IDs; caller holds root admission."""
    mapping = get_adapter_id_map_locked(models_dir)
    rows = copy.deepcopy(manifest)
    for row in rows:
        if 'id' not in row:
            continue
        old = row['id']
        validate_adapter_name(old)
        current = mapping.get(os.path.normcase(old), old)
        history = row.get('previous_ids', [])
        if not isinstance(history, list):
            raise ValueError('previous_ids must be a list of adapter IDs')
        for previous in history:
            validate_adapter_name(previous)
            if os.path.normcase(mapping.get(os.path.normcase(previous), previous)) != os.path.normcase(current):
                raise ValueError('Conflicting historical adapter ID belongs to a different adapter')
        row['id'] = current
        aliases = {name for name, target in mapping.items()
                   if os.path.normcase(target) == os.path.normcase(current)
                   and os.path.normcase(name) != os.path.normcase(current)}
        if aliases:
            historical_keys = {os.path.normcase(name) for name in history}
            row['previous_ids'] = [*history, *sorted(
                name for name in aliases if os.path.normcase(name) not in historical_keys)]
    get_adapter_id_alias_map([row for row in rows if 'id' in row])
    return rows


def get_adapter_manifest_rows(models_dir, manifest_path, loader, *, read_only=False):
    def read():
        pending = get_adapter_identity_read_recovery_command(models_dir)
        if pending:
            raise ValueError(f'adapter publication recovery is required: run {pending}')
        return get_resolved_adapter_manifest_rows_locked(models_dir, loader(manifest_path))
    if read_only:
        # The publisher marks its transaction before changing either identity file.
        from chunk_status_journal import get_chunk_state_file_version
        identity_paths = (manifest_path, os.path.join(models_dir, ADAPTER_ID_ALIASES_FILE))
        before = [get_chunk_state_file_version(path) for path in identity_paths]
        rows = read()
        if (get_adapter_identity_read_recovery_command(models_dir)
                or before != [get_chunk_state_file_version(path) for path in identity_paths]):
            raise ValueError('Adapter catalog changed while reading')
        return rows
    from adapter_naming_transaction import lock_adapter_naming
    with lock_adapter_naming(models_dir, manifest_path):
        return read()


def get_resolved_adapter_id_mapping(models_dir, adapter_ids):
    """Read one admitted alias map for persisted identity collections."""
    from utils import file_lock
    adapter_ids = list(adapter_ids)
    for name in adapter_ids:
        validate_adapter_name(name)
    if not os.path.isdir(models_dir):
        return {name: name for name in adapter_ids}
    with file_lock(os.path.join(models_dir, 'manifest.json')):
        pending = get_adapter_identity_read_recovery_command(models_dir)
        if pending:
            raise ValueError(f'adapter publication recovery is required: run {pending}')
        mapping = get_adapter_id_map_locked(models_dir)
        return {name: mapping.get(os.path.normcase(name), name) for name in adapter_ids}


def get_resolved_adapter_ids(models_dir, adapter_ids):
    return set(get_resolved_adapter_id_mapping(models_dir, adapter_ids).values())


ADAPTER_ID_ALIASES_FILE = 'adapter_id_aliases.json'


def get_validated_adapter_alias_registry(data):
    if (not isinstance(data, dict) or type(data.get('version')) is not int
            or data['version'] != 1 or not isinstance(data.get('aliases'), dict)):
        raise ValueError('invalid adapter ID alias registry')
    groups = {}
    for old, current in data['aliases'].items():
        validate_adapter_name(old)
        validate_adapter_name(current)
        groups.setdefault(current, []).append(old)
    get_adapter_id_alias_map([{'id': current, 'previous_ids': aliases}
                             for current, aliases in groups.items()])
    return {os.path.normcase(old): current for old, current in data['aliases'].items()}


def get_adapter_alias_registry(models_dir):
    path = os.path.join(models_dir, ADAPTER_ID_ALIASES_FILE)
    if not os.path.lexists(path):
        return {}
    if os.path.islink(path) or not os.path.isfile(path):
        raise ValueError('unsafe adapter ID alias registry')
    return get_validated_adapter_alias_registry(
        load_bounded(path, max_depth=STATE_MAX_JSON_DEPTH, encoding='utf-8'))


def get_reserved_adapter_ids(mapping):
    """Historical spellings and their targets both remain reserved identities."""
    return {os.path.normcase(name) for name in [*mapping, *mapping.values()]}


def get_updated_adapter_alias_registry(models_dir, previous, renames):
    aliases = get_adapter_alias_registry(models_dir)
    if not os.path.exists(os.path.join(models_dir, ADAPTER_ID_ALIASES_FILE)):
        for mapping in (get_adapter_id_map_locked(models_dir), get_adapter_id_alias_map(previous)):
            for old, current in mapping.items():
                if os.path.normcase(old) == os.path.normcase(current):
                    continue
                if old in aliases and os.path.normcase(aliases[old]) != os.path.normcase(current):
                    raise ValueError('Conflicting historical adapter identity across manifests')
                aliases[old] = current
    replacements = {os.path.normcase(old): new for old, new in renames}
    reserved = get_reserved_adapter_ids(aliases)
    for old, new in renames:
        if (os.path.normcase(old) in aliases or os.path.normcase(new) in aliases
                or (os.path.normcase(new) in reserved and os.path.normcase(new) != os.path.normcase(old))):
            raise ValueError('naming would reuse a historical adapter ID')
    updated = {old: replacements.get(os.path.normcase(current), current) for old, current in aliases.items()}
    updated.update({os.path.normcase(old): new for old, new in renames if old != new})
    get_validated_adapter_alias_registry({'version': 1, 'aliases': updated})
    return {'version': 1, 'aliases': updated}


# Allow high-rank LoRA weights, but keep voice files at the clone upload limit.
MAX_ADAPTER_WEIGHT_BYTES = 4 * 1024**3
MAX_ADAPTER_JSON_BYTES = 32 * 1024**2
MAX_VOICE_ASSET_BYTES = 512 * 1024**2


def _validate_asset_file(info, limit):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('Voice asset must be a regular file')
    if info.st_size > limit:
        raise ValueError('Voice asset exceeds the size limit')


def get_bounded_asset_file_info(path, *, recording=False):
    """Return a regular file's metadata and byte limit without following its final link."""
    suffix = os.path.splitext(path)[1].lower()
    if suffix in ('.safetensors', '.bin'):
        limit = MAX_ADAPTER_WEIGHT_BYTES
    elif suffix == '.json':
        limit = MAX_ADAPTER_JSON_BYTES
    else:
        limit = MAX_VOICE_ASSET_BYTES
    # Audio decoders recognize a WAV even when it has a weight file's suffix.
    if recording:
        limit = min(limit, MAX_VOICE_ASSET_BYTES)

    info = os.stat(path, follow_symlinks=False)
    _validate_asset_file(info, limit)
    return info, limit


def _read_asset_file(path, consume, *, recording):
    """Feed one regular file to a byte buffer or digest, one block at a time."""
    before, limit = get_bounded_asset_file_info(path, recording=recording)
    flags = (os.O_RDONLY | getattr(os, 'O_BINARY', 0)
             | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        _validate_asset_file(opened, limit)
        if not os.path.samestat(before, opened):
            raise ValueError('Voice asset changed while opening')
        if not hasattr(os, 'O_NOFOLLOW') and not os.path.samestat(os.lstat(path), opened):
            raise ValueError('Voice asset changed while opening')
        # Read at most one byte past the admitted length, even if a writer keeps appending.
        total = 0
        while block := os.read(fd, min(1024 * 1024, opened.st_size + 1 - total)):
            total += len(block)
            if total > limit:
                raise ValueError('Voice asset exceeds the size limit')
            if total > opened.st_size:
                raise ValueError('Voice asset changed while reading')
            consume(block)
        after = os.fstat(fd)
        if total != opened.st_size or total != after.st_size or opened.st_mtime_ns != after.st_mtime_ns:
            raise ValueError('Voice asset changed while reading')
    finally:
        os.close(fd)


def get_adapter_asset_family(asset_path):
    """Find the folder whose adapter list governs this recording, including nested references."""
    from pathlib import Path
    from adapter_publication import get_adapter_publication_owner
    absolute = Path(os.path.abspath(asset_path))
    family = next((parent for parent in absolute.parents
                   if os.path.lexists(parent / ADAPTER_ID_ALIASES_FILE)
                   or get_adapter_publication_owner(str(parent))), None)
    if family is not None:
        return family
    # A manifest alone identifies a direct bundle. For deeper paths, only the
    # standard models folder (also through a link) identifies the family.
    for depth, parent in enumerate(absolute.parents):
        if depth and (parent / 'manifest.json').is_file():
            if (os.path.normcase(parent.name) == 'lora_models'
                    or os.path.basename(os.path.normcase(os.path.realpath(parent))) == 'lora_models'):
                return parent
            if depth == 1:
                family = parent
    return family


def _get_adapter_asset_location(asset_path, *, for_join):
    from pathlib import Path
    family = get_adapter_asset_family(asset_path)
    if family is None:
        return None, ()
    parts = Path(os.path.abspath(asset_path)).relative_to(family).parts
    if len(parts) < 2:
        # A pending publication alone can claim a loose recording beside the bundles.
        # It plays again after recovery if the family has no alias registry.
        if for_join and not os.path.lexists(family / ADAPTER_ID_ALIASES_FILE):
            return None, ()
        raise ValueError('Adapter reference must name an asset inside a bundle')
    return family, parts


def _get_adapter_asset_in_bundle(adapter, parts):
    resolved = adapter.joinpath(*parts)
    parent = os.path.realpath(resolved.parent)
    if (os.path.commonpath([str(adapter), parent]) != str(adapter)
            or os.path.normcase(parent) != os.path.normcase(str(resolved.parent))):
        raise ValueError('Adapter reference must be a regular file inside its bundle')
    return str(resolved)


def _get_saved_adapter_asset_path(family, parts):
    validate_adapter_name(parts[0])
    return _get_adapter_asset_in_bundle(family.resolve() / parts[0], parts[1:])


def get_saved_recording_file_info(asset_path):
    """Inspect the saved recording for a join with an unavailable adapter list.

    An absent or empty adapter folder may be the old name of a renamed adapter."""
    family, parts = _get_adapter_asset_location(asset_path, for_join=True)
    if family is not None:
        asset_path = _get_saved_adapter_asset_path(family, parts)
        try:
            (family / parts[0]).lstat()
        except FileNotFoundError:
            return None
    try:
        return get_bounded_asset_file_info(asset_path, recording=True)[0]
    except FileNotFoundError:
        if family is not None:
            with os.scandir(family / parts[0]) as entries:
                if next(entries, None) is None:
                    return None
        raise


@contextmanager
def _ensure_adapter_asset_path(asset_path, *, for_join=False):
    """Resolve the asset while holding any adapter family lock."""
    from adapter_checkpoint_transaction import UnsafeAdapterDirectoryError, ensure_adapter_checkpoint
    family, parts = _get_adapter_asset_location(asset_path, for_join=for_join)
    if family is not None:
        with ExitStack() as stack:
            try:
                current = stack.enter_context(ensure_adapter_checkpoint(family / parts[0]))
            except (UnsafeAdapterDirectoryError, TimeoutError):
                raise
            except (ValueError, RecursionError, OSError):
                # A damaged list or pending publication says nothing about the saved recording.
                # Only a speaker join may inspect its metadata. Playback still requires recovery.
                if not for_join:
                    raise
                yield _get_saved_adapter_asset_path(family, parts)
            else:
                yield _get_adapter_asset_in_bundle(current, parts[1:])
    else:
        yield asset_path


def ensure_adapter_asset_file_info(asset_path, *, recording=False, for_join=False):
    """Check the resolved file, or the saved file for a join if the adapter list is unavailable."""
    with _ensure_adapter_asset_path(asset_path, for_join=for_join) as resolved:
        return get_bounded_asset_file_info(resolved, recording=recording)


def _read_adapter_asset(asset_path, consume, *, recording):
    """Keep the family lock through the last byte of an adapter asset."""
    with _ensure_adapter_asset_path(asset_path) as resolved:
        _read_asset_file(resolved, consume, recording=recording)
        return resolved


def get_adapter_asset_snapshot(asset_path, *, recording=False):
    """Capture the resolved path and the exact bytes used for playback."""
    data = io.BytesIO()
    resolved = _read_adapter_asset(asset_path, data.write, recording=recording)
    return resolved, data.getvalue()


def get_adapter_asset_sha256(asset_path, *, recording=False):
    """Hash the same snapshot without buffering the recording."""
    digest = hashlib.sha256()
    _read_adapter_asset(asset_path, digest.update, recording=recording)
    return digest.hexdigest()


def validate_adapter_training_output(adapter_path):
    """Refuse historical output IDs before setup or saving; current retraining stays valid."""
    from utils import file_lock
    from adapter_publication import (get_adapter_publication_recovery_command,
                                     get_adapter_checkpoint_generation_journal)
    path = os.path.abspath(adapter_path)
    root, name = os.path.dirname(path), os.path.basename(path)
    validate_adapter_name(name)
    if not os.path.isdir(root):
        return
    with file_lock(os.path.join(root, 'manifest.json')):
        pending = get_adapter_publication_recovery_command(
            root, ignore_checkpoint_journal=get_adapter_checkpoint_generation_journal(path))
        if pending:
            raise ValueError(f'adapter publication recovery is required: run {pending}')
        aliases = {old: current for old, current in get_adapter_id_map_locked(root).items()
                   if os.path.normcase(old) != os.path.normcase(current)}
        key = os.path.normcase(name)
        if key in aliases or (key in get_reserved_adapter_ids(aliases) and not os.path.isdir(path)):
            raise ValueError('Training output would reuse a historical adapter identity; choose a new output ID')


def validate_adapter_registration_id_locked(models_dir, adapter_id, manifest):
    """New registrations cannot take any existing or historical identity."""
    validate_adapter_name(adapter_id)
    reserved = get_reserved_adapter_ids(get_adapter_id_map_locked(models_dir))
    reserved.update(get_reserved_adapter_ids(get_adapter_id_alias_map([row for row in manifest if 'id' in row])))
    if os.path.normcase(adapter_id) in reserved:
        raise ValueError('Adapter registration would reuse an existing or historical identity')


def is_adapter_named(entry):
    """Raw batch IDs optionally append their training timestamp to the dataset stem."""
    dataset_id = entry.get('dataset_id')
    if not dataset_id:
        return True
    adapter_id = entry.get('id')
    if adapter_id == dataset_id:
        return False
    return not (isinstance(adapter_id, str) and re.fullmatch(
        re.escape(str(dataset_id)) + r'_[0-9]{10}', adapter_id))


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()

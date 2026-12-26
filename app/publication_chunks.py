"""Plan an active script's Editor snapshot under the publisher's book and file locks."""
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
import logging
import os
from pathlib import Path
import time

from adapter_publication import get_adapter_publication_owner, get_adapter_publication_recovery_command
from audio_take_history import MAX_AUDIO_BYTES, _open_regular
from audio_validation import GeneratedAudioError, validate_generated_audio
from book_state_transaction import get_book_operation_token
from chunk_status_journal import ChunkStatusJournal, get_chunk_state_file_version
from literal_policy import CHUNK_POLICY_KEY
from lora_evidence import GENERATION_FILES, get_file_sha256, get_tts_model_settings
from project import (NARRATOR_GENERATION_FIELDS, SIGNS_OF_3768, _new_chunk_uid, get_chunk_generation_inputs,
                     get_occurrence_speech_projection, get_saved_chunk_layouts, group_into_chunks,
                     log_review_characters)
from pronunciation import OccurrenceAnchorConflict, validate_occurrence_pronunciation_rules
from replaced_voice_lines import get_chunk_voice_sound
from speaker_identity import get_joined_names
from speech_text import get_prelexicon_speech_normalization
from speech_verification_receipt import get_speech_verification_chunk_digest
from synthesis_recovery_identity import get_recovery_digest
from synthesis_render import get_synthesis_window_plan
from take_publication import (NATIVE_TAKE_KINDS, get_legacy_v3_voice_digest, get_receipt_voice_digest,
                              validate_published_take_audio, validate_take_publication)
from take_retention import get_retained_book_bytes, make_retained_take
from timeline_anchors import build_uid_index, resolve_timeline_anchors
from tts import (_resolve_asset_path, get_chunk_render_voice_selection, get_chunk_voice_inputs, get_render_speaker,
                 get_voice_config_key, get_voice_render_identity, is_voice_config_present,
                 iter_dispatch_voice_names, resolve_flat_ensemble_members, voice_category)
from utils import file_lock
from voice_manifest import ADAPTER_ID_ALIASES_FILE, get_resolved_adapter_path_locked

_SPEECH_CHECKS = ('speech_verification', 'speech_verification_failure', 'speech_verification_recheck')
_UNCHECKED_RECORDING = object()
_RECOVERY_ERRORS = (ArithmeticError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError)
# A take from before #3831 said what the signs meant then, and stays good for a line that did not change.
_SIGN_READINGS = (True, SIGNS_OF_3768)


def _matches_publication(manager, row, index, voices, proof, sign_readings=_SIGN_READINGS):
    """Check stored evidence without loading an engine or issuing a new proof."""
    deps = proof['dependencies']
    synthesis = row.get('synthesis_receipt')
    if (get_recovery_digest(get_chunk_generation_inputs(row)) != deps['inputs_sha256']
            or not isinstance(synthesis, dict)
            or synthesis.get('audio_revision') != proof['audio_revision']
            or get_recovery_digest(synthesis) != proof['synthesis_sha256']
            or synthesis['recovery']['serving_sha256'] != deps['serving_sha256']):
        return False
    settings = get_tts_model_settings(manager._read_config())
    if get_recovery_digest(settings) != deps['model_sha256']:
        return False
    category = NATIVE_TAKE_KINDS[proof['kind']]
    version, seed = proof['version'], proof.get('seed')
    speaker = row['speaker'] if version >= 3 else manager._resolve_alias(row['speaker'], voices)
    choices = [seed]
    if seed is None:
        choices.append(manager._load_tts_config().get('batch_seed', -1))
    for choice in choices:
        resolved = manager.get_chunk_render_voice_config(
            voices, speaker, row, index, batch_seed=choice, finalize=version >= 3)
        selected = resolved.get(get_render_speaker(speaker, voices, resolved))
        if not isinstance(selected, dict) or voice_category(selected) != category:
            continue
        if (deps['voice_sha256'] == get_receipt_voice_digest(version, selected, seed)
                or version >= 3 and deps['voice_sha256'] == get_legacy_v3_voice_digest(selected, seed)):
            break
    else:
        return False
    policy = settings.get('synthesis_windows')
    for contextual_breaks in sign_readings:
        preparation = get_occurrence_speech_projection(row, index, voices, settings, contextual_breaks)
        preparation.pop('context')
        plan = get_synthesis_window_plan(preparation['text'], policy, ['local.' + category])
        if (plan is not None and plan.text_sha256 == proof['speech_sha256']
                and get_recovery_digest(preparation) == deps['pronunciation_sha256']
                and get_recovery_digest(dict(plan=asdict(plan), policy=policy)) == deps['recipe_sha256']):
            return True
    return False


def _can_keep_row(manager, row, token):
    for key in ('_retained_take', 'take_publication', *_SPEECH_CHECKS):
        receipt = row.get(key)
        if isinstance(receipt, dict):
            if receipt.get('book_token', token) != token or receipt.get('uid', row['uid']) != row['uid']:
                return False
            if 'input_digest' in receipt and receipt['input_digest'] != get_speech_verification_chunk_digest(row):
                return False
    if row.get('pronunciation_rules') is not None:
        inputs = row['pronunciation_rules'], row['uid'], row['text']
        try:
            validate_occurrence_pronunciation_rules(*inputs, get_prelexicon_speech_normalization(row['text'])['text'])
        except OccurrenceAnchorConflict:
            if not row.get('audio_path'):
                raise
            # A take from before #3831 has its rules on the words of that time.
            validate_occurrence_pronunciation_rules(
                *inputs, get_prelexicon_speech_normalization(row['text'], SIGNS_OF_3768)['text'])
    proof = row.get('take_publication')
    if row.get('audio_path') or row.get('status') == 'done' or proof:
        path = Path(manager.root_dir) / row['audio_path']
        if proof:
            validate_published_take_audio(manager.root_dir, path, proof['audio'])
        else:
            stream, _ = _open_regular(path, Path(manager.root_dir).resolve(), MAX_AUDIO_BYTES)
            stream.close()
    return True


def _reads_card_of(names, row, index, voices):
    """Whether the way from this line to its voice passes the card of one of `names`."""
    speaker = get_voice_config_key(row.get('speaker'), voices)
    return any(name in names for name, _ in iter_dispatch_voice_names(voices, speaker, index))


def _get_engine_request(manager, row, index, voices, adapters, busy_folders):
    """What the voice engine is asked for: the words, and every voice as often as it speaks them."""
    speaker, effective, _ = get_chunk_render_voice_selection(voices, row.get('speaker'), row, index)
    settings, words = get_tts_model_settings(manager._read_config()), row.get('text')
    if row.get('pronunciation_rules'):  # a rule can be limited to a speaker or a voice
        words = [get_occurrence_speech_projection(row, index, voices, settings, contextual_breaks)['text']
                 for contextual_breaks in _SIGN_READINGS]
    if not is_voice_config_present(speaker, effective):
        return words, None, None
    card = effective[speaker]
    names = [speaker]
    if voice_category(card) == 'ensemble':
        names += resolve_flat_ensemble_members(effective, card)
    # Only an external server can be sent a character's name, with a cloned voice (#3029).
    named = [name for name in names if settings['mode'] == 'external' and voice_category(effective[name]) == 'clone']
    return words, named, get_chunk_voice_sound(
        dict(enumerate(get_voice_render_identity(effective[name]) for name in names)),
        adapters=adapters, busy_folders=busy_folders)


def _key(row):
    return row.get('speaker'), row.get('text')


def _get_script_inputs(group):
    return {key: value for key, value in group.items() if key not in ('source_entry_indices', 'pause_after')}


def _get_saved_layout(before, rows):
    """Return the chunk layout that the saved rows have, and its groups.

    A row can be edited or deleted later, so the layout that explains most rows
    wins, and today's layout wins a tie. The caller holds the book's locks, so
    this tries only the layouts of get_saved_chunk_layouts.
    """
    saved = Counter(map(_key, rows))
    layouts = []
    for layout in get_saved_chunk_layouts(before):
        groups = group_into_chunks(before, include_source_indices=True, **layout)
        explained = (saved & Counter(map(_key, groups))).total()
        layouts.append((explained, layout, groups))
        if explained == len(rows):
            break
    return max(layouts, key=lambda item: item[0])[1:]


def get_publication_plan(manager, rows, before, after, token, new_voices, *, speaker_mapping=None):
    """Keep entire journal-applied rows only for unique unchanged groups.

    The caller has verified the prior script's binding to this token and source.
    Count occurrences independently in all three inputs. A missing or edited
    Editor row must never make a duplicate in the script look unique.
    `speaker_mapping` holds the names that a review joined, Al -> Alice. A line
    that a join reaches is Al's own line, or its way to a voice passes the card
    of Al or Alice. It keeps its audio only if the engine would be asked for the
    same as before. Every other line must have the voice inputs that it had.
    The new script is cut the way the saved rows were, so an unchanged line
    keeps its audio when it was cut before #2491 or #3768.
    """
    layout, previous = _get_saved_layout(before, rows)
    review = []
    groups = group_into_chunks(after, include_source_indices=True, review_sink=review, **layout)
    joined = get_joined_names(speaker_mapping or {})

    def get_joined_key(row):
        speaker, text = _key(row)
        return joined.get(speaker, speaker), text

    # First every line as it is, then the lines that a join gave another name.
    matches = [([Counter(map(get_key, items)) for items in (previous, rows, groups)],
                {get_key(group): group for group in previous},
                {get_key(row): (index, row) for index, row in enumerate(rows)})
               for get_key in (_key, get_joined_key)]
    result, retained = [], {}
    matched = set()
    for index, group in enumerate(groups):
        fresh = {**group, 'id': index, 'uid': _new_chunk_uid(), 'status': 'pending', 'audio_path': None}
        fresh.pop('source_entry_indices')
        result.append(fresh)
        key = _key(group)
        match = next((match for match in matches if all(count[key] == 1 for count in match[0])), None)
        if match is None:
            continue
        _, originals, saved = match
        old = originals[key]
        old_index, row = saved[key]
        if _key(old) != _key(row):
            continue
        if row.get('status') == 'generating' and row['speaker'] != group['speaker']:
            continue  # the render that is under way was asked for the old name, so nobody would finish this row
        matched.add(old_index)
        if (get_recovery_digest({**_get_script_inputs(old), 'speaker': group['speaker']})
                != get_recovery_digest(_get_script_inputs(group))
                or any(row.get(field) != old.get(field)
                       for field in ('instruct', 'spoken', *NARRATOR_GENERATION_FIELDS, CHUNK_POLICY_KEY))
                or row.get('chapter_origin', old['chapter_origin']) != old['chapter_origin']
                or row.get('source_entry_indices', old['source_entry_indices']) != old['source_entry_indices']):
            continue
        candidate = {**row, 'id': index, 'speaker': group['speaker']}
        if 'source_entry_indices' in candidate:
            candidate['source_entry_indices'] = group['source_entry_indices']
        if old.get('pause_after') != group.get('pause_after'):
            if row.get('pause_after') != old.get('pause_after'):
                continue
            candidate.pop('pause_after', None)
            if 'pause_after' in group:
                candidate['pause_after'] = group['pause_after']
        try:
            # The receipts of the line name the speaker that it had.
            if not _can_keep_row(manager, {**candidate, 'speaker': old['speaker']}, token):
                continue
        except (OSError, ValueError, TypeError, KeyError):
            continue
        retained[index] = old_index, fresh
        result[index] = candidate

    voices = manager.get_voice_config_for_update()
    old_voices = resolve_timeline_anchors(voices, rows)
    joined_cards, reached = {*joined, *joined.values()}, {}
    adapters, busy_folders = {}, set()

    def can_keep_audio(row, index, voices, old_row, old_index):
        proof = row.get('take_publication')
        renamed = row['speaker'] != old_row['speaker']
        if not renamed and (manager.get_chunk_voice_inputs(old_voices, old_row, old_index)
                            == manager.get_chunk_voice_inputs(voices, row, index)):
            return not proof or _matches_publication(manager, row, index, voices, proof)
        if not (renamed or _reads_card_of(joined_cards, old_row, old_index, old_voices)):
            return False
        if ((proof and not _matches_publication(manager, old_row, old_index, old_voices, proof))
                or _get_engine_request(manager, old_row, old_index, old_voices, adapters, busy_folders)
                != _get_engine_request(manager, row, index, voices, adapters, busy_folders)):
            return False
        reached[index] = not proof or _matches_publication(manager, row, index, voices, proof)
        return True

    # Losing a UID can move a timeline point to its fallback index. Resolve
    # again after each round of removals until the actual output is stable.
    while retained:
        proposed = resolve_timeline_anchors(voices if new_voices is None else new_voices, result)
        rejected = []
        for index, (old_index, _) in retained.items():
            try:
                if not can_keep_audio(result[index], index, proposed, rows[old_index], old_index):
                    rejected.append(index)
            except (AttributeError, ValueError, TypeError, KeyError):
                rejected.append(index)
        if not rejected:
            break
        for index in rejected:
            _, result[index] = retained.pop(index)
    for index, proof_is_valid in reached.items():
        if index not in retained:
            continue
        row = result[index]
        # The receipts name the speaker and the voice card. What a speech check heard is still true.
        for key in _SPEECH_CHECKS:
            if isinstance(row.get(key), dict) and 'input_digest' in row[key]:
                row[key] = {**row[key], 'input_digest': get_speech_verification_chunk_digest(row)}
        if not proof_is_valid:
            del row['take_publication']
    kept = {row['uid'] for row in result}
    losses = [
        {'line': i + 1, 'uid': row['uid'],
         'reason': 'verification_failed' if i in matched else 'no_unique_match'}
        for i, row in enumerate(rows) if row.get('pronunciation_rules') and row['uid'] not in kept
    ]
    if losses:
        logging.getLogger(__name__).warning(
            'Some pronunciation rules could not be verified for unchanged lines. '
            'Review their occurrences in the new script.')
    if not retained:
        return None, losses
    log_review_characters(review)
    get_retained_book_bytes(result)
    return result, losses


def _get_render_seeds(manager, row, index, voices, proof):
    """The effective seeds for the single and batch render commands."""
    speaker = row['speaker'] if proof['version'] >= 3 else manager._resolve_alias(row['speaker'], voices)
    batch_seed = manager._load_tts_config().get('batch_seed')
    batch_seed = -1 if batch_seed in (None, '') else int(batch_seed)
    seeds = []
    for choice in (None, batch_seed):
        resolved = manager.get_chunk_render_voice_config(
            voices, speaker, row, index, batch_seed=choice, finalize=proof['version'] >= 3)
        selected = resolved[get_render_speaker(speaker, voices, resolved)]
        seeds.append(manager._coerce_saved_seed(selected.get('seed')))
    return seeds


def _is_take_made_again_today(manager, row, index, voices, proof):
    """Without a reservation only a preset receipt proves both the voice and the seeds."""
    seed = proof.get('seed')
    return (seed is not None and NATIVE_TAKE_KINDS[proof['kind']] == 'custom'
            and _get_render_seeds(manager, row, index, voices, proof) == [seed, seed])


def _can_check_prior_audio(row):
    path = row.get('audio_path')
    return isinstance(path, str) and bool(path) and '..' not in Path(path).parts and not row.get('error')


def _get_adapter_folder(folder, deadline):
    """Resolve old IDs under publication admission without delaying a render for a busy list."""
    root = folder.parent
    if not root.is_dir():
        return folder
    manifest = root / 'manifest.json'
    try:
        with file_lock(manifest, timeout=max(0, deadline - time.monotonic())):
            if get_adapter_publication_recovery_command(root):
                raise ValueError('Adapter publication is incomplete')
            return Path(get_resolved_adapter_path_locked(str(folder)))
    except TimeoutError:
        # A present, directly named bundle can still supply its file hashes.
        # Never guess a historical name or read through an unfinished publication.
        if get_adapter_publication_recovery_command(root) or (not folder.is_dir() and (
                os.path.lexists(manifest) or os.path.lexists(root / ADAPTER_ID_ALIASES_FILE))):
            raise
        return folder


def _get_clone_reference(path, deadline):
    """Follow ordinary links, but respect the renderer's adapter bundle boundary."""
    family = next((parent for parent in path.parents if os.path.lexists(parent / ADAPTER_ID_ALIASES_FILE)
                   or get_adapter_publication_owner(parent)), None)
    if family is None and len(path.parents) > 1 and (path.parents[1] / 'manifest.json').is_file():
        family = path.parents[1]
    if family is None:
        return path
    parts = path.relative_to(family).parts
    if len(parts) < 2:
        raise ValueError('Invalid adapter reference')
    folder = _get_adapter_folder(family / parts[0], deadline)
    reference = folder.joinpath(*parts[1:])
    if reference.is_symlink() or not reference.resolve().is_relative_to(folder):
        raise ValueError('Invalid adapter reference')
    return reference


@lru_cache(maxsize=128)
def _get_voice_file_sha256(path, version):
    """Hash a shared voice file once per local version, even across many lines."""
    digest = get_file_sha256(path)
    if get_chunk_state_file_version(path) != version:
        raise ValueError('Voice changed during recovery')
    return digest


def _get_voice_file_identity(path, *, reference=False):
    resolved = path.resolve() if reference else path
    version = get_chunk_state_file_version(resolved)
    if version is None:
        return None, version  # A missing file may stay missing, appear or disappear.
    if reference and not 0 < version[2] <= MAX_AUDIO_BYTES:
        raise ValueError('Invalid clone reference size')
    return _get_voice_file_sha256(resolved, version), version


def _get_prior_done_digest(manager, row, index, voices, receipt, proof):
    """Return durable content evidence and the file versions for this check only."""
    inputs = get_chunk_voice_inputs(voices, row, index)
    assets = {}
    versions = []
    deadline = time.monotonic() + 0.25  # One wait budget for the whole ensemble.
    for name, voice in inputs.items():
        category = voice_category(voice)
        if category not in ('clone', 'lora'):
            continue
        asset = voice.get('ref_audio' if category == 'clone' else 'adapter_path')
        if asset in (None, ''):
            continue  # The voice inputs already record that the card names no file.
        path = Path(asset if Path(asset).is_absolute() else _resolve_asset_path(asset))
        if category == 'clone':
            reference = _get_clone_reference(path, deadline)
            assets[name], version = _get_voice_file_identity(reference, reference=True)
            versions.append((reference, version, True))
        else:
            folder = _get_adapter_folder(path, deadline)
            assets[name] = {}
            for filename in GENERATION_FILES:
                file = folder / filename
                assets[name][filename], version = _get_voice_file_identity(file)
                versions.append((file, version, False))
    # The receipt already has the recording hash. File numbers and dates
    # are useful during a read but can change on a copy or a remount.
    selected = {**receipt, 'source_version': None}
    seeds = _get_render_seeds(manager, row, index, voices, proof) if proof is not None else None
    digest = get_recovery_digest(dict(receipt=selected, voices=inputs, voice_files=assets, seeds=seeds))
    return digest, versions


def get_prior_done_evidence(manager, row, index, voices):
    """Identify the selected take and just the voices that speak this line."""
    if not _can_check_prior_audio(row):
        return None
    # Older books can keep regular recordings outside voicelines/.
    receipt = make_retained_take(manager.root_dir, row)
    if receipt is None:
        return None
    proof = validate_take_publication(row)
    digest, _ = _get_prior_done_digest(manager, row, index, voices, receipt, proof)
    return digest


def _get_interrupted_recording(manager, row, index, book_token):
    """Admit and decode the recording before comparing the current voice."""
    if not _can_check_prior_audio(row) or row.get('speech_verification_failure') is not None:
        return None
    speech = row.get('speech_verification')
    if isinstance(speech, dict) and speech.get('status') == 'corroborated_content_difference':
        return None
    try:
        prior = row.get('_prior_done')
        if '_prior_done' in row and not isinstance(prior, str):
            return None
        proof = validate_take_publication(row)
        if prior is None and proof is None:
            return None
        receipt = None
        if prior is not None:
            receipt = make_retained_take(manager.root_dir, row)
            if receipt is None:
                return None
            version = tuple(receipt['source_version'])
        else:
            version = get_chunk_state_file_version(manager.get_chunk_audio_path(row['audio_path']))
        # A new marker never overrides an existing publication refusal.
        if proof is not None:
            token = get_book_operation_token(manager.root_dir) if book_token is None else book_token
            if not token or not _can_keep_row(manager, row, token):
                return None
        full_path = manager.get_existing_chunk_audio_path(row)
        if full_path is None:
            return None
        validate_generated_audio(full_path, f'interrupted chunk {index}')
        return (receipt, proof, version)
    except (OSError, ValueError, TypeError, KeyError, GeneratedAudioError, RecursionError):
        return None


def get_interrupted_chunk_status(manager, chunks, index, *, voices=None, recording=_UNCHECKED_RECORDING):
    """Restore only a proven recording whose voice still matches this line."""
    if not (0 <= index < len(chunks)):
        return 'pending'
    row = chunks[index]
    if not isinstance(row, dict) or row.get('status') != 'generating':
        return row.get('status') if isinstance(row, dict) else 'pending'
    try:
        if recording is _UNCHECKED_RECORDING:
            recording = _get_interrupted_recording(manager, row, index, book_token=None)
        if recording is None:
            return 'pending'
        if voices is None:
            voices = resolve_timeline_anchors(manager.get_voice_config_for_update(), chunks)
        versions = _get_matching_recording_versions(manager, row, index, voices, recording)
        return 'done' if versions is not None else 'pending'
    except (OSError, ValueError, TypeError, KeyError, GeneratedAudioError, RecursionError):
        return 'pending'


def _get_matching_recording_versions(manager, row, index, voices, recording):
    """Return the files to recheck at commit, or None when the take is stale."""
    receipt, proof, version = recording
    prior = row.get('_prior_done')
    versions = []
    if prior is not None:
        digest, versions = _get_prior_done_digest(manager, row, index, voices, receipt, proof)
        if digest != prior:
            return None
    if proof is not None:
        if not _matches_publication(manager, row, index, voices, proof, sign_readings=(True,)):
            return None
        # A matching reservation binds voice files and both render seeds at
        # the start of this attempt. Older rows have only the original receipt.
        if prior is None and not _is_take_made_again_today(manager, row, index, voices, proof):
            return None
    path = Path(manager.root_dir) / row['audio_path']
    if get_chunk_state_file_version(path) != version:
        return None
    versions.append((path, version, False))
    return versions


class _InterruptedStatuses(dict):
    """The decisions and their decoded evidence, kept only until the status write."""

    def __init__(self, manager, lines, positions):
        super().__init__(dict.fromkeys(lines, 'pending'))
        self.manager = manager
        self.positions = positions
        self.checked = {}

    def ensure_current(self, index=None):
        """Veto a stale snapshot or journal write without decoding any audio again."""
        candidates = self.checked if index is None else [index]
        indices = [i for i in candidates if self[i] == 'done']
        if not indices:
            return
        paths = [self.manager.voice_config_path]
        if any(self.checked[i][0].get('take_publication') is not None for i in indices):
            paths.append(self.manager.config_path)
        # If a card or setting changes during the scan, check once more so
        # unaffected lines keep their takes. Never commit an unstable read.
        try:
            for _ in range(2):
                before = [get_chunk_state_file_version(path) for path in paths]
                stale = self._get_stale_indices(indices)
                if before == [get_chunk_state_file_version(path) for path in paths]:
                    break
            else:
                stale = indices
        except _RECOVERY_ERRORS:
            stale = indices
        if stale:
            raise ChunkStatusJournal.RecoveryChanged(stale)

    def _get_stale_indices(self, indices):
        voices = resolve_timeline_anchors(self.manager.get_voice_config_for_update(), uid_index=self.positions)
        stale = []
        observed = {}
        for i in indices:
            row, recording = self.checked[i]
            try:
                versions = _get_matching_recording_versions(self.manager, row, i, voices, recording)
                if versions is None:
                    stale.append(i)
                else:
                    observed[i] = versions
            except _RECOVERY_ERRORS:
                stale.append(i)
        # A later line can wait for a manifest or hash a large file. Check
        # earlier reads after all that work, without another lock or decode.
        for i, versions in observed.items():
            try:
                if any(get_chunk_state_file_version(path.resolve() if follow else path) != version
                       for path, version, follow in versions):
                    stale.append(i)
            except _RECOVERY_ERRORS:
                stale.append(i)
        return stale


def get_interrupted_chunk_statuses(manager, chunks, *, only_index=None, uid_index=None):
    """-> {index: 'done' or 'pending'} for every line that a stopped render left 'generating'.

    The proof is optional: whatever goes wrong while it is checked, the line is
    'pending', and the caller (the start of the app) goes on."""
    lines = [only_index] if only_index is not None else [
        i for i, row in enumerate(chunks) if isinstance(row, dict) and row.get('status') == 'generating']
    statuses = _InterruptedStatuses(manager, lines, uid_index)
    lines = [index for index in lines if chunks[index].get('audio_path')
             and (isinstance(chunks[index].get('_prior_done'), str)
                  or chunks[index].get('take_publication') is not None)]
    if not lines:
        return statuses
    try:
        book_token = get_book_operation_token(manager.root_dir)
        # Finish the long reads before checking any line against the live voice
        # configuration. The last decode can overlap an edit to the first voice.
        recordings = [_get_interrupted_recording(manager, chunks[index], index, book_token) for index in lines]
        if uid_index is None:
            statuses.positions = build_uid_index(chunks)
        voices = resolve_timeline_anchors(manager.get_voice_config_for_update(), uid_index=statuses.positions)
        for index, recording in zip(lines, recordings, strict=True):
            statuses[index] = get_interrupted_chunk_status(
                manager, chunks, index, voices=voices, recording=recording)
            if statuses[index] == 'done':
                statuses.checked[index] = (chunks[index].copy(), recording)
    except _RECOVERY_ERRORS as error:
        if only_index is not None:
            raise  # The locked worker has its own fallback for unreadable evidence.
        logging.getLogger(__name__).warning(
            'Interrupted lines could not be compared with their recordings (%s); they are pending again.',
            type(error).__name__)
        statuses.update(dict.fromkeys(lines, 'pending'))
    return statuses

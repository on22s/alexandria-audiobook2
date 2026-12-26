"""Plan an active script's Editor snapshot under the publisher's book and file locks."""
from collections import Counter
from dataclasses import asdict
import logging
from pathlib import Path

from audio_take_history import MAX_AUDIO_BYTES, _open_regular
from audio_validation import GeneratedAudioError, validate_generated_audio
from book_state_transaction import get_book_operation_token
from literal_policy import CHUNK_POLICY_KEY
from lora_evidence import get_tts_model_settings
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
from take_retention import get_retained_book_bytes
from timeline_anchors import resolve_timeline_anchors
from tts import (get_chunk_render_voice_selection, get_render_speaker, get_voice_config_key, get_voice_render_identity,
                 is_voice_config_present, iter_dispatch_voice_names, resolve_flat_ensemble_members, voice_category)

_SPEECH_CHECKS = ('speech_verification', 'speech_verification_failure', 'speech_verification_recheck')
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


def _get_joined_card_keys(joined, old_voices):
    """Resolve both ends of a join for the old dispatch walk, including exact links."""
    joined_cards = set()
    for name in {*joined, *joined.values()}:
        try:
            joined_cards.add(get_voice_config_key(name, old_voices))
        except AttributeError:  # A malformed voice is handled by the per-row retention check.
            joined_cards.add(name)
    return joined_cards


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


def get_publication_plan(manager, rows, before, after, token, new_voices, *, speaker_mapping=None,
                         stage_review_voices=None):
    """Keep entire journal-applied rows only for unique unchanged groups.

    The caller has verified the prior script's binding to this token and source.
    Count occurrences independently in all three inputs. A missing or edited
    Editor row must never make a duplicate in the script look unique.
    `speaker_mapping` holds the names that a review joined, Al -> Alice. A line
    that a join reaches is Al's own line, or its way to a voice passes the card
    of Al or Alice, or its speaker now finds the voice under another spelling. It
    keeps its audio only if the engine would be asked for the same as before.
    Every other line must have the voice inputs that it had.
    The new script is cut the way the saved rows were, so an unchanged line
    keeps its audio when it was cut before #2491 or #3768.
    For an active review, the publisher stages the voice companion against
    the proposed rows and returns the cards to check before committing it.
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

    # A saved change follows its line through moves. A line that could not
    # be matched has already lost its UID, so its fallback index applies.
    if stage_review_voices is not None:
        new_voices = stage_review_voices(result)
    voices = manager.get_voice_config_for_update()
    old_voices = resolve_timeline_anchors(voices, rows)
    joined_cards = _get_joined_card_keys(joined, old_voices)
    reached = {}
    adapters, busy_folders = {}, set()

    def can_keep_audio(row, index, voices, old_row, old_index):
        proof = row.get('take_publication')
        renamed = row['speaker'] != old_row['speaker']
        if not renamed and (manager.get_chunk_voice_inputs(old_voices, old_row, old_index)
                            == manager.get_chunk_voice_inputs(voices, row, index)):
            return not proof or _matches_publication(manager, row, index, voices, proof)
        # A join can also give an untouched speaker the same card under the exact name.
        if not joined or not (renamed or _reads_card_of(joined_cards, old_row, old_index, old_voices)
                              or get_voice_config_key(old_row['speaker'], old_voices) != get_voice_config_key(row['speaker'], voices)):
            return False
        if ((proof and not _matches_publication(manager, old_row, old_index, old_voices, proof))
                or _get_engine_request(manager, old_row, old_index, old_voices, adapters, busy_folders)
                != _get_engine_request(manager, row, index, voices, adapters, busy_folders)):
            return False
        reached[index] = not proof or _matches_publication(manager, row, index, voices, proof)
        return True

    # Losing a UID can move a timeline point to its fallback index. Resolve
    # again after each round of removals until the actual output is stable.
    proposed = resolve_timeline_anchors(voices if new_voices is None else new_voices, result)
    while retained:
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
        previous_voices = proposed
        proposed = resolve_timeline_anchors(voices if new_voices is None else new_voices, result)
        if joined and stage_review_voices is not None and proposed != previous_voices:
            # Only reconsider a change the joined voice still reads. A broken
            # card already set aside must not take over again as its UID goes.
            changed = {key for key, card in proposed.items() if isinstance(card, dict)
                       and card.get('version_timeline') != previous_voices[key].get('version_timeline')}
            targets = set(joined.values())
            for i, row in enumerate(result):
                if not changed or row['speaker'] not in targets:
                    continue
                try:
                    if not _reads_card_of(changed, row, i, previous_voices):
                        continue
                except (AttributeError, TypeError, ValueError):
                    continue  # A malformed entry is handled by its own take check.
                new_voices = stage_review_voices(result)
                proposed = resolve_timeline_anchors(voices if new_voices is None else new_voices, result)
                break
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


def _is_take_made_again_today(manager, row, index, voices, proof):
    """True if both "Gen" and "Render" would use the seed of this take today.

    The proof names the seed that made the take, not the one that is set now. It
    knows a reference clip or an adapter only by its path, because their digest
    needs the loaded engine. A replaced file would go unseen, so such a line is
    never sure (#3942).
    """
    if NATIVE_TAKE_KINDS[proof['kind']] != 'custom' or proof.get('seed') is None:
        return False
    speaker = row['speaker'] if proof['version'] >= 3 else manager._resolve_alias(row['speaker'], voices)
    batch_seed = manager._load_tts_config().get('batch_seed')
    batch_seed = -1 if batch_seed in (None, '') else int(batch_seed)
    for choice in (None, batch_seed):
        resolved = manager.get_chunk_render_voice_config(
            voices, speaker, row, index, batch_seed=choice, finalize=proof['version'] >= 3)
        selected = resolved[get_render_speaker(speaker, voices, resolved)]
        if manager._coerce_saved_seed(selected.get('seed')) != proof['seed']:
            return False
    return True


def get_interrupted_chunk_status(manager, chunks, index, *, voices=None, book_token=None):
    """-> 'done' if a generating chunk still has proven intact audio, else 'pending'.

    Reuses the existing publication proof and generated-audio validators
    (Rule 15). When the prior recording is missing, empty, truncated, corrupt,
    or cannot be proven to be the take that a render would make again today,
    this fails closed to 'pending'.
    """
    if not (0 <= index < len(chunks)):
        return 'pending'
    row = chunks[index]
    if not isinstance(row, dict) or row.get('status') != 'generating':
        return row.get('status') if isinstance(row, dict) else 'pending'
    if row.get('error') or row.get('speech_verification_failure') is not None:
        return 'pending'
    speech = row.get('speech_verification')
    if isinstance(speech, dict) and speech.get('status') == 'corroborated_content_difference':
        return 'pending'
    if not isinstance(row.get('audio_path'), str) or not row['audio_path']:
        return 'pending'
    if row.get('take_publication') is None:
        return 'pending'
    try:
        proof = validate_take_publication(row)
        if proof is None:
            return 'pending'
        token = get_book_operation_token(manager.root_dir) if book_token is None else book_token
        if not token or not _can_keep_row(manager, row, token):
            return 'pending'
        resolved_voices = (
            resolve_timeline_anchors(manager.get_voice_config_for_update(), chunks)
            if voices is None else voices
        )
        # A render would say today's words, so only a take with those words is made again.
        if (not _matches_publication(manager, row, index, resolved_voices, proof, sign_readings=(True,))
                or not _is_take_made_again_today(manager, row, index, resolved_voices, proof)):
            return 'pending'
        full_path = manager.get_existing_chunk_audio_path(row)
        if full_path is None:
            return 'pending'
        validate_generated_audio(full_path, f'interrupted chunk {index}')
    except (OSError, ValueError, TypeError, KeyError, GeneratedAudioError):
        return 'pending'
    return 'done'


def get_interrupted_chunk_statuses(manager, chunks):
    """-> {index: 'done' or 'pending'} for every line that a stopped render left 'generating'.

    The proof is optional: whatever goes wrong while it is checked, the line is
    'pending', and the caller (the start of the app) goes on."""
    lines = [index for index, row in enumerate(chunks)
             if isinstance(row, dict) and row.get('status') == 'generating']
    statuses = dict.fromkeys(lines, 'pending')
    if not any(chunks[index].get('audio_path') and chunks[index].get('take_publication') is not None
               for index in lines):
        return statuses
    try:
        book_token = get_book_operation_token(manager.root_dir)
        voices = resolve_timeline_anchors(manager.get_voice_config_for_update(), chunks)
        for index in lines:
            statuses[index] = get_interrupted_chunk_status(
                manager, chunks, index, voices=voices, book_token=book_token)
    except (ArithmeticError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError) as error:
        logging.getLogger(__name__).warning(
            'Interrupted lines could not be compared with their recordings (%s); they are pending again.',
            type(error).__name__)
        return dict.fromkeys(lines, 'pending')
    return statuses

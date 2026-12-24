"""Plan an active script's Editor snapshot under the publisher's book and file locks."""
from collections import Counter
from dataclasses import asdict
import logging
import math
from pathlib import Path

from audio_take_history import MAX_AUDIO_BYTES, _open_regular
from literal_policy import CHUNK_POLICY_KEY
from lora_evidence import get_tts_model_settings
from project import (NARRATOR_GENERATION_FIELDS, _new_chunk_uid, get_chunk_generation_inputs,
                     get_occurrence_speech_projection, get_saved_chunk_layouts, group_into_chunks,
                     log_review_characters)
from pronunciation import validate_occurrence_pronunciation_rules
from replaced_voice_lines import get_chunk_voice_sound
from speech_text import get_prelexicon_speech_normalization
from speech_verification_receipt import get_speech_verification_chunk_digest
from synthesis_recovery_identity import get_recovery_digest
from synthesis_render import get_synthesis_window_plan
from take_publication import (NATIVE_TAKE_KINDS, get_legacy_v3_voice_digest, get_receipt_voice_digest,
                              validate_published_take_audio)
from take_retention import get_retained_book_bytes
from timeline_anchors import resolve_timeline_anchors
from tts import (get_chunk_render_voice_selection, get_render_speaker, get_voice_config_key,
                 resolve_flat_ensemble_members, voice_category)

_TEXT_VOICE_FIELDS = (
    'type', 'voice', 'ref_audio', 'ref_text', 'description',
    'adapter_id', 'adapter_path', 'adapter_generation_sha256',
    'character_style', 'default_style', 'alias_of',
)
_SPEECH_VERIFICATION_KEYS = (
    'speech_verification', 'speech_verification_failure', 'speech_verification_recheck',
)


def _matches_publication_speech(manager, row, index, voices, proof, category):
    settings = get_tts_model_settings(manager._read_config())
    deps = proof['dependencies']
    if get_recovery_digest(settings) != deps['model_sha256']:
        return False
    preparation = get_occurrence_speech_projection(row, index, voices, settings)
    preparation.pop('context')
    policy = settings.get('synthesis_windows')
    plan = get_synthesis_window_plan(preparation['text'], policy, ['local.' + category])
    return (plan is not None and plan.text_sha256 == proof['speech_sha256']
            and get_recovery_digest(preparation) == deps['pronunciation_sha256']
            and get_recovery_digest(dict(plan=asdict(plan), policy=policy)) == deps['recipe_sha256'])


def _matches_publication(manager, row, index, voices, proof):
    """Check stored evidence without loading an engine or issuing a new proof."""
    deps = proof['dependencies']
    synthesis = row.get('synthesis_receipt')
    if (get_recovery_digest(get_chunk_generation_inputs(row)) != deps['inputs_sha256']
            or not isinstance(synthesis, dict)
            or synthesis.get('audio_revision') != proof['audio_revision']
            or get_recovery_digest(synthesis) != proof['synthesis_sha256']
            or synthesis['recovery']['serving_sha256'] != deps['serving_sha256']):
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
    return _matches_publication_speech(manager, row, index, voices, proof, category)


def _can_keep_row(manager, row, token, *, saved_row=None):
    digest_row = row if saved_row is None else saved_row
    for key in ('_retained_take', 'take_publication', *_SPEECH_VERIFICATION_KEYS):
        receipt = row.get(key)
        if isinstance(receipt, dict):
            if receipt.get('book_token', token) != token or receipt.get('uid', row['uid']) != row['uid']:
                return False
            if 'input_digest' in receipt and receipt['input_digest'] != get_speech_verification_chunk_digest(digest_row):
                return False
    if row.get('pronunciation_rules') is not None:
        prepared = get_prelexicon_speech_normalization(row['text'])['text']
        validate_occurrence_pronunciation_rules(row['pronunciation_rules'], row['uid'], row['text'], prepared)
    proof = row.get('take_publication')
    if row.get('audio_path') or row.get('status') == 'done' or proof:
        path = Path(manager.root_dir) / row['audio_path']
        if proof:
            validate_published_take_audio(manager.root_dir, path, proof['audio'])
        else:
            stream, _ = _open_regular(path, Path(manager.root_dir).resolve(), MAX_AUDIO_BYTES)
            stream.close()
    return True


def _resolve_speaker_mapping(speaker_mapping):
    """Flatten chains (A->B, B->C) to their final root and drop cyclic entries."""
    if not isinstance(speaker_mapping, dict):
        return {}
    clean = {
        variant: target for variant, target in speaker_mapping.items()
        if isinstance(variant, str) and isinstance(target, str) and variant != target
    }
    resolved = {}
    for variant in clean:
        current = variant
        seen = set()
        while current in clean:
            if current in seen:
                current = None
                break
            seen.add(current)
            current = clean[current]
        if current is not None and current != variant:
            resolved[variant] = current
    return resolved


def _require_valid_voice_card(card):
    if not isinstance(card, dict):
        raise ValueError('Damaged voice card')
    for field, expected in (('versions', dict), ('style_timeline', list), ('version_timeline', list)):
        value = card.get(field)
        if value is not None and not isinstance(value, expected):
            raise ValueError(f'Damaged {field} on voice card')
    for field in _TEXT_VOICE_FIELDS:
        value = card.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f'Damaged {field} on voice card')
    seed = card.get('seed')
    if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, (int, float, str))
            or (isinstance(seed, float) and not math.isfinite(seed))):
        raise ValueError('Damaged seed on voice card')


def _require_valid_line_voice(voices, speaker, row, index):
    if not isinstance(voices, dict):
        raise ValueError('Damaged voice configuration')
    raw_key = get_voice_config_key(speaker, voices)
    if raw_key in voices:
        _require_valid_voice_card(voices[raw_key])
    resolved_speaker, effective, _ = get_chunk_render_voice_selection(voices, speaker, row, index)
    if resolved_speaker in voices:
        _require_valid_voice_card(voices[resolved_speaker])
    card = effective.get(resolved_speaker)
    if card is not None:
        _require_valid_voice_card(card)
        if voice_category(card) == 'ensemble':
            for member in resolve_flat_ensemble_members(effective, card):
                member_card = effective.get(member)
                _require_valid_voice_card(member_card)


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
    When `speaker_mapping` is provided by a review merge, a renamed line may
    match its unique pre-merge speaker through that map if and only if its
    text, settings, and rendered voice sound are unchanged.
    The new script is cut the way the saved rows were, so an unchanged line
    keeps its audio when it was cut before #2491 or #3768.
    """
    layout, previous = _get_saved_layout(before, rows)
    review = []
    groups = group_into_chunks(after, include_source_indices=True, review_sink=review, **layout)
    prev_counts, row_counts, group_counts = (Counter(map(_key, items)) for items in (previous, rows, groups))
    originals = {_key(group): group for group in previous}
    saved = {_key(row): (index, row) for index, row in enumerate(rows)}
    resolved_map = _resolve_speaker_mapping(speaker_mapping)
    sources_by_target = {}
    for variant, target in resolved_map.items():
        sources_by_target.setdefault(target, set()).add(variant)

    result, retained = [], {}
    matched = set()
    for index, group in enumerate(groups):
        fresh = {**group, 'id': index, 'uid': _new_chunk_uid(), 'status': 'pending', 'audio_path': None}
        fresh.pop('source_entry_indices')
        result.append(fresh)
        g_speaker, g_text = _key(group)
        if group_counts[(g_speaker, g_text)] != 1:
            continue
        source_speakers = (g_speaker, *sources_by_target.get(g_speaker, ()))
        prev_matches = [sp for sp in source_speakers if prev_counts[(sp, g_text)]]
        row_matches = [sp for sp in source_speakers if row_counts[(sp, g_text)]]
        if (len(prev_matches) != 1 or len(row_matches) != 1
                or prev_matches[0] != row_matches[0]):
            continue
        old_speaker = prev_matches[0]
        old_key = (old_speaker, g_text)
        if prev_counts[old_key] != 1 or row_counts[old_key] != 1:
            continue
        target_speakers = {old_speaker, resolved_map[old_speaker]} if old_speaker in resolved_map else {old_speaker}
        if sum(group_counts[(sp, g_text)] for sp in target_speakers) != 1:
            continue
        old = originals[old_key]
        old_index, row = saved[old_key]
        matched.add(old_index)
        renamed = old_speaker != g_speaker
        old_inputs = _get_script_inputs(old)
        if renamed:
            old_inputs = {**old_inputs, 'speaker': g_speaker}
        if (get_recovery_digest(old_inputs) != get_recovery_digest(_get_script_inputs(group))
                or any(row.get(field) != old.get(field)
                       for field in ('instruct', 'spoken', *NARRATOR_GENERATION_FIELDS, CHUNK_POLICY_KEY))
                or row.get('chapter_origin', old['chapter_origin']) != old['chapter_origin']
                or row.get('source_entry_indices', old['source_entry_indices']) != old['source_entry_indices']):
            continue
        candidate = {**row, 'id': index, 'speaker': g_speaker}
        if 'source_entry_indices' in candidate:
            candidate['source_entry_indices'] = group['source_entry_indices']
        if old.get('pause_after') != group.get('pause_after'):
            if row.get('pause_after') != old.get('pause_after'):
                continue
            candidate.pop('pause_after', None)
            if 'pause_after' in group:
                candidate['pause_after'] = group['pause_after']
        try:
            if not _can_keep_row(manager, candidate, token, saved_row=row if renamed else None):
                continue
        except (OSError, ValueError, TypeError, KeyError):
            continue
        retained[index] = old_index, fresh, renamed
        result[index] = candidate

    voices = manager.get_voice_config_for_update()
    old_voices = resolve_timeline_anchors(voices, rows)
    adapters, busy_folders = {}, set()
    # Losing a UID can move a timeline point to its fallback index. Resolve
    # again after each round of removals until the actual output is stable.
    while retained:
        proposed = resolve_timeline_anchors(voices if new_voices is None else new_voices, result)
        rejected = []
        model_settings = None
        for index, (old_index, _, renamed) in retained.items():
            row = result[index]
            old_row = rows[old_index]
            try:
                _require_valid_line_voice(old_voices, old_row.get('speaker'), old_row, old_index)
                _require_valid_line_voice(proposed, row.get('speaker'), row, index)
                old_sound = get_chunk_voice_sound(
                    manager.get_chunk_voice_inputs(old_voices, old_row, old_index),
                    adapters=adapters, busy_folders=busy_folders)
                new_sound = get_chunk_voice_sound(
                    manager.get_chunk_voice_inputs(proposed, row, index),
                    adapters=adapters, busy_folders=busy_folders)
                if old_sound != new_sound:
                    rejected.append(index)
                    continue
                proof = row.get('take_publication')
                if not renamed:
                    if proof and not _matches_publication(manager, row, index, proposed, proof):
                        rejected.append(index)
                else:
                    if proof:
                        category = NATIVE_TAKE_KINDS[proof['kind']]
                        if (not _matches_publication(manager, old_row, old_index, old_voices, proof)
                                or not _matches_publication_speech(manager, row, index, proposed, proof, category)):
                            rejected.append(index)
                    elif row.get('pronunciation_rules'):
                        if model_settings is None:
                            model_settings = get_tts_model_settings(manager._read_config())
                        old_prep = get_occurrence_speech_projection(old_row, old_index, old_voices, model_settings)
                        new_prep = get_occurrence_speech_projection(row, index, proposed, model_settings)
                        old_prep.pop('context')
                        new_prep.pop('context')
                        if old_prep != new_prep:
                            rejected.append(index)
            except (ValueError, TypeError, KeyError):
                rejected.append(index)
        if not rejected:
            break
        for index in rejected:
            _, result[index], _ = retained.pop(index)

    for index, (_, _, renamed) in retained.items():
        if renamed:
            row = result[index]
            row.pop('take_publication', None)
            for key in _SPEECH_VERIFICATION_KEYS:
                receipt = row.get(key)
                if isinstance(receipt, dict) and 'input_digest' in receipt:
                    row.pop(key, None)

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

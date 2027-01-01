"""Plan an active script's Editor snapshot under the publisher's book and file locks."""
from collections import Counter
from contextvars import Context
from dataclasses import asdict
from functools import lru_cache
from itertools import pairwise
import logging
import os
from pathlib import Path
import stat
import sys
import time

from adapter_publication import (CHECKPOINT_SWAP_JOURNAL, CLI_PUBLICATION_JOURNAL, NAMING_PUBLICATION_JOURNAL,
                                 get_adapter_checkpoint_generation_journal, get_adapter_publication_recovery_command)
from audio_take_history import MAX_AUDIO_BYTES, _open_regular
from audio_validation import GeneratedAudioError, validate_generated_audio
from book_state_transaction import get_book_operation_token
from chunk_status_journal import ChunkStatusJournal, get_chunk_state_file_version
from config_settings import load_app_config
from link_check import is_link_or_junction
from literal_policy import CHUNK_POLICY_KEY
from lora_evidence import (GENERATION_FILES, get_adapter_generation_sha256_from_hashes,
                           get_file_sha256, get_tts_model_settings)
from project import (NARRATOR_GENERATION_FIELDS, _new_chunk_uid, get_chunk_generation_inputs,
                     get_occurrence_speech_projection, get_saved_chunk_layouts, group_into_chunks,
                     log_review_characters)
from pronunciation import (OccurrenceAnchorConflict, get_pronunciation_path,
                           validate_occurrence_pronunciation_rules)
from replaced_voice_lines import get_chunk_voice_sound
from speaker_identity import get_joined_names
from speech_numbers import get_book_date_order
from speech_text import SAVED_SPEECH_READINGS, get_prelexicon_speech_normalization
from speech_verification_receipt import get_speech_verification_chunk_digest
from synthesis_recovery_identity import get_recovery_digest
from synthesis_render import get_synthesis_window_plan
from take_publication import (NATIVE_TAKE_KINDS, get_legacy_v3_voice_digest, get_receipt_voice_digest,
                              validate_published_take_audio, validate_take_publication)
from take_retention import get_retained_book_bytes, make_retained_take
from timeline_anchors import (TIMELINE_KEYS, build_uid_index, get_style_timeline_index, resolve_timeline_anchors,
                              resolve_timeline_index)
from tts import (_resolve_asset_path, get_chunk_render_voice_selection, get_chunk_seed,
                 get_render_speaker, get_reproducible_voice_config, get_seeded_batch_voice_config,
                 get_voice_config_key, get_voice_render_identity, is_voice_config_present,
                 iter_dispatch_voice_names, resolve_flat_ensemble_members, voice_category)
from utils import file_lock, get_file_cache_token, is_file_cache_token_trusted
from voice_manifest import ADAPTER_ID_ALIASES_FILE, get_resolved_adapter_path_locked

_SPEECH_CHECKS = ('speech_verification', 'speech_verification_failure', 'speech_verification_recheck')
_UNCHECKED_RECORDING = object()
_RECOVERY_ERRORS = (ArithmeticError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError)
# Between #3831 and #4343 a take could say "heart" and still end a Japanese quotation with a period.
_SIGN_READINGS = (True, *SAVED_SPEECH_READINGS)


def _matches_published_synthesis(row, proof):
    """Check the saved line and synthesis independently of today's render settings."""
    deps = proof['dependencies']
    synthesis = row.get('synthesis_receipt')
    return (get_recovery_digest(get_chunk_generation_inputs(row)) == deps['inputs_sha256']
            and isinstance(synthesis, dict)
            and synthesis.get('audio_revision') == proof['audio_revision']
            and get_recovery_digest(synthesis) == proof['synthesis_sha256']
            and synthesis['recovery']['serving_sha256'] == deps['serving_sha256'])


def _matches_publication(manager, row, index, voices, proof, sign_readings=_SIGN_READINGS):
    """Check stored evidence without loading an engine or issuing a new proof."""
    if not _matches_published_synthesis(row, proof):
        return False
    deps = proof['dependencies']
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
        if get_recovery_digest(preparation) != deps['pronunciation_sha256']:
            continue
        plan = get_synthesis_window_plan(preparation['text'], policy, ['local.' + category])
        if (plan is not None and plan.text_sha256 == proof['speech_sha256']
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
        # The rules of an older take are on the words of its time.
        for reading in _SIGN_READINGS if row.get('audio_path') else (True,):
            try:
                validate_occurrence_pronunciation_rules(
                    *inputs, get_prelexicon_speech_normalization(row['text'], reading)['text'])
                break
            except OccurrenceAnchorConflict as error:
                conflict = error
        else:
            raise conflict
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


def _get_local_matches(matched, old_keys, new_keys):
    """`matched`, and each repeated line that both scripts have once between the same two matched lines (#4647).

    If two speakers say the same words there, a review that corrects speakers can swap them, so neither line is matched."""
    found = dict(matched)
    ends = [(-1, -1), *sorted(matched.items()), (len(old_keys), len(new_keys))]
    for (old_start, new_start), (old_end, new_end) in pairwise(ends):
        if old_end - old_start == 1:
            continue
        old, new = old_keys[old_start + 1:old_end], new_keys[new_start + 1:new_end]
        old_count, new_count = (Counter(key[-1] for key in keys) for keys in (old, new))  # the texts
        places = {key: index for index, key in enumerate(new, new_start + 1)}
        for index, key in enumerate(old, old_start + 1):
            if old_count[key[-1]] == new_count[key[-1]] == 1 and key in places:
                found[index] = places[key]
    return found


def _get_new_places(count, matched, end):
    """The index in the new script of every saved row. An unmatched one counts on from the row before it."""
    places, place = [], 0
    for index in range(count):
        place = matched.get(index, place)
        places.append(place)
        place += 1
    for index in reversed(range(count)):  # but it never passes the next row that is still there
        end = matched.get(index, end)
        places[index] = min(places[index], end)
    return places


def _get_followed_changes(voices, rows, result, matched):
    """-> `voices` in which each voice change is still at the line where it was, also when that line loses its UID.

    At an old index a change can hide another one of the same card, such as the start of a group (#4230).
    The only change of a card can hide nothing, so its recorded index applies as before."""
    old_index, new_index = build_uid_index(rows), build_uid_index(result)
    places = _get_new_places(len(rows), matched, len(result))
    followed = {}
    for name, card in voices.items():
        for key in TIMELINE_KEYS if isinstance(card, dict) else ():
            points = card.get(key)
            if not isinstance(points, list) or len(points) < 2:
                continue
            try:
                ordered = sorted(((resolve_timeline_index(point, old_index), point) for point in points),
                                 key=lambda item: item[0])
                moved = []
                for index, point in ordered:
                    if index < len(rows):
                        place = places[index]
                        uid = point.get('from_uid')
                        lost_uid = isinstance(uid, str) and uid in old_index and uid not in new_index
                        if (resolve_timeline_index(point, new_index) != place or lost_uid) and place < len(result):
                            point = {**point, 'from_uid': result[place]['uid']}
                        if get_style_timeline_index(point) != place:  # a line that is kept so far can still lose its UID
                            point = {**point, 'from_index': place}
                    moved.append(point)
            except (AttributeError, TypeError, ValueError):  # generation reports a damaged change
                continue
            if moved != [point for _, point in ordered]:
                followed[name] = {**followed.get(name, card), key: moved}
    return {**voices, **followed}


def _get_rebound_change_uids(voices, replaced_uids):
    """-> `voices` with UIDs lost when retained rows were rejected rebound to their fresh UIDs."""
    rebound = {}
    for name, card in voices.items():
        for key in TIMELINE_KEYS if isinstance(card, dict) else ():
            points = card.get(key)
            if not isinstance(points, list) or len(points) < 2:
                continue
            rebound[name] = {**rebound.get(name, card), key: [
                {**point, 'from_uid': replaced_uids[point['from_uid']]}
                if isinstance(point, dict) and isinstance(point.get('from_uid'), str) and point['from_uid'] in replaced_uids
                else point
                for point in points
            ]}
    return {**voices, **rebound}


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
    Every other line must have the voice inputs that it had. An old receipt
    also covers where the changes of a card stand. If a review moves or rebinds
    one, the line keeps its audio and loses the receipt, like a line that a join
    reaches.
    The new script is cut the way the saved rows were, so an unchanged line
    keeps its audio when it was cut before #2491 or #3768.
    For an active review, the publisher stages the voice companion against
    the proposed rows and returns the cards to check before committing it.
    It joins the cards that `follow` returns for the saved ones.
    """
    layout, previous = _get_saved_layout(before, rows)
    review = []
    groups = group_into_chunks(after, include_source_indices=True, review_sink=review, **layout)
    joined = get_joined_names(speaker_mapping or {})

    def get_joined_key(row):
        speaker, text = _key(row)
        return joined.get(speaker, speaker), text

    # First every line as it is, then the lines that a join gave another name.
    text_speakers = [{} for _ in range(3)]
    for mapping_dict, items in zip(text_speakers, (previous, rows, groups), strict=True):
        for item in items:
            speaker, text = get_joined_key(item)
            mapping_dict.setdefault(text, set()).add(speaker)
    matches = [([Counter(map(get_key, items)) for items in (previous, rows, groups)],
                {get_key(group): group for group in previous},
                {get_key(row): (index, row) for index, row in enumerate(rows)})
               for get_key in (_key, get_joined_key)]
    previous_indices = {id(group): idx for idx, group in enumerate(previous)}
    result, retained = [], {}
    matched, prev_matched, deferred_repeated = {}, {}, {}

    def try_retain(index, group, old, old_index, row, fresh):
        if (get_recovery_digest({**_get_script_inputs(old), 'speaker': group['speaker']})
                != get_recovery_digest(_get_script_inputs(group))
                or any(row.get(field) != old.get(field)
                       for field in ('instruct', 'spoken', *NARRATOR_GENERATION_FIELDS, CHUNK_POLICY_KEY))
                or row.get('chapter_origin', old['chapter_origin']) != old['chapter_origin']
                or row.get('source_entry_indices', old['source_entry_indices']) != old['source_entry_indices']):
            return
        candidate = {**row, 'id': index, 'speaker': group['speaker']}
        if 'source_entry_indices' in candidate:
            candidate['source_entry_indices'] = group['source_entry_indices']
        if old.get('pause_after') != group.get('pause_after'):
            if row.get('pause_after') != old.get('pause_after'):
                return
            candidate.pop('pause_after', None)
            if 'pause_after' in group:
                candidate['pause_after'] = group['pause_after']
        try:
            # The receipts of the line name the speaker that it had.
            if not _can_keep_row(manager, {**candidate, 'speaker': old['speaker']}, token):
                return
        except (OSError, ValueError, TypeError, KeyError):
            return
        retained[index] = old_index, fresh
        result[index] = candidate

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
        prev_index = previous_indices[id(old)]
        if any(len(speakers.get(key[-1], ())) > 1 for speakers in text_speakers):
            # Repeated text across distinct speakers can trade speakers in a review (#4755).
            # Resolve it only inside a unique-text gap between rock-solid anchors.
            deferred_repeated[index] = (group, old, old_index, prev_index, row, fresh)
            continue
        matched[old_index] = index
        prev_matched[prev_index] = index
        try_retain(index, group, old, old_index, row, fresh)

    if deferred_repeated:
        new_keys = [get_joined_key(group) for group in groups]
        local_rows = _get_local_matches(matched, [get_joined_key(row) for row in rows], new_keys)
        local_prev = _get_local_matches(prev_matched, [get_joined_key(group) for group in previous], new_keys)
        for index, (group, old, old_index, prev_index, row, fresh) in deferred_repeated.items():
            if local_rows.get(old_index) == index and local_prev.get(prev_index) == index:
                matched[old_index] = index
                try_retain(index, group, old, old_index, row, fresh)

    # A saved change follows its line through moves. A line that could not
    # be matched has already lost its UID, so its fallback index applies,
    # except where a review keeps the changes of one card apart (#4230, #4435).
    def follow(cards):
        places = _get_local_matches(matched, [get_joined_key(row) for row in rows], [_key(row) for row in result])
        return _get_followed_changes(cards, rows, result, places)

    if stage_review_voices is not None:
        new_voices = stage_review_voices(result, follow)
    voices = manager.get_voice_config_for_update()
    old_voices = resolve_timeline_anchors(voices, rows)
    joined_cards = _get_joined_card_keys(joined, old_voices)
    reached = {}
    adapters, busy_folders = {}, set()

    def can_keep_audio(row, index, voices, old_row, old_index):
        proof = row.get('take_publication')
        renamed = row['speaker'] != old_row['speaker']
        same_inputs = not renamed and (manager.get_chunk_voice_inputs(old_voices, old_row, old_index)
                                       == manager.get_chunk_voice_inputs(voices, row, index))
        if same_inputs and (not proof or _matches_publication(manager, row, index, voices, proof)):
            return True
        # A join can also give an untouched speaker the same card under the exact name.
        # A non-join review that moved or rebound a card's timeline anchor keeps takes
        # whose voice inputs and engine request still match, retiring stale v1/v2 receipts.
        followed = same_inputs and stage_review_voices is not None and new_voices is not None
        if not followed and (not joined or not (
                renamed or same_inputs or _reads_card_of(joined_cards, old_row, old_index, old_voices)
                or get_voice_config_key(old_row['speaker'], old_voices) != get_voice_config_key(row['speaker'], voices))):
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
    replaced_uids = {}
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
            old_uid = result[index]['uid']
            _, result[index] = retained.pop(index)
            replaced_uids[old_uid] = result[index]['uid']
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
                new_voices = stage_review_voices(result, follow)
                proposed = resolve_timeline_anchors(voices if new_voices is None else new_voices, result)
                break
        if stage_review_voices is not None:
            # The fresh line stands where the change does, so this moves no change and joins nothing again.
            new_voices = stage_review_voices(
                result, lambda cards: _get_rebound_change_uids(cards, replaced_uids), rebind=True)
            proposed = resolve_timeline_anchors(voices if new_voices is None else new_voices, result)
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


def _get_legacy_render_seeds(manager, row, index, voices, proof):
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
            and _get_legacy_render_seeds(manager, row, index, voices, proof) == [seed, seed])


def _can_check_prior_audio(row):
    path = row.get('audio_path')
    return isinstance(path, str) and bool(path) and '..' not in Path(path).parts and not row.get('error')


def _get_catalog_versions(root, *, manifest=False):
    """Watch absent files too. A new catalog can redirect an ordinary reference."""
    names = (ADAPTER_ID_ALIASES_FILE, CLI_PUBLICATION_JOURNAL, NAMING_PUBLICATION_JOURNAL)
    if manifest:
        names += ('manifest.json',)
    return [(root / name, get_chunk_state_file_version(root / name), None) for name in names]


def _read_adapter_folder(folder):
    root = folder.parent
    catalog = _get_catalog_versions(root, manifest=True)
    if get_adapter_publication_recovery_command(root):
        raise ValueError('Adapter publication is incomplete')
    resolved = Path(get_resolved_adapter_path_locked(str(folder)))
    journals = (resolved / CHECKPOINT_SWAP_JOURNAL, get_adapter_checkpoint_generation_journal(resolved))
    if any(os.path.lexists(path) for path in journals) or catalog != _get_catalog_versions(root, manifest=True):
        raise ValueError('Adapter catalog changed or requires recovery')
    return resolved, catalog + [(path, None, None) for path in journals]


def _get_adapter_folder(folder, deadline):
    """Bound the whole line's wait, including historical adapter names."""
    root = folder.parent
    if not root.is_dir():
        return folder, _get_catalog_versions(root, manifest=True)
    manifest = root / 'manifest.json'
    try:
        with file_lock(manifest, timeout=max(0, deadline - time.monotonic())):
            return _read_adapter_folder(folder)
    except TimeoutError:
        # Catalog writers replace the files atomically. A stable read can
        # identify an existing bundle, but cannot prove a missing name.
        resolved, catalog = _read_adapter_folder(folder)
        if not resolved.is_dir() and (os.path.lexists(manifest) or os.path.lexists(root / ADAPTER_ID_ALIASES_FILE)):
            raise
        return resolved, catalog


def _get_clone_reference(path, deadline):
    """Follow ordinary links, but respect the renderer's adapter bundle boundary."""
    # Match get_adapter_asset_snapshot: normalize for catalog lookup only.
    # Opening an ordinary reference still follows links before traversing "..".
    absolute = Path(os.path.abspath(path))
    versions = []
    for parent in absolute.parents:
        catalog = _get_catalog_versions(parent)
        versions.extend(catalog)
        if any(version is not None for _, version, _ in catalog):
            family = parent
            break
    else:
        if len(absolute.parents) < 2:
            return path, versions
        family = absolute.parents[1]
        manifest = family / 'manifest.json'
        if get_chunk_state_file_version(manifest) is None:
            versions.append((manifest, None, None))
            return path, versions
    parts = absolute.relative_to(family).parts
    if len(parts) < 2:
        raise ValueError('Invalid adapter reference')
    folder, catalog = _get_adapter_folder(family / parts[0], deadline)
    bound = folder.parent.resolve() / folder.name
    reference = folder.joinpath(*parts[1:])
    if is_link_or_junction(bound) or reference.is_symlink() or not reference.resolve().is_relative_to(bound):
        raise ValueError('Invalid adapter reference')
    return reference, versions + catalog


@lru_cache(maxsize=1024)  # Four files for each LoRA voice of a large cast.
def _get_voice_file_sha256(path, version, token):
    """Share hashes only for file versions old enough to distinguish writes."""
    return get_file_sha256(path)


def _open_recovery_reader(path):
    """Deny writes and replacement until this Windows reader closes."""
    if sys.platform != 'win32':
        raise OSError('Windows sharing modes are unavailable')
    import _winapi
    import msvcrt

    def open_shared_read(name, flags):
        # FILE_SHARE_READ only. An existing writer or writable mapping prevents the open.
        handle = _winapi.CreateFile(name, _winapi.GENERIC_READ, 1, _winapi.NULL,
                                    _winapi.OPEN_EXISTING, 0, _winapi.NULL)
        try:
            return msvcrt.open_osfhandle(handle, flags)
        except BaseException:
            _winapi.CloseHandle(handle)
            raise

    return open(path, 'rb', opener=open_shared_read)


def _read_scan_hash(path, version, token, *, adapter):
    scan = ChunkStatusJournal.recovery_voice_files.get()
    if scan is None or not version[1]:
        return get_file_sha256(path)
    readers, hashes = scan
    key = (path, version, token)
    if key in hashes:
        return hashes[key]
    if not adapter or len(hashes) >= 256:  # Leave descriptors for the book and journal.
        return get_file_sha256(path)
    try:
        reader = _open_recovery_reader(path)
    except (ImportError, AttributeError, OSError):
        return get_file_sha256(path)
    try:
        info = os.fstat(reader.fileno())
        if (not stat.S_ISREG(info.st_mode)
                or (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != version[:4]):
            raise ValueError('Voice changed during recovery')
        # Read the protected file itself, even if a parent link changes.
        digest = get_file_sha256(reader.fileno())
    except BaseException:
        reader.close()
        raise
    readers.enter_context(reader)
    hashes[key] = digest
    return digest


def _read_voice_hash(path, version, *, adapter=False):
    # Windows stat reports creation time. A native change token also sees
    # writes that preserve mtime. Rehash recent or uncertain files.
    token = get_file_cache_token(path)
    now = time.time_ns()
    if token is None or not token[4]:
        digest = _read_scan_hash(path, version, token, adapter=adapter)
    elif version[3] >= now - 2_000_000_000 or not is_file_cache_token_trusted(token, now):
        digest = get_file_sha256(path)
    else:
        digest = _get_voice_file_sha256(path, version, token)
    if get_chunk_state_file_version(path) != version or get_file_cache_token(path) != token:
        raise ValueError('Voice changed during recovery')
    return digest


def _get_voice_file_identity(path, *, reference=False):
    # The renderer copies the targets of LoRA file links into its snapshot.
    resolved = path.resolve()
    version = get_chunk_state_file_version(resolved)
    if version is None:
        return None, version
    if reference and not 0 < version[2] <= MAX_AUDIO_BYTES:
        raise ValueError('Invalid clone reference size')
    return _read_voice_hash(resolved, version, adapter=not reference), version


def _is_current_voice_file(path, version, voice_hash):
    resolved = path.resolve()
    return (get_chunk_state_file_version(resolved) == version
            and _read_voice_hash(resolved, version) == voice_hash)


def _get_recovery_render_settings(manager, row, inputs):
    # The engine caches config by mtime. Read the saved settings directly
    # here so two rapid saves cannot hide a change from Cancel.
    config = load_app_config(manager.config_path, for_update=True)
    tts = config.get('tts', {})
    settings = get_tts_model_settings(config)
    if settings['mode'] == 'external':
        from external_tts_client import get_external_tts_urls
        settings['urls'] = get_external_tts_urls(tts)
    elif settings['mode'] == 'mlx':
        from mlx_tts_backend import get_mlx_settings
        settings['models'] = get_mlx_settings(tts)['models']
    single = inputs
    if tts.get('reproducible_takes') is True:
        take = row.get('take', 0)
        single = get_reproducible_voice_config(inputs, get_chunk_seed(row['text'], take), take=take)
    seed = tts.get('batch_seed')
    batch = get_seeded_batch_voice_config(inputs, -1 if seed in (None, '') else int(seed))
    settings['seeds'] = {name: [manager._coerce_saved_seed(cards[name].get('seed')) for cards in (single, batch)]
                         for name in inputs}
    return settings


def _get_prepared_speech(row, index, voices, settings):
    """The words for the engine: shared pronunciations, the line's rules and the date order."""
    # A render freezes the shared pronunciations in its own context. Read the
    # saved ones, so Cancel also sees a change made during the render.
    speech = Context().run(get_occurrence_speech_projection, row, index, voices, settings)
    del speech['context']  # The voices and the settings already hold it.
    return speech


def _get_prior_done_digest(manager, row, index, voices, receipt):
    """Return durable content evidence and the file versions for this check only."""
    inputs = manager.get_chunk_voice_inputs(voices, row, index)
    settings = _get_recovery_render_settings(manager, row, inputs)
    assets = {}
    # The marker suffix lists the positions of built-ins missing at render
    # start. Only those members may download their first bundle.
    missing = []
    reserved = set((row.get('_prior_done') or '').partition(':')[2].split(','))
    versions = []
    deadline = time.monotonic() + 0.25  # One wait budget for the whole ensemble.
    for position, (name, voice) in enumerate(inputs.items()):
        category = voice_category(voice)
        if category not in ('clone', 'lora'):
            continue
        asset = voice.get('ref_audio' if category == 'clone' else 'adapter_path')
        if asset in (None, ''):
            continue  # The voice inputs already record that the card names no file.
        path = Path(asset if Path(asset).is_absolute() else _resolve_asset_path(asset))
        if category == 'clone':
            reference, catalog = _get_clone_reference(path, deadline)
            versions.extend(catalog)
            assets[name], version = _get_voice_file_identity(reference, reference=True)
            versions.append((reference, version, assets[name]))
            continue
        folder, catalog = _get_adapter_folder(Path(os.path.abspath(path)), deadline)
        versions.extend(catalog)
        builtin = (voice.get('type') == 'builtin_lora' and folder.name.startswith('builtin_')
                   and voice.get('adapter_id') == folder.name)
        if builtin and not os.path.lexists(folder):
            missing.append(str(position))
            assets[name] = None
            versions.append((folder, None, None))
            continue
        files = {}
        for filename in GENERATION_FILES:
            file = folder / filename
            files[filename], version = _get_voice_file_identity(file)
            versions.append((file, version, files[filename]))
        assets[name] = files
        if builtin and str(position) in reserved and all(files.values()):
            pinned = voice.get('adapter_generation_sha256')
            if not pinned or get_adapter_generation_sha256_from_hashes(files) == pinned:
                missing.append(str(position))
                assets[name] = None
    selected = {**receipt, 'source_version': None}
    evidence = dict(receipt=selected, voices=inputs, voice_files=assets, settings=settings,
                    speech=_get_prepared_speech(row, index, voices, settings))
    digest = get_recovery_digest(evidence)
    if missing:
        digest += ':' + ','.join(missing)
    return digest, versions


def get_prior_done_evidence(manager, row, index, voices):
    """Identify the selected take and just the voices that speak this line."""
    if not _can_check_prior_audio(row):
        return None
    # Older books can keep regular recordings outside voicelines/.
    receipt = make_retained_take(manager.root_dir, row)
    if receipt is None:
        return None
    validate_take_publication(row)
    digest, _ = _get_prior_done_digest(manager, row, index, voices, receipt)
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
        digest, versions = _get_prior_done_digest(manager, row, index, voices, receipt)
        if digest != prior:
            return None
        # A receipt still binds the selected recording to this line. A
        # setting saved before this attempt need not have made the old take.
        if proof is not None and not _matches_published_synthesis(row, proof):
            return None
    elif (proof is None or not _matches_publication(manager, row, index, voices, proof, sign_readings=(True,))
          or not _is_take_made_again_today(manager, row, index, voices, proof)):
        return None
    path = Path(manager.root_dir) / row['audio_path']
    if get_chunk_state_file_version(path) != version:
        return None
    versions.append((path, version, None))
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

        def get_config_versions():
            files = [Path(path).resolve() for path in (self.manager.config_path, get_pronunciation_path())]
            return (get_chunk_state_file_version(self.manager.voice_config_path), get_book_date_order(),
                    [(path, get_chunk_state_file_version(path)) for path in files])

        # If a card, setting or pronunciation changes during the scan, check once more so
        # unaffected lines keep their takes. Never commit an unstable read.
        try:
            for _ in range(2):
                before = get_config_versions()
                stale = self._get_stale_indices(indices)
                if before == get_config_versions():
                    break
            else:
                stale = indices
        except _RECOVERY_ERRORS:
            stale = indices
        if stale:
            raise ChunkStatusJournal.RecoveryChanged(stale)

    @ChunkStatusJournal.recovery_scan(reuse=True)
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
        # Recent voice writes can share a timestamp. Finish those content
        # reads before the last, cheap check of every path and catalog.
        for i, versions in observed.items():
            try:
                if not all(_is_current_voice_file(path, version, digest)
                           for path, version, digest in versions if digest is not None):
                    stale.append(i)
            except _RECOVERY_ERRORS:
                stale.append(i)
        for i in observed.keys() - set(stale):
            try:
                if any(get_chunk_state_file_version(path.resolve() if digest else path) != version
                       for path, version, digest in observed[i]):
                    stale.append(i)
            except _RECOVERY_ERRORS:
                stale.append(i)
        return stale


@ChunkStatusJournal.recovery_scan(reuse=True)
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

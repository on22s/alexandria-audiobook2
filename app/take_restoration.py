"""Explicit selection of a saved performance with matching execution evidence.

The original artifact revision and generation receipts stay intact. Restoration
copies encoded bytes; it neither synthesizes speech nor edits authored words.

Restoration stays conditional on the current serving fingerprint, which includes
the app code that can change the audio (take_code_identity). A release that
changes it makes older saved takes audition-only under the existing serving
check; no universal cross-version restoration is claimed.
"""
from contextlib import closing, contextmanager
import copy
from dataclasses import asdict
import logging
import os
from pathlib import Path

from audio_generation_owner import (ensure_audio_generation_active,
    ensure_audio_generation_book_work, ensure_audio_generation_commit_active,
    get_audio_generation_claim_id, reuse_audio_generation_book)
from audio_take_history import AudioTakeHistory, _version
from book_state_transaction import ensure_book_state, get_book_operation_token
from review_startup import get_safe_error
from synthesis_recovery_identity import RecoveryIdentityUnavailable
from take_publication import (NATIVE_TAKE_KINDS, KEY, _is_current_engine, _read_audio,
    get_legacy_v3_voice_digest, get_receipt_voice_digest, validate_take_publication)
from timeline_anchors import resolve_timeline_anchors
from utils import file_lock

logger = logging.getLogger('AlexandriaUI')


def _get_target(manager, index, request, expected=None):
    from project import get_chunk_generation_inputs
    if (get_book_operation_token(manager.root_dir) != request.expected_book_token
            or request.source_book_token != request.expected_book_token):
        raise ValueError('The saved take belongs to another book generation. Refresh Editor.')
    with manager._chunks_lock, file_lock(manager.chunks_path):
        rows = manager._get_saved_chunks_locked()
        if not 0 <= index < len(rows):
            raise ValueError('The selected Editor line no longer exists.')
        row = rows[index]
        if (row['uid'] != request.expected_uid
                or row.get('audio_revision') != request.expected_audio_revision
                or row.get('audio_path') != request.expected_audio_path
                or type(row.get('take')) is not type(request.expected_take)
                or row.get('take') != request.expected_take
                or row.get('status') == 'generating'
                or expected is not None and (
                    get_chunk_generation_inputs(row) != get_chunk_generation_inputs(expected)
                    or any(row.get(key) != expected.get(key)
                           for key in ('audio_path','audio_revision','status')))):
            raise ValueError('The selected line or take changed. Refresh Editor.')
        manager.ensure_literal_render_inputs(rows, [index])
        return copy.deepcopy(row)


def _get_record(history, request):
    with history._locked() as document:
        if document['version'] == 2:
            try:
                row = history._find(document, request.version, request.sha256,
                                    request.source_book_token, request.expected_uid)
            except ValueError:
                row = None
            if row is not None:
                if row['state'] != 'ready':
                    raise ValueError('Only a complete, undeleted snapshot can be restored.')
                return copy.deepcopy(row)
        version_supported = document['version'] == 2
    _bundle_dir, retired_row = history._find_retired(request.version, request.sha256)
    if retired_row is not None:
        if retired_row['book_token'] != request.source_book_token:
            raise ValueError('Retired take belongs to another book and cannot be restored here.')
        raise ValueError('Retired take is read-only and remains available for audition.')
    if not version_supported:
        raise ValueError('This archive has no supported restoration evidence.')
    raise ValueError('Saved snapshot changed or no longer exists. Refresh history.')


def _get_candidate(current, record):
    from project import get_chunk_generation_inputs
    from synthesis_recovery_identity import get_recovery_digest
    captured = record['captured']
    proof = validate_take_publication({'uid':record['uid'],
        'audio_revision':record['audio_revision'], KEY:captured.get(KEY)})
    if proof is None:
        raise ValueError('This saved take has no proven generation dependencies; it remains available for audition.')
    take = captured.get('take')
    recorded = captured.get('generation_inputs')
    candidate = {**current, 'take':take}
    if take is None and type(recorded) is dict and 'take' not in recorded:
        # A line gets its counter with its second take. The first receipt hashed
        # a missing key, so 0 or null here would not match it (#3924).
        del candidate['take']
    elif type(take) is not int or take < 0:
        raise ValueError('The saved take counter is unknown; this snapshot remains available for audition.')
    inputs = get_chunk_generation_inputs(candidate)
    synthesis = captured.get('synthesis_receipt')
    if (proof['book_token'] != record['book_token'] or proof['audio']['sha256'] != record['sha256']
            or proof['audio']['size'] != record['bytes']
            or {key:proof['audio'][key] for key in ('frames','sample_rate','channels')} != record['shape']
            or captured.get('audio_revision') != proof['audio_revision']
            or inputs != recorded
            or get_recovery_digest(inputs) != proof['dependencies']['inputs_sha256']
            or type(synthesis) is not dict or synthesis.get('audio_revision') != proof['audio_revision']
            or get_recovery_digest(synthesis) != proof['synthesis_sha256']):
        raise ValueError('Saved inputs or audio evidence differ from this line. The selected take was preserved.')
    return candidate, proof


def capture_restore_target(manager, index, request):
    """Cheap request-time admission, after reserving the existing audio task."""
    from synthesis_workspace import is_synthesis_workspace_supported
    if not is_synthesis_workspace_supported():
        raise ValueError('Verified restoration staging is not qualified on this host; audition remains available.')
    with ensure_book_state(manager.root_dir):
        current = _get_target(manager, index, request)
        _get_candidate(current, _get_record(AudioTakeHistory(manager.root_dir), request))
        return current


def _get_matching_request(manager, engine, index, candidate, proof):
    from lora_evidence import get_tts_model_settings
    from project import get_occurrence_speech_projection
    from synthesis_recovery_identity import get_recovery_digest
    from tts import (get_custom_voice_request, get_clone_voice_request,
                     get_lora_voice_request, get_render_speaker, voice_category)
    if not _is_current_engine(engine):
        raise ValueError('The active renderer has no supported native restoration identity.')
    settings = engine.get_model_settings()
    if (settings != get_tts_model_settings(manager._read_config())
            or get_recovery_digest(settings) != proof['dependencies']['model_sha256']):
        raise ValueError('Current model settings differ from this saved performance.')
    voices = resolve_timeline_anchors(
        manager.get_voice_config_for_update(), manager.get_saved_chunks())
    seed = proof.get('seed')
    legacy = proof['version'] < 3
    speaker = candidate['speaker']
    if legacy:
        speaker = manager._resolve_alias(speaker, voices)
    if seed is not None:
        # The publication recorded the exact seed; never re-derive it from
        # mutable batch settings. The voice digest below still binds it.
        choices = [manager.get_chunk_render_voice_config(voices, speaker, candidate, index,
                                                         batch_seed=seed, finalize=not legacy)]
    else:
        # Legacy receipts carry no seed: keep their original candidate set and
        # their original full-config materialization.
        choices = [manager.get_chunk_render_voice_config(
            voices, speaker, candidate, index, finalize=not legacy)]
        batch_seed = manager._load_tts_config().get('batch_seed', -1)
        if type(batch_seed) is int:
            choices.append(manager.get_chunk_render_voice_config(
                voices, speaker, candidate, index, batch_seed=batch_seed, finalize=not legacy))
    category = NATIVE_TAKE_KINDS[proof['kind']]
    projection = get_occurrence_speech_projection(candidate, index, voices, settings)
    preparation = {key:value for key,value in projection.items() if key != 'context'}
    from pronunciation import ensure_occurrence_pronunciation_context
    from speech_text import get_speech_preparation
    with ensure_occurrence_pronunciation_context(candidate, projection['context']):
        prepared = get_speech_preparation(candidate['text'], candidate.get('instruct', ''))
    if prepared['text'] != preparation['text']:
        raise ValueError('Speech preparation changed during restoration.')
    request = None
    for choice in choices:
        name = get_render_speaker(speaker, voices, choice)
        selected = choice.get(name)
        if not isinstance(selected, dict):
            continue
        digest = get_receipt_voice_digest(proof['version'], selected, proof.get('seed'))
        # A main-era v3 take hashed an inert description into its digest; the
        # current entry reproduces that exact value only while the entry itself
        # is unchanged, so a later edit cannot authorize the same receipt.
        legacy_digest = (get_legacy_v3_voice_digest(selected, proof.get('seed'))
                         if proof['version'] >= 3 else None)
        if (voice_category(selected) == category
                and proof['dependencies']['voice_sha256'] in (digest, legacy_digest)):
            try:
                if category == 'custom':
                    request = get_custom_voice_request(choice, name, prepared['instruct'])
                elif category == 'clone':
                    request = get_clone_voice_request(selected)
                else:
                    request = get_lora_voice_request(selected, prepared['instruct'])
            except (OSError, TypeError, KeyError, ValueError) as error:
                # A saved performance remains auditionable when its current
                # reference/adapter can no longer construct a native request.
                # Do not include paths or provider diagnostics in the UI error.
                raise ValueError('Current voice assets are unavailable; the selected take was preserved.') from error
            break
    if request is None:
        raise ValueError('Current voice or seed selection differs from this saved performance.')
    plan = engine._get_synthesis_window_plan(preparation['text'], category)
    if (plan is None or get_recovery_digest(preparation) != proof['dependencies']['pronunciation_sha256']
            or plan.text_sha256 != proof['speech_sha256']
            or get_recovery_digest(dict(plan=asdict(plan),policy=settings.get('synthesis_windows')))
                != proof['dependencies']['recipe_sha256']):
        raise ValueError('Current pronunciation or synthesis windows differ from this saved performance.')
    return request, plan


def _get_speech_receipt(candidate, record, proof):
    from speech_verification_receipt import get_current_speech_verification_receipt
    original = record['captured'].get('speech_verification')
    if original is None:
        return None
    receipt = get_current_speech_verification_receipt({**candidate,
        'audio_revision':proof['audio_revision'], 'speech_verification':original}, proof['book_token'])
    if (receipt is None or receipt['audio'] != {key:proof['audio'][key] for key in ('sha256','size')}
            or receipt['expected_sha256'] != proof['speech_sha256']
            or receipt['status'] == 'corroborated_content_difference'):
        raise ValueError('Saved speech evidence needs inspection; the selected take was preserved.')
    return receipt


def _ensure_claim(claim):
    ensure_audio_generation_active()
    if claim is None or get_audio_generation_claim_id() != claim:
        raise ValueError('Restore requires its original owned Editor audio operation.')


@contextmanager
def _explain_unproven_identity():
    """Turn the code word of an unproven identity into a sentence for the user. The log keeps the code word (#3771)."""
    try:
        yield
    except RecoveryIdentityUnavailable as error:
        from take_code_identity import get_take_code_sha256
        logger.warning('Saved take identity is unproven: %s', get_safe_error(error))
        try:
            get_take_code_sha256()
        except RecoveryIdentityUnavailable:
            raise ValueError('This take cannot be restored, because the app cannot check its own program files. '
                             'Its audio is still saved. Restart the app, then try again. If that does not help, repair '
                             'the permissions of the program files or install the app again.') from error
        raise ValueError('This take cannot be restored, because the app cannot check the voice model and the '
                         'libraries that it uses now. Its audio is still saved. Restart the app, then try again. '
                         'If that does not help, generate the line again.') from error


@_explain_unproven_identity()
def restore_editor_take(manager, index, request, expected):
    """Retain the displaced take, verify compatibility, then atomically select."""
    from synthesis_recovery_native import ensure_native_recovery_model_capture
    from synthesis_recovery_serving import capture_native_serving_identity
    from synthesis_workspace import (SynthesisWorkspaceRegistry, ensure_synthesis_workspace,
                                     is_synthesis_workspace_supported)
    from tts import _LOCAL_TTS_LOCK
    import pronunciation
    claim = get_audio_generation_claim_id()
    _ensure_claim(claim)
    if not is_synthesis_workspace_supported():
        raise ValueError('Verified restoration staging is not qualified on this host; audition remains available.')
    history = AudioTakeHistory(manager.root_dir)
    with ensure_audio_generation_book_work(manager.root_dir):
        current = _get_target(manager, index, request, expected)
        record = _get_record(history, request)
        candidate, proof = _get_candidate(current, record)
        speech = _get_speech_receipt(candidate, record, proof)
        # Capacity and the durable displaced-performance hold precede model
        # loading. A refused/cancelled attempt keeps this safe retry reference.
        with manager._ensure_automatic_predecessor(current, required=True):
            pass
    engine = manager.get_engine()
    native_request, _ = _get_matching_request(manager, engine, index, candidate, proof)
    _ensure_claim(claim)
    # Initialization/asset inspection happens outside book and owner locks.
    with ensure_native_recovery_model_capture(), _LOCAL_TTS_LOCK:
        identity = capture_native_serving_identity(engine, native_request)
    if identity.sha256 != proof['dependencies']['serving_sha256']:
        raise ValueError('Current native execution dependencies differ from this saved performance.')
    _ensure_claim(claim)
    with ensure_audio_generation_book_work(manager.root_dir):
        _get_target(manager, index, request, expected)
        opened, source = history.open_for_restore(request.version, request.sha256,
            request.source_book_token, request.expected_uid, cancel_check=ensure_audio_generation_active)
        with closing(source):
            if opened != record:
                raise ValueError('The saved snapshot changed during restoration.')
            parent = manager._capture_synthesis_recovery_parent(engine, index, current)
            if parent is None:
                raise ValueError('Exact owned restoration staging admission is unavailable.')
            native_request, plan = _get_matching_request(manager, engine, index, candidate, proof)
            with ensure_synthesis_workspace(parent, len(plan.windows)) as workspace:
                path = workspace / ('assembled-parent' + record['suffix'])
                before = _version(os.fstat(source.fileno()))
                size = 0
                with parent.admit():
                    with SynthesisWorkspaceRegistry(manager.root_dir) as registry:
                        fd = registry.create_encoded_parent(workspace.name, record['suffix'])
                try:
                    target = os.fdopen(fd, 'wb')
                except BaseException:
                    os.close(fd)
                    raise
                with target:
                    while True:
                        _ensure_claim(claim)
                        block = source.read(1024**2)
                        if not block:
                            break
                        size += len(block)
                        if size > record['bytes'] or target.write(block) != len(block):
                            raise ValueError('Saved audio changed while copying the restoration.')
                    target.flush(); os.fsync(target.fileno())
                    copied_version = _version(os.fstat(target.fileno()))
                if size != record['bytes'] or _version(os.fstat(source.fileno())) != before:
                    raise ValueError('Saved audio changed while copying the restoration.')
                actual, staged_version = _read_audio(Path(manager.root_dir).resolve(), path, ensure_audio_generation_active)
                if actual != proof['audio'] or staged_version != copied_version:
                    raise ValueError('Restored bytes differ from the saved publication evidence.')
                history.verify_retained(request.version, request.sha256, request.source_book_token,
                    request.expected_uid, record['captured'], cancel_check=ensure_audio_generation_active)
                # The shared lexicon saver does not take the book lock. Keep its
                # existing save admission through selection, without waiting
                # under the owner mutex. Override inherited worker snapshots so
                # this check compares the current shared document.
                lexicon_path = pronunciation.get_pronunciation_path()
                with manager._ensure_automatic_predecessor(current, required=True), _LOCAL_TTS_LOCK, \
                        file_lock(lexicon_path), \
                        pronunciation.ensure_pronunciation_audition(pronunciation.load_lexicon(lexicon_path, force=True)):
                    _ensure_claim(claim)
                    native_request, _ = _get_matching_request(manager, engine, index, candidate, proof)
                    _ensure_claim(claim)
                    with ensure_native_recovery_model_capture():
                        final = capture_native_serving_identity(engine, native_request)
                    if final.sha256 != identity.sha256:
                        raise ValueError('Native execution dependencies changed before restoration publication.')
                    _ensure_claim(claim)
                    with reuse_audio_generation_book(manager.root_dir):
                        _get_target(manager, index, request, expected)
                        updated = manager._update_chunk_fields_by_uid(current['uid'], expected_chunk=current,
                            expected_fields={key:current.get(key) for key in ('audio_path','audio_revision','status')},
                            # The slot copy and the row selection are separate
                            # writes. Revalidate the live claim/cancel at the
                            # final selection, after staging I/O and journal
                            # serialization, so an acknowledged stop cannot
                            # still install the historical take (F02).
                            before_update=ensure_audio_generation_commit_active,
                            audio_source=str(path), publication_audio=proof['audio'],
                            restore_speech_receipt=speech is not None,
                            # None selects a take without a counter; get_row_for_save drops the key.
                            take=candidate.get('take'), status='done', audio_revision=proof['audio_revision'],
                            error=None, drift=None, outlier=None, pronunciation_receipt=record['captured'].get('pronunciation_receipt'),
                            synthesis_receipt=record['captured']['synthesis_receipt'], speech_verification=speech,
                            speech_verification_failure=None, speech_verification_recheck=None, **{KEY:proof})
                    if updated is None:
                        raise ValueError('The selected line changed before restoration publication.')
                    return updated

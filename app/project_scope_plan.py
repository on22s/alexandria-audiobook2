"""Build one read-only, source-backed preview of an explicit suffix."""
from chunk_json import decode_script_json
from json_depth import loads_bounded
import hashlib
import copy
import json
import os
from pathlib import Path
from book_state_transaction import is_book_state_admitted, get_snapshot_digest
from chunk_status_journal import ChunkStatusJournal
from project_scope_files import MAX_SCOPE_METADATA_BYTES, capture_scope_file
from project_scope_source import get_scope_source_snapshot, get_source_scope
from project_scope_partition import get_scope_partition
from project_scope_voices import get_scope_voice_plan
from project_scope_audio import get_scope_audio_plan
from project_scope_history import get_scope_history_plan
from project_scope_literal import get_literal_scope, get_scope_cut_evidence
from literal_policy import get_literal_policy
from project_scope_assets import get_scope_voice_artifacts
from take_retention import get_retained_audio_paths
from project_scope_exports import get_scope_export_inventory
from merge_integrity import get_selected_source_words


MAX_SCOPE_PLAN_BYTES = 32 * 1024**2


def _get_plan_revision(plan):
    digest = hashlib.sha256()
    size = 0
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=False, allow_nan=False,
                               separators=(',', ':'))
    for part in encoder.iterencode(plan):
        raw = part.encode('utf-8')
        size += len(raw)
        if size > MAX_SCOPE_PLAN_BYTES:
            raise ValueError('Project exceeds the bounded scope preview size.')
        digest.update(raw)
    return digest.hexdigest()


def _get_explicit_scope_proofs(root, state, script, expected_raw):
    """Collect saved (raw_sha256, prepared_sha256) pairs matching ``expected_raw``."""
    proofs = []
    previous_scope = state.get('_source_scope')
    if (isinstance(previous_scope, dict)
            and previous_scope.get('input_sha256') == expected_raw
            and isinstance(previous_scope.get('source_text_sha256'), str)):
        proofs.append((expected_raw, previous_scope['source_text_sha256']))
    policy = get_literal_policy(script)
    if isinstance(policy, dict) and policy.get('input_sha256') in (None, expected_raw):
        if isinstance(policy.get('source_sha256'), str):
            proofs.append((expected_raw, policy['source_sha256']))
        scope_source = policy.get('scope_source')
        if isinstance(scope_source, dict) and isinstance(scope_source.get('prepared_source_sha256'), str):
            proofs.append((expected_raw, scope_source['prepared_source_sha256']))
    selection = state.get('script_generation_selection')
    if isinstance(selection, dict) and selection.get('source_sha256') == expected_raw:
        from generation_checkpoint_deltas import get_generation_checkpoint_snapshot
        from script_recovery_facts import get_saved_source_proof, three_pass_checkpoint_path
        try:
            checkpoint, _ = get_generation_checkpoint_snapshot(
                three_pass_checkpoint_path(str(root / 'annotated_script.json')))
        except (OSError, ValueError, RecursionError):
            checkpoint = None
        proof = get_saved_source_proof(selection, checkpoint=checkpoint)
        if proof is not None:
            proofs.append(proof)
    return list(dict.fromkeys(proofs))


def _resolve_scope_source_and_range(root, state, script, start_entry, *, cancel_check=None):
    """Resolve source snapshot and word scope, replaying pre-#4674 decoding for finished scripts (#4717)."""
    source_file, prepared = get_scope_source_snapshot(state, cancel_check=cancel_check)
    previous_scope = state.get('_source_scope')

    def build_range(candidate_file, candidate_prepared):
        comparison = candidate_prepared
        if '_source_scope' in state:
            comparison = get_selected_source_words(
                candidate_prepared, candidate_file['sha256'],
                candidate_file['strip_front_matter'], previous_scope)
        return get_source_scope(comparison, script, start_entry)

    try:
        return source_file, prepared, build_range(source_file, prepared)
    except ValueError as primary_error:
        for proof in _get_explicit_scope_proofs(root, state, script, source_file['sha256']):
            try:
                alt_file, alt_prepared = get_scope_source_snapshot(
                    state, cancel_check=cancel_check, recovery_proof=proof)
                if alt_file['sha256'] == source_file['sha256'] and alt_prepared != prepared:
                    return alt_file, alt_prepared, build_range(alt_file, alt_prepared)
            except ValueError:
                continue
        if source_file.get('encoding', '').split('/', 1)[0] not in ('cp1250', 'iso8859_2'):
            raise
        from merge_integrity import get_prepared_source
        from source_encoding import (
            get_decoded_source_text,
            get_legacy_source_text,
            get_normalized_source_newlines,
        )
        source_path = Path(source_file['absolute_path'])
        proof, raw = capture_scope_file(
            source_path.parent, source_path.name, include_bytes=True,
            limit=MAX_SCOPE_METADATA_BYTES, cancel_check=cancel_check)
        if not proof['exists'] or proof['sha256'] != source_file['sha256'] or raw is None:
            raise
        strip_front_matter = source_file['strip_front_matter']
        for candidate_text, candidate_encoding in (
            get_legacy_source_text(raw),
            get_decoded_source_text(raw, central_european=False),
        ):
            candidate_prepared = get_normalized_source_newlines(candidate_text)
            if strip_front_matter is not None:
                try:
                    candidate_prepared = get_prepared_source(candidate_prepared, strip_front_matter)
                except ValueError:
                    continue
            if candidate_prepared == prepared:
                continue
            alt_file = {
                **source_file,
                'encoding': candidate_encoding,
                'prepared_text_sha256': hashlib.sha256(candidate_prepared.encode('utf-8')).hexdigest(),
            }
            try:
                return alt_file, candidate_prepared, build_range(alt_file, candidate_prepared)
            except ValueError:
                continue
        raise primary_error


def get_scope_preview(root, start_entry, *, cancel_check=None):
    """Caller must exclude conflicting tasks as well as hold book admission.

    This is a preview, not apply authorization. Apply must freshly recompute
    the same complete plan under its own book/task admission.
    """
    root = Path(os.path.abspath(root))
    if not is_book_state_admitted(root):
        raise ValueError('Book admission is required to preview source scope.')
    from script_selection_binding import BINDING_NAME
    names = ('state.json', 'annotated_script.json', 'voice_config.json',
             'chunks.json', 'chunks.json.status.jsonl', BINDING_NAME)
    snapshots, data = {}, {}
    for name in names:
        snapshots[name], data[name] = capture_scope_file(root, name, include_bytes=True,
                                                        cancel_check=cancel_check)
    if any(data[name] is None for name in ('state.json','annotated_script.json','chunks.json')):
        raise ValueError('Saved book state, script and chunks are required.')
    state = loads_bounded(data['state.json'])
    script = decode_script_json(data['annotated_script.json'])
    voices = loads_bounded(data['voice_config.json']) if data['voice_config.json'] is not None else {}
    if not isinstance(state, dict):
        raise ValueError('Invalid book state.')
    identity = {key: state.get(key) for key in ('active_book_id', 'book_generation')}
    token = get_snapshot_digest([str(root), identity['active_book_id'], identity['book_generation']])
    chunks = ChunkStatusJournal(root/'chunks.json', identity).get_rows_from_bytes(
        data['chunks.json'], data['chunks.json.status.jsonl'])
    partition = get_scope_partition(script, chunks, start_entry)
    previous_scope = state.get('_source_scope')
    source_file, prepared, source_scope = _resolve_scope_source_and_range(
        root, state, script, start_entry, cancel_check=cancel_check)
    if previous_scope is not None:
        source_scope = {**source_scope,
            'source_text_sha256': previous_scope['source_text_sha256'],
            'source_word_count': previous_scope['source_word_count'],
            'retained_start_word': previous_scope['retained_start_word'] + source_scope['retained_start_word'],
            'retained_end_word': previous_scope['retained_end_word'],
            'script_start_entry': previous_scope['script_start_entry'] + start_entry}
    source_scope = {**source_scope, 'input_sha256': source_file['sha256'],
                    'strip_front_matter': source_file['strip_front_matter']}
    start_chunk = partition['chunk_start']
    selected_script = get_literal_scope(prepared, script, chunks, start_entry, start_chunk,
        input_sha256=source_file['sha256'], strip_front_matter=source_file['strip_front_matter'])
    scope_cut_evidence = get_scope_cut_evidence(
        prepared, script, start_entry, parent_policy=get_literal_policy(script),
        policy=get_literal_policy(selected_script))
    voice_plan = get_scope_voice_plan(voices, chunks, start_chunk)
    voice_artifacts = get_scope_voice_artifacts(voice_plan, cancel_check=cancel_check)
    audio = get_scope_audio_plan(root, chunks, start_chunk, cancel_check=cancel_check)
    history = get_scope_history_plan(root, token, [row['uid'] for row in chunks[start_chunk:]],
                                     retained_rows=chunks[start_chunk:], cancel_check=cancel_check)
    preserved_paths = {row['audio_path'] for row in chunks[:start_chunk] if row.get('audio_path') is not None}
    preserved_paths.update(path for row in chunks for path in get_retained_audio_paths(row))
    preserved_files = [capture_scope_file(root, path, cancel_check=cancel_check)[0]
                       for path in sorted(preserved_paths)]
    selected_chunks = copy.deepcopy(chunks[start_chunk:])
    for index, row in enumerate(selected_chunks):
        row['id'] = index
        row['source_entry_indices'] = partition['source_entry_indices'][index]
    for name in names:
        current, _ = capture_scope_file(root, name, cancel_check=cancel_check)
        if current != snapshots[name]:
            raise ValueError('Project metadata changed during scope preview.')
    plan = {'version': 1, 'book_token': token, 'files': snapshots,
            'removed_source_start_word': previous_scope['retained_start_word'] if previous_scope else 0,
            'removed_script': script[:start_entry],
            'export_inventory': get_scope_export_inventory(root),
            'source_file': source_file, 'source_scope': source_scope, 'partition': partition,
            'selected_script': selected_script, 'scope_cut_evidence': scope_cut_evidence,
            'selected_chunks': selected_chunks,
            'preserved_files': preserved_files,
            'voices': voice_plan, 'voice_artifacts': voice_artifacts, 'audio': audio, 'history': history,
            'removed_uids': [row['uid'] for row in chunks[:start_chunk]],
            'retained_uids': [row['uid'] for row in chunks[start_chunk:]]}
    return {**plan, 'revision': _get_plan_revision(plan)}

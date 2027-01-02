"""Review checkpointing, fingerprints, accounting, and standalone publication.

Second layer of the review_script split (#4261); depends only on cliff_review_source_order.
"""
import errno
import os
import stat
from core import get_review_accounting_warning
import copy
from dataclasses import fields
from config_settings import validate_review_batch_size
from llm_provider import (
    get_run_model_binding,
    get_run_fingerprint_identity,
    get_effective_authorization,
    get_explicit_authorization,
    has_unresolved_authorization_reference,
    is_authorization_header_unambiguous,
    resolve_client_api_key,
    resolve_historical_api_key,
)
from completed_review_receipt import (
    REVIEW_ALGORITHM_VERSION,
    REVIEW_SOURCE_SPAN_ALGORITHM_VERSION,
    get_review_entries_fingerprint,
    get_review_sidecar_identity,
    is_sha256,
    read_validated_completed_review,
    get_review_progress_paths,
    load_review_receipt_document,
    get_durable_review_fact,
    resolve_legacy_review_fact,
)
from language_prompt_packs import PROMPT_LANGUAGE_PACK_KEY
from literal_policy import get_literal_policy
from literal_fidelity import audit_literal_words
from lmstudio_settings import get_failover_llm_config
from generation_checkpoint_shards import (
    remove_generation_shard_checkpoint,
    get_generation_checkpoint_artifacts,
)
from utils import file_lock, atomic_json_write
from review_startup import record_failure, get_safe_file_name, get_safe_error
from bracket_roles import BRACKET_ROLE_FIELD
from sara_pov_context import REVIEW_POV_RULE, get_saved_row_narrators
from voice_config_store import get_voice_config_write_options

from cliff_review_source_order import (
    _atomic_write_bytes,
    _checkpoint_path,
    _entries_fingerprint,
    _load_bounded_checkpoint_document,
    _loads_bounded_json,
    get_review_response_contract,
    get_review_rows_bound_to_source_order,
    is_review_recorded_path,
    is_review_same_file,
    is_review_source_span_script,
)

MAX_REVIEW_SCRIPT_BYTES = 512 * 1024**2


def _read_review_script_bytes(path):
    """Read one exact regular file without following an alias or blocking FIFO."""
    before = os.lstat(path)
    version = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
               before.st_ctime_ns, before.st_mode, before.st_nlink)
    if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
            or not 0 <= before.st_size <= MAX_REVIEW_SCRIPT_BYTES):
        raise ValueError('Review input must be a bounded regular file without aliases')
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
                         | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(descriptor, 'rb') as handle:
        opened = os.fstat(handle.fileno())
        opened_version = (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns,
                          opened.st_ctime_ns, opened.st_mode, opened.st_nlink)
        if opened_version != version:
            raise ValueError('Review input changed while opening')
        raw = handle.read(before.st_size + 1)
        after = os.fstat(handle.fileno())
        after_version = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
                         after.st_ctime_ns, after.st_mode, after.st_nlink)
        if len(raw) != before.st_size or after_version != version:
            raise ValueError('Review input changed while reading')
    current = os.lstat(path)
    current_version = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns,
                       current.st_ctime_ns, current.st_mode, current.st_nlink)
    if current_version != version:
        raise ValueError('Review input changed while reading')
    return raw


def get_verified_checkpoint(output_path, execution_sha256, input_sha256, output_sha256):
    """Read a checkpoint only when it is whole and bound to this exact run."""
    path = _checkpoint_path(output_path)
    if not os.path.exists(path):
        return None
    try:
        data = _load_bounded_checkpoint_document(path)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if (data.get("execution_sha256") != execution_sha256
            or data.get("source_sha256") != input_sha256
            or data.get("output_sha256") != output_sha256):
        return None
    return data


# Contextual review's extra context is measured either in whole entries or in
# characters of entry text. These are the one limit/definition shared by the
# HTTP routes and the CLI; see get_validated_context_setting and
# get_review_context_neighbors below.
CONTEXT_MODE_ENTRIES = 'entries'
CONTEXT_MODE_CHARS = 'chars'
CONTEXT_ENTRY_MAX = 100
CONTEXT_CHAR_MAX = 1000000
DEFAULT_CONTEXT_ENTRIES = 4
DEFAULT_CONTEXT_CHARS = 2000


def get_review_context_from_args(args):
    """Return (mode, value) for a review run, from its parsed CLI arguments.

    --context-chars takes precedence; --context-window keeps its old entries
    meaning. getattr keeps fake args in older tests working unchanged.
    """
    chars = getattr(args, 'context_chars', 0) or 0
    if chars > 0:
        return CONTEXT_MODE_CHARS, chars
    return CONTEXT_MODE_ENTRIES, args.context_window


def get_review_batching(generation_config):
    """Return (batch_size, target_chars): the one authority for review batching.

    Every reader of review batching (the checkpoint identity, both request
    loops and the call-count estimate in the review route) goes through here,
    so they cannot disagree about how a config chunks entries. The packing
    itself is delegated to three_pass_generate.iter_entry_windows. The
    batch-size rule is config_settings.validate_review_batch_size, which
    GenerationConfig also applies, so a save and a review cannot disagree.
    """
    batch_size = validate_review_batch_size(generation_config.get("review_batch_size", 25))
    target_chars = generation_config.get("review_target_chars", 0)
    if (isinstance(target_chars, bool) or not isinstance(target_chars, int)
            or not 0 <= target_chars <= 1000000):
        raise ValueError("generation.review_target_chars must be an integer between 0 and 1000000")
    return batch_size, target_chars


class ReviewResumeMisaligned(ValueError):
    """A saved review offset is not a batch boundary for the current settings.

    The status UI needs a machine-readable reason to offer Start over; deriving
    it from the exception message would drift as soon as the wording changes.
    """


def get_review_remaining_windows(review_windows, entries, resume_offset):
    """Return the windows a resumed review still owes, never losing entries.

    A checkpoint only records how many source entries were consumed, not which
    request boundaries they belonged to. If that offset is not a window start,
    the saved progress cannot be mapped onto this run's batching: filtering by
    ``start >= resume_offset`` would drop the window containing the offset and
    those entries would be neither reviewed nor reported. Refuse instead, with
    an instruction to start over.
    """
    if (0 < resume_offset < len(entries)
            and resume_offset not in {start for start, _ in review_windows}):
        raise ReviewResumeMisaligned(
            f"Review checkpoint resumes at entry {resume_offset + 1}, which is not a "
            f"batch boundary for the current review settings. Entries cannot be mapped "
            f"safely to requests; start the review over instead of resuming it.")
    return [bounds for bounds in review_windows if bounds[0] >= resume_offset]


def _wire_authorization_digest(profile):
    """Versioned digest of the credential actually sent, never its plaintext."""
    if (profile or {}).get("transport") == "manual":
        return "manual-v1"
    return get_review_entries_fingerprint({
        "version": 1,
        "authorization": get_effective_authorization(profile),
    })


def _has_bracket_role_entries(entries):
    return any(
        isinstance(entry, dict) and entry.get(BRACKET_ROLE_FIELD) in ('system', 'speech')
        for entry in (entries or ())
    )


def get_completed_review_fingerprint(config, llm_config, params, args, client, model_name, source_text=None,
                                      *, entries=(), legacy=False, companions=None,
                                      prompt_language_pack=None):
    generation_config = config.get('generation') or {}
    batch_size, target_chars = get_review_batching(generation_config)
    profiles = []
    for profile in (llm_config, get_failover_llm_config(config)):
        profiles.append({key: value for key, value in profile.items()
                         if key not in ('concurrency', 'concurrency_for', 'concurrency_environment',
                                        'concurrency_revision')})
        # The receipt must describe the key the client for this profile really
        # uses, not force a credential resolution the client itself skips (a
        # Manual profile has no SDK key) or collapse an omitted legacy key into
        # a blank one. resolve_client_api_key is the same helper make_llm_client
        # uses, so a profile the client accepts can never fail fingerprinting.
        # `legacy` rebuilds the pre-fix digest for local matching only. The old
        # resolver inherited OPENAI_API_KEY for ANY empty key, regardless of
        # endpoint; no value it returns here is ever used for a request.
        if legacy:
            profiles[-1]['resolved_api_key'] = resolve_historical_api_key(profile.get('api_key'))
        else:
            profiles[-1]['resolved_api_key'] = resolve_client_api_key(profile)
    identity = {'algorithm': REVIEW_ALGORITHM_VERSION, 'profiles': profiles,
        'model_binding': get_run_model_binding(client, model_name),
        'review_response_contract': get_review_response_contract(params),
        'params': {field.name: getattr(params, field.name) for field in fields(params) if field.compare
                   and (field.name != 'literal_source_preserving' or params.literal_source_preserving)
                   and (field.name != 'review_labels_only' or params.review_labels_only)},
        'context_window': args.context_window, 'dedupe_speakers': args.dedupe_speakers,
        'merge_narrators': generation_config.get('merge_narrators', False),
        'batch_size': batch_size,
        'aliases': (companions.get('aliases') if companions is not None
                    else get_review_sidecar_identity(args.alias_registry)),
        'voice_config': (companions.get('voice') if companions is not None
                         else get_review_sidecar_identity(args.remap_voice_config))}
    # Add the key only when opted in, so default (0) configs keep the exact
    # same receipt identity as before this setting existed.
    if target_chars:
        identity['review_target_chars'] = target_chars
    # The default (entries mode) already varies context_window in the identity
    # above. Characters mode is new, so its keys are added only when selected.
    context_mode, context_value = get_review_context_from_args(args)
    if context_mode == CONTEXT_MODE_CHARS:
        identity['context_mode'] = context_mode
        identity['context_chars'] = context_value
    # A backward ("hindsight") pass is a different review even when every
    # other setting matches: add a direction key only for it, so a forward
    # checkpoint/receipt can never validate a backward run while the default
    # and forward identity stay byte-identical to before this key existed.
    if getattr(args, 'review_pass', 'forward') == 'backward':
        identity['review_pass'] = 'backward'
    if source_text is not None or is_review_source_span_script(entries):
        identity['algorithm'] = REVIEW_SOURCE_SPAN_ALGORITHM_VERSION
        identity['review_source_sha256'] = (get_review_entries_fingerprint(source_text)
                                            if source_text is not None else None)
    # Bind the bracket-role prompt rule only for books that carry bracket_role
    # rows so plain books keep their exact default fingerprint while bracket
    # books never resume or reuse a pre-fix checkpoint/receipt (#2989).
    if _has_bracket_role_entries(entries):
        identity['review_bracket_role_rule'] = REVIEW_BRACKET_ROLE_RULE
    # The same for section narrators (#4258). The rows themselves are bound by
    # the source digest, as a bracket role is.
    if get_saved_row_narrators(entries) is not None:
        identity['review_pov_rule'] = REVIEW_POV_RULE
    if prompt_language_pack is not None:
        identity[PROMPT_LANGUAGE_PACK_KEY] = prompt_language_pack
    if not legacy:
        # Bind the current identity to the credential that actually goes on the
        # wire. Rotating a referenced secret must invalidate receipts and
        # checkpoints, even when the profile config text did not change. The
        # historical digest keeps the old shape so pre-fix evidence can still be
        # matched when equivalence is provable.
        identity['wire_authorization_digest_v1'] = [
            _wire_authorization_digest(p)
            for p in (llm_config, get_failover_llm_config(config))]
    # Store only a digest, never profile credentials or private headers.
    return get_review_entries_fingerprint(get_run_fingerprint_identity(identity))


def _legacy_dispatch_is_equivalent(profile):
    """True when the old digest's credential cannot have changed dispatch.

    The fingerprint identity drops ``failover_used``, so neither a receipt nor a
    checkpoint can prove a secondary was unused. Equivalence of the effective
    Authorization is the only portable evidence: a Manual profile sends no SDK
    key at all, and an explicit header wins over an unrelated api_key in both
    eras. A changed secondary credential must refuse, not be excused by this
    run's client flag.
    """
    profile = profile or {}
    if profile.get("transport") == "manual":
        # Manual dispatches no HTTP at all: a retained Authorization header is
        # inert, even if it is still an env reference or ambiguously spelled.
        return True
    if not is_authorization_header_unambiguous(profile):
        return False
    if has_unresolved_authorization_reference(profile):
        return False
    try:
        explicit = get_explicit_authorization(profile)
        historical = explicit
        if historical is None:
            key = resolve_historical_api_key(profile.get("api_key"))
            historical = f"Bearer {key}" if key else None
        return historical == get_effective_authorization(profile)
    except Exception:
        return False


def get_legacy_review_fingerprint(config, llm_config, params, args, client, model_name,
                                  source_text=None, *, entries=(), companions=None,
                                  prompt_language_pack=None):
    """The historical credential digest for the current contract, else None.

    ``resolve_client_api_key`` replaced the old resolver in the receipt. The old
    digest can be reused only when it describes the same dispatched credential:
    a Manual primary sends no SDK key, and an unchanged (or explicitly headed)
    secondary has the same credential in both eras. A changed secondary could
    have received the historical ambient key, and the digest cannot prove it was
    unused, so refuse. No historical credential reaches a client, probe or log.
    """
    primary = llm_config or {}
    if not _legacy_dispatch_is_equivalent(primary):
        return None
    secondary = get_failover_llm_config(config)
    if secondary and not _legacy_dispatch_is_equivalent(secondary):
        return None
    try:
        historical_digest = get_completed_review_fingerprint(
            config, llm_config, params, args, client, model_name, source_text,
            entries=entries, legacy=True, companions=companions,
            prompt_language_pack=prompt_language_pack)
        current_digest = get_completed_review_fingerprint(
            config, llm_config, params, args, client, model_name, source_text,
            entries=entries, companions=companions,
            prompt_language_pack=prompt_language_pack)
    except Exception:
        return None
    return historical_digest if historical_digest != current_digest else None


def get_review_settings_fingerprint(config, llm_config, params, args, client, model_name,
                                     source_text, entries, *, prompt_language_pack=None):
    """Direction- and companion-invariant identity of the execution settings.

    A backward pass is the same review under a different direction label, and a
    shared registry can legitimately evolve across a batch. Neither may change
    the answer to "was this the same model and settings?". Model, prompts,
    batching and source identity still participate, so changing any of them
    invalidates both directions.
    """
    neutral = copy.copy(args)
    neutral.review_pass = 'forward'
    neutral.alias_registry = None
    neutral.remap_voice_config = None
    return get_completed_review_fingerprint(
        config, llm_config, params, neutral, client, model_name, source_text,
        entries=entries, prompt_language_pack=prompt_language_pack)


REVIEW_EDIT_COUNTERS = ('text_changed', 'speaker_changed', 'instruct_changed', 'annotations_changed',
                        'entries_changed', 'entries_added', 'entries_removed')


def get_review_companion_identity(args):
    """Post-publication identity of the shared registry/voice companions."""
    return {
        'aliases': get_review_sidecar_identity(getattr(args, 'alias_registry', None)),
        'voice': get_review_sidecar_identity(getattr(args, 'remap_voice_config', None)),
    }


def get_published_companion_identity(args, dedupe_map, registry_staging, proof=None,
                                      fallback=None):
    """Companion digests from the exact bytes the publisher committed.

    Only a publication proof captured under the publisher's locks is trusted.
    On the standalone write path the caller supplies the companion snapshot
    taken at the start of this run; a mutable path is never re-read after the
    output commit to lend its identity to a fact.
    """
    if proof is not None and isinstance(getattr(proof, 'companions', None), dict):
        return dict(proof.companions)
    if fallback is not None:
        return dict(fallback)
    return get_review_companion_identity(args)


def get_coherent_output_snapshot(output_path, expected_sha256=None):
    """Return (digest, count, exact bytes) from one read of the current output.

    The exact bytes are the authentication anchor for completion reuse: a later
    read that re-hashes to the same entry digest is not proof that nothing was
    edited (key order does not change the digest), so reuse must compare bytes.
    When the input and output are the same file, ``expected_sha256`` is the
    digest of the input observation; a disagreement means the file changed
    between observations and no completion may be inferred from that pair.
    """
    try:
        with open(output_path, 'rb') as stream:
            raw = stream.read()
        published = _loads_bounded_json(raw.decode('utf-8'))
        if not isinstance(published, list) or not published:
            return None
        digest = get_review_entries_fingerprint(published)
    except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
        return None
    if expected_sha256 is not None and digest != expected_sha256:
        return None
    return digest, len(published), raw


def get_reusable_review_completion(input_path, output_path, input_sha256, output_sha256,
                                   fingerprint, legacy_fingerprints, direction, companions,
                                   *, settings_fingerprint=None, backward_fingerprint=None,
                                   output_entry_count=None):
    """Return (matched, reason, summary, unverified, legacy_fact) from the receipt.

    The child is the only authority on execution identity. A fact is accepted
    only when strict-valid, bound to these exact paths, the current published
    bytes/companions and the current settings, and not superseded by an active
    same-direction checkpoint. A forward completion is additionally preserved
    across a shared-registry transition only through a backward proof bound to
    that exact forward publication, the exact requested paths and source, the
    current output layout, the backward execution identity and the companions.
    """
    acceptable = {fingerprint, *(item for item in legacy_fingerprints if isinstance(item, str))}
    in_place = is_review_same_file(input_path, output_path)
    document = load_review_receipt_document(output_path)
    checkpoint_path = get_review_progress_paths(output_path)[0]

    def read_checkpoint():
        # Canonical replay: an indexed delta checkpoint stores its current state
        # in shards, so a raw read of the header cannot authenticate a run.
        try:
            return _load_bounded_checkpoint_document(checkpoint_path)
        except (OSError, ValueError, TypeError):
            return None

    def with_counts(fact):
        return {**fact['summary'], 'entries_before': fact.get('entries_before', 0),
                'entries_after': fact.get('entries_after', 0)}

    def direct_hit(fact, checkpoint):
        if fact is None or (checkpoint is not None
                and checkpoint.get('execution_sha256') in acceptable):
            return False
        if (not is_review_recorded_path(fact.get('input_path'), input_path)
                or not is_review_recorded_path(fact.get('output_path'), output_path)
                or fact.get('fingerprint') not in acceptable
                or fact.get('settings_fingerprint') != settings_fingerprint
                or fact.get('output_sha256') != output_sha256
                or fact.get('companions') != companions):
            return False
        if not in_place and fact.get('input_sha256') != input_sha256:
            return False
        return True

    def bound_to_forward(proof, forward, *, completed):
        """Validate a backward proof against this exact forward request.

        The forward fact must name the requested paths; the backward proof must
        carry its own source digest (the bytes it consumed, separate from the
        forward output digest), the current output layout, the backward
        execution identity and the same companions. Nothing may be inferred
        from a mutable path re-read after either pass published.
        """
        if not isinstance(proof, dict) or not isinstance(forward, dict):
            return False
        if in_place and output_sha256 is None:
            return False
        if not completed and not are_review_checkpoint_coordinates_valid(
                proof, validate_lengths=False):
            return False
        if (not is_review_recorded_path(forward.get('input_path'), input_path)
                or not is_review_recorded_path(forward.get('output_path'), output_path)):
            return False
        if (proof.get('settings_fingerprint') != forward.get('settings_fingerprint')
                or settings_fingerprint is None
                or proof.get('settings_fingerprint') != settings_fingerprint
                or proof.get('consumed_forward_sha256') != forward.get('output_sha256')
                or proof.get('consumed_forward_fingerprint') != forward.get('fingerprint')):
            return False
        if proof.get('companions') != companions:
            return False
        proof_execution = (proof.get('fingerprint') if completed
                           else proof.get('execution_sha256'))
        if proof_execution is None or proof_execution != backward_fingerprint:
            return False
        proof_source = proof.get('input_sha256') if completed else proof.get('source_sha256')
        if proof_source != forward.get('output_sha256'):
            # A published partial backward restart keeps its original source
            # digest separately; the validated parent pair identifies the same
            # forward publication even after the in-place bytes moved on.
            if (proof.get('parent_publication_sha256') != forward.get('output_sha256')
                    or proof.get('consumed_forward_sha256') != forward.get('output_sha256')
                    or proof.get('consumed_forward_fingerprint') != forward.get('fingerprint')):
                return False
        if in_place:
            # An explicit in-place partial backward publishes its edited prefix.
            # Its digest and validated layout must match the checkpoint while
            # the forward parent stays bound separately by proof_source.
            retained = proof.get('all_corrected') or []
            accepted = proof.get('accepted_output_count', len(retained))
            published_partial = (not completed
                and is_sha256(proof.get('output_sha256'))
                and input_sha256 == proof.get('output_sha256')
                and output_entry_count is not None
                and type(accepted) is int and 0 <= accepted <= output_entry_count
                and sum(proof.get('batch_lengths') or []) == accepted)
            if (not published_partial
                    and input_sha256 != (proof.get('output_sha256') if completed else proof_source)):
                return False
        else:
            if input_sha256 != forward.get('input_sha256'):
                return False
            if output_sha256 != (proof.get('output_sha256') if completed else proof_source):
                return False
        if completed:
            if proof.get('output_sha256') != output_sha256:
                return False
            parent_count = proof.get('parent_entry_count', proof.get('entries_before'))
            if output_entry_count is not None and (
                    parent_count != forward.get('entries_after')
                    or proof.get('entries_after') != output_entry_count):
                return False
        return True

    checkpoint = read_checkpoint()
    fact = get_durable_review_fact(document, direction)
    if direct_hit(fact, checkpoint):
        return True, f'verified {direction} review is still bound to this book', with_counts(fact), \
            fact['summary']['accounting_unverified'], None

    if direction == 'forward' and fact is not None:
        backward = get_durable_review_fact(document, 'backward')
        if (backward is not None and backward_fingerprint is not None
                and bound_to_forward(backward, fact, completed=True)):
            return True, 'verified backward pass consumed this forward publication', \
                with_counts(fact), fact['summary']['accounting_unverified'], None
        if checkpoint is not None and bound_to_forward(checkpoint, fact, completed=False):
            return True, 'verified backward checkpoint consumes this forward publication', \
                with_counts(fact), fact['summary']['accounting_unverified'], None

    facts = document.get('facts') if isinstance(document, dict) else None
    if not isinstance(facts, dict) or not facts:
        matched, reason, identity = read_validated_completed_review(
            input_path, output_path, input_sha256, fingerprint, legacy_fingerprints,
            companions=companions)
        recorded_direction = document.get('review_pass', 'forward') if isinstance(document, dict) else None
        if matched and recorded_direction == direction:
            resolved = resolve_legacy_review_fact(
                input_path, output_path, identity['input_sha256'], identity['output_sha256'],
                fingerprint, direction, companions=identity['companions'],
                settings_fingerprint=settings_fingerprint,
                entries_after=identity['output_entry_count'] or 0)
            return True, reason + ' (legacy proof; original counts unavailable)', \
                with_counts(resolved), True, resolved
    return False, 'no verified completion for this direction', None, False, None


def get_review_edit_counts(stats, *, required=True):
    """Read native edit counters without coercing unavailable values to zero."""
    for key in REVIEW_EDIT_COUNTERS:
        if key in stats and (type(stats[key]) is not int or stats[key] < 0):
            raise ValueError(f"Saved review counter {key} is unreadable; checkpoint preserved.")
    if any(key not in stats for key in REVIEW_EDIT_COUNTERS):
        if required:
            raise ValueError("Saved review edit counters are unavailable; checkpoint preserved.")
        return None
    return {key: stats[key] for key in REVIEW_EDIT_COUNTERS}


def are_review_checkpoint_coordinates_valid(data, validate_lengths=True):
    """One structural check for every persisted coordinate before any use.

    A missing length list keeps the legacy single-batch rebuild path. Present
    lengths, source offsets and failed-batch indices must be typed and coherent
    with their container before they may drive a slice, rewind or reuse proof.
    """
    count = data.get('completed_batches')
    corrected = data.get('all_corrected')
    if type(count) is not int or count < 0 or not isinstance(corrected, list):
        return False
    if count == 0 and corrected:
        return False
    lengths = data.get('batch_lengths')
    if lengths is not None:
        if not isinstance(lengths, list):
            return False
        if any(type(length) is not int or length < 0 for length in lengths):
            return False
        historic_count = data.get('historic_batch_count')
        expected_lengths = (count - historic_count + 1
                            if type(historic_count) is int and historic_count > 0
                            else count)
        if lengths and len(lengths) != expected_lengths:
            return False
        if validate_lengths and lengths and sum(lengths) != len(corrected):
            return False
    offsets = data.get('source_offsets')
    if offsets is not None:
        historic = data.get('historic_batch_count')
        expected_offsets = (count - historic + 1
                            if type(historic) is int and historic > 0 else count)
        if (not isinstance(offsets, list) or len(offsets) != expected_offsets
                or any(type(offset) is not int or offset <= 0 for offset in offsets)
                or offsets != sorted(offsets)):
            return False
    failed = data.get('failed_batches')
    if failed is not None:
        if (not isinstance(failed, list) or len(set(map(str, failed))) != len(failed)
                or any(type(index) is not int or index < 1 or index > count
                       for index in failed)):
            return False
    return True


def is_review_checkpoint_evidence_valid(data, *, source_rows=None, published_rows=None,
                                        review_windows=None, batch_size=None):
    """Validate the whole checkpoint against real source windows or output prefix.

    Original-source coordinates and published-output coordinates are separate:
    source offsets must match the canonical windows for the completed batches,
    while published coordinates must agree with the retained output prefix and
    the saved interior batch contributions. Missing/unknown historic lengths are
    tolerated only where a cumulative boundary is provable.
    """
    if not are_review_checkpoint_coordinates_valid(data, validate_lengths=False):
        return False
    count = data['completed_batches']
    corrected = data['all_corrected']
    lengths = data.get('batch_lengths') or []
    offsets = data.get('source_offsets')
    accounting = data.get('review_accounting')
    historical = data.get('historic_batch_count')
    expected_lengths = (count - historical + 1
                        if type(historical) is int and historical > 0 else count)
    source_digest = _entries_fingerprint(source_rows) if source_rows is not None else None
    in_source_space = (source_digest is not None
                       and source_digest == data.get('source_sha256')
                       and source_digest != data.get('output_sha256'))
    if in_source_space:
        if count == 0:
            return True
        if not offsets or len(offsets) != expected_lengths:
            return False
        if review_windows and len(offsets) == count:
            expected = [end for _start, end in review_windows[:count]]
            if len(expected) != count or offsets != expected:
                return False
        retained = data.get('retained_sha256')
        if is_sha256(retained):
            if retained != get_review_entries_fingerprint(corrected):
                return False
        else:
            # Older writers may carry a publication digest even when they
            # did not record individual batch lengths. Resume only if it
            # proves the retained rows assembled with the remaining source.
            recorded_sha = data.get('output_sha256')
            if not is_sha256(recorded_sha):
                return False
            assert source_rows is not None
            assembled = corrected + source_rows[offsets[-1]:]
            if get_review_entries_fingerprint(assembled) != recorded_sha:
                return False
    if published_rows is not None and not in_source_space:
        if not lengths:
            # Unknown historic output prefix: the retained rows are still the
            # provable cumulative boundary of the published output.
            return (bool(offsets) and len(offsets) == count
                    and _entries_fingerprint(corrected)
                    == _entries_fingerprint(published_rows[:len(corrected)]))
        total = sum(lengths)
        if total != len(corrected) or total > len(published_rows):
            return False
        if (_entries_fingerprint(corrected)
                != _entries_fingerprint(published_rows[:total])):
            return False
    contributions = data.get('review_batch_contributions')
    failed = set(data.get('failed_batches') or [])
    outcomes = data.get('batch_outcomes')
    structured = (isinstance(contributions, list) and len(contributions) == count
                  and all(isinstance(row, dict) and type(row.get('output_length')) is int
                          and (offsets is None or type(row.get('source_end')) is int)
                          for row in contributions))
    unowned = isinstance(accounting, dict) and accounting.get('mode') == 'unowned'
    if (lengths and not structured and (outcomes is not None or unowned)
            and (count > 1 or failed) and historical is None):
        return False
    if failed and outcomes is None and unowned:
        return False
    accounting = data.get('review_accounting')
    recorded_failures = (data.get('total_stats') or {}).get('batches_failed', 0)
    if ((failed or recorded_failures) and outcomes is None and isinstance(accounting, dict)
            and recorded_failures != len(failed)):
        return False
    if failed and outcomes is None and isinstance(accounting, dict) and structured:
        first_zero = next((index + 1 for index, row in enumerate(contributions)
                           if all(not row.get(key, 0) for key in REVIEW_EDIT_COUNTERS)), None)
        if first_zero is not None and first_zero != min(failed):
            return False
    if structured:
        # These contributions can corroborate the cumulative retained
        # boundary even when an older checkpoint omits batch_lengths. Do
        # not use them as replacement rewind coordinates.
        contribution_lengths = [row['output_length'] for row in contributions]
        if (len(contribution_lengths) != expected_lengths
                or any(length < 0 for length in contribution_lengths)
                or sum(contribution_lengths) != len(corrected)
                or (lengths and lengths != contribution_lengths)):
            return False
        for index, row in enumerate(contributions):
            if offsets is not None and row['source_end'] != offsets[index]:
                return False
        if outcomes is not None:
            if (not isinstance(outcomes, list) or len(outcomes) != count
                    or any(status not in ('ok', 'failed', 'skipped') for status in outcomes)
                    or {i + 1 for i, status in enumerate(outcomes) if status == 'failed'}
                    != failed):
                return False
    return True


def is_review_accounting_coordinates(count, offsets, lengths, source_count, output_count):
    if (type(count) is not int or count < 0 or type(source_count) is not int or source_count < 0
            or not isinstance(offsets, list) or not isinstance(lengths, list)
            or len(offsets) != count or len(lengths) != count
            or any(type(value) is not int or value < 0 for value in offsets + lengths)):
        return False
    return (all(left < right for left, right in zip([0] + offsets, offsets))
            and (not offsets or offsets[-1] <= source_count)
            and sum(lengths) == output_count)


def get_review_contribution(source_end, output_length, counts):
    return {'source_end': source_end, 'output_length': output_length, **counts}


def get_review_checkpoint_accounting(data, entries, keep_count, *, migrated=False):
    """Bind counters before native rewind, independently of content acceptance."""
    counts = get_review_edit_counts(data['total_stats'], required=False)
    source_hash = _entries_fingerprint(entries)
    same_source = source_hash == data.get('source_sha256')
    count, lengths = data['completed_batches'], data['batch_lengths']
    offsets = data.get('source_offsets')
    old = data.get('review_accounting')
    rows = data.get('review_batch_contributions')
    valid = (counts is not None and isinstance(old, dict) and type(old.get('version')) is int
             and old.get('version') == 1 and isinstance(old.get('source_sha256'), str)
             and old.get('mode') == 'owned' and type(old.get('inherited_unverified')) is bool
             and old.get('source_sha256') == data.get('source_sha256')
             and type(keep_count) is int and 0 <= keep_count <= count
             and all(type(index) is int and 1 <= index <= count for index in data['failed_batches'])
             and is_review_accounting_coordinates(count, offsets, lengths,
                 old.get('source_entry_count'), len(data['all_corrected']))
             and isinstance(rows, list) and len(rows) == count)
    inherited = old.get('inherited') if isinstance(old, dict) else None
    if valid:
        if not isinstance(inherited, dict):
            valid = False
        else:
            try:
                valid = (set(inherited) == set(REVIEW_EDIT_COUNTERS)
                         and get_review_edit_counts(inherited) is not None)
                for index, row in enumerate(rows):
                    valid = (valid and isinstance(row, dict)
                             and set(row) == set(REVIEW_EDIT_COUNTERS) | {'source_end', 'output_length'}
                             and type(row['source_end']) is int and type(row['output_length']) is int
                             and row['source_end'] == offsets[index]
                             and row['output_length'] == lengths[index]
                             and get_review_edit_counts(row) is not None
                             and (index + 1 not in data['failed_batches']
                                  or not any(row[key] for key in REVIEW_EDIT_COUNTERS)))
                valid = valid and all(inherited[key] + sum(row[key] for row in rows) == counts[key]
                                      for key in REVIEW_EDIT_COUNTERS)
            except (KeyError, TypeError, ValueError):
                valid = False
    if same_source and valid and old['source_entry_count'] != len(entries):
        valid = False
    if valid and same_source and isinstance(inherited, dict):
        contributions = copy.deepcopy(rows[:keep_count])
        inherited = dict(inherited)
        counts = {key: inherited[key] + sum(row[key] for row in contributions)
                  for key in REVIEW_EDIT_COUNTERS}
        owned = True
    else:
        # Incoming output already contains ALL prior edits, even past a failure.
        # Legacy counters have no removable ownership; retain them as inherited.
        inherited = dict(counts or {})
        incoming_offsets = offsets
        if not same_source:
            incoming_offsets, end = [], 0
            for length in lengths:
                if type(length) is not int or length < 0:
                    break
                end += length
                incoming_offsets.append(end)
        owned = (counts is not None and type(keep_count) is int and 0 <= keep_count <= count
                 and (keep_count == 0 or
            is_review_accounting_coordinates(count, incoming_offsets, lengths,
                                              len(entries), len(data['all_corrected']))))
        zero = {key: 0 for key in REVIEW_EDIT_COUNTERS}
        can_record = (owned or (counts is not None and len(incoming_offsets) >= keep_count
                                and len(lengths) >= keep_count
                                and all(type(length) is int for length in lengths[:keep_count])))
        contributions = ([get_review_contribution(incoming_offsets[i], lengths[i], zero)
                           for i in range(keep_count)] if can_record else [])
    metadata = {'version': 1, 'mode': 'owned' if owned else 'unowned',
                'source_sha256': source_hash, 'source_entry_count': len(entries),
                'inherited': inherited,
                'inherited_unverified': bool(migrated or not valid
                    or old.get('inherited_unverified', False))}
    return metadata, contributions, counts


def get_review_runtime_accounting(checkpoint, source_hash, source_count, total_stats,
                                  source_offsets, batch_lengths, output_count):
    counts = get_review_edit_counts(total_stats)
    metadata = (checkpoint['review_accounting'] if checkpoint else
        {'version': 1, 'mode': 'owned', 'source_sha256': source_hash,
         'source_entry_count': source_count,
         'inherited': {key: 0 for key in REVIEW_EDIT_COUNTERS}, 'inherited_unverified': False})
    return {'metadata': copy.deepcopy(metadata),
            'contributions': copy.deepcopy(checkpoint['review_batch_contributions']) if checkpoint else [],
            'totals': counts, 'source_offsets': list(source_offsets),
            'batch_lengths': list(batch_lengths), 'output_count': output_count}


def get_saved_review_accounting(accounting, data):
    """Project one native per-batch counter update; never split an unknown delta."""
    counts = get_review_edit_counts(data['total_stats'])
    metadata = copy.deepcopy(accounting['metadata'])
    rows = copy.deepcopy(accounting['contributions'])
    previous = len(accounting['batch_lengths'])
    current = data['completed_batches']
    owned = (metadata['mode'] == 'owned' and len(rows) == previous
             and metadata['source_sha256'] == data['source_sha256']
             and is_review_accounting_coordinates(current, data['source_offsets'], data['batch_lengths'],
                     metadata['source_entry_count'], len(data['all_corrected']))
             and data['source_offsets'][:previous] == accounting['source_offsets']
             and data['batch_lengths'][:previous] == accounting['batch_lengths']
             and sum(data['batch_lengths'][:previous]) == accounting['output_count'])
    if owned and current == previous:
        owned = counts == accounting['totals']
    elif owned and current == previous + 1:
        delta = {key: counts[key] - accounting['totals'][key] for key in REVIEW_EDIT_COUNTERS}
        owned = (all(value >= 0 for value in delta.values())
                 and (current not in data['failed_batches'] or not any(delta.values())))
        if owned:
            rows.append(get_review_contribution(data['source_offsets'][-1],
                                                data['batch_lengths'][-1], delta))
    else:
        owned = False
    if not owned:
        metadata.update(mode='unowned', inherited=counts, inherited_unverified=True)
        rows = []
    detached = {**data, 'review_accounting': metadata, 'review_batch_contributions': rows}
    return get_review_runtime_accounting(detached, data['source_sha256'],
        metadata['source_entry_count'], data['total_stats'], data['source_offsets'],
        data['batch_lengths'], len(data['all_corrected']))


def load_checkpoint(output_path, total_batches, batch_size, context_window, entries,
                    execution_sha256=None, legacy_execution_sha256=(),
                    input_sha256=None, input_entries=None, review_windows=None,
                    published_rows=None):
    """Return checkpoint dict if one exists and matches this run's parameters.

    If earlier batches failed (and were filled in with their original,
    unreviewed entries as a fallback), rewind the checkpoint to just before
    the earliest such failure so those batches get retried on this run
    instead of being permanently skipped. If an older checkpoint cannot
    prove the rewind boundary, review the current input from the beginning.

    `total_batches` can legitimately drift between runs - earlier batches may
    have added/removed entries (splits/merges), changing the total entry
    count - so a mismatch here no longer discards the checkpoint. Only
    `batch_size`/`context_window` and execution identity must match. Main
    always supplies the settings fingerprint, so unbound legacy checkpoints
    restart rather than silently mixing settings. The caller re-derives this run's
    `total_batches` from `len(all_corrected)` and the current entry count.
    """
    path = _checkpoint_path(output_path)
    if not os.path.exists(path):
        return None
    try:
        data = _load_bounded_checkpoint_document(path)
    except (ValueError, OSError):
        return None
    if not isinstance(data, dict):
        print("Invalid review checkpoint shape - starting fresh.")
        return None
    if (execution_sha256 is not None
            and data.get("execution_sha256") not in (execution_sha256, *legacy_execution_sha256)):
        print("Review checkpoint execution settings changed or are unbound - starting fresh.")
        return None
    if data.get("literal_source_policy") != get_literal_policy(entries):
        print("Review checkpoint literal-source policy changed - starting fresh.")
        return None
    if (data.get("batch_size") != batch_size or
            data.get("context_window") != context_window):
        print("Found a review checkpoint but parameters changed - starting fresh.")
        return None
    # Inherited source spans can normalize rows after the on-disk digest was
    # taken. Validate against the original input identity while keeping the
    # normalized rows for windows and inference.
    input_rows = input_entries if input_entries is not None else entries
    entries_sha256 = input_sha256 or _entries_fingerprint(input_rows)
    if entries_sha256 not in (data.get("source_sha256"),
                               data.get("output_sha256")):
        print("Review checkpoint source changed or has no fingerprint - starting fresh.")
        return None
    if (not isinstance(data.get("completed_batches"), int) or
            not isinstance(data.get("all_corrected"), list) or
            not isinstance(data.get("previous_tail"), (list, type(None))) or
            not isinstance(data.get("total_stats", {}), dict) or
            not isinstance(data.get("batch_lengths", []), list) or
            not isinstance(data.get("failed_batches", []), list)):
        print("Invalid review checkpoint fields - starting fresh.")
        return None
    published = published_rows
    if published is None:
        try:
            with open(output_path, encoding='utf-8') as stream:
                published = _loads_bounded_json(stream.read())
        except (OSError, ValueError, TypeError):
            published = None
    lengths_are_cursor = entries_sha256 != data.get("source_sha256")
    if (not are_review_checkpoint_coordinates_valid(data, validate_lengths=lengths_are_cursor)
            or not is_review_checkpoint_evidence_valid(
                data, source_rows=input_rows, published_rows=published,
                review_windows=review_windows)):
        print("Review checkpoint coordinates are inconsistent - starting fresh.")
        return None
    offsets = data.get("source_offsets")
    historic = data.get('historic_batch_count')
    expected_offsets = (data["completed_batches"] - historic + 1
                        if type(historic) is int and historic > 0
                        else data["completed_batches"])
    if offsets is not None and (
            not isinstance(offsets, list) or len(offsets) != expected_offsets
            or any(not isinstance(offset, int) or isinstance(offset, bool) or offset < 0 for offset in offsets)
            or offsets != sorted(offsets)
            or (entries_sha256 == data.get("source_sha256")
                and offsets and offsets[-1] > len(input_rows))):
        print("Invalid review checkpoint source offsets - starting fresh.")
        return None
    if get_literal_policy(entries) is not None and (
            data["completed_batches"] or data["all_corrected"]):
        end = ((offsets[-1] if offsets else data["completed_batches"] * batch_size)
               if entries_sha256 == data.get("source_sha256")
               else len(data["all_corrected"]))
        prefix = " ".join(entry.get("text", "") for entry in input_rows[:end])
        if not audit_literal_words(prefix, data["all_corrected"])["passed"]:
            print("Literal review checkpoint changed narration - starting fresh.")
            return None
    if data.get("total_batches") != total_batches:
        print("Note: entry count changed since the checkpoint was saved "
              "(earlier batches added/removed entries) - resuming from the "
              "saved progress anyway.")

    data.setdefault("batch_lengths", [])
    data.setdefault("failed_batches", [])
    data.setdefault("total_stats", {})
    data["total_stats"].setdefault("batches_skipped_vram", 0)
    migrated_counts = any(key not in data['total_stats'] for key in ('entries_changed', 'annotations_changed'))
    data['total_stats'].setdefault('annotations_changed', 0)
    data["total_stats"].setdefault("entries_changed", 0)

    failed_batches = sorted(data["failed_batches"])
    batch_lengths = data["batch_lengths"]
    completed_batches = data["completed_batches"]
    if len(batch_lengths) != completed_batches:
        # Consumed-input offsets are NOT output lengths: a split and a merge
        # can cancel out while every interior boundary is wrong. Only a single
        # accepted batch has a provable boundary; with several, no per-batch
        # output lengths may be inferred from source coordinates at all.
        data.setdefault('accepted_output_count', len(data['all_corrected']))
        offsets = data.get("source_offsets")
        if (isinstance(offsets, list) and len(offsets) == completed_batches
                and all(type(value) is int and 0 <= value <= len(input_rows)
                        for value in offsets)):
            rebuilt = [offset - (offsets[index - 1] if index else 0)
                       for index, offset in enumerate(offsets)]
            if (completed_batches == 1 and all(length > 0 for length in rebuilt)
                    and sum(rebuilt) == len(data["all_corrected"])):
                batch_lengths = rebuilt
                data["batch_lengths"] = rebuilt
            elif (completed_batches > 0 and not batch_lengths
                    and len(data["all_corrected"]) > 0):
                # Historic per-batch output lengths are unknown; the retained
                # prefix still proves a cumulative boundary. Keep that boundary
                # and the number of historic batches separately so a later save
                # can align new per-batch lengths with the completed count
                # without inventing interior splits.
                data['historic_prefix_count'] = len(data['all_corrected'])
                data['historic_batch_count'] = completed_batches
                migrated_counts = True
    if failed_batches and len(batch_lengths) != completed_batches:
        print("Review checkpoint cannot locate the failed batch safely - starting fresh.")
        return None
    keep_count = (max(0, failed_batches[0] - 1)
                  if failed_batches and len(batch_lengths) == completed_batches else completed_batches)
    metadata, contributions, counts = get_review_checkpoint_accounting(
        data, input_rows, keep_count, migrated=migrated_counts)
    data['review_accounting'] = metadata
    data['review_batch_contributions'] = contributions
    if counts is not None:
        data['total_stats'].update(counts)
    if metadata['inherited_unverified']:
        print('WARNING: ' + get_review_accounting_warning({'accounting_unverified': True}))
    if failed_batches and len(batch_lengths) == completed_batches:
        retry_from = failed_batches[0]
        # Keep entries from all batches before the first failed one
        # retry_from is 1-indexed, so batch_lengths[:retry_from - 1] gives us
        # the lengths of batches 1 through (retry_from - 1)
        keep_count = max(0, retry_from - 1)
        keep_entries = sum(batch_lengths[:keep_count])
        all_corrected = data["all_corrected"][:keep_entries]
        data["all_corrected"] = all_corrected
        data["accepted_output_count"] = len(all_corrected)
        data["completed_batches"] = keep_count
        data["batch_lengths"] = batch_lengths[:keep_count]
        if "source_offsets" in data:
            data["source_offsets"] = data["source_offsets"][:keep_count]
        data["previous_tail"] = all_corrected[-2:] if all_corrected else None
        data["total_stats"]["batches_failed"] = max(
            0, data["total_stats"].get("batches_failed", 0) - len(failed_batches))
        data["failed_batches"] = []
        # Not persisted: tells this run's record it retries failures (#2729).
        data["rewound_failed_batches"] = len(failed_batches)
        plural = "es" if len(failed_batches) != 1 else ""
        print(f"Found {len(failed_batches)} previously-failed batch{plural} - "
              f"rewinding checkpoint to retry starting at batch {retry_from}.")

    return data


def save_checkpoint(output_path, completed_batches, total_batches, batch_size,
                     context_window, all_corrected, total_stats, previous_tail,
                     batch_lengths, failed_batches, source_sha256,
                     output_sha256=None, writer=None, source_offsets=None,
                     literal_policy=None, execution_sha256=None, accounting=None,
                      settings_fingerprint=None, consumed_forward_sha256=None,
                      consumed_forward_fingerprint=None, companions=None,
                      parent_input_sha256=None, parent_publication_sha256=None,
                      parent_entry_count=None, input_path=None, batch_outcomes=None,
                      historic_prefix_count=None, historic_batch_count=None,
                      original_entry_count=None):
    path = _checkpoint_path(output_path)
    data = {
        "input_path": os.path.abspath(input_path) if input_path else None,
        "execution_sha256": execution_sha256,
        "completed_batches": completed_batches,
        "total_batches": total_batches,
        "batch_size": batch_size,
        "context_window": context_window,
        "all_corrected": all_corrected,
        "total_stats": total_stats,
        "previous_tail": previous_tail,
        "batch_lengths": batch_lengths,
        "failed_batches": failed_batches,
        "source_sha256": source_sha256,
        "output_sha256": output_sha256,
        "source_offsets": list(source_offsets) if source_offsets is not None else
                          [(index + 1) * batch_size for index in range(completed_batches)],
        "settings_fingerprint": settings_fingerprint,
        "consumed_forward_sha256": consumed_forward_sha256,
        "consumed_forward_fingerprint": consumed_forward_fingerprint,
        "parent_input_sha256": parent_input_sha256,
        "parent_publication_sha256": parent_publication_sha256,
        "parent_entry_count": parent_entry_count,
        "batch_outcomes": list(batch_outcomes) if batch_outcomes is not None else None,
        "historic_prefix_count": historic_prefix_count,
        "historic_batch_count": historic_batch_count,
        "retained_sha256": get_review_entries_fingerprint(all_corrected),
        "original_entry_count": original_entry_count,
        "companions": dict(companions) if companions is not None else None,
    }
    data["accepted_source_offset"] = data["source_offsets"][-1] if data["source_offsets"] else 0
    data["accepted_output_count"] = len(all_corrected)
    if literal_policy is not None:
        data["literal_source_policy"] = literal_policy
    updated_accounting = None
    if accounting is not None:
        updated_accounting = get_saved_review_accounting(accounting, data)
        data['review_accounting'] = updated_accounting['metadata']
        data['review_batch_contributions'] = updated_accounting['contributions']
    # Use atomic_json_write for consistent cross-platform behavior with Windows retry logic
    try:
        if writer is not None:
            writer.save_checkpoint(data, compact=output_sha256 is not None)
        else:
            with file_lock(path):
                atomic_json_write(data, path, allow_nonatomic_fallback=False)
    except OSError as e:
        if e.errno == errno.EXDEV:
            # The strict writer refused a cross-device publish; copying instead
            # would make publication non-atomic. Stop here, before any output is
            # published, rather than continue with a checkpoint that may not
            # exist. Every individual atomic write here publishes or leaves its
            # target untouched, so the last good checkpoint stays resumable.
            record_failure('review_checkpoint_write_exdev', e, task='review',
                           resource=path, operation='save_checkpoint')
            raise OSError(errno.EXDEV,
                f"Review stopped: the checkpoint could not be written atomically at {get_safe_file_name(path)} "
                f"(errno {errno.EXDEV}, EXDEV cross-device link). Keep the data directory "
                "on one filesystem, then retry. No output was published; the last good "
                "checkpoint is retained for resume.") from e
        # If checkpoint save fails (e.g., disk full, permission denied),
        # log the error but don't crash the review process
        print(f"WARNING: Failed to save checkpoint: {get_safe_error(e)}. Review will continue but resume may not work.")
    # Advance the attempted boundary even on I/O failure, since review continues.
    return updated_accounting


def clear_checkpoint(output_path):
    """Retire the checkpoint and its owned epochs under the canonical lock."""
    path = _checkpoint_path(output_path)
    if os.path.exists(path) or len(get_generation_checkpoint_artifacts(path)) > 1:
        try:
            # Use file_lock to coordinate with concurrent reads/writes
            with file_lock(path):
                remove_generation_shard_checkpoint(path, locked=True)
        except (TimeoutError, OSError) as e:
            # If the file is still there, removal genuinely failed (lock
            # contention or e.g. permission error) - warn, since a stale
            # checkpoint can make the next run resume from the wrong place.
            if os.path.exists(path) or len(get_generation_checkpoint_artifacts(path)) > 1:
                print(f"WARNING: Failed to clear checkpoint {get_safe_file_name(path)}: {get_safe_error(e)}. "
                      "Stale checkpoint artifacts may remain.")


def get_review_resume_source_offsets(checkpoint, entries, batch_size, input_sha256=None):
    """Return consumed-input offsets in the coordinate space of this input."""
    if not checkpoint:
        return []
    count = checkpoint["completed_batches"]
    current = input_sha256 or _entries_fingerprint(entries)
    if current == checkpoint.get("source_sha256"):
        return list(checkpoint.get("source_offsets") or
                    [min(len(entries), (index + 1) * batch_size) for index in range(count)])
    lengths = checkpoint["batch_lengths"]
    if len(lengths) == count:
        offsets, consumed = [], 0
        for length in lengths:
            consumed += length
            offsets.append(consumed)
        return offsets
    # A legacy checkpoint opened on its published output uses the retained
    # corrected prefix, whose size can differ from the consumed source rows.
    corrected_count = len(checkpoint["all_corrected"])
    offsets = [min(corrected_count, (index + 1) * batch_size) for index in range(count)]
    if offsets:
        offsets[-1] = corrected_count
    return offsets


def _load_resume_state(output_path, total_batches_estimate, batch_size, context_window,
                       entries, all_corrected, total_stats, execution_sha256=None,
                       legacy_execution_sha256=(), input_sha256=None, input_entries=None,
                       review_windows=None, published_rows=None):
    """Load a checkpoint (if any) and compute where this run should resume from.

    Shared by main()'s contextual and non-contextual review loops, which
    otherwise duplicate this checkpoint-load + resume_offset bookkeeping.

    Returns (all_corrected, total_stats, previous_tail, completed_batches,
    batch_lengths, failed_batches, resume_offset, checkpoint).
    """
    previous_tail = None
    completed_batches = 0
    batch_lengths = []
    failed_batches = []
    checkpoint = load_checkpoint(output_path, total_batches_estimate, batch_size,
                                 context_window, entries, execution_sha256=execution_sha256,
                                 legacy_execution_sha256=legacy_execution_sha256,
                                 input_sha256=input_sha256, input_entries=input_entries,
                                 review_windows=review_windows, published_rows=published_rows)
    if checkpoint:
        completed_batches = checkpoint["completed_batches"]
        all_corrected = checkpoint["all_corrected"]
        total_stats = checkpoint["total_stats"]
        # Failure and skip counts describe the run that wrote the checkpoint;
        # the failing batches are rewound for retry and must not brand a later,
        # successful resume as incomplete.
        total_stats["batches_skipped_vram"] = 0
        total_stats["batches_failed"] = 0
        total_stats["unreviewed_rows"] = 0
        total_stats["abort_stage"] = ""
        previous_tail = checkpoint["previous_tail"]
        batch_lengths = checkpoint["batch_lengths"]
        failed_batches = checkpoint["failed_batches"]

    source_offsets = get_review_resume_source_offsets(
        checkpoint, entries, batch_size, input_sha256=input_sha256)
    if checkpoint and all_corrected:
        consumed = source_offsets[-1] if source_offsets else None
        all_corrected = get_review_rows_bound_to_source_order(
            all_corrected, entries, source_limit=consumed)
    resume_offset = source_offsets[-1] if source_offsets else 0
    return (all_corrected, total_stats, previous_tail, completed_batches,
            batch_lengths, failed_batches, resume_offset, checkpoint)


def get_verified_retry_position(output_path, total_batches, batch_size, context_window,
                                entries, input_sha256, input_entries, execution_sha256,
                                legacy_execution_sha256=(), review_windows=(),
                                published_rows=None):
    """Return the verified input offset and next review batch number, if any.

    Uses the real loader (including delta recovery and rewind) and the same
    offset/windows validation as a fresh invocation, rather than trusting file
    existence or a speculative assembled-output digest.
    """
    stats = {key: 0 for key in REVIEW_EDIT_COUNTERS}
    try:
        (_corrected, _stats, _tail, completed, _lengths, _failed,
         resume_offset, checkpoint) = _load_resume_state(
            output_path, total_batches, batch_size, context_window, entries,
            [], stats, execution_sha256=execution_sha256,
            legacy_execution_sha256=legacy_execution_sha256,
            input_sha256=input_sha256, input_entries=input_entries,
            review_windows=review_windows, published_rows=published_rows)
    except (ValueError, OSError, TypeError):
        return None
    if not checkpoint:
        return None
    try:
        remaining = get_review_remaining_windows(review_windows, entries, resume_offset)
    except ReviewResumeMisaligned:
        return None
    if remaining:
        return remaining[0][0], completed + 1
    return resume_offset, None


# ── Speaker de-duplication (merge aliases that are the same character) ──────────

SPEAKER_DEDUPE_SYSTEM_PROMPT = (
    "You are an expert at character identity resolution in narrated fiction. "
    "You are given the list of distinct SPEAKER labels found in an audiobook script, "
    "with a few sample lines for each. Some labels refer to the SAME character by "
    "different names (e.g. a first name vs full name vs an epithet like 'the old man' "
    "vs a title). Your job is to group labels that denote the same character and choose "
    "one canonical name for each group.\n\n"
    "Rules:\n"
    "- Only merge labels you are confident are the same individual. When in doubt, keep them separate.\n"
    "- NEVER merge distinct characters just because their names are similar.\n"
    "- NEVER merge a label that denotes MULTIPLE characters speaking together "
    "(e.g. 'LIO AND LEA', 'THE TWINS', 'NELORA/TIBBO (DUAL)', 'CROWD', 'CHORUS') into a single "
    "character. Leave any such combined/group label exactly as-is.\n"
    "- Disguises, nicknames, internal monologue, and alternate forms of ONE character DO merge "
    "(e.g. 'VUNARO (INTERNAL)'->'VUNARO', a nickname->the real name).\n"
    "- Keep NARRATOR as its own label; never merge it into a character.\n"
    "- Prefer the clearest proper name as the canonical (usually the most common full name).\n"
    "- If an EXISTING CANONICAL NAMES list is provided, reuse those exact canonical names "
    "when a label refers to one of them, so names stay consistent across books.\n\n"
    "Respond with ONLY a JSON object mapping every label that should change to its canonical "
    'name, like {"Kenji Sato": "KENJI", "the boy": "KENJI"}. Labels that are already canonical '
    "or have no merge must be omitted. No prose, no markdown."
)


def publish_standalone_review(script_path, output_path, output_entries, companions, *,
                              expected_sha256=None, expected_source=None,
                              staged_voice_bytes=None, staged_alias_bytes=None,
                              expected_companions=None):
    """Publish a standalone review under one destination lock with rollback."""
    from contextlib import ExitStack
    expected = expected_companions if isinstance(expected_companions, dict) else companions
    alias_path = (expected.get('aliases') or {}).get('path') if isinstance(expected, dict) else None
    voice_path = (expected.get('voice') or {}).get('path') if isinstance(expected, dict) else None
    with ExitStack() as locks:
        locks.enter_context(file_lock(output_path))
        if voice_path:
            locks.enter_context(file_lock(voice_path))
        if alias_path:
            locks.enter_context(file_lock(alias_path))
        if is_review_same_file(script_path, output_path):
            current = get_coherent_output_snapshot(
                output_path, expected_sha256=expected_sha256)
            if current is None:
                raise ValueError(
                    'The review input changed or could not be read. Retry from the current script.')
        for path, identity, staged in (
                (voice_path, expected.get('voice'), staged_voice_bytes),
                (alias_path, expected.get('aliases'), staged_alias_bytes)):
            if not path or not isinstance(identity, dict):
                continue
            observed = get_review_sidecar_identity(path)
            wanted = identity.get('sha256')
            if is_sha256(wanted):
                if not observed or observed.get('sha256') != wanted:
                    raise ValueError(f'Review companion changed during review: {get_safe_file_name(path)}')
            elif wanted is None and observed and observed.get('sha256') is not None:
                raise ValueError(f'Review companion was created during review: {get_safe_file_name(path)}')
        def read_original(path):
            if not path or not os.path.exists(path):
                return None
            with open(path, 'rb') as stream:
                return stream.read()
        original_output = read_original(output_path)
        if expected_source is not None:
            expected_bytes, expected_dev, expected_ino = expected_source
            try:
                observed = os.stat(output_path)
            except OSError as error:
                raise ValueError(
                    'The review input changed or could not be read. Retry from the current script.'
                ) from error
            if (original_output != expected_bytes
                    or (observed.st_dev, observed.st_ino) != (expected_dev, expected_ino)
                    or not is_review_same_file(script_path, output_path)):
                raise ValueError(
                    'The review input changed or could not be read. Retry from the current script.')
        original_voice = read_original(voice_path)
        original_alias = read_original(alias_path)
        # Persist checked recovery copies before touching any destination, so
        # rollback is a rename from durable staged bytes and does not need a
        # second successful write when storage is failing.
        recovery = str(output_path) + '.review_publication_recovery'
        os.makedirs(recovery, exist_ok=True)
        names = {}
        for name, path, payload in (('script.json', output_path, original_output),
                                    ('voice.json', voice_path, original_voice),
                                    ('aliases.json', alias_path, original_alias)):
            if payload is None:
                continue
            names[path] = os.path.join(recovery, name)
            _atomic_write_bytes(names[path], payload)
        committed = []
        try:
            atomic_json_write(output_entries, output_path, allow_nonatomic_fallback=False)
            committed.append(output_path)
            if staged_voice_bytes is not None and voice_path:
                atomic_json_write(staged_voice_bytes, voice_path, allow_nonatomic_fallback=False,
                                  **get_voice_config_write_options(staged_voice_bytes, voice_path))
                committed.append(voice_path)
            if staged_alias_bytes is not None and alias_path:
                atomic_json_write(staged_alias_bytes, alias_path,
                                  allow_nonatomic_fallback=False)
                committed.append(alias_path)
        except Exception as error:
            unrestored = []
            for path in reversed(committed):
                backup = names.get(path)
                try:
                    if backup is not None:
                        os.replace(backup, path)
                    else:
                        os.remove(path)
                except OSError:
                    unrestored.append(path)
            if unrestored:
                record_failure('review_publication_rollback_incomplete', error,
                               task='review', resource=output_path,
                               operation='publish_standalone_review')
                raise OSError(
                    f"Review publication failed and could not restore: {', '.join(unrestored)}. "
                    f"Durable originals remain in {recovery} for recovery.") from error
            try:
                os.rmdir(recovery)
            except OSError:
                pass
            raise
        for backup in names.values():
            try:
                if os.path.exists(backup):
                    os.remove(backup)
            except OSError:
                pass
        try:
            os.rmdir(recovery)
        except OSError:
            pass


def get_locked_sidecar_identity(path):
    """Identity read under the companion's own lock, for non-reporting writers."""
    if not path:
        return None
    with file_lock(path):
        return get_review_sidecar_identity(path)
REVIEW_BRACKET_ROLE_RULE = (
    'Entries with bracket_role "system" must keep speaker SYSTEM; entries with '
    'bracket_role "speech" are spoken lines and must not be relabeled NARRATOR.')

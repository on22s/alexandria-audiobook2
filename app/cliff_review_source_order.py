"""Source-order lineage, span verification, and bounded JSON helpers for script review.

Lowest layer of the review_script split (#4261); imports no sibling review modules.
"""
import bisect
import os
import re
import copy
import tempfile
import unicodedata
from completed_review_receipt import (
    get_review_entries_fingerprint,
    get_review_progress_paths,
    get_review_receipt_path,
    load_review_receipt_document,
    save_durable_review_fact,
)
from script_selection_binding import MAX_SOURCE_BINDING_HOPS, get_bound_source_path
from literal_policy import (
    get_literal_policy,
    get_literal_policy_identity,
    get_strip_front_matter_choices,
    get_word_identity,
    get_scope_coverage_digest,
    get_scope_coverage_intervals,
    is_scope_cut_proof,
    get_scope_identity,
    is_literal_marker_lineage,
    SCRIPT_POLICY_KEY,
)
from literal_fidelity import audit_literal_words, iter_literal_words
from generation_checkpoint_deltas import load_generation_checkpoint_document
from voice_config_store import _json_nesting_exceeds
from json_depth import SCRIPT_MAX_JSON_DEPTH, loads_bounded
from utils import file_lock, atomic_json_write
from speaker_identity import get_case_folded, get_normalized_speaker_label
from speaker_traits import GENDERS, AGE_GROUP_NAMES
from review_startup import record_failure
from bracket_roles import BRACKET_ROLE_FIELD, SYSTEM_SPEAKER, is_bracket_system_row
from dialogue_spans import get_non_breaking_spans, get_source_span_fragments, SourceSpanError

MAX_REVIEW_JSON_DEPTH = SCRIPT_MAX_JSON_DEPTH
# A checkpoint holds the script rows one level deeper than the script itself.
MAX_REVIEW_CHECKPOINT_DEPTH = MAX_REVIEW_JSON_DEPTH + 1


def _loads_bounded_json(raw, *, limit=MAX_REVIEW_JSON_DEPTH):
    """Decode JSON and reject container nesting deeper than `limit`."""
    try:
        return loads_bounded(raw, max_depth=limit)
    except RecursionError as error:
        raise ValueError(
            f"JSON nesting exceeds maximum supported depth ({limit})"
        ) from error


def _load_bounded_checkpoint_document(path, *, limit=MAX_REVIEW_CHECKPOINT_DEPTH):
    """Load a checkpoint document and reject container nesting deeper than `limit`."""
    try:
        data = load_generation_checkpoint_document(path)
    except RecursionError as error:
        raise ValueError(
            f"JSON nesting exceeds maximum supported depth ({limit})"
        ) from error
    if _json_nesting_exceeds(data, limit):
        raise ValueError(
            f"JSON nesting exceeds maximum supported depth ({limit})"
        )
    return data


# ── Resume support ───────────────────────────────────────────────────────────
# A long batch review run that stops early (VRAM, crash, kill) checkpoints its
# progress so the next run can pick up where it left off instead of redoing
# every batch from scratch.

def _checkpoint_path(output_path):
    return get_review_progress_paths(output_path)[0]


_entries_fingerprint = get_review_entries_fingerprint


def _fsync_directory(directory):
    """Best-effort durability sync on a POSIX parent directory."""
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


def _atomic_write_bytes(path, payload):
    """Write exact bytes atomically beside the destination."""
    target = os.fspath(path)
    directory = os.path.dirname(target) or "."
    fd, temporary = tempfile.mkstemp(prefix=".tmp-", suffix=".tmp", dir=directory)
    stream = None
    replaced = False
    try:
        stream = os.fdopen(fd, "wb")
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        replaced = True
    finally:
        if stream is None:
            try:
                os.close(fd)
            except OSError:
                pass
        if not replaced:
            try:
                os.unlink(temporary)
            except OSError:
                pass
    _fsync_directory(directory)


def get_typed_metadata(entry):
    """Return a recursive JSON-type-preserving identity of non-text fields."""
    return _entries_fingerprint({key: value for key, value in entry.items() if key != 'text'})


REVIEW_ATTRIBUTION_RULE = (
    'Speaker labels, including NARRATOR, may be corrected using the text and context. '
    'Input speaker/type labels and Boolean spoken flags are fallible hints, not '
    'attribution locks. Use NARRATOR for actual narration; do not relabel it without '
    'contextual evidence. Return the required labels and any documented optional annotation corrections.')

REVIEW_ANNOTATION_SCHEMA = {
    'type': {'type': ['string', 'null'], 'enum': ['NARRATOR', 'SPOKEN', None]},
    'spoken': {'type': ['boolean', 'null']},
    'speaker_gender': {'type': ['string', 'null'], 'enum': [*GENDERS, None]},
    'speaker_age_group': {'type': ['string', 'null'], 'enum': [*AGE_GROUP_NAMES, None]},
    'speaker_ageless': {'type': ['boolean', 'null']},
}
REVIEW_ANNOTATION_RULE = (
    'You may also return corrected annotations: type (NARRATOR or SPOKEN), spoken '
    '(Boolean), speaker_gender (' + ', '.join(GENDERS) + '), speaker_age_group ('
    + ', '.join(AGE_GROUP_NAMES) + '), speaker_ageless (Boolean). '
    'Use the passage context and evidence for the corrected speaker at this point '
    'in the story; do not invent traits. Omit type to retain the source role hint. '
    'Omit spoken, speaker_gender, speaker_age_group and speaker_ageless to retain '
    'their existing values when the speaker stays the same or use known values for '
    'a corrected speaker. Stale speaker attributes are cleared and reported when '
    'the corrected speaker has unknown or conflicting attributes and you supply '
    'none. Use null only to explicitly clear an annotation. '
    'The keys source_span, provenance and pause_after, and all other input-only '
    'metadata keys, including unrecognized extra keys, are protected: do not return '
    'or edit them; they are restored from the original entries, so omitting them '
    'does not remove them from the saved script. Do not invent metadata keys. ')
REVIEW_CLASSIC_RESPONSE_RULE = (
    'REVIEW RESPONSE CONTRACT (takes precedence over conflicting format instructions): '
    'Return a JSON array with speaker, text and instruct string fields in every entry. '
    + REVIEW_ANNOTATION_RULE +
    'Preserve all text in its original order. Split or '
    'merge only when text and source metadata can be preserved. Never omit '
    'speaker, text or instruct.')
REVIEW_LABEL_SYSTEM = (
    'Review speaker identities and TTS delivery instructions for an audiobook. '
    'Use speech tags and surrounding context to correct the speaker of each entry. '
    'Return ONLY a JSON array with n, speaker and instruct in each object, one '
    'object per input index including unchanged entries. Speaker names are '
    'UPPERCASE; narration uses NARRATOR. Never return text, change entry boundaries, '
    'or label the surrounding context. ' + REVIEW_ANNOTATION_RULE + REVIEW_ATTRIBUTION_RULE)


def get_review_response_contract(params):
    return REVIEW_LABEL_SYSTEM if params.review_labels_only else REVIEW_CLASSIC_RESPONSE_RULE


def get_review_annotations(entry):
    return {key: copy.deepcopy(entry[key]) for key in REVIEW_ANNOTATION_SCHEMA if key in entry}


def get_review_annotation_findings(entry, number):
    findings = []
    for key, value in get_review_annotations(entry).items():
        schema = REVIEW_ANNOTATION_SCHEMA[key]
        valid = (value is None or (type(value) is bool if 'boolean' in schema['type']
                 else isinstance(value, str) and value in schema['enum']))
        if not valid:
            findings.append({'code': 'review_annotation_value', 'entry_number': number,
                             'field': key, 'message': ('Review annotation ' + key + ' must be ' +
                                 ('a Boolean or null.' if 'boolean' in schema['type'] else
                                  ', '.join(str(value) for value in schema['enum']) + '.'))})
    return findings



def get_review_prompt_entry(entry):
    """Show only contract-valid optional annotations; bind unchanged facts to source."""
    invalid = {finding['field'] for finding in get_review_annotation_findings(entry, 0)}
    return {key: copy.deepcopy(value) for key, value in entry.items()
            if key != SCRIPT_POLICY_KEY and key not in invalid}


def apply_review_annotations(entry, reply):
    for key, value in get_review_annotations(reply).items():
        if value is None:
            entry.pop(key, None)
        else:
            entry[key] = value
    return entry


def get_review_row_in_source_key_order(source, row):
    """Return ``row`` shaped like ``source`` without losing reviewed values.

    A surviving source key keeps its original position with the edited value;
    a key review removed is dropped; a key genuinely introduced by review is
    appended in ``row``'s deterministic insertion order (schema order for plain
    annotation edits, donor order for speaker rebinding). Relative order of
    every surviving source key is therefore identical before and after review
    (#2257).
    """
    order = list(source) + [key for key in row if key not in source]
    return {key: row[key] for key in order if key in row}


def is_review_same_file(first, second):
    """Whether two spellings name one physical file (including parent aliases)."""
    from utils import is_same_review_file
    return is_same_review_file(first, second)


def is_review_recorded_path(recorded, candidate):
    """Compare a fact's recorded path using physical identity when possible."""
    if not isinstance(recorded, str) or not candidate:
        return False
    if os.path.exists(recorded) and os.path.exists(candidate):
        return is_review_same_file(recorded, candidate)
    return os.path.abspath(recorded) == os.path.abspath(candidate)


_LINEAGE_SEPARATOR = object()
_LINEAGE_HASH_BASE = 1000003
_LINEAGE_HASH_MASK = (1 << 64) - 1


def get_review_token_rolling_hash(tokens):
    """Return an order-sensitive digest of ``tokens`` in one linear pass."""
    total = 0
    for token in tokens:
        total = (total * _LINEAGE_HASH_BASE
                 + (hash(token) & _LINEAGE_HASH_MASK)) & _LINEAGE_HASH_MASK
    return total


def get_review_token_prefix_hashes(tokens):
    """Return the rolling digest of every prefix of ``tokens`` (index 0 empty)."""
    hashes = [0]
    total = 0
    for token in tokens:
        total = (total * _LINEAGE_HASH_BASE
                 + (hash(token) & _LINEAGE_HASH_MASK)) & _LINEAGE_HASH_MASK
        hashes.append(total)
    return hashes


class _ReviewSourceRowIndexEntry:
    """One distinct source token tuple at a given length."""

    __slots__ = ('key', 'positions', 'layouts')

    def __init__(self, key, position):
        self.key = key
        self.positions = [position]
        self.layouts = None


def get_review_source_length_index(source_tokens, source_rows):
    """Index source rows by token length, then by order-sensitive digest.

    Grouping by length means a target is only matched against prefix lengths
    that actually occur in the source. Within a length, a single rolling digest
    per distinct row makes prefix lookup a dictionary probe rather than a slice
    and hash of ``target[:length]`` for every candidate length. A digest
    collision is resolved by exact token comparison, and repeated identical
    rows record the maximum position of each layout so a whole-row match costs
    one layout probe per layout instead of one step per duplicate position.
    Returns ``(index, single_length)``. When every non-empty source row has
    one length (the common case), the bucket is keyed by the exact tuple so a
    query is the original one C-level slice-and-hash lookup; otherwise buckets
    are keyed by digest and the query hashes the target once.
    """
    lengths = {len(tokens) for tokens in source_tokens if tokens}
    single_length = next(iter(lengths)) if len(lengths) == 1 else None
    index = {}
    for position, tokens in enumerate(source_tokens):
        if not tokens:
            continue
        bucket = index.setdefault(len(tokens), {})
        key = tuple(tokens)
        if single_length is None:
            bucket_key = get_review_token_rolling_hash(tokens)
        else:
            # The exact tuple is both the bucket key and the verification key.
            bucket_key = key
        existing = bucket.get(bucket_key)
        if existing is None:
            bucket[bucket_key] = _ReviewSourceRowIndexEntry(key, position)
            continue
        if single_length is not None:
            # Exact-key bucket: a repeat is the same row, never a collision.
            entries = None
            matched = existing
        else:
            entries = existing if isinstance(existing, list) else [existing]
            if entries is not existing:
                bucket[bucket_key] = entries
            matched = next((entry for entry in entries if entry.key == key), None)
        if matched is not None:
            matched.positions.append(position)
            if matched.layouts is None:
                matched.layouts = {}
                for earlier in matched.positions:
                    matched.layouts[tuple(source_rows[earlier])] = earlier
            else:
                matched.layouts[tuple(source_rows[position])] = position
        elif entries is not None:
            entries.append(_ReviewSourceRowIndexEntry(key, position))
    return index, single_length


def get_review_token_prefix_equal(target, length, key):
    """Exact equality of ``target[:length]`` and a source row's token tuple."""
    if len(key) != length:
        return False
    for offset in range(length):
        if target[offset] != key[offset]:
            return False
    return True


def get_review_source_prefix_entries(target, index, lengths, single_length=None):
    """Yield ``(length, positions, layouts)`` for source rows prefixing ``target``.

    ``lengths`` is the source's sorted distinct row lengths. One rolling-hash
    pass over ``target`` replaces a slice and hash of ``target[:length]`` per
    length, so a query costs O(target tokens + matching rows), independent of
    unrelated source lengths. When the source has a single distinct row length,
    ``single_length`` selects the exact tuple bucket so the query is one
    C-level slice-and-hash lookup. ``layouts`` maps a full-row layout to its
    greatest position when the matched tuple occurs more than once, else None.
    """
    target_len = len(target)
    if single_length is not None:
        if single_length <= target_len:
            entry = index[single_length].get(tuple(target[:single_length]))
            if entry is not None:
                yield single_length, entry.positions, entry.layouts
        return
    prefix_hashes = get_review_token_prefix_hashes(target)
    for length in lengths:
        if length > target_len:
            break
        entries = index[length].get(prefix_hashes[length])
        if entries is None:
            continue
        if not isinstance(entries, list):
            entries = (entries,)
        for entry in entries:
            if get_review_token_prefix_equal(target, length, entry.key):
                yield length, entry.positions, entry.layouts


def get_review_lineage_z_array(pattern, text):
    """Return ``(z_array, offset)`` for ``pattern + [separator] + text``.

    Exact (no hashing): the window of ``text`` at ``index`` equals ``pattern``
    exactly when ``z_array[offset + index] >= len(pattern)``. Used only when
    many candidate windows share one target so their equality is decided by a
    single linear pass instead of re-walking each window.
    """
    sequence = list(pattern) + [_LINEAGE_SEPARATOR] + list(text)
    size = len(sequence)
    z = [0] * size
    left = right = 0
    for index in range(1, size):
        if index <= right:
            z[index] = min(right - index + 1, z[index - left])
        while index + z[index] < size and sequence[z[index]] == sequence[index + z[index]]:
            z[index] += 1
        if index + z[index] - 1 > right:
            left = index
            right = index + z[index] - 1
    return z, len(pattern) + 1


def get_review_source_order_templates(rows, source_rows, source_limit=None):
    """Derive each reviewed row's source key order from verified text lineage.

    Only the verified consumed prefix of the source is considered when a limit
    is supplied, so retained checkpoint rows cannot borrow a future batch's
    layout. Ambiguous derivations (including empty/punctuation-only rows and
    alternative multi-row groups) return None.

    A character merged row takes its last parent's layout, which is the
    binder's own rule, so reuse and --force-review agree. A NARRATOR run is the
    one legitimate exception: post-review narrator merging emits the run in its
    first row's layout, and that first row may itself be a model merge, so any
    consumed parent layout is authentic for a NARRATOR merge. A NARRATOR row in
    any other layout is a stale publication and is replaced by the last parent.

    Source rows are indexed by token length then rolling digest with exact
    verification, so a row can only start a group when it is a prefix of the
    target. A query hashes the target's tokens once and probes one digest per
    distinct source length, so its cost is O(target tokens) rather than a slice
    and hash of every prefix. An exact-length match is resolved from the
    precomputed distinct layouts, so repeated identical rows cost one layout
    probe rather than one step per duplicate position. A group's end offset is
    fixed by its start row, so candidates reduce to one boundary lookup and one
    exact window check: a full receipt reuse or checkpoint resume is linear in
    the consumed tokens plus the rows that actually start at a matching prefix,
    with no growing prefix copies or repeated suffix scans.
    """
    if not rows or not source_rows:
        return None
    limit = len(source_rows) if source_limit is None else min(len(source_rows), source_limit)
    if limit <= 0:
        return None
    source_rows = source_rows[:limit]
    output_tokens = [normalize_text(row.get('text', '')).split() for row in rows]
    source_tokens = [normalize_text(row.get('text', '')).split() for row in source_rows]
    if any(not tokens for tokens in output_tokens):
        return None

    source_index, source_single_length = get_review_source_length_index(
        source_tokens, source_rows)
    source_lengths = sorted(source_index)
    source_offsets = [0] * (len(source_tokens) + 1)
    for position, tokens in enumerate(source_tokens):
        source_offsets[position + 1] = source_offsets[position] + len(tokens)
    source_token_count = source_offsets[-1]
    # The first row boundary at each token offset. Empty rows repeat an offset,
    # so ``setdefault`` keeps the earliest index, which is the row that actually
    # completed the preceding non-empty row.
    boundary_at = {}
    for position, offset in enumerate(source_offsets):
        boundary_at.setdefault(offset, position)

    def window_matches(first, last, target):
        offset = 0
        for position in range(first, last + 1):
            row_tokens = source_tokens[position]
            width = len(row_tokens)
            if row_tokens != target[offset:offset + width]:
                return False
            offset += width
        return offset == len(target)

    # The same target text can be queried once per skipped source row. Cache
    # the verified prefix entries for the immediately previous target only, so
    # repeated targets re-filter by ``start`` instead of re-verifying prefixes;
    # memory stays O(matches for one target).
    prefix_cache_key = None
    prefix_cache_matches = None

    def get_prefix_matches(target):
        nonlocal prefix_cache_key, prefix_cache_matches
        key = tuple(target)
        if prefix_cache_matches is None or key != prefix_cache_key:
            prefix_cache_key = key
            prefix_cache_matches = list(get_review_source_prefix_entries(
                target, source_index, source_lengths, source_single_length))
        return prefix_cache_matches

    def iter_verified_groups(candidates, target):
        """Yield ``(first, last)`` groups whose rows exactly spell ``target``."""
        if not candidates:
            return
        target_len = len(target)
        first_min = min(first for first, _ in candidates)
        last_max = max(last for _, last in candidates)
        region_size = source_offsets[last_max + 1] - source_offsets[first_min]
        # One exact Z pass over the covered rows is O(target + region); direct
        # per-candidate comparison is bounded by O(candidates * target). Take the
        # cheaper exact route, so duplicate-prefix surpluses never re-walk a
        # shared suffix per candidate.
        if len(candidates) * target_len <= target_len + region_size:
            for first, last in candidates:
                if window_matches(first, last, target):
                    yield first, last
            return
        region = []
        for position in range(first_min, last_max + 1):
            region.extend(source_tokens[position])
        z, base = get_review_lineage_z_array(target, region)
        region_base = source_offsets[first_min]
        for first, last in candidates:
            if z[base + source_offsets[first] - region_base] >= target_len:
                yield first, last

    def iter_target_layout_hits(target, start):
        """Yield ``(layout, trigger position)`` for layouts reachable from ``start``.

        Exact-length occurrences report their own position; a multi-row group
        reports its first row, the greatest position at which it becomes
        reachable. A layout is therefore reachable for a query bounded by
        ``query_start`` exactly when its trigger is ``>= query_start``.
        """
        target_len = len(target)
        for length, positions, exact_layouts in get_prefix_matches(target):
            if positions[-1] < start:
                continue
            if length == target_len:
                # The starting row already consumes the whole target. Duplicate
                # rows share one tuple, so probe the distinct layouts (bounded by
                # the number of key orders) instead of every matching position.
                if exact_layouts is None:
                    first = positions[0]
                    if first >= start:
                        yield tuple(list(source_rows[first])), first
                else:
                    for layout, last_position in exact_layouts.items():
                        if last_position >= start:
                            yield layout, last_position
                continue
            candidates = []
            begin = bisect.bisect_left(positions, start)
            for offset in range(begin, len(positions)):
                first = positions[offset]
                # Not enough tokens remain from this row to reach the target.
                if source_token_count - source_offsets[first] < target_len:
                    continue
                # A group of whole rows can only end where a row boundary sits
                # exactly target_len tokens after its start.
                end = boundary_at.get(source_offsets[first] + target_len)
                if end is None:
                    continue
                candidates.append((first, end - 1))
            for first, last in iter_verified_groups(candidates, target):
                yield tuple(list(source_rows[last])), first

    def scan_target_layouts(target, start):
        """Reachable layouts for one query, verifying each candidate once."""
        layouts = set()
        for layout, _position in iter_target_layout_hits(target, start):
            layouts.add(layout)
            if len(layouts) > 1:
                break
        return layouts

    def analyze_target(target, start):
        """Verify every group of ``target`` reachable from ``start`` once.

        Returns ``(build_start, trigger_positions, trigger_layouts)`` so a later,
        larger start is answered by one bisect instead of re-verifying anything.
        """
        layout_trigger = {}
        for layout, position in iter_target_layout_hits(target, start):
            if layout_trigger.get(layout, -1) < position:
                layout_trigger[layout] = position
        ordered = sorted(layout_trigger.items(), key=lambda item: item[1])
        triggers = [position for _layout, position in ordered]
        layouts = [layout for layout, _position in ordered]
        return start, triggers, layouts

    # Repeated identical targets (a receipt reuse or checkpoint resume of
    # identical multi-row merges) would otherwise rebuild the same exact
    # verification for every output row. A target seen once is answered by the
    # uncached scan, so the distinct-target common path keeps its old cost; on
    # the first repeat its verified trigger summary is built once and stays
    # resident for the rest of the call, so intervening single-use rows cannot
    # evict it. The key is the exact target tokens; source rows, source_limit
    # and starts are fixed/clamped for the call, so no entry can leak across
    # sources or limits. Retained state is one exact key tuple per distinct
    # target plus, for a repeated target, one trigger per distinct layout that
    # was actually verified, i.e. bounded by the one verification pass spent on
    # that target.
    target_analyses = {}
    unseen_target = object()
    last_query_key = None
    last_query_result = None

    def reachable_layouts(analysis, start):
        _build_start, triggers, layouts = analysis
        begin = bisect.bisect_left(triggers, start)
        reachable = len(triggers) - begin
        if reachable > 1:
            return {layouts[begin], layouts[begin + 1]}
        if reachable == 1:
            return {layouts[begin]}
        return set()

    def token_groups(target, start):
        """Distinct contiguous source groups from ``start`` producing ``target``.

        A target's verification is amortized across repeats: the first repeat
        builds the trigger summary, later queries only bisect it. The result is
        capped at two because every caller asks only whether it is ambiguous.
        """
        nonlocal last_query_key, last_query_result
        target_len = len(target)
        # The common fixed-length apposition is the exact-length branch with no
        # multi-row candidate; keep its original O(distinct layouts) cost and
        # skip the amortization bookkeeping entirely.
        if source_single_length is not None:
            if target_len < source_single_length:
                return set()
            if target_len == source_single_length:
                entry = source_index[source_single_length].get(tuple(target))
                if entry is None or entry.positions[-1] < start:
                    return set()
                if entry.layouts is None:
                    first = entry.positions[0]
                    if first < start:
                        return set()
                    return {tuple(list(source_rows[first]))}
                reachable = []
                for layout, last_position in entry.layouts.items():
                    if last_position >= start:
                        reachable.append(layout)
                        if len(reachable) > 1:
                            return {reachable[0], reachable[1]}
                return set(reachable)
        key = tuple(target)
        signature = (key, start)
        # The merge and split checks ask the identical question in one step.
        if signature == last_query_key:
            return last_query_result
        last_query_key = signature
        cached = target_analyses.get(key, unseen_target)
        if cached is unseen_target:
            # First sight: keep the previous uncached scan cost and only record
            # that the target was seen, so a single-use row never pays for the
            # full verification an analysis performs.
            target_analyses[key] = None
            result = scan_target_layouts(target, start)
        elif cached is None or cached[0] > start:
            # First repeat, or a query that starts before the retained build:
            # verify every reachable group once and keep the summary for the
            # rest of the call.
            analysis = analyze_target(target, start)
            target_analyses[key] = analysis
            result = reachable_layouts(analysis, start)
        else:
            result = reachable_layouts(cached, start)
        last_query_result = result
        return result

    templates = [None] * len(rows)
    skipped = set()
    out = 0
    source = 0
    while out < len(rows) and source < len(source_rows):
        tokens = source_tokens[source]
        if not tokens:
            source += 1
            continue
        target = output_tokens[out]
        if len(token_groups(target, source)) > 1:
            return None
        merged = None
        offset = 0
        target_len = len(target)
        # Compare only the newly consumed row against the matching target slice;
        # copying and re-comparing the growing accumulation was quadratic.
        for following in range(source, len(source_tokens)):
            row_tokens = source_tokens[following]
            end = offset + len(row_tokens)
            if end > target_len or row_tokens != target[offset:end]:
                break
            offset = end
            if offset == target_len:
                merged = following
                break
        if merged is not None and merged > source:
            parent_layouts = {tuple(list(source_rows[index]))
                              for index in range(source, merged + 1)}
            narrator_run = (str(rows[out].get('speaker', '')).strip().casefold()
                            == 'narrator')
            if narrator_run and tuple(list(rows[out])) in parent_layouts:
                templates[out] = list(rows[out])
            else:
                templates[out] = list(source_rows[merged])
            out += 1
            source = merged + 1
            continue
        split = None
        offset = 0
        tokens_len = len(tokens)
        for size in range(1, len(rows) - out + 1):
            row_tokens = output_tokens[out + size - 1]
            end = offset + len(row_tokens)
            if end > tokens_len or row_tokens != tokens[offset:end]:
                break
            offset = end
            if offset == tokens_len:
                split = size
                break
        if split is not None:
            if len(token_groups(tokens, source)) > 1:
                return None
            template = list(source_rows[source])
            for index in range(out, out + split):
                templates[index] = template
            out += split
            source += 1
            continue
        skipped.add(tuple(tokens))
        source += 1
    if out != len(rows):
        return None
    emitted = {tuple(tokens) for tokens in output_tokens}
    ambiguous = skipped.union(tuple(tokens) for tokens in source_tokens[source:])
    if ambiguous.intersection(emitted):
        return None
    return templates


def get_review_rows_in_templates_order(rows, templates):
    """Apply ordered source templates to rows without changing their values."""
    return [get_review_row_in_source_key_order(template, row)
            for template, row in zip(templates, rows, strict=True)]


def get_review_rows_bound_to_source_order(rows, source_rows, source_limit=None):
    """Apply the shared lineage protocol to retained or reused rows.

    Ambiguous lineage is never guessed: the rows are returned untouched so a
    publication cannot be reassigned to the wrong source layout.
    """
    templates = get_review_source_order_templates(rows, source_rows, source_limit)
    if templates is None:
        return rows
    return get_review_rows_in_templates_order(rows, templates)


def ensure_reused_review_output_key_order(input_path, output_path, source_entries,
                                          source_bytes, expected_output_sha256, *,
                                          source_identity=None, data_dir=None,
                                          receipt_bytes=None, legacy_fact=None,
                                          direction='forward', observed_output_bytes=None,
                                          execution_sha256=None,
                                          legacy_execution_sha256=()):
    """Validate and rebind one reused publication under the output lock.

    Both files and the source witness are revalidated immediately before the
    single recoverable commit. ``observed_output_bytes`` must be the exact bytes
    captured by the coherent snapshot that authenticated this reuse: anything
    else (including a key-order-only edit that leaves the entry digest intact)
    is refused for in-place and out-of-place outputs alike. An active
    same-execution checkpoint that appeared after the match is refused under the
    same lock. Layout comes from verified lineage; an ambiguous mapping is a
    no-op. Output rebinding and legacy receipt migration share one rollback, so
    neither can be left partially published.
    """
    from script_selection_binding import verify_review_source_identity
    authenticated = ((legacy_fact or {}).get('output_sha256')
                     or expected_output_sha256)
    acceptable_executions = {item for item in (execution_sha256, *legacy_execution_sha256)
                             if isinstance(item, str)}
    receipt_path = get_review_receipt_path(output_path)
    checkpoint_path = _checkpoint_path(output_path)
    same_file = is_review_same_file(input_path, output_path)
    with file_lock(output_path):
        current_receipt = None
        if os.path.exists(receipt_path):
            with open(receipt_path, 'rb') as stream:
                current_receipt = stream.read()
        if receipt_bytes is not None and current_receipt != receipt_bytes:
            raise ValueError('The completed review receipt changed during reuse.')
        if os.path.exists(checkpoint_path):
            try:
                checkpoint = _load_bounded_checkpoint_document(checkpoint_path)
            except (OSError, ValueError, TypeError) as error:
                raise ValueError(
                    'A review checkpoint changed during completion reuse.') from error
            if (isinstance(checkpoint, dict)
                    and checkpoint.get('execution_sha256') in acceptable_executions):
                raise ValueError(
                    'A review checkpoint became active during completion reuse.')
        with open(output_path, 'rb') as stream:
            output_bytes = stream.read()
        if observed_output_bytes is None:
            raise ValueError('The reviewed output was not authenticated for reuse.')
        if output_bytes != observed_output_bytes:
            raise ValueError('The reviewed output changed after it was observed for reuse.')
        try:
            published = _loads_bounded_json(output_bytes.decode('utf-8'))
        except (ValueError, UnicodeError) as error:
            raise ValueError('The reviewed output is unreadable during reuse.') from error
        if not isinstance(published, list) or not published:
            raise ValueError('The reviewed output changed during completion reuse.')
        authenticated_now = get_review_entries_fingerprint(published) == authenticated
        # A direct hit must be authenticated by the coherent snapshot; an edit
        # in the snapshot -> observation window is never a completion reuse.
        # A legacy migration instead records a historical validated digest that
        # may legitimately differ from bytes an editor published since; it is
        # allowed out of place because it authenticates no current byte.
        if legacy_fact is None and not authenticated_now:
            raise ValueError('The reviewed output changed during completion reuse.')
        if legacy_fact is not None and same_file and not authenticated_now:
            raise ValueError('The reviewed output changed during completion reuse.')
        with open(input_path, 'rb') as stream:
            if stream.read() != source_bytes:
                raise ValueError('The review input changed during completion reuse.')
        if source_identity is not None and data_dir is not None:
            verify_review_source_identity(data_dir, source_identity)
        rebound = published
        if not same_file and authenticated_now:
            templates = get_review_source_order_templates(published, source_entries)
            if templates is not None:
                candidate = get_review_rows_in_templates_order(published, templates)
                if [list(row) for row in candidate] != [list(row) for row in published]:
                    rebound = candidate
        with open(input_path, 'rb') as stream:
            if stream.read() != source_bytes:
                raise ValueError('The review input changed during completion reuse.')
        if source_identity is not None and data_dir is not None:
            verify_review_source_identity(data_dir, source_identity)
        ensure_review_not_cancelled()
        if rebound is published and legacy_fact is None:
            return
        recovery = str(output_path) + '.review_reuse_recovery'
        staged = {}
        if legacy_fact is not None:
            os.makedirs(recovery, exist_ok=True)
            for name, payload in (('output.json', output_bytes),
                                  ('receipt.json', current_receipt)):
                if payload is not None:
                    staged[os.path.join(recovery, name)] = (payload, output_path if name.startswith('output') else receipt_path)
            for target, (payload, _) in staged.items():
                _atomic_write_bytes(target, payload)
        try:
            if rebound is not published:
                atomic_json_write(rebound, output_path, allow_nonatomic_fallback=False,
                                  before_replace=ensure_review_not_cancelled)
            if legacy_fact is not None:
                ensure_review_not_cancelled()
                save_durable_review_fact(output_path, direction, legacy_fact,
                                         top_level=load_review_receipt_document(output_path))
        except BaseException:
            for target, (payload, path) in staged.items():
                try:
                    _atomic_write_bytes(path, payload)
                except OSError:
                    record_failure('review_reuse_rollback_incomplete', None,
                                   task='review', resource=path,
                                   operation='ensure_reused_review_output_key_order')
            raise
        finally:
            for target in staged:
                try:
                    os.remove(target)
                except OSError:
                    pass
            try:
                os.rmdir(recovery)
            except OSError:
                pass


def get_review_source_narration(entry):
    """Return the quote-derived role hint for lossless metadata boundary checks."""
    from dialogue_spans import get_source_narration
    return get_source_narration(entry)


def get_review_label_binding(batch_entries, entries):
    """Validate complete indexes and label fields, without trusting model text."""
    from pass_quality import index_head_check
    ok, reason, ordered = index_head_check(batch_entries, entries)
    findings = []
    if not ok:
        findings.append({"code": "review_label_alignment", "message": reason})
    else:
        for i, row in enumerate(ordered):
            findings.extend(get_review_annotation_findings(row, i + 1))
            if not {"n", "speaker", "instruct"} <= set(row) or set(row) - {"n", "speaker", "instruct"} - set(REVIEW_ANNOTATION_SCHEMA):
                findings.append({"code": "review_label_fields", "entry_number": i + 1,
                                 "message": "Return n, speaker, instruct and only the documented editable annotations."})
            for key in ("speaker", "instruct"):
                if (not isinstance(row.get(key), str)
                        or (key == "speaker" and not get_normalized_speaker_label(row[key]))):
                    findings.append({"code": "review_label_value", "entry_number": i + 1,
                                     "message": "Labels must be strings; speaker must be nonempty."})
    return ordered, {"passed": not findings, "findings": findings}


def get_review_field_report(entries, *, validate_annotations=True):
    """Validate the common classic-review fields before source binding."""
    findings = []
    for number, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            findings.append({"code": "invalid_entry", "entry_number": number,
                             "message": "Review entries must be JSON objects."})
            continue
        if validate_annotations:
            findings.extend(get_review_annotation_findings(entry, number))
        missing = [key for key in ("speaker", "text", "instruct") if key not in entry]
        if missing:
            findings.append({"code": "missing_fields", "entry_number": number,
                             "fields": missing,
                             "message": "Review entry is missing required fields."})
        for key in ('speaker', 'text', 'instruct'):
            if key in entry and (
                    not isinstance(entry[key], str)
                    or (key == 'speaker' and not get_normalized_speaker_label(entry[key]))
                    or (key == 'text' and not entry[key].strip())):
                findings.append({'code': 'invalid_field', 'entry_number': number,
                                 'field': key, 'message': 'Review labels and text must be strings; speaker and text must be nonempty.'})
    return {"passed": not findings, "findings": findings}


def get_review_text_identity(text):
    """Keep word case/contractions and NFC nonpunctuation symbols."""
    symbols = ''.join(char for char in unicodedata.normalize('NFC', text)
                      if not char.isspace() and not unicodedata.category(char).startswith('P'))
    return get_word_identity([text])['sha256'], symbols


REVIEW_SPEAKER_FIELDS = ('speaker_gender', 'speaker_age_group', 'speaker_ageless', 'spoken')


def get_review_explicit_speaker_annotations(annotations):
    """Return only the speaker annotations a reviewer explicitly supplied."""
    # An explicit null is a request to clear, not evidence about the speaker.
    return {key: value for key, value in (annotations or {}).items()
            if key in REVIEW_SPEAKER_FIELDS and value is not None}


def get_review_speaker_bound_entry(entry, original_entries, reference_entries, batch_entries,
                                   explicit_annotations=None):
    """Rebind changed speaker annotations without moving source provenance.

    A corrected speaker with a known source row follows that row. A corrected
    speaker with no known row keeps the annotations the reviewer supplied for it
    (#2036): they are the model's evidence, so the unresolved warning is only
    for a changed speaker that carries stale attributes and no explicit ones.
    """
    if is_bracket_system_row(entry):
        result = {key: value for key, value in entry.items()
                  if key not in _BRACKET_SYSTEM_DISALLOWED_FIELDS
                  and not (key == 'spoken' and value is True)}
        return result, None
    target = get_case_folded(entry['speaker'].strip())
    if all(get_case_folded(str(original.get('speaker', '')).strip()) == target
           for original in original_entries):
        return entry, None
    def matching(rows):
        return [row for row in rows
                if not is_bracket_system_row(row)
                and get_case_folded(str(row.get('speaker', '')).strip()) == target]
    donors = matching(reference_entries) or matching(batch_entries)
    states = [{key: copy.deepcopy(row[key]) for key in REVIEW_SPEAKER_FIELDS if key in row}
              for row in donors]
    identities = {get_typed_metadata(state) for state in states}
    explicit = get_review_explicit_speaker_annotations(explicit_annotations)
    # A nearby overlapping target entry is stronger evidence than a whole-batch
    # roster. Never choose between conflicting temporal states or invent traits.
    result = {key: value for key, value in entry.items() if key not in REVIEW_SPEAKER_FIELDS}
    if len(identities) == 1 and states[0]:
        result.update(states[0])
        return result, None
    if explicit:
        result.update(copy.deepcopy(explicit))
        return result, None
    if not any(key in entry for key in REVIEW_SPEAKER_FIELDS):
        return result, None
    return result, {'code': 'review_speaker_metadata_unresolved', 'message': (
        'Corrected speaker attributes are unknown or conflicting; stale speaker '
        'attributes were cleared. Source text, provenance and pauses were retained.')}


_BRACKET_NARRATION_LABELS = frozenset({'narrator', 'narration', 'narrative'})
_BRACKET_SYSTEM_DISALLOWED_FIELDS = ('speaker_gender', 'speaker_age_group', 'speaker_ageless')


def _get_filtered_bracket_role_annotations(annotations, role, *, rejected):
    """Return the annotation subset a bracket_role row may receive (#2989)."""
    if rejected:
        return {}
    filtered = dict(annotations)
    if role == 'system':
        if filtered.get('type') == 'SPOKEN':
            filtered.pop('type', None)
        if filtered.get('spoken') is True:
            filtered.pop('spoken', None)
        for field in _BRACKET_SYSTEM_DISALLOWED_FIELDS:
            filtered.pop(field, None)
        return filtered
    if filtered.get('type') == 'NARRATOR':
        filtered.pop('type', None)
    if filtered.get('spoken') is False:
        filtered.pop('spoken', None)
    return filtered


def get_review_bracket_role_bound_entry(entry, original_entries, explicit_annotations=None):
    """Keep a book's bracket_role contract intact during review (#2989).

    System bracket rows (`bracket_role == 'system'`) keep speaker SYSTEM.
    Speech bracket rows (`bracket_role == 'speech'`) may change from one
    character to another, but must not be relabeled NARRATOR. Ordinary
    characters (including a character named SYSTEM without `bracket_role`)
    are unaffected. Returns `(bound_entry, filtered_annotations, warning)`
    without mutating `entry` or `explicit_annotations` (Rule 17).
    """
    annotations = copy.deepcopy(explicit_annotations) if isinstance(explicit_annotations, dict) else {}
    if not original_entries:
        return entry, annotations, None
    roles = {original.get(BRACKET_ROLE_FIELD) for original in original_entries if isinstance(original, dict)}
    if len(roles) != 1:
        return entry, annotations, None
    role = next(iter(roles))
    if role not in ('system', 'speech'):
        return entry, annotations, None

    proposed = str(entry.get('speaker', '')).strip()
    result = dict(entry)
    result[BRACKET_ROLE_FIELD] = role

    rejected = False
    warning = None
    if role == 'system':
        result['speaker'] = SYSTEM_SPEAKER
        if get_case_folded(proposed) != get_case_folded(SYSTEM_SPEAKER):
            rejected = True
            warning = {
                'code': 'review_bracket_role_preserved',
                'message': (f"Bracket system row kept speaker {SYSTEM_SPEAKER} "
                            f"(ignored proposed speaker '{proposed}')."),
            }
    elif get_case_folded(proposed) in _BRACKET_NARRATION_LABELS:
        original_speaker = next(
            (str(original.get('speaker', '')).strip() for original in original_entries
             if isinstance(original, dict)
             and get_case_folded(str(original.get('speaker', '')).strip()) not in _BRACKET_NARRATION_LABELS
             and str(original.get('speaker', '')).strip()),
            None,
        )
        if original_speaker:
            result['speaker'] = original_speaker
            rejected = True
            warning = {
                'code': 'review_bracket_role_preserved',
                'message': (f"Bracket speech row kept speaker {original_speaker} "
                            f"(ignored proposed speaker '{proposed}')."),
            }
    annotations = _get_filtered_bracket_role_annotations(annotations, role, rejected=rejected)
    return result, annotations, warning


def get_review_labelled_entries(batch_entries, ordered):
    """Apply index labels and the same speaker-annotation policy as full review."""
    bound, warnings = [], []
    for number, (original, labels) in enumerate(zip(batch_entries, ordered, strict=True), 1):
        entry = {**copy.deepcopy(original), 'speaker': labels['speaker'],
                 'instruct': labels['instruct']}
        raw_annotations = get_review_annotations(labels)
        entry, annotations, bracket_warning = get_review_bracket_role_bound_entry(
            entry, [original], raw_annotations)
        entry, warning = get_review_speaker_bound_entry(entry, [original], [], batch_entries,
                                                       annotations)
        bound.append(get_review_row_in_source_key_order(
            original, apply_review_annotations(entry, annotations)))
        if bracket_warning:
            warnings.append({**bracket_warning, 'entry_number': number})
        if warning:
            warnings.append({**warning, 'entry_number': number})
    return bound, warnings


def get_review_raw_text_slice(text, start, end):
    """Map a normalized token interval back to the reviewer's exact whitespace."""
    position, left = 0, None
    for match in re.finditer(r'\S+', text):
        stop = position + len(match.group())
        if left is None and position <= start < stop:
            left = match.start() + start - position
        if position < end <= stop:
            if left is None:
                break
            return text[left:match.start() + end - position]
        position = stop + 1
    raise ValueError('Review fragment has no matching raw text interval')


def verify_review_source_spans(entries, source_text):
    """Require exact normalized slices and ordered, non-overlapping intervals."""
    previous_end = 0
    for number, entry in enumerate(entries, 1):
        if 'source_span' not in entry:
            continue
        try:
            get_source_span_fragments(source_text, entry['text'], entry['source_span'], [entry['text']])
        except SourceSpanError as error:
            raise SourceSpanError(error.reason_code, entry_number=number,
                                  fragment_number=error.fragment_number) from error
        start, end = entry['source_span']
        if start < previous_end:
            raise SourceSpanError('source_span_order', entry_number=number)
        previous_end = end


_CJK_BOUNDARY_CLOSERS = '”’"\')]}…—'
_CJK_BOUNDARY_OPENERS = '“‘"\'([{…—'


def _is_unspaced_cjk_char(char):
    """Return True for Chinese/Japanese script or CJK/fullwidth punctuation that joins without ASCII spaces."""
    code = ord(char)
    return (
        0x3000 <= code <= 0x303F      # CJK Symbols and Punctuation
        or 0x3040 <= code <= 0x30FF   # Hiragana and Katakana
        or 0x3100 <= code <= 0x312F   # Bopomofo
        or 0x31A0 <= code <= 0x31BF   # Bopomofo Extended
        or 0x31F0 <= code <= 0x31FF   # Katakana Phonetic Extensions
        or 0x3400 <= code <= 0x4DBF   # CJK Unified Ideographs Extension A
        or 0x4E00 <= code <= 0x9FFF   # CJK Unified Ideographs
        or 0xF900 <= code <= 0xFAFF   # CJK Compatibility Ideographs
        or 0xFE10 <= code <= 0xFE1F   # Vertical Forms
        or 0xFE30 <= code <= 0xFE6F   # CJK Compatibility and Small Form Variants
        or 0xFF01 <= code <= 0xFF60   # Fullwidth ASCII and Punctuation
        or 0xFF61 <= code <= 0xFF9F   # Halfwidth CJK Punctuation and Katakana
        or 0xFFE0 <= code <= 0xFFE6   # Fullwidth Symbols
        or 0x20000 <= code <= 0x2EBEF # CJK Unified Ideographs Extensions B-F
        or 0x30000 <= code <= 0x323AF # CJK Unified Ideographs Extensions G-H
    )


def _is_cjk_join_boundary(left, right):
    """Return True when `left` and `right` can legitimately meet without an ASCII space in CJK text (#4803)."""
    if not left or not right:
        return False
    if _is_unspaced_cjk_char(left[-1]) or _is_unspaced_cjk_char(right[0]):
        return True
    if left[-1] in _CJK_BOUNDARY_CLOSERS:
        left_inner = left.rstrip(_CJK_BOUNDARY_CLOSERS)
        if left_inner and _is_unspaced_cjk_char(left_inner[-1]):
            return True
    if right[0] in _CJK_BOUNDARY_OPENERS:
        right_inner = right.lstrip(_CJK_BOUNDARY_OPENERS)
        if right_inner and _is_unspaced_cjk_char(right_inner[0]):
            return True
    return False


def _align_review_texts(original_texts, reviewed_texts):
    """Align normalized original and reviewed entry texts, permitting unspaced CJK boundaries (#4803).

    Returns ``(source_intervals, reviewed_intervals)`` in one shared coordinate space,
    or ``None`` if the ordered text differs or a non-CJK boundary omitted an ASCII space.
    """
    if not original_texts or not reviewed_texts:
        return ([], []) if not original_texts and not reviewed_texts else None
    if any(not text for text in original_texts) or any(not text for text in reviewed_texts):
        return None
    source_intervals = []
    reviewed_intervals = []
    oi = op = ri = rp = pos = 0
    orig_start = rev_start = 0
    while oi < len(original_texts) and ri < len(reviewed_texts):
        orig = original_texts[oi]
        rev = reviewed_texts[ri]
        step = min(len(orig) - op, len(rev) - rp)
        if orig[op:op + step] != rev[rp:rp + step]:
            return None
        op += step
        rp += step
        pos += step
        orig_done = op == len(orig)
        rev_done = rp == len(rev)
        if orig_done and rev_done:
            source_intervals.append((orig_start, pos))
            reviewed_intervals.append((rev_start, pos))
            oi += 1
            ri += 1
            op = rp = 0
            if oi < len(original_texts) and ri < len(reviewed_texts):
                pos += 1
                orig_start = rev_start = pos
        elif rev_done:
            reviewed_intervals.append((rev_start, pos))
            ri += 1
            rp = 0
            if ri >= len(reviewed_texts):
                return None
            if orig[op] == ' ':
                op += 1
                pos += 1
            elif not _is_cjk_join_boundary(reviewed_texts[ri - 1], reviewed_texts[ri]):
                return None
            rev_start = pos
        else:
            source_intervals.append((orig_start, pos))
            oi += 1
            op = 0
            if oi >= len(original_texts):
                return None
            if rev[rp] == ' ':
                rp += 1
                pos += 1
            elif not _is_cjk_join_boundary(original_texts[oi - 1], original_texts[oi]):
                return None
            orig_start = pos
    if oi != len(original_texts) or ri != len(reviewed_texts):
        return None
    return source_intervals, reviewed_intervals


def _get_review_source_span_fragments(source_text, original_text, source_span, fragments, *,
                                      non_breaking_spans=None):
    """Map an ordered partition within one source interval, supporting unspaced CJK fragment splits (#4803)."""
    try:
        return get_source_span_fragments(
            source_text,
            ' '.join(fragments) if original_text is None else original_text,
            source_span,
            fragments,
            non_breaking_spans=non_breaking_spans,
        )
    except SourceSpanError as error:
        if len(fragments) <= 1 or error.reason_code not in ('fragment_partition_mismatch', 'source_text_mismatch'):
            raise
    from dialogue_spans import _normalize, _normalize_with_offsets
    start, end = source_span
    normalized, offsets = _normalize_with_offsets(source_text[start:end])
    if original_text is not None and (not normalized or normalized != _normalize(original_text)):
        raise SourceSpanError('source_text_mismatch', fragment_number=1)
    needles = [_normalize(fragment) for fragment in fragments]
    spans, cursor, previous_end, had_space = [], 0, start, True
    for number, needle in enumerate(needles, 1):
        if not needle or not normalized.startswith(needle, cursor):
            raise SourceSpanError('fragment_partition_mismatch', fragment_number=number)
        left = start + offsets[cursor]
        right = start + offsets[cursor + len(needle) - 1] + 1
        if (not start <= left < right <= end or left < previous_end
                or _normalize(source_text[left:right]) != needle):
            raise SourceSpanError('fragment_offsets_unverified', fragment_number=number)
        if number > 1 and not had_space:
            gap = source_text[previous_end:left]
            if not (_is_cjk_join_boundary(needles[number - 2], needle)
                    or any(_is_unspaced_cjk_char(ch) for ch in gap)):
                raise SourceSpanError('fragment_partition_mismatch', fragment_number=number - 1)
        spans.append([left, right])
        previous_end = right
        cursor += len(needle)
        if number < len(needles):
            if normalized[cursor:cursor + 1] == ' ':
                cursor += 1
                had_space = True
            else:
                had_space = False
    if cursor != len(normalized):
        raise SourceSpanError('fragment_partition_mismatch', fragment_number=len(needles))
    if len(spans) > 1:
        protected = (
            [(item[0], item[1]) for item in non_breaking_spans]
            if non_breaking_spans is not None
            else [(item.start, item.end) for item in get_non_breaking_spans(source_text)]
        )
        for nb_start, nb_end in protected:
            if nb_end <= start or nb_start >= end:
                continue
            for number, (left, right) in enumerate(spans, 1):
                if (nb_start < right < nb_end) or (nb_start < left < nb_end):
                    raise SourceSpanError('non_breaking_span_split', fragment_number=number)
    return spans


def get_review_source_entries(entries, source_text):
    """Resolve inherited parent intervals only through a complete exact partition."""
    resolved = []
    position = 0
    while position < len(entries):
        entry = entries[position]
        stop = position + 1
        if 'source_span' in entry:
            while stop < len(entries) and entries[stop].get('source_span') == entry['source_span']:
                stop += 1
        group = entries[position:stop]
        if len(group) > 1:
            texts = [row['text'] for row in group]
            try:
                spans = _get_review_source_span_fragments(
                    source_text, None, entry['source_span'], texts, non_breaking_spans=())
            except SourceSpanError as error:
                raise SourceSpanError(error.reason_code, entry_number=position + 1,
                                      fragment_number=error.fragment_number) from error
            resolved.extend({**row, 'source_span': span} for row, span in zip(group, spans))
        else:
            resolved.append(entry)
        position = stop
    verify_review_source_spans(resolved, source_text)
    return resolved


def get_review_source_span_finding(error, *, entry_number=None):
    return {'code': 'review_source_span_unverified',
            'entry_number': error.entry_number or entry_number,
            'fragment_number': error.fragment_number,
            'reason_code': error.reason_code,
            'message': ('Review fragments require verified, ordered source spans; retain original entries. '
                        f'entry={error.entry_number or entry_number}; fragment={error.fragment_number}; '
                        f'reason={error.reason_code}.')}


def get_review_literal_source_digest(policy):
    """Full prepared-source digest bound by a script's literal policy."""
    if policy is None:
        return None
    if policy['boundary'] == 'selected_source_words_v1':
        return policy['scope_source']['prepared_source_sha256']
    return policy['source_sha256']


def is_review_literal_source(text, policy):
    """Verify a prepared source against a script's literal policy and scope."""
    import hashlib
    from literal_fidelity import _words
    if policy is None:
        return True
    if hashlib.sha256(text.encode('utf-8')).hexdigest() != get_review_literal_source_digest(policy):
        return False
    if policy['boundary'] != 'selected_source_words_v1':
        return True
    scope = policy['scope_source']
    words = list(_words(text))
    if len(words) != scope['total_words']:
        return False
    selected = ' '.join(words[scope['start_word']:])
    return (hashlib.sha256(selected.encode('utf-8')).hexdigest() == policy['source_sha256']
            and get_word_identity([selected]) == policy['source_words'])


def get_review_scope_coverage(text, entries):
    """Ordered raw-interval coverage of scoped rows, invariant under splits."""
    spans = []
    position = 0
    while position < len(entries):
        entry = entries[position]
        span = _get_scoped_row_span(entry, len(text))
        stop = position + 1
        while stop < len(entries) and entries[stop].get('source_span') == entry['source_span']:
            stop += 1
        group = entries[position:stop]
        if len(group) > 1:
            texts = [row['text'] for row in group]
            try:
                spans.extend(_get_review_source_span_fragments(
                    text, None, list(span), texts, non_breaking_spans=()))
            except SourceSpanError as error:
                raise ValueError('Scoped row intervals do not partition') from error
        else:
            spans.append(list(span))
        position = stop
    return get_scope_coverage_intervals(text, spans)


def _retained_parent_rows(text, scope, entries, parent_entries, parent_policy, active_policy):
    """Select the unique native parent suffix, then bind exact raw coverage.

    The legacy cut is inferred solely from the parent's own word partition;
    the child's ``script_start_entry`` and its local proof never select it.
    Verification compares merged raw intervals, so a genuine split or merge
    is accepted but an inserted excluded row cannot borrow retained authority.
    """
    if active_policy == parent_policy:
        retained = parent_entries
    else:
        cuts = []
        cursor = (parent_policy['scope_source']['start_word']
                  if parent_policy and parent_policy['boundary'] == 'selected_source_words_v1' else 0)
        for index, row in enumerate(parent_entries):
            count = sum(1 for _ in iter_literal_words(row['text']))
            if cursor == scope['start_word']:
                cuts.append(index)
            cursor += count
        cuts = [cut for cut in dict.fromkeys(cuts) if type(cut) is int
                and 0 <= cut < len(parent_entries)]
        if len(cuts) != 1:
            raise ValueError('Retained parent cut is not uniquely evidenced')
        retained = parent_entries[cuts[0]:]
    expected = get_review_scope_coverage(text, get_review_source_entries(retained, text))
    if get_review_scope_coverage(text, entries) != expected:
        raise ValueError('Scoped rows do not match the verified parent partition')
    return retained


def _get_scoped_row_span(entry, source_length):
    span = entry.get('source_span')
    if (not isinstance(span, (list, tuple)) or len(span) != 2
            or any(type(value) is not int for value in span)
            or not 0 <= span[0] < span[1] <= source_length):
        raise ValueError('Scoped row has no verified source span')
    return span


def verify_review_scoped_source_rows(text, entries, policy, *, parent_entries=None, scope_cut=None):
    """Bind inherited row spans to ordered words and an independently verified cut.

    Binding-level ``scope_cut`` evidence (produced by the scope-apply transaction
    over the parent rows) is the authority. A child-local ``cut_proof`` is only a
    hint and never grants authority. Legacy books without binding evidence fall
    back to parent-partition inference that never trusts child coordinates.
    """
    import hashlib
    from script_selection_binding import is_scope_cut_evidence
    scope = policy['scope_source']
    words = list(iter_literal_words(text))
    if scope['total_words'] != len(words) or scope['end_word'] != len(words):
        raise ValueError('Scoped source word count differs')
    expected = words[scope['start_word']:]
    spans = [_get_scoped_row_span(entry, len(text)) for entry in entries]
    for entry, span in zip(entries, spans):
        exact = get_source_span_fragments(text, entry['text'], list(span), [entry['text']])[0]
        if list(exact) != list(span):
            raise ValueError('Scoped row span overruns its exact raw text')
    coverage = get_review_scope_coverage(text, entries)
    if scope_cut is not None and not is_scope_cut_evidence(scope_cut):
        raise ValueError('Scope cut evidence is malformed')
    independent = scope_cut is not None
    if independent:
        if (scope_cut['source_sha256'] != hashlib.sha256(text.encode('utf-8')).hexdigest()
                or scope_cut['scope_policy_sha256'] != get_scope_identity(policy)
                or scope_cut['start_word'] != scope['start_word']):
            raise ValueError('Scope evidence does not match the child policy or prepared source')
    leading_intervals = None
    if independent and parent_entries is not None:
        parent_policy = get_literal_policy(parent_entries)
        if parent_policy is None:
            raise ValueError('Scope evidence parent identity differs from the saved source')
        if scope_cut['parent_policy_sha256'] not in (
                get_literal_policy_identity(parent_policy), scope['parent_policy_sha256']):
            raise ValueError('Scope evidence parent identity differs from the saved source')
    if independent:
        if (get_scope_coverage_digest(coverage) != scope_cut['coverage_sha256']
                or coverage[0][0] != scope_cut['outer_start']
                or coverage[-1][1] != scope_cut['outer_end']):
            raise ValueError('Scoped rows exceed the independently verified retained coverage')
        retained = None
        leading_intervals = [tuple(interval) for interval in coverage]
    else:
        proof = scope.get('cut_proof')
        if proof is not None and not is_scope_cut_proof(proof):
            raise ValueError('Scope cut proof is malformed')
        if parent_entries is not None:
            retained = _retained_parent_rows(text, scope, entries, parent_entries,
                                             get_literal_policy(parent_entries), policy)
            expected_coverage = get_review_scope_coverage(
                text, get_review_source_entries(retained, text))
            leading_intervals = [tuple(interval) for interval in expected_coverage]
        else:
            first_leading = next((position for position, item in enumerate(entries)
                                  if any(True for _ in iter_literal_words(item['text']))), len(entries))
            if first_leading or not spans or not expected or spans[0][0] < expected[0][1]:
                raise ValueError('Ambiguous leading punctuation requires frozen or saved-parent scope evidence')
            retained = None
    first_word = next((position for position, item in enumerate(entries)
                       if any(True for _ in iter_literal_words(item['text']))), len(entries))
    cursor = 0
    leading_end = None
    for index, (entry, span) in enumerate(zip(entries, spans)):
        if leading_intervals is not None and index < first_word:
            if not any(start <= span[0] and span[1] <= end
                       for start, end in leading_intervals):
                raise ValueError('Leading row span is outside the verified retained coverage')
            if leading_end is not None and span[0] < leading_end:
                raise ValueError('Leading rows are out of order')
            leading_end = span[1]
        for word, _, _ in iter_literal_words(entry['text']):
            if cursor >= len(expected) or expected[cursor][0] != word:
                raise ValueError('Scoped rows do not match the selected source words')
            word_start, word_end = expected[cursor][1], expected[cursor][2]
            if not span[0] <= word_start < word_end <= span[1]:
                raise ValueError('Scoped row span leaves its selected words')
            cursor += 1
    if cursor != len(expected):
        raise ValueError('Scoped rows do not cover the selected source words')


def is_review_inherited_literal_policy(active, original):
    """A saved-source hop inherits a policy or a strictly scoped child of it."""
    if original is None:
        return active is None
    if active is None:
        return False
    if active == original:
        return True
    if active['boundary'] != 'selected_source_words_v1':
        return False
    scope = active['scope_source']
    if original['boundary'] == 'selected_source_words_v1':
        parent = original['scope_source']
        parent_start, parent_total = parent['start_word'], parent['total_words']
        parent_prepared = parent['prepared_source_sha256']
    else:
        parent_start, parent_total = 0, original['source_words']['words']
        parent_prepared = original['source_sha256']
    if (scope['total_words'] != parent_total
            or scope['prepared_source_sha256'] != parent_prepared
            or not parent_start <= scope['start_word'] < scope['end_word'] <= parent_total):
        return False
    identity = get_literal_policy_identity(original)
    if scope['parent_policy_sha256'] != identity:
        return False
    return all(is_literal_marker_lineage(marker, original, uid, identity)
               for uid, marker in active['scope_chunks'].items())


def get_review_source_text(data_dir, script_path, script_bytes, entries):
    """Legacy text-only view of capture.

    A proven contradiction is reported distinctly by ``get_review_source_snapshot``
    and refused by the CLI. This read-only helper keeps its historical "no usable
    text" answer so callers that only need coordinates cannot mistake it for a
    usable source.
    """
    try:
        snapshot = get_review_source_snapshot(data_dir, script_path, script_bytes, entries)
    except ReviewSourceContradiction:
        return None
    return snapshot['text'] if snapshot is not None else None


def is_review_source_span_script(entries):
    """True when any entry carries a source_span. The one test for both the
    receipt contract and source capture, so the two cannot disagree."""
    return any('source_span' in entry for entry in entries)


class ReviewSourceContradiction(ValueError):
    """A verified saved parent cannot prove the child's claimed intervals.

    Distinct from a missing, changed or unbound source: the evidence exists and
    disagrees, so an annotation-only or boundary-preserving reply must not be
    allowed to publish, mint a receipt, or reuse an older one.
    """


def _resolve_source_ambiguity(candidates, entries, policy):
    """Choose the one candidate whose covered coordinates are provable.

    Repair/cleanup can differ outside the ranges a script actually covers, so
    several prepared variants can verify at the same saved coordinates. Collapse
    that ambiguity only when every saved interval is byte-identical at those
    coordinates in every candidate. A child that adds coverage over a saved
    parent must pass this test against the parent's *full* candidate set, or it
    inherits coordinates the parent never proved (Rule 21).
    """
    if len(candidates) == 1:
        return next(iter(candidates))
    if policy is None:
        intervals = {tuple(row['source_span']) for row in entries if 'source_span' in row}
        if intervals and all(len({text[start:end] for text in candidates}) == 1
                             for start, end in intervals):
            return min(candidates)
    raise ValueError('Prepared review source coordinates are unavailable or ambiguous')


# Loading a saved script adds one link to the same budget as saved copies.
MAX_REVIEW_SAVED_SOURCE_HOPS = MAX_SOURCE_BINDING_HOPS


def get_review_source_snapshot(data_dir, script_path, script_bytes, entries, *, _saved_ancestors=()):
    """Capture only a bound book source whose prepared coordinates verify."""
    if not is_review_source_span_script(entries):
        return None
    import hashlib
    from pathlib import Path
    from book_state_transaction import reuse_book_state, get_book_operation_token
    from project_scope_files import capture_scope_file
    from script_selection_binding import (_read_selection_state, _read_source_snapshot,
        _validated_script_entries, parse_script_binding, saved_binding_matches,
        check_binding_source, is_script_selection_pending, BINDING_NAME, MAX_BINDING_BYTES,
        get_scope_cut_from_binding)
    from source_encoding import get_decoded_source_text, get_normalized_source_newlines
    from generate_script import get_preprocessed_source
    from three_pass_generate import prepare_source_text
    try:
        active = os.path.abspath(script_path) == os.path.abspath(os.path.join(data_dir, 'annotated_script.json'))
        directory = data_dir if active else os.path.dirname(os.path.abspath(script_path))
        name = BINDING_NAME if active else Path(script_path).stem + '.selection_binding.json'
        with reuse_book_state(data_dir), file_lock(os.path.join(data_dir, 'state.json')):
            state = _read_selection_state(data_dir, required=active)
            _, raw_binding = capture_scope_file(directory, name, limit=MAX_BINDING_BYTES, include_bytes=True)
            binding = parse_script_binding(raw_binding)
            scope_cut = get_scope_cut_from_binding(binding)
            if not saved_binding_matches(binding, script_sha256=hashlib.sha256(script_bytes).hexdigest(),
                                         entries=entries):
                raise ValueError('Review script has no matching source binding')
            selected = state.get('input_file_path')
            if active and (is_script_selection_pending(state) or not isinstance(selected, str)):
                raise ValueError('Review source selection is unavailable')
            source_path = get_bound_source_path(data_dir, binding, active=active, selected=selected)
            saved_source = Path(source_path).suffix.lower() == '.json'
            if saved_source:
                ancestors = (*_saved_ancestors, os.path.normcase(os.path.abspath(script_path)))
                if os.path.normcase(os.path.abspath(source_path)) in ancestors:
                    raise ValueError('Review saved-source binding cycle')
                if len(ancestors) > MAX_REVIEW_SAVED_SOURCE_HOPS:
                    raise ValueError('Review saved-source binding hop limit exceeded')
            digest, raw = _read_source_snapshot(source_path, include_bytes=True, owning_root=data_dir)
            if digest != binding['source_sha256']:
                raise ValueError('Review source bytes changed')
            if active:
                check_binding_source(raw_binding, get_book_operation_token(data_dir, state=state),
                                     digest, source_path=source_path)
            identity = {'book_token': get_book_operation_token(data_dir, state=state) if active else None,
                        'source_path': source_path if active else None,
                        'sources': [{'source_path': source_path, 'source_sha256': digest,
                                     'binding_path': os.path.join(directory, name),
                                     'binding_sha256': hashlib.sha256(raw_binding).hexdigest()}]}
        policy = get_literal_policy(entries)
        scope_policy_mismatch = scope_cut is not None and (policy is None
            or policy['boundary'] != 'selected_source_words_v1'
            or get_scope_identity(policy) != scope_cut['scope_policy_sha256'])
        if saved_source:
            source_entries = _validated_script_entries(raw)
            original = get_review_source_snapshot(data_dir, source_path, raw, source_entries,
                                                  _saved_ancestors=ancestors)
            if original is None:
                raise ValueError('Selected saved source has no verified original coordinates')
            if scope_policy_mismatch:
                raise ReviewSourceContradiction(
                    'Scope evidence requires its established scoped child policy')
            # The parent may be provable only at its own intervals. Keep every
            # candidate it admitted: a child adding coverage has to verify at
            # all of them, or it borrows authority the parent never established.
            parent_candidates = original['candidates']
            child_candidates = set()
            for candidate in parent_candidates:
                if not is_review_literal_source(candidate, policy):
                    continue
                try:
                    resolved = get_review_source_entries(entries, candidate)
                    if policy and policy['boundary'] == 'selected_source_words_v1':
                        verify_review_scoped_source_rows(
                            candidate, resolved, policy, parent_entries=source_entries,
                            scope_cut=scope_cut)
                except ValueError as error:
                    # A child must be proved at every alternative the parent
                    # verified, in every authority mode. Dropping a disagreeing
                    # one lets the child's own claimed offsets pick the witness,
                    # publishing spans into the wrong variant and laundering old
                    # receipts. This strengthens, never replaces, the literal
                    # digest and independent scope-cut checks above.
                    raise ReviewSourceContradiction(
                        'Child source intervals are not proved by every parent candidate'
                    ) from error
                child_candidates.add(candidate)
            if not child_candidates:
                raise ReviewSourceContradiction(
                    'No parent-verified source proves the child literal or scoped policy')
            text = _resolve_source_ambiguity(child_candidates, entries, policy)
            source_policy = get_literal_policy(source_entries)
            if not is_review_inherited_literal_policy(policy, source_policy):
                raise ReviewSourceContradiction(
                    'Review inherited literal policy differs from the saved source policy')
            terminal = original['identity']['sources'][-1]['source_sha256']
            for inherited in (policy, source_policy):
                if (inherited is not None and 'input_sha256' in inherited
                        and inherited['input_sha256'] != terminal):
                    raise ReviewSourceContradiction(
                        'Inherited literal source identity differs from the original source')
            choices = set(original.get('strip_choices', (False, True)))
            if source_policy is not None and 'strip_front_matter' in source_policy:
                parent_choice = source_policy['strip_front_matter']
                if parent_choice not in choices:
                    raise ValueError('Parent literal preprocessing choice is not verified')
                choices = {parent_choice}
            child_choice = policy.get('strip_front_matter') if policy else None
            if child_choice is not None:
                if child_choice not in choices:
                    raise ReviewSourceContradiction(
                        'Child literal preprocessing choice differs from the captured source')
                choices = {child_choice}
            identity['sources'].extend(original['identity']['sources'])
            return {'text': text, 'identity': identity, 'strip_choices': choices,
                    'candidates': frozenset(child_candidates)}
        if scope_policy_mismatch:
            raise ValueError('Scope evidence requires its established scoped child policy')
        if policy and policy.get('input_sha256', digest) != digest:
            raise ValueError('Literal source identity differs from the captured source')
        decoded, _encoding = get_decoded_source_text(raw)
        decoded = get_normalized_source_newlines(decoded)
        strip_choices = get_strip_front_matter_choices(
            policy['strip_front_matter'] if policy
            and 'strip_front_matter' in policy else None)
        sources, valid_choices = set(), set()
        for strip_front_matter in strip_choices:
            try:
                prepared, _report = get_preprocessed_source(decoded, strip_front_matter=strip_front_matter)
                repaired, _report = prepare_source_text(prepared)
            except (ValueError, TypeError, UnicodeError, OSError):
                continue
            for text in (prepared, repaired):
                if not is_review_literal_source(text, policy):
                    continue
                try:
                    resolved = get_review_source_entries(entries, text)
                    if policy and policy['boundary'] == 'selected_source_words_v1':
                        verify_review_scoped_source_rows(text, resolved, policy, scope_cut=scope_cut)
                except ValueError:
                    continue
                sources.add(text)
                valid_choices.add(strip_front_matter)
        text = _resolve_source_ambiguity(sources, entries, policy)
        return {'text': text, 'identity': identity, 'strip_choices': valid_choices,
                'candidates': frozenset(sources)}
    except ReviewSourceContradiction as error:
        # Never collapse a proven contradiction into the legacy "no source"
        # path: that path deliberately tolerates annotation-only reviews, which
        # would otherwise publish over coordinates the parent disproved.
        record_failure('review_source_contradiction', error, task='review')
        raise
    except (OSError, ValueError, TypeError, UnicodeError) as error:
        record_failure('review_source_unavailable', error, task='review')
        return None


def get_review_source_binding(batch_entries, entries, literal_source_preserving=False, source_text=None):
    """Bind classic labels and immutable metadata to ordered source spans.

    Lossless boundary changes inherit only compatible source metadata. A model
    entry crossing conflicting metadata or a pause is partitioned at the source
    boundaries, retaining its labels without moving or discarding source facts.
    Punctuation drift can recover labels only for unique, unchanged per-entry
    word sequences, using the same label contract as index-only review.
    """
    report = get_review_field_report(entries)
    if not report['passed']:
        return None, report
    findings = []

    if source_text is not None:
        try:
            batch_entries = get_review_source_entries(batch_entries, source_text)
        except SourceSpanError as error:
            return None, {'passed': False, 'findings': [get_review_source_span_finding(error)]}

    original_texts = [" ".join(entry.get("text", "").split()) for entry in batch_entries]
    reviewed_texts = [" ".join(entry["text"].split()) for entry in entries]
    original_text = " ".join(original_texts)
    reviewed_text = " ".join(reviewed_texts)
    aligned_intervals = None
    if reviewed_text != original_text:
        aligned_intervals = _align_review_texts(original_texts, reviewed_texts)
    text_matched = reviewed_text == original_text or aligned_intervals is not None
    if literal_source_preserving and text_matched:
        audit = audit_literal_words(original_text, entries)
        if not audit['passed']:
            return None, {"passed": False, "findings": [{
                "code": "literal_source_word_mismatch",
                "message": "Review narration words could not be verified.", "details": audit}]}
    if not text_matched:
        try:
            source_ids = [get_review_text_identity(entry['text']) for entry in batch_entries]
            reply_ids = [get_review_text_identity(entry['text']) for entry in entries]
        except ValueError:
            source_ids, reply_ids = None, None
        if (source_ids is not None and source_ids == reply_ids
                and len(set(source_ids)) == len(source_ids)):
            labels = [{"n": i, "speaker": entry["speaker"], "instruct": entry["instruct"],
                       **get_review_annotations(entry)} for i, entry in enumerate(entries)]
            ordered, quality = get_review_label_binding(batch_entries, labels)
            if quality['passed']:
                bound, warnings = get_review_labelled_entries(batch_entries, ordered)
                return bound, {**quality, "source_bound_label_recovery": True, 'warnings': warnings}
            return None, quality
        if literal_source_preserving:
            audit = audit_literal_words(original_text, entries)
            if not audit["passed"]:
                findings.append({"code": "literal_source_word_mismatch",
                                 "message": "Review changed ordered narration words.",
                                 "details": audit})
        if not findings:
            findings.append({"code": "review_text_mismatch", "message": (
                "Reviewed entries must preserve the complete text in its original order; "
                "punctuation-only label recovery requires unique, unchanged entry correspondence.")})
        return None, {"passed": False, "findings": findings}

    if aligned_intervals is None:
        source_spans = []
        position = 0
        for original, text in zip(batch_entries, original_texts, strict=True):
            source_spans.append((position, position + len(text), original))
            position += len(text) + 1
        reviewed_intervals = []
        position = 0
        for text in reviewed_texts:
            reviewed_intervals.append((position, position + len(text)))
            position += len(text) + 1
    else:
        source_intervals, reviewed_intervals = aligned_intervals
        source_spans = [(start, stop, original)
                        for (start, stop), original in zip(source_intervals, batch_entries, strict=True)]
    source_numbers = {start: number for number, (start, _, _) in enumerate(source_spans, 1)}
    bound, warnings, span_fragments = [], [], {}
    for number, (entry, (position, end)) in enumerate(zip(entries, reviewed_intervals, strict=True), 1):
        sources = [(start, stop, original) for start, stop, original in source_spans
                   if start < end and stop > position]
        metadata = [{key: value for key, value in original.items()
                     if key not in ('speaker', 'text', 'instruct', 'pause_after')}
                    for _, _, original in sources]
        source_roles = [get_review_source_narration(original) for _, _, original in sources]
        if not sources:
            findings.append({"code": "review_metadata_conflict", "entry_number": number,
                             "message": "A reviewed entry has no matching source span."})
        else:
            # JSON identity also distinguishes nested bool/int values which
            # compare equal in Python. Never collapse distinct source facts.
            identities = [get_typed_metadata(value) for value in metadata]
            groups = []
            for i, source in enumerate(sources):
                if (i == 0 or identities[i] != identities[i - 1]
                        or source_roles[i] is not source_roles[i - 1]
                        or 'pause_after' in sources[i - 1][2]):
                    groups.append(([source], metadata[i]))
                else:
                    groups[-1][0].append(source)
            for group, facts in groups:
                start, stop, original = group[-1]
                left, right = max(position, group[0][0]), min(end, stop)
                row = {**copy.deepcopy(facts), "speaker": entry["speaker"],
                       "text": (entry["text"] if len(groups) == 1
                                else get_review_raw_text_slice(entry["text"], left - position, right - position)),
                       "instruct": entry["instruct"]}
                if right == stop and 'pause_after' in original:
                    row['pause_after'] = copy.deepcopy(original['pause_after'])
                if len(group) == 1 and start == left and stop == right:
                    row['text'] = original['text']
                if 'source_span' in facts:
                    if len(group) != 1:
                        findings.append(get_review_source_span_finding(
                            SourceSpanError('incompatible_source_intervals', fragment_number=1),
                            entry_number=source_numbers[start]))
                    else:
                        fragment = span_fragments.setdefault(start, {'original': original, 'rows': [],
                            'entry_number': source_numbers[start], 'changed': False})
                        fragment['rows'].append(row)
                        fragment['changed'] |= left != start or right != stop
                group_originals = [original for _, _, original in group]
                row, annotations, bracket_warning = get_review_bracket_role_bound_entry(
                    row, group_originals, get_review_annotations(entry))
                row, warning = get_review_speaker_bound_entry(row,
                    group_originals,
                    [original for _, _, original in sources], batch_entries,
                    annotations)
                row = apply_review_annotations(row, annotations)
                row = get_review_row_in_source_key_order(original, row)
                bound.append(row)
                if 'source_span' in facts and len(group) == 1:
                    span_fragments[start]['rows'][-1] = row
                if bracket_warning:
                    warnings.append({**bracket_warning, 'entry_number': number})
                if warning:
                    warnings.append({**warning, 'entry_number': number})
    if any(fragment['changed'] for fragment in span_fragments.values()):
        fragment_errors = []
        non_breaking_spans = get_non_breaking_spans(source_text) if isinstance(source_text, str) else None
        for fragment in span_fragments.values():
            if not fragment['changed']:
                continue
            original, rows = fragment['original'], fragment['rows']
            try:
                spans = _get_review_source_span_fragments(
                    source_text, original['text'], original['source_span'],
                    [row['text'] for row in rows],
                    non_breaking_spans=non_breaking_spans)
            except SourceSpanError as error:
                fragment_errors.append(get_review_source_span_finding(
                    error, entry_number=fragment['entry_number']))
                continue
            for row, span in zip(rows, spans):
                row['source_span'] = span
        findings.extend(fragment_errors)
        if not fragment_errors:
            try:
                verify_review_source_spans(bound, source_text)
            except SourceSpanError as error:
                findings.append(get_review_source_span_finding(error))
    # Inline findings (conflicting intervals, no source) and deferred fragment
    # errors are produced in different passes. Sort by source entry, stably, so
    # the one-attempt warning is in entry order with no failure moved, lost or
    # duplicated; entries without a number sort last rather than first.
    findings.sort(key=lambda finding: (
        finding['entry_number'] if isinstance(finding.get('entry_number'), int) else 1 << 30,
        finding.get('fragment_number') if isinstance(finding.get('fragment_number'), int) else 0))
    return (None if findings else bound), {"passed": not findings, "findings": findings,
                                         'warnings': warnings}


REVIEW_PARTIAL_EVENT = 'review_partial_label_retention'


def normalize_text(text):
    """Normalize text for comparison: lowercase, collapse whitespace, strip punctuation."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def ensure_review_not_cancelled():
    """Stop between review transactions, retaining the last durable checkpoint."""
    path = os.environ.get('ALEXANDRIA_REVIEW_CANCEL_FILE')
    if path:
        try:
            os.stat(path)
        except FileNotFoundError:
            return
        print('Review cancelled; saved checkpoint retained.', flush=True)
        raise SystemExit(0)

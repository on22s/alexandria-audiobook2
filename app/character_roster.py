"""Pure, bounded identity decisions for source-backed cast review (#1443).

The caller owns book/source binding, explicit approval and atomic persistence.
Quote locations support review; identity is established only by the decisions.
Nothing here alters a script, voice, chunk, audio file or generation checkpoint.
"""
import copy
import hashlib
import re

from json_depth import SCRIPT_MAX_JSON_DEPTH, is_json_depth_exceeded
from json_metadata import get_metadata_json_bytes
from speaker_identity import get_normalized_speaker_label
from source_evidence import (MAX_ENTRIES, MAX_EVIDENCE, MAX_SOURCE_CHARS, _require_keys, _require_text,
                             get_source_evidence_review, validate_source_evidence_packet)

MAX_ROSTER_BYTES = 2 * 1024**2
MAX_SERIES_ENTRIES = 1000
MAX_ALIASES = 32
MAX_RETIRED_IDS = 2000


def _validate_id(value):
    if not isinstance(value, str) or re.fullmatch(r'character_[0-9a-f]{20}', value) is None:
        raise ValueError('Expected an opaque character ID')


def _get_schema(value, *, proposal=False):
    keys = ('source_sha256', 'entries', 'decisions') if proposal else (
        'schema', 'source_sha256', 'source_characters', 'entries', 'retired_ids')
    schema = value.get('schema', 1) if isinstance(value, dict) else None
    if type(schema) is not int or schema not in (1, 2):
        raise ValueError('Unsupported roster schema')
    if schema == 2:
        if proposal:
            keys += ('schema', 'book_number', 'speakers', 'mentions')
        if 'series_id' in value:
            keys += ('series_id',)
            _require_text(value['series_id'], 1024, 'Series ID')
    _require_keys(value, keys, 'Proposal' if proposal else 'Roster')
    if schema == 2:
        if proposal:
            validate_book_number(value['book_number'])
            for field in ('speakers', 'mentions'):
                if not isinstance(value[field], (list, tuple)):
                    raise ValueError('Expected at most 200 attested book labels')
                get_book_labels(value[field])
        if (isinstance(value['entries'], list) and len(value['entries']) > MAX_SERIES_ENTRIES
                or isinstance(value.get('retired_ids'), list) and len(value['retired_ids']) > MAX_RETIRED_IDS
                or isinstance(value.get('decisions'), list) and len(value['decisions']) > MAX_SERIES_ENTRIES):
            raise ValueError('Character review exceeds its entry limit')
        if is_json_depth_exceeded(value, SCRIPT_MAX_JSON_DEPTH):
            raise ValueError('Character review exceeds maximum nesting depth')
        try:
            get_metadata_json_bytes(value, MAX_ROSTER_BYTES, 'Character review')
        except TypeError as exc:
            raise ValueError('Character review must contain JSON values') from exc
    return schema


def validate_book_number(number):
    if type(number) is not int or number < 1:
        raise ValueError('Expected a positive integer book number')


def get_book_labels(names):
    if not isinstance(names, (tuple, list, set, frozenset)) or len(names) > MAX_ENTRIES:
        raise ValueError('Expected at most 200 attested book labels')
    for name in names:
        _require_text(name, 1024, 'Book label')
    labels = {get_normalized_speaker_label(name).upper() for name in names}
    if '' in labels:
        raise ValueError('Empty book label')
    return labels


def get_alias_edge(alias):
    """A plain alias is available from the start, with no hidden link."""
    if isinstance(alias, str):
        _require_text(alias, 1024, 'Alias')
        return alias, 1, 1, 'series'
    if not isinstance(alias, dict) or 'name' not in alias or alias.keys() - {
            'name', 'scope', 'valid_from_book', 'reveal_at_book'}:
        raise ValueError('Invalid roster alias')
    _require_text(alias['name'], 1024, 'Alias')
    scope = alias.get('scope', 'series')
    start = alias.get('valid_from_book', 1)
    reveal = alias.get('reveal_at_book', start)
    validate_book_number(start)
    validate_book_number(reveal)
    if scope not in ('book', 'series') or reveal < start or (
            scope == 'book' and ('valid_from_book' not in alias or start != reveal)):
        raise ValueError('Invalid alias scope or reveal book')
    return alias['name'], start, reveal, scope


def _get_entry_packets(source_characters, fingerprint, entries, *, schema, series=False, saved=False, kept=frozenset()):
    limit = MAX_SERIES_ENTRIES if series else MAX_ENTRIES
    if not isinstance(entries, list) or not 1 <= len(entries) <= limit:
        raise ValueError(f'Roster requires between 1 and {limit} entries')
    from three_pass_generate import get_cast_from_data, is_cast_alias_allowed
    starts = set()
    labels = set()
    canonicals = set()
    cast, claims = [], []
    for entry in entries:
        keys = ('id', 'canonical_name', 'aliases', 'evidence')
        if schema == 2 and isinstance(entry, dict) and 'tier' in entry:
            keys += ('tier',)
            if type(entry['tier']) is not int or not 1 <= entry['tier'] <= 4:
                raise ValueError('Tier must be an integer from 1 to 4')
        _require_keys(entry, keys, 'Roster entry')
        aliases = entry['aliases']
        if not isinstance(aliases, list) or len(aliases) > MAX_ALIASES:
            raise ValueError('Each character supports at most 32 aliases')
        if len(starts) + len(aliases) > MAX_ENTRIES * MAX_ALIASES:
            raise ValueError('Series alias budget exceeded')
        canonical = entry['canonical_name']
        _require_text(canonical, 1024, 'Canonical name')
        if schema == 2:
            owner = get_normalized_speaker_label(canonical).upper()
            if owner in canonicals:
                raise ValueError('Duplicate series canonical name')
            canonicals.add(owner)
            seen = set()
            for alias in aliases:
                name, start, _, _ = get_alias_edge(alias)
                label = get_normalized_speaker_label(name).upper()
                if not label:
                    raise ValueError('Alias must have a visible name')
                if label in seen:
                    raise ValueError('A character can list the same alias only once')
                if (label, start) in starts:
                    raise ValueError('Each alias needs one owner at its starting book')
                if not is_cast_alias_allowed(label, owner, saved=saved or (label, owner) in kept):
                    raise ValueError('Invalid protected cast alias')
                seen.add(label)
                starts.add((label, start))
                labels.add(label)
            # Temporal edges must never be flattened before selecting a book.
            aliases = []
        else:
            for alias in aliases:
                _require_text(alias, 1024, 'Alias')
            normalized = [a.strip().upper() for a in aliases]
            if len(set(normalized)) != len(normalized) or canonical.strip().upper() in normalized:
                raise ValueError('Aliases must be distinct and differ from their canonical name')
        cast.append({'name': canonical, 'aliases': list(aliases)})
        claims.append({key: entry[key] for key in ('id', 'canonical_name', 'evidence')})
    if labels & canonicals:
        raise ValueError('An alias collides with a canonical name')
    # Validate all packets before any source scan, including IDs across packets.
    packets = [{'source_sha256': fingerprint, 'entries': claims[offset:offset + MAX_ENTRIES]}
               for offset in range(0, len(claims), MAX_ENTRIES)]
    for packet in packets:
        validate_source_evidence_packet(source_characters, fingerprint, packet)
    if len({row['id'] for row in claims}) != len(claims):
        raise ValueError('Duplicate series character ID')
    get_cast_from_data(cast, saved=saved, kept=kept)
    return packets, cast


def _get_evidence_review(source, packets):
    # Preserve the single-book worst-case budget of full-source quote searches.
    if sum(len(row['evidence']) for packet in packets for row in packet['entries']) > MAX_ENTRIES * MAX_EVIDENCE:
        raise ValueError('Too many evidence claims for one review')
    report = get_source_evidence_review(source, packets[0])
    for packet in packets[1:]:
        part = get_source_evidence_review(source, packet)
        report['entries'].extend(part['entries'])
        for key, count in part['counts'].items():
            report['counts'][key] += count
    return report


def validate_character_roster(roster):
    """Validate a saved/imported historical record without scanning a new source."""
    schema = _get_schema(roster)
    _get_entry_packets(roster['source_characters'], roster['source_sha256'], roster['entries'],
                      schema=schema, series='series_id' in roster, saved=True)
    retired = roster['retired_ids']
    if not isinstance(retired, list) or len(retired) > MAX_RETIRED_IDS:
        raise ValueError('Retired character history exceeds the supported limit')
    for identity in retired:
        _validate_id(identity)
    if len(set(retired)) != len(retired) or set(retired) & {e['id'] for e in roster['entries']}:
        raise ValueError('Retired IDs must be distinct and cannot be active')


def get_validated_character_decisions(decisions, *, series=False):
    """Validate all decision structures before source reads or transition checks."""
    limit = MAX_SERIES_ENTRIES if series else MAX_ENTRIES
    if not isinstance(decisions, list) or len(decisions) > limit:
        raise ValueError(f'At most {limit} explicit decisions are supported')
    result = []
    for decision in decisions:
        _require_keys(decision, ('action', 'from_ids', 'to_ids'), 'Decision')
        action, before, after = (decision[k] for k in ('action', 'from_ids', 'to_ids'))
        if not isinstance(action, str) or action not in ('add', 'update', 'merge', 'split', 'retire'):
            raise ValueError('Unsupported identity decision')
        for identities in (before, after):
            if not isinstance(identities, list) or len(identities) > MAX_ENTRIES:
                raise ValueError('Invalid decision identity list')
            for identity in identities:
                _validate_id(identity)
            if len(set(identities)) != len(identities):
                raise ValueError('Repeated identity in a decision')
        result.append((action, set(before), set(after)))
    return result


def validate_character_roster_proposal(proposal):
    """Preflight for a single book transaction, never a series-wide write."""
    schema = _get_schema(proposal, proposal=True)
    _get_entry_packets(MAX_SOURCE_CHARS, proposal['source_sha256'], proposal['entries'], schema=schema, saved=True)
    get_validated_character_decisions(proposal['decisions'])


def _get_transition_retirements(previous, entries, decisions, source_changed):
    old = {e['id']: e for e in previous['entries']} if previous else {}
    new = {e['id']: e for e in entries}
    retired = set(previous['retired_ids']) if previous else set()
    if retired & set(new):
        raise ValueError('A retired identity cannot be reused')
    used_inputs, used_outputs = set(), set()
    large = max(len(old), len(new)) > MAX_ENTRIES
    old_ids, new_ids = set(old), set(new)
    for action, inputs, outputs in get_validated_character_decisions(decisions, series=large):
        if inputs - old_ids or outputs - new_ids:
            raise ValueError('Decision references an absent identity')
        if inputs & used_inputs or outputs & used_outputs:
            raise ValueError('An identity cannot participate in competing decisions')
        valid = (
            action == 'add' and not inputs and len(outputs) == 1 and not outputs & old_ids
            or action == 'update' and len(inputs) == 1 and inputs == outputs
            or action == 'merge' and len(inputs) >= 2 and len(outputs) == 1 and outputs <= inputs
            or action == 'split' and len(inputs) == 1 and len(outputs) >= 2 and not (outputs & old_ids - inputs)
            or action == 'retire' and len(inputs) == 1 and not outputs
        )
        if not valid:
            raise ValueError('Decision shape would steal, replace or ambiguously reuse an identity')
        # A merge/retire cannot leave a consumed identity active elsewhere.
        if (inputs - outputs) & new_ids:
            raise ValueError('A consumed identity must be removed from the resulting roster')
        used_inputs.update(inputs); used_outputs.update(outputs)
    required_old = {i for i in old if i not in new or old[i] != new[i] or source_changed}
    required_new = {i for i in new if i not in old or old[i] != new[i] or source_changed}
    if required_old - used_inputs or required_new - used_outputs:
        raise ValueError('Every changed, added or removed identity requires an explicit decision; source revisions require reconciliation')
    retired.update(old_ids - new_ids)
    if len(retired) > MAX_RETIRED_IDS:
        raise ValueError('Retired character history exceeds the supported limit')
    return sorted(retired)


def get_character_roster_review(source_text, previous, proposal, *, source_changed=False, kept=frozenset()):
    """Return a detached proposal review; ambiguous/missing claims block approval.

    Callers must validate all external bytes and book/source preparation guards
    before this function. Approval must recompute against the current snapshot.
    Only alias pairs from the cast in that snapshot may be passed as kept.
    Pure series reviews can exceed 200 entries. The book writer always calls
    validate_character_roster_proposal first and only stores book-sized drafts.
    """
    if type(source_changed) is not bool:
        raise ValueError('Source reconciliation flag must be boolean')
    _require_text(source_text, MAX_SOURCE_CHARS, 'Source')
    fingerprint = hashlib.sha256(source_text.encode('utf-8')).hexdigest()
    schema = _get_schema(proposal, proposal=True)
    if proposal['source_sha256'] != fingerprint:
        raise ValueError('Source fingerprint differs; prepare a new review for this revision')
    if previous is not None:
        validate_character_roster(previous)
        if previous['schema'] == 2 and (schema != 2 or previous.get('series_id') != proposal.get('series_id')):
            raise ValueError('Cannot drop or change a series binding')
    packets, cast = _get_entry_packets(len(source_text), fingerprint, proposal['entries'],
                                       schema=schema, series='series_id' in proposal, kept=kept)
    changed = previous is not None and (source_changed or previous['source_sha256'] != fingerprint)
    retired = _get_transition_retirements(previous, proposal['entries'], proposal['decisions'], changed)
    report = _get_evidence_review(source_text, packets)
    roster = {'schema': schema, 'source_sha256': fingerprint, 'source_characters': len(source_text),
              'entries': proposal['entries'], 'retired_ids': retired}
    if schema == 2:
        from fitts_series_cast import get_book_cast_view
        if 'series_id' in proposal:
            roster['series_id'] = proposal['series_id']
        cast = get_book_cast_view(roster, proposal['book_number'], speakers=proposal['speakers'],
                                  mentions=proposal['mentions'])['cast']
        if not cast:
            raise ValueError('No cast members are attested in this book')
    return copy.deepcopy({'roster': roster, 'cast': cast, 'decisions': proposal['decisions'],
                          'source_changed': changed, 'evidence': report,
                          'can_approve': all(row['status'] == 'exact' for entry in report['entries'] for row in entry['evidence'])})

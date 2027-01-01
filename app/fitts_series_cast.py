"""Project a read-only series roster into one book's prompt and voice choices."""

from character_roster import (get_alias_edge, get_book_labels, validate_book_number,
                              validate_character_roster)
from source_evidence import MAX_ENTRIES, _require_text
from speaker_identity import get_normalized_speaker_label


def get_book_cast_view(roster, book_number, *, speakers, mentions=(), approved_voices=None,
                       voice_profiles=None, voice_pool=None):
    """Use attested display labels, never a future canonical name, to select rows.

    The newest applicable start wins, even when its owner has not been revealed.
    Tier 1 and 2 allow mentions. Untiered characters require speech like Tier 3.
    Explicit voice choices and (age, gender) profiles are keyed by opaque ID.
    Only a revealed Tier 4 speaker without a choice can borrow a pool voice.
    """
    validate_book_number(book_number)
    validate_character_roster(roster)
    for mapping, label in ((approved_voices, 'Approved voices'), (voice_profiles, 'Voice profiles'),
                           (voice_pool, 'Voice pool')):
        if mapping is not None and not isinstance(mapping, dict):
            raise ValueError(f'{label} must be a mapping')
    spoken = get_book_labels(speakers)
    present = spoken | get_book_labels(mentions)
    canonicals = set()
    for row in roster['entries']:
        canonical = get_normalized_speaker_label(row['canonical_name']).upper()
        if canonical in canonicals:
            raise ValueError('Duplicate canonical name')
        canonicals.add(canonical)
    owners = {}
    for row in roster['entries']:
        for alias in row['aliases']:
            name, start, reveal, scope = get_alias_edge(alias)
            if start > book_number or (scope == 'book' and start != book_number):
                continue
            label = get_normalized_speaker_label(name).upper()
            if label in canonicals:
                raise ValueError('An alias collides with a canonical name')
            if label in owners and start == owners[label][0]:
                raise ValueError('Each alias needs one owner at its starting book')
            if label not in owners or start > owners[label][0]:
                owners[label] = (start, row['id'], name, reveal)

    unlocked, disguised = {}, {}
    cast, aliases, voices = [], {}, {}
    for _, identity, name, reveal in owners.values():
        target = unlocked if book_number >= reveal else disguised
        target.setdefault(identity, []).append(name)

    for row in roster['entries']:
        identity = row['id']
        tier = row.get('tier', 3)
        attested = present if tier <= 2 else spoken
        cast.extend({'name': name, 'aliases': []} for name in disguised.get(identity, [])
                    if get_normalized_speaker_label(name).upper() in attested)
        name = row['canonical_name']
        visible = unlocked.get(identity, [])
        labels = {get_normalized_speaker_label(item).upper() for item in (name, *visible)}
        if not labels & attested:
            continue
        cast.append({'name': name, 'aliases': visible})
        aliases.update(dict.fromkeys(visible, name))
        if labels & spoken:
            voice = (approved_voices or {}).get(identity)
            profile = (voice_profiles or {}).get(identity)
            if voice is None and tier == 4 and profile is not None:
                if not isinstance(profile, tuple) or len(profile) != 2:
                    raise ValueError('A pool profile needs an age and gender pair')
                for tag in profile:
                    _require_text(tag, 1024, 'Voice profile')
                voice = (voice_pool or {}).get(profile)
            if voice is not None:
                _require_text(voice, 1024, 'Voice')
                voices[name] = voice
    if len(cast) > MAX_ENTRIES:
        raise ValueError('Book cast exceeds 200 entries')
    return {'cast': cast, 'aliases': aliases, 'voices': voices}

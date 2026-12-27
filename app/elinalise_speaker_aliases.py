"""Speaker normalization, honorific folding, and alias proposal guards for persona generation."""

import re
import unicodedata
from tts import get_voice_alias, is_narrator_name, voice_is_set
from voice_candidates import SUGGESTION_NOTES, USED_BY_CATEGORY
from replaced_voice_lines import (
    get_person_words,
    get_speaking_name,
    get_voice_card_entry,
    is_same_person_card,
)
from speaker_identity import (
    get_case_folded,
    is_speaker_merge_allowed,
    resolve_speaker_label,
    get_speaker_label_index,
    get_validated_alias_graph,
    get_safe_alias_proposals,
    resolve_alias_source,
    get_main_speaker_identity_key,
    get_speaker_identity_key,
)
from voice_collisions import get_person_key, get_saved_spellings, is_one_voice, is_split_person


HONORIFIC_RE = re.compile(r'^(mr|mrs|ms|miss|dr|prof|sir|lady|lord)\.?\s+')


def normalize_speaker_name(name, strip_honorifics=True):
    """Fold a speaker label for comparison.

    TWO KINDS OF FOLDING, AND THEY ARE NOT EQUALLY SAFE. Case and punctuation
    can always be folded: no two characters are distinguished by capitalisation
    alone, and the live config relies on this - EMILIA/Emilia, REINHARD/
    Reinhard and nine other pairs are one character each.

    An HONORIFIC is different. For a married couple it is the only
    distinguishing token, and stripping it merged MR. BENNET with MRS. BENNET
    in Pride and Prejudice - along with the Hilberys, the Allens, the Halls and
    the Van der Luydens, six of twenty-eight books. Three characters resolved
    to one voice and nothing failed.

    `scoring.normalize` reached this conclusion for the evaluation path and
    folds punctuation only, commenting "this must not merge distinct
    characters". This is the production path catching up. The default is kept
    for callers doing loose alias heuristics; `_resolve_to_canonical` decides
    per roster whether stripping is safe.
    """
    if not isinstance(name, str):
        return ""
    s = get_case_folded(unicodedata.normalize("NFC", name.strip()))
    if strip_honorifics:
        s = HONORIFIC_RE.sub('', s)
    s = ''.join(c for c in s if c.isalnum() or c.isspace()
                or unicodedata.category(c).startswith('M'))
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def get_exact_alias_match(speaker, existing_names):
    """Return a shared exact identity match with protected labels preserved."""
    if not speaker:
        return None
    allowed = [name for name in existing_names
               if get_case_folded(speaker.strip()) == get_case_folded(name.strip())
               or is_speaker_merge_allowed(speaker, name)]
    return resolve_speaker_label(speaker, allowed)


def is_fold_only_claim_on_configured_name(speaker, candidate, voice_config):
    """True when an accent-only match would replace or pick between configured voices.

    `get_exact_alias_match` excludes the speaker itself from the candidate
    list, which is right: a name is not its own alias. That exclusion must not
    also forget that the configured entries already carry this spelling, or a
    fold-only sibling claims it and the saved `alias_of` sends the speaker to
    the sibling's voice (#2464 A1). Main's pre-#2378 key tells the two shapes
    apart: it matches case/punctuation variants, so those aliases stay
    exactly main's, and it cannot match an accent-only sibling, which is the
    shape this guard refuses. A fold that also reaches another person, such as
    ANN ABELL beside ANNA BELL, stays unresolved, so no separately configured
    voice is chosen for another. A speaker with no configured entry keeps the
    disclosed #2378 fold fallback and is still served by the saved spelling of
    the same person. `is_split_person` answers for a person with two voices (#3413).
    """
    speaker_key = get_main_speaker_identity_key(speaker)
    if not speaker_key or speaker_key == get_main_speaker_identity_key(candidate):
        return False
    folded_key = get_speaker_identity_key(speaker)
    if folded_key != get_speaker_identity_key(candidate):
        return False  # a different name, not an accent-only spelling
    if any(get_main_speaker_identity_key(name) == speaker_key
           for name in voice_config):
        return True
    shared = [name for name in voice_config if get_speaker_identity_key(name) == folded_key]
    return len(shared) > 1 and any(get_person_key(name) != get_person_key(speaker) for name in shared)


def _alias_target_reaches_or_fails(candidate: str, speaker: str, voice_config: dict) -> bool:
    """True when the alias chain from `candidate` visits `speaker` or loops (#3846)."""
    current, seen = candidate, set()
    for _ in range(16):
        if current == speaker or current in seen:
            return True
        seen.add(current)
        entry = (voice_config or {}).get(current)
        if not isinstance(entry, dict):
            return False
        alias = get_voice_alias(entry)
        if alias is None:
            return False
        current = alias
    return True


def _is_cross_person_collision(speaker: str, candidate: str, voice_config: dict) -> bool:
    """True when a spacing-collapsed match would overwrite or choose between separate people (#3699)."""
    if is_same_person_card(speaker, candidate) or not get_person_words(speaker):
        return False
    if bool(voice_config.get(speaker)) or any(
        bool(voice_config.get(name)) for name in get_saved_spellings(voice_config, speaker)
    ):
        return True
    folded = get_speaker_identity_key(speaker)
    shared = [name for name in voice_config if folded and get_speaker_identity_key(name) == folded]
    return len(shared) > 1 and not is_one_voice(voice_config, shared)


def get_exact_alias_proposal(speaker, voice_config):
    """The step-1 alias proposal for one speaker, or None.

    This is the one answer the persona path and the differential share: the
    exact-name heuristic, preferring same-person spellings first, minus the
    accent-only claim on a spelling the config already carries (#2464 A1),
    minus a person with two saved voices (#3413), minus separately configured
    space-split people (#3699), and minus targets that already point back to
    `speaker` through `alias` or `alias_of` (#3846).
    """
    speaker_words = get_person_words(speaker)
    same_person = [
        name for name in voice_config
        if name != speaker and speaker_words and get_person_words(name) == speaker_words
    ]
    heuristic_alias = get_exact_alias_match(speaker, same_person) if same_person else None
    if not heuristic_alias:
        heuristic_alias = get_exact_alias_match(
            speaker, [name for name in voice_config if name != speaker])
    if heuristic_alias and (
        is_split_person(voice_config, heuristic_alias)
        or is_fold_only_claim_on_configured_name(speaker, heuristic_alias, voice_config)
        or _is_cross_person_collision(speaker, heuristic_alias, voice_config)
        or _alias_target_reaches_or_fails(heuristic_alias, speaker, voice_config)
    ):
        return None
    return heuristic_alias


def get_safe_persona_alias_proposals(
    proposals: dict[str, str],
    roster: list[str],
    existing_aliases: dict[str, str] | None = None,
    voice_config: dict | None = None,
) -> dict[str, str]:
    """Validate automatic persona aliases, keeping multiple spellings of one person (#3728).

    Delegates to `get_safe_alias_proposals` so every human-key, protected-label,
    conflict, and cycle rule stays single-sourced, while allowing 2+ spellings of
    one person (`get_person_key`) to link to the same exact roster target even when
    the canonical spelling sorts after a variant or 3+ spellings share one person.
    An accepted link to a near name holds for the other spellings of the person too.
    Also refuses any proposed link that closes a loop with a legacy `alias` (#3846).
    """
    existing = {} if existing_aliases is None else existing_aliases
    roster_set = set(roster)
    targets_by_fold: dict[str, set[str]] = {}
    for variant, canonical in proposals.items():
        if isinstance(variant, str) and isinstance(canonical, str):
            targets_by_fold.setdefault(get_speaker_identity_key(variant), set()).add(
                get_speaker_identity_key(canonical)
            )
    same_person_proposals: dict[str, str] = {}
    other_proposals: dict[str, str] = {}
    for variant, canonical in proposals.items():
        if (
            isinstance(variant, str)
            and isinstance(canonical, str)
            and canonical in roster_set
            and (canonical not in proposals or canonical in existing)
            and variant != canonical
            and (person := get_person_key(variant))
            and person == get_person_key(canonical)
            and len(targets_by_fold.get(get_speaker_identity_key(variant), set())) == 1
        ):
            same_person_proposals[variant] = canonical
        else:
            other_proposals[variant] = canonical
    safe = get_safe_alias_proposals([other_proposals], roster, existing) if other_proposals else {}
    for variant, canonical in other_proposals.items():
        # The shared rule keeps one spelling per name. The other spellings of the person follow it.
        twin = next((name for name in safe if proposals[name] == canonical and get_person_key(name) == get_person_key(variant)), None)
        if twin and variant not in {*safe, *safe.values()}:
            safe[variant] = safe[twin]
    for variant, canonical in same_person_proposals.items():
        single = get_safe_alias_proposals([{variant: canonical}], [canonical], existing)
        if variant in single:
            target = single[variant]
        elif (variant not in existing and is_speaker_merge_allowed(variant, canonical)
              and (canonical in {*existing, *existing.values()} or variant not in existing.values())):
            # A saved link of another spelling or of a near name is no reason for a second voice (#3728).
            target = existing.get(canonical, canonical)  # both spellings must link to the same name
        else:
            continue
        candidate_graph = {**existing, **safe, variant: target}
        try:
            get_validated_alias_graph(candidate_graph)
        except ValueError:
            continue
        safe[variant] = target
    if voice_config:
        trial = {
            name: dict(card) if isinstance(card, dict) else card
            for name, card in voice_config.items()
        }
        for variant, target in list(safe.items()):
            raw_target = proposals.get(variant, target)
            if _alias_target_reaches_or_fails(raw_target, variant, trial):
                safe.pop(variant, None)
                continue
            prev = trial.get(variant)
            trial[variant] = {**(prev if isinstance(prev, dict) else {}), "alias_of": raw_target}
            if _alias_target_reaches_or_fails(raw_target, variant, trial):
                safe.pop(variant, None)
                if prev is None:
                    trial.pop(variant, None)
                else:
                    trial[variant] = prev
    return safe


def _is_card_voice_set(card) -> bool:
    """Safely check `tts.voice_is_set` on a card that may be missing or damaged."""
    if not isinstance(card, dict):
        return False
    description = card.get("description")
    if description is not None and not isinstance(description, str):
        card = {**card, "description": ""}
    return voice_is_set(card)


def has_old_link_to_a_voice(speaker: str, voice_config: dict, speakers: set[str]) -> bool:
    """Whether the card has only the `alias` field of older books, and it leads to someone's voice (#3841).

    One of the `speakers` of the script counts too, because the run gives everybody with lines a voice. A run cannot link one
    narrator spelling to another, so one without a card goes on speaking through the link of the other.
    """
    card = get_voice_card_entry(voice_config, speaker)[1] if is_narrator_name(speaker) else voice_config.get(speaker)
    if not (isinstance(card, dict) and not card.get("alias_of") and get_voice_alias(card) is not None):
        return False
    end = get_speaking_name(speaker, voice_config)
    if end in (None, speaker):
        return False
    speaking = voice_config[end]
    return end in speakers or _is_card_voice_set(speaking) or (isinstance(speaking, dict) and bool(speaking.get("voice")))


# The voice on a card, and the notes about it. A run writes these, and a link brings those of the other card.
VOICE_FIELDS = {"type", *USED_BY_CATEGORY, *SUGGESTION_NOTES, "adapter_generation_sha256", "seed", "description", "character_style", "default_style",
                "persona_status", "persona_ref", "persona_state", "age_group", "gender", "candidates", "active_candidate", "alias", "alias_of"}


def has_user_settings(card: dict) -> bool:
    """Whether a card has more than a voice. Every other field counts as the user's, so a new one is safe without a change here."""
    saved = card.get("candidates")
    if isinstance(saved, list) and len(saved) > _is_card_voice_set(card):  # a saved voice beside the one on the card
        return True
    return any(value and field not in VOICE_FIELDS and (field != "voice_status" or value not in ("unassigned", "generated")) for field, value in card.items())


def is_link_in_the_way(name: str, speaker: str, voice_config: dict, speakers: set[str], is_requested: bool, keeps_card: bool = False) -> bool:
    """Whether a link to `name` would keep `speaker` from a voice of its own (#3728).

    Only the `speakers` have lines, so no run makes a voice for another card. A character that the user names gets a new
    voice, and so does one without a voice. A link stays right if it keeps two spellings together. `keeps_card` says
    that a link would switch off something on the card of `speaker`. A voice never goes to the end of another name's link.
    """
    speaking = get_speaking_name(name, voice_config)
    end = speaking or name
    has_voice = speaking is not None and _is_card_voice_set(voice_config[speaking])
    has_own_voice = get_speaking_name(speaker, voice_config) == speaker and _is_card_voice_set(voice_config[speaker])
    if keeps_card and (end in speakers or has_voice) or has_own_voice and get_voice_alias(voice_config.get(name)):  # that end can get a voice in this run
        return True
    if not is_requested and (end in speakers or has_voice or has_own_voice and not speaking):  # the save doesn't let an empty card take a voice
        return False
    others = [other for other in speakers if other != speaker and get_person_key(other) == get_person_key(speaker)]
    return not (has_voice and others or get_person_key(end) != get_person_key(speaker) and any(
        other in voice_config and get_speaking_name(other, voice_config) == end != other for other in others))


def get_batch_spelling_groups(
    speakers: list[str],
    voice_config: dict,
    original_aliases: dict[str, str],
    recovered_speaker: str = "",
    requested_speaker: str = "",
) -> tuple[dict[str, str], dict[tuple, str]]:
    """Group spellings of one person in this run so at most one voice is designed (#3728).

    Returns ``(alias_proposals, protected_reps)`` where ``alias_proposals`` links extra
    spellings to their chosen representative and ``protected_reps`` maps each protected
    person key (e.g. ``Narrator``/``NARRATOR``, which cannot take ``alias_of``) to its
    single representative.
    """
    candidates = get_unique_speakers(speakers, {}, voice_config, original_aliases, requested_speaker)
    by_person: dict[tuple, list[str]] = {}
    for speaker in candidates:
        person = get_person_key(speaker)
        if person:
            by_person.setdefault(person, []).append(speaker)
    proposals: dict[str, str] = {}
    protected_reps: dict[tuple, str] = {}
    for person, group in by_person.items():
        if len(group) < 2:
            continue
        if recovered_speaker in group:
            representative = recovered_speaker
        else:
            configured = [name for name in group if name in voice_config]
            with_voice = [name for name in configured if _is_card_voice_set(voice_config.get(name))]
            with_speaking = [name for name in configured if get_speaking_name(name, voice_config)]
            # The links of the user stay as they are. A link between two spellings of the person lets only its end speak for a
            # third one, and a name that differs only by case from a linked one can't lead to somebody else.
            get_key = get_main_speaker_identity_key
            ends = {get_key(end) for link, end in original_aliases.items() if get_person_key(link) == person}
            linked = {get_key(link) for link in original_aliases}
            linked_to = sorted((name for name in group if is_speaker_merge_allowed(*group[:2])
                                and (name in original_aliases.values() or get_key(name) in ends | linked)),
                               key=lambda name: (get_key(name) in ends, get_key(name) in linked, name in original_aliases.values()))
            requested = [name for name in group if name == requested_speaker]
            representative = (linked_to or requested or with_voice or with_speaking or configured or group[:1])[-1]
        for other in group:
            if other == representative:
                continue  # A card is no reason to design twice: the Voices tab saves a preset for every name.
            if is_speaker_merge_allowed(other, representative):
                proposals[other] = representative
            else:
                protected_reps[person] = representative
    return proposals, protected_reps


def get_unique_speakers(selected_speakers, resolved_aliases, voice_config,
                        original_aliases, requested_speaker=""):
    """Speakers that still need a persona: no registry name of their own.

    A spelling is an existing character only when main's key finds an alias
    source for it (`resolve_alias_source`), so a project speaker the fold could
    match to an accented alias stays a new character (#2464 r7 B3). The run's own
    speakers and the configured keys are the known names: the person the caller
    already has is never claimed by a fold-only edge. The human-alias guard in
    `get_safe_alias_proposals` may drop a folded proposal for the same spelling;
    the speaker then reaches this filter and is designed, so no voice is lost.
    A speaker without a voice that is the terminal target of an alias source
    (e.g. `JOSÉ -> José`, and `José` has no card or only the preset of the
    Voices tab) is not itself an alias and still needs its own voice (#3846).
    """
    known_names = list(voice_config) + list(selected_speakers)
    unique = []
    for speaker in selected_speakers:
        if speaker in resolved_aliases:
            continue
        source = resolve_alias_source(speaker, original_aliases, known_names)
        if source is not None:
            card = voice_config.get(speaker)
            has_own_card = isinstance(card, dict)  # the link of another spelling doesn't speak for it
            is_unset = not card or has_own_card and not _is_card_voice_set(card)
            if speaker not in original_aliases and (
                    has_own_card and (speaker == requested_speaker or is_unset and get_voice_alias(card) in (None, speaker))
                    or is_unset and (_alias_target_reaches_or_fails(source, speaker, voice_config)
                                     or (end := get_speaking_name(speaker, voice_config)) and get_person_key(end) == get_person_key(speaker)
                                     and not _is_card_voice_set(voice_config[end]))):
                unique.append(speaker)
            continue
        unique.append(speaker)
    return unique


def honorifics_are_distinguishing(allowed):
    """True when stripping honorifics would merge two entries of this roster.

    Checked against the ACTUAL roster rather than assumed, because the answer
    differs per book: Pride and Prejudice has both Bennets, most books have
    neither.

    A collision only counts when KEEPING the honorific resolves it. The first
    version returned True on any post-normalization duplicate, which included
    pure case variants - the live config's EMILIA/Emilia and
    NOT-SATELLA/Not-Satella. Those collide with honorifics kept too, since case
    folding always applies, so honorifics buy nothing there; the book just paid
    stricter matching for every one of its characters.
    """
    stripped_seen, intact_seen = set(), set()
    collided = set()
    for name in allowed or ():
        stripped = normalize_speaker_name(name, strip_honorifics=True)
        intact = normalize_speaker_name(name, strip_honorifics=False)
        if not stripped:
            continue
        if stripped in stripped_seen and intact not in intact_seen:
            collided.add(stripped)
        stripped_seen.add(stripped)
        intact_seen.add(intact)
    return bool(collided)


_JACCARD_STOPWORDS = frozenset("a an the of in on at by for with to from".split())


_CONFLICTING_HEADWORD_PAIRS = (
    # Gendered nouns, kinship terms, titles, and pronouns
    (
        frozenset(
            "man men male boy boys lad lads gentleman gentlemen father fathers dad daddy papa "
            "son sons brother brothers husband husbands uncle uncles nephew nephews "
            "grandfather grandpa grandson king kings prince princes duke dukes lord lords "
            "baron emperor sir mr mister master landlord widower bridegroom monk monks priest priests he him his "
            "hombre padre niño chico señor hermano hijo abuelo".split()
        ),
        frozenset(
            "woman women female girl girls lass lasses lady ladies mother mothers mom mommy "
            "mum mummy mama daughter daughters sister sisters wife wives aunt aunts niece nieces "
            "grandmother grandma granddaughter queen queens princess princesses duchess duchesses "
            "baroness empress madam maam mrs ms miss mistress landlady widow bride nun nuns priestess priestesses she her hers "
            "mujer madre niña chica señora señorita hermana hija abuela".split()
        ),
    ),
    # Unmarried vs married honorifics when honorifics are kept
    (frozenset({"miss"}), frozenset({"mrs"})),
    # Age oppositions
    (
        frozenset("old older oldest eldest elder elderly senior aged".split()),
        frozenset("young younger youngest junior youth child children kid boy boys girl girls lad lass infant baby".split()),
    ),
    # Singular vs plural on core headwords (prevents 1-person / group merges on longer labels)
    *(
        (frozenset({s}), frozenset({p}))
        for s, p in (
            ("man", "men"), ("woman", "women"), ("boy", "boys"), ("girl", "girls"),
            ("father", "fathers"), ("mother", "mothers"), ("brother", "brothers"),
            ("sister", "sisters"), ("son", "sons"), ("daughter", "daughters"),
            ("guard", "guards"),
        )
    ),
)


_KINSHIP_ROLES = {
    **dict.fromkeys("father fathers dad daddy papa mother mothers mom mommy mum mummy mama parent".split(), "parent"),
    **dict.fromkeys("son sons daughter daughters child children".split(), "child"),
    **dict.fromkeys("brother brothers sister sisters sibling".split(), "sibling"),
    **dict.fromkeys("uncle uncles aunt aunts".split(), "aunt_uncle"),
    **dict.fromkeys("nephew nephews niece nieces".split(), "niece_nephew"),
    **dict.fromkeys("grandfather grandpa grandmother grandma".split(), "grandparent"),
    **dict.fromkeys("grandson granddaughter".split(), "grandchild"),
    **dict.fromkeys("husband husbands wife wives spouse".split(), "spouse"),
    **dict.fromkeys("cousin cousins".split(), "cousin"),
}


_ORDINAL_RANKS = {
    word: str(rank)
    for rank, words in enumerate((
        "first 1st one", "second 2nd two", "third 3rd three", "fourth 4th four", "fifth 5th five",
        "sixth 6th six", "seventh 7th seven", "eighth 8th eight", "ninth 9th nine", "tenth 10th ten",
    ), start=1)
    for word in words.split()
}


_SEQUENTIAL_OTHER_TERMS = frozenset("last final other another".split())


_POSSESSIVE_SUFFIX_RE = re.compile(r"['\u2019]s\b", re.IGNORECASE)


def _get_jaccard_tokens(name: str, strip_honorifics: bool = True) -> frozenset[str]:
    words = normalize_speaker_name(name, strip_honorifics=strip_honorifics).split()
    # "A" is an article only at the start or after another glue word. In "STUDENT A IN THE HALL" it names the student.
    return frozenset(word for at, word in enumerate(words) if word not in _JACCARD_STOPWORDS
                     or word == "a" and at and words[at - 1] not in _JACCARD_STOPWORDS)


def _get_ordinal_rank(token: str) -> str | None:
    if token.isdigit():
        return "".join(str(unicodedata.digit(ch)) for ch in token).lstrip("0") or "0"
    return _ORDINAL_RANKS.get(token)


def _is_conflicting_token_pair(tokens_a: frozenset[str], tokens_b: frozenset[str]) -> bool:
    only_a = tokens_a - tokens_b
    only_b = tokens_b - tokens_a
    if not only_a or not only_b:
        return False
    for left, right in _CONFLICTING_HEADWORD_PAIRS:
        if (only_a & left and only_b & right) or (only_a & right and only_b & left):
            return True
    if any(len(tok) == 1 and tok.isalpha() for tok in only_a) and any(len(tok) == 1 and tok.isalpha() for tok in only_b):
        return True  # "GUARD A" and "GUARD B", or two different initials
    roles_a = {role for tok in only_a if (role := _KINSHIP_ROLES.get(tok)) is not None}
    roles_b = {role for tok in only_b if (role := _KINSHIP_ROLES.get(tok)) is not None}
    if roles_a and roles_b and roles_a.isdisjoint(roles_b):
        return True
    ranks_a = {rank for tok in only_a if (rank := _get_ordinal_rank(tok)) is not None}
    ranks_b = {rank for tok in only_b if (rank := _get_ordinal_rank(tok)) is not None}
    if (ranks_a and (only_b & _SEQUENTIAL_OTHER_TERMS)) or (ranks_b and (only_a & _SEQUENTIAL_OTHER_TERMS)):
        return True
    return bool(ranks_a and ranks_b and ranks_a.isdisjoint(ranks_b))


def _token_jaccard(a: str, b: str, strip_honorifics=True) -> float:
    """Jaccard similarity on normalized content tokens.

    Takes the same honorific decision as its caller. With it stripped,
    'Miss Darcy' and 'MR DARCY' both reduce to {darcy} and score 1.0 - which
    is how a third character resolved onto the first Darcy in the roster even
    after step 1 was fixed. Strips articles/prepositions so glue words do not
    inflate scores, guards empty content sets against 1.0/zero-division, and
    rejects conflicting gender/kinship/age/ordinal headwords (#3675).
    """
    tokens_a = _get_jaccard_tokens(a, strip_honorifics=strip_honorifics)
    tokens_b = _get_jaccard_tokens(b, strip_honorifics=strip_honorifics)
    if not tokens_a or not tokens_b:
        return 0.0
    # Without "'s", or "BOY'S" reads as "BOYS" and conflicts with the same "BOY".
    conflict_a = _get_jaccard_tokens(_POSSESSIVE_SUFFIX_RE.sub("", a), strip_honorifics=strip_honorifics)
    conflict_b = _get_jaccard_tokens(_POSSESSIVE_SUFFIX_RE.sub("", b), strip_honorifics=strip_honorifics)
    if _is_conflicting_token_pair(conflict_a, conflict_b):
        return 0.0
    intersection = tokens_a.intersection(tokens_b)
    union = tokens_a.union(tokens_b)
    return len(intersection) / len(union)


def _resolve_to_canonical(raw_name: str, allowed: list, threshold=0.4) -> str | None:
    """Map a raw name to an unambiguous canonical identity, or None.

    Tries:
    1. Exact match after normalization.
    2. Substring match with word boundary checks (not just any substring).
    3. Token Jaccard similarity with higher threshold.
    """
    if not raw_name:
        return None

    # If two roster entries differ ONLY by honorific, stripping it would merge
    # them - so for that roster, keep the honorific everywhere in this call.
    # Deciding per roster rather than globally keeps loose matching for the
    # books that need it, which is most of them.
    keep = honorifics_are_distinguishing(allowed)
    allowed = [name for name in allowed
               if get_case_folded(raw_name.strip()) == get_case_folded(name.strip())
               or is_speaker_merge_allowed(raw_name, name)]
    norm = lambda n: normalize_speaker_name(n, strip_honorifics=not keep)

    norm_raw = norm(raw_name)
    if not norm_raw:
        return None

    def unique_identity(matches):
        identities = get_speaker_label_index(matches)
        return next(iter(identities.values())) if len(identities) == 1 else None

    # Step 1: Exact match after normalization
    matches = [name for name in allowed if norm(name) == norm_raw]
    if matches:
        return unique_identity(matches)

    # Step 2: Substring match with word boundaries (avoid 'john' matching 'johnson')
    pattern_raw_in_name = re.compile(r'\b' + re.escape(norm_raw) + r'\b')
    matches = []
    for name in allowed:
        norm_name = norm(name)
        if not norm_name:
            continue
        # Only match if one is a complete word within the other
        # Use word boundary regex to avoid partial matches like john/johnson
        if pattern_raw_in_name.search(norm_name) or re.search(r'\b' + re.escape(norm_name) + r'\b', norm_raw):
            matches.append(name)
            continue

        # Short prefix/nickname match (e.g. 'ann' vs 'anna', len diff <= 2).
        # Require both names to have at least 3 chars so short names/initials
        # ('al', 'jo') don't spuriously match unrelated longer names ('allan', 'jonathan').
        if len(norm_raw) >= 3 and len(norm_name) >= 3:
            if (norm_name.startswith(norm_raw) and len(norm_name) - len(norm_raw) <= 2) or \
               (norm_raw.startswith(norm_name) and len(norm_raw) - len(norm_name) <= 2):
                matches.append(name)

    if matches:
        return unique_identity(matches)

    # Step 3: Token Jaccard similarity with higher threshold
    tokens_raw = _get_jaccard_tokens(raw_name, strip_honorifics=not keep)
    if not tokens_raw:
        return None
    words_raw = set(norm_raw.split())
    matches = []
    best_score = 0.0
    for name in allowed:
        score = _token_jaccard(raw_name, name, strip_honorifics=not keep)
        if score <= 0.0:
            continue
        # The label with its glue words must pass too. Without them alone, "A SERVANT" would become "THE SERVANT",
        # and "THE OLD KING AT THE GATE" would become "AN OLD KING WITH A HAT".
        words_cand = set(norm(name).split())
        if len(words_raw & words_cand) / len(words_raw | words_cand) < threshold:
            continue
        if score < 1.0:
            tokens_cand = _get_jaccard_tokens(name, strip_honorifics=not keep)
            if len(tokens_raw & tokens_cand) < 2 and words_raw != words_cand:  # equal words: "SMITH, A." is "A. SMITH"
                continue
        if score > best_score:
            best_score = score
            matches = [name]
        elif score == best_score:
            matches.append(name)

    if best_score >= threshold and matches:
        return unique_identity(matches)

    return None

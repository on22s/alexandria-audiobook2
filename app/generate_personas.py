if __name__ == '__main__':
    from review_startup import install_path_free_excepthook
    install_path_free_excepthook()

from json_depth import SCRIPT_MAX_JSON_DEPTH, loads_bounded
import os
from core import AppError, get_member_spelling_list, llm_timeout_seconds
import sys
import json
import copy
import time
import re
import string
import unicodedata
import argparse
import shutil
import tempfile
import hashlib
from contextlib import nullcontext, suppress
from decimal import Decimal
from functools import partial
from math import isfinite
from book_state_transaction import (ensure_book_state, get_book_snapshot,
                                    require_book_snapshot_current, get_book_snapshot_token)
from config_settings import load_app_config, get_llm_retry_delay_settings
from llm_provider import get_effective_authorization, make_run_client
from generate_script import (LLMGenParams, call_llm_for_object, split_failed_chunk,
                             ensure_run_request_params)

from tts import (TTSEngine, VERSION_OVERLAY_EXCLUDED, get_resolved_speaker, get_voice_alias, is_narrator_name,
                 sanitize_filename, voice_is_set)
from voice_candidates import (
    SUGGESTION_NOTES,
    USED_BY_CATEGORY,
    describe_candidate_transition,
    get_entry_with_current_candidate,
    get_voice_identity,
    record_candidate_events,
    record_candidate_transitions,
    reserve_candidate_event_seqs,
)
from casting_catalog import get_persona_clone_entry
from replaced_voice_lines import (get_card_for_new_voice, get_person_words, get_speaking_card, get_speaking_name, get_voice_card_entry,
                                  get_voices_with_kept_names, is_same_person_card, lock_book_lines,
                                  reset_replaced_voice_lines_locked)
from json_metadata import safe_load_json
from utils import atomic_json_write as _atomic_json_write, extract_json_object, get_runtime_data_dir, get_app_config_path, file_lock
from review_startup import get_safe_error, get_safe_file_name
from validation_reporting import get_log_safe_value
from language_prompt_packs import (PROMPT_LANGUAGE_KEY, PROMPT_LANGUAGE_MODES,
                                   append_persona_pack, get_language_pack_fingerprint,
                                   is_default, resolve_active_language_pack,
                                   validate_prompt_language_mode)
from persona_prompts import PERSONA_SYSTEM_PROMPT, PERSONA_USER_PROMPT, PERSONA_ADVANCED_PROMPT
import persona_ref_check
from persona_validation import (DESIGN_COUNT_MAX, validate_persona_payload, get_reference_samples,
                               get_design_text_candidates, get_design_text_range,
                               DESIGN_TEXT_MIN_CHARS, DESIGN_TEXT_MAX_CHARS, get_selectable_design_texts,
                               validate_compiled_persona_payload, get_ref_choice_candidates,
                               format_ref_choice_candidates, REF_NARRATION_REACH,
                               REF_CANDIDATES_NOT_LISTED)
from speaker_traits import (find_state_target, get_entry_speaker, get_persona_state_targets, get_persona_state_entries,
                            get_state_spoken_lines,
                            get_state_version_identity, is_narrator_label, is_state_version_current)
from speaker_identity import (get_case_folded, is_speaker_merge_allowed, resolve_speaker_label,
                              get_speaker_label_index,
                              get_normalized_speaker_label, get_validated_alias_graph,
                              get_safe_alias_proposals, resolve_alias_source,
                              get_main_speaker_identity_key, get_speaker_identity_key)
from lmstudio_settings import (ensure_ideal_settings, get_active_llm_config,
                               get_effective_max_tokens)
from voice_collisions import (get_person_key, get_saved_spellings, is_one_voice, is_split_person,
                              get_timed_voices, require_one_voice_per_person)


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




DEFAULT_CONTEXT_LINES = 8


def get_persona_context_limit(context_lines):
    """Normalize the documented sample count using the existing CLI bound."""
    return max(1, min(int(context_lines or DEFAULT_CONTEXT_LINES), 200))


def select_persona_context(lines, narrator_context, context_lines=DEFAULT_CONTEXT_LINES):
    """-> (sample_text, intro_blob) for the persona prompt: the first
    `context_lines` spoken lines and up to as many narrator lines (#522 12.1:
    10 / 25 / 50 / 100 or custom, from the Voices tab)."""
    n = get_persona_context_limit(context_lines)
    sample_text = "\n".join(lines[:n])
    intro = narrator_context[:n]
    intro_blob = "\n".join(intro) if intro else "(No nearby narrator intro lines found.)"
    return sample_text, intro_blob


def _collect_narrator_entries(script, speaker, window=4):
    """Gather unique nearest-first (index, text) narrator lines within `window` entries of any appearance."""
    context_entries = []
    seen_lines = set()
    window = max(1, int(window or 4))

    # Find all indices of the speaker's appearances in the script
    speaker_indices = []
    for i, entry in enumerate(script):
        if _entry_speaker(entry) == speaker:
            speaker_indices.append(i)

    # For each appearance, look at the window around it nearest-first:
    # idx + 1, idx - 1, idx + 2, idx - 2, ... so an immediate attribution
    # after a line is not pushed out by earlier narrator lines.
    for idx in speaker_indices:
        for distance in range(1, window + 1):
            for j in (idx + distance, idx - distance):
                if j < 0 or j >= len(script):
                    continue
                entry = script[j]
                entry_speaker = _entry_speaker(entry).upper()
                entry_text = _entry_text(entry)
                if is_narrator_label(entry_speaker) and entry_text:
                    if entry_text not in seen_lines:
                        seen_lines.add(entry_text)
                        context_entries.append((j, entry_text))
                        if len(context_entries) >= window:
                            return context_entries

    return context_entries


def _collect_narrator_context(script, speaker, window=4):
    """Gather unique narrator lines within `window` entries (before and after) of any appearance.

    - Scans both before and after each appearance.
    - Looks at all appearances, not just the first.
    - Accepts the supported narrator labels.
    """
    return [text for _, text in _collect_narrator_entries(script, speaker, window)]


def _collect_ref_narration(script, speaker):
    """The narration near a speaker, in book order, so joined passages read as the book does."""
    return [text for _, text in sorted(_collect_narrator_entries(script, speaker, REF_NARRATION_REACH))]


def _persona_params(system_prompt, context_length, llm_config, max_tokens, temperature):
    llm_config = llm_config or {}
    from llm_request_budget import get_request_limits
    limits = get_request_limits(llm_config, context_length)
    return LLMGenParams(
        system_prompt=system_prompt, user_prompt_template="", max_tokens=max_tokens,
        temperature=temperature, context_length=limits["context_length"],
        max_input_tokens=limits["max_input_tokens"],
        hard_max_tokens=limits["max_output_tokens"] or LLMGenParams.hard_max_tokens,
        task_max_tokens=max_tokens, task_hard_max_tokens=LLMGenParams.hard_max_tokens,
        provider_extra_body=llm_config.get("provider_extra_body"),
        structured_output=llm_config.get("structured_output", "auto"),
        api_retry_limit=llm_config.get("api_retry_limit"),
        **get_llm_retry_delay_settings(llm_config),
        on_api_exhaustion=llm_config.get("on_api_exhaustion", "fail"),
    )


def _persona_attempt_observer(record):
    """Keep shared retry diagnostics visible in the persona process log."""
    print(json.dumps({"persona_attempt": record}, ensure_ascii=False), flush=True)



PERSONA_GROUNDING_RULES = (
    " Unknown, unspecified, not reported, or not stated never means absent, neutral, normal, or"
    " lacking. Omit statements about unknown traits entirely. Preserve conflicting age values "
    "separately from conflicting accent values. Do not pair facts from separate source IDs or "
    "observations unless one source explicitly establishes that connection. Avoid unsupported "
    "negative claims and no-indication statements. A concise persona may contain fewer than two"
    " sentences when evidence is sparse.\nUse only supported speaker traits. Do not infer age or"
    " accent from names, occupation, setting, or statements about other people. Omit unknown "
    "age/accent; unspecified accent does not mean neutral or no accent. Preserve explicitly "
    "requested voice-design choices as choices, not source facts. If observations conflict, "
    "preserve that uncertainty. Keep supported delivery cues, including situation-dependent "
    "changes. Choose ref_choice (1-based ref_candidates number) or copy ref_text exactly from "
    "one supplied reference_sample or sample line; do not paraphrase, combine samples, or "
    "invent dialogue. Return one JSON object with description and ref_choice or ref_text."
)

PERSONA_CUE_INSTRUCTIONS = (
    "\nUse the source-indexed entries as independent evidence. Their list positions do not "
    "establish relationships between facts. Describe age uncertainty and accent uncertainty "
    "independently. Unknown accent must be omitted; never say the voice lacks an accent or has "
    "a neutral accent. Keep ALL explicit delivery variations supported by these entries, "
    "including shouting when stated. Do not add statements about traits that are not reported. "
    "Description length is a maximum guideline, not a requirement to fill missing information."
)


class PersonaContextRecoveryError(RuntimeError):
    """Selected evidence could not be recovered on the active runtime."""


def is_persona_network_runtime(client, llm_mode, llm_config):
    """Read endpoint classification from the serving profile or shared dispatch."""
    from llm_provider import FailoverClient
    from lmstudio_settings import is_remote_llm
    if isinstance(client, FailoverClient):
        profile = client.ensure_active_runtime_profile()
        if profile is not None:
            return profile["is_remote"]
    return is_remote_llm(llm_mode, (llm_config or {}).get("base_url", ""))


def request_persona_with_evidence(client, model_name, system_prompt, build_prompt,
                                  evidence, params, label, max_prompt_chars=None, validate_object=None,
                                  ensure_prompt=None, build_minimal_source_prompt=None,
                                  unknown_context_prompt_chars=None, allow_unknown_network_context=False,
                                  llm_mode="local", llm_config=None):
    """Preserve fixed instructions and recover selected evidence in smaller calls."""
    # build_prompt can carry candidate validation/shrinking hooks as attributes
    # so callers keep the existing 7-argument request signature.
    validate = validate_object or partial(
        validate_persona_payload, ref_candidates=getattr(build_prompt, "ref_candidates", None))
    ensure_prompt = ensure_prompt or getattr(build_prompt, "ensure_prompt", None)
    build_minimal_source_prompt = build_minimal_source_prompt or getattr(
        build_prompt, "build_minimal_source_prompt", None)

    def fits(prompt):
        runtime_params = ensure_run_request_params(client, params)
        context = getattr(runtime_params, 'context_length', None)
        limit = max_prompt_chars
        if (not context and unknown_context_prompt_chars is not None
                and not (allow_unknown_network_context
                         and is_persona_network_runtime(client, llm_mode, llm_config))):
            limit = min(limit, unknown_context_prompt_chars) if limit is not None else unknown_context_prompt_chars
        if limit is not None and len(prompt) > limit:
            return False
        if context or runtime_params.max_input_tokens:
            from lmstudio_settings import TokenBudgetError
            budget = getattr(runtime_params, 'max_tokens', 600)
            try:
                return get_effective_max_tokens(
                    budget, context, [{'content': system_prompt}, {'content': prompt}],
                    getattr(runtime_params, 'hard_max_tokens', None), scale_to_context=False,
                    max_input_tokens=runtime_params.max_input_tokens) >= min(budget, runtime_params.hard_max_tokens)
            except TokenBudgetError:
                return False
        return True

    def get_groups(parts, builder):
        # Balance serialized request sizes, preserving item order inside each batch.
        if ensure_prompt is not None:
            ensure_prompt(lambda: builder([]), fits)
        if not fits(builder([])):
            raise PersonaContextRecoveryError(label + ': fixed instructions exceed active budget')
        if any(not fits(builder([part])) for part in parts):
            return None
        import math
        base = len(builder([]))
        capacity = max(1, (max_prompt_chars or len(builder(parts))) - base)
        count = max(2, math.ceil(max(0, len(builder(parts)) - base) / capacity))
        indexed = sorted(enumerate(parts), key=lambda pair: len(builder([pair[1]])), reverse=True)
        while count <= len(parts):
            groups = [[] for _ in range(count)]
            for pair in indexed:
                candidates = [i for i, group in enumerate(groups)
                              if fits(builder([v for _, v in sorted(group + [pair])]))]
                if not candidates:
                    break
                target = min(candidates, key=lambda i: len(builder([v for _, v in groups[i]])))
                groups[target].append(pair)
            else:
                return [[v for _, v in sorted(group)] for group in groups if group]
            count += 1
        return None

    def request(prompt):
        attempts = []

        def observe(attempt):
            attempts.append(attempt)
            _persona_attempt_observer(attempt)

        result = call_llm_for_object(
            client, model_name, system_prompt, prompt, params, label=label,
            validate_object=validate, max_retries=2, attempt_observer=observe)
        exhausted_context = ((getattr(client, "switched", False)
            or (allow_unknown_network_context
                and is_persona_network_runtime(client, llm_mode, llm_config))) and any(
            attempt.get("error_category") == "context_budget"
            or attempt.get("finish_reason") == "length" for attempt in attempts))
        return result, exhausted_context

    def merge(drafts):
        if len(drafts) == 1:
            return drafts[0]

        def build_merge(values):
            return (build_prompt([]) + "\n\nSupported partial persona drafts (not new source text):\n"
                    + json.dumps(values, ensure_ascii=False)
                    + "\nCombine all supported observations into one concise persona. "
                      "Keep ref_text from one draft. Return description and ref_text only.")

        prompt = build_merge(drafts)
        if len(drafts) == 2 and ensure_prompt is not None:
            prompt = ensure_prompt(lambda: build_merge(drafts), fits)
        result = request(prompt)[0] if fits(prompt) else None
        if isinstance(result, dict):
            return validate(result)
        if len(drafts) <= 2:
            raise PersonaContextRecoveryError(label + ": recovered drafts cannot be combined safely")
        if ensure_prompt is not None:
            largest_pair = sorted(drafts, key=lambda draft: len(json.dumps(
                draft, ensure_ascii=False)), reverse=True)[:2]
            ensure_prompt(lambda: build_merge(largest_pair), fits)
        groups = get_groups(drafts, build_merge) if max_prompt_chars is not None else None
        if groups is None:
            middle = len(drafts) // 2
            groups = [drafts[:middle], drafts[middle:]]
        reduced = [merge(group) for group in groups]
        if len(json.dumps(reduced)) >= len(json.dumps(drafts)):
            raise PersonaContextRecoveryError(label + ": recovered drafts did not shrink")
        return merge(reduced)

    def recover(parts, required=False):
        if ensure_prompt is not None:
            ensure_prompt(lambda: build_prompt([]), fits)
        prompt = build_prompt(parts)
        if (not fits(prompt) and ensure_prompt is not None
                and build_minimal_source_prompt is not None
                and fits(build_minimal_source_prompt(parts))):
            prompt = ensure_prompt(lambda: build_prompt(parts), fits)
        elif len(parts) <= 1 and ensure_prompt is not None:
            prompt = ensure_prompt(lambda: build_prompt(parts), fits)
        if not fits(prompt):
            result, exhausted_context = None, True
        else:
            result, exhausted_context = request(prompt)
        if isinstance(result, dict):
            return validate(result)
        if not exhausted_context:
            if required:
                raise PersonaContextRecoveryError(label + ": an evidence request failed")
            return result
        if len(parts) > 1:
            groups = get_groups(parts, build_prompt) if max_prompt_chars is not None else None
            if groups is None:
                middle = len(parts) // 2
                groups = [parts[:middle], parts[middle:]]
        elif parts:
            kind, text = parts[0]
            fragments = split_failed_chunk(text)
            groups = [[(kind, fragment)] for fragment in fragments]
        else:
            groups = []
        if not groups:
            raise PersonaContextRecoveryError(label + ": fixed instructions or minimum evidence exceed active context")
        return merge([recover(group, required=True) for group in groups])

    return recover(list(evidence))


def request_basic_persona(client, model_name, system_prompt, persona_user, speaker, evidence,
                          ref_candidates, params):
    """Ask for one basic persona, showing numbered passages only while they cost no evidence."""
    uses_ref_candidates = any(
        field == "ref_candidates" for _, field, _, _ in string.Formatter().parse(persona_user))
    listed = list(ref_candidates) if uses_ref_candidates else []
    shown = list(listed)

    def build_prompt(parts, show_candidates=True):
        # A split request leaves the list out: it repeats lines, and would crowd out the evidence.
        numbered = listed if show_candidates and uses_ref_candidates and parts == evidence else []
        shown[:] = numbered
        return persona_user.format(
            speaker=speaker,
            narrator_context="\n".join(text for kind, text in parts if kind == "narrator_context")
            or "(No nearby narrator intro lines found.)",
            sample_lines="\n".join(text for kind, text in parts if kind == "sample_lines"),
            ref_candidates=format_ref_choice_candidates(numbered) or REF_CANDIDATES_NOT_LISTED)

    def ensure_shorter_list(builder, fits):
        prompt = builder()
        while listed and not fits(prompt):
            listed.pop()
            prompt = builder()
        return prompt

    build_prompt.ref_candidates = shown
    build_prompt.ensure_prompt = ensure_shorter_list
    build_prompt.build_minimal_source_prompt = partial(build_prompt, show_candidates=False)
    return request_persona_with_evidence(
        client, model_name, system_prompt, build_prompt, evidence, params, f"PERSONA {speaker}")


def _resolve_aliases_batch(client, model_name, speakers_info, existing_names,
                           context_length=None, llm_config=None, comparison_names=None):
    """Resolve aliases for all speakers in a single one-shot LLM call.

    speakers_info is a dict:
    {
      "SPEAKER_NAME": {
         "sample_lines": [...],
         "narrator_context": [...]
      }
    }

    Returns a dict mapping each raw speaker label to its canonical group leader name.
    """
    if not speakers_info:
        return {}

    comparison_names = list(dict.fromkeys(comparison_names if comparison_names is not None
                                         else list(speakers_info) + list(existing_names)))
    prompt_items = []
    for speaker, info in speakers_info.items():
        samples = "\n".join(f"  - {line}" for line in info["sample_lines"][:3])
        context = "\n".join(f"  - {line}" for line in info["narrator_context"][:2])
        prompt_items.append(
            f"Speaker label: '{speaker}'\n"
            f"Nearby narrator context:\n{context or '  (None)'}\n"
            f"Sample spoken lines:\n{samples or '  (None)'}"
        )

    formatted_speakers = "\n\n---\n\n".join(prompt_items)
    candidates = "\n".join(f"- {name}" for name in comparison_names) if comparison_names else "(none)"

    prompt = (
        "You are an expert audiobook production assistant specializing in character identification.\n"
        "Below is a list of speaker labels found in a script, along with their sample lines and surrounding narrator context.\n\n"
        "Your task is to analyze these speakers globally and identify which labels represent the same character (aliases/variants) "
        "and which are truly distinct characters. Group them under a single canonical name (preferably the most complete or common name).\n\n"
        "Rules:\n"
        "1. Identify duplicates, minor spelling variations, honorific variations (e.g., 'Mr. Darcy' and 'Darcy'), and nickname vs full name relationships.\n"
        "2. For each input speaker label, specify its resolved canonical name.\n"
        "3. If a speaker is unique and has no other aliases, its canonical name should just be itself.\n"
        "4. You can also map a speaker label to one of the existing configured characters listed below if it is a match.\n\n"
        f"Comparison character labels (script and configured):\n{candidates}\n\n"
        "Return ONLY one JSON object where keys are the original input speaker labels, and values are their resolved canonical names.\n"
        "Example shape:\n"
        "{\n"
        "  \"DARCY\": \"MR. DARCY\",\n"
        "  \"ELIZABETH BENNET\": \"ELIZABETH BENNET\",\n"
        "  \"LIZZY\": \"ELIZABETH BENNET\"\n"
        "}\n\n"
        f"Speakers to analyze:\n\n{formatted_speakers}"
    )

    try:
        messages = [
            {"role": "system", "content": "You are a precise casting director. You output ONLY valid JSON."},
            {"role": "user", "content": prompt}
        ]
        params = _persona_params(messages[0]["content"], context_length, llm_config,
                                 max(1500, len(speakers_info) * 80), 0.1)
        attempts = []

        def observe(attempt):
            attempts.append(attempt)
            _persona_attempt_observer(attempt)

        result = call_llm_for_object(
            client, model_name, messages[0]["content"], messages[1]["content"], params,
            label="PERSONA ALIAS RESOLUTION", max_retries=2,
            attempt_observer=observe)
        if (not isinstance(result, dict) and getattr(client, "switched", False)
                and any(attempt.get("error_category") == "context_budget"
                        or attempt.get("finish_reason") == "length" for attempt in attempts)):
            targets = list(speakers_info.items())
            if len(targets) > 1:
                middle = len(targets) // 2
                parts = [dict(targets[:middle]), dict(targets[middle:])]
            else:
                speaker, info = targets[0]
                evidence = [("sample_lines", line) for line in info["sample_lines"][:3]]
                evidence += [("narrator_context", line) for line in info["narrator_context"][:2]]
                if len(evidence) > 1:
                    middle = len(evidence) // 2
                    groups = [evidence[:middle], evidence[middle:]]
                elif evidence:
                    kind, text = evidence[0]
                    texts = split_failed_chunk(text)
                    groups = [[(kind, part)] for part in (texts or [])]
                else:
                    groups = []
                parts = [{speaker: {kind: [text for field, text in group if field == kind]
                                   for kind in ("sample_lines", "narrator_context")}}
                         for group in groups]
            if parts:
                proposals = [_resolve_aliases_batch(
                    client, model_name, part, existing_names, context_length, llm_config,
                    comparison_names=comparison_names) for part in parts]
                return get_safe_alias_proposals(proposals, comparison_names)

        if isinstance(result, dict):
            # Normalize keys and values to match exact input names casing
            resolved = {}
            for k, v in result.items():
                if isinstance(k, str) and isinstance(v, str):
                    resolved[k.strip()] = v.strip()
            return resolved
    except Exception as e:
        print(f"Warning: Batch alias resolution failed: {type(e).__name__}")

    return {}


def pick_ref_text(lines, design_text_range=(DESIGN_TEXT_MIN_CHARS, DESIGN_TEXT_MAX_CHARS)):
    candidates = get_ref_choice_candidates(lines, *design_text_range)
    return candidates[0] if candidates else ""


def _as_list(value):
    if isinstance(value, list):
        return [v.strip() for v in value if isinstance(v, str) and v.strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _unique_extend(existing, values, limit=80, *, key_fn=str.lower):
    existing = list(existing[:max(0, limit)])
    seen = {key_fn(str(v).strip()) for v in existing if str(v).strip()}
    for value in _as_list(values):
        if len(existing) >= limit:
            break
        key = key_fn(value)
        if key not in seen:
            existing.append(value)
            seen.add(key)
        if len(existing) >= limit:
            break
    return existing


def _entry_speaker(entry):
    return get_entry_speaker(entry)


def _entry_text(entry):
    return (entry.get("text") or "").strip()


def _batch_entries(script, batch_size):
    batch_size = max(1, int(batch_size or 40))
    for start in range(0, len(script), batch_size):
        yield start, script[start:start + batch_size]


def get_persona_reference_basename(label, readable_bytes=16):
    label = label or "unknown"
    # Sanitization loses identity (ALICE/BOB and ALICE&BOB both become alice_bob).
    # Hash the exact canonical label; alias policy is decided before this point.
    safe = sanitize_filename(label).encode("utf-8")[:readable_bytes].decode("utf-8", errors="ignore")
    identity = hashlib.sha256(label.encode("utf-8")).hexdigest()
    return f"{safe}_{identity}"


def _character_ref_path(ref_dir, speaker):
    return os.path.join(ref_dir, f"{get_persona_reference_basename(speaker)}.json")


def _load_character_ref(ref_dir, speaker):
    path = _character_ref_path(ref_dir, speaker)
    default = {
        "name": speaker,
        "aliases": [],
        "features": [],
        "personality": [],
        "voice_clues": [],
        "relationships": [],
        "sample_lines": [],
        "observations": [],
    }
    return safe_load_json(path, default=default, raise_on_recursion=True)


def _append_character_ref(ref_dir, speaker, batch_number, character_data):
    ref = _load_character_ref(ref_dir, speaker)
    ref["name"] = ref.get("name") or speaker
    ref["aliases"] = _unique_extend(ref.get("aliases", []), character_data.get("aliases", []), key_fn=get_case_folded)
    ref["features"] = _unique_extend(ref.get("features", []), character_data.get("features", []), limit=120)
    ref["personality"] = _unique_extend(ref.get("personality", []), character_data.get("personality", []), limit=120)
    ref["voice_clues"] = _unique_extend(ref.get("voice_clues", []), character_data.get("voice_clues", []), limit=120)
    ref["relationships"] = _unique_extend(ref.get("relationships", []), character_data.get("relationships", []), limit=120)
    ref["sample_lines"] = _unique_extend(ref.get("sample_lines", []), character_data.get("sample_lines", []), limit=50)

    observation = {
        "batch": batch_number,
        "features": _as_list(character_data.get("features", [])),
        "personality": _as_list(character_data.get("personality", [])),
        "voice_clues": _as_list(character_data.get("voice_clues", [])),
        "relationships": _as_list(character_data.get("relationships", [])),
        "evidence": character_data.get("evidence", []),
        "sample_lines": _as_list(character_data.get("sample_lines", [])),
    }
    ref.setdefault("observations", []).append(observation)
    ref["updated_at"] = int(time.time())
    _atomic_json_write(ref, _character_ref_path(ref_dir, speaker), allow_nonatomic_fallback=False)
    return ref


def _build_batch_discovery_prompt(batch_start, batch, allowed_speakers):
    lines = []
    for offset, entry in enumerate(batch):
        speaker = _entry_speaker(entry)
        text = _entry_text(entry)
        if not speaker and not text:
            continue
        source_index = entry.get("_source_entry_index", batch_start + offset)
        lines.append(f"[{source_index}] {speaker}: {text}")

    allowed = "\n".join(f"- {name}" for name in allowed_speakers) if allowed_speakers else "(none)"
    batch_text = "\n".join(lines)
    return (
        "You are building character reference files for an audiobook voice generator.\n"
        "Read this batch of script entries and do only two things:\n"
        "1. discover which characters/speakers are present from the allowed labels;\n"
        "2. describe observed character features, personality, and voice-relevant clues.\n\n"
        "The ONLY valid character keys are listed below. Do not invent new names.\n"
        "Return ONLY one JSON object where each key is EXACTLY one of the allowed labels:\n"
        "{\n"
        "  \"SPEAKER_LABEL\": {\n"
        "    \"aliases\": [\"optional alternate names\"],\n"
        "    \"features\": [\"physical/social/role facts supported by this batch\"],\n"
        "    \"personality\": [\"personality traits supported by this batch\"],\n"
        "    \"voice_clues\": [\"age, gender, accent, timbre, pace, tone, delivery clues\"],\n"
        "    \"relationships\": [\"relationships to other characters if explicit\"],\n"
        "    \"evidence\": [{\"entry_index\": 0, \"quote\": \"short quote\"}],\n"
        "    \"sample_lines\": [\"good spoken sample lines for this character\"]\n"
        "  }\n"
        "}\n\n"
        f"Allowed speaker labels:\n{allowed}\n\n"
        f"Script batch:\n{batch_text}"
    )


def _fallback_batch_characters(batch, batch_start=0):
    by_speaker = {}
    for offset, entry in enumerate(batch):
        speaker = _entry_speaker(entry)
        text = _entry_text(entry)
        if not speaker:
            continue
        data = by_speaker.setdefault(speaker, {
            "name": speaker,
            "aliases": [],
            "features": [],
            "personality": [],
            "voice_clues": [],
            "relationships": [],
            "evidence": [],
            "sample_lines": [],
        })
        if text and len(data["sample_lines"]) < 3:
            data["sample_lines"].append(text)
        if text and len(data["evidence"]) < 3:
            data["evidence"].append({"entry_index": entry.get("_source_entry_index", batch_start + offset), "quote": text[:240]})
    return list(by_speaker.values())


def get_selected_character_reference(character_ref, sample_limit=30):
    return {
        "name": character_ref.get("name", ""),
        "aliases": character_ref.get("aliases", [])[:20],
        "features": character_ref.get("features", [])[:80],
        "personality": character_ref.get("personality", [])[:80],
        "voice_clues": character_ref.get("voice_clues", [])[:80],
        "relationships": character_ref.get("relationships", [])[:60],
        "sample_lines": character_ref.get("sample_lines", [])[:sample_limit],
        "observations": character_ref.get("observations", [])[-30:],
    }


def get_source_persona_cues(selected):
    """Return bounded literal cues with independent source IDs, without rewriting."""
    items = []
    omitted_ids = []
    seen = set()
    for field in ("voice_clues", "features"):
        for index, text in enumerate(selected[field]):
            if not isinstance(text, str) or not text.strip() or (field, text) in seen:
                continue
            seen.add((field, text))
            item = {"id": f"{field}:{index}", "text": text}
            if len(json.dumps(items + [item], ensure_ascii=False)) <= 4000:
                items.append(item)
            else:
                omitted_ids.append(item["id"])
    return {"subject": selected["name"], "items": items, "omitted_ids": omitted_ids}


def _compile_character_prompt(character_ref, prompt_template=None, reference_text=None, sample_limit=30):
    if reference_text is None:
        reference_text = json.dumps(get_selected_character_reference(character_ref, sample_limit),
                                    ensure_ascii=False, indent=2)
    if prompt_template:
        return prompt_template.format(character_ref=reference_text)
    return (
        "Compile an audiobook character reference into a final TTS voice persona.\n"
        "Use only supported observations. The final description should be practical for voice design.\n"
        "Return ONLY one JSON object with keys:\n"
        "- description: 2-4 concise sentences using only traits explicitly supported in the reference. Include supported delivery changes. Omit unknown traits rather than supplying defaults.\n"
        "- ref_choice: 1-based ref_candidates number, or exact ref_text from one supplied sample line.\n\n"
        f"Character reference:\n{reference_text}"
    )


def _fallback_compiled_persona(character_ref, design_text_range=(DESIGN_TEXT_MIN_CHARS, DESIGN_TEXT_MAX_CHARS)):
    name = character_ref.get("name", "Character")
    parts = []
    for key in ("voice_clues", "personality", "features"):
        parts.extend(character_ref.get(key, [])[:5])
    description = f"{name} has a clear, natural audiobook voice."
    if parts:
        description = f"{name} should sound like: " + "; ".join(parts[:10]) + "."
    ref_text = pick_ref_text(character_ref.get("sample_lines", []), design_text_range)
    return description, ref_text


def _generate_persona_preview_wav(root, engine, description, ref_text):
    """Generate a temporary voice-design preview WAV via external or local/MLX TTS."""
    from external_tts_design import generate_external_design, is_external_design_engine
    if is_external_design_engine(engine):
        previews_dir = os.path.join(root, "designed_voices", "previews")
        design_result = generate_external_design(
            engine,
            description=description,
            sample_text=ref_text,
            language=None,
            language_hint=getattr(engine, "_language", None),
            seed=-1,
            previews_dir=previews_dir,
        )
        if design_result is not None:
            wav_path, _ = design_result
            return wav_path
    wav_path, _ = engine.generate_voice_design(description=description, sample_text=ref_text)
    return wav_path


def _cleanup_owned_previews(root, generated_paths):
    """Remove only temporary Designer previews owned by this generation call."""
    preview_root = os.path.realpath(os.path.join(root, 'designed_voices', 'previews'))
    for wav_path in generated_paths:
        generated = os.path.realpath(wav_path)
        if (os.path.dirname(generated) == preview_root
                and re.fullmatch(r'preview_[0-9a-f]{32}\.wav', os.path.basename(generated))):
            try:
                os.remove(generated)
            except FileNotFoundError:
                pass


def _save_generated_preview(root, engine, voice_config, speaker, description, ref_text, book_id=None, takes=None):
    generated_paths = []
    generation_succeeded = False
    try:
        for _ in range(persona_ref_check.get_reference_take_count(takes)):
            try:
                generated_paths.append(_generate_persona_preview_wav(root, engine, description, ref_text))
            except Exception as error:
                if not generated_paths:
                    raise
                # An extra take is optional: keep finished takes instead of losing the voice.
                print(f"Another voice preview take for {speaker} failed ({type(error).__name__}); "
                      f"choosing from {len(generated_paths)} finished")
                break
        generation_succeeded = True
    except Exception as e:
        from external_tts_design import is_external_design_engine
        print(f"Error generating voice preview for {speaker}: {type(e).__name__}")
        voice_entry = voice_config.get(speaker, {})
        if is_external_design_engine(engine):
            fallback = {"description": description, "ref_text": ref_text, "persona_status": "generated"}
        else:
            fallback = {"type": "design", "description": description, "ref_text": ref_text,
                        "persona_status": "generated"}
        voice_entry.update(fallback)
        voice_config[speaker] = voice_entry
        return False
    finally:
        if not generation_succeeded:
            _cleanup_owned_previews(root, generated_paths)

    # Persona previews belong to a book, not to the permanent Designer manifest.
    # Unique generations also preserve references held by saved books/versions.
    preview_dir = None
    try:
        if book_id is None:
            state = safe_load_json(os.path.join(root, "state.json"), default={}, raise_on_recursion=True)
            book_id = state.get("active_book_id") or "active_book"
        book_key = sanitize_filename(book_id) + "_" + hashlib.sha256(
            str(book_id).encode("utf-8")).hexdigest()[:16]
        book_dir = os.path.join(root, "designed_voices", "persona", book_key)
        os.makedirs(book_dir, exist_ok=True)
        preview_dir = tempfile.mkdtemp(prefix=sanitize_filename(speaker) + "_", dir=book_dir)
        dest_path = os.path.join(preview_dir, "preview.wav")
        candidate_paths = []
        for index, source_path in enumerate(generated_paths):
            candidate_path = (dest_path if len(generated_paths) == 1
                              else os.path.join(preview_dir, f"candidate_{index + 1}.wav"))
            shutil.copy2(source_path, candidate_path)
            candidate_paths.append(candidate_path)
        try:
            best_path, ref_check, _reports = persona_ref_check.trim_and_select_best_reference_take(
                candidate_paths, ref_text, root, language=getattr(engine, "_language", None))
            if ref_check["status"] == "review" and not isfinite(ref_check["score"]):
                ref_check = {"version": 1, "status": "unavailable", "reason": "Non-finite match score"}
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as error:
            best_path = candidate_paths[0]
            ref_check = {"version": 1, "status": "unavailable",
                         "reason": get_safe_error(error)[:240]}
        if best_path != dest_path:
            os.replace(best_path, dest_path)
        for extra_path in candidate_paths:
            if extra_path not in (dest_path, best_path):
                with suppress(OSError):
                    os.remove(extra_path)
        relative_path = os.path.relpath(dest_path, root).replace('\\', '/')
        _atomic_json_write({"book_id": book_id, "speaker": speaker,
                            "description": description, "ref_text": ref_text,
                            "preview": relative_path, "ref_check": ref_check},
                           os.path.join(preview_dir, "meta.json"), allow_nonatomic_fallback=False)
        card = get_card_for_new_voice(voice_config, speaker)
        voice_entry = {} if card is None else copy.deepcopy(card)
        # The casting library builds the same entry for a persona voice (#1532).
        voice_entry.update(get_persona_clone_entry(relative_path, ref_text, description, speaker))
        # The new voice is saved as a candidate too, so replacing it later
        # (Design, "Use") can never lose it (#1297).
        voice_config[speaker] = get_entry_with_current_candidate(voice_entry)
    except Exception as e:
        if preview_dir is not None:
            shutil.rmtree(preview_dir)
        print(f"Error saving voice preview for {speaker}: {get_safe_error(e)}")
        return False
    finally:
        # generate_voice_design creates a unique, temporary Designer preview.
        # Only that owned file is disposable; existing book references survive.
        _cleanup_owned_previews(root, generated_paths)

    print(f"Persona generated and preview saved for {speaker}: {get_safe_file_name(dest_path)}")
    if ref_check["status"] == "review":
        score = Decimal(str(ref_check["score"]))
        percent = int(min(1, max(0, score)) * 100)
        print(f"Check the voice preview for {speaker}: speech recognition matched only "
              f"{percent}% of its text. Listen to it, and generate the voice "
              "again if words are wrong or missing.")
    return True


def design_from_chosen_line(voice_config, speaker, ref_text, lines, engine, root,
                            book_id=None, version_id=None, step=None, *, on_transition=None):
    """Design `speaker`'s voice, or one state version of it, from `ref_text`, one of
    the `lines` spoken there, keeping that voice's persona description (#1232, #1251).
    The voice it replaces and the new voice are both kept as saved candidates on
    the same card, the new one active (#1297).
    -> a new voice_config; raises ValueError when refused."""
    if ref_text not in get_selectable_design_texts(lines):
        raise ValueError("The chosen line is not one of this character's lines")
    voice_config = copy.deepcopy(voice_config)
    if speaker not in voice_config:
        _, existing = get_voice_card_entry(voice_config, speaker, same_person_only=True)
        if isinstance(existing, dict):
            voice_config[speaker] = copy.deepcopy(existing)
    entry = voice_config.get(speaker) or {}
    target = (entry.get("versions") or {}).get(version_id) if version_id else entry
    if not isinstance(target, dict):
        raise ValueError("Character state changed; reload voices")
    description = str(target.get("description") or "").strip()
    if not description:
        raise ValueError("Generate a persona for this character first; a chosen line reuses its description")
    previous = target
    target = get_entry_with_current_candidate(previous)
    pending = []
    if on_transition is not None:
        with suppress(Exception):
            pending.append(describe_candidate_transition(
                "design_archive_previous", previous, target, versioned=bool(version_id), step=step))
    # The preview saver writes one speaker's entry; hand it the target alone.
    designed = {speaker: target}
    if not _save_generated_preview(root, engine, designed, speaker, description, ref_text, book_id=book_id):
        raise RuntimeError(f"Voice design failed for {speaker}")
    if on_transition is not None:
        with suppress(Exception):
            pending.append(describe_candidate_transition(
                "design_save_new", target, designed[speaker], versioned=bool(version_id), step=step))
        for event in pending:
            with suppress(Exception):
                on_transition(event)
    if version_id:
        entry["versions"][version_id] = designed[speaker]
    else:
        voice_config[speaker] = designed[speaker]
    return voice_config


def _parse_discovered_characters(parsed):
    """Normalize a discovery LLM response into a list of character dicts.

    Accepts either {"characters": [...]} or a {name: {...}} mapping.
    """
    characters = []
    if isinstance(parsed, dict):
        if "characters" in parsed and isinstance(parsed["characters"], list):
            characters = parsed["characters"]
        else:
            for key, val in parsed.items():
                if isinstance(val, dict):
                    val["name"] = key
                    characters.append(val)
    return characters


_QUOTE_FOLD = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2026": "..."})


def is_quote_in_text(quote, text):
    """Is an evidence quote taken from `text`? Tolerates what models do to a
    quote they copy - straightened or curly quotes, collapsed whitespace, and
    `...`/`…` elisions (each remaining part must appear, in order) - so real
    observations are not discarded for punctuation (#1040 review C22)."""
    def fold(value):
        return " ".join(str(value or "").translate(_QUOTE_FOLD).split())
    source = fold(text)
    parts = [part.strip(" '\"") for part in fold(quote).split("...")]
    parts = [part for part in parts if part]
    position = 0
    for part in parts:
        found = source.find(part, position)
        if found < 0:
            return False
        position = found + len(part)
    return bool(parts)


def get_discovered_character_name(character):
    """Read the supported discovery identity fields in their established order."""
    return str(character.get("name") or character.get("speaker")
               or character.get("speaker_label") or "").strip()


def get_validated_state_discovery(characters, batch, batch_start, allowed_speakers, require_evidence=True):
    """Reject invented or borrowed dialogue; settled states also require evidence."""
    sources = {row.get("_source_entry_index", batch_start + offset): row
               for offset, row in enumerate(batch)}
    output = []
    for character in characters:
        speaker = _resolve_to_canonical(get_discovered_character_name(character), allowed_speakers)
        if not speaker:
            continue
        evidence = [item for item in character.get("evidence", []) if isinstance(item, dict)
                    and type(item.get("entry_index")) is int and item["entry_index"] in sources
                    and isinstance(item.get("quote"), str) and item["quote"].strip()
                    and is_quote_in_text(item["quote"], _entry_text(sources[item["entry_index"]]))]
        dialogue = [_entry_text(row) for row in batch
                    if _resolve_to_canonical(_entry_speaker(row), allowed_speakers) == speaker]
        samples = [line for line in _as_list(character.get("sample_lines", []))
                   if any(is_quote_in_text(line, text) if require_evidence else line in text for text in dialogue)]
        if require_evidence and not evidence:
            fallback = next((row for row in _fallback_batch_characters(batch, batch_start)
                             if row["name"] == speaker), None)
            if fallback:
                output.append(fallback)
            continue
        output.append({**character, "name": speaker, "evidence": evidence, "sample_lines": samples})
    return output


def _discover_batch_characters(client, model_name, prompt, batch, batch_number,
                               context_length=None, llm_config=None, batch_start=0,
                               allowed_speakers=None):
    """Run one discovery LLM call for a batch, falling back to speaker stubs on
    an empty/unparseable response or an API error. Returns a list of characters.
    """
    try:
        messages = [{"role": "system", "content": "You produce concise JSON only."},
                    {"role": "user", "content": prompt}]
        params = _persona_params(messages[0]["content"], context_length, llm_config, 4000, 0.2)
        attempts = []

        def observe(attempt):
            attempts.append(attempt)
            _persona_attempt_observer(attempt)

        parsed = call_llm_for_object(
            client, model_name, messages[0]["content"], messages[1]["content"], params,
            label=f"PERSONA DISCOVERY {batch_number}", max_retries=2,
            attempt_observer=observe)
        characters = _parse_discovered_characters(parsed)
        if (not characters and allowed_speakers is not None
                and getattr(client, "switched", False)
                and any(attempt.get("error_category") == "context_budget"
                        or attempt.get("finish_reason") == "length" for attempt in attempts)):
            if len(batch) > 1:
                middle = len(batch) // 2
                parts = [(batch_start, batch[:middle]), (batch_start + middle, batch[middle:])]
            elif batch:
                texts = split_failed_chunk(_entry_text(batch[0]))
                parts = [(batch_start, [{**batch[0], "text": text}]) for text in (texts or [])]
            else:
                parts = []
            if parts:
                characters = []
                for start, rows in parts:
                    part_prompt = _build_batch_discovery_prompt(start, rows, allowed_speakers)
                    characters.extend(_discover_batch_characters(
                        client, model_name, part_prompt, rows, batch_number,
                        context_length, llm_config, batch_start=start,
                        allowed_speakers=allowed_speakers))
                return characters
        characters = get_validated_state_discovery(
            characters, batch, batch_start,
            allowed_speakers if allowed_speakers is not None else list(dict.fromkeys(
                _entry_speaker(row) for row in batch if _entry_speaker(row))),
            require_evidence=any("_source_entry_index" in row for row in batch))
        if not characters:
            print(f"Warning: discovery batch {batch_number} returned no parseable characters; using speaker fallback.")
            characters = _fallback_batch_characters(batch, batch_start)
        return characters
    except Exception as e:
        print(f"Warning: discovery batch {batch_number} failed: {type(e).__name__}; using speaker fallback.")
        return _fallback_batch_characters(batch, batch_start)


def _write_batch_character_refs(ref_dir, characters, selected_speakers, batch_number):
    """Resolve discovered character names to canonical speakers and append each
    one's evidence to its per-character reference file.
    """
    for character in characters:
        if not isinstance(character, dict):
            continue
        speaker = get_discovered_character_name(character)
        if not speaker:
            continue

        # Map raw/fuzzy name to allowed canonical speaker labels
        canonical_speaker = _resolve_to_canonical(speaker, selected_speakers)
        if not canonical_speaker:
            continue

        character["name"] = canonical_speaker
        _append_character_ref(ref_dir, canonical_speaker, batch_number, character)


def _compile_persona(client, model_name, engine, voice_config, root, ref_dir, speaker,
                     samples, system_prompt, advanced_prompt, context_length=None,
                     llm_config=None, book_id=None, preview_saver=None, context_lines=DEFAULT_CONTEXT_LINES, reference_chars=12000,
                     allow_unknown_network_context=False, llm_mode="local",
                     design_text_range=(DESIGN_TEXT_MIN_CHARS, DESIGN_TEXT_MAX_CHARS),
                     narration_lines=None):
    """Compile one speaker's accumulated reference data into a final persona
    (description + ref_text) and generate its preview audio. A supplied
    preview_saver handles this call only; production uses its usual saver.
    """
    ref = _load_character_ref(ref_dir, speaker)
    sample_limit = 30  # Keep the existing bound for discovered reference lines.
    if not ref.get("sample_lines"):
        sample_limit = get_persona_context_limit(context_lines)
        ref["sample_lines"] = [line for line in samples.get(speaker, [])[:sample_limit] if line]
        _atomic_json_write(ref, _character_ref_path(ref_dir, speaker), allow_nonatomic_fallback=False)

    print(f"Compiling persona for: {speaker}")
    description = ""
    ref_text = ""
    try:
        messages = [{"role": "system", "content": system_prompt or "You produce concise JSON only."},
                    {"role": "user", "content": _compile_character_prompt(ref, advanced_prompt, sample_limit=sample_limit)}]
        messages[0]["content"] += PERSONA_GROUNDING_RULES
        params = _persona_params(messages[0]["content"], context_length, llm_config, 600, 0.25)
        selected = get_selected_character_reference(ref, sample_limit)
        source_cues = get_source_persona_cues(selected)
        source_samples = get_reference_samples(selected)
        # Only lines inside the Voice Design length range may become ref_text (#1232).
        min_chars = design_text_range[0]
        source_reference_lines = get_reference_samples(selected, max_chars=sys.maxsize)
        reference_samples = get_design_text_candidates(
            source_reference_lines, *design_text_range, spoken_limit=True)
        ref_choice_candidates = get_ref_choice_candidates(
            source_reference_lines, *design_text_range, narration_lines=narration_lines)
        if not ref_choice_candidates or (not source_samples and not narration_lines):
            raise PersonaContextRecoveryError("No safe source dialogue sample for persona compilation")
        reference_sample = ref_choice_candidates[0]
        active_ref_candidates = list(ref_choice_candidates)
        shown_ref_candidates = list(ref_choice_candidates)
        allowed_reference_samples = list(dict.fromkeys(reference_samples + ref_choice_candidates))

        def validate_compiled(payload):
            try:
                return validate_compiled_persona_payload(
                    payload, allowed_reference_samples, ref_candidates=shown_ref_candidates)
            except ValueError:
                result = validate_persona_payload(payload, ref_candidates=shown_ref_candidates)
                if result["ref_text"] not in source_samples:
                    raise
                # A real line outside the length range: keep the persona and
                # design the voice from the in-range reference sample instead.
                return {**result, "ref_text": reference_sample}
        evidence = []
        for field, value in selected.items():
            if field == "name":
                continue
            for item in value:
                evidence.append((field, json.dumps(item, ensure_ascii=False)))

        shared_context = {"voice_clues": [], "personality": []}
        include_cue_context = True
        for field in shared_context:
            for item in selected[field][:8]:
                candidate = {key: list(values) for key, values in shared_context.items()}
                candidate[field].append(item)
                if len(json.dumps(candidate, ensure_ascii=False)) <= 1000:
                    shared_context = candidate

        def build_prompt(parts, repeat_context=True):
            payload = {"name": selected["name"]}
            if parts != evidence:
                payload["partial_evidence"] = True
                if repeat_context:
                    payload["shared_voice_context"] = shared_context
            try:
                for field, text in parts:
                    payload.setdefault(field, []).append(loads_bounded(text))
            except json.JSONDecodeError:
                # A single oversized item may be split by context recovery.
                # Keep its fragments as escaped text inside a valid outer object.
                payload = {"name": selected["name"], "selected_reference_fragments": [
                    {"field": field, "text": text} for field, text in parts]}
            payload["reference_sample"] = reference_sample
            # The numbered list repeats source lines. Split requests leave it out,
            # so it never costs evidence, voice cues or extra calls.
            if active_ref_candidates and repeat_context and parts == evidence:
                shown = list(active_ref_candidates)
                payload["ref_candidates"] = shown
            else:
                shown = []
            shown_ref_candidates[:] = shown
            if repeat_context and include_cue_context:
                payload["source_cue_ledger"] = source_cues
            reference = json.dumps(payload, ensure_ascii=False)
            return (_compile_character_prompt(ref, advanced_prompt, reference_text=reference,
                                              sample_limit=sample_limit)
                    + (PERSONA_CUE_INSTRUCTIONS if repeat_context and include_cue_context else ""))

        def ensure_repeated_context(builder, fits):
            nonlocal shared_context, reference_sample, include_cue_context
            prompt = builder()
            # Only shrink optional copies. All source items and draft text
            # remain in the bounded recovery requests.
            while not fits(prompt):
                if active_ref_candidates:
                    active_ref_candidates.pop()
                elif any(shared_context.values()):
                    shared_context = {field: [] for field in shared_context}
                elif source_cues.get('omitted_ids'):
                    source_cues['omitted_count'] = len(source_cues.pop('omitted_ids'))
                elif source_cues['items']:
                    source_cues.pop('omitted_ids', None)
                    source_cues['items'].pop()
                    source_cues['omitted_count'] = source_cues.get('omitted_count', 0) + 1
                elif include_cue_context:
                    include_cue_context = False
                else:
                    shorter = next((line for line in get_reference_samples(
                        selected, max_chars=max(min_chars, len(reference_sample) // 2))
                        if reference_sample.startswith(line) and min_chars <= len(line) < len(reference_sample)), None)
                    if shorter is None:
                        break
                    reference_sample = shorter
                    if shorter not in allowed_reference_samples:
                        allowed_reference_samples.append(shorter)
                prompt = builder()
            return prompt

        # Bound each source request without cutting serialized JSON or losing its tail.
        # Oversized evidence is processed in smaller calls by the existing recovery path.
        base_prompt_chars = len(_compile_character_prompt(
            ref, advanced_prompt, reference_text=json.dumps({"name": selected["name"]},
                                                          ensure_ascii=False),
            sample_limit=sample_limit))
        parsed = request_persona_with_evidence(
            client, model_name, messages[0]["content"], build_prompt,
            evidence, params, f"PERSONA COMPILE {speaker}",
            max_prompt_chars=base_prompt_chars + reference_chars,
            unknown_context_prompt_chars=base_prompt_chars + 12000,
            allow_unknown_network_context=allow_unknown_network_context,
            llm_mode=llm_mode, llm_config=llm_config,
            validate_object=validate_compiled, ensure_prompt=ensure_repeated_context,
            build_minimal_source_prompt=lambda parts: build_prompt(parts, repeat_context=False))
        if not isinstance(parsed, dict):
            raise PersonaContextRecoveryError("Persona compilation exhausted retries without a validated result")
        if isinstance(parsed, dict):
            try:
                validated = validate_compiled(parsed)
                description, ref_text = validated["description"], validated["ref_text"]
            except ValueError as exc:
                raise PersonaContextRecoveryError("Persona sample validation failed") from exc
    except PersonaContextRecoveryError:
        raise
    except Exception as e:
        raise PersonaContextRecoveryError(f"Persona compilation failed for {speaker}: {e}") from e

    if not description:
        description, ref_text = _fallback_compiled_persona(ref, design_text_range)
    if not ref_text:
        ref_text = pick_ref_text(samples.get(speaker, []), design_text_range)
    if not ref_text:
        ref_text = f"{speaker} speaks in a clear, natural voice."
    if not description:
        print(f"Warning: Empty compiled description for {speaker}, skipping")
        return False

    voice_entry = voice_config.get(speaker, {})
    voice_entry["persona_ref"] = os.path.relpath(_character_ref_path(ref_dir, speaker), root).replace('\\', '/')
    voice_config[speaker] = voice_entry
    save_preview = preview_saver if preview_saver is not None else _save_generated_preview
    if book_id is None:
        saved = save_preview(root, engine, voice_config, speaker, description, ref_text)
    else:
        saved = save_preview(root, engine, voice_config, speaker, description, ref_text, book_id=book_id)
    return saved


def get_recovered_persona(voice_entry, age_group):
    """Select a compatible saved persona without relabelling another age."""
    requested = age_group.strip()
    selected = voice_entry
    if requested:
        versions = voice_entry.get("versions")
        if isinstance(versions, dict) and isinstance(versions.get(requested), dict):
            selected = versions[requested]
            if selected.get("age_group", requested) != requested:
                raise ValueError(f"Saved persona version does not match age group {requested}")
        elif requested not in (voice_entry.get("active_version"), voice_entry.get("age_group")):
            raise ValueError(f"No recovered persona for age group {requested}; generate that version first")
    recovered = copy.deepcopy(voice_entry)
    recovered.update(validate_persona_payload(selected))
    if requested:
        recovered["active_version"] = requested
        recovered["age_group"] = requested
    return recovered


def _run_advanced_speaker_generation(script, selected_speakers, samples, voice_config, client, model_name, engine, root, args, system_prompt=None, advanced_prompt=None, context_length=None, llm_config=None, book_id=None):
    selected_speakers = list(selected_speakers)
    failures = []
    recovered_speaker = getattr(args, "recovered_speaker", "")
    if recovered_speaker in selected_speakers and isinstance(voice_config.get(recovered_speaker), dict):
        try:
            recovered = get_recovered_persona(voice_config[recovered_speaker], getattr(args, "age_group", ""))
            voice_config[recovered_speaker] = recovered
            print(f"Using recovered persona for {recovered_speaker}; skipping discovery and compilation.")
            if not _save_generated_preview(root, engine, voice_config, recovered_speaker,
                                           recovered["description"], recovered["ref_text"], book_id=book_id):
                failures.append(recovered_speaker)
        except Exception as error:
            print(f"Recovered persona failed for {recovered_speaker}: {type(error).__name__}")
            failures.append(recovered_speaker)
        selected_speakers.remove(recovered_speaker)
    if not selected_speakers:
        return failures
    if book_id is None:
        state = safe_load_json(os.path.join(root, "state.json"), default={}, raise_on_recursion=True)
        book_id = state.get("active_book_id") or "active_book"
    # Bound the whole generated reference below the existing 200-character
    # persona audit limit, including its generation directory and JSON suffix.
    book_refs_dir = os.path.join(root, "persona_refs", get_persona_reference_basename(book_id, readable_bytes=8))
    os.makedirs(book_refs_dir, exist_ok=True)
    # A fresh run owns fresh references. Saved books and concurrent generations
    # may still point at previous files, so never delete or reuse their directory.
    ref_dir = tempfile.mkdtemp(prefix="generation_", dir=book_refs_dir)

    batch_size = max(1, int(args.batch_size or 40))
    batch_count = (len(script) + batch_size - 1) // batch_size
    batches = _batch_entries(script, batch_size)
    print(f"Advanced persona generation enabled.")
    print(f"Writing per-character reference files to: {get_safe_file_name(ref_dir)}")
    print(f"Processing {len(script)} script entries in {batch_count} batches of up to {max(1, int(args.batch_size or 40))}")

    # Phase 1: discover characters batch-by-batch, accumulating per-character refs.
    for batch_number, (batch_start, batch) in enumerate(batches, start=1):
        prompt = _build_batch_discovery_prompt(batch_start, batch, selected_speakers)
        print(f"Advanced discovery batch {batch_number}/{batch_count} ({len(batch)} entries)")
        characters = _discover_batch_characters(
            client, model_name, prompt, batch, batch_number, context_length, llm_config,
            batch_start=batch_start, allowed_speakers=selected_speakers)
        _write_batch_character_refs(ref_dir, characters, selected_speakers, batch_number)

    # Phase 2: compile each speaker's refs into a final persona + preview.
    print("Compiling character reference files into final voice personas.")
    for speaker in selected_speakers:
        try:
            narration_lines = _collect_ref_narration(script, speaker)
            if _compile_persona(client, model_name, engine, voice_config, root, ref_dir,
                                speaker, samples, system_prompt, advanced_prompt, context_length,
                                llm_config, book_id=book_id,
                                context_lines=getattr(args, "context_lines", DEFAULT_CONTEXT_LINES),
                                reference_chars=getattr(args, "persona_reference_chars", 12000),
                                allow_unknown_network_context=getattr(args, "persona_allow_unknown_network_context", False),
                                llm_mode=getattr(args, "llm_mode", "local"),
                                design_text_range=getattr(args, "design_text_range",
                                                          (DESIGN_TEXT_MIN_CHARS, DESIGN_TEXT_MAX_CHARS)),
                                narration_lines=narration_lines) is False:
                failures.append(speaker)
        except Exception as error:
            print(f"Unhandled error for {speaker}: {type(error).__name__}")
            failures.append(speaker)
    return failures


class StatePublisher:
    """Publishes each completed state persona as soon as it exists.

    `base` is the baseline the final save diffs against: it advances only by
    what was published, so a user's edits or deletions made to other targets
    while a state was generating are kept. A publication writes ONLY the
    completed character and no alias proposals - alias merges are committed
    by the final save, so a cancelled run commits none (#1040 review C19).
    Only that character's entry is copied (C26).
    `added` are the cards that this run added: those of new speakers, and the links that keep a voice (#3674)."""

    def __init__(self, path, initial, book_snapshot, roster=()):
        self.path, self.base, self.book_snapshot = path, copy.deepcopy(initial), book_snapshot
        self.roster, self.added = list(roster), {}

    def publish(self, generated, speaker, version_id):
        # Only the completed character's entry is offered for writing; other
        # characters' in-progress work waits for the final save.
        current = save_generated_voice_config(self.path, {speaker: generated[speaker]}, self.base, [speaker, *self.roster], {},
                                              book_snapshot=self.book_snapshot, added=self.added,
                                              on_added=self.added.update)
        # Refresh only the completed target's version baseline. A user may
        # have edited/deleted a later target while this one was generating.
        base_card = self.base.get(speaker)
        base_versions = base_card.get("versions") if isinstance(base_card, dict) else None
        previous_versions = copy.deepcopy(base_versions) if isinstance(base_versions, dict) else {}
        current_card = current.get(speaker)
        current_versions = current_card.get("versions") if isinstance(current_card, dict) else None
        completed = current_versions.get(version_id) if isinstance(current_versions, dict) else None
        if completed is not None and speaker not in self.base:  # a new card: all its states came with this save
            previous_versions = copy.deepcopy(current_versions)
        if completed is not None:
            previous_versions[version_id] = copy.deepcopy(completed)
        else:
            previous_versions.pop(version_id, None)
        refreshed = dict(self.base)
        if speaker in current:
            if isinstance(current_card, dict):
                refreshed[speaker] = {**copy.deepcopy(current_card), "versions": previous_versions}
            else:
                refreshed[speaker] = copy.deepcopy(current_card)
        else:
            refreshed.pop(speaker, None)
        self.base = refreshed
        links = {name: card for name, card in self.added.items() if name not in self.base}
        return get_cards_without(links, current)


def get_requested_speakers(args):
    """The speakers a run is limited to, or None when the run is not limited.

    None means no selector was provided (the default empty `--speaker` and
    `--speakers`), so every script speaker stays a candidate. A selector that
    WAS provided and filters down to nothing is an empty set, not None: an
    explicit request for nobody must do no work instead of widening to the
    whole cast (#2464 A3). The exact `--speaker` wins because names may hold
    commas (#1040 review C20); a silent-only name carries no speaker, so the
    shared emptiness rule drops it (#2408, #2464 F3).
    """
    if getattr(args, "speaker", ""):
        name = args.speaker.strip()
        return {name} if get_normalized_speaker_label(name) else set()
    speakers = getattr(args, "speakers", "") or ""
    entries = [name.strip() for name in speakers.split(",") if name.strip()]
    if not entries:
        # An explicitly empty list is the existing all-cast contract, exactly
        # as `--speakers ""` and the API's `characters: []` answer.
        return None
    return {name for name in entries if get_normalized_speaker_label(name)}


def get_pending_state_targets(script, speaker, voice, new_only=False, version_id="", *, state_targets=None):
    targets = (get_persona_state_targets(script) if state_targets is None else state_targets).get(speaker, [])
    if version_id:
        targets = [target for target in targets if target["version_id"] == version_id]
        if not targets:
            raise ValueError("The selected character state is no longer in the script")
    if new_only:
        raw_versions = voice.get("versions") if isinstance(voice, dict) else None
        saved = raw_versions if isinstance(raw_versions, dict) else {}
        targets = [target for target in targets if not _is_card_voice_set(saved.get(target["version_id"]))
                   or not is_state_version_current(saved.get(target["version_id"]), target)]
    return targets


def get_selected_speakers(script, voice_config, options, state_targets):
    """The script's speakers that a run with these options covers, in script order.

    `options` is the run's arguments or the request that starts it, so the route can
    refuse the same people before the run exists (#3413). `state_targets` is empty
    unless the run is advanced.
    """
    selected = list(dict.fromkeys(filter(None, map(_entry_speaker, script))))
    if options.new_only:
        cards = {name: get_voice_card_entry(voice_config, name, same_person_only=True)[1] for name in selected}  # as on the Voices tab
        selected = [
            s for s in selected
            if not _is_card_voice_set(cards[s]) or get_pending_state_targets(script, s, cards[s], True, state_targets=state_targets)
        ]
    requested = get_requested_speakers(options)
    if requested is not None:
        # A provided selector scopes the run even when it filtered down to
        # nothing: an all-invalid request does no work rather than widening
        # back to the whole cast (#2464 A3).
        selected = [s for s in selected if s in requested]
    if not getattr(options, "speaker", None):
        # An old `alias` link is a user-chosen voice, like `alias_of`; only `--speaker NAME` replaces it (#3841).
        speakers = set(map(_entry_speaker, script))
        selected = [s for s in selected if not has_old_link_to_a_voice(s, voice_config, speakers)]
    return selected


def get_initialized_state_base_voice(voice, state):
    """Initialize an unset base without importing state candidate bookkeeping."""
    return {**voice, **{key: copy.deepcopy(value) for key, value in state.items()
                      if key not in VERSION_OVERLAY_EXCLUDED
                      or key in {"age_group", "persona_status", "voice_status"}}}


def run_advanced_persona_generation(script, selected_speakers, samples, voice_config,
                                   client, model_name, engine, root, args, **options):
    """Compile isolated settled-state evidence into versions of a COPY of
    `voice_config`. -> (failures, voice_config): the caller's dict is never
    mutated (Rule 17, #1040 review C24)."""
    saved_voices, voice_config = voice_config, copy.deepcopy(voice_config)
    publish = options.pop("state_publisher", None)
    all_targets = options.pop("state_targets", None)
    if all_targets is None:
        all_targets = get_persona_state_targets(script)
    window = max(1, int(getattr(args, "narration_window", 4) or 4),
                 get_persona_context_limit(getattr(args, "context_lines", DEFAULT_CONTEXT_LINES)) // 2)
    failures = []
    regular = []
    for speaker in selected_speakers:
        if speaker not in all_targets or getattr(args, "age_group", ""):
            regular.append(speaker)
            continue
        has_shared_voice = _is_card_voice_set(get_speaking_card(speaker, saved_voices))
        voice = get_card_for_new_voice(voice_config, speaker)
        if voice is None:
            voice = {}
        elif not isinstance(voice, dict):
            print(f"Skipping damaged voice entry for {speaker}: expected object, got {type(voice).__name__}")
            failures.append(speaker)
            continue
        if speaker not in voice_config and (has_shared_voice or _is_card_voice_set(voice)):
            voice = {}  # the save adds the shared voice with all its details, and a damaged one adds nothing
        voice = copy.deepcopy(voice)
        targets = get_pending_state_targets(script, speaker, voice,
                    getattr(args, "new_only", False), getattr(args, "state_version", ""), state_targets=all_targets)
        # Completed states may remain after the user clears only the base.
        first = all_targets[speaker][0]
        raw_versions = voice.get("versions")
        saved_versions = raw_versions if isinstance(raw_versions, dict) else {}
        saved_first = saved_versions.get(first["version_id"])
        if (not _is_card_voice_set(voice) and _is_card_voice_set(saved_first)
                and isinstance(saved_first, dict) and saved_first.get("persona_state") == first):
            voice = get_initialized_state_base_voice(voice, saved_first)
            voice_config[speaker] = copy.deepcopy(voice)
        print(f"State personas for {speaker}: {len(targets)} targets")
        for number, target in enumerate(targets, 1):
            version_id = target["version_id"]
            print(f"State {number}/{len(targets)}: {speaker} · {target['gender']} · {target['age_group']} · segment {target['state_number']}")
            entries = get_persona_state_entries(script, target, narration_window=window)
            state_samples = {speaker: [_entry_text(row) for row in entries
                                      if _entry_speaker(row) == speaker]}
            # Never import another state's compiled observations or preview.
            raw_versions = voice.get("versions")
            saved_versions = raw_versions if isinstance(raw_versions, dict) else {}
            existing_state = saved_versions.get(version_id)
            state_config = {speaker: copy.deepcopy(existing_state) if isinstance(existing_state, dict) else {}}
            state_args = copy.copy(args)
            state_args.age_group = ""
            state_args.recovered_speaker = (getattr(args, "recovered_speaker", "")
                                            if getattr(args, "state_version", "") == version_id else "")
            state_options = dict(options)
            # Everything inserted here is later run through str.format: escape
            # braces in every script-derived value, not only the name (C21).
            def literal(value):
                return str(value).replace("{", "{{").replace("}", "}}")
            state_options["advanced_prompt"] = (options.get("advanced_prompt") or PERSONA_ADVANCED_PROMPT) + (
                f"\nThis evidence is exclusively {literal(speaker)}'s settled {literal(target['gender'])}, "
                f"{literal(target['age_group'])} state. Use only its supplied lines; do not mix other ages or states.\n")
            try:
                failed = _run_advanced_speaker_generation(entries, [speaker], state_samples,
                    state_config, client, model_name, engine, root, state_args, **state_options)
            except Exception as error:
                print(f"State persona failed for {speaker}/{version_id}: {type(error).__name__}")
                failed = [speaker]
            if failed:
                failures.append(f"{speaker}/{version_id}")
                continue
            generated = state_config[speaker]
            generated.update(get_state_version_identity(target))
            generated["persona_status"] = "generated"
            generated["voice_status"] = "generated"
            if not isinstance(voice.get("versions"), dict):
                voice["versions"] = {}
            voice["versions"][version_id] = generated
            if target["state_number"] == 1 and not has_shared_voice and not _is_card_voice_set(voice):
                voice = get_initialized_state_base_voice(voice, generated)
            voice_config[speaker] = copy.deepcopy(voice)
            if publish is not None:
                voice_config = copy.deepcopy(publish(voice_config, speaker, version_id))
                if speaker not in voice_config:
                    raise ValueError("Character removed during state persona generation")
                voice = copy.deepcopy(voice_config[speaker])
    if regular:
        failures.extend(_run_advanced_speaker_generation(script, regular, samples,
            voice_config, client, model_name, engine, root, args, **options))
    return failures, voice_config


# _atomic_json_write imported from utils


def get_validated_voice_alias_map(voice_config):
    """Return the validated alias graph from a voice configuration."""
    if not isinstance(voice_config, dict):
        raise ValueError("voice configuration must be an object")
    return get_validated_alias_graph({
        speaker: voice["alias_of"] for speaker, voice in voice_config.items()
        if isinstance(voice, dict) and voice.get("alias_of") not in (None, "")})


PERSONA_TEXT_FIELDS = ("description", "ref_text", "persona_status", "persona_ref")


def get_voice_source(card):
    """What makes a card another voice, apart from its seed and its style."""
    return get_voice_identity({field: card[field] for field in ("type", *USED_BY_CATEGORY) if field in card})


def get_cards_without(added, voices):
    """`voices` as the user left them: without the cards that this run added and nobody changed since."""
    return {name: card for name, card in voices.items() if name not in added or card != added[name]}


def save_generated_voice_config(path, generated, initial, roster, alias_proposals,
                                book_snapshot=None, *, pending_events=(), failed=(), added=(), on_added=None):
    """Publish generated changes while preserving newer human edits.

    This is the one place that keeps the voice of every name in `roster`, the names of the script, and of
    every name that speaks a line (#3674). Only a voice that the run made replaces one: a name in `failed`,
    whose preview was not made, keeps the voice that it has. `added` are the cards that earlier saves of the run
    added, and `on_added` gets those of this save. A voice that a name has only from them is not one to keep."""
    root = os.path.dirname(path)
    pending_skips = []
    committed_events = []
    changed_cards = {}
    changed_versions = []

    def queue_skip(before, latest, versioned):
        pending_skips.append((before if isinstance(before, dict) else {},
                              latest if isinstance(latest, dict) else {},
                              versioned))

    seq_start = None
    book_guard = ensure_book_state(root) if book_snapshot is not None else nullcontext()
    with book_guard, lock_book_lines(root) as lines, file_lock(path):
        if book_snapshot is not None:
            require_book_snapshot_current(root, book_snapshot)
        current = safe_load_json(path, default=None) if os.path.exists(path) else {}
        existing_aliases = get_validated_voice_alias_map(current)
        empty = {name: None for name, card in current.items() if card is None}  # null stands for a name without a card
        current = {name: card for name, card in current.items() if name not in empty}
        saved = get_cards_without(added, current)
        # If the user changed a card that the run added, it speaks for its own name, and takes no voice from other spellings.
        voices = {name: card for name, card in saved.items() if name not in added}
        # The new voice of a near name must not take back the voice that a link of an earlier save keeps.
        voices.update({name: current[name] for name in added if name in current and name not in saved
                       and get_voice_alias(current[name]) is not None and not get_speaking_name(name, voices)})
        # A link of an earlier save is out of date if the user has changed a card since. The last step adds what is needed.
        merged = copy.deepcopy(get_cards_without({name: added[name] for name in added if name not in initial}, current))
        missing = object()
        for speaker, value in generated.items():
            before = initial.get(speaker, missing)
            latest = (saved if before is missing else current).get(speaker, missing)
            speaking = get_speaking_card(speaker, voices)
            if speaker in failed and (get_speaking_name(speaker, voices) or isinstance(latest, dict) and _is_card_voice_set(latest)):
                if latest is missing or _is_card_voice_set(latest):
                    continue
                # A preset without a persona gets the text of the one that was written for it.
                value = {**(before if isinstance(before, dict) else {}),
                         **{field: value[field] for field in PERSONA_TEXT_FIELDS if field in value}}
            if isinstance(value, dict) and not (isinstance(before, dict) and isinstance(latest, dict)):
                # A removal, replacement or concurrent creation skips the entire generated card.
                if before != latest:
                    original = before if isinstance(before, dict) else {}
                    for field in ("candidates", "active_candidate", "versions"):
                        if value.get(field, missing) != original.get(field, missing):
                            queue_skip(original, latest, field == "versions")
            if before is not missing and latest is missing:
                continue  # A human removed this entry during generation.
            if isinstance(value, dict):
                if latest is missing:
                    if speaker in alias_proposals:
                        continue
                    merged[speaker] = {key: copy.deepcopy(item) for key, item in value.items()
                                       if key not in ("alias_of", "alias")}
                    cand_committed = "candidates" in merged[speaker]
                    active_committed = "active_candidate" in merged[speaker]
                    if cand_committed or active_committed:
                        changed_cards[speaker] = (cand_committed, active_committed)
                    if merged[speaker].keys() == {"versions"}:  # only states: the voice of the name goes with them
                        versions = speaking.get("versions")
                        merged[speaker] = {**copy.deepcopy(speaking), "versions": {
                            **(copy.deepcopy(versions) if isinstance(versions, dict) else {}), **merged[speaker]["versions"]}}
                elif isinstance(before, dict) and isinstance(latest, dict):
                    candidates_committed = False
                    active_committed = False
                    # A mix of two voices is a third one. If the user chose another voice, the run only adds its own to the list.
                    is_replaced = get_voice_source(latest) != get_voice_source(before)
                    if (
                        speaker not in failed
                        and not is_replaced
                        and "alias" in merged[speaker]
                        and latest.get("alias") == before.get("alias")
                        and get_voice_source(value) != get_voice_source(before)
                        and _is_card_voice_set({k: v for k, v in value.items() if k not in ("alias", "alias_of")})
                    ):
                        merged[speaker].pop("alias", None)
                    for field in set(before) | set(value):
                        if field == "alias_of" or (speaker in alias_proposals and field == "seed"):
                            continue
                        if field == "versions" and isinstance(value.get(field), dict):
                            raw_before = before.get(field)
                            raw_latest = latest.get(field)
                            previous = raw_before if isinstance(raw_before, dict) else {}
                            if (
                                raw_latest is not None
                                and not isinstance(raw_latest, dict)
                                and (type(raw_latest) is not type(raw_before) or raw_latest != raw_before)
                            ):
                                for version_id, version in value[field].items():
                                    old_version = previous.get(version_id, missing)
                                    if version != old_version:
                                        queue_skip(old_version, None, True)
                                continue
                            current_versions = raw_latest if isinstance(raw_latest, dict) else {}
                            for version_id, version in value[field].items():
                                old_version = previous.get(version_id, missing)
                                if version != old_version and current_versions.get(version_id, missing) == old_version:
                                    if not isinstance(merged[speaker].get(field), dict):
                                        merged[speaker][field] = {}
                                    merged[speaker][field][version_id] = copy.deepcopy(version)
                                    changed_versions.append((speaker, version_id))
                                elif version not in (old_version, current_versions.get(version_id, missing)):
                                    queue_skip(old_version, current_versions.get(version_id), True)
                            continue
                        old = before.get(field, missing)
                        new = value.get(field, missing)
                        if new != old and latest.get(field, missing) == old and (
                                not is_replaced or field in ("candidates", "active_candidate")):
                            if new is missing:
                                merged[speaker].pop(field, None)
                            else:
                                merged[speaker][field] = copy.deepcopy(new)
                            if field == "candidates":
                                candidates_committed = True
                            elif field == "active_candidate":
                                active_committed = True
                        elif new != old and field in ("candidates", "active_candidate", "versions"):
                            queue_skip(before, latest, field == "versions")
                    if candidates_committed or active_committed:
                        changed_cards[speaker] = (candidates_committed, active_committed)
            elif latest == before and value != before:
                merged[speaker] = copy.deepcopy(value)
        proposals = {}
        for speaker, canonical in alias_proposals.items():
            # A card that the run added and the user changed takes no other spelling that has a voice (see `voices`).
            is_changed_target = canonical in added and canonical in saved and get_speaking_name(speaker, voices)
            if is_changed_target or saved.get(speaker, missing) != initial.get(speaker, missing):
                print(f"  [skip] alias proposal for '{speaker}': voice entry changed during generation")
                continue
            proposals[speaker] = canonical
        user_aliases = {name: link for name, link in existing_aliases.items() if name in merged}  # not those of an earlier save
        accepted = get_safe_persona_alias_proposals(
            proposals, list(roster) + list(merged), user_aliases, voice_config=merged
        )
        for speaker in accepted:  # save the name that the run printed. `accepted` can hold another spelling of it
            voice = merged.setdefault(speaker, {})
            voice["alias_of"] = proposals[speaker]
            voice.pop("alias", None)
            voice.setdefault("seed", generated.get(speaker, {}).get("seed", -1))
        texts = [name for name in failed if merged.get(name) != current.get(name)]
        names = dict.fromkeys([*roster, *lines.get_speakers()])
        kept = get_voices_with_kept_names(voices, merged, names, texts)  # who keeps a voice if every link stays as printed
        merged = {name: copy.deepcopy(kept[name]) if name in accepted or name in texts else card
                  for name, card in merged.items() if name in kept}  # the last step decides again for all other names
        for speaker, canonical in accepted.items():  # reads `kept` only, so the order of the names has no effect
            if kept[speaker].get("alias_of") != proposals[speaker]:
                continue  # the printed name has no voice, and the speaker keeps its own
            if not get_speaking_name(speaker, kept):
                merged[speaker]["alias_of"] = canonical
            elif isinstance(target := kept.get(proposals[speaker]), dict) and target.get("alias_of"):
                merged[speaker]["alias_of"] = target["alias_of"]  # two spellings with links to different names would stop the next run
        merged = get_voices_with_kept_names(voices, merged, names, texts)
        get_validated_voice_alias_map(merged)
        written = merged != current or not os.path.exists(path)
        if written:
            reset_replaced_voice_lines_locked(lines, current, merged)
            _atomic_json_write({**empty, **merged}, path, allow_nonatomic_fallback=False)
        if on_added is not None:
            on_added({name: copy.deepcopy(card) for name, card in merged.items() if name not in saved})
        if written and pending_events:
            versioned_batch = any(event.get("versioned") for event in pending_events)
            last = pending_events[-1]
            if versioned_batch:
                if changed_versions:
                    committed_events = list(pending_events)
                    if len(changed_versions) == 1 and last.get("stage") == "design_save_new":
                        with suppress(Exception):
                            speaker, version_id = changed_versions[0]
                            initial_card = initial.get(speaker)
                            initial_versions = initial_card.get("versions") if isinstance(initial_card, dict) else None
                            raw_before = initial_versions.get(version_id) if isinstance(initial_versions, dict) else None
                            saved_card = merged[speaker]["versions"][version_id]
                            if isinstance(saved_card, dict):
                                archived_before = (get_entry_with_current_candidate(raw_before)
                                                   if isinstance(raw_before, dict) else {})
                                committed_events[-1] = describe_candidate_transition(
                                    "design_save_new", archived_before, saved_card,
                                    versioned=bool(last.get("versioned")), step=last.get("step"))
            elif changed_cards:
                if len(changed_cards) == 1:
                    speaker, (candidates_committed, _active_committed) = next(iter(changed_cards.items()))
                    if candidates_committed:
                        committed_events = list(pending_events)
                        if last.get("stage") == "design_save_new":
                            with suppress(Exception):
                                raw_before = initial.get(speaker)
                                archived_before = (get_entry_with_current_candidate(raw_before)
                                                   if isinstance(raw_before, dict) else {})
                                committed_events[-1] = describe_candidate_transition(
                                    "design_save_new", archived_before, merged[speaker],
                                    versioned=bool(last.get("versioned")), step=last.get("step"))
                    elif last.get("stage") == "design_save_new":
                        with suppress(Exception):
                            pre_write = current.get(speaker)
                            before_card = pre_write if isinstance(pre_write, dict) else {}
                            committed_events = [describe_candidate_transition(
                                "design_save_new", before_card, merged[speaker],
                                versioned=bool(last.get("versioned")), step=last.get("step"))]
                else:
                    committed_events = list(pending_events)
        total_events = len(pending_skips) + len(committed_events)
        if total_events:
            seq_start = reserve_candidate_event_seqs(root, total_events)
    if pending_skips and committed_events:
        skip_events = []
        for index, (before, latest, versioned) in enumerate(pending_skips):
            with suppress(Exception):
                skip_events.append(describe_candidate_transition(
                    "save_merge_skip", before, latest, versioned=versioned,
                    seq=None if seq_start is None else seq_start + index))
        offset = len(pending_skips)
        record_candidate_events(
            root,
            skip_events + [
                {**event, "seq": None if seq_start is None else seq_start + offset + index}
                for index, event in enumerate(committed_events)
            ],
        )
    elif pending_skips:
        record_candidate_transitions(
            root,
            [("save_merge_skip", before, latest, versioned, None,
              None if seq_start is None else seq_start + index)
             for index, (before, latest, versioned) in enumerate(pending_skips)],
        )
    elif committed_events:
        record_candidate_events(
            root,
            [{**event, "seq": None if seq_start is None else seq_start + index}
             for index, event in enumerate(committed_events)],
        )
    return merged


def resolve_persona_system_prompt(prompts_cfg, *, source_text=None, cli_language=None):
    """Resolve the persona system prompt and optional active language-pack fingerprint.

    Custom user ``persona_system_prompt`` values are never modified.
    Setup saves the shipped text with every Save, so a stored copy of it is not an edit.
    """
    prompts_cfg = prompts_cfg or {}
    custom = prompts_cfg.get("persona_system_prompt")
    mode = validate_prompt_language_mode(
        cli_language if cli_language is not None else prompts_cfg.get(PROMPT_LANGUAGE_KEY) or "off")
    if mode == "off" or not is_default(custom, (PERSONA_SYSTEM_PROMPT,)):
        return custom or PERSONA_SYSTEM_PROMPT, None
    sys_prompt = PERSONA_SYSTEM_PROMPT
    if not sys_prompt:
        return custom or sys_prompt, None
    pack = resolve_active_language_pack(mode, source_text=source_text)
    if pack is None:
        return sys_prompt, None
    return append_persona_pack(sys_prompt, pack), get_language_pack_fingerprint(pack)


def main():
    parser = argparse.ArgumentParser(description="Generate personas for speakers in annotated script")
    parser.add_argument("--new-only", action="store_true", help="Only speakers without a voice yet (tts.voice_is_set)")
    parser.add_argument("--alias-check", action="store_true", help="Use LLM + heuristics to decide alias_of vs truly new character")
    parser.add_argument("--advanced", action="store_true", help="Batch the full script into per-character reference files before compiling voice personas")
    parser.add_argument("--batch-size", type=int, default=40, help="Script entries per advanced discovery batch")
    parser.add_argument("--speakers", default="", help="Optional comma-separated speaker allowlist")
    parser.add_argument("--speaker", default="", help="One exact speaker name (may contain commas); used by the app")
    parser.add_argument("--book-token", default="", help="Expected active-book identity for targeted generation")
    parser.add_argument("--state-version", default="", help="Regenerate one settled state version from its own evidence")
    parser.add_argument("--age-group", default="", help="Optional age profile to store as a separate voice version")
    parser.add_argument("--recovered-speaker", default="", help="Use the saved persona for this speaker and resume preview generation")
    parser.add_argument("--narration-window", type=int, default=4, help="How many preceding narrator lines to include as intro context")
    parser.add_argument("--context-lines", type=int, default=DEFAULT_CONTEXT_LINES,
                        help="Sample spoken lines per character fed to the persona prompt; the narrator window grows to half of it")
    parser.add_argument("--ref-text", default="", help="Design --speaker's voice from this line of theirs, keeping its persona description")
    parser.add_argument("--design-count", type=int, default=1,
                        help=f"With --ref-text: design this many voices (1-{DESIGN_COUNT_MAX}), each saved as a candidate")
    parser.add_argument("--prompt-language", choices=PROMPT_LANGUAGE_MODES, default=None,
                        help="Override prompts.prompt_language (#3406): opt-in dialogue-convention "
                             "pack ('off' default, 'auto', or a supported language code)")
    args = parser.parse_args()
    if args.ref_text and (not args.speaker or args.advanced or args.age_group
                          or args.new_only or args.recovered_speaker):
        parser.error("--ref-text needs --speaker and no other generation option")
    if not 1 <= args.design_count <= DESIGN_COUNT_MAX:
        parser.error(f"--design-count must be 1-{DESIGN_COUNT_MAX}")
    if args.design_count > 1 and not args.ref_text:
        parser.error("--design-count needs --ref-text")
    if args.state_version:
        if args.age_group:
            parser.error("--state-version cannot be combined with --age-group")
        args.advanced = True

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app_dir = os.path.dirname(__file__)
    data_dir = get_runtime_data_dir(root)
    script_path = os.path.join(data_dir, "annotated_script.json")
    voice_config_path = os.path.join(data_dir, "voice_config.json")
    app_config_path = get_app_config_path(data_dir, root, app_dir)

    if not os.path.exists(script_path):
        print(f"Error: {get_safe_file_name(script_path)} not found. Generate script first.")
        sys.exit(1)

    with ensure_book_state(data_dir), file_lock(voice_config_path):
        book_snapshot = get_book_snapshot(data_dir)
    if args.book_token and get_book_snapshot_token(book_snapshot) != args.book_token:
        raise ValueError("Active book changed before persona generation started")
    script = loads_bounded(book_snapshot["script_bytes"], max_depth=SCRIPT_MAX_JSON_DEPTH)
    state_targets = get_persona_state_targets(script) if args.advanced or args.state_version else {}
    requested = get_requested_speakers(args)
    if args.state_version:
        if not any(find_state_target(state_targets, speaker, args.state_version)
                   for speaker in (requested or ())):
            raise ValueError("Character state changed before persona generation started")

    # Collect sample lines per speaker + first-appearance narrator context
    samples = {}
    for entry in script:
        speaker = _entry_speaker(entry)
        if not speaker:
            continue
        samples.setdefault(speaker, []).append(entry.get("text", "").strip())

    narrator_context = {}
    context_lines = get_persona_context_limit(args.context_lines)
    window = max(1, int(args.narration_window or 4), context_lines // 2)
    for speaker in samples.keys():
        narrator_context[speaker] = _collect_narrator_context(script, speaker, window)

    # Load existing voice_config (preserve other fields)
    voice_config = copy.deepcopy(book_snapshot["voices"])
    original_aliases = get_validated_voice_alias_map(voice_config)
    for name in [name for name, card in voice_config.items() if card is None]:  # null stands for a name without a card
        del voice_config[name]
    initial_voice_config = copy.deepcopy(voice_config)

    selected_speakers = get_selected_speakers(script, voice_config, args, state_targets)
    if not selected_speakers:
        print("No speakers to process.")
        return
    try:
        require_one_voice_per_person(get_timed_voices(voice_config, data_dir), samples, selected_speakers)
    except AppError as refusal:
        print(refusal.detail)
        sys.exit(1)

    if args.advanced:
        selected_speakers = get_unique_speakers(
            selected_speakers, {}, voice_config, original_aliases, args.speaker.strip())
        if not selected_speakers:
            print("No unique speakers to process; existing aliases are preserved.")
            return

    # Load LLM config
    config = load_app_config(app_config_path)

    if args.ref_text:
        # A chosen line needs only the TTS engine: no LLM, no alias work.
        tts_cfg = dict(config.get("tts", {}))
        tts_cfg["compile_codec"] = False
        lines = samples.get(args.speaker, [])
        if args.state_version:
            target = find_state_target(state_targets, args.speaker, args.state_version)
            lines = get_state_spoken_lines(script, target)
        engine = TTSEngine({"tts": tts_cfg})
        # Each design is saved as it lands, so a cancel keeps every finished one (#1313).
        for number in range(1, args.design_count + 1):
            pending_events = []
            designed = design_from_chosen_line(
                voice_config, args.speaker, args.ref_text, lines,
                engine, data_dir, book_id=book_snapshot["book_id"],
                version_id=args.state_version or None, step=f"{number}/{args.design_count}",
                on_transition=pending_events.append)
            save_generated_voice_config(voice_config_path, designed, voice_config,
                                        samples.keys(), {}, book_snapshot=book_snapshot,
                                        pending_events=pending_events)
            voice_config = designed
            print(f"Designed voice {number}/{args.design_count} for {args.speaker}", flush=True)
        print(f"Voice designed for {args.speaker} from the chosen line; any previous voice is kept as a saved candidate.")
        return

    llm_cfg = get_active_llm_config(config)
    base_url = llm_cfg.get("base_url", "http://localhost:11434/v1")
    api_key = llm_cfg.get("api_key", "local")
    model_name = llm_cfg.get("model_name", "richardyoung/qwen3-14b-abliterated:Q8_0")
    llm_mode = config.get("llm_mode", "local")

    # Self-heal a stale/misconfigured local or remote LM Studio before making
    # any calls, mirroring review_script.py/find_nicknames.py. This file has
    # no VRAM watchdog or concurrency wave processing of its own (personas
    # are generated sequentially per speaker/batch), so only the self-heal
    # call applies here.
    _, lm_status, heal_msg = ensure_ideal_settings(
        llm_mode, base_url, model_name, ssh_alias=config.get("llm_remote_ssh"), api_key=api_key,
        authorization=get_effective_authorization(llm_cfg), llm_config=llm_cfg)
    print(heal_msg)

    client = make_run_client(config, llm_cfg, llm_timeout_seconds())

    # Load persona prompts from config, fall back to defaults
    prompts_cfg = config.get("prompts") or {}
    args.persona_reference_chars = prompts_cfg.get("persona_reference_chars", 12000)
    args.persona_allow_unknown_network_context = prompts_cfg.get("persona_allow_unknown_network_context", False)
    args.llm_mode = llm_mode
    args.design_text_range = get_design_text_range(config)
    persona_system, _ = resolve_persona_system_prompt(
        prompts_cfg,
        source_text="\n".join(e["text"] for e in script
                              if isinstance(e, dict) and isinstance(e.get("text"), str)),
        cli_language=args.prompt_language,
    )
    persona_user = prompts_cfg.get("persona_user_prompt") or PERSONA_USER_PROMPT
    persona_advanced = prompts_cfg.get("persona_advanced_prompt") or PERSONA_ADVANCED_PROMPT
    age_instruction = ""
    if args.age_group.strip():
        age_instruction = (f"\nCreate this persona for the character's {args.age_group.strip()} age profile; "
                           "keep the same identity while adapting apparent age and delivery.\n")
        persona_user = persona_user + age_instruction
        persona_advanced = persona_advanced + age_instruction

    # Disable compile_codec for persona previews: compilation overhead
    # outweighs benefit for single generations, and subprocess context
    # can trigger HIP kernel errors on ROCm.
    tts_cfg = dict(config.get("tts", {}))
    tts_cfg["compile_codec"] = False
    engine = TTSEngine({"tts": tts_cfg})


    print(f"Processing {len(selected_speakers)} speakers")

    # Step 1: Pre-process exact normalized aliases only. Similar names can be
    # distinct people (for example NITA and NITA'S DAD), so fuzzy identity
    # decisions remain behind the explicit alias-check workflow below.
    resolved_aliases = {}
    remaining_speakers = []

    # The spellings that get a voice in this run come first. Two of them can point at each other here, which would
    # leave a third one alone with a voice of its own (#3728).
    is_requested = get_requested_speakers(args) is not None
    if is_requested:
        # A named character is one person. If another spelling without a voice stayed behind, the audio would not start.
        # But a saved link of another spelling can give the named one the voice of somebody else. Then no spelling gets one here.
        served = {*original_aliases, *get_unique_speakers(selected_speakers, {}, voice_config, original_aliases, args.speaker.strip())}
        named_people = {person for name in selected_speakers if (person := get_person_key(name)) and (
            name in served or get_person_key(get_resolved_speaker(name, voice_config)) == person)}
        same_people = [name for name in samples if name not in {*selected_speakers, *original_aliases} and get_person_key(name) in named_people
                       and isinstance(card := voice_config.get(name, {}), dict) and get_voice_alias(card) is None
                       and not _is_card_voice_set(get_speaking_card(name, voice_config))]
        selected_speakers = selected_speakers + same_people
    damaged = {name for name, card in voice_config.items() if not isinstance(card, dict)}  # the run names such a speaker as failed, and links nobody to it
    exact_aliases = {speaker: None if speaker in damaged else get_exact_alias_proposal(speaker, voice_config) for speaker in selected_speakers}
    designed_here = {None, *selected_speakers} - original_aliases.keys() - damaged  # a name with a saved link gets no voice of its own
    voices = {name: end for name in selected_speakers if (end := get_speaking_name(name, voice_config)) and _is_card_voice_set(voice_config[end])}
    own_voices = {name for name, end in voices.items() if name == end}
    # New states go beside the voice that the person has, also if only the card of another spelling has it. A link would leave them out.
    keep_voice = {name for name, end in voices.items() if args.advanced and state_targets.get(name) and get_person_key(name) == get_person_key(end)}
    # A link switches a card off, with all that the user set on it. Only two kinds of cards can take one: a preset with nothing
    # set on it, and the card of a character that the user names, if it has no more than a voice or no voice.
    with_details = {name for name in selected_speakers if (name in own_voices or name not in (requested or ())) and get_speaking_name(name, voice_config) == name
                    and has_user_settings(voice_config[name])}
    keep_card = with_details if is_requested else with_details | own_voices
    outside = {speaker: exact_aliases[speaker] for speaker in selected_speakers if exact_aliases[speaker] not in designed_here}
    accepted = get_safe_persona_alias_proposals(
        {speaker: name for speaker, name in outside.items() if speaker not in keep_voice and not is_link_in_the_way(name, speaker, voice_config, samples.keys() - damaged, is_requested, speaker in keep_card)},
        list(voice_config) + selected_speakers, original_aliases, voice_config=voice_config)
    # One refused link means a new voice for the person, and then the other spellings link to that and not to an old card.
    designed_people = {get_person_key(speaker) for speaker in selected_speakers if speaker not in accepted and speaker not in keep_voice}
    # The last spelling with a voice speaks for the person. One that gets new states here keeps its voice, so it goes last.
    batch_spelling_aliases, protected_reps = get_batch_spelling_groups(
        sorted((speaker for speaker in selected_speakers if get_person_key(speaker) in designed_people and speaker not in damaged),
               key=lambda name: name in keep_voice),
        voice_config, original_aliases, requested_speaker=args.speaker.strip(),
        recovered_speaker=args.recovered_speaker or (args.speaker.strip() if args.state_version or args.age_group.strip() else ""),
    )
    # A spelling that keeps its voice gets its own states, and never the voice of another one.
    batch_spelling_aliases = {name: other for name, other in batch_spelling_aliases.items() if name not in keep_voice}
    skipped_protected_duplicates = {
        name for name in selected_speakers
        if (person := get_person_key(name)) in protected_reps and protected_reps[person] != name
    }
    grouped = {*batch_spelling_aliases, *batch_spelling_aliases.values(), *skipped_protected_duplicates}

    for speaker in selected_speakers:
        heuristic_alias = None if speaker in grouped or speaker in (outside.keys() | with_details) - accepted.keys() else exact_aliases[speaker]

        if heuristic_alias:
            print(f"Exact-name alias detected: {speaker} -> {heuristic_alias}")
            resolved_aliases[speaker] = heuristic_alias
        else:
            if is_split_person(voice_config, speaker):
                print(f"[skip] {speaker} is not linked to another spelling of the name, because the saved "
                      f"voices differ: {get_member_spelling_list(get_saved_spellings(voice_config, speaker))}")
            remaining_speakers.append(speaker)

    if batch_spelling_aliases or skipped_protected_duplicates:
        for speaker, canonical in batch_spelling_aliases.items():
            print(f"Exact-name alias detected: {speaker} -> {canonical}")
            if speaker not in keep_card:  # a kept card gets a copy of the new voice below
                resolved_aliases[speaker] = canonical
        remaining_speakers = [
            speaker for speaker in remaining_speakers
            if speaker not in batch_spelling_aliases and speaker not in skipped_protected_duplicates
        ]

    # Step 2: One-shot batch alias resolution for the remaining speakers (if alias-check is enabled)
    if args.alias_check and remaining_speakers:
        print(f"Running one-shot batch alias resolution for {len(remaining_speakers)} candidates...")
        
        # Split remaining speakers into chunks of 25 to prevent context/output token exhaustion
        chunk_size = 25
        batch_mapping = {}
        batch_proposals = []
        
        for idx in range(0, len(remaining_speakers), chunk_size):
            chunk = remaining_speakers[idx:idx + chunk_size]
            speakers_info = {}
            for speaker in chunk:
                speakers_info[speaker] = {
                    "sample_lines": samples.get(speaker, []),
                    "narrator_context": narrator_context.get(speaker, [])
                }
            
            # Use current configured names plus any previously resolved canonical names as existing references
            existing_configured = list(voice_config.keys()) + list(batch_mapping.values())
            
            print(f"Resolving alias batch {idx//chunk_size + 1} ({len(chunk)} speakers)...")
            chunk_mapping = _resolve_aliases_batch(client, model_name, speakers_info, existing_configured,
                                                   lm_status.get("context_length"), llm_cfg,
                                                   comparison_names=list(voice_config) + selected_speakers)
            batch_proposals.append(chunk_mapping)
            batch_mapping = get_safe_alias_proposals(
                batch_proposals, list(voice_config) + selected_speakers, original_aliases, flatten=False)

        for speaker in remaining_speakers:
            llm_key = get_exact_alias_match(speaker, batch_mapping)
            resolved_name = batch_mapping.get(llm_key) or speaker
            if resolved_name != speaker:
                # LLM identified this as an alias!
                all_possible = list(voice_config.keys()) + remaining_speakers
                canonical_target = get_exact_alias_match(resolved_name, all_possible)
                if not canonical_target or canonical_target == speaker:
                    print(f"Batch LLM mapped '{speaker}' to {get_log_safe_value(resolved_name)} but couldn't resolve canonical spelling. Treating as new.")
                elif is_split_person(voice_config, canonical_target):
                    print(f"[skip] {speaker} is not linked to {canonical_target}, because the saved voices "
                          f"differ: {get_member_spelling_list(get_saved_spellings(voice_config, canonical_target))}")
                elif is_fold_only_claim_on_configured_name(speaker, canonical_target, voice_config):
                    print(f"[skip] {speaker} keeps its configured voice instead of "
                          f"folding onto {canonical_target}")
                else:
                    print(f"Batch LLM alias detected: {speaker} -> {canonical_target}")
                    resolved_aliases[speaker] = canonical_target

    raw_aliases = dict(resolved_aliases)
    # A representative being designed in this run will clear any broken legacy `alias` when saved,
    # so its old loop must not stop its other spellings from linking to it (#3846 / #3728).
    alias_check_config = {
        name: ({k: v for k, v in card.items() if k != "alias"}
               if isinstance(card, dict) and name in selected_speakers and name not in resolved_aliases
               and "alias" in card and not card.get("alias_of")
               and (name == args.speaker.strip() or not has_old_link_to_a_voice(name, voice_config, set(samples)))
               else card)
        for name, card in voice_config.items()
    }
    resolved_aliases = get_safe_persona_alias_proposals(
        resolved_aliases, list(voice_config) + selected_speakers, original_aliases, voice_config=alias_check_config
    )
    final_alias_proposals = {speaker: raw_aliases[speaker] for speaker in resolved_aliases}

    # Step 3: Generate personas for remaining truly unique speakers
    unique_speakers = [
        speaker for speaker in get_unique_speakers(
            selected_speakers, resolved_aliases, voice_config, original_aliases, args.speaker.strip())
        if speaker not in skipped_protected_duplicates
    ]
    # A saved link or a kept card can rule out a new link between two spellings of a person. Then a copy keeps them together.
    unlinkable = {speaker: name for speaker, name in batch_spelling_aliases.items() if speaker in unique_speakers and name in unique_speakers}
    unique_speakers = [name for name in unique_speakers if name not in unlinkable]
    if is_requested:
        # A refused link is no reason for a second voice.
        served_people = {get_person_key(name) for name in unique_speakers if name not in same_people}
        unique_speakers = [name for name in unique_speakers if name not in same_people or get_person_key(name) not in served_people]
    else:
        # A spelling with a saved link keeps its voice here, and then the other spellings of the person keep theirs.
        # New states go beside the voice that a name has, so they are still made.
        others = samples.keys() - {*unique_speakers, *resolved_aliases, *skipped_protected_duplicates, *unlinkable}
        kept_people = {get_person_key(name) for name in others if (voice := get_speaking_name(name, voice_config)) is not None
                       and (get_person_key(voice) != get_person_key(name) if voice in unique_speakers else _is_card_voice_set(get_speaking_card(name, voice_config)))}
        kept = [name for name in unique_speakers
                if get_person_key(name) in kept_people and get_speaking_name(name, voice_config) is not None
                and not (args.advanced and state_targets.get(name))]
        for name in kept:
            print(f"[skip] {name} keeps its voice, because another spelling of the name keeps its voice through a saved link")
        unique_speakers = [name for name in unique_speakers if name not in kept]

    def get_reported_failures():
        """The failed names, and the spellings and links of these people that still have no voice in the saved book."""
        failed_speakers = {item.split("/", 1)[0] for item in failures}
        failed_people = {get_person_key(name) for name in failed_speakers}
        saved = safe_load_json(voice_config_path, default={})
        return failures + [speaker for speaker in selected_speakers if speaker not in failed_speakers
                           and (get_person_key(speaker) in failed_people or final_alias_proposals.get(speaker) in failed_speakers)
                           and not get_speaking_name(speaker, saved)]

    def save_config(initial, added=()):
        failed_speakers = {item.split("/", 1)[0] for item in failures}
        # A protected name takes no link, so its other spelling gets a copy of the new voice and keeps its own saved voices.
        copies = [(speaker, representative) for speaker in selected_speakers if speaker not in original_aliases
                  and (representative := protected_reps.get(get_person_key(speaker)))]
        copies += unlinkable.items()
        # A saved link between two spellings stays. If the one at its end has no lines and no voice, only a copy gives the link a voice.
        copies += [(end, name) for name in unique_speakers for link in initial_voice_config.keys() & samples.keys()
                   if link not in {*unique_speakers, *dict(copies)} and (end := get_speaking_name(link, initial_voice_config)) not in (None, *samples)
                   and get_person_key(end) == get_person_key(link) == get_person_key(name)
                   and not _is_card_voice_set(initial_voice_config[end])]
        for speaker, representative in copies:
            shown, card = ((speaker, voice_config.get(speaker, {})) if speaker in {*voice_config, *unlinkable}
                           else get_voice_card_entry(initial_voice_config, speaker))
            if (isinstance(card, dict)
                    and representative not in (shown, *failed_speakers)
                    and isinstance(voice_config.get(representative), dict)
                    and get_voice_source(voice_config[representative]) != get_voice_source(initial_voice_config.get(representative) or {})):
                own, kept = {}, {"candidates", "active_candidate"}
                if speaker in voice_config:  # the card keeps all that the user set on it
                    own, kept = get_entry_with_current_candidate(card), {*VERSION_OVERLAY_EXCLUDED, *(voice_config[representative].keys() - VOICE_FIELDS)}
                voice_config[speaker] = get_entry_with_current_candidate({**own, **{
                    key: value for key, value in voice_config[representative].items()
                    if key not in (*kept, "narrator_strategy", "alias", "alias_of")}})
        # Never write an alias from a voiceless spelling to a failed voiceless representative (#3728 / Finding 8a).
        effective_alias_proposals = {
            speaker: canonical for speaker, canonical in final_alias_proposals.items()
            if not (canonical in failed_speakers
                    and not get_speaking_name(canonical, initial)
                    and not get_speaking_name(speaker, initial))
        }
        try:
            save_generated_voice_config(voice_config_path, voice_config, initial,
                                        samples.keys(), effective_alias_proposals, book_snapshot=book_snapshot,
                                        failed=failures, added=added)
            print(f"Updated voice_config saved to {get_safe_file_name(voice_config_path)}")
        except Exception as error:
            print(f"Failed to save voice_config.json: {get_safe_error(error)}")
            raise

    print(f"Generating personas for {len(unique_speakers)} unique speakers...")
    if (asked := args.speaker.strip()) and not unique_speakers:
        if shared := final_alias_proposals.get(asked) or get_speaking_name(asked, voice_config):
            print(f"No new voice was made for {asked}, because it uses the voice of {shared}. To change the voice of both, regenerate {shared}.")

    if args.advanced:
        publisher = StatePublisher(voice_config_path, initial_voice_config, book_snapshot, samples)

        failures, voice_config = run_advanced_persona_generation(
            script=script,
            selected_speakers=unique_speakers,
            samples=samples,
            voice_config=voice_config,
            client=client,
            model_name=model_name,
            engine=engine,
            root=data_dir,
            args=args,
            system_prompt=persona_system,
            advanced_prompt=persona_advanced,
            context_length=lm_status.get("context_length"),
            llm_config=llm_cfg,
            book_id=book_snapshot["book_id"],
            state_publisher=publisher.publish,
            state_targets=state_targets,
        )
        if args.age_group.strip():
            for speaker in unique_speakers:
                if speaker in failures:
                    continue
                current = voice_config.get(speaker)
                if not isinstance(current, dict):
                    continue
                snapshot = {k: v for k, v in current.items()
                            if k not in {"versions", "candidates", "active_version", "active_candidate"}}
                snapshot["age_group"] = args.age_group.strip()
                if not isinstance(current.get("versions"), dict):
                    current["versions"] = {}
                current["versions"][args.age_group.strip()] = snapshot
        save_config(publisher.base, publisher.added)
        if failures:
            raise RuntimeError("Persona generation failed for: " + ", ".join(get_reported_failures()))
        return

    failures = []

    for speaker in unique_speakers:
        lines = samples.get(speaker, [])
        try:
            print(f"Generating persona for: {speaker} ({len(lines)} lines samples)")

            sample_text, intro_blob = select_persona_context(
                lines, narrator_context.get(speaker, []), context_lines)
            ref_candidates = get_ref_choice_candidates(
                lines, *args.design_text_range,
                narration_lines=_collect_ref_narration(script, speaker))
            candidates = get_design_text_candidates(lines, *args.design_text_range, spoken_limit=True)
            allowed_ref_texts = set(candidates) | set(ref_candidates)

            user_prompt = persona_user.format(
                speaker=speaker,
                narrator_context=intro_blob,
                sample_lines=sample_text,
                ref_candidates=format_ref_choice_candidates(ref_candidates),
            )

            messages = [
                {"role": "system", "content": persona_system},
                {"role": "user", "content": user_prompt}
            ]
            recovered = (speaker == args.recovered_speaker and
                         isinstance(voice_config.get(speaker), dict))
            if recovered:
                parsed = get_recovered_persona(voice_config[speaker], args.age_group)
                voice_config[speaker] = parsed
                print(f"Using recovered persona for {speaker}; skipping the LLM request.")
            elif not allowed_ref_texts:
                print(f"No usable reference passage for {speaker} within the design limits.")
                failures.append(speaker)
                continue
            else:
                params = _persona_params(messages[0]["content"], lm_status.get("context_length"),
                                         llm_cfg, 400, 0.3)
                evidence = [("sample_lines", line) for line in lines[:context_lines]]
                evidence += [("narrator_context", line) for line in
                             narrator_context.get(speaker, [])[:context_lines]]
                parsed = request_basic_persona(
                    client, model_name, messages[0]["content"], persona_user, speaker,
                    evidence, ref_candidates, params)
            description = ""
            ref_text = ""
            if isinstance(parsed, dict):
                try:
                    validated = validate_persona_payload(parsed, ref_candidates=ref_candidates)
                    description, ref_text = validated["description"], validated["ref_text"]
                except ValueError as exc:
                    print(f"Warning: persona integrity check failed for {speaker}: {type(exc).__name__}")

            if not description:
                print(f"Warning: LLM did not return a valid persona for {speaker}; using fallback.")
                # Fallback to compiled fallback persona
                description, ref_text = _fallback_compiled_persona({
                    "name": speaker,
                    "sample_lines": lines
                }, args.design_text_range)

            # The design text must be one of the character's own lines inside
            # the Voice Design length range (#1232), or one of the numbered
            # candidate passages. A recovered persona keeps the user's text.
            if not recovered and ref_text not in allowed_ref_texts:
                ref_text = ref_candidates[0] if ref_candidates else candidates[0]
            if not ref_text:
                ref_text = pick_ref_text(lines, args.design_text_range)

            # Generate and save voice preview
            if not _save_generated_preview(data_dir, engine, voice_config, speaker, description, ref_text,
                                           book_id=book_snapshot["book_id"]):
                failures.append(speaker)
                continue
            if args.age_group.strip() and isinstance(voice_config.get(speaker), dict):
                current = voice_config[speaker]
                snapshot = {k: v for k, v in current.items()
                            if k not in {"versions", "candidates", "active_version", "active_candidate"}}
                snapshot["age_group"] = args.age_group.strip()
                if not isinstance(current.get("versions"), dict):
                    current["versions"] = {}
                current["versions"][args.age_group.strip()] = snapshot

        except Exception as e:
            print(f"Unhandled error for {speaker}: {type(e).__name__}")
            failures.append(speaker)

    save_config(initial_voice_config)

    if failures:
        raise RuntimeError("Persona generation failed for: " + ", ".join(get_reported_failures()))


if __name__ == '__main__':
    main()

"""Cast list source attestation and label classification.

Layer 1 of the cast list split (#4261). Depends only on
``paul_cast_parsing``.
"""

import collections
import contextlib
import contextvars
import functools
import re
import threading
import unicodedata
from english_noun_heads import HUMAN_ROLE_NOUNS
from luke_group_labels import (
    _EU_PERSONAL_TITLES,
    _EXTRA_PERSON_NOUNS,
    _JA_HONORIFIC_ENDINGS,
    _JA_SPOKEN_ROLES,
    _JA_STANDALONE_SURNAMES,
    _ZH_COMPOUND_SURNAME,
    _ZH_FULL_NAME_RE,
    _ZH_PERSON_NOUN_RE,
    _ZH_SHORT_NAME_RE,
    _get_dot_speaker_kind,
    _get_ja_honorific_ending,
)
from speaker_identity import (
    get_person_key,
    get_speaker_identity_key,
    is_group_mention,
    remove_silent_word_characters,
)

from paul_cast_parsing import (
    MAX_LOGGED_NAMES,
    MAX_LOGGED_NAME_CHARS,
    _ABSENT_NAME_REASON,
    _ATTESTATION_TOKEN_RE,
    _GROUP_EXCLUDED_PERSONAL_TITLES,
    _GROUP_UNIT_ORDINALS,
    _HELD_NAME_REASON,
    _MAPPING_TOO_MANY_ALIASES_REASON,
    _MAPPING_UNATTESTED_KEYS_REASON,
    _REFUSED_NAME_WORDS,
    _SEPARATE_SPEAKER_REASON,
    _SMALL_LETTER_NAME_REASON,
    _get_promotion_refused_pronoun_keys,
    _is_cast_group_or_plural_label,
    _normalize_group_dashes,
)


_ATTESTATION_TOKEN_CACHE = {}
_ATTESTATION_TOKEN_LOCK = threading.Lock()

_WORD_AFTER_LOWERCASE_RE = re.compile(r"(?<=[^\W\d_A-Z])\s+([^\W\d_]+)")


# The caches of the current scope, or None for the ones of the process.
_BOOK_TEXT_CACHES: contextvars.ContextVar[dict | None] = contextvars.ContextVar("book_text_caches", default=None)


@contextlib.contextmanager
def book_text_cache_scope():
    """Give every helper here that caches by a whole book a cache of its own, and release the books at the end (#4782).

    A cast build is a process of its own, so its caches end with it. The server has to ask inside a scope, or it keeps
    the books. Two requests have two scopes, so neither one clears what the other one still reads.
    """
    if _BOOK_TEXT_CACHES.get() is not None:
        yield
        return
    token = _BOOK_TEXT_CACHES.set({"tokens": {}})
    try:
        yield
    finally:
        _BOOK_TEXT_CACHES.reset(token)


class _BookTextHelper:
    """functools.lru_cache for a helper with a whole book in its key. A scope has a separate one, which ends with the scope."""

    def __init__(self, helper, maxsize):
        functools.update_wrapper(self, helper)
        self._helper, self._maxsize = helper, maxsize
        self._shared = functools.lru_cache(maxsize=maxsize)(helper)
        self.cache_clear, self.cache_info = self._shared.cache_clear, self._shared.cache_info

    def __call__(self, *args, **options):
        scope = _BOOK_TEXT_CACHES.get()
        if scope is None:
            return self._shared(*args, **options)
        if self not in scope:
            scope[self] = functools.lru_cache(maxsize=self._maxsize)(self._helper)
        return scope[self](*args, **options)


def _cache_by_book_text(maxsize):
    return lambda helper: _BookTextHelper(helper, maxsize)


def _get_attestation_tokens(source_text):
    """Return (cleaned_text, [(key, start, end)], {key: [indices]}) for whole-word lookup."""
    scope = _BOOK_TEXT_CACHES.get()
    cache = _ATTESTATION_TOKEN_CACHE if scope is None else scope["tokens"]
    with _ATTESTATION_TOKEN_LOCK:
        hit = cache.pop(id(source_text), None)
        if hit is not None and hit[0] is source_text:
            cache[id(source_text)] = hit
            return hit[1], hit[2], hit[3]
    cleaned_text = remove_silent_word_characters(source_text)
    tokens = []
    index = {}
    for match in _ATTESTATION_TOKEN_RE.finditer(cleaned_text):
        key = get_speaker_identity_key(match.group())
        if key:
            index.setdefault(key, []).append(len(tokens))
            tokens.append((key, match.start(), match.end()))
    with _ATTESTATION_TOKEN_LOCK:
        cache[id(source_text)] = (source_text, cleaned_text, tokens, index)
        while len(cache) > 2:    # An incremental build needs the window and the whole book.
            cache.pop(next(iter(cache)))
    return cleaned_text, tokens, index


def _iter_label_occurrences(label_keys, tokens, index, *, anchor=0):
    width = len(label_keys)
    for match in index.get(label_keys[anchor], ()):
        pos = match - anchor
        if pos >= 0 and pos + width <= len(tokens) and all(tokens[pos + offset][0] == label_keys[offset]
                                                           for offset in range(width)):
            yield tokens[pos][1], tokens[pos + width - 1][2]


def _is_single_word_attested_by_mid_sentence_capital(text, spans):
    """Open-question default: refuse single words that appear only in lowercase.

    A single-word label attests outside Pass 2 only when at least one occurrence
    starts with a capital directly after a letter, digit, comma or semicolon.
    Line breaks (``\\n``) do not count as mid-sentence whitespace (only spaces,
    tabs and ``\\r`` are stripped before checking the preceding character), so
    capitals at the start of wrapped or verse lines are refused.
    """
    for start, _ in spans:
        if not text[start:start + 1].isupper():
            continue
        prefix = text[max(0, start - 120):start].rstrip(" \t\r")
        if prefix and (prefix[-1].isalnum() or prefix[-1] in ",;"):
            return True
    return False


def get_cast_label_attestation(label, source_text):
    """True when ``label`` is attested in ``source_text`` for the cast list (#3446)."""
    from pass_quality import (NAME_ATTESTATION_UNATTESTED, _has_cased_letter,
                              get_name_attestation_verdict)
    cleaned_label = remove_silent_word_characters(unicodedata.normalize("NFC", (label or "").strip()))
    if not cleaned_label or not source_text:
        return False
    cleaned_text, tokens, index = _get_attestation_tokens(source_text)
    if not cleaned_text:
        return False
    if get_name_attestation_verdict(cleaned_label.upper(), cleaned_text, 1) != NAME_ATTESTATION_UNATTESTED:
        return True
    if not _has_cased_letter(cleaned_label):
        return False
    label_keys = [key for key in (get_speaker_identity_key(tok)
                                  for tok in _ATTESTATION_TOKEN_RE.findall(cleaned_label)) if key]
    if not label_keys:
        return False
    spans = list(_iter_label_occurrences(label_keys, tokens, index))
    if not spans:
        # The index sees sanは as one token in 蓮-sanは.
        return _has_kanji_name_in_text(cleaned_label, cleaned_text)
    if len(label_keys) >= 2:
        return True
    surfaces = {cleaned_text[start:end] for start, end in spans}
    if any(get_name_attestation_verdict(surface.upper(), cleaned_text, 1) != NAME_ATTESTATION_UNATTESTED
           for surface in surfaces):
        return True
    return _is_single_word_attested_by_mid_sentence_capital(cleaned_text, spans)


def _get_refusal_reason(label, source_text):
    """Why get_cast_label_attestation refuses a name: the text has the word only with a small letter, or it doesn't have it."""
    _, tokens, index = _get_attestation_tokens(source_text)
    keys = [key for key in _get_words(label) if key]
    return _SMALL_LETTER_NAME_REASON if keys and any(_iter_label_occurrences(keys, tokens, index)) else _ABSENT_NAME_REASON


def get_refused_name_lines(refused_names):
    """One line for the task log for each reason, with the characters that the cast doesn't have (#3974). A long list is cut."""
    lines, told = [], set()
    for reason, words in _REFUSED_NAME_WORDS.items():
        # A model can write any character. Users read this log in a terminal and post it, so only printable ones go in,
        # and the two joiners (U+200C, U+200D) that Persian and Hindi names need. A name without a printable one is no name.
        names = [" ".join("".join(char if char.isprintable() or char in "\u200c\u200d" else " " for char in name).split())
                 for name, its_reason in refused_names if its_reason == reason]
        names = [name for name in dict.fromkeys(names) if name.strip("\u200c\u200d") and name not in told]    # Two parts can refuse one name for two reasons.
        told.update(names)
        shown = [name if len(name) <= MAX_LOGGED_NAME_CHARS else name[:MAX_LOGGED_NAME_CHARS] + "..." for name in names[:MAX_LOGGED_NAMES]]
        more = f" and {len(names) - len(shown)} more" if len(names) > len(shown) else ""
        if names:
            lines.append(f"Left out {', '.join(shown)}{more}: {words}.")
    return lines


def _resolve_person_combined_aliases(parsed_rows, prior_persons=None, *, contested=frozenset()):
    """Order-independently group reply aliases by canonical person key (#3526, #3481).

    Returns ``{canonical_key: (component_names, combined_alias_keys)}`` where
    ``component_names`` is the frozenset of prior canonical and reply row names
    resolved to ``canonical_key``, and ``combined_alias_keys`` unions reply
    aliases with prior aliases and excludes ``canonical_key`` itself. Contested
    or cyclic reply-only claims never redirect a key away from itself, so key
    order cannot drop distinct aliases. Group checks omit lost prior aliases
    from both the count and the spellings that can identify a group.
    """
    prior_map = prior_persons or {}
    reply_alias_claimants = {}
    for _, name_key, alias_keys in parsed_rows:
        owner = prior_map[name_key][0] if name_key in prior_map else name_key
        for alias_key in alias_keys:
            reply_alias_claimants.setdefault(alias_key, set()).add(owner)

    def resolve_canonical(key):
        if key in prior_map:
            return prior_map[key][0]
        cur = key
        seen = {cur}
        while cur not in prior_map:
            parents = reply_alias_claimants.get(cur, set()) - {cur}
            if len(parents) != 1:
                return cur
            nxt = next(iter(parents))
            if nxt in seen:
                return key
            seen.add(nxt)
            cur = nxt
        return prior_map[cur][0]

    person_new_aliases = {}
    person_labels = {}
    for name, name_key, alias_keys in parsed_rows:
        canonical_key = resolve_canonical(name_key)
        labels = person_labels.setdefault(canonical_key, set())
        labels.add(name)
        if canonical_key in prior_map:
            prior_labels = prior_map[canonical_key][2]
            if isinstance(prior_labels, str):
                labels.add(prior_labels)
            else:
                labels.update(label for label in prior_labels
                              if not contested or get_speaker_identity_key(label) not in contested)
        if alias_keys:
            person_new_aliases.setdefault(canonical_key, set()).update(alias_keys)

    combined_by_person = {}
    for canonical_key, new_aliases in person_new_aliases.items():
        prior_alias_keys = prior_map[canonical_key][1] if canonical_key in prior_map else frozenset()
        combined = (new_aliases | prior_alias_keys) - {canonical_key} - contested
        combined_by_person[canonical_key] = (frozenset(person_labels[canonical_key]), combined)
    return combined_by_person


def _get_mapping_rows_refusal_reason(rows, source_text, prior_set, prior_persons=None):
    """Return a refusal reason when mapping-form rows are unattested or merge two aliases."""
    parsed_rows = []
    for row in rows:
        name = row["name"]
        name_key = get_speaker_identity_key(name)
        if not ((name_key and name_key in prior_set) or get_cast_label_attestation(name, source_text)):
            return _MAPPING_UNATTESTED_KEYS_REASON
        alias_keys = {
            alias_key for alias in row.get("aliases") or ()
            for alias_key in (get_speaker_identity_key(alias),)
            if alias_key and alias_key != name_key
        }
        parsed_rows.append((name, name_key, alias_keys))
    for _, combined in _resolve_person_combined_aliases(parsed_rows, prior_persons).values():
        if len(combined) >= 2:
            return _MAPPING_TOO_MANY_ALIASES_REASON
    return None


def _is_build_alias_allowed(alias, name):
    """is_cast_alias_allowed for a cast that is still being built. A label that mentions a group merges with nobody
    here, even if it names one person: counting or disputing it can make a reply fail (#3576)."""
    from three_pass_generate import is_cast_alias_allowed
    return is_cast_alias_allowed(alias, name) and not is_group_mention(alias) and not is_group_mention(name)


def _get_alias_claimants(prior_owners, owner_aliases, contested=(), *, allowed_only=False, unrivaled=()):
    """Count claims by resolved person, optionally filtering forbidden alias pairs.

    A row that names the known owner next to an alias in ``unrivaled`` is no rival claim on that alias (#4801).
    """
    claimants = {key: {owner} for key, owner in prior_owners.items()}
    for owner, owner_key, aliases, *raw_owners in owner_aliases:
        raw_owner = next(iter(raw_owners), owner)
        normalized = []
        for raw_alias in aliases:
            alias = remove_silent_word_characters(raw_alias.strip().upper())
            key = get_speaker_identity_key(alias)
            if not key or key == owner_key or key in contested:
                continue
            normalized.append((alias, key))
        row_alias_keys = {key for _, key in normalized}
        for alias, key in normalized:
            if allowed_only and not (
                    _is_build_alias_allowed(alias, owner)
                    and _is_build_alias_allowed(alias, raw_owner)):
                continue
            prior_owner = prior_owners.get(key)
            if (key in unrivaled and prior_owner and prior_owner != owner
                    and prior_owners.get(owner_key) != prior_owner
                    and get_speaker_identity_key(prior_owner) in row_alias_keys):
                continue
            claimants.setdefault(key, set()).add(owner)
    return claimants


def _get_effective_alias_claims(prior_owners, owner_aliases, contested=(), *, allowed_only=False, unrivaled=()):
    """Compute newly contested and effective contested keys shared by merge and admission."""
    contested_in = frozenset(contested)
    claimants = _get_alias_claimants(
        prior_owners, owner_aliases, contested_in, allowed_only=allowed_only, unrivaled=unrivaled)
    newly_contested = frozenset(key for key, owners in claimants.items() if len(owners) > 1)
    return newly_contested, contested_in | newly_contested


def _is_cast_group_alias(alias):
    """Only an admissible spelling can supply group evidence for an alias key."""
    from three_pass_generate import is_cast_alias_allowed
    return is_cast_alias_allowed(alias, "CHARACTER") and _is_cast_group_or_plural_label(alias)


@_cache_by_book_text(maxsize=8192)
def _is_part_of_fuller_name_in_text(label, text, *, other_than=(), min_others=1):
    """True when a cased single-word name appears in enough fuller names outside the given forms."""
    from pass_quality import _has_cased_letter
    if not _has_cased_letter(label) or _is_full_name(label):
        return False
    cleaned, tokens, index = _get_attestation_tokens(text)
    keys = [key for key in _get_words(label) if key]
    if len(keys) != 1:
        return False
    known = {key for name in other_than for key in _get_words(name)}
    refused_pronouns = _get_promotion_refused_pronoun_keys()
    title_words = _GROUP_EXCLUDED_PERSONAL_TITLES | _NAME_START_WORDS
    is_noun_cap = _is_noun_capital_book(cleaned)
    mid_cap = {}
    after_det = {}

    def has_mid_sentence_capital(token_key):
        if token_key not in mid_cap:
            mid_cap[token_key] = any(
                _is_single_word_attested_by_mid_sentence_capital(cleaned, [tokens[other][1:]])
                for other in index.get(token_key, ())
            )
        return mid_cap[token_key]

    def follows_description_start_word(token_key):
        if token_key not in after_det:
            after_det[token_key] = any(
                other > 0
                and tokens[other - 1][0] in _DESCRIPTION_START_WORDS
                and cleaned[tokens[other - 1][1]:tokens[other - 1][1] + 1].islower()
                and cleaned[tokens[other][1]:tokens[other][1] + 1].isupper()
                and bool(cleaned[tokens[other - 1][2]:tokens[other][1]])
                and all(ch in " \t\u00a0" for ch in cleaned[tokens[other - 1][2]:tokens[other][1]])
                for other in index.get(token_key, ())
            )
        return after_det[token_key]

    titles_before = known & title_words
    other_words = set()
    for pos in index.get(keys[0], ()):
        _, start, end = tokens[pos]
        if not cleaned[start:start + 1].isupper():
            continue
        if pos + 1 < len(tokens):
            next_key, next_start, _ = tokens[pos + 1]
            gap = cleaned[end:next_start]
            is_name_gap = (bool(gap) and all(ch in " \t\u00a0" for ch in gap)) or gap in ("-", "\u2010", "\u2011")
            if (is_name_gap and cleaned[next_start:next_start + 1].isupper()
                    and next_key not in known
                    and next_key not in refused_pronouns
                    and next_key not in _DESCRIPTION_START_WORDS
                    and not (is_noun_cap and follows_description_start_word(next_key))):
                other_words.add(next_key)
                if len(other_words) >= min_others:
                    return True
        if pos > 0:
            prev_key, prev_start, prev_end = tokens[pos - 1]
            gap = cleaned[prev_end:start]
            is_plain_gap = (bool(gap) and all(ch in " \t\u00a0" for ch in gap)) or gap in ("-", "\u2010", "\u2011")
            is_dotted_title_gap = (
                prev_key in title_words and len(gap) > 1 and gap[0] == "."
                and all(ch in " \t\u00a0" for ch in gap[1:])
            )
            if (prev_key not in _DESCRIPTION_START_WORDS
                    and prev_key not in known
                    and prev_key not in refused_pronouns
                    and (is_plain_gap or is_dotted_title_gap)
                    and cleaned[prev_start:prev_start + 1].isupper()):
                if prev_key in title_words:
                    titles_before.add(prev_key)
                    if len(titles_before) >= 2:
                        return True
                elif (_is_single_word_attested_by_mid_sentence_capital(cleaned, [(prev_start, prev_end)])
                      or has_mid_sentence_capital(prev_key)):
                    other_words.add(prev_key)
                    if len(other_words) >= min_others:
                        return True
    return False


def _get_names_behind(refused, rows, is_free, text):
    """Lists of names, one for each person behind the label ``refused``: CLARA HART, HART for PORTER [HART, CLARA HART] (#3974).

    ``rows`` has {key: attested label} for each of its reply rows. ``is_free(key)`` is False if another row, part or contest
    claims a label. A name stays with the fuller name of its row that has it. Other names get a row each: the label is no
    proof that they are one person. HART is left out if CLARA HART in its row belongs to another row. A group is several people,
    so each of its names is a person.
    THE GUARD counts only if his row has nothing else. Two rows with CLARA HART are one person, but HART can be two people.
    A repeated single-owner name that never appears inside a fuller name in ``rows`` or ``text`` still gets its own row (#4251).
    """
    def is_part_of_another(label, labels):
        return any(_is_part_of(label, other) for other in labels if other != label)

    named = [{key: label for key, label in row.items() if _get_label_kind(label, text) == "name"} or row for row in rows]
    people = []
    for number, row in enumerate(named):
        if not row or any(row.keys() < other.keys() for other in named) or any(row.keys() == other.keys() for other in named[:number]):
            continue        # It says nothing new.
        same = [person for person in people if any(_is_full_name(row[key]) for key in row.keys() & person.keys())]
        people = [person for person in people if person not in same]
        people.append({key: label for part in reversed([*same, row]) for key, label in part.items()})
    count = collections.Counter(key for person in people for key in person)
    is_group, result = _is_cast_group_or_plural_label(refused), []
    for person in people:
        if len(person) > 1 and not any(_get_label_kind(label, text) == "name" for label in person.values()):
            continue
        mine = {key: label for key, label in person.items() if is_free(key) and count[key] == 1}
        taken = [label for key, label in person.items() if key not in mine]
        labels = [label for label in mine.values() if not is_part_of_another(label, person.values() if is_group else taken)]
        if is_group:
            result += [[label] for label in labels]
            continue
        # Nothing says that MASHA and OLGA behind SISTERS are one person. HART goes with CLARA HART, but with nobody if TOBY HART is there too.
        found = []
        for label in sorted(labels, key=lambda label: (-len(_get_words(label)), -len(label))):
            hosts = [names for names in found if _is_part_of(label, names[0])]
            if not hosts:
                found.append([label])
            elif len(hosts) == 1:
                hosts[0].append(label)
        result += found
    from pass_quality import _has_cased_letter
    all_labels = [other for person in people for other in person.values()]
    seen_shared = {}
    for person in people:
        for key, label in person.items():
            if count[key] > 1 and key not in seen_shared:
                seen_shared[key] = label
    for key, label in seen_shared.items():
        if (is_free(key) and _has_cased_letter(label) and _get_label_kind(label, text) == "name"
                and not is_part_of_another(label, all_labels)
                and not _is_part_of_fuller_name_in_text(label, text)):
            result.append([label])
    return result


def get_cast_attested_in_source(cast, source_text, *, prior_keys=(), contested=()):
    """Filter cast rows to names and aliases attested in ``source_text`` (#3446).

    Labels whose folded identity key is already in ``prior_keys`` (established
    in an earlier incremental window) are kept without re-requiring their
    occurrence in the current window. Unattested names are refused and
    recorded. If a refused row has one attested alias, it gets the row. Two or
    more wait for ``_get_cast_with_waiting_names``. An alias stays out if another
    identity, earlier window or contest claims it, or if it is a pronoun or a
    protected/group label.
    Group-label filtering delegates to ``_is_build_alias_allowed``, so a plural
    noun without a group word (for example ``THE GUARDS``) may still get a row.
    """
    prior_set = set(prior_keys)
    contested_set = set(contested)

    def get_good_labels(aliases):
        """{key: alias} of the attested aliases that can name one character."""
        good = {}
        for alias, key in aliases:
            if (key not in _get_promotion_refused_pronoun_keys() and _is_build_alias_allowed(alias, "CHARACTER")
                    and (key in prior_set or get_cast_label_attestation(alias, source_text))):
                good.setdefault(key, alias)
        return good

    normalized_rows = []
    claims = {}
    for item in cast:
        name = remove_silent_word_characters(item["name"].strip().upper())
        name_key = get_speaker_identity_key(name)
        name_ok = bool(name_key) and (name_key in prior_set or get_cast_label_attestation(name, source_text))
        # Duplicate refused spellings share one claim. An attested row reserves
        # its aliases even if a refused spelling folds to the same owner key.
        claimant = (name_key or name, name_ok)
        if name_key:
            claims.setdefault(name_key, set()).add(claimant)
        aliases = []
        for raw_alias in item["aliases"]:
            alias = remove_silent_word_characters(raw_alias.strip().upper())
            alias_key = get_speaker_identity_key(alias)
            if not alias_key:
                continue
            # The row name may resolve to another person's prior alias at merge time.
            if alias_key == name_key and not (
                    alias_key in prior_set and alias != name
                    and _is_cast_group_alias(alias)):
                continue
            aliases.append((alias, alias_key))
            claims.setdefault(alias_key, set()).add(claimant)
        normalized_rows.append((item, name, claimant, aliases))
    kept_cast, dropped_aliases, refused_names = [], [], []
    behind_refused = {}     # The keys of the names that stay without their refused label.
    for item, name, claimant, aliases in normalized_rows:
        _, name_ok = claimant
        if not name_ok:
            refused_names.append((name, _get_refusal_reason(name, source_text)))
            if claimant not in behind_refused:
                rows_behind = [get_good_labels(its) for _, _, other, its in normalized_rows if other == claimant]
                people = _get_names_behind(
                    name, rows_behind, lambda key, own=frozenset({claimant}): claims[key] == own and key not in contested_set, source_text)
                if len({key for good in rows_behind for key in good}) == 1:
                    kept_cast += [{**item, "name": lead, "aliases": []} for lead, in people if get_speaker_identity_key(lead) not in prior_set]
                else:       # Two names or more wait for the end of the build. A row now could join or split people of other parts.
                    dropped_aliases += [(label, person[0], _HELD_NAME_REASON) for person in people for label in person]
                behind_refused[claimant] = {get_speaker_identity_key(label) for person in people for label in person} - prior_set
            dropped_aliases += [(alias, name, "its character's name is not attested")
                                for alias, key in aliases if key not in behind_refused[claimant]]
            continue
        kept_aliases = []
        for alias, alias_key in aliases:
            if alias_key in prior_set or get_cast_label_attestation(alias, source_text):
                kept_aliases.append(alias)
            else:
                dropped_aliases.append((alias, name, _ABSENT_NAME_REASON))
        kept_cast.append({**item, "name": name, "aliases": kept_aliases})
    return kept_cast, dropped_aliases, refused_names


def _get_marked_rows(rows, refused_names):
    """The ``rows`` of a reply, each with ``is_refused``: True if the text that the model read doesn't have the row's name (#3974).

    The last steps of a build can't find that out again: another part can have "Captain Hart", and this one only "the captain".
    """
    refused = {name for name, _ in refused_names}
    return [{**row, "is_refused": remove_silent_word_characters(row["name"].strip().upper()) in refused} for row in rows]


def get_cast_without_refused_aliases(cast):
    """(cast, dropped): the model's list minus the aliases generation would refuse (#1913).

    A model told to list "every other name" for a character also offers labels
    that must stay separate speakers - NARRATOR for a first-person narrator,
    THE CROWD for a group - and one refused alias used to throw away the whole
    list. An alias only ever merges two speakers, so removing one cannot
    attribute a line wrongly; it is dropped and reported, never guessed at.
    Dropped: a protected alias, an alias that is another character's name, and
    an alias two characters both claim. Accent-only canonical variants
    (JOSE/JOSÉ) unify into one person unless their last names differ (#3446).
    Everything else (names, entry shape) is still checked by save_cast_list.
    ``dropped`` is [(alias, name, reason)].
    """
    from three_pass_generate import is_cast_alias_allowed
    deduped = []
    by_key = {}
    for item in cast:
        name = remove_silent_word_characters(item["name"].strip().upper())
        key = get_speaker_identity_key(name)
        if key in by_key:
            target = by_key[key]
            for alias in item["aliases"]:
                if alias not in target["aliases"]:
                    target["aliases"].append(alias)
        else:
            row = {**item, "name": name, "aliases": list(item["aliases"])}
            by_key[key] = row
            deduped.append(row)
    name_keys = {get_speaker_identity_key(item["name"]): item["name"] for item in deduped}
    owners = {}
    for item in deduped:
        item_key = get_speaker_identity_key(item["name"])
        for alias in item["aliases"]:
            alias_key = get_speaker_identity_key(alias)
            if alias_key and alias_key != item_key:
                owners.setdefault(alias_key, set()).add(item["name"])
    kept_cast, dropped = [], []
    for item in deduped:
        item_key = get_speaker_identity_key(item["name"])
        kept, kept_keys = [], set()
        for alias in item["aliases"]:
            alias_key = get_speaker_identity_key(alias)
            if not alias_key or alias_key == item_key or alias_key in kept_keys:
                continue
            if not is_cast_alias_allowed(alias, item["name"]):
                reason = _SEPARATE_SPEAKER_REASON
            elif alias_key in name_keys and name_keys[alias_key] != item["name"]:
                reason = "it is another character's name"
            elif len(owners.get(alias_key, ())) > 1:
                reason = "more than one character claims it"
            else:
                kept.append(alias)
                kept_keys.add(alias_key)
                continue
            dropped.append((alias, item["name"], reason))
        kept_cast.append({**item, "aliases": kept})
    return kept_cast, dropped


# Japanese and Chinese write a foreign name with its own order and a mark between the parts: ジョン・スミス, 约翰·史密斯.
# \w does not match a combining mark, and one can stand before the dot when the accent of José・スミス is a separate character.
_FOREIGN_NAME_RE = re.compile(r"\w[^\w\s]+\w")


def _get_words(label):
    return [get_speaker_identity_key(word) for word in _ATTESTATION_TOKEN_RE.findall(label)]


_NAME_JOINERS = str.maketrans("", "", "'’ʼʻ＇")
_ROMANIZED_ADDRESS = frozenset("oji ojii oba obaa onii onee otou okaa ojou kami jii baa nee aniki anego".split())
_TITLE_MACRONS = str.maketrans({"ā": "aa", "ī": "ii", "ū": "uu", "ē": "ee", "ō": "ou"})
_ROMANIZED_HONORIFICS = (
    _ROMANIZED_ADDRESS
    | frozenset("san kun chan sama senpai sempai sensei dono shi tan chin pyon shishou hime heika denka kyou bozu bouzu".split())
    | {stem + title for stem in _ROMANIZED_ADDRESS for title in ("san", "chan", "sama", "kun")}
)


@functools.lru_cache(maxsize=4096)
def _get_name_words(label):
    """Keep Smith-Jones and O'Connor whole. The source index uses finer tokens to find spelling variants."""
    # Preserve the separator itself. Ki-sama and Kisama have different meanings.
    words = []
    hyphen = False
    for part in get_person_key(_normalize_group_dashes(label).translate(_NAME_JOINERS)):
        if part[:1].isalnum():
            if hyphen:
                words[-1] += "-" + part
            else:
                words.append(part)
        hyphen = part == "-" and bool(words)
    return tuple(words)


def _get_romanized_title_key(word):
    """Compare otō with otou and onē with onee without respelling the name itself."""
    return unicodedata.normalize("NFC", word.casefold()).translate(_TITLE_MACRONS)


def _get_romanized_name_stem(label):
    """Strip a run of titles from the right, stopping at the name's own hyphens."""
    normalized = _normalize_group_dashes(label)
    end = len(normalized)
    while (dash := normalized.rfind("-", 0, end)) > 0:
        if not (normalized[dash - 1].isalnum() or unicodedata.category(normalized[dash - 1])[0] == "M"):
            break
        if _get_romanized_title_key(normalized[dash + 1:end]) not in _ROMANIZED_HONORIFICS:
            break
        end = dash
    return label[:end] if end < len(normalized) else None


def _iter_name_forms(label):
    """Sato can be short for Sato-san. San alone says nothing about the speaker."""
    yield _get_name_words(label)
    stem = _get_romanized_name_stem(label)
    if stem:
        yield _get_name_words(stem)


def _is_kanji(char):
    return len(char) == 1 and unicodedata.name(char, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH"))


def _get_untitled_name(label):
    key = get_speaker_identity_key(_get_romanized_name_stem(label) or label)
    # The group detector requires two characters before 殿 to avoid buildings and surnames.
    if len(key) == 2 and key.endswith("殿") and key not in ("神殿", "宮殿", "御殿", "高殿"):
        return key[0]
    return key.removesuffix(_get_ja_honorific_ending(key))


def _is_kanji_name_part(char, full):
    """Require evidence for the split. Two kanji alone cannot tell a full name from a word like 森林."""
    if full == char:
        return True
    if full in _JA_STANDALONE_SURNAMES or not full.startswith(char) and not full.endswith(char):
        return False
    if full.endswith(char) and (full[:-1] in _JA_STANDALONE_SURNAMES or re.fullmatch(_ZH_COMPOUND_SURNAME, full[:-1])):
        return True
    if full[:2] in _JA_STANDALONE_SURNAMES or full[:3] in _JA_STANDALONE_SURNAMES or re.match(_ZH_COMPOUND_SURNAME, full):
        return False
    if len(full) == 2:
        return (bool(_ZH_SHORT_NAME_RE.fullmatch(full)) and full not in _JA_SPOKEN_ROLES
                and not _ZH_PERSON_NOUN_RE.fullmatch(full))
    if full.startswith(char) and _get_dot_speaker_kind(full[1:]) == "name":
        return True
    # A three-character Chinese name can have a two-character given name. Its last character alone is ambiguous.
    return full.startswith(char) and not _ZH_PERSON_NOUN_RE.fullmatch(full) and bool(_ZH_FULL_NAME_RE.fullmatch(full))


@_cache_by_book_text(maxsize=2)
def _get_text_with_normalized_dashes(text):
    return _normalize_group_dashes(text)


# Sentence-final particles need a break of their own. Otherwise さ could match the start of さんぽ.
_JA_NAME_BOUNDARY = (
    r"(?:\W|から|より|まで|だけ|こそ|さえ|しか|ほど|など|くらい|ながら|けど|けれど|って|だの"
    r"|[はがをにへでのもとやかねよば]|[さなわぞぜ](?=$|\W))"
)
_JA_NAME_TITLE = "(?:" + "|".join(map(re.escape, _JA_HONORIFIC_ENDINGS)) + ")"


def _has_kanji_name_in_text(label, text):
    """Allow particles around a name, as in と蓮さんが, without matching 走 in 走る or 茶 in お茶."""
    label = _normalize_group_dashes(label)
    stem = _get_romanized_name_stem(label)
    key = get_speaker_identity_key(stem or label)
    ending = ""
    if stem:
        if not key or not all(map(_is_kanji, key)):
            return False
    elif not _is_kanji(_get_untitled_name(key)):
        return False
    elif _is_kanji(label):
        ending = _JA_NAME_TITLE + "?"
        if key in _JA_SPOKEN_ROLES or key in ("敵", "誰", "何", "月"):
            # A particle alone is weak evidence for common nouns. Require a title or repeated separate labels.
            if len(_get_attestation_tokens(text)[2].get(key, ())) > 1:
                return True
            ending = _JA_NAME_TITLE
    if "-" in label:
        text = _get_text_with_normalized_dashes(text)
    pattern = rf"(?:^|{_JA_NAME_BOUNDARY})({re.escape(label)}{ending})(?=$|{_JA_NAME_BOUNDARY})"
    for match in re.finditer(pattern, text, re.I):
        marked = match[1]
        if _get_dot_speaker_kind(marked) != "role" and (len(marked) == len(label) or _get_untitled_name(marked) == key):
            return True
    return False


def _is_part_of(label, other):
    """A single kanji needs a boundary, a title or a recognizable family and given name."""
    from pass_quality import _has_cased_letter
    if not _has_cased_letter(label):
        key = get_speaker_identity_key(label)
        stem = _get_untitled_name(label)
        if not _is_kanji(stem):
            return key in get_speaker_identity_key(other)
        title = key.removeprefix(stem)
        parts = other.split()
        if len(parts) > 1:
            if any((not title or get_speaker_identity_key(part).endswith(title))
                   and _is_kanji_name_part(stem, _get_untitled_name(part)) for part in parts):
                return True
        elif ((not title or get_speaker_identity_key(other).endswith(title))
              and _is_kanji_name_part(stem, _get_untitled_name(other))):
            return True
    words = _get_name_words(label)
    full_words = _get_name_words(other)
    if " ".join(words).replace("-", " ") == " ".join(full_words).replace("-", " "):
        return True
    # A short form can use the start of the first word, never the shared tail of a compound.
    if (len(words) == 1 and len(words[0]) > 1 and words[0] not in _NAME_START_WORDS
            and full_words and full_words[0].startswith(words[0] + "-")):
        return True
    return any(set(words) <= set(form) for form in _iter_name_forms(other))


def _is_form_of(label, other):
    """True if one label is part of the other: KARL and KARL KELLER."""
    return _is_part_of(label, other) or _is_part_of(other, label)


def _is_first_name_of(label, other):
    """True if ``label`` is the first name in the full name ``other``: ANNA in ANNA KELLER, 太郎 in 田中太郎, ノラ in ノラ・ベルク."""
    from pass_quality import _has_cased_letter
    if not _has_cased_letter(label) and not _FOREIGN_NAME_RE.search(
            unicodedata.normalize("NFC", _get_romanized_name_stem(other) or other)):
        return _is_part_of(label, other) and _get_untitled_name(other).endswith(_get_untitled_name(label))
    words = _get_name_words(label)
    return any(full[:len(words)] == words for full in _iter_name_forms(other))


def _can_be_one_name(label, other):
    """True if one label is part of the other, or both end in the same word: ANNA, ANNA KELLER and FRAU KELLER.

    A vowel sign belongs to its word, so शर्मा and वर्मा are two family names. _get_words has only the last letter of both.
    """
    word, other_word = (_get_name_words(name)[-1:] for name in (label, other))
    return _is_form_of(label, other) or word == other_word


def _is_full_name(label):
    """True for CLARA HART, MR. HART and 田中花子. One word can be the name of two people."""
    from pass_quality import _has_cased_letter
    return len(_get_words(label)) > 1 or not _has_cased_letter(label) and len(label) > 2


def _is_family_name_of_two(label, here, there):
    """True if ``label`` can be the family name of two people: HART, with CLARA HART ``here`` and TOBY or TOBY HART ``there``.

    ANNA, with ANNA KELLER here and ANNCHEN there, is one Anna: relatives share a family name, seldom a first name.
    """
    full = [name for name in here if _is_part_of(label, name)]
    is_first_name = any(_is_first_name_of(label, name) for name in full) and not any(_is_part_of(label, name) for name in there)
    return bool(full and there) and not is_first_name and not any(_is_form_of(one, other) for one in here for other in there)


def _is_name_in_both(key, row, person, text, *, is_refused=False):
    """True if the label ``key`` shows that a reply row is about ``person``. Both are {key: label}, and both have ``key``.

    The short name of a refused row proves less: JOHN, JOHN HART behind COOK and JOHN [DR. COLE] can be two people (#3974).
    """
    here, there = ([label for other, label in labels.items() if other != key and _get_label_kind(label, text) == "name"]
                   for labels in (row, person))
    if (is_refused and there and any(_is_part_of(row[key], label) for label in here)
            and not any(_can_be_one_name(one, other) for one in here for other in there)):
        return False
    return not _is_family_name_of_two(row[key], here, there) and not _is_family_name_of_two(row[key], there, here)


@_cache_by_book_text(maxsize=2)
def _is_noun_capital_book(text):
    """True if the book writes every noun with a capital, as German does. A capital inside a label then proves nothing.

    Of the different words that follow a lowercase word, German books start 23% or more with a capital. English, French,
    Italian, Portuguese, Russian and Spanish books stay below 17%. A text with few words shows no clear difference.
    """
    words = set(_WORD_AFTER_LOWERCASE_RE.findall(text))
    return len(words) >= 300 and sum(word[0].isupper() for word in words) > 0.2 * len(words)


@_cache_by_book_text(maxsize=8192)
def _get_label_style(label, text, *, for_link=False):
    """How the book writes a label: "name" like Anna, "words" like a man in the yard, or None if that is not clear.

    A separate kanji or an attached title can distinguish two names behind one description. Neither alone proves
    that two replies describe the same person.
    """
    from pass_quality import (NAME_ATTESTATION_ATTESTED, NAME_ATTESTATION_UNVERIFIABLE, _has_cased_letter,
                              _is_single_letter_uncased_name, get_name_attestation_verdict)
    key = get_speaker_identity_key(label)
    if key in _get_promotion_refused_pronoun_keys():
        return None
    if not for_link and _has_kanji_name_in_text(label, text):
        return "name"
    if _is_single_letter_uncased_name(label):
        return None
    if not _has_cased_letter(label):    # Without capitals only the count helps. A name comes back, a description seldom.
        style = {NAME_ATTESTATION_ATTESTED: "name", NAME_ATTESTATION_UNVERIFIABLE: "words"}.get(
            get_name_attestation_verdict(label, text, 1))
        # 王様 and お母さん come back as often as a name does, so the count proves nothing for a role with a title.
        if style == "name" and _get_ja_honorific_ending(key) and _get_dot_speaker_kind(key) == "role":
            return "words"
        return style
    text, tokens, index = _get_attestation_tokens(text)
    keys = [key for key in map(get_speaker_identity_key, _ATTESTATION_TOKEN_RE.findall(label)) if key]
    spans = list(_iter_label_occurrences(keys, tokens, index)) if keys else []
    if not for_link and len(keys) == 1:
        # A lowercase suffix in Sato-san says nothing about how the book writes a separate San.
        spans = [(start, end) for start, end in spans if not _get_romanized_name_stem(text[max(0, start - 2):end])]
    if not spans:
        return None
    stem = _get_romanized_name_stem(label)
    if stem and any(_get_romanized_name_stem(text[start:end]) for start, end in spans):
        if _get_romanized_title_key(stem) in _ROMANIZED_ADDRESS:
            return "words"
        if not for_link and (len(_get_name_words(stem)) == 1 or not _has_cased_letter(stem)):
            return "name"
    small = [(start, end) for start, end in spans if text[start].islower()]
    capitals = sum(_is_single_word_attested_by_mid_sentence_capital(text, [span]) for span in spans)
    if capitals > 2 * len(small):
        return "name"
    if not small:       # "A man in the yard", always at the start of a sentence, has no other capital.
        inner = any(text[start + 1:end] != text[start + 1:end].lower() for start, end in spans)
        return "name" if inner or len(keys) < 2 else "words"
    if _is_noun_capital_book(text):     # Baron von Aarfeld: right after another capital word, it is part of a name.
        words = [(text[max(0, start - 40):start].split() or [""])[-1] for start, _ in small]
        plain = sum(not (word.isalpha() and word[0].isupper()) for word in words)
    else:
        plain = sum(text[start:end] == text[start:end].lower() for start, end in small)
    return "words" if len(keys) > 1 and 2 * plain > len(small) + capitals else None


# Words that start a description or a title, even if the book gives them a capital: the Colonel, Your Majesty.
_DESCRIPTION_START_WORDS = frozenset(map(get_speaker_identity_key, (
    "the a an my your his her our their this that "
    "der die das den dem ein eine mein meine dein deine sein seine ihr ihre unser unsere euer eure "
    "le la les l un une mon ma mes ton ta son sa ses notre votre vos leur "
    "el lo los las una mi tu su sus nuestro nuestra vuestro vuestra il gli uno mio mia suo sua nostro nostra vostro vostra "
    "o os as um uma meu minha seu nosso nossa vosso vossa мой моя твой твоя его её их наш наша ваш ваша ваше").split()))

# Small words that start a name: von Aarfeld, d'Artagnan, don Diego, señor Ortega. The word after them has a capital.
_NAME_START_WORDS = frozenset(map(get_speaker_identity_key, (
    "af al av bin d da dal de del della di do dom don doña dos du ibn ter van von zu zur "
    "señor señora señorita monsieur madame mademoiselle signor signora signorina senhor senhora dona "
    "господин госпожа мистер миссис мадам мсье").split()))

# Japanese and Chinese have no capitals, so a label that comes back can be a name or a description. With one of these
# endings, or with の after or before a kanji, it stays unclear: 庭師, 紫の上. At worst the build asks one question more.
# しのぶ and ほのか are names.
_UNCASED_DESCRIPTION_RE = re.compile(
    "的|(?:(?<=.)[男女人者客僧翁婆爷爺汉漢夫兵卫衛官员員师師长長生娘番士医王姫様们們達]|少年|青年|子供|孩子|小子|胖子|瘦子|骗子|女子|男子|"
    "老板|老闆|掌柜|掌櫃|师父|師父|太太|奶奶|妹妹|姐姐|哥哥|弟弟|叔叔|阿姨|姑娘|大夫|警察|刺客|教授|博士|さん|ちゃん|くん|たち|"
    "[あこそど]の(?:ひと|こ|おとこ|おんな|かた|やつ))$")

_UNCASED_POSSESSIVE_RE = re.compile("(?<=[^ぁ-ん])の|の(?=[^ぁ-ん])")


def _is_closed_cast_label(label):
    """True for a group, a plural and the narrator. Such a label is never one person."""
    from three_pass_generate import is_cast_alias_allowed
    return _is_cast_group_or_plural_label(label) or not is_cast_alias_allowed(label, "CHARACTER")


@_cache_by_book_text(maxsize=8192)
def _get_label_kind(label, text):
    """What a build in parts may do with a label: "name", "words", "closed", or None if that is not clear.

    Only a clear name connects two replies. A label that is not clear, such as THE DOCTOR or a rare 庭野, counts as a
    person of its own until a reply or an answer says whose label it is. So a wrong guess here never joins two people.
    """
    from pass_quality import _has_cased_letter
    if _is_closed_cast_label(label):
        return "closed"
    if is_group_mention(label):
        return "words"
    style = _get_label_style(label, text, for_link=True)
    if not _has_cased_letter(label):
        is_unclear = _UNCASED_DESCRIPTION_RE.search(label) or _UNCASED_POSSESSIVE_RE.search(label)
        return "name" if style == "name" and not is_unclear else None
    first, *others = _get_words(label) or [""]
    if style == "words":
        return "words"
    if first in _DESCRIPTION_START_WORDS and (first == "l" or label[1:2] not in ("'", "\u2019")):      # l'Abbé, but O'Brien
        return None
    return "name" if style == "name" or others and first in _NAME_START_WORDS else None


def _is_isolated_description_alias(label, text):
    """True when ``label`` is clearly a description or title, never an unclear personal name."""
    from pass_quality import _has_cased_letter
    kind = _get_label_kind(label, text)
    if kind in ("name", "closed"):
        return False
    if kind == "words":
        return True
    if not _has_cased_letter(label):
        return bool(_UNCASED_DESCRIPTION_RE.search(label) or _UNCASED_POSSESSIVE_RE.search(label))
    words = _get_words(label)       # A book writes the Captain, but Le Blanc. A label with only capitals can be a name.
    return len(words) >= 2 and words[0] in _DESCRIPTION_START_WORDS and (
        words[0] == "l" or label[1:2] not in ("'", "\u2019")) and _get_label_style(label, text) != "name"


_NAME_SURNAME_ARTICLES = frozenset("le la les l el lo los las il o os as".split())
_INITIAL_A_NAME_RE = re.compile(r"^a(?:\.| [^\W\d_](?:\.|['\u2019]|\s|$))")


def _get_provenance_label_kind(label, text):
    """Classify ``label`` against ``text`` for saved cast provenance (#4787).

    Returns ``"name"``, ``"description"``, ``"closed"``, or ``"unclear"``.
    Unlike ``_get_label_kind`` (which stays conservative when joining windows),
    this distinguishes capitalized personal names that start with an article word
    (``AN NGUYEN``, ``A O'BRIEN``, ``A. J. RAFFLES``, ``LE BLANC``) from lowercase,
    article-free, or non-English descriptions (``OLD MAN``, ``EL JARDINERO``,
    ``LE JARDINIER``, ``庭の男``, ``老人``).
    """
    from pass_quality import _has_cased_letter
    from roxy_quote_vocabulary import _UNRESOLVED_SOURCE_HEADS
    from utils import is_generic_speaker
    if _is_closed_cast_label(label):
        return "closed"
    if is_group_mention(label):
        return "description"
    kind = _get_label_kind(label, text)
    if kind == "name":
        return "name"
    if kind == "words":
        return "description"
    if not _has_cased_letter(label):
        key = get_speaker_identity_key(label)
        if (_UNCASED_DESCRIPTION_RE.search(label) or _UNCASED_POSSESSIVE_RE.search(label)
                or _get_dot_speaker_kind(key) in ("role", "job")
                or _ZH_PERSON_NOUN_RE.fullmatch(key)):
            return "description"
        return "unclear"
    if _is_isolated_description_alias(label, text):
        return "description"
    words = _get_words(label)
    if (len(words) >= 2 and words[0] in _DESCRIPTION_START_WORDS
            and (words[0] == "l" or label[1:2] not in ("'", "\u2019"))
            and _get_label_style(label, text) == "name"):
        head = words[-1]
        is_role_head = (
            head in HUMAN_ROLE_NOUNS | _EXTRA_PERSON_NOUNS | _UNRESOLVED_SOURCE_HEADS | _EU_PERSONAL_TITLES
            or is_generic_speaker(head.upper())
        )
        folded = unicodedata.normalize("NFC", label.strip()).casefold()
        if words[0] == "a":
            if folded.startswith("a.") or (not is_role_head and _INITIAL_A_NAME_RE.match(folded)):
                return "name"
            return "description"
        if words[0] == "an":
            if not is_role_head and len(words) <= 3:
                return "name"
            return "description"
        if words[0] in _NAME_SURNAME_ARTICLES and not _is_noun_capital_book(text):
            if not is_role_head and len(words) <= 3:
                return "name"
            return "description"
        return "description"
    return "unclear"


def _is_legacy_unclear_description(label):
    """True when a label without book text or an English article is detectably a description (#4780)."""
    from pass_quality import _has_cased_letter
    from roxy_alias_identity import _DIFFERENT_PERSON_EXTRA_WORDS
    from roxy_quote_vocabulary import _UNRESOLVED_SOURCE_MODS
    from utils import is_generic_speaker
    if is_generic_speaker(label) or is_group_mention(label) or _is_closed_cast_label(label):
        return True
    if not _has_cased_letter(label):
        key = get_speaker_identity_key(label)
        return bool(
            _UNCASED_DESCRIPTION_RE.search(label)
            or _UNCASED_POSSESSIVE_RE.search(label)
            or _get_dot_speaker_kind(key) in ("role", "job")
            or _ZH_PERSON_NOUN_RE.fullmatch(key)
        )
    words = _get_name_words(label)
    if len(words) >= 2 and words[-1] in HUMAN_ROLE_NOUNS | _EXTRA_PERSON_NOUNS:
        mods = _UNRESOLVED_SOURCE_MODS | (_DIFFERENT_PERSON_EXTRA_WORDS - _WOMENS_ADDRESS - {"master", "junior", "senior", "jr", "sr", "ii", "iii"})
        if words[0] in mods:
            return True
    return False


def _get_name_without_title(label, single_names=()):
    """FREDERICK WENTWORTH for CAPTAIN FREDERICK WENTWORTH. A label stays as it is if no title comes off.

    MRS. JOHN DASHWOOD has her husband's name after the title, so hers stays. In ST. JOHN RIVERS, the St. is part of the name.
    """
    from pass_quality import _MARRIED_WOMAN_TITLES, _get_speaker_title_and_words
    titles, words = _get_speaker_title_and_words(label, compare_aliases=True)
    if _DESCRIPTION_START_WORDS.issuperset(titles) or "st" in titles or _MARRIED_WOMAN_TITLES.intersection(titles):
        return label
    plain = " ".join(words)
    # LADY JOHN RUSSELL can have her husband's first name. The alias CATHERINE proves that LADY CATHERINE DE BOURGH has her own.
    if {"lady", "princess"}.intersection(titles) and _get_name_words(plain)[:1] not in single_names:
        return label
    return plain


def _get_personal_titles_and_name(label):
    """({"miss"}, HART) for MISS HART, and ({"senora"}, ORTEGA) for SEÑORA ORTEGA. "The" and "his" are no titles here."""
    from pass_quality import _get_speaker_title_and_words
    raw_words = remove_silent_word_characters(str(label or "")).split()
    titles, words = _get_speaker_title_and_words(label, compare_aliases=True)
    if not words and len(titles) >= 2 and set(titles[:-1]) - _DESCRIPTION_START_WORDS:
        # Surnames that match a known title (MR. KING, MISS KING) keep the surname when preceded by a personal title (#4692).
        titles, words = titles[:-1], raw_words[-1:]
    while len(titles) >= 2 and _are_titles_of_two(set(titles[:-1]) - _DESCRIPTION_START_WORDS, {titles[-1]}):
        # A title-matching middle/surname word (MISS KING HART) never gives one label opposite-gender titles (#4692).
        words = [raw_words[len(titles) - 1], *words]
        titles = titles[:-1]
    while len(words) > 1 and get_speaker_identity_key(words[0]) in _EU_PERSONAL_TITLES:
        titles, words = [*titles, get_speaker_identity_key(words[0])], words[1:]
    return set(titles) - _DESCRIPTION_START_WORDS, " ".join(words)


# The titles in NAME_TITLE_PREFIXES and _EU_PERSONAL_TITLES that only a man or only a woman has. Anybody can be a doctor.
_WOMENS_ADDRESS = frozenset(
    "mrs miss ms madame mme mademoiselle mlle madam frau fraulein fraeulein senora senorita sra srta signora signorina senhora senhorita dona госпожа миссис".split())
_MENS_TITLES = frozenset(
    "mr monsieur herr senor signor senhor don господин мистер sir lord king prince duke count baron father brother".split())
_WOMENS_TITLES = _WOMENS_ADDRESS | frozenset("lady dame queen princess duchess countess baroness mother sister".split())
_FRENCH_WOMENS_TITLES = frozenset("madame mme mademoiselle mlle".split())
_IBERIAN_WOMENS_TITLES = frozenset("senora senorita sra srta senhora senhorita dona".split())


def _strip_french_monsieur_abbrev(label):
    """Return the surname after French ``M.`` (with dot) so English initial ``M.`` stays safe against ``MISS``/``MRS.``."""
    parts = remove_silent_word_characters(str(label or "")).split()
    if len(parts) > 1 and parts[0].casefold() == "m.":
        return " ".join(parts[1:])
    return ""


def _are_titles_of_two(titles, others):
    """True for the titles of MR. HART and LADY HART. MISS and MRS. can be one woman, before and after her wedding.

    SR. is a man only next to a Spanish or Portuguese woman's title. SR. AGNES is SISTER AGNES in English.
    """
    if any("sr" in one and not other.isdisjoint(_IBERIAN_WOMENS_TITLES) for one, other in ((titles, others), (others, titles))):
        return True
    return not (titles.isdisjoint(_MENS_TITLES) or others.isdisjoint(_WOMENS_TITLES)) or not (
        titles.isdisjoint(_WOMENS_TITLES) or others.isdisjoint(_MENS_TITLES))


def _is_titled_name_of(label, other, labels=()):
    """True if ``label`` is a title and a part of the name ``other``: MISS HART for CLARA HART, whose other ``labels`` can say more (#4594).

    MISS HART is not MR. TOBY HART, and not TOBY HART if he is MR. HART too. MRS. HART is somebody else as well. But she can be
    DR. CLARA HART, because a rank or a job goes with any form of address. MRS. TOBY HART has her husband's first name.
    """
    from pass_quality import _MARRIED_WOMAN_TITLES
    titles, name = _get_personal_titles_and_name(label)
    if not titles or not name or "st" in titles:        # ST. CLARE is a surname.
        return False
    others = [other_titles for other_titles, _ in map(_get_personal_titles_and_name, (other, *labels)) if other_titles]
    full = _get_personal_titles_and_name(other)[1]
    return (_is_part_of(name, full)
            and (titles in others or not any(_are_titles_of_two(titles, its) or titles | its <= _WOMENS_ADDRESS for its in others))
            and not (_MARRIED_WOMAN_TITLES & titles and _is_first_name_of(name, full)))


def _are_two_of_a_family(label, other):
    """True for MR. HART and MISS HART, and for MR. TOBY HART and LADY HART. They never are one person (#4594)."""
    titles, name = _get_personal_titles_and_name(label)
    other_titles, other_name = _get_personal_titles_and_name(other)
    if not _are_titles_of_two(titles, other_titles):
        if not titles and other_titles & _FRENCH_WOMENS_TITLES and (m_name := _strip_french_monsieur_abbrev(label)):
            titles, name = {"monsieur"}, m_name
        elif not other_titles and titles & _FRENCH_WOMENS_TITLES and (m_name := _strip_french_monsieur_abbrev(other)):
            other_titles, other_name = {"monsieur"}, m_name
        else:
            return False
    words, other_words = _get_name_words(name), _get_name_words(other_name)
    if not words or not other_words:
        return False
    if words[-1] == other_words[-1] or _is_form_of(name, other_name):
        return True
    # Compare a trailing compound with the same surname written as several words.
    for last, rest in ((words[-1], other_words), (other_words[-1], words)):
        key = last.replace("-", "")
        suffix = ""
        for word in reversed(rest):
            suffix = word.replace("-", "") + suffix
            if suffix == key:
                return True
            if len(suffix) >= len(key):
                break
    return False


def _is_first_name_and_surname(label, text):
    """True for JOHN DASHWOOD if the book writes John Dashwood, and for HENRY VAN DER LUYDEN.

    VAN DER LUYDEN and ST. CLARE are surnames. Queen of Hearts and Charles the butler have a small word that no name has.
    MRS. KNIGHTLEY and LADY JOHN RUSSELL kept the title, so they have no first name of their own.
    """
    from pass_quality import _get_speaker_title_and_words

    def is_spelled_as_name(words):
        """A name can have a small "van" in it, and any small word right after that: van der, de la, van 't."""
        keys = ["", *map(get_speaker_identity_key, words)]
        return all(not word[0].islower() or {before, key} & _NAME_START_WORDS for word, before, key in zip(words, keys[:-1], keys[1:], strict=True))

    first, *others = _get_name_words(label) or ("",)
    if not others or first in _NAME_START_WORDS | _DESCRIPTION_START_WORDS or _get_speaker_title_and_words(label, compare_aliases=True)[0]:
        return False
    # Capitals can hide the small words of CAPTAIN OF THE GUARD and CHARLES THE OLD BUTLER. "The" can be a name: Nguyen The Pham.
    if "of" in (first, *others) or others[0] == "the" and others[-1] in HUMAN_ROLE_NOUNS | _EXTRA_PERSON_NOUNS:
        return False
    cleaned, tokens, index = _get_attestation_tokens(text)
    keys = _get_words(label)
    anchor = min(range(len(keys)), key=lambda offset: len(index.get(keys[offset], ())))
    caps = mixed = False
    for start, end in _iter_label_occurrences(keys, tokens, index, anchor=anchor):
        span = cleaned[start:end]
        if span.isupper():
            caps = True
        else:
            mixed = True
            if is_spelled_as_name(_ATTESTATION_TOKEN_RE.findall(span)):
                return True
    return caps and not mixed


def get_cast_with_full_names(cast, dropped, text, *, isolated=()):
    """The finished cast with the full name of each person, where only one person can have it (#4610).

    CHARLES [CHARLES MUSGROVE] next to CHARLES HAYTER becomes CHARLES MUSGROVE [CHARLES], and MR. JOHN DASHWOOD gets the alias
    JOHN DASHWOOD. Nobody loses a label, and no two rows become one. ``dropped`` has the labels that the build refused.
    ``isolated`` has rows that the build adds after this step, so their names are taken too.
    """
    plain_names = []
    owners, first_names, claimants = collections.Counter(), collections.Counter(), {}
    for item in (*cast, *isolated):
        labels = (item["name"], *item["aliases"])
        single_names = {words for label in labels if len(words := _get_name_words(label)) == 1}
        names = {label: _get_name_without_title(label, single_names) for label in labels}
        plain_names.append(names)
        # MR. ED WOOD and M. REDWOOD share a key. Reserve the original and plain keys.
        owners.update({get_speaker_identity_key(label) for label in (*names, *names.values())})
        first_names.update({word for label in names.values() for word in _get_name_words(label)[:1]})
    for alias, owner, _ in dropped:
        for label in (alias, _get_name_without_title(alias)):
            claimants.setdefault(get_speaker_identity_key(label), set()).add(get_speaker_identity_key(owner))
    result = []
    for item, names in zip(cast, plain_names[:len(cast)], strict=True):
        name, aliases, plain = item["name"], item["aliases"], names[item["name"]]
        words, own, key = _get_name_words(name), {*map(get_speaker_identity_key, names)}, get_speaker_identity_key(plain)
        if len(words) == 1 and first_names[words[0]] > 1:
            # EDWARD REED is another full name of CHARLES. COUSIN CHARLES is none.
            full = {get_speaker_identity_key(other): other for other in names.values()
                    if words[0] not in _get_name_words(other)[1:] and _is_first_name_and_surname(other, text)}
            if len(full) == 1:
                lead_key, lead = next(iter(full.items()))
                lead = next((alias for alias in aliases if get_speaker_identity_key(alias) == lead_key), lead)
                kept = [name, *(alias for alias in aliases if alias != lead)]
                if (_get_name_words(lead)[:1] == words and owners[lead_key] == 1
                        and own.issuperset(claimants.get(lead_key, ()))
                        and all(_is_build_alias_allowed(alias, lead) for alias in kept)):
                    name, aliases = lead, kept
        elif (key not in own and owners[key] == 1 and own.issuperset(claimants.get(key, ()))
                and _is_build_alias_allowed(plain, name) and _is_first_name_and_surname(plain, text)):
            aliases = [*aliases, plain]
        result.append({**item, "name": name, "aliases": aliases})
    return result


def _get_given_name(label, single_names=()):
    """ROBERT for ROBERT LEBRUN and THADDEUS for MR. THADDEUS SHOLTO, or "" if the label has no given name before a family name.

    There is no book here to look the name up. So OLD SALLY, ANOTHER ENEMY, ADMIRAL CROFT, FRAU KELLER, KNAVE OF HEARTS and
    J. HART give none.
    """
    from lara_auto_utterances import _AUTO_SPEAKER_NOUNS
    from roxy_alias_identity import _DIFFERENT_PERSON_EXTRA_WORDS
    from roxy_quote_vocabulary import _NON_PERSON_NAME_WORDS, _UNRESOLVED_SOURCE_HEADS, _UNRESOLVED_SOURCE_MODS
    plain = _get_name_without_title(label, single_names)
    first, *others = _get_name_words(plain) or ("",)
    name = (plain.split() or [""])[0]
    roles = _AUTO_SPEAKER_NOUNS | _EXTRA_PERSON_NOUNS
    no_names = (_NAME_START_WORDS | _DESCRIPTION_START_WORDS | _DIFFERENT_PERSON_EXTRA_WORDS
                | _GROUP_UNIT_ORDINALS | _NON_PERSON_NAME_WORDS | _UNRESOLVED_SOURCE_HEADS | _UNRESOLVED_SOURCE_MODS
                | {"male", "female"})
    if (not others or min(len(first), len(others[-1])) < 2 or _get_name_words(name) != (first,) or name.endswith((".", ","))
            or _get_personal_titles_and_name(plain)[0] or "of" in others or not roles.isdisjoint((first, others[-1]))
            or first in no_names):
        return ""
    return name


def _get_cue_keys_in_row(labels, candidates, max_length):
    """Spot Anne-Marie, Anne Marie and Annemarie with the alias lookup's key."""
    keys = set()
    for words in labels:
        parts = [part for word in words for part in word.split("-")]
        for start in range(len(parts)):
            key = ""
            for index in range(start, len(parts)):
                key += parts[index]
                if len(key) > max_length:
                    break
                if key in candidates:
                    keys.add(key)
    return keys


def get_family_cues(groups):
    """The extra labels that tell the people of one family apart, as a list for each group of cast labels (#4626).

    Next to MADAME LEBRUN, ROBERT LEBRUN gets ROBERT. Next to BARTHOLOMEW SHOLTO, MR. THADDEUS SHOLTO gets THADDEUS and MR. THADDEUS.
    A word that another row has too tells nobody apart. A title with the family name is no cue either: both brothers can be MR. SHOLTO.
    """
    words = [[_get_name_words(label) for label in labels] for labels in groups]
    families = collections.Counter(last for own in words for last in {label[-1] for label in own if len(label) > 1})
    given_names = []
    for labels, own in zip(groups, words, strict=True):
        single_names = {label for label in own if len(label) == 1}
        given_names.append([_get_given_name(label, single_names) for label in labels])
    candidates = {get_speaker_identity_key(name) for row in given_names for name in row if name}
    max_length = max(map(len, candidates), default=0)
    rows_with = collections.Counter(key for own in words for key in _get_cue_keys_in_row(own, candidates, max_length))
    taken, result = {get_speaker_identity_key(label) for labels in groups for label in labels}, []
    for labels, own, names in zip(groups, words, given_names, strict=True):
        cues = {}
        for label, its_words, name in zip(labels, own, names, strict=True):
            if name and families[its_words[-1]] > 1 and rows_with[get_speaker_identity_key(name)] == 1:
                titled = label.split()[:label.split().index(name) + 1]
                cues.update({get_speaker_identity_key(cue): cue for cue in (name, " ".join(titled))})
        given = {_get_name_words(cue)[-1] for cue in cues.values()}
        result.append([cue for key, cue in cues.items() if key not in taken and _is_build_alias_allowed(cue, labels[0])]
                      if len(given) == 1 else [])        # EDWARD REED [CHARLES REED] has two given names.
    return result

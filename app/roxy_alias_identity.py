"""Alias resolution and source name-attestation identity helpers."""

import re
import unicodedata
from lazy_regex import lazy_compile
from silent_word_characters import remove_silent_word_characters

from roxy_quote_vocabulary import (
    NAME_ATTESTATION_UNATTESTED,
    NAME_TITLE_PREFIXES,
    _ALIAS_TITLES,
    _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS,
    _CONTINUATION_TAG_PRONOUNS,
    _MARRIED_WOMAN_TITLES,
    _NON_PERSON_NAME_WORDS,
    _NUMBER_WORDS,
    _QUOTE_CHARS,
    _REPORTING_VERBS,
    _SENTENCE_END,
    _SENTENCE_OPENING_WORDS,
    _SILENT_IN_WORD,
    _SOURCE_TAG_VERBS,
    _TAG_ADVERB,
    _TAG_ALIAS_TITLE,
    _TAG_DOTTED_TITLE,
)


# The roster line shows each character as "EMMA (also: EMMA WOODHOUSE, MISS
# WOODHOUSE)" (attribution_prompt_variants.roster_line). Rule 6 of that prompt
# says answer with the main form; a model that copies the whole entry instead
# hands back a string the prose never contains, is_attested_name rejects it,
# the batch burns its retries and the line ships as UNKNOWN. Measured
# 2026-09-20: the A3B IQ3_XXS adapter did it on 79 of 663 PDNC rows (12%),
# IQ1_M on 52. The head is a name WE wrote, so undoing the echo is exact.
_ROSTER_ALIAS_ECHO = lazy_compile(r"^(.*\S)\s*\(also:.*\)\s*$", re.DOTALL)


def strip_roster_alias_echo(speaker):
    """The speaker with a copied "(also: ...)" roster tail removed; unchanged
    otherwise. Pure: returns a new string, never rewrites the entry."""
    if not isinstance(speaker, str):
        return speaker
    match = _ROSTER_ALIAS_ECHO.match(speaker)
    return match.group(1) if match else speaker


MIN_NAME_ATTESTATIONS = 2
# Short sources may legitimately write a real name once; they must still
# supply that occurrence rather than admitting every proposed name.
MIN_SOURCE_FOR_ATTESTATION = 5000
NAME_ATTESTATION_ATTESTED = "attested"
NAME_ATTESTATION_UNVERIFIABLE = "unverifiable"
# Measured on public-domain Japanese (Aozora: Kokoro, Ningen Shikkaku, Rashomon)
# and Apache-2.0 Chinese (WP reconstructed): T=3 keeps 93.9% ZH / 96.2% JA
# (>=2-char) cast while cutting random 3-char substring hits 1.8x-3.8x vs T=2
# (Kokoro 28.4->15.7%, 1.81x; Ningen 23.9->12.1%, 1.97x; WP full 19.3->8.7%,
# 2.22x; WP 15k 7.6->2.0%, 3.8x; Rashomon 16.3->6.2%, 2.63x).
#
# Uncased names use max(T, min_attestations) at every source length: unlike
# cased names they do not drop to 1 on a short (< MIN_SOURCE_FOR_ATTESTATION)
# source, because one literal occurrence in an unspaced script cannot be told
# from any substring. Consequence: in a short CJK chapter a real name written
# once or twice is "unverifiable" - the output gate accepts it (no retry), but
# the roster never receives it, so a short book whose whole cast is mentioned
# only once or twice keeps an empty roster (same roster outcome as main, which
# admitted no uncased name at all).
UNCASED_MIN_NAME_ATTESTATIONS = 3
_UNSPACED_SCRIPT_RE = lazy_compile(
    r"[\u3005\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    r"\uf900-\ufaff\uff65-\uff9f\U00020000-\U0002ffff"
    r"\u0e00-\u0e7f\u0e80-\u0eff\u1000-\u109f\u1780-\u17ff]"
)
_ARABIC_CHAR_RE = lazy_compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
_HEBREW_CHAR_RE = lazy_compile(r"[\u0590-\u05ff]")
_HANGUL_CHAR_RE = lazy_compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")
# Unvocalized proclitic prefixes: Arabic (wa/fa + bi/li/ka) and Hebrew (ve/she + be/le/ke/me/ha).
_ARABIC_PREFIX_RE = lazy_compile(r"(?:[وف]?[بلك]|[وف])$")
_HEBREW_PREFIX_RE = lazy_compile(r"(?:[וש]?[בלכמה]|[וש])$")
# Korean honorifics and postpositional particles attached without a space.
_KOREAN_SUFFIX_RE = lazy_compile(
    r"(?:씨|님|군|양)?"
    r"(?:(?:이시다|이셨다|이셔서|이시며|이시고|이시라|이신|이시|인)|"
    r"(?:께서|에게서|에게|한테서|한테|으로부터|로부터|으로|부터|까지|보다|처럼|하고|이랑|마저|조차|라고|이라|라서|여서|이다|였다|[이가은는을를의에도만로와과랑야아께])?"
    r"[은는도만]?)"
)
# A consonant-final given name can insert 이 before a particle.
# Keep this distinct from the subject particle 이 and the honorifics above.
_KOREAN_EPENTHETIC_SUFFIX_RE = lazy_compile(
    r"이(?:께서|에게서|에게|한테서|한테|로부터|부터|까지|보다|처럼|하고|마저|조차|라고|라서|여서|였다|[가를의에로와랑야께])[은는도만]?"
)
# Prediction words the tag does not carry that name a DIFFERENT person from the
# tag's plain name, so the prefix/suffix identity join must refuse them
# (#2388 gate 5, variant V6):
#   - generational words: junior/jr, senior/sr, ii/iii, elder, minor, young,
#     old, little distinguish a son, an elder or a child from the bare name
#     ("John Vale Junior" is not the father "John Vale"); "master" belongs here
#     too because it names a boy rather than the man;
#   - foreign address titles: frau, madame, mme, señora/senora, signora,
#     doña/dona, mademoiselle/mlle, fräulein/fraulein name a woman the tag's
#     plain name does not identify. Some mark a wife (frau, madame, mme,
#     señora, signora), doña is a respectful title of address, and
#     mademoiselle/fräulein name an unmarried woman; in every case the title is
#     not on the tag. Pre-#2388 refused any longer prediction whose extra word
#     the tag lacked, which is the parity this list restores, and it costs 0
#     measured PDNC rows. A bare tag resolves to the full roster label first,
#     so the common "MLLE ANNE" against "said Anne." shape is saved before
#     this check.
# Accented and unaccented spellings are both listed. The extra words reach
# this set as identity keys, and #2378's accent fold keys doña/dona (also
# fräulein/fraulein and señora/senora) to the plain spelling, so the accented
# entries are redundant here (they no longer name a distinct key) but kept.
# An extra title that only qualifies the SAME person is deliberately absent:
# "MARQIS DE GRIERS" against a "De Griers" tag is measured and must keep
# joining. Keys are compared through _get_title_key (casefold, trailing ".").
_DIFFERENT_PERSON_EXTRA_WORDS = frozenset({
    "junior", "senior", "young", "old", "little",
    "jr", "sr", "ii", "iii", "elder", "minor", "master",
    "frau", "madame", "mme", "señora", "senora", "signora",
    "doña", "dona", "mademoiselle", "mlle", "fräulein", "fraulein",
})
_INTERJECTION_NAME = lazy_compile(r"(?:a+h+|o+h+|u+h+|h+m+|h+a+|w+o+w+)", re.IGNORECASE)


def is_weak_sentence_name(name):
    """Whether sentence-position capitals are ambiguous for this label."""
    words = re.findall(r"[^\W\d_]+|\d+", name.casefold())
    return (not words or
            (len(words) == 1 and
             (words[0] in _SENTENCE_OPENING_WORDS or
              bool(_INTERJECTION_NAME.fullmatch(words[0])))) or
            all(word in _NUMBER_WORDS or word.isdigit() for word in words))


def is_name_context(match, source_text):
    """Distinguish forced capitals from name use for an ambiguous label."""
    prefix = source_text[max(0, match.start() - 120):match.start()].rstrip(' \t\r')
    suffix = source_text[match.end():match.end() + 120]
    # Both 'Still said' and 'said Still' identify a reporting subject, including
    # a name at the start of a paragraph or after a closing dialogue quote.
    if (re.match(rf"\s+(?:[\w’'-]+ly\s+)?{_REPORTING_VERBS}\b", suffix,
                 re.IGNORECASE) or
            re.search(rf"\b{_REPORTING_VERBS}\s*$", prefix, re.IGNORECASE)):
        return True
    return bool(prefix and prefix[-1] not in _SENTENCE_END | _QUOTE_CHARS | {"\n"})


def get_name_attestation_threshold(source_text, min_attestations=MIN_NAME_ATTESTATIONS):
    """Retain the long-source gate while requiring evidence in short sources."""
    return 1 if len(source_text) < MIN_SOURCE_FOR_ATTESTATION else min_attestations


def _is_word_char(ch):
    return ch.isalnum() or ch == "_" or unicodedata.category(ch) in ("Mn", "Mc")


def _has_cased_letter(text):
    return any(unicodedata.category(ch) in ("Lu", "Ll", "Lt") for ch in text)


def _is_uncased_letter_name(text):
    return (any(unicodedata.category(ch).startswith("L") for ch in text)
            and not _has_cased_letter(text))


def _is_single_letter_uncased_name(text):
    """One letter (combining marks ignored), all uncased: 的, 他, 민, ر."""
    return (_is_uncased_letter_name(text)
            and sum(1 for ch in text
                    if unicodedata.category(ch).startswith("L")) == 1)


def _count_uncased_occurrences(name, source_text, *, flexible_whitespace=False):
    """Count occurrences of an uncased name with the script heuristics.

    Narrator admission sets flexible_whitespace to accept any nonempty
    whitespace run between parts. Roster and Pass 2 keep literal spacing.

    KNOWN RESIDUALS, pinned by tests.test_unattested_speakers so that changing
    these heuristics is deliberate:
      - A spaced-script word that begins with a proclitic and CONTAINS a
        candidate name counts as an occurrence: Arabic "مال" in "كمال",
        "تاب" in "كتاب"; Hebrew "בן" in "לבן" (white), "בד" in "כבד" (heavy).
      - The proclitic lookback is two characters, so a three-character chain
        misses a real prefix: "كتاب" in "بالكتاب" (bi-al-...) and "أحمد" in
        "بفأحمد" count 0.
      - The Korean suffix alternation covers common honorifics and particles,
        not every agglutinated ending: "민수" in "민수만의" and "민수라는"
        counts 0.
      - Vocalized Arabic/Hebrew (harakat/niqqud) is not normalised, so those
        spellings count 0.
    """
    pattern = (r"\s+".join(map(re.escape, name.split())) if flexible_whitespace
               else re.escape(name))
    matches = re.finditer(pattern, source_text)
    if _UNSPACED_SCRIPT_RE.search(name):
        return sum(1 for _ in matches)
    arabic = bool(_ARABIC_CHAR_RE.match(name))
    hebrew = bool(_HEBREW_CHAR_RE.match(name))
    hangul = bool(_HANGUL_CHAR_RE.search(name))
    # A single syllable plus 이 can be an ordinary noun such as 길이.
    batchim = bool(len(name) >= 2 and "가" <= name[-2] <= "힣" and "가" <= name[-1] <= "힣"
                   and (ord(name[-1]) - ord("가")) % 28)
    count = 0
    for found in matches:
        start, end = found.start(), found.end()
        if start > 0 and _is_word_char(source_text[start - 1]):
            prefix_re = _ARABIC_PREFIX_RE if arabic else (_HEBREW_PREFIX_RE if hebrew else None)
            prefix = prefix_re.search(source_text[max(0, start - 2):start]) if prefix_re else None
            prefix_start = start - len(prefix.group()) if prefix else -1
            if not prefix or (prefix_start > 0 and _is_word_char(source_text[prefix_start - 1])):
                continue
        if end < len(source_text) and _is_word_char(source_text[end]):
            if not hangul:
                continue
            tail = (batchim and _KOREAN_EPENTHETIC_SUFFIX_RE.match(source_text, end)
                    or _KOREAN_SUFFIX_RE.match(source_text, end))
            tail_end = tail.end() if tail else end
            if tail_end == end or (tail_end < len(source_text) and _is_word_char(source_text[tail_end])):
                continue
        count += 1
    return count


def get_uncased_name_attestation_verdict(name, source_text, min_attestations,
                                         *, flexible_whitespace=False):
    """Assess normalized uncased names, or return None for other names.

    Narrator admission allows runs of whitespace between name parts to match.
    This leaves the roster and Pass 2 matchers on literal spacing.
    """
    if not _is_uncased_letter_name(name):
        return None
    count = _count_uncased_occurrences(
        name, source_text, flexible_whitespace=flexible_whitespace)
    if not count:
        return NAME_ATTESTATION_UNATTESTED
    if _is_single_letter_uncased_name(name):
        return NAME_ATTESTATION_UNVERIFIABLE
    threshold = max(UNCASED_MIN_NAME_ATTESTATIONS, min_attestations)
    return (NAME_ATTESTATION_ATTESTED if count >= threshold
            else NAME_ATTESTATION_UNVERIFIABLE)


# Nominative ending -> independent inflections and forms needing corroboration.
# Александра, Александру and Александре can all refer to Александра.
# Keep the direct Мария -> Марию match for -ия names (#3072).
_RUSSIAN_CASE_ENDINGS = {
    "ия": (("ии", "ию", "ией", "иею"), ()),
    "ий": (("ием",), ("ия", "ии", "ию")),
    "а": (("ы", "ой", "ою"), ("и", "у", "е")),
    "я": (("и", "е", "ю", "ей", "ею", "ёй", "ёю"), ()),
    "й": (("ем",), ("я", "ю", "е")),
    "ь": (("ем", "ью"), ("я", "ю", "е", "и")),
    "": (("ом",), ("а", "у", "е")),
}


def _get_name_attestation_pattern(name):
    """Match whole forms in the original text so case and offsets survive."""
    if re.fullmatch("[а-яё]{3,}", name, re.IGNORECASE):
        lower = name.lower()
        ending = lower[-2:] if lower.endswith(("ия", "ий")) else lower[-1]
        if ending in "бвгджзклмнпрстфхцчшщ":
            ending = ""
        if ending in _RUSSIAN_CASE_ENDINGS:
            stem = lower.removesuffix(ending)
            cases, shared = _RUSSIAN_CASE_ENDINGS[ending]
            forms = [ending, "(?P<inflected>" + "|".join(cases) + ")"]
            if shared:
                forms.append("(?P<shared>" + "|".join(shared) + ")")
            return stem + "(?:" + "|".join(forms) + ")"
    # re.IGNORECASE cannot expand a single sharp s to two letters.
    return re.sub("ss|ß", "(?:ss|ß)", re.escape(name), flags=re.IGNORECASE)


def get_name_attestation_verdict(name, source_text, min_attestations=MIN_NAME_ATTESTATIONS):
    """Three-way attestation verdict: ``attested``, ``unattested``, or ``unverifiable``.

    Names containing any cased letter (including Latin+CJK mixed names) or no
    letters at all keep the capital-ratio rule and return only ``attested`` or
    ``unattested``. Names whose letters are all uncased (Japanese, Chinese,
    Korean, Arabic, Hebrew, Devanagari, ...) cannot be judged by case: 0 exact
    occurrences is ``unattested`` (rejected), >= threshold is ``attested``
    (accepted and roster-eligible), and in between is ``unverifiable`` (not
    rejected as invented by the output gate, not admitted to the roster).

    A one-letter uncased name is NEVER ``attested`` by occurrence count: it is
    ``unattested`` at 0 and ``unverifiable`` above that. Any plausible character
    recurs far past the threshold in a real book (79.9% of the distinct Han
    characters in a full Chinese novel reach 3, and 的/他 reached 196/113), so
    counting cannot separate a real one-character name from a particle. The
    output gate accepts ``unverifiable`` and the roster refuses it; a supplied
    cast bypasses both gates at the caller (``known_names`` / roster seed), so a
    cast one-character name still ships.

    The single implementation for both gates (output validation and roster
    admission) and for ``is_attested_name``.
    """
    if not source_text or not name:
        return NAME_ATTESTATION_ATTESTED
    # A soft hyphen or word joiner is invisible inside a word (#2316): the
    # model's "SONYA" and the book's "Son<SHY>ya" are the same attestation, and
    # a name that came back from the model carrying one is the same name.
    name = remove_silent_word_characters(name)
    source_text = remove_silent_word_characters(source_text)
    if not name:
        # A non-empty name made only of invisible characters cannot be attested
        # (#2316). Without this it skipped every check and could be stored as a
        # SPOKEN speaker that folded to "". An actually empty name stays a no-op.
        return NAME_ATTESTATION_UNATTESTED
    uncased_verdict = get_uncased_name_attestation_verdict(
        name, source_text, min_attestations)
    if uncased_verdict is not None:
        return uncased_verdict
    # Reporting verbs after a pronoun ("He said") are not personal-name
    # evidence. Explicit cast names are handled by the caller before this gate.
    if name.casefold().strip(".?!…") in _NON_PERSON_NAME_WORDS:
        return NAME_ATTESTATION_UNATTESTED
    min_attestations = get_name_attestation_threshold(source_text, min_attestations)
    # Match case-insensitively and judge by the first letter, because str.title()
    # capitalises after every non-letter: "BRI-CHAN".title() is "Bri-Chan" but
    # the book writes "Bri-chan". That spelling mismatch rejected three real
    # seriesb03 characters - Bri-chan (55 mentions), Zodiac-kun, Barbara-sensei -
    # as inventions, which is every honorific-suffixed name in a translated work.
    occurrences = list(re.finditer(r"(?<!\w)" + _get_name_attestation_pattern(name) + r"(?!\w)",
                                   source_text, re.IGNORECASE))
    # Inflections add positive evidence only. Lowercase uses of the literal
    # name still count against it. Shared forms need another capitalized form.
    capitalized = lowercase = shared = 0
    for found in occurrences:
        if found.group()[:1].isupper():
            capitalized += 1
            if found.lastgroup == "shared":
                shared += 1
        elif found.lastgroup is None:
            lowercase += 1
    if shared and shared == capitalized:
        return NAME_ATTESTATION_UNATTESTED
    if is_weak_sentence_name(name):
        capitalized = sum(1 for found in occurrences
                          if found.group()[:1].isupper() and
                          is_name_context(found, source_text))
        # Do not let the full-name fallback turn a countdown into a person.
        return (NAME_ATTESTATION_ATTESTED
                if capitalized >= min_attestations and capitalized > lowercase * 2
                else NAME_ATTESTATION_UNATTESTED)
    if capitalized >= min_attestations and capitalized > lowercase * 2:
        return NAME_ATTESTATION_ATTESTED
    # A full name the book writes once - "Orrin Talvert" at his introduction,
    # "Orrin" on every later page - is that character, not an invention (#622:
    # ORRIN TALVERT was rejected while ORRIN passed). The full form must be in
    # the text and the first personal component must clear the gate on its own;
    # a shared title or role cannot supply that evidence. An invented
    # pairing of a real first name (ORRIN MARLOW) or a common word (FUTURE ME)
    # still fails.
    words = name.split()
    if len(words) > 1 and capitalized >= 1:
        # One title-stripping helper (Rule 15), shared with the tag checks.
        words = _get_speaker_title_and_words(name)[1]
        if words and _has_cased_letter(words[0]):
            return get_name_attestation_verdict(words[0], source_text, min_attestations)
    return NAME_ATTESTATION_UNATTESTED


def is_attested_name(name, source_text, min_attestations=MIN_NAME_ATTESTATIONS):
    """Whether a speaker name is written as a name in the source."""
    return (get_name_attestation_verdict(name, source_text, min_attestations)
            == NAME_ATTESTATION_ATTESTED)


def _build_combining_mark_class():
    """Return a regex character-class body for Unicode combining marks (Mn/Mc/Me) (#3417)."""
    ranges = []
    start = end = None
    for lo, hi in ((0x0300, 0x20000), (0xE0100, 0xE01F0)):
        for cp in range(lo, hi):
            if unicodedata.category(chr(cp)) in ("Mn", "Mc", "Me"):
                if start is None:
                    start = end = cp
                elif cp == end + 1:
                    end = cp
                else:
                    ranges.append((start, end))
                    start = end = cp
    if start is not None:
        ranges.append((start, end))
    return "".join(chr(a) if a == b else f"{chr(a)}-{chr(b)}" for a, b in ranges)
_COMBINING_MARK_CHARS = _build_combining_mark_class()
_TAG_WORD = r"[^\W\d_][\w’'" + _SILENT_IN_WORD + _COMBINING_MARK_CHARS + r"-]*"
_DOTTED_TITLE_START = lazy_compile(rf"^(?:{_TAG_DOTTED_TITLE}|{_TAG_ALIAS_TITLE})[ \t]", re.IGNORECASE)
# A name is never a bare known dotted title. When the words after "Mr. Vale"
# do not complete a tag ("says Mr. Vale with the air of a man,"), the matcher
# used to back off to the bare title and read "Mr" as the whole name, with
# the title's period as the tag's full stop. A period after any other word
# ("says Kit. Vale left.") still ends the sentence. A later word may still
# end at a title's period: "Mr. and Mrs" names two people, does not resolve,
# and so keeps the quotation's own-tag abstention.
# After a title, St. belongs to the name. Do not stop at "Mr. St".
_TAG_ST_NAME = (rf"(?:{_TAG_DOTTED_TITLE}|{'|'.join(sorted(_ALIAS_TITLES))})[ \t]+"
                rf"{_TAG_ALIAS_TITLE}[ \t]+{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,2}}?")
# Read through the initials before trying the shorter "Mrs. J".
_TAG_INITIALS = rf"(?:{_TAG_DOTTED_TITLE}|missus)[ \t]+(?:(?-i:[A-Z])\.[ \t]+)+{_TAG_WORD}"
_TAG_NAME = (rf"(?:{_TAG_ST_NAME}|{_TAG_INITIALS}|(?:{_TAG_DOTTED_TITLE}[ \t]+)?(?!{_TAG_DOTTED_TITLE}[ \t])"
             rf"{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,3}}?)")


def _get_title_key(word, *, compare_aliases=False):
    """One title-token normalizer, shared by tag-name rejection and stripping."""
    key = word.casefold().rstrip(".")
    return _ALIAS_TITLES.get(key, key) if compare_aliases else key


def _is_valid_tag_name(value):
    return bool(
        value
        and value.casefold() not in _NON_PERSON_NAME_WORDS
        and _get_title_key(value) not in NAME_TITLE_PREFIXES
        and not any(word.casefold().endswith(("'s", "’s", "'", "’"))
                    for word in value.split())
        and all(word[:1].isupper() for word in value.split())
    )


def _resolve_alias_canonical(name, aliases, alias_index=None, known_names=(), *, tag_titles=()):
    """Follow speaker_aliases with the shared main-key-first resolution order.

    Every hop asks the one ordered index (`get_alias_resolution_index`) over the
    registry's sources AND targets plus every `known_names` label (cast
    canonicals and aliases, roster labels). Main's pre-#2378 key answers first;
    the folded key is a fallback only, so a name main's key finds anywhere in
    that set stops there (#2464 r6 B1/B2). A legacy chain main resolved to its
    last target (`{"JOSE": "JOSÉ", "JOSÉ": "BOB"}`) therefore still ends at
    `BOB`, while `{"JOSÉ": "ANNA"}` no longer pulls the cast canonical `JOSE`
    into `ANNA`. Cycle detection is main's: a main key that comes round again
    stops the walk, so the helper answers exactly as main even on a
    graph-refused registry (#2464 rev5 N3). For a title-stripped lookup,
    stop with no match if any alias hop contradicts the source title.
    """
    if not aliases or not name:
        return name
    from speaker_identity import (get_alias_resolution_index,
                                  get_main_speaker_identity_key)
    index = (get_alias_resolution_index(aliases, known_names)
             if alias_index is None else alias_index)
    current, seen = name, set()
    while current:
        key = get_main_speaker_identity_key(current)
        if not key or key in seen:
            break
        seen.add(key)
        matched = index.get_next_source(current)
        if matched is None:
            break
        current = aliases[matched]
        if tag_titles:
            titles, _ = _get_speaker_title_and_words(current, compare_aliases=True)
            if titles and titles != tag_titles:
                return None
    return current


def _get_speaker_title_and_words(label, *, compare_aliases=False):
    """Split a label into its leading titles and the remaining words."""
    words = remove_silent_word_characters(str(label or "")).split()
    titles = []
    while words:
        title = _get_title_key(words[0], compare_aliases=compare_aliases)
        if titles and title == "st":
            break
        if title not in NAME_TITLE_PREFIXES and not (compare_aliases and title == "st"):
            break
        titles.append(title)
        words = words[1:]
    return titles, words


def _is_dotted_title_name(name):
    """True when a source tag name starts with a period-terminated title."""
    return bool(_DOTTED_TITLE_START.match(name or ""))


def _uses_title_lookup(name):
    """A dotted title and its spelled-out form need the same roster evidence."""
    words = name.split(None, 1)
    return _is_dotted_title_name(name) or (len(words) == 2 and words[0].casefold() in _ALIAS_TITLES)


def _get_st_surname_words(titles, words):
    """Return the name after St. or Saint, alone or following another title."""
    if titles == ["st"]:
        return words
    if (titles and "st" not in titles and len(words) > 1
            and _get_title_key(words[0], compare_aliases=True) == "st"):
        return words[1:]
    return []


def _resolve_dotted_tag_speaker(name, labels, folded_titled_candidates, aliases, alias_index):
    """Resolve a dotted or spelled-out title after checking its exact form.

    With the title removed, prefer the same spelling before trying the accent
    fold. A compatible folded titled match outranks a folded bare match.
    The tag's title must agree with any title on the canonical alias target.
    Title-stripped matches also check the original label's title and require
    the whole personal name. Source attestation alone cannot establish a
    dotted title (``Mr. Then``).
    """
    from speaker_identity import (get_main_speaker_identity_key,
                                  get_speaker_identity_key)
    titles, words = _get_speaker_title_and_words(name, compare_aliases=True)
    if not titles or not words:
        return None
    personal_name = " ".join(words)
    personal_key = get_main_speaker_identity_key(personal_name)
    if not personal_key:
        return None
    folded_key = get_speaker_identity_key(personal_name)
    surname = get_main_speaker_identity_key(" ".join(_get_st_surname_words(titles, words)))
    exact_matches, folded_matches = set(), set()
    for label in labels:
        label_titles, label_words = _get_speaker_title_and_words(label, compare_aliases=True)
        label_name = " ".join(label_words)
        if get_main_speaker_identity_key(label_name) == personal_key:
            matches = exact_matches
        elif (surname and titles == label_titles
              and surname == get_main_speaker_identity_key(" ".join(
                  _get_st_surname_words(label_titles, label_words)))):
            # Only a matching outer title licenses the other spelling.
            matches = exact_matches
        elif get_speaker_identity_key(label_name) == folded_key:
            matches = folded_matches
        else:
            continue
        canonical = _resolve_alias_canonical(label, aliases, alias_index, tag_titles=titles)
        if canonical is None:
            continue
        canonical_titles, canonical_words = _get_speaker_title_and_words(canonical, compare_aliases=True)
        # St. alone can be an abbreviation. Require a titled identity
        # before using a bare alias across its period (#2953).
        if "st" in titles and not (label_titles or canonical_titles):
            continue
        if any(candidate_titles and candidate_titles != titles
               for candidate_titles in (label_titles, canonical_titles)):
            continue
        # Neither "Mrs. John Vale" nor "Mrs. Vale" with VALE pointing to
        # JOHN VALE establishes the wife through an untitled full name.
        if (_MARRIED_WOMAN_TITLES.intersection(titles) and not label_titles
                and (len(words) > 1 or (not canonical_titles and len(canonical_words) > 1))):
            continue
        matches.add(canonical)
    candidates = exact_matches
    if not candidates:
        candidates = set()
        for canonical in folded_titled_candidates:
            canonical_titles, _ = _get_speaker_title_and_words(canonical, compare_aliases=True)
            if canonical_titles == titles or (not canonical_titles and "st" not in titles):
                candidates.add(canonical)
        candidates = candidates or folded_matches
    return next(iter(candidates)) if len(candidates) == 1 else None


def _is_same_tag_identity(speaker, expected, established_pool):
    """True when speaker and expected are compatible forms of the same character.

    Distinct established roster labels with different personal words (e.g.
    MARY MUSGROVE vs MRS MUSGROVE) and labels with conflicting titles (MR. vs
    MRS.) still contradict, as does a prediction whose extra word is a
    generational marker or a foreign address title (JOHN VALE JUNIOR, FRAU
    JOHN VALE) against the tag's plain name.

    A fold-only match does not override exact evidence: when the roster (with
    the alias targets) establishes BOTH labels as different characters, the
    source named one of them and the other is a contradiction, even though the
    accent fold would join their keys (#2464 A2). The fold remains a fallback
    for a spelling the roster does not establish, which is why both the
    single-label lookup and the per-word comparison ask the established pool
    before they can accept the pair.
    """
    from speaker_identity import (get_main_speaker_identity_key,
                                  get_speaker_identity_key, resolve_speaker_label)
    resolved_speaker = resolve_speaker_label(speaker, established_pool)
    resolved_expected = resolve_speaker_label(expected, established_pool)
    distinct_established = (resolved_speaker is not None and resolved_expected is not None
                            and resolved_speaker != resolved_expected)
    if (distinct_established and get_speaker_identity_key(speaker)
            == get_speaker_identity_key(expected)):
        return False
    if resolve_speaker_label(speaker, [expected]):
        return True
    sp_titles, sp_raw_words = _get_speaker_title_and_words(speaker, compare_aliases=True)
    exp_titles, exp_raw_words = _get_speaker_title_and_words(expected, compare_aliases=True)
    sp_surname = _get_st_surname_words(sp_titles, sp_raw_words)
    exp_surname = _get_st_surname_words(exp_titles, exp_raw_words)
    if sp_surname and exp_surname:
        # Compare the same surname as the proof. Keep outer titles and
        # original accents for the distinct-roster checks below.
        sp_raw_words, exp_raw_words = ["st", *sp_surname], ["st", *exp_surname]
        if sp_titles == ["st"]:
            sp_titles = []
        if exp_titles == ["st"]:
            exp_titles = []
    sp_words = [key for key in (get_speaker_identity_key(word)
                                for word in sp_raw_words) if key]
    exp_words = [key for key in (get_speaker_identity_key(word)
                                 for word in exp_raw_words) if key]
    if not sp_words or not exp_words:
        return False
    if sp_titles and exp_titles and sp_titles != exp_titles:
        return False
    if ("st" in sp_titles) != ("st" in exp_titles):
        return False
    if sp_words == exp_words:
        if distinct_established:
            main_speaker_words = list(filter(None, map(get_main_speaker_identity_key,
                                                       sp_raw_words)))
            main_expected_words = list(filter(None, map(get_main_speaker_identity_key,
                                                         exp_raw_words)))
            if main_speaker_words != main_expected_words:
                return False
        # "Mrs. John Vale" is the wife, not the man named after the title. When
        # only one side carries a married-woman title, the same personal words
        # do not make the two labels the same character (#2388 gate 2).
        sp_married = bool(_MARRIED_WOMAN_TITLES.intersection(sp_titles))
        exp_married = bool(_MARRIED_WOMAN_TITLES.intersection(exp_titles))
        return sp_married == exp_married
    if resolved_expected is not None:
        return False
    if (exp_titles and len(exp_words) == 1 and not sp_titles
            and len(sp_words) == 1):
        # A title plus a bare surname cannot name a predicted bare first name:
        # the surname may belong to any character of that family. Abstain
        # rather than call the two different characters (#2388).
        return True
    if len(exp_words) > len(sp_words):
        # exp_words are the tag's personal words and sp_words the prediction's
        # (validate_attribution passes the predicted label first). A tag that
        # carries MORE name words than the prediction is a different or more
        # specific label - a wife's foreign title ("Frau John Vale"), a
        # generational word ("John Vale Junior", "Young John Vale") or a
        # first name plus surname against a bare first name - not the same
        # identity (#2388 gate 3). The shorter-tag join below still lets an
        # unestablished "Miss Vale" label join a predicted "LUCY VALE".
        return False
    extra_words = [word for position, word in enumerate(sp_words)
                   if word not in exp_words
                   # "Sister" is the spelled-out form of the prediction's
                   # "Sr." abbreviation, so a tag that strips it as a title
                   # still carries the word (#2406 L1). The check sees only
                   # the stripped title, so a capitalised sibling tag
                   # ("His Sister Mary") carries it too; current main joined
                   # that shape as well, so the carry changes nothing there.
                   # Only the title position carries: a trailing "Sr" is the
                   # Senior suffix ("MARY VALE SR"), a different person from
                   # the tag's plain name (#2466).
                   and not (position == 0 and _get_title_key(word) == "sr"
                            and "sister" in exp_titles)]
    if any(_get_title_key(word) in _DIFFERENT_PERSON_EXTRA_WORDS
           for word in extra_words):
        # The prediction carries a word the tag's name does not. A generational
        # word ("JOHN VALE JUNIOR", "YOUNG JOHN VALE") or a foreign address
        # title ("FRAU JOHN VALE") names a different person from the tag's
        # plain name; the shorter-tag join below would otherwise accept it as
        # a suffix/prefix match (#2388 gate 5, variant V6). An extra honorific
        # ("MARQIS DE GRIERS" vs "De Griers") is not listed and keeps joining.
        return False
    short, full = ((exp_words, sp_words) if len(exp_words) <= len(sp_words)
                   else (sp_words, exp_words))
    return full[:len(short)] == short or full[-len(short):] == short


# Quotation continuations (#2333). A quotation that follows a bare speech tag
# in the same paragraph ("Go," Nita said. "Now.") inherits that tag's speaker
# only when the quotation carries no tag of its own. The continuation matcher
# is a BARE tag: one clause, anchored, with no object or second name. It is
# built from the same verb/adverb/name vocabulary as the direct speech-tag
# check (#2388), with the direct rule's `to <name>` / `told <name>` object form
# deliberately absent (a bare tag has no object). Only the evidence role
# differs.
_CONTINUATION_TAG_CORE = (
    rf"^[ \t]*(?:[,;][ \t]*)?(?:"
    rf"(?P<before>{_TAG_NAME})"
    rf"(?:[ \t]+{_TAG_ADVERB}[ \t]+(?P<verb_a>{_SOURCE_TAG_VERBS})|"
    rf"[ \t]+(?P<verb_b>{_SOURCE_TAG_VERBS})(?:[ \t]+{_TAG_ADVERB})?)|"
    rf"(?P<verb_c>{_SOURCE_TAG_VERBS})[ \t]+(?P<after>{_TAG_NAME})(?:[ \t]+{_TAG_ADVERB})?)"
)
_BARE_CONTINUATION_TAG = lazy_compile(
    _CONTINUATION_TAG_CORE + r"[ \t]*[,.!?:;][ \t]*$", re.IGNORECASE)
# Clause-shaped tags use reporting verbs the direct tag rule deliberately does
# not carry (began, went on, cut in, put in). This list is used ONLY to decide
# that a quotation carries its own tag and must abstain; it never creates
# evidence. The evidence verb list stays _SOURCE_TAG_VERBS (#2388, Rule 15).
# added/adds/continued/continues repeat that list on purpose: the direct rule's
# adverb slot accepts only a lowercase -ly adverb, so a non-ly adverb after one
# of them ("she added afterwards,") is not a direct tag and this clause form is
# what keeps the quotation from inheriting A's speaker.
_CONTINUATION_OWN_TAG_VERBS = (
    r"(?:began|begun|starts?|started|went on|goes on|going on|"
    r"cut in|cuts in|broke in|breaks in|broke off|breaks off|"
    r"carried on|carries on|added|adds|continued|continues|"
    r"put in|puts in)"
)
_CONTINUATION_TAG_PRONOUN_ALT = "|".join(sorted(_CONTINUATION_TAG_PRONOUNS))
# The same four-word subject cap as _TAG_NAME, then a clause verb. The dash
# introducer belongs here: "No"-Kit began. is still the quotation's own tag.
# A comma- or dash-delimited interjection of up to twelve words may sit between
# subject and verb ("Kit, however, said.", "Kit — smiling — said.", "Kit, who
# had been silent for a long while now, said."), and a parenthetical may too
# ("Kit (smiling) said."); the verb there may be a clause verb or one the direct
# rule already carries.
_CONTINUATION_CLAUSE_VERBS = (
    rf"(?:{_SOURCE_TAG_VERBS}|{_CONTINUATION_OWN_TAG_VERBS})"
)
# An interjection is bracketed by a comma or a dash on each side.
_CONTINUATION_CLAUSE_BREAK = (
    r"[ \t]*(?:,[ \t]*|[\u2014\u2013][ \t]*|-[ \t]+)"
)
_CONTINUATION_OWN_TAG_CLAUSE = lazy_compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    rf"(?:(?P<pronoun>{_CONTINUATION_TAG_PRONOUN_ALT})|(?P<subject>{_TAG_NAME}))"
    rf"(?:[ \t]+(?:{_CONTINUATION_OWN_TAG_VERBS})\b"
    rf"|{_CONTINUATION_CLAUSE_BREAK}(?P<interject>{_TAG_WORD}"
    rf"(?:[ \t]+{_TAG_WORD}){{0,11}}){_CONTINUATION_CLAUSE_BREAK}"
    rf"(?:{_CONTINUATION_CLAUSE_VERBS})\b"
    rf"|[ \t]*\([^)\n]{{1,40}}\)[ \t]*(?:{_CONTINUATION_CLAUSE_VERBS})\b)",
    re.IGNORECASE)
# Verb-first clause tags are the same own-tag shape inverted ("began Kit.",
# "put in Kit."). A direct reporting verb in that position is already the
# direct rule's verb-first form, so only the clause verbs are needed here.
_CONTINUATION_OWN_TAG_INVERTED = lazy_compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    rf"(?:{_CONTINUATION_OWN_TAG_VERBS})[ \t]+(?P<subject>{_TAG_NAME})"
    rf"(?:[ \t]+{_TAG_ADVERB})?(?=[ \t]*[,.!?:;])", re.IGNORECASE)
# The same inverted shape with an unnamed determiner subject: "came the
# reply.", "was her answer." (#2454). The verb is only the linking "came" or
# "was" these replies use, and the subject is the determiner and at most two
# words. Any other word there is too often a preposition or a participle
# ("with a sudden inspiration.", "turning her head,"), which is an action of
# the same speaker, so the quotation still continues.
_CONTINUATION_OWN_TAG_DETERMINER_INVERTED = lazy_compile(
    r"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    r"(?-i:came|comes|was|is)[ \t]+"
    rf"(?-i:{'|'.join(sorted(_CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS))})"
    rf"(?:[ \t]+{_TAG_WORD}){{1,2}}"
    r"(?=[ \t]*[,.!?:;])")
# A named subject and a direct reporting verb followed by words the direct
# rule cannot read ("Kit said it flatly.") is the quotation's own tag too
# (#2454). The subject must be a capitalised name: a pronoun or a determiner
# phrase there ("She said this after a pause.") may be the speaker the
# quotation continues, so it keeps the continuation.
_CONTINUATION_OWN_TAG_NAMED_CLAUSE = lazy_compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?(?P<subject>{_TAG_NAME})[ \t]+"
    rf"{_SOURCE_TAG_VERBS}\b", re.IGNORECASE)
# A direct reporting verb followed by a capitalised word is the quotation's
# own inverted tag, however many words follow the name ("says Mr. Ben with
# the air of a tired man,"). The verb-first shape above reads at most three
# words before punctuation, so a longer tail used to let the quotation inherit
# the earlier speaker (#2387 F1). Up to five words are read, so the word after
# the name shows whether the subject is coordinated ("Kit and Ben").
_CONTINUATION_OWN_TAG_INVERTED_NAMED = lazy_compile(
    r"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    rf"{_SOURCE_TAG_VERBS}[ \t]+"
    rf"(?P<title>{_TAG_DOTTED_TITLE}[ \t]+)?"
    rf"(?P<words>{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,4}})", re.IGNORECASE)
_CONTRAST_CLAUSE_SPLIT_RE = lazy_compile(r"\b(?:while|whereas|but)\b", re.IGNORECASE)
_SIBLING_TAG_INTERJECTION_TAIL = lazy_compile(
    rf"(?:{_CONTINUATION_CLAUSE_BREAK}(?:{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,5}})"
    rf"{_CONTINUATION_CLAUSE_BREAK}|[ \t]*\([^)\n]{{1,40}}\)[ \t]*)$")

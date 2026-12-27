"""Speaker label normalization, script-aware folding, and resolution indexes."""

import functools
import re
import unicodedata
from itertools import groupby

from silent_word_characters import remove_silent_word_characters




# Characters that render as nothing but whose category is not Cf, so the
# emptiness rule keeps them as one explicit list (Rule 15): variation selectors,
# CGJ, the Hangul fillers, the reserved U+2060-U+206F block and the
# tag/variation-selector planes. Category Cf itself is derived from the running
# Unicode at first use, so a Cf code point added by a future interpreter (for
# example U+0890/U+0891) is invisible without editing this tuple.
# Punctuation is deliberately absent: "-" or "..." is a label the review flow
# must still see, never an invisible name.
_INVISIBLE_SPEAKER_EXTRA_RANGES = (
    (0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
    (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFFB), (0xE0000, 0xE0FFF),
)


@functools.lru_cache(maxsize=1)
def _get_cf_speaker_codepoints():
    """Every category-Cf code point of the running Unicode, built at first use.

    The scan walks all 1,114,112 code points once (about 95 ms on this
    interpreter), then every later call is a cached frozenset lookup (about
    0.008 ms). It is a one-time process cost, not a per-label one (#2464 rev5
    N5).
    """
    return frozenset(codepoint for codepoint in range(0x110000)
                     if unicodedata.category(chr(codepoint)) == "Cf")


def _is_invisible_speaker_character(char):
    """True for a character that renders as nothing (Cf plus the extras)."""
    codepoint = ord(char)
    return (codepoint in _get_cf_speaker_codepoints()
            or any(start <= codepoint <= end
                   for start, end in _INVISIBLE_SPEAKER_EXTRA_RANGES))


def get_normalized_speaker_label(value):
    """Main's label normalization, plus one emptiness answer (#2408).

    For a non-empty label the returned string is exactly what main returned:
    soft hyphens and word joiners are deleted and whitespace runs collapse to
    one space, but a ZWJ or ZWSP inside a real name is part of that name and is
    kept byte for byte (Sinhala `ශ්‍රී`, Malayalam `അവന്‍`, Devanagari `क्‍ष`).
    The invisible-character set is consulted only to decide emptiness: a label
    made entirely of invisible characters, or of whitespace between them,
    carries no speaker name (#2408, #2464 B2).
    """
    normalized = " ".join(remove_silent_word_characters(str(value or "")).split())
    # A label of characters that render as nothing - category Cf (ZWNJ, BOM,
    # bidi controls), Default_Ignorable Mn (VS16, CGJ) or a Hangul filler -
    # carries no name either. The one set above answers both classes, so an
    # empty-looking label can never be looked up or canonicalised. Whitespace
    # between two invisible runs is skipped, or `"\ufe0f \ufe0f"` would pass as
    # a name. An invisible character inside a real name is kept.
    if all(char.isspace() or _is_invisible_speaker_character(char)
           for char in normalized):
        return ""
    return normalized






_IDENTITY_MARK_SCRIPTS = (
    # Brahmic abugidas: the vowel signs and viramas are part of a name.
    "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL",
    "TELUGU", "KANNADA", "MALAYALAM", "SINHALA", "BRAHMI", "KAITHI",
    "KHOJKI", "KHUDAWADI", "MULTANI", "SHARADA", "SIDDHAM", "TIRHUTA",
    "GRANTHA", "NEWA", "BHAIKSUKI", "MARCHEN", "MASARAM GONDI",
    "GUNJALA GONDI", "SOYOMBO", "ZANABAZAR SQUARE", "NANDINAGARI",
    "DIVES AKURU", "CHAKMA", "MODI", "TAKRI", "AHOM", "DOGRA",
    "SAURASHTRA", "SYLOTI NAGRI", "MEETEI MAYEK", "KHAROSHTHI", "LEPCHA",
    "LIMBU", "BUGINESE", "REJANG", "MAKASAR",
    # Scripts whose vowel or tone marks are required, added after the first
    # pass left them folded: Thaana vowels (ހަސަން/ހުސެން), Kayah Li tones,
    # Miao vowels and tones, Wancho and Nyiakeng Puachue Hmong tones, N'Ko and
    # Bassa Vah tones. Mahajani is not here: its only mark is the nukta, which
    # folds like every nukta. Kawi, Tulu-Tigalari and Gurung Khema have no
    # combining marks before Unicode 15/16; naming them now is harmless and
    # they are correct once the interpreter's Unicode tables include them.
    "THAANA", "KAYAH LI", "MIAO", "WANCHO", "NYIAKENG PUACHUE HMONG",
    "NKO", "BASSA VAH", "KAWI", "TULU-TIGALARI", "GURUNG KHEMA",
    # Southeast-Asian abugidas.
    "THAI", "LAO", "TIBETAN", "MYANMAR", "KHMER", "BALINESE", "JAVANESE",
    "SUNDANESE", "BATAK", "CHAM", "TAGALOG", "HANUNOO", "BUHID", "TAGBANWA",
    "TAI THAM", "TAI VIET", "NEW TAI LUE",
)

# Marks that name a decoration or a sound a writer may add or omit for the
# same name. They fold exactly as main folded every mark, so `ज़ोया`/`जोया`
# (nukta), the Vedic stress accents and the Tibetan tone/decoration marks do
# not split one character into two. The nasal signs are NOT here: anusvara is
# identity-bearing (रंजीत/रजीत are different names), and candrabindu is the
# same nasal mark in another spelling, mapped onto anusvara below.
_OPTIONAL_IDENTITY_MARKS = (
    "NUKTA", "ARDHACANDRA",
    "STRESS", "GRAVE ACCENT", "ACUTE ACCENT",
    "SANDHI", "CANDRA WITH ORNAMENT",
    "RTAGS", "NGAS BZUNG", "ASTROLOGICAL", "TSA -PHRU",
    "UDAAT", "YAKASH", "SYMBOL", "CRYPTOGRAMMIC",
    "YAMAKKAN", "OVERLINE",
)

# Alternate nasal signs (candrabindu, inverted candrabindu, combining anusvara
# above, Gurmukhi tippi and adak bindi, Zanabazar Square candrabindu with
# ornament) are written where the script's plain anusvara/bindi is meant
# (`चाँद`/`चांद`, `ਸਿੰਘ`/`ਸਿਂਘ`). Map each onto its own script's plain anusvara
# so spelling variants share a key, while a name with no nasal mark still
# splits (`चाँद`/`चाद`, `ਸਿੰਘ`/`ਸਿਘ`).
_CANDRABINDU_ANUSVARA = {
    "\u0900": "\u0902",   # Devanagari inverted candrabindu -> anusvara
    "\u0901": "\u0902",   # Devanagari
    "\u0981": "\u0982",   # Bengali
    "\u0a01": "\u0a02",   # Gurmukhi adak bindi -> bindi
    "\u0a70": "\u0a02",   # Gurmukhi tippi -> bindi
    "\u0a81": "\u0a82",   # Gujarati
    "\u0b01": "\u0b02",   # Oriya
    "\u0c00": "\u0c02",   # Telugu combining candrabindu above -> anusvara
    "\u0c01": "\u0c02",   # Telugu
    "\u0c04": "\u0c02",   # Telugu combining anusvara above -> anusvara
    "\u0c81": "\u0c82",   # Kannada
    "\u0cf3": "\u0c82",   # Kannada combining anusvara above right -> anusvara
    "\u0d00": "\u0d02",   # Malayalam combining anusvara above -> anusvara
    "\u0d01": "\u0d02",   # Malayalam
    "\u0d81": "\u0d82",   # Sinhala
    "\ua8c5": "\ua880",   # Saurashtra
    "\U00011000": "\U00011001",   # Brahmi
    "\U00011080": "\U00011081",   # Kaithi
    "\U00011100": "\U00011101",   # Chakma
    "\U00011180": "\U00011181",   # Sharada
    "\U000111cf": "\U00011181",   # Sharada inverted candrabindu -> anusvara
    "\U00011300": "\U00011302",   # Grantha combining anusvara above -> anusvara
    "\U00011301": "\U00011302",   # Grantha
    "\U00011443": "\U00011444",   # Newa
    "\U000114bf": "\U000114c0",   # Tirhuta
    "\U000115bc": "\U000115bd",   # Siddham
    "\U0001193c": "\U0001193b",   # Dives Akuru
    "\U00011a35": "\U00011a38",   # Zanabazar Square
    "\U00011a36": "\U00011a38",   # Zanabazar Square candrabindu with ornament -> anusvara
    "\U00011c3c": "\U00011c3d",   # Bhaiksuki
    "\U00011cb6": "\U00011cb5",   # Marchen
    "\U00011f00": "\U00011f01",   # Kawi
}


@functools.lru_cache(maxsize=4096)
def _is_identity_mark(char):
    """True for a combining mark that changes a letter in an abugida.

    `\\w` does not match combining marks, so the old fold dropped them
    everywhere and different Devanagari names shared a key (`राम`/`रमा`). The
    marks that must survive are those of `_IDENTITY_MARK_SCRIPTS` - the vowel
    signs and viramas of the Brahmic and Southeast-Asian abugidas, plus the
    required tone/vowel marks of Thaana, N'Ko, Bassa Vah and the later scripts.
    Within those scripts, a mark whose function is optional - the nukta, the
    Vedic stress accents, sandhi, candra with ornament and the Tibetan
    tone/decoration marks - folds away exactly as it did before, because a
    writer may add or omit it for the same name. Everywhere else a
    mark is an optional diacritic too: Latin/Greek/Cyrillic accents (including
    the ones casefold introduces, such as İ's dot), Arabic harakat, Hebrew
    niqqud. Cached per character: the classification runs `unicodedata.name`
    per input character, which dominated the fold on long strings.
    """
    if unicodedata.category(char) not in ("Mn", "Mc"):
        return False
    name = unicodedata.name(char, "")
    if any(word in name for word in _OPTIONAL_IDENTITY_MARKS):
        return False
    return is_abugida_character(char)


@functools.lru_cache(maxsize=4096)
def is_abugida_character(char):
    """True for a letter or mark of one of `_IDENTITY_MARK_SCRIPTS`.

    The one list of scripts whose combining marks belong to the letter before
    them: `_is_identity_mark` keeps their required marks in the key, and
    `find_nicknames` keeps every one of their marks inside a name word (#2666).
    """
    name = unicodedata.name(char, "")
    return any(name.startswith(script + " ") for script in _IDENTITY_MARK_SCRIPTS)


# Malayalam atomic chillu letters (Unicode 5.1 and 9.0) and the sequence older
# text uses for the same letter: consonant, virama, ZWJ (#2705).
_MALAYALAM_CHILLU_SEQUENCES = str.maketrans({
    chillu: base + "\u0d4d\u200d" for chillu, base in (
        ("\u0d54", "\u0d2e"), ("\u0d55", "\u0d2f"), ("\u0d56", "\u0d34"),
        ("\u0d7a", "\u0d23"), ("\u0d7b", "\u0d28"), ("\u0d7c", "\u0d30"),
        ("\u0d7d", "\u0d32"), ("\u0d7e", "\u0d33"), ("\u0d7f", "\u0d15"))})


def get_case_folded(text):
    """Casefold, with the Turkish/Azerbaijani dotless `ı` folded onto `i` (#2665).

    `casefold` turns `I` into `i` but leaves `ı` alone, so `Kılıç` and its upper
    case `KILIÇ` folded apart. Shared by speaker-name comparisons across the app,
    so names that differ only by case or by `ı`/`i` compare equal everywhere.

    Dotted `İ` casefolds to `i` plus U+0307, and `lower()` (the stored voice
    library key) gives the same. The dot after `i` is dropped, so `İbrahim`,
    `IBRAHIM` and `ibrahim` fold together, as they already did in the identity
    key (#2705). A Malayalam atomic chillu folds to the consonant, virama and
    ZWJ that older text writes for the same letter (#2705).
    """
    return re.sub("i\u0307+", "i", text.casefold().replace("\u0131", "i")).translate(
        _MALAYALAM_CHILLU_SEQUENCES)


def get_look_alike_key(text):
    """Return `text` without the differences a reader cannot see on screen.

    Two spellings with one key here may render alike: NFC and NFD forms, a
    Malayalam atomic chillu and the consonant, virama and ZWJ that older text
    writes for it (#2705), `i` with and without a combining dot above, and
    invisible format characters such as ZWJ. Case, `ı` against `i` and `ß`
    against `ss` stay apart, because a reader can see them. A refusal that
    names such spellings uses this to decide which ones also need their code
    points (#2717).
    """
    # Compatibility decomposition expands ligatures and maps µ to μ.
    # Keep this display comparison separate from speaker identity.
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = re.sub("[iı]\u0307+", "i", text).translate(_MALAYALAM_CHILLU_SEQUENCES)
    return "".join(char for char in text if unicodedata.category(char) != "Cf")


_OPTIONAL_ACCENT_SCRIPTS = ("LATIN ", "GREEK ", "CYRILLIC ")


@functools.lru_cache(maxsize=4096)
def _fold_optional_accent(char):
    """Drop precomposed accents when the NFD base is Latin, Greek or Cyrillic.

    Every other script keeps its precomposed character intact so kana dakuten
    and handakuten (カ vs ガ), Hangul syllables, Indic precomposed letters and
    Arabic/Hebrew forms keep their existing keys (#2378).
    """
    decomposed = unicodedata.normalize("NFD", char)
    if len(decomposed) > 1 and unicodedata.name(decomposed[0], "").startswith(
            _OPTIONAL_ACCENT_SCRIPTS):
        return decomposed[0]
    return char


def _identity_key_impl(value, *, fold_optional_accents, case_fold=get_case_folded):
    normalized = case_fold(unicodedata.normalize("NFC", str(value or "")))
    key = []
    marks = []
    for char in normalized:
        if char == "_" or char.isalnum():
            if marks:
                key.extend(sorted(marks))
                marks = []
            key.append(char if ord(char) < 128 or not fold_optional_accents
                       else _fold_optional_accent(char))
        elif _is_identity_mark(char):
            marks.append(_CANDRABINDU_ANUSVARA.get(char, char))
    if marks:
        key.extend(sorted(marks))
    return "".join(key)


def _identity_key(value):
    """Fold a speaker name to a comparable identity key.

    NFC runs before casefold so composed and decomposed accents compare equal;
    precomposed Latin/Greek/Cyrillic letters then fold to their NFD base
    (optional accents such as José/Jose share one key while other scripts keep
    their composed forms, #2378), and combining marks are kept only when they
    are identity-bearing (see `_is_identity_mark`). Spacing and punctuation
    always fold. A run of kept marks after one letter is sorted into one fixed
    order because NFC does not reorder class-0 signs against tone marks: Thai
    `กิ่` and `ก่ิ`, Lao `ກິ່`/`ກ່ິ` and Khmer `កំុ`/`កុំ` are the same spelling
    typed two ways, and sorting each run makes them one key without merging
    names that carry different marks.
    """
    return _identity_key_impl(value, fold_optional_accents=True)


def _main_identity_key(value):
    """The key main produced before #2378: the same fold minus the accent one.

    `stabilize_speaker_identities` uses it to split a folded roster key back
    into main's own canonicalisation groups, `get_cast_from_data` to report only
    the duplicates the fold newly created, and the alias graph to keep main's
    cycle refusal. Keep it in step with `_identity_key`; it is not persisted.
    """
    return _identity_key_impl(value, fold_optional_accents=False)


def _get_pre_fold_key(value):
    """Main's key as it was before #2706: plain `casefold`, no `ı` or chillu fold."""
    return _identity_key_impl(value, fold_optional_accents=False, case_fold=str.casefold)






def get_speaker_identity_key(value):
    """Public pure identity fold for callers outside this module (#2332)."""
    return _identity_key(value)


def get_main_speaker_identity_key(value):
    """Public pre-#2378 identity fold, for callers outside this module (#2464 N8).

    Main's own key, before the accent fold. `three_pass_generate` uses it to
    split a fold-collapsed cast group back into main's groups; the alias graph
    uses it to keep main's cycle refusal. Keep it in step with
    `get_speaker_identity_key`; it is not persisted.
    """
    return _main_identity_key(value)


@functools.lru_cache(maxsize=4096)
def get_person_key(name):
    """The words of a name without case and accents, and the text between them unchanged.

    `get_speaker_identity_key` alone also drops spaces and punctuation, so it reads
    ANNA BELL and ANN ABELL as one name. An empty key names nobody.
    """
    runs = groupby(get_normalized_speaker_label(name),
                   lambda char: char.isalnum() or unicodedata.category(char)[0] in "MC")
    return tuple(get_speaker_identity_key("".join(run)) if is_word else "".join(run)
                 for is_word, run in runs)


def _get_speaker_resolution_indexes(labels):
    """Build the two ordered indexes behind the one resolution order.

    This is the order `stabilize_speaker_identities` already uses (one shared
    rule, #2464 B1): main's pre-#2378 key answers first, so every pair main
    matched resolves to exactly the spelling main chose - including the
    sorted-first spelling for case/punctuation/spacing pairs. The folded key
    answers only when main's key names nothing, which is a pair the #2378 fold
    alone joined (`JOSÉ`/`JOSE`); the query then keeps its own spelling rather
    than being pulled to the other one.
    """
    main_index, folded_index = {}, {}
    for label in sorted(labels):
        main_key = _main_identity_key(label)
        if main_key:
            main_index.setdefault(main_key, label)
        folded_key = _identity_key(label)
        if folded_key:
            folded_index.setdefault(folded_key, label)
    return main_index, folded_index


class _SpeakerLabelIndex(dict):
    """The folded-key groups plus the shared main-key-first resolution order.

    `get_speaker_label_index` returns this mapping. ITERATION AND LOOKUP ARE
    TWO DIFFERENT VIEWS ON PURPOSE (#2464 rev5 N2). Iterating it (and
    `items()`/`values()`/`len()`) yields one entry per accent-folded key with
    the sorted-first label, for callers that GROUP labels
    (`generate_personas.unique_identity`). Resolving a name through `resolve`,
    `get` or `[]` uses the one order from `_get_speaker_resolution_indexes`, so
    no caller keeps a second copy of it (Rule 15, #2464 B1/F2). For
    `["JOSÉ", "Jose"]`, `list(items()) == [("jose", "JOSÉ")]` while
    `index["jose"] == "Jose"`: the first answers "which group is this?", the
    second "which label did main's key choose?". A caller must not iterate and
    then look up by the iterated key; no current caller does.
    """

    def __init__(self, labels):
        main_index, folded_index = _get_speaker_resolution_indexes(labels)
        super().__init__(folded_index)
        self._main_index = main_index
        self._folded_index = folded_index

    def resolve(self, name):
        """Return the label `name` resolves to, main's key first."""
        found = self._main_index.get(_main_identity_key(name))
        if found is None:
            found = self._folded_index.get(_identity_key(name))
        return found

    def get(self, name, default=None):
        found = self.resolve(name)
        return default if found is None else found

    def __getitem__(self, name):
        found = self.resolve(name)
        if found is None:
            raise KeyError(name)
        return found

    def __contains__(self, name):
        return self.resolve(name) is not None


def get_speaker_label_index(labels):
    """Index normalized identities with the shared main-key-first order.

    Iterating the result yields one entry per accent-folded key (the
    sorted-first label) for callers that group labels. Resolving a name through
    `resolve`, `get` or `[]` asks main's pre-#2378 key first and the folded key
    only when main's key names nothing, exactly like `resolve_speaker_label`.
    """
    return _SpeakerLabelIndex(labels)


def resolve_speaker_label(name, labels):
    """Resolve a label using main's identity first, then the #2378 accent fold."""
    return get_speaker_label_index(labels).resolve(name)

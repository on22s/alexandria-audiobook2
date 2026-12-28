"""Read the reporting tag after a quoted reply, and use it to split mixed marks."""

from bisect import bisect_left
import re
import unicodedata

from lazy_regex import lazy_compile
from speaker_identity import get_speaker_identity_key, is_speaker_merge_allowed
from silent_word_characters import remove_silent_word_characters
from lucy_quote_marks import _DASH_SENTENCE_END, _paragraph_end
from lucy_quote_shapes import _is_closer_shaped, is_speech_opener_shaped


# The only attributions the #3092 release trusts (Rule 15: one table). Each
# is a subject pronoun and a reporting verb that agree, written subject first
# Reply attribution shapes for mixed-mark reprise release (#3092, #3383, #3384).
_REPLY_ENGLISH_VERBS = ("said", "asked", "answered", "replied", "called", "shouted",
                        "whispered", "cried", "added", "murmured", "muttered")
_REPLY_FRENCH_VERBS = {
    # 3rd person singular takes il/elle; a vowel ending needs the -t- link.
    "singular": ("dit", "répondit", "reprit", "demanda-t", "cria-t", "ajouta-t",
                 "murmura-t", "répliqua-t"),
    "singular_plain": ("dit", "répondit", "reprit", "demanda", "cria", "ajouta",
                       "murmura", "répliqua"),
    "plural": ("dirent", "répondirent", "reprirent", "demandèrent", "crièrent",
               "ajoutèrent", "murmurèrent", "répliquèrent"),
}
_REPLY_OTHER_LANG_PAIRS = (
    # Spanish (number-agreed, both orders + sentence-initial capitalized subject)
    [f"{p} {v}" for p in ("él", "ella", "Él", "Ella")
     for v in ("dijo", "preguntó", "respondió", "contestó", "susurró", "gritó", "añadió", "murmuró")]
    + [f"{v} {p}" for p in ("él", "ella")
       for v in ("dijo", "preguntó", "respondió", "contestó", "susurró", "gritó", "añadió", "murmuró")]
    + [f"{p} {v}" for p in ("ellos", "ellas", "Ellos", "Ellas")
       for v in ("dijeron", "preguntaron", "respondieron", "contestaron", "susurraron", "gritaron", "añadieron", "murmuraron")]
    + [f"{v} {p}" for p in ("ellos", "ellas")
       for v in ("dijeron", "preguntaron", "respondieron", "contestaron", "susurraron", "gritaron", "añadieron", "murmuraron")]
    # German (number-agreed, both orders + inverted 1sg; capitalized Sie is plural-only)
    + [f"{p} {v}" for p in ("er", "sie", "Er")
       for v in ("sagte", "fragte", "antwortete", "rief", "flüsterte", "erwiderte", "murmelte")]
    + [f"{v} {p}" for p in ("er", "sie", "ich")
       for v in ("sagte", "fragte", "antwortete", "rief", "flüsterte", "erwiderte", "murmelte")]
    + [f"{p} {v}" for p in ("wir", "sie", "Wir", "Sie")
       for v in ("sagten", "fragten", "antworteten", "riefen", "flüsterten", "erwiderten", "murmelten")]
    + [f"{v} {p}" for p in ("wir", "sie")
       for v in ("sagten", "fragten", "antworteten", "riefen", "flüsterten", "erwiderten", "murmelten")]
    # Russian (gender/number-agreed, both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("он", "Он")
       for v in ("сказал", "спросил", "ответил", "прошептал", "крикнул", "добавил", "пробормотал")]
    + [f"{v} он" for v in ("сказал", "спросил", "ответил", "прошептал", "крикнул", "добавил", "пробормотал")]
    + [f"{p} {v}" for p in ("она", "Она")
       for v in ("сказала", "спросила", "ответила", "прошептала", "крикнула", "добавила", "пробормотала")]
    + [f"{v} она" for v in ("сказала", "спросила", "ответила", "прошептала", "крикнула", "добавила", "пробормотала")]
    + [f"{p} {v}" for p in ("они", "Они")
       for v in ("сказали", "спросили", "ответили", "прошептали", "крикнули", "добавили", "пробормотали")]
    + [f"{v} они" for v in ("сказали", "спросили", "ответили", "прошептали", "крикнули", "добавили", "пробормотали")]
    # Italian (both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("lui", "lei", "ella", "Lui", "Lei", "Ella")
       for v in ("disse", "chiese", "rispose", "sussurrò", "mormorò", "gridò", "aggiunse")]
    + [f"{v} {p}" for p in ("lui", "lei", "ella")
       for v in ("disse", "chiese", "rispose", "sussurrò", "mormorò", "gridò", "aggiunse")]
    # Portuguese (both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("ele", "ela", "Ele", "Ela")
       for v in ("disse", "perguntou", "respondeu", "sussurrou", "murmurou", "gritou", "acrescentou")]
    + [f"{v} {p}" for p in ("ele", "ela")
       for v in ("disse", "perguntou", "respondeu", "sussurrou", "murmurou", "gritou", "acrescentou")]
    # Dutch (both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("hij", "zij", "ze", "Hij", "Zij", "Ze")
       for v in ("zei", "vroeg", "antwoordde", "fluisterde", "riep", "mompelde")]
    + [f"{v} {p}" for p in ("hij", "zij", "ze")
       for v in ("zei", "vroeg", "antwoordde", "fluisterde", "riep", "mompelde")]
    # Polish (gender-agreed, both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("on", "On")
       for v in ("powiedział", "zapytał", "odpowiedział", "szepnął", "krzyknął", "dodał")]
    + [f"{v} on" for v in ("powiedział", "zapytał", "odpowiedział", "szepnął", "krzyknął", "dodał")]
    + [f"{p} {v}" for p in ("ona", "Ona")
       for v in ("powiedziała", "zapytała", "odpowiedziała", "szepnęła", "krzyknęła", "dodała")]
    + [f"{v} ona" for v in ("powiedziała", "zapytała", "odpowiedziała", "szepnęła", "krzyknęła", "dodała")]
)
_REPLY_ATTRIBUTIONS = frozenset(
    [f"{pronoun} {verb}" for pronoun in ("he", "she", "they", "I", "we", "you",
                                         "He", "She", "They", "We", "You")
     for verb in _REPLY_ENGLISH_VERBS]
    # Exclude inverted `verb + you` because `you` is also an object pronoun (`called you.`).
    + [f"{verb} {pronoun}" for pronoun in ("he", "she", "they", "I", "we")
       for verb in _REPLY_ENGLISH_VERBS]
    + [f"{verb}-{pronoun}" for verb in _REPLY_FRENCH_VERBS["singular"] for pronoun in ("il", "elle")]
    + [f"{verb}-{pronoun}" for verb in _REPLY_FRENCH_VERBS["plural"] for pronoun in ("ils", "elles")]
    + [f"{pronoun} {verb}" for pronoun in ("il", "elle", "Il", "Elle") for verb in _REPLY_FRENCH_VERBS["singular_plain"]]
    + [f"{pronoun} {verb}" for pronoun in ("ils", "elles", "Ils", "Elles") for verb in _REPLY_FRENCH_VERBS["plural"]]
    + _REPLY_OTHER_LANG_PAIRS)
_LABEL_COMBINING_MARKS = "".join(
    chr(cp) for cp in range(0x0300, 0x10000)
    if unicodedata.category(chr(cp)) in ("Mn", "Mc")
)


def _fold_speaker_label_key(name):
    """Single NFC + case-fold key for speaker_labels and reply corroboration (Rule 15)."""
    from speaker_identity import get_case_folded
    collapsed = remove_silent_word_characters(" ".join(name.split()))
    return get_case_folded(unicodedata.normalize("NFC", collapsed))


_REPLY_HONORIFICS = frozenset((
    "Mr.", "Mrs.", "Ms.", "Miss", "Dr.", "Prof.", "Capt.", "Rev.",
    "Lt.", "Col.", "Insp.", "Det.", "Sen.", "Sir", "Lady", "Lord",
    "Msgr.", "Comdr.", "Fr.", "Mme.", "M.", "Sra.", "Sr.", "Hr.",
))
_REPLY_STACKED_HONORIFICS = frozenset((
    ("Rev.", "Dr."),
    ("Rev.", "Fr."),
    ("Rev.", "Mr."),
    ("Rev.", "Msgr."),
    ("Prof.", "Dr."),
    ("Lt.", "Col."),
    ("Lt.", "Comdr."),
    ("Det.", "Insp."),
))
# Owner Decision 1 default: role-noun replies (`said the foreman.`) require
# speaker_names corroboration. Populate this frozenset to re-enable stateless
# role nouns without touching any other code.
_REPLY_STATELESS_ROLE_NOUNS = frozenset()
_REPLY_PAIR_RE = lazy_compile(r"[^\W\d_]+(?: |-t-|-)[^\W\d_]+")
_REPLY_NAME_PART = rf"[^\W\d_](?:[^\W\d_]|[{_LABEL_COMBINING_MARKS}])*"
_REPLY_NAME_TOKEN = rf"{_REPLY_NAME_PART}(?:['’-]{_REPLY_NAME_PART})*"
_REPLY_ENGLISH_VERB_ALT = "|".join(_REPLY_ENGLISH_VERBS)
_REPLY_TITLED_SUBJECT_RE = lazy_compile(
    rf"((?:(?:[^\W\d_]{{1,5}}\.|Miss|Sir|Lady|Lord) ){{1,2}})"
    rf"({_REPLY_NAME_TOKEN}(?: {_REPLY_NAME_TOKEN})?) ({_REPLY_ENGLISH_VERB_ALT})\b"
)
_REPLY_BARE_NAME_RE = lazy_compile(
    rf"({_REPLY_NAME_TOKEN}(?: {_REPLY_NAME_TOKEN})?) ({_REPLY_ENGLISH_VERB_ALT})\b"
)
_REPLY_ROLE_SUBJECT_RE = lazy_compile(
    rf"(the|a|an|The|A|An) ([a-z]+(?:[- ][a-z]+)?) ({_REPLY_ENGLISH_VERB_ALT})\b"
)
_REPLY_ROLE_INVERTED_RE = lazy_compile(
    rf"({_REPLY_ENGLISH_VERB_ALT}) (the|a|an) ([a-z]+(?:[- ][a-z]+)?)\b"
)
_REPLY_TERMINAL_RE = lazy_compile(r"(?:[!?]+|\.(?!\.))")


def _is_capitalized_name(token):
    nfc = unicodedata.normalize("NFC", token)
    if not nfc or not nfc[0].isupper() or not any(ch.islower() for ch in nfc):
        return False
    # Marks left after NFC should not hide adjacent capitals or a plural suffix.
    letters = "".join(ch for ch in nfc if unicodedata.category(ch) not in ("Mn", "Mc"))
    for index, part in enumerate(re.split(r"['’ʼ-]", letters)):
        if not part or not part[0].isupper() or (index and not any(ch.islower() for ch in part)):
            return False
        if any(a.isupper() and b.isupper() for a, b in zip(part, part[1:], strict=False)):
            return False
        if len(part) >= 2 and part[-2].isupper() and part[-1] == "s":
            return False
    return True


def _get_corroborated_names(speaker_names):
    if not speaker_names:
        return frozenset()
    allowed = set()
    for name in speaker_names:
        if not isinstance(name, str) or not get_speaker_identity_key(name):
            continue
        if not is_speaker_merge_allowed(name, name):
            continue
        folded = _fold_speaker_label_key(name)
        bare = re.sub(r"^(?:the|a|an)[ -]", "", folded)
        if bare != folded and not is_speaker_merge_allowed(bare, bare):
            continue
        allowed.add(folded)
    return frozenset(allowed)


def _is_corroborated_reply_role(role, corroborated_names):
    if not is_speaker_merge_allowed(role, role):
        return False
    if _REPLY_STATELESS_ROLE_NOUNS and role in _REPLY_STATELESS_ROLE_NOUNS:
        return True
    if not corroborated_names:
        return False
    return (
        role in corroborated_names
        or f"the {role}" in corroborated_names
        or f"a {role}" in corroborated_names
        or f"an {role}" in corroborated_names
    )


def _match_reply_core(text, pos, limit, corroborated_names=None):
    """-> end offset of a closed-evidence attribution core at `pos`, or None."""
    pair = _REPLY_PAIR_RE.match(text, pos, limit)
    if pair is not None and pair.group() in _REPLY_ATTRIBUTIONS:
        return pair.end()
    role_inv = _REPLY_ROLE_INVERTED_RE.match(text, pos, limit)
    if role_inv is not None and _is_corroborated_reply_role(role_inv.group(3), corroborated_names):
        return role_inv.end()
    role_sub = _REPLY_ROLE_SUBJECT_RE.match(text, pos, limit)
    if role_sub is not None and _is_corroborated_reply_role(role_sub.group(2), corroborated_names):
        return role_sub.end()
    titled = _REPLY_TITLED_SUBJECT_RE.match(text, pos, limit)
    if titled is not None:
        titles = tuple(titled.group(1).split())
        name = titled.group(2)
        valid_titles = (
            (len(titles) == 1 and titles[0] in _REPLY_HONORIFICS)
            or titles in _REPLY_STACKED_HONORIFICS
        )
        if valid_titles and all(_is_capitalized_name(part) for part in name.split()):
            return titled.end()
    if corroborated_names:
        bare = _REPLY_BARE_NAME_RE.match(text, pos, limit)
        if bare is not None:
            name = bare.group(1)
            if (all(_is_capitalized_name(part) for part in name.split())
                    and _fold_speaker_label_key(name) in corroborated_names):
                return bare.end()
    return None


def _read_reply_attribution(text, start, limit, corroborated_names=None):
    """-> the end of a strict closed-pattern attribution starting at `start`, or None.

    Accepts closed-table pronoun/verb pairs (in English, French, Spanish, German,
    Russian, Italian, Portuguese, Dutch and Polish), titled English speakers,
    and speaker-corroborated bare names or role NPs, followed directly by
    terminal punctuation (single `.` or stacked `!`/`?`).
    """
    core_end = _match_reply_core(text, start, limit, corroborated_names)
    if core_end is None:
        return None
    term = _REPLY_TERMINAL_RE.match(text, core_end, limit)
    if term is None:
        return None
    stop = term.end()
    if stop < limit and not text[stop].isspace():
        return None
    return stop


def _is_turn_opener_char(char):
    """True when `char` can open an independent reply (uppercase or caseless letter)."""
    return char.isupper() or unicodedata.category(char) == "Lo"


def _is_independent_quote_turn(text, pairs, index, corroborated_names=None):
    """Check each adjacent reply through to its attribution or paragraph end."""
    limit = _paragraph_end(text, pairs[index][1])
    while True:
        start, end = pairs[index]
        body = text[start:end].strip()
        is_lone_ellipsis = body in ("…", "...")
        if not (is_speech_opener_shaped(text, start - 1)
                and (_is_turn_opener_char(text[start]) or is_lone_ellipsis)
                and _is_closer_shaped(text, end) and end < limit):
            return False
        punctuation = text[end - 1]
        if punctuation not in _DASH_SENTENCE_END + ",":
            return False
        after = end + 1
        while after < limit and text[after].isspace():
            after += 1
        # A comma needs a tag ("Go," he said). A terminal mark can also
        # stand alone or lead into another independently evidenced reply.
        if after == limit:
            return punctuation != ","
        if index + 1 < len(pairs) and after == pairs[index + 1][0] - 1:
            if punctuation == ",":
                return False
            index += 1
            continue
        # Release only an attribution the closed rules account for in full.
        stop = _read_reply_attribution(text, after, limit, corroborated_names)
        if stop is None:
            return False
        while stop < limit and text[stop].isspace():
            stop += 1
        if stop == limit or _is_turn_opener_char(text[stop]):
            # A verb cannot be an abbreviation, so its mark ends the sentence.
            return True
        if index + 1 == len(pairs) or stop != pairs[index + 1][0] - 1:
            return False
        index += 1


def _is_mixed_reprise_close(text, pairs, index, marks, paragraph_starts,
                            corroborated_names=None):
    """Can the straight close stand despite the stray curly opener (#3092, #3384)?

    The pair reopens at a paragraph break, has a stray mid-paragraph curly
    opener inside, then closes before a reporting tag and a separate turn.
    """
    if index + 1 == len(pairs):
        return False
    start, end = pairs[index]
    following, last = pairs[index + 1]
    if following - 1 not in paragraph_starts:
        return False
    at = bisect_left(marks, end)
    if at < 2 or marks[at + 1:at + 3] != [following - 1, last]:
        return False
    reopen, curly = marks[at - 2:at]
    if not (start - 1 < reopen < curly < end):
        return False
    # The report is one evidenced attribution after a single space (#3092, #3383).
    report = _read_reply_attribution(text, end + 2, following - 1, corroborated_names)
    return (text[reopen] == text[end] and reopen in paragraph_starts
            and text[curly] == "“" and curly not in paragraph_starts
            and _is_closer_shaped(text, end) and text[end + 1] == " "
            and report is not None and not text[report:following - 1].strip()
            and _is_independent_quote_turn(text, pairs, index + 1, corroborated_names))

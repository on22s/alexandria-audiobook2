"""Cast list constants, group-label rules, and reply parsing.

Layer 0 of the cast list split (#4261). Imports nothing from sibling
``paul_cast_*`` modules or ``cast_list``.
"""

import functools
import json
import re
import sys
import unicodedata
from json_depth import JSONDepthError, SCRIPT_MAX_JSON_DEPTH, check_json_depth, loads_bounded
from speaker_identity import get_normalized_speaker_label, remove_silent_word_characters


PROMPT = ("Below is a complete novel. List every character who SPEAKS a quoted line at least "
          "once. Give each as the name a reader would use for them; if the text never names "
          "them, use the description the text uses (for example \"THE STRANGER\", \"THE "
          "LANDLADY\"). For each character give every other name or description the text uses "
          "for the same person. Answer with only JSON: "
          '[{"name": "...", "aliases": ["...", ...]}, ...], UPPERCASE.\n\n')

MAX_ATTEMPTS = 3

MAX_LOGGED_REPLY_CHARS = 4096

MAX_SOURCE_CHARS = 1_200_000    # about 300k tokens

MAX_NAME_QUESTIONS = 20         # extra requests of one incremental build, see _ask_name_question

NAME_PASSAGE_MARGIN = 300       # characters on each side of a label

# The only words that a clear "two people" reply can have around its rows, see _is_two_rows_reply.
_WORDS_AROUND_ROWS = frozenset({"two", "people", "speakers", "characters", "answer", "label", "data", "result"})

# Plain words for the codes of _get_request_failure. A saved file keeps the code.
_FAILURE_WORDS = {
    "length": "the model's reply was cut off", "api_error": "the model request failed",
    "server_error": "the model server had an error", "connection_error": "there was no connection to the model server",
    "timeout": "the model did not answer in time", "rate_limited": "the model server had too many requests",
    "auth": "the model server refused the API key", "not_found": "the model server did not find the model",
    "content_policy": "the model server refused the text", "context_budget": "the question was too long for the model",
    "reasoning_effort": "the model refused the reasoning setting"}

CAST_LISTS_DIRNAME = "cast_lists"

_FROM_MAPPING_KEY = "_from_mapping"

_ATTESTATION_TOKEN_RE = re.compile(r"[^\W_]+")

_PROMOTION_REFUSED_EXTRA_PRONOUN_KEYS = frozenset({
    # English reflexives/possessives not in pass_quality's pronoun sets.
    "myself", "ourselves", "yourself", "yourselves", "hers", "its", "itself", "themselves",
    "mine", "yours", "ours", "theirs",
    # Archaic English.
    "thou", "thee", "thy", "thine", "thyself", "ye",
    # Japanese.
    "私", "僕", "俺", "わたし", "わたくし", "ぼく", "おれ", "あたし", "自分", "あなた", "君",
    "彼", "彼女", "彼ら", "あいつ",
    # Chinese (Simplified and Traditional).
    "我", "我们", "你", "你们", "他", "她", "它", "他们", "她们", "它们", "咱", "咱们", "您",
    "我們", "你們", "他們", "她們", "它們", "咱們",
    # German (1st/2nd/3rd person; formal Sie).
    "ich", "mich", "mir", "wir", "uns", "du", "dich", "dir", "ihr", "euch", "sie", "er", "es",
    # French (1st/2nd/3rd person).
    "je", "moi", "nous", "tu", "toi", "vous", "il", "elle", "ils", "elles", "lui", "eux", "on",
    # Spanish (1st/2nd/3rd person; tú folds to tu, él folds to el).
    "yo", "nosotros", "nosotras", "ti", "vos", "vosotros", "vosotras", "usted", "ustedes",
    "el", "ella", "ellos", "ellas",
})

_MAPPING_UNATTESTED_KEYS_REASON = (
    "ambiguous cast wrapper: a name-to-aliases mapping whose keys are not all names in the text"
)

_MAPPING_TOO_MANY_ALIASES_REASON = (
    "ambiguous cast wrapper: a name-to-aliases mapping with two or more distinct aliases for one character"
)

_MAPPING_MIXED_REPLY_REASON = (
    "ambiguous cast wrapper: mixed mapping and list entries"
)

_GROUP_TOO_MANY_ALIASES_REASON = (
    "group or plural label has two or more distinct aliases; list each person separately"
)

_AMBIGUOUS_ROW_OWNER_REASON = (
    "row names an alias disputed in this window; clarify which character owns its aliases"
)

_GROUP_MERGE_DROPPED_REASON = "group label cannot merge multiple people"

_SEPARATE_SPEAKER_REASON = "narration, UNKNOWN and groups stay separate speakers"

_FAMILY_TITLES_REASON = "the titles are of two people in one family"

_DESCRIPTION_JOIN_REASON = "only a description joins the two names"

_SHARED_DESCRIPTION_REASON = "the two names share this label"

_ABSENT_NAME_REASON = "not attested in source text"

_HELD_NAME_REASON = "the reply had it next to a refused name"

_SMALL_LETTER_NAME_REASON = "only a word with a small letter in source text"

_REFUSED_NAME_WORDS = {     # In parts, a reply is about one part of the book.
    _SMALL_LETTER_NAME_REASON: "the text that the model read has this word with a small letter, not as a name",
    _ABSENT_NAME_REASON: "the text that the model read does not have this name"}

MAX_LOGGED_NAMES = 20

MAX_LOGGED_NAME_CHARS = 60

_GROUP_OR_PLURAL_HEAD_WORDS = frozenset({
    "family", "families", "couple", "couples", "pair", "pairs", "duo", "trio", "quartet", "quintet",
    "people", "folk", "folks", "men", "women", "gentlemen", "ladies", "children", "kids",
    "boys", "girls", "parents", "siblings", "brothers", "sisters", "sons", "daughters",
    "cousins", "relatives", "friends", "neighbors", "neighbours", "strangers", "visitors",
    "guests", "servants", "maids", "workers", "soldiers", "guards", "officers", "sailors",
    "students", "pupils", "villagers", "citizens", "others", "elders", "members",
    "passengers", "prisoners", "witnesses", "speakers", "onlookers", "bystanders",
    "triplets", "quadruplets", "team", "crew", "gang", "band", "party", "committee",
    "council", "court", "jury", "audience", "mob", "staff", "class", "clan", "tribe",
    "household", "troop", "troops", "squad", "company", "assembly", "congregation",
    "clergy", "police", "priests", "bandits",
})

_GROUP_PLURAL_DETERMINERS = frozenset({
    "all", "both", "some", "several", "many", "few", "these", "those",
})

_GROUP_LEADING_DETERMINERS_WITH_COUNT = frozenset({
    "a", "my", "your", "his", "her", "its", "our", "their",
})

_GROUP_HYPHENS = "-\u2010\u2011\u2212"

_GROUP_DIGIT_SEPARATOR_RE = re.compile(r"[,\u00a0\u202f\u2009\u066c\uff0c]")

_GROUPED_DIGITS = rf"\d{{1,3}}(?:{_GROUP_DIGIT_SEPARATOR_RE.pattern}\d{{3}})+"

_GROUP_WORD_PART = rf"(?:{_GROUPED_DIGITS}[^\W_]*|[^\W_]+)"

_GROUP_WORD_TOKEN_RE = re.compile(rf"{_GROUP_WORD_PART}(?:-{_GROUP_WORD_PART})*")

_GROUP_DIGIT_COUNT_RE = re.compile(rf"{_GROUPED_DIGITS}|\d+")

_GROUP_CARDINAL_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}

_GROUP_CARDINAL_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_GROUP_CARDINAL_SCALES = {
    "dozen": 12, "hundred": 100, "thousand": 1000, "million": 1_000_000,
    "billion": 10**9, "trillion": 10**12, "quadrillion": 10**15, "quintillion": 10**18,
    "sextillion": 10**21, "septillion": 10**24, "octillion": 10**27,
    "nonillion": 10**30, "decillion": 10**33,
}

_GROUP_UNIT_ORDINALS = frozenset({
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
})

_GROUP_TENS_OR_TEENS_ORDINALS = frozenset({
    "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
    "sixteenth", "seventeenth", "eighteenth", "nineteenth",
    "twentieth", "thirtieth", "fortieth", "fiftieth", "sixtieth",
    "seventieth", "eightieth", "ninetieth",
})

_GROUP_SCALE_ORDINALS = frozenset(f"{scale}th" for scale in _GROUP_CARDINAL_SCALES)

_GROUP_AGE_APPROXIMATORS = frozenset({"something", "odd", "plus", "ish"})

_GROUP_COUNT_LABEL_PREFIXES = frozenset({"number", "unit"})

_GROUP_PREPOSITIONS = frozenset({
    "of", "in", "with", "from", "on", "at", "by", "for", "to", "without",
    "into", "onto", "upon", "over", "under", "near", "behind", "beside",
    "about", "around", "between", "through",
})

_GROUP_EXCLUDED_PERSONAL_TITLES = frozenset({
    "mr", "mrs", "miss", "ms", "dr", "sir", "lady", "lord", "captain", "major",
    "colonel", "general", "professor", "father", "mother", "uncle", "aunt",
})

_GROUP_POSSESSIVE_RE = re.compile(r"(?:'S|\u2019S|S'|S\u2019)\s+")

_GROUP_PAREN_TAG_RE = re.compile(
    r"\(\s*(?:DUAL|CHORUS|UNISON|TOGETHER|VOICES|BOTH|EVERYONE)\s*\)"
)

_GROUP_CROSS_POSSESSIVE_AND_RE = re.compile(r"\b\w+\s+AND\b")

_GROUP_SINGULAR_MEN_WORDS = frozenset({
    "specimen", "abdomen", "regimen", "stamen", "acumen", "bitumen",
    "cyclamen", "dolmen", "foramen", "albumen", "brahmen", "carmen",
})

_GROUP_SINGULAR_S_ENDINGS = ("ss", "us", "is", "os", "as")

_GROUP_SINGULAR_S_WORDS = frozenset({"corps", "series", "species", "news", "lens"})

_GROUP_SINGULAR_S_NAMES = frozenset({
    "charles", "james", "agnes", "giles", "miles", "jules", "frances",
    "moses", "jacques", "georges", "hans", "lars", "niels", "jens", "anders",
})


def _is_utf8_encodable(text):
    """True when ``text`` contains no lone UTF-16 surrogates and can be saved as UTF-8 (#3351)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _split_cardinal_token(word):
    """Return cardinal atoms for one hyphen-normalized token, or None if not a pure cardinal."""
    atoms = []
    for part in word.split("-"):
        if _GROUP_DIGIT_COUNT_RE.fullmatch(part):
            atoms.append(int(_GROUP_DIGIT_SEPARATOR_RE.sub("", part)))
        elif (part in _GROUP_CARDINAL_UNITS
              or part in _GROUP_CARDINAL_TENS
              or part in _GROUP_CARDINAL_SCALES):
            atoms.append(part)
        else:
            return None
    return tuple(atoms)


def _eval_cardinal_atoms(atoms):
    """Evaluate a cardinal atom sequence to a non-negative integer, or None when invalid."""
    total = 0
    current = 0
    has_current = False
    after_scale = False
    for atom in atoms:
        if isinstance(atom, int):
            if has_current:
                return None
            current = atom
            has_current = True
            after_scale = False
        elif atom in _GROUP_CARDINAL_TENS:
            if has_current and current % 100 != 0:
                return None
            current += _GROUP_CARDINAL_TENS[atom]
            has_current = True
            after_scale = False
        elif atom in _GROUP_CARDINAL_UNITS:
            value = _GROUP_CARDINAL_UNITS[atom]
            if has_current and not (
                (current % 100 == 0 and value > 0)
                or (current % 100 >= 20 and current % 10 == 0 and 1 <= value <= 9)
            ):
                return None
            current += value
            has_current = True
            after_scale = False
        else:
            scale = _GROUP_CARDINAL_SCALES[atom]
            multiplier = current if has_current else 1
            if scale in (12, 100):
                if has_current and (current >= 100 or after_scale):
                    return None
                current = multiplier * scale
                has_current = True
            else:
                total += multiplier * scale
                current = 0
                has_current = False
            after_scale = True
    return total + current


def _consume_cardinal_span(tokens, start):
    """Consume the longest valid cardinal span at ``start``; return ``(value, end)`` or ``(None, start)``."""
    first = _split_cardinal_token(tokens[start])
    if first is None:
        return None, start
    best_val = _eval_cardinal_atoms(first)
    if best_val is None:
        return None, start
    atoms = list(first)
    end = start + 1
    while end < len(tokens):
        nxt = _split_cardinal_token(tokens[end])
        if nxt is None:
            break
        candidate = atoms + list(nxt)
        val = _eval_cardinal_atoms(candidate)
        if val is None:
            break
        atoms = candidate
        best_val = val
        end += 1
    return best_val, end


def _iter_unprefixed_cardinal_spans(tokens):
    """Yield ``(start, end, value)`` for maximal cardinal spans not preceded by ``number``/``unit``."""
    i = 0
    while i < len(tokens):
        value, end = _consume_cardinal_span(tokens, i)
        if value is not None:
            if not (i and tokens[i - 1] in _GROUP_COUNT_LABEL_PREFIXES):
                yield i, end, value
            i = end
        else:
            i += 1


def _has_plural_modifier(modifiers):
    """Return ``(has_plural, starts_with_plural)`` for hyphen-normalized modifier tokens."""
    has_plural = False
    starts_with_plural = False
    for start, _, value in _iter_unprefixed_cardinal_spans(modifiers):
        if value >= 2:
            has_plural = True
            if start == 0:
                starts_with_plural = True
    for i, word in enumerate(modifiers):
        if word in _GROUP_PLURAL_DETERMINERS:
            has_plural = True
            if i == 0:
                starts_with_plural = True
    return has_plural, starts_with_plural


def _normalize_group_dashes(text, *, separate_names=False):
    """Normalize spelling hyphens to ``-``; map other Unicode dashes to space when separating."""
    separator = " " if separate_names else "-"
    return "".join("-" if char in _GROUP_HYPHENS else separator if unicodedata.category(char) == "Pd" else char
                   for char in text)


def _is_hyphenated_compound_ordinal(value, part):
    """True when ``part`` completes a valid hyphenated English ordinal after ``value``."""
    if part in _GROUP_SCALE_ORDINALS:
        return True
    if part in _GROUP_UNIT_ORDINALS:
        return value >= 20 and value % 10 == 0
    if part in _GROUP_TENS_OR_TEENS_ORDINALS:
        return value % 100 == 0
    return False


def _is_hyphenated_compound_age(rest):
    """True when ``rest`` finishes a singular compound age ending in ``old``."""
    if len(rest) < 2 or rest[-1] != "old":
        return False
    prefix = rest[:-2]
    if not prefix:
        return (_consume_cardinal_span(rest, 0)[0] is None
                and rest[0] not in _GROUP_PLURAL_DETERMINERS)
    return (prefix == ["or", "so"]
            or (len(prefix) == 1 and prefix[0] in _GROUP_AGE_APPROXIMATORS))


def _iter_group_tokens(text):
    """Separate leading counts from words, keeping true hyphenated adjectives and ordinals intact."""
    for word in _GROUP_WORD_TOKEN_RE.findall(_normalize_group_dashes(text.lower(), separate_names=True)):
        parts = word.split("-")
        while len(parts) > 1:
            if parts[0] in _GROUP_PLURAL_DETERMINERS:
                if parts[0] == "many" and len(parts) == 2 and parts[1].endswith("ed"):
                    break
                yield parts[0]
                parts = parts[1:]
                continue
            value, count_end = _consume_cardinal_span(parts, 0)
            if value is None or count_end == len(parts):
                break
            rest = parts[count_end:]
            # Keep singular modifiers intact: TWO-FACED, TWENTY-FIRST(-RANKED), and (THIRTY-SOMETHING-)YEAR-OLD.
            if ((len(rest) == 1 and (rest[0].endswith("ed")
                                     or _is_hyphenated_compound_ordinal(value, rest[0])))
                    or (len(rest) == 2 and _is_hyphenated_compound_ordinal(value, rest[0])
                        and rest[1].endswith("ed"))
                    or _is_hyphenated_compound_age(rest)):
                break
            yield "-".join(parts[:count_end])
            parts = rest
        yield "-".join(parts)


def _is_cast_group_or_plural_label(name):
    """True when ``name`` denotes a group or plural collection of speakers (#3481, #3588)."""
    from speaker_identity import has_group_speaker_separator, is_group_speaker_head
    cleaned = remove_silent_word_characters((name or "").strip().upper())
    if not cleaned:
        return False
    if has_group_speaker_separator(cleaned) or _GROUP_PAREN_TAG_RE.search(cleaned):
        return True
    matches = list(_ATTESTATION_TOKEN_RE.finditer(cleaned))
    if not matches:
        return False
    tokens = [match.group(0).lower() for match in matches]
    prep_index = next((i for i, tok in enumerate(tokens) if tok in _GROUP_PREPOSITIONS), len(tokens))
    # German IN can precede a second speaker: DIE FRAU IN ROT UND EIN KIND.
    if (prep_index < len(tokens) and tokens[prep_index] == "in" and "und" in tokens[prep_index + 1:]
            and is_group_speaker_head(cleaned)):
        return True
    head_text = cleaned[:matches[prep_index].start()] if prep_index < len(tokens) else cleaned
    possessives = list(_GROUP_POSSESSIVE_RE.finditer(head_text))
    if possessives:
        if _GROUP_CROSS_POSSESSIVE_AND_RE.search(
                head_text[possessives[0].end():possessives[-1].start()]):
            return True
        head_text = head_text[possessives[-1].end():]
    if is_group_speaker_head(head_text):
        return True
    phrase = [tok.lower() for tok in _ATTESTATION_TOKEN_RE.findall(head_text)]
    if not phrase:
        return False
    if any(tok in _GROUP_EXCLUDED_PERSONAL_TITLES for tok in phrase[:-1]):
        return False
    last_word = next(word for word in reversed(head_text.split()) if _ATTESTATION_TOKEN_RE.search(word))
    head_tokens = list(_iter_group_tokens(head_text))
    modifiers = head_tokens[:-1]
    has_plural_determiner, starts_with_plural_count = _has_plural_modifier(modifiers)
    head = phrase[-1]
    if head in _GROUP_EXCLUDED_PERSONAL_TITLES and not has_plural_determiner:
        return False
    if prep_index < len(tokens) and tokens[prep_index] == "of":
        if (head in (_GROUP_PLURAL_DETERMINERS | {"most"})
                or any(end == len(head_tokens) and value >= 2
                       for _, end, value in _iter_unprefixed_cardinal_spans(head_tokens))):
            return True
    if head in _GROUP_OR_PLURAL_HEAD_WORDS:
        return True
    # Preserve name boundaries (AIDE—WES) separately from the normalized
    # count tokens. An explicit count can qualify a compound like TWO EX–MRS.
    last_word = _normalize_group_dashes(last_word, separate_names=not has_plural_determiner)
    if not has_plural_determiner:
        last_word = last_word.rsplit(" ", 1)[-1].rstrip("-")
    if not (possessives or phrase[0] in ("the", "other", "most")
            or starts_with_plural_count
            or (has_plural_determiner and (
                "-" in last_word
                or phrase[0] in _GROUP_LEADING_DETERMINERS_WITH_COUNT))):
        return False
    if len(head) >= 6 and head.endswith("men") and head not in _GROUP_SINGULAR_MEN_WORDS:
        return True
    head_len = len(last_word) if "-" in last_word and len(head) >= 2 else len(head)
    return (head_len >= 4 and head.endswith("s")
            and head not in _GROUP_SINGULAR_S_WORDS
            and head not in _GROUP_SINGULAR_S_NAMES
            and not head.endswith(_GROUP_SINGULAR_S_ENDINGS))


def _print_safe(text, *, flush=False):
    """Print ``text`` to stdout without raising UnicodeEncodeError on restricted encodings (#3350)."""
    try:
        print(text, flush=flush)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "ascii"
        print(text.encode(encoding, errors="backslashreplace").decode(encoding), flush=flush)


@functools.lru_cache(maxsize=1)
def _get_promotion_refused_pronoun_keys():
    """Return identity keys of pronouns that refused-row promotion must never promote (Rule 15)."""
    from pass_quality import (_CONTINUATION_TAG_PRONOUNS,
                              _POSSESSIVE_PRONOUNS, _TAG_OBJECT_PRONOUNS)
    return frozenset(
        _CONTINUATION_TAG_PRONOUNS
        | _TAG_OBJECT_PRONOUNS
        | _POSSESSIVE_PRONOUNS
        | _PROMOTION_REFUSED_EXTRA_PRONOUN_KEYS
    )


def _get_cast_object(pairs):
    """Keep the original JSON field precedence for an already recognized row."""
    original = dict(pairs)
    if "name" in original:
        return original
    row = {}
    for key, value in pairs:
        key = key.lower()
        if key not in ("name", "aliases"):
            continue
        if key == "aliases" and value is None:
            value = []
        if key in row and row[key] != value:
            raise ValueError("conflicting cast field")
        row[key] = value
    return row


def _reject_nonstandard_constant(token):
    raise json.JSONDecodeError("Not a JSON constant", token, 0)


_JSON_ARRAY_TOKEN = re.compile(
    r'[ \t\r\n]*(?:'
    r'(?P<string>"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*")'
    r'|(?P<number>-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
    r'|(?P<literal>true|false|null)'
    r'|(?P<punct>[{}\[\]:,])'
    r')'
)


def _is_json_array_text(text):
    """Validate RFC 8259 JSON array syntax iteratively without building containers."""
    stack, state, pos, length = [], "val", 0, len(text)
    while pos < length:
        match = _JSON_ARRAY_TOKEN.match(text, pos)
        if match is None:
            return not text[pos:].strip(" \t\r\n") and state == "after" and not stack
        pos = match.end()
        punct = match.group("punct")
        if state in ("arr_first", "val"):
            if state == "arr_first" and punct == "]":
                stack.pop()
                state = "after"
            elif punct == "[":
                stack.append("[")
                state = "arr_first"
            elif punct == "{":
                stack.append("{")
                state = "obj_first"
            elif match.group("string") is not None or match.group("number") is not None or match.group("literal") is not None:
                state = "after"
            else:
                return False
        elif state in ("obj_first", "obj_key"):
            if state == "obj_first" and punct == "}":
                stack.pop()
                state = "after"
            elif match.group("string") is not None:
                state = "colon"
            else:
                return False
        elif state == "colon":
            if punct != ":":
                return False
            state = "val"
        else:
            if not stack:
                return False
            closing = "]" if stack[-1] == "[" else "}"
            if punct == closing:
                stack.pop()
            elif punct == ",":
                state = "val" if stack[-1] == "[" else "obj_key"
            else:
                return False
    return state == "after" and not stack


def _get_cast_label(item):
    # A bracketed role or quoted nickname can start like JSON. Only reject
    # a complete encoded array or scalar here. Object strings go through the
    # object decoder even when malformed.
    try:
        loads_bounded(item, max_depth=SCRIPT_MAX_JSON_DEPTH, parse_constant=_reject_nonstandard_constant)
    except JSONDepthError:
        if not item.lstrip(" \t\r\n").startswith("[") or not _is_json_array_text(item):
            return {"name": item}
        raise ValueError("encoded cast entry is not an object") from None
    except json.JSONDecodeError:
        return {"name": item}
    raise ValueError("encoded cast entry is not an object")


def _parse_cast_value(data, *, mark_mapping_rows=False):
    """Validate and normalize one decoded JSON value into cast rows."""
    if isinstance(data, tuple):
        has_name_key = any(key.lower() == "name" for key, _ in data)
        if has_name_key:
            # Bare cast object: {"name": ..., "aliases": ...}. Refuse if another
            # key carries a list or nested object (e.g. {"NAME": "A", "roles": [...]}).
            if any(key.lower() not in ("name", "aliases") and isinstance(value, (list, tuple))
                   for key, value in data):
                raise ValueError("ambiguous cast wrapper")
            data = [data]
        else:
            lists = [(key, value) for key, value in data if isinstance(value, list)]
            if (len(lists) == 1
                    and not any(key.lower() in ("name", "aliases") or isinstance(value, tuple)
                                for key, value in data)
                    and sum(key.lower() == lists[0][0].lower() for key, _ in data) == 1):
                data = lists[0][1]
            elif (len(data) >= 2
                  and len({key.lower() for key, _ in data}) == len(data)
                  and all(key.lower() not in ("name", "aliases")
                          and get_normalized_speaker_label(key)
                          and isinstance(value, list)
                          and all(isinstance(alias, str) for alias in value)
                          for key, value in data)):
                data = [{"name": key, "aliases": value, _FROM_MAPPING_KEY: True} for key, value in data]
            else:
                raise ValueError("ambiguous cast wrapper")
    if isinstance(data, list) and data and all(isinstance(item, str) for item in data):
        strings = [item for item in data if isinstance(item, str)]
        if any(item.lstrip().startswith("{") for item in strings):
            data = [loads_bounded(item, max_depth=SCRIPT_MAX_JSON_DEPTH, object_pairs_hook=tuple) for item in strings]
        else:
            data = [_get_cast_label(item) for item in strings]
    elif (isinstance(data, list) and data and isinstance(data[0], str)
          and any(isinstance(item, list) for item in data)
          and all(isinstance(item, (str, list)) for item in data)):
        # Flat alternating list: ["NAME", ["ALIAS"], ...].
        rows = []
        expect_aliases_ok = False
        for item in data:
            if isinstance(item, str):
                if item.lstrip().startswith("{"):
                    raise ValueError("reply is not a list of {name, aliases}")
                row = _get_cast_label(item)
                row["aliases"] = []
                rows.append(row)
                expect_aliases_ok = True
            else:
                if not expect_aliases_ok or not all(isinstance(a, str) for a in item):
                    raise ValueError("reply is not a list of {name, aliases}")
                rows[-1]["aliases"] = item
                expect_aliases_ok = False
        data = rows
    if isinstance(data, list) and all(isinstance(item, tuple) for item in data):
        data = [_get_cast_object(item) for item in data]
    if not isinstance(data, list) or not all(
            isinstance(x, dict) and isinstance(x.get("name"), str)
            and _is_utf8_encodable(x["name"])
            and get_normalized_speaker_label(x["name"])
            and (x.get("aliases") is None or (
                isinstance(x["aliases"], list)
                and all(isinstance(a, str) and _is_utf8_encodable(a) for a in x["aliases"])))
            for x in data):
        raise ValueError("reply is not a list of {name, aliases}")
    parsed = []
    for x in data:
        raw_aliases = x.get("aliases")
        aliases = raw_aliases if isinstance(raw_aliases, list) else []
        row = {"name": str(x["name"]).strip().upper(),
               "aliases": [str(a).strip().upper() for a in aliases
                           if get_normalized_speaker_label(a)]}
        if mark_mapping_rows and x.get(_FROM_MAPPING_KEY):
            row[_FROM_MAPPING_KEY] = True
        parsed.append(row)
    return parsed


def parse_cast_list(content, *, _mark_mapping_rows=False):
    """The JSON list from a reply, with or without a code fence; raises if there is none."""
    raw = (content or "").strip()
    fence_match = re.match(r"^```(?:json)?\s*", raw)
    fenced = fence_match is not None
    text = raw[fence_match.end():] if fenced else raw
    # Preserve object pairs until we know which objects are cast rows.
    # This also keeps two lists under the same wrapper key ambiguous.
    check_json_depth(text, SCRIPT_MAX_JSON_DEPTH)
    decoder = json.JSONDecoder(object_pairs_hook=tuple)
    rows = []
    pos = 0
    while True:
        value, pos = decoder.raw_decode(text, pos)
        rows.extend(_parse_cast_value(value, mark_mapping_rows=_mark_mapping_rows))
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if fenced and text.startswith("```", pos):
            pos += 3
            fenced = False
            while pos < len(text) and text[pos].isspace():
                pos += 1
        if pos >= len(text):
            break
        if text[pos] in "{[":
            continue
        if text[pos] in ',}]"' or text.startswith("```", pos):
            raise json.JSONDecodeError("Extra data", text, pos)
        break
    return rows


def _is_private_dropped_alias_reason(reason):
    return (reason.startswith(("not attested", "canonical name not attested"))
            or reason == "its character's name is not attested")

"""Bounded ordered transcript evidence; ASR discrepancies are not acoustic truth."""
from collections import Counter
import difflib
import hashlib
from itertools import pairwise
import re
from typing import NamedTuple
import unicodedata

from silent_word_characters import map_word_boundaries_to_spaces, remove_silent_word_characters
from speech_numbers import _SPOKEN_CURRENCIES
from speech_policy import (ELONGATION_CHARS, SCENE_BREAK_CHARS, SCENE_BREAK_MARKER,
                           _ROW_OR_HEART_RE, extract_delivery_cues, get_divider_text)
from word_timing import get_word_tokens

# Exact word-boundary resplit and internal repeated/dropped/junk candidate checks
# adapt ideas from bohdan-natsevych/alexandria-audiobook (drama3, app/clip_check.py),
# MIT License, Copyright (c) 2026 Finrandojin. They run on the single alignment
# below rather than a second alignment pass.

MAX_TEXT = 20000
MAX_TOKENS = 2048
MAX_CELLS = 1048576
MAX_BLOCKS = 32
MAX_SNIPPET = 160
_REPEATED_PHRASE_MIN_WORDS = 3
_DROPPED_PHRASE_MIN_WORDS = 2
_DROPPED_PHRASE_MIN_LETTERS = 8
_DROPPED_DIGIT_GAP_MAX_WORDS = 4
_JUNK_WORD_MIN_LETTERS = 3
_AMOUNT_SCALES = frozenset(('hundred', 'thousand', 'million', 'billion', 'trillion'))
_SHORT_AMOUNT_SCALES = frozenset(('k', 'm', 'b', 'bn'))
_SCALED_DIGITS = re.compile(rf'(\d+)(?:{"|".join(sorted(_SHORT_AMOUNT_SCALES))})')
_FRACTION_SLASHES = ('/', '⁄', '∕', '／')
_DIGIT_SEPARATORS = ('.', ',', ':', '∶', '：', '٫', '٬', '．', '，')
_DIGIT_WIDTH_VARIANTS = str.maketrans('０１２３４５６７８９．，：', '0123456789.,:')
_RANGE_DASHES = '-‐‑‒–'
_RANGE_DASH = re.compile(rf'(?<=\d)\s*([{_RANGE_DASHES}])\s*(?=\d)')
_READING_COMMAS = ',，،、'
_READING_JOINERS = "\t'’ʼ#" + _READING_COMMAS
_UNIT_FRACTIONS = frozenset(('half', 'quarter'))
_DENOMINATIONS = frozenset(('dollar', 'dollars', 'cent', 'cents', 'pound', 'pounds', 'pence', 'euro', 'euros'))
_WRAPPED_DENOMINATIONS = _DENOMINATIONS | {'british pound', 'british pounds'}
_CURRENCY_UNITS = _DENOMINATIONS | {'percent', 'degree', 'degrees'}
# Use the longest known code per denomination so CA$, C$ and CAD$ agree.
_DOLLAR_CODES = {_SPOKEN_CURRENCIES[code].casefold(): code for code in sorted(_SPOKEN_CURRENCIES, key=len)}
_DOLLAR_NAMES = frozenset(_DOLLAR_CODES)
# Keep the existing comparison keys when a recognizer writes an ISO code.
_DOLLAR_PREFIX_NAMES = _SPOKEN_CURRENCIES | {
    code + 'D': _SPOKEN_CURRENCIES[code] for code in ('US', 'AU', 'NZ', 'HK', 'SG')}
_DOLLAR_PREFIX_NAMES['TWD'] = _SPOKEN_CURRENCIES['NT']
_DOLLAR_QUALIFIERS = {spelling: name.casefold()
                      for code, name in _DOLLAR_PREFIX_NAMES.items() if len(code) > 1
                      for dotted in ('.'.join(code.casefold()),)
                      for spelling in (code.casefold(), dotted, dotted + '.')}
_DOLLAR_QUALIFIERS['united states'] = _SPOKEN_CURRENCIES['US'].casefold()
# Tab and Unicode space separators can occur inside an amount. A line break ends it.
_AMOUNT_SPACES = '\t \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000'
_AMOUNT_SPACE = f'[{_AMOUNT_SPACES}]'
_INTERNAL_FRACTION_SLASH = re.compile(
    rf'(?<=\d){_AMOUNT_SPACE}*([{"".join(_FRACTION_SLASHES)}]){_AMOUNT_SPACE}*(?=\d)')
# Keep even a long run of attached initials together. Across spaces, only
# scan the two or three initials that can spell a known currency code.
_DOLLAR_PREFIX = re.compile(rf'(?<![\w.])((?:(?:[^\W_]\.)+|(?:[^\W_]\.{_AMOUNT_SPACE}*){{1,2}})'
                            rf'[^\W_]\.?{_AMOUNT_SPACE}*|[^\W_]{{2,3}}{_AMOUNT_SPACE}+|[^\W_]+)\$')
_CURRENCY_SIGNS = ('$', '£', '€')
_CURRENCY_WIDTH_VARIANTS = str.maketrans('＄﹩￡', '$$£')
_NEGATIVE_AMOUNT_SIGNS = '-−－﹣'
_POSITIVE_AMOUNT_SIGNS = '+＋﹢'
_UNCERTAIN_AMOUNT_SIGNS = '±∓~～≈≃≅<>≤≥'
_AMOUNT_SYMBOL_SIGNS = _NEGATIVE_AMOUNT_SIGNS + _POSITIVE_AMOUNT_SIGNS + _UNCERTAIN_AMOUNT_SIGNS
_PERCENT_SIGNS = '%％٪‰‱'
_AMOUNT_SUFFIX = re.compile(
    rf'[{_NEGATIVE_AMOUNT_SIGNS}]|{_AMOUNT_SPACE}*([{_POSITIVE_AMOUNT_SIGNS}{_UNCERTAIN_AMOUNT_SIGNS}{_PERCENT_SIGNS}])')
_AMOUNT_SIGNS = dict.fromkeys((*_NEGATIVE_AMOUNT_SIGNS, 'minus', 'negative'), '-') | dict.fromkeys(
    (*_POSITIVE_AMOUNT_SIGNS, 'plus', 'positive'), '+') | {sign: sign for sign in _UNCERTAIN_AMOUNT_SIGNS}
_AMOUNT_SIGN_WORDS = '|'.join(sign for sign in _AMOUNT_SIGNS if sign.isalpha())
_SIGNED_RANGE_DASHES = _RANGE_DASHES + '—−－﹣'
_RANGE_WORDS = ('to', 'through', 'thru')
_RANGE_WORD_GAP = re.compile(rf'{_AMOUNT_SPACE}+(?ai:{"|".join(_RANGE_WORDS)}){_AMOUNT_SPACE}+')
_RANGE_CURRENCY_PREFIX = (rf'(?:[{_AMOUNT_SYMBOL_SIGNS}]{_AMOUNT_SPACE}*)?[{"".join(_CURRENCY_SIGNS)}]'
                          rf'(?:{_AMOUNT_SPACE}*[{_AMOUNT_SYMBOL_SIGNS}])?')
_CURRENCY_WORD_RANGE = re.compile(_RANGE_WORD_GAP.pattern + _RANGE_CURRENCY_PREFIX + _AMOUNT_SPACE + '*')
_CURRENCY_DASH_RANGE = re.compile(rf'[{_SIGNED_RANGE_DASHES}]{_AMOUNT_SPACE}*{_RANGE_CURRENCY_PREFIX}')
# Use one grammar for finding the endpoint and checking its sign in a unit reading.
_SIGNED_RANGE_GAP = re.compile(
    rf'(?:{_AMOUNT_SPACE}*([{_SIGNED_RANGE_DASHES}]){_AMOUNT_SPACE}*|{_RANGE_WORD_GAP.pattern})'
    rf'([{_AMOUNT_SYMBOL_SIGNS}]|(?ai:{_AMOUNT_SIGN_WORDS})(?={_AMOUNT_SPACE})){_AMOUNT_SPACE}*')
_SIGNED_RANGE = re.compile(rf'(?<=\d){_SIGNED_RANGE_GAP.pattern}(?=\d)')
_CURRENCY_MODIFIERS = frozenset(word for name in _DOLLAR_NAMES for word in name.split()) | {'british'}
_CURRENCY_UNIT_WORDS = _CURRENCY_UNITS | _CURRENCY_MODIFIERS
_KNOWN_WORD_BOUNDARY_VARIANTS = frozenset((
    (('all', 'right'), ('alright',)),
    (('alright',), ('all', 'right')),
))
# Contractions written out, so "do not" and "don't" have the same letters. The
# endings 'd and 's have two readings each, so there are two passes.
_IRREGULAR_CONTRACTIONS = {
    "won't": 'willnot', "can't": 'cannot', "shan't": 'shallnot', "let's": 'letus',
}
_CONTRACTION_ENDINGS = tuple(
    {"n't": 'not', "'m": 'am', "'re": 'are', "'ve": 'have', "'ll": 'will', **unclear}
    for unclear in ({"'d": 'would', "'s": 'is'}, {"'d": 'had', "'s": 'has'}))
# Whisper writes a sound it did not take for speech as [Music], (sighs) or *laughs*.
_NOTE_WRAPPERS = {'(': ')', '[': ']', '（': '）', '［': '］', '*': '*'}
# Authored brackets can contain prose. Only a named stage cue can sit inside a currency reading.
_STAGE_CUE = re.compile('|'.join(re.escape(a) + r'[ \t]{0,32}(?:music|pause|laughs|laughter|sighs|applause)\.?[ \t]{0,32}'
                                 + re.escape(b) for a, b in _NOTE_WRAPPERS.items()), re.IGNORECASE)
_SOUND_NOTE = re.compile(r'\[[^\[\]]{1,80}\]|\([^()]{1,80}\)|\*[^*]{1,80}\*|' + _STAGE_CUE.pattern, re.IGNORECASE)
_SILENT_FORMAT = dict.fromkeys(map(ord, '\u061c\u200c\u200d\u200e\u200f\ufeff\u206a\u206b\u206c\u206d\u206e\u206f'))
_READING_TRANSLATION = _SILENT_FORMAT | _CURRENCY_WIDTH_VARIANTS
_DIRECTION_SPAN_CONTROLS = re.compile(r'[\u202a-\u202e\u2066-\u2069]')
_DIRECTION_SPAN_END = {
    **dict.fromkeys('\u202a\u202b\u202d\u202e', '\u202c'),
    **dict.fromkeys('\u2066\u2067\u2068', '\u2069'),
}
_ATTACHED_REFERENCE_MARK = re.compile(r'(?<=\w)[†‡]+(?=[\s,，、،()\[\]（）［］])')
_ELONGATION = re.compile(r'(?<=\w)[' + re.escape(''.join(sorted(ELONGATION_CHARS))) + r']+')
_NUMBER_WORDS = frozenset(('zero one two three four five six seven eight nine ten eleven twelve '
    'thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty '
    'seventy eighty ninety hundred thousand million billion first second third fourth fifth sixth '
    'seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth '
    'seventeenth eighteenth nineteenth twentieth thirtieth fortieth fiftieth sixtieth seventieth '
    'eightieth ninetieth hundredth thousandth millionth billionth half quarter point').split())
_AMOUNT_WORDS = _NUMBER_WORDS | _AMOUNT_SCALES
_COMMON_FUNCTION_WORDS = frozenset("""
a an the and or but nor so yet for of to in on at by from with without into onto upon
is am are was were be been being have has had having do does did doing will would shall should
can could may might must
i me my mine myself you your yours yourself he him his himself she her hers herself
it its itself we us our ours ourselves they them their theirs themselves
this that these those there here who whom whose which what when where why how
not no yes if then than as because while although though until unless since whether
all any both each few more most other some such only own same too very just also even ever never
always please thanks thank hello hi hey oh ah um umm hmm huh eh well okay ok like yeah alright
uhh err ugh mhm yep yup nope nah hmph phew wow whoa oops
right know mean much watching subscribe subscribed subtitle subtitles transcription bye goodbye
dont isnt arent wasnt werent doesnt didnt wouldnt couldnt shouldnt im ive id
youre theyre weve hes shes thats theres whats youve theyve whos heres wheres whens hows
theyd youd theyll youll itll itd thatll thatd wouldve couldve shouldve havent hasnt hadnt mustnt neednt aint oclock maam
и в не на что это как но он она они мы вы его её ее их из по от для или был была было были
быть чтобы когда только уже ещё еще очень меня тебя здесь сейчас потом может можно через
после перед при без под над про за до со о об к у с а же ли бы да нет ну вот так там тут
все всё эээ ага угу ладно
""".split())
# Keep apostrophes intact for contractions whose unpunctuated spelling is a
# different English word (he'd/hed, she'd/shed, we'd/wed, he'll/hell,
# she'll/shell, i'll/ill, won't/wont, can't/cant, let's/lets, why's/whys, shan't).
_APOSTROPHE_FUNCTION_WORDS = frozenset((
    "he'd", "she'd", "we'd", "he'll", "she'll", "i'll",
    "won't", "can't", "let's", "why's", "shan't",
))
# Non-English Latin function words stay scoped by language so tokens like
# German die/war/man or French/Spanish son/pour/par/con/sin/sus/era never hide
# real English content-word insertions.
_LANGUAGE_FUNCTION_WORDS = {
    'de': frozenset("""
der die das und nicht ich sie ein eine einen einem einer ist sind war waren mit auf für von
dem den des sich auch noch nach aber oder wie wenn dass wir ihr ihre mein meine sein seine
durch unter über schon wieder immer doch hier jetzt heute kann können hatte haben wird wurde
zum zur beim vom ohne gegen zwischen zu im am als es er um bei aus an so man
äh ähm tja nein doch ja mal halt eben
""".split()),
    'fr': frozenset("""
les des une un dans pour avec plus mais comme tout tous cette sont était étaient elle nous
vous ils elles leur leurs mon ton son notre votre qui que quoi dont où sur sous chez sans vers
entre aussi très bien encore toujours jamais rien peut pouvait fait être avoir pas est aux ces
par peu depuis avant après maintenant le la de du et ou à en se ce il je ne si me te lui y
euh ben bah oui non bon bref
""".split()),
    'es': frozenset("""
los las una un unos unas del con por para pero como más muy todo toda todos todas esta este
estos estas ese esa esos esas ella ellos ellas nosotros ustedes cuando donde porque aunque
hasta desde sobre entre hacia también siempre nunca nada algo quien tiene tienen estaba estaban
había puede pueden podemos ahora antes después mientras sin sus qué está están era fueron
el la de en y a que se lo su al es no pues bueno vale claro
""".split()),
}
_LANGUAGE_ALIASES = {
    'de': 'de', 'german': 'de',
    'fr': 'fr', 'french': 'fr',
    'es': 'es', 'spanish': 'es',
}


def _get_function_words(language=None):
    code = _LANGUAGE_ALIASES.get(language.casefold()) if isinstance(language, str) else None
    extra = _LANGUAGE_FUNCTION_WORDS.get(code) if code is not None else None
    if extra is None:
        return _COMMON_FUNCTION_WORDS
    return _COMMON_FUNCTION_WORDS | extra


def _get_word_characters(tokens):
    return ''.join(char for token in tokens for char in token
                   if char.isalnum() or unicodedata.category(char) in ('Mn', 'Mc'))


def _has_alnum(token):
    return any(char.isalnum() for char in token)


def _get_written_out(token, endings):
    if token in _IRREGULAR_CONTRACTIONS:
        return _IRREGULAR_CONTRACTIONS[token]
    for ending, word in endings.items():
        if token.endswith(ending):
            return token[:-len(ending)] + word
    return token


def _get_contraction_readings(tokens):
    return {_get_word_characters(_get_written_out(token, endings) for token in tokens)
            for endings in _CONTRACTION_ENDINGS}


def _is_word_boundary_resplit(reference, hypothesis):
    """Return True only for exact word-boundary splits, merges, or contractions.

    Rejecting edit tolerance prevents whole short-word substitutions (such as
    negation, tense, name, Roman-numeral, or CJK swaps) and DP tie-break
    deletions from masquerading as boundary normalization. Digits, tokens
    without alphanumeric characters, and leading or trailing underscores are
    rejected. Contraction tokens expand instead of stripping apostrophes so
    distinct words such as "he'll"/"hell" or "we're"/"were" never match.
    """
    if not reference or not hypothesis or _has_digit(reference + hypothesis):
        return False
    if (tuple(reference), tuple(hypothesis)) in _KNOWN_WORD_BOUNDARY_VARIANTS:
        return True
    if any(not _has_alnum(token) or token.startswith('_') or token.endswith('_')
           for token in reference + hypothesis):
        return False
    if not any("'" in token for token in reference + hypothesis):
        return _get_word_characters(reference) == _get_word_characters(hypothesis)
    return bool(_get_contraction_readings(reference) & _get_contraction_readings(hypothesis))


def _is_junk_candidate_word(word, expected_counts, function_words):
    return (word not in expected_counts
            and len(_get_word_characters([word])) >= _JUNK_WORD_MIN_LETTERS
            and word not in _APOSTROPHE_FUNCTION_WORDS
            and word.replace("'", '') not in function_words)


def _is_after_scaled_amount(wanted, index):
    start = index
    while start and wanted[start - 1] in _AMOUNT_SCALES:
        start -= 1
    return 0 < start < index and _has_digit([wanted[start - 1]])


def _get_reading_text(text):
    """Fold silent notation before assigning comparison offsets. Keep unpaired controls."""
    text = map_word_boundaries_to_spaces(remove_silent_word_characters(text)).translate(_READING_TRANSLATION)
    pending, isolates, paired = [], [], set()
    for match in _DIRECTION_SPAN_CONTROLS.finditer(text):
        char = match[0]
        closer = _DIRECTION_SPAN_END.get(char)
        if closer:
            if closer == '\u2069':
                isolates.append(len(pending))
            pending.append((match.start(), closer))
        elif char == '\u2069':
            if isolates:
                # A PDI closes its isolate and every embedding inside it.
                start = isolates.pop()
                paired.add(match.start())
                paired.update(position for position, _ in pending[start:])
                del pending[start:]
        elif pending and pending[-1][1] == char:
            start, _ = pending.pop()
            paired.update((start, match.start()))
    if paired:
        text = ''.join(char for index, char in enumerate(text) if index not in paired)
    return _ATTACHED_REFERENCE_MARK.sub('', _ELONGATION.sub('', text))


def _get_signed_range_signs(text):
    """Bind an explicit endpoint sign to its position among the digits."""
    signs = []
    count = previous_end = 0
    for match in _SIGNED_RANGE.finditer(text):
        count += sum(char.isdecimal() for char in text[previous_end:match.start()])
        signs.append((count, _AMOUNT_SIGNS[match[2].casefold()]))
        previous_end = match.end()
    return signs


def _has_reading_break(text, start, stop, *, skip_sound_notes=False, currency_unit_at=None,
                       allow_signed_ranges=False):
    """Only known reading characters may join the words of a spoken unit or hashtag."""
    gap = text[start:stop]
    if skip_sound_notes:
        gap = _SOUND_NOTE.sub(lambda m: ' ' * len(m[0]), gap)
    gap = map_word_boundaries_to_spaces(gap)
    range_dashes = {m.start(1) for m in _RANGE_DASH.finditer(gap)}
    fraction_slashes = ({m.start(1) for m in _INTERNAL_FRACTION_SLASH.finditer(gap)}
                        if currency_unit_at is not None else set())
    if allow_signed_ranges:
        for match in _SIGNED_RANGE.finditer(gap):
            range_dashes.update(match.start(i) for i, mark in enumerate(match.groups(), 1) if mark)
    for index, char in enumerate(gap):
        category = unicodedata.category(char)
        if category[0] in 'LNM' or category in ('Zs', 'Sc') or char in _READING_JOINERS:
            continue
        if 0 < index < len(gap) - 1:
            left, right = gap[index - 1], gap[index + 1]
            if (index in range_dashes or index in fraction_slashes
                    or (char == '.' and left.isdecimal() and right.isdecimal())):
                continue
            if (currency_unit_at is not None and char in _DIGIT_SEPARATORS
                    and left.isdigit() and right.isdigit()):
                continue
            if left.isalnum() and right.isalnum():
                if currency_unit_at is None and char == '–':
                    continue
                # Allow "twenty-five" inside the amount. A dash into the denomination separates clauses.
                if char in '-‐‑' and (currency_unit_at is None or index + 1 < currency_unit_at):
                    continue
        return True
    return False


def _get_spoken_amount_rows(side, stop):
    positions = [i for i in range(stop) if not side.notes[i]]
    # In "5 to CAD $6" the range separator ends at the start of the code.
    prefixes = {}
    if side.prefixes:
        spoken = {pos: i for i, pos in enumerate(positions)}
        prefixes = {spoken[end]: spoken[start] for end, (start, _) in side.prefixes.items()
                    if end in spoken and start in spoken}
    return positions, [side.rows[i] for i in positions], prefixes


def _is_amount_spacing(gap):
    return bool(gap) and not gap.strip(_AMOUNT_SPACES)


def _is_vulgar_fraction(char):
    return len(char) == 1 and unicodedata.decomposition(char).startswith('<fraction>')


def _get_amount_digits(word):
    """Keep an attached scale or fraction in the token, but count only its digits."""
    if word.isdigit():
        return word
    if word[:-1].isdigit() and _is_vulgar_fraction(word[-1]):
        return word[:-1]
    scaled = _SCALED_DIGITS.fullmatch(word)
    return scaled[1] if scaled else ''


def _is_amount_word(word):
    return word.isnumeric() or word in _AMOUNT_WORDS or bool(_SCALED_DIGITS.fullmatch(word))


def _get_amount_rows(rows):
    # Fold only number tokens. A width change inside an identifier or currency
    # code must remain visible, and the offsets still point into the input.
    return [(word.translate(_DIGIT_WIDTH_VARIANTS) if _is_amount_word(word) else word, start, end)
            for word, start, end in rows]


def _get_short_digit_groups(text, rows):
    """Find two-digit groups that lead to a three-digit final group."""
    groups = set()
    has_group_to_right = False
    for i in range(len(rows) - 1, 0, -1):
        word, start, _ = rows[i]
        prior, _, end = rows[i - 1]
        digits = _get_amount_digits(word)
        grouped = prior.isdigit() and _is_amount_spacing(text[end:start])
        if grouped and len(digits) == 2 and has_group_to_right:
            groups.add(i)
        else:
            has_group_to_right = grouped and len(digits) == 3
    return groups


def _get_currency_amount_start(side, index, break_positions):
    """Locate the amount before deciding whether a dash breaks the reading."""
    if not index:
        return None
    last = side.rows[index - 1][0]
    if not (_is_amount_word(last) or last in _SHORT_AMOUNT_SCALES):
        return None
    positions, rows, prefixes = _get_spoken_amount_rows(side, index)
    short_groups = _get_short_digit_groups(side.text, rows)
    amount = len(rows) - 1
    while amount:
        # A spoken unit can belong to the second symbol in "€5–£6".
        # The amount comparison still checks the entire range.
        if _get_currency_symbol(side, positions[amount]):
            break
        prior = _get_amount_predecessor(side.text, rows, amount, short_groups, prefixes,
                                        projected_break=positions[amount] in break_positions)
        if prior == amount:
            break
        amount = prior
    if not _is_amount_start(rows, amount) or rows[amount][0] in _AMOUNT_SCALES:
        return None
    return positions[amount]


def _get_digit_separator(gap, word, *, short_group):
    """Use the same digit boundaries to find and compare complete amounts."""
    if gap in _DIGIT_SEPARATORS:
        return gap.translate(_DIGIT_WIDTH_VARIANTS)
    # A masked sound note leaves several spaces between groups.
    if (len(word) == 3 or short_group) and _is_amount_spacing(gap):
        return ' '
    separator = gap.strip(_AMOUNT_SPACES)
    if separator in _FRACTION_SLASHES:
        return '/'
    if _CURRENCY_DASH_RANGE.fullmatch(separator):
        return separator
    signed_range = _SIGNED_RANGE_GAP.fullmatch(separator)
    if signed_range:
        return '-' + _AMOUNT_SIGNS[signed_range[2].casefold()]
    if separator in ('−', '－', '﹣') or len(separator) > 1 and all(
            c == '−' or unicodedata.category(c) == 'Pd' for c in separator):
        return separator
    return None


def _get_amount_predecessor(text, rows, index, short_groups, prefixes, *, projected_break=False):
    word = rows[index][0]
    endpoint = prefixes.get(index, index)
    if not endpoint:
        return index
    start = rows[endpoint][1]
    prior, _, end = rows[endpoint - 1]
    gap = text[end:start]
    if endpoint == index and prior.isdigit():
        digits = _get_amount_digits(word)
        if digits:
            if _get_digit_separator(gap, digits, short_group=index in short_groups) is not None:
                return index - 1
            if index + 1 < len(rows) and _is_amount_spacing(gap):
                following, following_start, _ = rows[index + 1]
                slash = text[rows[index][2]:following_start].strip(_AMOUNT_SPACES)
                if following.isdigit() and slash in _FRACTION_SLASHES:
                    return index - 1
        if _is_amount_spacing(gap) and (word in _SHORT_AMOUNT_SCALES or _is_vulgar_fraction(word)):
            return index - 1
    if _is_amount_word(word) and _is_amount_start(rows, endpoint - 1):
        between = gap.strip(_AMOUNT_SPACES)
        if (_CURRENCY_DASH_RANGE.fullmatch(between)
                or len(between) == 1 and between in _SIGNED_RANGE_DASHES):
            return endpoint - 1
    if _is_amount_word(word) and endpoint >= 2 and (
            prior in _RANGE_WORDS or prior in _AMOUNT_SIGNS):
        # A range has up to two intervening words, as in "5 to minus 6".
        left = endpoint - 2
        if prior in _AMOUNT_SIGNS and left and rows[left][0] in _RANGE_WORDS:
            left -= 1
        if _is_amount_start(rows, left):
            between = text[rows[left][2]:start]
            if (_RANGE_WORD_GAP.fullmatch(between) or _SIGNED_RANGE_GAP.fullmatch(between)
                    or _CURRENCY_WORD_RANGE.fullmatch(between)):
                return left
    if endpoint != index:
        return index
    # Keep the entire scale phrase so the reading check can see a break
    # between the number and "million".
    dash = gap.strip()
    if any(c != '−' and unicodedata.category(c) != 'Pd' for c in dash):
        return index
    if word.isdecimal() and prior.isdecimal() and (dash or projected_break):
        return index - 1
    if prior == 'a':
        joins = word in _AMOUNT_SCALES or word in _UNIT_FRACTIONS
    elif prior == 'and':
        # Require a scale on the left or a fraction on the right.
        fraction = word == 'a' and index + 1 < len(rows) and rows[index + 1][0] in _UNIT_FRACTIONS
        joins = index >= 2 and (fraction or rows[index - 2][0] in _AMOUNT_SCALES)
    elif word == 'a' and prior not in _UNIT_FRACTIONS:
        joins = False
    elif prior.isnumeric():
        joins = word in _AMOUNT_SCALES or word == 'and'
    else:
        joins = prior in _AMOUNT_WORDS
    return index - 1 if joins else index


class _ReadingSide(NamedTuple):
    text: str
    rows: list[tuple[str, int, int]]
    notes: list[bool]
    prefixes: dict[int, tuple[int, str | None]]


class _CurrencyConflict(NamedTuple):
    amount: int
    observed_sign: str
    negative: bool = False


def _is_wrapped_signed_currency(content):
    """Distinguish a complete signed reading like (minus 5 euros) from a sound note."""
    if not any(mark in content for mark in _AMOUNT_SIGNS):
        return False
    rows = get_word_tokens(content)
    side = _ReadingSide(content, rows, [False] * len(rows), _get_dollar_prefixes(content, rows))
    for index, amount in _get_currency_amounts(side).items():
        first = side.prefixes.get(index, (index, None))[0]
        if not amount.sign or first and (first != 1 or rows[0][0] not in _AMOUNT_SIGNS):
            continue
        if amount.last == len(rows) - 1:
            return bool(_get_currency_symbol(side, index))
        name = ' '.join(row[0] for row in rows[amount.last + 1:-1])
        return bool(_get_spoken_currency_symbol(rows[-1][0], name))
    return False


def _get_reading_side(text, rows, notes):
    """Keep comparison offsets while excluding punctuation inside silent cues."""
    def mask_note(match):
        # A transcript can wrap the entire denomination, as in "(U.S. dollars)".
        content = ' '.join(match[0][1:-1].casefold().split())
        if content in _WRAPPED_DENOMINATIONS or (match[0][0] == '(' and _is_wrapped_signed_currency(content)):
            return match[0]
        parts = content.rsplit(None, 1)
        if (len(parts) == 2 and parts[1] in ('dollar', 'dollars')
                and (parts[0] in _DOLLAR_QUALIFIERS or parts[0] in _DOLLAR_NAMES)):
            return match[0]
        return ' ' * len(match[0])

    masked = notes.sub(mask_note, text)
    flags = [masked[start] == ' ' for _, start, _ in rows]
    return _ReadingSide(masked, rows, flags, _get_dollar_prefixes(masked, rows, flags))


def _is_amount_start(rows, index):
    word = rows[index][0]
    return (_is_amount_word(word) or
            (word == 'a' and index + 1 < len(rows) and rows[index + 1][0] in _AMOUNT_SCALES | _UNIT_FRACTIONS))


def _get_dollar_prefixes(text, rows, notes=()):
    """Map the first amount token to its code span and spoken denomination."""
    if '$' not in text:
        return {}
    starts = {start: i for i, (_, start, _) in enumerate(rows)}
    # Match initials without their marks, then read the original code. A
    # marked initial stays part of the prefix but cannot identify a currency.
    offsets = [i for i, char in enumerate(text) if unicodedata.category(char)[0] != 'M']
    unmarked = text if len(offsets) == len(text) else ''.join(text[i] for i in offsets)
    prefixes = {}
    for match in _DOLLAR_PREFIX.finditer(unmarked):
        start = offsets[match.start()]
        if start not in starts:
            continue
        first = starts[start]
        symbol_offset = offsets[match.end() - 1]
        spelling = text[start:symbol_offset]
        code = spelling.rstrip()
        if code != spelling and '.' not in code:
            # Ordinary words such as "us" and "PAY" can precede a bare dollar sign.
            # MXN identifies pesos, so the dollar sign cannot stand on its own.
            if not code.isupper() or (code.isascii() and code not in _DOLLAR_PREFIX_NAMES and code != 'MXN'):
                continue
        end = first + len(code.rstrip('.').split('.'))
        while end < len(notes) and notes[end]:
            end += 1
        if end >= len(rows) or not _is_amount_start(rows, end):
            continue
        # Check the original spelling before a case fold can turn ſ into s.
        if not code.isascii():
            prefixes[end] = first, None
        elif '.' in code:
            prefixes[end] = first, _DOLLAR_QUALIFIERS.get(code.casefold())
        else:
            # Preserve case-insensitive attached spellings from speech preparation.
            # Additional ISO codes need their uppercase spelling.
            name = _DOLLAR_PREFIX_NAMES.get(code) or _SPOKEN_CURRENCIES.get(code.upper())
            prefixes[end] = first, name.casefold() if name else None
    return prefixes


def _get_dollar_prefix_reading(side, first, end):
    # Even an unknown code belongs to the amount. It cannot identify a currency.
    if end in side.prefixes and side.prefixes[end][0] == first:
        return 'numeric_normalization' if side.prefixes[end][1] else 'unknown_currency_prefix'
    return None


def _get_reading_keys(words, prefixes):
    # Do not align the initials in "U.S.$5" with the unit after "5" instead
    # of aligning the amount. Keep the original token coordinates for evidence.
    if not prefixes:
        return words
    keys = words.copy()
    for end, (start, _) in prefixes.items():
        for i in range(start, end):
            keys[i] = '$' + words[i]
    return keys


def _get_amount_prefix(side, index):
    boundary = _get_boundary_before_cues(side, index)
    previous_end = side.rows[boundary - 1][2] if boundary else 0
    # The currency symbol and the amount sign can have spaces on either side.
    prefix = side.text[previous_end:side.rows[index][1]].rstrip(_AMOUNT_SPACES)
    if prefix[-1:] in _AMOUNT_SIGNS:
        prefix = prefix[:-1].rstrip(_AMOUNT_SPACES)
    return prefix


def _get_currency_symbol(side, index):
    prefix = _get_amount_prefix(side, index)
    symbol = prefix[-1:]
    if symbol == '$' and index in side.prefixes:
        name = side.prefixes[index][1]
        # An unrecognized prefix, e.g. R$, is distinct from a bare dollar sign.
        return _DOLLAR_CODES[name] + '$' if name else None
    # A token ending in a combining mark can extend past the regex match.
    if index and prefix in ('$', '.$'):
        return None
    return symbol if symbol in _CURRENCY_SIGNS else None


def _is_currency_conflict(expected, observed):
    if not expected or not observed or expected == observed:
        return False
    # A bare dollar sign leaves the country unspecified.
    return not ('$' in (expected, observed) and expected.endswith('$') and observed.endswith('$'))


class _CurrencyAmount(NamedTuple):
    last: int
    words: tuple[str, ...]
    separators: tuple[tuple[int, str], ...]
    sign: str


def _get_amount_sign(side, index):
    prefix_index = side.prefixes.get(index, (index, None))[0]
    previous = _get_boundary_before_cues(side, prefix_index) - 1
    previous_end = side.rows[previous][2] if previous >= 0 else 0
    prefix = side.text[previous_end:side.rows[index][1]].rstrip(_AMOUNT_SPACES)
    # An explicit sign on the digits does not cancel a qualifier before the symbol.
    for mark in prefix:
        if mark in _UNCERTAIN_AMOUNT_SIGNS:
            return mark
    # Check for a sign next to the number or just before the currency.
    if prefix[-1:] not in _AMOUNT_SIGNS:
        if prefix_index != index:
            prefix = side.text[previous_end:side.rows[prefix_index][1]].rstrip(_AMOUNT_SPACES)
        elif prefix[-1:] in _CURRENCY_SIGNS:
            prefix = prefix[:-1].rstrip(_AMOUNT_SPACES)
    # A hyphen attached to the preceding word ("paid-€5") is not a sign.
    if prefix == '-' and previous >= 0:
        return ''
    if not prefix and previous >= 0:
        return _AMOUNT_SIGNS.get(side.rows[previous][0], '')
    return _AMOUNT_SIGNS.get(prefix[-1:], '')


def _get_amount_suffix(text, end):
    match = _AMOUNT_SUFFIX.match(text, end)
    if not match:
        return None
    if match[1]:
        return _AMOUNT_SIGNS.get(match[1], match[1])
    # A hyphen in a compound such as "5-year" belongs to the following word.
    if match[0] == '-' and text[end + 1:end + 2].isalpha():
        return None
    return _AMOUNT_SIGNS[match[0]]


def _get_currency_amounts(side):
    """Read complete amounts without counting sound notes as amount words."""
    positions, rows, prefixes = _get_spoken_amount_rows(side, len(side.rows))
    short_groups = _get_short_digit_groups(side.text, rows)
    roots, ends = [], {}
    for i, (word, _, _) in enumerate(rows):
        is_amount_word = _is_amount_word(word) or word in _SHORT_AMOUNT_SCALES
        prior = (_get_amount_predecessor(side.text, rows, i, short_groups, prefixes)
                 if i and (is_amount_word or word in ('a', 'and')) else i)
        root = roots[prior] if prior < i else i
        roots.append(root)
        if is_amount_word and _is_amount_start(rows, root) and rows[root][0] not in _AMOUNT_SCALES | {'and'}:
            ends[root] = i + 1

    amounts = {}
    for start, stop in ends.items():
        span = rows[start:stop]
        separators = []
        for i, (left, right) in enumerate(pairwise(span)):
            gap = side.text[left[2]:right[1]]
            if left[0].isdigit() and (digits := _get_amount_digits(right[0])):
                separator = _get_digit_separator(gap, digits, short_group=start + i + 1 in short_groups)
            elif left[0] in _RANGE_WORDS:
                mark = gap.strip(_AMOUNT_SPACES)
                separator = _AMOUNT_SIGNS.get(mark, mark or None)
            else:
                continue
            if separator is not None:
                separators.append((i, separator))
        tail = _get_amount_suffix(side.text, span[-1][2])
        if tail:
            separators.append((len(span) - 1, tail))
        first, last = positions[start], positions[stop - 1]
        amounts[first] = _CurrencyAmount(last, tuple(row[0] for row in span), tuple(separators),
                                         _get_amount_sign(side, first))
    return amounts


def _is_same_currency_amount(written, observed):
    return (written is not None and observed is not None
            and not any(sign and sign in _UNCERTAIN_AMOUNT_SIGNS for sign in (written.sign, observed.sign))
            and (written.words, written.separators) == (observed.words, observed.separators))


def _get_currency_symbol_conflicts(expected, heard, left, right, start):
    # Inspect the signs attached to amounts the word alignment already matched.
    for i in range(left, right):
        j = start + i - left
        if not _is_amount_start(expected.rows, i) or not _is_amount_start(heard.rows, j):
            continue
        expected_sign = _get_currency_symbol(expected, i)
        heard_sign = _get_currency_symbol(heard, j)
        if _is_currency_conflict(expected_sign, heard_sign):
            yield i, j, expected_sign, heard_sign


def _get_spoken_currency_symbol(unit, name):
    if unit in ('dollar', 'dollars'):
        if not name:
            return '$'
        if name in _DOLLAR_CODES:
            return _DOLLAR_CODES[name] + '$'
    if unit in ('pound', 'pounds') and name in ('', 'british'):
        return '£'
    if unit in ('euro', 'euros') and not name:
        return '€'
    return None


def _get_reading_opcodes(wanted, observed, expected, heard):
    if (expected.prefixes or heard.prefixes) and wanted != observed:
        wanted = _get_reading_keys(wanted, expected.prefixes)
        observed = _get_reading_keys(observed, heard.prefixes)
    for kind, left, right, start, end in get_speech_token_opcodes(wanted, observed):
        # A silent cue opposite extra words is not a spoken replacement.
        if kind == 'replace':
            source_cue = all(expected.notes[left:right])
            heard_cue = all(heard.notes[start:end])
            if (source_cue and not heard_cue
                    or heard_cue and _CURRENCY_UNITS.intersection(wanted[left:right])):
                yield 'delete', left, right, start, start, source_cue
                yield 'insert', right, right, start, end, heard_cue
                continue
        yield kind, left, right, start, end, False


def _get_boundary_before_cues(side, index):
    while index and side.notes[index - 1]:
        index -= 1
    return index


def _get_currency_reading(words, symbol_side, index, unit_side, first, last,
                          *, reading_break_positions, from_transcript, authored_amounts=None,
                          heard_amounts=None):
    """Classify an aligned unit, excluding notes on the side spelling out the unit."""
    if not first or not 1 <= len(words) <= 4 or words[-1] not in _CURRENCY_UNITS:
        return None
    text, rows, symbol_notes, prefixes = symbol_side
    unit_text, unit_rows, unit_notes, _ = unit_side
    following = index
    index = _get_boundary_before_cues(symbol_side, index)
    while following < len(rows) and symbol_notes[following]:
        following += 1
    amount = _get_currency_amount_start(symbol_side, index, reading_break_positions if from_transcript else ())
    if amount is None:
        return None
    prefix = _get_amount_prefix(symbol_side, amount)
    symbol = prefix[-1:]
    # Walk back over just the aligned amount, skipping transcript notes.
    begin = first
    matched_amount = True
    for pos in reversed(range(amount, index)):
        if symbol_notes[pos]:
            continue
        prior = begin - 1
        while prior >= 0 and unit_notes[prior]:
            prior -= 1
        if prior < 0 or unit_rows[prior][0] != rows[pos][0]:
            matched_amount = False
            break
        begin = prior
    # A separator lost during preparation counts only inside the authored reading.
    left, right = (amount, index) if from_transcript else (begin, last + 1)
    written = text[rows[amount][1]:rows[index - 1][2]]
    unit_start, unit_stop = unit_rows[begin][1], unit_rows[last][2]
    unit_reading = unit_text[unit_start:unit_stop]
    if begin < first:
        # A balanced annotation can spell out the denomination of this amount.
        previous_end = unit_rows[begin][2]
        gap_before_unit = unit_text[previous_end:unit_rows[first][1]].rstrip()
        closer = _NOTE_WRAPPERS.get(gap_before_unit[-1:])
        end = unit_stop
        while end < len(unit_text) and (unit_text[end] == '\t' or unicodedata.category(unit_text[end]) == 'Zs'):
            end += 1
        if closer and unit_text.startswith(closer, end):
            opener = previous_end + len(gap_before_unit) - 1
            unit_reading = unit_text[unit_start:opener] + ' ' + unit_text[opener + 1:unit_stop]
    # A singular unit can complete a compound like "five-million-pound".
    unit_at = len(unit_reading) if words in (['pound'], ['dollar'], ['euro']) else unit_rows[first][1] - unit_start
    name = ' '.join(words[:-1])
    if words[-1] in ('dollar', 'dollars') and name:
        qualifier = unit_text[unit_rows[first][1]:unit_rows[last][1]].rstrip()
        if not qualifier.isascii() and qualifier.casefold() in _DOLLAR_QUALIFIERS:
            return 'unverified_dollar_qualifier'
        canonical = _DOLLAR_QUALIFIERS.get(qualifier.casefold())
        if canonical:
            # Mask just the abbreviation periods. Keep both surrounding gaps.
            unit_reading = (unit_reading[:unit_at] + qualifier.replace('.', ' ')
                            + unit_reading[unit_at + len(qualifier):])
            name = canonical
    # A comma can be a transcription pause or mark the start of another clause.
    # Keep it as a break when the symbol reading also marks a break there.
    last_aligned = first - 1
    while last_aligned >= begin and unit_notes[last_aligned]:
        last_aligned -= 1
    paired_break = False
    if last_aligned >= begin and following < len(rows):
        unit_gap = unit_text[unit_rows[last_aligned][2]:unit_rows[first][1]]
        paired_break = (any(char in _READING_COMMAS for char in unit_gap)
                        and (_has_reading_break(text, rows[index - 1][2], rows[following][1])
                             or from_transcript and any(index <= pos <= following for pos in reading_break_positions)))
    # A doubled dash can mark a break. Treat it as an endpoint sign only
    # when the aligned amount on the other side has the same explicit sign.
    signs = _get_signed_range_signs(written) if matched_amount else []
    signed_range = bool(signs) and signs == _get_signed_range_signs(unit_reading)
    split = (paired_break or any(left < pos < right for pos in reading_break_positions)
             or prefix[-1:].isspace()
             or _has_reading_break(written, 0, len(written), currency_unit_at=len(written),
                                   allow_signed_ranges=signed_range)
             or _has_reading_break(unit_reading, 0, len(unit_reading), currency_unit_at=unit_at,
                                   allow_signed_ranges=signed_range))
    reading = 'reading_break' if split else 'numeric_normalization'
    spoken_sign = _get_spoken_currency_symbol(words[-1], name)
    # A symbol and a spelled denomination can independently report the same
    # wrong currency. Bind the observation to the first aligned amount word.
    if from_transcript and matched_amount and not split and (amount not in prefixes or prefixes[amount][1]):
        expected_sign = _get_currency_symbol(symbol_side, amount)
        if _is_currency_conflict(expected_sign, spoken_sign):
            written_amount, spoken_amount = authored_amounts.get(amount), heard_amounts.get(begin)
            if (_is_same_currency_amount(written_amount, spoken_amount) and not _get_amount_suffix(unit_text, unit_stop)
                    and written_amount.last == index - 1 and spoken_amount.last == last_aligned):
                # An omitted sign can inherit the authored sign. An explicit sign takes precedence.
                sign = spoken_amount.sign or written_amount.sign
                return _CurrencyConflict(amount, spoken_sign, sign == '-')
            return 'numeric_normalization'
    if symbol == '$' and words[-1] in ('dollar', 'dollars'):
        if amount in prefixes or (amount and prefix == '$'):
            named_dollar = prefixes.get(amount, (None, None))[1]
            if named_dollar and (not name or named_dollar == name):
                return reading
            return 'unverified_dollar_qualifier'
        # Only ASR may omit the qualifier when writing a bare dollar sign.
        elif not name or (not from_transcript and name in _DOLLAR_NAMES):
            return reading
    if symbol in ('£', '€') and symbol == spoken_sign:
        return reading
    if words[-1] in ('dollar', 'dollars') and name in _DOLLAR_NAMES:
        return 'unverified_dollar_qualifier'
    # A nearby digit alone cannot excuse a unit across a clause break.
    return 'reading_break' if split else None


def _get_internal_insert_defect(spoken, expected_index, wanted,
                                observed_from, observed_to, observed, expected_counts,
                                function_words):
    # Between two expected words, so a matched word stands on each side.
    if not 0 < expected_index < len(wanted):
        return None
    if not spoken:
        return None
    if len(spoken) >= _REPEATED_PHRASE_MIN_WORDS:
        shared = sum(1 for word in spoken if word in expected_counts)
        if shared * 2 >= len(spoken):
            return 'repeated_phrase'
    # A matching code was already handled by _get_currency_reading. An
    # added qualifier, even a short one like "US", is speech, not a digit.
    if spoken[-1] in ('dollar', 'dollars') and ' '.join(spoken[:-1]) in _DOLLAR_NAMES:
        return 'junk_insertion'
    # "£250" can come back as "250 pounds", "€20" as "20 euros", "#7" as
    # "number 7", and "£5 million" as "5 million pounds".
    if (_has_digit([observed[observed_from - 1], observed[observed_to]])
            or _is_after_scaled_amount(wanted, expected_index)):
        return None
    if any(_is_junk_candidate_word(word, expected_counts, function_words) for word in spoken):
        return 'junk_insertion'
    return None


def _is_internal_dropped_phrase(region, wanted, *, split_reading):
    start, stop = region['expected_from'], region['expected_to']
    if not 0 < start < stop < len(wanted):
        return False
    # Speech preparation spells "$5.50" as "5 dollars and 50 cents" and
    # "CAD$5.00" as "5 Canadian dollars". When Whisper writes "$5.50" or "$5"
    # back, no word is missing from that take.
    if not split_reading and _has_digit([wanted[start - 1]]):
        if _has_digit([wanted[stop]]) and stop - start <= _DROPPED_DIGIT_GAP_MAX_WORDS:
            return False
        tokens = region['expected_tokens']
        if (any(word in _CURRENCY_UNITS for word in tokens)
                and all(word in _CURRENCY_UNIT_WORDS for word in tokens)):
            return False
    return (stop - start >= _DROPPED_PHRASE_MIN_WORDS
            and len(_get_word_characters(region['expected_tokens'])) >= _DROPPED_PHRASE_MIN_LETTERS)


class SpeechComparisonUnavailable(ValueError):
    """An explicit comparison bound/notation prevents an honest whole comparison."""


_OPTIONAL_POINTS = re.compile(r'[\u05b0-\u05bd\u05bf\u05c1\u05c2\u05c7\u064b-\u0652\u0670\ufb1e]')
_DEVANAGARI_INDEPENDENT_VOWEL = re.compile(r'[\u0904-\u0914\u0960\u0961\u0972-\u0977]')


def _get_point_group(char):
    if '\u064b' <= char <= '\u0650' or char == '\u0652':
        return 'arabic_vowel'
    if '\u05b0' <= char <= '\u05bb' or char == '\u05c7':
        return 'hebrew_vowel'
    if char in ('\u05c1', '\u05c2'):
        return 'shin_sin'
    if char in ('\u05bc', '\u05bf', '\ufb1e'):
        return 'hebrew_consonant'
    return char


def _get_marked_word_tokens(text, *, validate_marks):
    # Keep word_timing's apostrophe, silent-character and offset rules. Its
    # \w skips marks, so mask them as word characters and restore in order,
    # including literal underscores.
    masked = list(text)
    replacements = []
    base = ''
    seen_groups = set()
    for index, char in enumerate(text):
        category = unicodedata.category(char)
        if not category.startswith('M'):
            base = char
            seen_groups.clear()
            if char == '_':
                replacements.append(char)
            continue
        replacements.append(char)
        masked[index] = '_'
        if not validate_marks:
            continue
        name = unicodedata.name(char, '')
        script = name.partition(' ')[0]
        base_name = unicodedata.name(base, '') if base else ''
        if (not base.isalpha() or not base_name.startswith(script + ' ')
                or category not in ('Mn', 'Mc')):
            raise SpeechComparisonUnavailable('unsupported_combining_notation')
        group = _get_point_group(char)
        if '\u0e48' <= char <= '\u0e4b':
            group = 'thai_tone'
        elif name.startswith('THAI CHARACTER SARA ') or char == '\u0e31':
            group = 'thai_vowel'
        elif name.startswith('DEVANAGARI VOWEL SIGN ') or char == '\u094d':
            if _DEVANAGARI_INDEPENDENT_VOWEL.fullmatch(base):
                raise SpeechComparisonUnavailable('unsupported_combining_notation')
            group = 'devanagari_vowel'
        elif group == 'hebrew_vowel':
            # Hebrew can have two distinct vowel points on the same letter.
            group = char
        if (script not in ('THAI', 'DEVANAGARI', 'ARABIC', 'HEBREW')
                or (script in ('ARABIC', 'HEBREW') and not _OPTIONAL_POINTS.fullmatch(char))
                or base_name.startswith('THAI CHARACTER SARA ')
                or (group == 'shin_sin' and base != '\u05e9')
                or group in seen_groups):
            raise SpeechComparisonUnavailable('unsupported_combining_notation')
        seen_groups.add(group)
    original = iter(replacements)
    return [(''.join(next(original) if char == '_' else char for char in word), start, end)
            for word, start, end in get_word_tokens(''.join(masked))]


def _get_validated_tokens_with_offsets(text, *, validate_marks=True):
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise SpeechComparisonUnavailable('text_limit')
    if any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise SpeechComparisonUnavailable('invalid_unicode')
    normalized = unicodedata.normalize('NFC', _get_reading_text(text))
    if any(unicodedata.category(char).startswith('M') for char in normalized):
        token_rows = _get_marked_word_tokens(normalized, validate_marks=validate_marks)
    else:
        token_rows = get_word_tokens(normalized)
    if len(token_rows) > MAX_TOKENS:
        raise SpeechComparisonUnavailable('token_limit')
    return normalized, token_rows


def get_comparison_tokens(text):
    return [word for word, _, _ in _get_validated_tokens_with_offsets(text)[1]]


def get_reading_break_positions(source_text, actual_text, transformations):
    """Project separators between aligned words or recorded replacements."""
    dropped = set()
    collapsed_periods = False
    substitutions = []
    for change in transformations:
        kind = change.get('type')
        if kind == 'delivery_cues':
            source_text, _ = extract_delivery_cues(source_text)
        elif kind == 'structural_break':
            dropped.update(SCENE_BREAK_CHARS)
            source_text = get_divider_text(_ROW_OR_HEART_RE.sub(
                lambda m: SCENE_BREAK_MARKER if m[1] else m[0][0], source_text))
        elif kind == 'dropped_reference_mark':
            dropped.add(change['symbol'])
        elif kind == 'collapsed_periods':
            collapsed_periods = True
        elif kind == 'dropped_unspeakable':
            dropped.update(c for c in change['symbols'] if _has_reading_break(c, 0, 1))
        elif kind in ('removed_silent_word_characters', 'dropped_emoji_joiners'):
            source_text = source_text.translate(dict.fromkeys(map(ord, change['symbols'])))
        elif kind == 'pronunciation_lexicon':
            substitutions.extend(change['substitutions'])
    if not collapsed_periods and (not dropped or dropped.isdisjoint(source_text)):
        return ()
    # Authored marks can belong to a name replaced before synthesis.
    # Keep those marks for matching the trace. Validate spoken text as usual.
    source, rows = _get_validated_tokens_with_offsets(source_text, validate_marks=False)
    gaps = (source[left[2]:right[1]] for left, right in pairwise(rows))
    positions = tuple(i for i, gap in enumerate(gaps, 1)
                      if not dropped.isdisjoint(gap) or (collapsed_periods and gap.count('.') > 1))
    words = [word for word, _, _ in rows]
    actual = get_comparison_tokens(actual_text)
    if not positions or words == actual:
        return positions
    if (len(words) + 1) * (len(actual) + 1) > MAX_CELLS:
        raise SpeechComparisonUnavailable('comparison_limit')
    starts, stops = {len(words): len(actual)}, {0: 0}
    for kind, left, right, start, _ in get_speech_token_opcodes(words, actual):
        if kind == 'equal':
            for pos in range(left, right):
                starts[pos] = start + pos - left
                stops[pos + 1] = start + pos - left + 1
    # A diff can merge consecutive substitutions or trim a shared prefix.
    # Verify each recorded phrase in order at an already aligned edge.
    cursor = 0
    for row in substitutions:
        _, name_rows = _get_validated_tokens_with_offsets(row.get('name', ''), validate_marks=False)
        name = [word for word, _, _ in name_rows]
        spoken = get_comparison_tokens(row.get('spoken', ''))
        if not name or not spoken:
            continue
        for left in range(cursor, len(words) - len(name) + 1):
            right = left + len(name)
            if words[left:right] != name:
                continue
            # Other preparation steps can also expand words beside this one.
            low = next(stops[i] for i in range(left, -1, -1) if i in stops)
            high = next(starts[i] for i in range(right, len(words) + 1) if i in starts)
            start = next((i for i in range(low, high - len(spoken) + 1)
                          if actual[i:i + len(spoken)] == spoken), None)
            if start is None:
                continue
            starts[left], stops[right] = start, start + len(spoken)
            for pos in range(left + 1, right):
                starts.pop(pos, None)
                stops.pop(pos, None)
            cursor = right
            break
    # Only an edge shared by consecutive spans can carry the source separator.
    return tuple(stops[pos] for pos in positions if pos in stops and starts.get(pos) == stops[pos])


def _get_optional_point_groups(word):
    position = -1
    groups = {}
    for char in word:
        if _OPTIONAL_POINTS.fullmatch(char):
            groups.setdefault((position, _get_point_group(char)), set()).add(char)
        else:
            position += 1
    return groups


def _have_compatible_points(left, right):
    return all(left[key] <= right[key] or right[key] <= left[key] for key in left.keys() & right.keys())


def _get_point_matches(wanted, observed):
    """Yield ordered token pairs, allowing omissions but not conflicting points."""
    words = set(wanted + observed)
    bare = {word: _OPTIONAL_POINTS.sub('', word) for word in words}
    points = {word: _get_optional_point_groups(word) for word in words}
    # Identical base sequences already fix the positions. Shifting a conflict
    # onto an unpointed neighbour would hide an explicitly changed reading.
    if [bare[word] for word in wanted] == [bare[word] for word in observed]:
        for i, (a, b) in enumerate(zip(wanted, observed, strict=True)):
            if _have_compatible_points(points[a], points[b]):
                yield i, i
        return

    # Longest compatible subsequence. Break ties by exact spelling, then by
    # shared point positions, so a bare occurrence cannot displace a better
    # partial match. Both callers bound the grid by MAX_CELLS. Keep only two
    # score rows and one direction byte per cell for reconstructing the path.
    match, delete, insert = range(3)
    steps = [bytearray(len(observed)) for _ in wanted]
    below = [(0, 0, 0)] * (len(observed) + 1)
    spellings = set(observed)
    for i in range(len(wanted) - 1, -1, -1):
        a = wanted[i]
        # Compare each distinct spelling just once in this row.
        support = {b: len(points[a].keys() & points[b].keys()) for b in spellings
                   if bare[a] == bare[b] and _have_compatible_points(points[a], points[b])}
        row = below.copy()
        for j in range(len(observed) - 1, -1, -1):
            b = observed[j]
            if below[j] >= row[j + 1]:
                steps[i][j] = delete
            else:
                row[j] = row[j + 1]
                steps[i][j] = insert
            if b not in support:
                continue
            count, exact, shared = below[j + 1]
            score = count + 1, exact + (a == b), shared + support[b]
            if score >= row[j]:
                row[j] = score
                steps[i][j] = match
        below = row
    i = j = 0
    while i < len(wanted) and j < len(observed):
        step = steps[i][j]
        if step == match:
            yield i, j
        if step != insert:
            i += 1
        if step != delete:
            j += 1


def get_speech_token_opcodes(wanted, observed):
    """Align once, retaining explicit readings of a repeated spelling."""
    if not any(_OPTIONAL_POINTS.search(word) for word in wanted + observed):
        yield from difflib.SequenceMatcher(None, wanted, observed, autojunk=False).get_opcodes()
        return

    # Coalesce adjacent matches. Gaps on both sides form a single replacement.
    blocks = []
    for i, j in _get_point_matches(wanted, observed):
        if blocks and blocks[-1][1] == i and blocks[-1][3] == j:
            blocks[-1] = (blocks[-1][0], i + 1, blocks[-1][2], j + 1)
        else:
            blocks.append((i, i + 1, j, j + 1))
    blocks.append((len(wanted), len(wanted), len(observed), len(observed)))
    left = start = 0
    for i, right, j, end in blocks:
        if left < i or start < j:
            kind = 'insert' if left == i else 'delete' if start == j else 'replace'
            yield kind, left, i, start, j
        if i < right:
            yield 'equal', i, right, j, end
        left, start = right, end


def _get_digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _has_digit(tokens):
    return any(char.isdigit() for word in tokens for char in word)


def _is_numeric(tokens):
    return _has_digit(tokens) or any(word in _NUMBER_WORDS for word in tokens)


def is_valid_reading_break_positions(positions, token_count):
    """Each separator identifies one internal boundary in the exact speech input."""
    return (isinstance(positions, (tuple, list)) and len(positions) < token_count <= MAX_TOKENS
            and all(type(pos) is int and 0 < pos < token_count
                    and (i == 0 or positions[i - 1] < pos) for i, pos in enumerate(positions)))


def get_speech_comparison(expected, transcript, *, ambiguous_expected_tokens=(),
                          ambiguous_expected_regions=(), reading_break_positions=(), language=None):
    """Describe full ordered differences, retaining multiplicity and uncertainty.

    Matching-block opcodes are deliberately not labeled minimum-edit WER. Token
    indices refer to NFC comparison tokens, never invented authored offsets.
    Callers keep exact source/expected/raw ASR bytes as separate bound evidence.
    """
    wanted_text, wanted_rows = _get_validated_tokens_with_offsets(expected)
    observed_text, observed_rows = _get_validated_tokens_with_offsets(transcript)
    if any(sign in wanted_text or sign in observed_text for sign in _CURRENCY_SIGNS):
        wanted_rows = _get_amount_rows(wanted_rows)
        observed_rows = _get_amount_rows(observed_rows)
    wanted = [word for word, _, _ in wanted_rows]
    observed = [word for word, _, _ in observed_rows]
    if not wanted:
        raise SpeechComparisonUnavailable('empty_expected_speech')
    if (len(wanted) + 1) * (len(observed) + 1) > MAX_CELLS:
        raise SpeechComparisonUnavailable('comparison_limit')
    if not is_valid_reading_break_positions(reading_break_positions, len(wanted)):
        raise SpeechComparisonUnavailable('invalid_reading_break_positions')
    if (not isinstance(ambiguous_expected_tokens, (tuple, list, set, frozenset))
            or len(ambiguous_expected_tokens) > MAX_TOKENS
            or any(not isinstance(word, str) or len(word) > MAX_TEXT for word in ambiguous_expected_tokens)):
        raise SpeechComparisonUnavailable('invalid_pronunciation_ambiguity')
    ambiguity = set(ambiguous_expected_tokens)
    if (not isinstance(ambiguous_expected_regions, (tuple, list)) or len(ambiguous_expected_regions) > MAX_TOKENS
            or any(not isinstance(region, (tuple, list)) or len(region) != 2 or
                   any(type(value) is not int for value in region) or
                   not 0 <= region[0] < region[1] <= len(wanted) for region in ambiguous_expected_regions)):
        raise SpeechComparisonUnavailable('invalid_pronunciation_regions')
    blocks, matched = [], 0

    def ensure_block_capacity():
        if len(blocks) == MAX_BLOCKS:
            raise SpeechComparisonUnavailable('diagnostic_block_limit')

    def is_pronunciation_projection(first, last):
        return (not ambiguity.isdisjoint(wanted[first:last]) or
                any(first < stop and begin < last for begin, stop in ambiguous_expected_regions))

    function_words = _get_function_words(language)
    authored = _get_reading_side(wanted_text, wanted_rows, _STAGE_CUE)
    heard = _get_reading_side(observed_text, observed_rows, _SOUND_NOTE)
    expected_counts, observed_counts = Counter(wanted), Counter(observed)
    has_authored_currency = any(sign in authored.text for sign in _CURRENCY_SIGNS)
    authored_amounts = _get_currency_amounts(authored) if has_authored_currency else {}
    heard_amounts = _get_currency_amounts(heard) if has_authored_currency else {}
    check_symbols = has_authored_currency and any(sign in heard.text for sign in _CURRENCY_SIGNS)
    for kind, left, right, start, end, silent_cue in _get_reading_opcodes(wanted, observed, authored, heard):
        if kind == 'equal':
            matched += right - left
            if not check_symbols:
                continue
            for i, j, written, spoken_sign in _get_currency_symbol_conflicts(authored, heard, left, right, start):
                ensure_block_capacity()
                written_amount, heard_amount = written + wanted[i], spoken_sign + observed[j]
                written_shape, heard_shape = authored_amounts.get(i), heard_amounts.get(j)
                same_amount = _is_same_currency_amount(written_shape, heard_shape)
                reasons = [] if same_amount else ['numeric_normalization']
                amount_end = written_shape.last + 1 if written_shape else i + 1
                if is_pronunciation_projection(i, amount_end):
                    reasons.append('pronunciation_projection')
                block = dict(kind='replace', expected_from=i, expected_to=i + 1,
                    observed_from=j, observed_to=j + 1, expected=written_amount[:MAX_SNIPPET],
                    observed=heard_amount[:MAX_SNIPPET], expected_tokens=[written_amount],
                    observed_tokens=[heard_amount], transcript_repetition=False,
                    ambiguity=reasons, internal_defect='currency_symbol_mismatch')
                if same_amount:
                    block['currency_conflict'] = _CurrencyConflict(i, spoken_sign, (heard_shape.sign == '-'))._asdict()
                blocks.append(block)
                matched -= 1
            continue
        ensure_block_capacity()
        reference, hypothesis = wanted[left:right], observed[start:end]
        reasons = []
        # An aligned amount can leave its unit as a separate insertion or deletion.
        reading = None
        currency_conflict = None
        spoken = []
        if kind == 'insert':
            spoken_indices = [index for index in range(start, end) if not heard.notes[index]]
            spoken = [observed[index] for index in spoken_indices]
            if spoken:
                reading = _get_currency_reading(spoken, authored, left, heard, spoken_indices[0], spoken_indices[-1],
                    reading_break_positions=reading_break_positions, from_transcript=True,
                    authored_amounts=authored_amounts, heard_amounts=heard_amounts)
                if isinstance(reading, _CurrencyConflict):
                    currency_conflict = reading
                    reading = 'currency_unit_mismatch'
            reading = _get_dollar_prefix_reading(heard, start, end) or reading
            if (left < len(wanted) and end < len(observed)
                    and spoken in (['hashtag'], ['hash', 'tag'], ['hash'])):
                offset = wanted_rows[left][1]
                if offset and wanted_text[offset - 1] == '#':
                    split = _has_reading_break(observed_text, observed_rows[spoken_indices[0]][1],
                                               observed_rows[end][1] + 1, skip_sound_notes=True)
                    reading = 'reading_break' if split else 'word_boundary_normalization'
        elif kind == 'delete':
            units = [index for index in range(left, right) if not authored.notes[index]]
            if units:
                reading = _get_currency_reading([wanted[i] for i in units], heard, start, authored, units[0], units[-1],
                    reading_break_positions=reading_break_positions, from_transcript=False)
            reading = _get_dollar_prefix_reading(authored, left, right) or reading
        currency = reading == 'numeric_normalization'
        # A digit in a sound note cannot turn an unrelated spoken unit into a number.
        numeric_tokens = spoken if kind == 'insert' else reference + hypothesis
        if currency or (reading is None and _is_numeric(numeric_tokens)):
            reasons.append('numeric_normalization')
        if (is_pronunciation_projection(left, right) or
                currency_conflict and is_pronunciation_projection(
                    currency_conflict.amount, authored_amounts[currency_conflict.amount].last + 1)):
            reasons.append('pronunciation_projection')
        if any(expected_counts[word] > 1 for word in reference):
            reasons.append('repeated_occurrence_anchor')
        if reading == 'word_boundary_normalization' or (
                kind == 'replace' and _is_word_boundary_resplit(reference, hypothesis)):
            reasons.append('word_boundary_normalization')
        repeated = kind == 'insert' and any(observed_counts[word] > expected_counts[word] > 0 for word in hypothesis)
        block = dict(kind=kind, expected_from=left, expected_to=right,
            observed_from=start, observed_to=end, expected=' '.join(reference)[:MAX_SNIPPET],
            observed=' '.join(hypothesis)[:MAX_SNIPPET],
            expected_tokens=reference, observed_tokens=hypothesis,
            ambiguity=reasons, transcript_repetition=bool(repeated))
        blocks.append(block)
        if kind == 'insert':
            # Keep raw evidence while assessing only the spoken insertion.
            block['material_observed_tokens'] = [] if reading == 'unknown_currency_prefix' else spoken
            block['material_expected_from'] = _get_boundary_before_cues(authored, left)
            if not spoken or currency or reading in ('word_boundary_normalization', 'unknown_currency_prefix'):
                continue
            # A nearby digit must not hide words from a different sentence.
            if currency_conflict:
                block['currency_conflict'] = currency_conflict._asdict()
                defect = 'currency_unit_mismatch'
            elif reading in ('unverified_dollar_qualifier', 'reading_break'):
                defect = 'junk_insertion'
            else:
                defect = _get_internal_insert_defect(spoken, left, wanted,
                    start, end, observed, expected_counts, function_words)
            if defect:
                block['internal_defect'] = defect
        if kind == 'delete':
            if currency or silent_cue or reading == 'unknown_currency_prefix':
                block['unambiguous_deletions'] = []
                continue
            # Keep the full opcode above, while isolating only protected tokens
            # from material deletion evidence. A name/number at the start of a
            # truncated tail must not exempt the rest of that tail.
            regions=[]
            for index in range(left,right):
                protected = (_is_numeric([wanted[index]]) or wanted[index] in ambiguity or
                    any(begin <= index < stop for begin,stop in ambiguous_expected_regions))
                if protected:
                    continue
                if regions and regions[-1][1] == index:
                    regions[-1][1]=index+1
                else:
                    regions.append([index,index+1])
            blocks[-1]['unambiguous_deletions']=[dict(kind=kind,expected_from=begin,
                expected_to=stop,expected_tokens=wanted[begin:stop],observed_tokens=[])
                for begin,stop in regions]
            dropped=[region for region in blocks[-1]['unambiguous_deletions']
                     if _is_internal_dropped_phrase(region, wanted, split_reading=reading is not None)]
            if dropped:
                blocks[-1].update(internal_defect='dropped_phrase', dropped_phrases=dropped)
    return dict(version=1, expected_sha256=_get_digest(expected), transcript_sha256=_get_digest(transcript),
        expected_words=len(wanted), observed_words=len(observed), matched_words=matched,
        unmatched_expected=len(wanted)-matched, unmatched_observed=len(observed)-matched,
        differences=blocks, empty_transcript=not observed,
        status='review' if blocks else 'no_transcript_difference',
        notice='ASR token evidence does not certify pronunciation or complete spoken content.')


def get_material_regions(comparison):
    """Conservative candidate regions for a separately qualified corroborator.

    Numerical/approved projection ambiguity is not erased or turned into a hard
    failure. Repeated anchors remain reported; an exact repeated insertion can
    still be corroborated against complete authored multiplicity. Internal
    dropped phrases, repeated phrases and junk insertions are candidates too,
    so the distinct confirmation model still decides whether a defect is real.
    """
    return [region for region, _ in _iter_material_evidence(comparison)]


def _iter_material_evidence(comparison):
    """Keep currency matching keys local to corroboration and out of reported regions."""
    if comparison['empty_transcript'] or comparison['expected_words'] < 6:
        return
    for block in comparison['differences']:
        if block['kind'] == 'delete':
            for region in block['unambiguous_deletions']:
                missing=len(region['expected_tokens'])
                if ((missing >= 3 and missing / comparison['expected_words'] >= .3)
                        or region in block.get('dropped_phrases', ())):
                    yield region, None
            continue
        # Shared ASR respelling of names can produce long replacement blocks.
        # Retain them as review evidence, without promoting them to content loss.
        if block['kind'] == 'replace' and block.get('internal_defect') != 'currency_symbol_mismatch':
            continue
        if set(block['ambiguity']) - {'repeated_occurrence_anchor'}:
            continue
        observed = block.get('material_observed_tokens', block['observed_tokens'])
        missing, extra = len(block['expected_tokens']), len(observed)
        if ((max(missing, extra) >= 3 and max(missing, extra) / comparison['expected_words'] >= .3)
                or block.get('internal_defect')):
            first = block.get('material_expected_from', block['expected_from'])
            last = first if block['kind'] == 'insert' else block['expected_to']
            region = dict(kind=block['kind'], expected_from=first, expected_to=last,
                          expected_tokens=list(block['expected_tokens']), observed_tokens=list(observed))
            conflict = block.get('currency_conflict')
            yield region, _CurrencyConflict(**conflict) if conflict else None


def get_corroborated_regions(primary, confirmation):
    """Compare regions only; provider distinctness/qualification is mandatory upstream."""
    if primary['expected_sha256'] != confirmation['expected_sha256']:
        raise ValueError('Confirmation expected speech changed')
    other = []
    confirmed_currencies = set()
    for region, conflict in _iter_material_evidence(confirmation):
        if conflict:
            confirmed_currencies.add(conflict)
        else:
            other.append(region)
    corroborated = []
    for region, conflict in _iter_material_evidence(primary):
        # A common phrase across a sentence break cannot confirm a denomination.
        if conflict:
            if conflict in confirmed_currencies:
                corroborated.append(region)
            continue
        if region in other:
            corroborated.append(region)
            continue
        if region['kind'] != 'insert':
            continue
        for candidate in other:
            if (candidate['kind'] != 'insert' or
                    candidate['expected_from'] != region['expected_from']):
                continue
            # Corroborate only exact ordered subregions of an extra passage.
            # This tolerates neither arbitrary fuzzy spelling nor missing-word
            # substitutions: both full transcripts remain in the evidence.
            matches = difflib.SequenceMatcher(None, region['observed_tokens'],
                candidate['observed_tokens'], autojunk=False).get_matching_blocks()
            shared = [region['observed_tokens'][block.a:block.a + block.size]
                      for block in matches if block.size >= 3]
            if sum(map(len, shared)) >= max(3, primary['expected_words'] * .3):
                corroborated.append({**region, 'exact_shared_extra_regions': shared,
                    'confirmation_observed_tokens': candidate['observed_tokens']})
                break
    return corroborated

from loaded_module_code import get_current_loaded_module_code_sha256 as _get_loaded_verification_code
_LOADED_SPEECH_VERIFICATION_CODE_SHA256 = _get_loaded_verification_code()

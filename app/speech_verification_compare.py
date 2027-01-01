"""Bounded ordered transcript evidence; ASR discrepancies are not acoustic truth."""
from bisect import bisect_left
from collections import Counter
from decimal import Decimal
import difflib
import hashlib
from itertools import pairwise
import re
from typing import NamedTuple
import unicodedata

from silent_word_characters import map_word_boundaries_to_spaces, remove_silent_word_characters
from speech_numbers import MONTHS, _MONEY_AMOUNT, _SPOKEN_CURRENCIES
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
_RANGE_DASH = re.compile(r'(?<=\d)\s*([-‐‑‒–])\s*(?=\d)')
_READING_COMMAS = ',，،、'
_READING_JOINERS = "\t'’ʼ#" + _READING_COMMAS
_UNIT_FRACTIONS = frozenset(('half', 'quarter'))
_DENOMINATIONS = frozenset(('dollar', 'dollars', 'cent', 'cents', 'pound', 'pounds', 'pence', 'euro', 'euros', 'yen'))
_WRAPPED_DENOMINATIONS = _DENOMINATIONS | {'british pound', 'british pounds'}
_CURRENCY_UNITS = _DENOMINATIONS | {'percent', 'degree', 'degrees'}
_RATE_WORDS = ('per', 'every', 'plus')
_SLASH_RATE_CONNECTORS = frozenset((
    ('a',), ('an',), ('per',), ('every',), ('each',),
    ('for', 'a'), ('for', 'an'), ('for', 'each'), ('for', 'every'),
))
# Use the longest known code per denomination so CA$, C$ and CAD$ agree.
_DOLLAR_CODES = {_SPOKEN_CURRENCIES[code].casefold(): code for code in sorted(_SPOKEN_CURRENCIES, key=len)}
_DOLLAR_NAMES = frozenset(_DOLLAR_CODES)
# Keep the existing comparison keys when a recognizer writes an ISO code.
_DOLLAR_PREFIX_NAMES = _SPOKEN_CURRENCIES | {
    code + 'D': _SPOKEN_CURRENCIES[code] for code in ('US', 'AU', 'NZ', 'HK', 'SG')}
_DOLLAR_PREFIX_NAMES['TWD'] = _SPOKEN_CURRENCIES['NT']
# These codes can qualify a dollar sign without naming one of our supported
# spoken dollar units. A recognized code must never fall back to a bare sign.
_OTHER_DOLLAR_SIGN_CODES = frozenset(
    'ARS BBD BMD BND BSD BZD CLP COP CUP CVE DOP FJD GYD JMD KYD LRD MXN NAD '
    'SBD SRD TTD UYU XCD ZWL'.split())
_DOLLAR_QUALIFIERS = {spelling: name.casefold()
                      for code, name in _DOLLAR_PREFIX_NAMES.items() if len(code) > 1
                      for dotted in ('.'.join(code.casefold()),)
                      for spelling in (code.casefold(), dotted, dotted + '.')}
_DOLLAR_QUALIFIERS['united states'] = _SPOKEN_CURRENCIES['US'].casefold()
# Tab and Unicode space separators can occur inside an amount. A line break ends it.
_AMOUNT_SPACES = '\t \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000'
_AMOUNT_SPACE = f'[{_AMOUNT_SPACES}]'
_AMOUNT_SEPARATORS = '.,/٫٬·⁄'
_APOSTROPHE_GROUPED_DIGITS = r"\d{1,3}(?:['’]\d{3})+(?!\d)"
_APOSTROPHE_GROUPED_AMOUNT = re.compile(_APOSTROPHE_GROUPED_DIGITS)
_MINOR_CURRENCY_UNITS = {'cent': 'cent', 'cents': 'cent', 'penny': 'penny', 'pence': 'penny'}
_CURRENCY_SIGNS = ('$', '£', '€', '¥')
_CURRENCY_CHARS = ''.join(_CURRENCY_SIGNS)
_NEGATIVE_AMOUNT_SIGNS = '-−－﹣'
_AMOUNT_SIGNS = _NEGATIVE_AMOUNT_SIGNS + '+＋﹢'
# The comma in "-50,-20" separates two signed amounts. In "he left,-5 men" the mark is a dash.
_SIGNED_PREFIX = re.compile(
    rf"""(?:^|[\s([{{"'“‘]|(?<=[\d%°{_CURRENCY_CHARS}]),)(?:[{_CURRENCY_CHARS}]{_AMOUNT_SPACE}*)?([{_AMOUNT_SIGNS}])"""
    rf'(?:{_AMOUNT_SPACE}*[{_CURRENCY_CHARS}])?{_AMOUNT_SPACE}*$')
_INEXACT_AMOUNT_SIGNS = '±∓~≈≃≅≤≥<>'
_DOTTED_DOLLAR_CODE = rf'(?:[a-zA-Z]\.{_AMOUNT_SPACE}*){{1,2}}[a-zA-Z]\.?'
_DOTTED_DOLLAR_QUALIFIER = re.compile(_DOTTED_DOLLAR_CODE)
# Keep even a long run of attached initials together. Across spaces, only
# scan the two or three initials that can spell a known currency code.
_DOLLAR_PREFIX = re.compile(rf'(?<![\w.])((?:(?:[^\W_]\.)+|(?:[^\W_]\.{_AMOUNT_SPACE}*){{1,2}})'
                            rf'[^\W_]\.?{_AMOUNT_SPACE}*|[^\W_]{{2,3}}{_AMOUNT_SPACE}+|[^\W_]+)'
                            rf'(?:[{_AMOUNT_SIGNS}{_INEXACT_AMOUNT_SIGNS}]{_AMOUNT_SPACE}*)?\$')
_DOLLAR_CODE_SUFFIX = re.compile(
    rf'\${_AMOUNT_SPACE}*[{_AMOUNT_SIGNS}{_INEXACT_AMOUNT_SIGNS}]?{_AMOUNT_SPACE}*'
    rf'({_APOSTROPHE_GROUPED_DIGITS}|\d+)'
    rf'(?:[{_AMOUNT_SEPARATORS}]\d+|{_AMOUNT_SPACE}+\d{{2,3}}(?!\d))*'
    rf'(?ai:[kmbt]|bn|mn|tn)?'
    rf'[{_AMOUNT_SIGNS}{_INEXACT_AMOUNT_SIGNS}]?'
    rf'(?:{_AMOUNT_SPACE}+(?ai:{"|".join(sorted(_AMOUNT_SCALES))}))?{_AMOUNT_SPACE}+'
    rf'([a-zA-Z]{{2,3}}|{_DOTTED_DOLLAR_CODE})(?!\w)')
# "Can$500", "Cdn. $500", "USD 500" and "$A3,200" write the currency in front of the amount.
# The last initial of "U. S. $5" is not a code of its own.
_WRITTEN_DOLLAR_CODE = re.compile(rf'(?<![\w.])(?<!\b[a-zA-Z]\.{_AMOUNT_SPACE})'
                                  r'([a-zA-Z](?:[a-zA-Z]{0,3}|(?:\.[a-zA-Z]){1,2}))'
                                  rf'\.?[{_AMOUNT_SIGNS}{_INEXACT_AMOUNT_SIGNS}$:()*_{_AMOUNT_SPACES}]{{0,6}}'
                                  rf'(?:\d{{1,4}}(?:[.,]|{_AMOUNT_SPACE}*[-‐‑‒–]{_AMOUNT_SPACE}*))*\d*$')
# A doubled dash can be a clause break. Only excuse it in a unit reading
# if the corresponding digits carry the same endpoint sign on both sides.
_SIGNED_RANGE = re.compile(
    rf'(?<=\d)(?:{_AMOUNT_SPACE}*([-‐‑‒–—−－﹣]){_AMOUNT_SPACE}*|{_AMOUNT_SPACE}+(?ai:to){_AMOUNT_SPACE}+)'
    rf'([{_AMOUNT_SIGNS}]|(?ai:minus|negative|plus|positive)(?={_AMOUNT_SPACE})){_AMOUNT_SPACE}*(?=\d)')
# The items of "-50, -20, and -10 dollars" share one unit but keep their own signs.
_SIGNED_LIST_ITEM = re.compile(rf'(?<=\w)(?:,{_AMOUNT_SPACE}*|,?{_AMOUNT_SPACE}+(?ai:and|or){_AMOUNT_SPACE}+)'
                               rf'([{_AMOUNT_SIGNS}])(?=\d)')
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
_DIRECTION_SPAN_CONTROLS = re.compile(r'[\u202a-\u202e\u2066-\u2069]')
_DIRECTION_SPAN_END = {
    **dict.fromkeys('\u202a\u202b\u202d\u202e', '\u202c'),
    **dict.fromkeys('\u2066\u2067\u2068', '\u2069'),
}
_ATTACHED_REFERENCE_MARK = re.compile(r'(?<=\w)[†‡]+(?=[\s,，、،()\[\]（）［］])')
_ELONGATION = re.compile(r'(?<=\w)[' + re.escape(''.join(sorted(ELONGATION_CHARS))) + r']+')
# "3.50～4.50" is a range like "3.50-4.50", and not a drawn-out word.
_RANGE_TILDE = re.compile(r'(?<=\d)' + _ELONGATION.pattern + r'(?=\d)')
_HYPHEN_SPLIT = re.compile(r'[-‐‑]')
_HYPHEN_WORD_RUN = re.compile(
    r"(?<!\w)([^\W\d_]+(?:['’][^\W\d_]+)*(?:[-‐‑][^\W\d_]+(?:['’][^\W\d_]+)*)+)(?!\w)",
    re.UNICODE,
)
_STAMMER_VOWELS = frozenset('aeiouyаеёиоуыэюя')
# Real single-letter hyphenated compounds whose initial matches the next word's start.
_NON_STAMMER_COMPOUNDS = frozenset((
    'a-arm', 'a-arms', 'b-ball', 'b-balls', 'b-boy', 'b-boys',
    'c-clamp', 'c-clamps', 'c-cup', 'c-cups', 'd-day', 'f-flat',
    'h-hour', 'r-rated', 's-shape', 's-shaped', 's-shapes',
    't-test', 't-tests', 't-top', 't-tops', 'в-восьмых',
))
_NUMBER_WORDS = frozenset(('zero one two three four five six seven eight nine ten eleven twelve '
    'thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty '
    'seventy eighty ninety hundred thousand million billion first second third fourth fifth sixth '
    'seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth '
    'seventeenth eighteenth nineteenth twentieth thirtieth fortieth fiftieth sixtieth seventieth '
    'eightieth ninetieth hundredth thousandth millionth billionth half quarter point').split())
_AMOUNT_WORDS = _NUMBER_WORDS | _AMOUNT_SCALES
_NUMBER_VALUES = {word: first + step * i for first, step, words in (
    (0, 1, 'zero one two three four five six seven eight nine ten eleven twelve thirteen '
           'fourteen fifteen sixteen seventeen eighteen nineteen'),
    (0, 1, 'zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth '
           'thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth'),
    (20, 10, 'twenty thirty forty fifty sixty seventy eighty ninety'),
    (20, 10, 'twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth'),
) for i, word in enumerate(words.split())}
_NUMBER_SCALES = {word + ending: value for ending in ('', 'th') for word, value in (
    ('hundred', 100), ('thousand', 10**3), ('million', 10**6), ('billion', 10**9), ('trillion', 10**12))}
_ORDINAL_NUMBER = re.compile(r'(?:th|first|second|third|^(?:st|nd|rd))$')
_SPOKEN_DIGITS = {word: str(value) for word, value in _NUMBER_VALUES.items()
                  if value < 10 and not _ORDINAL_NUMBER.search(word)} | {'oh': '0'}
_NUMBER_JOINER = rf'(?:[-‐‑]|{_AMOUNT_SPACE}+)'


def _get_number_pattern():
    """Match one part of a number, such as "five million" or "two hundred and six"."""
    def one_of(words):
        return rf"(?:{'|'.join(sorted(words))})\b"

    join = _NUMBER_JOINER
    scales = one_of(_NUMBER_SCALES)
    large_scales = one_of(word for word, value in _NUMBER_SCALES.items() if value > 100)
    tens = one_of(word for word, value in _NUMBER_VALUES.items() if value >= 20 and word.endswith('y'))
    units = one_of(word for word, value in _NUMBER_VALUES.items() if 0 < value < 10)
    cardinal_units = one_of(word for word, value in _NUMBER_VALUES.items()
                            if 0 < value < 10 and not _ORDINAL_NUMBER.search(word))
    tail_small = rf'(?:{tens}{join}{units}|{one_of(_NUMBER_VALUES)})'
    lead_small = rf'(?:{tail_small}|a(?={join}{scales}))'
    clock = r'(?P<clock>[0-9]{1,2}:[0-9]{2})(?![0-9])'
    # Three decimals can also be a thousands group.
    figures = (r'(?P<figures>[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)'
               r'(?P<decimals>\.(?![0-9]{3}(?![0-9]))[0-9]+)?(?P<suffix>st|nd|rd|th)?')
    point_body = rf'{join}point\b(?:{join}{one_of(_SPOKEN_DIGITS)})+'
    hundred_words = rf'(?P<hundred_words>{lead_small}{join}hundred\b(?:{join}(?:and{join})?{tail_small}(?!{join}hundred\b))?)'
    # "the hundredth time" needs no "one", but "hundred yards" has lost a word.
    bare = one_of(word for word in _NUMBER_SCALES if word.endswith('th'))
    return (rf'(?:{clock}'
            rf'|oh{join}(?P<zero_unit>{cardinal_units})'
            rf'|{hundred_words}(?P<hundred_point>{point_body})?(?:{join}(?P<large_scale>{large_scales}))?'
            rf'|(?:{figures}|(?P<words>{lead_small})(?P<point>{point_body})?)(?:{join}(?P<scale>{scales}))?'
            rf'|(?P<bare>{bare}))')


_NUMBER_PART = re.compile(_get_number_pattern(), re.IGNORECASE)
_NUMBER_SEPARATOR = re.compile(rf'(?:,?{_NUMBER_JOINER}(?:and{_NUMBER_JOINER})?)?', re.IGNORECASE)
_FIGURE_GAP = re.compile('[0-9][.,:][0-9]')
_POINTED_FIGURES = re.compile(r'(?<![0-9])[0-9]+(?:\.[0-9]+)+')
_MONTH_NAMES = frozenset(month.casefold() for month in MONTHS if month)
_MONTH_DAYS = frozenset(map(str, range(1, 32)))
_CHINESE_FIGURES = str.maketrans('零〇一二两兩三四五六七八九萬億', '0012223456789万亿')
_CHINESE_UNITS = {'亿': 10**8, '万': 10**4, '千': 1000, '百': 100, '十': 10}
_CHINESE_DECIMAL_EXPONENTS = {'亿': 8, '万': 4, '千': 3, '百': 2}
_CHINESE_KILO_UNITS = '克米瓦伏安赫焦卡升帕欧吨牛字元'  # 15千克, 150千字 and 38千元
_CHINESE_NUMERAL = '[0-9零〇一二两兩三四五六七八九十百千万萬亿億]'


def _get_chinese_number_pattern():
    """Match a whole run of numerals that spells one number.

    Estimates such as 三四十 and words such as 万一 are not numbers. The last 两
    can be the unit tael (五十两), and a trailing 千 before a metric base unit
    acts as the kilo prefix (十五千克, 1.5千克) for both small and large values.
    """
    steps, zero, two = '一二三四五六七八九', '[零〇]?', '[两兩]'
    digit, lead, code = f'[{steps}]', f'[1-9{steps}两兩]', f'[零〇{steps}]'
    kilo = rf'千(?=[{_CHINESE_KILO_UNITS}])'
    small = (rf'{zero}(?:(?:{lead}千)?(?:{lead}百)?(?:{zero}{digit}?十{digit}?|{zero}{digit})?'
             rf'|[0-9]{{1,24}})')
    times = rf'(?![零〇0]*[万萬亿億])(?:{zero}{two}|{small})'
    number = (rf'(?=[1-9{steps}十]|{two}[百千万萬亿億])'
              rf'(?:{times}(?:[万萬]{small})?[亿億])?(?:{times}[万萬])?{small}')
    # 二〇二五, 九一一 and 九零 are read digit by digit. 三五 and 三四五 are estimates.
    estimates = '|'.join(steps[i:j] for i in range(7) for j in range(i + 3, 10))
    digits = rf'(?!(?:{estimates})(?!{code}))(?:[零〇]{code}?|{code}[零〇]|{code}{{3,}})'
    # 3.5百万, 3.5万亿 and 1.5万千瓦 are one number each.
    decimal = (r'(?=[0-9.]{3,25}(?![0-9.]))[0-9]{1,24}\.[0-9]{1,24}'
               rf'[百千]?[万萬]?[亿億]?(?:{kilo})?')
    integer = rf'(?:{number}|[0-9]{{1,24}}|{digits}|{two}(?!{_CHINESE_NUMERAL}))(?P<kilo>{kilo})?'
    return (rf'(?<!{_CHINESE_NUMERAL})(?<![0-9]\.)'
            rf'(?:{decimal}|(?:{integer}|[0-9]{{25,}})(?!\.[0-9]))'
            rf'(?=[两兩]?(?!{_CHINESE_NUMERAL}))')


_CHINESE_NUMBER = re.compile(_get_chinese_number_pattern())
_LEADING_ZEROS = re.compile('(?<![0-9.])0+')
_CHINESE_TEXT = re.compile(r'[〇\u4e00-\u9fff]')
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
    text = map_word_boundaries_to_spaces(remove_silent_word_characters(text)).translate(_SILENT_FORMAT)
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
    return _ATTACHED_REFERENCE_MARK.sub('', _ELONGATION.sub('', _RANGE_TILDE.sub('-', text)))


def _get_signed_range_signs(text):
    """Bind an explicit endpoint sign to its position among the digits."""
    signs = []
    count = previous_end = 0
    for match in _SIGNED_RANGE.finditer(text):
        count += sum(char.isdecimal() for char in text[previous_end:match.start()])
        sign = match[2].casefold()
        signs.append((count, sign in _NEGATIVE_AMOUNT_SIGNS or sign in ('minus', 'negative')))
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
    if allow_signed_ranges:
        for match in (*_SIGNED_RANGE.finditer(gap), *_SIGNED_LIST_ITEM.finditer(gap)):
            range_dashes.update(match.start(i) for i, mark in enumerate(match.groups(), 1) if mark)
    for index, char in enumerate(gap):
        category = unicodedata.category(char)
        if category[0] in 'LNM' or category in ('Zs', 'Sc') or char in _READING_JOINERS:
            continue
        if 0 < index < len(gap) - 1:
            left, right = gap[index - 1], gap[index + 1]
            if index in range_dashes or (char == '.' and left.isdecimal() and right.isdecimal()):
                continue
            if left.isalnum() and right.isalnum():
                if currency_unit_at is None and char == '–':
                    continue
                # Allow "twenty-five" inside the amount. A dash into the denomination separates clauses.
                if char in '-‐‑' and (currency_unit_at is None or index + 1 < currency_unit_at):
                    continue
        return True
    return False


def _get_currency_amount_start(side, index, break_positions):
    """Locate the amount before deciding whether a dash breaks the reading."""
    if not index:
        return None
    if not _is_amount_start(side.rows, index - 1):
        # Skip past a trailing dollar code suffix such as "$7 US".
        for amt, (_, stop, _) in side.suffixes.items():
            if stop == index and _is_amount_start(side.rows, amt):
                index = amt + 1
                break
        else:
            return None
    text = side.text
    positions = [i for i in range(index) if not side.notes[i]]
    rows = [side.rows[i] for i in positions]
    amount = len(rows) - 1
    while amount:
        word, start, _ = rows[amount]
        prior, _, end = rows[amount - 1]
        gap = text[end:start]
        # Digit groups and decimal points belong to one number.
        space_group = len(gap) == 1 and unicodedata.category(gap) == 'Zs' and len(word) == 3
        if (gap in ('.', ',') or space_group) and word.isdigit() and prior.isdigit():
            amount -= 1
            continue
        dash = gap.strip()
        # Follow a signed range when locating its unit. The break check
        # below still requires the endpoint signs to agree.
        if word.isdecimal() and prior.isdecimal() and _SIGNED_RANGE.search(text[end - 1:start + 1]):
            amount -= 1
            continue
        if any(c != '−' and unicodedata.category(c) != 'Pd' for c in dash):
            break
        if word.isdecimal():
            if prior.isdecimal() and (dash or positions[amount] in break_positions):
                amount -= 1
                continue
            # Speech preparation can spell a digit range with "to".
            if (prior == 'to' and amount >= 2 and rows[amount - 2][0].isdecimal()
                    and gap.isspace() and text[rows[amount - 2][2]:rows[amount - 1][1]].isspace()):
                amount -= 2
                continue
        if prior == 'a':
            if word not in _AMOUNT_SCALES and word not in _UNIT_FRACTIONS:
                break
        elif prior == 'and':
            # Require a scale on the left or a fraction on the right.
            fraction = word == 'a' and amount + 1 < len(rows) and rows[amount + 1][0] in _UNIT_FRACTIONS
            if amount < 2 or (not fraction and rows[amount - 2][0] not in _AMOUNT_SCALES):
                break
        elif word == 'a' and prior not in _UNIT_FRACTIONS:
            break
        elif prior.isnumeric():
            if word not in _AMOUNT_SCALES and word != 'and':
                break
        elif prior not in _AMOUNT_WORDS:
            break
        amount -= 1
    if not _is_amount_start(rows, amount) or rows[amount][0] in _AMOUNT_SCALES:
        return None
    return positions[amount]


class _ReadingSide(NamedTuple):
    text: str
    rows: list[tuple[str, int, int]]
    notes: list[bool]
    prefixes: dict[int, tuple[int, str | None]]
    suffixes: dict[int, tuple[int, int, str | None]]
    code_indices: frozenset[int]
    prepared_prefixes: dict[int, int]
    decimal_points: frozenset[int]


_SIGNED_SYMBOL = re.compile(
    rf'(?:(?:minus|negative|plus|positive)\s+|[{_AMOUNT_SIGNS}]\s*)?'
    rf'(?:(?:[a-z]{{1,3}})?[{_CURRENCY_CHARS}]\s*[{_AMOUNT_SIGNS}]?\s*\d+(?:[.,]\d+)*'
    rf'|\d+(?:[.,]\d+)*\s*[{_CURRENCY_CHARS}])')


def _get_decimal_points(text):
    """Find the point in 3.50. The points in 12.10.1999 and 3.10.2 separate whole numbers."""
    return frozenset(match.start() + match[0].index('.') for match in _POINTED_FIGURES.finditer(text)
                     if match[0].count('.') == 1)


def _get_prepared_money_prefixes(text, rows):
    """Map the amount of prepared money to the first token of a written dollar code before it."""
    if 'dollar' not in text and 'cent' not in text:
        return {}
    starts = {start: i for i, (_, start, _) in enumerate(rows)}
    found = {}
    for money in _PREPARED_MONEY.finditer(text):
        amount = starts.get(money.start())
        if amount is None:
            continue
        match = _WRITTEN_DOLLAR_CODE.search(text, max(0, money.start() - 40), money.start())
        if not match or not ('.' in match[1] or match[1].isupper()):
            continue
        code = _get_spaced_dollar_code(match[1])
        first = starts.get(match.start(1))
        if code and len(code) > 1 and code in _DOLLAR_PREFIX_NAMES and first is not None and first < amount:
            found[amount] = first
    return found


def _get_reading_side(text, rows, notes, *, prepared=False):
    """Keep comparison offsets while excluding punctuation inside silent cues."""
    def mask_note(match):
        # A transcript can wrap the entire denomination, as in "(U.S. dollars)".
        content = ' '.join(match[0][1:-1].casefold().split())
        if content in _WRAPPED_DENOMINATIONS or (match[0][0] == '(' and _SIGNED_SYMBOL.fullmatch(content)):
            return match[0]
        parts = content.rsplit(None, 1)
        if (len(parts) == 2 and parts[1] in ('dollar', 'dollars')
                and (parts[0] in _DOLLAR_QUALIFIERS or parts[0] in _DOLLAR_NAMES)):
            return match[0]
        return ' ' * len(match[0])

    masked = notes.sub(mask_note, text)
    flags = [masked[start] == ' ' for _, start, _ in rows]
    prefixes = _get_dollar_prefixes(masked, rows, flags)
    suffixes = _get_dollar_suffixes(masked, rows)
    prepared_prefixes = _get_prepared_money_prefixes(masked, rows) if prepared else {}
    codes = {i for end, (first, _) in prefixes.items() for i in range(first, end)}
    codes.update(i for end, first in prepared_prefixes.items() for i in range(first, end))
    codes.update(i for first, end, _ in suffixes.values() for i in range(first, end))
    return _ReadingSide(masked, rows, flags, prefixes, suffixes, frozenset(codes), prepared_prefixes,
                        _get_decimal_points(masked))


def _is_amount_start(rows, index):
    word = rows[index][0]
    return (word.isnumeric() or word in _AMOUNT_WORDS or
            ("'" in word and _APOSTROPHE_GROUPED_AMOUNT.fullmatch(word) is not None) or
            (word == 'a' and index + 1 < len(rows) and rows[index + 1][0] in _AMOUNT_SCALES | _UNIT_FRACTIONS))


def _get_spaced_dollar_code(code):
    # Recognize three-letter codes even when ASR loses the capitals. Keep
    # two-letter words like "us" and unrelated capitals like "NET" as prose.
    if '.' in code:
        code = ''.join(code.replace('.', '').split()).upper()
    if len(code) == 3 and code.isascii():
        code = code.upper()
    if code in _DOLLAR_PREFIX_NAMES or code in _OTHER_DOLLAR_SIGN_CODES:
        return code
    return None


def _get_written_dollar_start(side, stop, name, unmatched):
    """Return the first token of the abbreviation that expands to this name."""
    match = _WRITTEN_DOLLAR_CODE.search(side.text, max(0, stop - 40), stop)
    if not match or name not in _DOLLAR_NAMES:
        return None
    first = bisect_left(side.rows, match.start(1), key=lambda row: row[1])
    if first == len(side.rows) or side.rows[first][1] != match.start(1):
        return None
    end = bisect_left(side.rows, match.end(1), lo=first, key=lambda row: row[1])
    if unmatched is not None and not unmatched.issuperset(range(first, end)):
        return None
    code = _get_spaced_dollar_code(match[1])
    if code:
        return first if _DOLLAR_PREFIX_NAMES.get(code, '').casefold() == name else None
    letters = [char for char in match[1].casefold() if char.isalpha()]
    remaining = iter(name)
    if (len(letters) >= 2 and match[1][0].isupper()
            and letters[0] == name[0] and all(char in remaining for char in letters)):
        return first
    return None


def _get_dollar_suffixes(text, rows):
    """Bind a trailing code to its dollar amount and retain its token span."""
    if '$' not in text:
        return {}
    starts = {start: i for i, (_, start, _) in enumerate(rows)}
    suffixes = {}
    for match in _DOLLAR_CODE_SUFFIX.finditer(text):
        amount, first = starts.get(match.start(1)), starts.get(match.start(2))
        if amount is None or first is None:
            continue
        spelling = match[2]
        dotted = '.' in spelling
        code = _get_spaced_dollar_code(spelling)
        if dotted and not code:
            # The next word can look like a third initial, as in "$5 U.S. a day".
            code = _get_spaced_dollar_code(spelling.rsplit(None, 1)[0])
        if code:
            name = _DOLLAR_PREFIX_NAMES.get(code)
            end = first + (len(code) if dotted else 1)
            suffixes[amount] = first, end, name.casefold() if name else None
    return suffixes


_SHORTHAND_AMOUNT = re.compile(r'^\d+(?:[kmbt]|bn|mn|tn)$')


def _is_amount_or_shorthand(rows, index):
    return _is_amount_start(rows, index) or _SHORTHAND_AMOUNT.fullmatch(rows[index][0]) is not None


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
        spelling = text[start:offsets[match.end(1)]]
        code = spelling.rstrip()
        if (match.end(1) < match.end() - 1
                and (not code[0].isalpha() or code.casefold() in _AMOUNT_WORDS)):
            # The preceding number in "5-$6" is the other range endpoint.
            continue
        if code != spelling and '.' not in code:
            if code.isascii():
                code = _get_spaced_dollar_code(code)
                if not code:
                    continue
            elif not code.isupper():
                continue
        end = first + len(code.rstrip('.').split('.'))
        while end < len(notes) and notes[end]:
            end += 1
        if end >= len(rows) or not _is_amount_or_shorthand(rows, end):
            continue
        # Validate the letters before case folding (ſ becomes s). The spaces
        # between dotted ASCII initials can be Unicode space separators.
        name = None
        if _DOTTED_DOLLAR_QUALIFIER.fullmatch(code):
            name = _DOLLAR_PREFIX_NAMES.get(_get_spaced_dollar_code(code))
        elif code.isascii():
            # Preserve case-insensitive attached spellings from speech preparation.
            # Additional ISO codes need their uppercase spelling.
            name = _DOLLAR_PREFIX_NAMES.get(code) or _SPOKEN_CURRENCIES.get(code.upper())
        prefixes[end] = first, name.casefold() if name else None
    return prefixes


def _get_dollar_code_reading(side, first, end):
    # Even an unknown code belongs to the amount. It cannot identify a currency.
    if end in side.prefixes and side.prefixes[end][0] == first:
        return 'numeric_normalization' if side.prefixes[end][1] else 'unknown_currency_prefix'
    for start, stop, name in side.suffixes.values():
        if first <= start and stop <= end and all(side.notes[first:start]) and all(side.notes[stop:end]):
            return 'numeric_normalization' if name else 'unknown_currency_prefix'
    return None


def _get_reading_keys(words, side):
    # Do not align the initials in "U.S.$5" with the unit after "5" instead
    # of aligning the amount. Keep the original token coordinates for evidence.
    if not side.code_indices and not any(side.notes):
        return words
    keys = words.copy()
    # A digit in "[music. 5]" must not take the place of the spoken five.
    for i, note in enumerate(side.notes):
        if note and _is_amount_start(side.rows, i):
            keys[i] = '[' + words[i] + ']'
    for i in side.code_indices:
        keys[i] = '$' + words[i]
    return keys


def _unmask_matching_side_codes(words, keys, side, other_words, other_side):
    """Unmask a currency code token when the other side keeps it beside the same digit."""
    if not side.code_indices:
        return
    all_prefixes = [*(side.prefixes.items()), *((k, (v, None)) for k, v in side.prepared_prefixes.items())]
    for amount_idx, (first, _) in all_prefixes:
        if amount_idx >= len(words):
            continue
        code_indices = [i for i in range(first, amount_idx) if not side.notes[i]]
        if not code_indices:
            continue
        code_tokens = [words[i] for i in code_indices]
        amount_word = words[amount_idx]
        span = len(code_tokens)
        # The transcript can speak the sign of "U.S.$-50" after the code, as in "U S minus 50".
        # The notation check still compares the sign.
        code_ends = (k - ((other_words[k - 1],) in _SPOKEN_PREFIX_SIGNS)
                     for k in range(span, len(other_words)) if other_words[k] == amount_word)
        other_hits = sum(
            1 for k in code_ends
            if other_words[k - span:k] == code_tokens
            and all(not other_side.notes[pos] and pos not in other_side.code_indices for pos in range(k - span, k))
        )
        self_plain_hits = sum(
            1 for k in range(span, len(words))
            if words[k] == amount_word
            and words[k - span:k] == code_tokens
            and all(not side.notes[pos] and pos not in side.code_indices for pos in range(k - span, k))
        )
        if other_hits > self_plain_hits:
            for i in code_indices:
                keys[i] = words[i]
    for amount_idx, (first, end, _) in side.suffixes.items():
        if amount_idx >= len(words):
            continue
        code_indices = [i for i in range(first, end) if not side.notes[i]]
        if not code_indices:
            continue
        code_tokens = [words[i] for i in code_indices]
        amount_word = words[amount_idx]
        span = len(code_tokens)
        other_hits = sum(
            1 for k in range(len(other_words) - span)
            if other_words[k] == amount_word
            and other_words[k + 1:k + 1 + span] == code_tokens
            and all(not other_side.notes[pos] and pos not in other_side.code_indices for pos in range(k + 1, k + 1 + span))
        )
        self_plain_hits = sum(
            1 for k in range(len(words) - span)
            if words[k] == amount_word
            and words[k + 1:k + 1 + span] == code_tokens
            and all(not side.notes[pos] and pos not in side.code_indices for pos in range(k + 1, k + 1 + span))
        )
        if other_hits > self_plain_hits:
            for i in code_indices:
                keys[i] = words[i]


def _unmask_literal_wrapped_tokens(words, keys, side, side_text, other_side, other_text):
    """Unmask a wrapped token such as "(5)" when authored text has the exact same wrapper."""
    if not any(side.notes):
        return
    authored_wrapped = set()
    for i, (word, start, stop) in enumerate(other_side.rows):
        if other_side.notes[i] or start == 0 or stop >= len(other_text):
            continue
        left_ch, right_ch = other_text[start - 1], other_text[stop]
        if _NOTE_WRAPPERS.get(left_ch) == right_ch:
            authored_wrapped.add((left_ch, word, right_ch))
    if not authored_wrapped:
        return
    for j, (word, start, stop) in enumerate(side.rows):
        if not side.notes[j] or keys[j] != '[' + words[j] + ']':
            continue
        if start == 0 or stop >= len(side_text):
            continue
        left_ch, right_ch = side_text[start - 1], side_text[stop]
        if (left_ch, word, right_ch) in authored_wrapped:
            keys[j] = words[j]


def _get_trailing_sign_end(side, index):
    """Return the offset after a currency sign that belongs to the amount before it, as in "500€"."""
    rows = side.rows
    if not _is_amount_or_shorthand(rows, index):
        return None
    end = rows[index][2]
    following = index + 1
    gap = side.text[end:rows[following][1]] if following < len(rows) else side.text[end:]
    sign = gap.lstrip(_AMOUNT_SPACES)[:1]
    if not sign or sign not in _CURRENCY_SIGNS:
        return None
    before, _, after = gap.partition(sign)
    # In "5 €6" and "5€6" the sign opens the next amount. In "5€ 6" it closes the first one.
    if (following < len(rows) and _is_amount_or_shorthand(rows, following)
            and not (after.strip(_AMOUNT_SPACES + _AMOUNT_SIGNS + _INEXACT_AMOUNT_SIGNS) if before else after)):
        return None
    return end + len(before) + 1


def _is_amount_continuation(side, index):
    """True for the later digits and scale words of one amount, as in "1,500.50" and "5 million"."""
    if not 0 < index < len(side.rows):
        return False
    word, start, _ = side.rows[index]
    prior, _, end = side.rows[index - 1]
    gap = side.text[end:start]
    if word in _AMOUNT_SCALES:
        return not gap.strip(_AMOUNT_SPACES) and _is_amount_or_shorthand(side.rows, index - 1)
    return (word.isdecimal() and prior.isdecimal() and len(gap) == 1
            and (gap in _AMOUNT_SEPARATORS or gap in _AMOUNT_SPACES and len(word) == 3))


def _get_trailing_currency_sign(side, index):
    if _is_amount_continuation(side, index):
        return None
    while _is_amount_continuation(side, index + 1):
        index += 1
    end = _get_trailing_sign_end(side, index)
    return side.text[end - 1] if end else None


def _get_amount_prefix(side, index):
    boundary = _get_boundary_before_cues(side, index)
    previous_end = (_get_trailing_sign_end(side, boundary - 1) or side.rows[boundary - 1][2]) if boundary else 0
    # The currency symbol and the amount sign can have spaces on either side.
    prefix = side.text[previous_end:side.rows[index][1]].rstrip(_AMOUNT_SPACES)
    if prefix and prefix[-1] in _AMOUNT_SIGNS + _INEXACT_AMOUNT_SIGNS:
        prefix = prefix[:-1].rstrip(_AMOUNT_SPACES)
    return prefix


def _get_currency_symbol(side, index):
    prefix = _get_amount_prefix(side, index)
    symbol = prefix[-1:]
    if symbol == '$':
        name = side.prefixes.get(index, (index, ''))[1]
        if index in side.suffixes:
            suffix_name = side.suffixes[index][2]
            if name is None or (name and name != suffix_name):
                return None
            name = suffix_name
        # An unrecognized prefix, e.g. R$, is distinct from a bare dollar sign.
        if name is None:
            return None
        if name:
            return _DOLLAR_CODES[name] + '$'
    # A token ending in a combining mark can extend past the regex match.
    if index and prefix in ('$', '.$'):
        return None
    return symbol if symbol in _CURRENCY_SIGNS else _get_trailing_currency_sign(side, index)


def _is_currency_conflict(expected, observed):
    if not expected or not observed or expected == observed:
        return False
    # A bare dollar sign leaves the country unspecified.
    return not ('$' in (expected, observed) and expected.endswith('$') and observed.endswith('$'))


def _get_observed_minor_unit(side, index):
    """Keep an explicit denomination such as cents or pence with its symbol."""
    first, after, _ = side.suffixes.get(index, (index, index + 1, None))
    end = _get_trailing_sign_end(side, after - 1) or side.rows[after - 1][2]
    if after - first > 1 and side.text.startswith('.', end):
        end += 1  # Final period of a dotted code such as C.A.D.
    previous_word = side.rows[index][0]
    for pos in range(after, len(side.rows)):
        if side.notes[pos]:
            continue
        word, start, stop = side.rows[pos]
        gap = side.text[end:start]
        # A hyphen within a spelled amount is not a clause break.
        hyphenated = (len(gap) == 1 and gap in '-‐‑'
                      and previous_word in _AMOUNT_WORDS and word in _AMOUNT_WORDS)
        if (gap.strip(_AMOUNT_SPACES) and not hyphenated
                and not (len(gap) == 1 and gap in _AMOUNT_SEPARATORS)):
            break
        if word not in ('and', 'plus') and not _is_amount_start(side.rows, pos):
            return _MINOR_CURRENCY_UNITS.get(word)
        end, previous_word = _get_trailing_sign_end(side, pos) or stop, word
    return None


def _get_amount_sign(side, index, *, allow_spaced=False, prefix_start=None):
    """Read a unary sign next to the amount or before its currency code."""
    first = side.prefixes.get(index, (index, None))[0] if prefix_start is None else prefix_start
    for pos in ((index, first) if first != index else (index,)):
        prev_end = side.rows[pos - 1][2] if pos else 0
        stop = side.rows[pos][1]
        gap = side.text[prev_end:stop]
        if pos != first:
            # The last dot in "U.S.$-50" belongs to the prefix.
            prefix = gap.removeprefix('.')
        else:
            # Include the preceding character so "A-5" stays an identifier.
            prefix = side.text[max(0, prev_end - 1):stop]
            if pos and side.rows[pos - 1][0].isdecimal() and gap.strip(_AMOUNT_SPACES + _CURRENCY_CHARS) == '-':
                continue
        match = _SIGNED_PREFIX.search(prefix)
        if match:
            # Only a transcript retaining an authored sign can space it out.
            if not allow_spaced and prefix[match.end(1):match.end(1) + 1].isspace():
                return ''
            return '-' if match[1] in _NEGATIVE_AMOUNT_SIGNS else '+'
    return ''


def _get_kept_dollar_codes(authored, aligned):
    """Keep only whole authored codes whose letters stayed together in the transcript."""
    kept = {}
    spans = [(first, amount, name) for amount, (first, name) in authored.prefixes.items()]
    spans.extend(authored.suffixes.values())
    for first, end, name in spans:
        if not name or first not in aligned:
            continue
        stop = _get_boundary_before_cues(authored, end)
        start = aligned[first]
        if all(aligned.get(pos) == start + pos - first for pos in range(first, stop)):
            kept[start, start + stop - first] = name
    return kept


def _is_inside_dotted_initialism(heard, first, end, *, kept):
    """True when (first, end) is a subslice of a longer dotted initialism like U.S.B. or X.U.S.

    A spaced initial beside a kept code belongs to the next words, as in "$50 U.S. A. Smith signed".
    """
    spaced = end - first > 1 and not kept
    if first > 0:
        before = heard.text[heard.rows[first - 1][2]:heard.rows[first][1]]
        prev_word = heard.rows[first - 1][0]
        if before == '.' or (spaced and before.strip(_AMOUNT_SPACES) == '.'
                             and len(prev_word) == 1 and prev_word.isascii() and prev_word.isalpha()):
            return True
    if end < len(heard.rows):
        after = heard.text[heard.rows[end - 1][2]:heard.rows[end][1]]
        next_word = heard.rows[end][0]
        if after == '.' or (spaced and after.strip(_AMOUNT_SPACES) == '.'
                            and len(next_word) == 1 and next_word.isascii() and next_word.isalpha()
                            and heard.text.startswith('.', heard.rows[end][2])):
            return True
    return False


def _get_transcript_dollar_code(heard, first, end, aligned_heard, kept_codes):
    """A retained code or a new, known multi-letter code. An isolated A or a cup is prose."""
    name = kept_codes.get((first, end))
    if _is_inside_dotted_initialism(heard, first, end, kept=bool(name)):
        return None
    raw = heard.text[heard.rows[first][1]:heard.rows[end - 1][2]]
    if name:
        if end - first > 1:
            for pos in range(first, end - 1):
                if heard.text[heard.rows[pos][2]:heard.rows[pos + 1][1]].removeprefix('.').strip(_AMOUNT_SPACES):
                    return None
    else:
        if end - first > 1 and not _DOTTED_DOLLAR_QUALIFIER.fullmatch(raw):
            return None
        if any(pos in aligned_heard or heard.notes[pos] for pos in range(first, end)):
            return None
        code = _get_spaced_dollar_code(raw)
        if not code or len(code) < 2 or code not in _DOLLAR_PREFIX_NAMES:
            return None
        name = _DOLLAR_PREFIX_NAMES[code].casefold()
    return _DOLLAR_CODES[name] + '$'


def _get_transcript_prefix(heard, j, aligned_heard, kept_codes, authored_sign=''):
    """The sign may precede a code or follow it, as in "-USD 50", "USD -50", or "USD minus 50"."""
    end = _get_boundary_before_cues(heard, j)
    if end:
        candidates = [(end, heard.rows[j][1], ('', *_AMOUNT_SIGNS))]
        if (authored_sign and end > 1 and (end - 1) not in aligned_heard
                and authored_sign in _SPOKEN_PREFIX_SIGNS.get((heard.rows[end - 1][0],), '')
                and not _has_reading_break(heard.text, heard.rows[end - 1][2], heard.rows[j][1])):
            code_end = _get_boundary_before_cues(heard, end - 1)
            if code_end:
                candidates.append((code_end, heard.rows[end - 1][1], ('',)))
        for stop, target_start, allowed_gaps in candidates:
            gap = heard.text[heard.rows[stop - 1][2]:target_start]
            for first in range(max(0, stop - 3), stop):
                code = _get_transcript_dollar_code(heard, first, stop, aligned_heard, kept_codes)
                if code:
                    raw = heard.text[heard.rows[first][1]:heard.rows[stop - 1][2]]
                    # An abbreviation can end in a dot. A period after plain USD or U S ends the reading.
                    between = gap.removeprefix('.') if stop - first > 1 and '.' in raw else gap
                    if between.strip(_AMOUNT_SPACES) in allowed_gaps:
                        return code, (first, stop)
    return None, None


def _get_unaligned_prefix(side, index, aligned_positions, *, prefix_start=None):
    """Return the inserted or deleted word before this amount, skipping sound notes."""
    first = side.prefixes.get(index, (index, None))[0] if prefix_start is None else prefix_start
    pos = _get_boundary_before_cues(side, first) - 1
    if pos < 0 or pos in aligned_positions:
        return ''
    _, start, stop = side.rows[pos]
    # Before a currency prefix ("minus [pause]. US $500"), the insert handler owns the break.
    if (first == index or first not in aligned_positions) and _has_reading_break(side.text, stop, side.rows[first][1]):
        return ''
    return side.text[start:stop]


def _get_inserted_denomination(heard, first, aligned_heard):
    """Leave the whole unit to _get_currency_reading, including unfamiliar qualifiers."""
    count = 0
    for pos in range(first, len(heard.rows)):
        if heard.notes[pos]:
            continue
        if pos in aligned_heard:
            break
        if heard.rows[pos][0] in _DENOMINATIONS:
            return heard.rows[pos][0]
        count += 1
        if count == 4:
            break
    return None


def _get_following_unit(heard, j, aligned_heard, kept_codes):
    """Return the currency code, a spoken unit, or None for a bare amount."""
    # Check the aligned span once when a unit is found. Checking every growing
    # prefix for every amount makes a list with a shared unit cubic.
    aligned_stop = None
    for pos in range(j + 1, len(heard.rows)):
        word, start, stop = heard.rows[pos]
        if heard.notes[pos]:
            continue
        if pos in aligned_heard:
            aligned_stop = start + 1
            denomination = word if word in _DENOMINATIONS else None
        else:
            denomination = _get_inserted_denomination(heard, pos, aligned_heard)
        if denomination:
            if aligned_stop and _has_reading_break(heard.text, heard.rows[j][1], aligned_stop, allow_signed_ranges=True):
                break
            return denomination, None
        if pos in heard.code_indices or _is_amount_or_shorthand(heard.rows, pos) or word in ('and', 'or', 'to'):
            continue
        for end in range(min(pos + 3, len(heard.rows)), pos, -1):
            code = _get_transcript_dollar_code(heard, pos, end, aligned_heard, kept_codes)
            if code:
                # Include the first digit so decimal points and range dashes keep both neighbours.
                if _has_reading_break(heard.text, heard.rows[j][1], start, allow_signed_ranges=True):
                    return None, None
                return code, (pos, end)
        if ((word,) in _SPOKEN_PREFIX_SIGNS or word in _CURRENCY_MODIFIERS or word == 'american'
                or (len(word) == 1 and word.isascii() and word.isalpha()
                    and (heard.text.startswith('.', stop) or (start > 0 and heard.text[start - 1] == '.')))):
            continue
        break
    return None, None


def _get_amount_readings(authored, heard, aligned, aligned_heard):
    """Bind codes once so the number and the inserted initials share the same evidence."""
    readings, code_spans = {}, set()
    kept = _get_kept_dollar_codes(authored, aligned)
    for i, j in aligned.items():
        if (i < 0 or authored.notes[i] or heard.notes[j] or not _is_amount_or_shorthand(authored.rows, i)
                or not _get_currency_symbol(authored, i) or _get_currency_symbol(heard, j)
                or j in heard.prefixes or _get_amount_prefix(heard, j)[-1:] in _CURRENCY_SIGNS):
            continue
        authored_sign = _get_amount_sign(authored, i)
        unit, span = _get_transcript_prefix(heard, j, aligned_heard, kept, authored_sign=authored_sign)
        first = span[0] if span else None
        if not unit:
            unit, span = _get_following_unit(heard, j, aligned_heard, kept)
        if span:
            code_spans.add(span)
        readings[j] = first, unit
    return readings, code_spans


def _is_thousands_group_candidate(authored, i, k, right_digits):
    """True when a 3-digit trailing part could represent a grouped integer rather than a decimal."""
    if len(right_digits) != 3:
        return False
    left_word = authored.rows[i + k][0]
    if k > 0 or _is_amount_continuation(authored, i + k):
        return True
    return 1 <= len(left_word) <= 3 and bool(left_word.lstrip('0'))


def _get_notation_change(authored, heard, i, j, aligned, aligned_heard, english, readings):
    """Check notation that word alignment leaves out. Keep the original token positions."""
    if (authored.notes[i] or heard.notes[j] or not _is_amount_or_shorthand(authored.rows, i)
            or not _is_amount_or_shorthand(heard.rows, j)):
        return None
    symbol, other = _get_currency_symbol(authored, i), _get_currency_symbol(heard, j)
    word, start, end = authored.rows[i]
    heard_prefix_start, unit = readings.get(j, (None, None))
    # Keep the actual currency in the evidence. USD and CAD cannot confirm each other.
    currency = other or (unit if unit and unit.endswith('$') else None)
    if _is_currency_conflict(symbol, currency):
        return 'currency_symbol_mismatch', 1, symbol + word, currency + heard.rows[j][0], False
    is_decimal_token = word.isdecimal()
    if not is_decimal_token and _SHORTHAND_AMOUNT.fullmatch(word) is None:
        return None

    sign = _get_amount_sign(authored, i)
    spoken_sign = _get_amount_sign(heard, j, allow_spaced=bool(sign), prefix_start=heard_prefix_start)
    prefix = _get_unaligned_prefix(heard, j, aligned_heard, prefix_start=heard_prefix_start)
    if not prefix and heard_prefix_start is not None:
        inner_prefix = _get_unaligned_prefix(heard, j, aligned_heard)
        if sign and sign in _SPOKEN_PREFIX_SIGNS.get((inner_prefix.casefold(),), ''):
            prefix = inner_prefix
    inserted_signs = _SPOKEN_PREFIX_SIGNS.get((prefix.casefold(),), '')
    deleted = _get_unaligned_prefix(authored, i, aligned)
    deleted_signs = _SPOKEN_PREFIX_SIGNS.get((deleted.casefold(),), '')
    # The insert handler already reports "about US $500" for "-US$500".
    heard_has_prefixed_approx = j in heard.prefixes and '~' in inserted_signs
    bare = j in readings and not unit and prefix.casefold() not in _DENOMINATIONS
    if bare and i:
        gap = authored.text[authored.rows[i - 1][2]:start].strip(_AMOUNT_SPACES + _CURRENCY_CHARS)
        # One sign can cover both ends of "$25–$50".
        if gap in ('-', '–') and _get_currency_symbol(authored, i - 1) == symbol:
            bare = False
    lost_sign = bool(sign and spoken_sign != sign and sign not in inserted_signs and not heard_has_prefixed_approx)
    added_sign = bool(not sign and spoken_sign and spoken_sign not in deleted_signs)
    sign_changed = lost_sign or added_sign
    if bare or sign_changed:
        size = 1
        while (aligned.get(i + size) == j + size and _is_amount_continuation(authored, i + size)
               and _is_amount_continuation(heard, j + size)):
            size += 1
        # A spoken unit or kept code has its own evidence. Report just the sign when present.
        shown_written_symbol = (symbol or '') if bare or other else ''
        written = sign + shown_written_symbol + authored.text[start:authored.rows[i + size - 1][2]]
        spoken = spoken_sign + (other or '') + heard.text[heard.rows[j][1]:heard.rows[j + size - 1][2]]
        return 'number_notation_mismatch', size, written, spoken, not english and not lost_sign

    if (not is_decimal_token or i + 1 >= len(authored.rows) or aligned.get(i + 1) != j + 1
            or not authored.rows[i + 1][0].isdecimal() or heard.notes[j + 1]):
        return None
    before = authored.text[end:authored.rows[i + 1][1]].strip()
    after = heard.text[heard.rows[j][2]:heard.rows[j + 1][1]].strip()
    slash, dash = ('/', '⁄', '∕'), ('-', '‐', '‑', '‒', '–')
    fraction = before in slash and after in dash or before in dash and after in slash
    if fraction:
        # A longer chain on either side can be a date or an identifier.
        for side, base_idx in ((authored, i), (heard, j)):
            for pos in (base_idx - 1, base_idx + 1):
                if 0 <= pos < len(side.rows) - 1:
                    gap = side.text[side.rows[pos][2]:side.rows[pos + 1][1]].strip()
                    if gap in slash + dash and side.rows[pos][0].isdecimal() and side.rows[pos + 1][0].isdecimal():
                        return None
        return ('number_notation_mismatch', 2, authored.text[start:authored.rows[i + 1][2]],
                heard.text[heard.rows[j][1]:heard.rows[j + 1][2]], False)

    if english is False:
        return None
    # Scan the full aligned dot/comma digit chain so an ambiguous thousands group
    # ("1,234" vs "1.234") never masks an unambiguous decimal swap (".56" vs ",56").
    size = 1
    while (i + size < len(authored.rows) and aligned.get(i + size) == j + size
           and authored.rows[i + size][0].isdecimal() and not heard.notes[j + size]):
        a_raw = authored.text[authored.rows[i + size - 1][2]:authored.rows[i + size][1]]
        h_raw = heard.text[heard.rows[j + size - 1][2]:heard.rows[j + size][1]]
        if (a_raw.strip() in ('.', ',') and h_raw.strip() in ('.', ',')
                and (a_raw in ('.', ',') or h_raw in ('.', ','))):
            size += 1
        else:
            break
    if size >= 2:
        swaps = set()
        has_decimal_swap = False
        unambiguous = False
        for k in range(size - 1):
            a_end = authored.rows[i + k][2]
            h_end = heard.rows[j + k][2]
            a_sep = authored.text[a_end:authored.rows[i + k + 1][1]].strip()
            h_sep = heard.text[h_end:heard.rows[j + k + 1][1]].strip()
            if {a_sep, h_sep} == {'.', ','}:
                swaps.add((a_sep, h_sep))
                if a_end in authored.decimal_points or h_end in heard.decimal_points:
                    has_decimal_swap = True
                    if not _is_thousands_group_candidate(authored, i, k, authored.rows[i + k + 1][0]):
                        unambiguous = True
        if has_decimal_swap:
            if len(swaps) > 1:
                unambiguous = True
            return ('number_notation_mismatch', size, authored.text[start:authored.rows[i + size - 1][2]],
                    heard.text[heard.rows[j][1]:heard.rows[j + size - 1][2]], not unambiguous)
    return None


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
    if unit == 'yen' and not name:
        return '¥'
    return None


def _get_reading_opcodes(wanted, observed, expected, heard, *, wanted_text='', observed_text=''):
    if wanted != observed:
        wanted = _get_reading_keys(wanted, expected)
        observed = _get_reading_keys(observed, heard)
        expected_words = [r[0] for r in expected.rows]
        observed_words = [r[0] for r in heard.rows]
        _unmask_matching_side_codes(expected_words, wanted, expected, observed_words, heard)
        _unmask_matching_side_codes(observed_words, observed, heard, expected_words, expected)
        if wanted_text and observed_text:
            _unmask_literal_wrapped_tokens(observed_words, observed, heard, observed_text, expected, wanted_text)
    for kind, left, right, start, end in get_speech_token_opcodes(wanted, observed):
        # A silent cue opposite extra words is not a spoken replacement. One or two
        # words, or a repeated sound, can be the cue itself: "(laughs)" as "ha ha ha".
        if kind == 'replace':
            source_cue = all(expected.notes[left:right])
            heard_cue = all(heard.notes[start:end])
            written = {wanted[i] for i in range(left, right) if not expected.notes[i]}
            spoken = {observed[i] for i in range(start, end) if not heard.notes[i]}
            if (source_cue and (len(spoken) >= _REPEATED_PHRASE_MIN_WORDS or _CURRENCY_UNITS & spoken)
                    or heard_cue and _CURRENCY_UNITS & written and written <= _CURRENCY_UNIT_WORDS):
                yield 'delete', left, right, start, start, source_cue
                yield 'insert', right, right, start, end, heard_cue
                continue
        yield kind, left, right, start, end, False


class _Number(NamedTuple):
    first: int
    stop: int
    digits: str
    ordinal: bool
    written: bool  # in figures, not words
    clock: bool = False


def _get_spoken_value(words):
    value = 0
    for word in words:
        # "and" adds nothing.
        value = value * 100 if word == 'hundred' else value + _NUMBER_VALUES.get(word, int(word == 'a'))
    return value


def _read_number(side, index, stop):
    """Read the longest single number from a token, in figures or English words."""
    rows, text = side.rows, side.text
    start, last = rows[index][1], rows[stop - 1][2]
    # ".45" is read "forty-five" or "point four five".
    if re.fullmatch(r'\W?\.', text[max(0, start - 2):start]):
        return None
    total, limit, end = Decimal(0), None, start
    digits, said, clock = '', [], False
    # Each part must be smaller than the scale before it: "five million, two thousand and six".
    while limit != 1:
        if limit:
            separator = _NUMBER_SEPARATOR.match(text, end)
            part_start = separator.end() if separator is not None else end
        else:
            part_start = start
        match = _NUMBER_PART.match(text, part_start, last)
        if not match:
            break
        if match['decimals'] and match.start('decimals') not in side.decimal_points:
            match = _NUMBER_PART.match(text, match.start(), match.start('decimals'))
        part = {name: (value or '').casefold() for name, value in match.groupdict().items()}
        if part['clock'] or part['zero_unit']:
            # "5:30" and "oh five" are complete numbers, and never the rest of a longer one.
            if not limit:
                digits = part['clock'] or f"0{_NUMBER_VALUES[part['zero_unit']]}"
                clock, end = bool(part['clock']), match.end()
            break
        words = re.findall(r'\w+', part['hundred_words'] or part['words'])
        scale = part['large_scale'] or part['scale'] or part['bare']
        decimals, part_end = part['decimals'], match.end()
        # Money with two-digit cents is spoken as two numbers: "$5.50" is "5 dollars and 50 cents".
        if len(decimals) == 3 and not scale and _get_currency_symbol(side, index):
            decimals, part_end = '', match.end('figures')
        point_text = part['hundred_point'] or part['point']
        if point_text:
            decimals = '.' + ''.join(_SPOKEN_DIGITS[word] for word in re.findall(r'\w+', point_text)[1:])
        amount = (part['figures'].replace(',', '')
                  or str(_get_spoken_value(words) if words else 1)) + decimals.rstrip('0.')
        size = _NUMBER_SCALES.get(scale, 1)
        value = Decimal(amount) * size
        if limit and not (size < limit and 0 < value < limit):
            break
        total += value
        # Decimal rounds a longer sum to 28 digits, and that can hide a change.
        if (limit or size > 1) and len(total.as_tuple().digits) > 27:
            return None
        digits = format(total.normalize(), 'f') if limit or size > 1 else amount  # "007" keeps its zeros
        said += [*words, part['suffix'], scale]
        limit, end = size, part_end
    after = index + 1
    while after < stop and rows[after - 1][2] < end:
        after += 1
    ordinals = [_ORDINAL_NUMBER.search(word) is not None for word in said if word]
    if rows[after - 1][2] != end or any(ordinals[:-1]):
        return None
    return _Number(index, after, digits, any(ordinals), text[start].isdecimal(), clock)


def _is_spoken_notation(authored, heard, left, right, start, end, *, english):
    """Accept a complete spoken quantity only when its value, sign and unit agree."""
    if (not authored.rows[left][0].isdecimal() or not heard.rows[start][0].isalpha()
            or any(heard.notes[start:end]) or any(authored.notes[left:right])
            or _get_number_marks(heard, start, end)):
        return False
    written = authored.text[authored.rows[left][1]:authored.rows[right - 1][2]]
    words = [r[0] for r in heard.rows[start:end]]
    marks = _get_number_marks(authored, left, right)
    if any(not re.fullmatch(_NUMBER_JOINER, heard.text[a[2]:b[1]]) for a, b in pairwise(heard.rows[start:end])):
        return False
    if not marks and written in ('1/2', '1/4', '1⁄2', '1⁄4'):
        # In prose without a language, a slash can also be part of a date.
        return ((english or right - left == len(authored.rows)) and len(words) == 2
                and words[0] in ('one', 'a') and words[1] == ('half' if written.endswith('2') else 'quarter'))
    symbol = _get_currency_symbol(authored, left)
    sign = _get_amount_sign(authored, left)
    if not symbol and not sign and '.' not in written:
        return False
    expected_marks = ({symbol} if symbol else set()) | ({'−'} if sign == '-' else {'+'} if sign == '+' else set())
    if marks != expected_marks:
        return False
    if sign == '-':
        if words[0] not in ('minus', 'negative'):
            return False
        start += 1
    elif sign == '+':
        if words[0] not in ('plus', 'positive'):
            return False
        start += 1
    if symbol:
        if symbol != _get_spoken_currency_symbol(words[-1], ''):
            return False
        end -= 1
    if start >= end or not re.fullmatch(_MONEY_AMOUNT + r'(?:\.\d+)?', written):
        return False
    number = _read_number(authored, left, right)
    spoken = _read_number(heard, start, end)
    return (number is not None and number.stop == right and spoken is not None and spoken.stop == end
            and not spoken.ordinal and number.digits == spoken.digits)


def _get_numbers(side, first, stop):
    """List the numbers between two tokens. Those said without a pause share a group."""
    groups = []
    index = first
    while index < stop:
        number = _read_number(side, index, stop)
        if not number:
            index += 1
            continue
        gap = side.text[side.rows[index - 1][2]:side.rows[index][1]] if groups else ''
        if re.fullmatch(_NUMBER_JOINER, gap) and groups[-1][-1].stop == index:
            groups[-1].append(number)
        else:
            groups.append([number])
        index = number.stop
    return groups


def _is_month_day(side, number):
    """True for a day straight after a month with a capital letter: "May 5", but not "may 5" or "May. 5"."""
    word, start, end = side.rows[number.first - 1]
    return (number.first > 0 and word in _MONTH_NAMES and side.text[start].isupper() and number.digits in _MONTH_DAYS
            and not side.text[end:side.rows[number.first][1]].strip(_AMOUNT_SPACES))


def _get_clock_times(group):
    """List the times in a group. "five thirty" and "five oh five" are times too."""
    if (len(group) == 2 and group[0].digits.isdigit() and group[1].digits.isdigit()
            and len(group[1].digits) == 2 and not any(n.ordinal for n in group)):
        return [':'.join(n.digits for n in group)]
    return [n.digits for n in group] if all(n.clock for n in group) else []


def _is_same_number(authored, written, spoken):
    """Compare two groups of numbers. None means the difference proves nothing."""
    wanted, observed = [n.digits for n in written], [n.digits for n in spoken]
    if any(n.clock for n in written + spoken):
        wanted, observed = _get_clock_times(written), _get_clock_times(spoken)
        if not wanted or len(wanted) != len(observed):
            return None
        if wanted == observed:
            return True
        # "05:30" is the same time as "5:30", but not the same reading.
        same_time = ([[part.lstrip('0') for part in time.split(':')] for time in wanted]
                     == [[part.lstrip('0') for part in time.split(':')] for time in observed])
        return None if same_time else False
    if wanted == observed:
        forms, heard_forms = [n.ordinal for n in written], [n.ordinal for n in spoken]
        dated = forms[1:] == heard_forms[1:] and _is_month_day(authored, written[0])
        return True if forms == heard_forms or dated else None
    for one, many in ((written, spoken), (spoken, written)):
        # "nineteen eighty-four" and "nine one one" spell out the figures of one number.
        joined = ''.join(n.digits for n in many)
        if (len(one) == 1 < len(many) and not one[0].ordinal
                and (joined + one[0].digits).isdigit() and len(joined) == len(one[0].digits) >= 3
                and not any(n.written or n.ordinal for n in many)):
            return joined == one[0].digits
    if len(wanted) != len(observed) or [*map(Decimal, wanted)] == [*map(Decimal, observed)]:
        return None
    return False


def _get_number_marks(side, first, stop):
    """Signs and symbols around a number change what is read, so both sides need the same ones."""
    before = side.text[side.rows[first - 1][2] if first else 0:side.rows[first][1]]
    after = side.text[side.rows[stop - 1][2]:side.rows[stop][1] if stop < len(side.rows) else None]
    marks = {c for c in before + after if unicodedata.category(c) in ('Sc', 'Sm', 'So') or c in '%/#'}
    sign = _get_amount_sign(side, first)
    if sign == '-':
        marks.add('−')
    elif sign == '+':
        marks.difference_update('＋﹢')
        marks.add('+')
    return marks


def _is_cut_off(side, stop):
    """The take or the transcript can stop in the middle of a last number."""
    return stop == len(side.rows) and not side.text[side.rows[-1][2]:].strip()


def _get_chinese_value(text):
    for unit, size in _CHINESE_UNITS.items():
        head, found, tail = text.rpartition(unit)
        if found:
            # 一百五 is 150, 一百零五 is 105, 一百十 is 110, 一千零十五 is 1015.
            rest = _get_chinese_value(tail) * (size // 10 if len(tail) == 1 and tail.isdecimal() else 1)
            lead = _get_chinese_value(head) if head.lstrip('0') else (1 if not head or unit == '十' else 0)
            return lead * size + rest
    return int(text or 0)


def _get_chinese_text(side, first, stop):
    """Join tokens with spaces, but keep the point of a decimal such as 3.5万."""
    return ''.join(('.' if start - 1 in side.decimal_points else ' ') + word
                   for word, start, _ in side.rows[first:stop])


def _get_chinese_mismatches(authored, heard, left, right, start, end):
    """Compare Chinese numbers inside otherwise identical text."""
    def read(match):
        text = match[0].translate(_CHINESE_FIGURES)
        if '.' in text:
            num = text.rstrip('百千万亿')
            exp = sum(_CHINESE_DECIMAL_EXPONENTS[unit] for unit in text[len(num):])
            int_part = num.partition('.')[0]
            extra = len(int_part) - len(int_part.lstrip('0') or '0')
            value = Decimal(num) * Decimal(f'1e{exp}') if exp else Decimal(num)
            return '0' * extra + format(value.normalize(), 'f')
        if match.group('kilo'):
            base = text[:-1]
            if base.isdecimal():
                return base + '000' if base.strip('0') else base
            return str(_get_chinese_value(base) * 1000)
        return text if text.isdecimal() else str(_get_chinese_value(text))

    if left >= right or start >= end:
        return None
    written, spoken = _get_chinese_text(authored, left, right), _get_chinese_text(heard, start, end)
    if (_CHINESE_NUMBER.sub('0', written) != _CHINESE_NUMBER.sub('0', spoken)
            or _get_number_marks(authored, left, right) != _get_number_marks(heard, start, end)
            or _is_cut_off(heard, end) and re.match(_CHINESE_NUMERAL, spoken[-1])):
        return None
    wanted, observed = _CHINESE_NUMBER.sub(read, written), _CHINESE_NUMBER.sub(read, spoken)
    if wanted == observed:
        return []
    # 〇〇七 and 7 have the same value, but not the same reading.
    if _LEADING_ZEROS.sub('', wanted) == _LEADING_ZEROS.sub('', observed):
        return None
    return [dict(
        kind='replace', expected_from=left, expected_to=right,
        expected_tokens=[row[0] for row in authored.rows[left:right]], observed_tokens=[observed.strip()])]


def _get_shared_code_tokens(authored, heard, wanted, observed, left, right, start, end, covered, heard_covered):
    """Find a known dollar code that both sides keep beside a changed number, as in "U.S.$50" and "U S 51"."""
    amount = wanted[0].first
    prefix, currency = authored.prefixes.get(amount, (amount, None))
    for first, stop, name in ((prefix, amount, currency), authored.suffixes.get(amount, (amount, amount, None))):
        if not name or first < left or stop > right or not covered.isdisjoint(range(first, stop)):
            continue
        code = ''.join(row[0] for row in authored.rows[first:stop])
        for size in range(1, len(code) + 1):
            # A single letter after the number is a word, as in "51 a".
            positions = (observed[0].first - size, observed[-1].stop) if len(code) > 1 else (observed[0].first - size,)
            for at in positions:
                if (start <= at and at + size <= end
                        and heard_covered.isdisjoint(range(at, at + size))
                        and ''.join(row[0] for row in heard.rows[at:at + size]) == code):
                    return range(first, stop), range(at, at + size)
    return (), ()


def _get_number_mismatches(authored, heard, left, right, start, end):
    """Return the changed numbers of an aligned region. [] means the same numbers, None means unproven."""
    if any(authored.notes[left:right]) or any(heard.notes[start:end]):
        return None
    if any(_CHINESE_TEXT.search(row[0]) for row in authored.rows[left:right] + heard.rows[start:end]):
        return _get_chinese_mismatches(authored, heard, left, right, start, end)
    written, spoken = _get_numbers(authored, left, right), _get_numbers(heard, start, end)
    if not written or len(written) != len(spoken) or _is_cut_off(heard, spoken[-1][-1].stop):
        return None
    mismatches = []
    for wanted, observed in zip(written, spoken, strict=True):
        if _is_currency_conflict(_get_currency_symbol(authored, wanted[0].first),
                                 _get_currency_symbol(heard, observed[0].first)):
            return None
        same = _is_same_number(authored, wanted, observed)
        first, stop = wanted[0].first, wanted[-1].stop
        if same is None or same and (_get_number_marks(authored, first, stop)
                                     != _get_number_marks(heard, observed[0].first, observed[-1].stop)):
            return None
        if not same:
            # Keep clock separators so distinct ranges ("11:20-5:31" vs "1:12-05:31") never collide,
            # while "6:30" and "six thirty" still produce identical evidence.
            observed_value = (' '.join(_get_clock_times(observed))
                              if any(n.clock for n in wanted + observed)
                              else ''.join(n.digits for n in observed))
            mismatches.append(dict(kind='replace', expected_from=first, expected_to=stop,
                                   expected_tokens=[row[0] for row in authored.rows[first:stop]],
                                   observed_tokens=[observed_value]))
    covered = {i for group in written for n in group for i in range(n.first, n.stop)}
    heard_covered = {j for group in spoken for n in group for j in range(n.first, n.stop)}
    if mismatches:
        for wanted, observed in zip(written, spoken, strict=True):
            code, heard_code = _get_shared_code_tokens(
                authored, heard, wanted, observed, left, right, start, end, covered, heard_covered)
            covered.update(code)
            heard_covered.update(heard_code)
    others = ({authored.rows[i][0] for i in range(left, right) if i not in covered}
              | {heard.rows[j][0] for j in range(start, end) if j not in heard_covered})
    # "$42" can come back as "fifty-two dollars". The unit does not hide the changed number.
    if others and not (mismatches and others <= _CURRENCY_UNIT_WORDS | {'and'}):
        return None
    return mismatches


def _get_number_edges(side):
    """Token boundaries inside numbers said together, and those inside figures such as "1,500"."""
    rows = side.rows
    edges = {i for group in _get_numbers(side, 0, len(rows)) for i in range(group[0].first + 1, group[-1].stop)}
    figures = {i for i in edges if _FIGURE_GAP.fullmatch(side.text, rows[i - 1][2] - 1, rows[i][1] + 1)}
    # "他们说3.50，" and "3.50元" split at the point. Keep both parts of the decimal together.
    for i in range(1, len(rows)):
        if rows[i][1] - 1 in side.decimal_points and _CHINESE_TEXT.search(rows[i - 1][0] + rows[i][0]):
            edges.add(i)
            figures.add(i)
    return edges, figures


def _get_number_opcodes(opcodes, authored, heard):
    """Compare each changed number as a whole. Pass every other opcode through.

    The alignment stays as it is, so a number that moved cannot shift the
    words around it. The last field is None unless the numbers were compared.
    """
    edges, figures = _get_number_edges(authored)
    heard_edges, heard_figures = _get_number_edges(heard)
    groups = []
    for kind, left, right, start, end, cue in opcodes:
        # "twenty-one" against "twenty-two" also needs the matched "twenty".
        steps = ([(i, i + 1, start + i - left, start + i - left + 1) for i in range(left, right)]
                 if kind == 'equal' else [(left, right, start, end)])
        for step in steps:
            if not groups or step[0] not in edges and step[2] not in heard_edges:
                groups.append([])
            groups[-1].append([kind, *step, cue, None])
    for rows in groups:
        if all(row[0] == 'equal' for row in rows):
            yield from rows
            continue
        for row in rows:
            # "20 one-way tickets" is read like "twenty one-way tickets".
            if (figures.isdisjoint(row[1:3]) and heard_figures.isdisjoint(row[3:5])
                    and _get_number_mismatches(authored, heard, *row[1:5]) == []):
                row[-1] = []
        whole = rows[0][1], rows[-1][2], rows[0][3], rows[-1][4]
        mismatches = _get_number_mismatches(authored, heard, *whole)
        yield from rows if mismatches is None else [['replace', *whole, False, mismatches]]


def _get_boundary_before_cues(side, index):
    while index and side.notes[index - 1]:
        index -= 1
    return index


def _get_dollar_name_start(side, amount, prefix, name, unmatched, *, trailing=False):
    """Both spoken word orders need the same currency evidence and projected breaks."""
    if name not in _DOLLAR_NAMES:
        return None
    suffix = side.suffixes.get(amount)
    if suffix and suffix[2] != name:
        return None
    if amount in side.prefixes:
        first, currency = side.prefixes[amount]
        if unmatched is not None and any(i not in unmatched and not side.notes[i] for i in range(first, amount)):
            return None
        if currency:
            return first if currency == name else None
    elif suffix and (unmatched is None or amount - 1 not in unmatched):
        return amount
    if trailing and not prefix.endswith('$'):
        # Without a dollar sign, require a catalogued code, not a shortening.
        if not prefix and amount - 1 in unmatched:
            _, first, last = side.rows[amount - 1]
            code = _get_spaced_dollar_code(side.text[first:last])
            if code and len(code) > 1 and _DOLLAR_PREFIX_NAMES.get(code, '').casefold() == name:
                return amount - 1
        return None
    return _get_written_dollar_start(side, side.rows[amount][1], name, unmatched)


def _get_currency_reading_start(side, amount, name_start):
    # A collapsed stop inside either a parsed code or a matched shortening
    # belongs to the reading, even when preparation removed the punctuation.
    if name_start is not None:
        return name_start
    return side.prefixes.get(amount, (amount, None))[0]


def _get_currency_reading(words, symbol_side, index, unit_side, first, last,
                          *, reading_break_positions, unmatched):
    """Only a transcript unit can expand unmatched source tokens. For the reverse reading, unmatched is None."""
    from_transcript = unmatched is not None
    if not first or not 1 <= len(words) <= 4 or words[-1] not in _CURRENCY_UNITS:
        return None, None
    text, rows = symbol_side.text, symbol_side.rows
    symbol_notes, prefixes = symbol_side.notes, symbol_side.prefixes
    unit_text, unit_rows, unit_notes = unit_side.text, unit_side.rows, unit_side.notes
    following = index
    index = _get_boundary_before_cues(symbol_side, index)
    while following < len(rows) and symbol_notes[following]:
        following += 1
    amount = _get_currency_amount_start(symbol_side, index, reading_break_positions if from_transcript else ())
    if amount is None:
        # "USD3 million" keeps the code and the digits in one token.
        stop = index
        while index and rows[index - 1][0] in _AMOUNT_SCALES:
            index -= 1
        if (index and words[-1] in ('dollar', 'dollars')
                and not _has_reading_break(unit_text, unit_rows[first - 1][2], unit_rows[first][1], skip_sound_notes=True)):
            name_start = _get_written_dollar_start(symbol_side, rows[index - 1][2], ' '.join(words[:-1]), unmatched)
            if name_start is not None:
                if from_transcript and any(name_start < pos < stop for pos in reading_break_positions):
                    return 'reading_break', None
                return 'numeric_normalization', None
        return None, None
    prefix = _get_amount_prefix(symbol_side, amount)
    symbol = prefix[-1:]
    if symbol not in _CURRENCY_SIGNS:
        symbol = _get_trailing_currency_sign(symbol_side, amount)
    # Walk back over just the aligned amount, skipping transcript notes.
    begin = first
    matched_amount = True
    suffix_span = symbol_side.suffixes.get(amount)
    unit_suffix_first = None
    for pos in reversed(range(amount, index)):
        if symbol_notes[pos]:
            continue
        prior = begin - 1
        while prior >= 0 and unit_notes[prior]:
            prior -= 1
        if prior < 0 or unit_rows[prior][0] != rows[pos][0]:
            matched_amount = False
            break
        if suffix_span and pos == suffix_span[0]:
            unit_suffix_first = prior
        begin = prior
    written = text[rows[amount][1]:rows[index - 1][2]]
    unit_start, unit_stop = unit_rows[begin][1], unit_rows[last][2]
    unit_reading = unit_text[unit_start:unit_stop]
    last_aligned = first - 1
    while last_aligned >= begin and unit_notes[last_aligned]:
        last_aligned -= 1
    if (matched_amount and suffix_span and suffix_span[1] == index
            and suffix_span[1] - suffix_span[0] > 1 and unit_suffix_first is not None):
        w_off = rows[suffix_span[0]][1] - rows[amount][1]
        w_qual = written[w_off:]
        if _DOTTED_DOLLAR_QUALIFIER.fullmatch(w_qual):
            written = written[:w_off] + w_qual.replace('.', ' ')
        u_start = unit_rows[unit_suffix_first][1]
        u_end = unit_rows[last_aligned][2]
        if not unit_text.startswith('..', u_end):
            if unit_text.startswith('.', u_end):
                u_end += 1
            u_qual = unit_text[u_start:u_end]
            if _DOTTED_DOLLAR_QUALIFIER.fullmatch(u_qual):
                u_off = u_start - unit_start
                unit_reading = (unit_reading[:u_off] + u_qual.replace('.', ' ')
                                + unit_reading[u_off + len(u_qual):])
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
            return 'unverified_dollar_qualifier', None
        canonical = _DOLLAR_QUALIFIERS.get(qualifier.casefold())
        if not canonical and qualifier.endswith('.') and _DOTTED_DOLLAR_QUALIFIER.fullmatch(qualifier):
            code = _get_spaced_dollar_code(qualifier)
            if code:
                canonical = _DOLLAR_PREFIX_NAMES.get(code, code).casefold()
        if canonical:
            # Mask just the abbreviation periods. Keep both surrounding gaps.
            unit_reading = (unit_reading[:unit_at] + qualifier.replace('.', ' ')
                            + unit_reading[unit_at + len(qualifier):])
            name = canonical
    name_start = (_get_dollar_name_start(symbol_side, amount, prefix, name, unmatched)
                  if words[-1] in ('dollar', 'dollars') else None)
    # A separator lost during preparation counts only inside the authored reading.
    reading_start = _get_currency_reading_start(symbol_side, amount, name_start)
    left, right = (reading_start, index) if from_transcript else (begin, last + 1)
    # A comma can be a transcription pause or mark the start of another clause.
    # Keep it as a break when the symbol reading also marks a break there.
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
    if (from_transcript and matched_amount and not split
            and _is_currency_conflict(_get_currency_symbol(symbol_side, amount), spoken_sign)):
        # Keep a spoken denomination with its aligned number as one phrase.
        # A separate clause containing the same words cannot confirm it.
        number = [unit_rows[i][0] for i in range(begin, first) if not unit_notes[i]]
        phrase = ' '.join([*number, *name.split(), words[-1]])
        return 'currency_unit_mismatch', (amount, phrase)
    if name_start is not None:
        return reading, None
    if symbol == '$' and words[-1] in ('dollar', 'dollars'):
        if amount in prefixes or amount in symbol_side.suffixes or (amount and prefix == '$'):
            named_dollar = prefixes.get(amount, (None, None))[1] or (
                symbol_side.suffixes[amount][2] if amount in symbol_side.suffixes else None)
            if named_dollar and not name:
                return reading, None
            # A name outside the table, or the code read out, cannot prove another
            # currency: "J$5" is read "5 Jamaican dollars" or "J 5 dollars".
            code = [rows[i][0] for i in range(reading_start, amount) if not symbol_notes[i]]
            spoken_code = [row[0] for row in unit_rows[max(0, begin - len(code)):begin]]
            spelled_code = (
                len(code) == 1 and len(code[0]) > 1
                and begin >= len(code[0])
                and all(len(row[0]) == 1 for row in unit_rows[begin - len(code[0]):begin])
                and ''.join(row[0] for row in unit_rows[begin - len(code[0]):begin]) == code[0]
            )
            if not split and (name not in _DOLLAR_NAMES if name else code and (code == spoken_code or spelled_code)):
                return 'unknown_currency_prefix', None
            return 'unverified_dollar_qualifier', None
        # Only ASR may omit the qualifier when writing a bare dollar sign.
        elif not name or (not from_transcript and (name in _DOLLAR_NAMES or name == 'american')):
            return reading, None
    if symbol in ('£', '€', '¥') and symbol == spoken_sign:
        return reading, None
    if words[-1] in ('dollar', 'dollars') and name in _DOLLAR_NAMES:
        return 'unverified_dollar_qualifier', None
    # A nearby digit alone cannot excuse a unit across a clause break.
    return ('reading_break' if split else None), None


_SPOKEN_PREFIX_SIGNS = {
    ('minus',): _NEGATIVE_AMOUNT_SIGNS,
    ('negative',): _NEGATIVE_AMOUNT_SIGNS,
    ('plus',): '+＋﹢',
    ('positive',): '+＋﹢',
    ('about',): '~≈≃≅',
    ('around',): '~≈≃≅',
    ('approximately',): '~≈≃≅',
    ('approx',): '~≈≃≅',
    ('roughly',): '~≈≃≅',
}


# Speech preparation writes "$75.50" as "75 dollars and 50 cents".
_PREPARED_MONEY = re.compile(rf'(?<![\w.,]){_MONEY_AMOUNT} (?:dollars?(?: and \d+ cents?)?|cents?)(?!\w)')


def _is_paired_break(authored, boundary, left, gap, reading_break_positions):
    """A transcript comma after an amount can stand for the authored break in the same place."""
    following = left
    while following < len(authored.rows) and authored.notes[following]:
        following += 1
    return (following < len(authored.rows)
            and any(char in _READING_COMMAS for char in gap)
            and (_has_reading_break(authored.text, authored.rows[boundary - 1][2], authored.rows[following][1])
                 or any(boundary <= pos <= following for pos in reading_break_positions)))


def _get_prepared_money_reading(authored, left, heard, spoken_indices, *, unmatched, reading_break_positions):
    """Match a dollar name spoken apart from its unit, as in "75 C.A.D. dollars and 50 cents"."""
    boundary = _get_boundary_before_cues(authored, left)
    if not boundary:
        return None
    first, last = spoken_indices[0], spoken_indices[-1]
    start, stop = heard.rows[first][1], heard.rows[last][2]
    qualifier = re.sub(rf'\.{_AMOUNT_SPACE}+', '.', heard.text[start:stop])
    name = _DOLLAR_QUALIFIERS.get(qualifier.casefold(), qualifier.casefold())
    offset = authored.rows[boundary - 1][2]
    money = next((m for m in _PREPARED_MONEY.finditer(authored.text) if m.start() < offset <= m.end()), None)
    if money is None or name not in _DOLLAR_NAMES:
        return None
    name_start = _get_written_dollar_start(authored, money.start(), name, unmatched)
    # "A $75.50 fee" starts with an article and not with a currency code.
    if name_start is None or len(authored.text[authored.rows[name_start][1]:money.start()].strip()) == 1:
        # "us" can also be the pronoun.
        return None if qualifier == 'us' else 'unverified_dollar_qualifier'
    prior = _get_boundary_before_cues(heard, first) - 1
    if prior < 0 or heard.rows[prior][0] != authored.rows[boundary - 1][0]:
        return None
    gap = heard.text[heard.rows[prior][2]:start]
    broken = _has_reading_break(gap, 0, len(gap)) or heard.text.startswith('..', stop)
    if offset < money.end():
        # The rest of the amount must follow the name without a break. "C.A.D." ends in a dot of its own.
        rest = next((row[1] for i, row in enumerate(heard.rows) if i > last and not heard.notes[i]), None)
        gap_after = heard.text[stop:rest]
        if '.' in qualifier:
            gap_after = gap_after.removeprefix('.')
        broken = broken or _has_reading_break(gap_after, 0, len(gap_after))
    # The break lies between the written abbreviation and the place the name was spoken.
    if (broken or _is_paired_break(authored, boundary, left, gap, reading_break_positions)
            or any(name_start < pos < left for pos in reading_break_positions)):
        return 'reading_break'
    return 'numeric_normalization'


def _get_trailing_dollar_reading(spoken, authored, left, heard, spoken_indices,
                                 *, unmatched, reading_break_positions):
    """Handle a dotted dollar qualifier spoken after 'dollars', e.g. '75 dollars U.S.'."""
    if len(spoken) < 2 or spoken[0] not in ('dollar', 'dollars'):
        return None, None
    qual_start = heard.rows[spoken_indices[1]][1]
    qual_end = heard.rows[spoken_indices[-1]][2]
    if not _DOTTED_DOLLAR_QUALIFIER.fullmatch(heard.text[qual_start:qual_end]):
        return None, None
    if heard.text.startswith('..', qual_end):
        return 'reading_break', None
    if heard.text.startswith('.', qual_end):
        qual_end += 1
    qual_text = heard.text[qual_start:qual_end]
    qual_name = _DOLLAR_QUALIFIERS.get(qual_text.casefold())
    if not qual_name and qual_text.endswith('.'):
        code = _get_spaced_dollar_code(qual_text)
        if code:
            qual_name = _DOLLAR_PREFIX_NAMES.get(code, code).casefold()
    if not qual_name:
        return None, None
    index = _get_boundary_before_cues(authored, left)
    amount = _get_currency_amount_start(authored, index, reading_break_positions)
    if amount is None:
        return None, None
    prior = spoken_indices[0] - 1
    while prior >= 0 and heard.notes[prior]:
        prior -= 1
    if prior < 0 or heard.rows[prior][0] != authored.rows[index - 1][0]:
        return None, None
    unit_gap_before = heard.text[heard.rows[prior][2]:heard.rows[spoken_indices[0]][1]]
    if _has_reading_break(unit_gap_before, 0, len(unit_gap_before), skip_sound_notes=True):
        return 'reading_break', None
    between = heard.text[heard.rows[spoken_indices[0]][2]:qual_start]
    if _has_reading_break(between, 0, len(between), skip_sound_notes=True):
        return 'reading_break', None
    paired_break = _is_paired_break(authored, index, left, unit_gap_before, reading_break_positions)
    written = authored.text[authored.rows[amount][1]:authored.rows[index - 1][2]]
    prefix = _get_amount_prefix(authored, amount)
    name_start = _get_dollar_name_start(authored, amount, prefix, qual_name, unmatched, trailing=True)
    start = _get_currency_reading_start(authored, amount, name_start)
    if (paired_break or any(start < pos < index for pos in reading_break_positions)
            or _has_reading_break(written, 0, len(written), currency_unit_at=len(written))):
        return 'reading_break', None
    authored_sign = _get_currency_symbol(authored, amount)
    spoken_sign = _get_spoken_currency_symbol(spoken[0], qual_name)
    if _is_currency_conflict(authored_sign, spoken_sign):
        return 'currency_unit_mismatch', (amount, f"{heard.rows[prior][0]} {qual_name} {spoken[0]}")
    if name_start is not None:
        return 'numeric_normalization', None
    if qual_name in _DOLLAR_NAMES:
        return 'unverified_dollar_qualifier', None
    return None, None


def _is_spoken_amount_sign_prefix(spoken, authored, left, heard, spoken_indices):
    """True when spoken words spell out the sign of the following amount."""
    signs = _SPOKEN_PREFIX_SIGNS.get(tuple(spoken))
    if not signs or left >= len(authored.rows) or not spoken_indices:
        return False
    amount = next((i for i, (first, _) in authored.prefixes.items() if first == left), left)
    if amount == left and not _is_amount_start(authored.rows, left):
        return False
    if signs[0] in _AMOUNT_SIGNS:
        sign = _get_amount_sign(authored, amount)
        if not sign or sign not in signs:
            return False
    else:
        target = authored.rows[left][1]
        prev_end = authored.rows[left - 1][2] if left else 0
        prefix = authored.text[prev_end:target]
        sign_pos = next((i for i, ch in enumerate(prefix) if ch in signs), None)
        if sign_pos is None or (left and sign_pos == 0):
            return False
        if sign_pos > 0 and prefix[sign_pos - 1] not in _AMOUNT_SPACES + '([{"\'“‘':
            return False
        if prefix[sign_pos + 1:].strip(_AMOUNT_SPACES) not in ('', *_CURRENCY_SIGNS):
            return False
    end_idx = spoken_indices[-1]
    next_idx = end_idx + 1
    while next_idx < len(heard.rows) and heard.notes[next_idx]:
        next_idx += 1
    if next_idx >= len(heard.rows):
        return False
    gap = heard.text[heard.rows[end_idx][2]:heard.rows[next_idx][1]]
    return not _has_reading_break(gap, 0, len(gap), skip_sound_notes=True)


def _is_repeated_phrase_insertion(spoken, expected_index, wanted, expected_counts, function_words):
    """True when at least half of a 3+-word insert repeats contiguous wanted words."""
    if len(spoken) < _REPEATED_PHRASE_MIN_WORDS:
        return False
    bigrams = set(pairwise(wanted)) if len(wanted) >= 2 else set()
    local_start = max(0, expected_index - len(spoken) - 1)
    local_end = min(len(wanted), expected_index + len(spoken) + 1)
    local_bigrams = set(pairwise(wanted[local_start:local_end]))
    matched = [False] * len(spoken)
    has_local_or_stutter = False
    for i in range(len(spoken) - 1):
        pair = (spoken[i], spoken[i + 1])
        if pair in bigrams:
            matched[i] = matched[i + 1] = True
            if pair in local_bigrams:
                has_local_or_stutter = True
        elif spoken[i] == spoken[i + 1] and spoken[i] in expected_counts:
            matched[i] = matched[i + 1] = True
            has_local_or_stutter = True
    if sum(matched) * 2 < len(spoken):
        return False
    if has_local_or_stutter:
        return True
    return any(
        spoken[i] not in _APOSTROPHE_FUNCTION_WORDS and spoken[i].replace("'", '') not in function_words
        for i, flag in enumerate(matched) if flag
    )


def _get_internal_insert_defect(spoken, expected_index, wanted,
                                observed_from, observed_to, observed, expected_counts,
                                function_words):
    if not spoken or expected_index >= len(wanted):
        return None
    if _is_repeated_phrase_insertion(spoken, expected_index, wanted, expected_counts, function_words):
        return 'repeated_phrase'
    # Between two expected words, so a matched word stands on each side.
    if expected_index == 0:
        return None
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


def _is_stammer_vowel(char):
    folded = char.casefold()
    if folded in _STAMMER_VOWELS:
        return True
    return unicodedata.normalize('NFD', folded)[0] in 'aeiouy'


def _fold_hyphenated_stammer_run(run):
    """Collapse leading hyphenated stammers and drawn-out trailing letters to their base word."""
    parts = _HYPHEN_SPLIT.split(run)
    if len(parts) < 2:
        return run

    # Step 1: fold trailing drawn-out single-letter repetitions ("No-o-o", "so-o-o", "ah-h-h", "I-I").
    last = parts[-1]
    if len(last) == 1 and last.isalpha():
        letter = last.casefold()
        trailing = 0
        for part in reversed(parts):
            if len(part) == 1 and part.isalpha() and part.casefold() == letter:
                trailing += 1
            else:
                break
        if trailing == len(parts):
            return parts[0]
        core = parts[len(parts) - trailing - 1]
        if (core and core[-1].isalpha() and core[-1].casefold() == letter
                and (trailing >= 2 or (core[-1] == last
                                       and not (len(core) > 2 and core.isupper())))):
            parts = parts[:len(parts) - trailing]
            if len(parts) == 1:
                return parts[0]

    # Step 2: fold leading stammer prefixes ("D-don't", "N-n-no", "st-stop", "О-о-ох", "Н-нет").
    core = parts[-1]
    prefixes = parts[:-1]
    if not all(part.isalpha() and 1 <= len(part) <= 3 for part in prefixes):
        return run
    core_cf = core.casefold().replace('’', "'")
    p_cf = [part.casefold() for part in prefixes]
    if not (all(p_cf[i + 1].startswith(p_cf[i]) for i in range(len(p_cf) - 1))
            and len(p_cf[-1]) < len(core_cf) and core_cf.startswith(p_cf[-1])):
        return run
    if len(prefixes) == 1:
        prefix, pf = prefixes[0], p_cf[0]
        if len(pf) == 1:
            core_base = core_cf.removesuffix("'s")
            if f'{pf}-{core_base}' in _NON_STAMMER_COMPOUNDS:
                return run
            return core
        if any(_is_stammer_vowel(char) for char in pf) or (prefix.isupper() and core[0].islower()):
            return run
        return core
    if (any(len(pf) > 2 and any(_is_stammer_vowel(char) for char in pf) for pf in p_cf)
            or (len(prefixes[-1]) > 1 and prefixes[-1].isupper() and core[0].islower())):
        return run
    return core


def _normalize_hyphenated_stammers(text):
    """Fold hyphenated stammers and drawn-out letter repetitions while keeping compounds intact."""
    if '-' not in text and '\u2010' not in text and '\u2011' not in text:
        return text

    def is_word_or_mark(char):
        return char.isalnum() or char == '_' or unicodedata.category(char).startswith('M')

    def replace(match):
        start, end = match.span()
        if ((start > 0 and unicodedata.category(text[start - 1]).startswith('M'))
                or (end < len(text) and unicodedata.category(text[end]).startswith('M'))
                or (start >= 2 and text[start - 1] in '-‐‑' and is_word_or_mark(text[start - 2]))
                or (end + 1 < len(text) and text[end] in '-‐‑' and is_word_or_mark(text[end + 1]))):
            return match[0]
        return _fold_hyphenated_stammer_run(match[0])

    return _HYPHEN_WORD_RUN.sub(replace, text)


def _get_validated_tokens_with_offsets(text, *, validate_marks=True):
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise SpeechComparisonUnavailable('text_limit')
    if any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise SpeechComparisonUnavailable('invalid_unicode')
    normalized = _normalize_hyphenated_stammers(unicodedata.normalize('NFC', _get_reading_text(text)))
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
    wanted = [word for word, _, _ in wanted_rows]
    observed_text, observed_rows = _get_validated_tokens_with_offsets(transcript)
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
    authored = _get_reading_side(wanted_text, wanted_rows, _STAGE_CUE, prepared=True)
    heard = _get_reading_side(observed_text, observed_rows, _SOUND_NOTE)
    expected_counts, observed_counts = Counter(wanted), Counter(observed)
    english = None if language is None else (
        isinstance(language, str) and re.split('[-_]', language.casefold())[0] in ('en', 'english'))
    # An insertion can split two equal blocks without replacing any source
    # words. Only deleted or replaced tokens can supply an expanded prefix.
    unmatched = set()
    opcodes = _get_reading_opcodes(wanted, observed, authored, heard,
                                   wanted_text=wanted_text, observed_text=observed_text)
    steps = list(_get_number_opcodes(opcodes, authored, heard))
    # Equal steps each cover one token. Treat the start of the line as an anchor too.
    aligned = {i: j for kind, i, _, j, *_ in steps if kind == 'equal'}
    aligned[-1] = -1
    aligned_heard = frozenset(aligned.values())
    readings, code_spans = _get_amount_readings(authored, heard, aligned, aligned_heard)
    covered = 0
    for kind, left, right, start, end, silent_cue, numbers in steps:
        if kind == 'equal':
            matched += right - left
            if wanted_text == observed_text or left < covered:
                continue
            change = _get_notation_change(
                authored, heard, left, start, aligned, aligned_heard, english, readings)
            if change:
                ensure_block_capacity()
                defect, size, written_amount, heard_amount, uncertain = change
                reasons = ['numeric_normalization'] if uncertain else []
                covered = left + size
                stop = left + size
                while stop < len(wanted) and (authored.notes[stop] or _is_amount_start(authored.rows, stop)):
                    stop += 1
                if is_pronunciation_projection(left, stop):
                    reasons.append('pronunciation_projection')
                block = dict(kind='replace', expected_from=left, expected_to=left + size,
                    observed_from=start, observed_to=start + size, expected=written_amount[:MAX_SNIPPET],
                    observed=heard_amount[:MAX_SNIPPET], expected_tokens=[written_amount],
                    observed_tokens=[heard_amount], transcript_repetition=False,
                    ambiguity=reasons, internal_defect=defect)
                heard_unit = _get_observed_minor_unit(heard, start) if defect == 'currency_symbol_mismatch' else None
                if heard_unit:
                    block['observed_currency_minor_unit'] = heard_unit
                blocks.append(block)
                matched -= size
            continue
        if numbers == [] or (kind == 'replace' and numbers is None
                             and not any(left < p < right for p in reading_break_positions)
                             and _is_spoken_notation(authored, heard, left, right, start, end, english=english)):
            # The same number in figures and words. The counts stay raw word counts.
            matched += min(right - left, end - start)
            continue
        ensure_block_capacity()
        unmatched.update(range(left, right))
        reference, hypothesis = wanted[left:right], observed[start:end]
        reasons = []
        # An aligned amount can leave its unit as a separate insertion or deletion.
        reading = None
        unit_mismatch = None
        spoken = []
        if kind == 'insert':
            spoken_indices = [index for index in range(start, end)
                              if not heard.notes[index] and index not in heard.code_indices]
            spoken = [observed[index] for index in spoken_indices]
            if spoken:
                reading, unit_mismatch = _get_currency_reading(
                    spoken, authored, left, heard, spoken_indices[0], spoken_indices[-1],
                    reading_break_positions=reading_break_positions, unmatched=unmatched)
                if reading is None:
                    reading, unit_mismatch = _get_trailing_dollar_reading(
                        spoken, authored, left, heard, spoken_indices,
                        unmatched=unmatched, reading_break_positions=reading_break_positions)
                if reading is None:
                    reading = _get_prepared_money_reading(
                        authored, left, heard, spoken_indices,
                        unmatched=unmatched, reading_break_positions=reading_break_positions)
                # "US$5/day" can come back as "5 US dollars a day". The unit is not part of a repeated phrase.
                unit = next((i for i, word in enumerate(spoken, 1) if word in _CURRENCY_UNITS), 0)
                if unit and unit < len(spoken):
                    tail = spoken[unit:]
                    rate_tail = (len(tail) < _REPEATED_PHRASE_MIN_WORDS
                                 and all(word in function_words or word in _RATE_WORDS for word in tail))
                    extra_tail = len(tail) >= _REPEATED_PHRASE_MIN_WORDS
                    if rate_tail or extra_tail:
                        leading, leading_mismatch = _get_currency_reading(
                            spoken[:unit], authored, left, heard, spoken_indices[0], spoken_indices[unit - 1],
                            reading_break_positions=reading_break_positions, unmatched=unmatched)
                        if leading in ('numeric_normalization', 'unknown_currency_prefix'):
                            spoken, spoken_indices = spoken[unit:], spoken_indices[unit:]
                        elif rate_tail and leading == 'currency_unit_mismatch':
                            reading, unit_mismatch = leading, leading_mismatch
                if reading is None and _is_spoken_amount_sign_prefix(spoken, authored, left, heard, spoken_indices):
                    reading = 'numeric_normalization'
            if (start, end) in code_spans:
                reading = 'numeric_normalization'
            else:
                reading = _get_dollar_code_reading(heard, start, end) or reading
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
                unit_words = [wanted[i] for i in units]
                reading, _ = _get_currency_reading(
                    unit_words, heard, start, authored, units[0], units[-1],
                    reading_break_positions=reading_break_positions, unmatched=None)
                if reading is None and 0 < start < len(observed):
                    unit = next((i for i, word in enumerate(unit_words, 1) if word in _CURRENCY_UNITS), 0)
                    heard_gap = heard.text[heard.rows[start - 1][2]:heard.rows[start][1]]
                    if (unit and tuple(unit_words[unit:]) in _SLASH_RATE_CONNECTORS
                            and heard_gap.strip(_AMOUNT_SPACES) in ('/', '⁄')
                            and not any(units[0] < pos <= units[-1] for pos in reading_break_positions)
                            and not _has_reading_break(
                                authored.text, authored.rows[units[0]][1], authored.rows[units[-1]][2],
                                skip_sound_notes=True)):
                        leading, _ = _get_currency_reading(
                            unit_words[:unit], heard, start, authored, units[0], units[unit - 1],
                            reading_break_positions=reading_break_positions, unmatched=None)
                        if leading == 'numeric_normalization':
                            reading = 'numeric_normalization'
            reading = _get_dollar_code_reading(authored, left, right) or reading
        currency = reading == 'numeric_normalization'
        # A digit in a sound note cannot turn an unrelated spoken unit into a number.
        numeric_tokens = (spoken if kind == 'insert' else
                          [wanted[i] for i in range(left, right) if not authored.notes[i]]
                          + [observed[i] for i in range(start, end) if not heard.notes[i]])
        if currency or (reading is None and not numbers and _is_numeric(numeric_tokens)):
            reasons.append('numeric_normalization')
        if is_pronunciation_projection(unit_mismatch[0] if unit_mismatch else left, right):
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
        if numbers:
            block.update(internal_defect='number_mismatch', changed_numbers=numbers)
        if kind == 'insert':
            # Keep raw evidence while assessing only the spoken insertion.
            block['material_observed_tokens'] = [] if reading == 'unknown_currency_prefix' else spoken
            block['material_expected_from'] = _get_boundary_before_cues(authored, left)
            if not spoken or currency or reading in ('word_boundary_normalization', 'unknown_currency_prefix'):
                continue
            # A nearby digit must not hide words from a different sentence.
            if unit_mismatch:
                block['material_observed_tokens'] = [unit_mismatch[1]]
                defect = reading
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
    failure. A number whose value changed is a candidate at any line length above
    the short-line limit. Repeated anchors remain reported; an exact repeated insertion can
    still be corroborated against complete authored multiplicity. Internal
    dropped phrases, repeated phrases and junk insertions are candidates too,
    so the distinct confirmation model still decides whether a defect is real.
    """
    if comparison['empty_transcript'] or comparison['expected_words'] < 6:
        return []
    result = []
    for block in comparison['differences']:
        if block['kind'] == 'delete':
            for region in block['unambiguous_deletions']:
                missing=len(region['expected_tokens'])
                if ((missing >= 3 and missing / comparison['expected_words'] >= .3)
                        or region in block.get('dropped_phrases', ())):
                    result.append(region)
            continue
        if 'changed_numbers' in block:
            if not set(block['ambiguity']) - {'repeated_occurrence_anchor'}:
                result.extend(dict(region) for region in block['changed_numbers'])
            continue
        # Shared ASR respelling of names can produce long replacement blocks.
        # Retain them as review evidence, without promoting them to content loss.
        if block['kind'] == 'replace' and block.get('internal_defect') not in (
                'currency_symbol_mismatch', 'number_notation_mismatch'):
            continue
        if set(block['ambiguity']) - {'repeated_occurrence_anchor'}:
            continue
        observed = block.get('material_observed_tokens', block['observed_tokens'])
        missing, extra = len(block['expected_tokens']), len(observed)
        if ((max(missing, extra) >= 3 and max(missing, extra) / comparison['expected_words'] >= .3)
                or block.get('internal_defect')):
            first = block.get('material_expected_from', block['expected_from'])
            last = first if block['kind'] == 'insert' else block['expected_to']
            result.append(dict(kind=block['kind'], expected_from=first, expected_to=last,
                expected_tokens=list(block['expected_tokens']), observed_tokens=list(observed)))
    return result


def get_corroborated_regions(primary, confirmation):
    """Compare regions only; provider distinctness/qualification is mandatory upstream."""
    if primary['expected_sha256'] != confirmation['expected_sha256']:
        raise ValueError('Confirmation expected speech changed')
    def get_observed_minor_units(comparison):
        return {block['expected_from']: block['observed_currency_minor_unit']
                for block in comparison['differences'] if 'observed_currency_minor_unit' in block}

    primary_units = get_observed_minor_units(primary)
    confirmation_units = get_observed_minor_units(confirmation)
    other = get_material_regions(confirmation)
    corroborated = []
    for region in get_material_regions(primary):
        if region in other:
            first = region['expected_from']
            # A missing minor unit says nothing about currency identity.
            # Two explicit but different denominations contradict each other.
            if (region['kind'] == 'replace' and first in primary_units and first in confirmation_units
                    and primary_units[first] != confirmation_units[first]):
                continue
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

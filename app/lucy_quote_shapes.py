"""Which way a quote mark faces, judged by the text beside it."""

from bisect import bisect_left
import re
import unicodedata

from lazy_regex import lazy_compile
from lucy_quote_marks import HORIZONTAL_SPACE, _mark_index, _paragraph_end, _paragraph_start


_CLOSE_FOLLOW = r"[\s,.;:!?…—–]"


def _count_guillemet_shapes(text, opener, closer):
    """-> how many marks are shaped like this direction's opener or closer.

    A padded pair votes together. A lone mid-line breadcrumb ("Menu »
    Next") casts no vote. Closing punctuation cannot start a speech.
    """
    # An ellipsis introducing a word (with optional space) or a lone ellipsis /
    # exclamation / question reply belongs to the opening speech (#3908). Keep
    # `closing_punct` strict for `closed` so a trailing ellipsis after a closer
    # (`» Oui «… Il`) still casts a closing vote.
    closing_punct = r"(?!…\w|\.\.\.\w)[.,;:!?…]"
    opening_block = (
        rf"(?!(?:…|\.\.\.)(?:[{HORIZONTAL_SPACE}]*(?:\w|[!?]+{closer})|{closer})"
        rf"|[!?]+{closer})[.,;:!?…]"
    )
    opened = re.findall(
        rf"(?m)(?:^[{HORIZONTAL_SPACE}]*{opener}|(?<!\S){opener}(?=\S))"
        rf"(?![{HORIZONTAL_SPACE}]*{opening_block})"
        rf"|(?:(?<!\S)|^[{HORIZONTAL_SPACE}]*(?:[—–][{HORIZONTAL_SPACE}]*)+)"
        rf"{opener}(?=[{HORIZONTAL_SPACE}]+(?:"
        rf"(?:(?:…|\.\.\.)[{HORIZONTAL_SPACE}]*)?(?:[^\s{opener}{closer}.,;:!?…]|[!?]+(?=[{HORIZONTAL_SPACE}]+{closer}))"
        rf"|(?:…|\.\.\.)(?=[{HORIZONTAL_SPACE}]+{closer}))"
        rf"[^{opener}{closer}\r\n]*[{HORIZONTAL_SPACE}]{closer}(?:{_CLOSE_FOLLOW}|$))",
        text,
    )
    closed = re.findall(
        rf"(?m)(?<=\S){closer}(?={_CLOSE_FOLLOW}|$)"
        rf"|{closer}(?={closing_punct}|[{HORIZONTAL_SPACE}]*$)", text)
    return len(opened) + len(closed)


def _chevron_direction(text, forward_open, forward_close):
    """-> (opener, closer) for one chevron pair in `text`, or (None, None)."""
    first_open = text.find(forward_open)
    first_close = text.find(forward_close)
    if first_open == -1 and first_close == -1:
        return None, None
    forward = _count_guillemet_shapes(text, forward_open, forward_close)
    reverse = _count_guillemet_shapes(text, forward_close, forward_open)
    if forward == reverse:
        forward_first = first_open != -1 and (
            first_close == -1 or first_open < first_close)
        return ((forward_open, forward_close) if forward_first
                else (forward_close, forward_open))
    return ((forward_open, forward_close) if forward > reverse
            else (forward_close, forward_open))


def get_guillemet_direction(text):
    """-> (opener, closer) for the text's guillemets, or (None, None).

    A text uses one direction: `«…»` (French, Russian, ...) or `»…«` (Danish,
    German chevrons). Pairing both directions independently makes every closer
    an opener too and labels the narration between speeches as spoken.

    Decided by how the marks sit against the text, not by which comes first:
    one stray mark before the first speech (a breadcrumb `Menu » Chapitre`)
    otherwise flipped the direction for the whole book and inverted every
    speech into narration. The first mark decides only a tie.
    Both modules ask this function for the direction.
    """
    return _chevron_direction(text, "«", "»")


def is_opener_shaped(text, position):
    """Is the mark at `position` followed by text and preceded by whitespace?

    A straight mark cannot say whether it opens or closes. One padded on both
    sides (`a " thing`) or glued to a word on its left is not where a speech
    begins.
    """
    before = text[position - 1] if position else "\n"
    after = text[position + 1] if position + 1 < len(text) else "\n"
    return before.isspace() and not after.isspace()


# A reply begins with a word. Marks may stand before it, but no stop or closing
# bracket, except an ellipsis. A reply can also be an ellipsis alone.
# The bound keeps a long run of marks linear: each mark looks 40 signs ahead.
_REPLY_START = lazy_compile(r"(?=\.\.\.|[^.,;:!?)\]}。，、；：！？）］｝」』】》〉»؟،۔·])(?:[^\w\s]|_){0,40}(?:[^\W_]|(?<=[.…])[\"＂])")
_UNSPACED = lazy_compile(r"(?:[^\w\s]|_){0,40}[\u3040-\u30ff\u3400-\u9fff]")
# A full-width sign is as good as a letter: `"OK！"Tom说` has no word spaces either.
_UNSPACED_BEFORE = lazy_compile(
    rf"(?:[\u3040-\u30ff\u3400-\u9fff]|[，。、；！？～）〉》」』】]|——|……)(?:[^\w\s]|_){{0,8}}[{HORIZONTAL_SPACE}]?\Z")
_INDENT = lazy_compile(r"[^\S\r\n]*")
_PARAGRAPH_BEGIN = lazy_compile(r"[\r\n]|\s\s")  # an empty or an indented line
_STRAIGHT_BESIDE_UNSPACED = lazy_compile(r"[\"＂][\u3040-\u30ff\u3400-\u9fff]")
_INNER_SPACE = HORIZONTAL_SPACE + "\u3000"
_LINE_BREAK_CHARS = frozenset("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")
_UNSPACED_WORD = lazy_compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_UNSPACED_TERM = lazy_compile(r"[^\W_](?:[^\n。！？!?；;：:]{0,18}[^\s。！？!?；;：:，,、])?")
_CLOSING_STOPS = frozenset(".,;:!?)]}。，、；：！？．）］｝」』】》〉»؟،؛۔·।॥")
_FOOTNOTE_MARK = lazy_compile(r"(?:\[(?:\d{1,4}|[A-Za-z])\]|\d{1,4}|[*†‡]{1,3})(?=[\s.,;:!?)\]—–-]|$)")
_SHAPE_OPEN = 1
_SHAPE_CLOSE = 2
_SHAPE_NEUTRAL = 0
_DEPTH_SKIP_COST = 2
_DEPTH_CONTRA_COST = 3


def _is_word_char(char):
    """Is `char` a letter, a digit or a vowel sign that ends a Hindi or Thai word?"""
    return char.isalnum() or unicodedata.category(char).startswith("M")


def _is_inner_space(char):
    """Is `char` horizontal whitespace that can pad the inside of straight quotes?"""
    return char.isspace() and char not in _LINE_BREAK_CHARS


def _get_quote_spacing(text, positions):
    """-> how many more straight quotes have a space inside than have none.

    Only a mark at the edge of a line counts: it opens at the start and closes
    at the end, in every language. Count spaced and unspaced edges apart so a
    hard-wrapped spaced-quote text only reads as unspaced when unspaced edges
    outnumber spaced ones by more than four to one (#3871). 0 when the edges
    don't tell.
    """
    spaced = unspaced = 0
    for at in positions:
        before, after = at, at + 1
        while before and text[before - 1].isspace() and text[before - 1] not in "\r\n":
            before -= 1
        while after < len(text) and text[after].isspace() and text[after] not in "\r\n":
            after += 1
        starts = not before or text[before - 1] in "\r\n"
        ends = after == len(text) or text[after] in "\r\n"
        if starts != ends:
            if after > at + 1 if starts else before < at:
                spaced += 1
            else:
                unspaced += 1
    if unspaced > 4 * spaced:
        return -(unspaced - spaced)
    return max(0, spaced - unspaced)


def _is_glued_opener_shaped(text, position):
    """Is the mark at `position` glued to the reply it starts, not a closer?

    A mark is closer-shaped when text precedes it and a word boundary
    follows. A speech that follows narration can start the same way, because
    the narration ends in punctuation instead of a space: after a dash,
    colon, bracket, slash, semicolon, ellipsis, symbol or a full stop without
    a space (`he said—"...no`, `:"…fine"`, `("...ok"`, `he said."...No."`).

    Shape, not a separator list: the mark opens when it is glued to what
    follows and that is a reply - a word, or an ellipsis, full stop or
    apostrophe run. A word after it needs no letter or digit before the mark
    (`he said"s` is narration, not a close); a punctuation-led reply may
    follow a letter too (`he said"...no`), because a closer glued straight to
    a word is not a word boundary and so was never closer-shaped anyway.
    """
    if position <= 0 or position + 1 >= len(text):
        return False
    before = text[position - 1]
    after = text[position + 1]
    if after.isspace():
        return False
    if after.isalpha():
        return not before.isalnum()
    return after in ".…'"


def is_speech_opener_shaped(text, position):
    """Can the straight mark at `position` open a speech?

    It can when whitespace or the start of the text precedes it
    (`is_opener_shaped`), or when it is glued to the reply it starts after a
    dash, bracket, colon, ellipsis or comma (`_is_glued_opener_shaped`:
    `Ma turned—"They`, `("They`, `said,"They`).
    """
    return is_opener_shaped(text, position) or _is_glued_opener_shaped(text, position)


_CLOSER_SENTENCE_END = frozenset(".!?。！？")
# Hiragana, Katakana (full/ext/halfwidth), CJK Ideographs (BMP/Ext A/Compat/Ext B-I),
# and Hangul Syllables, Jamo (NFD), and Compatibility Jamo (excludes invisible
# Hangul fillers U+115F, U+1160, U+3164, and U+FFA0).
_CJK_OR_HANGUL_FOLLOW = lazy_compile(
    r"[\u1100-\u115e\u1161-\u11ff\u3040-\u30ff\u3130-\u3163\u3165-\u318f"
    r"\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"
    r"\uff65-\uff9f\U00020000-\U0003ffff]"
)


def is_glued_cjk_closer(text, position):
    """Does the straight mark at `position` close a sentence, with CJK or Hangul glued behind it (#3052)?

    `。"林` looks the same when the mark opens a speech after a sentence, so its
    place decides: the marks of its paragraph are paired, and this one is the
    second of a pair.
    """
    if position <= 0 or position >= len(text):
        return False
    mark = text[position]
    if (mark not in ('"', "＂") or text[position - 1] not in _CLOSER_SENTENCE_END
            or not _CJK_OR_HANGUL_FOLLOW.match(text, position + 1)):
        return False
    plain = _mark_index(text, mark)[1]
    first = bisect_left(plain, _paragraph_start(text, position))
    end = bisect_left(plain, _paragraph_end(text, position))
    return (end - first) % 2 == 0 and (bisect_left(plain, position, first, end) - first) % 2 == 1


def _is_closer_shaped(text, position):
    """Does `position` sit after text and before a word boundary?

    A self-paired mark (`"`, `＂`) cannot say whether it opens or closes;
    text before it and a word boundary after it mark a closer. Shared by
    both self-paired inside-speech branches in `is_inch_mark` (#2398).
    """
    following = position + 1
    return (position > 0 and not text[position - 1].isspace()
            and (following >= len(text) or not text[following].isalnum()))


def _skip_spaces(text, index):
    """-> offset of the first non-space at or after `index`."""
    while index < len(text) and text[index] in HORIZONTAL_SPACE:
        index += 1
    return index

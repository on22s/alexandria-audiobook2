"""Validation shared by generated and manually recovered persona payloads.

Indexed candidate selection and passage ordering adapt ideas from
bohdan-natsevych/alexandria-audiobook (drama3, MIT, Copyright (c) 2026
Finrandojin).
"""

import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter

from audio_validation import _count_speech_units
from lazy_regex import lazy_compile
from linia_align_core import DOTTED_TITLE_PREFIXES
from linia_sentence_boundaries import _get_sentence_starter, split_sentences
from utils import get_unsafe_text_controls


def _get_ref_choice(payload, candidates):
    """Return a validated 1-based candidate index, or None when absent."""
    value = payload.get("ref_choice")
    if "ref_choice" not in payload or value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ValueError("persona ref_choice must be a positive integer")
    if isinstance(value, int):
        choice = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        stripped = value.strip()
        if not candidates:
            raise ValueError("persona ref_choice requires supplied reference candidates")
        try:
            choice = int(stripped)
        except ValueError:
            raise ValueError(
                f"persona ref_choice must be between 1 and {len(candidates)}") from None
    else:
        raise ValueError("persona ref_choice must be a positive integer")
    if not candidates:
        raise ValueError("persona ref_choice requires supplied reference candidates")
    if not 1 <= choice <= len(candidates):
        raise ValueError(f"persona ref_choice must be between 1 and {len(candidates)}")
    return choice


def validate_persona_payload(payload, ref_candidates=None):
    """Return normalized persona text or raise ``ValueError``.

    A payload may name a 1-based ``ref_choice`` among ``ref_candidates`` instead
    of copying ``ref_text``; Python then copies the exact candidate text.
    """
    if not isinstance(payload, dict):
        raise ValueError("persona output must be a JSON object")
    description = payload.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("persona description is required and must be a string")
    candidates = list(ref_candidates or [])
    try:
        choice = _get_ref_choice(payload, candidates)
    except ValueError:
        # The prompt lets a model copy a passage when no number suits it, and a
        # pasted recovery answer has no numbered list: usable text beats a bad number.
        text = payload.get("ref_text")
        stripped = text.strip() if isinstance(text, str) else ""
        if not stripped or (candidates and stripped not in candidates):
            raise
        choice = None
    if choice is not None:
        ref_text = candidates[choice - 1]
    else:
        ref_text = payload.get("ref_text")
    if not isinstance(ref_text, str) or not ref_text.strip():
        raise ValueError("persona ref_text is required and must be a string")
    for field, text in (("description", description), ("ref_text", ref_text)):
        controls = get_unsafe_text_controls(text)
        if controls:
            raise ValueError(f"persona {field} contains unsafe controls: {', '.join(controls)}")
    description = description.strip()
    ref_text = ref_text.strip()
    if len(description) > 4000 or len(ref_text) > 2000:
        raise ValueError("persona description or ref_text is too long")
    return {"description": description, "ref_text": ref_text}


def get_reference_samples(character_ref, max_chars=2000):
    """Return exact, bounded dialogue samples; long lines use a source prefix."""
    lines = list(character_ref.get("sample_lines", [])) if isinstance(character_ref.get("sample_lines"), list) else []
    for observation in character_ref.get("observations", []):
        if isinstance(observation, dict) and isinstance(observation.get("sample_lines"), list):
            lines.extend(observation["sample_lines"])
    samples = []
    for line in lines:
        if not isinstance(line, str) or not line.strip():
            continue
        text = get_bounded_sample(line.strip(), max_chars)
        if text and not get_unsafe_text_controls(text) and text not in samples:
            samples.append(text)
    return samples


_SAMPLE_TITLES = "|".join(sorted(DOTTED_TITLE_PREFIXES | {
    "prof", "mme", "mlle", "sr", "sra", "κ", "проф", "доц", "акад"}))
_LINK_PAIRS = dict(zip(")]}>”’»」』）】］\"'", "([{<“‘«「『（【［\"'", strict=True))
_LINK_OPENERS = re.escape("".join(_LINK_PAIRS.values()))
_LINK_WRAPPER_CLOSE = {opener: closer for closer, opener in _LINK_PAIRS.items() if opener != closer}
_LINK_CLOSERS = frozenset(_LINK_WRAPPER_CLOSE.values())
_LINK_SCHEME = lazy_compile(r"(?i:https?://|www\.)")
# UTS #58: punctuation belongs to a link only when more of the link follows. Searches backwards.
_LINK_LAST = r"(?r)[^\p{Term}\p{Pe}\p{Pf}…\"'*_~]"
_LINE = r"(?>\r\n|[\r\n\u2028\u2029])"
_SPACES = r"[^\S\r\n\u2028\u2029]*+"
_LABEL = r"(?:[^\W\d][\w.'’-]*+|\p{Lu}[\w.'’-]*+(?:[ \t][\w.'’-]++)?[ \t]\p{Lu}[\w.'’-]*+)[ \t]*[:：](?!//)"
_TRANSCRIPT = r"\s*(?:\[[^\]\r\n]*\]\s*)?@?[^\W\d][\w.'’-]*+(?:[ \t][\w.'’-]++){0,2}[ \t]*[:：](?!//)"
_TERMINAL_I = (r"(?<=(?:\b(?:than|said|[Nn]or|am|was|do|did|would)"
               r'''|(?:[,!?]["'”’]|["'”’],)\h+thought)\h+I)''')
_ARROW = r"(?:\p{Block=Arrows}|[-=]>|>>>)"
_EMOJI = r"(?![°©®™])\p{So}|\d\uFE0F"
# A run of quotes or markers directly before a letter opens the next sentence.
_CLOSERS = (r"\p{M}*+(?:[\p{Pe}\p{Pf}]|[^\S\r\n]»(?!\w)"
            rf"|(?:(?!{_ARROW})[^\w\s\p{{SB=SContinue}}\p{{STerm}}\p{{So}}\p{{Ps}}\p{{Pe}}\p{{Pf}}…;¿¡]|_)++(?!\p{{L}}))*+")
# The first line is the rule for book prose. After other closers a lowercase word continues the sentence.
_AFTER = (r"(?:(?<=[.!?](?:[\"’”]|[^\S\r\n]»)?)(?=\s)"
          rf"|(?=\s++\P{{Ll}}|\s*+$|{_ARROW}|{_EMOJI}|[\p{{Ps}}\p{{Pi}}¿¡]))")
_NO_SPACE = (r"(?=[\p{Lu}\p{Lt}\p{Lo}]|\d++\p{Lo}|[\"'*_~]++[\p{Lu}\p{Lo}]"
             r"|(?P<emphasis>\*{1,2}+|~~)(?=\p{Ll})[^*~\r\n]++(?P=emphasis))")
_SAMPLE_TOKEN = rf"""(?x)
    (?<![{_LINK_OPENERS}])[{_LINK_OPENERS}]*+(?P<link>{_LINK_SCHEME.pattern})
  | (?P<title>(?<![\w.])(?i:{_SAMPLE_TITLES})\.\s++(?:\p{{L}}\.\s*+)*+[\p{{Lu}}\p{{Lo}}]\p{{L}}*+)
  | (?P<street>(?<=\w\h+[\p{{Lu}}\d][\w'’-]*\h+)St\.(?=\s+\p{{Lu}}))
  | (?P<abbreviation>(?<![\w.])(?:etc\.|(?:\p{{L}}\.){{2,}}+)(?=\s+\p{{Ll}}))
  | (?P<box>[\[【［](?:[^\[\]【】［］\r\n]++|[\[【［][^\[\]【】［］\r\n]*+[\]】］])*+[\]】］])
  | (?P<gap>\u2029|{_LINE}(?={_SPACES}(?:{_LINE}|[@\[【［])))
  | (?P<turn>{_LINE}(?={_SPACES}{_LABEL}))
  | (?P<pause>(?<![.…])(?:…++|\.{{3,}}+)(?=\s*+[\p{{Ll}}\p{{Pd}}]))
  | (?P<stop>(?=[\p{{STerm}}…;\u037e])(?<![\p{{STerm}}…]\p{{M}}*+)
      (?:[\p{{STerm}}…]\p{{M}}*+(?=[\p{{STerm}}…]))*+(?:
        (?![.!?])\p{{STerm}}{_CLOSERS}
      | \.{_CLOSERS}{_AFTER}
      | [!?…]{_CLOSERS}(?:{_AFTER}|{_NO_SPACE}))
      | (?<=\p{{Greek}})[;\u037e]{_CLOSERS}(?=\s++\P{{Ll}}))
    """
# A box ends a sample when a row or a line break follows it. A chat timestamp belongs to its message.
_ROW_END = rf"{_SPACES}(?:[\[【［]|{_LINE}|$)"
_TIMESTAMP = r".\d{1,2}:\d\d"


class _LinkScanner:
    """Scan links in source order, sharing token bounds and outer labels across links."""

    __slots__ = ("_text", "_states", "token_end", "last")

    def __init__(self, text):
        self._text = text
        self._states = {}
        self.token_end = self.last = 0

    def scan(self, match):
        # Adjacent links share one whitespace-delimited run. Scanning its full
        # suffix at every scheme would make a chain of (URL)/(URL) quadratic.
        import regex
        if match.end() > self.token_end:
            self.token_end = regex.match(r"[^\s<>]*+", self._text, pos=match.end()).end()
            self.last = regex.search(_LINK_LAST, self._text, pos=match.start(), endpos=self.token_end).end()

    def count(self, start, opener, closer):
        """Return unclosed outer wrapper depth when the innermost wrapper holds a label."""
        pos, stack = self._states.get(opener, (0, []))
        if pos > start:
            pos, stack = 0, []
        text = self._text
        for index in range(pos, start):
            char = text[index]
            if char in "\r\n\u2028\u2029":
                stack.clear()
            elif char == opener:
                if stack:
                    stack[-1] = True
                stack.append(False)
            elif char == closer:
                if stack:
                    stack.pop()
            elif stack and not char.isspace():
                stack[-1] = True
        self._states[opener] = (start, stack)
        return len(stack) if stack and stack[-1] else 0


def _get_link_wrapper_close(text, match, cap, end, scanner):
    """Find the closer for the opener outside the URL, even before adjacent prose."""
    import regex
    url, token_end = match.start("link"), scanner.token_end
    opener = text[url - 1]
    closer = _LINK_WRAPPER_CLOSE.get(opener)
    if closer is None:
        return None
    opening, closing = re.escape(opener), re.escape(closer)
    # Scan past the cut once. A later unmatched closer after a path or query
    # continuation supersedes the earlier one, even across nested values.
    close = previous = continuation = None
    depth = 0
    for bracket in regex.finditer(rf"{opening}++|{closing}++", text, pos=url, endpos=token_end):
        if close is None and bracket.start() >= cap:
            return None
        count = bracket.end() - bracket.start()
        if text[bracket.start()] == opener:
            if (close is not None and not depth and continuation == "/"
                    and _LINK_SCHEME.match(text, bracket.end(), token_end)):
                if not any(mark in text[close + 2:bracket.start()] for mark in "/?%&=#"):
                    return close
                continuation = None
            depth += count
            continue
        depth -= count
        if depth >= 0:
            continue
        previous, close = close, bracket.end() + depth
        if bracket.end() == token_end or text[bracket.end()] not in "+/%&=#":
            break
        continuation = text[bracket.end()] if bracket.end() == close + 1 else None
        depth = 0
    else:
        # A new parenthesized value without a final wrapper cannot justify
        # cutting at the earlier closer, even if the value itself balances.
        if close is None or text.find(opener, close, token_end) >= 0:
            return None
    # In "(digital (URL)/print)" the trailing parenthesis closes the enclosing label.
    if (previous is not None and text[previous + 1] == "/"
            and regex.fullmatch(r"[^/?%&=#]++", text, pos=previous + 2, endpos=close)):
        if -depth <= scanner.count(match.start(), opener, closer):
            return previous
    # Never step over trailing punctuation stripped by _LINK_LAST (for example "(URL!)").
    if close > end and any(char not in _LINK_CLOSERS for char in text[end:close]):
        return None
    # Prefer a trailing wrapper over an earlier closer in a query.
    if close < end and (end <= cap or text.find(closer, end, token_end) >= 0):
        return None
    return close


def _get_link_end(text, match, cap, scanner):
    """Return the end of a link and its wrappers, without the punctuation that follows."""
    import regex
    start = match.start()
    url = match.start("link")
    token_end = scanner.token_end
    if text[start:url].endswith("<") and text.startswith(">", token_end):
        end = token_end
    else:
        end = scanner.last
        wrapper_close = None
        if url > start and (end > cap or end < token_end):
            wrapper_close = _get_link_wrapper_close(text, match, cap, end, scanner)
        if wrapper_close is not None:
            end = wrapper_close
        elif end > cap:
            last = max(url, *(text.rfind(mark, url, end) for mark in "/%&=#"))
            ascii_end = regex.match(r"[!-~]*+", text, pos=last, endpos=end).end()
            separator = regex.search(r"[^\x00-\x7f](?<=[\p{Term}\p{Pe}\p{Pf}])",
                                     text, pos=last, endpos=min(end, cap + 1))
            if url > start and ascii_end > last and _LINK_PAIRS.get(text[ascii_end - 1]) == text[url - 1]:
                end = regex.search(_LINK_LAST, text, pos=start, endpos=ascii_end).end()
            elif separator and (token_end == len(text) or regex.match(_LINE, text, pos=token_end)):
                # At a line end, allow a mark after an ASCII segment or a sentence ending in attached prose.
                boundary = separator.start()
                if regex.search(r"\p{STerm}", text, pos=end, endpos=token_end) or (
                        boundary == ascii_end and "?" not in text[url:boundary]):
                    end = regex.search(_LINK_LAST, text, pos=start, endpos=boundary).end()
    closed = Counter(text[url:end])
    opened = closed.copy()
    # Unmatched closers inside a URL cannot consume its outer wrappers.
    for opener in text[start:url]:
        closer = _LINK_WRAPPER_CLOSE.get(opener, opener)
        opened[opener] = max(opened[opener], closed[closer]) + 1
    while end < len(text) and opened[_LINK_PAIRS.get(text[end])] > closed[text[end]]:
        closed[text[end]] += 1
        end += 1
    return end


def _get_trimmed_sample(text, ends, cut):
    index = bisect_right(ends, cut) - 1
    while index and text[ends[index] - 1].isspace():
        index -= 1
    return text[:ends[index]]


def _is_terminal_sample_pronoun(text, start, end):
    import regex

    if not regex.match(_TERMINAL_I, text, pos=start):
        return False
    # A second initial or a compound surname can still belong to the name.
    if starter := _get_sentence_starter(text, end):
        return not regex.match(r"(?<=\b[A-Z])\.|[-‐‑]\p{L}", text, pos=starter.end())
    # A punctuated quotation can open the next sentence. A quoted nickname
    # can follow an initial, so require punctuation at the first quote close.
    opening = regex.match(r'''\s+(["'“‘])(?=\p{Lu})''', text, pos=end)
    if not opening:
        return False
    closer = _LINK_WRAPPER_CLOSE.get(opening[1], opening[1])
    following = text[opening.end():opening.end() + DESIGN_TEXT_MAX_CHARS]
    closer_pattern = regex.escape(closer) + (r"(?!\p{L})" if closer in "'’" else "")
    close = regex.search(closer_pattern, following)
    return close is not None and following[close.start() - 1] in ".!?…,"


def get_bounded_sample(text, max_chars, latest_boundary=False, *, sentence_limit=None):
    """Cut at the first sentence end, or the last one that fits when requested.

    A link, a title with its name and a stat box each count as one token, so a cut never falls inside one.
    """
    if len(text) <= max_chars and (not text or not text[-1].isspace()):
        return text
    import regex
    # Pair flags from the left, because \X recounts the whole run at each flag.
    clusters = regex.finditer(r"\p{RI}{2}(?=\p{RI})|\X", text, endpos=max(max_chars, 0) + 1)
    ends = [0, *(cluster.end() for cluster in clusters if cluster.end() <= max_chars)]
    cap = ends[-1]
    if len(text) <= max_chars:
        return _get_trimmed_sample(text, ends, cap)
    if not cap:
        return ""
    chosen = street = whole = pos = 0
    prose_ends = None
    links = None
    joins = {}
    split = None  # The token that the limit falls in, when it has to stay whole.
    at_character_limit = cap == (sentence_limit or max_chars)
    at_limit = at_character_limit and text[cap - 1] in ".!?" and not text[cap].isdigit()
    while (latest_boundary or not chosen) and (match := regex.search(_SAMPLE_TOKEN, text, pos=pos)):
        kind, start, end = match.lastgroup, match.start(), match.end()
        if start > cap or start == cap and kind not in ("gap", "turn", "pause"):
            break
        token_end = end
        if kind == "link":
            if links is None:
                links = _LinkScanner(text)
            links.scan(match)
            token_end = links.token_end
            end = _get_link_end(text, match, cap, links)
        elif kind == "box" and end - start > max_chars:
            pos = start + 1  # It can never fit whole, so read it as prose.
            continue
        pos = end
        if kind in ("link", "title", "box") and end > cap:
            split = match
            break
        if kind in ("link", "title"):
            whole = end
            at_limit = at_limit and token_end <= cap
        elif kind == "street" and end <= cap:
            if latest_boundary:
                chosen = end
            street = street or end  # The first sentence waits for a clear end.
        elif kind in ("pause", "stop") and end > cap:
            # Previews keep a second sentence up to the exact character limit
            # (#4312). A shorter spoken budget can use the previous sentence.
            final_quote = cap == len(text) - 1 and text[cap] in "\"'”’"
            if kind == "stop" and at_character_limit and (chosen or final_quote):
                return _get_trimmed_sample(text, ends, cap)
            return _get_trimmed_sample(text, ends, chosen or start)
        elif kind == "pause":
            joins[end] = start
        elif kind == "stop":
            if match[0] == "." and start != whole and text[end].isspace():
                # Linia needs the next word for terminal uses of "etc." and "U.S.".
                if prose_ends is None:
                    prose_ends = {right for _, right in split_sentences(text[:cap + 32], accept_ambiguous_starts=True)}
                if end not in prose_ends and not _is_terminal_sample_pronoun(text, start, end):
                    joins[end] = None
                    continue
            chosen = end
        elif kind == "box" and regex.match(_ROW_END, text, pos=end) and not regex.match(_TIMESTAMP, text, pos=start):
            chosen = end
        elif kind == "gap" or kind == "turn" and regex.match(_TRANSCRIPT, text):
            chosen = start
    if at_limit and pos < cap and (latest_boundary or not chosen):
        chosen = cap
    if chosen := chosen or street:
        return _get_trimmed_sample(text, ends, ends[bisect_left(ends, chosen)])
    cut = cap
    if split and (split.lastgroup == "link" or regex.search(r"\w", text[:split.start()])):
        cut = split.start() if regex.search(r"\w", text[:split.start()]) else 0
    elif (pause := joins.get(cap)) is not None:
        cut = pause
    elif not text[cap - 1].isspace() and not is_unspaced_char(text[cap - 1]):
        words = text[:cap].rsplit(None, 1)
        cut = max(len(words[0]) if len(words) == 2 else 0, whole) or cap
        if cut in joins and text[cap].isspace() and cap not in joins:
            cut = cap  # The word after the abbreviation fits exactly.
    # A word wrap can land on the pause or initials we skipped. Keep the
    # word before a pause, but back over consecutive initials together.
    if joins:
        for word in regex.finditer(r"(?r)\S++", text, endpos=cut):
            if word.end() not in joins:
                break
            if (pause := joins[word.end()]) is not None:
                cut = pause
                break
            if not word.start():
                break
            cut = word.start()
    return _get_trimmed_sample(text, ends, cut)


DESIGN_TEXT_MIN_CHARS = 12
DESIGN_TEXT_MAX_CHARS = 500
# How many voices one Design click may make from a chosen line (#1313).
DESIGN_COUNT_MAX = 100


def get_design_text_range(config):
    """-> (min_chars, max_chars) for Voice Design text from an app config dict (#1232)."""
    tts = (config or {}).get("tts") or {}
    def bounded(key, default):
        try:
            return max(1, min(int(tts.get(key, default)), DESIGN_TEXT_MAX_CHARS))
        except (TypeError, ValueError):
            return default
    max_chars = bounded("design_text_max_chars", DESIGN_TEXT_MAX_CHARS)
    return min(bounded("design_text_min_chars", DESIGN_TEXT_MIN_CHARS), max_chars), max_chars


def get_design_text_candidates(lines, min_chars=DESIGN_TEXT_MIN_CHARS, max_chars=DESIGN_TEXT_MAX_CHARS,
                               *, spoken_limit=False):
    """Return the lines a voice may be designed from (#1232).

    Lines longer than ``max_chars`` are cut at a sentence end. Lines inside the
    range are returned in source order. When none are, the result is the one
    longest line below ``min_chars``, never a longer one.
    Automatic personas also use the spoken budget for numbered passages.
    """
    bounded = []
    for line in lines or []:
        if not isinstance(line, str) or not line.strip():
            continue
        text = (_get_bounded_passage(line.strip(), max_chars) if spoken_limit
                else get_bounded_sample(line.strip(), max_chars, latest_boundary=True))
        if text and not get_unsafe_text_controls(text) and text not in bounded:
            bounded.append(text)
    in_range = [text for text in bounded if min_chars <= len(text) <= max_chars]
    if in_range:
        return in_range
    shorter = [text for text in bounded if len(text) < min_chars]
    return [max(shorter, key=len)] if shorter else []


def get_selectable_design_texts(lines):
    """Every distinct line, cut to the design cap, in source order: the texts a
    user may pick to design a voice from (#1232)."""
    return get_design_text_candidates(lines, 1, DESIGN_TEXT_MAX_CHARS)


REF_CANDIDATES_MAX = 12
REF_TEXT_MIN_CHARS = 260
REF_TEXT_MAX_CHARS = 340
REF_NARRATION_REACH = 30
REF_CANDIDATES_NOT_LISTED = (
    "(No numbered list in this request: copy 'ref_text' exactly from one character line.)"
)
_LATIN = lazy_compile(r"[A-Za-z]")
_ASCII_DIGIT = lazy_compile(r"[0-9]")
_NON_ASCII = lazy_compile(r"[^\x00-\x7f]")


def is_unspaced_char(char):
    """True for Chinese and Japanese text and punctuation. Korean puts spaces between words."""
    if not char:
        return False
    code = ord(char)
    return (0x3000 <= code <= 0x30FF or 0x3400 <= code <= 0x4DBF
            or 0x4E00 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF or 0xFF00 <= code <= 0xFF9F
            or 0x20000 <= code <= 0x2FA1F)


def join_reference_lines(first, second):
    """Join two passages; Chinese and Japanese boundaries need no inserted space."""
    if not first:
        return second
    if not second:
        return first
    separator = "" if is_unspaced_char(first[-1]) or is_unspaced_char(second[0]) else " "
    return first + separator + second


def is_hard_to_hear(passage):
    """True for text with digits (ASCII or Unicode) or Latin mixed with another alphabet."""
    if not isinstance(passage, str):
        return False
    # Every ASCII letter is Latin, so only the other characters need a Unicode lookup.
    others = set(_NON_ASCII.findall(passage))
    if _ASCII_DIGIT.search(passage) or any(char.isdigit() for char in others):
        return True
    if _LATIN.search(passage):
        # A modifier letter such as the apostrophe U+02BC belongs to the word it is in.
        return any(char.isalpha() and unicodedata.category(char) != "Lm"
                   and "LATIN" not in unicodedata.name(char, "") for char in others)
    return False


def _get_spread_items(items, limit):
    if limit <= 0:
        return []
    if len(items) <= limit:
        return list(items)
    if limit == 1:
        return [items[0]]
    step = len(items) - 1
    indices = [index * step // (limit - 1) for index in range(limit)]
    return [items[index] for index in indices]


def get_spoken_length(text):
    """Length of ``text`` with Han, kana and Hangul counted as four characters.

    260 Latin letters are about 20 seconds of speech and 260 Han characters over
    a minute, so the target length uses the weights of the audio duration checks.
    """
    text = unicodedata.normalize("NFC", text)
    return len(text) + _count_speech_units(text) - sum(char.isalnum() for char in text)


def _is_target_length(text, min_chars, max_chars):
    """True when a passage inside the design range is long enough for a good reference clip."""
    return len(text) >= min_chars and (
        len(text) >= max_chars or get_spoken_length(text) >= REF_TEXT_MIN_CHARS)


def _is_over_target(text, min_chars, max_chars):
    """True when a join exceeds the length limits or the usual passage target."""
    if len(text) > max_chars:
        return True
    spoken = get_spoken_length(text)
    return spoken > max(max_chars, DESIGN_TEXT_MAX_CHARS) or (
        len(text) * REF_TEXT_MIN_CHARS > min_chars * REF_TEXT_MAX_CHARS
        and spoken > REF_TEXT_MAX_CHARS)


def _get_bounded_passage(line, max_chars):
    """Cut a line to the character and spoken length limits."""
    limit = min(len(line), max_chars)
    longest = max(max_chars, DESIGN_TEXT_MAX_CHARS)
    units = get_spoken_length(line[:limit])
    if units <= longest:
        if units == longest and line[limit:limit + 1].isspace():
            limit += 1  # Include the word boundary. The sample drops the trailing space.
        return get_bounded_sample(line, limit, latest_boundary=True)
    # NFC can shorten a prefix when the next combining mark lets it compose.
    # Search only complete combining sequences, using offsets in the source.
    ends = [0]
    ends.extend(end for end in range(1, limit + 1)
                if end == len(line) or not unicodedata.category(line[end]).startswith("M"))
    insertion = bisect_right(ends, longest, key=lambda end: get_spoken_length(line[:end].rstrip()))
    return get_bounded_sample(line, ends[insertion - 1], latest_boundary=True, sentence_limit=limit)


def _order_ref_candidates(candidates, max_candidates, min_chars, max_chars):
    """Fill the list from target-length passages before shorter ones within clean and hard groups.

    Each tier is spread over the book by itself so a main character's many short
    lines cannot push out longer passages.
    """
    selected = []
    for hard in (False, True):
        group = [text for text in candidates if is_hard_to_hear(text) is hard]
        for target in (True, False):
            tier = [text for text in group if _is_target_length(text, min_chars, max_chars) is target]
            remaining = max_candidates - len(selected)
            if remaining <= 0:
                return selected
            selected.extend(_get_spread_items(tier, remaining))
    return selected


def _build_ref_passages(lines, min_chars, max_chars):
    ordered = []
    for line in lines or []:
        if not isinstance(line, str) or not line.strip():
            continue
        text = _get_bounded_passage(line.strip(), max_chars)
        if text and not get_unsafe_text_controls(text):
            ordered.append(text)
    seen = set()
    preferred = []
    short_singles = []
    for pos, text in enumerate(ordered):
        if min_chars <= len(text) <= max_chars and text not in seen:
            seen.add(text)
            if _is_target_length(text, min_chars, max_chars):
                preferred.append((pos, text))
            else:
                short_singles.append(text)
    short_joined = []
    index = 0
    while index < len(ordered):
        if _is_target_length(ordered[index], min_chars, max_chars):
            index += 1
            continue
        total = ordered[index]
        end = index + 1
        while end < len(ordered) and not _is_target_length(total, min_chars, max_chars):
            merged = join_reference_lines(total, ordered[end])
            if _is_over_target(merged, min_chars, max_chars):
                break
            total = merged
            end += 1
        if end - index >= 2 and min_chars <= len(total) <= max_chars:
            if total not in seen:
                seen.add(total)
                if _is_target_length(total, min_chars, max_chars):
                    preferred.append((index, total))
                else:
                    short_joined.append(total)
            index = end
        else:
            index += 1
    preferred.sort(key=lambda item: item[0])
    candidates = [text for _, text in preferred] + short_singles + short_joined
    if not candidates:
        shorter = [text for text in ordered if len(text) < min_chars]
        if shorter:
            candidates = [max(shorter, key=len)]
    return candidates


def get_ref_choice_candidates(lines, min_chars=DESIGN_TEXT_MIN_CHARS, max_chars=DESIGN_TEXT_MAX_CHARS,
                              *, narration_lines=None, max_candidates=REF_CANDIDATES_MAX):
    """Return candidate passages for index-based persona reference selection.

    Target-length passages (single lines or adjacent joins toward 260-340 chars,
    fewer in compact scripts: see get_spoken_length) fill the list first, spread
    over the book. Shorter single lines and shorter joins only take remaining
    slots, and hard-to-hear passages (digits, codes, mixed scripts) follow in
    the same two-tier order. Clean nearby narration is
    used only when the speaker has no clean dialogue candidate in the configured
    design range.
    """
    limit = REF_CANDIDATES_MAX if max_candidates is None else max(1, int(max_candidates))
    dialogue = _build_ref_passages(lines, min_chars, max_chars)
    clean_dialogue = [text for text in dialogue
                      if min_chars <= len(text) <= max_chars and not is_hard_to_hear(text)]
    if clean_dialogue:
        return _order_ref_candidates(dialogue, limit, min_chars, max_chars)
    if narration_lines:
        narration = _build_ref_passages(narration_lines, min_chars, max_chars)
        clean_narration = [text for text in narration
                           if min_chars <= len(text) <= max_chars and not is_hard_to_hear(text)]
        if clean_narration:
            return _order_ref_candidates(clean_narration, limit, min_chars, max_chars)
    return _order_ref_candidates(dialogue, limit, min_chars, max_chars)


def format_ref_choice_candidates(candidates):
    """Render candidates as a 1-based numbered list for a persona prompt."""
    return "\n".join(f"{number}. {text}" for number, text in enumerate(candidates or [], 1))


def validate_compiled_persona_payload(payload, samples, ref_candidates=None):
    """Reject fabricated, paraphrased, or stitched reference dialogue."""
    candidates = list(ref_candidates) if ref_candidates is not None else None
    result = validate_persona_payload(payload, ref_candidates=candidates)
    allowed = list(samples)
    if candidates:
        allowed.extend(text for text in candidates if text not in allowed)
    if result["ref_text"] not in allowed:
        raise ValueError("ref_text must exactly copy one supplied reference sample")
    return result

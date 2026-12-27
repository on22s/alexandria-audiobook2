"""Validation shared by generated and manually recovered persona payloads.

Indexed candidate selection and passage ordering adapt ideas from
bohdan-natsevych/alexandria-audiobook (drama3, MIT, Copyright (c) 2026
Finrandojin).
"""

import re
import unicodedata
from bisect import bisect_right

from audio_validation import _count_speech_units
from qwen_align import CLOSERS, split_sentences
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


_REFERENCE_END = re.compile(rf"(?:[。！？]|(?P<stop>[.!?…]+))[{re.escape(CLOSERS)}]*")
_NEXT_NONSPACE = re.compile(r"\S")
_TOKEN_POINTS = ".．"
_NUMBER_POINTS = _TOKEN_POINTS + "٫"
_NUMBER_GROUP_SPACES = "\u00a0\u2007\u2008\u2009\u202f"
_NUMBER_AFFIX_SPACES = " " + _NUMBER_GROUP_SPACES
_NUMBER_SIGNS = "+-−＋﹣－"
_CURRENCY_CODE = re.compile("[A-Z]+")
# Give the sentence splitter context beyond the cut without parsing a whole book.
_REFERENCE_LOOKAHEAD = 256


def _get_reference_cluster_cut(text, limit):
    """Back up over marks, joined emoji and syllables without changing source offsets."""
    while limit:
        char = text[limit]
        # Two preceding characters cover even a decomposed Hangul syllable.
        before = text[max(0, limit - 2):limit]
        if (unicodedata.category(char).startswith("M") or char in "ﾞﾟ\u200d"
                or before.endswith("\u200d") or "🏻" <= char <= "🏿"
                or unicodedata.normalize("NFC", before + char)
                != unicodedata.normalize("NFC", before) + unicodedata.normalize("NFC", char)):
            limit -= 1
        else:
            break
    return limit


def _is_reference_token_char(char):
    # The modifier letter apostrophe (U+02BC) acts as a joiner here.
    if char == "ʼ" or (is_unspaced_char(char) and unicodedata.east_asian_width(char) != "F"):
        return False
    # Han, kana and Hangul can fill the budget character by character.
    # Other letters and digits, including fullwidth forms, count as one unit.
    return _count_speech_units(char) == 1 or unicodedata.category(char).startswith("M")


def _is_reference_joiner(text, index):
    """Recognize internal punctuation and the point in a leading decimal like .59."""
    if index + 1 >= len(text):
        return False
    char = text[index]
    if char in _NUMBER_POINTS and text[index + 1].isdecimal():
        return True
    if index == 0:
        return False
    if char in ",，٬:：∶−/" or char in _NUMBER_GROUP_SPACES:
        return text[index - 1].isdecimal() and text[index + 1].isdecimal()
    # A clause dash separates words even when neither side has a space.
    internal = (char in _TOKEN_POINTS or char in "'’ʼ＇·״׳"
                or (unicodedata.category(char) in {"Pd", "Pc"} and char not in "—–―"))
    return internal and _is_reference_token_char(text[index - 1]) and _is_reference_token_char(text[index + 1])


def _is_number_affix(char):
    return char in _NUMBER_SIGNS or char in "%٪％‰‱" or unicodedata.category(char) == "Sc"


def _has_number_after_affix(text, index, *, allow_space):
    """Recognize a signed amount, including forms such as -US$1 and $−.59."""
    while index < len(text) and text[index] in _NUMBER_SIGNS:
        index += 1
    code = _CURRENCY_CODE.match(text, index)
    if code and code.end() < len(text) and unicodedata.category(text[code.end()]) == "Sc":
        index = code.end()
    while index < len(text) and _is_number_affix(text[index]):
        index += 1
    if allow_space and index < len(text) and text[index] in _NUMBER_AFFIX_SPACES:
        index += 1
    if index < len(text) and text[index] in _NUMBER_POINTS:
        index += 1
    return index < len(text) and text[index].isdecimal()


def _get_number_end_before_suffix(text, index):
    """Find the last digit before a suffix, preferring a directly attached prefix in '100 $20'."""
    if index >= len(text) or not _is_number_affix(text[index]):
        return None
    end = index - bool(index and text[index - 1] in _NUMBER_AFFIX_SPACES)
    if not end or not text[end - 1].isdecimal():
        return None
    if end < index and _has_number_after_affix(text, index, allow_space=False):
        return None
    # A hyphen before whitespace can finish a phrase even after a number.
    if text[index] == "-" and index + 1 < len(text) and text[index + 1].isspace():
        return None
    return end


def _get_number_prefix_start(text, start):
    """Include a sign or currency prefix even when the cut falls inside it."""
    left = start - bool(start and text[start - 1] in _NUMBER_AFFIX_SPACES)
    while left and _is_number_affix(text[left - 1]):
        left -= 1
    if not _is_number_affix(text[left]):
        return start
    # A completed amount owns its suffix even if another number follows.
    if _get_number_end_before_suffix(text, left) is not None:
        return start
    # The cut can be on either side of the letters in a prefix like -US$.
    if unicodedata.category(text[left]) == "Sc":
        while left and "A" <= text[left - 1] <= "Z":
            left -= 1
        while left and text[left - 1] in _NUMBER_SIGNS:
            left -= 1
    return left if _has_number_after_affix(text, left, allow_space=True) else start


def _get_reference_word_cut(text, limit):
    """Back up to the start of a word or number that crosses the cut."""
    prefix = text[:limit]
    if prefix.endswith(".") and text[limit] == ".":
        return prefix.rstrip(".").rstrip()

    start = limit
    # The next character can continue the token directly or through a joiner.
    # A final period can also belong to an abbreviation such as U.S.A.
    continues = _is_reference_token_char(text[limit]) or _is_reference_joiner(text, limit)
    # A percent or currency mark can follow the last digit, with or without a space.
    number_end = _get_number_end_before_suffix(text, limit + (text[limit] in _NUMBER_AFFIX_SPACES))
    if number_end is not None:
        start = number_end
        continues = True
    if continues or text[limit] in _TOKEN_POINTS:
        while start:
            if prefix.endswith("..", 0, start):
                return prefix[:start]
            previous = _get_reference_cluster_cut(text, start - 1)
            if _is_reference_joiner(text, previous):
                continues = True
            elif not _is_reference_token_char(text[previous]):
                break
            start = previous

    number_start = _get_number_prefix_start(text, start)
    if number_start < start:
        return prefix[:number_start].rstrip()
    if (continues and start < limit) or (start and text[start - 1].isspace()):
        return prefix[:start].rstrip()
    if not continues and not text[limit].isspace():
        return prefix.rstrip()
    # Fall back to a space only if it does not split an amount like "$ 100" or "100 %".
    space = prefix.rfind(" ")
    if (space > 0 and not prefix[-1].isdecimal() and not _is_number_affix(prefix[-1])
            and _get_number_prefix_start(text, space) == space
            and _get_number_end_before_suffix(text, space + 1) is None):
        return prefix[:space].rstrip()
    return prefix.rstrip()


def get_bounded_sample(text, max_chars, latest_boundary=False):
    """Return ``text`` cut to at most ``max_chars``, at a sentence end when possible.

    The first sentence end is used unless ``latest_boundary`` asks for the last
    one that fits, which keeps as much of a long line as the limit allows.
    Return an empty string if avoiding a partial token leaves no text.
    """
    if len(text) <= max_chars:
        return text
    max_chars = _get_reference_cluster_cut(text, max_chars)
    if not max_chars:
        return ""
    prefix = text[:max_chars]
    window = text[:max_chars + _REFERENCE_LOOKAHEAD]
    sentence_ends = None
    boundary = None
    rejected_ellipsis = None
    for match in _REFERENCE_END.finditer(prefix):
        end = match.end()
        if _get_reference_cluster_cut(text, end) != end:
            continue
        if match["stop"]:
            if match["stop"].endswith(("..", "…")):
                following = _NEXT_NONSPACE.search(text, end)
                # A closer outside the cut means the punctuation does not fit.
                if text[end] in CLOSERS or (following and following[0].islower()):
                    rejected_ellipsis = (match.start("stop"), end)
                    continue
            if not text[end].isspace():
                continue
            if sentence_ends is None:
                sentence_ends = {stop for _, stop in split_sentences(window)}
            if end not in sentence_ends:
                continue
        boundary = end
        if not latest_boundary:
            break
    if boundary is not None:
        return prefix[:boundary]
    sample = _get_reference_word_cut(text, max_chars)
    if rejected_ellipsis is not None:
        start, end = rejected_ellipsis
        # At the mark itself a space-based cut can also lose the word before it.
        if len(sample) <= end:
            return prefix[:start].rstrip()
    return sample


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
        text = (_get_bounded_passage(line.strip(), min_chars, max_chars) if spoken_limit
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
_LATIN = re.compile(r"[A-Za-z]")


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
    if any(char.isdigit() for char in passage):
        return True
    if _LATIN.search(passage):
        # A modifier letter such as the apostrophe U+02BC belongs to the word it is in.
        return any(char.isalpha() and unicodedata.category(char) != "Lm"
                   and "LATIN" not in unicodedata.name(char, "") for char in passage)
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
    """True when a join is past the design range or speaks longer than the target.

    A larger configured minimum gets the same slack, so whole lines can still reach it.
    """
    return len(text) > max_chars or (
        len(text) * REF_TEXT_MIN_CHARS > min_chars * REF_TEXT_MAX_CHARS
        and get_spoken_length(text) > REF_TEXT_MAX_CHARS)


def _get_bounded_passage(line, min_chars, max_chars):
    """Cut a line to the design range, and to the speech length that range allows a Latin line."""
    text = get_bounded_sample(line, max_chars, latest_boundary=True)
    longest = max(max_chars, DESIGN_TEXT_MAX_CHARS)
    if get_spoken_length(text) <= longest:
        return text
    # Measure source prefixes so NFC composition never changes the cut offset.
    # A space after the last word marks its end but is trimmed before speech.
    limit = bisect_right(range(1, len(text) + 1), longest,
                         key=lambda end: get_spoken_length(text[:end].rstrip()))
    return get_bounded_sample(text, max(min_chars, limit), latest_boundary=True)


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
        text = _get_bounded_passage(line.strip(), min_chars, max_chars)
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

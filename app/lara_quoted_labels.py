"""Find quoted labels, titles and displayed words that are not speech.

Part of the roxy_single_quote_spans split (#4403).
"""

import re
import unicodedata
from lazy_regex import lazy_compile
from qwen_align import CLOSERS as _SENTENCE_CLOSERS, DOTTED_TITLE_PREFIXES
from silent_word_characters import remove_silent_word_characters
from zenith_text_normalization import _APOSTROPHE_FOLD
from bracket_roles import is_model_system_row
from dialogue_spans import (
    HORIZONTAL_SPACE as _HORIZONTAL_SPACE,
    _CJK_OR_HANGUL_FOLLOW,
    get_dash_line_reading as _get_dash_line_reading,
    get_dash_mark as _get_dash_mark,
    get_inner_stop as _get_inner_stop,
    get_masked_inner_quotes as _get_masked_inner_quotes,
    get_nested_quote_matcher as _get_nested_quote_matcher,
    is_dash_attribution as _is_dash_attribution,
    is_quote_reporting_tag as _is_quote_reporting_tag,
)

from roxy_quote_vocabulary import (
    _AUTO_GROUNDED_LEAD,
    _CJK_LETTER,
    _LETTER_PAIR,
    _PAIRED_QUOTE_CHARS,
    _PATH_CONDITIONS,
    _REPORTING_VERBS,
    _SENTENCE_END,
    _SINGLE_QUOTE_OPEN_CLOSE,
)
from roxy_quote_marks import _contains_paired_quote
from roxy_alias_identity import _is_word_char
from roxy_speaker_phrases import (
    _is_evidence_lower_word,
    _is_evidence_word,
    _normalize_evidence_text,
)
from roxy_quote_source_evidence import (
    _classify_displayed_subject,
    _classify_displayed_target,
    _get_sibling_source_kind,
    _is_positive_mixed_sibling_speaker,
    _is_standalone_sibling_tag,
)
from roxy_auto_quote_roles import _get_quote_role
from lara_paired_quotes import _has_balanced_inner_quotes
from lara_single_quote_scan import _scan_single_quoted_speech_spans
from lara_dash_credits import _has_clause_word

# What goes on with a sentence behind a term in Japanese, Chinese or Korean: a particle, `という`, `是` or a comma.
_CJK_TERM_TAIL = lazy_compile(r"[はがをのにもで、，的是不就也便和之則则了麼吗嗎已雖虽“”‘’\"']|とい[うっ]|[은는이가을를의에도와과로]")
# No word holds an apostrophe there, and no space has to follow a closer (`‘我们走吧。’她说`, `‘가자’고 말했다`).
_CLOSER_BEFORE_CJK = lazy_compile(rf"(?:’|(?<=\S)')(?={_CJK_LETTER.pattern})")
# Such a closer can also stand before a comma or before a line that goes on (`‘走吧’，她说`). Before an empty line any mark closes.
_CLOSER_BEHIND_CJK = lazy_compile(
    r"(?<=[\u3001-\u30ff\u3400-\u9fff\uff01-\uff60])['’](?=[，、；：]|[^\S\n]*\n[^\S\n]*[^\s'‘’])")


def _is_mostly_cjk(text):
    """Are most letters of this text Chinese, Japanese or Korean?"""
    return 2 * len(_CJK_LETTER.findall(text)) > sum(map(str.isalnum, text))


def _is_mostly_cjk_letters(text):
    """Are most alphabetic letters of this text Chinese, Japanese or Korean?"""
    cjk = len(_CJK_LETTER.findall(text))
    return bool(cjk) and 2 * cjk > sum(1 for char in text if char.isalpha() or _CJK_LETTER.match(char))


def _has_lower_case_word(text):
    """Does a separate word outside Chinese, Japanese or Korean begin with a small letter?"""
    # A name attached to a verb or particle is part of the CJK clause even
    # when it starts with a small letter, as in `iPhone说` or `alice는`.
    return any(word[0].islower() and not _CJK_LETTER.search(word)
               for word in re.findall(r"[^\W\d_]+", text))


def _has_explicit_dash_tag(text, start, end):
    """Does a dash outside nested quotes introduce a proven reporting tag?"""
    parts, ambiguous, _, _, nested = _get_dash_line_reading(text, start, end)
    return bool(nested) and not ambiguous and any(
        role == "SPOKEN" and following == "NARRATOR"
        and _get_dash_mark(text[speech_end:tag_start].strip(_HORIZONTAL_SPACE), 0)[0]
        for (role, _, speech_end), (following, tag_start, _) in zip(parts, parts[1:], strict=False))
_CJK_TRAILING_STOP = lazy_compile(rf"{_CJK_LETTER.pattern}[。！？][{_HORIZONTAL_SPACE}\u3000]*$")
_HANGUL_PARTICLE_AT_END = lazy_compile(r"\b(?:[가-힣]{2,}|[씨님군양])(?:[은는이가을를]|에[게서])$")
_LATIN_LABEL_CHARS = r"A-Za-zÀ-ÖØ-öø-ɏ0-9"
_LATIN_WORD = rf"[{_LATIN_LABEL_CHARS}]+(?:[-'’][{_LATIN_LABEL_CHARS}]+)*"
_CJK_WORDS = rf"{_CJK_LETTER.pattern}+(?:[{_HORIZONTAL_SPACE}\u3000]+{_CJK_LETTER.pattern}+)*"
_CJK_MIXED_LABEL = lazy_compile(  # `제목 e-mail note:`, `app store 제목:`, `标题 help desk:`
    rf"(?:{_CJK_WORDS}(?:[{_HORIZONTAL_SPACE}\u3000]+{_LATIN_WORD})+"
    rf"|(?P<latin>{_LATIN_WORD}(?:[{_HORIZONTAL_SPACE}\u3000]+{_LATIN_WORD})*)"
    rf"[{_HORIZONTAL_SPACE}\u3000]+{_CJK_WORDS})"
    rf"[{_HORIZONTAL_SPACE}\u3000]*[:：]")
_CJK_SAYING_AT_END = lazy_compile(r"[说說道问問喊叫答曰][，：,:]?\s*$")
# `——de Gaulle说“走吧。”`: Chinese, Japanese and Korean set a foreign word or a quotation mark beside
# their own letters. A Western sentence sets a foreign word off with spaces (`— The kanji 山 means “hill”`).
_CJK_TOUCHES_WORD = lazy_compile(rf"{_CJK_LETTER.pattern}[A-Za-zÀ-ɏ]|[A-Za-zÀ-ɏ]{_CJK_LETTER.pattern}")
_CJK_TOUCHES_QUOTE = lazy_compile(
    rf"{_CJK_LETTER.pattern}[“‘「『]|[”’」』]{_CJK_LETTER.pattern}|[”」』][^\W\d_]")


def _is_cjk_pause_dash_line(line_body, outside_line, chunk_is_cjk):
    """True when a dash line with CJK letters outside nested quotes belongs to CJK prose."""
    # Count runs, not letters: a long place name is one foreign word.
    cjk_runs = len(re.findall(f"{_CJK_LETTER.pattern}+", outside_line))
    other_words = len(re.findall(r"[^\W\d_]+", _CJK_LETTER.sub(" ", outside_line)))
    return (chunk_is_cjk or cjk_runs >= other_words
            or _CJK_TOUCHES_WORD.search(outside_line) is not None
            or _CJK_TOUCHES_QUOTE.search(line_body) is not None)


def _is_quotation_framed_by_cjk(line_body, chunk_is_cjk, has_western_line=False):
    """Are the words on both sides of each quotation Chinese, Japanese or Korean (`— e-mail 제목은 “안녕.”`)?

    Korean sets a space before a quotation, so touching letters alone do not show the script. A Western
    sentence can also end a clause on a foreign word (`— I love 서울 “a lot.”`), so the quotation or the chunk must agree.
    In a Western chunk the quotation can be a reading (`— It is written 東京 “とうきょう.”`), so it does not count there.
    """
    spans = _get_masked_inner_quotes(line_body)[1]
    if not spans:
        return False
    inside = [_CJK_LETTER.search(line_body[start:end]) is not None for start, end in spans]
    if chunk_is_cjk and all(inside):
        return True  # `— 제목 e-mail: “안녕.”`
    lead = line_body[:spans[0][0]].strip(_HORIZONTAL_SPACE + "\u3000—–")
    # A CJK label with a borrowed word or phrase can lead into a quote in any script (with an optional continuation).
    after_quote = line_body[spans[0][1]:]
    if (len(spans) == 1 and (label := _CJK_MIXED_LABEL.fullmatch(lead))
            and (not label["latin"] or not _has_clause_word(label["latin"]))
            and (not any(map(str.isalpha, after_quote))
                 or _get_inner_stop(line_body, *spans[0]) in tuple(".!?…。！？")
                 or _is_quote_reporting_tag(after_quote.lstrip()))):
        return True
    if ((chunk_is_cjk or all(inside) and not has_western_line) and lead.endswith((":", "："))
            and _CJK_LETTER.match(lead)):
        return True  # `밤이 왔다.\n— 제목 e-mail: “Hello.”`
    trailing_stop = _CJK_TRAILING_STOP.search(line_body) is not None
    if trailing_stop and not any(map(str.isalpha, lead)):
        return True  # The quotation opens the turn and a CJK clause closes it.
    framed = False
    edges = [0, *(edge for span in spans for edge in span), len(line_body)]
    for index in range(0, len(edges), 2):
        words = re.findall(r"[^\W\d_]+", line_body[edges[index]:edges[index + 1]])
        beside = ([words[0]] if words and index else []) + ([words[-1]] if words and index + 2 < len(edges) else [])
        if not all(map(_CJK_LETTER.search, beside)):
            return False
        framed = framed or bool(beside)
    if not framed:
        return False
    if chunk_is_cjk or trailing_stop or lead.endswith(("。", "！", "？", "：", "，")):
        return True
    # A Korean particle can introduce a foreign quote even in a one-line chunk.
    # A preceding Western clause can instead end in a Korean name (`I called 박성은 “my friend.”`).
    particle = _HANGUL_PARTICLE_AT_END.search(lead)
    if particle is not None:
        # 은, 이 and 을 follow a syllable with a final consonant. 는, 가 and 를 follow an open syllable.
        has_final_consonant = (ord(lead[-2]) - ord("가")) % 28 != 0
        if lead[-1] not in "게서" and has_final_consonant != (lead[-1] in "은이을"):
            return False
        prefix = lead[:particle.start()].rstrip(_HORIZONTAL_SPACE)
        if (not any(map(str.isupper, prefix)) or _is_dash_attribution(prefix)
                or not _has_clause_word(prefix)
                or all(inside) and not has_western_line):
            return True
    if all(inside) and not has_western_line and _CJK_SAYING_AT_END.search(lead):
        return True  # `——de Gaulle 说 “走吧。”`
    # A Western clause can give a reading in the source script even in a one-line chunk.
    prefix = _CJK_LETTER.split(lead, maxsplit=1)[0]
    return (any(inside) and not has_western_line
            and (not re.search(_LETTER_PAIR, prefix) or _is_dash_attribution(prefix)))


def _text_outside_nested_quotes(text):
    """-> `text` with balanced nested quotes (or an unclosed trailing quote) removed."""
    _masked, spans = _get_masked_inner_quotes(text)
    if spans is None:
        # An inner elision or stray single mark (`“Tell ‘Em hello，”他说。`)
        # can unbalance the secondary walk while outer paired marks balance.
        find_close = _get_nested_quote_matcher(text)
        parts, pos = [], 0
        while pos < len(text):
            close = find_close(pos)
            if close is None:
                parts.append(text[pos])
                pos += 1
            elif close < 0:
                break
            else:
                pos = close + 1
        return "".join(parts)
    if not spans:
        return text
    parts, pos = [], 0
    for start, end in spans:
        parts.append(text[pos:start])
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _has_unspaced_closer(text):
    """True when a single quotation mark closes beside a Chinese, Japanese or Korean letter, as such a text prints it."""
    return _CLOSER_BEFORE_CJK.search(text) is not None or (
        _CLOSER_BEHIND_CJK.search(text) is not None and _is_mostly_cjk(text))


_DESTINATION_PREPOSITION = r"(?:across|along|by|into|over|past|through|to|towards?)"


_DESTINATION_TAIL = lazy_compile(
    rf"\b{_DESTINATION_PREPOSITION}\s+(?:(the|an?)\s+)?([A-Za-z]+)\.$")


def _get_clippable_destination(left):
    """-> (article, destination) when `left` ends where a cut can clip a destination, else None.

    `dashed past the Rev.` and `ran across the flooded.` can continue with a
    surname or a path noun. `ran to the door.` cannot. This is the half of
    `get_risky_destination_cut` that reads only the text before the cut.
    """
    tail = _DESTINATION_TAIL.search(left)
    if not tail:
        return None
    article, destination = tail.groups()
    if ((destination[0].isupper() and destination.lower() in DOTTED_TITLE_PREFIXES | {"rev"})
            or (article and destination in _PATH_CONDITIONS)):
        return article, destination
    return None


# Latin text never uses these, so they end a row between two Latin names too.
_CJK_ONLY_STOPS = frozenset("。！？，；：、")
_CJK_SPLIT_PUNCT = _CJK_ONLY_STOPS | frozenset("…—–―")
_CJK_ROW_STOPS = _CJK_SPLIT_PUNCT | frozenset(".!?")
_CJK_ATTACHED_CLOSE = frozenset(_SENTENCE_CLOSERS + "＂】〕〉》］｝〗〙〛›")


def _is_cjk_row_boundary(text, end):
    """An unspaced row can end after punctuation and its closing marks (#3049)."""
    if not 0 < end < len(text) or text[end] in _CJK_ATTACHED_CLOSE or text[end] in _CJK_ROW_STOPS:
        return False
    stop = end
    while stop and text[stop - 1] in _CJK_ATTACHED_CLOSE:
        stop -= 1
    if not stop or text[stop - 1] not in _CJK_ROW_STOPS:
        return False
    # Keep a punctuation run together. Dr.Smith stays intact even in a Chinese sentence.
    while stop and text[stop - 1] in _CJK_ROW_STOPS:
        if text[stop - 1] in _CJK_ONLY_STOPS:
            return True
        stop -= 1
    return any(text[index].isalpha()
               and (_CJK_OR_HANGUL_FOLLOW.match(text, index) or text[index] == "々")
               for index in (stop - 1, end) if index >= 0)


def _is_mid_sentence(text, at):
    """True when a sentence of the narration leads into the mark at `at`. What it encloses can be a term or a title."""
    before = text[max(at - 40, 0):at].rstrip(" \t\u00a0\u202f")
    before = before[:-1] if before.endswith("\n") else before  # A line can end in a sentence, a paragraph can not.
    return before != "" and not before[-1].isspace() and (before[-1] not in _SENTENCE_END or before.endswith(("...", "…")))


def _fold_segment_text(text):
    text = unicodedata.normalize("NFC", remove_silent_word_characters(text))
    return text.translate(_APOSTROPHE_FOLD).replace("…", "...")
_DISPLAYED_OBJECT = lazy_compile(
    rf"(?P<open>['‘])(?P<speech>[^\s'‘’\"“”«»「」『』.,;:!?…]+,?)(?P<close>['’]) "
    rf"(?P<report>(?P<head>[^,\r\n]{{1,60}}?) (?i:{_REPORTING_VERBS}), "
    r"(?P<action>holding(?: up)?) "
    r"(?P<object_open>['‘])(?P<object_body>[^'‘’\r\n]{2,80})(?P<object_close>['’])"
    r" to (?P<target>[^.\r\n]{2,120})\."
    r"(?P<trailing>(?:[ \t][^\r\n\u2028\u2029]+)?))")


def _is_quote_free_trailing_narration(trailing):
    if not trailing:
        return True
    for index, char in enumerate(trailing):
        if char in "\"“”«»「」『』„‘":
            return False
        if char in ("'", "’"):
            if index == 0 or not _is_word_char(trailing[index - 1]):
                return False
            next_ok = (
                (index + 1 < len(trailing) and _is_word_char(trailing[index + 1]))
                or (trailing[index - 1].casefold() == "s"
                    and index + 1 < len(trailing)
                    and trailing[index + 1].isspace())
            )
            if not next_ok:
                return False
    return True


_DISPLAY_TITLE = lazy_compile(r'(?P<open>["“])(?P<body>[^"“”\r\n]{1,120})(?P<close>["”])')


def _is_display_lead_in_tag(prefix):
    """Is `prefix` a sentence that is only a speaker and a speech verb (`Mara yelled`)?

    The speaker needs the positive evidence a closing sibling tag needs
    (`_is_standalone_sibling_tag`), and the sentence starts at the tag, so a
    verb inside a longer clause (`The clerk saw that Mara yelled`) does not
    introduce the quotation.
    """
    match = _AUTO_GROUNDED_LEAD.search(prefix)
    if match is None:
        return False
    before = prefix[:match.start()].rstrip()
    if before and before[-1] not in _SENTENCE_END:
        return False
    return _is_positive_mixed_sibling_speaker(
        match["subject"].split(), before, is_physical_vocal_verb=False,
        has_human_voice_manner=False)


def _get_display_continuation(match):
    """Keep lexical titles in the report and a separately tagged speech in its own region."""
    trailing = match["trailing"] or ""
    if _is_quote_free_trailing_narration(trailing):
        return trailing, [], len(trailing), []
    spans, failed, ambiguous, _elision, _settled = _scan_single_quoted_speech_spans(trailing)
    if failed or ambiguous or len(spans) > 1:
        return None
    report_end = len(trailing)
    dialogue = []
    if spans:
        opener, start, end, closer = spans[0]
        tag = trailing[closer + 1:].strip()
        prefix = trailing[:opener].rstrip()
        lead_in = bool(prefix) and prefix[-1] not in _SENTENCE_END
        if (trailing[opener] != match["open"] or (lead_in and not _is_display_lead_in_tag(prefix))
                or not tag or tag[-1] not in _SENTENCE_END
                or not _has_balanced_inner_quotes(trailing, start, end)
                or not _is_quote_free_trailing_narration(tag)):
            return None
        report_end = len(prefix)
        if _get_clippable_destination(tag):
            # The tail ends where the planner may have cut a destination
            # (`dashed past the Rev.`), whether the next chunk or the end of
            # the book follows (#2571). The display stands, but the later
            # speech is not settled, so every reading is refused.
            is_speech = False
        elif lead_in:
            # After a lead-in (`Mara said ‘…’`) the quoted words can be a speech
            # or a title, and a title can end on speech punctuation too (`Mara
            # said ‘Who Goes There?’ was sold out`, `‘Hamlet,’`). The marks
            # cannot tell them apart, so the display settles nothing and every
            # reading is refused (owner decision, 2026-12-11, #2852).
            is_speech = False
        else:
            is_speech = (_is_standalone_sibling_tag(tag, prefix)
                         and _get_sibling_source_kind(prefix, tag) != "conflict")
        dialogue = ([{"type": "SPOKEN", "text": trailing[start:end]}, {"type": "NARRATOR", "text": tag}]
                    if is_speech else None)

    report = trailing[:report_end]
    titles = list(_DISPLAY_TITLE.finditer(report))
    protected = []
    evidence = []
    cursor = 0
    for index, title in enumerate(titles):
        before = report[cursor:title.start()]
        next_start = titles[index + 1].start() if index + 1 < len(titles) else report_end
        after = report[title.end():next_start]
        if (title["close"] != ('”' if title["open"] == '“' else '"')
                or not _is_quote_free_trailing_narration(before)
                or not _is_quote_free_trailing_narration(title["body"])
                or _get_quote_role(before, title["body"], after) != "LEXICAL_QUOTE"):
            return None
        protected.append(title.span())
        evidence.append(before)
        cursor = title.end()
    if not _is_quote_free_trailing_narration(report[cursor:]):
        return None
    evidence.append(report[cursor:])
    return " ".join(evidence), protected, report_end, dialogue


def _match_displayed_object(text):
    """Return structured span info for a verified displayed-object attribution, or None."""
    match = _DISPLAYED_OBJECT.fullmatch(text)
    if not (match and match["open"] != match["object_open"]
            and _SINGLE_QUOTE_OPEN_CLOSE[match["open"]] == match["close"]
            and _SINGLE_QUOTE_OPEN_CLOSE[match["object_open"]] == match["object_close"]
            and _is_evidence_word(match["speech"].removesuffix(","), allow_period=False)):
        return None
    object_body = match["object_body"]
    if (any(c in _SENTENCE_END for c in object_body)
            or not all(_is_word_char(c) or c in " -" or c in _PAIRED_QUOTE_CHARS
                       for c in object_body)
            or not _contains_paired_quote(object_body)
            or not _has_balanced_inner_quotes(object_body, 0, len(object_body))):
        return None
    continuation = _get_display_continuation(match)
    if continuation is None:
        return None
    trailing, titles, report_end, dialogue = continuation
    head_words = _normalize_evidence_text(match["head"]).split()
    if (len(head_words) >= 2 and _is_evidence_lower_word(head_words[-1])
            and head_words[-1].endswith("ly")):
        head_words = head_words[:-1]
    subject_kind = _classify_displayed_subject(head_words, trailing)
    if not subject_kind:
        return None
    target_kind = _classify_displayed_target(match["target"], trailing)
    has_holding_up = match["action"].lower() == "holding up"
    # A later tagged speech can settle an unknown target (`to the wall`)
    # only for a strict subject (#2902). It cannot rescue a rejected
    # target. After a lead-in the continuation gives no dialogue (#2852).
    if (target_kind == "physical"
            or (target_kind == "unknown" and subject_kind == "strict" and dialogue)
            or (target_kind == "attentive"
                and (subject_kind == "strict"
                     or (subject_kind == "polysemous_role" and has_holding_up)))):
        if dialogue is None:
            # The display is established, but its reply has no verified speaker.
            # Falling back to ordinary double quotes would turn the titles into speech.
            return {"regions": [], "protected": []}
        report_start = match.start("report")
        protected = [(match.start("object_open") - report_start,
                      match.end("object_close") - report_start)]
        offset = match.start("trailing") - report_start
        protected.extend((offset + start, offset + end) for start, end in titles)
        report = text[report_start:match.start("trailing") + report_end]
        return {
            "regions": [{"type": "SPOKEN", "text": match["speech"]},
                        {"type": "NARRATOR", "text": report}, *dialogue],
            "protected": protected,
        }
    return None


def _matches_region_partition(regions, entries, *, protected_report=(), model_system=False):
    """Match successive rows to exact source slices without splitting protected quotes."""
    index = 0
    # _match_displayed_object supplies the protected spans in source order.
    protected = iter(protected_report)
    span = next(protected, None)
    for region_index, region in enumerate(regions):
        source = region["text"]
        cursor = 0
        while cursor < len(source):
            if index == len(entries):
                return False
            row = entries[index]
            if not isinstance(row, dict) or (row.get("type") != region["type"]
                                             and not is_model_system_row(row, model_system)):
                return False
            text = row.get("text")
            if not isinstance(text, str) or not text or not source.startswith(text, cursor):
                return False
            end = cursor + len(text)
            if end < len(source) and not source[end].isspace() and not _is_cjk_row_boundary(source, end):
                return False
            if region_index == 1:
                while span and span[1] <= end:
                    span = next(protected, None)
                if span and span[0] < end:
                    return False
            cursor = end
            while cursor < len(source) and source[cursor].isspace():
                cursor += 1
            index += 1
    return index == len(entries)


def _matches_displayed_object_entries(source_text, entries, *, model_system=False):
    """The display report may be split at whitespace outside its quoted material."""
    info = _match_displayed_object(source_text)
    if not info or not entries:
        return False
    return _matches_region_partition(info["regions"], entries, protected_report=info["protected"],
                                     model_system=model_system)


def is_displayed_object_narrator_row(source_text, entry_text):
    """True when `entry_text` is a valid narrator slice containing the displayed object, or terms beside a dash turn (#4471)."""
    if not entry_text:
        return False
    info = _match_displayed_object(source_text)
    if not info or not info["regions"]:
        # That module reads chunks with the help of this one.
        from roxy_quote_region_match import _has_strong_dash_line, analyze_outer_quote_regions, get_narrated_term_reading
        if not _has_strong_dash_line(source_text):
            return False
        analysis = analyze_outer_quote_regions(source_text)
        # Single-quoted words can hide the dash turns from the gate, which then takes them only beside quoted speech.
        if any(source_text[start] in _SINGLE_QUOTE_OPEN_CLOSE for start, _, _ in analysis.get("outer_quote_pairs", ())):
            return False
        reading = get_narrated_term_reading(source_text, [{"type": "NARRATOR", "text": entry_text}], analysis, False)
        return reading is not None and _PAIRED_QUOTE_CHARS.isdisjoint(reading[1][0]["text"])
    report = info["regions"][1]["text"]
    pos = report.find(entry_text)
    while pos != -1:
        end = pos + len(entry_text)
        if ((pos == 0 or report[pos - 1].isspace())
                and (end == len(report) or report[end].isspace())
                and any(pos <= start and end >= stop for start, stop in info["protected"])):
            return True
        pos = report.find(entry_text, pos + 1)
    return False

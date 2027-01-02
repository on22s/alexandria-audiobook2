"""Step 1 segment quality gate helpers for a single model reply."""

import bisect
import itertools
import operator
import re
import unicodedata
from collections import Counter, defaultdict, deque
from typing import NamedTuple
from dataclasses import replace
from sieg_chunk_analysis import as_chunk_analysis
from lazy_regex import lazy_compile
from recall_core import counter_recall, ngrams, tokens
from silent_word_characters import remove_silent_word_characters
from chunk_quality import (
    MIN_ORDERED_TRIGRAM_RECALL,
    MIN_SOURCE_TOKEN_RECALL,
    get_introduced_non_ascii_letters,
    get_missing_runs_from_spans,
    get_output_length_findings,
    get_token_diff_spans,
    get_unsupported_cyrillic_characters,
    is_extra_text_finding,
)
from script_preflight import find_adjacent_duplicate_blocks, find_seam_duplicate_narration
from bracket_roles import is_model_system_row, is_segment_type_allowed
from lara_auto_quote_rows import _get_system_pieces

from roxy_quote_vocabulary import (
    QUOTE_MARKS,
    _AUTO_WORDS,
    _CHECKPOINT_QUOTE_MARK,
    _PAIRED_CLOSERS,
    _PAIRED_QUOTE_CHARS,
    _SILENT_RANGE_SIGNS,
    _SINGLE_QUOTE_MARKS,
    coerce_quote_reading_policy,
)
from roxy_auto_quote_roles import _AUTO_REPORTING_CLAUSES, _is_auto_reporting_subject, is_attached_auto_quote_policy
from lara_auto_utterances import _AUTO_DUAL_USE_NOUNS, _AUTO_VOCAL_NOUNS
from roxy_alias_identity import _CONTINUATION_OWN_TAG_DETERMINER_INVERTED
from roxy_quote_source_evidence import _is_mixed_sibling_reporting_tag
from roxy_single_quote_spans import (
    DashSpeech,
    OpenSpeech,
    ReplyRange,
    _fold_segment_text,
    _get_auto_quote_gate_spans,
    _get_original_analysis,
    _iter_single_pauses,
    _walk_auto_quote_rows,
)
from roxy_quote_regions import analyze_outer_quote_regions
from roxy_system_quotes import (
    _SYSTEM_DOUBLE_CLOSER_OPENERS,
    _get_folded_word_offsets,
    _get_label_rewritten_source,
    _get_model_system_mismatch,
    _get_system_hidden_marks,
    _get_system_masked_source,
    _has_model_owned_marks,
    get_marks_reading,
    get_system_mask_views,
    get_system_quote_analysis,
)
from roxy_quote_region_match import (
    _get_source_spelled_rows,
    _is_local_dash_paste_candidate,
    _iter_entry_places,
    _place_row,
    _quote_region_findings,
    get_narrated_term_reading,
)
from roxy_divider_rows import (
    _get_german_cut_stripped_rows,
    get_book_spelled_rows,
    get_divider_reconciled_rows,
)



def _introduced_character_findings(source_text, output_text, entries, quote_analysis=None,
                                   quoted_must_be_spoken=True,
                                   unquoted_must_be_narrator=True):
    """Mirror the single-pass gate's introduced-character + adjacent-duplicate
    checks so pass 1 has the same fidelity bar (unsupported_cyrillic,
    unsupported_unicode_character, source_unsupported_duplicate). Text-only, so
    it is shape-agnostic across {type,text} and {speaker,text,instruct}."""
    findings = []
    unsupported = get_unsupported_cyrillic_characters(source_text, output_text)
    if unsupported:
        findings.append({"code": "unsupported_cyrillic", "characters": unsupported,
                         "message": "Response introduced Cyrillic characters absent from the source."})
    introduced = get_introduced_non_ascii_letters(source_text, output_text)
    if introduced:
        findings.append({"code": "unsupported_unicode_character",
                         "characters": [{"character": char, "codepoint": f"U+{ord(char):04X}",
                                         "name": unicodedata.name(char, "UNKNOWN")}
                                        for char in introduced],
                         "message": "Response introduced non-ASCII letters absent from the source."})
    entry_texts = [" ".join(str(e.get("text") or "").split()).casefold()
                   if isinstance(e, dict) else "" for e in entries]
    for duplicate in find_adjacent_duplicate_blocks(entry_texts, source_text):
        if duplicate["severity"] == "blocking":
            findings.append({"code": "source_unsupported_duplicate",
                             "entry_numbers": duplicate["entry_numbers"],
                             "message": "An adjacent repeated block is not repeated in the source."})
    # Role-specific accounting is only sound when both quote restrictions
    # force source and output roles to agree. Under a permissive policy a
    # quoted source occurrence can be emitted inside a narrator row, so use
    # compatible whole-source / whole-output counts instead.
    role_specific = quoted_must_be_spoken and unquoted_must_be_narrator
    source_narration_text = None
    if quote_analysis:
        quote_analysis = as_chunk_analysis(quote_analysis)
    if role_specific:
        if quote_analysis and quote_analysis.unverified_dash:
            quote_regions = []
        else:
            quote_regions = quote_analysis.region_rows() if quote_analysis else []
            if not quote_regions and "system_masked_source" not in (quote_analysis or {}):
                analyzed = analyze_outer_quote_regions(source_text)
                quote_regions = [] if analyzed.unverified_dash else analyzed.region_rows()
        source_narration_text = " ".join(region["text"] for region in quote_regions or ()
                                         if region.get("type") == "NARRATOR") or source_text
    for duplicate in find_seam_duplicate_narration(
            source_text, entries, quote_analysis=quote_analysis,
            role_specific=role_specific, source_narration_text=source_narration_text):
        if duplicate["severity"] == "blocking":
            findings.append({"code": "source_unsupported_duplicate",
                             "entry_numbers": duplicate["entry_numbers"],
                             "message": duplicate["message"],
                             "details": duplicate["details"]})
    return findings


# Keep a run intact until its word position identifies the source turns.
# One ellipsis can itself contain spaced periods or several glyphs.
# A run of one dot leaders (U+2024) is also how `_get_dot_leader_mismatch` prints Japanese dots.
_REPLY_ELLIPSIS = lazy_compile(r"(?:[.．](?:\s*[.．])+|[…‥⋯]|[・･。｡]{3,}|\u2024{2,})+")
_TWO_DOT_PAUSE = lazy_compile(r"(?<![・･。｡])[・･。｡]{2}(?![・･。｡])")
_DOT_LEADER_RUN = lazy_compile(r"[・･。｡]{2,}")
# The dots of a whole turn, which a reply can print as one ellipsis.
_TWO_DOT_TURN = lazy_compile(rf"{_TWO_DOT_PAUSE.pattern}|(?<![.．\u2024])[.．\u2024]{{2}}(?![.．\u2024])")
_SPELLED_SIGNS = str.maketrans("・。–―-", "..———")
_REPLY_PAUSE = lazy_compile(
    r"(?:[?!？！]{1,2}[\s—–―-]*|[—–―-]\s*)?(?P<dots>" + _REPLY_ELLIPSIS.pattern + r")(?:[\s—–-]*[?!？！]{1,2})?")
_SINGLE_PAUSE_DASH = lazy_compile(r"([—–-])\s*’")
# Signs between two ellipses of one row. Written against the first and spaced
# from the second (`…! …`) they are the first one's. Any other could be either's,
# unless more signs follow (`… ??!…`, `…?—!…`): the second ellipsis has the last ones.
_SHARED_PAUSE_SIGN = lazy_compile(r"(?![?!？！]{1,2}\s)[\s—–-]*[?!？！]{1,2}(?![\s\S]*[?!？！])")


class _PauseMark(NamedTuple):
    """One ellipsis of a reply row, with the signs up to its neighbours in the same `run` of marks."""
    row: int
    text: str
    boundary: bool
    lead: str = ""
    after: str = ""
    run: int | None = None  # None for a mark that the exact source sequence placed
    optional: bool = False  # A mark of the source outside the required pauses


def _get_pause_row_texts(rows, regions):
    # Count printed labels once, even when a save joins a name to the
    # first word. Only marks in the reply body can supply a pause.
    texts = [row["text"] if isinstance(row, dict) and isinstance(row.get("text"), str) else "" for row in rows]
    printed = [""] * len(rows)
    labels = {r["source_label"] for r in regions if r.get("source_label")}
    if labels:
        retained = {r["source_label"] + r["text"]: r for r in regions if r.get("source_label")}
        rewrite = _get_label_rewritten_source(rows, regions) is not None
        for i, row in enumerate(rows):
            if texts[i] in retained:
                region = retained[texts[i]]
                texts[i] = region["text"]
                printed[i] = region["source_label"]
            elif rewrite and isinstance(row, dict):
                label = row.get("source_label")
                if isinstance(label, str) and label in labels:
                    printed[i] = label

    return texts, _get_pause_word_counts(printed) if labels else [0] * len(rows)


def _get_pause_groups(match, window, tail, head):
    """Separate complete dot groups, keeping affixes on their original ends."""
    dots = match["dots"]
    groups = dots.split()
    if len(groups) < 2 or not all(set(group) <= {".", "．"} for group in groups):
        return [match.group()]
    # Two dots count as a group only when the source itself supplies that
    # spelling at this position. Four dots cannot stand for two “…” turns.
    if any(len(group) < 3 for group in groups):
        ordered = [body for body in (tail, *window, head) if body]
        if len(groups) != len(ordered) or any(
                len(group) < 2 or (len(group) == 2 and unicodedata.normalize("NFKC", body).strip() != "..")
                for group, body in zip(groups, ordered, strict=True)):
            return [match.group()]
    groups[0] = match.string[match.start():match.start("dots")] + groups[0]
    groups[-1] += match.string[match.end("dots"):match.end()]
    return groups


_MARK_RUN = lazy_compile(r"[^\w\s]+(?:\s+[^\w\s]+)*")
_QUOTE_DELIMITERS = frozenset(QUOTE_MARKS) | _PAIRED_CLOSERS
_MARK_DELIMITERS = _QUOTE_DELIMITERS | _SINGLE_QUOTE_MARKS
# Each closing mark with the marks that can open its quotation. One that only pairs with itself shows no side.
_STRAY_CLOSERS = {"’": {"‘"}, **{closer: openers - {closer} for closer, openers in _SYSTEM_DOUBLE_CLOSER_OPENERS.items()}}
# One that also opens a quotation in some style, before the words that it can open (`« Run`), or a mark on its word.
_WORD_OPENER = lazy_compile(r"(?:[«‹“‘\"＂'][^\S\n]*|.)[^\W_]")
_ANY_DELIMITER = "[" + re.escape("".join(sorted(_MARK_DELIMITERS))) + "]"
# The marks that end a worded turn: attached to its last word, or spaced from it before its closing mark (`bolt !”`).
# Marks behind that closing mark can be the narrator's.
_FINAL_STOP = lazy_compile(
    rf"(?P<attached>(?:(?!{_ANY_DELIMITER})[^\w\s])+)|"
    rf"\s+(?P<spaced>[.,!?;:。、，．！？；：]+)(?=\s*{_ANY_DELIMITER})")
_ELLIPSIS_GLYPHS = r"[…‥⋯]+"
_SINGLE_QUOTED_MARKS = lazy_compile(rf"(?<=‘)(?:(?!{_ANY_DELIMITER})[^\w])+(?=’)")
# One mark each. Four dots are a full stop and an ellipsis.
_SINGLE_MARKS = lazy_compile(
    rf"(?P<dots>{_ELLIPSIS_GLYPHS}|[・･。｡]{{3,}}|\u2024{{2,}}|[.．]{{3}}(?![.．])|[.．]{{5,}}|"
    r"[.．](?:[^\S\n]+[.．]){2}(?![^\S\n]*[.．]))|[^\w\s]")
_SINGLE_DOT_MARKS = lazy_compile(rf"(?P<dots>{_ELLIPSIS_GLYPHS})|[^\w\s]")


def _get_compact_marks(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def _get_pause_word_counts(parts):
    """Tokenize a batch of independent gaps without joining words across gaps."""
    separator = "_"
    if any(separator in part for part in parts):
        # Even a printed underscore can be a word. Choose a token the
        # source cannot supply, after the gate's Unicode normalization.
        existing = set(tokens(" ".join(parts)))
        while separator in existing:
            separator += "_"
    counts = [0] if parts else []
    for word in tokens(f" {separator} ".join(parts)):
        if word == separator:
            counts.append(0)
        else:
            counts[-1] += 1
    return counts


def _has_reply_ellipses(pieces):
    """Return whether the pattern for a reply sees an ellipsis in each mark of the source (`_get_pause_sequence`)."""
    return all(_REPLY_ELLIPSIS.search(body) for _, body, _ in pieces if body)


def _get_pause_row_marks(texts, label_words, windows, heads, tails, adjacent, sequences, *, rows=(), model_system=False):
    # Index literal runs once, including marks inside worded rows. Count
    # the gaps with the gate's tokenizer so CJK offsets stay in sync.
    offsets = [0]
    runs = defaultdict(list)
    marks = defaultdict(deque)
    found_runs = itertools.count()
    gaps = []
    matches = []
    for index, text in enumerate(texts):
        pos = 0
        for run in _MARK_RUN.finditer(text):
            # Keep raw marks for the exact sequence. A silent character
            # or combining accent inside a word is not a word boundary.
            if (run.end() < len(text) and not text[run.end()].isspace()
                    and all(unicodedata.combining(c) for c in remove_silent_word_characters(run.group()))):
                continue
            gaps.append(text[pos:run.start()])
            matches.append((index, run))
            pos = run.end()
        gaps.append(text[pos:])
        matches.append((index, None))
    words = pos = 0
    early = {}
    partial = {}
    for (index, run), count in zip(matches, _get_pause_word_counts(gaps), strict=True):
        words += count
        if run is None:
            words += label_words[index]
            offsets.append(words)
            pos = 0
            continue
        offset = words + label_words[index]
        runs[offset].append((index, run.group()))
        text = run.string
        number, sign = next(found_runs), run.start()
        for match in _REPLY_PAUSE.finditer(text, run.start(), run.end()):
            gap = text[pos:match.start()]
            boundary = gap.rstrip().endswith((".", "．", "。", "!", "！", "?", "？"))
            # A terminal stop can be inside the matched run ("Wait. ...")
            # or its prefix ("Wait! …"). Keep the next mark's own suffix.
            stop = re.match(r"(?:[.．]\s+(?=[.．]{3})|[?!？！]{1,2}\s+)", match.group())
            if stop and gap and gap[-1].isalnum():
                separate = _REPLY_PAUSE.match(text, match.start() + stop.end())
                if separate:
                    boundary = True
                    match = separate
                    sign = match.start()
            groups = _get_pause_groups(match, windows.get(offset, ()), tails.get(offset), heads.get(offset))
            # A retained pair bounds this mark even inside a worded row.
            # The ordinary scanner leaves a trailing dash for the next turn.
            if gap.rstrip().endswith("‘") and (dash := _SINGLE_PAUSE_DASH.match(text, match.end())):
                groups[-1] += dash[1]
            lead = text[sign:match.start("dots")]
            if marks[offset] and marks[offset][-1].run == number:
                marks[offset][-1] = marks[offset][-1]._replace(after=lead)
            for group in groups:
                marks[offset].append(_PauseMark(index, group, boundary, lead, run=number))
                boundary, lead = False, ""
            pos, sign = match.end(), match.end("dots")
        if marks[offset] and marks[offset][-1].run == number:
            marks[offset][-1] = marks[offset][-1]._replace(after=text[sign:run.end()])
    def match_sequence(words, seq, *, skip_optional=False):
        split, rest = deque(), deque(seq)
        seen = _has_reply_ellipses(seq)
        needed = max((i + 1 for i, (_, _, own) in enumerate(seq) if own or seen and own is not False), default=0)
        read = len(seq)
        for index, raw in runs[words]:
            literal, pos = " ".join(unicodedata.normalize("NFKC", raw).split()), 0
            joined_inner_gap = False
            if skip_optional and len(rest) == len(seq) and offsets[index] == words:
                while rest and rest[0][2] is False and rest[0][0] != " ":
                    rest.popleft()
                    if rest and rest[0][0] == " ":
                        rest.popleft()
            while rest and pos < len(literal):
                piece, body, mine = rest[0]
                if literal[pos] == " ":
                    # A reply may add a space. It must keep the source's.
                    pos += 1
                    if piece == " ":
                        rest.popleft()
                    continue
                if piece == " " and joined_inner_gap and not literal.strip(".⋯ "):
                    # The reply kept the spacing inside a complete turn.
                    # It can join the next turn to that turn in this row.
                    rest.popleft()
                    joined_inner_gap = False
                    continue
                if piece == " ":
                    break
                # A pause may also keep its own inner space (`— …`, #3320).
                forms = {piece, " ".join(unicodedata.normalize("NFKC", body).split())} if mine is not False and body else {piece}
                spelled = "(?:" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True))) + ")"
                own = re.compile(spelled).match(literal, pos)
                # A single-curly pause or a marked SYSTEM pause may keep both of
                # its own source delimiters, never just one of them (#4777).
                opener, closer = mine if isinstance(mine, tuple) else (None, None)
                is_single = opener == "‘"
                is_system_kept = (opener is not None and model_system
                                  and index < len(rows) and is_model_system_row(rows[index], True))
                kept = ((is_single or is_system_kept) and closer is not None
                        and re.compile(re.escape(opener) + " ?" + spelled + " ?" + re.escape(closer)).match(literal, pos))
                if is_single and not kept and (
                        literal[pos] == "‘" or own
                        and literal[own.end():].lstrip(" ").startswith("’")
                        and not (len(rest) > 1 and rest[1][0] == "’")):
                    partial.setdefault(words, index)
                    return None, None, False
                if not (kept or own):
                    if skip_optional and pos == 0 and mine is False:
                        rest.popleft()
                        if rest and rest[0][0] == " ":
                            rest.popleft()
                        continue
                    break
                rest.popleft()
                joined_inner_gap = (body is not None and " " in literal[pos:(kept or own).end()]
                                    and all(_REPLY_ELLIPSIS.fullmatch(part) for part in body.split()))
                pos = (kept or own).end()
                if body:
                    split.append(_PauseMark(index, body, False))
            if pos != len(literal):
                # Only a source mark after the quoted turns can own a changed one.
                read -= len(rest)
                complete = needed < len(seq) and read >= needed
                break
            if rest and rest[0][0] == " ":
                # A row boundary also separates the two members.
                rest.popleft()
        else:
            complete = len(seq) - len(rest) >= needed
        early_at = None
        if complete and rest and needed:
            last = seq[needed - 1][0]
            if any(body and text.startswith(last[-size:])
                   for text, body, _ in rest for size in range(1, len(last) + 1)):
                complete = False
            else:
                early_at = read
        return split, early_at, complete

    for words, pieces in sequences.items():
        # Match the exact ordered source sequence first. Read each row's
        # literal marks at this word position, not its runs, so a dash or
        # stop at a run edge keeps its place. A row holds whole pieces.
        # Marks after the last quoted turn's own belong to the next quote, and
        # the ordinary gate alone judges them (R40). An unmatched ellipsis
        # that could continue the pause's spelling keeps the full comparison.
        # The pattern for an ellipsis in a reply does not see `。。`. Beside
        # such a turn, only the required pauses have to match.
        split, early_at, complete = match_sequence(words, pieces, skip_optional=False)
        if not complete and words not in partial and any(own is False and txt != " " for txt, _, own in pieces):
            split, early_at, complete = match_sequence(words, pieces, skip_optional=True)
        if complete and early_at is not None:
            early[words] = early_at
        if complete and split:
            marks[words] = split
    for words, joins in adjacent.items():
        original = [body for body in (tails.get(words), *windows[words], heads.get(words)) if body]
        if len(original) != joins + 1 or len(marks[words]) >= len(original):
            continue
        # Removing adjacent delimiters may join any consecutive turns.
        # Consume the entire sequence once. A row boundary cannot cut a
        # source run, and a shorter spelling cannot prove a merged turn.
        split = deque()
        for index, mark, boundary, *_ in marks[words]:
            pos = 0
            while len(split) < len(original) and mark.startswith(original[len(split)], pos):
                body = original[len(split)]
                split.append(_PauseMark(index, body, boundary))
                pos += len(body)
                boundary = False
            if pos != len(mark):
                break
        else:
            if len(split) == len(original):
                marks[words] = split
    return offsets, marks, early, partial


def _get_pause_word_roles(regions, *, separate_labels=False):
    """Index source word roles and the marks attached to worded speech."""
    roles = []
    heads, tails = {}, {}
    parts = [part for r in regions for part in (r.get("source_label") or "", r["text"])]
    sizes = iter(_get_pause_word_counts(parts))
    edges = []
    gaps = []
    for region in regions:
        roles.extend(["NARRATOR" if separate_labels else None] * next(sizes))
        start = len(roles)
        text = region["text"]
        roles.extend([region["type"]] * next(sizes))
        if region["type"] == "SPOKEN" and len(roles) > start:
            marks = list(_REPLY_PAUSE.finditer(text))
            if marks:
                gaps.extend((text[:marks[0].start()], text[marks[-1].end():]))
                edges.extend(((heads, start, marks[0]), (tails, len(roles), marks[-1])))
    for (side, offset, mark), count in zip(edges, _get_pause_word_counts(gaps) if gaps else (), strict=True):
        if not count:
            side[offset] = mark.group()
    return roles, heads, tails


def _get_quoted_mark_turns(source, regions, leading_end):
    """-> {position: (start, text)} for the characters of each quoted turn without words, also outside the pause list."""
    turns, at = {}, 0
    for region in regions:
        text = region["text"]
        start, found = source.find(text, at), ()
        if region["type"] == "NARRATOR" and start >= 0:
            # The analysis reads single quotes as narration.
            found = [(start + mark.start(), mark[0]) for mark in _SINGLE_QUOTED_MARKS.finditer(text)]
        elif (region["type"] == "SPOKEN" and text and not any(map(str.isalnum, text))
              and not 0 <= start < leading_end):
            # A leading cut half has no opening delimiter in this chunk.
            # Searching past it can claim the narrator's dots.
            # The closing mark of one turn and the opening mark of the next one enclose the narrator's dots.
            quoted = next((match for match in re.compile(
                rf"{_ANY_DELIMITER}\s*({re.escape(text)})\s*(?={_ANY_DELIMITER})").finditer(source, at)
                if match[0][0] not in _PAIRED_CLOSERS
                or match[0][0] in _SYSTEM_DOUBLE_CLOSER_OPENERS.get(source[match.end()], ())), None)
            start = quoted.start(1) if quoted else -1
            found = [(start, text)] if quoted else ()
        for first, body in found:
            turns.update(dict.fromkeys(range(first, first + len(body)), (first, body)))
        if start >= 0:
            at = start + len(text)
    return turns


# Read the literal pair, including signs the reply scanner may leave outside the ellipsis.
# Stop at the next delimiter if the following turn has no words.
_MASKED_PAUSE_HEAD = lazy_compile(
    rf"\s*(?P<left>{_ANY_DELIMITER})(?P<body>[\s.．…⋯‥\u2024・･。｡?!？！—–―-]+)(?P<right>{_ANY_DELIMITER})"
    rf"\s*(?P<next>{_ANY_DELIMITER})(?P<lead>(?:(?!{_ANY_DELIMITER})[^\w])*)[^\W_]")
_LEADING_MARKS = lazy_compile(r"[^\w]*")


def _get_pause_windows(source, required, pos, heads, turns):
    """Group ordered source marks by word offset. None denotes an optional mark.

    Also return the exact ordered source sequence at each offset.
    """
    windows = defaultdict(list)
    adjacent = Counter()
    spans = defaultdict(list)
    gaps = []
    first = pos
    for start, end in required:
        for match in _REPLY_ELLIPSIS.finditer(source, pos, start):
            gaps.append((source[pos:match.start()], None))
            pos = match.end()
        gaps.append((source[pos:max(0, start)], (start, end)))
        pos = end + 1
    words = index = 0
    for (_, span), count in zip(gaps, _get_pause_word_counts([gap for gap, _ in gaps]), strict=True):
        words += count
        if span is None:
            windows[words].append(None)
            continue
        start, end = span
        if start > 0 and source[start - 1] in _PAIRED_CLOSERS:
            adjacent[words] += 1
        # Count the far boundary too when the next turn starts with a
        # word-attached mark. Consecutive pauses count their join once.
        if (words in heads and end + 1 < len(source) and source[end + 1] in QUOTE_MARKS
                and (index + 1 == len(required) or required[index + 1][0] != end + 1)):
            adjacent[words] += 1
        body = source[start + 1:end]
        spans[words].append((start, end))
        windows[words].append(body)
        index += 1
    sequences = {}
    for words, found in spans.items():
        sequences[words] = _get_pause_sequence(source, found, turns, first)
    return windows, adjacent, {words: pieces for words, pieces in sequences.items() if pieces}, spans


def _get_pause_sequence(source, spans, turns, first=0):
    """Label every source character at one word offset, in order.

    The sequence runs from the last word before the first pause to the first
    word after the last one. Quote delimiters are dropped and a space is
    kept as " ". Each piece is (compact marks, its mark or None, and the
    opening delimiter of the pause it belongs to, None for another quoted
    turn (``turns``), "" if that turn has single quotes, or False for any
    other piece). A consumed cut half before ``first`` is not part of it (R45).
    """
    lo, hi = max(0, spans[0][0]), min(len(source), spans[-1][1] + 1)
    while lo > first and not source[lo - 1].isalnum():
        lo -= 1
    while hi < len(source) and not source[hi].isalnum():
        hi += 1
    delimiters = {pos for span in spans for pos in span}
    own = {start: end for start, end in spans}
    # Only a pair with both delimiters in this chunk can be half kept. The
    # cut check owns a trailing cut half, including its spelling (R48).
    cut = {start for start, end in spans if end >= len(source)}
    owners = {}
    for start, end in spans:
        owners.update(dict.fromkeys(range(start + 1, end), (start, source[start + 1:end])))
    # Any other ellipsis here is in a quoted turn outside the pause list, or
    # it is the worded turn's own mark or an optional narration mark.
    for match in _REPLY_ELLIPSIS.finditer(source, lo, hi):
        if not any(pos in owners for pos in range(*match.span())):
            start, body = turns.get(match.start(), (match.start(), match.group()))
            owners.update(dict.fromkeys(range(start, start + len(body)), (start, body)))
    pieces, last = [], None
    for pos in range(lo, hi):
        char, owner = source[pos], owners.get(pos)
        if owner:
            # One piece per mark, so a row boundary cannot cut it.
            if owner == last:
                pieces[-1] = (pieces[-1][0] + char, owner[1], owner)
            else:
                pieces.append((char, owner[1], owner))
        elif char.isspace():
            if pieces and pieces[-1][0] != " ":
                pieces.append((" ", None, None))
        elif char not in _QUOTE_DELIMITERS and pos not in delimiters:
            pieces.append((char, None, None))
        last = owner
    while pieces and pieces[-1][0] == " ":
        pieces.pop()

    def get_opener(owner):
        if owner and owner[0] in own:
            return owner[0] < 0 or owner[0] in cut or (source[owner[0]], source[own[owner[0]]])
        if not owner or owner[0] not in turns:
            return False
        return "" if source.endswith("‘", 0, owner[0]) else None

    return [(_get_compact_marks(text) or text, name, get_opener(owner)) for text, name, owner in pieces]


def _get_pause_signs(text):
    """Fold a run of marks to its ellipses, dashes, question marks and exclamation marks, in order."""
    folded = _REPLY_ELLIPSIS.sub("…", unicodedata.normalize("NFKC", text))
    return "".join("—" if char in "—–―-" else char for char in folded if char in "…?!—–―-")


def _get_owned_sign_count(signs, own):
    """-> how many of the `signs` behind an ellipsis or a word the source has there (`own`), in this order."""
    rest = iter(own)
    return next((index for index, sign in enumerate(signs) if sign not in rest), len(signs))


def _get_divided_signs(text, owned, *, shared=True):
    """-> the signs behind an ellipsis or a word that its turn keeps, and those that the next turn gets.

    Two turns in one row can share the signs between them. The first one keeps a sign that is written against it and
    spaced from the second, and those that it has in the source (`owned`). A quotation mark in the row divides them.
    """
    if delimiter := re.search(_ANY_DELIMITER, text):
        return _get_pause_signs(text[:delimiter.start()]), _get_pause_signs(text[delimiter.end():])
    signs = _get_pause_signs(text)
    if not shared:
        return signs, ""
    written = re.match(r"\S+(?=\s)", text)
    kept = max(len(_get_pause_signs(written[0])) if written else 0, _get_owned_sign_count(signs, owned))
    return signs[:kept], signs[kept:]


def _get_pause_turn_signs(marks, turns, words, offsets, spoken_signs):
    """-> each reply mark with the signs that it gives its turn, in the spelling of `_get_pause_signs`."""
    found = []
    carried, run = "", None
    for number, (mark, turn) in enumerate(zip(marks, turns, strict=True)):
        if mark.run is None:
            # The exact source sequence placed this mark, so its text has all its signs.
            found.append(_get_pause_signs(mark.text))
            continue
        lead = _get_pause_signs(mark.lead)
        if mark.run == run:
            lead = carried
        elif offsets[mark.row] < words:
            lead = _get_divided_signs(mark.lead, spoken_signs)[1]
        after, carried = _get_divided_signs(
            mark.after, turn.partition("…")[2], shared=offsets[mark.row + 1] > words
            or number + 1 < len(marks) and marks[number + 1].run == mark.run)
        run = mark.run
        found.append(f"{lead}…{after}")
    return found


def _get_pause_dots(text):
    match = _REPLY_ELLIPSIS.search(text)
    assert match is not None  # The pause scanner already found an ellipsis.
    return match[0]


def _get_pause_dot_length(text):
    """-> how many dots the first ellipsis in `text` prints. `…` and `...` have the same length."""
    return len(_get_pause_dots(_get_compact_marks(text).replace("⋯", "...")))


def _get_joined_turn_owners(quoted, marks):
    """-> for each reply mark, whether it prints a required pause, or None if the marks do not print every quoted turn.

    A row can join two turns without a space (`………???` for `……` and `…???`), so one mark can print both.
    """
    printed, run = "", None
    for mark in marks:
        printed += (mark.lead if mark.run != run else "") + _get_pause_dots(mark.text) + mark.after
        run = mark.run
    whole, printed = (re.sub(_ANY_DELIMITER, "", _get_compact_marks(text))
                      for text in ("".join(text for text, _ in quoted), printed))
    if whole not in printed:
        return None
    turns, owners = deque(quoted), []
    for mark in marks:
        size, own = _get_pause_dot_length(mark.text), False
        while turns and size > 0:
            text, label = turns.popleft()
            size, own = size - _get_pause_dot_length(text), own or bool(label)
        owners.append(own)
    return owners


def _get_pause_comparison_items(quoted, before, marks, words, offsets, *, respell_short_leaders=False):
    """-> list of (old_signs, new_signs, source_size, printed_size, mark) for ordered quoted pauses."""
    turns = [_get_pause_signs(text) for text in quoted]
    found = _get_pause_turn_signs(marks, turns, words, offsets, _get_pause_signs(before))
    sizes = [(_get_pause_dot_length(text), _get_pause_dot_length(mark.text))
             for text, mark in zip(quoted, marks, strict=True)]
    if respell_short_leaders:
        sizes = [(printed if printed == 3 and _get_pause_dots(text) == "\u2024\u2024" else size, printed)
                 for text, (size, printed) in zip(quoted, sizes, strict=True)]
    return [(old, new, size, printed, mark)
            for old, new, (size, printed), mark in zip(turns, found, sizes, marks, strict=True)]


def _get_cross_window_misplaced_row(items):
    """-> the row of the first pause whose sign, sign order, or dot length moved across words (#4777), or None."""
    dropped = [Counter(old) - Counter(new) for old, new, *_ in items]
    lost = sum(dropped, Counter())
    reordered = [not Counter(new) - Counter(old) and _get_owned_sign_count(new, old) < len(new)
                 for old, new, *_ in items]
    replaced = {old for (old, *_), is_reordered in zip(items, reordered, strict=True) if is_reordered}
    lost_sizes = {size for _, _, size, printed, _ in items if printed != size}
    for number, (old, new, size, printed, mark) in enumerate(items):
        added = Counter(new) - Counter(old)
        if (added & lost or reordered[number] and new in replaced
                or printed != size and printed in lost_sizes):
            return mark.row
    return None


def _get_misplaced_pause_row(quoted, before, marks, words, offsets, *, respell_short_leaders=False, items=None):
    """-> the row of the first pause with a sign that another pause lost, or None (#3359).

    Several pauses at one word position have no words to tell them apart, and a turn without a question or exclamation
    mark agrees with any reply mark. So compare the whole ordered sequence. A reply can drop a sign or add one, as it
    can beside words, but it cannot move one to another turn. In the same way it can print an ellipsis longer or
    shorter, but it cannot give a turn the length that another turn lost (`…` and `……`). A mark with two changes that
    equals another turn (`…??!` for `…!`, or `…!` for `……`) is that turn printed twice. The walk compares `?` with `!`
    in the required pauses only, so this check does it for every turn. `quoted` has the text of each quoted turn,
    `marks` has its reply mark, and `before` is the source text before these turns.
    """
    if items is None:
        items = _get_pause_comparison_items(
            quoted, before, marks, words, offsets, respell_short_leaders=respell_short_leaders)
    turns = [old for old, *_ in items]
    found = [new for _, new, *_ in items]
    sizes = [(size, printed) for _, _, size, printed, _ in items]
    marks = [mark for *_, mark in items]
    dropped = [Counter(old) - Counter(new) for old, new in zip(turns, found, strict=True)]
    lost = sum(dropped, Counter())
    # `?…` and `…?` have the same signs, so also compare the order in the turns that got no sign.
    reordered = [not Counter(new) - Counter(old) and _get_owned_sign_count(new, old) < len(new)
                 for old, new in zip(turns, found, strict=True)]
    replaced = set(itertools.compress(turns, reordered))
    lost_sizes = {size for size, printed in sizes if printed != size}
    whole = {(old, size) for old, (size, _) in zip(turns, sizes, strict=True)}
    intact = {(mark.row, old, size) for mark, old, new, (size, printed) in zip(marks, turns, found, sizes, strict=True)
              if old == new and size == printed}
    for number, (old, new, (size, printed)) in enumerate(zip(turns, found, sizes, strict=True)):
        added = Counter(new) - Counter(old)
        changes = added.total() + bool(dropped[number]) + reordered[number] + (printed != size)
        duplicate = (not dropped[number]["…"] and dropped[number].total() > 1
                     and (marks[number].row, new, printed) in intact)
        signs, other = (set(text) & {"?", "!"} for text in (old, new))
        if (duplicate or added & lost or reordered[number] and new in replaced or printed != size and printed in lost_sizes
                or changes > 1 and (new, printed) in whole or signs and other and signs.isdisjoint(other)):
            return marks[number].row
    return None


def _get_moved_stop_row(source, texts, label_words, pauses):
    """-> the row beside a pause that has the final stop of the words before the pause, or None (#3375).

    A reply can drop the stop. In a row of its own, or in the row of the pause, it belongs to another turn.
    """
    places, floor = [], 0
    for start, end, _ in pauses:
        pos = start
        while pos > floor and not source[pos - 1].isalnum():
            pos -= 1
        if pos > floor and (stop := _FINAL_STOP.match(source, pos, start)):
            places.append((pos, stop, source[start + 1:end]))
        floor = max(floor, end + 1)
    if not places:
        return None
    starts = [0, *(pos for pos, _, _ in places)]
    positions = itertools.accumulate(_get_pause_word_counts([source[a:b] for a, b in itertools.pairwise(starts)]))
    ends = list(itertools.accumulate(map(operator.add, _get_pause_word_counts(texts), label_words)))
    for words, (_, stop, half) in zip(positions, places, strict=True):
        row = bisect.bisect_left(ends, words)
        if row == len(ends) or ends[row] != words:
            continue  # The row goes on behind the pause.
        # A chunk edge can cut an ellipsis. Count its dots one by one.
        dots = _get_compact_marks(re.sub(_ELLIPSIS_GLYPHS, "...", half)).strip("?!—–―-")
        marks = _SINGLE_DOT_MARKS if len(dots) in (1, 2) else _SINGLE_MARKS
        missing = (_get_mark_counts(stop["attached"] or stop["spaced"], marks)
                   - _get_mark_counts(_get_edge_marks(texts[row], last=True), marks))
        if not missing:
            continue
        behind = _get_edge_marks(source[stop.end():])
        allowed = _get_mark_counts(behind, marks)
        allowed["…"] += sum(not _get_mark_counts(run[0], marks)["…"] for run in _TWO_DOT_TURN.finditer(behind))
        held = Counter()
        for index in range(row + 1, len(texts)):
            held += _get_mark_counts(_get_edge_marks(texts[index]), marks)
            if (held - allowed) & missing:
                return index
            if ends[index] != words:
                break
    return None


def _get_ellipsis_count(text):
    """-> the number of ellipses in `text`. Unlike `_REPLY_ELLIPSIS`, it counts `... ...` as two."""
    return _get_mark_counts(text, _SINGLE_MARKS)["…"]


def _get_mark_counts(text, marks):
    """-> how often `text` has each mark that `marks` finds."""
    return Counter("…" if mark["dots"] else unicodedata.normalize("NFKC", mark[0]) for mark in marks.finditer(text))


def _get_edge_marks(text, *, last=False):
    """-> the text before the first letter or number, or behind the last one."""
    if last:
        end = next((pos for pos in range(len(text), 0, -1) if text[pos - 1].isalnum()), 0)
        return text[end:]
    return text[:next((pos for pos, char in enumerate(text) if char.isalnum()), len(text))]


def _is_stray_closer(source, at):
    """Return whether a closing mark has no opening mark before it and opens nothing itself."""
    openers = _STRAY_CLOSERS.get(source[at])
    if not openers or _WORD_OPENER.match(source, at):
        return False
    if source[at] == "’":  # An apostrophe (`the guards’ gate`) closes nothing.
        closed = max((match.start() for match in re.finditer(r"(?<!\w)’(?!\w)", source[:at])), default=-1)
    else:
        closed = source.rfind(source[at], 0, at)
    return max(source.rfind(opener, 0, at) for opener in openers) <= closed


def _get_placed_system_marks(source, entries, analysis, *, exact=False):
    """-> the offsets of the source marks that no word can place, and the (number, row) pairs left without them.

    That is each spoken or SYSTEM row that is a whole quotation without words (#3357), and a stray closing mark behind
    the last word of a SYSTEM row (#3248).
    """
    texts, label_words = _get_pause_row_texts(entries, analysis.regions or ())
    scan, starts, ends = _get_folded_word_offsets(source)
    pieces = [(match.group(), starts[match.start()], ends[match.end() - 1], len(tokens(match.group())))
              for match in _AUTO_WORDS.finditer(scan)]
    pairs = {left: right for left, right, _ in analysis.outer_quote_pairs}
    for left, right in _iter_single_pauses(source):
        if left not in pairs and not any(a <= left <= b for a, b in pairs.items()):
            pairs[left] = right
    closed = deque((left, right + 1) for left, right in sorted(pairs.items()))
    word_starts = [len(source)] * (len(pieces) + 1)
    for index in range(len(pieces) - 1, -1, -1):
        word_starts[index] = pieces[index][1] if pieces[index][3] else word_starts[index + 1]
    taken, kept = set(), []
    cursor = 0
    for number, (row, text, label) in enumerate(zip(entries, texts, label_words, strict=True), 1):
        words = len(tokens(text))
        count = label + words
        while cursor < len(pieces) and count > 0:
            count -= pieces[cursor][3]
            cursor += 1
        at = pieces[cursor - 1][2] if cursor else 0
        while closed and closed[0][0] < at:
            closed.popleft()
        # A row can hold several pauses. It has the next quotations up to the number of ellipses behind its last word
        # that are not that word's own. A row without words has at least one quotation.
        held, dots = [], _get_ellipsis_count(_get_edge_marks(text, last=True))
        if words and closed and closed[0][0] < word_starts[cursor]:
            dots -= _get_ellipsis_count(source[at:closed[0][0]])
        while closed and closed[0][0] < word_starts[cursor] and (dots > 0 or not words and not held):
            held.append(closed.popleft())
            dots -= _get_ellipsis_count(source[slice(*held[-1])])
        is_system = is_model_system_row(row, True)
        if not words:
            own = _get_system_pieces(text)
            allow_outer = (
                not exact
                or is_system
                or row.get("type") != "SPOKEN"
                or (len(held) == 1 and source[held[0][0]] == "‘")
            )
            holds = held and (
                (allow_outer and own == _get_system_pieces(source[held[0][0]:held[-1][1]]))
                or any(own == _get_system_pieces(" ".join(
                    source[start + inner:end - inner] for start, end in held))
                    for inner in ((0, 1) if allow_outer else (1,)))
            )
            if exact and holds and len(held) > 1 and not is_system:
                has_gap = any(any(c.isspace() for c in source[a[1]:b[0]]) for a, b in itertools.pairwise(held))
                if has_gap:
                    spaced = " ".join(source[start + 1:end - 1].strip() for start, end in held)
                    folded_text = re.sub(r"\s+", " ", _fold_segment_text(text).strip())
                    if folded_text != re.sub(r"\s+", " ", _fold_segment_text(spaced).strip()):
                        holds = False
            if not is_system and row.get("type") != "SPOKEN":
                if holds:
                    return set(), []  # Narration holds a quotation, so the refusal stands.
                closed.extendleft(reversed(held))
                if exact and text.strip():
                    quoted_gap = {
                        i for start, end in closed if start < word_starts[cursor] for i in range(start, end)
                    }
                    unquoted_gap = "".join(
                        " " if i in taken or i in quoted_gap else source[i] for i in range(at, word_starts[cursor])
                    )
                    if re.sub(r"\s+", " ", text.strip()) not in re.sub(r"\s+", " ", unquoted_gap):
                        return set(), []
            elif holds:
                taken.update(*(range(start, end) for start, end in held))
                continue
            elif is_system and held and own:
                gap_pieces = _get_system_pieces(source[at:held[0][0]])
                if len(own) <= len(gap_pieces) and all(
                        left[0] == right[0] for left, right in zip(gap_pieces[-len(own):], own, strict=True)):
                    closed.extendleft(reversed(held))
            elif row.get("type") == "SPOKEN" and at == 0 and own and (
                    closers := [pos for pos in analysis.outer_quote_closers
                                if 0 < pos < (held[0][0] if held else word_starts[cursor])]) and (
                    own == _get_system_pieces(source[:closers[0]])):
                closed.extendleft(reversed(held))
            elif exact and row.get("type") == "SPOKEN":
                return set(), []
        if exact or not words or not is_system:
            kept.append((number, row))
            continue
        scanned, places, _ = _get_folded_word_offsets(text)
        last = _get_edge_marks(scanned, last=True)
        strays = set()
        # A row that keeps its opening mark can have the message's own pair.
        if re.search(_ANY_DELIMITER, _get_edge_marks(scanned)):
            last = ""
        for mark, piece in zip(_AUTO_WORDS.finditer(scanned, len(scanned) - len(last)), pieces[cursor:], strict=False):
            at = piece[1]
            if mark.group() != piece[0] or scanned[mark.start() - 1].isspace() != source[at - 1].isspace():
                break
            if at not in pairs and _is_stray_closer(source, at):
                strays.add(places[mark.start()])
                taken.add(at)
        kept.append((number, {**row, "text": _get_system_masked_source(text, strays)} if strays else row))
    return taken, kept


def _get_silent_turns(source, analysis):
    """-> the (left mark, right mark) places of each quotation without words, in order. -1 is the edge of a cut half."""
    pairs = [(left, right) for left, right, *_ in analysis.outer_quote_pairs]
    closers = {right for _, right in pairs}
    pairs += [(-1, right) for right in analysis.outer_quote_closers[:1] if right not in closers]
    return sorted((left, right) for left, right in pairs
                  if (body := source[left + 1:right].strip()) and not tokens(body))


def _get_spelled_signs(text):
    """-> each dot, dash, question mark and exclamation mark of `text`, in order. `…` has three dots."""
    text = unicodedata.normalize("NFKC", text.replace("⋯", "...")).translate(_SPELLED_SIGNS)
    return "".join(char for char in text if char in ".?!—")


def _is_silent_turn_lost(source, entries, analysis):
    """-> whether the speech of a SYSTEM reply lost a turn such as `“!”`, or the wordless end of a turn that a cut divides.

    The words of the reply cannot show it, and the pause checks read only turns with an ellipsis. At each word position,
    a reply has a row for each turn, or it joins turns in one row and prints the dots of each one. A turn without an
    ellipsis has only its signs, so beside one, the row prints all the signs in order.
    """
    # A mask can hide the marks between two turns, so read their own pairs.
    silent = _get_silent_turns(source, (analysis.unmasked_analysis or analysis))
    places = defaultdict(list)
    cuts = [0, *(max(0, left) for left, _ in silent)]
    counts = _get_pause_word_counts([source[a:b] for a, b in itertools.pairwise(cuts)])
    for words, turn in zip(itertools.accumulate(counts), silent, strict=True):
        places[words].append(turn)
    texts, label_words = _get_pause_row_texts(entries, analysis.regions or ())
    rows, printed, pos = Counter(), defaultdict(str), 0
    for row, text, count in zip(entries, texts, map(operator.add, _get_pause_word_counts(texts), label_words), strict=True):
        start, pos = pos, pos + count
        if row.get("type") != "SPOKEN" and not is_model_system_row(row, True):
            # The narrator can have a turn in single quotes.
            single = [source[left + 1:right] for left, right in places.get(pos, ()) if left >= 0 and source[left] == "‘"]
            if _get_spelled_signs(text) not in map(_get_spelled_signs, single):
                continue
        if not count:
            rows[pos] += 1
            printed[pos] += _get_spelled_signs(text)
        else:
            # A row with words can also hold the turns beside them, behind the signs of its own words.
            for words, last in ((start, False), (pos, True)):
                if words in places:
                    beside = source[:places[words][0][0]] if last else source[places[words][-1][1]:]
                    own = len(_get_spelled_signs(_get_edge_marks(beside, last=last)))
                    signs = _get_spelled_signs(_get_edge_marks(text, last=last))
                    printed[words] += signs[own:] if last else signs[:max(0, len(signs) - own)]
    for words, turns in places.items():
        signs = [_get_spelled_signs(source[left + 1:right]) for left, right in turns]
        bare = any(not _REPLY_ELLIPSIS.search(source, left, right) for left, right in turns)
        others = "".join(signs).replace(".", "")
        # A reply can print an ellipsis shorter or drop a sign beside it. It still needs dots for each ellipsis.
        if rows[words] < len(turns) and (printed[words].count(".") < sum(min(3, turn.count(".")) for turn in signs)
                                         or bare and _get_owned_sign_count(others, printed[words]) < len(others)):
            return True
    return False


def _get_system_text_mismatch(source, source_tokens, entries, analysis, *, exact=False):
    """-> the number of the first row that breaks the text check of a SYSTEM reply, or None.

    `_get_model_system_mismatch` finds a row by its words, and gives the marks behind them to the row before. When it
    refuses a reply, take out the marks that a row holds in their source order, and check the rest. With `exact=True`,
    every wordless row in `entries` must match its exact source turn and no silent turn may be lost.
    """
    mismatch = _get_model_system_mismatch(source, source_tokens, entries, analysis)
    if mismatch is None or not all(isinstance(row, dict) and isinstance(row.get("text"), str) for row in entries):
        return mismatch
    taken, kept = _get_placed_system_marks(source, entries, analysis, exact=exact)
    if not taken:
        return mismatch
    if _is_silent_turn_lost(source, entries, analysis):
        unmasked = analysis.unmasked_analysis or analysis
        # `_validate_typed_segment_quality` runs the pause check next. If that finds the lost turn, it names a better row.
        if exact or _get_hidden_pause_mismatch(source, entries, unmasked) is None:
            return mismatch
    masked = _get_system_masked_source((analysis.system_masked_source or source), taken)
    rest = _get_model_system_mismatch(
        _get_system_masked_source(source, taken), source_tokens, [row for _, row in kept],
        replace(analysis, system_masked_source=masked))
    if rest is None:
        return None
    # When every row is out, the second check has no row to name.
    return kept[rest - 1][0] if kept else mismatch


def _get_source_label_mismatch(rows, regions, *, model_system=False):
    """Return (mismatch_index, normalized_rows) for rows carrying `source_label` (#3367).

    Accepts a `source_label` only when the source `regions` carry a matching
    printed label at the same word offset (or as a continuation of an already
    matched labeled SYSTEM region). Returns `(None, rows)` when valid.
    """
    if not any(isinstance(row, dict) and row.get("source_label") for row in rows):
        return None, rows
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return index, rows

    from three_pass_generate import get_deterministic_named_entry
    from utils import is_nonverbal_text

    region_counts = _get_pause_word_counts([region["text"] for region in regions])
    labels_by_offset = {}
    offset = 0
    for region, count in zip(regions, region_counts, strict=True):
        if region.get("source_label"):
            labels_by_offset.setdefault(offset, []).append((offset + count, region))
        offset += count

    row_counts = _get_pause_word_counts([row["text"] for row in rows])
    normalized = list(rows)
    active_region = None
    row_offset = 0
    for index, (row, count) in enumerate(zip(rows, row_counts, strict=True)):
        label = row.get("source_label")
        if label:
            if not isinstance(label, str):
                return index, rows
            bucket = labels_by_offset.get(row_offset)
            if bucket:
                pick = 0
                if count == 0 and len(bucket) > 1:
                    for bi, (_, cand) in enumerate(bucket):
                        if cand["text"] == row["text"]:
                            pick = bi
                            break
                reg_end, region = bucket.pop(pick)
                active_region = (reg_end, region)
            elif (active_region is not None and is_model_system_row(row, model_system)
                  and row_offset < active_region[0]):
                region = active_region[1]
            else:
                return index, rows
            printed = region["source_label"]
            if label != printed:
                # The two can encode one letter in two ways, as `é` or as `e` and a combining mark (#3246).
                cue, printed_cue = (unicodedata.normalize("NFC", part) for part in (label, printed))
                if not cue.replace(":", "").replace("：", "").strip():
                    return index, rows
                # Compare both cues on the same printed speech. Nonverbal
                # attribution ignores the cue, so it cannot prove a match.
                text = region["text"]
                if cue != printed_cue and (
                        is_nonverbal_text(text)
                        or get_deterministic_named_entry(dict(text=text, source_label=cue))
                        != get_deterministic_named_entry(dict(text=text, source_label=printed_cue))):
                    return index, rows
                # Count the printed words without rewriting the saved row.
                normalized[index] = dict(row, source_label=printed)
        else:
            active_region = None
        row_offset += count
    return None, normalized


def _get_pause_mismatch(source, rows, pauses, model_system, regions, *, word_regions=None, raw_source=None):
    """-> the index of the first row that breaks the order of the pauses, or None.

    In a reply, `。。` and `・・` are no ellipsis, so the marks of a quoted turn that prints one can fit another turn.
    Such a source gets a second reading, and both have to pass.
    """
    mismatch = _get_printed_pause_mismatch(source, rows, pauses, model_system, regions, word_regions=word_regions,
                                           raw_source=raw_source)
    if mismatch is None and (any(_TWO_DOT_PAUSE.search(source, start + 1, end) for start, end, _ in pauses) or any(
            _TWO_DOT_PAUSE.search(head) and not any(map(str.isalnum, head))
            for region in regions if region["type"] == "SPOKEN"
            for head in (region["text"], *(re.split(_ANY_DELIMITER, region["text"], maxsplit=1)[:1]
                                           if model_system else ())))):
        # The first reading compared the roles of `word_regions`.
        return _get_dot_leader_mismatch(source, rows, pauses, model_system, regions, raw_source=raw_source)
    return mismatch


def _get_dot_leader_mismatch(source, rows, pauses, model_system, regions, *, raw_source=None):
    """-> `_get_printed_pause_mismatch` with two-dot runs printed as ellipses.

    One dot leaders keep the length of each run and the offsets of `pauses`, and `・・・` stays as long as `…`.
    Full stops would join the one that ends the sentence before them.
    """
    def with_leaders(text):
        return _DOT_LEADER_RUN.sub(lambda run: "\u2024" * len(run[0]), text) if isinstance(text, str) else text

    respell = _TWO_DOT_PAUSE.search(source) and not any(
        _TWO_DOT_PAUSE.search(text) for row in rows
        if isinstance(row, dict) and isinstance(text := row.get("text"), str))
    rows, regions = ([{**part, "text": with_leaders(part.get("text"))} for part in parts] for parts in (rows, regions))
    return _get_printed_pause_mismatch(with_leaders(source), rows, pauses, model_system, regions,
                                       respell_short_leaders=bool(respell),
                                       raw_source=with_leaders(raw_source) if raw_source else None)


def _get_printed_pause_mismatch(source, rows, pauses, model_system, regions, *, word_regions=None,
                                respell_short_leaders=False, raw_source=None):
    """Consume each reply mark once, in source order at its word position.

    With `word_regions` (`_get_cut_word_regions`), also compare the role of each row that holds words.
    """
    def folded(text):
        compact = "".join(_fold_segment_text(text).split())
        return _REPLY_ELLIPSIS.sub("…", unicodedata.normalize("NFKC", compact))

    def spoken(row):
        return row.get("type") == "SPOKEN" or is_model_system_row(row, model_system)

    def punctuation(text):
        return set(unicodedata.normalize("NFKC", text)) & {"?", "!"}

    cut = pauses[0][0] < 0 or pauses[-1][1] == len(source)
    if cut:
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                return index
    label_mismatch, rows = _get_source_label_mismatch(rows, regions, model_system=model_system)
    if label_mismatch is not None:
        return label_mismatch
    texts, label_words = _get_pause_row_texts(rows, regions)
    if model_system and (moved := _get_moved_stop_row(source, texts, label_words, pauses)) is not None:
        return moved
    # A cut fixes the literal prefix or suffix. Keep its ellipsis in the
    # ordered walk, so it cannot double as a neighbour's mark. Consume
    # punctuation-only halves here, before inspecting the row's other marks.
    required = []
    first = 0
    for start, end, _ in pauses:
        if start >= 0 and end < len(source):
            required.append((start, end))
            continue
        leading = start < 0
        index = 0 if leading else len(rows) - 1
        if not rows or not isinstance(rows[index], dict) or not spoken(rows[index]):
            return max(index, 0)
        text = remove_silent_word_characters(texts[index]).strip()
        half = folded(source[start + 1:end])
        normalized = _REPLY_ELLIPSIS.sub("…", text)
        part = normalized[:len(half)] if leading else normalized[-len(half):]
        size = len(half)
        if folded(part) != half:
            # A cut inside `…...?` or `— ...` (#3320) leaves a half that
            # folds only as a whole (`….`, `— .`). Take the longest edge
            # of the row with the same folded spelling. Folding drops spaces,
            # so edges that fold alike differ only by spaces beside the half.
            # The longest also takes those spaces, which lets a retained
            # delimiter after them be removed below.
            size = next((k for k in range(len(text), 0, -1)
                         if folded(text[:k] if leading else text[-k:]) == half), 0)
            if not size:
                return index
        literal = source[max(0, start):end + 1].strip()
        if (text.startswith(literal) if leading else text.endswith(literal)):
            # A retained delimiter bounds this half even inside a joined
            # row. Consume its exact spelling, including any partial dots.
            texts[index] = text[len(literal):] if leading else text[:-len(literal)]
            if leading:
                first = end + 1
        elif "…" in half:
            required.append((start, end))
        else:
            texts[index] = text[size:] if leading else text[:-size]
            # A retained cut delimiter belongs to this half. Leave the
            # entire adjacent pair for the literal comparison below.
            if leading:
                texts[index] = texts[index].removeprefix(source[end])
                first = end + 1
            else:
                texts[index] = texts[index].removesuffix(source[start])
    if not required and word_regions is None:
        return None

    separate = word_regions is not None and not any(label_words)
    roles, heads, tails = _get_pause_word_roles(regions, separate_labels=separate)
    narration = list(itertools.accumulate((role == "NARRATOR" for role in roles), initial=0))
    leading_end = pauses[0][1] if pauses[0][0] < 0 else 0
    windows, adjacent, sequences, spans = _get_pause_windows(
        source, required, first, heads, _get_quoted_mark_turns(source, regions, leading_end))
    offsets, marks, early, partial = _get_pause_row_marks(
        texts, label_words, windows, heads, tails, adjacent, sequences, rows=rows, model_system=model_system)
    if word_regions is not None:
        # Legacy recovery allows retained delimiters. Compare narration and
        # enclosing or reopened speech by their source word positions.
        roles = _get_pause_word_roles(word_regions, separate_labels=separate)[0]
        for index, row in enumerate(rows):
            start, stop = offsets[index] + label_words[index], offsets[index + 1]
            if start == stop or row.get("type") not in ("SPOKEN", "NARRATOR"):
                continue
            if stop > len(roles) or set(roles[start:stop]) - {None, row["type"]}:
                return index
    positions = iter(required)
    compact_rows = {}
    cursor = int(first and not texts[0].strip())
    cross_window_items = []
    cross_window_offsets = set()
    for words, window in windows.items():
        if not any(window):
            continue
        if words in partial:
            return partial[words]
        candidates = marks[words]
        count = len(window) - window.count(None)
        if model_system and candidates:
            final_row = candidates[-1].row
            last_row = final_row
            if offsets[final_row] < offsets[final_row + 1]:
                # An ellipsis at the start of the following worded turn may add its own candidate.
                last_row = next((mark.row for mark in reversed(candidates) if mark.row != final_row), final_row)
            if (rows[last_row].get("type") == "NARRATOR" and offsets[last_row] == offsets[last_row + 1]
                    and any(is_model_system_row(rows[mark.row], True)
                            and offsets[mark.row] == offsets[mark.row + 1]
                            and re.search(_ANY_DELIMITER, texts[mark.row]) for mark in candidates)):
                # The mask preserves offsets. Read the original pair after this window's last pause.
                head = _MASKED_PAUSE_HEAD.match(raw_source or source, spans[words][-1][1] + 1)
                if (head and head["left"] in _SYSTEM_DOUBLE_CLOSER_OPENERS.get(head["right"], ())
                        and head["next"] in QUOTE_MARKS
                        and _REPLY_ELLIPSIS.search(head["body"])
                        and _get_compact_marks(texts[last_row]) == _get_compact_marks(head["body"])):
                    if final_row == last_row:
                        return last_row
                    # A joined row can legitimately include the pause before the worded turn.
                    worded = texts[final_row].lstrip().removeprefix(head["next"])
                    leading = _LEADING_MARKS.match(worded)
                    if leading and _get_compact_marks(leading[0]) == _get_compact_marks(head["lead"]):
                        return last_row
        # A neighbour's ellipsis is a separate source mark beside the
        # pauses. Without one, the attached mark is a pause's own (R45).
        # A reply that matched only through the pauses has none after them.
        pieces = sequences.get(words, ())
        if words in early:
            pieces = list(itertools.islice(pieces, early[words]))
        places = [(body, mine) for _, body, mine in pieces if body]
        # Every owned piece has a body. The first and last bodies therefore tell
        # whether there is a neighbour outside the owned run, without copying it.
        beside = (not pieces or not places[0][1],
                  not pieces or (words not in early and not places[-1][1]))
        least = max(count, sum(mine is not False for _, mine in places))

        def take_mark(body, candidates=candidates):
            mark = candidates.popleft()
            shared = _SHARED_PAUSE_SIGN.match(mark.after)
            if shared and candidates and candidates[0].run == mark.run:
                # If the source does not give this turn the sign, the next
                # mark has it and must agree with its own turn (#3343).
                signs = "".join(shared[0].split())
                kept = _get_owned_sign_count(_get_pause_signs(signs), _get_pause_signs(body).partition("…")[2])
                candidates[0] = candidates[0]._replace(text=signs[kept:] + candidates[0].text)
                mark = mark._replace(text=mark.text.removesuffix(shared[0]) + signs[:kept])
            return mark

        # Reserve a neighbouring quote's own ellipsis. If a single mark
        # could still be part of that worded row, it cannot prove a pause.
        sides = [(True, tails.get(words)), (False, heads.get(words))]
        if candidates and offsets[candidates[0].row] == words:
            # The words before the pause have no ellipsis in their row, so only the next words can have one there.
            sides.reverse()
        for before, attached in sides:
            if not attached or not candidates or not beside[not before]:
                continue
            if before and window[0] is None:
                window, places = window[1:], places[1:]
            index, mark, boundary, *_ = candidates[0 if before else -1]
            if before and boundary:
                continue
            same_row = offsets[index] < words if before else offsets[index + 1] > words
            if before and not same_row:
                continue  # The row of the words before dropped its ellipsis. The mark belongs to a pause.
            expected, actual = punctuation(attached), punctuation(mark)
            # Changing ? to ! cannot detach a tail from its words. Only
            # a boundary above or another mark can prove the next pause.
            reserved = same_row and (before or len(candidates) > least)
            if not reserved and expected and actual and expected.isdisjoint(actual):
                continue
            if spoken(rows[index]) and (same_row or len(candidates) > least):
                if before:
                    take_mark(attached)
                    cursor = index + 1
                else:
                    candidates.pop()
                    places = places[:-1]
        quoted = [number for number, (_, mine) in enumerate(places) if mine is not False]
        voiced = [number for number, mark in enumerate(candidates) if spoken(rows[mark.row])]
        # No reply mark fits a source turn such as `。。`, so the marks could belong to other turns.
        readable = pieces and _has_reply_ellipses(pieces)
        if (candidates and len(candidates) == len(places) and (readable or candidates[0].run is None)
                and not any(mine is False and rows[mark.row].get("type") == "SPOKEN"
                            for mark, (_, mine) in zip(candidates, places, strict=True))):
            # Each source mark has its own reply mark. SYSTEM can have a line of narration, but a speaker cannot.
            for number, (_, mine) in enumerate(places):
                if mine is None and rows[candidates[number].row].get("type") == "NARRATOR":
                    # A quoted turn outside the pause list is speech too, but the narrator can use single quotes.
                    return candidates[number].row
                candidates[number] = candidates[number]._replace(optional=not mine)
            voiced = quoted
        if readable and len(voiced) == len(quoted):
            if len(candidates) != len(places):
                for number, place in zip(voiced, quoted, strict=True):
                    candidates[number] = candidates[number]._replace(optional=not places[place][1])
            lead = "".join(text for text, _, _ in itertools.takewhile(lambda piece: piece[2] is False, pieces))
            window_items = _get_pause_comparison_items(
                [places[place][0] for place in quoted], lead, [candidates[number] for number in voiced],
                words, offsets, respell_short_leaders=respell_short_leaders)
            misplaced = _get_misplaced_pause_row(
                [places[place][0] for place in quoted], lead, [candidates[number] for number in voiced],
                words, offsets, respell_short_leaders=respell_short_leaders, items=window_items)
            if misplaced is not None:
                return misplaced
            cross_window_items.extend(window_items)
            cross_window_offsets.add(words)
        elif readable and len(voiced) < len(quoted) and len(candidates) < len(places):
            owners = _get_joined_turn_owners([places[place] for place in quoted], [candidates[number] for number in voiced])
            if owners is None:
                # A quoted turn is lost, but the mark of a turn outside the list could stand in for it.
                window = (*window, "")
            elif sum(owners) == count:
                for number, own in zip(voiced, owners, strict=True):
                    candidates[number] = candidates[number]._replace(optional=not own)

        for body in window:
            if body is None:
                # Optional narration can disappear. It cannot spend the
                # next speaker's mark or a previous pause a second time.
                if candidates and (candidates[0].optional or not spoken(rows[candidates[0].row])):
                    index = candidates.popleft().row
                    cursor = index + 1
                continue
            if not candidates or not body:
                index = max(cursor, bisect.bisect_left(offsets, words))
                if index < len(offsets) and offsets[index] > words:
                    index -= 1
                return max(0, min(len(rows) - 1, index))
            index, mark, *_ = take_mark(body)
            if not spoken(rows[index]):
                return index
            # Windows contain the required spans in source order, with
            # optional narration interleaved. Keep the single turn exact
            # even when a neighbour used the ordinary punctuation rules.
            left, right = next(positions)
            if 0 <= left and right < len(source) and source[left] == "‘":
                if offsets[index] == offsets[index + 1]:
                    # A retained pair bounds its entire body, including a
                    # trailing dash the mark regex leaves for the next turn.
                    if index not in compact_rows:
                        compact_rows[index] = _get_compact_marks(texts[index])
                    literal = compact_rows[index]
                    if literal == _get_compact_marks(source[left:right + 1]):
                        mark = body
                    elif count == 1:
                        mark = literal
                if _get_compact_marks(mark) != _get_compact_marks(body):
                    return index
            # A later quote with the same words cannot license this row.
            # Words after the pause belong to the next turn, which the
            # ordinary gate judges (R40).
            if rows[index].get("type") == "SPOKEN":
                start = offsets[index]
                if words > start and (words >= len(narration) or narration[words] != narration[start]):
                    return index
            cursor = index + 1
            expected, actual = punctuation(body), punctuation(mark)
            if expected and actual and expected.isdisjoint(actual):
                return index
            # A set cannot distinguish …！？ from ！？… at a cut.
            if cut and expected and actual and folded(body) != folded(mark):
                return index
            if expected - actual:
                for adjacent in (index - 1, index + 1):
                    if 0 <= adjacent < len(rows) and not spoken(rows[adjacent]):
                        other = folded(texts[adjacent])
                        if other and set(other) <= expected:
                            return adjacent
        if words != next(reversed(windows)) and window[-1] is not None and candidates:
            for extra, *_ in candidates:
                if not spoken(rows[extra]) and not tokens(texts[extra]):
                    return extra
    if len(cross_window_offsets) > 1:
        return _get_cross_window_misplaced_row(cross_window_items)
    return None


def _matches_pause_route(rows, chunk, analysis, model_system):
    """Keep exact text when a pause alone displaced presegmentation (R23/R26)."""
    if model_system or not (analysis.auto_quote_pause_unverified or (
            analysis.auto_quote_spans and not analysis.auto_quote_literal_cut)):
        return True
    from three_pass_generate import quote_regions_decision

    pauses = analysis.auto_quote_pauses
    original = _get_original_analysis(analysis)
    regions, resolution = quote_regions_decision("auto", chunk, original)
    if resolution is None:
        return True
    # The pause alone routed these literal rows to a model. Preserve
    # their printed cues and punctuation. The ordinary gate has already
    # checked the placement of nested quotation marks (#3305).
    delimiters = {pos for left, right, _ in pauses for pos in (left, right)
                  if 0 <= pos < len(chunk) and chunk[pos] in "‘’"}

    def inside(pos):
        return any(left < pos < right for left, right, _ in pauses)

    def parts(entries, *, literal=False):
        pos = 0
        for number, row in enumerate(entries):
            if row.get("source_label"):
                yield ("label", row["source_label"]), False, False, False, number
            text = row["text"]
            start = chunk.find(text, pos) if literal else -1
            # A stop after a word, directly or through other stops, ends
            # that word's sentence (R50). A closing stop may be spaced.
            end, after = 0, False
            for match in _AUTO_WORDS.finditer(text):
                token = match[0]
                adjacent = match.start() == end
                end = match.end()
                if _CHECKPOINT_QUOTE_MARK.fullmatch(token):
                    continue
                at = start + match.start()
                optional = start >= 0 and at in delimiters
                pause = start >= 0 and not token[0].isalnum() and inside(at)
                stop = after and (adjacent or unicodedata.normalize("NFKC", token) in ".,!?;:…。、") and not (
                    token[0].isalnum() or pause)
                after = token[0].isalnum() or stop
                yield token, optional, pause, stop, number
            if start >= 0:
                pos = start + len(text)

    reply = ((part, number) for part, _, _, _, number in parts(rows))
    current, row = next(reply, (None, None))
    previous = None
    expected = ""
    for part, optional, pause, stop, _ in itertools.chain(
            parts(regions, literal=True), ((None, False, False, False, None),)):
        if pause:
            expected += _get_compact_marks(part)
            continue
        if expected:
            # The pause itself was verified with the cut check's spelling
            # equivalence (R49). Neighbour text, stops and cues stay exact.
            spelled = ""
            while isinstance(current, str) and expected.startswith(spelled + _get_compact_marks(current)):
                spelled += _get_compact_marks(current)
                current, row = next(reply, (None, None))
                if spelled == expected:
                    break
            if spelled != expected:
                return False
            expected = ""
        if part is None:
            break
        if current == part:
            # The neighbour's stop stays in its last word's reply row.
            # The pause may share that row or follow in its own (R50).
            if stop and row != previous:
                return False
            previous = row
            current, row = next(reply, (None, None))
        elif not optional:
            return False
    return current is None


def get_auto_quote_gate_policy(segmentation, quoted_must_be_spoken, unquoted_must_be_narrator, policy):
    """-> the Auto quote-role policy a segment gate applies, or False (#2755).

    Auto quote roles apply only in Auto segmentation with both quote controls
    on. Every caller that asks whether a run uses them asks here (Rule 15).
    """
    return segmentation == "auto" and quoted_must_be_spoken and unquoted_must_be_narrator and policy


def validate_segment_quality(source_text, entries, quote_analysis=None, *,
                             quoted_must_be_spoken=True,
                             unquoted_must_be_narrator=True, source_cut=None, auto_quote_roles=False,
                             model_system=False, check_added_runs=True, reading_policy=None):
    """Judge the rows as they are typed, and if they fail in the spelling of the book (#3784)."""
    source_text, entries, quote_analysis = get_marks_reading(source_text, entries, quote_analysis)
    options = dict(quoted_must_be_spoken=quoted_must_be_spoken,
                   unquoted_must_be_narrator=unquoted_must_be_narrator,
                   source_cut=source_cut, auto_quote_roles=auto_quote_roles, model_system=model_system,
                   check_added_runs=check_added_runs, reading_policy=reading_policy)
    report = _validate_typed_segment_quality(source_text, entries, quote_analysis, **options)
    if not report["passed"] and quote_analysis and (paired := quote_analysis.paired_text):
        # A reply may keep a closer that nothing opened, as the source has it, or leave it out (#3244).
        without_closer = _validate_typed_segment_quality(paired, entries, quote_analysis, **options)
        if without_closer["passed"]:
            return without_closer
    if (quote_analysis is None and auto_quote_roles is False and not report["passed"]
            and isinstance(entries, list) and entries
            and report["findings"] and all(f["code"] in _ROW_QUOTE_CODES for f in report["findings"])
            and _is_local_dash_paste_candidate(source_text)):
        policy = coerce_quote_reading_policy(reading_policy)
        local_auto = analyze_outer_quote_regions(
            source_text, allow_open_end=True, auto_quote_roles=True,
            **policy.as_standalone_kwargs(default_earlier=True))
        if _has_model_owned_marks(local_auto) or local_auto.released_dash_turns:
            auto_report = _validate_typed_segment_quality(
                source_text, entries, local_auto, **dict(options, auto_quote_roles=True))
            if auto_report["passed"]:
                return auto_report
    wrong = quote_analysis.wrong_speech_end if quote_analysis else None
    if wrong:
        return {**report, "passed": False, "findings": [*report["findings"], {
            "code": "quote_region_misclassified", "entry_number": wrong,
            "message": "the row ends or goes on with a speech where the quotation marks do not allow it"}]}
    if report["passed"] or not entries:
        return report
    if (all(finding["code"] in _ROW_QUOTE_CODES for finding in report["findings"])
            and (reading := get_narrated_term_reading(
                source_text, entries, quote_analysis, auto_quote_roles, reading_policy=reading_policy))):
        # The marks of a narrated term say nothing about the dash turns beside it (#4471).
        without_terms = validate_segment_quality(*reading, **options)
        if without_terms["passed"]:
            return without_terms
    raw_analysis = quote_analysis
    if (raw_analysis is not None
            and ((bool(raw_analysis.initial_depth) and raw_analysis.initial_outer_opener == "„")
                 or (bool(raw_analysis.final_depth) and raw_analysis.final_outer_opener == "„"))):
        cut_analysis = raw_analysis
        if model_system and isinstance(entries, list) and any(is_model_system_row(row, True) for row in entries):
            cut_analysis = get_system_quote_analysis(
                source_text, entries, raw_analysis, auto_quote_roles=(auto_quote_roles is True))
        cut_stripped = _get_german_cut_stripped_rows(source_text, entries, cut_analysis)
        if cut_stripped is not entries:
            cut_report = _validate_typed_segment_quality(source_text, cut_stripped, quote_analysis, **options)
            if cut_report["passed"]:
                return cut_report
    else:
        cut_stripped = entries
    reconciled = get_divider_reconciled_rows(
        source_text, cut_stripped, quote_analysis,
        unquoted_must_be_narrator=unquoted_must_be_narrator)
    if reconciled is not cut_stripped:
        divider_report = _validate_typed_segment_quality(source_text, reconciled, quote_analysis, **options)
        if divider_report["passed"]:
            return divider_report
    if get_auto_quote_gate_policy("auto", quoted_must_be_spoken, unquoted_must_be_narrator, auto_quote_roles) is not True:
        return report
    policy = coerce_quote_reading_policy(reading_policy)
    tag_analysis = quote_analysis or analyze_outer_quote_regions(
        source_text, **policy.as_standalone_kwargs(default_earlier=True))
    voiced = _get_voiced_retold_tags(source_text, reconciled, tag_analysis)
    if voiced is not reconciled:
        voiced_report = _validate_typed_segment_quality(source_text, voiced, quote_analysis, **options)
        if voiced_report["passed"]:
            return voiced_report
    spelled = get_book_spelled_rows(
        source_text, reconciled,
        quote_analysis or analyze_outer_quote_regions(source_text, reading_policy=policy))
    if spelled is entries or spelled is cut_stripped or spelled is reconciled:
        return report
    spelled_report = _validate_typed_segment_quality(source_text, spelled, quote_analysis, **options)
    if spelled_report["passed"]:
        return spelled_report
    voiced = _get_voiced_retold_tags(source_text, spelled, tag_analysis)
    if voiced is not spelled:
        voiced_report = _validate_typed_segment_quality(source_text, voiced, quote_analysis, **options)
        if voiced_report["passed"]:
            return voiced_report
    return report


def _is_reporting_clause(text):
    """Is a whole row only the clause that reports a speech (`said I.`, `came the reply.`)?"""
    tag = _AUTO_REPORTING_CLAUSES[True][1].match(text)
    if tag and not re.search(r"\w", text[tag.end():]):
        return _is_auto_reporting_subject(tag, attached=True) or _is_mixed_sibling_reporting_tag(text)
    linked = _CONTINUATION_OWN_TAG_DETERMINER_INVERTED.match(text)
    return (linked is not None and not re.search(r"\w", text[linked.end():])
            and linked.group().split()[-1].casefold() in _AUTO_VOCAL_NOUNS | _AUTO_DUAL_USE_NOUNS)


def _get_voiced_retold_tags(source_text, entries, analysis):
    """-> the rows with each narrated clause that reports a turn inside a retold speech as SPOKEN, or `entries` itself (#3295).

    A character retells a talk without inner quotation marks: `“Ready, came the reply. I put down the lantern.`, and the
    speech goes on in the next paragraph or chunk. The clause is a part of that speech and the narration of the talk in
    it, so the reply decides. In a speech that ends in its paragraph (`“Stop, I said!”`), the marks decide.
    """
    closed = [(start, end) for start, end, continuations in analysis.outer_quote_pairs if not continuations]
    rows, speech_end = list(entries), None
    for number, entry, place in _iter_entry_places(source_text, _get_source_spelled_rows(source_text, entries)):
        if not place:
            continue
        if entry.get("type") == "NARRATOR" and speech_end is not None:
            gap = set(source_text[speech_end:place[0]])
            pair = bisect.bisect_right(closed, place) - 1
            if (gap & set(",!?…—–") and not gap & (_PAIRED_QUOTE_CHARS | _SINGLE_QUOTE_MARKS)
                    and (pair < 0 or closed[pair][1] < place[0]) and _is_reporting_clause(str(entry["text"]).strip())):
                rows[number - 1] = {**entries[number - 1], "type": "SPOKEN"}
        speech_end = place[1] if entry.get("type") == "SPOKEN" else None
    return entries if all(map(operator.is_, rows, entries)) else rows


def _get_checked_pauses(source, regions, pauses):
    """-> `pauses`, and the first quoted turn with an ellipsis at each place in the text that has no pause.

    The pause list leaves out a turn with more signs (`… —`, `…??!`), but a mask can hide it as well. One pause is
    enough to check all the turns at its place, also when a row joins them.
    """
    turns = []
    for first, body in set(_get_quoted_mark_turns(source, regions, 0).values()):
        end = first + len(body)
        start, end = len(source[:first].rstrip()) - 1, end + len(source[end:]) - len(source[end:].lstrip())
        if _REPLY_ELLIPSIS.search(body) or _TWO_DOT_PAUSE.search(body):
            turns.append((start, end, "SPOKEN"))
    checked, places = list(pauses), {sum(map(str.isalnum, source[:max(0, start)])) for start, _, _ in pauses}
    for turn in sorted(turns):
        place = sum(map(str.isalnum, source[:turn[0]]))
        if place not in places:
            places.add(place)
            checked.append(turn)
    return sorted(checked)


def _get_hidden_pause_mismatch(source, entries, analysis):
    """-> the index of the first row that breaks the order of the pauses when each SYSTEM pause is speech, or None.

    The mask for the marks of a SYSTEM row without words (`“…?”`) can also hide marks of the pauses beside it, and then
    a lost or swapped turn does not show (#3357). Speech without its marks hides nothing. `analysis` has no mask yet.
    """
    silent = [is_model_system_row(row, True) and not tokens(row["text"]) for row in entries]
    if not any(silent):
        return None
    rows = [{**row, "text": re.sub(_ANY_DELIMITER, " ", row["text"]).strip()} if pause else row
            for row, pause in zip(entries, silent, strict=True)]
    for view in get_system_mask_views(get_system_quote_analysis(source, rows, analysis, auto_quote_roles=True)):
        masked = (view.system_masked_source or source)
        pauses = _get_checked_pauses(masked, view.regions, view.auto_quote_pauses or ())
        mismatch = _get_dot_leader_mismatch(
            masked, rows, pauses, True, view.regions, raw_source=source) if pauses else None
        if mismatch is not None:
            return mismatch
    return None


def _validate_typed_segment_quality(source_text, entries, quote_analysis=None, *,
                                    quoted_must_be_spoken=True,
                                    unquoted_must_be_narrator=True, source_cut=None, auto_quote_roles=False,
                                    model_system=False, check_added_runs=True, reading_policy=None):
    """Keep the ordinary Step 1 verdict except for a proven pause (#3305)."""
    options = dict(quoted_must_be_spoken=quoted_must_be_spoken,
                   unquoted_must_be_narrator=unquoted_must_be_narrator,
                   source_cut=source_cut, auto_quote_roles=auto_quote_roles, model_system=model_system,
                   check_added_runs=check_added_runs, reading_policy=reading_policy)
    analysis = quote_analysis
    if (get_auto_quote_gate_policy("auto", quoted_must_be_spoken, unquoted_must_be_narrator, auto_quote_roles) is True
            and isinstance(entries, list) and entries):
        policy = coerce_quote_reading_policy(reading_policy)
        analysis = analysis or analyze_outer_quote_regions(source_text, reading_policy=policy)
        if model_system and any(is_model_system_row(row, True) for row in entries):
            unmasked, analysis = analysis, get_system_quote_analysis(
                source_text, entries, analysis, auto_quote_roles=True)
            if analysis is not unmasked:
                reports = [_validate_typed_segment_quality(
                    source_text, entries, replace(view, unmasked_analysis=unmasked), **options)
                    for view in get_system_mask_views(analysis)]
                report = next((report for report in reports if not report["passed"]), reports[0])
                mismatch = _get_hidden_pause_mismatch(source_text, entries, unmasked) if report["passed"] else None
                return report if mismatch is None else _get_pause_refusal(
                    report, source_text, entries, unmasked, mismatch)
    else:
        return _validate_segment_quality(source_text, entries, analysis, **options)

    def check_unmasked_hidden(rep):
        if (model_system and rep["passed"] and "unmasked_analysis" not in analysis
                and any(is_model_system_row(row, True) and not tokens(row["text"]) for row in entries)):
            hidden = _get_hidden_pause_mismatch(source_text, entries, analysis)
            if hidden is not None:
                return _get_pause_refusal(rep, source_text, entries, analysis, hidden)
        return rep

    original = _get_original_analysis(analysis)
    report = _validate_segment_quality(source_text, entries, original, **options)
    if original is analysis:
        return check_unmasked_hidden(report)
    pauses = analysis.auto_quote_pauses
    if not pauses:
        # The original partition already checks each neighbour. Apply the
        # same gate with just the pause roles and cut edges bound.
        return check_unmasked_hidden(_validate_segment_quality(source_text, entries, analysis, **options))
    source = (analysis.system_masked_source or source_text)
    if (not report["passed"] and analysis.auto_quote_spans
            and all(f["code"] in _ROW_QUOTE_CODES or f["code"] == "segment_text_mismatch"
                    for f in report["findings"])):
        # A positional match may establish the spoken pause that the
        # original split left in narration. All other gates still apply.
        positional = _validate_segment_quality(source_text, entries, analysis, **options)
        if positional["passed"]:
            report = positional
    if any(finding["code"] not in (*_COVERAGE_CODES, "segment_text_mismatch", "invalid_type")
           for finding in report["findings"]):
        return report
    mismatch = _get_pause_mismatch(source, entries, pauses, model_system, analysis.regions,
                                   raw_source=source_text)
    if mismatch is None and (not report["passed"] or _matches_pause_route(entries, source, analysis, model_system)):
        return check_unmasked_hidden(report)
    return _get_pause_refusal(report, source_text, entries, analysis, mismatch)


def _get_pause_refusal(report, source_text, entries, analysis, mismatch):
    """-> `report` with a finding for the row index that breaks the order of the pauses, or for the text (None)."""
    if mismatch is None:
        finding = {"code": "segment_text_mismatch", "message": "Keep the exact source text in order."}
    else:
        finding = {"code": "quote_region_misclassified", "entry_number": mismatch + 1,
                   "message": "Preserve the source text and order, keeping spoken quotations separate from narration."}
    findings = [*report["findings"], finding]
    return {**report, "passed": False, "quote_gate": "ran", "findings": findings,
            "rejection_evidence": get_segment_rejection_evidence(
                source_text, entries, findings, quote_analysis=analysis)}


def _validate_segment_quality(source_text, entries, quote_analysis=None, *,
                              quoted_must_be_spoken=True,
                              unquoted_must_be_narrator=True, source_cut=None, auto_quote_roles=False,
                              model_system=False, check_added_runs=True, reading_policy=None):
    """Fidelity gate for pass 1 output [{type, text}]. Same recall/trigram math
    as the single-pass gate. The book can opt in to SYSTEM as a third type."""
    findings = []
    if not isinstance(entries, list) or not entries:
        report = _report(0, 0, 0.0, 0.0, 0.0,
                         [{"code": "missing_entries", "message": "Response contains no entries."}])
        report["rejection_evidence"] = get_segment_rejection_evidence(source_text, [], report["findings"])
        return report
    output_parts = []
    for number, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            findings.append({"code": "invalid_entry", "entry_number": number,
                             "message": "Entry must be a JSON object."})
            continue
        missing = [k for k in ("type", "text") if k not in entry]
        if missing:
            findings.append({"code": "missing_fields", "entry_number": number,
                             "fields": missing, "message": "Entry is missing required fields."})
        if not is_segment_type_allowed(entry.get("type"), model_system=model_system):
            findings.append({"code": "invalid_type", "entry_number": number,
                             "value": entry.get("type"),
                             "message": ("Each entry's type must be NARRATOR, SPOKEN or SYSTEM." if model_system
                                         else "Each entry's type must be NARRATOR or SPOKEN.")})
        text = str(entry.get("text") or "")
        if not text.strip():
            findings.append({"code": "empty_text", "entry_number": number,
                             "message": "Entry contains no speakable text."})
        output_parts.append(text)

    policy = coerce_quote_reading_policy(reading_policy)
    standalone_policy = policy.as_standalone_kwargs(default_earlier=True)
    system_rows = model_system and any(is_model_system_row(row, True) for row in entries)
    gate_source = source_text
    if system_rows:
        analysis = quote_analysis or analyze_outer_quote_regions(
            source_text, auto_quote_roles=auto_quote_roles, **standalone_policy)
        quote_analysis = get_system_quote_analysis(source_text, entries, analysis, auto_quote_roles=auto_quote_roles)
        views = get_system_mask_views(quote_analysis)
        if len(views) > 1:
            reports = [_validate_typed_segment_quality(
                source_text, entries, view, quoted_must_be_spoken=quoted_must_be_spoken,
                unquoted_must_be_narrator=unquoted_must_be_narrator, source_cut=source_cut,
                auto_quote_roles=auto_quote_roles, model_system=model_system,
                check_added_runs=check_added_runs, reading_policy=reading_policy) for view in views]
            return next((report for report in reports if not report["passed"]), reports[0])
        gate_source = (quote_analysis.system_masked_source or source_text)
        # Fail closed: a row whose stray marks cannot be found is never read
        # with its marks as written (#3130).
        findings.extend({"code": "system_marks_unverified", "entry_number": number + 1,
                         "message": "This SYSTEM row has too many unpaired quote marks to check."}
                        for number in quote_analysis.system_unverified_rows)
    source_tokens = tokens(source_text)
    label_regions = None
    if any(isinstance(entry, dict) and entry.get("source_label") for entry in entries):
        label_regions = (quote_analysis or analyze_outer_quote_regions(
            source_text, **standalone_policy)).regions
        label_source = _get_label_rewritten_source(entries, label_regions)
        if label_source is not None:
            source_tokens = tokens(label_source)
    output_text = " ".join(output_parts)
    output_tokens = tokens(output_text)
    sc, oc = len(source_tokens), len(output_tokens)
    recall = counter_recall(source_tokens, output_tokens)
    trigram = counter_recall(ngrams(source_tokens, 3), ngrams(output_tokens, 3))
    ratio = oc / sc if sc else (1.0 if not oc else 0.0)
    if sc and recall < MIN_SOURCE_TOKEN_RECALL:
        findings.append({"code": "low_source_token_recall", "value": round(recall, 4),
                         "minimum": MIN_SOURCE_TOKEN_RECALL,
                         "message": "Too much source text is absent from the response."})
    if sc >= 3 and trigram < MIN_ORDERED_TRIGRAM_RECALL:
        findings.append({"code": "low_ordered_trigram_recall", "value": round(trigram, 4),
                         "minimum": MIN_ORDERED_TRIGRAM_RECALL,
                         "message": "Too many ordered source phrases are absent."})
    missing_spans, extra_spans = get_token_diff_spans(source_tokens, output_tokens)
    if not check_added_runs:
        extra_spans = []
    findings.extend(get_output_length_findings(sc, ratio, extra_spans))
    missing_runs = get_missing_runs_from_spans(source_tokens, missing_spans)
    if missing_runs:
        findings.append({"code": "missing_source_run",
                         "value": sum(span["token_count"] for span in missing_runs),
                         "message": "A run of source words is absent from the response."})
    # `auto_quote_roles` is the policy of an Auto run's segment gate: only Auto
    # segmentation passes one.
    analysis = quote_analysis
    if get_auto_quote_gate_policy("auto", quoted_must_be_spoken, unquoted_must_be_narrator, auto_quote_roles):
        analysis = quote_analysis or analyze_outer_quote_regions(
            source_text, auto_quote_roles=auto_quote_roles, **standalone_policy)
        spans, freed = _get_auto_quote_gate_spans(gate_source, analysis, auto_quote_roles)
        if is_attached_auto_quote_policy(auto_quote_roles):
            quote_analysis = analysis
    else:
        spans = None
    known_evidence = ()
    continuations = ()
    if spans:
        assert analysis is not None
        quote_gate = "ran"
        continuations = analysis.auto_quote_continuations
        quote_findings = []
        end, stop = _walk_auto_quote_rows(source_text, entries, spans, 0, continuations, model_system=model_system,
                                          freed_speech=freed,
                                          hidden=_get_system_hidden_marks(source_text, gate_source),
                                          joined_breaks=(analysis.chunk_quote_context or {}).get("joined_breaks", ()))
        if end != len(entries):
            # #2759: number the row the rejection evidence (#2758) names, so the
            # warning, the retry and the log name one row. The record is kept
            # for the log. Entry 1 remains when the evidence names no row.
            message = "Preserve the source text and order, keeping spoken quotations separate from narration."
            auto_quote_evidence = get_segment_finding_evidence(
                source_text, entries, {"code": "quote_region_misclassified", "message": message},
                auto_quote_spans=spans, auto_quote_continuations=continuations,
                auto_stop=(stop or (end, None)) if model_system else None)
            quote_findings = [{"code": "quote_region_misclassified",
                               "entry_number": auto_quote_evidence["entry_number"] or 1, "message": message}]
            known_evidence = ((quote_findings[0], auto_quote_evidence),)
        if system_rows and "post_carry_start" in analysis:
            mismatch = _get_system_text_mismatch(source_text, source_tokens, entries, quote_analysis)
            if mismatch is not None:
                findings.append({"code": "segment_text_mismatch", "entry_number": mismatch,
                                 "message": "Keep the exact source text in order."})
        if not quote_findings:
            # Exact positional matching established the roles of all source
            # occurrences, including repeated terms and model-resolved spans.
            quote_analysis = replace(as_chunk_analysis(quote_analysis or {}), regions=entries)
    else:
        if system_rows:
            mismatch = _get_system_text_mismatch(source_text, source_tokens, entries, quote_analysis)
            if mismatch is not None:
                findings.append({"code": "segment_text_mismatch", "entry_number": mismatch,
                                 "message": "Keep the exact source text in order."})
        quote_findings, quote_gate = _quote_region_findings(
            gate_source, entries, quote_analysis, model_system=model_system,
            quoted_must_be_spoken=quoted_must_be_spoken,
            unquoted_must_be_narrator=unquoted_must_be_narrator,
            reading_policy=reading_policy)
    findings.extend(quote_findings)
    if label_regions is not None and not any(f["code"] == "quote_region_misclassified" for f in findings):
        label_mismatch, _ = _get_source_label_mismatch(entries, label_regions, model_system=model_system)
        if label_mismatch is not None:
            findings.append({
                "code": "quote_region_misclassified",
                "entry_number": label_mismatch + 1,
                "message": "Preserve the source text and order, keeping spoken quotations separate from narration.",
            })
    if source_cut is not None:
        findings.append(source_cut)
    findings.extend(_introduced_character_findings(
        gate_source, output_text, entries, quote_analysis=quote_analysis,
        quoted_must_be_spoken=quoted_must_be_spoken,
        unquoted_must_be_narrator=unquoted_must_be_narrator))
    report = _report(sc, oc, recall, trigram, ratio, findings,
                     quote_gate=quote_gate)
    report["missing_source_spans"] = missing_runs
    if extra_spans:
        report["extra_output_spans"] = extra_spans
    if findings:
        report["rejection_evidence"] = get_segment_rejection_evidence(
            source_text, entries, findings, auto_quote_spans=spans,
            auto_quote_continuations=continuations,
            quote_analysis=quote_analysis, missing_source_spans=missing_runs, known_evidence=known_evidence)
    return report


def _report(source_count, output_count, recall, trigram, ratio, findings,
            quote_gate="ran"):
    return {
        "passed": not findings,
        # "ran" or "skipped:<convention>". A reader comparing two clean reports
        # can otherwise not tell which of them actually had its dialogue
        # checked, and the quote gate only understands paired quotes.
        "quote_gate": quote_gate,
        "metrics": {
            "source_tokens": source_count, "output_tokens": output_count,
            "source_token_recall": round(recall, 4),
            "ordered_trigram_recall": trigram,
            "output_source_ratio": round(ratio, 4),
        },
        "findings": findings,
    }


# Step 1 rejection evidence (#2758). The log names the rule, the row and the
# source text behind each rejection. No gate reads it: it only describes a
# decision validate_segment_quality already made. The Auto quote finding takes
# its entry number from it (#2759), so that number also reaches the retry.
SEGMENT_EVIDENCE_SPAN_CHARS = 80
# Per-row quote findings enforce the control that applies to the row's type
# (see enforce_entry in _quote_region_findings).
_ROW_QUOTE_CODES = frozenset({"quote_region_misclassified", "mixed_quote_region",
                              "crosses_quote_boundary"})
# Whole-chunk quote checks that report entry 1 whatever row broke them.
_CHUNK_QUOTE_RULES = frozenset({"unresolved_single_boundary", "displayed_object",
                                "sibling_regions"})
_COVERAGE_CODES = frozenset({"low_source_token_recall", "low_ordered_trigram_recall",
                             "output_source_ratio", "missing_source_run", "extra_output_run"})


def get_segment_rejection_evidence(source_text, entries, findings, *, auto_quote_spans=None,
                                   auto_quote_continuations=(), quote_analysis=None,
                                   missing_source_spans=None, known_evidence=()):
    """-> one evidence record per finding, in finding order.

    `known_evidence` holds `(finding, record)` pairs already computed for some
    of `findings` (the Auto quote finding, #2759). Those records are reused.
    """
    return [next((record for known, record in known_evidence if known is finding), None)
            or get_segment_finding_evidence(
                source_text, entries, finding, auto_quote_spans=auto_quote_spans,
                auto_quote_continuations=auto_quote_continuations,
                quote_analysis=quote_analysis, missing_source_spans=missing_source_spans)
            for finding in findings]


def get_segment_finding_evidence(source_text, entries, finding, *, auto_quote_spans=None,
                                 auto_quote_continuations=(), quote_analysis=None,
                                 missing_source_spans=None, auto_stop=None):
    """-> {rule, check, entry_number, entry_type, span, offset} for one finding.

    `rule` is the quote control a row broke (quoted_must_be_spoken,
    unquoted_must_be_narrator), else the check's own name. `span` is at most
    SEGMENT_EVIDENCE_SPAN_CHARS characters and `offset` is its character offset
    in the chunk; either is None when the finding has no place in the source.
    """
    source_text = source_text if isinstance(source_text, str) else ""
    entries = entries if isinstance(entries, list) else []
    code = finding.get("code")
    rule = finding.get("rule")
    number = finding.get("entry_number")
    span = offset = None
    counted = {}
    walked = False
    if code == "quote_region_misclassified" and auto_quote_spans and rule is None:
        # The Auto gate compares every row at once. Its finding's entry number
        # comes from this walk (#2759).
        rule = "auto_quote_roles"
        walked = True
        if auto_stop is not None:
            # The ordinary diagnostic walk would blame the first SYSTEM row.
            number, offset = auto_stop[0] + 1, auto_stop[1]
        else:
            number, offset = _get_first_role_divergence(
                entries, _get_auto_span_words(source_text, auto_quote_spans, auto_quote_continuations))
        if number is None:
            # The word walk does not model row spacing, and it passes over rows
            # that hold no words. The gate's own row walk names the row where
            # it stopped (#2792).
            end, stop = _walk_auto_quote_rows(source_text, entries, auto_quote_spans, 0, auto_quote_continuations)
            if stop is not None:
                number, offset = stop[0] + 1, stop[1]
            elif end is not None and end < len(entries):
                number = end + 1
    elif rule in _CHUNK_QUOTE_RULES:
        walked = True
        regions = as_chunk_analysis(quote_analysis or analyze_outer_quote_regions(source_text)).region_rows()
        number, offset = _get_first_role_divergence(entries, _get_region_words(source_text, regions))
    elif code == "extra_output_run":
        # The run may repeat words that exist elsewhere. Its output position
        # identifies the row even then. It has no source offset.
        walked = True
        at = finding.get("start_token")
        if type(at) is int:
            for index, entry in enumerate(entries, 1):
                if isinstance(entry, dict):
                    at -= len(tokens(str(entry.get("text") or "")))
                    if at < 0:
                        number = index
                        break
    elif is_extra_text_finding(finding):
        # Extra text, not missing text: name the row that adds the most unsourced words.
        number = _get_unsourced_entry_number(source_text, entries)
    elif code in _COVERAGE_CODES:
        number = None
        offset = _get_missing_run_offset(source_text, missing_source_spans)
    elif code == "unresolved_source_cut":
        offset = max(0, len(source_text) - SEGMENT_EVIDENCE_SPAN_CHARS)
    elif code == "source_unsupported_duplicate":
        number = (finding.get("entry_numbers") or [None])[-1]
        details = finding.get("details") or {}
        if "phrase" in details:
            # #2807: the log names what was counted, not only the row, and
            # spells the phrase as the message does.
            counted = {"phrase": details.get("display_phrase", details["phrase"]),
                       **{key: details.get(key) for key in ("source_occurrences", "output_occurrences")}}
    elif code in ("unsupported_cyrillic", "unsupported_unicode_character"):
        characters = [item["character"] if isinstance(item, dict) else item
                      for item in finding.get("characters") or []]
        number = next((index for index, entry in enumerate(entries, 1)
                       if isinstance(entry, dict)
                       and any(char in str(entry.get("text") or "") for char in characters)), None)
        span = "".join(characters)[:SEGMENT_EVIDENCE_SPAN_CHARS] or None
    elif code == "literal_source_word_mismatch":
        expected = (finding.get("details") or {}).get("expected")
        span = expected[:SEGMENT_EVIDENCE_SPAN_CHARS] if isinstance(expected, str) else None
    entry = (entries[number - 1] if type(number) is int and 0 < number <= len(entries)
             else None)
    entry_type = entry.get("type") if isinstance(entry, dict) else None
    if rule is None:
        rule = (("quoted_must_be_spoken" if entry_type == "NARRATOR"
                 else "unquoted_must_be_narrator")
                if code in _ROW_QUOTE_CODES and entry is not None else code)
    entry_text = str(entry.get("text") or "") if isinstance(entry, dict) else None
    if span is None and offset is not None and offset < len(source_text):
        span = source_text[offset:offset + SEGMENT_EVIDENCE_SPAN_CHARS]
    elif span is None and entry_text is not None:
        span = entry_text[:SEGMENT_EVIDENCE_SPAN_CHARS]
        if offset is None and not walked and number is not None:
            # A row walk that names no offset found the row past the source's
            # end. Any other row is placed after the rows before it (#2782),
            # else at its first copy: a repeated row points at the text it repeats.
            offset = _find_row_offset(source_text, entry_text, _get_placed_rows_end(source_text, entries[:number - 1]))
            if offset is None:
                offset = _find_row_offset(source_text, entry_text)
    return {"rule": rule, "check": code,
            "entry_number": number if entry is not None else None,
            "entry_type": entry_type if isinstance(entry_type, str) else None,
            "span": span, "offset": offset, **counted}


def _find_row_offset(source_text, text, start=0):
    """First offset of a row's text in the chunk at or after `start`, with or without its quote marks.

    A row that is not verbatim in the chunk is placed at its first source
    word: the longest run of its opening words (two to six) found in order.
    One word alone is not evidence: a row the source does not hold can open
    with a word the chunk happens to contain.
    """
    placed = _place_row(source_text, text, start)
    return placed[0] if placed else None


def _get_placed_rows_end(source_text, entries):
    """-> where the last of `entries` that `_place_row` places in order ends, or 0 (#2782).

    A row that cannot be placed leaves the position where it was.
    """
    end = 0
    for entry in entries:
        placed = _place_row(source_text, str(entry.get("text") or "") if isinstance(entry, dict) else "", end)
        if placed:
            end = placed[1]
    return end


def _get_unsourced_entry_number(source_text, entries):
    """-> the number of the row with the most words the source cannot supply, or None.

    Source words are used up in row order, so a repeated row counts as unsourced.
    """
    available = Counter(tokens(source_text))
    best, best_count = None, 0
    for number, entry in enumerate(entries, 1):
        extra = 0
        for token in tokens(str(entry.get("text") or "") if isinstance(entry, dict) else ""):
            if available[token] > 0:
                available[token] -= 1
            else:
                extra += 1
        if extra > best_count:
            best, best_count = number, extra
    return best


def _get_auto_span_words(source_text, spans, continuations=()):
    """Source words with the role the Auto gate requires:
    (word, role, offset, optional, opens_speech).

    A span's own delimiters are optional because a SPOKEN row drops them and a
    NARRATOR mention keeps them. So are the marks that reopen a continued speech
    (`auto_quote_continuations`), which the gate also skips. A None role accepts
    either type. A spoken span must open a new row, so its first word carries
    opens_speech.
    """
    words, position = [], 0
    for start, end, role in spans:
        words.extend((match.group(), "NARRATOR", match.start(), False, False)
                     for match in _AUTO_WORDS.finditer(source_text, position, start))
        inner = [match for match in _AUTO_WORDS.finditer(source_text, start, end + 1)]
        if isinstance(role, OpenSpeech):
            words.extend((match.group(), None, match.start(), match.group() in _SINGLE_QUOTE_MARKS, False)
                         for match in inner)
            position = end + 1
            continue
        if isinstance(role, ReplyRange):
            words.extend((match.group(), None, match.start(), match.group() in _SILENT_RANGE_SIGNS, False)
                         for match in inner)
            position = end + 1
            continue
        if isinstance(role, DashSpeech):
            first = next((match.start() for match in inner if match.start() >= role.body_start), None)
            words.extend((match.group(), "SPOKEN", match.start(),
                          match.start() < role.body_start,
                          match.start() == first) for match in inner)
            position = end + 1
            continue
        first = next((match.start() for match in inner if match.start() not in (start, end)), None)
        words.extend((match.group(), role, match.start(),
                      match.start() in (start, end) or match.start() in continuations,
                      match.start() == first) for match in inner)
        position = end + 1
    words.extend((match.group(), "NARRATOR", match.start(), False, False)
                 for match in _AUTO_WORDS.finditer(source_text, position))
    return words


def _get_region_words(source_text, regions):
    """Source words with the role of the analysis region holding them.

    Text between regions (the quote marks) is optional. Words after a region
    that cannot be located in order are left out.
    """
    words, position = [], 0
    for region in regions:
        text = str(region.get("text") or "") if isinstance(region, dict) else ""
        start = source_text.find(text, position) if text else -1
        if start == -1:
            break
        words.extend((match.group(), None, match.start(), True, False)
                     for match in _AUTO_WORDS.finditer(source_text, position, start))
        words.extend((match.group(), region.get("type"), match.start(), False, False)
                     for match in _AUTO_WORDS.finditer(source_text, start, start + len(text)))
        position = start + len(text)
    return words


def _get_first_role_divergence(entries, expected):
    """-> (entry_number, offset) where the rows first leave the expected words or roles.

    The offset is None when a row runs past the end of the source (#2782).
    (None, None) when the words and roles agree throughout: the gate then
    refused something this walk does not model, such as row spacing.
    """
    output = [(match.group(), entry.get("type"), number)
              for number, entry in enumerate(entries, 1) if isinstance(entry, dict)
              for match in _AUTO_WORDS.finditer(str(entry.get("text") or ""))]
    cursor = 0
    for word, role, offset, optional, opens_speech in expected:
        if (opens_speech and 0 < cursor < len(output) and output[cursor][1] == "SPOKEN"
                and output[cursor][2] == output[cursor - 1][2]):
            return output[cursor][2], offset
        if (cursor < len(output) and output[cursor][0] == word
                and (role is None or output[cursor][1] == role)):
            cursor += 1
        elif not optional:
            return (output[cursor][2] if cursor < len(output) else len(entries) or None), offset
    if cursor < len(output):
        return output[cursor][2], None
    return None, None


def _get_missing_run_offset(source_text, missing_source_spans):
    """Offset of the largest missing run's first words, matched case-insensitively."""
    preview = ((missing_source_spans or [{}])[0].get("preview") or "").split()[:6]
    if not preview:
        return None
    match = re.search(r"\W*".join(map(re.escape, preview)), source_text, re.IGNORECASE)
    return match.start() if match else None

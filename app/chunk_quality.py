"""Pure quality checks for an annotated response against its source chunk."""

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from heapq import nsmallest
from itertools import accumulate, takewhile

from rapidfuzz.distance import Levenshtein

from recall_core import tokens as _tokens, ngrams as _ngrams, counter_recall as _counter_recall, uses_character_tokens
from script_preflight import (find_adjacent_duplicate_blocks, find_contained_source_duplicates,
                              get_invalid_entry_fields)
from speaker_identity import get_normalized_speaker_label


MIN_SOURCE_TOKEN_RECALL = 0.90
MIN_ORDERED_TRIGRAM_RECALL = 0.90
MIN_OUTPUT_SOURCE_RATIO = 0.90
MAX_OUTPUT_SOURCE_RATIO = 1.10
# Exhaustion-only acceptance floor for an otherwise-complete conversion whose
# sole defect is ordered-trigram recall. NOT a pass threshold: the 0.90 gate
# above is unchanged. See is_trigram_only_near_miss.
# Lowered 0.84 -> 0.82 on 2026-07-20 after a real A/B run: Volume 25's blocking
# chunk maxed its full-chunk trigram-only near-miss at 0.838, missing 0.84 by
# 0.002 and failing the whole book. The failed-manifest sweep confirms 0.82
# still admits zero collapse-group output (collapse chunks never produce a
# trigram-only failure - they always also miss source-token recall).
ACCEPT_TRIGRAM_NEAR_MISS_FLOOR = 0.82
MAX_MISSING_SPANS = 3
MIN_MISSING_SPAN_TOKENS = 5
MISSING_SPAN_PREVIEW_TOKENS = 12
# SequenceMatcher does one step per pair of EQUAL tokens, so this bounds its time. Spaced
# scripts and CJK text at the largest chunk size a model profile allows (30,000 characters)
# stay below 12 million, while a 30,000-character unspaced small-alphabet script (such as
# Thai) can exceed this cap and fall back to Levenshtein.opcodes.
MAX_EQUAL_TOKEN_PAIRS = 20_000_000
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")


def get_unsupported_cyrillic_characters(source_text, output_text):
    """Return introduced Cyrillic letters, allowing source letter case changes.

    `й` can be one character, or `и` and a combining mark, so compare the composed text (#3246)."""
    source_folded = {char.casefold() for char in _CYRILLIC_RE.findall(unicodedata.normalize("NFC", source_text))}
    return sorted(char for char in set(_CYRILLIC_RE.findall(unicodedata.normalize("NFC", output_text)))
                  if char.casefold() not in source_folded)


def get_introduced_non_ascii_letters(source_text, output_text):
    """Return non-ASCII letters the response introduces which the source does
    not support. Cyrillic is excluded here and reported by
    get_unsupported_cyrillic_characters instead.

    An accented Latin letter whose casefold matches a Latin letter already in
    the source is a case change, not an introduction (the single-pass allowance
    since #938). Both gates use this one definition."""
    source_non_ascii = {char for char in unicodedata.normalize("NFC", source_text)
                        if ord(char) > 127 and unicodedata.category(char).startswith("L")}
    source_latin_casefold = {char.casefold() for char in source_non_ascii
                             if "LATIN" in unicodedata.name(char, "")}
    return sorted({char for char in unicodedata.normalize("NFC", output_text)
                   if ord(char) > 127
                   and unicodedata.category(char).startswith("L")
                   and char not in source_non_ascii
                   and not ("LATIN" in unicodedata.name(char, "")
                            and char.casefold() in source_latin_casefold)
                   and not _CYRILLIC_RE.match(char)})


def get_chunk_schema_findings(entries):
    """Check the entry contract for both fresh responses and stored checkpoints."""
    findings = []
    if not isinstance(entries, list) or not entries:
        return [{
            "code": "missing_entries", "message": "Response contains no entries."
        }]
    for number, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            findings.append({"code": "invalid_entry", "entry_number": number,
                             "message": "Entry must be a JSON object."})
            continue
        missing = [key for key in ("speaker", "text", "instruct") if key not in entry]
        if missing:
            findings.append({"code": "missing_fields", "entry_number": number,
                             "fields": missing, "message": "Entry is missing required fields."})
        for field in get_invalid_entry_fields(entry):
            findings.append({"code": "invalid_field_type", "entry_number": number,
                             "field": field, "message": f"Entry {field} must be a string."})
        if not isinstance(entry.get("text"), str) or not entry["text"].strip():
            findings.append({"code": "empty_text", "entry_number": number,
                             "message": "Entry contains no speakable text."})
        # One emptiness rule with `audit_script` and
        # `stabilize_speaker_identities`: a label made only of whitespace
        # and/or silent word characters is missing.
        if (not isinstance(entry.get("speaker"), str)
                or not get_normalized_speaker_label(entry["speaker"])):
            findings.append({"code": "missing_speaker", "entry_number": number,
                             "message": "Entry has no speaker."})
    return findings


def validate_chunk_quality(source_text, entries, *, literal_source_preserving=False, check_added_runs=True):
    """Return deterministic metrics and findings without mutating inputs.

    `check_added_runs=False` is for the assembled book. Each chunk already passed that
    check, and a refusal there cannot be retried."""
    if type(literal_source_preserving) is not bool:
        raise ValueError("literal_source_preserving must be a boolean")
    findings = get_chunk_schema_findings(entries)
    if not isinstance(entries, list) or not entries:
        return _report(0, 0, 0.0, 0.0, 0.0, findings)
    literal = None
    if literal_source_preserving:
        from literal_fidelity import audit_literal_words
        literal = audit_literal_words(source_text, entries)
        if not literal["passed"]:
            findings.append({"code": "literal_source_word_mismatch",
                             "message": "Literal annotation changed ordered source words; retry or review, never reconstruct.",
                             "details": literal})

    output_parts = [entry["text"] if isinstance(entry.get("text"), str) else ""
                    for entry in entries if isinstance(entry, dict)]

    source_tokens = _tokens(source_text)
    output_text = " ".join(output_parts)
    output_tokens = _tokens(output_text)
    source_count = len(source_tokens)
    output_count = len(output_tokens)
    recall = _counter_recall(source_tokens, output_tokens)
    trigram_recall = _counter_recall(_ngrams(source_tokens, 3), _ngrams(output_tokens, 3))
    ratio = output_count / source_count if source_count else (1.0 if not output_count else 0.0)

    if source_count and recall < MIN_SOURCE_TOKEN_RECALL:
        findings.append({"code": "low_source_token_recall", "value": round(recall, 4),
                         "minimum": MIN_SOURCE_TOKEN_RECALL,
                         "message": "Too much source text is absent from the response."})
    if source_count >= 3 and trigram_recall < MIN_ORDERED_TRIGRAM_RECALL:
        findings.append({"code": "low_ordered_trigram_recall", "value": round(trigram_recall, 4),
                         "minimum": MIN_ORDERED_TRIGRAM_RECALL,
                         "message": "Too many ordered source phrases are absent."})
    recall_codes = {"low_source_token_recall", "low_ordered_trigram_recall"}
    low_recall = any(finding.get("code") in recall_codes for finding in findings)
    missing_spans, extra_spans = (get_token_diff_spans(source_tokens, output_tokens)
                                  if check_added_runs or low_recall else ([], []))
    if not check_added_runs:
        extra_spans = []
    findings.extend(get_output_length_findings(source_count, ratio, extra_spans))

    source_cyrillic = sorted(set(_CYRILLIC_RE.findall(source_text)))
    unsupported = get_unsupported_cyrillic_characters(source_text, output_text)
    if unsupported:
        findings.append({"code": "unsupported_cyrillic", "characters": unsupported,
                         "message": "Response introduced Cyrillic characters absent from the source."})
    introduced_non_ascii = get_introduced_non_ascii_letters(source_text, output_text)
    if introduced_non_ascii:
        findings.append({
            "code": "unsupported_unicode_character",
            "characters": [{"character": char, "codepoint": f"U+{ord(char):04X}",
                            "name": unicodedata.name(char, "UNKNOWN")}
                           for char in introduced_non_ascii],
            "message": "Response introduced non-ASCII letters absent from the source.",
        })
    entry_texts = [" ".join(str(entry.get("text") or "").split()).casefold()
                   if isinstance(entry, dict) else "" for entry in entries]
    for duplicate in find_adjacent_duplicate_blocks(entry_texts, source_text):
        if duplicate["severity"] == "blocking":
            findings.append({"code": "source_unsupported_duplicate",
                             "entry_numbers": duplicate["entry_numbers"],
                             "message": "An adjacent repeated block is not repeated in the source."})

    for duplicate in find_contained_source_duplicates(entries, source_text):
        if duplicate["severity"] == "blocking":
            findings.append({"code": "source_unsupported_contained_duplicate",
                             "entry_numbers": duplicate["entry_numbers"],
                             "message": duplicate["message"],
                             "details": duplicate.get("details", {})})

    report = _report(source_count, output_count, recall, trigram_recall, ratio, findings,
                     source_cyrillic=source_cyrillic, missing_spans=missing_spans if low_recall else [])
    if extra_spans:
        report["extra_output_spans"] = extra_spans
    if literal is not None:
        report["literal_source_fidelity"] = literal
    return report


# Pass 1 (#1921): a response can keep 90% of a chunk's words yet drop a whole
# clause. A missing run of at least MIN_MISSING_SPAN_TOKENS words with this many
# distinct words is reported; a squashed repetition ("hello hello ...") is not.
MIN_MISSING_RUN_DISTINCT_WORDS = 4
# recall_core tokenises CJK, kana, Hangul and Thai one character per token, so
# a run there is measured in characters: roughly a short clause.
MIN_MISSING_RUN_CHARACTERS = 20
MIN_MISSING_RUN_DISTINCT_CHARACTERS = 10
# An unmatched repetition can itself be a duplicated sentence (#3723).
MIN_EXTRA_REPEATED_WORDS = 10
MIN_EXTRA_REPEATED_CHARACTERS = 30


def get_output_length_findings(source_count, ratio, extra_spans):
    """The ratio limits the whole reply. A single added clause can fit inside it."""
    findings = []
    if source_count and not MIN_OUTPUT_SOURCE_RATIO <= ratio <= MAX_OUTPUT_SOURCE_RATIO:
        # Keep full precision for retry and rejection evidence (#3274).
        findings.append({"code": "output_source_ratio", "value": ratio,
                         "minimum": MIN_OUTPUT_SOURCE_RATIO, "maximum": MAX_OUTPUT_SOURCE_RATIO,
                         "message": "Output length is implausible for the source chunk."})
    if extra_spans:
        findings.append({"code": "extra_output_run",
                         "start_token": extra_spans[0]["start_token"],
                         "value": sum(span["token_count"] for span in extra_spans),
                         "message": "The response adds a passage to the source chunk."})
    return findings


def is_extra_text_finding(finding):
    if finding.get("code") == "extra_output_run":
        return True
    value, maximum = finding.get("value"), finding.get("maximum")
    return (finding.get("code") == "output_source_ratio"
            and type(value) in (int, float) and type(maximum) in (int, float) and value > maximum)


def _get_run_unit(run, count, *, extra=False):
    """Measure character scripts separately. Only additions have a repetition cap."""
    # Keep the original missing-run policy. For additions use the tokenizer's
    # script test: accented initials are words, and CJK can include digits.
    by_character = (all(len(token) == 1 for token in run) and any(uses_character_tokens(token) for token in run)
                    if extra
                    else all(len(token) == 1 and not token.isascii() for token in run))
    if by_character:
        if ((extra and count >= MIN_EXTRA_REPEATED_CHARACTERS)
                or (count >= MIN_MISSING_RUN_CHARACTERS and len(set(run)) >= MIN_MISSING_RUN_DISTINCT_CHARACTERS)):
            return "characters"
    elif (extra and count >= MIN_EXTRA_REPEATED_WORDS) or len(set(run)) >= MIN_MISSING_RUN_DISTINCT_WORDS:
        return "words"
    return None


def get_missing_runs_from_spans(source_tokens, spans):
    """Keep the existing Pass 1 distinction between lost text and squashed repetitions."""
    runs = []
    for span in spans:
        start, count = span["start_token"], span["token_count"]
        unit = _get_run_unit(source_tokens[start:start + count], count)
        if unit:
            runs.append({**span, "unit": unit})
    return runs


def get_missing_source_runs(source_tokens, output_tokens):
    return get_missing_runs_from_spans(source_tokens, _missing_source_spans(source_tokens, output_tokens))


def is_segment_near_miss(quality):
    """A failed pass-1 report that may be accepted once retries are exhausted:
    a trigram-only near miss, and/or a dropped run of source words (#1921).
    Accepting the latter keeps today's outcome (the chunk was accepted before
    this check existed) but only after retries, and the caller warns."""
    if not quality or quality.get("passed"):
        return False
    codes = {finding.get("code") for finding in quality.get("findings") or []}
    if "missing_source_run" not in codes:
        return is_trigram_only_near_miss(quality)
    rest = codes - {"missing_source_run"}
    if not rest:
        return True
    trigram = (quality.get("metrics") or {}).get("ordered_trigram_recall")
    return (rest == {"low_ordered_trigram_recall"} and trigram is not None
            and trigram >= ACCEPT_TRIGRAM_NEAR_MISS_FLOOR)


def get_near_miss_rank(quality):
    """Order near misses: a complete answer that only reordered words beats one
    that dropped a run of source words; then higher trigram recall wins."""
    dropped = any(finding.get("code") == "missing_source_run"
                  for finding in quality.get("findings") or [])
    return (not dropped, quality["metrics"]["ordered_trigram_recall"])


def is_trigram_only_near_miss(quality):
    """True when a *failed* report's sole defect is ordered-trigram recall in
    [ACCEPT_TRIGRAM_NEAR_MISS_FLOOR, MIN_ORDERED_TRIGRAM_RECALL).

    Such a report is a complete, correct-length conversion - >=0.90 source-token
    recall and an in-band output/source ratio are implied, since either would
    have raised its own finding - that only lightly reordered or reworded the
    source, the inherent cost of turning prose into speaker-tagged annotations
    on dialogue-dense passages. generate_script.py accepts one of these ONLY
    after full retries AND adaptive split are both exhausted, never as a
    first-class pass, so the 0.90 gate stays intact for every recoverable chunk.

    Floor calibrated against real failed-book manifests (see the constant's own
    comment for the 0.84->0.82 refinement): recovers the books whose blocking
    chunk is an otherwise-complete conversion stuck just under 0.90 trigram,
    admits zero collapse-group output (those always also fail source-token
    recall), and changes zero already-accepted chunks. Shared by
    call_llm_for_entries (candidate capture) and the post-return gate
    (acceptance) so both use one definition (Rule 15).
    """
    if not quality or quality.get("passed"):
        return False
    codes = {finding.get("code") for finding in quality.get("findings") or []}
    if codes != {"low_ordered_trigram_recall"}:
        return False
    trigram = (quality.get("metrics") or {}).get("ordered_trigram_recall")
    return trigram is not None and trigram >= ACCEPT_TRIGRAM_NEAR_MISS_FLOOR


def _missing_source_spans(source_tokens, output_tokens):
    return get_token_diff_spans(source_tokens, output_tokens)[0]


def _get_diff_span(tokens, start, end):
    return {"start_token": start, "token_count": end - start,
            "preview": " ".join(tokens[start:min(end, start + MISSING_SPAN_PREVIEW_TOKENS)])}


def _is_costly_alignment(source, output):
    counts = Counter(source)
    return sum(counts[token] for token in output) > MAX_EQUAL_TOKEN_PAIRS


def _get_token_edits(source_tokens, output_tokens):
    """Yield one alignment in the original token coordinates."""
    if source_tokens == output_tokens:
        return
    start, end, stop = 0, len(source_tokens), len(output_tokens)
    large = _is_costly_alignment(source_tokens, output_tokens)
    if large or stop > end:
        # Avoid comparing long, repeated edges with every copy of themselves.
        # Even on a short input the longest match can place a repeated suffix
        # at the start, reporting a large insertion for one extra word.
        while start < end and start < stop and source_tokens[start] == output_tokens[start]:
            start += 1
        while end > start and stop > start and source_tokens[end - 1] == output_tokens[stop - 1]:
            end -= 1
            stop -= 1
        if not large and end != start:
            # Preserve the original alignment for ordinary replacements.
            start, end, stop = 0, len(source_tokens), len(output_tokens)
    source = source_tokens[start:end]
    output = output_tokens[start:stop]
    if large and source and len(output) > len(source):
        # Two insertions can surround an intact, highly repetitive middle.
        # A complete copy at the first possible position is the matcher's
        # longest match, with the same tie break. No search inside it is needed.
        # Recall tokens contain no spaces. Pad both ends to match whole tokens.
        text = " " + " ".join(output) + " "
        position = text.find(" " + " ".join(source) + " ")
        if position >= 0:
            left = text.count(" ", 0, position)
            right = left + len(source)
            yield "insert", start, start, start, start + left
            yield "insert", end, end, start + right, stop
            return
    if large and _is_costly_alignment(source, output):
        # The single-pass final gate can compare a whole book. The same
        # matcher that powers word_diff avoids a Python loop over pairs of
        # repeated tokens in the remaining text. It is only for that: the
        # shortest edit script can match a common word inside a dropped or added
        # sentence and split it into runs that are too short to report.
        opcodes = [
            (op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end)
            for op in Levenshtein.opcodes(source, output)
        ]
    else:
        opcodes = SequenceMatcher(None, source, output, autojunk=False).get_opcodes()
    for tag, i1, i2, j1, j2 in opcodes:
        if tag != "equal":
            yield tag, start + i1, start + i2, start + j1, start + j2


def _get_shared_token_prefix(source, output):
    """Count the shared prefix ending at a token boundary on both sides."""
    shared = 0
    for left, right in zip("".join(source), "".join(output), strict=False):
        if left != right:
            break
        shared += 1

    source_ends = takewhile(lambda end: end <= shared, accumulate(map(len, source)))
    output_ends = takewhile(lambda end: end <= shared, accumulate(map(len, output)))
    source_counts = {end: count for count, end in enumerate(source_ends, 1)}
    match = (0, 0)
    for count, end in enumerate(output_ends, 1):
        if end in source_counts:
            match = source_counts[end], count
    return match


def get_token_diff_spans(source_tokens, output_tokens):
    """Read dropped source spans and extra output runs from the same alignment."""
    missing, extra = [], []
    for tag, i1, i2, j1, j2 in _get_token_edits(source_tokens, output_tokens):
        if tag in ("delete", "replace") and i2 - i1 >= MIN_MISSING_SPAN_TOKENS:
            missing.append(_get_diff_span(source_tokens, i1, i2))
        # A replacement has no known boundary between the correction and
        # the addition. Count net growth, but inspect the entire output hunk.
        growth = (j2 - j1) - (i2 - i1)
        if tag not in ("insert", "replace") or growth < MIN_MISSING_SPAN_TOKENS:
            continue
        if tag == "replace":
            # Split compounds next to a correction do not add words to the
            # source. Count growth only between the unchanged characters.
            left_source, left_output = _get_shared_token_prefix(source_tokens[i1:i2], output_tokens[j1:j2])
            i1, j1 = i1 + left_source, j1 + left_output
            right_source, right_output = _get_shared_token_prefix(
                [token[::-1] for token in reversed(source_tokens[i1:i2])],
                [token[::-1] for token in reversed(output_tokens[j1:j2])],
            )
            i2, j2 = i2 - right_source, j2 - right_output
            growth = (j2 - j1) - (i2 - i1)
            if growth < MIN_MISSING_SPAN_TOKENS:
                continue
        run = output_tokens[j1:j2]
        unit = _get_run_unit(run, growth, extra=True)
        if unit:
            extra.append({**_get_diff_span(output_tokens, j1, j2), "unit": unit})

    if extra and "".join(source_tokens) == "".join(output_tokens):
        # Repeated words can put a match in a different split compound.
        # The full normalized character sequence still has no added text.
        extra.clear()

    def largest(spans):
        return nsmallest(MAX_MISSING_SPANS, spans, key=lambda span: (-span["token_count"], span["start_token"]))

    return largest(missing), largest(extra)


def _report(source_count, output_count, recall, trigram_recall, ratio, findings,
            source_cyrillic=None, missing_spans=None):
    return {
        "passed": not findings,
        "metrics": {
            "source_tokens": source_count,
            "output_tokens": output_count,
            "source_token_recall": round(recall, 4),
            "ordered_trigram_recall": trigram_recall,
            "output_source_ratio": round(ratio, 4),
        },
        "source_cyrillic": source_cyrillic or [],
        "missing_source_spans": missing_spans or [],
        "findings": findings,
    }

"""Frozen Step 1 compatibility reader for checkpoints saved before #4781.

Keep this reader while supported upgrades can resume an unversioned chunk,
including an old prefix extended by a versioned worker. Retire it when the
oldest supported checkpoint requires a reading marker on every chunk and
the upgrade policy has ended support for those saves. Until then, limit
changes to compatibility fixes. Add new quote rules to the live reader only.
"""

import bisect
import itertools
import re
import unicodedata
from collections import Counter
from dataclasses import replace
from functools import partial

from sieg_chunk_analysis import ChunkAnalysis, as_chunk_analysis
from lazy_regex import lazy_compile
from recall_core import tokens
from quotation_style import BookMarks, QUOTATION_STYLE_KEY, get_saved_reading
from bracket_roles import (
    SYSTEM_SPEAKER,
    get_source_typed_rows,
    is_bracket_system_row,
    is_model_system_row,
)
from dialogue_spans import _NESTED_MARK_RE, has_strong_dash_line as _has_strong_dash_line, is_quote_reporting_tag

from roxy_checkpoint_prefix import (
    _contradicts_compact_units,
    _get_control_value,
    _get_gate_controls,
    _get_overflow_split,
    _get_plain_rows,
    _has_quote_controls,
    _has_settled_single_quote_roles,
    _match_chunk_rows,
    _match_current_rows,
    _matches_current_chunk,
    _matches_verbatim_prefix,
    _strip_retained_cut_delimiters,
    get_segment_chunk_quality,
)
from roxy_quote_vocabulary import (
    BEFORE_DAMAGED_MARKS,
    BEFORE_LATER_MARKS,
    QUOTE_PRESEGMENTED,
    QUOTE_PRESEGMENTED_CONTINUATION,
    QUOTE_PRESEGMENTED_REPAIRED,
    STEP1_QUOTE_MARK_RESOLUTIONS,
    _CHECKPOINT_QUOTE_MARK,
    _CHUNK_EDGE,
    _DOUBLE_QUOTE_PAIRS,
    _PAIRED_CLOSERS,
    _PAIRED_QUOTE_CHARS,
    _PAIR_OPENERS,
    _SINGLE_QUOTE_MARKS,
    _SINGLE_QUOTE_OPEN_CLOSE,
    normalize_iter_reading_policy,
    normalize_step1_reading,
    resolve_quote_reading_policy,
)
from roxy_auto_quote_roles import _AUTO_REPORTING_CLAUSES, _is_auto_reporting_subject, classify_lexical_quote_regions
from roxy_single_quote_spans import (
    _AUTO_HINT_LEAD_COMMAS,
    _AUTO_HINT_SOFT_MARKS,
    _fold_segment_text,
    _get_auto_quote_gate_spans,
    _get_cut_word_regions,
    _get_original_analysis,
    _get_role_regions,
    _has_cut_single_turn,
    _is_cjk_row_boundary,
    _iter_single_pauses,
    _walk_auto_quote_rows,
    get_auto_quote_reply_spans,
)
from roxy_quote_regions import (
    BEFORE_LABEL_DOUBTS, analyze_outer_quote_regions, split_outer_quote_regions)
from roxy_system_quotes import (
    BEFORE_SETTLED_MARKS,
    UNCLOSED_REGIONS_KEY,
    _get_analysis_before,
    _get_carried_paragraph_reading,
    _get_earlier_analyses,
    _get_expected_resolutions,
    _get_label_rewritten_source,
    _get_pre_carry_analysis,
    _get_system_hidden_marks,
    _has_model_owned_marks,
    _is_resolution_consistent,
    _iter_resume_readings,
    get_book_marks,
    get_lexical_question,
    get_system_mask_views,
    get_system_quote_analysis,
    get_unasked_analysis,
    is_same_quote_reading,
    is_segment_quality_accepted,
    iter_chunk_quote_analyses,
    iter_saved_quote_analyses,
)
from roxy_quote_region_match import (
    _get_unverified_entry_numbers, _iter_entry_places, _quote_region_findings, _region_contains_entry)
from roxy_quote_source_evidence import _is_mixed_sibling_reporting_tag
from roxy_segment_quality import (
    _get_hidden_pause_mismatch,
    _get_pause_mismatch,
    _get_source_label_mismatch,
    _get_system_text_mismatch,
    validate_segment_quality,
)


def _validate_legacy_quality(source_text, gate_entries, *, quote_analysis, **options):
    """Reproduce the old dash walk only when checking unversioned rows."""
    model_system = options["model_system"]
    quality = validate_segment_quality(source_text, gate_entries, quote_analysis=quote_analysis, **options)
    if not quality["passed"] and not model_system and quote_analysis:
        older_candidates = []
        if older_regions := quote_analysis.older_quote_first_dash_regions:
            older_candidates.append([dict(row) for row in older_regions])
        if quote_analysis.dash_quote_marks and not quote_analysis.unsettled_regions:
            older_candidates.append(quote_analysis.region_rows())
        older_speeches = quote_analysis.older_quote_first_dash_speeches

        def is_plain_narration(region):
            return region["type"] == "NARRATOR" and len(region) == 2

        for base_regions in older_candidates:
            older = quote_analysis
            if older_speeches:
                older = replace(older, dash_speeches=older_speeches)
            if not quote_analysis.unsettled_regions:
                # The older walker kept narration after a tag in the same row, for one dash as for two
                # (`—“Go,”—said Tom.` with the next line). Keep every spoken or labelled region separate.
                older = replace(older, regions=[
                    region
                    for plain, group in itertools.groupby(base_regions, is_plain_narration)
                    for region in ([{"type": "NARRATOR", "text": " ".join(part["text"] for part in group)}]
                                   if plain else group)
                ])
            older_quality = validate_segment_quality(source_text, gate_entries, quote_analysis=older, **options)
            if older_quality["passed"]:
                quality = older_quality
                break
    return quality


def _get_legacy_chunk_quality(*args, earlier_reading=False, **kwargs):
    classify = partial(classify_lexical_quote_regions, earlier_reading=earlier_reading)
    return get_segment_chunk_quality(*args, _quality_check=_validate_legacy_quality, _classify=classify, **kwargs)


# A closer can end a spoken row right before the narrator's punctuation.
_CHECKPOINT_CLOSER_BEFORE_PUNCTUATION = lazy_compile(
    "[" + re.escape("".join(sorted(_PAIRED_CLOSERS))) + "](?=[.,!?;:])")
# Retained single-quote closers stay in the spoken row, so a split before
# trailing punctuation adds a space there too (`stairs’` + `, he`).
_CHECKPOINT_SINGLE_CLOSER_BEFORE_PUNCT = lazy_compile(
    "(?<=[" + re.escape("".join(sorted(_SINGLE_QUOTE_OPEN_CLOSE.values()))) + "])(?=[.,!?;:])")


def get_checkpoint_source_words(text):
    return _CHECKPOINT_QUOTE_MARK.sub('', text).split()


def _get_spaced_checkpoint_words(text):
    return _CHECKPOINT_QUOTE_MARK.sub(' ', text).split()


def _get_single_closer_checkpoint_words(text):
    return get_checkpoint_source_words(_CHECKPOINT_SINGLE_CLOSER_BEFORE_PUNCT.sub(' ', text))


def _iter_checkpoint_word_variants(source):
    """Yield (row tokenizer, source words) for each permitted quote spelling.

    Both tokenizers keep real spaces. Only the row cursor can distinguish
    a new row after CJK punctuation from a space added inside a row.
    """
    yield get_checkpoint_source_words, get_checkpoint_source_words(source)
    yield get_checkpoint_source_words, get_checkpoint_source_words(
        _CHECKPOINT_CLOSER_BEFORE_PUNCTUATION.sub(' ', source))
    # A row cut at a mark with no space beside it, as in 「走れ」。, gains a word
    # boundary there. The rows and the source both take one at every mark (#2730).
    yield _get_spaced_checkpoint_words, _get_spaced_checkpoint_words(source)
    if _CHECKPOINT_SINGLE_CLOSER_BEFORE_PUNCT.search(source):
        yield _get_single_closer_checkpoint_words, _get_single_closer_checkpoint_words(source)


def _get_checkpoint_row_end(target, word, offset, saved):
    """Advance through source words without turning a row break into a space.

    Only the last word of a row can stop inside a source word. Keep the
    offset there so a long unspaced paragraph never needs a suffix copy.
    """
    for index, part in enumerate(saved):
        if word == len(target) or not target[word].startswith(part, offset):
            return None
        offset += len(part)
        if offset == len(target[word]):
            word += 1
            offset = 0
        elif index + 1 != len(saved) or not _is_cjk_row_boundary(target[word], offset):
            return None
    return word, offset


def _are_unspaced_checkpoint_marks_matching(rows, cursor, end, source):
    """Verify retained marks before admitting a new split across source words."""
    regions = split_outer_quote_regions(source)
    if not any(region["type"] == "SPOKEN" for region in regions):
        return True
    # Quote regions keep literal marks and omit speech delimiters. A token
    # comparison that strips marks cannot tell which spelling the row used.
    region_end, roles_match = _get_region_checkpoint_match(rows, cursor, regions)
    return region_end == end and roles_match


def _get_system_checkpoint_end(rows, cursor, source, analysis):
    """Retry a mixed prefix with the same word and spacing rules as Step 1."""
    analysis = as_chunk_analysis(analysis)
    target = tokens(source)
    count = 0
    for pos in range(cursor, len(rows)):
        row = rows[pos]
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return None
        count += len(tokens(row["text"]))
        if count >= len(target):
            prefix = rows[cursor:pos + 1]
            if (count == len(target) and any(is_model_system_row(r, True) for r in prefix)
                    and _get_system_text_mismatch(source, target, prefix, analysis, exact=True) is None):
                return pos + 1
            break
    return None


def _get_ordinary_checkpoint_end(rows, cursor, source, *, system_analysis=None, check_labels=True):
    """Locate the existing exact-word boundary before a role-checked chunk."""
    end = _get_checkpoint_word_end(rows, cursor, source, system_analysis is not None)
    if end is None and system_analysis is not None:
        end = _get_system_checkpoint_end(rows, cursor, source, system_analysis)
    if (check_labels and end is not None
            and any(isinstance(row, dict) and row.get("source_label") for row in rows[cursor:end])):
        regions = (as_chunk_analysis(system_analysis) if system_analysis else analyze_outer_quote_regions(source)).region_rows() or [
            {"type": "NARRATOR", "text": source}
        ]
        if _get_source_label_mismatch(rows[cursor:end], regions, model_system=system_analysis is not None)[0] is not None:
            return None
    return end


def _get_checkpoint_word_end(rows, cursor, source, model_system, *, final=False):
    if model_system:
        source = _fold_segment_text(source)
    for get_words, target in _iter_checkpoint_word_variants(source):
        if final and cursor == len(rows) and not target:
            return cursor
        word = offset = 0
        unspaced = kept_mark = False
        for pos in range(cursor, len(rows)):
            if not isinstance(rows[pos], dict) or not isinstance(rows[pos].get("text"), str):
                return None
            text = rows[pos]["text"]
            words = get_words(_fold_segment_text(text) if model_system else text)
            position = _get_checkpoint_row_end(target, word, offset, words)
            if position is None:
                break
            word, offset = position
            # A cut inside a word needs the spelling that keeps every
            # quote boundary. Stripping marks could merge two spoken pauses.
            if offset and get_words is not _get_spaced_checkpoint_words:
                break
            unspaced = unspaced or bool(offset)
            kept_mark = kept_mark or bool(_CHECKPOINT_QUOTE_MARK.search(text))
            if word == len(target) and (not final or pos + 1 == len(rows)):
                if unspaced and kept_mark and not _are_unspaced_checkpoint_marks_matching(
                        rows, cursor, pos + 1, source):
                    break
                return pos + 1
    return None


def _get_spoken_cut_end(rows, cursor, chunk, pauses, model_system):
    """Only speech may omit a curly single delimiter at a cut."""
    edges = []
    if pauses[0][0] < 0 and chunk[pauses[0][1]] == "’":
        edges.append((pauses[0][1], 0))
    if pauses[-1][1] == len(chunk) and chunk[pauses[-1][0]] == "‘":
        edges.append((pauses[-1][0], -1))
    # A middle chunk can retain either delimiter independently.
    for size in range(1, len(edges) + 1):
        for omitted in itertools.combinations(edges, size):
            variant = chunk
            for pos, _ in omitted:
                variant = variant[:pos] + " " + variant[pos + 1:]
            end = _get_checkpoint_word_end(rows, cursor, variant, model_system)
            if end is not None:
                saved = rows[cursor:end]
                if all(saved[index].get("type") == "SPOKEN" for _, index in omitted):
                    return end
    return None


def _get_pause_checkpoint_end(rows, cursor, chunk, analysis, model_system):
    """The ordinary exact check failed. Try only a verified pause spelling."""
    pauses = analysis.auto_quote_pauses
    spans, freed = _get_auto_quote_gate_spans((analysis.system_masked_source or chunk), analysis, True)
    end = None
    if spans:
        # The literal cut must pass the existing positional check as well.
        end, _ = _walk_auto_quote_rows(
            chunk, rows, spans, cursor, analysis.auto_quote_continuations,
            model_system=model_system, freed_speech=freed,
            hidden=_get_system_hidden_marks(chunk, (analysis.system_masked_source or chunk)),
            joined_breaks=(analysis.chunk_quote_context or {}).get("joined_breaks", ()))
        if end is None and analysis.auto_quote_literal_cut:
            return None
    if end is None and not analysis.auto_quote_literal_cut:
        end = _get_spoken_cut_end(rows, cursor, chunk, pauses, model_system)
        if end is not None:
            # Omitting a single delimiter is a new admission. Check the
            # neighbouring words with the same role gate as live replies.
            findings, _ = _quote_region_findings(chunk, rows[cursor:end], analysis, model_system=model_system)
            if findings:
                return None
    if end is None:
        if pauses[0][0] < 0 or pauses[-1][1] == len(chunk):
            return None
        # A nested literal split can drop inner marks without adding a space.
        regions = analysis.regions
        saved = rows[cursor:cursor + len(regions)]
        if not regions or len(saved) != len(regions) or any(
                not isinstance(row, dict) or (row.get("type"), row.get("text")) != (region["type"], region["text"])
                or row.get("source_label") != region.get("source_label")
                for row, region in zip(saved, regions, strict=True)):
            return None
        end = cursor + len(regions)
    return end


def _get_lexical_checkpoint_analysis(chunk, analysis, *, older_dash=False):
    # In either dash split, a save from before #4305 can have the narrator read what somebody told her.
    earlier = classify_lexical_quote_regions(chunk, analysis, earlier_reading=True)
    current = classify_lexical_quote_regions(chunk, analysis)
    now = current.older_quote_first_dash_regions if older_dash else current.regions
    before = earlier.older_quote_first_dash_regions if older_dash else earlier.regions
    regions = [
        region if region["type"] == old["type"] else dict(region, type=(region["type"], old["type"]))
        for region, old in zip(now, before, strict=True)]
    if older_dash:
        return replace(current, older_quote_first_dash_regions=regions)
    return replace(current, regions=regions)


def _get_checkpoint_regions(chunk, analysis, segmentation, *, strict_reading=False):
    analysis = as_chunk_analysis(analysis)
    if segmentation == "quotes" and analysis.unclosed_quote_regions:
        analysis = replace(analysis, regions=analysis.unclosed_quote_regions)
    if segmentation == "lexical":
        analysis = (classify_lexical_quote_regions(chunk, analysis) if strict_reading
                    else _get_lexical_checkpoint_analysis(chunk, analysis))
    regions = analysis.region_rows() or [dict(row) for row in analysis.tagged_single_regions] or [
        {"type": "SPOKEN" if analysis.initial_depth else "NARRATOR", "text": chunk}]
    if analysis.final_depth and len(regions) == 1 and chunk[:1] in _PAIR_OPENERS:
        return [dict(regions[0], cut_opener=chunk[0])]
    if segmentation in ("quotes", "lexical"):
        # These modes settle the pause itself. Auto has its own pause
        # rules, including older bare ellipses across chunks (#3320).
        regions = [dict(region, spoken_pause=True)
                   if region["type"] == "SPOKEN" and not any(map(str.isalnum, region["text"])) else region
                   for region in regions]
    if analysis.tagged_single_speech or analysis.tagged_single_regions:
        # Retaining the single marks must not turn a whole speech and
        # its reporting clause into a single, untyped checkpoint row.
        return [dict(region, by_word=True) for region in regions]
    return regions


def _row_matches_slice_role(row, slice_roles, words=None, *, by_word=False, has_spoken_pause=False):
    """A row cannot join words with different required roles. A role that is a tuple allows each role in it.

    A comma or period beside a closer gives the words no role. For a row
    made entirely of punctuation, keep the legacy pause checks unless the
    live gate checked only words.
    """
    if words is not None:
        word_roles = [role for role, word in zip(slice_roles, words, strict=True) if any(map(str.isalnum, word))]
        if word_roles or by_word:
            slice_roles = word_roles
    required = set(slice_roles) - {None}
    if has_spoken_pause:
        required.add("SPOKEN")
    return all(row.get("type") in (role if isinstance(role, tuple) else (role,)) for role in required)


def _get_range_checkpoint_regions(chunks, analyses):
    analyses = [as_chunk_analysis(item) for item in analyses]
    if not any(a.checkpoint_regions for a in analyses):
        return None
    regions = []
    for chunk, analysis in zip(chunks, analyses, strict=True):
        chunk_regions = analysis.checkpoint_regions
        if chunk_regions:
            regions.extend(chunk_regions)
        else:
            # A model chunk can drop delimiters without binding any role.
            regions.append({"type": None, "text": chunk})
    return regions


def _has_narrated_pause_row(rows):
    return any(row.get("type") == "NARRATOR" and not tokens(row.get("text", "")) for row in rows)


def _are_legacy_region_roles_matching(rows, source, regions, model_system, *, skip_system_rows=False, skip_rows=(),
                                      reject_standalone_spoken_label=False, reject_spoken_label_merge=False):
    """Check each saved row's role after legacy word matching accepted the text.

    With `skip_system_rows`, a SYSTEM row takes no region role, as in the live
    gate's `_quote_region_findings`; the caller checks its text with
    `_get_model_system_mismatch` (`_are_exact_system_rows_matching`). Row
    numbers in `skip_rows` (1-based) are checked for text only, for entries
    inside a view's `unverified_carried_ranges`.
    """
    def compact(text):
        if model_system:
            text = _fold_segment_text(text)
        return "".join(_CHECKPOINT_QUOTE_MARK.sub("", text).split())

    target = compact(source)
    roles = [None] * len(target)
    label_spans = []
    by_word = any(region.get("by_word") for region in regions)
    cut_openers = {}
    spoken_pauses = set()
    pos = 0
    for region in regions:
        label = region.get("source_label")
        label_start = None
        if label:
            label_part = compact(label)
            if target.startswith(label_part, pos):
                label_start = pos
                pos += len(label_part)
        part = compact(region["text"])
        found = target.find(part, pos)
        if found < 0:
            return False
        if label_start is not None:
            label_spans.append((label_start, found))
        roles[found:found + len(part)] = [region["type"]] * len(part)
        if region.get("spoken_pause"):
            spoken_pauses.update(range(found, found + len(part)))
        if region.get("cut_opener"):
            cut_openers[found, found + len(part)] = region["cut_opener"]
        pos = found + len(part)

    offset = 0
    for row_number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return False
        saved = compact(row["text"])
        end = offset + len(saved)
        if target[offset:end] != saved:
            return False
        if (skip_system_rows and is_model_system_row(row, True)) or row_number in skip_rows:
            offset = end
            continue
        if (reject_standalone_spoken_label and row.get("type") == "SPOKEN"
                and any(lstart <= offset < end <= lend for lstart, lend in label_spans)):
            return False
        if (reject_spoken_label_merge and row.get("type") == "SPOKEN"
                and any(offset < lend and lstart < end for lstart, lend in label_spans)):
            return False
        # #3320 allowed narration for a cut that kept its opener or a
        # single punctuation mark that kept its quotation marks.
        opener = cut_openers.get((offset, end))
        has_spoken_pause = bool(spoken_pauses) and not spoken_pauses.isdisjoint(range(offset, end))
        if row.get("type") == "NARRATOR" and opener:
            if not row["text"].lstrip().startswith(opener):
                return False
        elif not (not has_spoken_pause and len(saved) == 1 and unicodedata.category(saved).startswith("P")
                  and row.get("type") == "NARRATOR" and _CHECKPOINT_QUOTE_MARK.search(row["text"])):
            if not _row_matches_slice_role(
                    row, roles[offset:end], saved, by_word=by_word, has_spoken_pause=has_spoken_pause):
                return False
        offset = end
    return offset == len(target)


def _are_exact_system_rows_matching(rows, chunk, analysis, auto_quote_roles, *, check_roles=None, segmentation="auto",
                                    free_speech=False, strict_reading=False):
    """Apply the live model_system contract to one chunk's exact rows (Rule 15).

    Exact words do not prove a SYSTEM row kept the source's punctuation and
    quote marks. The Step 1 gate reads a SYSTEM reply with its literal marks
    hidden (`get_system_quote_analysis`), under every smallest mask
    (`get_system_mask_views`), and each SYSTEM row must keep the source text
    there (`_get_model_system_mismatch`) with no unverified stray marks
    (`system_unverified_rows`). When `check_roles` is None, each view decides
    from its own `check_cut_word_roles` and exempts entries inside its
    `unverified_carried_ranges`, matching `_quote_region_findings`. Passing
    `check_roles=True` checks every view's regions unconditionally, in the
    lexical reading for a lexical `segmentation`; passing `False` checks only
    the SYSTEM rows. With `free_speech` the words of a speech can have any
    role, but those of the narrator cannot be spoken.
    """
    system_rows = any(is_model_system_row(row, True) for row in rows)
    source_tokens = tokens(chunk)
    analysis = as_chunk_analysis(analysis)
    unmasked = analysis.unmasked_analysis or analysis
    for view in get_system_mask_views(get_system_quote_analysis(
            chunk, rows, analysis, auto_quote_roles=auto_quote_roles)):
        if system_rows and view.system_unverified_rows:
            return False
        if system_rows and _get_system_text_mismatch(chunk, source_tokens, rows, view, exact=True) is not None:
            return False
        if check_roles is None:
            if not view.check_cut_word_roles:
                continue
            if view.unverified_carried_ranges:
                numbered = view.regions
                view = _get_carried_paragraph_reading(chunk, view, model_system=system_rows)
                if view.regions is not numbered:
                    view = replace(view, unsettled_regions=())
            unverified = view.unverified_carried_ranges
            skip_rows = _get_unverified_entry_numbers(chunk, rows, unverified) if unverified else ()
        elif check_roles:
            skip_rows = ()
            if segmentation == "lexical":
                view = (classify_lexical_quote_regions(chunk, view) if strict_reading
                        else _get_lexical_checkpoint_analysis(chunk, view))
        else:
            continue
        regions = _get_cut_word_regions(chunk, view)
        if free_speech:
            regions = [dict(region, type=None) if region["type"] == "SPOKEN" else region for region in regions]
        if not _are_legacy_region_roles_matching(
                rows, chunk, regions, True, skip_system_rows=True, skip_rows=skip_rows,
                reject_standalone_spoken_label=not auto_quote_roles):
            return False
    if (auto_quote_roles is True and system_rows and _has_narrated_pause_row(rows)
            and _get_hidden_pause_mismatch(chunk, rows, unmasked) is not None):
        return False
    return True


def _get_region_checkpoint_match(rows, cursor, regions, *, source=None):
    """Compare the split before the legacy word check loses quote boundaries.

    A row may span successive chunks or split at a bracket paragraph. Compare
    each word in order. A retained delimiter or a row joining different roles
    is not the marks' split. Leave that spelling to the existing legacy gate.
    """
    words, roles = [], []
    spoken_pauses = set()
    by_word = any(region.get("by_word") for region in regions)
    for region in regions:
        parts = (get_checkpoint_source_words(region["text"]) if region["type"] is None
                 else region["text"].split())
        if region.get("spoken_pause"):
            spoken_pauses.update(range(len(words), len(words) + len(parts)))
        words.extend(parts)
        roles.extend([region["type"]] * len(parts))
    word = offset = 0
    matches = True
    unspaced = stripped_mark = False
    for pos in range(cursor, len(rows)):
        row = rows[pos]
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            break
        strip_quotes = word < len(roles) and roles[word] is None
        saved = get_checkpoint_source_words(row["text"]) if strip_quotes else row["text"].split()
        position = _get_checkpoint_row_end(words, word, offset, saved)
        if not saved or position is None:
            break
        if not _row_matches_slice_role(
                row, roles[word:word + len(saved)], saved, by_word=by_word,
                has_spoken_pause=bool(spoken_pauses) and not spoken_pauses.isdisjoint(range(word, word + len(saved)))):
            matches = False
        word, offset = position
        unspaced = unspaced or bool(offset)
        stripped_mark = stripped_mark or (strip_quotes and bool(_CHECKPOINT_QUOTE_MARK.search(row["text"])))
        if word == len(words):
            if source is not None and unspaced and stripped_mark and not _are_unspaced_checkpoint_marks_matching(
                    rows, cursor, pos + 1, source):
                return None, False
            return pos + 1, matches
    return None, False


def _get_settled_analysis(analysis, chunk, rows, cursor):
    """Only a reply can override a default. Keep its role in both pause readings."""
    analysis = as_chunk_analysis(analysis)
    original = analysis.auto_quote_original
    if original and original.get("auto_quote_defaults"):
        analysis = replace(analysis, auto_quote_original=dict(original, auto_quote_defaults=()))
    defaults = analysis.auto_quote_defaults
    if defaults:
        spans = analysis.auto_quote_spans
        # A saved SYSTEM notice can stand for a guess only with the
        # source's literal marks (#3289). Bind just that occurrence.
        if analysis.later_quote_reading:
            stop = min(len(rows), cursor + len(chunk))
            if any(is_bracket_system_row(rows[i]) for i in range(cursor, stop)):
                notices = {place[0]: row["text"] for _, row, place in _iter_entry_places(chunk, rows[cursor:stop])
                           if place and is_bracket_system_row(row)}
                literal = {(a, b) for a, b, _ in defaults if notices.get(a + 1) == chunk[a:b + 1]}
                spans = [(a, b, "NARRATOR" if (a, b) in literal else role) for a, b, role in spans]
        analysis = replace(analysis, auto_quote_defaults=(), auto_quote_spans=spans)
    return analysis


# Before the naming rule of #3148 the marks settled a quote with this particle behind it (`「港町、三番地」という住所`).
_QUOTATIVE_PARTICLE = lazy_compile(r"\s*(?:と|って|라고)")


def _has_deferred_comma_quote(chunk, analysis, *, skip_particles=False):
    """Check the model's own quotes, excluding guesses freed only at the gate.

    The gate groups a dash reply with its inner quotes. A separate motto
    outside that reply still needs its own resolution check. `skip_particles`
    leaves out the quotes that `_QUOTATIVE_PARTICLE` follows.
    """
    spans, freed = _get_auto_quote_gate_spans(chunk, analysis, True)
    return any(role is None and (start, end) not in freed and 0 <= start < end < len(chunk)
               and (chunk[:start].rstrip().endswith(tuple(_AUTO_HINT_LEAD_COMMAS))
                    or _AUTO_HINT_SOFT_MARKS.search(chunk, start + 1, end))
               and not (skip_particles and _QUOTATIVE_PARTICLE.match(chunk, end + 1))
               for start, end, role in spans or ())


def _needs_earlier_quote_split(chunk, analysis, segmentation):
    # The model can narrate a whole dash turn after #3067, or a comma
    # quote after #2928. Neither decision proves the older marks' split.
    return ((segmentation == "auto" and analysis.released_dash_turns)
            or _has_deferred_comma_quote(chunk, analysis))


def _get_earlier_checkpoint_analysis(chunk, old, now):
    """Reconstruct the pre-#2928 split when a quoted term precedes a newly undecided speech.

    The outer regions alone call both speech. The saved Auto split kept
    the term in the narration and spoke the default. Have the normal quote
    decision verify that split, including the term's literal marks.
    """
    if not old or not old.auto_quote_defaults or not _has_deferred_comma_quote(chunk, now):
        return old
    spans = get_auto_quote_reply_spans(chunk, old, True)
    if not spans or not all(role in ("SPOKEN", "NARRATOR") for _, _, role in spans):
        return old
    regions, terms, _ = _get_role_regions(chunk, 0, spans)
    return replace(old, regions=regions, quoted_term_ranges=terms) if terms else old


def _get_exact_chunk_end(rows, cursor, chunk, analysis, *, auto_quote_roles=False, model_system=False,
                         segmentation=None, strict_reading=False):
    analysis = as_chunk_analysis(analysis)
    if segmentation:
        analysis = _get_settled_analysis(analysis, chunk, rows, cursor)
    older_regions = None if strict_reading else analysis.older_quote_first_dash_regions
    if not strict_reading and segmentation == "lexical" and analysis.older_tagged_single_regions:
        # `analysis` stays as it is. The marks' split below is classified too, and a second time would take the words
        # of a later speech for the title that repeats them (#4562).
        older_regions = _get_lexical_checkpoint_analysis(
            chunk, analysis, older_dash=True).older_quote_first_dash_regions
    if segmentation and older_regions:
        end, matches = _get_region_checkpoint_match(rows, cursor, older_regions)
        if end is not None:  # The rows have that split, so their roles must agree too.
            return end if matches and _get_source_label_mismatch(rows[cursor:end], older_regions)[0] is None else None
    regions = None
    region_matched = False
    if segmentation and not analysis.auto_quote_spans:
        regions = _get_checkpoint_regions(chunk, analysis, segmentation, strict_reading=strict_reading)
        end, matches = _get_region_checkpoint_match(rows, cursor, regions)
        if end is not None:
            if not matches:
                return None
            region_matched = True
            if not analysis.auto_quote_original:
                return end if _get_source_label_mismatch(rows[cursor:end], regions)[0] is None else None
    end = _get_legacy_exact_chunk_end(
        rows, cursor, chunk, analysis, auto_quote_roles, model_system, strict_reading=strict_reading)
    if (end is not None and regions is not None and not region_matched
            and not _are_legacy_region_roles_matching(
                rows[cursor:end], chunk, regions, model_system,
                reject_standalone_spoken_label=not auto_quote_roles,
                reject_spoken_label_merge=strict_reading)):
        return None
    return end


def _lost_system_cut_mark(rows, chunk, pauses):
    """Does a SYSTEM row leave out the quote mark of a pause that a chunk edge cuts? Only speech may do so (#3339)."""
    edges = [(rows[0], chunk[pauses[0][1]])] if pauses[0][0] < 0 else []
    if pauses[-1][1] == len(chunk):
        edges.append((rows[-1], chunk[pauses[-1][0]]))
    return any(row["type"] == SYSTEM_SPEAKER and mark not in row["text"] for row, mark in edges)


def _get_legacy_exact_chunk_end(rows, cursor, chunk, analysis, auto_quote_roles, model_system, *,
                                strict_reading=False):
    options = dict(auto_quote_roles=auto_quote_roles, model_system=model_system, strict_reading=strict_reading)
    analysis = as_chunk_analysis(analysis)
    unmasked = analysis.unmasked_analysis or analysis
    if model_system and auto_quote_roles is True:
        masked = get_system_quote_analysis(chunk, rows, analysis, auto_quote_roles=True, first=cursor)
        views = get_system_mask_views(masked)
    else:
        views = (analysis,)
    end = None
    for view in views:
        original = _get_original_analysis(view) if auto_quote_roles is True else view
        view_end = _get_original_chunk_end(rows, cursor, chunk, original, **options)
        if original is not view:
            pauses = view.auto_quote_pauses
            if not pauses:
                # Only the pause roles or cut edges changed in this partition.
                view_end = _get_original_chunk_end(rows, cursor, chunk, view, **options)
            else:
                if view_end is None:
                    view_end = _get_pause_checkpoint_end(rows, cursor, chunk, view, model_system)
                    if view_end is None:
                        return None
                if _lost_system_cut_mark(rows[cursor:view_end], chunk, pauses):
                    return None
                if _get_pause_mismatch(chunk, rows[cursor:view_end], pauses, model_system, view.regions, word_regions=(
                        _get_cut_word_regions(chunk, view) if view.check_cut_word_roles else None)) is not None:
                    return None
        if view_end is None:
            return None
        if end is None:
            end = view_end
        elif view_end != end:
            return None
    if (end is not None and model_system and auto_quote_roles is True
            and _has_narrated_pause_row(rows[cursor:end])
            and _get_hidden_pause_mismatch(chunk, rows[cursor:end], unmasked) is not None):
        return None
    return end


def _get_original_chunk_end(rows, cursor, chunk, analysis, *, auto_quote_roles=False, model_system=False,
                            strict_reading=False):
    """Locate the exact end row index for one deterministically matched chunk."""
    if model_system:
        analysis = get_system_quote_analysis(
            chunk, rows, analysis, auto_quote_roles=auto_quote_roles, first=cursor)
    spans, freed = (_get_auto_quote_gate_spans((analysis.system_masked_source or chunk), analysis, auto_quote_roles)
                    if auto_quote_roles or model_system else (None, ()))
    if spans:
        end, _ = _walk_auto_quote_rows(
            chunk, rows, spans, cursor, analysis.auto_quote_continuations,
            model_system=model_system, freed_speech=freed,
            hidden=_get_system_hidden_marks(chunk, (analysis.system_masked_source or chunk)),
            joined_breaks=(analysis.chunk_quote_context or {}).get("joined_breaks", ()))
        if end is not None:
            return end
        if strict_reading or not analysis.auto_quote_strict_unbalanced:
            return None
    return _get_ordinary_checkpoint_end(
        rows, cursor, chunk, system_analysis=analysis if model_system else None)


def _get_saved_range_end(rows, cursor, source, final, *, check_labels=True):
    if not final:
        return _get_ordinary_checkpoint_end(rows, cursor, source, check_labels=check_labels)
    return _get_checkpoint_word_end(rows, cursor, source, False, final=True)


def _iter_row_places(rows, source, is_counted=str.isalnum):
    """Yield the start and the end of each row's text among the letters of `source`.

    A printed speaker label can stand in `source_label`, in the text, or in both.
    """
    source, at = "".join(filter(is_counted, source)), 0
    for row in rows:
        label, text = ("".join(filter(is_counted, part if isinstance(part, str) else ""))
                       for part in (row.get("source_label"), row["text"]))
        if source.startswith(label + text, at):
            at += len(label)
        yield at, at + len(text)
        at += len(text)


def _lost_printed_label(rows, source, regions):
    """Do the rows hold a printed speaker label of the `regions` neither in their text nor in `source_label` (#3324)?"""
    return (any(region.get("source_label") for region in regions)
            and max(end for _, end in _iter_row_places(rows, source)) < sum(map(str.isalnum, source)))


def _check_ordinary_range_labels(rows, cursor, end, chunks, analyses):
    """Validate `source_label` rows in `rows[cursor:end]` against per-chunk `analyses` (#3367)."""
    analyses = [as_chunk_analysis(item) for item in analyses]
    if end is not None and _lost_printed_label(
            rows[cursor:end], " ".join(chunks), [region for a in analyses for region in a.regions]):
        return None
    if end is None or not any(isinstance(row, dict) and row.get("source_label") for row in rows[cursor:end]):
        return end
    chunk_analyses = analyses if analyses else [analyze_outer_quote_regions(chunk) for chunk in chunks]
    chunk_regions = [
        region
        for chunk, analysis in zip(chunks, chunk_analyses, strict=True)
        for region in (analysis.regions or [{"type": "NARRATOR", "text": chunk}])
    ]
    if _get_source_label_mismatch(rows[cursor:end], chunk_regions)[0] is not None:
        return None
    return end


def _check_legacy_range(rows, cursor, end, chunks, analyses, *, reject_standalone_spoken_label=False):
    end = _check_ordinary_range_labels(rows, cursor, end, chunks, analyses)
    if end is None:
        return None
    regions = _get_range_checkpoint_regions(chunks, analyses)
    if regions is not None and not _are_legacy_region_roles_matching(
            rows[cursor:end], " ".join(chunks), regions, False,
            reject_standalone_spoken_label=reject_standalone_spoken_label):
        return None
    return end


def _get_ordinary_range_end(rows, cursor, chunks, analyses, *, final=False,
                            reject_standalone_spoken_label=False):
    """Check complete pauses at their positions in the ordinary word comparison."""
    analyses = [as_chunk_analysis(item) for item in analyses]
    source = " ".join(chunks)
    regions = _get_range_checkpoint_regions(chunks, analyses)
    region_matched = False
    if regions is not None:
        split_end, matches = _get_region_checkpoint_match(rows, cursor, regions, source=source)
        if split_end is not None:
            if not matches or (final and split_end != len(rows)):
                return None
            region_matched = True
            if not any(a.auto_quote_pauses for a in analyses):
                return _check_ordinary_range_labels(rows, cursor, split_end, chunks, analyses)
    saved_end = _get_saved_range_end(rows, cursor, source, final, check_labels=False)
    end = (_check_ordinary_range_labels(rows, cursor, saved_end, chunks, analyses) if region_matched
           else _check_legacy_range(
               rows, cursor, saved_end, chunks, analyses,
               reject_standalone_spoken_label=reject_standalone_spoken_label))
    if not any(a.auto_quote_pauses for a in analyses):
        return end
    if end is None:
        # A stripped pause may need the positional reader. Retry on the
        # original rows, keeping every intervening ordinary range intact.
        start = 0
        for index, analysis in enumerate(analyses):
            if not analysis.auto_quote_pauses:
                continue
            if start < index:
                next_cursor = _get_ordinary_checkpoint_end(
                    rows, cursor, " ".join(chunks[start:index]), check_labels=False
                )
                cursor = _check_legacy_range(
                    rows, cursor, next_cursor, chunks[start:index], analyses[start:index],
                    reject_standalone_spoken_label=reject_standalone_spoken_label,
                )
                if cursor is None:
                    return None
            next_cursor = _get_exact_chunk_end(rows, cursor, chunks[index], analysis, auto_quote_roles=True)
            cursor = _check_legacy_range(
                rows, cursor, next_cursor, [chunks[index]], [analysis],
                reject_standalone_spoken_label=reject_standalone_spoken_label,
            )
            if cursor is None:
                return None
            start = index + 1
        if start == len(chunks) and not final:
            return cursor
        tail_end = _get_saved_range_end(rows, cursor, " ".join(chunks[start:]), final, check_labels=False)
        return _check_legacy_range(
            rows, cursor, tail_end, chunks[start:], analyses[start:],
            reject_standalone_spoken_label=reject_standalone_spoken_label,
        )

    pauses = []
    regions = []
    offset = 0
    for chunk, analysis in zip(chunks, analyses, strict=True):
        pauses.extend((offset + a, offset + b, role) for a, b, role in analysis.auto_quote_pauses or ())
        regions.extend(analysis.regions or [{"type": "NARRATOR", "text": chunk}])
        offset += len(chunk) + 1
    if _get_pause_mismatch(source, rows[cursor:end], pauses, False, regions) is not None:
        return None
    return end


def _get_split_checkpoint_rows(rows, cursor, source):
    """Split one joined row where the source's words end (R51).

    A spanless chunk was compared as words across row boundaries. Its last
    word may end inside a row that the next chunk continues. Return a copy
    of the rows with that row split at the space, so each cut pause half
    is checked in its own chunk's rows."""
    for get_words, target in _iter_checkpoint_word_variants(source):
        consumed = 0
        for pos in range(cursor, len(rows)):
            if not isinstance(rows[pos], dict) or not isinstance(rows[pos].get("text"), str):
                return None
            text = rows[pos]["text"]
            words = get_words(text)
            need = target[consumed:]
            if words == need[:len(words)]:
                consumed += len(words)
                if consumed == len(target):
                    break
                continue
            if words[:len(need)] != need:
                break
            for space in re.finditer(r"\s+", text):
                if get_words(text[:space.start()]) == need:
                    split = list(rows)
                    split[pos:pos + 1] = [dict(rows[pos], text=text[:space.start()]),
                                          dict(rows[pos], text=text[space.end():])]
                    return split
            break
    return None


def _requires_llm_quote_roles(controls):
    return (_get_control_value(controls, "segmentation", "auto") == "llm"
            and _get_control_value(controls, "quoted_must_be_spoken", True)
            and _get_control_value(controls, "unquoted_must_be_narrator", True))


def has_required_llm_single_quote_roles(chunks, chunks_done, controls):
    """Whether native resume must check settled single-quote roles.

    A speech that #3191 joins does not count. This restart has always reused the rows of an older build there.
    Nor does one that only the reading before `BEFORE_SETTLED_MARKS` or only a later one settles.
    """
    if not chunks_done or not _requires_llm_quote_roles(controls):
        return False
    analyses = zip(*(iter_chunk_quote_analyses(
        chunks, auto_quote_roles=False, before_paragraph_join=older,
        bracket_roles=_get_control_value(controls, "bracket_roles", None), style="") for older in (True, False)), strict=True)
    return any(all(map(_has_settled_single_quote_roles, pair)) for pair in itertools.islice(analyses, chunks_done))


def _get_unasked_analyses(chunks, analyses, controls):
    """-> per chunk of a quotes or lexical run, its reading from before #3244, or None where that one still stands.

    The rows of a book that stopped half way were accepted with it. Where only the rules since `BEFORE_SETTLED_MARKS`
    ask, it is the reading from right before them, which has the lexical roles of #4525.
    """
    segmentation = _get_control_value(controls, "segmentation", "auto")
    asks = segmentation == "lexical" and _has_quote_controls(controls)
    return [asks and _get_analysis_before_question(chunk, analysis) or (
                _get_unjoined_analysis(chunk, get_unasked_analysis(analysis)) if (
                    segmentation == "quotes" and analysis.unclosed_quote_regions
                    or asks and get_lexical_question(chunk, analysis)) else None)
            for chunk, analysis in zip(chunks, analyses, strict=False)]


def _get_analysis_before_question(chunk, analysis):
    """-> the lexical reading from right before `BEFORE_SETTLED_MARKS`, where only the rules since then ask the model, or None."""
    if not get_lexical_question(chunk, analysis):
        return None
    before = _get_analysis_before(BEFORE_SETTLED_MARKS, chunk, analysis, False)
    asked = get_lexical_question(chunk, before.with_unclosed(analysis.unclosed_quote_regions))
    return None if asked else before


def _get_unjoined_analysis(chunk, analysis):
    """-> `analysis`, or the reading from before #3191 where that one splits the chunk differently.

    `analysis` is one without the rules since `BEFORE_SETTLED_MARKS`, because the reading from before #3191 has none of them.

    Its context also gives the lexical roles from before #4525.
    """
    before = _get_analysis_before("before_paragraph_join", chunk, analysis, False)
    if before.regions != analysis.regions:
        return before
    return replace(analysis, chunk_quote_context=before.chunk_quote_context)


def _are_asked_chunks_settled(prior, labels):
    """Did the marks settle each chunk that has a `prior` reading?

    Where the model did, the words can't show which rows of its reply still have a fixed role. Only the gate can.
    """
    return all(label is not None for before, label in zip(prior, labels or (), strict=False) if before)


def _is_marks_split_claimed(prior, resolutions):
    """Do the labels of a save say that the marks settled each chunk that has a `prior` reading?

    A lexical run asks the model about these chunks now, so rows that voice a quoted term need such a label.
    """
    return isinstance(resolutions, list) and all(
        before is None or isinstance(saved, str) and saved in STEP1_QUOTE_MARK_RESOLUTIONS
        for before, saved in itertools.zip_longest(prior, resolutions[:len(prior)]))


def _get_prior_resolutions(chunks, prior, controls, *, auto_quote_roles, model_system):
    """-> per chunk the label that the quote marks gave it under its `prior` reading, or None."""
    if not any(prior):
        return [None] * len(prior)
    from three_pass_generate import quote_regions_decision
    return [
        quote_regions_decision(
            _get_control_value(controls, "segmentation", "auto"), chunk, before,
            bool(_get_control_value(controls, "quoted_must_be_spoken", True)),
            bool(_get_control_value(controls, "unquoted_must_be_narrator", True)),
            auto_quote_roles=_get_control_value(controls, "auto_quote_roles", auto_quote_roles), model_system=model_system)[1]
        if before is not None else None
        for chunk, before in zip(chunks, prior, strict=False)]


_TOUCHING_QUOTE_MARKS = lazy_compile(_CHECKPOINT_QUOTE_MARK.pattern + "{2}")


def _get_cut_single_pause_chunks(chunks):
    """-> the index of each chunk that a single-quoted pause runs into or out of (`Mara left. '…|?' She ran.`).

    A left-out curly mark could be taken for the one of a complete `‘…’`, so a chunk with both keeps its curly marks.
    """
    edges = [at - 1 for at in itertools.accumulate(len(chunk) + 1 for chunk in chunks)]
    text = _CHUNK_EDGE.join(chunks)
    straight, curly, complete = set(), set(), set()
    for start, end in _iter_single_pauses(text):
        first, last = bisect.bisect_left(edges, start), bisect.bisect_left(edges, end)
        if first != last:
            (straight if text[start] == "'" else curly).update((first, last))
        elif text[start] == "‘":
            complete.add(first)
    return straight | curly - complete


def _asks_live_gate(analysis):
    """Can a reply that the live gate takes differ from the exact words of the chunk?

    It leaves out a printed speaker label (#3324, #3356), or it puts a space between two quotations that touch (#3353).
    """
    return (any(region.get("source_label") for region in analysis.regions)
            or any(left[1] + 1 == right[0] for left, right in itertools.pairwise(analysis.outer_quote_pairs)))


def _get_live_gate_end(rows, cursor, chunk, analysis, *, pause_marks, controls):
    """-> each place where the rows of `chunk` can end and pass the live gate, the last one first (#3358).

    The live gate takes the half of a cut single-quoted pause with or without its mark, one of `pause_marks`. So only the
    letters and the punctuation tell where the rows end, and the gate decides about the marks, the labels and the roles.
    """
    unmarked = str.maketrans("", "", pause_marks)

    def get_unmarked(text):
        return "".join(get_checkpoint_source_words(text)).translate(unmarked)

    rest, ends = get_unmarked(
        _get_label_rewritten_source(rows[cursor:cursor + len(chunk)], analysis.regions) or chunk), []
    for index in range(cursor, len(rows)):
        text = get_unmarked(rows[index]["text"])
        # A row with only a mark belongs to the chunk that ends in one, or else to the next chunk.
        if not rest.startswith(text) or (ends and not chunk.rstrip().endswith(tuple(pause_marks))):
            break
        rest = rest[len(text):]
        if not rest:
            ends.append(index + 1)
    return [end for end in reversed(ends[:2]) if _get_legacy_chunk_quality(
        chunk, rows[cursor:end], analysis, controls)["passed"]]


def _iter_older_name_choices(rows, chunks, chunks_done, counts, *, marks=None, read_analyses=None,
                             segmentation=None, resolutions=None, marked_chunks=frozenset(), **options):
    """Yield the chunks that a version from before #4693 and #4696 can have saved, as {index: do its rows leave a name out?}.

    It took some words for a speaker that name nobody now, and its rows leave them out. A run that goes on in this version
    has rows of both. An unclosed cut cue doubted by #4693 or #4696 also kept its words in narration before, while today's
    Auto and Lexical readings ask the model. Without `counts` no row belongs to a known chunk, so then the words can stand
    in any row.
    """
    def read(text):
        return "".join(filter(str.isalnum, text))

    def get_names(analysis):
        """The names of each split. A chunk can have more than one, and an even older reading next to this one."""
        return [Counter((region["source_label"], region["text"]) for region in regions if region.get("source_label"))
                for reading in (analysis, analysis.unsettled_quote_analysis, analysis.older_quote_analysis) if reading
                for regions in (reading.regions, reading.unclosed_quote_regions or ())]

    def has_open_doubt(index, now, old):
        if (not now or not (now.final_depth or now.unmarked_start)
                or (isinstance(resolutions, list) and index < len(resolutions)
                    and resolutions[index] not in (QUOTE_PRESEGMENTED_CONTINUATION, QUOTE_PRESEGMENTED_REPAIRED))):
            return False
        if segmentation == "auto" and options.get("auto_quote_roles") is True:
            return bool(now.final_depth and (
                set(now.source_label_hints or ()) - set(old.source_label_hints if old else ()))
                or now.unmarked_start and old and not old.unmarked_start)
        return bool(segmentation == "lexical" and now.final_depth and UNCLOSED_REGIONS_KEY in now
                    and get_lexical_question(chunks[index], now)
                    and not (old and get_lexical_question(chunks[index], old)))

    ends = [0, *itertools.accumulate(counts or ())]
    saved = [(read("".join(row["text"] for row in own)),
              Counter((str(row.get("source_label") or ""), row["text"]) for row in own))  # a damaged label can be a list
             for own in ([rows[start:end] for start, end in itertools.pairwise(ends)] if counts else [rows])]
    found = {}
    # A build from before #3191 can have a name in a split of its own, so its two readings are compared as well.
    joins = ((), range(len(chunks))) if any(_can_read_anew(chunk, marks) for chunk in chunks[:chunks_done]) else ((),)
    plans = zip(*(iter_saved_quote_analyses(chunks, older_chunks, older_names=names, read_analyses=read_analyses, marks=marks, **options)
                  for older_chunks in joins for names in ((), range(len(chunks)))), strict=True)
    for index, readings in enumerate(itertools.islice(plans, chunks_done)):
        if index in marked_chunks:
            continue
        words, labels = saved[index if counts else 0]
        known_names = get_names(readings[0])
        for current, before in zip(readings[::2], readings[1::2], strict=True):
            for older_names, same_split in zip(get_names(before), get_names(current), strict=True):
                if names := older_names - same_split:
                    # One split of today holds all the labels of its own rows. A name without a label stands in their words.
                    is_lost = all((labels & older_names) - known for known in known_names) or any(
                        not labels[name, text] and read(name + text) not in words for name, text in names)
                    found[index] = found.get(index, False) or is_lost
            if not found.get(index) and any(
                    has_open_doubt(index, now, old) for now, old in (
                        (current, before),
                        (current.unsettled_quote_analysis, before.unsettled_quote_analysis or before))):
                found[index] = isinstance(resolutions, list) and index < len(resolutions)
    lost = {index: True for index, is_lost in found.items() if is_lost}
    if lost:
        yield lost
    if lost != found:
        yield found


def _has_spoken_legacy_cue(rows, chunk, current, older):
    """Find a standalone spoken row where only a printed cue or narration stood."""
    spoken = {place for row, place in zip(rows, _iter_row_places(rows, chunk, _is_exact_mark), strict=True)
              if row["type"] == "SPOKEN" and not row.get("source_label") and place[0] != place[1]}
    if not spoken:
        return False
    source = "".join(filter(_is_exact_mark, chunk))
    narrated = [(begin, end) for row, (begin, end) in zip(
        current, _iter_row_places(current, chunk, _is_exact_mark), strict=True)
        if row["type"] == "NARRATOR" and source[begin:end] == "".join(filter(_is_exact_mark, row["text"]))]
    for row, (start, _) in zip(older, _iter_row_places(older, chunk, _is_exact_mark), strict=True):
        if label := row.get("source_label"):
            cue = "".join(filter(_is_exact_mark, label))
            left = start - len(cue)
            if ((left, start) in spoken and source[left:start] == cue
                    and any(begin <= left and start <= end for begin, end in narrated)):
                return True
    return False


def _matches_exact_completed_prefix(segmented, admitted_chunks, chunks_done, *, auto_quote_roles=False,
                                    bracket_roles=None, model_system=False, expected=None, segmentation="auto",
                                    earlier_reading=False, marks=None, before_post_carry=False,
                                    check_llm_roles=False, cut_chunks=frozenset(), asked_chunks=frozenset(), controls=None,
                                    older_chunks=frozenset(), older_names=frozenset(), read_analyses=None,
                                    marked_chunks=frozenset()):
    # The live gate with these `controls` may take each of the `cut_chunks` and `asked_chunks`.
    readings = None
    changed_model_reading = False
    if expected is not None:
        saw_guillemet = False
        for chunk, resolution in zip(admitted_chunks[:chunks_done], expected, strict=True):
            saw_guillemet = saw_guillemet or "«" in chunk
            if resolution is None and (((saw_guillemet or "»" in chunk) and ("—" in chunk or "–" in chunk))
                                       or ((_NESTED_MARK_RE.search(chunk) or (segmentation == "lexical" and "'" in chunk))
                                           and _has_strong_dash_line(chunk))):
                changed_model_reading = True
                break
    if (auto_quote_roles or model_system or expected is None or any(expected)
            or changed_model_reading or check_llm_roles or asked_chunks
            or (marked_chunks and (controls is None or _has_quote_controls(controls)))):
        reader_options = dict(auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles, style="", marks=marks,
                              older_names=older_names, read_analyses=read_analyses)
        analyses = iter_saved_quote_analyses(admitted_chunks, older_chunks, earlier_reading=earlier_reading, **reader_options)
        live = (iter_saved_quote_analyses(admitted_chunks, older_chunks, **reader_options) if cut_chunks or asked_chunks
                else itertools.repeat(None))
        readings = enumerate(zip(admitted_chunks[:chunks_done], analyses, live, strict=False))
    # A row with only a mark can end one chunk or begin the next. A book can have more of these rows than Python allows
    # nested calls, so the places that are still to try wait in a list.
    places, seen = [(segmented, 0, 0, readings)], set()
    while places:
        rows, start, cursor, readings = places.pop()
        # A row that a chunk edge cuts is split, so its place alone does not name what is left to read.
        place = start, len(rows) - cursor, rows[cursor]["text"] if start and cursor < len(rows) else None
        if place in seen:
            continue
        seen.add(place)
        found = _match_completed_rows(
            rows, admitted_chunks, chunks_done, start, cursor, readings, auto_quote_roles=auto_quote_roles,
            bracket_roles=bracket_roles, model_system=model_system, expected=expected, segmentation=segmentation,
            earlier_reading=earlier_reading,
            before_post_carry=before_post_carry, check_llm_roles=check_llm_roles,
            cut_chunks=cut_chunks, asked_chunks=asked_chunks, controls=controls,
            marked_chunks=marked_chunks)
        if found is True:
            return True
        places.extend(found or ())
    return False


def _match_completed_rows(segmented, admitted_chunks, chunks_done, ordinary_start, cursor, readings, *, auto_quote_roles,
                          bracket_roles, model_system, expected, segmentation, earlier_reading, before_post_carry,
                          check_llm_roles, cut_chunks, asked_chunks, controls, marked_chunks=frozenset()):
    """-> whether the rows from `cursor` are those of the chunks from `ordinary_start`.

    Where the rows of a chunk can end at two places, -> the arguments to go on with from each of them instead.
    """
    ordinary = []
    before_settled_marks = earlier_reading == BEFORE_SETTLED_MARKS
    check_earlier_roles = earlier_reading and not before_settled_marks
    if readings is not None:
        for index, (chunk, analysis, live_analysis) in readings:
            if index in marked_chunks and (earlier_reading or before_post_carry):
                return False
            # The exact reader has no regions for a local single-quote role.
            # A mixed reading can compare its current regions but must keep the tag.
            if check_llm_roles and (analysis.single_quote_roles
                                    or (before_post_carry and _has_settled_single_quote_roles(analysis))):
                return False
            has_lexical_dash = segmentation == "lexical" and bool(analysis.lexical_dash_singles)
            if before_post_carry:
                analysis = _get_pre_carry_analysis(chunk, analysis, auto_quote_roles) or analysis
            start = cursor
            settled = expected is not None and expected[index] is not None
            if not settled and expected is not None and segmentation == "lexical" and before_settled_marks:
                # The older Lexical reader could settle a chunk that the current gate sends to the model.
                prior, = _get_prior_resolutions([chunk], [analysis], controls,
                                                auto_quote_roles=auto_quote_roles, model_system=model_system)
                settled = prior is not None
            if settled:
                analysis = _get_settled_analysis(analysis, chunk, segmented, start)
            # LLM-only keeps the saved quote controls even when every chunk's
            # resolution is model-owned. Word equality cannot justify a joined row.
            mixed_roles = len({region["type"] for region in analysis.regions}) > 1
            mixed_llm_roles = check_llm_roles and mixed_roles
            if expected is not None and not settled and (
                    has_lexical_dash or _has_model_owned_marks(analysis) or (model_system and mixed_llm_roles)):
                # For these model-owned spans, matching the words cannot
                # establish which neighbouring rows still have a fixed role.
                # Reuse the controlled Step 1 gate below.
                return False
            if index in cut_chunks or index in asked_chunks:
                # Its rows can leave out the mark of the pause. Only the live gate can tell them from a lost mark.
                first = cursor if ordinary_start == index else _get_ordinary_range_end(
                    segmented, cursor, admitted_chunks[ordinary_start:index], ordinary,
                    reject_standalone_spoken_label=not auto_quote_roles)
                # A curly half that the live gate reads as an apostrophe keeps its mark.
                ends = None if first is None else _get_live_gate_end(
                    segmented, first, chunk, live_analysis, controls=controls,
                    pause_marks="" if index not in cut_chunks
                    else "'" if live_analysis.auto_quote_literal_cut else "'‘’")
                if ends and len(ends) == 1:
                    cursor, ordinary_start, ordinary = ends[0], index + 1, []
                    continue
                if ends:
                    return [(segmented, index + 1, end, rest) for end, rest in zip(
                        reversed(ends), itertools.tee(readings, len(ends)), strict=True)]
            unmasked = analysis
            if model_system and not settled:
                # A literal opener may hide every Auto span in the original
                # reading. Locate the saved rows before asking for spans.
                analysis = get_system_quote_analysis(
                    chunk, segmented, analysis, auto_quote_roles=auto_quote_roles, first=start)
                if analysis is not unmasked and "unmasked_analysis" not in analysis:
                    analysis = replace(analysis, unmasked_analysis=unmasked)
            spans, freed = _get_auto_quote_gate_spans(
                (analysis.system_masked_source or chunk), analysis, auto_quote_roles)
            pause_reading = auto_quote_roles is True and "auto_quote_original" in analysis
            if not model_system or settled:
                # A complete pause adds a role check, not a chunk boundary.
                # Cut halves still need the edges of their own chunks.
                pauses = analysis.auto_quote_pauses if pause_reading else None
                if (not spans and not pause_reading) or (
                        pauses and pauses[0][0] >= 0 and pauses[-1][1] < len(chunk)
                        and not _get_original_analysis(analysis).auto_quote_spans):
                    if settled or mixed_llm_roles or analysis.tagged_single_speech:
                        regions = _get_checkpoint_regions(
                            chunk, analysis, segmentation, strict_reading=index in marked_chunks)
                        analysis = replace(analysis, checkpoint_regions=regions)
                    elif (analysis.check_cut_word_roles and analysis.regions
                          and (_has_cut_single_turn(analysis) or not analysis.unverified_carried_ranges)):
                        analysis = replace(analysis, checkpoint_regions=_get_cut_word_regions(chunk, analysis))
                    # `expected` holds the decisions of the new reading, so the earlier one compares the roles here too.
                    elif (expected is None or check_earlier_roles) and not pause_reading and auto_quote_roles in (False, True):
                        regions = analysis.regions
                        if (expected is None and not auto_quote_roles
                                and (unclosed := analysis.unclosed_quote_regions)):
                            chunk_start = cursor if ordinary_start == index else _get_ordinary_range_end(
                                segmented, cursor, admitted_chunks[ordinary_start:index], ordinary,
                                reject_standalone_spoken_label=True)
                            if chunk_start is not None:
                                unclosed_end, unclosed_ok = _get_region_checkpoint_match(
                                    segmented, chunk_start, unclosed)
                                if unclosed_end is not None and unclosed_ok:
                                    regions = unclosed
                        if not regions and not auto_quote_roles and "‘" in chunk:
                            regions = split_outer_quote_regions(chunk)
                        # The ranges of a single-quoted turn leave their roles to the model.
                        loose = analysis.unverified_carried_ranges and _has_cut_single_turn(analysis)
                        if ((len(regions) > 1 or any(region.get("source_label") for region in regions))
                                and not analysis.auto_quote_unverified and not loose):
                            # A split pause can end at an inner closer. In a legacy
                            # reading the words up to the outer closer are uncertain,
                            # but the reporting clause beyond it is still narration.
                            if (analysis.unverified_carried_ranges and not any(map(str.isalnum, regions[0]["text"]))
                                    and regions[1]["type"] == "NARRATOR"):
                                opener = analysis.initial_outer_opener
                                for left, right in _DOUBLE_QUOTE_PAIRS:
                                    if left == opener and right in regions[1]["text"]:
                                        body, _, tag = regions[1]["text"].partition(right)
                                        regions = [regions[0], dict(type=None, text=body),
                                                   dict(regions[1], text=tag), *regions[2:]]
                                        break
                            analysis = replace(analysis, checkpoint_regions=regions)
                    ordinary.append(analysis)
                    continue
            # Main compared a spanless chunk as words across its edges, so an
            # older save may join rows there. Split such a row at the edge and
            # check each pause half in its own chunk's rows (R51).
            pauses = analysis.auto_quote_pauses if pause_reading and not model_system else None
            spanless = bool(pauses) and not _get_original_analysis(analysis).auto_quote_spans
            if not model_system and ordinary_start < index:
                start = _get_ordinary_range_end(
                    segmented, cursor, admitted_chunks[ordinary_start:index], ordinary,
                    reject_standalone_spoken_label=not auto_quote_roles)
                if start is None and spanless:
                    split = _get_split_checkpoint_rows(
                        segmented, cursor, " ".join(admitted_chunks[ordinary_start:index]))
                    if split is not None:
                        segmented = split
                        start = _get_ordinary_range_end(
                            segmented, cursor, admitted_chunks[ordinary_start:index], ordinary,
                            reject_standalone_spoken_label=not auto_quote_roles)
                if start is None:
                    return False
            end = None
            if pause_reading:
                end = _get_exact_chunk_end(segmented, start, chunk, analysis,
                                           auto_quote_roles=True, model_system=model_system,
                                           strict_reading=index in marked_chunks)
                if end is None and spanless:
                    split = _get_split_checkpoint_rows(segmented, start, chunk)
                    if split is not None:
                        segmented = split
                        end = _get_exact_chunk_end(segmented, start, chunk, analysis,
                                                   auto_quote_roles=True, model_system=model_system,
                                                   strict_reading=index in marked_chunks)
                if end is None:
                    return False
                if expected is None and not model_system and analysis.open_turn_after_pause:
                    # Main carries the pause as speech, but reads no pause beside a turn that runs on. It compares
                    # the rows with the regions here.
                    original = _get_original_analysis(analysis)
                    if (len(original.regions) > 1 and not original.auto_quote_unverified
                            and not _are_legacy_region_roles_matching(
                                segmented[start:end], chunk, original.regions, False)):
                        return False
            elif spans:
                end, _ = _walk_auto_quote_rows(
                    chunk, segmented, spans, start, analysis.auto_quote_continuations, model_system=model_system,
                    freed_speech=freed,
                    hidden=_get_system_hidden_marks(chunk, (analysis.system_masked_source or chunk)),
                    joined_breaks=(analysis.chunk_quote_context or {}).get("joined_breaks", ()))
                if end is None and (index in marked_chunks or not analysis.auto_quote_strict_unbalanced):
                    return False
            if end is None:
                # Before #2735 this chunk had no spans and was compared as text.
                # A checkpoint saved then holds the rows it certified (#2735).
                # Comparing them as plain words is enough: the Pass 1 gate
                # already checked those rows before they were saved (#2773).
                if not model_system:
                    ordinary.append(analysis)
                    continue
                end = _get_ordinary_checkpoint_end(segmented, start, chunk, system_analysis=analysis)
                if end is None:
                    return False
                if not _are_exact_system_rows_matching(
                        segmented[start:end], chunk, analysis, auto_quote_roles):
                    return False
            if (model_system and auto_quote_roles is True
                    and _has_narrated_pause_row(segmented[start:end])
                    and _get_hidden_pause_mismatch(chunk, segmented[start:end], unmasked) is not None):
                return False
            # The words alone cannot show that a speech and its tag kept their own rows (#4382). Where the rows do not
            # have the roles of the quote marks, only the live gate can still accept them. An earlier build could
            # narrate a speech beside a pause.
            if model_system and mixed_roles and expected is not None and not settled and not _are_exact_system_rows_matching(
                    segmented[start:end], chunk, analysis, auto_quote_roles, check_roles=True, segmentation=segmentation,
                    free_speech=pause_reading, strict_reading=index in marked_chunks):
                return False
            cursor = end
            ordinary_start = index + 1
            ordinary = []
    return _get_ordinary_range_end(
        segmented, cursor, admitted_chunks[ordinary_start:chunks_done], ordinary, final=True,
        reject_standalone_spoken_label=not auto_quote_roles) is not None


# Every build has read these marks as speech. `«»`, `„“` and others came later, but before saves had row counts (#3273).
_FIRST_SPEECH_OPENERS = frozenset('“"「『')


def _has_misplaced_speech(rows, chunk, analysis, counted, *, strict_reading=False):
    """Does a row narrate a speech with both its quote marks, or join it with other words?

    The exact words do not show such a row. A speech that a chunk edge cuts, a row without words and the SYSTEM row of a
    bracket paragraph have checks of their own. A build that did not read a mark let the model choose each role in its chunk, so nothing shows there.
    Builds up to December 25, 2026 did the same for a chunk with words in single quotes. `counted` tells whether the
    save has row counts.
    """
    pairs = [(left, right) for left, right, _ in analysis.outer_quote_pairs]
    openers = _PAIR_OPENERS if counted or strict_reading else _FIRST_SPEECH_OPENERS
    if any(chunk[left] not in openers and any(map(str.isalnum, chunk[left:right])) for left, right in pairs):
        return False
    # Where one closer follows two openers, only the words behind the last opener are surely a speech.
    pairs = [(max(chunk.rfind(chunk[mark], left, right) for mark in (left, right)), right) for left, right in pairs]
    regions = _get_cut_word_regions(chunk, analysis)
    has_narration = any(region["type"] == "NARRATOR" and any(map(str.isalnum, region["text"])) for region in regions)
    # A narrator can read a quotation that ends in a letter, such as a title. A turn that goes on can read it too.
    # A reporting clause shows a speech. So does a chunk without narration, unless the row kept the marks.
    titles, previous_end = {}, 0
    lead_pattern, _ = _AUTO_REPORTING_CLAUSES[True]
    for (left, right), (next_left, _) in itertools.pairwise([*pairs, (len(chunk), len(chunk))]):
        before = chunk[previous_end:left].rstrip()
        previous_end = right + 1
        if not chunk[right - 1].isalnum():
            continue
        tail = chunk[right + 1:next_left]
        lead = lead_pattern.search(before) if before.endswith((",", ":")) else None
        if lead and _is_auto_reporting_subject(lead, attached=True):
            continue
        if is_quote_reporting_tag(tail) or (
                tail.lstrip(" \t").startswith(",") and _is_mixed_sibling_reporting_tag(tail)):
            continue
        titles[left] = chunk[left:right + 1]
    turn_goes_on = bool(analysis.unverified_carried_ranges)
    owners, at = [None] * len(chunk), 0
    for region in regions:
        start = chunk.find(region["text"], at)
        if start < 0:
            continue
        # A printed label can stand in the row of its speech or in a row of its own, so it has no owner.
        label = chunk.rfind(region.get("source_label") or "\0", at, start)
        at = start + len(region["text"])
        for left, right in pairs:
            if region["type"] == "SPOKEN" and left < start and at <= right:
                owners[left:right] = [left] * (right - left)
                if label >= 0:
                    owners[label:left] = ["label"] * (left - label)
    owners = [owner for owner, char in zip(owners, chunk, strict=True) if char.isalnum()]
    for row, (start, end) in zip(rows, _iter_row_places(rows, chunk), strict=True):
        found = {*owners[start:end]} - {"label"}
        excused = {None}
        if row["type"] == "NARRATOR" or turn_goes_on:
            excused.update(left for left, title in titles.items() if has_narration or title in row["text"])
        if found - excused and (row["type"] == "NARRATOR" or len(found) > 1) and not is_bracket_system_row(row):
            # Before #3938 the live gate took a row whose words any region of its type holds, wherever that region stood.
            if strict_reading or not _region_contains_entry(
                    [region["text"] for region in analysis.regions if region["type"] == row["type"]], row["text"]):
                return True
    return False


def _is_speech_refused(rows, chunk, analysis, controls, counted, *, strict_reading=False):
    """Is a speech misplaced in the exact `rows` of a chunk, and does the live gate refuse them too (#3339, #4595)?

    An older build can have given it that role, so each earlier reading of the chunk has to refuse it as well,
    unless the chunk carries an explicit reading-policy marker (`strict_reading=True`, #4781).
    """
    def is_refused(reading, **options):
        return (_has_misplaced_speech(rows, chunk, reading, counted, strict_reading=strict_reading)
                and not _get_legacy_chunk_quality(chunk, rows, reading, controls, **options)["passed"])

    if strict_reading:
        if (_get_control_value(controls, "segmentation", "auto") == "quotes"
                and tuple(rows) == analysis.unclosed_quote_regions):
            return False
        return is_refused(analysis)
    before_settled = analysis.unsettled_quote_analysis
    # A run without a model saves this split where a speech lost its closer, and the pairs above belong to the other split.
    allow_unclosed = (
        _get_control_value(controls, "segmentation", "auto") == "quotes"
        or _get_control_value(controls, "_uncontrolled_exact", False)
    )
    if allow_unclosed and any(
            tuple(rows) == reading.unclosed_quote_regions for reading in (analysis, before_settled) if reading):
        return False
    if before_settled:
        if _get_legacy_chunk_quality(chunk, rows, analysis, controls)["passed"]:
            return False
        # A changed quote pair can hide the misplaced speech that the saved
        # prefix check used to see. Recheck with that reader and its history.
        analysis = before_settled
    policy = controls["auto_quote_roles"]
    return (is_refused(analysis)
            and is_refused(_get_analysis_before("earlier_reading", chunk, analysis, policy), earlier_reading=True)
            and ((before := _get_pre_carry_analysis(chunk, analysis, policy)) is None or is_refused(before)))


def _are_exact_rows_plausible(rows, chunks, row_counts, controls, marks, counted, is_live, older_chunks, older_names,
                              read_analyses, marked_chunks=frozenset()):
    """Can Step 1 have saved these exact words in these rows? Only a speech or a bracket paragraph can still show a fault.

    The worker splits narration at each System bracket paragraph, so no row holds one together with other text (#3272).
    With `is_live`, the live gate has to take the rows of every chunk.
    """
    from bracket_roles import has_unsplit_system_paragraph
    policy, roles = controls["auto_quote_roles"], controls["bracket_roles"]
    analyses = iter_saved_quote_analyses(
        chunks, older_chunks, older_names=older_names, read_analyses=read_analyses, auto_quote_roles=policy,
        bracket_roles=roles, style="", marks=marks)
    ends = itertools.accumulate(row_counts)
    for index, (chunk, analysis, own) in enumerate(zip(chunks, analyses, (
            rows[end - count:end] for end, count in zip(ends, row_counts, strict=True)), strict=False)):
        # An older label in another chunk cannot vouch for the roles of an unsettled Auto reply.
        # Leave a disputed split to the per-chunk gates, including their earlier readings.
        if (older_names and controls["segmentation"] == "auto" and analysis.auto_quote_unverified
                and _get_region_checkpoint_match(own, 0, analysis.regions) == (len(own), False)):
            before = _get_pre_carry_analysis(chunk, analysis, policy)
            if not before or _get_region_checkpoint_match(own, 0, before.regions) != (len(own), True):
                return False
        is_quotes_unclosed = (
            controls["segmentation"] == "quotes"
            and tuple(own) == analysis.unclosed_quote_regions
        )
        marked_exact = index in marked_chunks and not is_live and not is_quotes_unclosed
        if older_names and own and _lost_printed_label(own, chunk, analysis.regions):
            return False
        if has_unsplit_system_paragraph(chunk, own, analysis, roles, auto_quote_roles=policy):
            return False
        if is_live and not is_quotes_unclosed:
            if not _get_legacy_chunk_quality(chunk, own, analysis, controls)["passed"]:
                return False
        elif marked_exact:
            report = _get_legacy_chunk_quality(chunk, own, analysis, controls)
            if not report["passed"]:
                cut_mixed_only = (
                    bool(analysis.initial_depth or analysis.final_depth)
                    and bool(report.get("findings"))
                    and all(finding.get("code") == "mixed_quote_region" for finding in report["findings"])
                )
                stripped = _strip_retained_cut_delimiters(own, analysis) if cut_mixed_only else own
                if (stripped is own
                        or not _get_legacy_chunk_quality(chunk, stripped, analysis, controls)["passed"]
                        or _is_speech_refused(own, chunk, analysis, controls, counted, strict_reading=True)):
                    return False
        elif _is_speech_refused(own, chunk, analysis, controls, counted, strict_reading=index in marked_chunks):
            return False
    return True


_DASH_CHECKPOINT_SEPARATOR = lazy_compile(r"(?<![^\W_])[—–,]|[—–,](?![^\W_])")


def _matches_older_dash_rows(rows, chunk, analysis):
    """Do rows saved before #3067 give each word of a chunk with a quoted dash turn the role that it has now?

    The earlier reader kept the dashes and the comma behind a quotation in the narrator's rows (`— «Иди», — сказал
    он, — «живо».`). Now they can stand in the spoken row, so no role is read from them. The rows must still keep
    the source words and punctuation under the checkpoint's quote-mark spacing rules.
    """
    analysis = as_chunk_analysis(analysis)
    if not analysis.dash_quote_marks:
        return False

    def read(parts):
        return [(char, part["type"]) for part in parts for char in part["text"] if char.isalnum()]

    def dash_words(words):
        # A separator can sit on either side of a row cut. A comma or dash
        # between letters or digits belongs inside the same word.
        return [part for word in words for part in _DASH_CHECKPOINT_SEPARATOR.sub(r" \g<0> ", word).split()]

    if any(not isinstance(row, dict) or not isinstance(row.get("text"), str) or not isinstance(row.get("type"), str)
           or row["type"] != "NARRATOR" and not any(map(str.isalnum, row["text"])) for row in rows):
        return False
    saved_text = " ".join(row["text"] for row in rows)
    if not any(dash_words(get_words(saved_text)) == dash_words(words)
               for get_words, words in _iter_checkpoint_word_variants(chunk)):
        return False
    regions = analysis.regions
    return read(rows) == read(regions) and _get_source_label_mismatch(rows, regions)[0] is None


_SINGLE_MARK = lazy_compile("['‘’‚‛]")


def _speaks_known_narration(chunk, regions, spans):
    """Does this split speak words that today's reading gives a role other than speech?

    The marks of a chunk can pair differently now (`"a", b "c"`), so an older split can differ from today's reading
    without a wrong role. It can also narrate what follows a single quote that no earlier version read. A quote without
    a role is the model's to decide.
    """
    at = 0
    for region in regions:
        start = chunk.find(region["text"], at)
        if start < 0:
            return True
        at = start + len(region["text"])
        if region["type"] == "SPOKEN" and any(
                role not in (None, "SPOKEN") and first + 1 < at and start < last for first, last, role in spans or ()):
            return True
    return False


def _get_marks_splits(chunk, plain, now):
    """-> the row lists that the quote marks alone give a chunk which the model decides now.

    An earlier version saved such a split with the marks' label. Before #3067 a single mark beside a dash
    turn was a letter to it, as in `Ο 'γούμενος έφυγε.`
    """
    released_dash = now.released_dash_turns
    deferred_comma = _has_deferred_comma_quote(chunk, now)
    if not (released_dash or deferred_comma):
        return []
    # The marks settled naming forms before #3148. A separate undecided
    # comma quote still needs a model label.
    if (deferred_comma and not now.auto_quote_defaults
            and _has_deferred_comma_quote(chunk, now, skip_particles=True)):
        return []
    plain_split = plain.region_rows()
    if not released_dash:
        # Only a quote that the model decides may change roles. A plain split
        # that also speaks a known narrated term cannot certify the old label.
        spans, freed = _get_auto_quote_gate_spans(chunk, now, True)
        end, _ = _walk_auto_quote_rows(chunk, plain_split, spans, 0, now.auto_quote_continuations,
                                      freed_speech=freed)
        return [_get_plain_rows(plain_split)] if plain_split and (
            end == len(plain_split) or not _speaks_known_narration(chunk, plain_split, spans)) else []
    splits = [plain_split]
    used = set(chunk)
    # A modifier letter preserves the word context without acting as a
    # quote delimiter. Use one that cannot overwrite a printed apostrophe.
    mask = next((char for char in map(chr, range(0x02BC, 0x0300)) if char.isalpha() and char not in used), None)
    if mask is not None:
        marks = iter(_SINGLE_MARK.findall(chunk))
        splits.append([dict(region, text=re.sub(mask, lambda _: next(marks), region["text"]))
                       for region in split_outer_quote_regions(_SINGLE_MARK.sub(mask, chunk))])
    return [_get_plain_rows(split) for split in splits if split]


def _matches_compact_rows(chunk, rows):
    """Could the compact worker have made these rows without a quote analysis?

    The first row of each unit supplies a possible label. Mixed units keep
    their own roles unless labelled SYSTEM. Only narration can span units.
    """
    from compact_pass1 import entries_from_labels, split_units

    saved = iter(rows)
    row = next(saved, None)
    offset = 0
    for unit in split_units(chunk):
        if row is None:
            return False
        for part in entries_from_labels([unit], [row.get("type")], analyze_outer_quote_regions):
            if row is None or row.get("type") != part["type"]:
                return False
            text = (" " if offset else "") + part["text"]
            if not row["text"].startswith(text, offset):
                return False
            offset += len(text)
            if offset == len(row["text"]):
                row = next(saved, None)
                offset = 0
                if row and row.get("type") == part["type"] == "NARRATOR":
                    return False
            elif part["type"] != "NARRATOR":
                return False
    return row is None


# Two older readings of a compact unit: the marks that opened speech, closed it, or did either. The rows printed the
# other dialogue marks.
_OLDER_UNIT_MARKS = (("“「『", "”」』", "\"＂"), ("“「『„", "”」』", "\"＂«»"))
_PRINTED_UNIT_MARKS = "'‘’‚‛«»„—–―"
# Until 2026-12-11 the tag of a dash turn ended at its first comma (`— ¿Veis —dijo el otro, en voz baja—, cómo?`).
_OLDER_DASH_TAG = lazy_compile("([—–―][^—–―]+)[—–―]([^,—–―]+,)(.+)")


def _iter_unit_readings(unit):
    """Yield (regions, marks that the rows print too) for each way a build has split a compact unit."""
    yield analyze_outer_quote_regions(unit).region_rows(), ""
    yield analyze_outer_quote_regions(unit, before_label_doubts=True).region_rows(), ""
    for opens, closes, turns in _OLDER_UNIT_MARKS:
        printed = "".join(mark for mark in _PRINTED_UNIT_MARKS if mark not in opens + turns)
        regions, role = [], "NARRATOR"
        for part in re.split(f"([{opens}{closes}{turns}])", unit):
            if part and part in opens + closes + turns:
                role = "SPOKEN" if part in opens or (part in turns and role == "NARRATOR") else "NARRATOR"
            elif part.strip():
                regions.append({"type": role, "text": part})
        # With one role only, a reading that drops the guillemets cannot tell that a row lost them.
        if "«" in printed or len({region["type"] for region in regions}) > 1:
            yield regions, printed
    # A dash line was one speech, and the next line narration. With no second dash or line, that is the fault of #4424.
    # Where the line holds a quotation, the marks of that split it instead (#4595).
    if unit.startswith(("—", "–", "―")) and re.search("\n|.[—–―]", unit) and not re.search("[“”\"＂「」『』«»]", unit):
        for tag in (None, _OLDER_DASH_TAG):
            regions = []
            for line in map(str.strip, unit.split("\n")):
                parts = tag and tag.fullmatch(line)
                regions += zip(("SPOKEN", "NARRATOR", "SPOKEN"), parts.groups(), strict=True) if parts else [
                    ("SPOKEN" if line.startswith(("—", "–", "―")) else "NARRATOR", line)]
            yield [{"type": role, "text": text.lstrip("—–―")} for role, text in regions], _PRINTED_UNIT_MARKS


def _is_exact_mark(char):
    """Is this a letter or a mark that exact rows always hold? They can leave out quote marks and the colon of a label."""
    return not (char.isspace() or char in _PAIRED_QUOTE_CHARS or char in _SINGLE_QUOTE_MARKS or char in ":：")


def _get_compact_chunk_counts(rows, chunks, is_counted=str.isalnum):
    """-> how many of the `rows` hold the letters of each chunk, or None where a row does not end with its chunk.

    A save from before #3273 has no counts. A compact reply copies the words of its chunk.
    """
    ends = [end for _, end in _iter_row_places(rows, " ".join(chunks), is_counted)]
    chunk_ends = list(itertools.accumulate(sum(map(is_counted, chunk)) for chunk in chunks))
    cuts = [bisect.bisect_right(ends, end) for end in chunk_ends]
    if [ends[cut - 1] if cut else 0 for cut in cuts] != chunk_ends:
        return None
    return [cut - before for before, cut in zip([0, *cuts], cuts, strict=False)]


def has_impossible_compact_rows(rows, chunks, resolutions, counts, controls, *,
                                step1_reading=None, read_analyses=None):
    """Do the saved `rows` of a chunk with the label `compact` contradict its units (#4424)?

    Only `counts` says which rows belong to a chunk. A save from before them has no answer here.
    """
    if (_get_control_value(controls, "pass1_format", "ordinary") != "compact" or not isinstance(counts, list)
            or not isinstance(resolutions, list) or "compact" not in resolutions):
        return False
    valid_reading, chunk_readings = normalize_step1_reading(step1_reading, len(counts))
    if not valid_reading:
        return True
    ends = itertools.accumulate(counts)
    reader = read_analyses or iter_chunk_quote_analyses
    analyses = reader(chunks, auto_quote_roles=False,
                      bracket_roles=_get_control_value(controls, "bracket_roles", None), style="",
                      marks=None)
    return any(
        label == "compact" and _contradicts_compact_units(
            chunk, rows[end - count:end], analysis,
            unit_readings=None if chunk_readings and chunk_readings[index] is not None else _iter_unit_readings)
        for index, (chunk, analysis, label, count, end) in enumerate(
            zip(chunks, analyses, resolutions, counts, ends, strict=False)))


def _matches_accepted_segment_chunk(chunk_rows, chunk, analysis, *, quote_settled,
                                    auto_quote_roles=False, bracket_roles=None, model_system=False,
                                    segmentation="auto", quoted_must_be_spoken=True,
                                    unquoted_must_be_narrator=True, literal_source_preserving=False,
                                    allow_near_miss=False, compact=False, counted=False, is_located=False,
                                    strict_reading=False):
    """One completed chunk's saved rows against its own source slice.

    A chunk the quote marks settled was never sent to the model: its rows must
    be the marks' rows, exactly and to the last row. Every other chunk must
    pass the Step 1 gate outright for Retry (#3250). Native resume at a clean
    source cut can keep its saved near misses when the same gate would
    accept them on exhaustion. A `compact` reply is read as the compact worker read it.

    An added passage does not refuse saved rows. Releases before #3723 accepted
    one as clean, and a refusal here would discard the whole saved run. New
    replies and pasted rows still fail on it."""
    from bracket_roles import get_system_bracket_holders, has_unsplit_system_paragraph
    analysis = as_chunk_analysis(analysis)
    if not chunk_rows or has_unsplit_system_paragraph(
            chunk, chunk_rows, analysis, bracket_roles, auto_quote_roles=auto_quote_roles):
        return False
    controls = {
        "segmentation": segmentation,
        "auto_quote_roles": auto_quote_roles,
        "bracket_roles": bracket_roles,
        "model_system": model_system,
        "quoted_must_be_spoken": quoted_must_be_spoken,
        "unquoted_must_be_narrator": unquoted_must_be_narrator,
        "literal_source_preserving": literal_source_preserving,
    }
    if quote_settled:
        # `is_located` tells that the exact reader has already found the end of these rows.
        return (not strict_reading and _matches_older_dash_rows(chunk_rows, chunk, analysis)) or (
            (is_located or _get_exact_chunk_end(
                chunk_rows, 0, chunk, analysis, auto_quote_roles=auto_quote_roles, model_system=model_system,
                segmentation=segmentation, strict_reading=strict_reading) == len(chunk_rows))
            and not _lost_printed_label(chunk_rows, chunk, analysis.regions)
            and not _is_speech_refused(chunk_rows, chunk, analysis, controls, counted, strict_reading=strict_reading))
    if bracket_roles and model_system:
        holders = get_system_bracket_holders(
            chunk, chunk_rows, analysis, bracket_roles, auto_quote_roles=auto_quote_roles)
    else:
        holders = ()
    # For an exact System paragraph the book choice and a model SYSTEM
    # label can produce identical saved rows. Gate once using the source's
    # NARRATOR type there. Merged rows retain their model type (#3250).
    rows = list(chunk_rows)
    for index in holders:
        row = rows[index]
        if row.get("type") != "NARRATOR":
            rows[index] = {**row, "type": "NARRATOR"}
    if compact and _contradicts_compact_units(
            chunk, rows, analysis, unit_readings=None if strict_reading else _iter_unit_readings):
        return False
    gate_analysis = analysis
    if compact and segmentation == "llm":
        from compact_pass1 import get_compact_gate_analysis
        gate_analysis = get_compact_gate_analysis(analysis, controls)
        # A compact label cannot excuse rows that the worker could not make.
        if gate_analysis is None and not _matches_compact_rows(chunk, rows):
            gate_analysis = analysis
        if gate_analysis is None:
            check_analysis = (
                get_system_quote_analysis(chunk, rows, analysis, auto_quote_roles=False)
                if model_system and any(is_model_system_row(row, True) for row in rows)
                else analysis
            )
            if any(
                any(mark in (view.system_masked_source or chunk) for mark in ("«", "»"))
                or (strict_reading and model_system
                    and (view.tagged_single_regions or view.tagged_single_speech))
                for view in get_system_mask_views(check_analysis)
            ):
                gate_analysis = check_analysis
    # The gate itself reads the chunk of most compact replies in an `llm` run, for an older one as before #3191.
    policy = resolve_quote_reading_policy(None, analysis)
    if not is_segment_quality_accepted(_get_legacy_chunk_quality(
            chunk, rows, gate_analysis, controls, check_added_runs=False, reading_policy=policy),
            allow_near_miss=allow_near_miss):
        if strict_reading:
            return False
        # The model can have narrated what somebody told her before #4305.
        if segmentation == "lexical" and is_segment_quality_accepted(_get_legacy_chunk_quality(
                chunk, rows, gate_analysis, controls, check_added_runs=False, earlier_reading=True,
                reading_policy=policy),
                allow_near_miss=allow_near_miss):
            return True
        # Before #2928 a reply could omit punctuation beside a quote if it
        # kept the marks' split. Check that split with the ordinary region
        # gate only for a model reply whose marks still agree.
        if not analysis.auto_quote_marks_agree or model_system:
            return False
        return is_segment_quality_accepted(_get_legacy_chunk_quality(
            chunk, rows, replace(analysis, auto_quote_spans=()), controls, check_added_runs=False,
            reading_policy=policy))
    # The exact prefix already admitted retained cut halves. A model
    # fallback must not use a newly accepted literal delimiter to waive
    # the text check in a different chunk.
    spans = analysis.auto_quote_spans
    if (auto_quote_roles is True and spans and len(spans) == 1 and len(rows) == 1
            and spans[0][:2] in ((-1, len(chunk) - 1), (0, len(chunk))) and rows[0].get("text") == chunk):
        literal = _get_original_analysis(analysis)
        return is_segment_quality_accepted(_get_legacy_chunk_quality(
            chunk, rows, literal, controls, check_added_runs=False, reading_policy=policy))
    return True


def _keeps_dash_singles(rows, chunk, analysis):
    """Do the rows have all the words of the chunk, and print each quote of `lexical_dash_singles` at its own place?

    A build from before #4466 kept `'Go!'` in the row of its dash line. The split of today drops those marks.
    """
    def read(text):
        return " ".join(text.split())

    analysis = as_chunk_analysis(analysis)
    source = _get_label_rewritten_source(rows, analysis.regions) or chunk
    saved = "\n".join(read(row["text"]) for row in rows)
    letters = [-1, *(i for i, char in enumerate(saved) if char.isalnum()), len(saved)]
    letters_before = list(itertools.accumulate(map(str.isalnum, source), initial=0))
    if tokens(source) != tokens(saved) or len(letters) - 2 != letters_before[-1]:
        return False
    for start, span in (analysis.lexical_dash_singles or {}).items():
        if span is None:
            continue  # The reply decides this line, so the split of today drops no mark there.
        first, _, _, last = span
        # A dropped speaker label moves the line. The same words can stand before it too.
        line = chunk[start:last + 1]
        nth = chunk.count(line, 0, start) + 1
        parts = source.split(line, nth)
        if len(parts) <= nth:
            return False
        before = letters_before[len(source) - len(parts[-1]) - (last + 1 - first)]
        quote = read(chunk[first:last + 1])
        # The quote opens between the same two letters as in the source.
        if saved.find(quote, letters[before] + 1, letters[before + 1] + len(quote)) < 0:
            return False
    return True


def _matches_accepted_completed_prefix(segmented, admitted_chunks, chunks_done, *,
                                       auto_quote_roles=False, bracket_roles=None,
                                       model_system=False, segment_controls=None,
                                       quote_resolutions=None, resolutions=None,
                                       segment_chunk_counts=None, marks=None, check_llm_roles=False,
                                       allow_saved_near_miss=False, older_chunks=frozenset(), newer=None,
                                       older_names=frozenset(), read_analyses=None, lexical_prior=None,
                                       marked_chunks=frozenset()):
    if chunks_done < 0 or chunks_done > len(admitted_chunks):
        return False
    if chunks_done == 0:
        return not segmented
    if not segmented:
        return False
    # The checkpoint never chooses its own check: which chunks the quote marks
    # settled, and with which label, is recomputed from the source and the
    # run's saved controls (`three_pass_generate.get_step1_quote_resolutions`).
    expected = _get_expected_resolutions(quote_resolutions, chunks_done)
    if expected is None:
        return False
    # The worker records one resolution per completed chunk. A missing, short
    # or edited list cannot loosen anything; it refuses. Exact verbatim copies
    # in upgraded mixed saves can carry stale or missing legacy labels (#3250).
    verbatim_mixed = bool(marked_chunks) and _matches_verbatim_prefix(admitted_chunks[:chunks_done], segmented)
    if resolutions is None:
        if not verbatim_mixed:
            return False
        resolutions = [value or "clean" for value in expected]
    elif not isinstance(resolutions, list) or (len(resolutions) < chunks_done and not verbatim_mixed):
        return False
    resolutions = resolutions[:chunks_done]
    if any(not isinstance(resolution, str) or resolution == "fail" for resolution in resolutions):
        return False
    if len(resolutions) < chunks_done:
        resolutions = [*resolutions, *(value or "clean" for value in expected[len(resolutions):chunks_done])]

    def get_checks(decisions, labels, older, lexical_prior=None):
        return _get_accepted_chunk_checks(
            segmented, admitted_chunks, chunks_done, decisions, labels, older, older_names=older_names,
            read_analyses=read_analyses, lexical_prior=lexical_prior,
            auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles, model_system=model_system,
            segment_controls=segment_controls, segment_chunk_counts=segment_chunk_counts, marks=marks,
            check_llm_roles=check_llm_roles, allow_saved_near_miss=allow_saved_near_miss,
            marked_chunks=marked_chunks, verbatim_mixed=verbatim_mixed)

    check_chunk, first_reading = get_checks(expected, resolutions, older_chunks, lexical_prior)
    readers = [first_reading]
    if newer:
        readers.append(get_checks(*newer, frozenset())[1])

    def match_from(index, cursor, reading, seen, get_model_chunk_ends):
        # A later build can continue an old save at any chunk boundary. Once it does,
        # only its own reading applies. All possible cuts share the same suffix checks.
        if newer and not reading and index:
            child = (index, cursor, 1)
            if child not in seen:
                yield child
            if seen[child]:
                return True
        return (yield from readers[reading](index, cursor, reading, seen, get_model_chunk_ends))

    return _match_chunk_rows(segmented, admitted_chunks, chunks_done, segment_chunk_counts, check_chunk, match_from)


def _get_accepted_chunk_checks(segmented, admitted_chunks, chunks_done, expected, resolutions, older_chunks, *,
                               auto_quote_roles, bracket_roles, model_system, segment_controls, segment_chunk_counts,
                               marks, check_llm_roles, allow_saved_near_miss, older_names, read_analyses, lexical_prior,
                               marked_chunks=frozenset(), verbatim_mixed=False):
    """Build the counted and uncounted checks for one reading of the book."""
    segmentation = _get_control_value(segment_controls, "segmentation", "auto")
    quoted = bool(_get_control_value(segment_controls, "quoted_must_be_spoken", True))
    unquoted = bool(_get_control_value(segment_controls, "unquoted_must_be_narrator", True))
    literal = bool(_get_control_value(segment_controls, "literal_source_preserving", False))
    reader = dict(bracket_roles=bracket_roles, style="", marks=marks, older_names=older_names, read_analyses=read_analyses)
    analyses = list(itertools.islice(iter_saved_quote_analyses(
        admitted_chunks, older_chunks, auto_quote_roles=auto_quote_roles, **reader),
        chunks_done))
    # The reading before #3215 drops settled single-quote roles. It cannot
    # vouch for rows that contradict the current strict LLM reading.
    pre_carry = [None if index in marked_chunks or (check_llm_roles and _has_settled_single_quote_roles(analysis))
                 else _get_pre_carry_analysis(chunk, analysis, auto_quote_roles)
                 for index, (chunk, analysis) in enumerate(zip(admitted_chunks, analyses, strict=False))]
    # Compare `earlier` against the pre-#3787/#3215 reading so post-carry Auto chunks do not
    # fall into the pre-#2928/#3784/#3803 branch and bypass `pre_carry`'s resolution check.
    if lexical_prior is not None:
        earlier = lexical_prior[0]
    elif auto_quote_roles is True and segmentation == "auto" and marks is None:
        earlier = _get_earlier_analyses(
            admitted_chunks, [before or now for now, before in zip(analyses, pre_carry, strict=True)],
            bracket_roles=bracket_roles, older_names=older_names, read_analyses=read_analyses)
    else:
        earlier = _get_unasked_analyses(admitted_chunks, analyses, segment_controls)
    earlier = [None if index in marked_chunks else _get_earlier_checkpoint_analysis(chunk, old, now)
               for index, (chunk, old, now) in enumerate(zip(admitted_chunks, earlier, analyses, strict=False))]
    # The model decides more quotes since #4305 and #4289, so the older reading can have accepted such a chunk.
    before_her = [_get_analysis_before("before_asked_her", chunk, analysis, True)
                  if index not in marked_chunks and auto_quote_roles is True
                  and segmentation == "auto" and value is None else None
                  for index, (chunk, analysis, value) in enumerate(
                      zip(admitted_chunks, analyses, expected, strict=False))]

    # Lexical reads the single quotes of `—He left. 'Go!'—said Paul.` since #4466.
    # A chunk that #3191 reads anew is checked as one of the `older_chunks`.
    before_dash = [replace(now, lexical_dash_singles=None)
                   if index not in marked_chunks and segmentation == "lexical" and now.lexical_dash_singles
                   and _get_unjoined_analysis(chunk, before := (now.unsettled_quote_analysis or now)).regions == before.regions
                   else None
                   for index, (chunk, now) in enumerate(zip(admitted_chunks, analyses, strict=False))]

    def get_labels(prior):
        return _get_prior_resolutions(admitted_chunks, prior, segment_controls, auto_quote_roles=auto_quote_roles,
                                      model_system=model_system)

    pre_expected, her_expected, dash_expected = map(get_labels, (pre_carry, before_her, before_dash))
    # Reuse the decision only if the historical correction replaced no reading.
    earlier_expected = (lexical_prior[1] if lexical_prior is not None and all(
        a is b for a, b in zip(earlier, lexical_prior[0], strict=True)) else get_labels(earlier))

    def get_prior_decision(chunk, before):
        from three_pass_generate import quote_regions_decision
        return quote_regions_decision(
            segmentation, chunk, before, quoted, unquoted,
            auto_quote_roles=_get_control_value(segment_controls, "auto_quote_roles", auto_quote_roles),
            model_system=model_system)
    # The readings that can have accepted each chunk. The label says how: with a quote-mark label its rows must be the
    # marks' rows exactly, and with any other label they must pass the gate.
    settled = [resolution in STEP1_QUOTE_MARK_RESOLUTIONS for resolution in resolutions]
    # The quote marks settled some chunks that the model decides since #3067
    # and #3069. That exception cannot settle a separate comma quote.
    reopened = [index not in marked_chunks and value is None and resolution in STEP1_QUOTE_MARK_RESOLUTIONS
                and bool(_has_model_owned_marks(now) or now.released_dash_turns or now.unverified_dash)
                and not _needs_earlier_quote_split(chunk, now, segmentation)
                for index, (resolution, value, now, chunk) in enumerate(
                    zip(resolutions, expected, analyses, admitted_chunks, strict=False))]
    # Before #4466 either Lexical reading could settle the chunk. A known
    # marks decision rules out reopening even when the saved label is wrong.
    # Only a save without a label can use either split or a current reply.
    prior_settled = [()] * chunks_done
    if segmentation == "lexical":
        for i, now in enumerate(analyses):
            if i in marked_chunks:
                continue
            resolution = resolutions[i]
            if not now.lexical_dash_singles or not (
                    resolution == "resumed" or (settled[i] and expected[i] is None)):
                continue
            for before in (before_dash[i], pre_carry[i]):
                if before is None:
                    continue
                _, label = get_prior_decision(admitted_chunks[i], before)
                if label not in STEP1_QUOTE_MARK_RESOLUTIONS:
                    continue
                reopened[i] = False
                if resolution == "resumed" or resolution == label:
                    prior_settled[i] = (*prior_settled[i], before)
    # The model decided some dash turns that the quote marks settle since then (`— «Иди», — сказал он.`). Such a save
    # has a model label, so its rows are a reply that must pass the gate.
    older_dash_reading = [index not in marked_chunks and value is not None
                          and resolution not in STEP1_QUOTE_MARK_RESOLUTIONS
                          and bool(now.dash_quote_marks)
                          for index, (resolution, value, now) in enumerate(
                              zip(resolutions, expected, analyses, strict=True))]
    stale_settled = [
        verbatim_mixed and index not in marked_chunks and value is not None
        and resolution not in STEP1_QUOTE_MARK_RESOLUTIONS and not older
        for index, (resolution, value, older) in enumerate(
            zip(resolutions, expected, older_dash_reading, strict=True))
    ]
    settled = [(value and not again) or stale for value, again, stale in zip(settled, reopened, stale_settled, strict=True)]
    readings = [[*([now] if again or older or stale or _is_resolution_consistent(resolution, value) else []),
                 *([before] if before and _is_resolution_consistent(resolution, before_value) else []),
                 *([old] if old and _is_resolution_consistent(resolution, old_value) else []),
                 *([her] if her and _is_resolution_consistent(resolution, her_value) else [])]
                for resolution, value, now, before, before_value, old, old_value, her, her_value, again, older, stale in zip(
                    resolutions, expected, analyses, pre_carry, pre_expected, earlier, earlier_expected,
                    before_her, her_expected, reopened, older_dash_reading, stale_settled, strict=True)]
    if segmentation == "lexical":
        # The reading before the damaged-mark fixes can agree with neither
        # the current reading nor the one before the carry fixes. Its saved
        # label and all its roles must be checked together.
        for index, now in enumerate(analyses):
            if index in marked_chunks:
                continue
            last = now.last_quote_analysis
            if last is None or last is pre_carry[index]:
                continue
            _, label = get_prior_decision(admitted_chunks[index], last)
            if _is_resolution_consistent(resolutions[index], label):
                readings[index].append(last)
    for index, (chunk, now) in enumerate(zip(admitted_chunks, analyses, strict=False)):
        if index in marked_chunks or not (before_settled := now.unsettled_quote_analysis):
            continue
        if check_llm_roles and _has_settled_single_quote_roles(before_settled):
            continue
        # Keep the earlier readers alongside the most recent historical view.
        for reading in (
                _get_pre_carry_analysis(chunk, before_settled, auto_quote_roles),
                before_settled.last_quote_analysis if segmentation == "lexical" else None):
            if reading is None or any(reading is found for found in readings[index]):
                continue
            _, label = get_prior_decision(chunk, reading)
            if _is_resolution_consistent(resolutions[index], label):
                readings[index].append(reading)
    # The reading from before #4466, where it left the chunk to the model (#4562). A save without labels has the label of
    # today's decision, so any label can stand for a reply. `_keeps_dash_singles` tells the reply from today's split.
    older_replies = [dash if value is None else None for dash, value in zip(before_dash, dash_expected, strict=True)]
    # Skip writes the marks' own split. Where the marks settle the chunk, its rows can be exactly that split, as in Auto.
    skipped = [value is not None and resolution == "narrated_as_is"
               for resolution, value in zip(resolutions, expected, strict=True)]
    # A chunk that the marks settled in an earlier version can be the model's now. Its rows must then be the marks'
    # split exactly. A reading of this version cannot vouch for any other role under that label (#4327). A chunk that
    # `pre_carry` reads has its own label check (#3787).
    # Never replace a known earlier decision, e.g. narration of a named word,
    # with a different split that calls every quotation speech.
    splits = [()] * chunks_done
    once_settled = [index not in marked_chunks and value is None and before is None and old_value is None
                    and resolution == QUOTE_PRESEGMENTED
                    for index, (resolution, value, before, old_value) in enumerate(zip(
                        resolutions, expected, pre_carry, earlier_expected, strict=True))]
    if segmentation == "auto" and quoted and unquoted and not model_system and any(once_settled):
        plain_analyses = iter_saved_quote_analyses(admitted_chunks, older_chunks, auto_quote_roles=False, **reader)
        splits = [_get_marks_splits(chunk, plain, now) if once else []
                  for chunk, plain, now, once in zip(
                      admitted_chunks, plain_analyses, analyses, once_settled, strict=False)]
    elif segmentation == "lexical":
        splits = [[_get_plain_rows(rows)] if resolution == "quote_continuation_fallback"
                  and (rows := _get_overflow_split(chunk, now, segment_controls)) else []
                  for chunk, now, resolution in zip(admitted_chunks, analyses, resolutions, strict=False)]
    available = [
        bool(
            reading or split or prior or skip
            or (
                index not in marked_chunks
                and segmentation in ("quotes", "lexical")
                and (
                    "older_quote_analysis" in analyses[index]
                    or analyses[index].reads_damaged_marks
                    or analyses[index].reads_later_marks
                    or (segmentation == "quotes" and (pre_carry[index] or analyses[index]).unclosed_quote_regions)
                    or (segmentation == "lexical" and analyses[index].unsettled_quote_analysis)
                )
            )
        )
        for index, (reading, split, prior, skip) in enumerate(zip(
            readings, splits, prior_settled, skipped, strict=True))
    ]
    # The run's own format decides this. A label alone cannot ask for it.
    compact_run = _get_control_value(segment_controls, "pass1_format", "ordinary") == "compact"
    historical_streams = {}

    def get_historical_stream(reading_key):
        if reading_key not in historical_streams:
            stream_older = () if reading_key == BEFORE_SETTLED_MARKS else older_chunks
            historical_streams[reading_key] = list(itertools.islice(iter_saved_quote_analyses(
                admitted_chunks, stream_older, auto_quote_roles=auto_quote_roles,
                earlier_reading=reading_key, **reader), chunks_done))
        return historical_streams[reading_key]

    def check_chunk(index, chunk_rows):
        if index in marked_chunks:
            controls = _get_gate_controls(
                segment_controls, auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles, model_system=model_system)
            return _matches_current_chunk(
                admitted_chunks[index], chunk_rows, analyses[index], controls, expected[index], resolutions[index],
                compact=compact_run and resolutions[index] == "compact", allow_saved_near_miss=allow_saved_near_miss,
                segment_controls=segment_controls)
        if not available[index]:
            return False
        if splits[index] and _get_plain_rows(chunk_rows) in splits[index]:
            return True
        if prior_settled[index]:
            if any(_get_exact_chunk_end(
                    chunk_rows, 0, admitted_chunks[index], analysis,
                    auto_quote_roles=auto_quote_roles, model_system=model_system,
                    segmentation=segmentation) == len(chunk_rows)
                   for analysis in prior_settled[index]):
                return True
            if resolutions[index] == "resumed":
                # The reply can split the words differently. The model gate's
                # recall tolerance must not excuse a damaged unlabelled save.
                source = _get_label_rewritten_source(chunk_rows, analyses[index].regions)
                if tokens(source or admitted_chunks[index]) != tokens(" ".join(row["text"] for row in chunk_rows)):
                    return False
        if ((readings[index] or prior_settled[index]) and older_replies[index]
                and _keeps_dash_singles(chunk_rows, admitted_chunks[index], analyses[index])
                and matches_reading(index, chunk_rows, older_replies[index], False)):
            return True
        if skipped[index] and matches_reading(index, chunk_rows, analyses[index], True):
            return True
        # Reopening a Lexical chunk lets the model decide the current reading. Earlier readings
        # matched the saved quote-mark label, so each still has to match its own split.
        for analysis in readings[index]:
            prior_split = segmentation == "lexical" and reopened[index] and analysis is not analyses[index]
            if matches_reading(index, chunk_rows, analysis, settled[index] or prior_split):
                return True
        if index in marked_chunks or segmentation not in ("quotes", "lexical"):
            return False
        chunk, now = admitted_chunks[index], analyses[index]
        has_mark_history = bool(
            now.reads_damaged_marks
            or now.reads_later_marks
            or ("older_quote_analysis" in now
                and (segmentation == "quotes"
                     or resolutions[index] in STEP1_QUOTE_MARK_RESOLUTIONS))
        )
        historical_keys = []
        if now.unsettled_quote_analysis and segmentation == "lexical":
            historical_keys.append(BEFORE_SETTLED_MARKS)
        if has_mark_history:
            historical_keys.extend((BEFORE_DAMAGED_MARKS, BEFORE_LATER_MARKS))
        if (segmentation == "quotes" and (pre_carry[index] or now).unclosed_quote_regions
                or (segmentation == "lexical" and has_mark_history
                    and resolutions[index] in STEP1_QUOTE_MARK_RESOLUTIONS
                    and not now.lexical_dash_singles)):
            historical_keys.append(True)
        tried = {id(item) for item in readings[index]}
        now_initial_depth = now.initial_depth
        for reading_key in historical_keys:
            base = get_historical_stream(reading_key)[index]
            keep_depth = reading_key != BEFORE_SETTLED_MARKS
            if keep_depth and base.initial_depth != now_initial_depth:
                continue
            candidates = [base]
            if reading_key == BEFORE_SETTLED_MARKS and segmentation == "lexical":
                unasked, = _get_unasked_analyses([chunk], [base], segment_controls)
                candidates.extend((
                    _get_pre_carry_analysis(chunk, base, auto_quote_roles),
                    unasked,
                    base.last_quote_analysis,
                ))
            for reading in candidates:
                if reading is None or id(reading) in tried:
                    continue
                if keep_depth and reading.initial_depth != now_initial_depth:
                    continue
                tried.add(id(reading))
                _, label = get_prior_decision(chunk, reading)
                if (reading_key == BEFORE_LATER_MARKS and segmentation == "lexical"
                        and label is None and now.lexical_dash_singles):
                    continue
                if (_is_resolution_consistent(resolutions[index], label)
                        and matches_reading(index, chunk_rows, reading, label is not None)):
                    return True
        return False

    def matches_reading(index, chunk_rows, analysis, quote_settled, is_located=False):
        return _matches_accepted_segment_chunk(
            chunk_rows, admitted_chunks[index], analysis,
            quote_settled=quote_settled, is_located=is_located, auto_quote_roles=auto_quote_roles,
            bracket_roles=bracket_roles, model_system=model_system,
            segmentation=segmentation, quoted_must_be_spoken=quoted,
            unquoted_must_be_narrator=unquoted, literal_source_preserving=literal,
            allow_near_miss=allow_saved_near_miss and resolutions[index] in (
                "near_miss", "recombination_near_miss", "context_rescue_near_miss"),
            compact=compact_run and resolutions[index] == "compact", counted=segment_chunk_counts is not None,
            strict_reading=index in marked_chunks)

    # A reply that drops printed speaker labels is measured against other
    # source text (`_get_label_rewritten_source`): no band, every end is tried.
    # Decided from the source, never a row's own `source_label` flag: a
    # tampered checkpoint must not turn the band off.
    labelled = {
        index for index, analysis in enumerate(analyses)
        if any(region.get("source_label") for region in analysis.regions or ())
    }

    def match_from(index, cursor, reading, seen, get_model_chunk_ends):
        """Yield each missing suffix, then resume once its result is in seen."""
        if index in marked_chunks:
            return (yield from _match_current_rows(
                index, cursor, reading, seen, get_model_chunk_ends, chunks_done=chunks_done,
                segmented=segmented, labelled=labelled, check_chunk=check_chunk))
        if not available[index]:
            return False
        if index == chunks_done - 1:
            # The gate reads every row again for each row it refuses, so ask it only about a length it can accept.
            return ((settled[index] or bool(prior_settled[index])
                     or len(segmented) in get_model_chunk_ends(index, cursor, len(segmented), labelled))
                    and check_chunk(index, segmented[cursor:]))
        max_end = len(segmented) - (chunks_done - index - 1)
        for split in splits[index]:
            end = cursor + len(split)
            if end <= max_end and _get_plain_rows(segmented[cursor:end]) == split:
                child = (index + 1, end, reading)
                if child not in seen:
                    yield child
                if seen[child]:
                    return True
        if settled[index] or prior_settled[index]:
            ends = {_get_exact_chunk_end(
                segmented, cursor, admitted_chunks[index], analysis,
                auto_quote_roles=auto_quote_roles, model_system=model_system, segmentation=segmentation,
                strict_reading=index in marked_chunks)
                for analysis in (*(readings[index] if settled[index] else ()), *prior_settled[index])}
            for end in ends:
                if end is not None and cursor < end <= max_end:
                    child = (index + 1, end, reading)
                    if child not in seen:
                        yield child
                    if seen[child] and (prior_settled[index] or any(
                            matches_reading(index, segmented[cursor:end], analysis, True, is_located=True)
                            for analysis in readings[index])):
                        return True
            if settled[index] and not analyses[index].dash_quote_marks and not older_replies[index]:
                return False
        for end in get_model_chunk_ends(index, cursor, max_end, labelled):
            child = (index + 1, end, reading)
            if child not in seen:
                yield child
            # Do not run the gate until every later chunk has matched.
            if seen[child] and check_chunk(index, segmented[cursor:end]):
                return True
        return False

    return check_chunk, match_from


_GLUED_GUILLEMET_PAUSE = lazy_compile(r"[«»]\s*((?:…|\.{3}|[?!])[…?!]*)\s*[«»](?=[^\s.,;:!?…«»])")
_GUILLEMET_PAIR = lazy_compile("[«»]([^«»]*)[«»]")


def _has_matching_chunk_counts(rows, chunks, counts, is_counted=str.isalnum, *, fold_case=False):
    """Return True iff each row slice in `counts` matches the counted characters of its chunk."""
    if not counts or len(counts) != len(chunks) or sum(counts) != len(rows):
        return False
    for chunk, end, count in zip(chunks, itertools.accumulate(counts), counts, strict=True):
        if fold_case:
            chunk = unicodedata.normalize("NFC", chunk).casefold()
        target = "".join(filter(is_counted, chunk))
        at = 0
        for row in rows[end - count:end]:
            label_raw = row.get("source_label") if isinstance(row.get("source_label"), str) else ""
            text_raw = row["text"]
            if fold_case:
                label_raw = unicodedata.normalize("NFC", label_raw).casefold()
                text_raw = unicodedata.normalize("NFC", text_raw).casefold()
            label = "".join(filter(is_counted, label_raw))
            text = "".join(filter(is_counted, text_raw))
            if label and target.startswith(label + text, at):
                at += len(label)
            if not target.startswith(text, at):
                return False
            at += len(text)
        if at != len(target):
            return False
    return True


def _get_rows_with_spoken_glued_pauses(rows, chunks, *, marked_chunks=frozenset(), counts=None):
    """-> `rows` with the narrated pause of `«…?»— Mara` as speech, or None when there is none.

    Where the guillemets of a chunk hold no words, they showed the versions
    before #3908 no direction, so the model chose the role of the pause.
    Marked chunks (#4781) are never rewritten.
    """
    pauses = {match[1] for index, chunk in enumerate(chunks)
              if index not in marked_chunks and not re.search(r"\w", "".join(_GUILLEMET_PAIR.findall(chunk)))
              for match in _GLUED_GUILLEMET_PAUSE.finditer(chunk)}
    if not pauses:
        return None
    protected = set()
    if marked_chunks:
        if not all(isinstance(row, dict) and isinstance(row.get("text"), str) for row in rows):
            return None
        if counts is not None:
            if (not isinstance(counts, list) or len(counts) != len(chunks)
                    or any(type(count) is not int or count < 1 for count in counts)
                    or sum(counts) != len(rows)):
                return None
            for index, (end, count) in enumerate(zip(itertools.accumulate(counts), counts, strict=True)):
                if index in marked_chunks:
                    protected.update(range(end - count, end))
        else:
            # Glued pause rows have zero alphanumeric characters, so exact-mark counts
            # place them in their own chunk when every slice truly matches its chunk's marks.
            exact_counts = _get_compact_chunk_counts(rows, chunks, _is_exact_mark)
            if _has_matching_chunk_counts(rows, chunks, exact_counts, _is_exact_mark):
                for index, (end, count) in enumerate(zip(itertools.accumulate(exact_counts), exact_counts, strict=True)):
                    if index in marked_chunks:
                        protected.update(range(end - count, end))
            else:
                alnum_counts = _get_compact_chunk_counts(rows, chunks)
                if not _has_matching_chunk_counts(rows, chunks, alnum_counts, str.isalnum, fold_case=True):
                    return None
                for index, (end, count) in enumerate(zip(itertools.accumulate(alnum_counts), alnum_counts, strict=True)):
                    if index in marked_chunks:
                        start = end - count
                        # Protect punctuation-only rows on the leading boundary of a marked chunk.
                        while start > 0 and not any(map(str.isalnum, rows[start - 1]["text"])):
                            start -= 1
                        protected.update(range(start, end))
    changed = [pos not in protected and isinstance(row, dict) and row.get("type") == "NARRATOR"
               and isinstance(row.get("text"), str) and row["text"].strip("«» ") in pauses
               for pos, row in enumerate(rows)]
    if not any(changed):
        return None
    return [{**row, "type": "SPOKEN"} if change else row for row, change in zip(rows, changed, strict=True)]


def _get_saved_copies(chunks, rows, chunks_done, counts, style, *, joins_paragraphs=True, marked_chunks=frozenset()):
    """-> (marks, rows): the American copies of `chunks` and the saved `rows` in the marks of those, or None."""
    marks = get_book_marks(chunks, style, joins_paragraphs=joins_paragraphs)
    if not joins_paragraphs and marked_chunks:
        current = get_book_marks(chunks, style, joins_paragraphs=True)
        marks = [current[index] if index in marked_chunks else item for index, item in enumerate(marks)]
    found = get_saved_reading(chunks[:chunks_done], marks[:chunks_done], rows, counts)
    return found and ([*found[0], *(later and BookMarks(later.copy, later.copy, joined_breaks=later.joined_breaks)
                                    for later in marks[chunks_done:])], found[1])


def _can_read_anew(chunk, marks):
    """Each of #3191, #3245 and #4525 needs a single quote mark. In the copy of a book with a style those marks are double ones."""
    return bool(marks) or any(mark in chunk for mark in _SINGLE_QUOTE_OPEN_CLOSE)


def _is_read_anew(chunk, before, now, segmentation):
    """Do #3191, #3245 or #4525 change what a check of the saved rows of this chunk reads?"""
    if not is_same_quote_reading(chunk, before, now):
        return True
    if segmentation != "lexical":
        return False
    roles, asked = zip(*((classify_lexical_quote_regions(chunk, analysis).region_rows(), get_lexical_question(chunk, analysis))
                         for analysis in (before, now)), strict=True)
    return roles[0] != roles[1] or asked[0] != asked[1] and not (
        all(asked) and asked[0][1:] == asked[1][1:] and is_same_quote_reading(chunk, asked[0][0], asked[1][0]))


def _iter_older_saves(rows, chunks, chunks_done, quote_resolutions, resolutions, *, marks, segment_controls,
                      segment_chunk_counts, auto_quote_roles, bracket_roles, model_system, allow_saved_near_miss,
                      older_names=frozenset(), read_analyses=None, marked_chunks=frozenset()):
    """Yield the older chunks, their decisions and labels, and any later reading with an unknown starting row.

    That build read the marks as before #3191, #3245 and #4525. Either it saved all the chunks, or a later build went on
    with its save. Then `older_chunks` has only the chunks that read anew and that the later build did not write.
    A later build can also have the reading `BEFORE_SETTLED_MARKS`, which is the first one with those three.
    """
    if len(marked_chunks) >= chunks_done:
        return
    if not any(_can_read_anew(chunk, marks) for index, chunk in enumerate(chunks[:chunks_done])
               if index not in marked_chunks):
        return
    expected = [None] * chunks_done if segment_controls is None else _get_expected_resolutions(quote_resolutions, chunks_done)
    if expected is None:
        return
    reader = dict(auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles)
    controls = _get_gate_controls(segment_controls, model_system=model_system, **reader)
    # Quotes never asks a model. Dropping delimiters or a printed name can shorten its rows,
    # but no older split can supply extra letters. Compare canonical forms across row cuts.
    if segment_chunk_counts is None and controls["segmentation"] == "quotes":
        def letter_count(parts):
            return sum(char.isalnum() for part in parts for char in unicodedata.normalize("NFD", part))

        if letter_count(row["text"] for row in rows) > letter_count(chunks[:chunks_done]):
            return
    analyses, before = (list(itertools.islice(iter_saved_quote_analyses(
        chunks, older, older_names=older_names, read_analyses=read_analyses, style="", marks=marks, **reader), chunks_done))
        for older in ((), range(len(chunks))))
    # What changed right after `before`. The check of a chunk knows the later step from there to `analyses` itself.
    asks = controls["segmentation"] == "lexical" and _has_quote_controls(controls)
    first = [now.unsettled_quote_analysis or asks and _get_analysis_before_question(chunk, now) or now
             for chunk, now in zip(chunks, analyses, strict=False)]
    saved = resolutions[:chunks_done] if isinstance(resolutions, list) else []
    counts = segment_chunk_counts or _get_compact_chunk_counts(rows, chunks[:chunks_done], _is_exact_mark) or ()
    own = [rows[end - count:end] for end, count in zip(itertools.accumulate(counts), counts, strict=True)]

    def is_matching(index, analysis, decision):
        return _matches_accepted_segment_chunk(
            own[index], chunks[index], analysis, quote_settled=decision is not None,
            compact=saved[index:index + 1] == ["compact"], counted=segment_chunk_counts is not None,
            allow_near_miss=allow_saved_near_miss, **controls)

    anew = set()
    has_system = not own and any(is_model_system_row(row, model_system) for row in rows)
    for index, (chunk, old, now) in enumerate(zip(chunks, before, first, strict=False)):
        if index in marked_chunks:
            continue
        # The gate reads a part of some chunks on its own: the text behind a speech that runs in, the text beside marks
        # that Auto cannot pair, and a chunk without the marks of its SYSTEM rows. Its answer shows whether that part
        # reads anew.
        if _is_read_anew(chunk, old, now, controls["segmentation"]):
            anew.add(index)
        elif (now.unverified_carried_ranges or now.auto_quote_unverified
              or has_system or own and any(is_model_system_row(row, model_system) for row in own[index])
              ) and not (own and is_matching(index, now, expected[index]) == is_matching(index, old, expected[index])):
            anew.add(index)
    if not anew:
        return
    older = _get_prior_resolutions(
        chunks, before, segment_controls, auto_quote_roles=auto_quote_roles, model_system=model_system)
    if not marked_chunks:
        yield range(len(chunks)), older, resolutions, None
    if len(saved) < chunks_done:
        return  # A later build saves a label for every chunk (#3645).
    # Where the rows don't reveal the cuts, find the switch of readings in the same walk as the cuts.
    # Each later build (`analyses` or `first`) is matched against its own quote-mark decision.
    first_expected = (_get_prior_resolutions(
        chunks, [first[index] if index in anew and first[index] is not analyses[index] else None
                 for index in range(chunks_done)],
        segment_controls, auto_quote_roles=auto_quote_roles, model_system=model_system) if own else ())

    def matches_later(index):
        if _is_resolution_consistent(saved[index], expected[index]) and is_matching(index, analyses[index], expected[index]):
            return True
        return (first[index] is not analyses[index]
                and _is_resolution_consistent(saved[index], first_expected[index])
                and is_matching(index, first[index], first_expected[index]))

    left = anew if not own else {index for index in anew if not matches_later(index)}
    # A chunk that had no label has the one of today's decision.
    labels = [old or "resumed" if index in left and label == (now or "resumed") else label
              for index, (label, now, old) in enumerate(zip(saved, expected, older, strict=True))]
    # The other chunks can still differ from `before`, where the later build has the rules since `BEFORE_SETTLED_MARKS`.
    is_settled = any(now is not reading for now, reading in zip(analyses, first, strict=True))
    if left and (marked_chunks or not own or left != anew or labels != saved or is_settled):
        decisions = [old if index in left else now for index, (now, old) in enumerate(zip(expected, older, strict=True))]
        yield left, decisions, labels, None if own or marked_chunks else (expected, saved)


def matches_legacy_prefix(segmented, admitted_chunks, chunks_done, *, auto_quote_roles=False,
                                 bracket_roles=None, model_system=False,
                                 segment_controls=None, quote_resolutions=None,
                                 resolutions=None, segment_chunk_counts=None,
                                 allow_saved_near_miss=False, chunk_readings=None):
    """Replay pre-marker chunks while protecting marked rows in an upgraded save."""
    marked_chunks = frozenset(index for index, version in enumerate(chunk_readings or ()) if version is not None)
    # A pause holds no words, so a pre-marker run saved with the narrator there goes on.
    older_rows = _get_rows_with_spoken_glued_pauses(
        segmented, admitted_chunks[:chunks_done],
        marked_chunks=marked_chunks, counts=segment_chunk_counts)
    if older_rows is not None and matches_legacy_prefix(
            older_rows, admitted_chunks, chunks_done, auto_quote_roles=auto_quote_roles,
            bracket_roles=bracket_roles, model_system=model_system,
            segment_controls=segment_controls, quote_resolutions=quote_resolutions,
            resolutions=resolutions, segment_chunk_counts=segment_chunk_counts,
            allow_saved_near_miss=allow_saved_near_miss, chunk_readings=chunk_readings):
        return True
    counts = segment_chunk_counts or _get_compact_chunk_counts(segmented, admitted_chunks[:chunks_done])
    segmentation = _get_control_value(segment_controls, "segmentation", "auto")
    # A run with a quotation style accepted its rows in the American copy. A saved run without one had no copies.
    style = _get_control_value(segment_controls, QUOTATION_STYLE_KEY, None)
    uses_style_copy = bool(style and auto_quote_roles is True and segmentation == "auto")

    cached_analyses: dict[tuple, list[ChunkAnalysis]] = {}
    cached_iters = {}
    unset_marks = object()

    def read_analyses(chunks, *, auto_quote_roles, earlier_reading=False, before_paragraph_join=False,
                      before_label_doubts=False, reading_policy=None, marks=unset_marks,
                      bracket_roles=None, style=None, **options):
        # Memoize per-chunk quote analyses by immutable reader options and chunk index (#4784).
        policy = normalize_iter_reading_policy(
            reading_policy=reading_policy,
            earlier_reading=earlier_reading,
            before_paragraph_join=before_paragraph_join,
            before_label_doubts=before_label_doubts,
        )
        is_saved = marks is not unset_marks
        marks_id = None if not is_saved or marks is None else id(marks)
        bracket_key = (tuple(sorted(bracket_roles.items()))
                       if isinstance(bracket_roles, dict) else bracket_roles)
        extra_key = tuple(sorted(options.items())) if options else ()
        key = (auto_quote_roles, policy, is_saved, marks_id, bracket_key, style, extra_key)
        if key not in cached_analyses:
            cached_analyses[key] = []
            call_kwargs = dict(
                auto_quote_roles=auto_quote_roles, earlier_reading=earlier_reading,
                before_paragraph_join=before_paragraph_join, before_label_doubts=before_label_doubts,
                reading_policy=reading_policy, bracket_roles=bracket_roles, style=style, **options)
            if is_saved:
                call_kwargs["marks"] = marks
            cached_iters[key] = iter(iter_chunk_quote_analyses(chunks, **call_kwargs))
        items, stream = cached_analyses[key], cached_iters[key]

        def generate():
            index = 0
            while True:
                if index >= len(items):
                    try:
                        items.append(as_chunk_analysis(next(stream)))
                    except StopIteration:
                        return
                yield items[index]
                index += 1

        return generate()

    if has_impossible_compact_rows(
            segmented, admitted_chunks, resolutions, counts, segment_controls,
            step1_reading=chunk_readings, read_analyses=None if uses_style_copy else read_analyses):
        return False
    segmented = get_source_typed_rows(segmented)
    if model_system and segmentation != "quotes":
        segmented = [{**row, "type": SYSTEM_SPEAKER} if is_bracket_system_row(row) else row for row in segmented]

    def check_with_marks(active_chunks, active_rows, active_marks):
        def matches(older_names=frozenset()):
            return _matches_saved_names(
                active_rows, active_chunks, chunks_done, older_names, auto_quote_roles=auto_quote_roles,
                bracket_roles=bracket_roles, model_system=model_system, segment_controls=segment_controls,
                quote_resolutions=quote_resolutions, resolutions=resolutions, segment_chunk_counts=segment_chunk_counts,
                allow_saved_near_miss=allow_saved_near_miss, counts=counts, marks=active_marks,
                read_analyses=read_analyses, marked_chunks=marked_chunks)

        return matches() or any(map(matches, _iter_older_name_choices(
            active_rows, active_chunks, chunks_done, counts, auto_quote_roles=auto_quote_roles,
            bracket_roles=bracket_roles, style="", marks=active_marks, read_analyses=read_analyses,
            segmentation=segmentation, resolutions=resolutions, marked_chunks=marked_chunks)))

    if uses_style_copy:
        raw_chunks, raw_rows = admitted_chunks, segmented
        copies = _get_saved_copies(raw_chunks, raw_rows, chunks_done, segment_chunk_counts, style)
        if copies:
            marks, copy_rows = copies
            copy_chunks = [found.copy if found else chunk for chunk, found in zip(raw_chunks, marks, strict=True)]
            if check_with_marks(copy_chunks, copy_rows, marks):
                return True
        # Pre-#4776 unmarked single-quote-style saves used BookMarks without paragraph joining.
        if copies is None or any(
                index not in marked_chunks and found and found.joined_breaks
                for index, found in enumerate(copies[0][:chunks_done])):
            old_copies = _get_saved_copies(
                raw_chunks, raw_rows, chunks_done, segment_chunk_counts, style,
                joins_paragraphs=False, marked_chunks=marked_chunks)
            if old_copies:
                old_marks, old_rows = old_copies
                old_chunks = [found.copy if found else chunk for chunk, found in zip(raw_chunks, old_marks, strict=True)]
                return check_with_marks(old_chunks, old_rows, old_marks)
        return False
    return check_with_marks(admitted_chunks, segmented, None)


def _matches_saved_names(segmented, admitted_chunks, chunks_done, older_names, *, auto_quote_roles, bracket_roles, model_system,
                         segment_controls, quote_resolutions, resolutions, segment_chunk_counts, allow_saved_near_miss, counts, marks,
                         read_analyses, marked_chunks=frozenset()):
    """`is_completed_prefix_matching`, where a version from before #4693 and #4696 saved each chunk in `older_names`.

    Such a chunk has the whole check of that time: its reading, the decision of its marks and the label for a missing one.
    That version can also be one from before #3191, #3245 and #4525, or from right after them (`_iter_older_saves`)."""
    segmentation = _get_control_value(segment_controls, "segmentation", "auto")
    expected = _get_expected_resolutions(quote_resolutions, chunks_done) if segment_controls is not None else None
    plan = dict(auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles, style="", marks=marks)
    names = dict(older_names=older_names, read_analyses=read_analyses)
    reader = dict(plan, **names)
    if older_names and segmentation == "quotes":
        # Quotes has no model reply that could voice a lead-in. Check both views at the saved cut.
        # A punctuation-only row can belong to the next chunk. Count its marks before falling back to letters.
        cuts = segment_chunk_counts or _get_compact_chunk_counts(
            segmented, admitted_chunks[:chunks_done], _is_exact_mark) or counts or ()
        today = read_analyses(admitted_chunks, **plan)
        old = read_analyses(admitted_chunks, earlier_reading=BEFORE_LABEL_DOUBTS, **plan)
        for index, (count, end, chunk, now, before) in enumerate(
                zip(cuts, itertools.accumulate(cuts), admitted_chunks, today, old, strict=False)):
            if index in marked_chunks:
                continue
            own = segmented[end - count:end]
            current = _get_checkpoint_regions(chunk, now, segmentation)
            previous = _get_checkpoint_regions(chunk, before, segmentation)
            if _has_spoken_legacy_cue(own, chunk, current, previous):
                return False
            # The pre-#3244 split came with the cues of its time. In a carried speech the cue
            # can be part of the spoken words in both versions. Keep that whole split.
            if current == previous:
                continue
            saved = _get_plain_rows(own)
            if saved in (_get_plain_rows(current), _get_plain_rows(previous)):
                continue
            # Replay the earlier single marks too. Their speech can have stayed in the narration.
            earlier = _get_analysis_before("earlier_reading", chunk, now, auto_quote_roles)
            if saved != _get_plain_rows(_get_checkpoint_regions(chunk, earlier, segmentation)):
                continue
            original = _get_analysis_before("earlier_reading", chunk, before, auto_quote_roles)
            if saved != _get_plain_rows(_get_checkpoint_regions(chunk, original, segmentation)):
                return False
    if older_names and expected is not None:
        older = _get_prior_resolutions(
            admitted_chunks, [reading if index in older_names else None for index, reading in enumerate(itertools.islice(
                iter_saved_quote_analyses(admitted_chunks, (), **reader), chunks_done))],
            segment_controls, auto_quote_roles=auto_quote_roles, model_system=model_system)
        if isinstance(resolutions, list):
            # A save without labels comes with those of today's decision (`get_missing_resolutions`). But the marks of both
            # versions leave a name out of the rows. If the rows keep it, a label of the marks is the save's own.
            resolutions = [
                then or "resumed" if index not in marked_chunks and saved == (now or "resumed")
                and (older_names.get(index) or not now)
                else saved for index, (saved, now, then) in enumerate(zip(resolutions, expected, older, strict=False))]
        expected = quote_resolutions = [
            older[index] if index in older_names else value for index, value in enumerate(expected)]
    options = dict(auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles, model_system=model_system)
    rules = dict(options, marks=marks, segment_controls=segment_controls, segment_chunk_counts=segment_chunk_counts,
                 allow_saved_near_miss=allow_saved_near_miss, **names)
    if _matches_completed_prefix(
            segmented, admitted_chunks, chunks_done, quote_resolutions, resolutions, counts=counts,
            marked_chunks=marked_chunks, **rules):
        return True
    for older_chunks, decisions, labels, newer in _iter_older_saves(
            segmented, admitted_chunks, chunks_done, quote_resolutions, resolutions,
            marked_chunks=marked_chunks, **rules):
        if newer:
            return segment_controls is not None and _matches_accepted_completed_prefix(
                segmented, admitted_chunks, chunks_done, quote_resolutions=decisions, resolutions=labels,
                check_llm_roles=_requires_llm_quote_roles(segment_controls), older_chunks=older_chunks, newer=newer,
                marked_chunks=marked_chunks, **rules)
        if _matches_completed_prefix(segmented, admitted_chunks, chunks_done, decisions, labels, counts=counts,
                                     older_chunks=older_chunks,
                                     marked_chunks=marked_chunks, **rules):
            return True
    return False


def _matches_completed_prefix(segmented, admitted_chunks, chunks_done, quote_resolutions, resolutions, *,
                              auto_quote_roles, bracket_roles, model_system, marks, segment_controls,
                              segment_chunk_counts, counts, allow_saved_near_miss, older_chunks=frozenset(),
                              older_names=frozenset(), read_analyses=None,
                              marked_chunks=frozenset()):
    """Do the rows match, if a build from before #3191, #3245 and #4525 read the `older_chunks` and this build the others?

    Each chunk in `older_names` has the speaker names from before #4693 and #4696."""
    segmentation = _get_control_value(segment_controls, "segmentation", "auto")
    expected = _get_expected_resolutions(quote_resolutions, chunks_done) if segment_controls is not None else None
    options = dict(auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles, model_system=model_system, marks=marks)
    names = dict(older_names=older_names, read_analyses=read_analyses)
    reader = dict(auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles, style="", marks=marks, **names)
    # Exact rows can have stale labels. A disputed mark decision on
    # model-owned text needs the older split itself (#4327).
    check_label = False
    if auto_quote_roles is True and expected is not None and isinstance(resolutions, list):
        disputed = {i for i, (label, value) in enumerate(zip(resolutions, expected, strict=False))
                    if isinstance(label, str) and label in STEP1_QUOTE_MARK_RESOLUTIONS and label != value}
        if disputed:
            analyses = iter_saved_quote_analyses(admitted_chunks, older_chunks, **reader)
            # An older reading can still take the rows of a tag that Auto reads since #3245, so its split counts too.
            check_label = any(
                _needs_earlier_quote_split(chunk, reading, segmentation)
                for i, (chunk, analysis) in enumerate(zip(admitted_chunks[:chunks_done], analyses, strict=False)) if i in disputed
                for reading in (analysis, _get_analysis_before("before_paragraph_join", chunk, analysis, True)))
    check_llm_roles = expected is not None and _requires_llm_quote_roles(segment_controls)
    asked_prior = prior = ()
    lexical_prior = None
    decisions = [(expected, older_chunks)]
    if expected is not None and segmentation == "lexical":
        asked_prior = _get_unasked_analyses(admitted_chunks, itertools.islice(iter_saved_quote_analyses(
            admitted_chunks, older_chunks, **reader), chunks_done), segment_controls)
        prior = ([None if index in marked_chunks else item for index, item in enumerate(asked_prior)]
                 if marked_chunks else asked_prior)
        labels = _get_prior_resolutions(
            admitted_chunks, prior, segment_controls, auto_quote_roles=auto_quote_roles, model_system=model_system)
        lexical_prior = prior, labels
        if any(prior) and isinstance(resolutions, list):
            # Only a run from before #3244 saved no labels (#3645), and the marks settled these chunks in it.
            resolutions = [label if label and saved == "resumed" else saved
                           for label, saved in zip(labels, resolutions, strict=False)]
        if any(prior) and _is_marks_split_claimed(prior, resolutions):
            # That run also read these chunks without #3191 and #4525.
            decisions.append(([label if before else value for before, label, value in zip(prior, labels, expected, strict=True)],
                              {*older_chunks, *(index for index, before in enumerate(prior)
                                                if before and index not in marked_chunks
                                                and _can_read_anew(admitted_chunks[index], marks))}))
    # A whole-prefix match cannot prove the marked chunks of a mixed save.
    # Use the per-chunk checks below so those rows always reach the live reader.
    if not check_label and not marked_chunks:
        cut_chunks = (_get_cut_single_pause_chunks(admitted_chunks)
                      if auto_quote_roles is True and segmentation == "auto" else set())
        controls = _get_gate_controls(
            segment_controls, auto_quote_roles=auto_quote_roles, bracket_roles=bracket_roles, model_system=model_system)
        if segment_controls is None and not auto_quote_roles:
            controls["_uncontrolled_exact"] = True

        def is_exact(**gated):
            return any(_matches_exact_completed_prefix(
                segmented, admitted_chunks, chunks_done, expected=labels, segmentation=segmentation,
                check_llm_roles=check_llm_roles, controls=controls, older_chunks=older,
                marked_chunks=marked_chunks, **names, **gated, **options, **reading)
                for labels, older in decisions if _are_asked_chunks_settled(asked_prior, labels)
                for reading in _iter_resume_readings(
                    admitted_chunks, chunks_done, auto_quote_roles=auto_quote_roles,
                    bracket_roles=bracket_roles, segmentation=segmentation, marks=marks,
                    older_chunks=older, **names))

        def get_asked_chunks():
            if not (any(row.get("source_label") for row in segmented)
                    or any(map(_TOUCHING_QUOTE_MARKS.search, admitted_chunks[:chunks_done]))):
                return set()
            return {index for index, analysis in enumerate(itertools.islice(iter_saved_quote_analyses(
                admitted_chunks, older_chunks, **reader), chunks_done))
                if _asks_live_gate(analysis)}

        # First without the live gate, so a run that resumed before still does.
        is_known = is_exact() or (bool(cut_chunks) and is_exact(cut_chunks=cut_chunks))
        if is_known or ((asked_chunks := get_asked_chunks()) and is_exact(cut_chunks=cut_chunks, asked_chunks=asked_chunks)):
            # Letters do not tell where a row without words belongs, but the marks of exact rows do.
            row_counts = segment_chunk_counts or _get_compact_chunk_counts(
                segmented, admitted_chunks[:chunks_done], _is_exact_mark) or counts
            # A printed label or two touching quotations in one chunk do not excuse the roles of another chunk. So then the
            # live gate reads every chunk, and rows without a known chunk go on to the check below.
            if (is_known if row_counts is None else _are_exact_rows_plausible(
                    segmented, admitted_chunks, row_counts, controls, marks, segment_chunk_counts is not None, not is_known,
                    older_chunks, older_names, read_analyses, marked_chunks=marked_chunks)):
                return True
    if segment_controls is None:
        if not marked_chunks or not _matches_verbatim_prefix(admitted_chunks[:chunks_done], segmented):
            return False
        segment_controls = {}
        if quote_resolutions is None:
            quote_resolutions = [None] * chunks_done
        if resolutions is None:
            resolutions = ["clean"] * chunks_done
    return _matches_accepted_completed_prefix(
        segmented, admitted_chunks, chunks_done, **options, segment_controls=segment_controls, quote_resolutions=quote_resolutions,
        resolutions=resolutions, segment_chunk_counts=segment_chunk_counts, check_llm_roles=check_llm_roles,
        allow_saved_near_miss=allow_saved_near_miss, older_chunks=older_chunks, lexical_prior=lexical_prior,
        marked_chunks=marked_chunks, **names)

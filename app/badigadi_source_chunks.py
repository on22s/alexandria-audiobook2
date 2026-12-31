"""Source normalization, safe cut points, and chunking extracted from generate_script."""

import re
from apostrophe_repair import restore_stripped_apostrophes
from bisect import bisect_left
from functools import partial
from source_normalization import (
    normalize_extreme_phrase_repetitions,
    normalize_homoglyph_words,
    normalize_known_source_corruptions,
    strip_known_front_matter,
    strip_publisher_matter,
)

def get_valid_chunk_size(config_value, cli_value=None):
    """Return the effective single-pass chunk size after validating both inputs."""
    value = cli_value if cli_value is not None else config_value
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        source = "--chunk-size" if cli_value is not None else "generation.chunk_size"
        raise ValueError(f"{source} must be an integer >= 1 (got {value!r})")
    return value


def fix_mojibake(text):
    """Fix common mojibake characters resulting from CP1252-as-UTF8."""
    replacements = [
        ('â€™', '\u2019'),  # Right single quote
        ('â€˜', '\u2018'),  # Left single quote
        ('â€œ', '\u201c'),  # Left double quote
        ('â€\x9d', '\u201d'),  # Right double quote
        ('â€?', '\u201d'),  # Sometimes ? if undefined
        ('â€“', '\u2013'),  # En dash (UTF-8 E2 80 93 read as CP1252)
        ('â€”', '\u2014'),  # Em dash (UTF-8 E2 80 94 read as CP1252)
        ('â€¦', '\u2026'),  # Ellipsis
    ]

    for bad, good in replacements:
        text = text.replace(bad, good)

    return text


def get_preprocessed_source(text, strip_front_matter=True):
    """Return source text and cleanup reports exactly as generation uses them."""
    text = fix_mojibake(text)
    # RESTORE APOSTROPHES A SOURCE LOST TO SPACES. 9 of PDNC's 28 novels ship
    # plain text with none, reading "don t" and "Miller s". The model corrects
    # them, and validate_chunk_quality scores the correction as MISSING source
    # content - so the retry loop is unwinnable and the chunk can never pass.
    # DaisyMiller cost 129 rejections, three adaptive splits and a permanent
    # chunk failure on 2026-09-03 before the run gave up. This runs before every
    # other normalisation and is a no-op on healthy text (see looks_damaged).
    text, apostrophe_repairs = restore_stripped_apostrophes(text)
    text, source_normalizations = normalize_known_source_corruptions(text)
    source_normalizations.extend(apostrophe_repairs)
    text, homoglyph_normalizations = normalize_homoglyph_words(text)
    source_normalizations.extend(homoglyph_normalizations)
    text, repetition_normalizations = normalize_extreme_phrase_repetitions(text)
    source_normalizations.extend(repetition_normalizations)
    front_matter_removed = None
    if strip_front_matter:
        text, front_matter_removed = strip_known_front_matter(text)
    text, publisher_matter = strip_publisher_matter(text, strip_contents=strip_front_matter)
    return text, {
        "source_normalizations": source_normalizations,
        "front_matter_removed": front_matter_removed,
        "publisher_matter": publisher_matter,
    }


def _safe_cut_points(piece, convention=None, weak_dash=None):
    """Offsets in `piece` where a chunk may end without cutting a quotation:
    every newline, and every sentence end (.!?) followed by whitespace, that
    lies outside a spoken span. Spans come from dialogue_spans - the same
    quote/dash/label detector pass 1's gate uses - so "cut inside a quote"
    means the same thing here as it does there. `convention` is the book's,
    detected once on the whole text: detect_convention wants five spans and
    a single paragraph rarely has them, so with none given a piece that holds
    quote marks is read as paired quotes. `weak_dash` is likewise the book's
    whole-book `--` decision, for the same reason."""
    from dialogue_spans import spoken_spans, detect_convention
    convention = convention or detect_convention(piece) or (
        "paired_quotes" if re.search(r'["\u201c\u201d]', piece) else None)
    # Raw pair bounds: a cut must not land in the whitespace just inside a
    # delimiter either, even though that whitespace is not speakable (#2470).
    spans = (spoken_spans(piece, convention, weak_dash, strip_edges=False)
             if convention else [])

    points = set(m.start() for m in re.finditer(r"\n", piece))
    points.update(m.end() for m in re.finditer(r"[.!?][\"'\u201d\u2019)]*(?=\s)", piece))
    cuts = []
    span_index = 0
    for offset in sorted(points):
        while span_index < len(spans) and spans[span_index][1] <= offset:
            span_index += 1
        if 0 < offset < len(piece) and not (
                span_index < len(spans) and spans[span_index][0] < offset < spans[span_index][1]):
            cuts.append(offset)
    return cuts


_RELOCATION_RANKS = ("cmdr",)


_RANK_AND_NAME = re.compile(
    rf"\b(?:{'|'.join(_RELOCATION_RANKS)})\.(?=\s+([^\W\d_][\w'’‐‑-]*))", re.I)


_RELOCATION_TAIL = r"[a-z]{3,}[.!?]"


_RELOCATION_END = re.compile(_RELOCATION_TAIL + "$")


# Preserve the planner's existing sentence-tail filter except for an explicit
# stop after a configured rank. The whole-source quote and sentence gates still apply.
_RANK_RELOCATION_END = re.compile(
    rf"(?:{_RELOCATION_TAIL}|\b(?i:{'|'.join(_RELOCATION_RANKS)})\.[!?]+)$")


def _get_relocation_sentence_ends(text, additional_abbreviations, *, rank_boundary_policy=None):
    """Sentence ends outside paired speech, including pairs continued into another paragraph."""
    from dialogue_spans import spoken_spans
    from pass_quality import get_single_quoted_speech_spans
    from qwen_align import split_sentences, is_scene_quote_policy

    spans = spoken_spans(text, "paired_quotes", strip_edges=False)
    single = get_single_quoted_speech_spans(text, mixed_siblings=is_scene_quote_policy(rank_boundary_policy))
    spans.extend((start, end) for start, _, _, end in single)
    spans.sort()
    index = 0
    ends = set()
    for _, end in split_sentences(text, additional_abbreviations=additional_abbreviations,
                                  rank_boundary_policy=rank_boundary_policy):
        while index < len(spans) and spans[index][1] <= end:
            index += 1
        if index == len(spans) or end <= spans[index][0]:
            ends.add(end)
    return ends


def split_into_chunk_records(text, max_size=3000, *, relocate_source_cuts=False, fits_relocated_chunk=None,
                             legacy_spelling=False, fits_relocated_pair=None,
                             fits_relocated_group=None, allow_split=True, verify_relocated_seams=True,
                             protect_abbreviated_ranks=True, rank_boundary_policy="event_phrase"):
    """Split text with explicit oversized-paragraph continuation metadata.

    A paragraph longer than `max_size` is cut only at a newline or a sentence
    end that is OUTSIDE a quotation (issue #611: a book with one paragraph per
    line has no blank lines, so a chapter was one paragraph and the old
    sentence split put "I would rather mend the nets!" and the rest of the
    same quotation in different chunks). When a stretch between safe cuts is
    itself longer than `max_size` the old space split applies and the record
    says so (`cut_inside_quote`)."""
    from dialogue_spans import (detect_convention,
                                _weak_dash_dialogue_established)
    from qwen_align import RANK_NAME_POLICIES, is_rank_name_join, is_scene_quote_policy
    max_size = get_valid_chunk_size(max_size)
    convention = detect_convention(text)
    # Asked once on the whole book: a paragraph cannot tell `--` dialogue from
    # a `--` ToC row, and an em-dash book also detects `dash_lines`
    # (#2447 gate 3 blocker 1). This is the one name for that question
    # (#2447 gate 4 nit 2).
    weak_dash = (convention == "dash_lines"
                 and _weak_dash_dialogue_established(text))
    paragraphs = re.split(r'\n\s*\n', text.strip())
    records = []
    current_chunk = ""

    def emit(text, continues_from=False, continues_to=False, cut_inside_quote=False):
        if text.strip():
            record = {"text": text.strip(),
                      "continues_paragraph_from_previous": continues_from,
                      "continues_paragraph_to_next": continues_to}
            if cut_inside_quote:
                record["cut_inside_quote"] = True
            records.append(record)

    def get_rank_start(spans, offset):
        previous = bisect_left(spans, (offset,)) - 1
        if previous >= 0 and offset < spans[previous][1]:
            return spans[previous][0]
        return None

    def split_long_piece(piece, protected, offset):
        pieces = []
        remaining = piece.lstrip()
        offset += len(piece) - len(remaining)
        remaining = remaining.rstrip()
        while len(remaining) > max_size:
            cut = remaining.rfind(" ", 0, max_size + 1)
            if cut <= 0:
                cut = max_size
            rank_start = get_rank_start(protected, offset + cut)
            if rank_start is not None:
                # Retreat to a word boundary before the title. If it starts
                # this piece, the configured size cannot hold the name.
                cut = rank_start - offset
                while cut and not remaining[cut - 1].isspace():
                    cut -= 1
                if not cut:
                    raise ValueError("The chunk size is too small to keep an abbreviated rank and name together.")
            pieces.append(remaining[:cut].strip())
            tail = remaining[cut:].lstrip()
            offset += len(remaining) - len(tail)
            remaining = tail
        if remaining:
            pieces.append(remaining)
        return pieces

    relocation_ends = None

    def split_paragraph(para, last_paragraph, paragraph_start):
        """-> [(piece, cut_inside_quote)] for an oversized paragraph."""
        nonlocal relocation_ends
        cuts = _safe_cut_points(para, convention, weak_dash)
        # Preserve a rejected rank/name seam through sentence packing and
        # through the bounded whitespace fallback for an overlong sentence.
        protected = []
        if relocate_source_cuts and verify_relocated_seams and rank_boundary_policy in RANK_NAME_POLICIES:
            for match in _RANK_AND_NAME.finditer(para):
                if is_rank_name_join(para, match.end() - 1, _RELOCATION_RANKS, rank_boundary_policy):
                    start = match.start()
                    if protected and protected[-1][1] > start:
                        start = protected.pop()[0]
                    protected.append((start, match.end(1)))
            if protected:
                cuts = [offset for offset in cuts if get_rank_start(protected, offset) is None]
        out: list[tuple[str, bool, int]] = []
        start = 0
        for end in [*cuts, len(para)]:
            unit_start, start = start, end
            unit = para[unit_start:end]
            if not unit.strip():
                continue
            if len(unit.strip()) > max_size:
                out.extend((piece, True, unit_start) for piece in split_long_piece(unit, protected, unit_start))
                continue
            if out and len(out[-1][0]) + len(unit) <= max_size:
                previous, flagged, offset = out[-1]
                out[-1] = (previous + unit, flagged, offset)
            else:
                out.append((unit, False, unit_start))
        if relocate_source_cuts:
            from pass_quality import (DOTTED_TITLE_PREFIXES, SEAM_PUNCTUATION,
                                      get_risky_destination_cut, is_attested_destination_cut)
            from qwen_align import split_sentences
            # Replay each sealed plan's own seam punctuation; older plans used periods only.
            punctuation = "." if legacy_spelling else {
                "clause_v1": ".,;", "clause": ".,;:!?", "rank_name": ".,;:!?—…",
                "progressive": SEAM_PUNCTUATION, "grounded": SEAM_PUNCTUATION,
                "conferred": SEAM_PUNCTUATION, "recipient": SEAM_PUNCTUATION,
                "goal": SEAM_PUNCTUATION, "attachment": SEAM_PUNCTUATION,
                "fronted_person": SEAM_PUNCTUATION, "directional": SEAM_PUNCTUATION,
                "headed_dative": SEAM_PUNCTUATION,
                "compound_dative": SEAM_PUNCTUATION, "possessive_dative": SEAM_PUNCTUATION,
                "sculptural_relief": SEAM_PUNCTUATION, "relief_complement": SEAM_PUNCTUATION,
                "attached_artwork": SEAM_PUNCTUATION, "spatial_recipient": SEAM_PUNCTUATION,
                "role_clause": SEAM_PUNCTUATION, "placement": SEAM_PUNCTUATION,
                "complete_placement": SEAM_PUNCTUATION, "timed_placement": SEAM_PUNCTUATION,
                "temporal_head": SEAM_PUNCTUATION, "event_phrase": SEAM_PUNCTUATION}.get(rank_boundary_policy, ".")
            risky_cut = partial(get_risky_destination_cut, punctuation=punctuation)
            attested_cut = partial(is_attested_destination_cut, punctuation=punctuation,
                                   mixed_siblings=is_scene_quote_policy(rank_boundary_policy))
            # The two unflagged pieces still carry their original whitespace.
            # Keep every chunk outside the relocated pair intact.
            def prior_text(index):
                if index < len(records):
                    return records[index]["text"]
                return out[index - len(records)][0].strip()

            def fits_replacement(pieces, index, last_pair):
                stripped = tuple(piece.strip() for piece in pieces)
                if verify_relocated_seams:
                    if previous and attested_cut(previous, stripped[0]) != preceding_attested:
                        return False
                    if following and attested_cut(stripped[-1], following) != following_attested:
                        return False
                    if risky_cut(stripped[0], stripped[1]):
                        return False
                if fits_relocated_chunk is not None and not all(
                        fits_relocated_chunk(piece) for piece in stripped):
                    return False
                if fits_relocated_group is not None:
                    return fits_relocated_group(stripped, index, prior_text, last_pair, len(records))
                if fits_relocated_pair is not None and len(stripped) == 2:
                    return fits_relocated_pair(stripped[0], stripped[1], index, prior_text, last_pair)
                return True

            end_pattern = (_RANK_RELOCATION_END if verify_relocated_seams and protect_abbreviated_ranks
                           and rank_boundary_policy is not None else _RELOCATION_END)
            safe_offsets = None
            i = 0
            while i < len(out) - 1:
                left, flagged, start = out[i]
                right, next_flagged, right_start = out[i + 1]
                cut = (None if flagged or next_flagged
                       or para[start:right_start + len(right)] != left + right
                       else risky_cut(left, right.lstrip(), legacy_spelling=legacy_spelling))
                if (cut and rank_boundary_policy in RANK_NAME_POLICIES
                        and not get_risky_destination_cut(left, right.lstrip(), punctuation=".,;:!?")
                        and not attested_cut(left, right.lstrip(),
                                             evidence=lambda end=right_start: para[:end])):
                    cut = None
                if not cut:
                    i += 1
                    continue
                if safe_offsets is None:
                    if verify_relocated_seams:
                        if relocation_ends is None:
                            relocation_ends = _get_relocation_sentence_ends(
                                text, _RELOCATION_RANKS if protect_abbreviated_ranks else (),
                                rank_boundary_policy=rank_boundary_policy)
                        ordered_offsets = [offset for offset in cuts if paragraph_start + offset in relocation_ends]
                    else:
                        ordered_offsets = cuts
                    safe_offsets = set(ordered_offsets)
                if verify_relocated_seams:
                    # Replacing a neighbor can remove the badge or name that
                    # made an unchanged seam refuse. Preserve both verdicts.
                    previous = out[i - 1][0].strip() if i else None
                    following = out[i + 2][0].strip() if i + 2 < len(out) else None
                    preceding_attested = previous and attested_cut(previous, left.strip())
                    following_attested = following and attested_cut(right.strip(), following)
                opener = re.match(r"\s*\S+", right)
                opener_end = opener.end() if opener else len(right)
                last_pair = last_paragraph and i + 2 == len(out)
                step = 1
                for _, end in reversed(split_sentences(left)[:-1]):
                    rest = left[end:]
                    if not allow_split and len((rest + right).strip()) > max_size:
                        break
                    if allow_split and len((rest + right[:opener_end]).strip()) > max_size:
                        break
                    # Avoid quote closers (a reporting clause can follow), title
                    # abbreviations, and cuts inside dialogue from the book convention.
                    if not (start + end in safe_offsets and end_pattern.search(left, 0, end)
                            and rest.lstrip()[:1].isupper()):
                        continue
                    if len((rest + right).strip()) <= max_size:
                        if fits_replacement((left[:end], rest + right), len(records) + i, last_pair):
                            out[i] = (left[:end], False, start)
                            out[i + 1] = (rest + right, False, start + end)
                            break
                        continue
                    if not allow_split:
                        break
                    # When moving the sentence into `right` exceeds max_size, split
                    # `rest + right` at the latest safe sentence cut strictly past
                    # the opening word so every resulting chunk stays <= max_size.
                    first = bisect_left(ordered_offsets, right_start + opener_end)
                    stop = bisect_left(ordered_offsets, right_start + len(right), lo=first)
                    moved = False
                    for pos in range(stop - 1, first - 1, -1):
                        right_end = ordered_offsets[pos] - right_start
                        middle, tail = rest + right[:right_end], right[right_end:]
                        middle_text, tail_text = middle.strip(), tail.strip()
                        if (not middle_text or not tail_text
                                or len(middle_text) > max_size or len(tail_text) > max_size):
                            continue
                        if right_end == opener_end:
                            if cut[1].lower() in DOTTED_TITLE_PREFIXES | {"rev"}:
                                continue
                        elif not end_pattern.search(right, 0, right_end):
                            continue
                        if not (tail_text[:1].isupper() or tail_text.startswith(('“', '"', '‘', "'", '«'))):
                            continue
                        if risky_cut(middle, tail_text, legacy_spelling=legacy_spelling):
                            continue
                        if not fits_replacement((left[:end], middle, tail), len(records) + i, last_pair):
                            continue
                        out[i:i + 2] = [
                            (left[:end], False, start),
                            (middle, False, start + end),
                            (tail, False, right_start + right_end),
                        ]
                        step = 2
                        moved = True
                        break
                    if moved:
                        break
                i += step
        return [(piece.strip(), flagged) for piece, flagged, _ in out if piece.strip()]

    paragraph_end = 0
    for paragraph_index, para in enumerate(paragraphs):
        para = para.strip()
        if not para:
            continue

        paragraph_start = text.index(para, paragraph_end)
        paragraph_end = paragraph_start + len(para)
        if len(current_chunk) + len(para) + 2 > max_size:
            if current_chunk:
                emit(current_chunk)
                current_chunk = ""

            if len(para) > max_size:
                paragraph_pieces = split_paragraph(para, paragraph_index + 1 == len(paragraphs), paragraph_start)
                for index, (piece, flagged) in enumerate(paragraph_pieces):
                    emit(piece, continues_from=index > 0,
                         continues_to=index + 1 < len(paragraph_pieces),
                         cut_inside_quote=flagged)
            else:
                current_chunk = para
        else:
            current_chunk += "\n\n" + para if current_chunk else para

    if current_chunk:
        emit(current_chunk)

    return records


def split_into_chunks(text, max_size=3000):
    """Split text into strings at paragraph/sentence boundaries."""
    return [record["text"] for record in split_into_chunk_records(text, max_size)]

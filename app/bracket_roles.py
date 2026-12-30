"""The per-book choice for whole-bracket paragraphs (#2808, #2838).

Some books print a line in brackets as a paragraph of its own: a creature's
speech (`[Hello?]`), a game window (`【Level up】`) or telepathy (`<Over
here.>`). Step 1 reads it as narration. A book's owner can choose, per bracket
shape, to read such a paragraph as speech (Pass 2 finds the speaker) or to
give it the fixed SYSTEM speaker. Every decision about it is made here (Rule
15): which paragraphs count, the read-only view the Step 1 gate checks, the
rows after Step 1, and the speaker.

The default, narration for every shape, is `None` everywhere. No caller runs
any of this at the default, so a book that keeps it is unchanged.

Only whole paragraphs count: the paragraph is nothing but spans of one shape
and punctuation, and it lies outside every quotation. Brackets inside a
sentence or a quotation keep today's handling. The brackets stay in the text.
"""
from itertools import pairwise
from pathlib import Path
import re

from dialogue_spans import BLANK_LINE
from bracket_html import get_html_lines, get_html_tag, is_damaged_html_tag
from json_depth import SCRIPT_MAX_JSON_DEPTH, loads_bounded

BRACKET_SHAPES = {
    "square": (("[", "]"), ("［", "］")),
    "angle": (("<", ">"), ("〈", "〉"), ("＜", "＞"), ("⟨", "⟩")),
    "double_angle": (("《", "》"), ("≪", "≫")),
    "lenticular": (("【", "】"), ("〖", "〗")),
}
BRACKET_ROLES = ("narration", "speech", "system")
BRACKET_ROLE_FIELD = "bracket_role"
SYSTEM_SPEAKER = "SYSTEM"
# The key in the active book's state.json and in a saved book's .meta.json.
# Present only off the default.
BRACKET_ROLES_KEY = "three_pass_bracket_roles"
MODEL_SYSTEM_KEY = "model_system"
# In the active book's state.json: the same keys, for the run that wrote the
# active script (#3403). The keys above hold Setup's choice for the next run,
# which can change while a run is active; this one changes only with the script.
SCRIPT_BRACKET_CHOICE_KEY = "script_bracket_choice"

_MAX_SPAN_CHARS = 600
_SPAN_PATTERNS = tuple(
    (shape, re.compile(re.escape(opener) + "[^" + re.escape(opener + closer) + "\n]{1,"
                       + str(_MAX_SPAN_CHARS) + "}" + re.escape(closer)))
    for shape, pairs in BRACKET_SHAPES.items() for opener, closer in pairs)
# What may stand beside the spans in a whole-bracket paragraph.
_RESIDUE = re.compile(r"[\s.,!?;:…—–\-~*]+")
_TOKEN = re.compile(r"\S+")


def is_model_system_allowed(controls):
    """Read the book or run's opt-in. Never enable it from a truthy string."""
    value = (controls.get(MODEL_SYSTEM_KEY, False) if isinstance(controls, dict)
             else getattr(controls, MODEL_SYSTEM_KEY, False))
    if type(value) is not bool:
        raise ValueError("model_system must be a boolean")
    return value


def is_model_system_row(row, model_system):
    """Only an opted-in Step 1 row may stand in for either quote role."""
    return model_system is True and isinstance(row, dict) and row.get("type") == SYSTEM_SPEAKER


def is_segment_type_allowed(kind, *, model_system=False):
    """The same label vocabulary for full text, compact labels, paste and Auto."""
    return kind in ("NARRATOR", "SPOKEN") or (model_system is True and kind == SYSTEM_SPEAKER)


def get_model_system_prompt(controls):
    if not is_model_system_allowed(controls):
        return ""
    return ('\n\nOverride the two-label rule for system messages. '
            'Use the additional type "SYSTEM" for game windows, status screens and system announcements '
            'on any line, with or without brackets or quotes. '
            'Drop the quotation marks around a SYSTEM line as for speech. Keep quotation marks inside the line. '
            'Keep brackets and every word in source order. '
            'Keep character speech and narration separate from system messages.')


def get_model_system_rows(rows):
    """Store an accepted SYSTEM label as the fixed voice Pass 2 already knows."""
    return [{**row, "type": "NARRATOR", BRACKET_ROLE_FIELD: "system"}
            if is_model_system_row(row, True) else row for row in rows]


def get_bracket_roles(value):
    """-> {shape: role} for every shape, or None when every shape is narration.

    `value` is a saved or requested choice: None, or a dict from shape name to
    role. A missing shape is narration. An unknown shape or role raises
    ValueError. None is the default signal everywhere.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("bracket roles must be an object of shape names")
    unknown = sorted(str(shape) for shape in value if shape not in BRACKET_SHAPES)
    if unknown:
        raise ValueError(f"unknown bracket shape(s): {', '.join(unknown)}")
    roles = {}
    for shape in BRACKET_SHAPES:
        role = value.get(shape, "narration")
        if role not in BRACKET_ROLES:
            raise ValueError(f"bracket role for {shape} must be one of {', '.join(BRACKET_ROLES)}")
        roles[shape] = role
    return None if all(role == "narration" for role in roles.values()) else roles


def get_book_bracket_roles(state):
    """-> the choice a book's state.json or .meta.json records, or None.

    A malformed record raises ValueError rather than reading as narration,
    so a damaged book is refused instead of silently changing its voices.
    """
    if not isinstance(state, dict):
        return None
    return get_bracket_roles(state.get(BRACKET_ROLES_KEY))


def get_bracket_choice_fields(roles, model_system):
    """-> the keys that record a choice; none at the default."""
    return {**({BRACKET_ROLES_KEY: roles} if roles else {}),
            **({MODEL_SYSTEM_KEY: model_system} if model_system else {})}


def get_script_bracket_choice(state):
    """-> (roles, model_system) the active script was generated with (#3403).

    A script published before the record existed has only Setup's choice, as
    before. A damaged record raises ValueError, like a damaged choice.
    """
    choice = state.get(SCRIPT_BRACKET_CHOICE_KEY, state)
    if not isinstance(choice, dict):
        raise ValueError("The script's bracket choice must be an object")
    return get_book_bracket_roles(choice), is_model_system_allowed(choice)


def get_updated_bracket_metadata(path, roles, model_system):
    """-> the saved book's .meta.json with this choice, or None if it needs no write.

    The caller holds the file's lock. Other fields are kept, and a default
    choice on a book without metadata needs no file. Damaged metadata raises
    ValueError (or RecursionError when nested too deeply).
    """
    try:
        meta = loads_bounded(Path(path).read_bytes(), max_depth=SCRIPT_MAX_JSON_DEPTH)
    except FileNotFoundError:
        meta = {}
    if not isinstance(meta, dict):
        raise ValueError("Saved book metadata is not an object")
    updated = {key: value for key, value in meta.items() if key not in (BRACKET_ROLES_KEY, MODEL_SYSTEM_KEY)}
    updated.update(get_bracket_choice_fields(roles, model_system))
    return updated if updated != meta else None


def _get_whole_bracket_shape_or_reason(paragraph):
    """-> (shape, excluded_reason) for a whole-bracket paragraph.

    `excluded_reason` is one of None, 'html_markup', or 'ornament' when a
    paragraph is made solely of brackets of one shape (or a damaged HTML tag)
    and excluded by the detector (#2988).
    """
    if is_damaged_html_tag(paragraph.strip()):
        return "angle", "html_markup"
    spans = sorted((match.start(), match.end(), shape)
                   for shape, pattern in _SPAN_PATTERNS for match in pattern.finditer(paragraph))
    kept, last = [], -1
    has_non_alnum = False
    for start, end, shape in spans:
        if start >= last:
            span = paragraph[start:end]
            if not any(char.isalnum() for char in span):
                has_non_alnum = True
            kept.append((start, end, shape))
            last = end
    if not kept:
        return None, None
    residue = paragraph
    for start, end, _ in reversed(kept):
        residue = residue[:start] + residue[end:]
    if _RESIDUE.sub("", residue):
        return None, None
    shapes = {shape for _, _, shape in kept}
    if len(shapes) != 1:
        return None, None
    shape = shapes.pop()
    if has_non_alnum:
        is_html = shape == "angle" and all(
            get_html_tag(paragraph[start:end]) or is_damaged_html_tag(paragraph[start:end])
            for start, end, _ in kept
        )
        return shape, ("html_markup" if is_html else "ornament")
    return shape, None


def _get_whole_bracket_shape(paragraph):
    """-> the one shape a paragraph is made of, or None."""
    shape, excluded = _get_whole_bracket_shape_or_reason(paragraph)
    return shape if excluded is None else None


def _iter_paragraphs(chunk):
    """-> (start, end) of each non-blank paragraph, stripped."""
    position = 0
    for match in [*BLANK_LINE.finditer(chunk), None]:
        end = match.start() if match else len(chunk)
        text = chunk[position:end]
        if text.strip():
            start = position + len(text) - len(text.lstrip())
            yield start, position + len(text.rstrip())
        if match:
            position = match.end()


def _find_collapsed(chunk, text, start):
    """-> the (start, end) of the first copy of `text` in `chunk` at or after
    `start`, with every whitespace run equal to any other, or None.

    The one comparison behind the gate view and the rows (Rule 15): a model
    may join two paragraphs with one space, and both readers must still agree
    which row holds a paragraph.
    """
    words = text.split()
    if not words:
        return None
    body = r"\s+".join(re.escape(word) for word in words)
    match = re.compile(body).search(chunk, start)
    return (match.start(), match.end()) if match else None


def _locate_rows(chunk, rows):
    """-> one (start, end) or None per row: where it lies in the chunk, in order."""
    spans, cursor = [], 0
    for row in rows:
        text = row.get("text") if isinstance(row, dict) else None
        span = _find_collapsed(chunk, text, cursor) if isinstance(text, str) else None
        spans.append(span)
        if span is not None:
            cursor = span[1]
    return spans


def _get_narration_and_html(chunk, quote_analysis, *, system_rows=(), auto_quote_roles=False):
    quote_analysis = quote_analysis or {}
    if system_rows:
        from pass_quality import get_system_quote_analysis
        quote_analysis = get_system_quote_analysis(
            chunk, system_rows, quote_analysis, auto_quote_roles=auto_quote_roles)
    regions = [region for region in quote_analysis.get("regions") or () if isinstance(region, dict)]
    narration = [span for region, span in zip(regions, _locate_rows(chunk, regions))
                 if span is not None and region.get("type") == "NARRATOR"]
    if not regions and not quote_analysis.get("initial_depth"):
        # A chunk with no quotation at all is one stretch of narration.
        narration = [(0, len(chunk))]
    html = quote_analysis.get("html_lines")
    if html is None:
        html = get_html_lines([chunk])[0] if "<" in chunk else {}
    return narration, html


def get_bracket_paragraphs(chunk, quote_analysis, roles, *, system_rows=(), auto_quote_roles=False):
    """-> [(start, end, shape, role)] for the paragraphs `roles` changes, in order.

    A paragraph counts when it is made of spans of one shape and punctuation,
    its shape's role is not narration, and it lies inside a NARRATOR region of
    `quote_analysis`, the analysis the Step 1 gate reads. A paragraph inside a
    quotation, including one the chunk opens inside, is in a SPOKEN region.
    """
    if not roles or not isinstance(chunk, str):
        return []
    narration, html = _get_narration_and_html(
        chunk, quote_analysis, system_rows=system_rows, auto_quote_roles=auto_quote_roles)
    paragraphs = []
    for start, end in _iter_paragraphs(chunk):
        shape = _get_whole_bracket_shape(chunk[start:end])
        role = roles.get(shape, "narration") if shape else "narration"
        if role != "narration" and any(low <= start and end <= high for low, high in narration):
            if shape == "angle" and "<" in chunk[start:end]:
                # One paragraph can hold a stack of tags on separate lines.
                for line in re.finditer(r"[^\n]+", chunk[start:end]):
                    left = start + line.start() + len(line[0]) - len(line[0].lstrip())
                    right = start + line.start() + len(line[0].rstrip())
                    reading = html.get(left, "story")
                    if reading != "markup" and _get_whole_bracket_shape(chunk[left:right]) == "angle":
                        choice = "hint_" + role if reading == "borderline" else role
                        paragraphs.append((left, right, shape, choice))
            else:
                paragraphs.append((start, end, shape, role))
    return paragraphs


def get_excluded_bracket_paragraph_counts(chunk, quote_analysis, roles, *, system_rows=(),
                                          auto_quote_roles=False):
    """-> {'html_markup', 'inside_quotation', 'ornament', 'total'} excluded by the detector (#2988).

    Counts whole-bracket paragraphs (or angle-bracket lines) that match a
    configured non-narration shape but are excluded by the detector rather than
    dropped or reworded by a model reply.
    """
    counts = {"html_markup": 0, "inside_quotation": 0, "ornament": 0, "total": 0}
    if not roles or not isinstance(chunk, str):
        return counts
    narration, html = _get_narration_and_html(
        chunk, quote_analysis, system_rows=system_rows, auto_quote_roles=auto_quote_roles)
    for start, end in _iter_paragraphs(chunk):
        text = chunk[start:end]
        shape, excluded = _get_whole_bracket_shape_or_reason(text)
        role = roles.get(shape, "narration") if shape else "narration"
        if role == "narration":
            continue
        if not any(low <= start and end <= high for low, high in narration):
            counts["inside_quotation"] += 1
            continue
        if shape == "angle" and "<" in text and "\n" in text:
            for line in re.finditer(r"[^\n]+", text):
                left = start + line.start() + len(line[0]) - len(line[0].lstrip())
                right = start + line.start() + len(line[0].rstrip())
                reading = html.get(left, "story")
                if reading == "markup":
                    counts["html_markup"] += 1
                else:
                    _, line_excluded = _get_whole_bracket_shape_or_reason(chunk[left:right])
                    if line_excluded in ("html_markup", "ornament"):
                        counts[line_excluded] += 1
            continue
        if excluded in ("html_markup", "ornament"):
            counts[excluded] += 1
            continue
        if shape == "angle" and "<" in text:
            if html.get(start, "story") == "markup":
                counts["html_markup"] += 1
    counts["total"] = counts["html_markup"] + counts["inside_quotation"] + counts["ornament"]
    return counts


def _get_paragraph_rows(chunk, spans, paragraph):
    """Return the row holding the paragraph and the rows that cover it exactly.

    Located spans are ordered and disjoint. A later quote can repeat the
    words inside an omitted paragraph, so require both paragraph edges and
    only whitespace between consecutive rows before retyping them.
    """
    start, end = paragraph[:2]
    indices = [i for i, span in enumerate(spans)
               if span is not None and span[0] < end and start < span[1]]
    if not indices:
        return None, []
    first, last = indices[0], indices[-1]
    holder = first if first == last and spans[first][0] <= start and end <= spans[last][1] else None
    if spans[first][0] != start or spans[last][1] != end:
        return holder, []
    for left, right in pairwise(indices):
        if right != left + 1 or not chunk[spans[left][1]:spans[right][0]].isspace():
            return None, []
    return holder, indices


def get_bracket_gate_rows(chunk, rows, paragraphs):
    """-> a copy of `rows` for the Step 1 gate to check.

    A SPOKEN row in a complete Speech paragraph is typed NARRATOR,
    which is what the gate expects outside quotations. Rows are never split,
    merged or renumbered, so the gate's entry numbers still name the reply's
    rows. The rows the caller keeps are not changed (Rule 17).
    """
    speech = [paragraph for paragraph in paragraphs if paragraph[3] == "speech" or paragraph[3].startswith("hint_")]
    if not speech:
        return list(rows)
    spans = _locate_rows(chunk, rows)
    view = list(rows)
    for paragraph in speech:
        _, inside = _get_paragraph_rows(chunk, spans, paragraph)
        for index in inside:
            if rows[index].get("type") == "SPOKEN":
                view[index] = {**rows[index], "type": "NARRATOR"}
    return view


def _get_bracket_row(row, text, role, origin):
    if is_model_system_row(row, True):
        # Keep the Editor's HTML question when the model chose a system message.
        if role.startswith("hint_"):
            return {**row, "html_choice": {"model": "story", "role": "system", "origin": origin}}
        return row
    if role.startswith("hint_"):
        role = role.removeprefix("hint_")
        story = row["type"] == "SPOKEN"
        row = {**row, "html_choice": {"model": "story" if story else "html", "role": role, "origin": origin}}
        if not story:
            return {**row, "text": text}
    row = {**row, "text": text, BRACKET_ROLE_FIELD: role}
    row["type"] = "SPOKEN" if role == "speech" else "NARRATOR"
    return row


def _split_row(chunk, row, span, inside, origin):
    """-> the pieces of a NARRATOR row that holds the `inside` paragraphs."""
    text = row["text"]
    sources = [(span[0] + match.start(), span[0] + match.end())
               for match in _TOKEN.finditer(chunk[span[0]:span[1]])]
    targets = [(match.start(), match.end()) for match in _TOKEN.finditer(text)]
    pieces, cursor = [], 0
    for start, end, _shape, role in inside:
        first = next(index for index, token in enumerate(sources) if token[0] >= start)
        last = max(index for index, token in enumerate(sources) if token[1] <= end)
        before = text[cursor:targets[first][0]].strip()
        if before:
            pieces.append({**row, "text": before})
        pieces.append(_get_bracket_row(row, text[targets[first][0]:targets[last][1]], role, origin))
        cursor = targets[last][1]
    if after := text[cursor:].strip():
        pieces.append({**row, "text": after})
    return pieces


def get_bracket_role_rows(chunk, rows, paragraphs, *, origin="marks"):
    """-> (rows, {'applied', 'unapplied'}) with each paragraph given its role.

    A NARRATOR row that holds a paragraph is split at it into before /
    paragraph / after, and empty pieces are dropped. Rows that lie wholly
    inside a paragraph and together cover it are retyped. Speech is SPOKEN and
    System is NARRATOR, each with `bracket_role`. A paragraph that no row
    holds whole, for example because the reply changed its words or split it
    across a row boundary, keeps the rows it has and is counted unapplied.
    The input rows are not changed (Rule 17).
    """
    counts = {"applied": 0, "unapplied": 0}
    if not paragraphs:
        return list(rows), counts
    spans = _locate_rows(chunk, rows)
    splits, retypes = {}, {}
    for paragraph in paragraphs:
        holder, inside = _get_paragraph_rows(chunk, spans, paragraph)
        if (holder is not None and rows[holder].get("type") == "NARRATOR"
                and holder not in retypes):
            splits.setdefault(holder, []).append(paragraph)
        elif inside:
            retypes.update((index, paragraph[3]) for index in inside)
            if any(is_model_system_row(rows[index], True) for index in inside):
                # The model overrode the book choice. Count the paragraph as read.
                counts["unapplied"] += 1
                continue
        else:
            counts["unapplied"] += 1
            continue
        counts["applied"] += 1
    result = []
    for index, row in enumerate(rows):
        if index in splits:
            result.extend(_split_row(chunk, row, spans[index], splits[index], origin))
        elif index in retypes:
            result.append(_get_bracket_row(row, row["text"], retypes[index], origin))
        else:
            result.append(row)
    return result, counts


def get_source_typed_rows(rows):
    """-> a copy with every Speech row typed NARRATOR, as the source reads it.

    The checkpoint prefix walk compares row types with the quote marks. A
    Speech row is the user's choice, not the marks', so the walk reads it as
    the narration the marks make it. System rows are NARRATOR already.
    """
    return [{**row, "type": "NARRATOR"}
            if isinstance(row, dict) and row.get(BRACKET_ROLE_FIELD) == "speech" else row
            for row in rows]


def is_bracket_system_row(entry):
    """Is this a System row, whose speaker is SYSTEM without a model call?"""
    return isinstance(entry, dict) and entry.get(BRACKET_ROLE_FIELD) == "system"


def get_system_bracket_holders(chunk, rows, quote_analysis, roles, *, auto_quote_roles=False):
    """-> sorted indices of rows that cover a System bracket paragraph exactly.

    The worker splits narration at the paragraph edges. A row that still
    contains surrounding text must keep its model type during recovery.
    Recomputed from the source with `get_bracket_paragraphs`, never from a
    row's saved `bracket_role` marker.
    """
    if not roles or not isinstance(chunk, str) or not isinstance(rows, list):
        return ()
    paragraphs = [paragraph for paragraph in get_bracket_paragraphs(
        chunk, quote_analysis, roles, auto_quote_roles=auto_quote_roles)
        if paragraph[3] == "system"]
    if not paragraphs:
        return ()
    spans = _locate_rows(chunk, rows)
    holders = set()
    for paragraph in paragraphs:
        _, inside = _get_paragraph_rows(chunk, spans, paragraph)
        holders.update(inside)
    return sorted(holders)


def has_unsplit_system_paragraph(chunk, rows, quote_analysis, roles, *, auto_quote_roles=False):
    """Does a NARRATOR row hold a System bracket paragraph together with other text?

    The worker splits such a row (`get_bracket_role_rows`), so nothing that it
    saved has one (#3272). It lists the paragraphs with the SYSTEM rows of the
    reply. The list has to be made with `rows` too, or it can name a paragraph
    that the worker did not split (#3250).
    """
    if "system" not in (roles or {}).values() or not isinstance(chunk, str):
        return False
    paragraphs = get_bracket_paragraphs(
        chunk, quote_analysis, roles, system_rows=rows, auto_quote_roles=auto_quote_roles)
    spans = _locate_rows(chunk, rows)
    holders = (_get_paragraph_rows(chunk, spans, paragraph) for paragraph in paragraphs if paragraph[3] == "system")
    return any(holder is not None and not inside and rows[holder].get("type") == "NARRATOR" for holder, inside in holders)


def get_html_hint_lines(chunk, analysis, roles):
    """One-based target line numbers. Never put book text into a system prompt."""
    return [chunk.count("\n", 0, start) + 1
            for start, _, _, role in get_bracket_paragraphs(chunk, analysis, roles)
            if role.startswith("hint_")]


def get_html_hint_prompt(lines):
    if not lines:
        return ""
    return ("\n\nFor the angle-bracket messages on target lines " + ", ".join(map(str, lines))
            + ", override the unquoted rule. Decide from context: HTML markup is NARRATOR, "
              "story or game text is SPOKEN. Keep each on its own row with all brackets and words intact.")

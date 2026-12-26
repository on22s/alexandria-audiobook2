"""Match Editor readings to their script occurrences before a row loses its text."""
from json_depth import SCRIPT_MAX_JSON_DEPTH
from functools import lru_cache

from chunk_status_journal import get_chunk_state_file_version
from project import get_saved_chunk_layouts, group_into_chunks
from json_metadata import safe_load_json


@lru_cache(maxsize=1)
def _get_script_html_choices(path, version):
    """Index flagged occurrences once per script revision, not on every poll.

    Returns one index per chunk layout of a saved book, today's first. An empty
    list means that the script has no flagged entry.
    """
    script = safe_load_json(path, [], max_depth=SCRIPT_MAX_JSON_DEPTH, raise_on_recursion=True)
    if not any(isinstance(row, dict) and row.get("html_choice") for row in script):
        return []
    if not all(isinstance(row, dict) for row in script):
        return []
    layouts = []
    for layout in get_saved_chunk_layouts(script):
        choices = _get_layout_html_choices(script, layout)
        if choices and choices not in layouts:
            layouts.append(choices)
    return layouts


def _get_layout_html_choices(script, layout):
    # Grouping strips angle brackets and can verbalize symbols. Reuse its
    # source indices instead of guessing how the Editor text was spelled.
    choices = {}
    for group in group_into_chunks(script, include_source_indices=True, **layout):
        indices = tuple(group["source_entry_indices"])
        flags = []
        for index in indices:
            entry = script[index]
            choice = entry.get("html_choice")
            if (not isinstance(choice, dict) or choice.get("model") not in ("html", "story")
                    or choice.get("role") not in ("system", "speech")):
                continue
            flag = {"model": choice["model"], "role": choice["role"]}
            if choice.get("origin") in ("model", "marks", "paste"):
                flag["origin"] = choice["origin"]
            if choice["model"] == "story" and isinstance(entry.get("speaker"), str):
                flag["speaker"] = entry["speaker"]
            if len(indices) > 1:
                flag["source_index"] = index
            flags.append(flag)
        choices.setdefault(group["text"], []).append((indices, flags))
    return {text: groups for text, groups in choices.items() if any(flags for _, flags in groups)}


def get_active_html_choices(script_path):
    try:
        version = get_chunk_state_file_version(script_path)
    except ValueError:
        return []
    return _get_script_html_choices(script_path, version) if version else []


def get_editor_html_choices(chunks, layouts):
    """Match the rows with the layout that they come from: the one that explains most rows."""
    return max((_get_matching_html_choices(chunks, choices) for choices in layouts), key=len, default={})


def _get_matching_html_choices(chunks, choices):
    positions = {}
    for index, chunk in enumerate(chunks):
        text = chunk.get("text")
        if isinstance(text, str) and text in choices:
            positions.setdefault(text, []).append(index)
    result = {}
    for text, rows in positions.items():
        groups = choices[text]
        # Only legacy rows with all occurrences intact can use script order.
        if not any("source_entry_indices" in chunks[i] for i in rows):
            if len(rows) == len(groups):
                result.update(zip(rows, groups, strict=True))
            continue
        by_source = dict(groups)
        for i in rows:
            indices = chunks[i].get("source_entry_indices")
            if isinstance(indices, list) and all(type(n) is int for n in indices):
                key = tuple(indices)
                if key in by_source:
                    result[i] = (key, by_source[key])
    return result


def get_bound_html_rows(chunks, layouts, index, new_text):
    """Return rows with the original occurrences pinned, leaving the input untouched."""
    if not layouts:
        return chunks
    matches = get_editor_html_choices(chunks, layouts)
    flagged = set().union(*layouts)
    bound = list(chunks)
    for i, chunk in enumerate(chunks):
        if "source_entry_indices" in chunk:
            continue
        if i in matches:
            indices = list(matches[i][0])
        elif (isinstance(chunk.get("text"), str) and chunk["text"] in flagged
              or (i == index and new_text in flagged)):
            # Never infer a reading if the counts happen to match again later.
            indices = []
        else:
            continue
        bound[i] = dict(chunk, source_entry_indices=indices)
    return bound

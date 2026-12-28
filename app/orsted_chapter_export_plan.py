"""Plan chapter selections, filenames and reuse of earlier exports."""

import os
import re
import math
from utils import is_path_inside, secure_filename

CHAPTER_SELECTION_AUDIO_ERROR = (
    "Some chapter audio could not be decoded. Repair the affected clips before exporting selected chapters.")


def get_skipped_chapter_lines(chunks, first, last, pairs):
    """1-based line numbers of admitted rows a chapter's decoder dropped.

    ``_load_chunks_with_audio`` only returns a skipped count; the skipped rows
    are the chapter's chunks that did not survive into ``pairs``. Comparing the
    object identities is free (no second decode) and lets a refusal name lines
    without ever echoing a host path.
    """
    loaded = {id(chunk) for chunk, _ in pairs}
    return [str(position + 1)
            for position, chunk in enumerate(chunks[first:last + 1], start=first)
            if id(chunk) not in loaded]


# 2: a row's "index" is its chapter's position in the whole book (#1921). Version 1
# rows counted only the chapters that had audio, so their indices mean something else.
CHAPTER_PLAN_VERSION = 2


def get_chapter_selection(chapters, available):
    """Validate zero-based book chapter numbers against the chapters that have audio.

    Chapters are numbered by the whole book, so a selection can name a chapter that
    exists but has no generated audio yet; that is refused by number rather than
    silently skipped."""
    if not chapters:
        raise ValueError("Select at least one chapter")
    if any(type(number) is not int or number < 0 for number in chapters):
        raise ValueError("Chapter numbers must be zero-based whole numbers (0 is the first chapter)")
    absent = sorted({number + 1 for number in chapters if number not in available})
    if absent:
        shown = ", ".join(str(number) for number in absent[:20]) + (", ..." if len(absent) > 20 else "")
        raise ValueError(f"No generated audio for chapter(s) {shown}. Generate them in Editor first, "
                         "or check the chapter numbers.")
    return sorted(set(chapters))


def get_current_chapter_rows(manifest):
    """{book chapter index: row} for a manifest of the current plan version, else {}."""
    if not isinstance(manifest, dict) or manifest.get("chapter_plan_version") != CHAPTER_PLAN_VERSION:
        return {}
    return {row["index"]: row for row in get_chapter_export_rows(manifest)}


def get_index_selection(indices, count):
    """Validate an explicit selection and return unique indices in source order."""
    if not indices:
        raise ValueError("Select at least one index")
    if any(type(index) is not int or index < 0 or index >= count for index in indices):
        raise ValueError(f"Selected indices must be integers between 0 and {count - 1}")
    return sorted(set(indices))


def get_chapter_output_digest(row):
    """Read consistent recorded byte evidence, including older mastered exports."""
    digests = [row["output_sha256"]] if "output_sha256" in row else []
    report = row.get("mastering_report")
    if isinstance(report, dict) and "sha256" in report:
        digests.append(report["sha256"])
    if not digests or any(not isinstance(value, str) or
                          not re.fullmatch(r"[0-9a-f]{64}", value) for value in digests):
        return None
    return digests[0] if len(set(digests)) == 1 else None


def get_chapter_reuse_duration(plan, old, wanted, changed_only, out_dir):
    """Return a metadata-valid reuse candidate; actual export verifies its bytes."""
    if not old:
        return None
    try:
        duration = (float(old["duration_ms"]) if "duration_ms" in old
                    else float(old["end_ms"]) - float(old["start_ms"]))
        filename = old["file"]
        if (not isinstance(filename, str) or not filename or
                filename != os.path.basename(filename) or "\\" in filename):
            return None
        path = os.path.join(out_dir, filename)
        if not is_path_inside(path, out_dir) or not os.path.isfile(path):
            return None
        if os.path.basename(out_dir) == CHAPTER_EXPORT_DIR:
            from project_scope_exports import is_scope_export_historical
            if is_scope_export_historical(os.path.dirname(out_dir), path):
                return None
        size = os.path.getsize(path)
    except (KeyError, TypeError, ValueError, OSError):
        return None
    if (not math.isfinite(duration) or duration < 0 or size <= 0 or
            ("output_bytes" in old and (type(old["output_bytes"]) is not int or
                                        old["output_bytes"] != size)) or
            get_chapter_output_digest(old) is None):
        return None
    if plan["index"] not in wanted or (changed_only and
            old.get("fingerprint") == plan["fingerprint"] and old.get("file") == plan["file"] and
            ('source_fingerprint' not in plan or
             old.get('source_fingerprint') == plan['source_fingerprint'])):
        return duration
    return None


CHAPTER_EXPORT_DIR = "chapter_exports"
DEFAULT_CHAPTER_TEMPLATE = "{chapter_number} - {chapter_name}"
CHAPTER_TEMPLATE_FIELDS = ("chapter_number", "chapter_name", "book_name",
                           "series_name", "volume_number")


def get_chapter_export_rows(manifest):
    """Return a usable whole chapter row set, or an empty set for old/corrupt data."""
    if not isinstance(manifest, dict):
        return []
    rows = manifest.get("chapters", [])
    if not isinstance(rows, list):
        return []
    indices = set()
    for row in rows:
        if not isinstance(row, dict):
            return []
        index = row.get("index")
        filename = row.get("file")
        if (type(index) is not int or index < 0 or index in indices
                or not isinstance(filename, str) or not filename):
            return []
        indices.add(index)
    return list(rows)


def build_chapter_filename(template, number, title, ext, padding=2, book_name="",
                           series_name="", volume_number=""):
    """One chapter's filename from a template such as
    "{chapter_number} - {chapter_name}". Unknown fields are left as text rather
    than raising, the number is zero-padded to `padding` digits, and the
    result goes through secure_filename so a chapter called "Part 1/2: ?!"
    cannot escape the export directory or fail on the filesystem. The
    extension is added here, never by the template."""
    if not isinstance(ext, str) or not re.fullmatch(r"[A-Za-z0-9]+", ext):
        raise ValueError("Invalid chapter filename extension")
    values = {"chapter_number": str(number).zfill(max(int(padding or 0), 0)),
              "chapter_name": (title or "").strip() or f"chapter {number}",
              "book_name": book_name or "", "series_name": series_name or "",
              "volume_number": str(volume_number or "")}
    name = template or DEFAULT_CHAPTER_TEMPLATE
    # Substitute in one pass over the template only. A later pass over the
    # accumulated string would re-expand tokens inside inserted titles/names
    # (e.g. a chapter called "The {book_name} War" becoming "The Dune War").
    # The callback keeps inserted values literal, including backslashes.
    token_pattern = r"\{(" + "|".join(re.escape(field) for field in values) + r")\}"
    name = re.sub(token_pattern, lambda match: values[match.group(1)], name)
    name = secure_filename(re.sub(r"\s+", " ", name).strip(" ._-")) or f"chapter_{number}"
    return f"{name}.{ext}"


def build_chapter_filenames(groups, template, ext, padding=2, book_name="",
                            series_name="", volume_number="", numbers=None):
    """Build one unique filename per chapter group with aligned chapter numbers.

    A custom template may omit ``{chapter_number}``, and chapter titles may
    repeat. Writing both groups to one path silently replaces the earlier
    chapter, so uniqueness is an export precondition rather than a best-effort
    cleanup after audio has already been rendered.
    """
    if numbers is None:
        numbers = range(1, len(groups) + 1)
    else:
        numbers = list(numbers)
        groups = list(groups)
        if len(numbers) != len(groups):
            raise ValueError("Chapter groups and numbers must have the same length.")
    filenames = [build_chapter_filename(
        template, number, title, ext, padding=padding,
        book_name=book_name, series_name=series_name,
        volume_number=volume_number)
        for number, (title, _, _) in zip(numbers, groups)]
    seen, duplicates = set(), set()
    for name in filenames:
        key = name.casefold()
        if key in seen:
            duplicates.add(name)
        seen.add(key)
    duplicates = sorted(duplicates)
    if duplicates:
        raise ValueError(
            "Chapter template produces duplicate filenames: "
            + ", ".join(duplicates)
            + ". Include {chapter_number} to make each chapter unique.")
    return filenames

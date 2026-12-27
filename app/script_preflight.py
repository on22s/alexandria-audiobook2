"""Read-only, deterministic checks for annotated audiobook scripts."""

import re
import shlex
import sys
from collections import Counter

from silent_word_characters import WORD_BOUNDARIES, ZERO_WIDTH_NON_JOINER
from speaker_identity import get_normalized_speaker_label
from speech_text import get_speech_normalization
from utils import get_unsafe_text_controls
from zenith_contained_duplicates import (
    _build_number_spelling_digit_index,
    _claim_crosses_source_boundary,
    _number_spelling_digit_lines,
    _trusted_quotation_range,
    find_contained_source_duplicates,
)
from zenith_duplicate_checks import (
    find_adjacent_duplicate_blocks,
    find_adjacent_near_duplicate_entries,
    find_seam_duplicate_narration,
)
from zenith_source_index import (
    get_source_block_occurrences,
    get_source_phrase_counter,
    get_source_phrase_occurrences,
    source_occurrences_for_text,
)
from zenith_text_normalization import (
    _APOSTROPHE_FOLD,
    _APOSTROPHE_VARIANTS,
    _FRONT_MATTER_RE,
    _NARRATION_RE,
    _WORD_RE,
    _boundary_insensitive_key,
    _comparison_offset_map,
    _comparison_text,
    _finding,
    _normalize,
    _normalize_words,
    _raw_number_gap,
    audit_unicode_text,
    get_boundary_insensitive_counter,
    get_comparison_word_view,
    get_normalized_word_tokens,
    get_unicode_scripts,
    is_possible_misattributed_narration,
)

__all__ = (
    "MAX_REPLACEMENT_SHARE",
    "audit_script",
    "audit_unicode_text",
    "find_adjacent_duplicate_blocks",
    "find_adjacent_near_duplicate_entries",
    "find_contained_source_duplicates",
    "find_seam_duplicate_narration",
    "get_boundary_insensitive_counter",
    "get_comparison_word_view",
    "get_invalid_entry_fields",
    "get_normalized_word_tokens",
    "get_source_block_occurrences",
    "get_source_phrase_counter",
    "get_source_phrase_occurrences",
    "get_unicode_scripts",
    "is_possible_misattributed_narration",
    "replacement_load_is_acceptable",
    "replacement_repair_hint",
    "source_occurrences_for_text",
)


# ONE definition of how much decode damage a source may carry, used by every
# path that generates a script. Before this existed the same question had three
# different answers: generate_script graded it, three_pass_generate refused any
# count, and the per-entry audit blocked at any count - so a repaired book
# generated single-pass and was refused three-pass, for the same input.
#
# 0.5% sits between setcx18 corrupt (1.40%) and setcx18 after deterministic
# repair (0.26%), so a mis-decoded file is still rejected and a repaired one
# runs. Raising it is a decision about accepting damaged prose, and belongs
# here where every caller sees the same number.
MAX_REPLACEMENT_SHARE = 0.005


def replacement_repair_hint(source_path=None):
    """The exact command that fixes a mis-decoded source.

    A refusal that only states a percentage leaves the reader to discover that
    a repairer exists. Both generators refuse for the same reason, so they say
    the same thing, from here.
    """
    target = source_path or "<source.txt>"
    shell_hint = ""
    command = "cd app && env/bin/python repair_source_encoding.py --apply -- " + shlex.quote(str(target))
    if sys.platform == "win32":
        shell_hint = " in PowerShell"
        executable = "'" + sys.executable.replace("'", "''") + "'"
        argument = "'" + str(target).replace("'", "''") + "'"
        command = f"cd app; & {executable} repair_source_encoding.py --apply -- {argument}"
    return (
        "This is a decoding error, not lost content: the file was read with "
        "the wrong codec and every non-ASCII character became U+FFFD. Repair "
        f"it with{shell_hint}\n"
        f"    {command}\n"
        "which writes <source>.repaired.txt beside the original, leaves the "
        "original untouched, and reports every substitution. It refuses to "
        "write if a substitution would break sentence structure."
    )


def replacement_load_is_acceptable(count, length):
    """True when a text's replacement characters are within policy.

    Callers must not re-derive this. A gate that answers the same question a
    second time is a gate that will eventually answer it differently.
    """
    if not count:
        return True
    return (count / max(1, length)) <= MAX_REPLACEMENT_SHARE


def get_invalid_entry_fields(entry):
    """Return present script fields that cannot be consumed as strings."""
    return [field for field in ("text", "speaker", "instruct")
            if field in entry and not isinstance(entry[field], str)]


def audit_script(entries, source_text=None, is_generic_speaker_fn=None):
    """Return deterministic findings without modifying ``entries``."""
    findings = []
    if not isinstance(entries, list):
        findings.append(_finding("blocking", "invalid_script", "The script root must be a JSON array."))
        return _build_report(0, findings)

    texts = []
    instructions = []
    source_scripts = None
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            findings.append(_finding("blocking", "invalid_entry", "Entry must be a JSON object.", [index]))
            texts.append("")
            continue

        raw_text = entry.get("text")
        raw_speaker = entry.get("speaker")
        raw_instruct = entry.get("instruct")
        for field in get_invalid_entry_fields(entry):
            findings.append(_finding("blocking", "invalid_field_type",
                                     f"Entry {field} must be a string.", [index],
                                     field=field))
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        speaker = raw_speaker.strip() if isinstance(raw_speaker, str) else ""
        instruct = raw_instruct.strip() if isinstance(raw_instruct, str) else ""
        texts.append(_normalize(text))
        instructions.append(_normalize(instruct))

        if not text:
            findings.append(_finding("blocking", "empty_text", "Entry has no speakable text.", [index]))
        # One emptiness rule with `stabilize_speaker_identities`: a label made
        # only of whitespace and/or silent word characters is missing.
        if not get_normalized_speaker_label(speaker):
            findings.append(_finding("blocking", "missing_speaker", "Entry has no speaker.", [index]))
        if not instruct:
            findings.append(_finding("manual_review", "missing_instruction", "Entry has no delivery instruction.", [index]))
        if source_scripts is None:
            source_scripts = get_unicode_scripts(source_text)
        unicode_report = audit_unicode_text(text, source_text, source_scripts=source_scripts)
        if unicode_report["introduced_scripts"]:
            findings.append(_finding(
                "blocking", "introduced_unicode_script",
                "Entry contains a writing system absent from the source.",
                [index], scripts=unicode_report["introduced_scripts"],
            ))
        if unicode_report["mixed_script_words"]:
            findings.append(_finding("blocking", "mixed_script_word",
                                     "A word combines multiple writing systems.", [index],
                                     words=unicode_report["mixed_script_words"]))
        if unicode_report["unsafe_controls"]:
            findings.append(_finding("blocking", "unsafe_unicode_character",
                                     "Entry contains unsafe control characters.",
                                     [index], unicode=unicode_report))
        elif unicode_report["replacement_character_count"]:
            # Non-blocking: the SOURCE gate already decided whether this book's
            # damage is acceptable. Re-refusing here would mean a source we
            # admitted could never produce an entry we accept - which is how
            # setcx18 passed the front door and then failed at chunk 31.
            findings.append(_finding("manual_review", "replacement_character",
                                     "Entry contains replacement characters "
                                     "the source gate already accepted.",
                                     [index], unicode=unicode_report))
        for field, value in (("speaker", speaker), ("instruct", instruct)):
            controls = get_unsafe_text_controls(value)
            if controls:
                findings.append(_finding("blocking", "unsafe_unicode_character",
                                         f"Entry {field} contains unsafe control characters.",
                                         [index], field=field, unsafe_controls=controls))
        if index <= 30 and _FRONT_MATTER_RE.search(text):
            findings.append(_finding("manual_review", "front_matter", "Possible publication front matter.", [index]))
        if is_possible_misattributed_narration(text, speaker):
            findings.append(_finding(
                "manual_review", "possible_misattributed_narration",
                "Third-person narration may be assigned to a character.", [index], speaker=speaker,
            ))
        if speaker and is_generic_speaker_fn and is_generic_speaker_fn(speaker):
            findings.append(_finding(
                "manual_review", "generic_speaker", "Generic speaker label needs book-local review.",
                [index], speaker=speaker,
            ))
        speech = get_speech_normalization(text)
        if speech["risk_categories"]:
            findings.append(_finding(
                "manual_review", "nonprose_speech_risk",
                "Non-prose content has elevated TTS error risk; review the "
                "spoken preview and validate the generated audio.",
                [index], categories=speech["risk_categories"],
                normalized_preview=speech["text"],
                transformations=speech["transformations"],
                validation={
                    "recommended": True,
                    "method": "targeted_transcription_or_human_listening",
                    "status": "not_run",
                    "reason": "Script preflight does not generate or transcribe audio.",
                },
            ))

    source_tokens = get_normalized_word_tokens(source_text)
    source_normalized = " ".join(source_tokens)
    count_phrase = get_source_phrase_counter(source_normalized)
    exact_findings = find_adjacent_duplicate_blocks(
        texts, source_text, source_normalized=source_normalized, count_phrase=count_phrase)
    findings.extend(exact_findings)
    findings.extend(find_contained_source_duplicates(
        entries, source_text, source_normalized=source_normalized))
    findings.extend(find_adjacent_near_duplicate_entries(
        texts, source_text, exact_findings=exact_findings,
        source_normalized=source_normalized, count_phrase=count_phrase))
    del source_normalized, count_phrase

    nonempty_instructions = [value for value in instructions if value]
    if len(nonempty_instructions) >= 20:
        uniqueness = len(set(nonempty_instructions)) / len(nonempty_instructions)
        if uniqueness >= 0.95:
            findings.append(_finding(
                "informational", "high_instruction_uniqueness",
                "Nearly every entry has a unique delivery instruction.",
                uniqueness=round(uniqueness, 4),
            ))

    if source_text:
        script_words = Counter(
            word for text in texts
            for word in _WORD_RE.findall(text))
        source_words = Counter(source_tokens)
        del source_tokens
        source_total = sum(source_words.values())
        matched = sum(min(count, script_words.get(word, 0))
                      for word, count in source_words.items())
        coverage = matched / source_total if source_total else 1.0
        if source_total and coverage < 0.85:
            # Measure again with the comparison key, tokenizing BOTH sides the
            # same way (combining marks kept, boundary characters fused, ZWNJ
            # treated as an optional separator) so a faithful spelling
            # difference (U+200B, ZWJ, ZWNJ, apostrophe fold, combining marks)
            # never triggers low_source_word_coverage. Only runs when the
            # primary view fell below the threshold, so healthy books pay
            # nothing for it.
            for word_boundaries in ("fused", "space"):
                if (word_boundaries == "space"
                        and not any(character in source_text
                                    for character in WORD_BOUNDARIES)
                        and not any(
                            isinstance(entry, dict) and isinstance(entry.get("text"), str)
                            and any(character in entry["text"]
                                    for character in WORD_BOUNDARIES)
                            for entry in entries)):
                    continue
                comparison_source = Counter(
                    get_comparison_word_view(
                        source_text, word_boundaries=word_boundaries
                    ).replace(ZERO_WIDTH_NON_JOINER, "").split())
                comparison_script = Counter(
                    word for entry in entries
                    if isinstance(entry, dict) and isinstance(entry.get("text"), str)
                    for word in get_comparison_word_view(
                        entry["text"], word_boundaries=word_boundaries
                    ).replace(ZERO_WIDTH_NON_JOINER, "").split())
                view_total = sum(comparison_source.values())
                matched = sum(min(count, comparison_script.get(word, 0))
                              for word, count in comparison_source.items())
                coverage = max(coverage, matched / view_total if view_total else 1.0)
                if coverage >= 0.85:
                    break
        if source_total and coverage < 0.85:
            findings.append(_finding(
                "manual_review", "low_source_word_coverage",
                "Annotated text has low word coverage relative to the source.",
                coverage=round(coverage, 4),
            ))

    return _build_report(len(entries), findings)


def _build_report(entry_count, findings):
    counts = {severity: 0 for severity in ("blocking", "manual_review", "informational")}
    for finding in findings:
        counts[finding["severity"]] += 1
    return {
        "entry_count": entry_count,
        "counts": counts,
        "can_apply_repairs": counts["blocking"] == 0,
        "findings": findings,
    }

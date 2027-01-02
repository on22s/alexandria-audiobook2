import dataclasses
import hashlib
import json
import os
import re
import stat
import unicodedata
from pathlib import Path
from typing import Optional
from review_startup import record_failure, record_run_event, report_diagnostic_sink_failure
from script_selection_binding import _read_selection_state
import run_spec_receipt
from generate_script import LLMGenParams
from core import AppError, is_task_running, CONFIG_PATH, DATA_DIR, _task_log_path, process_state


# The cast list a single run started with, frozen so that editing the book's
# list after a failure cannot change the resume fingerprint (the cast hash is
# part of it) and silently send Retry back to chunk 1.
def get_run_cast_path() -> str:
    return os.path.join(DATA_DIR, "script_run_cast.json")


def get_file_sha256(path: str) -> Optional[str]:
    """sha256 of a file's bytes, or None when it does not exist."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


# Every recovery refusal names what it checked (#2758). Users post these logs
# publicly: values appear only as get_identity_prefix shows them, never as paths.
_NOT_COMPARED = object()
# A member one side has and the other lacks; logged as "absent".
_ABSENT = object()
# The only names get_identity_difference descends through: LLMGenParams fields
# and the keys the receipt, book state, checkpoint and manifest define. A key
# taken from data (a name from the book) never becomes part of a field name.
_IDENTITY_KEYS = frozenset({field.name for field in dataclasses.fields(LLMGenParams)}) | frozenset({
    'attribute_batch_size', 'attribute_context_chars', 'attribute_prompt_texts',
    'attribute_prompt_variant', 'attribute_target_chars', 'attribution', 'auto_quote_parser',
    'auto_segment_prompt_sha256', 'base_url', 'book_token', 'cast_sha256', 'chunk_count',
    'chunk_digests', 'chunk_size',
    'chunks_attempted', 'chunks_total', 'digest', 'failover_model', 'failover_used', 'fingerprint',
    'first_person_narrator', 'instruct_context_chars', 'instruct_system', 'instruct_target_chars',
    'instruct_user', 'keep_scope', 'literal_source_preserving', 'llm_profile', 'model_binding',
    'model_name', 'model_profile', 'native_cut_plan', 'options', 'overrides', 'params', 'pipeline', 'pov_map',
    'prepared_text_sha256', 'primary_model', 'profile_context_length', 'profile_output_ceiling',
    'prompts', 'relocate_source_cuts', 'run_id', 'schema', 'secondary_endpoint', 'secondary_model',
    'segment_system', 'segment_user', 'settings', 'settings_sha256', 'sha256', 'source_path',
    'source_path_sha256', 'source_sha256', 'spec', 'strip_front_matter',
})
_IDENTITY_DIGEST = re.compile(r'[0-9a-f]{64}')


def get_identity_prefix(value):
    """A refused value as the logs show it.

    A SHA-256 digest shows its own first 12 characters, so it can be matched
    against other records. Any other text or structure shows the first 12
    characters of the SHA-256 of its canonical JSON, never the value itself.
    None, booleans and integers carry no path or book text and show as is.
    """
    if value is None or type(value) in (bool, int):
        return value
    if isinstance(value, str) and _IDENTITY_DIGEST.fullmatch(value):
        return value[:12]
    try:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        payload = repr(value)
    return hashlib.sha256(payload.encode('utf-8', 'surrogatepass')).hexdigest()[:12]


# Members computed from other members are named last, so a changed setting is
# named instead of the chunk count it changes.
_DERIVED_IDENTITY_KEYS = frozenset({'chunk_count', 'chunk_digests'})


def get_identity_difference(field, expected, found):
    """Name the first differing member of two dicts or equal-length lists.

    Descends at most four levels, and only through _IDENTITY_KEYS, so a name
    from the book never becomes part of a field name.
    """
    for _depth in range(4):
        if isinstance(expected, dict) and isinstance(found, dict):
            key = next((key for key in sorted(set(expected) | set(found),
                                              key=lambda key: (key in _DERIVED_IDENTITY_KEYS, str(key)))
                        if expected.get(key, _ABSENT) != found.get(key, _ABSENT)), None)
            if key not in _IDENTITY_KEYS:
                break
            field, expected, found = (f'{field}.{key}', expected.get(key, _ABSENT),
                                      found.get(key, _ABSENT))
        elif (isinstance(expected, list) and isinstance(found, list)
              and len(expected) == len(found)):
            index = next((index for index, (left, right) in enumerate(zip(expected, found))
                          if left != right), None)
            if index is None:
                break
            field, expected, found = f'{field}.{index}', expected[index], found[index]
        else:
            break
    return field, expected, found


def _append_script_log_line(line):
    """Add one line to logs/api/script-latest.log unless it already ends with it."""
    path = _task_log_path('script')
    try:
        try:
            with open(path, 'rb') as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4096))
                tail = stream.read().decode('utf-8', 'replace')
        except FileNotFoundError:
            tail = ''
        if tail.rstrip('\n').rsplit('\n', 1)[-1] == line:
            return
        with open(path, 'a', encoding='utf-8') as handle:
            handle.write(line + '\n')
    except OSError as error:
        record_failure('task_log_write_failed', error, task='script', resource=path)


def record_recovery_refusal(refusal, field, expected=_NOT_COMPARED, found=_NOT_COMPARED):
    """Write the recovery_refused record to the diagnostics log and the script log.

    `expected` is the value the saved run recorded and `found` the value read
    now. Recording never changes the refusal: a failure here is reported and
    the caller still raises.
    """
    try:
        fields = {'refusal': refusal, 'field': field or 'unspecified'}
        if expected is not _NOT_COMPARED or found is not _NOT_COMPARED:
            name, expected, found = get_identity_difference(
                fields['field'], None if expected is _NOT_COMPARED else expected,
                None if found is _NOT_COMPARED else found)
            fields.update(field=name,
                          expected='absent' if expected is _ABSENT else get_identity_prefix(expected),
                          found='absent' if found is _ABSENT else get_identity_prefix(found))
        record_run_event('recovery_refused', fields, report=_append_script_log_line, one_line=True)
    except Exception as error:
        report_diagnostic_sink_failure(error)


def _refuse_recovery_proof(cause=None, *, field=None, expected=_NOT_COMPARED, found=_NOT_COMPARED):
    record_recovery_refusal('proof', field, expected, found)
    raise AppError(409,
                   'The failed batch source could not be verified; the checkpoint was preserved. '
                   'Start a new run.',
                   key='safety.generation.recovery_proof_refusal') from cause


def _refuse_recovery_identity(cause=None, *, field=None, expected=_NOT_COMPARED,
                              found=_NOT_COMPARED):
    record_recovery_refusal('identity', field, expected, found)
    raise AppError(409,
                   'The recovery artifacts do not belong to the same saved run; '
                   'the checkpoint was preserved. Start a new run.',
                   key='safety.generation.recovery_identity_refusal') from cause


def _get_regular_file_sha256(path):
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None
        return get_file_sha256(path)
    except OSError:
        return None


def get_recovery_state():
    """Read current book state with the selection reader's strict JSON policy."""
    try:
        return _read_selection_state(DATA_DIR, required=True)
    except (OSError, ValueError, RecursionError, UnicodeError):
        _refuse_recovery_proof(field='state')


def _load_recovery_receipt(state):
    """A receipt committed in book state remains required if its file is lost."""
    try:
        receipt = run_spec_receipt.load_receipt(DATA_DIR)
    except (OSError, ValueError) as error:
        _refuse_recovery_identity(error, field='receipt.read')
    if run_spec_receipt.STATE_DIGEST in state and (
            receipt is None or state[run_spec_receipt.STATE_DIGEST] != receipt['sha256']):
        _refuse_recovery_identity(field='receipt.sha256', expected=state[run_spec_receipt.STATE_DIGEST],
                                  found=receipt['sha256'] if receipt is not None else None)
    return receipt


def _recovery_boundary_guard(snapshot):
    """Read-only, idempotent publication guard over the admission snapshot."""
    def guard():
        if not isinstance(snapshot, dict):
            return
        state = get_recovery_state()
        receipt = _load_recovery_receipt(state)
        if snapshot.get('receipt_sha256') is None:
            if receipt is not None:
                _refuse_recovery_identity(field='receipt.sha256', expected=None, found=receipt.get('sha256'))
        elif receipt is None or receipt.get('sha256') != snapshot['receipt_sha256']:
            _refuse_recovery_identity(field='receipt.sha256', expected=snapshot['receipt_sha256'],
                                      found=receipt.get('sha256') if receipt is not None else None)
        if state.get('book_generation') != snapshot.get('book_generation'):
            _refuse_recovery_identity(field='book_generation', expected=snapshot.get('book_generation'),
                                      found=state.get('book_generation'))
        if state.get('script_generation_selection') != snapshot.get('selection'):
            _refuse_recovery_identity(field='state.selection', expected=snapshot.get('selection'),
                                      found=state.get('script_generation_selection'))
        source_path = state.get('input_file_path')
        if source_path != snapshot.get('source_path'):
            _refuse_recovery_identity(field='source_path', expected=snapshot.get('source_path'),
                                      found=source_path)
        if ('options' in snapshot
                and state.get('script_generation_options') != snapshot['options']):
            _refuse_recovery_identity(field='options', expected=snapshot['options'],
                                      found=state.get('script_generation_options'))
        if 'config_sha256' in snapshot:
            try:
                config_digest = hashlib.sha256(
                    Path(CONFIG_PATH).read_bytes()).hexdigest()
            except OSError:
                config_digest = None
            if config_digest != snapshot['config_sha256']:
                _refuse_recovery_identity(field='config', expected=snapshot['config_sha256'],
                                          found=config_digest)
        if 'source_sha256' in snapshot:
            live_source = _get_regular_file_sha256(source_path)
            if live_source != snapshot['source_sha256']:
                _refuse_recovery_identity(field='source_sha256', expected=snapshot['source_sha256'],
                                          found=live_source)
        if 'cast_sha256' in snapshot:
            live_cast = _get_regular_file_sha256(get_run_cast_path())
            if live_cast != snapshot['cast_sha256']:
                _refuse_recovery_identity(field='cast', expected=snapshot['cast_sha256'], found=live_cast)
        if 'task_running' in snapshot:
            running = is_task_running('script', process_state)
            if running != snapshot['task_running']:
                _refuse_recovery_identity(field='task_running', expected=snapshot['task_running'],
                                          found=running)
    return guard


_SKIP_ELISION = re.compile(r"(?:[OdDlLjnscmt]|qu)")
_SKIP_ENDING = re.compile(r"(?ai:s|t|re|ve|ll|d|m)")


def _is_skip_word_apostrophe(word, index):
    stem, tail = word[:index], word[index + 1:]
    # Check the base of the preceding letter without changing the saved text.
    left = len(stem) - 1
    while left >= 0 and unicodedata.category(stem[left]).startswith("M"):
        left -= 1
    if left < 0 or not tail:
        return False

    before, after = stem[left], tail[0]
    if any(not c.isalpha() or not unicodedata.name(c, "").startswith(("LATIN ", "GREEK ", "CYRILLIC "))
           for c in (before, after)):
        return False

    # A combining mark cannot end an ASCII suffix, but the complete
    # grapheme can still start an elided name such as O'Ṫoole.
    return bool((_SKIP_ENDING.fullmatch(tail) and unicodedata.name(before).startswith("LATIN "))
                or _SKIP_ELISION.fullmatch(stem))


# Skip may save unmarked text as one narration row (#3267). This is an allow
# list, not a list of quote look-alikes: any other character, in the source
# or its NFKC form, keeps the gate's refusal. Dashes and line separators
# other than LF can mark dialogue, so they are not on it.
_SKIP_ASCII_PUNCTUATION = frozenset(".,!?;:()")
_SKIP_PLAIN_PUNCTUATION = _SKIP_ASCII_PUNCTUATION | frozenset("\u2026")
# CJK and Devanagari sentence punctuation (#3398): allowed only in chunks
# containing prose of their own script family, so stray dandas (।, drawn
# like |) or ideographic commas (、) cannot wrap speech in Latin text.
_SKIP_CJK_PUNCTUATION = frozenset("\u3002\u3001\uff0c\uff01\uff1f\uff1b\uff1a\uff08\uff09\uff0e")
_SKIP_DEVANAGARI_PUNCTUATION = frozenset("\u0964\u0965")
# Marks that may directly follow another mark (\uff01\uff1f, \u3002\uff09, \u0964\u0964).
_SKIP_JOINING_MARKS = frozenset("\u3002\uff01\uff1f\uff0e\uff09") | _SKIP_DEVANAGARI_PUNCTUATION
# Marks that only continue a word (#3398): the iteration mark repeats an
# ideograph, the long vowel mark follows katakana. Neither can open a word,
# so a mark after anything else (a drawn dash, for example) still refuses.
_SKIP_WORD_CONTINUATIONS = {"\u3005": "CJK", "\u30fc": "KATAKANA"}
# The ideographic space indents Chinese and Japanese paragraphs.
_SKIP_IDEOGRAPHIC_SPACE = "\u3000"
_SKIP_INLINE_SPACES = frozenset(" \t" + _SKIP_IDEOGRAPHIC_SPACE)
_SKIP_ORDINALS = frozenset("\u00aa\u00ba")
_SKIP_ORDINAL_ABBREVS = frozenset((
    "n", "d", "m", "s", "sr", "sra", "dr", "dra", "prof",
    "exma", "exmo", "ilma", "ilmo", "srta", "num", "n\u00fam",
))
_SKIP_MICRO_SIGN = "\u00b5"
_SKIP_MICRO_UNITS = frozenset((
    "m", "g", "l", "L", "s", "V", "W", "F", "H", "J", "N", "C", "T", "B", "K", "M", "S",
    "Hz", "Sv", "Gy", "Bq", "Wb", "eV", "Ci", "mol", "ohm",
))
_SKIP_MICRO_DIGIT_UNITS = frozenset((
    "A", "Pa", "bar", "sec", "min", "rad", "rem", "kat", "cd", "lm", "lx", "sr", "eq",
))
_SKIP_PLAIN_WHITESPACE = frozenset(" \t\n\r")
_SKIP_APOSTROPHES = frozenset("'\u2019")
_SKIP_LETTERS = ("Lu", "Ll", "Lt", "Lo")
_SKIP_BICAMERAL_SCRIPTS = frozenset(("LATIN", "GREEK", "CYRILLIC"))
_SKIP_CJK_SCRIPTS = frozenset(("CJK", "HIRAGANA", "KATAKANA"))
# Letters drawn like quote marks or dashes inside a run of their own script
# that neither the script rule nor the general category/role rules below can
# see: the Latin saltillo pair and Canadian syllabics finals U+141E-U+142A.
# Bicameral Lo letters (such as U+01C0 click pipe), Indic headstrokes, and
# Duployan shorthand affixes are refused by category/role (#3397).
_SKIP_QUOTE_LIKE_LETTERS = frozenset(
    "\ua78b\ua78c" + "".join(chr(code) for code in range(0x141E, 0x142B)))


def _is_excluded_skip_letter(char, category, name):
    """Refuse same-script quote/dash look-alike letters by Unicode role (#3397)."""
    if char in _SKIP_QUOTE_LIKE_LETTERS:
        return True
    first_word = name.split(" ", 1)[0]
    if category == "Lo" and first_word in _SKIP_BICAMERAL_SCRIPTS:
        return True
    return "HEADSTROKE" in name or " AFFIX " in name


def _is_skip_ordinal_in_context(text, index):
    """Allow Spanish/Portuguese ordinals (1ª, 2º, 1.ª, n.º, nº, D.ª) without wrapping speech (#3398)."""
    if index == 0:
        return False
    if index + 1 < len(text) and unicodedata.category(text[index + 1]) in _SKIP_LETTERS:
        return False
    end = index - 1
    if text[end] == ".":
        if end == 0:
            return False
        end -= 1
    prev_cat = unicodedata.category(text[end])
    if text[end].isascii() and text[end].isdigit():
        return True
    if prev_cat not in ("Lu", "Ll", "Lt") or not unicodedata.name(text[end], "").startswith("LATIN "):
        return False
    start = end
    while start > 0:
        ch = text[start - 1]
        cat = unicodedata.category(ch)
        if cat in ("Mn", "Mc") or (cat in ("Lu", "Ll", "Lt") and unicodedata.name(ch, "").startswith("LATIN ")):
            start -= 1
        else:
            break
    if start > 0 and unicodedata.category(text[start - 1]) in _SKIP_LETTERS:
        return False
    token = unicodedata.normalize("NFC", text[start:end + 1]).lower()
    return token in _SKIP_ORDINAL_ABBREVS


def _is_skip_micro_in_context(text, index):
    """Allow SI micro sign (µm, 5µm, 5 µA, µL, µmol, µSv) without wrapping prose speech (#3398)."""
    if index > 0 and unicodedata.category(text[index - 1]) in (*_SKIP_LETTERS, "Mn", "Mc"):
        return False
    if index + 1 >= len(text):
        return False
    first = text[index + 1]
    if unicodedata.category(first) not in _SKIP_LETTERS or _get_skip_letter_script(first) != "LATIN":
        return False
    end = index + 1
    while end < len(text):
        ch = text[end]
        cat = unicodedata.category(ch)
        if cat in ("Mn", "Mc") or (cat in _SKIP_LETTERS and _get_skip_letter_script(ch) == "LATIN"):
            end += 1
        else:
            break
    unit = text[index + 1:end]
    if unit in _SKIP_MICRO_UNITS:
        return True
    if unit in _SKIP_MICRO_DIGIT_UNITS:
        left = index - 1
        while left >= 0 and text[left] in " \t":
            left -= 1
        return left >= 0 and text[left].isascii() and text[left].isdigit()
    return False


def _skip_punct_in_context(text, index, expected_script, kinds, marks, *, is_opener=False):
    """Require CJK/Devanagari punctuation to stay bound to its own script (#3398).

    `kinds` holds the answers for characters before `index`. A joining mark
    directly after an accepted mark of its own script (！？, 。）, ।।) or a
    mark after digits/parens following one (1984、1985。, 。），) needs no
    letter of its own.
    """
    if is_opener:
        if index > 0 and text[index - 1] == "\uff08":
            return kinds[index - 1] == "plain"
        right = index + 1
        while right < len(text) and (
            text[right] in _SKIP_INLINE_SPACES
            or text[right] in "\n\r"
            or text[right] in _SKIP_PLAIN_PUNCTUATION
            or (text[right] in marks and text[right] != "\uff09")
            or unicodedata.category(text[right]) == "Nd"
        ):
            right += 1
        if right < len(text) and unicodedata.category(text[right]) in _SKIP_LETTERS:
            return _get_skip_letter_script(text[right]) == expected_script
        if right >= len(text) or text[right] != "\uff09":
            return False
        if not any(unicodedata.category(ch) == "Nd" for ch in text[index + 1:right]):
            return False
        left = index - 1
        while left >= 0 and (
            text[left] in _SKIP_INLINE_SPACES
            or text[left] in _SKIP_WORD_CONTINUATIONS
            or text[left] in marks
            or unicodedata.category(text[left]).startswith("M")
        ):
            left -= 1
        if (
            left >= 0
            and unicodedata.category(text[left]) in _SKIP_LETTERS
            and _get_skip_letter_script(text[left]) == expected_script
        ):
            return True
        if left < 0 or text[left] in "\n\r":
            after = right + 1
            while after < len(text) and text[after] in _SKIP_INLINE_SPACES:
                after += 1
            return (
                after < len(text)
                and unicodedata.category(text[after]) in _SKIP_LETTERS
                and _get_skip_letter_script(text[after]) == expected_script
            )
        return False
    if index + 1 < len(text):
        after = text[index + 1]
        if unicodedata.category(after) in _SKIP_LETTERS and _get_skip_letter_script(after) != expected_script:
            return False
    if text[index] == "\uff09" and index > 0 and text[index - 1] == "\uff09":
        return kinds[index - 1] == "plain"
    left = index - 1
    while left >= 0 and (
        text[left] in _SKIP_INLINE_SPACES
        or text[left] in _SKIP_WORD_CONTINUATIONS
        or text[left] in _SKIP_PLAIN_PUNCTUATION
        or text[left] in "\uff08\uff09"
        or unicodedata.category(text[left]) == "Nd"
        or unicodedata.category(text[left]).startswith("M")
    ):
        left -= 1
    if (
        left >= 0
        and text[left] in marks
        and text[left + 1] not in _SKIP_INLINE_SPACES
        and (
            text[index] in _SKIP_JOINING_MARKS
            or any(ch == "\uff09" or unicodedata.category(ch) == "Nd" for ch in text[left + 1:index])
        )
    ):
        return kinds[left] == "plain"
    if (
        left >= 0
        and unicodedata.category(text[left]) in _SKIP_LETTERS
        and _get_skip_letter_script(text[left]) == expected_script
    ):
        return True
    if (
        (left < 0 or text[left] in "\n\r")
        and text[index] == "\uff09"
        and any(text[i] == "\uff08" and kinds[i] == "plain" for i in range(left + 1, index))
        and index + 1 < len(text)
    ):
        after = index + 1
        while after < len(text) and text[after] in _SKIP_INLINE_SPACES:
            after += 1
        return (
            after < len(text)
            and unicodedata.category(text[after]) in _SKIP_LETTERS
            and _get_skip_letter_script(text[after]) == expected_script
        )
    return False


def _is_skip_cjk_one_as_dash(text, index):
    """Detect U+4E00 ('一' or spaced '一一') used as a delimiter dash (#3397)."""
    start_run = index
    while start_run > 0 and text[start_run - 1] == "\u4e00":
        start_run -= 1
    end_run = index
    while end_run + 1 < len(text) and text[end_run + 1] == "\u4e00":
        end_run += 1
    left = start_run - 1
    while left >= 0 and text[left] in _SKIP_INLINE_SPACES:
        left -= 1
    right = end_run + 1
    while right < len(text) and text[right] in _SKIP_INLINE_SPACES:
        right += 1
    if (left >= 0 and text[left] in _SKIP_ASCII_PUNCTUATION) or (
            right < len(text) and text[right] in _SKIP_ASCII_PUNCTUATION):
        return True
    prev_is_letter = start_run > 0 and unicodedata.category(text[start_run - 1]) in _SKIP_LETTERS
    next_is_letter = end_run + 1 < len(text) and (
        text[end_run + 1] == "\u3005" or unicodedata.category(text[end_run + 1]) in _SKIP_LETTERS)
    return not prev_is_letter and not next_is_letter


def _get_skip_char_kinds(text, *, composed=False, script_families=frozenset()):
    """Classify each character for Skip: "plain", "apostrophe" or None.

    A combining mark is plain only on a letter. In the composed form it must
    also belong to its letter's script. A generic mark's name starts with
    COMBINING, never a script, so one that NFKC could not fold into the
    letter stays None."""
    kinds = []
    base = None
    for index, char in enumerate(text):
        category = unicodedata.category(char)
        if category in ("Mn", "Mc"):
            same_script = base and unicodedata.name(char, "").split(" ")[0] == base
            kinds.append("plain" if base and (not composed or same_script) else None)
            continue
        name = unicodedata.name(char, "") if category in _SKIP_LETTERS else ""
        if char in _SKIP_APOSTROPHES:
            kind = "apostrophe"
        elif char in _SKIP_ORDINALS:
            kind = "plain" if not composed and _is_skip_ordinal_in_context(text, index) else None
        elif char == _SKIP_MICRO_SIGN:
            kind = "plain" if not composed and _is_skip_micro_in_context(text, index) else None
        elif char == "\u4e00":
            if composed:
                kind = "plain"
            elif index > 0 and text[index - 1] == "\u4e00":
                kind = kinds[-1]
            else:
                kind = None if _is_skip_cjk_one_as_dash(text, index) else "plain"
        elif ((category in _SKIP_LETTERS and not _is_excluded_skip_letter(char, category, name))
              or category == "Nd" or char in _SKIP_PLAIN_WHITESPACE or char in _SKIP_PLAIN_PUNCTUATION):
            kind = "plain"
        elif char in _SKIP_CJK_PUNCTUATION and "CJK" in script_families:
            kind = "plain" if _skip_punct_in_context(
                text, index, "CJK", kinds, _SKIP_CJK_PUNCTUATION, is_opener=(char == "\uff08")) else None
        elif char in _SKIP_DEVANAGARI_PUNCTUATION and "DEVANAGARI" in script_families:
            kind = "plain" if _skip_punct_in_context(
                text, index, "DEVANAGARI", kinds, _SKIP_DEVANAGARI_PUNCTUATION) else None
        elif char == _SKIP_IDEOGRAPHIC_SPACE:
            kind = "plain" if "CJK" in script_families else None
        elif char in _SKIP_WORD_CONTINUATIONS:
            kinds.append("plain" if base == _SKIP_WORD_CONTINUATIONS[char] else None)
            continue
        elif char == "-":
            # Only a hyphen inside a word: a letter (with any marks) before it
            # and a letter after it.
            after = text[index + 1:index + 2]
            kind = "plain" if base and after and unicodedata.category(after) in _SKIP_LETTERS else None
        else:
            kind = None
        if kind and category in _SKIP_LETTERS and char not in _SKIP_ORDINALS and char != _SKIP_MICRO_SIGN:
            base = name.split(" ")[0]
        else:
            base = None
        kinds.append(kind)
    return kinds


def _is_unmarked_skip_source(source):
    if not source.strip():
        return False
    script_families = _get_consistent_skip_scripts(unicodedata.normalize("NFC", source))
    if script_families is None:
        return False
    for composed, text in ((False, source), (True, unicodedata.normalize("NFKC", source))):
        # Classify every character before any word evidence. Even two
        # apparent contractions can delimit speech across words.
        kinds = _get_skip_char_kinds(text, composed=composed, script_families=script_families)
        if None in kinds or kinds.count("apostrophe") > 1:
            return False
        start = 0
        mark = None
        for index, char in enumerate(text + " "):
            if index < len(text) and kinds[index] == "apostrophe":
                mark = index - start
                continue
            if char.isalnum() or unicodedata.category(char).startswith("M"):
                continue
            if mark is not None:
                if not _is_skip_word_apostrophe(text[start:index], mark):
                    return False
                mark = None
            start = index + 1
    return True


def _get_skip_letter_script(char):
    """Return a letter's script family, or None for non-prose scripts (jamo, shorthand)."""
    if char in _SKIP_ORDINALS or char == _SKIP_MICRO_SIGN:
        return "LATIN"
    if char in _SKIP_WORD_CONTINUATIONS:
        return "CJK"
    name = unicodedata.name(char, "")
    if name.startswith(("HANGUL ", "HALFWIDTH HANGUL ")) and not name.startswith("HANGUL SYLLABLE "):
        return None
    if name.startswith("DUPLOYAN "):
        return None
    first_word = name.split(" ", 1)[0]
    if first_word in _SKIP_CJK_SCRIPTS:
        return "CJK"
    return first_word


def _get_consistent_skip_scripts(text):
    """Return validated script families for text, or None if script rules fail.

    A letter of another script drawn like a quote mark or a dash (a Runic
    twig, CJK "one" in Latin text) stands alone or sticks to a word of the
    text's own script, or is doubled like a dash. Every script family in the
    text must therefore appear in a run of two or more different letters, and
    a run must not mix script families. Japanese prose shares one CJK/kana
    family; Korean prose uses syllables (Hangul jamo refuse); Duployan
    shorthand refuses. Combining marks stay in their run but are not counted."""
    has_word = {}
    run = []
    for char in text + " ":
        category = unicodedata.category(char)
        if category in _SKIP_LETTERS or char in _SKIP_WORD_CONTINUATIONS:
            letter_script = _get_skip_letter_script(char)
            if letter_script is None:
                return None
            run.append((letter_script, char))
        elif run and not category.startswith("M"):
            scripts = {letter_script for letter_script, _ in run}
            if len(scripts) > 1:
                return None
            has_word[run[0][0]] = has_word.get(run[0][0], False) or len({char for _, char in run}) > 1
            run = []
    return frozenset(has_word) if all(has_word.values()) else None


def _has_consistent_skip_scripts(text):
    """Check that each letter run is one script family and each family has a word."""
    return _get_consistent_skip_scripts(text) is not None

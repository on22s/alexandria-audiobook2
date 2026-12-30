"""Optional whisper.cpp verification and edge trimming for designed persona clips.

Adapted from the idea in bohdan-natsevych/alexandria-audiobook (drama3, MIT,
Copyright (c) 2026 Finrandojin). It uses AA2's existing whisper.cpp runtime,
word timing decoder, speech comparison bounds, and tts.trim_edge_silence.
"""

import logging
import os
from pathlib import Path
import re
import time
import unicodedata
import uuid

from persona_validation import is_unspaced_char
from review_startup import get_safe_error
from speech_verification_compare import (MAX_CELLS, MAX_TEXT, SpeechComparisonUnavailable,
                                         get_comparison_tokens, get_speech_token_opcodes)
import whisper_cpp_runtime
import word_timing

_NO_WORD_SPLIT_CODES = frozenset({"zh", "ja", "yue", "auto"})
# NIKHAHIT and SARA AA, with the tone mark on either side of the NIKHAHIT.
_SPLIT_SARA_AM = re.compile("\u0e4d([\u0e48-\u0e4b]?)\u0e32")
_LOGGER = logging.getLogger("AlexandriaUI")

REF_MATCH_MIN = 0.8
REF_TAKES_MAX = 4
MAX_REF_TRANSCRIPT_CHARS = 2000
APP_ROOT = Path(__file__).resolve().parent.parent

_LANGUAGE_CODES = {
    "english": "en", "en": "en", "eng": "en",
    "chinese": "zh", "zh": "zh", "zho": "zh", "chi": "zh", "mandarin": "zh",
    "cantonese": "yue", "yue": "yue",
    "japanese": "ja", "ja": "ja", "jpn": "ja",
    "korean": "ko", "ko": "ko", "kor": "ko",
    "spanish": "es", "es": "es", "spa": "es",
    "french": "fr", "fr": "fr", "fra": "fr", "fre": "fr",
    "german": "de", "de": "de", "deu": "de", "ger": "de",
    "italian": "it", "it": "it", "ita": "it",
    "portuguese": "pt", "pt": "pt", "por": "pt",
    "russian": "ru", "ru": "ru", "rus": "ru",
    "polish": "pl", "pl": "pl", "pol": "pl",
    "dutch": "nl", "nl": "nl",
    "turkish": "tr", "tr": "tr", "tur": "tr",
    "arabic": "ar", "ar": "ar", "ara": "ar",
    "hebrew": "he", "he": "he", "heb": "he",
    "hindi": "hi", "hi": "hi", "hin": "hi",
    "vietnamese": "vi", "vi": "vi", "vie": "vi",
    "thai": "th", "th": "th", "tha": "th",
    "ukrainian": "uk", "uk": "uk", "ukr": "uk",
    "czech": "cs", "cs": "cs", "ces": "cs", "cze": "cs",
    "swedish": "sv", "sv": "sv", "swe": "sv",
    "danish": "da", "da": "da", "dan": "da",
    "finnish": "fi", "fi": "fi", "fin": "fi",
    "norwegian": "no", "no": "no", "nor": "no",
    "greek": "el", "el": "el", "ell": "el", "gre": "el",
    "hungarian": "hu", "hu": "hu", "hun": "hu",
    "romanian": "ro", "ro": "ro", "ron": "ro", "rum": "ro",
    "auto": "auto",
}


def get_reference_take_count(value=None):
    """Bound the optional number of generated reference takes."""
    raw = os.environ.get("ALEXANDRIA_PERSONA_REF_TAKES", "1") if value is None else value
    try:
        count = int(raw)
    except (TypeError, ValueError, OverflowError):
        return 1
    return max(1, min(count, REF_TAKES_MAX))


def _normalize_language(language):
    if not isinstance(language, str) or not language.strip():
        return "en", False
    cleaned = language.strip().lower().replace("_", "-")
    key = cleaned.split("-", 1)[0]
    code = _LANGUAGE_CODES.get(cleaned) or _LANGUAGE_CODES.get(key)
    if code is None:
        code = key if key.isascii() and key.isalpha() and 2 <= len(key) <= 3 else "auto"
    return code, code != "en"


def get_reference_runtime(root, language=None):
    """Return the matching installed whisper.cpp runtime and language code.

    The Editor's word timing looks in the app folder, so a separate data folder
    does not hide an installed runtime here either.
    """
    code, multilingual = _normalize_language(language)
    first = None
    for folder in dict.fromkeys((Path(root), APP_ROOT)):
        for many in ((True,) if multilingual else (False, True)):
            runtime = whisper_cpp_runtime.get_whisper_cpp_runtime(folder, multilingual=many)
            if runtime.get("available"):
                return runtime, code
            first = first or runtime
    return first, code


def trim_reference_clip(audio_path):
    """Trim edge silence in place via tts.trim_edge_silence; -> rewritten bool."""
    try:
        path = Path(audio_path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > word_timing.MAX_AUDIO_BYTES:
            return False
        with path.open("rb") as stream:
            header = stream.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return False
        import tts
        from pydub import AudioSegment
        with path.open("rb") as stream:
            segment = AudioSegment.from_file(stream, format="wav")
        trimmed = tts.trim_edge_silence(segment)
        if trimmed is segment or len(trimmed) == len(segment) or len(trimmed) <= 0:
            return False
        temp_path = path.with_name(f".{path.name}.trim-{uuid.uuid4().hex}")
        flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
        try:
            fd = os.open(temp_path, flags, 0o600)
            with os.fdopen(fd, "wb") as output:
                trimmed.export(output, format="wav")
                output.flush()
                os.fsync(output.fileno())
            if hasattr(os, "O_NOFOLLOW"):
                dest_fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                os.close(dest_fd)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
        return True
    except BaseException as error:
        if not isinstance(error, Exception):
            raise
        _LOGGER.warning("Failed to trim persona reference clip: %s", get_safe_error(error))
        return False


def _get_multilingual_asr_options(language_code):
    """Build whisper-cli options safely without forcing English or CJK word splits."""
    raw_options = list(word_timing.get_asr_options())
    options = []
    index = 0
    while index < len(raw_options):
        flag = raw_options[index]
        if flag == "--language":
            index += 2
            continue
        if language_code in _NO_WORD_SPLIT_CODES:
            if flag == "--max-len":
                index += 2
                continue
            if flag == "--split-on-word":
                index += 1
                continue
        options.append(flag)
        index += 1
    options.extend(["--language", language_code])
    return options


def _transcribe_multilingual(decoded, runtime, language_code, cancel_check, scratch):
    """Run the cached model with an explicit language code for non-English text."""
    import psutil
    minimum = max(2 * 1024**3, Path(runtime["model"]).stat().st_size * 4 + 512 * 1024**2)
    if psutil.virtual_memory().available < minimum:
        raise ValueError("Insufficient available system RAM for the cached word-timing model.")
    prefix = Path(scratch) / "asr"
    scratch.ensure_output_absent("asr.json")
    options = _get_multilingual_asr_options(language_code)
    command = [runtime["binary"], "--model", runtime["model"], "--file", str(decoded),
               "--output-file", str(prefix), *options]
    scratch.run(command, cancel_check)
    payload = word_timing.read_asr_payload(prefix.with_suffix(".json"))
    word_timing.get_asr_transcript(payload)
    return payload


def transcribe_reference_clip(audio_path, runtime, language_code="en", cancel_check=lambda: False):
    """Transcribe one bounded clip with AA2's existing CPU verifier path."""
    from cpu_asr_scratch import CPUASRScratch
    with CPUASRScratch() as scratch:
        snapshot, _audio = scratch.capture(audio_path, cancel_check)
        decoded, _duration = word_timing.decode_asr_audio(
            snapshot, cancel_check, scratch, command=scratch.run)
        if language_code == "en":
            payload = word_timing.transcribe_asr_audio(
                decoded, runtime, cancel_check, scratch, command=scratch.run)
        else:
            payload = _transcribe_multilingual(
                decoded, runtime, language_code, cancel_check, scratch)
        return word_timing.get_asr_transcript(payload)


def _get_spoken_tokens(text):
    """Words, or single characters where the script puts no spaces between words.

    Whisper punctuates Chinese and Japanese differently from the book, and
    --max-len 1 splits CJK with spaces, so a whole phrase token would score zero.
    NFC comes first so a kana and its separate voicing mark (U+3099) stay one character.
    NFC leaves the two spellings of Thai SARA AM apart, so the split one is joined here (#4368).
    """
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise SpeechComparisonUnavailable("text_limit")
    normalized = _SPLIT_SARA_AM.sub("\\1\u0e33", unicodedata.normalize("NFC", text))
    return get_comparison_tokens(
        "".join(f" {char} " if is_unspaced_char(char) else char for char in normalized))


def score_reference_transcript(expected_text, transcript):
    """Score one transcript against the expected reference text with bounded tokens."""
    wanted, heard = _get_spoken_tokens(expected_text), _get_spoken_tokens(transcript)
    if not wanted:
        raise SpeechComparisonUnavailable("empty_expected_speech")
    if (len(wanted) + 1) * (len(heard) + 1) > MAX_CELLS:
        raise SpeechComparisonUnavailable("comparison_limit")
    changes = list(get_speech_token_opcodes(wanted, heard))
    matched = sum(end - start for kind, start, end, _, _ in changes if kind == "equal")
    differences = sum(kind != "equal" for kind, *_ in changes)
    return {
        "score": round(2 * matched / (len(wanted) + len(heard)), 4),
        "expected_words": len(wanted),
        "observed_words": len(heard),
        "matched_words": matched,
        "comparison_status": "review" if differences else "no_transcript_difference",
        "differences": differences,
    }


def verify_reference_clip(audio_path, ref_text, root, language=None, cancel_check=lambda: False):
    """Verify a generated reference clip if whisper.cpp is installed and usable."""
    start = time.monotonic()
    report = {
        "version": 1,
        "status": "unavailable",
        "match_min": REF_MATCH_MIN,
        "notice": "ASR match is a review aid, not a pronunciation certificate.",
    }
    try:
        if not isinstance(ref_text, str) or not ref_text.strip():
            raise ValueError("empty reference text")
        runtime, language_code = get_reference_runtime(root, language)
        report["language"] = language_code
        if not runtime.get("available"):
            report["reason"] = "whisper.cpp runtime or model is unavailable"
        else:
            transcript = transcribe_reference_clip(
                audio_path, runtime, language_code, cancel_check)
            scored = score_reference_transcript(ref_text, transcript)
            report.update(scored)
            report["transcript"] = transcript[:MAX_REF_TRANSCRIPT_CHARS]
            report["transcript_truncated"] = len(transcript) > MAX_REF_TRANSCRIPT_CHARS
            report["status"] = "ok" if scored["score"] >= REF_MATCH_MIN else "review"
    except BaseException as error:
        if not isinstance(error, Exception):
            raise
        report["status"] = "unavailable"
        report["reason"] = get_safe_error(error)[:240]
    report["seconds"] = round(time.monotonic() - start, 3)
    return report


def trim_and_verify_reference_clip(audio_path, ref_text, root, language=None):
    """Trim edge silence, then verify the clip; never raises on clip errors."""
    trimmed = trim_reference_clip(audio_path)
    report = verify_reference_clip(audio_path, ref_text, root, language=language)
    report["trimmed"] = trimmed
    return report


def trim_and_select_best_reference_take(candidates, ref_text, root, language=None):
    """Trim and score candidate clips; -> (best_path, best_report, reports).

    The highest scored take wins. When no take can be scored, the first take and
    its unavailable report are returned so generation still has a usable clip.
    """
    paths = list(candidates)
    if not paths:
        raise ValueError("At least one reference clip take is required")
    reports = []
    best_path, best_report = None, None
    for path in paths:
        report = trim_and_verify_reference_clip(path, ref_text, root, language=language)
        reports.append(report)
        score = report.get("score")
        if not isinstance(score, (int, float)):
            continue
        if best_report is None or score > best_report["score"]:
            best_path, best_report = path, report
    if best_report is None:
        best_path, best_report = paths[0], reports[0]
    return best_path, best_report, reports

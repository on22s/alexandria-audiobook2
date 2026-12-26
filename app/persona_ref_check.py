"""Optional whisper.cpp verification and edge trimming for designed persona clips.

Adapted from the idea in bohdan-natsevych/alexandria-audiobook (drama3, MIT,
Copyright (c) 2026 Finrandojin). It uses AA2's existing whisper.cpp runtime,
word timing decoder, speech comparison bounds, and tts.trim_edge_silence.
"""

import os
from pathlib import Path
import time
import uuid

from review_startup import get_safe_error
from speech_verification_compare import get_speech_comparison
import whisper_cpp_runtime
import word_timing

REF_MATCH_MIN = 0.8
REF_TAKES_MAX = 4
MAX_REF_TRANSCRIPT_CHARS = 2000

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
    except (TypeError, ValueError):
        return 1
    return max(1, min(count, REF_TAKES_MAX))


def _normalize_language(language):
    if not isinstance(language, str) or not language.strip():
        return "en", False
    cleaned = language.strip().lower().replace("_", "-")
    key = cleaned.split("-", 1)[0]
    code = _LANGUAGE_CODES.get(cleaned) or _LANGUAGE_CODES.get(key)
    if code is None:
        code = key if key.isalpha() and 2 <= len(key) <= 3 else "auto"
    return code, code != "en"


def get_reference_runtime(root, language=None):
    """Return the matching installed whisper.cpp runtime and language code."""
    code, multilingual = _normalize_language(language)
    runtime = whisper_cpp_runtime.get_whisper_cpp_runtime(root, multilingual=multilingual)
    if not runtime.get("available") and not multilingual:
        alternate = whisper_cpp_runtime.get_whisper_cpp_runtime(root, multilingual=True)
        if alternate.get("available"):
            runtime = alternate
    return runtime, code


def trim_reference_clip(audio_path):
    """Trim edge silence in place via tts.trim_edge_silence; -> rewritten bool."""
    try:
        path = Path(audio_path)
        if not path.is_file() or path.stat().st_size > word_timing.MAX_AUDIO_BYTES:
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
        try:
            with temp_path.open("wb") as output:
                trimmed.export(output, format="wav")
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
        return True
    except BaseException as error:
        if not isinstance(error, Exception):
            raise
        return False


def _transcribe_multilingual(decoded, runtime, language_code, cancel_check, scratch):
    """Run the cached model with an explicit language code for non-English text."""
    import psutil
    minimum = max(2 * 1024**3, Path(runtime["model"]).stat().st_size * 4 + 512 * 1024**2)
    if psutil.virtual_memory().available < minimum:
        raise ValueError("Insufficient available system RAM for the cached word-timing model.")
    prefix = Path(scratch) / "asr"
    scratch.ensure_output_absent("asr.json")
    options = list(word_timing.get_asr_options())
    if "--language" in options:
        options[options.index("--language") + 1] = language_code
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


def score_reference_transcript(expected_text, transcript):
    """Score one transcript against the expected reference text with bounded tokens."""
    comparison = get_speech_comparison(expected_text, transcript)
    total = comparison["expected_words"] + comparison["observed_words"]
    score = round(2 * comparison["matched_words"] / total, 4) if total else 0.0
    return {
        "score": score,
        "expected_words": comparison["expected_words"],
        "observed_words": comparison["observed_words"],
        "matched_words": comparison["matched_words"],
        "comparison_status": comparison["status"],
        "differences": len(comparison["differences"]),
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

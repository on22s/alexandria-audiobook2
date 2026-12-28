"""Speech-to-text, Whisper subprocess watchdog, and diarization for alexandria_preparer_rocm_compatible."""

from collections import deque
from concurrent.futures import CancelledError
import contextlib
import hashlib
import inspect
import json
import math
from numbers import Real
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
import soundfile as sf

import zanoba_preparer_runtime

from preparer_speaker_packages import get_missing_speaker_packages
from subprocess_ownership import start_owned_subprocess, stop_owned_subprocess
from whisper_cpp_runtime import get_coalesced_whisper_cpp_segments, get_whisper_cpp_runtime

logger = zanoba_preparer_runtime.logger

WHISPERX_REPORT_SECONDS = 60

# asyncio.CancelledError, KeyboardInterrupt and SystemExit already bypass except Exception.
_TRANSCRIPTION_INTERRUPTS = (CancelledError, InterruptedError)


@contextlib.contextmanager
def report_whisperx_steps(step):
    """Log a line a minute while WhisperX works, but only after its model has finished a piece of the audio.

    WhisperX is silent while it looks for speech. Its alignment prints every percentage before it starts to work, and
    then nothing. Both take hours for a long book, and the batch stops a silent worker (#3944).
    """
    started = last = time.monotonic()

    def report(*_):
        nonlocal last
        now = time.monotonic()
        if now - last >= WHISPERX_REPORT_SECONDS:
            last = now
            logger.info(f"  ↳ {step}: still working after {zanoba_preparer_runtime.format_duration(now - started)}")

    with zanoba_preparer_runtime._lazy_import_torch().nn.modules.module.register_module_forward_hook(report):
        yield


def get_whisperx_progress_option(function):
    """Without this option, a long book prints nothing for hours. A few old copies of WhisperX do not have it."""
    return {"print_progress": True} if "print_progress" in inspect.signature(function).parameters else {}


def transcribe_with_whisperx_cpu(audio_16k: np.ndarray, language: str = "en") -> tuple:
    """Transcribe using WhisperX on CPU (stable, no GPU conflicts)."""
    if not zanoba_preparer_runtime.WHISPERX_AVAILABLE:
        raise ImportError("WhisperX not available")

    # Force CPU to avoid CUDA/ROCm driver conflicts
    device = "cpu"
    compute_type = "int8"

    logger.info(f"Starting WhisperX transcription on CPU (stable mode)...")

    try:
        logger.debug(f"Loading WhisperX base model (device={device}, compute_type={compute_type})...")
        model = zanoba_preparer_runtime.whisperx_asr.load_model("base", device, compute_type=compute_type)
        logger.info("✓ WhisperX model loaded")

        logger.info("Transcribing audio (this may take a while on CPU)...")
        with report_whisperx_steps("Transcription"):
            result = model.transcribe(audio_16k, batch_size=1, language=language,
                                      **get_whisperx_progress_option(model.transcribe))
        detected_lang = result.get("language", language)
        logger.info(f"✓ Transcription complete, detected language: {detected_lang}")

        del model
        zanoba_preparer_runtime.clear_vram()

        logger.debug(f"Loading alignment model for language: {detected_lang}...")
        model_a, metadata_a = zanoba_preparer_runtime.whisperx_alignment.load_align_model(
            language_code=detected_lang,
            device=device
        )
        logger.info("✓ Alignment model loaded")

        logger.debug("Running word-level alignment...")
        with report_whisperx_steps("Alignment"):
            aligned = zanoba_preparer_runtime.whisperx_alignment.align(
                result["segments"],
                model_a,
                metadata_a,
                audio_16k,
                device,
                return_char_alignments=False
            )
        logger.info("✓ Word-level alignment complete")

        del model_a
        zanoba_preparer_runtime.clear_vram()

        # Extract word segments
        word_segments = []
        for segment in aligned["segments"]:
            if "words" in segment:
                for word_info in segment["words"]:
                    if "start" in word_info and "end" in word_info:
                        word_segments.append({
                            "word": word_info["word"].strip(),
                            "start": word_info["start"],
                            "end": word_info["end"],
                            "confidence": word_info.get("score", 1.0)
                        })

        logger.info(f"✓ WhisperX complete: {len(word_segments)} words extracted")
        return word_segments, detected_lang

    except Exception as e:
        logger.error(f"WhisperX transcription failed: {e}")
        logger.debug(traceback.format_exc())
        raise

def is_english_language(language: str) -> bool:
    """Use the existing English-only provider's accepted language codes."""
    return language.lower().split("-", 1)[0] == "en"


def _is_wav2vec2_available(language: str) -> bool:
    """A broken optional pipeline must not prevent another provider from running."""
    if not is_english_language(language):
        return False
    try:
        if zanoba_preparer_runtime._is_transformers_whisper_available():
            return True
    except Exception as exc:
        # Native dependencies can fail during import even when Transformers is installed.
        if isinstance(exc, _TRANSCRIPTION_INTERRUPTS):
            raise
        cause = f"{type(exc).__name__}: {exc}"
        logger.debug("Transformers pipeline import failed", exc_info=True)
    else:
        # An explicit availability override can skip the probe. Never import it just for a warning.
        probe = sys.modules.get("_preparer_transformers_probe")
        cause = getattr(probe, "PIPELINE_IMPORT_ERROR", None)
    if cause:
        logger.warning("Skipping Wav2Vec2. Transformers pipeline failed to load (%s).", cause)
    else:
        logger.warning("Skipping Wav2Vec2. The Transformers pipeline is unavailable.")
    return False


# Language codes from whisper.cpp's g_lang at the revision in whisper_assets.json.
# Preflight must validate even unknown codes without importing the Transformers tokenizer.
_WHISPER_LANGUAGES = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "as": "Assamese", "az": "Azerbaijani",
    "ba": "Bashkir", "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "bo": "Tibetan",
    "br": "Breton", "bs": "Bosnian", "ca": "Catalan", "cs": "Czech", "cy": "Welsh",
    "da": "Danish", "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "et": "Estonian", "eu": "Basque", "fa": "Persian", "fi": "Finnish", "fo": "Faroese",
    "fr": "French", "gl": "Galician", "gu": "Gujarati", "ha": "Hausa", "haw": "Hawaiian",
    "he": "Hebrew", "hi": "Hindi", "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian",
    "hy": "Armenian", "id": "Indonesian", "is": "Icelandic", "it": "Italian", "ja": "Japanese",
    "jw": "Javanese", "ka": "Georgian", "kk": "Kazakh", "km": "Khmer", "kn": "Kannada",
    "ko": "Korean", "la": "Latin", "lb": "Luxembourgish", "ln": "Lingala", "lo": "Lao",
    "lt": "Lithuanian", "lv": "Latvian", "mg": "Malagasy", "mi": "Maori", "mk": "Macedonian",
    "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "mt": "Maltese",
    "my": "Myanmar", "ne": "Nepali", "nl": "Dutch", "nn": "Nynorsk", "no": "Norwegian",
    "oc": "Occitan", "pa": "Punjabi", "pl": "Polish", "ps": "Pashto", "pt": "Portuguese",
    "ro": "Romanian", "ru": "Russian", "sa": "Sanskrit", "sd": "Sindhi", "si": "Sinhala",
    "sk": "Slovak", "sl": "Slovenian", "sn": "Shona", "so": "Somali", "sq": "Albanian",
    "sr": "Serbian", "su": "Sundanese", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil",
    "te": "Telugu", "tg": "Tajik", "th": "Thai", "tk": "Turkmen", "tl": "Tagalog",
    "tr": "Turkish", "tt": "Tatar", "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek",
    "vi": "Vietnamese", "yi": "Yiddish", "yo": "Yoruba", "yue": "Cantonese", "zh": "Chinese",
}


def _get_multilingual_runtime(language):
    """Only a large-v3 model (51866 tokens) knows Cantonese. An older one reads its number as "translate"."""
    cantonese = language.lower().split("-", 1)[0] == "yue"
    return get_whisper_cpp_runtime(zanoba_preparer_runtime.script_dir, multilingual=True, least_tokens=51866 if cantonese else 51865)


def get_whisper_cpp_model(language):
    """Return the installed whisper.cpp model that knows this language, or None."""
    if is_english_language(language):
        return zanoba_preparer_runtime.WHISPER_CPP_MODEL if zanoba_preparer_runtime.WHISPER_CPP_AVAILABLE else None
    runtime = _get_multilingual_runtime(language)
    return runtime['model'] if runtime['available'] else None


def get_missing_speech_model_message(language, *, wav2vec2_available: bool | None = None):
    """Say why no installed speech model can do this language and what the user can do, or return None."""
    if zanoba_preparer_runtime.WHISPERX_AVAILABLE:
        return None
    install = ('stop Alexandria and click Reinstall in Pinokio. Without Pinokio, follow "Other languages" in '
               'docs/guides/PREPARER_GUIDE.md.')
    if is_english_language(language):
        if zanoba_preparer_runtime.WHISPER_CPP_AVAILABLE:
            return None
        # After a failed transcription, reuse the selector's result instead of retrying a broken import.
        if wav2vec2_available is None:
            wav2vec2_available = _is_wav2vec2_available(language)
        if wav2vec2_available:
            return None
        return f"No speech model is installed, so nothing can transcribe the audio.\nTo install one, {install}"
    code = language.lower().split("-", 1)[0]
    if code not in _WHISPER_LANGUAGES:
        return (f"The speech models do not know the language code '{language}'.\n"
                "Use a code such as en, zh, fr, de, ja or es after --lang.")
    runtime = _get_multilingual_runtime(language)
    if runtime['available']:
        return None
    name = f"{_WHISPER_LANGUAGES[code]} ({code})"
    if runtime['model']:
        return (f"Only whisper.cpp can transcribe {name}, and this program is not installed.\n"
                f"To install it, {install}")
    with open(os.path.join(zanoba_preparer_runtime.script_dir, "whisper_assets.json"), encoding="utf-8") as f:
        assets = json.load(f)
    file, about = (("ggml-large-v3-turbo-q5_0.bin", "that also knows Cantonese (574 MB)") if code == "yue"
                   else ("ggml-small.bin", "for about 100 languages (488 MB)"))
    url = f"https://huggingface.co/{assets['model_repo']}/resolve/{assets['model_revision']}/{file}"
    folder = os.path.join(zanoba_preparer_runtime.script_dir, "models", "whisper.cpp")
    lines = [f"The installed speech models do not know this language, so they cannot transcribe {name}."
             if code == "yue" else f"The installed speech models know only English, so they cannot transcribe {name}.",
             f"What works: {file}, a whisper.cpp model {about}."]
    if not os.path.isfile(runtime['binary']):
        lines.append(f"The program whisper.cpp is missing too. First {install}")
    lines += [f"1. Download {url}",
              f"2. Put the file into the folder {folder}",
              "3. Start again. The Preparer finds the model by itself.",
              "Or do steps 1 and 2 with this command:",
              f'{"curl.exe" if sys.platform == "win32" else "curl"} -fL --create-dirs '
              f'-o "{os.path.join(folder, file)}" {url}']
    if os.environ.get("ALEXANDRIA_WHISPER_CPP_MODEL"):
        lines.append("Also remove the setting ALEXANDRIA_WHISPER_CPP_MODEL: it names another model.")
    return "\n".join(lines)


ASR_CHUNK_SECONDS = 30
ASR_OVERLAP_SECONDS = 3


def get_asr_sample_count(total_samples, sample_rate, limit):
    """Bound every ASR/diarization backend to the requested chunk prefix."""
    if limit is None:
        return total_samples
    if type(limit) is not int or limit <= 0:
        raise ValueError("ASR limit must be a positive integer")
    seconds = ASR_CHUNK_SECONDS + (limit - 1) * (ASR_CHUNK_SECONDS - ASR_OVERLAP_SECONDS)
    return min(total_samples, seconds * sample_rate)


def get_ctc_frame_confidence(logits, torch_module):
    """Return peak frame probabilities without a full-chunk probability tensor."""
    peaks = [
        torch_module.max(torch_module.nn.functional.softmax(block, dim=-1), dim=-1).values
        for block in logits.split(256, dim=1)
    ]
    return torch_module.cat(peaks, dim=1)


def transcribe_with_wav2vec2(audio_16k: np.ndarray, language: str = "en", limit: int = None) -> tuple:
    """Use Wav2Vec2 for continuous context-aware transcription with CTC word alignment."""
    audio_16k = audio_16k[:get_asr_sample_count(len(audio_16k), 16000, limit)]
    if not is_english_language(language):
        raise ValueError(
            "Wav2Vec2 large-960h only supports English; "
            "falling back instead of silently using the wrong model")
    if not _is_wav2vec2_available(language):
        raise ImportError("Transformers not available")

    logger.info("▶ Initializing Wav2Vec2 ASR (CTC-aligned word timestamps)...")
    logger.info(f"  ├─ Model: facebook/wav2vec2-large-960h")
    logger.info(f"  └─ Language: {language}")

    try:
        from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
        import torch as torch_module

        logger.debug("Loading Wav2Vec2 processor and model...")
        # Resolved (not assumed) and logged after the fact - this used to
        # unconditionally claim "Device: GPU" and "loaded to GPU" above even
        # when torch.cuda.is_available() was False and it silently fell back
        # to CPU, which is exactly the kind of silent fallback that's
        # supposed to be loud (see resolve_cuda_device).
        device_str = zanoba_preparer_runtime.resolve_cuda_device(torch_module)

        # revision pinned to a 40-hex SHA constant.
        processor = Wav2Vec2Processor.from_pretrained(  # nosec B615
            "facebook/wav2vec2-large-960h", revision=zanoba_preparer_runtime.WAV2VEC2_MODEL_REVISION)
        # revision pinned to a 40-hex SHA constant.
        model = Wav2Vec2ForCTC.from_pretrained(  # nosec B615
            "facebook/wav2vec2-large-960h", revision=zanoba_preparer_runtime.WAV2VEC2_MODEL_REVISION)
        model = model.to(device_str)
        model.eval()

        logger.info(f"✓ Wav2Vec2 model loaded to {device_str.upper()}")
        zanoba_preparer_runtime.log_gpu_stats("after model load")

        # Frame rate: for wav2vec2-large-960h, CNN downsamples 16kHz audio by 320 → 50 frames/sec
        inputs_to_logits_ratio = getattr(model.config, "inputs_to_logits_ratio", 320)
        time_per_frame = inputs_to_logits_ratio / 16000.0  # seconds per logit frame (~0.02s)

        chunk_length_secs = ASR_CHUNK_SECONDS
        chunk_length = chunk_length_secs * 16000
        overlap_secs = ASR_OVERLAP_SECONDS
        overlap = overlap_secs * 16000
        stride = chunk_length - overlap

        # Compute chunk start positions, ensuring last chunk reaches audio end
        chunk_starts = list(range(0, max(1, len(audio_16k) - chunk_length + 1), stride))
        # Append final chunk for any remaining audio
        if not chunk_starts or chunk_starts[-1] + chunk_length < len(audio_16k):
            tail_start = max(0, len(audio_16k) - chunk_length)
            if not chunk_starts or tail_start > chunk_starts[-1]:
                chunk_starts.append(tail_start)
        num_chunks = len(chunk_starts)

        logger.info(f"  ├─ Context window: {chunk_length_secs}s")
        logger.info(f"  ├─ Overlap: {overlap_secs}s ({1.0/time_per_frame:.0f} Hz frame rate)")
        logger.info(f"  ├─ Word timestamps: CTC frame alignment (true per-word timing)")
        logger.info(f"  └─ Processing {num_chunks} chunks...")
        zanoba_preparer_runtime.log_gpu_stats("before chunk processing")

        word_segments = []
        chunk_times = deque(maxlen=10)  # rolling avg for ETA

        for chunk_idx, sample_start in enumerate(chunk_starts):
            if limit is not None and chunk_idx >= limit:
                logger.info(f"Limit of {limit} chunks reached for transcription.")
                break
            chunk_t0 = time.monotonic()
            chunk_end = min(sample_start + chunk_length, len(audio_16k))
            chunk = audio_16k[sample_start:chunk_end]
            chunk_offset_secs = sample_start / 16000.0
            chunk_end_secs = chunk_end / 16000.0

            with torch_module.no_grad():
                inputs = processor(chunk, sampling_rate=16000, return_tensors="pt", padding=True)
                inputs = {k: v.to(device_str) for k, v in inputs.items()}
                logits = model(**inputs).logits
                predicted_ids = torch_module.argmax(logits, dim=-1)
                
                # Get probabilities and confidence scores
                confidence = get_ctc_frame_confidence(logits, torch_module).squeeze(0).cpu().numpy()

            # CTC decode with word-level frame offsets
            decoded = processor.batch_decode(predicted_ids, output_word_offsets=True)
            word_offsets = decoded.word_offsets[0] if decoded.word_offsets else []

            # Partition each actual overlap at its midpoint. The tail window
            # may start less than a stride after its predecessor.
            is_first = (chunk_idx == 0)
            is_last = (chunk_idx == num_chunks - 1)
            previous_end = (chunk_starts[chunk_idx - 1] + chunk_length) / 16000.0
            next_start = chunk_starts[chunk_idx + 1] / 16000.0 if not is_last else chunk_end_secs
            owned_start = chunk_offset_secs if is_first else (previous_end + chunk_offset_secs) / 2.0
            owned_end = chunk_end_secs if is_last else (chunk_end_secs + next_start) / 2.0

            for wo in word_offsets:
                word_start = chunk_offset_secs + wo["start_offset"] * time_per_frame
                word_end = chunk_offset_secs + wo["end_offset"] * time_per_frame
                # Use word center to decide ownership (avoids splitting across chunks)
                word_center = (word_start + word_end) / 2.0
                if owned_start <= word_center < owned_end:
                    # Calculate average confidence for the word
                    start_frame = wo["start_offset"]
                    end_frame = wo["end_offset"]
                    word_confidence = np.mean(confidence[start_frame:end_frame]) if end_frame > start_frame else confidence[start_frame]
                    
                    word_segments.append({
                        "word": wo["word"].strip(),
                        "start": word_start,
                        "end": word_end,
                        "confidence": float(word_confidence)
                    })

            chunk_times.append(time.monotonic() - chunk_t0)

            if (chunk_idx + 1) % 50 == 0 or chunk_idx == num_chunks - 1:
                avg_chunk_s = sum(chunk_times) / len(chunk_times)
                remaining = (num_chunks - chunk_idx - 1) * avg_chunk_s
                logger.info(f"  ↳ Chunk {chunk_idx + 1}/{num_chunks} | avg {avg_chunk_s:.2f}s/chunk | ETA {zanoba_preparer_runtime.format_duration(remaining)}")
                zanoba_preparer_runtime.log_gpu_stats(f"chunk {chunk_idx + 1}/{num_chunks}")

        del processor, model
        zanoba_preparer_runtime.clear_vram()

        logger.info(f"✓ Wav2Vec2 complete: {len(word_segments)} words extracted with CTC-aligned timestamps")
        if word_segments:
            logger.debug(f"  First word: '{word_segments[0]['word']}' @ {word_segments[0]['start']:.3f}-{word_segments[0]['end']:.3f}s")
            logger.debug(f"  Last word:  '{word_segments[-1]['word']}' @ {word_segments[-1]['start']:.3f}-{word_segments[-1]['end']:.3f}s")
        return word_segments, language

    except Exception as e:
        logger.error(f"Wav2Vec2 transcription failed: {e}")
        logger.debug(traceback.format_exc())
        raise



# Stop whisper.cpp only after this long without live progress/output.
# A slow CPU transcription that keeps printing advancing output has no wall-clock cap (#4013).
WHISPER_CPP_SILENCE_LIMIT_SECONDS = 3600
WHISPER_CPP_WATCHDOG_INTERVAL_SECONDS = 60
_WHISPER_CPP_STDERR_TAIL_CHARS = 16384
_WHISPER_CPP_TIMESTAMP_RE = re.compile(
    r"\[[\d:.]+ --> (\d+):(\d+):(\d+)(?:\.(\d+))?"
)


def _join_thread_interruptible(thread):
    """Wait for a reader thread while keeping Ctrl+C responsive on POSIX and Windows."""
    while thread.is_alive():
        thread.join(0.2)


def _record_distinct_text_activity(text, recent, on_activity):
    """Count non-blank output as progress only when not repeating recent lines."""
    normalized = text.strip()
    if on_activity is None or not normalized:
        return
    digest = hashlib.sha256(normalized.encode("utf-8", errors="replace")).digest()
    if digest not in recent:
        recent.append(digest)
        on_activity()


def _collect_whisper_cpp_stderr(stream, tail_chunks, on_activity=None):
    """Drain stderr concurrently so its pipe cannot deadlock, keeping a bounded tail."""
    buffered = 0
    recent_activity = deque(maxlen=16)
    while True:
        chunk = stream.readline(4096)
        if not chunk:
            break
        _record_distinct_text_activity(chunk, recent_activity, on_activity)
        tail_chunks.append(chunk)
        buffered += len(chunk)
        while len(tail_chunks) > 1 and buffered - len(tail_chunks[0]) >= _WHISPER_CPP_STDERR_TAIL_CHARS:
            buffered -= len(tail_chunks.popleft())


def log_whisper_cpp_progress(lines, audio_duration, last_lines, on_activity=None):
    """Log how far whisper.cpp is, once for every ten minutes of audio. Keep its last lines for an error message."""
    logged = 0
    max_end_ms = -1
    recent_non_timestamp = deque(maxlen=16)
    for line in lines:
        last_lines.append(line)
        end = _WHISPER_CPP_TIMESTAMP_RE.match(line.lstrip())
        if end is None:
            _record_distinct_text_activity(line, recent_non_timestamp, on_activity)
            continue
        hours, minutes, seconds, frac = end.groups()
        done = int(hours) * 3600 + int(minutes) * 60 + int(seconds)
        frac_ms = int((frac or "0")[:3].ljust(3, "0"))
        end_ms = done * 1000 + frac_ms
        if end_ms > max_end_ms:
            max_end_ms = end_ms
            if on_activity is not None:
                on_activity()
        if done >= logged + 600:
            logged = done
            logger.info(f"  ↳ Progress: {zanoba_preparer_runtime.format_duration(done)} of {zanoba_preparer_runtime.format_duration(audio_duration)} transcribed")


def transcribe_with_whisper_cpp(audio_16k: np.ndarray,
                                language: str = "en") -> tuple:
    """Transcribe with the persistent whisper.cpp installation."""
    model = get_whisper_cpp_model(language)
    if not model and not is_english_language(language):
        raise ValueError(
            "The installed whisper.cpp model only supports English; "
            "falling back instead of silently using the wrong model")
    if not model:
        raise ImportError("whisper.cpp binary or model is unavailable")

    audio_duration = len(audio_16k) / 16000.0
    logger.info("▶ Initializing whisper.cpp...")
    logger.info(f"  ├─ Audio: {audio_duration:.1f}s")
    logger.info(f"  ├─ Model: {model}")
    logger.info(f"  └─ Language: {language}")

    with tempfile.TemporaryDirectory(
            prefix="alexandria_whisper_cpp_") as temp_dir:
        audio_path = os.path.join(temp_dir, "audio.wav")
        output_prefix = os.path.join(temp_dir, "transcript")
        output_path = output_prefix + ".json"
        sf.write(audio_path, audio_16k, samplerate=16000)
        command = [
            zanoba_preparer_runtime.WHISPER_CPP_BIN,
            "--model", model,
            "--file", audio_path,
            # whisper-cli refuses a region: "en-US" is an unknown language for it.
            "--language", language.lower().split("-", 1)[0],
            "--max-len", "1",
            "--split-on-word",
            "--output-json-full",
            "--output-file", output_prefix,
            "--no-prints",
        ]
        started = time.monotonic()
        # Watch for live progress/output instead of enforcing a fixed wall-clock cap (#4013).
        last_lines = deque(maxlen=20)
        stderr_chunks = deque()
        activity_lock = threading.Lock()
        activity_count = [0]

        def _record_activity():
            with activity_lock:
                activity_count[0] += 1

        process = None
        stdout_reader = None
        stderr_reader = None
        watchdog = None
        watchdog_stop = threading.Event()
        timed_out = threading.Event()
        stop_lock = threading.Lock()
        stopped = [False]
        silence_limit = WHISPER_CPP_SILENCE_LIMIT_SECONDS
        watchdog_interval = WHISPER_CPP_WATCHDOG_INTERVAL_SECONDS

        def stop_worker(timeout=1, interrupt=False):
            with stop_lock:
                if process is None or stopped[0]:
                    return
                stopped[0] = True
                stop_owned_subprocess(
                    process, timeout=timeout, interrupt=interrupt,
                    force_after_grace=True,
                )

        def _watchdog():
            seen = 0
            silent_ticks = 0
            while not watchdog_stop.wait(watchdog_interval):
                with activity_lock:
                    current = activity_count[0]
                if current != seen:
                    seen = current
                    silent_ticks = 0
                    continue
                silent_ticks += 1
                if silent_ticks * watchdog_interval >= silence_limit:
                    with stop_lock:
                        if watchdog_stop.is_set() or stopped[0]:
                            return
                        if process is None:
                            return
                        readers_done = (
                            (stdout_reader is None or not stdout_reader.is_alive())
                            and (stderr_reader is None or not stderr_reader.is_alive())
                        )
                        if readers_done:
                            if process.poll() is not None:
                                return
                            try:
                                process.wait(timeout=0.1)
                            except subprocess.TimeoutExpired:
                                pass
                            if process.poll() is not None:
                                return
                        timed_out.set()
                        stopped[0] = True
                        stop_owned_subprocess(
                            process, timeout=1, force_after_grace=True,
                        )
                    return

        try:
            process = start_owned_subprocess(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                start_new_session=(os.name == "posix"),
                creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0),
                termination_grace=1,
            )
            if os.name == "posix":
                process._alexandria_pgid = process.pid

            watchdog = threading.Thread(target=_watchdog, daemon=True)
            watchdog.start()

            if process.stdout is not None:
                stdout_reader = threading.Thread(
                    target=log_whisper_cpp_progress,
                    args=(process.stdout, audio_duration, last_lines, _record_activity),
                    daemon=True,
                )
                stdout_reader.start()
            if process.stderr is not None:
                stderr_reader = threading.Thread(
                    target=_collect_whisper_cpp_stderr,
                    args=(process.stderr, stderr_chunks, _record_activity),
                    daemon=True,
                )
                stderr_reader.start()

            if stdout_reader is not None:
                _join_thread_interruptible(stdout_reader)
            if stderr_reader is not None:
                _join_thread_interruptible(stderr_reader)
            while process.poll() is None:
                try:
                    process.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    pass
            returncode = process.wait()
            with stop_lock:
                watchdog_stop.set()
        except KeyboardInterrupt:
            stop_worker(timeout=1, interrupt=True)
            raise
        except BaseException:
            stop_worker(timeout=1)
            raise
        finally:
            with stop_lock:
                watchdog_stop.set()
            if process is not None:
                try:
                    if (
                        process.poll() is None
                        or (stdout_reader is not None and stdout_reader.is_alive())
                        or (stderr_reader is not None and stderr_reader.is_alive())
                    ):
                        stop_worker(timeout=1)
                finally:
                    if watchdog is not None and watchdog.is_alive():
                        watchdog.join()
                    if stdout_reader is not None and stdout_reader.is_alive():
                        stdout_reader.join()
                    if stderr_reader is not None and stderr_reader.is_alive():
                        stderr_reader.join()
                    control = getattr(process, "_alexandria_control", None)
                    if control is not None:
                        control.close()
                    for stream in (process.stdout, process.stderr):
                        if stream is not None:
                            try:
                                stream.close()
                            except OSError:
                                pass

        stderr_text = "".join(stderr_chunks)
        if timed_out.is_set():
            raise subprocess.TimeoutExpired(
                command, silence_limit,
                output="".join(last_lines),
                stderr=stderr_text,
            )
        elapsed = time.monotonic() - started
        if returncode:
            detail = (stderr_text.strip() or "".join(last_lines).strip())[-2000:]
            raise RuntimeError(
                f"whisper.cpp exited with code {returncode}: {detail}")
        if not os.path.isfile(output_path):
            raise FileNotFoundError(
                "whisper.cpp completed without writing its JSON output")

        with open(output_path, "r", encoding="utf-8") as output_file:
            payload = json.load(output_file)
        word_segments = get_coalesced_whisper_cpp_segments(
            payload.get("transcription"))
        detected_lang = (
            payload.get("result", {}).get("language") or language)
        logger.info(
            f"✓ whisper.cpp complete: {len(word_segments)} timed entries "
            f"in {elapsed:.1f}s ({audio_duration / max(elapsed, 1e-9):.1f}x realtime)")
        return word_segments, detected_lang


DIARIZATION_MODEL_ID = "pyannote/speaker-diarization-community-1"


def _load_diarization_pipeline(hf_token: str, device: str):
    """Load the pyannote diarization pipeline once, or return None with the
    reason logged. Shared by the full diarization pass and the sampled
    speaker-detection pre-check so the model is only loaded once per run."""
    try:
        from pyannote.audio import Pipeline
        import torch as torch_module
    except ImportError as error:
        raise RuntimeError(f"pyannote.audio does not load: {error}") from error

    if not hf_token:
        logger.warning("No Hugging Face token provided. Diarization requires a token for model access.")
        logger.warning("Pass --hf-token or set HF_TOKEN environment variable.")
        return None

    logger.info(f"▶ Initializing pyannote.audio diarization (device={device})...")
    # revision pinned via app/model_revisions.json.
    pipeline = Pipeline.from_pretrained(  # nosec B615
        DIARIZATION_MODEL_ID, revision=zanoba_preparer_runtime.DIARIZATION_MODEL_REVISION, token=hf_token
    )
    if pipeline is None:
        raise ValueError("Failed to load pyannote pipeline. Check your token and model permissions.")

    pipeline.to(torch_module.device(device))
    return pipeline


def get_missing_speaker_packages_message():
    """Say what this Python lacks for speaker detection and what the user can do, or return None."""
    missing = get_missing_speaker_packages()
    if not missing:
        return None
    if missing == ["intervaltree"]:
        return ("Speaker detection needs the package intervaltree too. "
                f"Install intervaltree==3.2.1 in this Python, then start again: {sys.executable}")
    return (f"Speaker detection needs {' and '.join(missing)}. Not installed in this Python: {sys.executable}\n"
            "On Linux with an AMD card, click Update in Pinokio. Then the page uses the Python in preparer_env, "
            "which has all packages. In a terminal, use that Python too.\n"
            "On other computers, the installer cannot add the packages yet. "
            "Start again without --diarize and --auto-detect-speakers.")


def get_speaker_diarization(output, prefer_exclusive: bool = False):
    """Return the Annotation carried by a pyannote Community-1 result."""
    if prefer_exclusive:
        exclusive = getattr(output, "exclusive_speaker_diarization", None)
        if exclusive is not None:
            return exclusive
    diarization = getattr(output, "speaker_diarization", None)
    if diarization is None:
        raise ValueError("Community-1 returned no speaker diarization.")
    return diarization


def get_diarization_audio_input(audio_path: str) -> dict:
    """Decode audio without TorchCodec and return a file-backed waveform.

    PyPI's TorchCodec wheels link CUDA libraries and cannot load with a ROCm
    torch build. SoundFile is already part of the preparer runtime and avoids
    that backend mismatch while preserving all channels.
    """
    import torch as torch_module

    with sf.SoundFile(audio_path) as audio:
        sample_rate = audio.samplerate
        with tempfile.TemporaryFile(dir=os.path.dirname(os.path.abspath(audio_path))) as backing:
            samples = np.memmap(backing, dtype=np.float32, mode="w+",
                                shape=(audio.frames, audio.channels))
            position = 0
            for block in audio.blocks(blocksize=sample_rate * 60,
                                      dtype="float32", always_2d=True):
                samples[position:position + len(block)] = block
                position += len(block)
            samples.flush()
            waveform = torch_module.from_numpy(samples.T)
    return {"waveform": waveform, "sample_rate": sample_rate}


def diarize_audio(audio_path: str, hf_token: str = None, device: str = "cuda",
                  pipeline=None) -> list:
    """Perform speaker diarization using pyannote.audio.
    Requires a Hugging Face token with access to Community-1.
    """
    try:
        if pipeline is None:
            pipeline = _load_diarization_pipeline(hf_token, device)
        if pipeline is None:
            raise RuntimeError('Diarization pipeline is unavailable')

        logger.info(f"Running diarization on {audio_path}...")
        t0 = time.monotonic()
        output = pipeline(get_diarization_audio_input(audio_path))
        elapsed = time.monotonic() - t0
        diarization = get_speaker_diarization(output, prefer_exclusive=True)
        
        speaker_segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })
            
        logger.info(f"✓ Diarization complete in {zanoba_preparer_runtime.format_duration(elapsed)}")
        unique_speakers = sorted(list(set(s["speaker"] for s in speaker_segments)))
        logger.info(f"  └─ Detected {len(unique_speakers)} unique speaker(s): {', '.join(unique_speakers)}")
        
        return speaker_segments

    except Exception as e:
        logger.error(f"✗ Diarization failed: {e}")
        logger.debug(traceback.format_exc())
        raise


DETECTION_WINDOW_SECS = 120
DETECTION_WINDOW_COUNT = 3
DETECTION_MIN_DURATION_SECS = 15 * 60
DETECTION_MIN_SECONDARY_RATIO = 0.10


def _plan_detection_windows(duration_secs: float,
                            window_secs: float = DETECTION_WINDOW_SECS,
                            count: int = DETECTION_WINDOW_COUNT) -> list:
    """Plan (start, stop) sample windows spread through the audio for the
    speaker-detection pre-check. Returns [] for audio shorter than
    DETECTION_MIN_DURATION_SECS, where sampling gains nothing over just
    diarizing the whole file."""
    if duration_secs < DETECTION_MIN_DURATION_SECS or count < 1:
        return []
    windows = []
    for index in range(count):
        center = duration_secs * (index + 0.5) / count
        start = max(0.0, min(center - window_secs / 2, duration_secs - window_secs))
        windows.append((start, start + window_secs))
    return windows


def _is_multi_speaker(window_results: list,
                      min_secondary_ratio: float = DETECTION_MIN_SECONDARY_RATIO) -> tuple:
    """Decide single- vs multi-speaker from per-window diarization talk times.

    Each window_result is {"start", "end", "speaker_seconds": {label: secs}}.
    The decision is strictly per-window - pyannote speaker labels are NOT
    stable across separate pipeline runs, so talk times must never be
    aggregated across windows by label. A window is multi-speaker when >=2
    speakers each hold >= min_secondary_ratio of that window's speech time;
    the file is multi-speaker when any window is. Returns (verdict, evidence).
    """
    verdict = False
    evidence = []
    for window in window_results:
        talk = window.get("speaker_seconds") or {}
        total = sum(talk.values())
        qualified = [label for label, seconds in talk.items()
                     if total and seconds / total >= min_secondary_ratio]
        window_multi = len(qualified) >= 2
        verdict = verdict or window_multi
        evidence.append({
            "start": window.get("start"),
            "end": window.get("end"),
            "speaker_seconds": {label: round(seconds, 1)
                                for label, seconds in sorted(talk.items())},
            "multi_speaker": window_multi,
        })
    return verdict, evidence


def detect_speaker_count(audio_24k_path: str, hf_token: str, device: str,
                         duration_secs: float) -> tuple:
    """Sampled diarization pre-check for --auto-detect-speakers.

    Runs the pyannote pipeline on a few short windows instead of the whole
    audiobook and returns (verdict, evidence, pipeline): verdict True =
    multi-speaker, False = single narrator, None = pre-check could not run
    (short file, pipeline unavailable, or read/diarize failure) and the
    caller should fall back to full diarization. The loaded pipeline is
    returned so a follow-up full pass does not load the model twice.
    """
    windows = _plan_detection_windows(duration_secs)
    if not windows:
        logger.info("  Audio shorter than %ds; skipping sampled detection in favor of full diarization.",
                    DETECTION_MIN_DURATION_SECS)
        return None, [], None
    pipeline = _load_diarization_pipeline(hf_token, device)
    if pipeline is None:
        return None, [], None

    import torch as torch_module  # import known good: _load_diarization_pipeline imported it

    try:
        sample_rate = sf.info(audio_24k_path).samplerate
        window_results = []
        for start, stop in windows:
            data, _ = sf.read(audio_24k_path, start=int(start * sample_rate),
                              stop=int(stop * sample_rate), dtype="float32",
                              always_2d=False)
            waveform = torch_module.from_numpy(data).unsqueeze(0)
            output = pipeline({"waveform": waveform, "sample_rate": sample_rate})
            diarization = get_speaker_diarization(output)
            speaker_seconds = {}
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speaker_seconds[speaker] = speaker_seconds.get(speaker, 0.0) + (turn.end - turn.start)
            window_results.append({"start": start, "end": stop,
                                   "speaker_seconds": speaker_seconds})
            logger.info(f"  Window {start:.0f}-{stop:.0f}s: "
                        f"{len(speaker_seconds)} speaker(s), talk time "
                        + ", ".join(f"{label}={seconds:.1f}s"
                                    for label, seconds in sorted(speaker_seconds.items())))
    except Exception as e:
        logger.error(f"✗ Speaker detection failed: {e}")
        logger.debug(traceback.format_exc())
        return None, [], pipeline

    verdict, evidence = _is_multi_speaker(window_results)
    return verdict, evidence, pipeline


_TIMESTAMP_BOUNDARY_TOLERANCE_SECS = 0.05
# Less than about one speech sound is not a word any more.
_MIN_CUT_WORD_SECS = 0.1


def get_validated_word_segments(word_segments, audio_duration):
    """Return a safe copy of chronological, positive-duration ASR words.

    Empty word records carry no transcript information and are discarded.
    Tiny excursions at the audio boundaries are clamped to account for
    floating-point rounding. A recording (or ``--limit``) that stops inside the
    last word is still used: that word ends with the audio, or is left out when
    too little of it remains. Other malformed timing fails the whole backend
    result so ``choose_and_transcribe`` can apply its existing fallback order.
    """
    if not isinstance(audio_duration, Real) or isinstance(audio_duration, bool):
        raise ValueError("audio duration must be a finite number")
    audio_duration = float(audio_duration)
    if not math.isfinite(audio_duration) or audio_duration <= 0:
        raise ValueError("audio duration must be a positive finite number")
    if not isinstance(word_segments, (list, tuple)):
        raise ValueError("ASR word segments must be a list or tuple")

    validated = []
    previous_start = None
    previous_end = None
    cut_index = None
    cut_note = None
    tolerance = _TIMESTAMP_BOUNDARY_TOLERANCE_SECS

    for index, segment in enumerate(word_segments):
        if not isinstance(segment, dict):
            raise ValueError(f"ASR word segment {index} is not an object")
        word = segment.get("word", "")
        if not isinstance(word, str):
            raise ValueError(f"ASR word segment {index} has non-text word data")
        word = word.strip()
        if not word:
            continue
        if cut_index is not None:
            # Only the last word may end after the audio.
            raise ValueError(
                f"ASR word segment {cut_index} is outside the audio bounds")

        start = segment.get("start")
        end = segment.get("end")
        for label, value in (("start", start), ("end", end)):
            if not isinstance(value, Real) or isinstance(value, bool):
                raise ValueError(
                    f"ASR word segment {index} has non-numeric {label}")
            try:
                finite = math.isfinite(float(value))
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(
                    f"ASR word segment {index} has non-finite {label}")
        start = float(start)
        end = float(end)

        if -tolerance <= start < 0:
            start = 0.0
        if audio_duration < end <= audio_duration + tolerance:
            end = audio_duration
        if 0 <= start < audio_duration < end:
            cut_index = index
            cut_note = (f"The audio stops inside the last word, "
                        f"{end - audio_duration:.2f}s before the word ends.")
            end = audio_duration
        if start < 0 or end > audio_duration:
            raise ValueError(
                f"ASR word segment {index} is outside the audio bounds")
        if end <= start:
            raise ValueError(
                f"ASR word segment {index} has non-positive duration")
        if previous_start is not None and start < previous_start:
            raise ValueError(
                f"ASR word segment {index} starts before the previous word")
        if previous_end is not None and end < previous_end:
            raise ValueError(
                f"ASR word segment {index} ends before the previous word")
        if cut_index is not None:
            if end - start < _MIN_CUT_WORD_SECS:
                cut_note += (f" Only {end - start:.2f}s of it can be heard, "
                             "so this word is left out.")
                continue
            cut_note += " The word is kept up to the end of the audio."

        copied = dict(segment)
        copied.update({"word": word, "start": start, "end": end})
        validated.append(copied)
        previous_start = start
        previous_end = end

    if not validated:
        raise ValueError("ASR returned no usable word segments")
    if cut_note is not None:
        logger.warning(f"⚠ {cut_note} All other words are used as they are.")
    return validated


def choose_and_transcribe(audio_16k: np.ndarray, device: str, language: str, limit: int = None) -> tuple:
    """Transcribe using Wav2Vec2 (continuous context-aware) as primary with fallbacks."""

    audio_16k = audio_16k[:get_asr_sample_count(len(audio_16k), 16000, limit)]
    whisper_model = get_whisper_cpp_model(language)
    whisper_name = os.path.basename(whisper_model) if whisper_model else None

    logger.info("=" * 70)
    logger.info("ASR Method Selection")
    logger.info("=" * 70)
    logger.info(f"Device: {device}")
    logger.info(f"Language: {language}")
    logger.info(f"Available ASR methods:")
    wav2vec2_available = _is_wav2vec2_available(language)
    logger.info(f"  - Wav2Vec2 (GPU continuous): {wav2vec2_available}")
    logger.info(f"  - whisper.cpp: {whisper_name or 'no model for this language'}")
    logger.info(f"  - WhisperX (CPU mode): {zanoba_preparer_runtime.WHISPERX_AVAILABLE}")

    # Try Wav2Vec2 first (continuous context-aware)
    if wav2vec2_available:
        logger.info("-" * 70)
        logger.info("▶ Method 1: Wav2Vec2 (Continuous context-aware) [GPU accelerated, 30s chunks with overlap]")
        logger.info("-" * 70)
        try:
            word_segments, detected_lang = transcribe_with_wav2vec2(audio_16k, language, limit=limit)
            word_segments = get_validated_word_segments(
                word_segments, len(audio_16k) / 16000.0)
            logger.info(f"✓ SUCCESS with Wav2Vec2")
            logger.info(f"  ├─ Words extracted: {len(word_segments)}")
            logger.info(f"  ├─ Context preservation: Full audio (30s overlapping chunks)")
            logger.info(f"  └─ Language: {detected_lang} (English-only model)")
            return word_segments, detected_lang
        except _TRANSCRIPTION_INTERRUPTS:
            raise
        except Exception as e:
            logger.warning(f"✗ Wav2Vec2 failed: {e}")
            logger.debug(traceback.format_exc())
            logger.info("Falling back to whisper.cpp...")

    # Fallback to whisper.cpp
    if whisper_model:
        logger.info("-" * 70)
        logger.info(f"▶ Method 2: whisper.cpp with {whisper_name} [native GPU acceleration]")
        logger.info("-" * 70)
        try:
            word_segments, detected_lang = transcribe_with_whisper_cpp(
                audio_16k, language)
            word_segments = get_validated_word_segments(
                word_segments, len(audio_16k) / 16000.0)
            logger.info(f"✓ SUCCESS with whisper.cpp and {whisper_name}")
            logger.info(f"  ├─ Words extracted: {len(word_segments)}")
            logger.info(f"  └─ Language: {detected_lang}")
            return word_segments, detected_lang
        except _TRANSCRIPTION_INTERRUPTS:
            raise
        except Exception as e:
            logger.warning(f"✗ whisper.cpp failed: {e}")
            logger.debug(traceback.format_exc())
            logger.info("Falling back to WhisperX-CPU...")

    # Final fallback to WhisperX-CPU
    if zanoba_preparer_runtime.WHISPERX_AVAILABLE:
        logger.info("-" * 70)
        logger.info("▶ Method 3: WhisperX-CPU (Stable fallback) [CPU mode, word-level alignment]")
        logger.info("-" * 70)
        try:
            word_segments, detected_lang = transcribe_with_whisperx_cpu(audio_16k, language)
            word_segments = get_validated_word_segments(
                word_segments, len(audio_16k) / 16000.0)
            logger.info(f"✓ SUCCESS with WhisperX-CPU")
            logger.info(f"  ├─ Words extracted: {len(word_segments)}")
            logger.info(f"  └─ Detected language: {detected_lang}")
            return word_segments, detected_lang
        except _TRANSCRIPTION_INTERRUPTS:
            raise
        except Exception as e:
            logger.error(f"✗ WhisperX-CPU also failed: {e}")
            logger.debug(traceback.format_exc())

    logger.critical("=" * 70)
    for line in (get_missing_speech_model_message(language, wav2vec2_available=wav2vec2_available)
                 or "No speech model could transcribe this audio. The reasons are above, in the lines with ✗."
                 ).splitlines():
        logger.critical(line)
    logger.critical("=" * 70)
    sys.exit(1)

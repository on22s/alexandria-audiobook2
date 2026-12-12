#!/usr/bin/env python3
"""
voice_profiler.py — Analyze narrator ref.wav clips and generate voice descriptions.

For each adapter in manifest.json:
  1. Reads the served adapter reference (or ref.wav for ZIP-only legacy rows)
  2. Runs librosa acoustic analysis (pitch, energy, rate, timbre)
  3. Sends feature summary + narrator name to local Qwen LLM
  4. Writes voice_profile back to manifest + exports voice_profiles.csv

Usage:
    python voice_profiler.py
    python voice_profiler.py --dry_run          # acoustic analysis only, no LLM
    python voice_profiler.py --overwrite        # re-profile already-profiled entries
    python voice_profiler.py --model /path/to/other.gguf
"""

import argparse
import csv
import io
import json
import os
import posixpath
import re
import sys
import tempfile
import zipfile
from urllib.parse import unquote, urlsplit

try:
    import numpy as np
    import librosa
    DEPENDENCY_ERROR = None
except ImportError as e:
    np = None
    librosa = None
    DEPENDENCY_ERROR = e

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP_DIR = os.path.join(SCRIPT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from voicelab_settings import get_profiler_paths
from voice_manifest import get_voice_manifest, get_resolved_adapter_path, validate_adapter_name
from adapter_checkpoint_transaction import (ensure_adapter_checkpoint, get_adapter_generation_sha256,
                                            get_adapter_serving_metadata, GENERATION_FILES)
from device_utils import normalize_device
from utils import atomic_json_write
from review_startup import get_safe_error, get_safe_file_name, install_path_free_excepthook
from archive_utils import read_zip_member_bounded
# One EPUB markup decision (Rule 15): the shared readers name a UTF-32 or
# NUL-bearing member instead of decoding it into a NUL-interleaved passage
# (#2448, review 3 N6).
from epub_package import parse_epub_xml
from alexandria_alignment import decode_epub_markup

# Bounds apply to expanded bytes; reference clips and passages are read in memory.
MAX_REF_WAV_BYTES = 32 * 1024**2
MAX_REF_TEXT_BYTES = 1024**2
MAX_EPUB_XML_BYTES = 2 * 1024**2
MAX_EPUB_CHAPTER_BYTES = 8 * 1024**2
MAX_EPUB_PASSAGE_BYTES = 32 * 1024**2

CSV_FIELDS = ("id", "narrator", "best_loss", "voice_profile", "gender_est",
              "mean_f0", "std_f0", "speaking_rate")


def atomic_csv_write(rows: list[dict], target_path: str) -> None:
    """Atomically replace the profile CSV with rows from the current manifest."""
    directory = os.path.dirname(target_path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".csv", dir=directory)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def get_preflight_report(manifest_path: str, model_path: str,
                         output_csv: str, epub_dirs: list[str]) -> dict:
    """Check profiler prerequisites without loading the GGUF or changing data."""
    errors = []
    warnings = []
    if DEPENDENCY_ERROR is not None:
        errors.append(f"acoustic dependency unavailable: {type(DEPENDENCY_ERROR).__name__}")
    try:
        from llama_cpp import Llama
        if Llama is None:
            errors.append("llama_cpp.Llama is unavailable")
    except (ImportError, OSError) as e:
        errors.append(f"llama_cpp unavailable: {type(e).__name__}")
    try:
        get_voice_manifest(manifest_path)
    except (OSError, ValueError) as e:
        errors.append(f"manifest unreadable: {get_safe_error(e)}")
    if not os.path.isfile(model_path):
        errors.append(f"model not found: {get_safe_file_name(model_path)}")
    output_dir = os.path.dirname(os.path.abspath(output_csv))
    probe_dir = output_dir
    while not os.path.exists(probe_dir):
        parent = os.path.dirname(probe_dir)
        if parent == probe_dir:
            break
        probe_dir = parent
    probe_path = None
    try:
        fd, probe_path = tempfile.mkstemp(prefix=".voice_profiler_check_", dir=probe_dir)
        os.close(fd)
    except OSError:
        errors.append("output directory is not writable")
    finally:
        if probe_path:
            try:
                os.remove(probe_path)
            except OSError:
                errors.append(f"preflight probe could not be removed: {get_safe_file_name(probe_path)}")
    for path in epub_dirs:
        if not os.path.isdir(path) or not os.access(path, os.R_OK):
            warnings.append("EPUB directory is not readable")
    return {"status": "passed" if not errors else "failed",
            "errors": errors, "warnings": warnings}


def describe_model_init_error(error: Exception) -> str:
    """Turn common llama.cpp startup failures into an actionable one-line error."""
    detail = str(error).strip() or type(error).__name__
    lowered = detail.lower()
    if "out of memory" in lowered or "memory allocation" in lowered:
        return f"insufficient GPU memory while loading the profiler model: {type(error).__name__}"
    if "gguf" in lowered or "magic" in lowered:
        return f"invalid or incompatible GGUF model: {type(error).__name__}"
    return f"profiler model initialization failed: {type(error).__name__}"
PROFILER_PATHS = get_profiler_paths(SCRIPT_DIR)
MANIFEST = PROFILER_PATHS["manifest"]
MODEL_PATH = PROFILER_PATHS["model"]
OUTPUT_CSV = PROFILER_PATHS["output_csv"]


# ── Acoustic analysis ─────────────────────────────────────────────────────────

from voice_acoustics import is_measured_pitch, get_pitch_gender_estimate, get_profiler_acoustic_operations

def analyze_ref_wav(wav_bytes: bytes) -> dict:
    y, sr = librosa.load(io.BytesIO(wav_bytes), sr=22050, mono=True)
    duration = len(y) / sr
    operations = get_profiler_acoustic_operations(y, sr)

    # Pitch via probabilistic YIN.
    #
    # Plain librosa.yin returns a pitch for EVERY frame, including silence,
    # breaths and unvoiced consonants, and it has no voiced/unvoiced decision.
    # Measured on the eight lora_models reference samples: only 33% of frames
    # are actually voiced, so two thirds of what yin reported was noise that
    # the 60-380Hz filter could not remove - spurious estimates land inside
    # that band. The effect was a mean f0 disagreement of 17.6 Hz and a std_f0
    # inflated 1.4x, on figures that feed voice naming and dedup. 17.6 Hz is
    # the width of a voice category, not a rounding error.
    #
    # pyin makes the voiced/unvoiced decision explicitly and returns NaN where
    # there is no pitch. It is several times slower, which is irrelevant here:
    # this runs once per reference sample, not per generated line.
    #
    # Verified NOT to octave-double, which was the obvious way this could have
    # made things worse: energy at f0/2 relative to f0 is 0.01-0.08 across the
    # reference samples, so the fundamentals it reports are real.
    #
    # CONSEQUENCE WORTH KNOWING. name_voices.py assigns gender from
    # mean_f0 >= 165, and on these samples the corrected pitch moves three of
    # twelve voices across that line. That is not this function's error - a
    # bright male tenor really does sit near 180 Hz, and the threshold was
    # always too crude to separate him from a contralto. Better pitch removes
    # the noise that was hiding it.
    f0, voiced_flag, _ = operations["pyin"]()
    voiced = f0[voiced_flag & ~np.isnan(f0)]
    mean_f0 = float(np.mean(voiced)) if len(voiced) > 0 else 0.0
    std_f0  = float(np.std(voiced))  if len(voiced) > 0 else 0.0

    # Energy
    rms = operations["rms"]()[0]
    mean_rms = float(np.mean(rms))

    # Brightness (spectral centroid)
    centroid = operations["centroid"]()[0]
    mean_centroid = float(np.mean(centroid))

    # Spectral rolloff — where 85% of energy lives; low = dark/warm, high = bright
    rolloff = operations["rolloff"]()[0]
    mean_rolloff = float(np.mean(rolloff))

    # Voice smoothness: harmonic component energy vs total energy
    # Calibrated for speech (speech median ~0.37, max ~0.75 — much lower than instruments)
    harm_rms = float(np.mean(operations["harmonic"]()[0]))
    total_rms = mean_rms + 1e-8
    smoothness = harm_rms / total_rms

    # Spectral flatness — noise-like quality; calibrated for speech (median ~0.037)
    flatness = float(np.mean(operations["flatness"]()[0]))

    # Speaking rate
    onsets = operations["onset"]()
    rate = len(onsets) / duration if duration > 0 else 0.0

    return {
        'pitch_status':  'measured' if len(voiced) else 'unvoiced',
        'voiced_frame_count': len(voiced),
        'mean_f0':       mean_f0,
        'std_f0':        std_f0,
        'mean_rms':      mean_rms,
        'mean_centroid': mean_centroid,
        'mean_rolloff':  mean_rolloff,
        'smoothness':    smoothness,
        'flatness':      flatness,
        'speaking_rate': rate,
        'duration':      duration,
    }


def interpret_features(f: dict) -> str:
    """Rich human-readable feature summary for the LLM prompt."""
    f0  = f['mean_f0']
    std = f['std_f0']
    rms = f['mean_rms']
    rate = f['speaking_rate']
    rolloff  = f['mean_rolloff']
    smooth   = f['smoothness']
    flat     = f['flatness']

    # Pitch / gender / register + rough age decade estimate
    if not is_measured_pitch(f0):
        pitch_label = "unknown pitch (no voiced frames)"
        age_est = "no pitch-based age estimate"
    elif f0 < 100:
        pitch_label = "very deep bass male"
        age_est = "likely 50s–70s"
    elif f0 < 125:
        pitch_label = "deep baritone male"
        age_est = "likely 40s–60s"
    elif f0 < 145:
        pitch_label = "baritone male"
        age_est = "likely 35s–55s"
    elif f0 < 165:
        pitch_label = "tenor / upper-register male"
        age_est = "likely 25s–45s"
    elif f0 < 185:
        pitch_label = "low alto / mature female"
        age_est = "likely 40s–60s"
    elif f0 < 210:
        pitch_label = "mezzo-soprano female"
        age_est = "likely 30s–50s"
    elif f0 < 250:
        pitch_label = "soprano female"
        age_est = "likely 20s–40s"
    else:
        pitch_label = "high soprano female"
        age_est = "likely teens–30s"

    # Pitch variation → delivery style
    if not is_measured_pitch(f0):
        variation = "unknown (no voiced frames)"
    elif std < 18:
        variation = "nearly monotone, flat affect"
    elif std < 30:
        variation = "controlled, measured variation"
    elif std < 50:
        variation = "moderate natural variation"
    elif std < 70:
        variation = "expressive range"
    else:
        variation = "wide dramatic range, theatrical"

    # Voice texture — thresholds calibrated to speech (smoothness median ~0.37, max ~0.75)
    if smooth > 0.55:
        texture = "smooth, clean tone"
    elif smooth > 0.43 and flat < 0.04:
        texture = "warm, slightly rounded texture"
    elif smooth > 0.43:
        texture = "warm but somewhat airy"
    elif smooth > 0.30 and flat > 0.08:
        texture = "breathy, airy quality"
    elif smooth > 0.30 and flat < 0.04:
        texture = "moderately textured, warm"
    elif smooth > 0.30:
        texture = "slightly husky texture"
    elif flat > 0.08:
        texture = "breathy with rough edges"
    elif smooth < 0.20:
        texture = "gravelly, rough, husky"
    else:
        texture = "husky, noticeably textured"

    # Brightness
    if rolloff < 2500:
        brightness = "very dark/warm resonance"
    elif rolloff < 3500:
        brightness = "warm, rounded tone"
    elif rolloff < 5000:
        brightness = "balanced, full tone"
    elif rolloff < 7000:
        brightness = "bright, clear tone"
    else:
        brightness = "very bright, thin/crisp tone"

    # Energy
    if rms < 0.025:
        energy = "soft, intimate volume"
    elif rms < 0.05:
        energy = "moderate conversational volume"
    elif rms < 0.09:
        energy = "strong, projected delivery"
    else:
        energy = "loud, powerful projection"

    # Pace
    if rate < 2.5:
        pace = "very slow, deliberate"
    elif rate < 3.5:
        pace = "slow, measured"
    elif rate < 4.5:
        pace = "moderate pace"
    elif rate < 5.5:
        pace = "brisk pace"
    else:
        pace = "rapid-fire delivery"

    pitch_summary = (f"{f0:.0f}Hz → {pitch_label}, {age_est}" if is_measured_pitch(f0)
                     else f"{pitch_label}; {age_est}")
    return (
        f"Pitch: {pitch_summary}\n"
        f"Pitch variation: {std:.0f}Hz → {variation}\n"
        f"Voice texture: {texture}\n"
        f"Tone brightness: {brightness}\n"
        f"Volume: {energy}\n"
        f"Pace: {pace}"
    )


# ── EPUB extraction ──────────────────────────────────────────────────────────

from html.parser import HTMLParser

class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self._skip = True
        if tag in ('p', 'div', 'br', 'h1', 'h2', 'h3', 'h4'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style'):
            self._skip = False

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)

    def text(self):
        return re.sub(r'\n{3,}', '\n\n', ''.join(self.parts)).strip()


def find_epub(dataset_id: str, epub_dirs: list[str]) -> str | None:
    """Find EPUB matching this adapter — first by ASIN, then by title tokens."""
    _, title, asin = get_dataset_identity(dataset_id)
    title_words = [word for word in re.sub(r"[^a-z0-9 ]", " ", title.lower()).split()
                   if len(word) >= 2]

    # Collect all candidates with scores, return best
    candidates = []
    for epub_dir in epub_dirs:
        if not os.path.isdir(epub_dir):
            continue
        for fname in sorted(os.listdir(epub_dir)):
            if not fname.lower().endswith('.epub'):
                continue
            fl = fname.lower()
            # Exact ASIN match wins immediately
            if asin and f"[{asin.lower()}]" in fl:
                return os.path.join(epub_dir, fname)
            if title_words:
                hits = sum(1 for w in title_words if re.search(rf'\b{re.escape(w)}\b', fl))
                ratio = hits / len(title_words)
                # Require >60% of title words to match
                if ratio > 0.6:
                    candidates.append((ratio, os.path.join(epub_dir, fname)))

    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]

    # Fallback: if any title word is a standalone number, try matching that alone
    number_words = [w for w in title_words if w.isdigit()]
    for num in number_words:
        for epub_dir in epub_dirs:
            if not os.path.isdir(epub_dir):
                continue
            for fname in sorted(os.listdir(epub_dir)):
                if fname.lower().endswith('.epub') and re.search(rf'\b{num}\b', fname.lower()):
                    return os.path.join(epub_dir, fname)
    return None


def extract_epub_passage(epub_path: str, target_chars: int = 600) -> str:
    """Pull a prose passage from ~20% into the book (past front matter)."""
    def get_local_member_path(href, directory=""):
        uri = urlsplit(href)
        if uri.scheme or uri.netloc:
            return None
        path = unquote(uri.path)
        if not path or path.startswith("/"):
            return None
        resolved = posixpath.normpath(posixpath.join(directory, path))
        if resolved == ".." or resolved.startswith("../"):
            return None
        return resolved

    try:
        with zipfile.ZipFile(epub_path, 'r') as zf:
            names = set(zf.namelist())
            if 'META-INF/container.xml' not in names:
                return ""
            remaining_bytes = MAX_EPUB_PASSAGE_BYTES
            def read_member(name, limit):
                nonlocal remaining_bytes
                data = read_zip_member_bounded(zf, name, min(limit, remaining_bytes))
                remaining_bytes -= len(data)
                return data
            container = parse_epub_xml(
                read_member('META-INF/container.xml', MAX_EPUB_XML_BYTES),
                'META-INF/container.xml', package=True)
            opf_path = None
            for node in container.iter():
                if node.tag.rsplit("}", 1)[-1] == "rootfile":
                    member = get_local_member_path(node.get("full-path", ""))
                    if member and member.endswith(".opf"):
                        opf_path = member
                        break
            if not opf_path or opf_path not in names:
                return ""
            opf_dir = posixpath.dirname(opf_path)
            opf = parse_epub_xml(read_member(opf_path, MAX_EPUB_XML_BYTES), opf_path,
                                 package=True)
            spine_ids = [node.get("idref") for node in opf.iter()
                         if node.tag.rsplit("}", 1)[-1] == "itemref" and node.get("idref")]
            manifest = {node.get("id"): node.get("href") for node in opf.iter()
                        if node.tag.rsplit("}", 1)[-1] == "item" and node.get("id")}

            start = max(1, len(spine_ids) // 5) if len(spine_ids) > 1 else 0  # skip front matter when possible
            collected = ""
            for item_id in spine_ids[start:]:
                href = manifest.get(item_id, "")
                if not href:
                    continue
                fpath = get_local_member_path(href, opf_dir)
                if fpath is None:
                    continue
                if fpath not in names:
                    fpath = get_local_member_path(href)
                if fpath not in names:
                    continue
                # One EPUB markup decision (Rule 15): a UTF-32 or NUL-bearing
                # chapter raises the named refusal instead of being decoded
                # into a NUL-interleaved passage (#2448, review 3 N6). Only the
                # decode is caught below: the bounded member read keeps its
                # archive-budget refusal for the whole book.
                chapter_bytes = read_member(fpath, MAX_EPUB_CHAPTER_BYTES)
                try:
                    html_bytes = decode_epub_markup(chapter_bytes, resource=fpath)
                except ValueError as error:
                    # A refused chapter is extraction's #2368 refusal, so skip
                    # only this chapter and sample the rest (review 9 LOW-1);
                    # discarding the whole book's passage replaced a clean
                    # reading with an empty one when the refusal was in a
                    # comment. origin/main returned a lossy passage instead.
                    print(f"  WARNING skipping EPUB chapter {get_safe_file_name(fpath)}: {get_safe_error(error)}",
                          flush=True)
                    continue
                p = _TextExtractor()
                p.feed(html_bytes)
                raw = p.text()
                paras = [x.strip() for x in raw.split('\n\n') if len(x.strip()) > 80]
                for para in paras[:4]:
                    collected += para + " "
                if len(collected) >= target_chars:
                    break
            return collected[:target_chars].strip()
    except Exception as e:
        print(f"  WARNING reading EPUB passage: {get_safe_error(e)}", flush=True)
        return ""


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_dataset_identity(dataset_id: str) -> tuple[str, str, str | None]:
    """Return narrator, book title, and ASIN parsed from a training dataset ID."""
    s = dataset_id.removeprefix("narrator_")
    s = re.sub(r"_char\d+_vol\d+$", "", s)
    m = re.search(r"_([bB][a-zA-Z0-9]{9}|\d{10})(?:_|$)", s)
    asin = m.group(1).upper() if m else None
    if m:
        s = s[:m.start()]
    parts = [p for p in s.split("_") if p]
    name_count = 3 if len(parts) >= 3 and len(parts[1]) == 1 else min(2, len(parts))
    narrator = " ".join(part.title() for part in parts[:name_count])
    title = " ".join(part.title() for part in parts[name_count:])
    return narrator, title, asin


def parse_narrator_name(dataset_id: str) -> str:
    """Extract a readable narrator name from dataset_id."""
    narrator, _, _ = get_dataset_identity(dataset_id)
    return narrator


def get_ref_wav(zip_path: str) -> bytes | None:
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            if 'ref.wav' in zf.namelist():
                return read_zip_member_bounded(zf, 'ref.wav', MAX_REF_WAV_BYTES)
    except Exception as e:
        print(f"  ERROR reading zip: {get_safe_error(e)}", flush=True)
    return None


def get_ref_text(zip_path: str) -> str:
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            if 'ref_text.txt' in zf.namelist():
                return read_zip_member_bounded(zf, 'ref_text.txt', MAX_REF_TEXT_BYTES).decode('utf-8').strip()
    except Exception as e:
        print(f"  WARNING reading reference text: {get_safe_error(e)}", flush=True)
    return ""


def get_profile_reference(entry, manifest_path):
    """Capture one admitted serving pair, retaining unidentified ZIP-only rows."""
    adapter_path = entry.get('adapter_path')
    if 'adapter_path' in entry:
        if not isinstance(adapter_path, str) or not adapter_path.strip():
            raise ValueError('adapter_path must identify a trained adapter directory')
    elif entry.get('id'):
        validate_adapter_name(entry['id'])
        candidate = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), entry['id'])
        resolved = get_resolved_adapter_path(candidate)
        if os.path.lexists(resolved) or resolved != candidate:
            adapter_path = candidate
    if adapter_path is None:
        return get_ref_wav(entry['zip_source']), get_ref_text(entry['zip_source'])

    with ensure_adapter_checkpoint(adapter_path) as adapter:
        for name in GENERATION_FILES:
            path = adapter / name
            if path.is_symlink() or not path.is_file():
                raise ValueError('Adapter serving artifact must be a regular file: ' + name)
        if (adapter / 'ref_sample.wav').stat().st_size > MAX_REF_WAV_BYTES:
            raise ValueError('Adapter reference audio exceeds the byte limit')
        generation = get_adapter_generation_sha256(adapter)
        with (adapter / 'ref_sample.wav').open('rb') as handle:
            if os.fstat(handle.fileno()).st_size > MAX_REF_WAV_BYTES:
                raise ValueError('Adapter reference audio exceeds the byte limit')
            # Bound JSON overhead too; the paired transcript retains its own 1-MiB cap.
            meta = get_adapter_serving_metadata(adapter, MAX_REF_WAV_BYTES + MAX_REF_TEXT_BYTES)
            text = meta['ref_sample_text']
            if len(text.encode('utf-8')) > MAX_REF_TEXT_BYTES:
                raise ValueError('Adapter reference text exceeds the byte limit')
            wav_bytes = handle.read(MAX_REF_WAV_BYTES + 1)
        if len(wav_bytes) > MAX_REF_WAV_BYTES:
            raise ValueError('Adapter reference audio exceeds the byte limit')
        if get_adapter_generation_sha256(adapter) != generation:
            raise ValueError('Adapter generation changed during reference capture')
    return wav_bytes, text


def parse_book_title(dataset_id: str) -> str:
    """Extract book title from dataset_id after stripping narrator name and suffixes."""
    _, title, _ = get_dataset_identity(dataset_id)
    return title


def profile_csv_row(entry: dict) -> dict | None:
    """Build one CSV row from a completed manifest profile."""
    profile = entry.get("voice_profile")
    features = entry.get("voice_features")
    if not profile or not isinstance(features, dict):
        return None
    dataset_id = entry.get("dataset_id", entry.get("name", ""))
    mean_f0 = features.get("mean_f0", 0)
    return {
        "id": entry.get("id", ""),
        "narrator": parse_narrator_name(dataset_id),
        "best_loss": entry.get("best_loss", entry.get("final_loss", 0)),
        "voice_profile": profile,
        "gender_est": get_pitch_gender_estimate(mean_f0),
        "mean_f0": mean_f0,
        "std_f0": features.get("std_f0", 0),
        "speaking_rate": features.get("speaking_rate", 0),
    }


# ── LLM description ───────────────────────────────────────────────────────────

SYSTEM_MSG = (
    "You are a voice casting director for audiobooks. "
    "You write precise slate cards telling producers what a voice sounds like "
    "and what character type it should portray. Never use generic filler."
)

USER_TEMPLATE = """\
Write a voice casting description for this audiobook narrator.

Narrator: {narrator}
Book: {book_title}
Narrator's ref clip: "{ref_text}"
Book prose sample: "{book_passage}"

Acoustic data:
{summary}

Write ONE line (12-18 words) with TWO parts separated by " — ":
Part 1: What makes this voice DISTINCTIVE — use the book's genre/tone and the prose sample to inform the voice character
Part 2: Best CHARACTER AGE AND TYPE for this voice, specific to the kind of story it suits

BANNED: highly expressive, dynamic, engaging, tone, delivery
Use register words: baritone / tenor / alto / soprano / bass / mezzo
Use texture words: weathered / crisp / silky / husky / breathy / warm / gravelly / rich / bright / velvety

Examples:
- Rich weathered baritone, battle-worn and deliberate — best for 40s–60s fantasy commanders and veterans
- Bright clear soprano, quick-witted and playful — best for teenage to 20s anime-style heroines
- Warm intimate alto, literary and introspective — best for 30s–40s literary fiction female leads
- Deep gravelly bass, slow gothic authority — best for 60s+ Dracula-era aristocrats and elders
- Crisp bright tenor, urban and irreverent — best for 20s–30s contemporary male protagonists
- Silky cool mezzo, politically sharp and composed — best for 30s–50s sci-fi diplomats and spies

Voice casting line (one line, no quotes):"""


def llm_describe(llm, narrator: str, summary: str,
                 book_title: str = "", ref_text: str = "",
                 book_passage: str = "") -> str:
    ref_preview     = (ref_text[:120]     + "…") if len(ref_text)     > 120 else ref_text
    passage_preview = (book_passage[:400] + "…") if len(book_passage) > 400 else book_passage
    prompt = USER_TEMPLATE.format(
        narrator=narrator,
        book_title=book_title or "unknown",
        ref_text=ref_preview or "(not available)",
        book_passage=passage_preview or "(not available)",
        summary=summary,
    )
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user",   "content": prompt},
        ],
        max_tokens=80,
        temperature=0.6,
        stop=["\n"],
    )
    description = resp['choices'][0]['message']['content'].strip().strip('"').strip("'").strip()
    if not description:
        raise ValueError("empty voice-profile response")
    return description


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    # Preserve the selected output encoding, but escape characters a redirected
    # legacy Windows console cannot represent instead of aborting publication.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Profile narrator voices via acoustics + LLM")
    parser.add_argument("--manifest",   default=MANIFEST)
    parser.add_argument("--model",      default=MODEL_PATH,    help="Path to GGUF model")
    parser.add_argument("--device", type=normalize_device, default="auto",
                        help="Execution device; cpu disables GPU offloading")
    parser.add_argument("--output_csv", default=OUTPUT_CSV)
    parser.add_argument("--epub-dir", dest="epub_dirs", action="append", default=[],
                        help="Optional EPUB search directory (repeatable)")
    parser.add_argument("--dry_run",    action="store_true",   help="Acoustics only, skip LLM")
    parser.add_argument("--overwrite",  action="store_true",   help="Re-profile existing entries")
    parser.add_argument("--check", action="store_true",
                        help="Validate prerequisites without loading the model or writing files")
    args = parser.parse_args()

    if args.check:
        report = get_preflight_report(args.manifest, args.model, args.output_csv, args.epub_dirs)
        print(json.dumps(report), flush=True)
        return 0 if report["status"] == "passed" else 1

    if not os.path.exists(args.manifest):
        print(f"ERROR: manifest not found: {get_safe_file_name(args.manifest)} (run batch_train_lora.py first)")
        return 1
    try:
        manifest = get_voice_manifest(args.manifest)
    except (OSError, ValueError) as e:
        print(f"ERROR: manifest unreadable: {get_safe_error(e)}", flush=True)
        return 1

    batch = [e for e in manifest if e.get('zip_source')]
    todo  = [e for e in batch if args.overwrite or not e.get('voice_profile')]

    print(f"{len(batch)} adapters with zip_source — {len(todo)} to profile")
    if not todo:
        if not args.dry_run:
            csv_rows = [row for entry in manifest
                        if (row := profile_csv_row(entry)) is not None]
            try:
                atomic_csv_write(csv_rows, args.output_csv)
            except OSError as e:
                print(f"ERROR: unable to write profile CSV: {type(e).__name__}", flush=True)
                return 1
            print(f"CSV: {get_safe_file_name(args.output_csv)}")
        print("All already profiled. Use --overwrite to redo.")
        return 0

    if not args.dry_run:
        report = get_preflight_report(args.manifest, args.model, args.output_csv, args.epub_dirs)
        if report["status"] != "passed":
            print("ERROR: " + "; ".join(report["errors"]), flush=True)
            return 1

    # Load LLM once (expensive — ~10-20s for 14B Q6)
    llm = None
    if not args.dry_run:
        if not os.path.exists(args.model):
            print(f"ERROR: model not found: {get_safe_file_name(args.model)}")
            return 1
        print(f"Loading LLM: {os.path.basename(args.model)} …", flush=True)
        try:
            from llama_cpp import Llama
            llm = Llama(
                model_path=args.model,
                n_ctx=2048,
                n_gpu_layers=0 if args.device == "cpu" else -1,
                verbose=False,
            )
        except Exception as e:
            print(f"ERROR: {describe_model_init_error(e)}", flush=True)
            return 1
        print("LLM ready.\n", flush=True)

    processed_count = 0
    errors = 0
    # This invocation uses one EPUB match/passage snapshot per book.
    epub_matches = {}
    epub_passages = {}

    for i, entry in enumerate(todo, 1):
        dataset_id = entry.get('dataset_id', entry.get('name', ''))
        best_loss  = entry.get('best_loss', entry.get('final_loss', 0))

        print(f"[{i:3d}/{len(todo)}] {get_safe_file_name(dataset_id)[:72]}", flush=True)

        try:
            wav_bytes, ref_text = get_profile_reference(entry, args.manifest)
        except Exception as e:
            # Other validation messages can quote a rejected adapter ID.
            reason = str(e) if isinstance(e, ValueError) and str(e) in (
                'Adapter reference audio exceeds the byte limit',
                'Adapter reference text exceeds the byte limit',
                'Adapter metadata exceeds the byte limit',
                'Adapter generation changed during reference capture',
            ) else type(e).__name__
            print(f"  ERROR reading serving reference: {reason}", flush=True)
            errors += 1
            continue
        if wav_bytes is None:
            print(f"  SKIP — no ref.wav", flush=True)
            errors += 1
            continue

        try:
            features = analyze_ref_wav(wav_bytes)
            summary  = interpret_features(features)
        except Exception as e:
            print(f"  ERROR in acoustic analysis: {type(e).__name__}", flush=True)
            errors += 1
            continue

        print(f"  {summary}", flush=True)

        narrator     = parse_narrator_name(dataset_id)
        book_title   = parse_book_title(dataset_id)
        description  = summary  # fallback for dry_run

        _, title, asin = get_dataset_identity(dataset_id)
        book_key = (title, asin)
        if book_key not in epub_matches:
            epub_matches[book_key] = find_epub(dataset_id, args.epub_dirs)
        epub_path = epub_matches[book_key]
        if epub_path and epub_path not in epub_passages:
            epub_passages[epub_path] = extract_epub_passage(epub_path)
        book_passage = epub_passages.get(epub_path, "")

        if epub_path:
            print(f"  epub: {os.path.basename(epub_path)}", flush=True)
        else:
            print(f"  epub: not found", flush=True)

        llm_failed = False
        if llm is not None:
            try:
                description = llm_describe(llm, narrator, summary,
                                           book_title=book_title, ref_text=ref_text,
                                           book_passage=book_passage)
                print(f"  Voice profile: {len(description)} chars", flush=True)
            except Exception as e:
                print(f"  LLM error ({type(e).__name__}) — leaving profile pending", flush=True)
                llm_failed = True
                errors += 1

        if not args.dry_run:
            entry['voice_features'] = {
                'pitch_status': 'measured' if is_measured_pitch(features['mean_f0']) else 'unvoiced',
                'mean_f0':       round(features['mean_f0'], 1),
                'std_f0':        round(features['std_f0'], 1),
                'mean_rms':      round(features['mean_rms'], 4),
                'speaking_rate': round(features['speaking_rate'], 2),
                'mean_centroid': round(features['mean_centroid'], 0),
                'smoothness':    round(features['smoothness'], 3),
                'flatness':      round(features['flatness'], 4),
            }
            if not llm_failed:
                entry['voice_profile'] = description
            # Checkpoint manifest after each narrator
            try:
                atomic_json_write(manifest, args.manifest, allow_nonatomic_fallback=False)
            except OSError as e:
                print(f"ERROR: unable to checkpoint profiler manifest: {type(e).__name__}", flush=True)
                return 1

        if not llm_failed:
            processed_count += 1

    if not args.dry_run:
        csv_rows = [row for entry in manifest if (row := profile_csv_row(entry)) is not None]
        try:
            atomic_csv_write(csv_rows, args.output_csv)
        except OSError as e:
            print(f"ERROR: unable to write profile CSV: {type(e).__name__}", flush=True)
            return 1
        print(f"\nCSV: {get_safe_file_name(args.output_csv)}")

    print(f"Done: {processed_count} profiles processed, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    install_path_free_excepthook()
    sys.exit(main())

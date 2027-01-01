"""LLM annotation, source alignment state, and checkpointing for alexandria_preparer_rocm_compatible."""

from collections import Counter, deque
import difflib
import gc
from itertools import chain
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback

import numpy as np
import soundfile as sf

import zanoba_preparer_runtime

# Shared alignment primitives (load_source, lexicon, find_best_match, ...).
# Only used when --source is passed; preparer remains zero-dep on this module
# for the legacy ASR-only workflow because nothing in the chunker calls into
# it unless source_state is populated.
import alexandria_alignment as alignment
from alexandria_run_manifest import (
    RunStateError,
    ensure_run_manifest,
    get_file_identity,
    get_sample_path,
    sync_run_directory,
    write_json_atomic,
)
from preparer_numeric_settings import DEFAULT_MIN_SNR
from voicelab_language import normalize_language_code

logger = zanoba_preparer_runtime.logger

# ── Annotation output sanitisation ────────────────────────────────────────────
# These run on the LLM's annotation BEFORE we write it to metadata.jsonl, so
# downstream consumers (alexandria_compare.py and any TTS trainer that
# tokenises on whitespace) don't have to peel the same artefacts apart.
_EMPHASIS_PATTERN = re.compile(r'\*([^*]+)\*')
_DOTS_PATTERN     = re.compile(r'\.{3,}')
_WS_COLLAPSE      = re.compile(r'\s+')


def _sanitize_annotation(text: str) -> str:
    """Clean up common LLM annotation quirks before writing to JSONL.

    1) Multi-word emphasis '*Trull Sengar*' → '*Trull* *Sengar*' so per-word
       prosody markers survive whitespace-tokenisation downstream.
    2) Pad '...' / '....' pause runs so they sit as their own tokens rather
       than fusing into adjacent words ('YOU...*DERONDL*...THE' otherwise
       collapses to one garbled token in any naive parser).
    3) Collapse any doubled whitespace introduced by step 2.
    """
    text = _EMPHASIS_PATTERN.sub(
        lambda m: ' '.join(f'*{w}*' for w in m.group(1).split()) or m.group(0),
        text,
    )
    text = _DOTS_PATTERN.sub(r' \g<0> ', text)
    text = _WS_COLLAPSE.sub(' ', text).strip()
    return text


def get_validated_annotation(annotated_raw, text, source_words, merge_alignment):
    """Admit prosody-only output before optional source-backed word restoration."""
    if alignment.get_annotation_word_tokens(annotated_raw) != alignment.get_annotation_word_tokens(text):
        raise ValueError("Annotation changed spoken words")
    if source_words is not None:
        return merge_alignment.merge_annotations_with_source(annotated_raw, source_words)
    return _sanitize_annotation(annotated_raw)


# ── Chunk-boundary selection ──────────────────────────────────────────────────
def _find_best_cut(word_starts, word_ends, words, chunk_start,
                   min_pause: float = 0.25,
                   lookback_frac: float = 0.30) -> tuple:
    """Pick the cut point for an over-size chunk. Returns
    `(last_word_idx_inclusive, strategy)` where strategy is one of
    'sentence_end', 'pause', 'too_few_words', or 'fallback' — the strategy
    is used by the caller for histogram logging so we can see which
    branch dominates and tune the parameters.

    The chunker previously cut at the first word that crossed the target
    duration — wherever that landed. This helper prefers natural boundaries
    within the last `lookback_frac` of the chunk's accumulated time so the
    emitted WAV ends on a breath/clause/sentence break instead of mid-phrase.

    Preference order:
      1. Word ending in sentence punctuation (.!?) within the lookback
         window — best for TTS coherence, take the LATEST one.
      2. Word followed by the longest pause ≥ `min_pause` seconds in the
         same window — natural breath/clause break.
      3. The final word (the pre-fix behaviour) when neither is available.
    """
    n = len(words)
    if n < 4:
        return n - 1, 'too_few_words'
    chunk_end   = word_ends[-1]
    chunk_dur   = chunk_end - chunk_start
    threshold_t = chunk_end - chunk_dur * lookback_frac

    # 1) Sentence-end cut — walk backward from end, take the latest in window
    for i in range(n - 1, -1, -1):
        if word_ends[i] < threshold_t:
            break
        bare = words[i].rstrip(') ”"\'')
        if bare.endswith(('.', '!', '?')):
            return i, 'sentence_end'

    # 2) Pause cut — largest gap in the window
    best_idx = None
    best_gap = min_pause
    for i in range(n - 1):
        if word_ends[i] < threshold_t:
            continue
        gap = word_starts[i + 1] - word_ends[i]
        if gap >= best_gap:
            best_gap = gap
            best_idx = i
    if best_idx is not None:
        return best_idx, 'pause'

    # 3) Fall back to current behaviour
    return n - 1, 'fallback'


def _build_provisional_entries_for_anchor(word_segments, chunk_size, max_entries=30):
    """Pack the first N chunks' worth of ASR words into the entry shape
    alignment.auto_anchor / alignment.estimate_alignment_quality expect.

    Auto-anchor needs to see actual chunk text to figure out where the audio
    first lines up with the source. But the real chunker hasn't run yet (it
    depends on the source-cursor we're trying to derive). Build provisional
    chunks via the same duration-threshold rule the real chunker uses — no
    pause-aware look-back, no LLM, just enough to feed the anchor.
    """
    entries = []
    current_words = []
    current_start = None
    for word_data in word_segments:
        if "start" not in word_data or "end" not in word_data:
            continue
        word = word_data.get("word", "").strip()
        if not word:
            continue
        if current_start is None:
            current_start = word_data["start"]
        current_words.append(word)
        current_end = word_data["end"]
        if current_end - current_start >= chunk_size:
            entries.append({
                'text':  " ".join(current_words),
                'start': current_start,
                'end':   current_end,
            })
            current_words = []
            current_start = None
            if len(entries) >= max_entries:
                break
    return entries


def _log_word_segment_stats(word_segments, label="ASR word segments"):
    """Summarise the ASR word_segments at INFO so the user has a feel for
    the audio's word density / pause structure before chunking starts.

    Pause percentiles especially matter: if the corpus has lots of >0.5s
    gaps, the pause-aware chunker will produce clean sentence-ending
    chunks; if it's all sub-0.2s gaps (rapid-fire dialogue), most cuts
    will land in the sentence-end or fallback branch.
    """
    if not word_segments:
        logger.info(f"  {label}: empty")
        return

    # Filter to entries that have valid start/end + non-empty word text
    valid = [
        w for w in word_segments
        if 'start' in w and 'end' in w and w.get('word', '').strip()
    ]
    if not valid:
        logger.info(f"  {label}: {len(word_segments)} entries, 0 valid")
        return

    first_t = valid[0]['start']
    last_t  = valid[-1]['end']
    total_t = last_t - first_t

    durations = [w['end'] - w['start'] for w in valid]
    gaps = [
        valid[i + 1]['start'] - valid[i]['end']
        for i in range(len(valid) - 1)
    ]
    gaps = [g for g in gaps if g >= 0]   # filter rare ASR overlaps

    logger.info(f"  {label}: {len(valid):,} words over {total_t:.1f}s "
                f"(rate {len(valid)/max(total_t,1e-9):.1f} words/s)")
    logger.info(f"    ├─ word duration  : median {_percentile(durations, 50):.3f}s, "
                f"p95 {_percentile(durations, 95):.3f}s, max {max(durations):.3f}s")
    if gaps:
        logger.info(f"    ├─ inter-word gap : median {_percentile(gaps, 50):.3f}s, "
                    f"p95 {_percentile(gaps, 95):.3f}s, max {max(gaps):.3f}s")
        long_gaps = sum(1 for g in gaps if g >= 0.5)
        logger.info(f"    └─ pauses ≥ 0.5s  : {long_gaps:,} "
                    f"({100*long_gaps/len(gaps):.1f}% of gaps)")
    else:
        logger.info(f"    └─ inter-word gap : n/a (single word)")


def _percentile(xs, p):
    """Tiny percentile helper used by the end-of-chunker summary."""
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(p / 100.0 * (len(xs) - 1)))))
    return xs[k]


def _build_source_state(source_path: str,
                        source_start: int = None,
                        source_start_text: str = None,
                        no_auto_anchor: bool = False,
                        entries_for_anchor: list = None):
    """Load + clean the source, build the proper-noun lexicon, tokenise into
    parallel display/match word lists, and pick the initial cursor.

    Returns a dict with everything the chunker needs to align ASR chunks
    against the source:
      {
        'orig_display': [...],   # source words, original capitalisation
        'orig_match'  : [...],   # source words, normalised for fuzzy matching
        'cursor'      : N,       # current source-word index
      }

    `entries_for_anchor` should be the first few ASR chunks (already
    available at this point) so we can use auto_anchor to find where the
    audio's prose lines up with the source text. Audio intros (credits,
    narrator notes) often have no source equivalent — the anchor jumps past
    them to the prologue's first real sentence.
    """
    logger.info(f"▶ Loading source for guided chunking: {source_path}")
    try:
        source_text = alignment.load_source(source_path)
    except alignment.EpubMarkupRefusal as error:
        # A source file that the pipeline refuses (unsupported format,
        # undecodable text, or refused EPUB markup such as UTF-32 / leading
        # U+0000) cannot guide chunking (#2448, #4652, #4653, #4669).
        # Name it and exit non-zero instead of a traceback.
        sys.exit(f"Source file cannot be used for guided chunking: {error}")
    source_text = alignment.clean_source_text(source_text)
    logger.info(f"  ├─ Source: {len(source_text):,} characters")

    # Build per-book proper-noun lexicon (character names + recurring
    # capitalised terms). Used by alignment._step_threshold to relax the
    # boundary acceptance bar for ASR-mangled Japanese romanisations like
    # 'coodo'↔'kudou' that sit far below the default 0.55 fuzzy bar.
    proper_nouns = alignment._build_proper_nouns(source_text)
    if proper_nouns:
        sample = ', '.join(sorted(proper_nouns)[:8])
        more = f' +{len(proper_nouns) - 8} more' if len(proper_nouns) > 8 else ''
        logger.info(f"  ├─ {len(proper_nouns)} recurring proper nouns ({sample}{more})")

    orig_display, orig_match = alignment.get_source_word_lists(source_text)
    logger.info(f"  ├─ {len(orig_display):,} source words")

    # Pick initial cursor
    anchor_entry_idx = 0
    if source_start is not None:
        cursor = max(0, min(source_start, len(orig_match)))
        logger.info(f"  └─ Starting at source word {cursor} (--source-start)")
    elif source_start_text:
        pos = alignment.find_text_in_source(source_start_text, orig_match)
        if pos < 0:
            sys.exit(
                f"--source-start-text: could not confidently locate "
                f"{source_start_text!r} in the source. Try a longer or more "
                f"distinctive phrase, or use --source-start N."
            )
        cursor = pos
        logger.info(f"  └─ Starting at source word {cursor} (matched --source-start-text)")
    elif no_auto_anchor:
        cursor = 0
        logger.info(f"  └─ Auto-anchor disabled; starting at source word 0")
    elif entries_for_anchor:
        # Use auto_anchor with the first ~20 chunks to find where the audio's
        # prose lines up with the source. Anchor entries are built from the
        # ASR word_segments accumulated so far (before chunking) — we pack
        # them into the same shape compare's auto_anchor expects.
        anchor_idx, anchor_pos, anchor_ratio = alignment.auto_anchor(
            entries_for_anchor, orig_match
        )
        if anchor_ratio > 0:
            logger.info(f"  └─ Auto-anchor: entry {anchor_idx} → source word {anchor_pos} "
                        f"({anchor_ratio:.1%} match)")
            cursor = anchor_pos
            anchor_entry_idx = anchor_idx
        else:
            logger.warning(f"  └─ Auto-anchor found no confident match in the first "
                           f"{min(20, len(entries_for_anchor))} chunks; starting at word 0")
            cursor = 0
    else:
        cursor = 0
        logger.info(f"  └─ No anchor data; starting at source word 0")

    return {
        'orig_display': orig_display,
        'orig_match':   orig_match,
        'cursor':       cursor,
        'anchor_entry_idx': anchor_entry_idx,
        'proper_nouns': proper_nouns,
    }


def _read_audio_segment(audio_24k_source, start_s, end_s):
    """Read an audio segment by time range from either an in-memory array or a soundfile path."""
    start_samp = max(0, round(start_s * 24000))
    end_samp = round(end_s * 24000)

    if isinstance(audio_24k_source, (str, os.PathLike)):
        with sf.SoundFile(str(audio_24k_source)) as f:
            end_samp = min(end_samp, f.frames)
            if end_samp <= start_samp:
                return np.zeros(0, dtype=np.float32)
            f.seek(start_samp)
            data = f.read(end_samp - start_samp, dtype="float32", always_2d=False)
        return data
    else:
        end_samp = min(end_samp, len(audio_24k_source))
        slice_view = audio_24k_source[start_samp:end_samp]
        if slice_view.dtype != np.float32:
            return slice_view.astype(np.float32)
        return slice_view


def get_annotation_word_pairs(word_segments, resume_point):
    """Yield qualifying words with lookahead across blank/incomplete ASR rows."""
    previous = None
    for index, word in enumerate(word_segments):
        if ('start' not in word or 'end' not in word
                or word['start'] < resume_point or not word.get('word', '').strip()):
            continue
        if previous is not None:
            yield previous[0], previous[1], word
        previous = (index, word)
    if previous is not None:
        yield previous[0], previous[1], None


def get_source_checkpoint_identity(source_state):
    """Bind saved indices to the exact normalized word sequence."""
    if source_state is None:
        return None
    import hashlib
    words = source_state['orig_match']
    digest = hashlib.sha256(json.dumps(words, ensure_ascii=False,
                                      separators=(',', ':')).encode('utf-8')).hexdigest()
    return {'version': 1, 'word_count': len(words), 'words_sha256': digest}


def get_resumed_source_cursor(entries, source_state, source_identity, keep_unaligned=False):
    """Validate durable positions before restoring the final saved cursor."""
    if not entries or source_state is None:
        return None
    cursor = None
    for entry in entries:
        saved = entry.get('source_position')
        if 'source_position' not in entry:
            cursor = None
            continue
        if (not isinstance(saved, dict) or saved.get('identity') != source_identity
                or not isinstance(saved.get('identity'), dict)
                or type(saved['identity'].get('version')) is not int
                or type(saved['identity'].get('word_count')) is not int):
            raise RunStateError('Source checkpoint word sequence does not match this source')
        cursor = saved.get('cursor')
        if type(cursor) is not int or not 0 <= cursor <= source_identity['word_count']:
            raise RunStateError('Source checkpoint cursor is outside the source word sequence')
    if cursor is None:
        # In strict source mode every saved text came from an accepted source
        # span. A unique exact match can recover its end without fuzzy guesses.
        # keep-unaligned permits ASR-only text, so this proof does not apply.
        words = alignment.to_words(entries[-1]['text'])
        source = source_state['orig_match']
        matches = []
        if words and not keep_unaligned:
            for start in range(len(source) - len(words) + 1):
                if source[start:start + len(words)] == words:
                    matches.append(start + len(words))
                    if len(matches) > 1:
                        break
        if len(matches) != 1:
            raise RunStateError(
                'Legacy source checkpoint has no unique exact source position; '
                'preserve dataset_temp and recover its source cursor explicitly '
                'before resuming, or use --force to start over')
        cursor = matches[0]
        logger.warning('Recovered legacy source cursor from a unique exact saved source span')
    return cursor


def _load_existing_checkpoint(temp_dir):
    """Read existing metadata.jsonl checkpoint and return (entries, resume_time, next_segment_idx).

    Tolerates a truncated/corrupt trailing line (common after power loss while
    line-buffered append was in flight): keeps the good prefix and stops at
    the first bad line. Anything after a bad line is suspect — the file may be
    fsync-ordered with later writes that landed after a gap — so we discard
    the tail rather than trying to recover it.

    Critically: if a bad line is found, the checkpoint file is immediately
    rewritten with only the good prefix. Without this, every subsequent resume
    would hit the same bad line, truncate at the same point, and sweep the
    newly-appended WAVs — making recovery impossible after repeated crashes.
    """
    checkpoint_path = os.path.join(temp_dir, "metadata.jsonl")
    entries = []
    if not os.path.exists(checkpoint_path):
        return entries, 0.0, 0

    good_lines = []
    truncated = False
    previous_idx = -1
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    if not isinstance(entry, dict):
                        raise RunStateError('entry is not an object')
                    name = entry.get('audio_filepath')
                    wav_path = get_sample_path(temp_dir, name)
                    segment_idx = int(name[len('sample_'):-len('.wav')])
                    if segment_idx <= previous_idx:
                        raise RunStateError('sample indices are not increasing')
                    for field in ('start', 'end', 'duration'):
                        value = entry.get(field)
                        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                            raise RunStateError(f'{field} is not finite numeric data')
                    if entry['start'] < 0 or entry['end'] < entry['start'] or entry['duration'] < 0:
                        raise RunStateError('invalid sample timeline')
                    if not isinstance(entry.get('text'), str):
                        raise RunStateError('sample text is not a string')
                    if not wav_path.is_file():
                        raise RunStateError(f'referenced sample WAV is missing: {wav_path}')
                    entry = dict(entry)
                    entry['wav_path'] = str(wav_path)
                    entries.append(entry)
                    previous_idx = segment_idx
                    good_lines.append(raw if raw.endswith("\n") else raw + "\n")
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Checkpoint line {line_no} unparseable ({e}); "
                        f"keeping {len(entries)} good entries and stopping."
                    )
                    truncated = True
                    break
                except (RunStateError, KeyError, TypeError, ValueError, OverflowError) as e:
                    raise RunStateError(f'Checkpoint line {line_no} is unsafe: {e}') from e
    except RunStateError:
        raise
    except Exception as e:
        raise RunStateError(f'Could not read checkpoint {checkpoint_path}: {e}') from e

    if truncated:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=temp_dir,
                                             prefix=".metadata-repair-", delete=False) as f:
                temporary = f.name
                f.writelines(good_lines)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, checkpoint_path)
            sync_run_directory(temp_dir)
            logger.info(f"  Checkpoint rewritten to {len(entries)} good entries (corrupt tail removed)")
        except Exception as e:
            raise RunStateError(
                f'Could not rewrite checkpoint after truncation: {e}') from e
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.remove(temporary)

    if not entries:
        return [], 0.0, 0

    resume_time = max(e['end'] for e in entries)
    next_idx = previous_idx + 1

    return entries, resume_time, next_idx


def _sweep_orphan_wavs(temp_dir, next_segment_idx):
    """Delete sample_NNNN.wav files at or above next_segment_idx.

    These are WAVs written before the matching metadata entry was committed
    (or before its kernel buffer flushed). Without this sweep, a multi-resume
    sequence can leave high-index orphan WAVs in dataset_temp/ that get
    packaged into the final ZIP with no metadata pointing at them.
    """
    if not os.path.isdir(temp_dir):
        return 0
    removed = 0
    for name in os.listdir(temp_dir):
        if not (name.startswith("sample_") and name.endswith(".wav")):
            continue
        try:
            idx = int(name[len("sample_"):-len(".wav")])
        except ValueError:
            continue
        if idx >= next_segment_idx:
            try:
                os.remove(os.path.join(temp_dir, name))
                removed += 1
            except Exception as e:
                logger.warning(f"Failed to remove orphan {name}: {e}")
    if removed:
        msg = f"  ├─ Swept {removed} orphan WAV(s) at idx ≥ {next_segment_idx}"
        if removed > 1:
            logger.warning(msg + " — unexpectedly large; verify next_segment_idx is correct")
        else:
            logger.info(msg)
    return removed


LLM_REQUESTED_GPU_LAYERS = 99


def _load_llm(model_path):
    """Load a GGUF LLM via llama-cpp-python, requesting GPU offload.

    `verbose=True` surfaces llama-cpp's own offload count
    (e.g. `offloaded 65/65 layers to GPU`) into stderr so we can verify
    whether the model actually landed on GPU or silently fell back.

    NOTE: do NOT call torch.cuda.empty_cache() / synchronize() before this.
    On ROCm those calls leave the device in a state where llama-cpp's
    ggml_cuda_init() reports "no ROCm-capable device is detected" and
    falls back to pure CPU — observed regressing per-chunk from ~11s
    (partial GPU) to ~13s (no GPU). Just delete the GC-eligible Python
    refs to Wav2Vec2 (already done in the caller) and let HIP keep the
    device context warm.
    """
    logger.debug(f"Loading GGUF model from: {model_path}")
    gc.collect()  # let dead Wav2Vec2 tensor refs drop without touching torch.cuda
    try:
        llm = zanoba_preparer_runtime.Llama(
            model_path=model_path,
            n_gpu_layers=LLM_REQUESTED_GPU_LAYERS,   # explicit count > total; -1 was misinterpreted on some HIP builds
            n_ctx=8192,
            verbose=True,      # let llama-cpp's own "offloaded N/M layers" line into the log
        )
    except BrokenPipeError:
        # llama_cpp prints system info to stderr during init; if stderr is
        # piped (e.g. | tee | head), the pipe may close before the print
        # completes. Retry with verbose=False — the model still loads fine.
        logger.debug("BrokenPipeError during Llama init (stderr pipe closed); retrying with verbose=False")
        llm = zanoba_preparer_runtime.Llama(
            model_path=model_path,
            n_gpu_layers=LLM_REQUESTED_GPU_LAYERS,
            n_ctx=8192,
            verbose=False,
        )
    logger.info(f"✓ LLM loaded: {os.path.basename(model_path)}")
    if hasattr(llm, 'n_gpu_layers'):
        logger.info(f"  └─ Requested GPU layers: {llm.n_gpu_layers}")

    # Verify model responsiveness; completion alone does not prove GPU offload.
    logger.debug("Verifying model responsiveness with test prompt...")
    llm.create_chat_completion(
        messages=[{"role": "user", "content": "test"}],
        max_tokens=1
    )
    logger.info(f"✓ Model responsiveness verified")
    return llm


# System prompt tuned for terse, structured TTS annotation output.
# Works well with instruction-following models (Qwen, Llama Instruct, Gemma Instruct).
TTS_ANNOTATION_SYSTEM_PROMPT = (
    "You are a TTS annotation tool. Given a text segment from an audiobook, "
    "output ONLY the annotated text with these markers and nothing else:\n"
    "- Pauses: use ... for natural pauses, .... for longer pauses\n"
    "- Emphasis: wrap stressed words in *asterisks*\n"
    "- Tone: punctuation conveys prosody (?, !, ,, .)\n"
    "Output the annotated text directly with no preamble, no explanation, "
    "no alternatives, no quotation marks around the output."
)

# System prompt for batch annotation mode (multiple chunks per LLM call).
# Returns a JSON array of annotated texts.
TTS_ANNOTATION_BATCH_SYSTEM_PROMPT = (
    "You are a TTS annotation tool. You will be given numbered text segments.\n"
    "For EACH segment, add these markers:\n"
    "- Pauses: ... for short pauses, .... for longer pauses\n"
    "- Emphasis: *asterisks* around stressed words\n"
    "- Tone: use ?, !, ,, . to convey prosody\n\n"
    "CRITICAL: You MUST return a valid JSON array of strings, one annotated text per segment.\n"
    "The array must have exactly the same number of elements as input segments.\n"
    "Example output: [\"*Sherlock* looked at the clock...\", \"The room was silent....\", \"*Watson* entered quietly!\"]\n"
    "Return ONLY the JSON array. Do NOT include explanations, code blocks, or any other text."
)


def _annotate_batch(llm, batch_data, alignment, batch_size, timing, stats):
    """Annotate a batch of chunks with a single LLM call.

    batch_data: list of dicts with keys: text, ctx, segment_idx, source_words_for_merge, audio_slice, etc.
    Returns list of (segment_idx, annotated_text) tuples.
    Falls back to per-chunk annotation if batch parsing fails.
    """
    if batch_size <= 1 or len(batch_data) == 1:
        # Single chunk — use per-chunk mode
        return None  # Signal caller to use per-chunk path

    # Build batch prompt
    segments_text = []
    for i, item in enumerate(batch_data):
        ctx = item.get("ctx", "")
        prefix = f"Previous context: {ctx}\n\n" if ctx else ""
        segments_text.append(f"{i+1}. {prefix}Annotate this segment:\n{item['text']}")

    user_prompt = "\n\n".join(segments_text)

    try:
        t0_llm = time.monotonic()
        response = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": TTS_ANNOTATION_BATCH_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=512 * batch_size,
            temperature=0.3,
        )
        timing['llm_infer'] += time.monotonic() - t0_llm
        raw_output = response["choices"][0]["message"]["content"].strip()

        # Extract JSON array from output (handle markdown code blocks, extra text)
        annotations = []

        # Try to find JSON array in output
        json_match = None
        if raw_output.startswith("["):
            json_match = raw_output
            # IMPROVEMENT B: Try to extract [first..last] in case there's trailing text
            try:
                json.loads(json_match)
            except json.JSONDecodeError:
                try:
                    end = json_match.rindex("]") + 1
                    json_match = json_match[:end]
                except ValueError:
                    json_match = None
        elif "```" in raw_output:
            # Extract from code block
            parts = raw_output.split("```")
            for part in parts:
                candidate = part.strip()
                if candidate.startswith("json"):
                    candidate = candidate[4:].strip()
                if candidate.startswith("["):
                    json_match = candidate
                    try:
                        json.loads(json_match)
                    except json.JSONDecodeError:
                        try:
                            end = json_match.rindex("]") + 1
                            json_match = json_match[:end]
                        except ValueError:
                            json_match = None
                    break
        elif "[" in raw_output:
            # Find first [ and last ]
            start = raw_output.index("[")
            end = raw_output.rindex("]") + 1
            json_match = raw_output[start:end]

        if json_match:
            try:
                parsed = json.loads(json_match)
                if isinstance(parsed, list):
                    annotations = parsed
            except json.JSONDecodeError:
                pass

        # If JSON parsing failed, try numbered format as fallback
        if not annotations:
            lines = raw_output.split("\n")
            numbered = {}
            for line in lines:
                match = re.match(r"^\s*(\d+)[\.\)]\s*(.+)$", line)
                if match:
                    num = int(match.group(1))
                    text = match.group(2).strip()
                    if not 1 <= num <= len(batch_data) or num in numbered:
                        raise ValueError(f"Invalid or duplicate annotation number: {num}")
                    numbered[num] = text
            if set(numbered) == set(range(1, len(batch_data) + 1)):
                annotations = [numbered[num] for num in range(1, len(batch_data) + 1)]

        if len(annotations) != len(batch_data):
            raise ValueError(f"Expected {len(batch_data)} annotations, got {len(annotations)}. Output: {raw_output[:200]}")

        if any(not isinstance(annotation, str) or not annotation.strip()
               for annotation in annotations):
            raise ValueError("Batch annotations must be nonempty strings")

        # Process each annotation only after the whole response is validated.
        results = []
        sanitize_changed = 0
        for item, annotated_raw in zip(batch_data, annotations):
            t0_sanitize = time.monotonic()
            annotated = get_validated_annotation(
                annotated_raw, item["text"], item.get("source_words_for_merge"), alignment)
            timing['sanitize'] += time.monotonic() - t0_sanitize

            results.append((item["segment_idx"], annotated))
            if annotated != annotated_raw:
                sanitize_changed += 1

        stats['llm_success'] += len(results)
        stats['sanitize_changed'] += sanitize_changed
        return results

    except Exception as e:
        stats['llm_batch_fail'] = stats.get('llm_batch_fail', 0) + 1
        logger.warning(f"Batch annotation failed ({len(batch_data)} chunks), falling back to per-chunk: {e}")
        logger.debug(f"llm-batch-fail: {traceback.format_exc()}")
        return None  # Signal caller to use per-chunk fallback


def _save_chunk_metadata(item, annotated, character, narrator_style, book_title,
                         metadata, checkpoint_file, stats, timing, segment_idx, temp_dir,
                         language=None):
    """Save audio WAV and write metadata for a single chunk.
    
    Used by both per-chunk and batch annotation modes.
    """
    audio_slice = item["audio_slice"]
    chunk_word_data = item["chunk_word_data"]
    current_start = item["current_start"]
    chunk_end_time = item["chunk_end_time"]
    actual_duration = len(audio_slice) / 24000.0
    expected_duration = chunk_end_time - current_start
    if abs(actual_duration - expected_duration) > 0.1:
        stats['audio_short'] += 1
        logger.warning(
            f"audio slice mismatch idx={segment_idx} "
            f"expected {expected_duration:.3f}s got {actual_duration:.3f}s "
            f"(req {current_start:.3f}-{chunk_end_time:.3f}s)"
        )

    if len(audio_slice) > 0:
        stats['chunk_durations'].append(actual_duration)
        timing['kept_chunks'] += 1
        seg_name = f"sample_{segment_idx:04d}.wav"
        wav_path = os.path.join(temp_dir, seg_name)
        t0_wav = time.monotonic()
        sf.write(wav_path, audio_slice, 24000)
        wav_fd = os.open(wav_path, os.O_RDWR)
        try:
            os.fsync(wav_fd)
        finally:
            os.close(wav_fd)
        sync_run_directory(temp_dir)
        timing['wav_write'] += time.monotonic() - t0_wav

        entry = {
            "audio_filepath": seg_name,
            "text": annotated,
            "duration": actual_duration,
            "start": current_start,
            "end": chunk_end_time,
            "speaker": Counter(w.get("speaker", "UNKNOWN") for w in chunk_word_data).most_common(1)[0][0],
            "speaker_labels": sorted({w.get("speaker", "UNKNOWN") for w in chunk_word_data}, key=str),
            "wav_path": wav_path,
        }
        if item.get('source_position') is not None:
            entry['source_position'] = item['source_position']
        # Enrichment is chunk-level metadata copied onto each reconstructed
        # word. Collapse it back to one value per saved audio chunk.
        for key in ("speaker_attribution", "emotional_tone"):
            value = next((w.get(key) for w in chunk_word_data
                          if w.get(key) and w.get(key) != "N/A"), None)
            if value:
                entry[key] = value
        enriched_style = next((w.get("narration_style") for w in chunk_word_data
                               if w.get("narration_style") and w.get("narration_style") != "N/A"), None)
        if character:
            entry["character"] = character
        if narrator_style:
            entry["narrator_style"] = narrator_style
        elif enriched_style:
            entry["narrator_style"] = enriched_style
        if book_title:
            entry["book_title"] = book_title
        recorded_lang = normalize_language_code(language) if language else None
        if recorded_lang:
            entry["language"] = recorded_lang
        metadata.append(entry)

        checkpoint_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        checkpoint_file.flush()
        os.fsync(checkpoint_file.fileno())


def apply_wave_tags(wav_path, entry):
    """Set one value per ID3 frame so resumed tagging is idempotent."""
    import mutagen.wave
    import mutagen.id3

    audio_tags = mutagen.wave.WAVE(wav_path)
    if audio_tags.tags is None:
        audio_tags.add_tags()
    if entry.get('book_title'):
        audio_tags.tags.setall('TALB', [mutagen.id3.TALB(
            encoding=3, text=entry['book_title'])])
    if entry.get('character'):
        audio_tags.tags.setall('TPE1', [mutagen.id3.TPE1(
            encoding=3, text=entry['character'])])
    if entry.get('narrator_style'):
        audio_tags.tags.setall('COMM', [mutagen.id3.COMM(
            encoding=3, text=entry['narrator_style'], lang='eng', desc='')])
    audio_tags.tags.setall('TIT2', [mutagen.id3.TIT2(
        encoding=3, text=entry['audio_filepath'])])
    audio_tags.save()


def _calculate_chunk_snr(chunk_audio: np.ndarray) -> float:
    """Calculate the Signal-to-Noise Ratio (SNR) for an audio chunk.

    Uses a pure-numpy approach: signal power = mean of squared samples,
    noise power = mean energy of quietest 10% of 2048-sample blocks.
    Avoids librosa.util.frame() which creates expensive 2D arrays.
    """
    if chunk_audio.size == 0:
        return -100.0  # Represents silent or empty chunk

    signal_power = np.mean(chunk_audio ** 2)
    if signal_power == 0:
        return -100.0

    # Block-based noise estimation (2048-sample blocks)
    block_size = 2048
    n_blocks = len(chunk_audio) // block_size
    if n_blocks == 0:
        return 100.0  # Too short to estimate noise

    # Compute per-block energy efficiently using reshape (no loop, no 2D copy)
    n_samples = n_blocks * block_size
    blocks = chunk_audio[:n_samples].reshape(n_blocks, block_size)
    block_energies = np.mean(blocks ** 2, axis=1)

    # Noise = mean energy of quietest 10% of blocks
    n_quiet = max(1, int(len(block_energies) * 0.1))
    noise_power = np.mean(np.partition(block_energies, n_quiet)[:n_quiet])

    if noise_power <= 0:
        return 100.0  # No detectable noise

    return 10 * np.log10(signal_power / noise_power)

def _check_llm_fail_rate(stats):
    """Fail loud (once) if the LLM-annotation failure rate crosses 50% of
    chunks processed so far - a dead/misconfigured LLM server would otherwise
    silently fill the dataset with unannotated raw text, indistinguishable
    from a healthy run except for per-chunk warnings buried in the log. Does
    not abort the run: annotation failure isn't fatal, the raw-text fallback
    is still a usable degraded result. See FIXED.md F-116."""
    total = stats['llm_success'] + stats['llm_fail']
    if total >= 20 and not stats.get('llm_fail_rate_warned') and stats['llm_fail'] / total > 0.5:
        stats['llm_fail_rate_warned'] = True
        logger.error(
            f"⚠ LLM annotation failure rate is {stats['llm_fail']}/{total} "
            f"({stats['llm_fail'] / total:.0%}) - the LLM server may be down "
            f"or misconfigured. The run will continue (chunks fall back to "
            f"unannotated raw text) but check the LLM connection."
        )


def get_average_word_confidence(word_segments):
    """Average ASR word confidence, refusing values the filter cannot read.

    Hardening, not a user-visible crash fix: annotate_chunks verifies the ASR
    artifact's sha256 before reading it (is_verified_artifact), so an edited
    file is refused earlier. The remaining source is an ASR provider whose
    confidence get_validated_word_segments does not check. A boolean, string,
    None, NaN or an integer too large for float() would otherwise become an
    opaque TypeError/OverflowError or a NaN that silently passes the
    ``< min_confidence`` test; the caller drops the chunk instead so a corrupt
    value cannot stand in for a quality measurement.

    Valid values are averaged exactly as before: np.mean over the original
    validated values, so integer and numpy dtypes keep their base behaviour
    (an empty list still yields 1.0).
    """
    values = []
    for index, segment in enumerate(word_segments):
        value = segment.get("confidence", 1.0)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(
                f"ASR word segment {index} has non-numeric confidence")
        try:
            finite = math.isfinite(float(value))
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(
                f"ASR word segment {index} has non-finite confidence")
        values.append(value)
    return np.mean(values) if values else 1.0


def annotate_chunks(word_segments, model_path, chunk_size, audio_24k_source,
                    resume=False, audio_source_path=None, fallback_model_path=None,
                    source_state=None, source_threshold=0.65, keep_unaligned=False,
                    min_chunk_duration=2.0, min_confidence=0.85, min_snr=DEFAULT_MIN_SNR,
                    book_title=None, character=None, narrator_style=None,
                    batch_size=1, run_identity=None, summary_output=None,
                    language=None):
    """Create and annotate chunks with periodic checkpointing and resume support.

    audio_24k_source: either a numpy array (in-memory) or a path to a 24kHz WAV file.
    audio_source_path: the original input audio path, used to validate resume safety.
    fallback_model_path: optional secondary GGUF to load if model_path fails.

    source_state: when provided (from --source), each chunk is fuzzy-aligned
    against the source text BEFORE the LLM annotates. High-confidence matches
    (>= source_threshold) have their text replaced with the source's spelling
    so character names and dialect spellings come out correct. Below-threshold
    chunks are dropped (audio-only material) unless keep_unaligned=True.
    Pass None to run the pre-source legacy ASR-only flow with no behaviour
    change.
    """
    temp_dir = "dataset_temp"
    os.makedirs(temp_dir, exist_ok=True)
    checkpoint_path = os.path.join(temp_dir, "metadata.jsonl")

    if run_identity is None:
        raise RunStateError('Annotation requires a validated run identity')
    ensure_run_manifest(temp_dir, run_identity, fresh=False)

    source_identity = get_source_checkpoint_identity(source_state)
    if resume:
        existing_entries, resume_time, next_segment_idx = _load_existing_checkpoint(temp_dir)
        restored_cursor = get_resumed_source_cursor(existing_entries, source_state, source_identity, keep_unaligned)
        if restored_cursor is not None:
            source_state['cursor'] = restored_cursor
        if existing_entries:
            logger.info(f"▶ Resuming from checkpoint: {len(existing_entries)} segments already processed")
            logger.info(f"  ├─ Run identity verified: {audio_source_path}")
            logger.info(f"  ├─ Resume time: {resume_time:.2f}s")
            logger.info(f"  ├─ Next segment index: {next_segment_idx}")
            _sweep_orphan_wavs(temp_dir, next_segment_idx)
            logger.info(f"  └─ Resume state clean")
        else:
            logger.info("▶ --resume specified but no checkpoint found, starting fresh")
            _sweep_orphan_wavs(temp_dir, 0)  # wipe any stale WAVs from a prior run
            existing_entries, resume_time, next_segment_idx = [], 0.0, 0
    else:
        if os.path.exists(checkpoint_path):
            logger.warning(
                f"▶ Discarding unfinished annotation checkpoint for {audio_source_path}; "
                "pass --resume to continue it."
            )
        for name in os.listdir(temp_dir):
            if name in ('metadata.jsonl', 'rejected_chunks.jsonl') or re.fullmatch(r'sample_[0-9]+\.wav', name):
                path = os.path.join(temp_dir, name)
                if os.path.isdir(path) and not os.path.islink(path):
                    raise RunStateError(f'Generated path is unexpectedly a directory: {path}')
                os.remove(path)
        existing_entries, resume_time, next_segment_idx = [], 0.0, 0

    remaining_word_pairs = get_annotation_word_pairs(word_segments, resume_time)
    first_word_pair = next(remaining_word_pairs, None)
    annotation_word_pairs = chain(
        (first_word_pair,) if first_word_pair is not None else (),
        remaining_word_pairs,
    )
    llm = None
    active_model_path = model_path
    if first_word_pair is not None:
        logger.info("▶ Loading LLM for annotations...")
        logger.info(f"  ├─ Primary model: {os.path.basename(model_path)}")
        if fallback_model_path:
            logger.info(f"  ├─ Fallback model: {os.path.basename(fallback_model_path)}")
        logger.info(f"  ├─ Requested GPU layers: {LLM_REQUESTED_GPU_LAYERS} (actual offload reported by llama-cpp)")
        logger.info("  └─ Checkpoint: fsync per chunk (durable across power loss)")

        try:
            llm = _load_llm(model_path)
        except Exception as primary_err:
            logger.error(f"✗ Failed to load primary model {model_path}: {primary_err}")
            logger.debug(traceback.format_exc())
            if fallback_model_path and os.path.exists(fallback_model_path):
                logger.warning(f"▶ Falling back to: {fallback_model_path}")
                try:
                    llm = _load_llm(fallback_model_path)
                    active_model_path = fallback_model_path
                except Exception as fallback_err:
                    logger.error(f"✗ Fallback model also failed: {fallback_err}")
                    logger.debug(traceback.format_exc())
                    raise
            else:
                raise

        zanoba_preparer_runtime.log_gpu_stats(f"after LLM load ({os.path.basename(active_model_path)})")

    else:
        logger.info("No annotation words remain; reusing validated checkpoint audio")

    # ── Detailed timing instrumentation ──────────────────────────────────────
    # Track where time is spent per chunk to identify optimization opportunities.
    # Logged every 100 chunks and at the end of annotation.
    timing = {
        'audio_read': 0.0,      # _read_audio_segment for SNR check
        'snr_calc': 0.0,        # _calculate_chunk_snr
        'alignment': 0.0,       # source-guided alignment (3 tiers)
        'llm_infer': 0.0,       # LLM create_chat_completion
        'sanitize': 0.0,        # _sanitize_annotation or merge_with_source
        'wav_write': 0.0,       # sf.write + fsync
        'batch_tag': 0.0,       # batch mutagen tagging (post-loop)
        'dropped_chunks': 0,    # chunks dropped before LLM
        'kept_chunks': 0,       # chunks that went through full pipeline
    }

    # ── Batch annotation buffer ─────────────────────────────────────────────
    # When batch_size > 1, collect chunks here and annotate them together.
    logger.info(f"  ├─ Batch size       : {batch_size} {'(batch mode)' if batch_size > 1 else '(per-chunk mode)'}")
    batch_buffer = [] if batch_size > 1 else None
    batch_started_at = None

    # ── Pre-chunk diagnostic: word density, gap distribution ─────────────────
    # Lets the user see what kind of audio they're working with before the
    # 60+ hour annotation starts. If gaps are uniformly tiny, expect the
    # pause-cut branch to be useless and most chunks to fall back. If gaps
    # span a wide range, expect sentence-end and pause cuts to dominate.
    _log_word_segment_stats(word_segments, label="ASR word segments")
    logger.info(f"  ├─ Source mode    : {'enabled' if source_state else 'disabled (ASR-only)'}")
    if source_state:
        logger.info(f"  ├─ Threshold      : {source_threshold:.2f} "
                    f"({'keep-unaligned' if keep_unaligned else 'strict-drop'})")
        logger.info(f"  └─ Initial cursor : source word {source_state['cursor']}")

    # ── Per-run summary metrics (logged at the end of annotate_chunks) ───────
    stats = {
        'cut_strategy':    Counter(),   # which look-back path picked the cut
        'source_action':   Counter(),   # 'replace' / 'keep_asr' / 'dropped' / 'dropped_short' / 'deduplicated' / 'dropped_low_quality'
        'llm_success':     0,
        'llm_fail':        0,
        'llm_batch_fail':  0,
        'sanitize_changed':0,           # times _sanitize_annotation altered text
        'chunk_durations': [],          # for end-of-run distribution stats
        'audio_short':     0,           # times audio slice was shorter than expected
        'reanchor_backward': 0,         # large backward re-anchor jumps (source/audio mismatch signal)
        'realign_events':  0,
        'reanchor_events': 0,
    }

    metadata = list(existing_entries)
    segment_idx = next_segment_idx
    current_words = []
    current_word_starts = []   # parallel to current_words — for pause-aware cuts
    current_word_ends   = []   # parallel to current_words — for pause-aware cuts
    current_start = resume_time  # Start fresh after the resume point
    context = deque(maxlen=5)

    # Pre-populate context from last 5 resumed entries for continuity
    for prior in metadata[-5:]:
        context.append(prior.get("text", ""))

    prev_raw_text = context[-1] if context else ""
    prev_raw_speaker = existing_entries[-1].get("speaker", "UNKNOWN") if existing_entries else None

    def apply_annotation_batch(start_index):
        """Annotate and durably save one full or partial buffered batch."""
        count = len(batch_buffer)
        batch_results = _annotate_batch(
            llm, batch_buffer, alignment, count, timing, stats
        )
        for i, item in enumerate(batch_buffer):
            idx = start_index + i
            annotated = None
            if batch_results is not None and i < len(batch_results):
                annotated = batch_results[i][1]
            if annotated is None:
                ctx_fallback = " ".join(list(context)[-2:]) if context else ""
                user_prompt = f"Previous context: {ctx_fallback}\n\nAnnotate this segment:\n{item['text']}" if ctx_fallback else f"Annotate this segment:\n{item['text']}"
                try:
                    response = llm.create_chat_completion(
                        messages=[
                            {"role": "system", "content": TTS_ANNOTATION_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        max_tokens=512,
                        temperature=0.3,
                    )
                    annotated_raw = response["choices"][0]["message"]["content"].strip()
                    if not annotated_raw:
                        raise RuntimeError("LLM returned an empty response")
                    annotated = get_validated_annotation(
                        annotated_raw, item["text"], item.get("source_words_for_merge"), alignment)
                    stats['llm_success'] += 1
                except Exception as e:
                    stats['llm_fail'] += 1
                    _check_llm_fail_rate(stats)
                    logger.warning(f"Batch fallback LLM failed for chunk {idx}: {e}")
                    annotated = item["text"]

            _save_chunk_metadata(
                item, annotated, character, narrator_style, book_title,
                metadata, checkpoint_file, stats, timing, idx, temp_dir,
                language=language,
            )
            context.append(item["text"])
        batch_buffer.clear()
        return count

    total_words = len(word_segments)
    logger.info(f"▶ Creating and annotating chunks (target: {chunk_size}s per chunk)...")
    logger.info(f"  Processing {total_words} word segments...")

    # Estimate based on remaining audio
    estimated_chunks_total = max(1, int((len(word_segments) / 12) * (chunk_size / 10)))
    estimated_chunks_remaining = max(1, estimated_chunks_total - segment_idx)
    logger.info(f"  ├─ Estimated total chunks: ~{estimated_chunks_total}")
    if segment_idx > 0:
        logger.info(f"  ├─ Already completed: {segment_idx}")
        logger.info(f"  └─ Remaining to process: ~{estimated_chunks_remaining}")
    else:
        logger.info(f"  └─ Initial ETA will appear after first chunk completes")
    zanoba_preparer_runtime.log_gpu_stats("before annotation loop")

    annotation_start_time = time.monotonic()
    chunk_times = deque(maxlen=20)  # rolling window for dynamic ETA

    # Open checkpoint in line-buffered mode (buffering=1) so each entry hits
    # the kernel buffer immediately, then fsync per chunk so power loss can't
    # lose work the code thinks was persisted. fsync is ~10-50ms on SSD vs
    # ~12s per chunk, so the overhead is <0.5%.
    checkpoint_file = open(checkpoint_path, "a", encoding="utf-8", buffering=1)

    started = False  # True once we've consumed the first qualifying word

    try:
        for idx, word_data, next_word_data in annotation_word_pairs:
            word_start_time = word_data["start"]
            word = word_data["word"].strip()

            # Pin chunk start to the first qualifying word so resumed runs
            # don't include leading silence between resume_point and the first word.
            if not started:
                current_start = word_start_time
                started = True

            current_words.append(word_data)
            current_word_starts.append(word_start_time)
            current_word_ends.append(word_data["end"])
            current_end = word_data["end"]
            duration = current_end - current_start

            is_final = next_word_data is None
            is_speaker_turn = (next_word_data is not None
                               and next_word_data.get('speaker', 'UNKNOWN')
                               != word_data.get('speaker', 'UNKNOWN'))
            
            # ── Smart Clip Length ───────────────────────────────────────────────
            # Dynamically split on natural speech boundaries instead of rigid caps.
            # Start evaluating boundaries at 70% of target chunk size. If we don't
            # find a natural break by 150%, force a cut using the lookback heuristic.
            target_dur = chunk_size * 0.70
            max_dur = chunk_size * 1.50
            
            is_good_break = False
            cut_strategy = None
            
            if duration >= target_dur and not is_final:
                bare_word = word.rstrip(') ”"\'')
                if bare_word.endswith(('.', '!', '?')):
                    is_good_break = True
                    cut_strategy = 'sentence_end'
                elif idx < len(word_segments) - 1:
                    next_start = word_segments[idx + 1].get("start", current_end)
                    if next_start - current_end >= 0.4:
                        is_good_break = True
                        cut_strategy = 'pause'

            if is_final or is_speaker_turn or is_good_break or duration >= max_dur:
                if is_final:
                    cut_at = len(current_words) - 1
                    cut_strategy = 'is_final'
                elif is_speaker_turn:
                    cut_at = len(current_words) - 1
                    cut_strategy = 'speaker_turn'
                elif is_good_break:
                    cut_at = len(current_words) - 1
                else:
                    cut_at, cut_strategy = _find_best_cut(
                        current_word_starts, current_word_ends,
                        [w['word'] for w in current_words], current_start,
                    )
                stats['cut_strategy'][cut_strategy] += 1
                if is_speaker_turn:
                    started = False

                chunk_word_data = current_words[:cut_at + 1]
                chunk_words    = [w['word'] for w in chunk_word_data]
                chunk_end_time = current_word_ends[cut_at]
                chunk_duration = chunk_end_time - current_start
                trimmed_tail   = len(current_words) - 1 - cut_at  # words carried forward
                logger.debug(
                    f"chunk-emit idx={segment_idx} "
                    f"t={current_start:.2f}-{chunk_end_time:.2f}s "
                    f"dur={chunk_duration:.2f}s words={len(chunk_words)} "
                    f"cut={cut_strategy} carry_tail={trimmed_tail}"
                )

                # Always define these for the current chunk BEFORE the >=1.0s
                # block: the rejected-chunk logging further down also runs for
                # sub-1.0s chunks (outside that block), so leaving them unset
                # NameErrors on the first sub-1s chunk and reads the previous
                # chunk's values on later ones.
                text = " ".join(chunk_words)
                drop_chunk = False
                reason_rejected = None

                if chunk_words and chunk_duration >= 1.0:
                    chunk_t0 = time.monotonic()

                    # 1. Quality Filtering: Check duration
                    if chunk_duration < min_chunk_duration:
                        drop_chunk = True
                        reason_rejected = f"too_short ({chunk_duration:.2f}s < {min_chunk_duration}s)"
                        stats['source_action']['dropped_short'] += 1
                        logger.info(f"  ↪ DROPPED chunk at {current_start:.2f}s (too short: {chunk_duration:.2f}s)")
                    
                    if not drop_chunk:
                        # Read audio for confidence and SNR checks
                        t0 = time.monotonic()
                        audio_slice = _read_audio_segment(audio_24k_source, current_start, chunk_end_time)
                        timing['audio_read'] += time.monotonic() - t0

                        # Check confidence
                        try:
                            avg_confidence = get_average_word_confidence(
                                chunk_word_data)
                        except ValueError as confidence_error:
                            drop_chunk = True
                            reason_rejected = f"invalid_confidence ({confidence_error})"
                            stats['source_action']['dropped_low_quality'] += 1
                            timing['dropped_chunks'] += 1
                            logger.warning(
                                f"  ↪ DROPPED chunk at {current_start:.2f}s "
                                f"({reason_rejected})")
                        else:
                            if avg_confidence < min_confidence:
                                drop_chunk = True
                                reason_rejected = f"low_confidence ({avg_confidence:.2f} < {min_confidence})"
                                stats['source_action']['dropped_low_quality'] += 1
                                timing['dropped_chunks'] += 1
                                logger.info(f"  ↪ DROPPED chunk at {current_start:.2f}s ({reason_rejected})")

                        # Check SNR
                        if not drop_chunk:
                            t0 = time.monotonic()
                            snr = _calculate_chunk_snr(audio_slice)
                            timing['snr_calc'] += time.monotonic() - t0
                            if snr < min_snr:
                                drop_chunk = True
                                reason_rejected = f"low_snr ({snr:.1f}dB < {min_snr}dB)"
                                stats['source_action']['dropped_low_quality'] += 1
                                timing['dropped_chunks'] += 1
                                logger.info(f"  ↪ DROPPED chunk at {current_start:.2f}s ({reason_rejected})")

                    # 2. Deduplication: Check for narrator retakes
                    if (not drop_chunk and prev_raw_text
                            and prev_raw_speaker == chunk_word_data[0].get("speaker", "UNKNOWN")):
                        # Use SequenceMatcher for a fuzzy text similarity check.
                        # Narrator retakes often vary slightly in wording or ASR noise.
                        sm = difflib.SequenceMatcher(None, prev_raw_text.lower(), text.lower())
                        similarity = sm.ratio()
                        if similarity > 0.85:
                            drop_chunk = True
                            reason_rejected = f"duplicate (similarity {similarity:.2f} > 0.85)"
                            stats['source_action']['deduplicated'] += 1
                            logger.info(f"  ↪ DROPPED chunk at {current_start:.2f}s (duplicate/retake detected)")

                    # ── Source-guided alignment (only when --source is set) ──
                    source_words_for_merge = None
                    if not drop_chunk and source_state is not None:
                        t0_align = time.monotonic()
                        chunk_match_words = alignment.to_words(text)
                        cursor_before = source_state['cursor']
                        sa_start, sa_end, sa_ratio = alignment.find_best_match(
                            chunk_match_words,
                            source_state['orig_match'],
                            cursor_before,
                            proper_nouns=source_state['proper_nouns'],
                        )
                        # Three-tier recovery, mirroring compare's run() loop:
                        #
                        #   tier 0: find_best_match (already done above) —
                        #     narrow ±200 word window around cursor.
                        #   tier 1: realign — wide forward search up to 3000
                        #     source words past cursor. Cheap, catches the
                        #     common case where audio skipped a paragraph or
                        #     two of source.
                        #   tier 2: find_anchor_position — full-source scan.
                        #     Expensive but rare; catches catastrophic loss
                        #     where audio jumped chapters, or the EPUB's
                        #     front-matter order put content far from where
                        #     the cursor expected it.
                        #
                        # Tier 0 entry is gated on source_threshold itself (not
                        # a hardcoded catastrophic-only bar) so recovery fires
                        # for every chunk that wouldn't otherwise be accepted,
                        # not just severe ASR/source drift. Tier 1 -> tier 2
                        # escalation is the logical complement of tier 1's own
                        # acceptance bar, so every tier-1 rejection gets a
                        # tier-2 attempt rather than only catastrophic ones.
                        # See FIXED.md F-113/F-114.
                        if sa_ratio < source_threshold and len(chunk_match_words) >= 5:
                            r_start, r_end, r_ratio = alignment.realign(
                                chunk_match_words,
                                source_state['orig_match'],
                                cursor_before,
                                proper_nouns=source_state['proper_nouns'],
                            )
                            if r_ratio >= 0.55 and r_ratio > sa_ratio + 0.15:
                                stats['realign_events'] += 1
                                logger.debug(
                                    f"source-realign idx={segment_idx} "
                                    f"local {sa_ratio:.3f} → wide {r_ratio:.3f} "
                                    f"cursor {cursor_before}→{r_end} "
                                    f"(jumped {r_end - cursor_before} words)"
                                )
                                sa_start, sa_end, sa_ratio = r_start, r_end, r_ratio
                            else:
                                # Tier 2: full-source scan. Same logic compare
                                # uses for catastrophic alignment loss. Requires
                                # both an absolute bar (>=0.60) AND a clear
                                # improvement over the local ratio (+0.40) so
                                # we don't false-positive on chunks that
                                # genuinely have no source equivalent (audio-
                                # only credits, narrator inserts, etc.) —
                                # those should still be dropped.
                                a_start, a_end, a_ratio = alignment.find_anchor_position(
                                    chunk_match_words,
                                    source_state['orig_match'],
                                    overlap_ratio_hint=0.6,
                                )
                                if a_ratio >= 0.6 and a_ratio > sa_ratio + 0.4:
                                    stats['reanchor_events'] += 1
                                    # Trim the wide-anchor window down to the
                                    # actual aligned region so the source span
                                    # we use is tight, not the full +slop window.
                                    t_start, t_end = alignment.trim_span_to_alignment(
                                        chunk_match_words,
                                        source_state['orig_match'],
                                        a_start, a_end,
                                        source_state['proper_nouns'],
                                    )
                                    if t_end > t_start:
                                        a_start, a_end = t_start, t_end
                                        a_ratio = alignment._ratio(
                                            chunk_match_words,
                                            source_state['orig_match'][a_start:a_end],
                                        )
                                    _jump = a_end - cursor_before
                                    logger.info(
                                        f"  ↪ chunk {segment_idx}: full-source re-anchor "
                                        f"ratio={a_ratio:.3f} cursor "
                                        f"{cursor_before}→{a_end} (jumped "
                                        f"{_jump:+d} words)"
                                    )
                                    if _jump < -5000:
                                        stats['reanchor_backward'] += 1
                                        logger.warning(
                                            f"  ⚠ Large backward re-anchor ({_jump:+d} words) — "
                                            f"source structure may not match this audio file"
                                        )
                                    sa_start, sa_end, sa_ratio = a_start, a_end, a_ratio
                        if sa_ratio >= source_threshold:
                            asr_preview = (text[:60] + '…') if len(text) > 60 else text
                            source_words_for_merge = source_state['orig_display'][sa_start:sa_end]
                            text = ' '.join(source_words_for_merge)
                            source_state['cursor'] = sa_end
                            stats['source_action']['replace'] += 1
                            src_preview = (text[:60] + '…') if len(text) > 60 else text
                            logger.debug(
                                f"source-replace idx={segment_idx} ratio={sa_ratio:.3f} "
                                f"cursor {cursor_before}→{sa_end} (+{sa_end - cursor_before}) "
                                f"asr={asr_preview!r} src={src_preview!r}"
                            )
                        elif keep_unaligned:
                            stats['source_action']['keep_asr'] += 1
                            logger.info(
                                f"  ↪ chunk {segment_idx} kept (ASR text); "
                                f"source ratio {sa_ratio:.2f} < {source_threshold} "
                                f"(cursor stays at {cursor_before})"
                            )
                            # Cursor stays put — don't advance through source
                            # we couldn't confidently match.
                        else:
                            stats['source_action']['dropped'] += 1
                            logger.info(
                                f"  ↪ DROPPED chunk at {current_start:.2f}s "
                                f"(source ratio {sa_ratio:.2f} < {source_threshold}, "
                                f"cursor stays at {cursor_before})"
                            )
                            asr_preview = (text[:80] + '…') if len(text) > 80 else text
                            logger.debug(f"dropped chunk asr={asr_preview!r}")
                            drop_chunk = True
                            reason_rejected = f"low_source_ratio ({sa_ratio:.2f} < {source_threshold})"

                        timing['alignment'] += time.monotonic() - t0_align

                if drop_chunk and reason_rejected:
                    # Log rejected chunk separately for review
                    with open(os.path.join(temp_dir, "rejected_chunks.jsonl"), "a", encoding="utf-8") as rf:
                        json.dump({
                            "segment_idx": segment_idx,
                            "reason": reason_rejected,
                            "text": text,
                            "start": current_start,
                            "end": chunk_end_time,
                            "duration": chunk_duration
                        }, rf)
                        rf.write("\n")

                if chunk_words and chunk_duration >= 1.0 and not drop_chunk:
                    # Build context for continuity
                    ctx = " ".join(list(context)[-2:]) if context else ""

                    source_position = ({'identity': source_identity,
                                        'cursor': source_state['cursor']}
                                       if source_state is not None else None)
                    if batch_size > 1:
                        # Collect into batch buffer
                        if not batch_buffer:
                            batch_started_at = chunk_t0
                        batch_buffer.append({
                            "segment_idx": segment_idx,
                            "text": text,
                            "ctx": ctx,
                            "source_words_for_merge": source_words_for_merge,
                            "audio_slice": audio_slice,
                            "chunk_word_data": chunk_word_data,
                            "current_start": current_start,
                            "chunk_end_time": chunk_end_time,
                            "chunk_duration": chunk_duration,
                            "source_position": source_position,
                        })

                        # Process batch when full
                        if len(batch_buffer) >= batch_size:
                            flushed_count = apply_annotation_batch(segment_idx)
                            # IMPROVEMENT 1: Add timing/ETA logging for batch mode
                            completed = segment_idx + flushed_count
                            # Divide by batch_size: this sample spans the whole
                            # batch's LLM call, but the ETA below multiplies the
                            # average by remaining CHUNKS — so store per-chunk time
                            # to avoid inflating the ETA ~batch_size×.
                            chunk_times.append((time.monotonic() - batch_started_at) / flushed_count)
                            batch_started_at = None
                            if completed // 10 > segment_idx // 10:
                                avg_chunk_s = sum(chunk_times) / len(chunk_times)
                                elapsed_s = time.monotonic() - annotation_start_time
                                remaining_chunks = max(0, estimated_chunks_total - completed)
                                remaining_s = remaining_chunks * avg_chunk_s
                                logger.info(
                                    f"  ↳ Progress: {completed} chunks | Estimated total: ~{estimated_chunks_total} "
                                    f"| Avg: {avg_chunk_s:.1f}s/chunk "
                                    f"| Elapsed: {zanoba_preparer_runtime.format_duration(elapsed_s)} "
                                    f"| ETA: {zanoba_preparer_runtime.format_duration(remaining_s) if remaining_chunks or next_word_data is None else 'unknown'}"
                                )
                                zanoba_preparer_runtime.log_gpu_stats(f"annotation segment {completed} (estimated total ~{estimated_chunks_total})")
                            if completed // 100 > segment_idx // 100:
                                total_timed = timing['audio_read'] + timing['snr_calc'] + timing['alignment'] + \
                                              timing['llm_infer'] + timing['sanitize'] + timing['wav_write']
                                logger.info(
                                    f"  ⏱ Timing breakdown (chunk {completed}): "
                                    f"audio_read={timing['audio_read']:.1f}s "
                                    f"snr={timing['snr_calc']:.1f}s "
                                    f"alignment={timing['alignment']:.1f}s "
                                    f"llm={timing['llm_infer']:.1f}s "
                                    f"sanitize={timing['sanitize']:.1f}s "
                                    f"wav_write={timing['wav_write']:.1f}s "
                                    f"total_timed={total_timed:.1f}s "
                                    f"dropped={timing['dropped_chunks']} "
                                    f"kept={timing['kept_chunks']}"
                                )
                            # Skip per-chunk processing for batched chunks
                            segment_idx += batch_size
                            prev_raw_text = text
                            prev_raw_speaker = chunk_word_data[0].get("speaker", "UNKNOWN")
                            chunk_t0 = time.monotonic()
                            # Carry-forward MUST happen before continue (BUG 1 fix)
                            current_words       = current_words[cut_at + 1:]
                            current_word_starts = current_word_starts[cut_at + 1:]
                            current_word_ends   = current_word_ends[cut_at + 1:]
                            current_start = current_word_starts[0] if current_word_starts else chunk_end_time
                            continue  # Skip the per-chunk code below

                        # Batch not full yet — buffer this chunk and skip per-chunk processing (BUG D fix)
                        current_words       = current_words[cut_at + 1:]
                        current_word_starts = current_word_starts[cut_at + 1:]
                        current_word_ends   = current_word_ends[cut_at + 1:]
                        current_start = current_word_starts[0] if current_word_starts else chunk_end_time
                        prev_raw_text = text
                        prev_raw_speaker = chunk_word_data[0].get("speaker", "UNKNOWN")
                        # Context is updated by full-flush and tail paths — don't double-append here (BUG E fix)
                        continue  # Skip the per-chunk code below

                    # Per-chunk mode (batch_size=1)
                    # Get annotation via per-chunk LLM call
                    user_prompt = f"Previous context: {ctx}\n\nAnnotate this segment:\n{text}" if ctx else f"Annotate this segment:\n{text}"

                    try:
                        t0_llm = time.monotonic()
                        response = llm.create_chat_completion(
                            messages=[
                                {"role": "system", "content": TTS_ANNOTATION_SYSTEM_PROMPT},
                                {"role": "user", "content": user_prompt},
                            ],
                            max_tokens=512,
                            temperature=0.3,
                        )
                        timing['llm_infer'] += time.monotonic() - t0_llm
                        annotated_raw = response["choices"][0]["message"]["content"].strip()
                        if not annotated_raw:
                            raise RuntimeError("LLM returned an empty response")

                        t0_sanitize = time.monotonic()
                        annotated = get_validated_annotation(
                            annotated_raw, text, source_words_for_merge, alignment)
                        timing['sanitize'] += time.monotonic() - t0_sanitize

                        stats['llm_success'] += 1
                        if annotated != annotated_raw:
                            stats['sanitize_changed'] += 1

                        if segment_idx == next_segment_idx:
                            logger.info(f"✓ LLM annotation response received - {os.path.basename(active_model_path)}")
                    except Exception as e:
                        stats['llm_fail'] += 1
                        _check_llm_fail_rate(stats)
                        logger.warning(f"Annotation failed for segment {segment_idx}, using original text: {e}")
                        annotated = text

                    # Save audio and write metadata
                    _save_chunk_metadata(
                        {
                            "audio_slice": audio_slice,
                            "chunk_word_data": chunk_word_data,
                            "current_start": current_start,
                            "chunk_end_time": chunk_end_time,
                            "chunk_duration": chunk_duration,
                            "source_position": source_position,
                        },
                        annotated, character, narrator_style, book_title,
                        metadata, checkpoint_file, stats, timing,
                        segment_idx, temp_dir,
                        language=language,
                    )

                    chunk_times.append(time.monotonic() - chunk_t0)

                    # Dynamic ETA from rolling average
                    # Without a graphics card, one chunk can take many minutes.
                    if (segment_idx + 1) % 10 == 0 or chunk_times[-1] >= 60:
                        avg_chunk_s = sum(chunk_times) / len(chunk_times)
                        elapsed_s = time.monotonic() - annotation_start_time
                        remaining_chunks = max(0, estimated_chunks_total - segment_idx - 1)
                        remaining_s = remaining_chunks * avg_chunk_s
                        logger.info(
                            f"  ↳ Progress: {segment_idx + 1}/{estimated_chunks_total} chunks "
                            f"| Avg: {avg_chunk_s:.1f}s/chunk "
                            f"| Elapsed: {zanoba_preparer_runtime.format_duration(elapsed_s)} "
                            f"| ETA: {zanoba_preparer_runtime.format_duration(remaining_s)}"
                        )
                        zanoba_preparer_runtime.log_gpu_stats(f"annotation segment {segment_idx + 1}/{estimated_chunks_total}")

                    # Periodic timing breakdown (every 100 chunks)
                    if (segment_idx + 1) % 100 == 0:
                        total_timed = timing['audio_read'] + timing['snr_calc'] + timing['alignment'] + \
                                      timing['llm_infer'] + timing['sanitize'] + timing['wav_write']
                        logger.info(
                            f"  ⏱ Timing breakdown (chunk {segment_idx + 1}): "
                            f"audio_read={timing['audio_read']:.1f}s "
                            f"snr={timing['snr_calc']:.1f}s "
                            f"alignment={timing['alignment']:.1f}s "
                            f"llm={timing['llm_infer']:.1f}s "
                            f"sanitize={timing['sanitize']:.1f}s "
                            f"wav_write={timing['wav_write']:.1f}s "
                            f"total_timed={total_timed:.1f}s "
                            f"dropped={timing['dropped_chunks']} "
                            f"kept={timing['kept_chunks']}"
                        )

                    segment_idx += 1
                    prev_raw_text = text  # Record for next chunk deduplication check
                    prev_raw_speaker = chunk_word_data[0].get("speaker", "UNKNOWN")

                    context.append(text)
                # Carry the post-cut tail forward as the start of the next chunk.
                # The chunker previously dropped everything; now any words that
                # the look-back trimmed off become the seed of the next chunk.
                current_words       = current_words[cut_at + 1:]
                current_word_starts = current_word_starts[cut_at + 1:]
                current_word_ends   = current_word_ends[cut_at + 1:]
                current_start = current_word_starts[0] if current_word_starts else chunk_end_time

    # ── Process remaining batch buffer ────────────────────────────────────────
    # Any chunks left in the batch buffer need to be annotated and saved.
        if batch_buffer and len(batch_buffer) > 0:
            logger.info(f"▶ Processing remaining batch of {len(batch_buffer)} chunks...")
            tail_count = apply_annotation_batch(segment_idx)
        # BUG B fix: increment segment_idx for tail batch
            segment_idx += tail_count

    finally:
        checkpoint_file.close()
        del llm
        zanoba_preparer_runtime.clear_vram()

    # ── Batch metadata tagging (avoids per-chunk WAV open/read/write) ─────────
    t0_tag = time.monotonic()
    try:
        taggable = [e for e in metadata if e.get("wav_path") and os.path.exists(e["wav_path"])]
        if taggable:
            logger.info(f"▶ Batch-writing ID3 tags to {len(taggable)} WAV files...")
            for entry in taggable:
                try:
                    wav_path = entry["wav_path"]
                    apply_wave_tags(wav_path, entry)
                except Exception as tag_e:
                    logger.warning(f"Failed to write metadata tags to {entry.get('audio_filepath', '?')}: {tag_e}")
            logger.info(f"  ✓ Batch tagging complete")
    except ImportError:
        logger.debug("mutagen not installed, skipping batch metadata tagging")
    timing['batch_tag'] = time.monotonic() - t0_tag

    # Clean up internal fields from metadata before writing outputs
    for entry in metadata:
        entry.pop("wav_path", None)
        entry.pop("book_title", None)

    # ── Timing summary ───────────────────────────────────────────────────────
    total_timed = sum(v for k, v in timing.items() if k not in ('dropped_chunks', 'kept_chunks'))
    logger.info("─" * 60)
    logger.info("ANNOTATION TIMING BREAKDOWN")
    logger.info("─" * 60)
    for key, label in [
        ('audio_read', 'Audio slice read (SNR check)'),
        ('snr_calc', 'SNR calculation'),
        ('alignment', 'Source-guided alignment'),
        ('llm_infer', 'LLM inference'),
        ('sanitize', 'Sanitization / merge'),
        ('wav_write', 'WAV write + fsync'),
        ('batch_tag', 'Batch ID3 tagging'),
    ]:
        pct = 100 * timing[key] / max(total_timed, 1e-9)
        logger.info(f"  {label:<30} {timing[key]:>8.1f}s  ({pct:5.1f}%)")
    logger.info(f"  {'TOTAL TIMED':<30} {total_timed:>8.1f}s  (100.0%)")
    logger.info(f"  Dropped chunks (before LLM):    {timing['dropped_chunks']}")
    logger.info(f"  Kept chunks (full pipeline):     {timing['kept_chunks']}")
    if timing['kept_chunks'] > 0:
        per_kept = total_timed / timing['kept_chunks']
        logger.info(f"  Avg time per kept chunk:         {per_kept:.3f}s")
    logger.info("─" * 60)

    # ── Comprehensive end-of-chunker summary ──────────────────────────────────
    # Most of what's useful for iterating on the chunker / source mode is in
    # the histograms below. Compare run-to-run to see which cut strategy is
    # firing, how many chunks the source mode dropped vs. replaced, whether
    # the LLM is failing repeatedly, etc.
    chunks_emitted_this_run = segment_idx - next_segment_idx
    logger.info(f"✓ Annotation complete: {segment_idx} total segments "
                f"({chunks_emitted_this_run} new this run)")

    # Cut-strategy histogram (per chunk-emit decision, includes dropped chunks)
    if stats['cut_strategy']:
        total_cuts = sum(stats['cut_strategy'].values())
        logger.info(f"  Cut strategy distribution ({total_cuts} chunks):")
        for strategy in ('speaker_turn', 'sentence_end', 'pause', 'fallback', 'is_final',
                         'too_few_words', 'undersized'):
            count = stats['cut_strategy'].get(strategy, 0)
            if count:
                pct = 100 * count / total_cuts
                logger.info(f"    {strategy:<14} : {count:>6} ({pct:5.1f}%)")

    # Source-mode histogram (only when --source was used)
    if source_state is not None:
        sa_replace = stats['source_action']['replace']
        sa_keep    = stats['source_action']['keep_asr']
        sa_drop    = stats['source_action']['dropped']
        sa_short   = stats['source_action']['dropped_short']
        sa_dedup   = stats['source_action']['deduplicated']
        sa_low_qual = stats['source_action']['dropped_low_quality']
        sa_total   = sa_replace + sa_keep + sa_drop + sa_short + sa_dedup + sa_low_qual
        if sa_total:
            logger.info(f"  Source-guided actions ({sa_total} chunks aligned):")
            logger.info(f"    replace        : {sa_replace:>6} ({100*sa_replace/sa_total:5.1f}%)")
            logger.info(f"    keep_asr       : {sa_keep:>6} ({100*sa_keep/sa_total:5.1f}%)")
            logger.info(f"    dropped        : {sa_drop:>6} ({100*sa_drop/sa_total:5.1f}%)")
            if sa_short:
                logger.info(f"    dropped_short  : {sa_short:>6} ({100*sa_short/sa_total:5.1f}%)")
            if sa_dedup:
                logger.info(f"    deduplicated   : {sa_dedup:>6} ({100*sa_dedup/sa_total:5.1f}%)")
            if sa_low_qual:
                logger.info(f"    dropped_low_qual: {sa_low_qual:>6} ({100*sa_low_qual/sa_total:5.1f}%)")
        _src_cursor = source_state['cursor']
        _src_total  = len(source_state['orig_match'])
        _src_pct    = 100 * _src_cursor / _src_total if _src_total else 0
        logger.info(f"  Source cursor finished at word "
                    f"{_src_cursor:,} / {_src_total:,} ({_src_pct:.0f}% coverage)")
        if _src_pct < 60:
            logger.warning(
                f"  ⚠ Low source coverage ({_src_pct:.0f}%): the source text likely contains "
                f"more content than this audio file (e.g. multiple volumes)."
            )
        if stats['reanchor_backward'] >= 2:
            logger.warning(
                f"  ⚠ {stats['reanchor_backward']} large backward re-anchors detected — "
                f"source text structure does not align well with this audio."
            )

    # LLM + sanitisation
    llm_total = stats['llm_success'] + stats['llm_fail']
    if llm_total:
        _san_pct = 100 * stats['sanitize_changed'] / llm_total if llm_total else 0
        logger.info(f"  LLM annotations: {stats['llm_success']} ok, "
                    f"{stats['llm_fail']} failed "
                    f"({stats['sanitize_changed']} cleaned by sanitiser, {_san_pct:.0f}%)")
        if _san_pct > 80:
            logger.warning(
                f"  ⚠ High sanitiser rate ({_san_pct:.0f}%): LLM output is consistently "
                f"reformatted — review prompt template or model output format."
            )

    if stats['llm_batch_fail']:
        logger.info(f"  LLM batch attempts: {stats['llm_batch_fail']} failed; per-chunk fallback used")

    # Duration distribution of emitted chunks (audio-side, not source-side)
    durs = stats['chunk_durations']
    if durs:
        logger.info(f"  Emitted chunk durations (n={len(durs)}):")
        logger.info(f"    min  {min(durs):.2f}s   p50 {_percentile(durs, 50):.2f}s   "
                    f"p95 {_percentile(durs, 95):.2f}s   max {max(durs):.2f}s")
        # Useful flag: if many chunks are way under chunk_size, the cut
        # logic is picking earlier breaks than the user expects.
        short_count = sum(1 for d in durs if d < chunk_size * 0.5)
        if short_count:
            logger.info(f"    chunks < 50% target ({chunk_size * 0.5:.1f}s): "
                        f"{short_count} ({100*short_count/len(durs):.1f}%)")

    if stats['audio_short']:
        logger.warning(f"  ⚠ Audio-slice mismatches: {stats['audio_short']} chunk(s) "
                       f"shorter than expected — likely end-of-file or read truncation")

    if metadata:
        total_duration = sum(m["duration"] for m in metadata)
        logger.info(f"  Total audio in dataset    : {total_duration:.1f}s "
                    f"({total_duration/60:.1f} min)")
        logger.info(f"  Average segment duration  : {total_duration/len(metadata):.2f}s")

    if summary_output:
        save_annotation_summary(summary_output, run_identity, metadata,
                                len(existing_entries), stats, source_state)
    return metadata


def get_preparer_report_path(report_path, run_identity, asr_output=None, scratch_audio=None):
    path = Path(report_path).resolve()
    inputs = [run_identity['audio'], run_identity['source']]
    if any(path == Path(item['path']).resolve() for item in inputs if item is not None):
        raise RunStateError('Report cannot overwrite an audio/source input')
    reserved = [asr_output or 'dataset_temp/asr_segments.json',
                scratch_audio or 'dataset_temp/audio_24k_scratch.wav']
    if (path.is_relative_to(Path('dataset_temp').resolve())
            or any(path == Path(item).resolve() for item in reserved)):
        raise RunStateError('Report cannot overwrite preparer phase artifacts')
    return path


def validate_preparer_report_inputs(run_identity):
    for item in (run_identity['audio'], run_identity['source']):
        if item is not None and get_file_identity(item['path']) != item:
            raise RunStateError('Preparer report input changed')


def save_annotation_summary(output, run_identity, metadata, resumed_segments, stats, source_state):
    options = run_identity['options']
    path = get_preparer_report_path(output, run_identity,
        asr_output=options.get('asr_output'), scratch_audio=options.get('scratch_audio'))
    validate_preparer_report_inputs(run_identity)
    counters = {key: dict(value) if isinstance(value, Counter) else list(value) if isinstance(value, list) else value
                for key, value in stats.items()}
    report = {'version': 1, 'phase': 'annotation_complete', 'identity': run_identity,
              'counter_scope': 'current_attempt',
              'totals': {'segments_total': len(metadata),
                         'segments_this_run': len(metadata) - resumed_segments,
                         'resumed_segments': resumed_segments,
                         'dataset_seconds': float(sum(item['duration'] for item in metadata))},
              'counters': counters, 'source_cursor': None}
    if source_state is not None:
        report['source_cursor'] = {'word': source_state['cursor'],
                                   'total_words': len(source_state['orig_match'])}
    write_json_atomic(report, path)

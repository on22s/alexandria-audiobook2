from collections import OrderedDict
import hashlib
import json
import os
import re
import threading
from pathlib import Path
from config_settings import load_app_config
from generate_script import fix_mojibake, validate_generation_output_path
from lmstudio_settings import get_active_llm_config, get_planned_request_context
from narrator_prompt import get_valid_narrator_name, is_narrator_attested
from sara_pov_context import get_pov_sections
from bracket_roles import MODEL_SYSTEM_KEY, get_bracket_roles, is_model_system_allowed
from script_preflight import audit_unicode_text
from source_normalization import normalize_known_source_corruptions
from three_pass_generate import (
    build_three_pass_request_preflight,
    get_three_pass_preflight_capacity,
    get_quote_coverage_refusal,
    get_context_rescue_windows,
    is_speaker_traits_prompt,
    get_output_source_cut_plan,
    get_generation_source_decoding,
    get_prepared_generation_text,
    is_three_pass_context_required,
    LARGE_CONTEXT_CHARS,
    get_three_pass_run_params,
    resolve_three_pass_generation_settings,
)
from cast_list import get_cast_list_path_for_digest
from cast_list_settings import has_cast_build_choice
from default_prompts import load_segment_prompts, load_attribute_prompts, load_instruct_prompts
from core import CONFIG_PATH, DATA_DIR, SCRIPTS_DIR, UPLOADS_DIR
from json_depth import SCRIPT_MAX_JSON_DEPTH
import sylphiette_cast_context
from utils import safe_load_json, secure_filename

from ruijerd_upload_store import SELECTABLE_SOURCE_EXTENSIONS, _is_single_link_regular_file
from ruijerd_script_recovery_admission import get_resume_sizing_settings
from sylvaril_token_budget import TokenBudgetError


BATCH_SOURCE_EXTENSIONS = SELECTABLE_SOURCE_EXTENSIONS | {'.epub'}


_PREFLIGHT_FORMAT_WIDTH_RE = re.compile(r"\d+")
_MAX_PREFLIGHT_FORMAT_WIDTH = 1000


class _Step1FormatError(ValueError):
    """A saved Step 1 template failed while sizing an actual model request."""


class _SizingTemplate(str):
    def format(self, *args, **kwargs):
        # Auto can skip Step 1. Only the actual lookup proves that the
        # template was used, and a shorter sample can fail at a different field.
        try:
            return super().format(*args, **kwargs)
        except (KeyError, IndexError, ValueError, AttributeError, TypeError) as exc:
            if args or kwargs.keys() != {"chunk"} or not isinstance(kwargs["chunk"], str):
                raise
            raise _Step1FormatError("Invalid saved Step 1 prompt placeholder.") from exc


class _ExcessiveFormatWidthError(_Step1FormatError):
    """Raised before str.format allocates memory on an excessive format width (#3957)."""


class _GuardedFormatTemplate(str):
    def format(self, *args, **kwargs):
        raise _ExcessiveFormatWidthError("Prompt template has an excessive format width")


def _has_excessive_format_width(text):
    from string import Formatter
    try:
        for _, name, spec, _ in Formatter().parse(text):
            if name is None:
                continue
            for match in _PREFLIGHT_FORMAT_WIDTH_RE.finditer(name):
                raw = match.group(0)
                digits = raw.lstrip("0")
                if len(raw) > 100 or len(digits) > 4 or (digits and int(digits) > _MAX_PREFLIGHT_FORMAT_WIDTH):
                    return True
            if not spec:
                continue
            if "{" in spec or "}" in spec:
                return True
            for match in _PREFLIGHT_FORMAT_WIDTH_RE.finditer(spec):
                raw = match.group(0)
                digits = raw.lstrip("0")
                if len(raw) > 100 or len(digits) > 4 or (digits and int(digits) > _MAX_PREFLIGHT_FORMAT_WIDTH):
                    return True
    except ValueError:
        return False
    return False


def resolve_cast_build_settings(request=None, config=None):
    from cast_list_settings import get_cast_list_settings
    config = load_app_config(CONFIG_PATH) if config is None else config
    return get_cast_list_settings(config, **{
        name: getattr(request, name, None) for name in ("incremental", "source_chars", "max_tokens")})


def _get_versioned_script_path(path: str) -> str:
    base, ext = os.path.splitext(path)
    counter = 2
    candidate = path
    while os.path.exists(candidate):
        candidate = f"{base}_{counter}{ext}"
        counter += 1
    return candidate


def _resolve_batch_output_path(output_path, policy, reserved_outputs):
    """Decide what happens to a batch job's output path given a collision.

    Returns (path, action) where action is one of:
      - "ok": no collision; use path as-is.
      - "skip": collision policy is "cancel"; caller should skip the job.
      - "version": path was suffixed to a versioned, non-colliding path.
      - "backup": path is unchanged but the existing on-disk file should be
        backed up before being overwritten.

    A collision with a *reserved* (in-batch) output is never resolved by
    "replace" -- replacing a file this same batch is about to produce is
    never what "replace" means, so it is versioned instead, exactly like
    the explicit "version" policy.
    """
    is_reserved = output_path in reserved_outputs
    exists_on_disk = os.path.lexists(output_path)
    if not is_reserved and not exists_on_disk:
        return output_path, "ok"
    if policy == "cancel":
        return output_path, "skip"
    if policy == "version" or is_reserved:
        candidate = output_path
        base, extension = os.path.splitext(output_path)
        counter = 2
        while candidate in reserved_outputs or os.path.lexists(candidate):
            candidate = f"{base}_{counter}{extension}"
            counter += 1
        return candidate, "version"
    # policy == "replace" and the collision is disk-only (not reserved)
    return output_path, "backup"


def get_batch_script_output(input_path, index, policy, reserved):
    stem = secure_filename(Path(input_path).stem) or f"batch_{index + 1}"
    base = os.path.join(SCRIPTS_DIR, stem + ".json")
    output, action = _resolve_batch_output_path(base, policy, reserved)
    if action != "skip":
        validate_generation_output_path(input_path, output)
    return {"output_path": output, "output_action": action, "safe_stem": Path(output).stem,
            "collision_policy": "version" if base in reserved else policy}


def get_batch_script_request_jobs(request, config):
    """Preview the same ordered output reservations the dispatcher will recheck."""
    cast_settings = resolve_cast_build_settings(request.cast_list_settings, config)
    cast_aliases_use_default = (getattr(request.cast_list_settings, "incremental", None) is None
                                and not has_cast_build_choice(config))
    reserved = set()
    jobs = []
    for index, task in enumerate(request.tasks):
        source = _resolve_batch_script_input(task.filename)
        output = get_batch_script_output(source, index, request.collision_policy, reserved)
        if output["output_action"] != "skip":
            reserved.add(output["output_path"])
        jobs.append({**output, "filename": task.filename, "input_path": source,
                     "first_person_narrator": get_valid_narrator_name(task.first_person_narrator),
                     **({MODEL_SYSTEM_KEY: True} if task.model_system else {}),
                     **({"bracket_roles": roles} if (roles := get_bracket_roles(
                         task.bracket_roles.model_dump() if task.bracket_roles is not None else None))
                        else {}),
                     "cast_list_settings": cast_settings, "cast_aliases_use_default": cast_aliases_use_default,
                     "strip_front_matter": request.strip_front_matter,
                     "literal_source_preserving": request.literal_source_preserving})
    return jobs


def _resolve_batch_script_input(filename: str) -> str:
    safe_filename = secure_filename(filename)
    if not safe_filename or safe_filename != filename:
        raise ValueError(f"Invalid filename: {filename}")
    if os.path.splitext(safe_filename)[1].lower() not in BATCH_SOURCE_EXTENSIONS:
        raise ValueError(f"Unsupported batch source format: {filename}")
    input_path = os.path.join(UPLOADS_DIR, safe_filename)
    if not os.path.exists(input_path) and os.path.splitext(safe_filename)[1].lower() == ".epub":
        input_path = os.path.join(UPLOADS_DIR, os.path.splitext(safe_filename)[0] + ".txt")
    if not _is_single_link_regular_file(input_path):
        raise ValueError(f"Source is not a regular file: {filename}")
    return input_path


def _batch_source_identity_from_proof(proof):
    """One proof -> batch identity tuple formula for producer + getter."""
    return (proof['sha256'], proof['size'], tuple(proof['file_version'] or ()))


def _capture_and_validate_batch_script_source(job):
    """Capture, decode and validate one batch source; return its proof.

    Returns (text, normalizations, identity) where identity is derived
    from THE SAME bounded captured bytes that were decoded, normalized
    and narrator-validated here — never a separate stat/hash read — so
    a cached text can never be bound under a different content identity
    (A/B/A fast-edit/revert). DOCX groups use the verified group
    capture; other sources use the confined raw capture. The decoded
    text is not mutated into the caller's job (Rule 17).
    """
    from docx_publication import capture_docx_group
    from script_selection_binding import _capture_raw_source
    from source_encoding import get_normalized_source_newlines, is_lossy_source_encoding
    from utils import get_unsafe_text_controls
    group = capture_docx_group(job['input_path'])
    if group is not None:
        proof = group['proofs']['text']
        raw = group['text_bytes']
    else:
        proof, raw = _capture_raw_source(job['input_path'], owning_root=None,
                                         include_bytes=True)
        if not proof.get('exists'):
            raise FileNotFoundError(str(job['input_path']))
    # Identity stays on the original raw bytes or group proof above.
    decoded, encoding = get_generation_source_decoding(
        raw, job.get('strip_front_matter'), job.get('recovery_proof'))
    if is_lossy_source_encoding(encoding):
        # Never offer a lossy decode as clean text on either batch route.
        raise ValueError(
            f"{job['filename']}: source text could not be decoded as "
            "UTF-8 or CP1252. No other supported encoding worked. Save the "
            "source as UTF-8 or CP1252 text and try again.")
    # A lossless decode can still contain unsafe controls, including NUL.
    _unsafe_controls = get_unsafe_text_controls(decoded)
    if _unsafe_controls:
        raise ValueError(
            f"{job['filename']}: source text contains unsupported control "
            f"characters ({', '.join(_unsafe_controls)}); canonical "
            "generation refuses them. Save the source as UTF-8 or CP1252 "
            "text without control characters and try again.")
    text = get_normalized_source_newlines(decoded)
    if "strip_front_matter" in job:
        text, _, preprocessing = get_prepared_generation_text(text, job["strip_front_matter"])
        normalization_count = preprocessing["source_normalizations"]
    else:
        text, normalization_count = normalize_known_source_corruptions(fix_mojibake(text))
    narrator = job.get("first_person_narrator")
    if narrator and not is_narrator_attested(narrator, text):
        raise ValueError(
            f"{job['filename']}: first-person narrator must appear by name "
            "at least three times in the source")
    try:
        get_pov_sections(job.get("pov_map"), text)
    except ValueError as error:
        raise ValueError(f"{job['filename']}: {error}") from error
    identity = _batch_source_identity_from_proof(proof)
    return text, normalization_count, identity


def _read_and_validate_batch_script_source(job):
    """Read one batch source and reject unattested narrator metadata."""
    text, normalization_count, _identity = _capture_and_validate_batch_script_source(job)
    return text, normalization_count


def get_batch_script_source_identity(path):
    """Content-authoritative identity for the prepared-source cache.

    The cached decoded text may be reused only while the exact source
    bytes are unchanged. A stat tuple alone cannot prove that: timestamp
    resolution is OS/filesystem dependent, and a same-sized rewrite can
    restore mtime (and on some filesystems leave the whole stat tuple
    unchanged) while the bytes change. Hash the raw bytes through the
    shared confined capture seam (plain-path, single-link regular-file
    and 512 MiB bounds, digest-only stream) and keep the file version
    alongside it, so a touch still misses conservatively. A missing
    source raises FileNotFoundError, matching the previous os.stat
    contract; an aliased/hardlinked source raises ValueError.
    """
    from script_selection_binding import _capture_raw_source
    proof, _raw = _capture_raw_source(path, owning_root=None, include_bytes=False)
    if not proof.get('exists'):
        raise FileNotFoundError(str(path))
    return _batch_source_identity_from_proof(proof)


def _get_validated_batch_source_capture(job):
    """Keep the raw content identity paired with the text it validated."""
    from docx_publication import get_docx_group_names
    cached = job.get("prepared_source")
    if (cached and get_docx_group_names(job['input_path']) is None
            and get_batch_script_source_identity(job["input_path"]) == cached["identity"]):
        return cached["text"], cached["normalizations"], cached["identity"]
    return _capture_and_validate_batch_script_source(job)


def get_validated_batch_script_source(job):
    """Reuse this request's validated source only while file identity matches."""
    text, normalizations, _ = _get_validated_batch_source_capture(job)
    return text, normalizations


def get_batch_script_sizing_identity(text, settings, context_windows, context_length=0):
    """Identify all request-shape inputs; server capacity is applied separately."""
    inputs = {"source": hashlib.sha256(text.encode("utf-8")).hexdigest(),
              "settings": settings,
              "context_windows": get_context_rescue_windows(context_windows),
              "prompts": [load_segment_prompts(), load_attribute_prompts(),
                          load_instruct_prompts()]}
    if settings.get("pass1_format") == "compact":
        from compact_pass1 import COMPACT_SYSTEM, COMPACT_USER_TEMPLATE
        inputs["compact_prompts"] = [COMPACT_SYSTEM, COMPACT_USER_TEMPLATE]
    if settings.get("delivery_direction", "off") != "off":
        inputs["delivery_prompts"] = load_instruct_prompts(settings["delivery_direction"])
    chunk_size = settings.get("chunk_size", 0)
    # Even a single target can split or lose a rescue when context becomes known.
    if (chunk_size or settings.get("reasoning_effort")
            or is_three_pass_context_required(
                chunk_size, settings.get("attribute_context_chars", 0),
                settings.get("attribute_target_chars", 0), settings.get("instruct_target_chars", 0),
                settings.get("instruct_context_chars", 0))):
        inputs["context_length"] = context_length
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def get_script_sizing_settings(config):
    """Size every pass with the prompts and reasoning profile the worker selects."""
    from sylphiette_three_pass_settings import _get_effective_reasoning_effort
    from three_pass_generate import resolve_attribute_prompt
    settings = resolve_three_pass_generation_settings(config)
    llm = get_active_llm_config(config)
    # The worker's own resolver picks Pass 1 and Pass 3 (preset or delivery prompt).
    params = get_three_pass_run_params(
        config, {}, reasoning_effort=llm.get("reasoning_effort") or None, generation_settings=settings)
    prompts = {field: getattr(params, field) for field in (
        'segment_system_prompt', 'segment_user_prompt_template',
        'instruct_system_prompt', 'instruct_user_prompt_template')}
    seg_tpl = prompts.get('segment_user_prompt_template')
    if isinstance(seg_tpl, str):
        template = _GuardedFormatTemplate if _has_excessive_format_width(seg_tpl) else _SizingTemplate
        prompts['segment_user_prompt_template'] = template(seg_tpl)
    variant, texts = resolve_attribute_prompt(config)
    reasoning_effort = _get_effective_reasoning_effort(params) or None
    return {**settings, **{field: value for field, value in prompts.items() if value},
            'attribute_prompt_variant': variant,
            **({'attribute_prompt_texts': texts} if texts else {}),
            **({'speaker_traits': True} if is_speaker_traits_prompt(texts) else {}),
            **({'reasoning_effort': reasoning_effort} if reasoning_effort else {})}


def get_cast_sizing_settings(settings, cast_path, cast_settings=None):
    """Bind discovery controls and known alias evidence to preflight identity."""
    if cast_settings is not None:
        settings = {key: value for key, value in settings.items() if key not in ("cast_aliases", "cast_discovery_settings")}
        if cast_settings["incremental"]:
            settings.update(cast_aliases=True, cast_discovery_settings=cast_settings)
    if not cast_path:
        if settings.get("cast_aliases"):
            raise ValueError("Alias-aware sizing requires a source-bound cast path")
        return settings
    if not os.path.isfile(cast_path):
        return settings  # Discovery has not happened yet; runtime sizes the actual roster.
    from three_pass_generate import load_cast
    cast = load_cast(cast_path)
    return {**settings, "cast": {key: cast[key] for key in ("names", "alias_groups", "alias_to_name", "sha256")}}


def get_batch_script_sizing(job, text, settings, context, context_windows, cast_path):
    """Return the report and the identity of the exact snapshot used to size it."""
    if job.get("literal_source_preserving"):
        settings = {**settings, "literal_source_preserving": True}
    if job.get("first_person_narrator"):
        settings = {**settings, "first_person_narrator": job["first_person_narrator"]}
    if job.get("pov_map"):
        settings = {**settings, "pov_map": job["pov_map"]}
    if is_model_system_allowed(job):
        settings = {**settings, MODEL_SYSTEM_KEY: True}
    if job.get("bracket_roles"):
        settings = {**settings, "bracket_roles": job["bracket_roles"]}
    settings = get_cast_sizing_settings(settings, cast_path, job.get("cast_list_settings"))
    checkpoint = None
    digest = None
    if job.get("output_path"):
        plan, checkpoint, digest = get_output_source_cut_plan(job["output_path"], text, True)
        settings = ({**settings, "relocate_source_cuts": plan} if checkpoint is None
                    else get_resume_sizing_settings(settings, None, checkpoint))

    def get_sizing_identity(length):
        key = get_batch_script_sizing_identity(text, settings, context_windows, length)
        return (key, job["output_path"], digest) if digest is not None else key

    identity = get_sizing_identity(context)
    receipt = (job.get("prepared_source") or {}).get("preflight")
    if receipt:
        report = receipt["report"]
        # One deterministic chunk has no model split or rescue to reconsider.
        # An unconstrained forecast stays valid if every later request fits.
        if receipt["identity"] == identity or (
                not report["context_length"] and report["chunk_count"] == 1
                and not report["segmentation"]["llm_chunks"]
                and report["worst_predicted_tokens"] <= (context or 0)
                and receipt["identity"] == get_sizing_identity(0)):
            return get_three_pass_preflight_capacity(report, context, 1), identity

    def get_report(settings):
        return build_three_pass_request_preflight(
            text, settings, context, 1, context_windows=context_windows,
            **({"check_source_cuts": True, "interrupted_checkpoint": checkpoint} if job.get("output_path") else {}))

    try:
        return get_report(settings), identity
    except TokenBudgetError:
        # Progress saved while the cast option was off by default resumes
        # without the aliases (#3781). Only the worker can match it, so a run
        # admitted on that size must resume the progress or refuse.
        if not (job.get("cast_aliases_use_default") and settings.get("cast_aliases")
                and (settings.get("saved_layout") or (checkpoint or {}).get("chunks_done"))):
            raise
        report = get_report({key: value for key, value in settings.items() if key != "cast_aliases"})
        return {**report, "needs_saved_progress": True}, identity


def get_batch_script_source_preflight(job, text, settings, context, context_windows, cast_path):
    report, _ = get_batch_script_sizing(job, text, settings, context, context_windows, cast_path)
    return report


class DigestCache:
    """The last few small results by the digests of everything that they depend on. Never keep a book in it.

    The lock guards only the entries. Two threads that miss the same key both compute, and no thread waits for a book.
    """

    def __init__(self, maxsize):
        self._maxsize = maxsize
        self._entries = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, compute):
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key]
        result = compute()      # An error is no result, so the next caller tries again.
        with self._lock:
            self._entries[key] = result
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)
        return result


_OLDER_READING_VERDICTS = DigestCache(64)


def get_older_reading_verdict(document, raw, source_sha256):
    """is_cast_from_older_reading, asked once for the same book and cast (#4783). ``source_sha256`` is the hash of ``raw``.

    The hash of the whole document covers the names, the refused rows and the strip_front_matter choice of the build.
    """
    cast_sha256 = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
    return _OLDER_READING_VERDICTS.get(
        (source_sha256, cast_sha256), lambda: sylphiette_cast_context.is_cast_from_older_reading(document, raw))


def is_batch_cast_from_older_reading(job, source_sha256):
    """True if this batch book will use a saved cast that still shows an older reading of the book (#4705)."""
    from script_selection_binding import _capture_raw_source
    document = safe_load_json(get_cast_list_path_for_digest(source_sha256, DATA_DIR), None,
                              max_depth=SCRIPT_MAX_JSON_DEPTH, raise_on_recursion=True)
    if document is None:
        return False
    proof, raw = _capture_raw_source(job["input_path"])
    return proof.get("sha256") == source_sha256 and get_older_reading_verdict(document, raw, source_sha256)


def build_batch_script_preflight(jobs, *, config=None, include_cast_notices=False, include_text_audit=True):
    """Build the shared read-only sizing report used by the UI and dispatcher.

    Only the UI shows the cast notices and the text audit (``scripts`` and ``is_nfc``), and both read the whole book.
    """
    config = load_app_config(CONFIG_PATH) if config is None else config
    planned = get_planned_request_context(config)
    parallel, context = planned["parallel"], planned["context"]
    generation = config.get("generation") or {}
    settings = get_script_sizing_settings(config)
    context_windows = generation.get("context_rescue_windows")
    books = []
    for job in jobs:
        text, normalization_count, identity = _get_validated_batch_source_capture(job)
        report = get_batch_script_source_preflight(
            job, text, settings, context, context_windows, get_cast_list_path_for_digest(identity[0], DATA_DIR))
        unicode_report = audit_unicode_text(text) if include_text_audit else None
        books.append({
            "filename": job["filename"],
            "chunk_count": report["chunk_count"],
            "worst_predicted_tokens": report["worst_predicted_tokens"],
            "p95_predicted_tokens": report["p95_predicted_tokens"],
            "average_predicted_tokens": report["average_predicted_tokens"],
            **({"scripts": unicode_report["scripts"], "is_nfc": unicode_report["is_nfc"]} if unicode_report else {}),
            "known_normalizations": normalization_count,
            "largest_predicted_completion": report.get("largest_predicted_completion", 0),
            "output_ceiling": report.get("output_ceiling", 0),
            "exceeds_output_ceiling": bool(report.get("exceeds_output_ceiling")),
            "suggested_chunk_size": report.get("suggested_chunk_size"),
            **({"cast_from_older_reading": True}
               if include_cast_notices and is_batch_cast_from_older_reading(job, identity[0]) else {}),
        })
    worst = max((book["worst_predicted_tokens"] for book in books), default=0)
    safe = min(parallel, len(jobs))
    while safe > 1 and worst * safe > context:
        safe -= 1
    safe = max(1, safe)
    per_slot = context // safe if context else 0
    for book in books:
        book["fits_selected_slot"] = bool(per_slot and book["worst_predicted_tokens"] <= per_slot)
    fallback = None
    if safe < min(parallel, len(jobs)):
        fallback = (f"Reduced concurrency from {min(parallel, len(jobs))} to {safe} because "
                    f"the largest predicted request needs {worst} tokens.")
    return {"book_count": len(books), "workers": safe, "loaded_parallel": parallel,
            "context_length": context, "per_slot_context": per_slot,
            "worst_request_tokens": worst, "fallback_reason": fallback, "books": books,
            "chunk_size": settings["chunk_size"]}


def get_three_pass_admission_context(config, settings):
    """One guarded capacity probe for a preparation/admission snapshot."""
    if not is_three_pass_context_required(
            settings["chunk_size"], settings["attribute_context_chars"],
            settings["attribute_target_chars"], settings["instruct_target_chars"],
            settings["instruct_context_chars"]):
        return 0, None
    try:
        planned = get_planned_request_context(config)
    except Exception as error:
        if settings["instruct_context_chars"] > LARGE_CONTEXT_CHARS:
            return 0, ("Could not determine model context for Step 3 extra text. "
                       "Check the endpoint or declare its context budget before retrying.")
        # Preserve legacy admission deferral for the preexisting controls.
        print(f"Context admission skipped; the run will check it: {type(error).__name__}: {error}")
        return 0, None
    if not planned["known"]:
        return 0, ("Larger requests require a known model context. Set Total context budget "
                   "(tokens) in Setup for the active LLM profile, or use a server exposing its loaded context.")
    return planned["context"], None


def three_pass_refusal(jobs, *, config=None, settings=None, admission=None):
    """-> the 400 message that stops a single or batch run before it starts,
    or None. One helper for both routes so they cannot drift (Rule 15):
    read runtime context for larger requests, then check output ceilings
    and quote coverage against the configured settings and source text."""
    config = load_app_config(CONFIG_PATH) if config is None else config
    settings = get_script_sizing_settings(config) if settings is None else settings
    context_windows = (config.get("generation") or {}).get("context_rescue_windows")
    context, refusal = (get_three_pass_admission_context(config, settings)
                        if admission is None else admission)
    if refusal:
        return refusal
    reports = []
    for job in jobs:
        text, _, identity = _get_validated_batch_source_capture(job)
        report = get_batch_script_source_preflight(
            job, text, settings, context, context_windows, get_cast_list_path_for_digest(identity[0], DATA_DIR))
        reports.append((job["filename"], report))
    return (output_ceiling_refusal(settings, reports)
            or unquoted_book_refusal(settings, reports))


def unquoted_book_refusal(settings, reports):
    """Dialogue detection "Quote marks only" on a book that does not use quote
    marks would silently narrate the whole book - the plausible-looking
    non-result Rule 21 warns about - so it is refused with the count."""
    if settings["segmentation"] != "quotes":
        return None
    for name, report in reports:
        seg = report["segmentation"]
        refusal = get_quote_coverage_refusal(seg.get("quote_coverage", seg), name)
        if refusal:
            return refusal
    return None


def output_ceiling_refusal(settings, reports):
    """-> the 400 message when some job's largest chunk cannot be re-emitted
    within the run's output ceiling, or None when every chunk fits. Pass 1
    returns the chunk verbatim, so a chunk that needs more output tokens than
    the model may ever be asked for fails on every retry; refusing before the
    run starts is the cheaper failure."""
    over = [(name, report) for name, report in reports if report["exceeds_output_ceiling"]]
    if not over:
        return None
    name, worst = max(over, key=lambda item: item[1]["largest_predicted_completion"])
    suggested = min(report["suggested_chunk_size"] for _, report in over)
    return (f"\"Step 1: text per request\" is set to {settings['chunk_size']} characters, which is "
            f"more than this model can write back in one reply: a piece of {name} would need "
            f"about {worst['largest_predicted_completion']} tokens and the most it can reply is "
            f"{worst['output_ceiling']} (the profile Output ceiling, else Baseline Response Tokens in Setup or 16384 if that is lower). "
            f"Set it to {suggested} or below, or raise the profile Output ceiling / Baseline Response Tokens.")


def _get_batch_script_workers(jobs, *, config=None):
    report = build_batch_script_preflight(jobs, config=config, include_text_audit=False)
    return report["workers"], report["worst_request_tokens"], report["context_length"]

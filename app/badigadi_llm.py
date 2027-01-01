"""LLM request, retry, failover, and chunk execution helpers extracted from generate_script."""

import hashlib
import json
import math
import os
import re
import sys
import time
import uuid
from badigadi_artifacts import (
    REQUEST_LOG_MAX_BYTES,
    SEGMENT_REPLY_LIMIT,
    _rotate_log_if_large,
    get_chunk_rejection_evidence,
    get_llm_request_log_metadata,
    get_rejection_evidence_lines,
    get_request_log_path,
    get_response_log_path,
    get_returned_values_note,
)
from badigadi_json_repair import AdjacentArrayOverlapError, MAX_REPLY_JSON_DEPTH, load_reply_json
from chunk_quality import (
    get_near_miss_rank,
    is_extra_text_finding,
    is_segment_near_miss,
    is_trigram_only_near_miss,
    validate_chunk_quality,
)
from config_settings import get_llm_retry_delay_settings
from core import AUTO_PAUSE_MARKER
from dataclasses import dataclass, field, replace
from default_prompts import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT
from json_depth import JSONDepthError, loads_bounded
from llm_provider import (
    FailoverClient,
    RunProfileChanged,
    RunRequestAdmissionError,
    begin_script_attempt,
    classify_llm_error,
    get_completion_sampling_options,
    get_reasoning_effort_error,
    get_retry_delay,
    is_failover_eligible,
    is_transport_failure,
    merge_provider_extra_body,
    read_script_refusal,
    record_script_response,
)
from lmstudio_settings import TokenBudgetError, get_effective_max_tokens, get_next_retry_max_tokens
from script_repair import build_deterministic_repair
from speaker_identity import stabilize_speaker_identities
from typing import Literal
from utils import file_lock
from validation_reporting import format_validation_findings, get_text_fingerprint

@dataclass
class LLMGenParams:
    """LLM prompt + sampling settings shared by script generation and review.

    Groups the knobs previously threaded as ~9 separate arguments through
    process_chunk()/review_batch() and their callers. `system_prompt` and
    `user_prompt_template` are optional overrides; each caller falls back to its
    own module default when they are None.

    NOTE: the sampling defaults below are a script-generation baseline only. The
    review pass uses different tuned values (higher max_tokens, lower temperature,
    top_k=20) and always constructs this explicitly, so don't rely on these
    defaults for review — pass review's values in.
    """
    system_prompt: str | None = None
    user_prompt_template: str | None = None
    max_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.8
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float = 0.0
    banned_tokens: list | None = None
    context_length: int | None = None
    hard_max_tokens: int = 16384
    segment_temperature: float | None = None
    attribute_temperature: float | None = None
    instruct_temperature: float | None = None
    segment_output_ratio: float = 3.0
    # pass-1 mode (three_pass_generate.SEGMENTATION_MODES); the single-pass
    # path never pre-segments, so "llm" here
    segmentation: str = "llm"
    # #744 pass-1 output format (three_pass_generate.PASS1_FORMATS)
    pass1_format: str = "ordinary"
    reasoning_allowance: int = 0
    # Completed model calls observed in this three-pass run. Until one has been
    # seen, a reasoning model's allowance is unknown, so Pass 2/3 requests stay
    # at the full max_tokens (three_pass_generate.resolve_index_output_ceiling).
    observed_calls: int = 0
    reasoning_effort: str | None = None
    # LM Studio honours seed: same seed twice is identical, a different seed
    # differs, no seed varies. That is what lets sampled voting stay
    # reproducible instead of trading determinism for accuracy.
    seed: int | None = None
    # Kept at the end so legacy positional constructors retain their meaning.
    attribute_system_prompt: str | None = None
    # Wire format the model is asked to emit: "json" (shipped) or "lines".
    # See response_codecs; the compact form drops ~25% of output tokens on real
    # scripts, all of it wrapper around prose the quality gate measures anyway.
    output_format: str = "json"
    provider_extra_body: dict | None = None
    # "auto" sends response_schema (when a pass sets one) as a request-level
    # JSON schema and falls back for the run if the server rejects it; "off"
    # never sends it. response_schema is set per pass, not from config.
    structured_output: str = "auto"
    response_schema: dict | None = None
    api_retry_limit: int | None = None
    retry_initial_delay_seconds: float = 0
    retry_multiplier: float = 2
    retry_max_delay_seconds: float = 30
    retry_jitter: float = 0
    segment_system_prompt: str | None = None
    segment_user_prompt_template: str | None = None
    instruct_system_prompt: str | None = None
    instruct_user_prompt_template: str | None = None
    # What to do when the API retry budget runs out on a RETRYABLE error (rate
    # limit, 5xx, timeout): "fail" gives the chunk up as today; "pause" freezes
    # the run in place so an operator can fix the provider and press Resume,
    # which retries the same request with a fresh budget. A non-retryable
    # error (content policy) never pauses - retrying it cannot succeed.
    on_api_exhaustion: str = "fail"
    # Per-run capability cache shared by dataclasses.replace() retries. Kept at
    # the end so legacy positional constructors retain their meaning.
    schema_rejected_by: set = field(default_factory=set, repr=False,
                                    compare=False)
    # Independent pass-1 quote-classification constraints. These affect only
    # the quote-region gate; source coverage, ordering, duplication, Unicode,
    # schema, and output-size checks remain active when either is disabled.
    # Kept after every older field so legacy positional constructors retain
    # their meaning.
    quoted_must_be_spoken: bool = True
    unquoted_must_be_narrator: bool = True
    request_admission: object = field(default=None, repr=False, compare=False)
    # Appended to preserve positional constructors from older releases.
    max_input_tokens: int | None = None
    # Preserve task policy independently of a serving profile override.
    task_max_tokens: int | None = None
    task_hard_max_tokens: int | None = None
    # A request-specific safety ceiling survives serving-profile switches.
    request_output_ceiling: int | None = None
    # Explicit literal annotation policy; default speech transformations unchanged.
    literal_source_preserving: bool = False
    # Initial window allowance; truncation retries retain the task hard ceiling.
    request_initial_max_tokens: int | None = None
    # Experimental review transport; full-text boundary editing remains default.
    review_labels_only: bool = False
    # Pure resolver(params, profile_bound=False), refreshed after profile changes.
    request_params_resolver: object = field(default=None, repr=False, compare=False)
    reasoning_reservation: dict | None = field(default=None, repr=False, compare=False)
    # Pass 2's user template from a default-shaped attribution preset. Its own
    # field because user_prompt_template is the Pass 1/3 fallback, and a
    # {roster}/{batch} template there crashed Pass 1 with KeyError 'roster'.
    # compare=False: review receipts compare params, and review never sets it.
    attribute_user_prompt_template: str | None = field(default=None, compare=False)
    # Shared live run-capability state, like schema_rejected_by; replace()
    # callers intentionally see the same endpoint-specific negotiation result.
    ordered_schema_rejected_by: set = field(default_factory=set, repr=False,
                                            compare=False)
    # Pass 3 delivery-direction mode (#1258, pass_quality.DELIVERY_DIRECTIONS).
    # "off" sends the shipped instruct prompt and output unchanged.
    delivery_direction: str = "off"
    # Appended so all legacy positional constructors retain their meaning.
    cast_aliases: bool = False
    cast_alias_groups: list | None = None
    # Experimental compact request instructions, separate from ordinary Pass 1.
    compact_system_prompt: str | None = None
    compact_user_prompt_template: str | None = None
    # Derived from the issuing plan on replay. compare=False: review receipts
    # compare params, and review never sets it (#2625).
    auto_quote_roles: bool | Literal["mixed_v1", "grounded_v1", "attached_v1", "governing_v1", "clause_v1", "reading_v1", "bound_v1", "reader_event_v1", "adjacent_v1"] = field(default=True, compare=False)
    # The book's whole-bracket paragraph choice (bracket_roles.get_bracket_roles),
    # None at the default. compare=False: review receipts compare params, and
    # review never sets it (#2808).
    bracket_roles: dict | None = field(default=None, compare=False)
    model_system: bool = field(default=False, compare=False)
    # How Step 1 reads the quotation marks of the book (quotation_style.get_book_style). "" is a book without a clear style
    # or a run saved without one. With None the reader looks for the style itself.
    quotation_style: str | None = field(default=None, compare=False)
    # Opt-in per-language dialogue-convention prompt pack (#3406). "off" leaves
    # all prompts, specs, and checkpoint identities unchanged.
    prompt_language: str = field(default="off", compare=False)


# The finish identifiers the OpenAI chat API documents. A provider controls
# this string, so anything else can carry reply text (#3346).
DISPLAY_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "content_filter", "function_call"})


def get_display_finish_reason(finish_reason):
    """The finish reason as the task log may show it: a documented
    identifier, None, or a fixed placeholder. The checkpoint and the local
    response log keep the original value."""
    if finish_reason is None or (isinstance(finish_reason, str) and finish_reason in DISPLAY_FINISH_REASONS):
        return finish_reason
    return "unrecognized"


def classify_length_finish(content, reasoning_tokens, already_escalated):
    """Decide what a finish_reason=length response means.

    Returns "reasoning_overflow" when a reasoning model spent its whole budget
    thinking and emitted no visible content, and has already been given one
    larger budget. Returns "escalate_once" for the first such response, and
    "truncated_output" for ordinary visible truncation, which keeps its existing
    retry and subdivision handling. Rule 10: one policy, applied the same way on
    every attempt.
    """
    if reasoning_tokens and not (content or "").strip():
        return "reasoning_overflow" if already_escalated else "escalate_once"
    return "truncated_output"


def redact_recovery_value(value, key=None):
    """Copy recovery data while removing values that are likely credentials."""
    def _is_sensitive(item_key):
        return bool(item_key and any(
            token in item_key.lower()
            for token in ("api_key", "apikey", "token", "secret", "password", "authorization")
        ))

    if _is_sensitive(key):
        return "[REDACTED]"
    if not isinstance(value, (dict, list)):
        return value

    def _new_container(item):
        return {} if isinstance(item, dict) else []

    def _frame(item, target):
        children = (list(item.items()) if isinstance(item, dict)
                    else [(None, entry) for entry in item])
        return [item, target, children, 0]

    # Explicit stack avoids RecursionError on deep extra_body dicts/lists on
    # both Python 3.10 and Python 3.14; active-ancestor ids handle cycles while
    # still copying shared non-cyclic references normally.
    root = _new_container(value)
    active = {id(value)}
    stack = [_frame(value, root)]
    while stack:
        source, target, children, index = stack[-1]
        if index >= len(children):
            active.remove(id(source))
            stack.pop()
            continue
        stack[-1][3] = index + 1
        child_key, child_value = children[index]
        if isinstance(source, dict) and _is_sensitive(child_key):
            out = "[REDACTED]"
        elif isinstance(child_value, (dict, list)):
            if id(child_value) in active:
                out = "[CIRCULAR]"
            else:
                out = _new_container(child_value)
                active.add(id(child_value))
                stack.append(_frame(child_value, out))
        else:
            out = child_value
        if isinstance(target, dict):
            target[child_key] = out
        else:
            target.append(out)
    return root


def get_response_format(params, client, *, portable=True):
    """Return a portable response_format; positional schemas require explicit opt-in."""
    if params.structured_output == "off" or not params.response_schema:
        return None
    if str(getattr(client, "base_url", "")) in getattr(
            params, "schema_rejected_by", set()):
        return None
    endpoint = str(getattr(client, "base_url", ""))
    schema = params.response_schema["schema"]
    if not portable and endpoint not in getattr(params, "ordered_schema_rejected_by", set()):
        schema = params.response_schema.get("ordered_schema", schema)
    return {"type": "json_schema",
            "json_schema": {"name": params.response_schema.get("name", "entries"),
                            "strict": True,
                            "schema": schema}}


def is_schema_rejection(error):
    """A 4xx that names the structured-output feature, as opposed to any
    other bad request: the server does not support response_format."""
    if isinstance(error, TypeError):
        text = str(error).lower()
        # An in-process client (distill_eval.LocalClient) without the kwarg.
        return "response_format" in text and "unexpected keyword" in text
    status = getattr(error, "status_code", None)
    if status not in (400, 422):
        return False
    text = str(error).lower()
    # Gateways may prefix an explicit feature rejection with "Invalid schema".
    # Match the rejected response_format itself before checking schema errors.
    if re.search(r"response_format(?:\.type|\s+type)?\s+(?:is\s+)?"
                 r"(?:not supported|unsupported|must be one of|must be ['\"]text['\"])", text):
        return True
    if any(marker in text for marker in (
            "invalid schema", "invalid_json_schema", "json schema error",
            "schema validation error")) or ("schema" in text and "keyword" in text):
        return False
    # The second list is what a server says when it refuses the FEATURE, as
    # opposed to a bad schema ("JSON schema error at #: ..."). "must be one
    # of" / "but got" is llama.cpp's own wording for a response_format type it
    # does not know (`response_format type must be one of "text" or
    # "json_object", but got: json_schema` on a build older than json_schema
    # support), and the usual OpenAI-compatible gateway phrasing.
    return any(k in text for k in ("response_format", "json_schema")) and any(
        k in text for k in ("not supported", "unsupported", "unknown", "unexpected",
                            "must be one of", "but got", "must be 'text'", "invalid parameter",
                            "unavailable"))


def is_ordered_schema_rejection(error):
    """A tuple-specific 400/422, not an unrelated malformed schema or API error."""
    if getattr(error, "status_code", None) not in (400, 422):
        return False
    text = str(error).lower()
    if "schema" not in text and "response_format" not in text:
        return False
    if "tuple" in text and any(word in text for word in (
            "unsupported", "not supported", "not allowed")):
        return True
    if "prefixitems" in text and any(word in text for word in ("required", "use", "expected")):
        return True
    if "items" not in text:
        return False
    unquoted = text.replace("'", "").replace('"', "")
    if any(phrase in unquoted for phrase in (
            "items is not of type object",
            "items must be of type object",
            "items must be an object")):
        return True
    return (any(word in text for word in ("array", "list", "dict_type"))
            and any(word in text for word in ("object", "boolean", "dict_type"))
            and any(word in text for word in (
                "expected", "must", "not of type", "should", "got", "dict_type")))


def create_completion(client, response_format, schema_rejected_by=None,
                      run_profile_index=None, request_admission=None,
                      portable_response_format=None, ordered_schema_rejected_by=None,
                      **kwargs):
    """Negotiate positional/portable schemas, then the existing feature fallback."""
    endpoint = str(getattr(client, "base_url", ""))
    if isinstance(client, FailoverClient) and run_profile_index is not None:
        endpoint = client.get_profile_base_url(run_profile_index)
        kwargs["_run_profile_index"] = run_profile_index
        kwargs["_request_admission"] = request_admission
    while response_format:
        try:
            return client.chat.completions.create(response_format=response_format, **kwargs)
        except Exception as error:  # noqa: BLE001 - classified below
            # A non-SDK client may report a schema rejection without HTTPX hooks.
            if getattr(error, "status_code", None) is not None:
                record_script_response(error)
            if get_reasoning_effort_error(error):
                raise
            if portable_response_format and is_ordered_schema_rejection(error):
                if ordered_schema_rejected_by is not None:
                    ordered_schema_rejected_by.add(endpoint)
                print("  positional schema rejected; retaining the portable JSON schema "
                      "for this server for the rest of this run", flush=True)
                response_format = portable_response_format
                portable_response_format = None
                continue
            if not is_schema_rejection(error):
                raise
            if schema_rejected_by is not None:
                schema_rejected_by.add(endpoint)
            print("  structured output rejected by the server; "
                  "sending free-form JSON for the rest of this run", flush=True)
            break
    return client.chat.completions.create(**kwargs)


def build_extra_body(params):
    """Collect non-standard sampling options for the OpenAI-compatible call."""
    request_extra_body = {k: v for k, v in {
        "top_k": params.top_k,
        "min_p": params.min_p,
        "banned_tokens": params.banned_tokens if params.banned_tokens else None,
        "reasoning_effort": params.reasoning_effort,
        "seed": params.seed,
    }.items() if v is not None}
    return merge_provider_extra_body(params.provider_extra_body, request_extra_body)


def get_effective_request_temperature(params, model_name, client, extra_body, *,
                                      run_profile_index=None):
    """Return the planned provider's numeric temperature or a safe log label.

    The value is the one the SDK puts on the wire. A typed argument wins over
    a profile default, including a copy of that default in extra_body.
    Other request body values overlay typed arguments, and the reasoning
    adapter may remove sampling entirely. Labels ("omitted",
    "null", "invalid", "manual") keep diagnostics from claiming a numeric
    temperature that was not sent.
    """
    sampling = get_completion_sampling_options(client, {
        "model": model_name,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "presence_penalty": params.presence_penalty,
        "extra_body": extra_body,
    }, run_profile_index=run_profile_index)
    if sampling is None:
        return "manual"
    # The SDK overlays explicit extra_body onto its typed JSON body.
    extra_sampling = sampling.get("extra_body") or {}
    if "temperature" not in sampling and "temperature" not in extra_sampling:
        return "omitted"
    temperature = extra_sampling.get("temperature", sampling.get("temperature"))
    if type(temperature) is int or type(temperature) is float and math.isfinite(temperature):
        return temperature
    if temperature is None:
        return "null"
    return "invalid"


def is_overlong_index_response(quality):
    """Whether an indexed (Pass 2/3) response returned MORE rows than asked for.

    That is a runaway, not truncation: a 1-entry window answered with 960 rows
    and finish_reason=length (Qwen3-14B, 2026-10-12). A larger budget only buys
    a longer runaway."""
    return any(finding.get("code") == "alignment_violated"
               and isinstance(finding.get("returned_entries"), int)
               and isinstance(finding.get("expected_entries"), int)
               and finding["returned_entries"] > finding["expected_entries"]
               for finding in quality.get("findings", []))


def get_quality_retry_policy(finish_reason, completion_tokens, effective_max,
                             quality):
    """Return one consistent retry action for a deterministic quality failure."""
    if is_overlong_index_response(quality):
        return "retry_same_budget"
    codes = {finding["code"] for finding in quality.get("findings", [])}
    incomplete = bool({"low_source_token_recall", "low_ordered_trigram_recall",
                       "output_source_ratio"} & codes
                      and quality.get("metrics", {}).get("output_source_ratio", 1.0) < 0.9)
    near_limit = (completion_tokens is not None and effective_max
                  and completion_tokens >= effective_max * 0.9)
    if finish_reason == "length" or (incomplete and near_limit):
        return "increase_tokens"
    return "retry_same_budget"


def is_severe_chunk_truncation(quality):
    """Return whether quality evidence matches the cheap early-stop failure."""
    metrics = quality.get("metrics", {})
    codes = {finding.get("code") for finding in quality.get("findings", [])}
    return (metrics.get("output_source_ratio", 1.0) < 0.6
            and "low_source_token_recall" in codes
            and "low_ordered_trigram_recall" in codes)


def get_chunk_retry_action(quality, consecutive_severe, allow_early_split=False):
    """Choose whether a failed generation attempt should retry or split."""
    if (allow_early_split and is_severe_chunk_truncation(quality)
            and consecutive_severe >= 2):
        return "split"
    return "retry"


def record_attempt_context(observer, attempt, phase, split_part=None):
    """Label one live attempt record before handing it to its observer."""
    attempt["phase"] = phase
    if split_part is not None:
        attempt.setdefault("split_part", split_part)
        attempt["split_path"] = [split_part] + attempt.get("split_path", [])
    observer(attempt)


NEAR_MISS_RECALL_THRESHOLD = 0.75


def _has_extra_text(findings):
    return any(finding.get("code") == "context_bleed" or is_extra_text_finding(finding)
               for finding in findings)


def _is_near_miss_recall(metrics):
    """True if source coverage was close to (but under) chunk_quality.py's
    0.90 pass threshold - distinguishes an almost-complete, imprecise
    response from catastrophic early-stop truncation. Shared by
    _build_retry_feedback_message (wording) and process_chunk (bonus-retry
    eligibility) so both use the same definition of "near miss" (Rule 15).

    Diagnosed live (2026-07-19): a chunk's retry sequence hit 11%, 11%,
    11%, then 86% recall on attempt 4 (its last) - a near-complete
    response one attempt away from passing - then regressed to 5% because
    the retry message told it "you barely started, redo everything" when
    it hadn't.
    """
    if not metrics:
        return False
    recall = metrics.get("source_token_recall")
    return recall is not None and recall >= NEAR_MISS_RECALL_THRESHOLD


def _describe_missing_spans(spans, for_log=False):
    """Render chunk_quality.py's missing_source_spans as a plain-English
    clause quoting where the dropped source content begins, so the retry
    message points at specific text instead of only a coverage percentage.
    Returns "" when there are no spans (message unchanged from before).
    The task log (`for_log`) names each span by its position, not its words."""
    clauses = [(f'the passage at {"character" if span.get("unit") == "characters" else "word"} '
                f'{span.get("start_token")} '
                if for_log else f'the passage beginning "{span["preview"]} ..." ')
               + f'(about {span["token_count"]} {span.get("unit", "words")})'
               for span in spans or [] if span.get("preview")]
    if not clauses:
        return ""
    return " The missing content includes " + "; ".join(clauses) + "."


def _build_retry_feedback_message(quality, for_log=False):
    """Plain-English retry instruction instead of a raw JSON findings dump -
    the model has to act on this, not parse it. Diagnosed from a real
    production incident (2026-07-19): fresh single attempts against a known
    failing chunk succeeded 3/3 live, but retries within a rejected session
    kept producing near-identical tiny output across several tries - the
    raw `json.dumps(quality["findings"])` dump this replaced gave the model
    a list of validation codes to parse, not something to act on.

    Falls back to each finding's own human-readable `message`
    (chunk_quality.py already attaches one to every finding) for finding
    types outside the dominant incomplete-output cluster, and to the
    original JSON dump only if no messages exist at all (never worse than
    before this change).

    `for_log` renders the same message for the task log, which users post
    (#2744): source text is named by position or fingerprint, never quoted.
    Extra text takes precedence even if the response also dropped a span.
    """
    findings = quality.get("findings", [])
    codes = {finding.get("code") for finding in findings}
    if _has_extra_text(findings):
        message = ("Remove any text that is not in the source chunk. "
                   "Convert the entire chunk in order, using only the chunk's own text.")
        if "extra_output_run" in codes:
            message += " Do not repeat a passage unless the source repeats it."
            message += _describe_missing_spans(quality.get("missing_source_spans"), for_log)
        return message
    truncation_codes = {"low_source_token_recall", "low_ordered_trigram_recall",
                        "output_source_ratio"}
    if codes & truncation_codes:
        metrics = quality.get("metrics", {})
        recall = metrics.get("source_token_recall")
        coverage = f"about {recall * 100:.0f}%" if recall is not None else "too little"
        spans_hint = _describe_missing_spans(quality.get("missing_source_spans"), for_log)
        if _is_near_miss_recall(metrics):
            return (f"Your previous response was close but only covered {coverage} "
                    "of the source text, missing some content or phrasing precisely. "
                    "Review it and produce a complete, precise conversion of the "
                    "entire chunk, filling in whatever was missing." + spans_hint)
        return (f"Your previous response covered only {coverage} of the source "
                "text before stopping early. Convert the ENTIRE source chunk "
                "from beginning to end this time - do not stop partway through "
                "and do not summarize any part of it." + spans_hint)
    if "missing_source_run" in codes:
        return ("Your previous response left out part of the source text."
                + _describe_missing_spans(quality.get("missing_source_spans"), for_log)
                + " Convert every sentence of the chunk, in order, keeping the author's "
                  "wording - do not drop or summarize any part of it.")
    formatted = format_validation_findings(findings, quote_source=not for_log)
    if formatted:
        return formatted
    if for_log:
        return "findings: " + ", ".join(str(finding.get("code")) for finding in findings)
    try:
        return json.dumps(findings, ensure_ascii=False)
    except RecursionError:
        return "findings: " + ", ".join(str(finding.get("code")) for finding in findings)


def pause_for_operator(error_details):
    """Freeze this process until the operator resumes it. Returns True once
    resumed, False where a self-stop is impossible (Windows) so the caller
    falls back to failing the chunk.

    The marker line is the contract with the app: core.py's output reader sets
    the task's `paused` flag when it sees it, so the UI shows Paused and its
    Resume button (SIGCONT) is what wakes this process. Frozen, not exited:
    every accepted chunk, the checkpoint and the retry history stay exactly as
    they are, which is the point of pausing instead of failing."""
    if sys.platform == "win32":
        return False
    import signal
    print(f"{AUTO_PAUSE_MARKER} API retries exhausted "
          f"({error_details['category']}, HTTP {error_details['status_code']}). "
          "Paused; fix the provider and press Resume to retry this request.",
          flush=True)
    os.kill(os.getpid(), signal.SIGSTOP)
    print(f"{AUTO_PAUSE_MARKER} resumed; retrying with a fresh budget.", flush=True)
    return True


def retry_line(attempt, max_retries):
    """The one wording for "about to retry" - `attempt` is the 0-based attempt
    that just failed, so the next one is attempt+2 of max_retries+1, the same
    numbering as "Succeeded on retry N". A bare "Retrying..." left a user
    watching a slow model unable to tell attempt 2 from attempt 4 (#588)."""
    return f"Retrying... (attempt {attempt + 2} of {max_retries + 1})"


def get_failover_request_policy(config):
    """Resolve the request policy used when the secondary provider takes over."""
    defaults = LLMGenParams()
    policy = {name: config.get(name, getattr(defaults, name)) for name in (
        "structured_output", "api_retry_limit", "on_api_exhaustion")}
    # The config loader can return a float for an explicitly saved integer
    # default. Keep equivalent values (including signed zero) identical on disk.
    for name, value in get_llm_retry_delay_settings(config).items():
        policy[name] = float(value) or 0.0
    return policy


def ensure_run_request_params(client, params):
    """Return parameters bound to the serving profile without changing the input."""
    # Only our explicit wrapper owns runtime-profile switching; ordinary SDK
    # clients and in-process providers retain their existing caller settings.
    from llm_provider import FailoverClient
    resolver = getattr(params, "request_params_resolver", None)
    if not isinstance(client, FailoverClient):
        return resolver(params) if resolver else params
    profile = client.ensure_active_runtime_profile()
    if profile is None:
        return resolver(params) if resolver else params
    config = profile["config"]
    changes = get_failover_request_policy(config)
    changes["provider_extra_body"] = config.get("provider_extra_body")
    from llm_request_budget import get_request_limits
    limits = get_request_limits(config, profile["context_length"])
    changes["context_length"] = limits["context_length"]
    changes["max_input_tokens"] = limits["max_input_tokens"]
    # A blank secondary limit keeps the run's own task ceiling (review 32768,
    # three-pass 16384+); the dataclass default would lower it on failover.
    changes["hard_max_tokens"] = limits["max_output_tokens"] or params.task_hard_max_tokens or params.hard_max_tokens
    if params.request_output_ceiling is not None:
        changes["hard_max_tokens"] = min(changes["hard_max_tokens"], params.request_output_ceiling)
    changes["max_tokens"] = min(
        params.request_initial_max_tokens or params.task_max_tokens or params.max_tokens,
        changes["hard_max_tokens"])
    resolved = replace(params, **changes)
    return resolver(resolved, profile_bound=True) if resolver else resolved


def get_transform_metadata(transformed, key="accepted_metadata"):
    """Build detached bounded JSON for transform diagnostics or accepted provenance."""
    metadata = (transformed or {}).get(key)
    if metadata is None:
        return
    try:
        raw = json.dumps(metadata, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
        if len(raw.encode("utf-8")) > 65536:
            raise ValueError("Response transform metadata exceeds 64KiB")
        return loads_bounded(raw, max_depth=MAX_REPLY_JSON_DEPTH)
    except (JSONDepthError, RecursionError) as exc:
        raise ValueError("Response transform metadata exceeds maximum nesting depth") from exc


def call_llm_for_entries(client, model_name, sys_prompt, user_prompt, params,
                         log_name, label, max_retries=2, validate_entries=None,
                         transform_entries=None, attempt_observer=None,
                         retry_decider=None, near_miss_sink=None, codec=None,
                         _resume_state=None, _schema_rejected_by=None, segment_piece=None,
                         reasoning_retry_params=None):
    """Call the LLM and parse a JSON array of entries, with retries.

    Shared by process_chunk() (script generation) and review_batch() (review):
    the two only differed in their log file/label and failure sentinel. Returns a
    list of entries, or [] if every attempt failed to produce parseable JSON.
    `log_name` is the raw-response log basename; `label` tags each block
    (e.g. "CHUNK 3/40" or "BATCH 2/10").
    """
    run_profile_index = (client.get_active_profile_index()
                         if isinstance(client, FailoverClient) else None)
    params = ensure_run_request_params(client, params)
    if run_profile_index == 1:
        model_name = client.secondary_model
    if codec is None:
        from response_codecs import get_codec
        codec = get_codec("json")
    from llm_request_budget import (get_reasoning_token_count, get_suspect_prompt_tokens,
                                    get_suspect_prompt_tokens_message, get_usage_count)
    resume_state = _resume_state or {}
    if resume_state.get("run_profile_index") != run_profile_index:
        resume_state = {}
    retry_feedback = resume_state.get("retry_feedback")
    requested_max = resume_state.get("requested_max", params.max_tokens)
    consecutive_severe = resume_state.get("consecutive_severe", 0)
    response_fingerprints = dict(resume_state.get("response_fingerprints", {}))
    attempt_offset = resume_state.get("attempt_offset", 0)
    # Completed zero-temperature requests on this invocation's profile.
    attempted_prompts = set(resume_state.get("attempted_prompts", ()))
    # Persists across attempts: a reasoning model gets exactly one larger
    # budget before the batch is failed (Rule 10 - one retry policy).
    reasoning_escalated = resume_state.get("reasoning_escalated", False)
    learned_growth_used = resume_state.get("learned_growth_used", False)
    schema_rejected_by = (_schema_rejected_by if _schema_rejected_by is not None
                          else getattr(params, "schema_rejected_by", set()))

    def _retry_same_request(preserve_retry_state=False):
        """Retry after an external event, preserving same-provider state on resume."""
        state = None
        if preserve_retry_state:
            state = {
                "run_profile_index": run_profile_index,
                "retry_feedback": retry_feedback,
                "requested_max": requested_max,
                "consecutive_severe": consecutive_severe,
                "response_fingerprints": response_fingerprints,
                "attempted_prompts": tuple(attempted_prompts),
                "reasoning_escalated": reasoning_escalated,
                "learned_growth_used": learned_growth_used,
                "attempt_offset": attempt_offset + request_attempt,
                "quality_attempt": attempt,
            }
        return call_llm_for_entries(
            client, model_name, sys_prompt, user_prompt, params, log_name, label,
            max_retries=max_retries, validate_entries=validate_entries,
            transform_entries=transform_entries, attempt_observer=attempt_observer,
            retry_decider=retry_decider, near_miss_sink=near_miss_sink, codec=codec,
            _resume_state=state, _schema_rejected_by=schema_rejected_by, segment_piece=segment_piece,
            reasoning_retry_params=reasoning_retry_params)

    def _serving_profile_changed():
        return (run_profile_index is not None
                and run_profile_index != client.get_active_profile_index())

    # The guard can fire before the next request has an attempt record.
    last_response = None
    piece_start = segment_piece[0] if segment_piece else 0

    def _stop_identical_retry():
        if segment_piece and last_response is not None:
            last_response["stop_reason"] = "deterministic_repeat"
        print(f"  {label}: identical prompt and budget already "
              f"rejected at temperature 0; further retries cannot "
              f"differ", flush=True)

    base_messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt}
    ]

    def _attempt_prompt(feedback):
        """The user prompt the next attempt would send, feedback included."""
        prompt = user_prompt
        if feedback:
            prompt += ("\n\nYour previous response was rejected by deterministic "
                       "quality checks. Return the complete result in the required output format. "
                       f"Failures: {feedback}")
        return prompt

    def _prepare_attempt(feedback, max_tokens):
        """The prompt, messages, completion budget and temperature-0 guard key.

        The prompt is derived HERE from `feedback`, so the messages, the guard
        key and the prompt a caller logs cannot disagree about what was sent
        (Rule 15). One function so the loop and the pre-retry check cannot
        disagree about what "the same request" means either: the key is the
        prompt AND the completion budget, because a truncated response raises
        requested_max for the retry and that retry is a different request even
        though its prompt is byte-identical.
        """
        prompt = _attempt_prompt(feedback)
        prepared = base_messages if not feedback else [
            base_messages[0], {"role": "user", "content": prompt}
        ]
        effective = get_effective_max_tokens(
            max_tokens, params.context_length, prepared,
            params.hard_max_tokens, scale_to_context=False,
            max_input_tokens=params.max_input_tokens)
        return prompt, prepared, effective, (run_profile_index, prompt, effective)

    def _identical_retry_would_be_blocked(effective_temperature):
        """True when the retry the loop would send now was already rejected.

        Re-sending is useless only when the request the provider receives is a
        deterministic repeat: the exact (prompt, budget) pair the next attempt
        would carry on this profile is already in attempted_prompts and the
        planned request sends temperature 0. Feedback can change the prompt,
        and truncation can raise the budget. Either creates a different
        request. Use the same key as the guard at the top of the loop.
        """
        _prompt, _messages, _effective, key = _prepare_attempt(
            retry_feedback, requested_max)
        return effective_temperature == 0 and key in attempted_prompts

    attempt = resume_state.get("quality_attempt", 0) - 1
    advance_quality = True
    api_failures = 0
    request_attempt = 0
    retry_blocked = False

    def record_rejection(outcome, codes, quality=None):
        if attempt_record is None:
            return
        attempt_record.update(outcome=outcome, failure_codes=codes)
        if segment_piece:
            attempt_record.update(rejected_reply=reply[:SEGMENT_REPLY_LIMIT], reply_characters=len(reply))
            if quality:
                attempt_record["rejection_evidence"] = get_chunk_rejection_evidence(quality, piece_start)

    def record_acceptance():
        if attempt_record is None:
            return
        attempt_record["outcome"] = "accepted"
        if segment_piece:
            # Raw-array and regex salvage can recover the same reply.
            for key in ("rejected_reply", "reply_characters", "stop_reason"):
                attempt_record.pop(key, None)

    def _may_retry():
        """Whether this reply may still spend a retry request.

        False when the loop's own budget is spent, and also when the
        missing-payload branch stopped the retry because the deterministic
        repeat guard would block the identical request one iteration later.
        The reply is still parsed, transformed and quality-gated - and the
        last-attempt salvage still runs - but no second identical request is
        sent, and the log does not pretend this attempt was a retry.
        """
        return attempt < max_retries and not retry_blocked

    while True:
        if _serving_profile_changed():
            return _retry_same_request()
        if advance_quality:
            attempt += 1
            api_failures = 0
        if attempt > max_retries:
            break
        advance_quality = True
        request_attempt += 1
        attempt_number = attempt_offset + request_attempt
        t0 = time.time()
        truncation_retry_available = False
        # The budget this attempt was sent with, before any truncation bump.
        attempt_requested_max = requested_max
        attempt_record = None
        begin_script_attempt()
        provider_response_received = False
        prompt_tokens = completion_tokens = None
        effective_max = None
        request_id = None
        attempt_prompt = None
        effective_temperature = "unprepared"
        try:
            attempt_prompt, messages, effective_max, attempt_key = _prepare_attempt(
                retry_feedback, requested_max)
            extra_body = build_extra_body(params)
            effective_temperature = get_effective_request_temperature(
                params, model_name, client, extra_body,
                run_profile_index=run_profile_index)
            # Only when the provider actually receives a zero temperature. The
            # manual transport and reasoning profiles that strip the sampling
            # controls are not deterministic, so their repeats must still go
            # out. The key is the prompt AND the completion budget: a truncated
            # response raises requested_max for the retry, and that retry is a
            # different request even though its prompt is byte-identical.
            # Keyed on the prompt alone, this guard cancelled every budget
            # escalation at temperature 0 - measured 2026-09-12 on Muse at
            # batch 25, where 70% of windows hit max_tokens and none was ever
            # re-sent larger.
            if (effective_temperature == 0 and attempt_key in attempted_prompts
                    and not _serving_profile_changed()):
                _stop_identical_retry()
                break
            # Close the prepared request block before provider work, so a
            # timeout or terminated worker does not erase what was asked.
            # Do not hold the log lock across inference or retry/fallback.
            request_id = uuid.uuid4().hex[:12]
            request_log_error = None
            log_path = None
            response_format = get_response_format(params, client)
            portable_response_format = get_response_format(params, client, portable=True)
            if portable_response_format == response_format:
                portable_response_format = None
            try:
                log_path = get_response_log_path(log_name)
                os.makedirs(os.path.dirname(log_path), exist_ok=True)
                with file_lock(log_path):
                    request_log_path = get_request_log_path(log_path)
                    if not os.environ.get("ALEXANDRIA_RUN_ID"):
                        _rotate_log_if_large(request_log_path, max_bytes=REQUEST_LOG_MAX_BYTES)
                    metadata = get_llm_request_log_metadata(
                        request_id, model_name, params, attempt_requested_max,
                        effective_max, response_format, extra_body)
                    metadata_json = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
                    with open(request_log_path, "a", encoding="utf-8") as rf:
                        rf.write(f"\n{'='*80}\n")
                        rf.write(f"{label} | attempt {attempt_number} | request={request_id} | "
                                 f"model={model_name} | temperature={effective_temperature} | "
                                 f"max_tokens={effective_max} | scope=prepared_logical_attempt\n")
                        rf.write('REQUEST_METADATA_JSON: ' + metadata_json + '\n')
                        for message in messages:
                            rf.write(f"{'─'*80}\n[{message['role']}]\n{message['content']}\n")
                        rf.write(f"{'='*80}\n")
            except (OSError, UnicodeError, ValueError, TypeError, RecursionError) as exc:
                request_log_error = f"{type(exc).__name__}: {exc}"
                print(f"WARNING: request logging failed for {label}: {request_log_error}. "
                      "Continuing with the provider request.", flush=True)
            response = create_completion(
                client, response_format,
                schema_rejected_by=schema_rejected_by,
                portable_response_format=portable_response_format,
                ordered_schema_rejected_by=getattr(params, "ordered_schema_rejected_by", None),
                run_profile_index=run_profile_index, request_admission=params.request_admission,
                model=model_name,
                messages=messages,
                temperature=params.temperature,
                top_p=params.top_p,
                presence_penalty=params.presence_penalty,
                max_tokens=effective_max,
                extra_body=extra_body
            )
            provider_response_received = True
            usage = getattr(response, "usage", None)
            prompt_tokens = get_usage_count(usage, "prompt_tokens")
            completion_tokens = get_usage_count(usage, "completion_tokens")
            # Some OpenAI-compatible providers return a successful HTTP
            # response with no choices (or a JSON null response) during a
            # transient outage. Raise a clear provider error so the existing
            # bounded API retry path handles it; never let this surface as an
            # opaque AttributeError from ``None.choices``.
            choices = getattr(response, "choices", None) if response is not None else None
            if not choices:
                raise RuntimeError("LLM provider returned no choices")
            choice = choices[0]
            # An OpenAI-compatible server may return JSON null for content when
            # a reasoning model spent its whole budget thinking. Calling
            # .strip() on that raised AttributeError, which the caller booked as
            # a generic api_error - so the one-escalation-then-overflow policy
            # never ran on the exact responses it exists for.
            reply = choice.message.content or ""
            text = reply.strip()
            if effective_temperature == 0:
                # Successful dispatch used the planned profile. A switch
                # during the call cannot assign this response to the secondary.
                attempted_prompts.add(attempt_key)

            response_fingerprint = hashlib.sha256(
                " ".join(text.split()).encode("utf-8")).hexdigest()
            response_fingerprints[response_fingerprint] = (
                response_fingerprints.get(response_fingerprint, 0) + 1)
            repeat_count = response_fingerprints[response_fingerprint]
            finish_reason = choice.finish_reason
            suspect_prompt_tokens = get_suspect_prompt_tokens(messages, usage)
            # Reasoning models bill thinking tokens to completion_tokens but
            # return them in message.reasoning_content, so they are invisible
            # to any budget sized on the visible response.
            reasoning_tokens = get_reasoning_token_count(usage)
            reasoning_tokens_source = 'provider' if reasoning_tokens is not None else 'unreported'
            # llama.cpp returns the trace in message.reasoning_content but
            # reports no reasoning_tokens in usage, so the allowance never
            # grew and a short chunk's ceiling (512) was spent entirely on
            # thinking: local_title_001 vol. 3 failed pass 1 that way on 2026-09-15
            # under Muse reasoning low. Estimate from the trace when the
            # server does not count it.
            if reasoning_tokens is None:
                trace = getattr(choice.message, "reasoning_content", None) or ""
                if trace:
                    reasoning_tokens = max(1, len(trace) // 4)
                    reasoning_tokens_source = 'estimated_from_reasoning_content'

            # A local log failure must not consume the provider retry/failover budget.
            response_id = None
            response_log_error = None
            try:
                raw_response_id = getattr(response, 'id', None)
                response_id = raw_response_id if type(raw_response_id) is str else None
                if log_path is None:
                    log_path = get_response_log_path(log_name)
                os.makedirs(os.path.dirname(log_path), exist_ok=True)
                with file_lock(log_path):
                    if not os.environ.get("ALEXANDRIA_RUN_ID"):
                        _rotate_log_if_large(log_path)
                    metadata_json = json.dumps({
                        'version': 1, 'request_id': request_id,
                        'response_id': response_id,
                        'response_id_omitted': raw_response_id is not None and response_id is None,
                        'reasoning_tokens': reasoning_tokens,
                        'reasoning_tokens_source': reasoning_tokens_source,
                    }, ensure_ascii=False, allow_nan=False)
                    with open(log_path, "a", encoding="utf-8") as lf:
                        lf.write(f"\n{'='*80}\n")
                        lf.write(f"{label} | attempt {attempt_number} | finish_reason={finish_reason} | request={request_id}\n")
                        if usage:
                            lf.write(f"tokens: prompt={prompt_tokens if prompt_tokens is not None else '?'} "
                                     f"completion={completion_tokens if completion_tokens is not None else '?'}\n")
                        if suspect_prompt_tokens:
                            lf.write(f"prompt_tokens_suspect: reported={suspect_prompt_tokens['prompt_tokens_reported']} "
                                     f"estimate={suspect_prompt_tokens['prompt_tokens_estimate']}\n")
                        lf.write('RESPONSE_METADATA_JSON: ' + metadata_json + '\n')
                        lf.write(f"{'─'*80}\n")
                        lf.write(text)
                        lf.write(f"\n{'='*80}\n")
            except (OSError, UnicodeError, ValueError, TypeError) as exc:
                response_log_error = f"{type(exc).__name__}: {exc}"
                print(f"WARNING: response logging failed for {label}: {response_log_error}. "
                      "Keeping the provider response for validation.", flush=True)

            print(f"  finish_reason={get_display_finish_reason(finish_reason)}", end="")
            if usage:
                print(f" | tokens: prompt={prompt_tokens if prompt_tokens is not None else '?'} "
                      f"completion={completion_tokens if completion_tokens is not None else '?'}", end="")
            print(f" | took {time.time() - t0:.1f}s")
            if suspect_prompt_tokens:
                print(f"  {get_suspect_prompt_tokens_message(suspect_prompt_tokens)}", flush=True)
            if attempt_observer:
                attempt_record = {
                    "attempt": attempt_number,
                    "request_id": request_id,
                    "response_id": response_id,
                    "elapsed_seconds": round(time.time() - t0, 3),
                    "finish_reason": finish_reason,
                    "requested_max_tokens": requested_max,
                    "effective_max_tokens": effective_max,
                    "effective_temperature": effective_temperature,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    **({"prompt_tokens_suspect": True,
                        "prompt_tokens_estimate": suspect_prompt_tokens["prompt_tokens_estimate"]}
                       if suspect_prompt_tokens else {}),
                    "reasoning_tokens": reasoning_tokens,
                    "reasoning_tokens_source": reasoning_tokens_source,
                    "error": None,
                    "response_fingerprint": response_fingerprint,
                    "response_repeat_count": repeat_count,
                    **({"reasoning_reservation": dict(params.reasoning_reservation)}
                       if getattr(params, "reasoning_reservation", None) is not None else {}),
                }
                if response_log_error is not None:
                    attempt_record["response_log_error"] = response_log_error
                    if not segment_piece:
                        attempt_record["raw_response"] = text
                if request_log_error is not None:
                    attempt_record["request_log_error"] = request_log_error
                if segment_piece:
                    attempt_record.update(piece_start=piece_start, piece_end=segment_piece[1])
                    last_response = attempt_record
                attempt_observer(attempt_record)

            if finish_reason == "length":
                verdict = classify_length_finish(
                    text, reasoning_tokens, reasoning_escalated)
                if verdict == "reasoning_overflow":
                    print("  Reasoning overflow: the model spent its whole "
                          "budget thinking and returned no content. Failing "
                          "this batch instead of subdividing.")
                    record_rejection("response_rejected", ["reasoning_overflow"])
                    return []
                print(f"  WARNING: Response was truncated (hit effective max_tokens={effective_max}). "
                      "Check your AI model server's context size and output token limit.")
                if attempt < max_retries:
                    next_max = get_next_retry_max_tokens(
                        requested_max, "token_truncated", params.hard_max_tokens)
                    retry_params = params
                    if not learned_growth_used and reasoning_tokens and reasoning_retry_params:
                        learned = reasoning_retry_params(reasoning_tokens)
                        if learned is not None:
                            retry_params = ensure_run_request_params(client, learned)
                            next_max = retry_params.hard_max_tokens
                            learned_growth_used = True
                    next_effective = get_effective_max_tokens(
                        next_max, retry_params.context_length, base_messages,
                        retry_params.hard_max_tokens, scale_to_context=False,
                        max_input_tokens=retry_params.max_input_tokens)
                    if next_effective > effective_max:
                        params = retry_params
                        print(f"  Token budget: requested={requested_max}, effective={effective_max}, "
                              f"next_requested={next_max}, next_effective={next_effective}")
                        requested_max = next_max
                        retry_feedback = None
                        truncation_retry_available = True
                        if verdict == "escalate_once":
                            reasoning_escalated = True
                    else:
                        print(f"  Token escalation exhausted: effective budget cannot grow "
                              f"beyond {effective_max} in the loaded context.")

        except Exception as e:
            if isinstance(e, (TokenBudgetError, RunProfileChanged, RunRequestAdmissionError)):
                category = ("context_budget" if isinstance(e, TokenBudgetError) else
                            "profile_changed" if isinstance(e, RunProfileChanged) else "request_admission")
                error_details = {"category": category, "status_code": None, "retryable": False}
            else:
                error_details = classify_llm_error(e)
                refusal = read_script_refusal(e)
                if refusal == "reasoning_effort":
                    error_details["permanent"] = True
                elif refusal and error_details["category"] != "context_budget":
                    error_details = {"category": refusal, "status_code": error_details["status_code"],
                                     "retryable": False, "permanent": True,
                                     "message_key": f"error.llm.{refusal}"}
            # HTTP exceptions include the provider body. Only classifier-owned
            # text may reach a checkpoint, the recovery panel or the task log.
            diagnostic = error_details.get("error", error_details["category"])
            if error_details["status_code"] is None and getattr(e, "body", None) is None:
                diagnostic = e
            api_retry_limit = (params.api_retry_limit if params.api_retry_limit is not None
                               else max_retries)
            can_retry = error_details["retryable"] and api_failures < api_retry_limit
            api_failures += 1
            retry_delay = (get_retry_delay(
                params.retry_initial_delay_seconds, params.retry_multiplier,
                params.retry_max_delay_seconds, api_failures,
                jitter=params.retry_jitter)
                if can_retry else None)
            if attempt_observer:
                # A reply can report usage even when it has no usable choices.
                # If it was already observed above, do not record its usage twice.
                unrecorded_reply = provider_response_received and attempt_record is None
                attempt_observer({"attempt": attempt_number,
                                  **({"piece_start": piece_start, "piece_end": segment_piece[1]}
                                     if segment_piece else {}),
                                  "request_id": request_id,
                                  "elapsed_seconds": round(time.time() - t0, 3),
                                  "finish_reason": None, "requested_max_tokens": requested_max,
                                  "effective_max_tokens": None,
                                  "prompt_tokens": prompt_tokens if unrecorded_reply else None,
                                  "effective_temperature": effective_temperature,
                                  "completion_tokens": completion_tokens if unrecorded_reply else None,
                                  **({"provider_response_received": True} if unrecorded_reply else {}),
                                  **({"reasoning_reservation": dict(params.reasoning_reservation)}
                                     if getattr(params, "reasoning_reservation", None) is not None else {}),
                                  "error": f"{type(e).__name__}: {diagnostic}",
                                  **{key: error_details[key] for key in ("message_key", "message_values", "permanent")
                                     if key in error_details},
                                  **({"transport_failure": True} if is_transport_failure(e)
                                     and not provider_response_received else {}),
                                  "error_category": error_details["category"],
                                  "http_status": error_details["status_code"],
                                  "retryable": error_details["retryable"],
                                  "next_retry_seconds": retry_delay,
                                  # Diagnostic snapshot of the attempt. A
                                  # numeric temperature reflects the prepared
                                  # request. Labels are diagnostic only, and
                                  # "unprepared" means planning did not finish.
                                  "request": {
                                      "model": model_name,
                                      "system_prompt": sys_prompt,
                                      "user_prompt": (attempt_prompt
                                                      if attempt_prompt is not None
                                                      else _attempt_prompt(retry_feedback)),
                                      "temperature": effective_temperature,
                                      "top_p": params.top_p,
                                      "presence_penalty": params.presence_penalty,
                                      "max_tokens": effective_max,
                                      "extra_body_scope": "configured_before_provider_adaptation",
                                      "extra_body": redact_recovery_value(build_extra_body(params)),
                                  },
                                  "outcome": "api_error",
                                  "failure_codes": (["api_error"] if error_details["category"] == "api_error"
                                                    else ["api_error", error_details["category"]])})
            print(f"Error calling LLM API (attempt {attempt_number}) after {time.time() - t0:.1f}s "
                  f"[{error_details['category']}]: {type(e).__name__ if segment_piece else diagnostic}")
            if _serving_profile_changed():
                return _retry_same_request()
            if can_retry:
                advance_quality = False
                if retry_delay:
                    print(f"Retrying in {retry_delay:.1f}s...")
                    time.sleep(retry_delay)
                continue
            # Order of last resorts: the other profile first (a fresh provider
            # is more likely to answer than the same one later), then the
            # operator, then giving up. Local sizing/dispatch failures do not
            # qualify - a second provider cannot fix a prompt that does not
            # fit, and re-sending the book to a billed endpoint is a leak.
            switch = getattr(client, "failover", None)
            if switch is not None and is_failover_eligible(error_details) and switch(error_details):
                # The other profile takes this request and the rest of the
                # run, with a fresh budget: the failure was the provider's.
                # Content-policy refusals and auth/model errors qualify too - a
                # different provider may accept the same request.
                return _retry_same_request()
            if (error_details["retryable"]
                    and getattr(params, "on_api_exhaustion", "fail") == "pause"
                    and pause_for_operator(error_details)):
                # The same provider resumes with a fresh API budget, while the
                # quality feedback and deterministic-response guard remain valid.
                return _retry_same_request(preserve_retry_state=True)
            return []

        # Clean and extract the payload region for whichever wire format
        # this run asked for (see response_codecs).
        try:
            json_text = codec.extract(text)
        except AdjacentArrayOverlapError as exc:
            record_rejection("response_rejected", ["adjacent_array_overlap"])
            retry_feedback = f"adjacent_array_overlap: {exc}"
            print(f"Warning: {label} repeats text across adjacent arrays "
                  f"(attempt {attempt_number}): {len(str(exc).split())} words, "
                  f"{get_text_fingerprint(exc)}")
            if attempt < max_retries and (finish_reason != "length" or truncation_retry_available):
                print(retry_line(attempt, max_retries))
                continue
            return []

        extraction_unchanged = json_text == text
        raw_fallback_used = False
        if not json_text:
            record_rejection("response_rejected", ["missing_json_array"])
            print(f"Warning: Could not find {codec.name} payload in {label} "
                  f"response (attempt {attempt_number})")
            if attempt < max_retries and (finish_reason != "length" or truncation_retry_available):
                if _serving_profile_changed():
                    return _retry_same_request()
                if _identical_retry_would_be_blocked(effective_temperature):
                    # The guard would stop this retry before sending it. Stop
                    # it here instead, but keep the reply: the last-attempt
                    # raw-array salvage below is still allowed to run. Do not
                    # fake the loop index - the acceptance log must not claim
                    # this was a retry.
                    _stop_identical_retry()
                    retry_blocked = True
                else:
                    print(retry_line(attempt, max_retries))
                    continue
            # Last-attempt recovery: clean_json_string deliberately rejects
            # ambiguous multi-array structure, but repair_json_array can still
            # extract complete objects from the raw array region. It remains
            # safe only because the normal transform + deterministic quality
            # gates below must accept the reconstructed source in full.
            json_text = codec.raw_fallback(text)
            raw_fallback_used = True
            if not json_text:
                print(f"Response: {len(text)} chars, {get_text_fingerprint(text)}")
                return []
            print("  Trying quality-gated raw-array salvage after retries exhausted")

        # Try to parse, with repair attempts
        parse_with_provenance = getattr(codec, "parse_with_provenance", None)
        if parse_with_provenance is not None and attempt_record is not None:
            entries, parse_provenance = parse_with_provenance(json_text)
            if attempt_record is not None:
                attempt_record["parse_provenance"] = {
                    **parse_provenance, "codec": codec.name,
                    "extraction_unchanged": extraction_unchanged,
                    "raw_fallback_used": raw_fallback_used, "salvage_used": False}
        else:
            entries = codec.parse(json_text)
        transformed = None

        if entries or (codec.name == "json_object" and isinstance(entries, dict)):
            if transform_entries:
                transformed = transform_entries(entries)
                raw_report = get_transform_metadata(transformed, "raw_native_report")
                if attempt_record is not None and raw_report is not None:
                    attempt_record["raw_native_report"] = raw_report
                if transformed.get("unresolved"):
                    record_rejection("response_rejected", ["unresolved_deterministic_repairs"])
                    retry_feedback = "unresolved_safe_repair"
                    print(f"Warning: {label} has unresolved deterministic repairs "
                          f"(attempt {attempt_number}): {transformed['unresolved']}")
                    if _may_retry():
                        print(retry_line(attempt, max_retries))
                        continue
                    return []
                entries = transformed["entries"]
                if transformed.get("changes"):
                    print(f"  Applied {len(transformed['changes'])} deterministic chunk repair(s)")
                if transformed.get("review"):
                    print(f"  Speaker identity review: {transformed['review']}")
            if validate_entries:
                quality = validate_entries(entries)
                if attempt_record is not None and "raw_native_report" in (transformed or {}):
                    attempt_record["full_provider_report"] = get_transform_metadata({"report": quality}, "report")
                if not quality["passed"]:
                    if attempt_record is not None and (transformed or {}).get("accepted_metadata"):
                        attempt_record["quality_findings"] = quality.get("findings", [])
                    # Same as is_trigram_only_near_miss for single-pass reports,
                    # which never carry pass 1's missing_source_run finding.
                    if near_miss_sink is not None and is_segment_near_miss(quality):
                        if (not near_miss_sink
                                or get_near_miss_rank(quality) > get_near_miss_rank(near_miss_sink[0][1])):
                            near_miss_sink[:] = [(entries, quality)]
                    if attempt_record is not None:
                        record_rejection("quality_rejected", [
                            finding.get("code") for finding in quality.get("findings", [])], quality)
                        attempt_record["quality_metrics"] = quality.get("metrics", {})
                    retry_feedback = _build_retry_feedback_message(quality)
                    metrics = quality.get("metrics", {})
                    retry_policy = get_quality_retry_policy(
                        finish_reason, completion_tokens, effective_max, quality)
                    if retry_policy == "retry_same_budget" and is_severe_chunk_truncation(quality):
                        consecutive_severe += 1
                    else:
                        consecutive_severe = 0
                    if _may_retry() and retry_policy == "increase_tokens":
                        next_max = get_next_retry_max_tokens(
                            requested_max, "incomplete_output", params.hard_max_tokens)
                        if next_max != requested_max:
                            print(f"  Increasing token budget after incomplete output: "
                                  f"{requested_max} -> {next_max}")
                            requested_max = next_max
                    elif _may_retry():
                        if is_overlong_index_response(quality):
                            # The length finish above already raised the budget;
                            # an overlong answer was not cut short, so undo it.
                            requested_max = attempt_requested_max
                        print(f"  Retry policy: {retry_policy}; token budget remains {requested_max}")
                    print(f"Warning: {label} failed quality validation "
                          f"(attempt {attempt_number}): "
                          f"{_build_retry_feedback_message(quality, for_log=True)}; metrics={metrics}"
                          f"{get_returned_values_note(quality)}")
                    for line in get_rejection_evidence_lines(quality, piece_start):
                        print(line)
                    retry_evidence = max(consecutive_severe, repeat_count)
                    if (retry_decider
                            and retry_decider(quality, retry_evidence) == "split"):
                        if segment_piece and attempt_record is not None:
                            attempt_record["stop_reason"] = "adaptive_split"
                        print("  Repeated unproductive response; switching to adaptive split")
                        return []
                    if _may_retry():
                        print(retry_line(attempt, max_retries))
                        continue
                    return []
            if finish_reason == "length":
                record_rejection("response_rejected", ["token_truncated"])
                if _may_retry() and truncation_retry_available:
                    print("Retrying truncated response with a larger token budget...")
                    continue
                return []
            accepted_metadata = get_transform_metadata(transformed)
            if attempt_record is not None and accepted_metadata is not None:
                attempt_record["accepted_entry_transform"] = accepted_metadata
            if attempt > 0:
                print(f"  Succeeded on retry {attempt_number}")
            if attempt_record is not None:
                if attempt_record.get("failure_codes"):
                    attempt_record["recovery_codes"] = attempt_record.pop("failure_codes")
                record_acceptance()
            return entries

        print(f"Warning: Could not parse {label} response as JSON (attempt {attempt_number})")
        record_rejection("response_rejected", ["malformed_json"])
        print(f"JSON: {len(json_text)} chars, {get_text_fingerprint(json_text)}")

        if _may_retry() and (finish_reason != "length" or truncation_retry_available):
            print(retry_line(attempt, max_retries))
            continue
        if finish_reason == "length":
            return []

        # Last resort after every full-response retry is exhausted.
        salvaged_entries = codec.salvage(json_text)
        if salvaged_entries:
            if attempt_record is not None and "parse_provenance" in attempt_record:
                attempt_record["parse_provenance"]["salvage_used"] = True
            transformed = None
            if transform_entries:
                transformed = transform_entries(salvaged_entries)
                raw_report = get_transform_metadata(transformed, "raw_native_report")
                if attempt_record is not None and raw_report is not None:
                    attempt_record["raw_native_report"] = raw_report
                if transformed.get("unresolved"):
                    if segment_piece:
                        record_rejection("response_rejected", ["unresolved_deterministic_repairs"])
                    print("Regex-salvaged response has unresolved deterministic repairs")
                    return []
                salvaged_entries = transformed["entries"]
            if validate_entries:
                quality = validate_entries(salvaged_entries)
                if attempt_record is not None and "raw_native_report" in (transformed or {}):
                    attempt_record["full_provider_report"] = get_transform_metadata({"report": quality}, "report")
                if not quality["passed"]:
                    if attempt_record is not None and (transformed or {}).get("accepted_metadata"):
                        attempt_record["quality_findings"] = quality.get("findings", [])
                    if segment_piece or (transformed or {}).get("accepted_metadata"):
                        record_rejection("quality_rejected", [
                            finding.get("code") for finding in quality.get("findings", [])], quality)
                    codes = ", ".join(finding["code"] for finding in quality["findings"])
                    print(f"Regex-salvaged response failed quality validation: {codes}")
                    for line in get_rejection_evidence_lines(quality, piece_start):
                        print(line)
                    return []
            accepted_metadata = get_transform_metadata(transformed)
            if attempt_record is not None and accepted_metadata is not None:
                attempt_record["accepted_entry_transform"] = accepted_metadata
            print(f"Regex-salvaged {len(salvaged_entries)} entries from malformed response")
            if attempt_record is not None:
                record_acceptance()
                attempt_record["recovery_codes"] = attempt_record.pop(
                    "failure_codes", ["malformed_json"])
            return salvaged_entries

    return []


def call_llm_for_object(client, model_name, sys_prompt, user_prompt, params,
                        label, validate_object=None, max_retries=2,
                        attempt_observer=None):
    """Call the shared reliability pipeline for one JSON object payload."""
    import json
    from response_codecs import ResponseCodec
    from json_metadata import extract_bounded_json_object

    def extract(text):
        try:
            parsed = extract_bounded_json_object(str(text or ""))
            return json.dumps(parsed, ensure_ascii=False) if isinstance(parsed, dict) else ""
        except (TypeError, ValueError, json.JSONDecodeError, RecursionError):
            return ""

    def parse(payload):
        try:
            parsed = load_reply_json(payload)
        except RecursionError:
            return None
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    codec = ResponseCodec("json_object", extract, parse, parse, lambda _text: None)

    def validate(payload):
        if not isinstance(payload, dict):
            return {"passed": False, "findings": [{"code": "not_object"}]}
        if validate_object is None:
            return {"passed": True, "findings": []}
        try:
            validate_object(payload)
        except (TypeError, ValueError) as exc:
            return {"passed": False, "findings": [{"code": "invalid_object", "message": str(exc)}]}
        return {"passed": True, "findings": []}

    return call_llm_for_entries(
        client, model_name, sys_prompt, user_prompt, params,
        log_name="persona_responses.log", label=label,
        max_retries=max_retries, validate_entries=validate,
        attempt_observer=attempt_observer, codec=codec)


def _build_chunk_context(chunk_num, total_chunks, previous_entries):
    """Build the positional + character-roster context block prepended to a chunk."""
    context_parts = []

    if chunk_num == 1:
        context_parts.append("(Beginning of text)")
    elif chunk_num == total_chunks:
        context_parts.append("(End of text)")
    else:
        context_parts.append(f"(Part {chunk_num} of {total_chunks})")

    if previous_entries and len(previous_entries) > 0:
        # Build character roster for name consistency across chunks
        characters_seen = sorted(set(
            entry.get("speaker", "") for entry in previous_entries
            if entry.get("speaker", "") and entry.get("speaker", "") != "NARRATOR"
        ))
        if characters_seen:
            context_parts.append(f"Characters in this book: {', '.join(characters_seen)}")

        # Include last few entries so the model can maintain style and tone continuity
        tail = previous_entries[-3:]
        context_parts.append("\nPrevious section ended with:")
        for entry in tail:
            try:
                context_parts.append(json.dumps(entry, ensure_ascii=False))
            except RecursionError as exc:
                raise ValueError("Previous chunk entry exceeds maximum JSON nesting depth") from exc

    return "\n".join(context_parts)


def build_chunk_request_prompt(chunk, chunk_num, total_chunks, user_prompt_template,
                               previous_entries=None):
    """Render the same complete context for prediction and actual requests."""
    context = _build_chunk_context(chunk_num, total_chunks, previous_entries)
    return user_prompt_template.format(context=context, chunk=chunk)


def build_book_request_preflight(chunks, system_prompt, user_prompt_template,
                                 max_tokens, context_length, parallel,
                                 context_growth_chars=2000, reserve=512,
                                 previous_entries_by_chunk=None):
    """Predict known request contexts; unknown future context cannot promise fit."""
    requests = []
    total_chunks = len(chunks)
    for number, chunk in enumerate(chunks, 1):
        known_contexts = previous_entries_by_chunk or {}
        context_known = number == 1 or number in known_contexts
        user_prompt = build_chunk_request_prompt(
            chunk, number, total_chunks, user_prompt_template, known_contexts.get(number))
        prompt_tokens = math.ceil((len(system_prompt) + len(user_prompt)
                                   + context_growth_chars) / 3)
        predicted_completion = min(int(max_tokens), max(256, math.ceil(len(chunk) * 0.8)))
        requests.append({"chunk_number": number, "prompt_tokens": prompt_tokens,
                         "context_known": context_known,
                         "context_growth_allowance_chars": context_growth_chars,
                         "predicted_completion_tokens": predicted_completion,
                         "predicted_total_tokens": prompt_tokens + predicted_completion + reserve})
    totals = sorted(item["predicted_total_tokens"] for item in requests)
    per_slot = int(context_length or 0) // max(1, int(parallel or 1))
    worst = totals[-1] if totals else 0
    p95 = totals[max(0, math.ceil(len(totals) * 0.95) - 1)] if totals else 0
    return {"chunk_count": len(chunks), "context_length": context_length,
            "parallel": parallel, "per_slot_context": per_slot,
            "worst_predicted_tokens": worst, "p95_predicted_tokens": p95,
            "average_predicted_tokens": round(sum(totals) / len(totals), 1) if totals else 0,
            "context_complete": all(item["context_known"] for item in requests),
            "static_predicted_fits": bool(per_slot and worst <= per_slot),
            "predicted_fits": (False if not per_slot or worst > per_slot else
                               True if all(item["context_known"] for item in requests) else None),
            "required_total_context": {str(level): worst * level for level in range(1, 5)},
            "requests": requests}


def process_chunk(client, model_name, chunk, chunk_num, total_chunks, params,
                  previous_entries=None, max_retries=4, attempt_observer=None,
                  allow_early_split=False, near_miss_sink=None):
    """Process a text chunk and return JSON script entries.

    max_retries=4 (5 total attempts) rather than the previous 2 (3 attempts):
    live reproduction of two real overnight batch failures measured a genuine
    ~40% single-attempt success rate on the specific class of content that
    fails (the model occasionally stops a few lines into a chunk, right after
    a short opening dialogue exchange, despite much more source remaining) --
    NOT a 0% "impossible" case. At that rate 3 attempts succeeds ~78% of the
    time; 5 attempts succeeds ~92%. This is worth the added budget because a
    failing attempt is cheap here (the model stops in 2-10s when it's going to
    fail, vs 60-100s for a real full-length generation) -- so the added
    attempts cost little even in the worst case, while meaningfully reducing
    how often a single unlucky run costs the rest of a book (checkpoint/resume
    requires a gapless accepted-chunk prefix, Rule 9).
    """
    from response_codecs import get_codec
    output_format = getattr(params, "output_format", "json") or "json"
    # two_step runs stage 1 freeform and stage 2 as JSON, so the codec that
    # matters for the gate is the JSON one; stage 1 gets its own below.
    two_step = output_format == "two_step"
    codec = get_codec("json" if two_step else output_format)
    sys_prompt = params.system_prompt or DEFAULT_SYSTEM_PROMPT
    usr_template = params.user_prompt_template or DEFAULT_USER_PROMPT

    user_prompt = build_chunk_request_prompt(
        chunk, chunk_num, total_chunks, usr_template, previous_entries)
    established_speakers = [entry.get("speaker") for entry in (previous_entries or [])
                            if isinstance(entry, dict) and entry.get("speaker")]

    def prepare_entries(entries):
        structural = build_deterministic_repair(entries, chunk)
        if structural["unresolved"]:
            return structural
        identities = stabilize_speaker_identities(structural["entries"], established_speakers)
        return {"entries": identities["entries"],
                "changes": structural["changes"] + identities["changes"],
                "notes": structural.get("notes", []),
                "unresolved": [], "review": identities["review"]}

    local_attempts = []
    last_findings = []

    def validate_entries(entries):
        nonlocal last_findings
        quality = validate_chunk_quality(chunk, entries, literal_source_preserving=params.literal_source_preserving)
        last_findings = quality.get("findings", [])
        return quality

    def observe(attempt):
        local_attempts.append(attempt)
        if attempt_observer:
            attempt_observer(attempt)

    def call_two_step(retries):
        """Annotate freely, then serialise. The gate still scores the FINAL
        entries against the ORIGINAL chunk, so neither stage can hide a loss."""
        from response_codecs import FREEFORM_KEY
        from two_step import (CONVERSION_SYSTEM, build_conversion_prompt,
                              build_freeform_prompt, PromptShapeError)
        stage1 = call_llm_for_entries(
            client, model_name, build_freeform_prompt(sys_prompt), user_prompt,
            params, log_name="llm_responses.log",
            label=f"CHUNK {chunk_num}/{total_chunks} stage1",
            max_retries=retries, attempt_observer=observe,
            codec=get_codec("freeform"))
        if not stage1:
            print(f"  CHUNK {chunk_num}/{total_chunks} stage1 produced nothing")
            return []
        try:
            convert_prompt = build_conversion_prompt(stage1[0].get(FREEFORM_KEY))
        except PromptShapeError as exc:
            print(f"  CHUNK {chunk_num}/{total_chunks} stage1 unusable: {exc}")
            return []
        return call_llm_for_entries(
            client, model_name, CONVERSION_SYSTEM, convert_prompt, params,
            log_name="llm_responses.log",
            label=f"CHUNK {chunk_num}/{total_chunks} stage2",
            max_retries=retries,
            validate_entries=validate_entries,
            transform_entries=prepare_entries,
            attempt_observer=observe,
            codec=codec)

    def call(retries):
        if two_step:
            return call_two_step(retries)
        return call_llm_for_entries(
            client, model_name, sys_prompt, user_prompt, params,
            log_name="llm_responses.log",
            label=f"CHUNK {chunk_num}/{total_chunks}",
            max_retries=retries,
            validate_entries=validate_entries,
            transform_entries=prepare_entries,
            attempt_observer=observe,
            codec=codec,
            retry_decider=(
                (lambda quality, attempt_number: get_chunk_retry_action(
                    quality, attempt_number, allow_early_split=True))
                if allow_early_split and retries else None),
            near_miss_sink=near_miss_sink,
        )

    entries = call(max_retries)
    # One bonus attempt when the model came very close on its last try -
    # diagnosed live (2026-07-19): a chunk hit 86% recall on its final
    # attempt (one attempt away from the 90% pass threshold), then the
    # retry budget was already exhausted. See _is_near_miss_recall.
    # Two properties are deliberate, not oversights: this call passes no
    # retry_feedback (a fresh call_llm_for_entries, same as the first
    # attempt) - fresh samples measured 3/3 where feedback-looped retries
    # looped instead; and it can never trigger an early split, since
    # retry_decider is only wired up when `retries` is truthy above, and
    # this call always passes max_retries=0.
    if (not entries and local_attempts and not _has_extra_text(last_findings)
            and _is_near_miss_recall(local_attempts[-1].get("quality_metrics"))):
        print(f"  CHUNK {chunk_num}/{total_chunks} near-miss on final attempt; "
              "granting one bonus retry")
        entries = call(0)
    return entries


_SPLIT_PARAGRAPH_RE = re.compile(r"\n\s*\n")
_SPLIT_SENTENCE_RE = re.compile(
    r"(?<![.!?])[.!?]+[\"'”’»›)\]}」』）】》〉〕］]*\s+"
    r"|(?<![。！？])[。！？][。！？!?]*[」』）】》〉〕］”’\"'»›)\]]*\s*"
    r"|(?<![!?])[!?]+[」』）】》〉〕］]+\s*"
)
_SPLIT_TURN_OR_LINE_RE = re.compile(r"[」』]\s*(?=[「『])|\n+")
_CJK_SPLIT_CHAR_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
)
_SPLIT_OPEN_TO_CLOSE = {
    "「": "」",
    "『": "』",
    "（": "）",
    "【": "】",
    "《": "》",
    "〈": "〉",
    "〔": "〕",
    "［": "］",
    "“": "”",
    "(": ")",
}
_SPLIT_CLOSERS = frozenset(_SPLIT_OPEN_TO_CLOSE.values())


def _is_cjk_dense(chunk):
    """Return True when CJK letters or ideographs are at least half of non-space chars."""
    non_space = sum(not char.isspace() for char in chunk)
    if not non_space:
        return False
    return len(_CJK_SPLIT_CHAR_RE.findall(chunk)) * 2 >= non_space


def _split_offsets_outside_quotes(chunk, offsets):
    """Return candidate offsets that lie outside open paired quotes or brackets."""
    outside = []
    stack = []
    pos = 0
    for target in offsets:
        while pos < target:
            char = chunk[pos]
            closer = _SPLIT_OPEN_TO_CLOSE.get(char)
            if closer is not None:
                stack.append(closer)
            elif char in _SPLIT_CLOSERS and stack:
                if stack[-1] == char:
                    stack.pop()
                elif char in stack:
                    del stack[len(stack) - 1 - stack[::-1].index(char):]
            pos += 1
        if not stack:
            outside.append(target)
    return outside


def split_failed_chunk(chunk, minimum_chars=None):
    """Split near the midpoint at a natural boundary, or return [] if unsafe.

    Defaults to 400 chars per half (800-char chunk floor) for spaced scripts
    and 200 chars per half (400-char chunk floor, roughly 400 tokens) for
    CJK-dense text. Callers under tight token budgets can pass an explicit
    ``minimum_chars``.
    """
    is_cjk = _is_cjk_dense(chunk)
    if minimum_chars is None:
        minimum_chars = 200 if is_cjk else 400
    if minimum_chars < 1 or len(chunk) < minimum_chars * 2:
        return []
    midpoint = len(chunk) / 2
    paragraph_offsets = [match.end() for match in _SPLIT_PARAGRAPH_RE.finditer(chunk)]
    if paragraph_offsets:
        valid = [
            offset for offset in paragraph_offsets
            if len(chunk[:offset].strip()) >= minimum_chars
            and len(chunk[offset:].strip()) >= minimum_chars
        ]
        if valid:
            offset = min(valid, key=lambda value: abs(value - midpoint))
            return [chunk[:offset].strip(), chunk[offset:].strip()]
        if not is_cjk:
            return []
    for pattern in (_SPLIT_SENTENCE_RE, _SPLIT_TURN_OR_LINE_RE):
        valid = []
        for match in pattern.finditer(chunk):
            offset = match.end()
            left = chunk[:offset].strip()
            right = chunk[offset:].strip()
            if len(left) >= minimum_chars and len(right) >= minimum_chars:
                valid.append(offset)
        if not valid:
            continue
        outside = _split_offsets_outside_quotes(chunk, valid)
        if outside:
            valid = outside
        offset = min(valid, key=lambda value: abs(value - midpoint))
        return [chunk[:offset].strip(), chunk[offset:].strip()]
    return []


def process_chunk_adaptively(client, model_name, chunk, chunk_num, total_chunks,
                             params, previous_entries=None, attempt_observer=None,
                             near_miss_out=None):
    """Try a full chunk, then a bounded natural-boundary split on exhaustion.

    Each split half gets its own independent retry budget. Measured on real
    production failures: a single attempt on this class of content has roughly
    a 40-60% failure rate even at tuned sampling params (the model occasionally
    "stops" a few lines into a chunk despite the source having much more left),
    so one half failing is not rare and is not evidence the other half will
    fail too. Earlier code returned as soon as the first half failed without
    ever attempting the second half, which meant a single unlucky sample on
    part 1 could silently forfeit the model's independent, often-good chance
    on part 2 -- and since the caller treats any empty result as fatal for the
    whole book (checkpoint/resume requires a gapless accepted-chunk prefix,
    Rule 9), that one unlucky sample cost the rest of the book's chunks too.

    Splitting recurses: a part that itself exhausts its retry budget is split
    again rather than given up on. Diagnosed live (2026-07-19): a chunk failed
    identically across 3 independent full-book runs, oscillating between
    near-perfect (89-93% recall) and near-total collapse (1-11%) on otherwise
    identical retries -- not content-driven (the source text is unremarkable),
    so a smaller target has a real independent chance the original size didn't
    get. `split_failed_chunk`'s own minimum_chars floor (refuses to split
    below 800 chars for spaced text or 400 chars for CJK-dense text by default)
    already bounds the recursion depth, so no new depth limit is needed here.
    """
    # Captures the best full-chunk trigram-only near-miss (see
    # is_trigram_only_near_miss). Only accepted below if BOTH the full-chunk
    # retries and the adaptive split fail, so it never changes a chunk that
    # recovers by any means (Rule 9): a chunk that passes at 0.90 - full retry
    # or split - always takes a success return before the fallback is reached.
    near_miss = []
    budget_exhausted = False

    def observe_full(attempt):
        nonlocal budget_exhausted
        if (attempt.get("error_category") == "context_budget"
                or attempt.get("finish_reason") == "length"):
            budget_exhausted = True
        if attempt_observer:
            record_attempt_context(attempt_observer, attempt, "full")

    entries = process_chunk(client, model_name, chunk, chunk_num, total_chunks,
                            params, previous_entries=previous_entries,
                            allow_early_split=True, near_miss_sink=near_miss,
                            attempt_observer=observe_full)
    if entries:
        return entries, False
    parts = (split_failed_chunk(chunk, minimum_chars=200)
             if budget_exhausted and len(chunk) < 800
             else split_failed_chunk(chunk))
    if not parts:
        _report_near_miss(near_miss, near_miss_out)
        return _accept_near_miss(near_miss, chunk_num, total_chunks), False
    print(f"  Adaptive split: chunk {chunk_num}/{total_chunks} -> "
          f"{len(parts[0])} + {len(parts[1])} chars")
    combined = []
    any_part_failed = False
    part_results = []
    for part_number, part in enumerate(parts, 1):
        context_entries = list(previous_entries or []) + combined
        part_near_miss = []
        part_entries, _ = process_chunk_adaptively(
            client, model_name, part, chunk_num, total_chunks, params,
            near_miss_out=part_near_miss,
            previous_entries=context_entries,
            attempt_observer=(
                (lambda attempt, part_number=part_number: record_attempt_context(
                    attempt_observer, attempt, "split", part_number))
                if attempt_observer else None))
        part_results.append((part_entries, part_near_miss))
        if not part_entries:
            print(f"  Adaptive split part {part_number}/{len(parts)} failed"
                  + (" (a trigram-only near-miss was kept)" if part_near_miss else ""))
            any_part_failed = True
            continue
        combined.extend(part_entries)
    if any_part_failed:
        # A PART THAT NEARLY SUCCEEDED USED TO BE THROWN AWAY. seriesb06 failed
        # five times on chunk 27 this way: the full chunk never produced a
        # trigram-only near-miss (its recall was below 0.90 too, so two codes
        # fired), the split produced one part at 0.8868 - a clean trigram-only
        # near-miss over the 0.82 floor - and the sibling part failed outright,
        # which discarded it and forfeited the whole book.
        #
        # Rebuild the chunk from whatever each part managed, using a part's
        # near-miss entries where it has them, and judge the RESULT against the
        # full chunk. The 0.90 gate stays authoritative: this is accepted only
        # if the recombined text is itself a trigram-only near-miss, the same
        # test used a few lines below for the all-parts-succeeded case. Still
        # exhaustion-only, and a chunk that recovers by any other means has
        # already returned above (Rule 9).
        salvaged, used_near_miss = [], False
        for part_entries, part_near_miss in part_results:
            if part_entries:
                salvaged.extend(part_entries)
            elif part_near_miss:
                salvaged.extend(part_near_miss)
                used_near_miss = True
            else:
                salvaged = []
                break
        if salvaged and used_near_miss:
            salvaged_quality = validate_chunk_quality(chunk, salvaged, literal_source_preserving=params.literal_source_preserving)
            # PASSING IS THE BEST CASE, not a disqualification. An earlier
            # version asked only is_trigram_only_near_miss, which requires
            # `not passed` - so a rebuild that cleared 0.90 outright was thrown
            # away while a worse one was kept. Accept either, and nothing below.
            if (salvaged_quality["passed"]
                    or is_trigram_only_near_miss(salvaged_quality)):
                print(f"  CHUNK {chunk_num}/{total_chunks} rebuilt from split "
                      f"parts including a trigram-only near-miss "
                      f"({'passes 0.90' if salvaged_quality['passed'] else 'near-miss'}, "
                      f"ordered_trigram_recall="
                      f"{salvaged_quality['metrics']['ordered_trigram_recall']})")
                return salvaged, True
        _report_near_miss(near_miss, near_miss_out)
        return _accept_near_miss(near_miss, chunk_num, total_chunks), True
    combined_quality = validate_chunk_quality(chunk, combined, literal_source_preserving=params.literal_source_preserving)
    if not combined_quality["passed"]:
        # The recombined halves clear the 0.90 gate for most split recoveries.
        # When they instead land as a whole-chunk trigram-only near-miss - the
        # case where the model only reaches near-complete quality on the smaller
        # split targets, never on the full chunk (e.g. real books whose sole
        # near-miss telemetry is in the split phase) - accept it here rather than
        # forfeiting the whole book. Still exhaustion-only and zero blast radius:
        # a combined result that passes 0.90 takes the success return below
        # unchanged, so no already-accepted chunk is affected.
        if is_trigram_only_near_miss(combined_quality):
            print(f"  Adaptive split recombination accepted as trigram-only near-miss "
                  f"(ordered_trigram_recall="
                  f"{combined_quality['metrics']['ordered_trigram_recall']})")
            return combined, True
        print("  Adaptive split recombination failed original-chunk validation")
        return _accept_near_miss(near_miss, chunk_num, total_chunks), True
    return combined, True


def _report_near_miss(near_miss, near_miss_out):
    """Hand a failing call's captured near-miss entries back to its caller.

    A split part that reaches a trigram-only near-miss still returns [] - it did
    not clear the 0.90 gate - but the parent may be able to rebuild the whole
    chunk from it. Without this the material is simply lost, which is how
    seriesb06 forfeited a book five times over a chunk one of whose halves was
    at 0.8868.
    """
    if near_miss_out is None or not near_miss or not is_trigram_only_near_miss(near_miss[0][1]):
        return
    near_miss_out[:] = list(near_miss[0][0])


def _accept_near_miss(near_miss, chunk_num, total_chunks):
    """Return a captured full-chunk trigram-only near-miss's entries as a last
    resort after full retries and adaptive split are both exhausted, else [].

    This is the ONLY place the near-miss is accepted, and only on failure-return
    paths, so a chunk that recovers by any means never reaches it (zero change
    to already-accepted chunks). The caller's post-return gate re-checks the
    same is_trigram_only_near_miss condition before committing the chunk.
    """
    if not near_miss or not is_trigram_only_near_miss(near_miss[0][1]):
        return []
    entries, quality = near_miss[0]
    print(f"  CHUNK {chunk_num}/{total_chunks} accepted as trigram-only near-miss "
          f"after full exhaustion (ordered_trigram_recall="
          f"{quality['metrics']['ordered_trigram_recall']})")
    return entries

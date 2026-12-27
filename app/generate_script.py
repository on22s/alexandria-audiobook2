if __name__ == '__main__':
    from review_startup import install_path_free_excepthook
    install_path_free_excepthook()

import argparse
import json
import os
import sys
import time
from attribution_adapter import AdapterError
from badigadi_artifacts import (
    _rotate_log_if_large,
    build_final_generation_repair,
    build_generation_quality_manifest,
    clear_generation_checkpoint,
    get_chunk_rejection_evidence,
    get_generation_checkpoint_path,
    get_generation_fingerprint,
    get_generation_quality_path,
    get_llm_request_log_metadata,
    get_rejection_evidence_lines,
    get_request_log_path,
    get_response_log_path,
    get_returned_values_note,
    load_generation_checkpoint,
    passes_final_generation_gate,
    print_pronunciation_rule_losses,
    publish_completed_generation,
    save_generation_checkpoint,
    save_generation_quality_manifest,
    validate_generation_output_path,
)
from badigadi_json_repair import (
    AdjacentArrayOverlapError,
    MAX_REPLY_JSON_DEPTH,
    _extract_valid_json_objects,
    _get_boundary_overlap,
    _json_text_nesting_exceeds,
    clean_json_string,
    get_json_array_parse_result,
    load_reply_json,
    repair_json_array,
    salvage_json_entries,
)
from badigadi_llm import (
    LLMGenParams,
    _accept_near_miss,
    _build_chunk_context,
    _build_retry_feedback_message,
    _is_near_miss_recall,
    _report_near_miss,
    build_book_request_preflight,
    build_chunk_request_prompt,
    build_extra_body,
    call_llm_for_entries,
    call_llm_for_object,
    classify_length_finish,
    create_completion,
    ensure_run_request_params,
    get_chunk_retry_action,
    get_display_finish_reason,
    get_failover_request_policy,
    get_quality_retry_policy,
    get_response_format,
    get_transform_metadata,
    is_ordered_schema_rejection,
    is_overlong_index_response,
    is_schema_rejection,
    pause_for_operator,
    process_chunk,
    process_chunk_adaptively,
    redact_recovery_value,
    split_failed_chunk,
)
from badigadi_source_chunks import (
    _safe_cut_points,
    fix_mojibake,
    get_preprocessed_source,
    get_valid_chunk_size,
    split_into_chunk_records,
    split_into_chunks,
)
from chunk_quality import is_trigram_only_near_miss, validate_chunk_quality
from chunk_status_journal import is_active_script_output
from config_settings import get_generation_config, get_llm_retry_delay_settings, load_app_config
from core import llm_timeout_seconds
from default_prompts import DEFAULT_SYSTEM_PROMPT, DEFAULT_USER_PROMPT
from dialogue_spans import apply_dialogue_map
from generation_checkpoint_shards import GenerationCheckpointShards
from generation_completion import get_file_sha256, get_generation_input
from llm_provider import (
    classify_llm_error,
    get_effective_authorization,
    get_provider_extra_body,
    get_run_model_binding,
    make_run_client,
)
from lmstudio_settings import (
    TokenBudgetError,
    ensure_ideal_settings,
    get_active_llm_config,
    get_effective_max_tokens,
    get_next_retry_max_tokens,
)
from narrator_prompt import (
    add_first_person_awareness,
    add_narrator_prior,
    get_valid_narrator_name,
    is_narrator_attested,
)
from repair_source_encoding import preflight_source
from review_startup import get_safe_file_name
from script_preflight import (
    MAX_REPLACEMENT_SHARE,
    audit_script,
    audit_unicode_text,
    replacement_load_is_acceptable,
    replacement_repair_hint,
)
from script_repair import build_deterministic_repair
from source_normalization import strip_known_front_matter
from speaker_identity import build_speaker_consistency_report, stabilize_speaker_identities
from utils import (
    atomic_json_write,
    file_lock,
    get_app_config_path,
    get_runtime_data_dir,
    is_generic_speaker,
)

__all__ = (
    "AdjacentArrayOverlapError",
    "LLMGenParams",
    "MAX_REPLACEMENT_SHARE",
    "MAX_REPLY_JSON_DEPTH",
    "TokenBudgetError",
    "apply_dialogue_map",
    "atomic_json_write",
    "audit_script",
    "build_book_request_preflight",
    "build_chunk_request_prompt",
    "build_deterministic_repair",
    "build_extra_body",
    "build_final_generation_repair",
    "build_generation_quality_manifest",
    "call_llm_for_entries",
    "call_llm_for_object",
    "classify_length_finish",
    "classify_llm_error",
    "clean_json_string",
    "clear_generation_checkpoint",
    "create_completion",
    "ensure_ideal_settings",
    "ensure_run_request_params",
    "file_lock",
    "fix_mojibake",
    "get_chunk_rejection_evidence",
    "get_chunk_retry_action",
    "get_display_finish_reason",
    "get_effective_max_tokens",
    "get_failover_request_policy",
    "get_file_sha256",
    "get_generation_checkpoint_path",
    "get_generation_fingerprint",
    "get_generation_input",
    "get_generation_quality_path",
    "get_json_array_parse_result",
    "get_llm_request_log_metadata",
    "get_next_retry_max_tokens",
    "get_preprocessed_source",
    "get_quality_retry_policy",
    "get_rejection_evidence_lines",
    "get_request_log_path",
    "get_response_format",
    "get_response_log_path",
    "get_returned_values_note",
    "get_runtime_data_dir",
    "get_transform_metadata",
    "get_valid_chunk_size",
    "is_ordered_schema_rejection",
    "is_overlong_index_response",
    "is_schema_rejection",
    "is_trigram_only_near_miss",
    "json",
    "load_app_config",
    "load_generation_checkpoint",
    "load_reply_json",
    "main",
    "make_run_client",
    "passes_final_generation_gate",
    "pause_for_operator",
    "preflight_source",
    "print_pronunciation_rule_losses",
    "process_chunk",
    "process_chunk_adaptively",
    "publish_completed_generation",
    "redact_recovery_value",
    "repair_json_array",
    "salvage_json_entries",
    "save_generation_checkpoint",
    "save_generation_quality_manifest",
    "split_failed_chunk",
    "split_into_chunk_records",
    "split_into_chunks",
    "stabilize_speaker_identities",
    "strip_known_front_matter",
    "sys",
    "time",
    "validate_chunk_quality",
    "validate_generation_output_path",
)


def main():
    parser = argparse.ArgumentParser(description="Generate annotated script from a book file.")
    parser.add_argument("input_file", help="Path to the input text/epub file")
    parser.add_argument("--literal-source-preserving", action="store_true",
                        help="Require ordered literal source words; defer speech expansions to speech preparation.")
    parser.add_argument("--output", default=None, help="Output JSON path (default: ../annotated_script.json)")
    parser.add_argument("--model", default=None, help="Generation model for this run; config.json is unchanged.")
    parser.add_argument("--strip-front-matter", action=argparse.BooleanOptionalAction, default=True,
                         help="Strip known non-narrative compiler front matter (translator's "
                              "note / table of contents) before generation")
    parser.add_argument("--chunk-size", type=int, default=None,
                         help="Override generation.chunk_size (chars per LLM call) for this "
                              "run only, without editing config.json. Smaller chunks shorten "
                              "each call's output. The chunk size is part of the generation "
                              "fingerprint, so a different value starts a fresh checkpoint.")
    parser.add_argument("--output-format", choices=("json", "lines", "two_step"),
                        default="json",
                        help="wire format the model is asked to emit. 'lines' "
                             "uses SPEAKER|INSTRUCT|TEXT, which measured ~25%% "
                             "fewer output tokens than the JSON the model "
                             "actually emits, on 100,776 real entries. The "
                             "RULES half of the prompt is identical either way; "
                             "only the format spec is rewritten. It is part of "
                             "the generation fingerprint, so switching starts a "
                             "fresh checkpoint.")
    parser.add_argument("--narrator", default=None,
                        help="Name of the first-person narrator, if the book "
                             "has one. Measured on PDNC gold: telling the model "
                             "who narrates took attribution from 61.7%% to 79.4%% "
                             "over 720 rows (pdnc_narrator_prior__clean-3book.json), "
                             "and production has never passed it.")
    args = parser.parse_args()

    input_file_path = args.input_file
    input_name = get_safe_file_name(input_file_path)
    print(f"Processing book from: {input_name}")

    if not os.path.exists(input_file_path):
        print(f"Error: Input file not found: {input_name}")
        sys.exit(1)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app_dir = os.path.dirname(__file__)
    data_dir = get_runtime_data_dir(root)
    output_path = args.output or os.path.join(data_dir, "annotated_script.json")
    try:
        validate_generation_output_path(input_file_path, output_path)
    except ValueError as exc:
        parser.error(str(exc))

    from book_state_transaction import get_book_operation_token
    active_token = get_book_operation_token(data_dir) if is_active_script_output(data_dir, output_path) else None
    book_content, input_sha256 = get_generation_input(input_file_path)

    book_content, preprocessing = get_preprocessed_source(
        book_content, strip_front_matter=args.strip_front_matter)
    source_normalizations = preprocessing["source_normalizations"]
    if source_normalizations:
        print(f"Normalized {len(source_normalizations)} known source corruption(s) in memory; "
              "the upload was not modified.")
    front_matter_removed = preprocessing["front_matter_removed"]
    # Publisher colophon: copyright page, ISBN/CIP block, imprint lines. The
    # three-pass path has always stripped this; the single-pass path did not,
    # so a published book's chunk 1 was its legal notice. The model has no way
    # to turn "This book is a work of fiction. Names, characters..." into
    # annotated dialogue, and the coverage gate then failed the chunk for not
    # reproducing it - setcx18 retried chunk 1 eight times before this.
    publisher_matter = preprocessing["publisher_matter"]
    if publisher_matter["front_paragraphs"] or publisher_matter["back_paragraphs"]:
        print(f"Stripped publisher matter: "
              f"{publisher_matter['front_paragraphs']} paragraph(s) from the "
              f"front, {publisher_matter['back_paragraphs']} from the back")
    if front_matter_removed:
        print(f"Stripped {front_matter_removed['removed_chars']} characters of known "
              "front matter (translator's note / table of contents) before generation")
    # PREFLIGHT. Name every known damage class before spending GPU time.
    #
    # Damage in a source file otherwise surfaces as a generation failure
    # twenty minutes in, and reads like a model problem. Daisy Miller died at
    # chunk 2 of 22 because its apostrophes had been stripped - "She s got to
    # give me some candy" - and 17 of the 28 public-domain novels carry the
    # same damage. setcx18 needed five separate fixes before it would generate
    # at all. None of that was visible when the user picked the file.
    preflight = preflight_source(book_content)
    for line in preflight["messages"]:
        print(line)
    book_content = preflight["text"]

    source_unicode = audit_unicode_text(book_content)
    print(f"Source scripts: {', '.join(source_unicode['scripts']) or 'none'}; "
          f"NFC normalized: {source_unicode['is_nfc']}")
    # Unsafe control characters stay a hard refusal: they are never legitimate
    # prose and can break downstream parsing.
    if source_unicode["unsafe_controls"]:
        print("Error: source contains unsafe control characters; "
              f"details={source_unicode}")
        sys.exit(1)
    # Replacement characters are graded rather than absolute. A file decoded
    # with the wrong codec loses every non-ASCII character, and setcx18 - one
    # of the four gold-annotated books - was excluded from every measurement
    # because of 6,662 of them, 1.40% of the file. Deterministic repair brings
    # that to 0.26%, and the remainder is genuinely ambiguous: accented
    # letters, ellipses and dashes that no rule and no model resolved reliably.
    #
    # Refusing at any count meant a repaired book was as unusable as a corrupt
    # one. The threshold sits between the two, so it still refuses the raw file
    # and now accepts the repaired one. It is not a claim that stray
    # replacement characters are harmless - `verbalize_symbols` drops them at
    # the TTS boundary (goal 5.1), so they never reach the engine either way.
    replacement_count = source_unicode["replacement_character_count"]
    replacement_share = replacement_count / max(1, len(book_content))
    if not replacement_load_is_acceptable(replacement_count, len(book_content)):
        print(f"Error: source is {replacement_share:.2%} replacement "
              f"characters ({replacement_count}), above the "
              f"{MAX_REPLACEMENT_SHARE:.2%} limit.")
        print(replacement_repair_hint())
        sys.exit(1)
    if replacement_count:
        print(f"WARNING: source carries {replacement_count} replacement "
              f"characters ({replacement_share:.3%}), under the "
              f"{MAX_REPLACEMENT_SHARE:.2%} limit. These are positions where "
              "the original character is unrecoverable; they are dropped "
              "before synthesis, so affected words will be missing a letter "
              "or mark in the audio.")

    print(f"Read {len(book_content)} characters")

    # Load LLM config
    config_path = get_app_config_path(data_dir, root, app_dir)
    if not os.path.exists(config_path):
        print("Warning: config.json not found. Using defaults.")
    try:
        config = get_generation_config(load_app_config(config_path), args.model)
    except ValueError as exc:
        parser.error(str(exc))

    llm_config = get_active_llm_config(config)
    base_url = llm_config.get("base_url", "http://localhost:11434/v1")
    api_key = llm_config.get("api_key", "local")
    model_name = llm_config["model_name"]
    llm_mode = config.get("llm_mode", "local")

    # The attribution adapter measured +9.8 cross-book and +14.6 through the
    # served path, but a server started WITHOUT it answers happily at base
    # quality and nothing fails. Say so at startup rather than discovering it
    # in the numbers weeks later - the seed bug was exactly this shape.
    try:
        from attribution_adapter import check_adapter, describe
        ok, detail = check_adapter(config, base_url)
        print(f"LLM adapter: {describe(config)}")
        if not ok:
            print(f"WARNING: {detail}", flush=True)
    except AdapterError:
        raise
    except Exception as exc:                            # noqa: BLE001
        print(f"WARNING: adapter check failed: {str(exc)[:160]}", flush=True)

    # Load custom prompts or use defaults
    prompts_config = config.get("prompts") or {}
    system_prompt = prompts_config.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
    user_prompt_template = prompts_config.get("user_prompt") or DEFAULT_USER_PROMPT
    if args.literal_source_preserving:
        from literal_prompts import ANNOTATION_SYSTEM, ANNOTATION_USER
        system_prompt, user_prompt_template = ANNOTATION_SYSTEM, ANNOTATION_USER

    # WHO IS NARRATING. On two weak first-person PDNC books this took
    # attribution from 61.7% to 79.4% over 720 gold rows, and generation has
    # never passed it - the helper existed, nothing called it. It matters most
    # for exactly the failure seen on seriesa18: a first-person book where the
    # narrator also speaks aloud, and 70% of dialogue stayed with NARRATOR.
    #
    # The name is checked against the book before it is used. A narrator who
    # never appears in their own book is a typo or the wrong book, and seeding
    # the roster from it would teach the model a character that is not there.
    narrator = args.narrator or (config.get("book") or {}).get("narrator")
    if narrator:
        try:
            narrator = get_valid_narrator_name(narrator)
        except ValueError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        if not is_narrator_attested(narrator, book_content):
            print(f"Error: '{narrator}' does not appear in this book often "
                  f"enough to be its narrator; check the name.")
            sys.exit(1)
        system_prompt = add_first_person_awareness(
            add_narrator_prior(system_prompt, narrator))
        print(f"First-person narrator: {narrator}")

    # Load generation settings
    generation_config = config.get("generation") or {}
    configured_chunk_size = generation_config.get("chunk_size", 3000)
    try:
        chunk_size = get_valid_chunk_size(configured_chunk_size, args.chunk_size)
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)
    if args.chunk_size is not None:
        print(f"Chunk size overridden via --chunk-size: {configured_chunk_size} -> {chunk_size}")
    max_tokens = generation_config.get("max_tokens", 4096)
    temperature = generation_config.get("temperature", 0.6)
    top_p = generation_config.get("top_p", 0.8)
    # Default to None (not 0) so an unconfigured sampler is omitted from the
    # request, while an explicit 0 is preserved and sent through.
    top_k = generation_config.get("top_k")
    min_p = generation_config.get("min_p")
    presence_penalty = generation_config.get("presence_penalty", 0.0)
    banned_tokens = generation_config.get("banned_tokens", [])

    print(f"Connecting to: {base_url}")
    print(f"Using model: {model_name}")
    print(f"Chunk size: {chunk_size} chars, Max tokens: {max_tokens}")
    if banned_tokens:
        print(f"Banned tokens: {banned_tokens}")

    # Self-heal a stale/misconfigured local or remote LM Studio before making
    # any calls, mirroring review_script.py/find_nicknames.py. This file has
    # no VRAM watchdog or concurrency wave processing of its own (chunks are
    # processed strictly sequentially), so only the self-heal call applies
    # here - is_remote/lm_status aren't needed for anything else in this file.
    _, lm_status, heal_msg = ensure_ideal_settings(
        llm_mode, base_url, model_name, ssh_alias=config.get("llm_remote_ssh"), api_key=api_key,
        authorization=get_effective_authorization(llm_config), llm_config=llm_config)
    print(heal_msg)

    # Create OpenAI client with custom base URL
    #
    # A TIMEOUT, BECAUSE WITHOUT ONE A STALLED SERVER STOPS THE WORLD. This
    # call had none while core._make_llm_client defaults to 60s - two ways to
    # build the same client, disagreeing (Rule 15). On 2026-08-18 the
    # unseen_books run held the GPU for two hours having used two SECONDS of
    # CPU: one request never came back, nothing timed out, and the job sat
    # sleeping while the queue behind it waited and the deadline passed.
    #
    # 600s rather than core's 60s: a generation batch legitimately takes
    # minutes on a 14B model, and a timeout shorter than the work turns a slow
    # request into a failed one. What matters is that SOME finite number
    # exists, so a dead request becomes an error the retry loop can see rather
    # than a silent hang.
    client = make_run_client(config, llm_config, llm_timeout_seconds())

    # Split into chunks at natural boundaries
    chunks = split_into_chunks(book_content, max_size=chunk_size)
    total_chunks = len(chunks)

    print(f"Split into {total_chunks} chunks at paragraph/sentence boundaries")
    from llm_request_budget import get_request_limits
    limits = get_request_limits(llm_config, lm_status.get("context_length"))
    request_preflight = build_book_request_preflight(
        chunks, system_prompt, user_prompt_template, max_tokens,
        limits["context_length"], lm_status.get("parallel"))
    print(f"Request preflight: worst={request_preflight['worst_predicted_tokens']} tokens, "
          f"p95={request_preflight['p95_predicted_tokens']}, "
          f"per-slot={request_preflight['per_slot_context']}, "
          f"fits={request_preflight['predicted_fits']}; "
          "unknown future roster/tail context is checked on each actual request")

    response_log = os.path.relpath(get_response_log_path("llm_responses.log"), data_dir)

    all_entries = []
    chunk_times = []
    start_time = time.monotonic()

    # Sampling/prompt settings are constant across chunks - build once.
    if args.output_format == "two_step":
        print("Output format: two_step (annotate freeform, then serialise)")
    if args.output_format == "lines":
        from response_codecs import build_line_format_prompt
        # Raises rather than half-converting: an arm still told to emit JSON
        # while being parsed as lines would record a format failure that is
        # really a harness bug.
        system_prompt = build_line_format_prompt(system_prompt)
        print("Output format: lines (SPEAKER|INSTRUCT|TEXT)")

    gen_params = LLMGenParams(
        literal_source_preserving=args.literal_source_preserving,
        task_max_tokens=max_tokens, task_hard_max_tokens=LLMGenParams.hard_max_tokens,
        max_input_tokens=limits["max_input_tokens"],
        hard_max_tokens=limits["max_output_tokens"] or LLMGenParams.hard_max_tokens,
        system_prompt=system_prompt,
        user_prompt_template=user_prompt_template,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        banned_tokens=banned_tokens,
        context_length=limits["context_length"],
        output_format=args.output_format,
        provider_extra_body=(get_provider_extra_body(llm_config) or llm_config.get("provider_extra_body")),
        structured_output=llm_config.get("structured_output", "auto"),
        api_retry_limit=llm_config.get("api_retry_limit"),
        **get_llm_retry_delay_settings(llm_config),
        on_api_exhaustion=llm_config.get("on_api_exhaustion", "fail"),
    )

    fingerprint = get_generation_fingerprint(
        book_content, chunks, model_name, base_url, gen_params, chunk_size)
    initial_binding = get_run_model_binding(client, model_name)
    if initial_binding["failover_model"] is not None:
        fingerprint["model_binding"] = initial_binding
    accepted_chunks = load_generation_checkpoint(output_path, fingerprint)
    checkpoint_writer = GenerationCheckpointShards(get_generation_checkpoint_path(output_path), fingerprint)
    if accepted_chunks:
        print(f"Resuming from generation checkpoint: {len(accepted_chunks)}/{total_chunks} validated chunks.")
        all_entries = [entry for item in accepted_chunks for entry in item["entries"]]

    context_speakers = {}

    def apply_context_entries(entries):
        for entry in entries:
            speaker = entry.get("speaker")
            if speaker:
                context_speakers.setdefault(speaker, entry)

    apply_context_entries(all_entries)

    resumed_binding = {"failover_used": any(
        item.get("model_binding", {}).get("failover_used") is True
        for item in accepted_chunks)}

    for i, chunk in enumerate(chunks, 1):
        if i <= len(accepted_chunks):
            continue
        print(f"Processing chunk {i}/{total_chunks} ({len(chunk)} chars)...")

        chunk_start = time.monotonic()
        previous = None
        if all_entries:
            # Keep first-seen identity order and the exact three-entry tail.
            previous = (all_entries if len(all_entries) <= 3 else
                        list(context_speakers.values()) + all_entries[-3:])
        chunk_attempts = []
        entries, adaptively_split = process_chunk_adaptively(
            client, model_name, chunk, i, total_chunks, gen_params,
            previous_entries=previous,
            attempt_observer=chunk_attempts.append,
        )
        chunk_elapsed = time.monotonic() - chunk_start
        chunk_times.append(chunk_elapsed)

        if not entries:
            save_generation_quality_manifest(output_path, build_generation_quality_manifest(
                "failed", fingerprint, accepted_chunks, source_normalizations,
                total_chunks=total_chunks, failed_chunk=i,
                failure="chunk_failed_after_retries", response_log=response_log,
                model_name=model_name,
                model_binding=get_run_model_binding(client, model_name, resumed_binding),
                failed_chunk_attempts=chunk_attempts))
            print(f"Error: chunk {i}/{total_chunks} failed validation after retries; "
                  "preserving existing output and validated checkpoint")
            sys.exit(1)

        quality = validate_chunk_quality(chunk, entries, literal_source_preserving=gen_params.literal_source_preserving)
        # process_chunk_adaptively only ever returns entries that either pass the
        # 0.90 gate or are an exhaustion-time trigram-only near-miss. Re-check the
        # same condition here (Rule 15) before committing: a hard failure still
        # aborts the book, a near-miss is accepted and flagged for telemetry.
        near_miss_accepted = not quality["passed"] and is_trigram_only_near_miss(quality)
        if not quality["passed"] and not near_miss_accepted:
            save_generation_quality_manifest(output_path, build_generation_quality_manifest(
                "failed", fingerprint, accepted_chunks, source_normalizations,
                total_chunks=total_chunks, failed_chunk=i,
                failure="post_return_validation_failed", failed_quality=quality,
                model_name=model_name,
                model_binding=get_run_model_binding(client, model_name, resumed_binding),
                response_log=response_log))
            print(f"Error: chunk {i}/{total_chunks} failed post-return validation; "
                  "preserving existing output and validated checkpoint")
            sys.exit(1)
        if near_miss_accepted:
            print(f"  Chunk {i}/{total_chunks} accepted as trigram-only near-miss "
                  f"(ordered_trigram_recall={quality['metrics']['ordered_trigram_recall']})")
        all_entries.extend(entries)
        apply_context_entries(entries)
        accepted_chunks.append({
            "chunk_number": i,
            "source_sha256": fingerprint["chunk_sha256"][i - 1],
            "entries": entries,
            "quality": quality,
            "adaptively_split": adaptively_split,
            "near_miss_accepted": near_miss_accepted,
            "attempts": chunk_attempts,
            "model_binding": get_run_model_binding(client, model_name, resumed_binding),
        })
        save_generation_checkpoint(output_path, fingerprint, accepted_chunks, writer=checkpoint_writer)
        print(f"  Got {len(entries)} entries (chunk took {chunk_elapsed:.0f}s)")

        remaining = total_chunks - i
        if remaining > 0:
            avg = sum(chunk_times) / len(chunk_times)
            eta_sec = avg * remaining
            if eta_sec < 60:
                eta_str = f"{eta_sec:.0f}s"
            elif eta_sec < 3600:
                eta_str = f"{int(eta_sec // 60)}m {int(eta_sec % 60)}s"
            else:
                eta_str = f"{int(eta_sec // 3600)}h {int((eta_sec % 3600) // 60)}m"
            elapsed_total = time.monotonic() - start_time
            print(f"  ETA: ~{eta_str} remaining ({remaining} chunk(s) left, avg {avg:.0f}s/chunk, {elapsed_total:.0f}s elapsed)")

    if not all_entries:
        print("Error: No script entries generated")
        sys.exit(1)

    final_repair = build_final_generation_repair(all_entries, book_content)
    if not final_repair["unresolved"]:
        all_entries = final_repair["entries"]
    try:
        dialogue = apply_dialogue_map(all_entries, book_content)
        all_entries = dialogue["entries"]
        if dialogue["convention"]:
            print(f"Dialogue map: {dialogue['convention']}, "
                  f"{dialogue['spoken']} spoken lines, "
                  f"{dialogue['located']}/{len(all_entries)} entries located in the source")
            if dialogue["speaker_changes"]:
                print(f"Printed speaker labels: corrected "
                      f"{len(dialogue['speaker_changes'])} entries from the source")
            if dialogue["narration_changes"]:
                print(f"Source narration: {len(dialogue['narration_changes'])} entries "
                      "had a character speaker and were set to NARRATOR")
        else:
            print("Dialogue map: no convention detected; entries left unmarked")
    except Exception as exc:                              # noqa: BLE001
        print(f"WARNING: dialogue map failed, entries left unmarked: {str(exc)[:160]}")
    whole_quality = validate_chunk_quality(book_content, all_entries, check_added_runs=False,
                                           literal_source_preserving=gen_params.literal_source_preserving)
    preflight = audit_script(all_entries, book_content, is_generic_speaker)
    identity_review = stabilize_speaker_identities(all_entries)["review"]
    final_manifest = build_generation_quality_manifest(
        "verified" if passes_final_generation_gate(
            whole_quality, preflight, final_repair["unresolved"]) else "failed",
        fingerprint, accepted_chunks, source_normalizations,
        total_chunks=total_chunks, response_log=response_log,
        model_name=model_name,
        model_binding=get_run_model_binding(client, model_name, resumed_binding),
        source_unicode=source_unicode,
        request_preflight=request_preflight,
        whole_book_quality=whole_quality,
        preflight=preflight,
        final_repairs={"changes": final_repair["changes"],
                       "unresolved": final_repair["unresolved"]},
        speaker_identity_review=identity_review,
        speaker_consistency=build_speaker_consistency_report(
            all_entries, identity_review),
    )
    save_generation_quality_manifest(output_path, final_manifest)
    if final_manifest["status"] != "verified":
        print("Error: final whole-book quality gate failed; preserving existing output and checkpoint")
        sys.exit(1)

    if gen_params.literal_source_preserving:
        from literal_policy import bind_literal_policy
        all_entries = bind_literal_policy(book_content, all_entries,
            input_sha256=input_sha256, strip_front_matter=args.strip_front_matter)
        final_manifest["literal_source_policy"] = all_entries[0]["_literal_source_policy"]
    publish_completed_generation(output_path, all_entries, final_manifest,
                                 input_file_path, input_sha256, data_dir=data_dir, expected_token=active_token)
    clear_generation_checkpoint(output_path)

    # Summary (check both "speaker" and "type" fields)
    speakers = set(entry.get("speaker") or entry.get("type") or "UNKNOWN" for entry in all_entries)
    print(f"\nGenerated {len(all_entries)} script entries")
    print(f"Speakers found: {', '.join(sorted(speakers))}")
    print(f"Output saved to: {get_safe_file_name(output_path)}")


if __name__ == '__main__':
    main()

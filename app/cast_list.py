"""The whole-book cast list that three_pass_generate.py --cast-file reads (#653).

Why: pass 2's roster admits only names the text capitalises, so a character the
book never names ("the detective", "the stranger") can never be on it, and the
model answers UNKNOWN or hands the line to a named neighbour. Measured on five
PDNC novels (#727, DeepSeek v4-pro): unnamed speakers 0% -> 71.5%, named 69.0% ->
93.2%, lines left UNKNOWN 722 -> 91, from one request per book (~$0.05).

By default consecutive windows with the entire accumulated roster and aliases (#3781),
through the active profile's client - so `transport: "manual"` turns each request into a
paste on the Script tab with no code here. --no-incremental sends the whole prepared text
in one request, and refuses a source over the limit rather than truncating it.

    python -u cast_list.py book.txt --out cast.json [--no-strip-front-matter]
"""
if __name__ == '__main__':
    from review_startup import install_path_free_excepthook
    install_path_free_excepthook()

import argparse
import hashlib
import os
import sys
import time
from speaker_identity import get_speaker_identity_key
from utils import atomic_json_write, file_lock

from paul_cast_parsing import (
    CAST_LISTS_DIRNAME,
    MAX_ATTEMPTS,
    MAX_NAME_QUESTIONS,
    MAX_SOURCE_CHARS,
    PROMPT,
    _DESCRIPTION_JOIN_REASON,
    _SHARED_DESCRIPTION_REASON,
    _is_private_dropped_alias_reason,
    _print_safe,
    parse_cast_list,
)

from paul_cast_names import (
    get_cast_attested_in_source,
    get_cast_label_attestation,
    get_cast_without_refused_aliases,
    get_refused_name_lines,
)

from paul_cast_identity import (
    build_name_question,
    get_cast_with_held_aliases,
    get_cast_without_chance_joins,
)

from paul_cast_parts import (
    INCREMENTAL_PROMPT,
    _finalize_whole_book_cast,
    _get_provider_errors,
    build_incremental_prompt,
    get_cast_prompt_settings,
    get_dropped_alias_records,
    iter_source_windows,
    log_malformed_cast_reply,
    merge_cast_window,
    request_cast_list,
    request_incremental_cast,
)

# Raise this when a fix lets the builder make another cast from the same book and the same replies. The cast view then tells
# the user that an older version built the saved cast (#3778). A cast from before this number has none.
CAST_BUILDER_VERSION = 6

__all__ = (
    "CAST_BUILDER_VERSION",
    "CAST_LISTS_DIRNAME",
    "INCREMENTAL_PROMPT",
    "MAX_ATTEMPTS",
    "MAX_NAME_QUESTIONS",
    "MAX_SOURCE_CHARS",
    "PROMPT",
    "build_incremental_prompt",
    "build_name_question",
    "get_cast_attested_in_source",
    "get_cast_label_attestation",
    "get_cast_list_path",
    "get_cast_list_path_for_digest",
    "get_cast_prompt_settings",
    "get_cast_with_held_aliases",
    "get_cast_without_chance_joins",
    "get_cast_without_refused_aliases",
    "get_refused_name_lines",
    "is_cast_from_older_builder",
    "iter_source_windows",
    "log_malformed_cast_reply",
    "main",
    "merge_cast_window",
    "parse_cast_list",
    "request_cast_list",
    "request_incremental_cast",
    "save_cast_list",
)


def get_cast_list_path(input_file, data_dir):
    """Where a source's cast list lives: keyed by the source's BYTES, not its name.

    Single and batch generation and a re-upload of the same file all find the
    same list, and an edited source never picks up a list built for old text.
    """
    digest = hashlib.sha256()
    with open(input_file, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return get_cast_list_path_for_digest(digest.hexdigest(), data_dir)


def get_cast_list_path_for_digest(source_sha256, data_dir):
    return os.path.join(data_dir, CAST_LISTS_DIRNAME, f"{source_sha256}.json")


def is_cast_from_older_builder(provenance):
    """True if an older version of the builder made the cast with this ``provenance`` (#3778).

    Every build records "written". A cast that the user typed or approved in the roster has no such record, and a rebuild
    is no fix for it. None stands for a file without any provenance: nothing says which version made it, so it counts as old.
    """
    if not isinstance(provenance, dict):
        return True
    version = provenance.get("builder_version")
    return "written" in provenance and (type(version) is not int or version < CAST_BUILDER_VERSION)


class _CastAdmissionError(ValueError):
    """Keep validation detail for the editor, separate from source and write errors."""


def save_cast_list(path, cast, provenance=None, *, lock=True, source_guard=None, kept=frozenset()):
    """Validate and write atomically, then return any identity collisions.

    Raises ValueError and writes nothing when generation would refuse the list.
    Takes the list's file lock, so this build and the Editor's save and delete
    serialize; a caller already holding it (it is not re-entrant) passes
    lock=False. ``kept`` has the (alias, name) pairs that an edit found on disk (#3588).
    """
    from three_pass_generate import get_cast_from_data
    try:
        collisions = get_cast_from_data(cast, saved=False, kept=kept)["identity_collisions"]
    except ValueError as exc:
        raise _CastAdmissionError(str(exc)) from exc
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not lock:
        if source_guard:
            source_guard()
        atomic_json_write({"cast": cast, "provenance": provenance or {}}, path, allow_nonatomic_fallback=False)
        return collisions
    with file_lock(path):
        if source_guard:
            source_guard()
        atomic_json_write({"cast": cast, "provenance": provenance or {}}, path, allow_nonatomic_fallback=False)
    return collisions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Reply token budget (saved setting, otherwise 8000; profile limits still apply)")
    parser.add_argument("--incremental", action=argparse.BooleanOptionalAction, default=None,
                        help="Build the cast in sequential windows; --no-incremental sends the whole "
                             "book in one request (saved setting, otherwise on)")
    parser.add_argument("--source-chars", type=int, default=None,
                        help="Maximum source characters per paragraph-aligned window, including separators; "
                             "paragraphs longer than this limit are split into bounded chunks. "
                             "Excludes roster/instructions")
    parser.add_argument("--gliner-audit", action="store_true",
                        help="Check candidates with optional GLiNER small-v2.1 (downloads weights on first use)")
    parser.add_argument("--source-name", help="Original upload basename for discovery provenance")
    parser.add_argument("--source-sha256", help="Refuse if the selected source identity changed")
    parser.add_argument("--batch-config-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--strip-front-matter", action=argparse.BooleanOptionalAction,
                        default=True)
    args = parser.parse_args(argv)

    from config_settings import load_app_config
    from core import llm_timeout_seconds
    import httpx2
    from llm_provider import MissingAPIKeyError, classify_llm_error, make_run_client
    from lmstudio_settings import get_active_llm_config
    from three_pass_generate import get_prepared_source
    from utils import get_app_config_path, get_runtime_data_dir

    from cast_list_settings import get_cast_list_settings
    from script_selection_binding import _source_digest
    try:
        source_sha256 = _source_digest(args.source)
        if args.source_sha256 and source_sha256 != args.source_sha256:
            raise ValueError("Selected source changed before cast discovery")
        text, _ = get_prepared_source(args.source, args.strip_front_matter, report=_print_safe,
                                      expected_source_sha256=source_sha256)
    except ValueError as exc:
        _print_safe(f"Error: {exc}")
        return 1
    app_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(app_dir)
    config = load_app_config(get_app_config_path(get_runtime_data_dir(root), root, app_dir))
    if args.batch_config_sha256 is not None:
        from three_pass_generate import get_batch_config_digest
        # Batch discovery runs with the settings that sized the book, or not at all.
        if get_batch_config_digest(config) != args.batch_config_sha256:
            print("Error: Batch generation settings changed after sizing. Run preflight again. "
                  "Nothing was saved.")
            return 1
    llm = get_active_llm_config(config)
    manual = llm.get("transport") == "manual"
    try:
        prompt_settings = get_cast_prompt_settings(config)
        settings = get_cast_list_settings(config, incremental=args.incremental,
                                          source_chars=args.source_chars, max_tokens=args.max_tokens)
    except ValueError as exc:
        _print_safe(f"Error: {exc}")
        return 1
    if not settings["incremental"] and len(text) > MAX_SOURCE_CHARS:
        print(f"Error: the book is {len(text):,} characters, over the {MAX_SOURCE_CHARS:,} "
              "a cast list request allows. It needs the whole book at once and is "
              "never built from a truncated text.")
        return 1
    print(f"Building a cast list from {len(text):,} characters"
          + (" (manual mode: paste the request into your model)" if manual else ""), flush=True)
    windows, dropped, refused_names = [], [], []
    contested_aliases = {}
    response = None
    attempts = 0
    whole_book_prompt = None
    try:
        from llm_request_budget import (get_request_limits, get_suspect_prompt_tokens,
                                        get_suspect_prompt_tokens_message, get_usage_count)
        try:
            client = make_run_client(config, llm, llm_timeout_seconds())
        except MissingAPIKeyError:
            print("Error: This endpoint needs an API key. Add a key to the LLM profile and try again.")
            return 1
        except (ValueError, httpx2.InvalidURL):
            print("Error: Could not set up the cast provider. Check the base URL and LLM profile settings.")
            return 1
        started = time.time()
        limits = get_request_limits(llm)
        if settings["incremental"]:
            cast, windows, dropped = request_incremental_cast(
                client, llm.get("model_name"), text, settings["source_chars"], settings["max_tokens"],
                limits=limits, report=lambda message: _print_safe(message, flush=True),
                instruction=prompt_settings["incremental_prompt"],
                refused_names_out=refused_names, contested_out=contested_aliases)
        else:
            whole_book_prompt = prompt_settings["whole_book_prompt"] + text
            cast, response, attempts = request_cast_list(
                client, llm.get("model_name"), text, settings["max_tokens"],
                prompt=whole_book_prompt, limits=limits)
            cast, whole_dropped, private_unattested, refused_names = _finalize_whole_book_cast(
                cast, text, contested_out=contested_aliases)
            for bad_name, bad_reason in refused_names:
                log_malformed_cast_reply(
                    f"{bad_name}: {bad_reason}", "Cast window 1/1",
                    attempts, MAX_ATTEMPTS, "unattested cast name")
            for bad_alias, bad_owner, bad_reason in private_unattested:
                log_malformed_cast_reply(
                    f"{bad_alias} ({bad_owner}): {bad_reason}", "Cast window 1/1",
                    attempts, MAX_ATTEMPTS, "unattested cast alias")
            dropped.extend(whole_dropped)
    except KeyboardInterrupt:
        print("Cast build cancelled. Previous complete cast preserved.")
        return 1
    except _get_provider_errors() as exc:
        failure = classify_llm_error(exc)
        status = failure["status_code"]
        detail = failure.get("error", failure["category"])
        if type(status) is int:
            detail += f", HTTP {status}"
        _print_safe(f"Error: cast provider request failed ({detail}). Previous complete cast preserved.")
        return 1
    except RuntimeError as exc:
        _print_safe(f"Error: {exc}")
        return 1
    except ValueError as exc:
        _print_safe(f"Error: cast build refused: {exc}. Nothing was saved.")
        return 1
    usage = getattr(response, "usage", None)
    suspect = None
    if whole_book_prompt is not None:
        suspect = get_suspect_prompt_tokens(
            [{"role": "user", "content": whole_book_prompt}], usage)
        if suspect:
            print(get_suspect_prompt_tokens_message(suspect), flush=True)
    usage_totals = {}
    for field in ("prompt_tokens", "completion_tokens"):
        values = [window["usage"][field] for window in windows if window["status"] != "refused"]
        usage_totals[field] = (sum(values) if values and all(
            type(value) is int and value >= 0 for value in values) else None)
    refused = [w for w in windows if w["status"] == "refused"]
    whole_finish_reason = response.choices[0].finish_reason if response and getattr(response, "choices", None) else None
    whole_missing_stop = (not settings["incremental"]) and response is not None and whole_finish_reason != "stop"
    if whole_missing_stop:
        log_malformed_cast_reply(whole_finish_reason, "Cast window 1/1", attempts, MAX_ATTEMPTS, "missing stop finish reason")
    provenance = {
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "builder_version": CAST_BUILDER_VERSION,
        "model": llm.get("model_name"), "transport": llm.get("transport", "http"),
        "prompt_sha256": hashlib.sha256(
            prompt_settings["incremental_prompt" if settings["incremental"] else "whole_book_prompt"].encode()).hexdigest(),
        "prompt_preset": prompt_settings["preset"],
        "request_limits": limits,
        **settings,
        "source_sha256": source_sha256,
        "prepared_source_chars": len(text),
        **({"windows": windows, "complete": not refused,
            "window_boundary_policy": "paragraph-v1",
            "empty_window_policy": "skip-whitespace-v1"}
           if settings["incremental"] else {}),
        "source": os.path.basename(args.source_name or args.source),
        "prepared_source_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "strip_front_matter": args.strip_front_matter,
        "finish_reason": whole_finish_reason,
        **({"finish_reason_warning": True} if whole_missing_stop else {}),
        "attempts": sum(w["attempts"] for w in windows) if windows else attempts,
        **({"usage_scope": "accepted_window_responses_only", "usage": usage_totals}
           if settings["incremental"] else {
               "usage": {"prompt_tokens": get_usage_count(usage, "prompt_tokens"),
                         "completion_tokens": get_usage_count(usage, "completion_tokens")},
               **({"prompt_tokens_suspect": True,
                   "prompt_tokens_estimate": suspect["prompt_tokens_estimate"]}
                  if suspect else {})}),
        "elapsed_s": round(time.time() - started, 1)}
    if settings["incremental"]:
        cast, legacy_dropped = get_cast_without_refused_aliases(cast)
        dropped.extend(legacy_dropped)
    if dropped:
        provenance["dropped_aliases"] = get_dropped_alias_records(dropped, text)
    if refused_names:
        provenance["refused_names"] = [
            {"name": name, "reason": reason} for name, reason in refused_names]
    if contested_aliases:
        provenance["contested_aliases"] = [
            {"key": key, "label": label} for key, label in sorted(contested_aliases.items())]
    # A name that one part refused can be in the cast through another part.
    in_cast = {get_speaker_identity_key(label) for row in cast for label in (row["name"], *row["aliases"])}
    for line in get_refused_name_lines([(name, reason) for name, reason in refused_names if get_speaker_identity_key(name) not in in_cast]):
        _print_safe(line)

    def require_current_source():
        current, _ = get_prepared_source(args.source, args.strip_front_matter,
                                         expected_source_sha256=source_sha256)
        if current != text:
            raise ValueError("Prepared source changed; previous complete cast preserved")

    try:
        if refused:
            # The report must fail load_cast even if supplied directly via --cast-file.
            partial = args.out + ".partial.json"
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with file_lock(args.out):
                require_current_source()
                atomic_json_write({"accepted_rows": cast, "provenance": provenance}, partial,
                                  allow_nonatomic_fallback=False)
            failures = ", ".join(f"{w['window']} ({w['reason']})" for w in refused)
            _print_safe(f"Partial cast saved to {os.path.basename(partial)}. Refused windows: {failures}.")
            return 1
        if args.gliner_audit:
            from therese_gliner_audit import MODEL_ID, audit_candidates
            try:
                audit = audit_candidates(text, cast)
            except ValueError:
                provenance["gliner_audit"] = {
                    "model": MODEL_ID,
                    "status": "skipped (invalid or oversized input)",
                    "excluded": [],
                }
                _print_safe("GLiNER audit skipped: invalid or oversized input.")
            else:
                excluded = audit.excluded
                provenance["gliner_audit"] = {"model": MODEL_ID, "status": audit.status, "excluded": list(excluded)}
                cast = [row for row in cast if row["name"] not in excluded]
                _print_safe(f"GLiNER audit: {audit.status}. Excluded {len(excluded)} candidate(s).")
        save_cast_list(args.out, cast, provenance, source_guard=require_current_source)
    except _CastAdmissionError as exc:
        if not cast:
            print("Error: cast publication refused: the cast is empty.")
        else:
            log_malformed_cast_reply(str(exc), "Cast window 1/1", attempts, MAX_ATTEMPTS, "cast admission refused")
            print("Error: cast publication refused: invalid names or aliases.")
        return 1
    except ValueError as exc:
        _print_safe(f"Error: cast publication refused: {exc}")
        return 1
    except TimeoutError:
        print("Error: the cast list is busy. Retry after other cast-list operations finish.")
        return 1
    except OSError as exc:
        print(f"Error: could not save the cast list ({type(exc).__name__}). "
              "Check the output location and retry.")
        return 1
    refused_name_set = {name for name, _ in refused_names}
    move_reasons = (_DESCRIPTION_JOIN_REASON, _SHARED_DESCRIPTION_REASON)
    private_dropped = [row for row in dropped if _is_private_dropped_alias_reason(row[2])
                       or row[1] in refused_name_set and row[2] not in move_reasons]
    if private_dropped:
        print(f"Dropped {len(private_dropped)} unattested cast alias(es).")
    for alias, name, reason in dropped:
        if reason in move_reasons or not _is_private_dropped_alias_reason(reason) and name not in refused_name_set:
            verb = "Moved" if reason in move_reasons else "Dropped alias"
            _print_safe(f"{verb} {alias} from {name}: {reason}.")
    if whole_missing_stop:
        _print_safe('WARNING: The provider did not report "stop", so this reply may be cut off and the saved cast '
                    'may be missing characters. Check the cast before using it.')
    _print_safe(f"Cast list: {len(cast)} characters -> {os.path.basename(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

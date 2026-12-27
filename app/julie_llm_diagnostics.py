"""LLM failure diagnostics, optimize task logging, and endpoint probe helpers."""

import os
from diagnostics import redact_text
from review_startup import get_path_free_text, record_failure, redact_known_tokens
from lmstudio_settings import is_local_llm_endpoint, get_settings_failure_category
from core import API_LOG_DIR, LLMConfigError, _init_task_log, _validate_local_llm_base_url


_OPTIMIZE_STDERR_MAX_CHARS = 4096


def _log_llm_failure(kind: str, error=None, *, operation=None, resource=None, exit_code=None, category=None) -> str:
    """Return the legacy log path, retaining only bounded content-free evidence."""
    if kind not in ('test', 'optimize'):
        raise ValueError('Invalid LLM diagnostic kind')
    path = os.path.join(API_LOG_DIR, f"llm_{kind}-latest.log")
    options = {}
    if type(exit_code) is int:
        options['exit_code'] = exit_code
    if isinstance(category, str):
        options['category'] = category
    if not record_failure('llm_test_failed' if kind == 'test' else 'llm_optimize_failed',
                          error if isinstance(error, BaseException) else None,
                          task='llm', resource=resource, operation=operation, mirror_path=path, **options):
        record_failure('llm_log_write_failed', task='llm', resource=path, rate_limit_seconds=60)
        return ""
    return path


def _write_optimize_task_log(category: str, message: str, *, ssh_alias: str = "") -> str:
    """Write a bounded, redacted optimize failure excerpt to the local task log."""
    raw = str(message or "").strip()
    excerpt = redact_text(get_path_free_text(raw[:_OPTIMIZE_STDERR_MAX_CHARS])) if raw else ""
    if ssh_alias:
        excerpt = redact_known_tokens(excerpt, (ssh_alias,))
    lines = [f"# lmstudio_optimize failure ({category})"]
    if excerpt:
        lines.append(excerpt)
    return _init_task_log("lmstudio_optimize", extra_header="\n".join(lines) + "\n")


def _get_reload_failure(message):
    """Extract a safe category and optional exit code from a reload failure."""
    category = get_settings_failure_category(message)
    exit_code = None
    for prefix in ("ssh_exit_", "lms_load_exit_"):
        if category.startswith(prefix):
            try:
                exit_code = int(category[len(prefix):])
            except ValueError:
                exit_code = None
            break
    return category, exit_code


def _run_llm_test(profile: dict) -> dict:
    """Probe an OpenAI-compatible endpoint: list models, then a tiny completion.

    Returns a dict describing each step. On failure, writes a log file and
    includes its path so the user can hand it back for debugging.
    """
    from llm_provider import MissingAPIKeyError, get_reasoning_effort_error, make_llm_client
    base_url = profile.get("base_url", "")
    model_name = profile.get("model_name", "")
    try:
        _validate_local_llm_base_url(base_url)
    except LLMConfigError:
        return {"ok": False, "step": "validate",
                "error": "The base URL is not valid for this LLM mode. Enter a valid endpoint URL and try again."}

    # Let make_llm_client resolve omitted and blank keys exactly as generation
    # does: a blank official-OpenAI key may inherit OPENAI_API_KEY, and nothing
    # should be forced to "local" before that decision. A configuration error
    # here happens before any request, so report it as a redacted config step
    # (no log file, no outbound call) and let the caller release the claim.
    try:
        client = make_llm_client(profile, timeout=30, respect_profile_timeout=False)
    except MissingAPIKeyError:
        return {"ok": False, "step": "config",
                "error": "This endpoint needs an API key. Add a key to the LLM profile and try again."}
    except ValueError as e:
        return {"ok": False, "step": "config", "error": redact_text(str(e))}
    # Step 1: list models (cheap reachability + model-id check)
    try:
        models = [m.id for m in client.models.list().data]
    except Exception as e:
        return {"ok": False, "step": "models",
                "error": "Could not read the model list from the endpoint. Check the base URL and credentials, then try again.",
                "log_file": _log_llm_failure("test", e, operation='models', resource=base_url)}
    model_present = model_name in models if model_name else None
    # Step 2: tiny chat completion
    try:
        resp = client.chat.completions.create(
            model=model_name or (models[0] if models else ""),
            messages=[{"role": "user", "content": "Reply with the single word: pong"}],
            max_tokens=8, temperature=0,
        )
        reply = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        failure = get_reasoning_effort_error(e) or {
            "error": "The test request did not complete. Check the endpoint and model, then try again."}
        return {"ok": False, "step": "completion", **failure,
                "models": models, "model_present": model_present,
                "log_file": _log_llm_failure("test", e, operation='completion', resource=base_url)}
    return {"ok": True, "base_url": base_url, "model": model_name,
            "models": models, "model_present": model_present, "reply": reply,
            # Computed from the base_url actually tested (not the saved
            # llm_mode) so the caller can label this result correctly even
            # when testing a not-yet-saved profile.
            "is_remote": not is_local_llm_endpoint(base_url)}

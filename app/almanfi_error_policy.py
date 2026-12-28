"""Classify a failed provider request, and decide on retry and failover.

Part of the llm_provider split (#4403).
"""

import json
import random
import re

import httpx2

from json_metadata import get_unique_json_object
from almanfi_json_limits import _is_deep_json_document

# The serving experiment also accepts levels outside the Setup dropdown.
SERVING_EFFORT_LEVELS = ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max")
# The UI catalog harvester reads this literal for provider diagnostics.
_REASONING_EFFORT_MESSAGES = {
    "error.llm.auth": "The provider rejected the credentials. Check the API key and permissions.",
    "error.llm.not_found": "The provider could not find the requested model or resource.",
    "error.llm.unsupported_parameter": "The provider does not support a request parameter.",
    "error.llm.effort_levels": "The server rejected the reasoning effort. The server supports: {levels}.",
    "error.llm.effort_unsupported": "The server rejected the reasoning effort. Choose Server default in Setup or check the supported levels.",
    "error.llm.thinking_disabled": "The server has thinking disabled (enable_thinking=false). Choose Server default in Setup or enable thinking on the server.",
}


def get_reasoning_effort_error(error):
    """Recognize template refusals before SDK retry and after SDK unwrapping.

    Only known level names may cross into Setup. Never echo a provider body
    or infer supported levels from a model name.
    """
    status = getattr(error, "status_code", None)
    if status not in (400, 422, 500):
        return None
    body = getattr(error, "body", None)
    # The SDK can discard duplicate keys or replace invalid bytes while
    # parsing the body. Use the same buffered bytes as the retry decision.
    response = error if isinstance(error, httpx2.Response) else getattr(error, "response", None)
    if isinstance(response, httpx2.Response):
        try:
            raw = response.content
            charset = response.charset_encoding or "utf-8"
            # Decode strictly before parsing. json.loads(bytes) accepts
            # surrogate bytes that are invalid in UTF-8.
            try:
                text = raw.decode(json.detect_encoding(raw))
                if _is_deep_json_document(text):
                    return None
                body = json.loads(
                    text,
                    object_pairs_hook=get_unique_json_object,
                )
            except (UnicodeDecodeError, json.JSONDecodeError):
                text = raw.decode(charset)
                if _is_deep_json_document(text):
                    return None
                try:
                    body = json.loads(text, object_pairs_hook=get_unique_json_object)
                except json.JSONDecodeError:
                    body = text.removeprefix("\ufeff")
        except (ValueError, RuntimeError, LookupError):
            # Closed streams can still be unread. Missing, malformed, or
            # unknown-charset bodies give us no evidence to override retry.
            return None
        # Match OpenAI._make_status_error, which unwraps one outer error envelope.
        if isinstance(body, dict):
            body = body.get("error", body)
    elif body is None:
        body = str(error)
    if isinstance(body, dict):
        body = body.get("error", body)
    message = body.get("message") if isinstance(body, dict) else body
    if not isinstance(message, str):
        return None

    values = {}
    if re.match(r"Conflicting thinking settings:\s*enable_thinking=false\s+with\s+reasoning_effort=",
                message.strip(), re.I):
        key = "error.llm.thinking_disabled"
    elif re.match(r"""reasoning_effort\s+["']?\w+["']?\s+is not supported\b""",
                  message.strip(), re.I):
        key = "error.llm.effort_unsupported"
        match = re.search(r"supported levels:\s*(.+)", message, re.I)
        if match:
            levels = [part.strip() for part in match[1].rstrip(". ").split(",")]
            if len(levels) <= len(SERVING_EFFORT_LEVELS) and all(
                    level in SERVING_EFFORT_LEVELS for level in levels):
                key = "error.llm.effort_levels"
                values = {"levels": ", ".join(levels)}
    else:
        return None
    return {"message_key": key, "message_values": values,
            "error": _REASONING_EFFORT_MESSAGES[key].format(**values)}


def classify_llm_error(error):
    """Classify a failed provider request for retry policy and recovery logs."""
    status_code = getattr(error, "status_code", None)
    effort_error = get_reasoning_effort_error(error)
    if effort_error:
        return {"category": "reasoning_effort", "status_code": status_code,
                "retryable": False, **effort_error}
    message = str(error)
    lowered = message.lower()
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else {}
    code = details.get("code") if isinstance(details, dict) else None
    refusal_codes = ("content_filter", "content_policy_violation", "safety_violation", "refusal")
    if isinstance(details, dict) and any(details.get(field) in refusal_codes for field in ("code", "type")):
        return {"category": "content_policy", "status_code": status_code, "retryable": False}
    if status_code in (400, 413) and (code == "context_length_exceeded" or any(
            token in lowered for token in ("context window exceeded", "maximum context length",
                                            "exceeds the context window"))):
        return {"category": "context_budget", "status_code": status_code, "retryable": False}
    if status_code == 429:
        return {"category": "rate_limited", "status_code": status_code, "retryable": True}
    if isinstance(status_code, int) and 500 <= status_code <= 599:
        return {"category": "server_error", "status_code": status_code, "retryable": True}
    if status_code in (401, 403):
        return {"category": "auth", "status_code": status_code, "retryable": False}
    if status_code == 404:
        return {"category": "not_found", "status_code": status_code, "retryable": False}
    if status_code in (400, 405, 410, 413, 422):
        # A malformed request, wrong method, gone resource, oversized body or
        # schema refusal will fail identically on a retry. Keep the established
        # api_error category but stop retrying; 408/409/429/5xx stay retryable.
        return {"category": "api_error", "status_code": status_code, "retryable": False}
    error_type = type(error).__name__.lower()
    if "timeout" in error_type:
        return {"category": "timeout", "status_code": status_code, "retryable": True}
    if "connection" in error_type:
        return {"category": "connection_error", "status_code": status_code, "retryable": True}
    if any(token in lowered for token in ("safety", "policy", "content filter", "nsfw")):
        return {"category": "content_policy", "status_code": status_code, "retryable": False}
    if "timeout" in lowered:
        return {"category": "timeout", "status_code": status_code, "retryable": True}
    if "connect" in lowered:
        return {"category": "connection_error", "status_code": status_code, "retryable": True}
    return {"category": "api_error", "status_code": status_code, "retryable": True}


_LOCAL_REQUEST_FAILURE_CATEGORIES = frozenset({
    "context_budget", "profile_changed", "request_admission", "reasoning_effort",
})


def is_failover_eligible(error_details):
    """Whether an exhausted error may switch to the other profile.

    Local sizing and dispatch/config failures are not the provider's fault:
    re-sending the whole book to a second (possibly billed) endpoint cannot
    help, so they stop at the primary. Provider refusals and auth/model errors
    remain eligible - a different provider may accept the same request.
    """
    return error_details.get("category") not in _LOCAL_REQUEST_FAILURE_CATEGORIES


def get_retry_delay(retry_initial_delay_seconds, retry_multiplier,
                    retry_max_delay_seconds, retry_number, jitter=0.0, rng=random):
    """Return a bounded exponential delay for a numbered retry (starting at one).

    `jitter` is the fraction of the delay randomised either side (0.2 = +-20%)
    so concurrent workers retrying a rate-limited provider do not all come
    back in the same instant; 0 keeps the exact exponential value.
    """
    delay = min(retry_max_delay_seconds,
                retry_initial_delay_seconds * retry_multiplier ** max(0, retry_number - 1))
    if jitter:
        delay = min(retry_max_delay_seconds, delay * rng.uniform(1 - jitter, 1 + jitter))
    return delay

"""Apply one LLM profile's request options, pacing and timeout to a client.

Part of the llm_provider split (#4403).
"""

import re
import threading
import time

import httpx2


def is_openai_reasoning_model(model_name):
    """GPT-5 / o-series names use the reasoning request shape (below)."""
    name = str(model_name or "").strip().lower()
    return name.startswith(("gpt-5", "o1", "o3", "o4"))


_SAMPLING_KEYS = ("temperature", "top_p", "presence_penalty", "frequency_penalty")


def adapt_request_for_reasoning_model(kwargs):
    """Rewrite one chat.completions.create call for an OpenAI reasoning model.

    Those models reject `max_tokens` (they want `max_completion_tokens`) and,
    whenever reasoning is on, reject the sampling controls too; local servers
    and non-reasoning OpenAI models keep every parameter. Explicit effort in
    extra_body wins over the typed parameter, as it does in the SDK's body.
    Omitted effort preserves sampling only for documented non-reasoning defaults.
    Returns a new dict; the caller's is untouched.
    """
    if not is_openai_reasoning_model(kwargs.get("model")):
        return kwargs
    out = dict(kwargs)
    if "max_tokens" in out:
        max_tokens = out.pop("max_tokens")
        if "max_completion_tokens" not in out:
            out["max_completion_tokens"] = max_tokens
    effort = str((out.get("extra_body") or {}).get(
        "reasoning_effort", out.get("reasoning_effort")) or "").strip().lower()
    if not effort:
        # Standard GPT-5.1/5.2/5.4 aliases and snapshots default to none.
        # Other recognized reasoning models may reason by default; omit their
        # sampling controls without changing the requested reasoning effort.
        model = str(out.get("model") or "").strip().lower()
        effort = "none" if re.fullmatch(
            r"gpt-5\.(?:1|2|4)(?:-\d{4}-\d{2}-\d{2})?", model) else "medium"
    if effort not in ("none", "off"):
        if "extra_body" in out and out["extra_body"] is not None:
            out["extra_body"] = dict(out["extra_body"])
        for key in _SAMPLING_KEYS:
            out.pop(key, None)
            if out.get("extra_body") is not None:
                out["extra_body"].pop(key, None)
    return out


def get_provider_extra_body(llm_config):
    """Return a copied provider request-body mapping from one LLM profile.

    The profile's `reasoning_effort` setting is folded in here - the ONE place
    profile-level request options are assembled - so every caller that builds
    a client through make_llm_client sends it. An explicit `reasoning_effort`
    key in the custom request-body JSON wins over the setting: the JSON is the
    escape hatch for values the dropdown does not offer.
    """
    llm_config = llm_config or {}
    extra_body = dict(llm_config.get("provider_extra_body") or {})
    effort = llm_config.get("reasoning_effort")
    if effort and "reasoning_effort" not in extra_body:
        extra_body["reasoning_effort"] = effort
    return extra_body


def merge_provider_extra_body(provider_extra_body, request_extra_body):
    """Merge provider defaults with a request's explicit body options.

    Decoding settings selected by a generation/review run are more specific
    than profile defaults, so they intentionally win on duplicate keys.
    """
    merged = dict(provider_extra_body or {})
    merged.update(request_extra_body or {})
    return merged


def get_completion_extra_body(provider_defaults, request):
    """Merge completion defaults after removing keys set as typed arguments.

    The profile Custom body reaches the wire through two paths: as a client
    default here, or copied into the request body by the generation, review and
    three-pass callers. Both treat it as a default for sampling. A copied
    sampling value that matches the profile default and that the task also
    typed is therefore dropped, so the typed value wins; a value the task left
    unset still comes from the profile, and a genuinely distinct explicit
    request override still overlays the typed body. Budgets, reasoning effort
    and provider-specific keys keep their established precedence.
    """
    provider_defaults = dict(provider_defaults or {})
    request_body = dict(request.get("extra_body") or {})
    for key in _SAMPLING_KEYS:
        if (key in request and key in request_body and key in provider_defaults
                and request_body[key] == provider_defaults[key]):
            request_body.pop(key)
    defaults = {
        key: value for key, value in provider_defaults.items()
        if key not in request and not (
            key in ("max_tokens", "max_completion_tokens")
            and any(name in request for name in ("max_tokens", "max_completion_tokens")))
    }
    return merge_provider_extra_body(defaults, request_body)


class _RequestPacer:
    """Serialize request starts to honor one profile's minimum interval."""
    def __init__(self, interval_seconds):
        self._interval_seconds = interval_seconds
        self._next_start = 0.0
        self._lock = threading.Lock()

    def wait(self):
        if not self._interval_seconds:
            return
        with self._lock:
            delay = self._next_start - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._next_start = time.monotonic() + self._interval_seconds


class _ConfiguredCompletions:
    def __init__(self, completions, provider_extra_body, pacer, limits):
        self._completions = completions
        self._provider_extra_body = provider_extra_body
        self._pacer = pacer
        self._limits = limits

    def create(self, *args, **kwargs):
        self._pacer.wait()
        kwargs["extra_body"] = get_completion_extra_body(self._provider_extra_body, kwargs)
        from llm_request_budget import get_budgeted_request
        kwargs = get_budgeted_request(kwargs, self._limits or {})
        return self._completions.create(*args, **adapt_request_for_reasoning_model(kwargs))

    def __getattr__(self, name):
        return getattr(self._completions, name)


class _ConfiguredChat:
    def __init__(self, chat, provider_extra_body, pacer, limits):
        self._chat = chat
        self.completions = _ConfiguredCompletions(chat.completions, provider_extra_body, pacer, limits)

    def __getattr__(self, name):
        return getattr(self._chat, name)


class ConfiguredOpenAI:
    """Proxy an OpenAI client while applying one profile's completion defaults."""
    def __init__(self, client, provider_extra_body, request_interval_seconds=0,
                 pacer=None, limits=None):
        self._client = client
        self._provider_extra_body = dict(provider_extra_body or {})
        self._pacer = pacer or _RequestPacer(request_interval_seconds)
        self._limits = limits
        self.chat = _ConfiguredChat(client.chat, self._provider_extra_body, self._pacer, limits)

    def with_options(self, **kwargs):
        """Return a configured timeout/retry variant without losing body defaults."""
        return ConfiguredOpenAI(
            self._client.with_options(**kwargs), self._provider_extra_body,
            pacer=self._pacer, limits=self._limits)

    def __getattr__(self, name):
        return getattr(self._client, name)


def get_profile_timeout(llm_config, default_timeout):
    """Build the HTTP timeout for one profile, falling back to the app default."""
    llm_config = llm_config or {}
    request_timeout = llm_config.get("request_timeout_seconds") or default_timeout
    connect_timeout = llm_config.get("connect_timeout_seconds")
    if connect_timeout is None:
        return request_timeout
    return httpx2.Timeout(request_timeout, connect=connect_timeout)

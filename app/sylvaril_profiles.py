"""Choose the active, saved and failover LLM profile from config.json.

Part of the lmstudio_settings split (#4403).
"""

from sylvaril_endpoint_url import is_usable_llm_endpoint


def get_active_llm_config(config):
    """Single source of truth for "which LLM block is this run using?".

    `config["llm"]` is a MIRROR, not a source. `/api/config` picks the active
    profile from the `llm_mode` toggle and copies it into `llm` for consumers
    to read, refusing to save when the two would disagree. Anything that writes
    config.json outside that endpoint - a benchmark caching its concurrency
    into `llm_local`, a hand edit, a script - updates one and not the other,
    and then `llm` is stale while the toggle is right.

    That is not hypothetical. On 2026-08-06 a run dialled a dead endpoint for
    an hour while a working server sat idle, because it read the mirror.

    So the profile named by `llm_mode` wins, and `llm` is the fallback for
    configs old enough to predate the toggle. Two call sites had written this
    rule out by hand, in two different spellings, each with a comment citing
    Rule 15 - which is how you can tell the rule needed a home.

    NOT every read of a profile is this question. `benchmark_runner`'s
    `_get_llm_benchmark_target` resolves an explicitly NAMED target so it can
    measure the local and remote endpoints independently of the toggle. That
    is a different decision and deliberately does not use this function.
    """
    block = get_saved_llm_profile(config, require_complete=True)
    if not block:
        return {}
    from llm_request_budget import get_inherited_profile_limits
    return get_inherited_profile_limits(block, config.get("generation") or {})


_PROFILE_CREDENTIAL_KEYS = frozenset(("api_key", "provider_headers", "provider_extra_body"))
BENCHMARK_IDENTITY_KEY = "benchmark_identity"

BENCHMARK_CACHE_KEYS = frozenset(("concurrency", "concurrency_for", "concurrency_environment",
                                  "concurrency_revision", BENCHMARK_IDENTITY_KEY))


def get_profile_neutral_values():
    """Schema defaults for every LLMConfig field.

    A profile that passed through Setup carries every field, including its
    defaults. Comparing against these keeps a normalized blank stub from
    looking like a configured profile.
    """
    from config_settings import LLMConfig
    neutral = {}
    for name, field in LLMConfig.model_fields.items():
        if field.is_required():
            neutral[name] = "" if field.annotation is str else None
        else:
            neutral[name] = field.get_default(call_default_factory=True)
    return neutral


def get_profile_settings(block):
    """Profile fields describing a configuration, not credentials or cache."""
    if not isinstance(block, dict):
        return {}
    excluded = _PROFILE_CREDENTIAL_KEYS | BENCHMARK_CACHE_KEYS
    return {key: value for key, value in block.items() if key not in excluded}


def is_profile_configured(block):
    """Whether a saved LLM profile carries a real, non-default setting.

    Credentials alone never make a profile usable, and a normalized blank
    stub (every schema field at its default) or a cache-only slot must not
    shadow a complete legacy `llm` profile. Manual transport is intentional
    on its own and needs no URL; partial HTTP profiles (endpoint-, model- or
    adapter-only) predate Setup and stay valid as the active profile, which
    Setup fills in before a run.
    """
    settings = get_profile_settings(block)
    if settings.get("transport") == "manual":
        return True
    # attribution_adapter lives outside LLMConfig, so it is not in the neutral
    # map. A configured adapter still makes the profile complete: the required
    # serving check must run even when the named slot holds nothing else.
    spec = settings.get("attribution_adapter")
    if isinstance(spec, dict) and str(spec.get("path") or "").strip():
        return True
    neutral = get_profile_neutral_values()
    return any(key in neutral and value != neutral[key] for key, value in settings.items())


def is_executable_failover_profile(block):
    """Whether the secondary can actually serve a run if the primary fails.

    The primary may be partial because Setup completes it; a failover target
    is dialled as saved, so an HTTP secondary needs both an endpoint and a
    model. Manual transport stays opt-in and serial, without a URL.
    """
    if not is_profile_configured(block):
        return False
    if block.get("transport") == "manual":
        return True
    return (is_usable_llm_endpoint(block.get("base_url"))
            and bool(str(block.get("model_name") or "").strip()))


def get_saved_llm_profile(config, *, require_complete=False):
    """The named profile exactly as saved, without inherited global limits.

    Settings round-trips (the Setup migration, secret restoration) and
    credential lookup need the raw profile, even when it is partial: a saved
    key or header still belongs to that endpoint. Run resolution passes
    `require_complete` so a partial primary cannot shadow a complete legacy
    `llm` profile and silently dial the wrong endpoint.
    """
    if not isinstance(config, dict):
        return {}
    mode = config.get("llm_mode") or "local"
    block = config.get(f"llm_{mode}")
    if not isinstance(block, dict) or (require_complete and not is_profile_configured(block)):
        block = config.get("llm")
    return block if isinstance(block, dict) else {}


def get_hydrated_profile_source(config, section):
    """The persisted profile GET used to fill `section` before the form posts.

    The active named slot is filled from the complete legacy mirror when it is
    not itself configured; an inactive slot keeps its own saved values. Preview
    uses this same decision to establish a baseline instead of guessing from
    equal endpoints or bodies.
    """
    config = config if isinstance(config, dict) else {}
    mode = config.get("llm_mode") or "local"
    if section == f"llm_{mode}":
        block = config.get(section)
        if not isinstance(block, dict) or not is_profile_configured(block):
            return "llm" if isinstance(config.get("llm"), dict) else section
    return section


def get_failover_llm_config(config):
    """The profile a run switches to when `llm_failover` is on: whichever of
    llm_local / llm_remote is NOT active. {} when failover is off or the other
    profile is not configured, so callers never half-fail over."""
    if not isinstance(config, dict) or not config.get("llm_failover"):
        return {}
    other = "remote" if (config.get("llm_mode") or "local") == "local" else "local"
    block = config.get(f"llm_{other}")
    if not is_executable_failover_profile(block):
        return {}
    from llm_request_budget import get_inherited_profile_limits
    return get_inherited_profile_limits(block, config.get("generation") or {})

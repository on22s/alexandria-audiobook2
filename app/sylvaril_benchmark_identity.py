"""Bind a concurrency measurement to the requests that produced it.

Part of the lmstudio_settings split (#4403).
"""

import json
import hashlib
import re

from json_depth import CONFIG_MAX_JSON_DEPTH, loads_bounded
from sylvaril_endpoint_url import is_remote_llm
from sylvaril_profiles import (
    BENCHMARK_CACHE_KEYS, BENCHMARK_IDENTITY_KEY, _PROFILE_CREDENTIAL_KEYS,
    get_profile_neutral_values, get_saved_llm_profile,
)

BENCHMARK_IDENTITY_VERSION = 1
_BENCHMARK_DIGEST_PATTERN = re.compile(r"^v[0-9]+:[0-9a-f]{64}$")
_BENCHMARK_SSH_ALIAS = object()

# A scheduling hint, not a request setting: changing it must not retire a
# measurement of the endpoint's own throughput.
_BENCHMARK_IDENTITY_EXCLUDED = _PROFILE_CREDENTIAL_KEYS | BENCHMARK_CACHE_KEYS | frozenset(("on_this_gpu",))


def get_benchmark_identity(config, section, *, profile=None, ssh_alias=_BENCHMARK_SSH_ALIAS,
                           llm_mode=None):
    """Nonsecret identity of the requests a concurrency measurement belongs to.

    One answer for the benchmark writer, reader and Setup retention (Rule 15).
    It is derived from the effective run profile - the one the client is bound
    to - not from a later edit of the on-disk section: provider body options
    are folded into their effective form (typed reasoning_effort merged into
    the custom body), global token limits are inherited, and the management
    SSH alias is included whenever the endpoint is remote rather than only
    when the toggle says "remote" (a hosted legacy profile still runs with
    llm_mode=local). Credentials, cache metadata and the scheduling hint are
    excluded. Missing fields take schema defaults, so a compact legacy
    profile compares equal to the same settings normalized by Setup.

    `profile` lets the caller pass an already-bound run profile; when absent
    the section's own config block is used and global limits are inherited.
    A bound profile already carries the ceiling captured when its client was
    built, so inheriting again here would describe a later config edit rather
    than the requests that client actually sends (including an absent ceiling).
    `ssh_alias` overrides the management alias for the same reason, and
    `llm_mode` overrides the toggle: a Setup switch after the client was bound
    must not change the remote classification of that client's requests.
    """
    config = config if isinstance(config, dict) else {}
    bound = profile is not None
    if not bound:
        profile = config.get(section)
    if not isinstance(profile, dict):
        return None
    from llm_provider import get_provider_extra_body
    if bound:
        effective = profile
    else:
        from llm_request_budget import get_inherited_profile_limits
        effective = get_inherited_profile_limits(profile, config.get("generation") or {})
    neutral = get_profile_neutral_values()
    identity = {key: neutral[key] for key in neutral if key not in _BENCHMARK_IDENTITY_EXCLUDED}
    identity.pop("reasoning_effort", None)
    identity.update({key: value for key, value in effective.items() if key in identity})
    # Fold after the raw profile copy: the effective body, not the raw JSON,
    # is what the bound client sends, and a body-only spelling of the same
    # option must therefore compare equal to the typed setting.
    identity["provider_extra_body"] = get_provider_extra_body(effective)
    if ssh_alias is _BENCHMARK_SSH_ALIAS:
        ssh_alias = config.get("llm_remote_ssh")
    mode = llm_mode if llm_mode is not None else (config.get("llm_mode") or "local")
    if is_remote_llm(mode, identity.get("base_url", "")):
        identity["ssh_alias"] = ssh_alias
    return identity


def _canonical_identity_value(value):
    """Normalize integral floats without collapsing distinct large integers.

    Casting every number to float made adjacent provider-body seeds either side
    of 2^53 produce the same receipt. Integers keep their full precision; an
    integral float (a JSON round-trip of an int default) folds back to an int.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, dict):
        return {key: _canonical_identity_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_identity_value(item) for item in value]
    return value


def get_benchmark_identity_key(config, section, *, profile=None, ssh_alias=_BENCHMARK_SSH_ALIAS,
                               llm_mode=None):
    """A versioned digest of the effective request identity.

    The canonical JSON is hashed rather than persisted: a raw identity carried
    provider body values (and can carry future ones) into config.json, so a
    retired value stayed on disk long after the setting that produced it was
    changed. The version makes a future identity-schema change explicit rather
    than silently reinterpreting old receipts.
    """
    identity = get_benchmark_identity(config, section, profile=profile, ssh_alias=ssh_alias,
                                      llm_mode=llm_mode)
    if identity is None:
        return None
    canonical = json.dumps({key: _canonical_identity_value(value) for key, value in identity.items()},
                           sort_keys=True, default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"v{BENCHMARK_IDENTITY_VERSION}:{digest}"


def is_benchmark_digest(value):
    """Whether a stored receipt identity is a generated digest, not raw JSON.

    Pre-digest receipts carried provider body values verbatim; reusing one as
    an identity key would keep a retired value on disk after a request edit.
    """
    return isinstance(value, str) and bool(_BENCHMARK_DIGEST_PATTERN.fullmatch(value))


def json_values_equal(left, right):
    """JSON equality that never confuses a boolean with a number.

    Python treats True and 1 as equal, which would let an old `{"flag":true}`
    receipt vouch for a current `{"flag":1}` request. Only numeric scalars may
    compare across int/float (a JSON round-trip spelling); every other type
    must match before its value is considered.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return (left.keys() == right.keys()
                and all(json_values_equal(left[key], right[key]) for key in left))
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return (len(left) == len(right)
                and all(json_values_equal(a, b) for a, b in zip(left, right)))
    return left == right


def predigest_identity_matches(raw, config, section):
    """Whether an old receipt's plain identity describes this exact request.

    A receipt whose provider body changed before Setup opened must be dropped,
    not given the new request's digest; only an identity that still matches
    the saved section can be relabelled and reused.
    """
    try:
        stored = loads_bounded(raw, max_depth=CONFIG_MAX_JSON_DEPTH)
    except (TypeError, ValueError):
        return False
    current = get_benchmark_identity(config, section)
    return (isinstance(stored, dict) and isinstance(current, dict)
            and json_values_equal(_canonical_identity_value(stored),
                                       _canonical_identity_value(current)))


def get_benchmark_destination(profile):
    """The endpoint::model a stored measurement was actually taken against.

    The environment records the destination at measurement time; a named slot
    may since have been hydrated to a neutral stub by Setup, so its current
    base_url/model_name alone cannot qualify a fresh receipt.
    """
    profile = profile if isinstance(profile, dict) else {}
    environment = profile.get("concurrency_environment")
    if isinstance(environment, dict):
        base_url = environment.get("base_url")
        model_name = environment.get("model_name")
        if base_url and model_name:
            return f"{base_url}::{model_name}"
    return f"{profile.get('base_url', '')}::{profile.get('model_name', '')}"


def is_qualified_concurrency_cache(profile):
    """Whether a profile carries a real measurement bound to its own endpoint."""
    if not isinstance(profile, dict):
        return False
    concurrency = profile.get("concurrency")
    if not (isinstance(concurrency, int) and not isinstance(concurrency, bool) and concurrency > 0):
        return False
    return (profile.get("concurrency_for") == get_benchmark_destination(profile)
            and has_valid_benchmark_environment(profile))


def has_valid_benchmark_environment(profile):
    """Whether a stored entry carries real measured-environment evidence.

    An empty or malformed environment is not evidence: a neutral named slot
    must not displace a qualified measurement just because it has a cache
    field. The version and the measured endpoint are the minimum schema.
    """
    environment = profile.get("concurrency_environment") if isinstance(profile, dict) else None
    if not isinstance(environment, dict) or not environment:
        return False
    version = environment.get("version")
    base_url = environment.get("base_url")
    return (isinstance(version, int) and not isinstance(version, bool)
            and isinstance(base_url, str) and bool(base_url.strip()))


def get_benchmark_target_slot(config):
    """The named slot the benchmark reads for this config's active endpoint.

    The slot follows the endpoint, not the toggle: a hosted profile saved in
    llm_local with llm_mode=local is still dialled remotely and measured into
    llm_remote. Migration must land evidence there for the next run to reuse.
    """
    config = config if isinstance(config, dict) else {}
    active = get_saved_llm_profile(config, require_complete=True) or config.get("llm") or {}
    base_url = active.get("base_url", "") if isinstance(active, dict) else ""
    return "llm_remote" if is_remote_llm(config.get("llm_mode") or "local", base_url) else "llm_local"


def get_document_with_retained_cache(document, existing):
    """Return a save document carrying still-valid measured evidence.

    A measurement belongs to the requests that produced it, so a qualified
    entry with real environment evidence is kept for the matching effective
    identity. The legacy `llm` mirror is one such source, not a separate
    cache: its entry is also placed in the slot the benchmark actually reads
    (endpoint-based, so a hosted legacy profile with llm_mode=local migrates
    into llm_remote). A blank or key-only named slot with an invalid
    environment cannot displace qualified legacy evidence. Credentials and
    every other posted field come from `document` unchanged.
    """
    result = dict(document)
    before_map = existing if isinstance(existing, dict) else {}
    qualified = {}
    # Named slots first: a structurally valid named receipt is the authority
    # for its own identity. The mirror is only a fallback source, never a way
    # to overwrite newer named evidence for the same endpoint. A receipt is
    # identified by its stored digest, not by a digest recomputed from the
    # surrounding profile, which a later edit can change without the receipt
    # itself changing. A pre-digest receipt gets a fresh nonsecret one.
    for section in ("llm_local", "llm_remote", "llm"):
        before = before_map.get(section)
        if (not isinstance(before, dict) or not is_qualified_concurrency_cache(before)
                or not has_valid_benchmark_environment(before)):
            continue
        stored = before.get(BENCHMARK_IDENTITY_KEY)
        if is_benchmark_digest(stored):
            key = stored
        elif stored is None or predigest_identity_matches(stored, before_map, section):
            key = get_benchmark_identity_key(before_map, section)
        else:
            # Stale or malformed plain identity: drop it rather than relabel
            # evidence from a different request as the active one's receipt.
            continue
        if key is None:
            continue
        entry = {name: before[name] for name in BENCHMARK_CACHE_KEYS if name in before}
        entry[BENCHMARK_IDENTITY_KEY] = key
        if key not in qualified:
            qualified[key] = entry
    for section in ("llm", "llm_local", "llm_remote"):
        after = result.get(section)
        if not isinstance(after, dict):
            continue
        entry = qualified.get(get_benchmark_identity_key(result, section))
        if entry:
            result[section] = {**after, **entry}
    target = get_benchmark_target_slot(result)
    after = result.get(target)
    # The mirror is the active proposed request. Only a receipt for that exact
    # request may land in the benchmark's slot, whether it came from the legacy
    # mirror or a named slot hydrated to a neutral stub. A retired receipt from
    # a body/model/mode edit must not be carried forward.
    proposed_key = get_benchmark_identity_key(result, "llm")
    receipt = qualified.get(proposed_key) if proposed_key is not None else None
    if receipt and isinstance(after, dict) and not is_qualified_concurrency_cache(after):
        result[target] = {**after, **receipt}
    return result

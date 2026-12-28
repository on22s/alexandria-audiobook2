"""Decide whether an LLM address is local, usable and billed.

Part of the lmstudio_settings split (#4403).
"""

import ipaddress
import unicodedata
from urllib.parse import urlparse

# host allowlist and netstat output, never bind().
_ANY_IPV4_HOST = "0.0.0.0"  # nosec B104
_LOCAL_HOSTS = ("localhost", "127.0.0.1", _ANY_IPV4_HOST, "::1", "")


def is_local_llm_endpoint(base_url):
    """Recognize local address spellings, without asserting runtime ownership.

    An unparseable URL (a stored Manual profile may carry one) is not a local
    endpoint; classification must not raise on it.
    """
    if not base_url:
        return True
    try:
        raw_host = (urlparse(base_url).hostname or "").lower()
    except ValueError:
        return False
    if not raw_host:
        return True
    has_trailing_dot = raw_host.endswith(".")
    host = raw_host.removesuffix(".")
    if not host or not host.strip("."):
        return False
    if host == "localhost":
        return True
    if has_trailing_dot:
        return False
    if host in _LOCAL_HOSTS:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    mapped = address.ipv4_mapped if isinstance(address, ipaddress.IPv6Address) else None
    return address.is_loopback or (mapped is not None and mapped.is_loopback)


def _has_url_control_char(text: str) -> bool:
    return any(
        ord(ch) < 32
        or ord(ch) == 127
        or 0x80 <= ord(ch) <= 0x9F
        or unicodedata.category(ch) in ("Cf", "Cs")
        for ch in text
    )


def _has_extra_url_part(base_url):
    """Whether an address holds more than a scheme, host, port and path (#4033)."""
    text = base_url.strip(" ")
    authority = text.partition("://")[2].split("/", 1)[0]
    return (_has_url_control_char(text) or any(ch.isspace() for ch in text)
            or any(mark in text for mark in "?#\\;")
            or "@" in authority or authority.endswith(":"))


def normalize_llm_endpoint(base_url, *, strict=False):
    """Trim a saved HTTP endpoint for dialing, or None when it is not dialable.

    One answer for the failover predicate, the cost warning and the runtime
    client (Rule 15): a padded legacy URL and a gateway's query stay usable, a
    malformed host or port is refused rather than handed to the client to fail
    obscurely later.

    ``strict`` is the rule for an address that Setup accepts (#4033): it also
    refuses userinfo, queries, fragments, path parameters, empty ports,
    backslashes and control characters. A saved profile that a run still dials
    must not be judged by it, or its failover and cost warning disappear.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    if strict and _has_extra_url_part(base_url):
        return None
    candidate = base_url.strip()
    try:
        parsed = urlparse(candidate)
        host = parsed.hostname
        if parsed.scheme not in ("http", "https") or not host or not host.strip("."):
            return None
        if host.endswith("."):
            if host.endswith(".."):
                return None
            try:
                ipaddress.ip_address(host.removesuffix("."))
            except ValueError:
                pass
            else:
                return None
        # urlparse strips tabs/newlines from the netloc before exposing it, so
        # check the raw authority as written rather than the parsed one.
        scheme_at = candidate.find("://")
        authority = candidate[scheme_at + 3:].split("/", 1)[0] if scheme_at >= 0 else candidate
        if any(character.isspace() or ord(character) < 33 for character in authority):
            return None
        # A parser-valid host can still carry an unusable explicit port.
        if parsed.port == 0:
            return None
    except ValueError:
        return None
    return candidate


def is_usable_llm_endpoint(base_url):
    """Whether a saved HTTP profile has an endpoint a client can dial."""
    return normalize_llm_endpoint(base_url) is not None


def is_billed_http_profile(profile):
    """Whether this profile sends HTTP requests to a (possibly billed) host."""
    return (isinstance(profile, dict) and profile.get("transport") != "manual"
            and is_usable_llm_endpoint(profile.get("base_url")))


def is_remote_llm(llm_mode, base_url):
    """Single source of truth for "is this LLM endpoint remote?" - use this
    everywhere instead of checking is_local_llm_endpoint alone, which misses
    an explicit llm_mode="remote" pointed at a URL that happens to resolve as
    local (or vice versa after a save_config edge case where llm_mode and the
    active base_url have drifted out of sync).
    """
    return llm_mode == "remote" or not is_local_llm_endpoint(base_url)

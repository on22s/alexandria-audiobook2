"""Recognize a permanent provider refusal during Steps 1 and 2 of script generation.

Part of the llm_provider split (#4403).
"""

from __future__ import annotations

import json
from contextlib import contextmanager, suppress
from contextvars import ContextVar
import re
import sys
import time
from types import SimpleNamespace

import h11
import httpcore2
import httpx2

from lazy_regex import lazy_compile
from json_metadata import get_unique_json_object
from almanfi_json_limits import _is_json_nesting_deeper_than
from almanfi_error_policy import SERVING_EFFORT_LEVELS, get_reasoning_effort_error


class _ScriptAttempt:
    def __init__(self):
        self.requests = 0
        self.received = False


_script_attempt: ContextVar[_ScriptAttempt | None] = ContextVar(
    "script_attempt", default=None)


@contextmanager
def apply_script_split_policy():
    """Limit wire observations and refusal decisions to Steps 1 and 2."""
    token = _script_attempt.set(_ScriptAttempt())
    try:
        yield
    finally:
        _script_attempt.reset(token)


def begin_script_attempt():
    """A new app attempt may make several SDK or schema requests."""
    if _script_attempt.get() is not None:
        _script_attempt.set(_ScriptAttempt())


def _record_script_request(request):
    attempt = _script_attempt.get()
    if attempt is not None:
        attempt.requests += 1


def record_script_response(response):
    # HTTPX calls the response hook before reading a possibly truncated body.
    attempt = _script_attempt.get()
    if attempt is not None:
        attempt.received = True


# A code alone is not enough when the provider gives a contradictory or
# unfamiliar explanation. Only a numeric reference is inert.
_SCRIPT_REFERENCE = lazy_compile(r" Ref [0-9]+\.\Z")
_SCRIPT_REFUSAL_STATUSES = frozenset({400, 401, 403, 404, 422, 500, 502})
_SCRIPT_AUTH_STATUSES = frozenset({400, 401, 403, 422, 500, 502})
_SCRIPT_MODEL_STATUSES = frozenset({400, 404, 422})
_SCRIPT_REFUSAL_MAX_BYTES = 8192
_SCRIPT_REFUSAL_READ_TIMEOUT = 0.25
_CREDENTIAL_NOUN = (
    r"(?:API key|x-api-key|credential"
    r"|(?:(?:access|bearer|auth|authentication|api|oauth) )?token)"
)
_CREDENTIAL_REFUSAL = lazy_compile(
    rf"(?:Bad|Invalid|Incorrect|Expired|Revoked) {_CREDENTIAL_NOUN}"
    rf"|(?:(?:Your|The|This) )?{_CREDENTIAL_NOUN}"
    rf" (?:(?:is|has been) (?:invalid|expired|revoked)|(?:has )?expired|revoked|lacks access)",
    re.I,
)
_MISSING_MODEL = lazy_compile(
    r"""(?:The model|Model) (['"`]?)(?P<name>[A-Za-z0-9][A-Za-z0-9_./:-]*)\1 does not exist\.?""")
_EFFORT_LEVEL = "(?:" + "|".join(SERVING_EFFORT_LEVELS) + ")"
_EFFORT_REFUSAL = lazy_compile(
    rf"""reasoning_effort (["']?){_EFFORT_LEVEL}\1 is not supported(?: by the chat template)?"""
    rf"(?:, supported levels: {_EFFORT_LEVEL}(?:, {_EFFORT_LEVEL})*)?"
    rf"|Conflicting thinking settings: enable_thinking=false with reasoning_effort={_EFFORT_LEVEL}")


def _can_read_script_refusal(status, headers):
    attempt = _script_attempt.get()
    if attempt is None or attempt.requests > 1:
        return False
    if status not in _SCRIPT_REFUSAL_STATUSES:
        return False
    if headers is not None and (
            headers.get("x-should-retry") == "true"
            or headers.get("retry-after") not in (None, "0")
            or headers.get("retry-after-ms") not in (None, "0")):
        return False
    return True


def _decode_script_json_bytes(raw):
    with suppress(UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
        text = raw.decode(json.detect_encoding(raw))
        if _is_json_nesting_deeper_than(text):
            return None
        return json.loads(
            text,
            object_pairs_hook=get_unique_json_object,
        )
    return None


class _PrefixReplayStream(httpx2.SyncByteStream):
    """Replay peeked bytes before delegating remaining reads and one close."""

    def __init__(self, stream, chunks, *, eof):
        self._stream = stream
        self._chunks = tuple(chunks)
        self._eof = eof

    @property
    def elapsed(self):
        return getattr(self._stream, "elapsed", None)

    def __iter__(self):
        yield from self._chunks
        if not self._eof:
            yield from self._stream

    def close(self):
        self._stream.close()


def _iter_wrapped_streams(stream):
    seen = set()
    cur = stream
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        nxt = getattr(cur, "_stream", None)
        if nxt is None:
            nxt = getattr(cur, "_httpcore_stream", None)
        cur = nxt


def _find_http11_stream(stream):
    # httpx2 wraps HTTP/1.1 bodies as BoundSyncStream -> ResponseStream ->
    # PoolByteStream -> HTTP11ConnectionByteStream.
    for cur in _iter_wrapped_streams(stream):
        conn = getattr(cur, "_connection", None)
        if (conn is not None
                and isinstance(getattr(conn, "_h11_state", None), h11.Connection)
                and callable(getattr(getattr(conn, "_network_stream", None), "read", None))
                and hasattr(conn, "READ_NUM_BYTES")):
            return cur, conn
    return None


def _find_in_memory_bytestream(stream):
    for cur in _iter_wrapped_streams(stream):
        if type(cur) is httpx2.ByteStream and isinstance(cur._stream, (bytes, bytearray, memoryview)):
            return cur
    return None


def _peek_http11_body(http11_stream, conn):
    """Synchronously peek up to _SCRIPT_REFUSAL_MAX_BYTES without closing conn.

    Uses the network stream's bounded read timeout directly on this thread and
    restores the socket timeout afterward, avoiding daemon threads and keeping
    h11 state intact on timeout or oversize.
    """
    h11_state = conn._h11_state
    network_stream = conn._network_stream
    read_num_bytes = conn.READ_NUM_BYTES
    request = getattr(http11_stream, "_request", None)
    extensions = getattr(request, "extensions", None)
    req_read_timeout = (extensions.get("timeout", {}).get("read")
                        if isinstance(extensions, dict) else None)
    budget = _SCRIPT_REFUSAL_READ_TIMEOUT
    if isinstance(req_read_timeout, (int, float)) and req_read_timeout >= 0:
        budget = min(budget, req_read_timeout)
    deadline = time.monotonic() + budget

    sock = (network_stream.get_extra_info("socket")
            if callable(getattr(network_stream, "get_extra_info", None)) else None)
    has_orig_timeout = False
    orig_timeout = None
    if sock is not None:
        with suppress(OSError):
            orig_timeout = sock.gettimeout()
            has_orig_timeout = True

    chunks = []
    buffered_len = 0
    reached_eof = False
    try:
        while True:
            try:
                event = h11_state.next_event()
            except (h11.ProtocolError, RuntimeError):
                break
            if isinstance(event, h11.Data):
                data = bytes(event.data)
                if data:
                    chunks.append(data)
                    buffered_len += len(data)
                    if buffered_len > _SCRIPT_REFUSAL_MAX_BYTES:
                        break
                if time.monotonic() >= deadline:
                    break
                continue
            if isinstance(event, h11.EndOfMessage) or event is h11.PAUSED:
                reached_eof = True
                break
            if event is not h11.NEED_DATA:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                raw_net = network_stream.read(read_num_bytes, timeout=remaining)
            except (httpcore2.TimeoutException, httpcore2.NetworkError,
                    httpcore2.ProtocolError, OSError, TimeoutError, RuntimeError):
                break
            if raw_net == b"" and h11_state.their_state == h11.SEND_RESPONSE:
                break
            try:
                h11_state.receive_data(raw_net)
            except h11.ProtocolError:
                break
    finally:
        if has_orig_timeout and sock is not None:
            with suppress(OSError):
                sock.settimeout(orig_timeout)
    return chunks, reached_eof


def _read_bounded_script_response_body(response):
    """Peek up to _SCRIPT_REFUSAL_MAX_BYTES of an unread stream within a short deadline.

    Peeks only HTTP/1.1 connections (synchronously on this thread with a
    bounded socket read timeout) and exact in-memory ByteStream buffers. Never
    spawns threads, enters arbitrary generator streams, or closes response on
    failure or non-refusal; consumed HTTP/1.1 bytes are wrapped in
    _PrefixReplayStream so SDK read() and close() stay lossless and single-close.
    """
    if response.is_stream_consumed or not isinstance(response.stream, httpx2.SyncByteStream):
        return None
    encoding = response.headers.get("content-encoding")
    if encoding and encoding.strip().lower() != "identity":
        return None
    content_length = response.headers.get("content-length")
    if content_length is not None:
        try:
            length = int(content_length)
        except ValueError:
            return None
        if length < 0 or length > _SCRIPT_REFUSAL_MAX_BYTES:
            return None

    http11 = _find_http11_stream(response.stream)
    if http11 is not None:
        http11_stream, conn = http11
        chunks, reached_eof = _peek_http11_body(http11_stream, conn)
        if chunks or reached_eof:
            response.stream = _PrefixReplayStream(response.stream, chunks, eof=reached_eof)
        if not reached_eof:
            return None
        return b"".join(chunks)

    byte_stream = _find_in_memory_bytestream(response.stream)
    if byte_stream is not None:
        raw = bytes(byte_stream._stream)
        if len(raw) > _SCRIPT_REFUSAL_MAX_BYTES:
            return None
        return raw

    return None


def _read_script_response_body(response):
    # This extra read must never replace the SDK's retry decision. Any stream
    # or decoder failure leaves us without evidence of a permanent refusal.
    with suppress(Exception):
        if not response.is_closed:
            response.read()
        return _decode_script_json_bytes(response.content)
    return None


def read_script_refusal(error):
    """Require one unambiguous cause across the original wire envelope.

    An unread HTTP response is read and closed to decode its body."""
    status = getattr(error, "status_code", None)
    response = error if isinstance(error, httpx2.Response) else getattr(error, "response", None)
    headers = response.headers if isinstance(response, httpx2.Response) else None
    if not _can_read_script_refusal(status, headers):
        return None
    if isinstance(response, httpx2.Response):
        body = _read_script_response_body(response)
        if isinstance(error, httpx2.Response):
            # The effort diagnostic can reuse the checked envelope without
            # decoding the same response again during the retry decision.
            error = SimpleNamespace(status_code=status, body=body)
    else:
        body = getattr(error, "body", None)

    # An outer error wrapper cannot supply part of a cause to its child.
    for _ in range(2):
        if not isinstance(body, dict) or "error" not in body:
            break
        if body.keys() - {"error", "type"} or body.get("type", "error") != "error":
            return None
        body = body["error"]
    if not isinstance(body, dict) or body.keys() - {"message", "param", "code", "type"}:
        return None
    message = body.get("message", "")
    if not isinstance(message, str):
        return None
    message = _SCRIPT_REFERENCE.sub("", message)
    normalized = message.removesuffix(".")
    code, kind, param = body.get("code"), body.get("type"), body.get("param")
    if status in _SCRIPT_AUTH_STATUSES and param is None:
        is_auth_code = (
            (code in ("invalid_api_key", "authentication_error")
             and kind in (None, "invalid_request_error", "authentication_error"))
            or (code == "permission_denied"
                and kind in (None, "invalid_request_error", "permission_error"))
            or (code is None and kind in ("authentication_error", "permission_error")))
        if is_auth_code and ((status in (401, 403) and not message)
                             or _CREDENTIAL_REFUSAL.fullmatch(normalized)):
            return "auth"
    if status in (401, 403):
        return None
    if kind not in (None, "invalid_request_error"):
        return None
    if status in _SCRIPT_MODEL_STATUSES and code == "model_not_found" and param is None:
        if message == "Model does not exist.":
            return "not_found"
        match = _MISSING_MODEL.fullmatch(message)
        if match and match["name"].lower() not in ("loading", "loaded", "unloaded", "warming", "endpoint"):
            return "not_found"
        return None
    if status == 404 or code != "unsupported_parameter":
        return None
    if param == "seed" and message in ("", "Seed is not supported.", "This model does not accept seed."):
        return "unsupported_parameter"
    if param == "reasoning_effort" and (not message or _EFFORT_REFUSAL.fullmatch(normalized)):
        return "reasoning_effort" if get_reasoning_effort_error(error) else "unsupported_parameter"
    return None


def _is_sdk_connection_error(error):
    """Only a loaded SDK can have raised one, so never import the SDK to ask (#4396)."""
    return isinstance(error, getattr(sys.modules.get("openai"), "APIConnectionError", ()))


def is_transport_failure(error):
    """A retryable parse error or HTTP status is not a disconnected provider."""
    attempt = _script_attempt.get()
    return (attempt is not None and not attempt.received
            and (isinstance(error, (ConnectionError, TimeoutError,
                                    httpx2.NetworkError, httpx2.TimeoutException))
                 or _is_sdk_connection_error(error))
            and getattr(error, "status_code", None) is None
            and getattr(error, "response", None) is None)

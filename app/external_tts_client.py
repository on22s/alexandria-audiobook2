"""Cached Gradio clients in owned interpreters with locally enforceable deadlines."""
from contextlib import contextmanager
from contextvars import ContextVar
import errno
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlsplit
import uuid
import weakref

from diagnostics import redact_text
from subprocess_ownership import (start_owned_subprocess, stop_owned_subprocess,
                                  is_subprocess_tree_running)
from utils import atomic_json_write
import external_tts_capabilities


_REQUEST_CONTROL: ContextVar[tuple[Any, Any] | None] = ContextVar(
    "external_tts_request_control", default=None)
PROTOCOL_VERSION = external_tts_capabilities.PROTOCOL_VERSION
MAX_REQUEST_BYTES = 2 * 1024**2
MAX_RESPONSE_BYTES = external_tts_capabilities.MAX_PROTOCOL_RESPONSE_BYTES
MAX_INPUT_FILE_BYTES = 64 * 1024**2
MAX_EXTERNAL_TIMEOUT_SECONDS = 86400
_COPY_CHUNK_BYTES = 64 * 1024
_SAFE_SUFFIX_RE = re.compile(r"^\.[A-Za-z0-9][A-Za-z0-9_-]{0,15}$")
_FILE_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+:")
_IPV4_PART_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|[0-9]+)$")
_BRACKET_NETLOC_RE = re.compile(r"^\[([^\]]+)\](?::([0-9]*))?$")
_DISALLOWED_EXTERNAL_HOSTS = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
    "instance-data.ec2.internal",
    "metadata.azure.internal",
    "metadata.aws.internal",
})
_IPV4_ANY = ipaddress.IPv4Address(0)
_DISALLOWED_IPV4 = frozenset({
    ipaddress.IPv4Address("100.100.100.200"),
    ipaddress.IPv4Address("255.255.255.255"),
})
_DISALLOWED_IPV6 = frozenset({
    ipaddress.IPv6Address("fd00:ec2::254"),
    ipaddress.IPv6Address("fd20:ce::254"),
    ipaddress.IPv6Address("fd00:c1::a9fe:a9fe"),
})


def _is_disallowed_ip(address):
    if isinstance(address, ipaddress.IPv6Address):
        if (address.is_link_local or address.is_unspecified or address.is_multicast
                or address in _DISALLOWED_IPV6
                or address.packed[:6] == b"\x00\x64\xff\x9b\x00\x01"):
            return True
        if address.ipv4_mapped is not None and _is_disallowed_ip(address.ipv4_mapped):
            return True
        if address.sixtofour is not None and _is_disallowed_ip(address.sixtofour):
            return True
        if address.teredo is not None and any(_is_disallowed_ip(part) for part in address.teredo):
            return True
        packed_prefix = address.packed[:12]
        if (packed_prefix == b"\x00" * 12 and address != ipaddress.IPv6Address("::1")
                or packed_prefix == b"\x00\x64\xff\x9b" + b"\x00" * 8
                or packed_prefix == b"\x00" * 8 + b"\xff\xff\x00\x00"):
            if _is_disallowed_ip(ipaddress.IPv4Address(address.packed[12:])):
                return True
        return False
    return (address.is_link_local or address.is_unspecified or address.is_multicast
            or address.packed[0] == 0
            or address in _DISALLOWED_IPV4)


def _parse_legacy_ipv4_candidates(host):
    """Return IPv4Address interpretations for 1..4-part decimal/octal/hex numeric hosts."""
    parts = host.split(".")
    if not (1 <= len(parts) <= 4) or not all(_IPV4_PART_RE.fullmatch(part) for part in parts):
        return ()
    candidates = []
    for octal_leading_zero in (True, False):
        values = []
        try:
            for part in parts:
                if part.startswith(("0x", "0X")):
                    values.append(int(part, 16))
                elif octal_leading_zero and len(part) > 1 and part.startswith("0"):
                    values.append(int(part, 8))
                else:
                    values.append(int(part, 10))
        except ValueError:
            continue
        if any(not 0 <= v <= 255 for v in values[:-1]) or not 0 <= values[-1] < (1 << (8 * (5 - len(values)))):
            continue
        packed = values[-1]
        for index, value in enumerate(values[:-1]):
            packed |= value << (24 - 8 * index)
        address = ipaddress.IPv4Address(packed)
        if address not in candidates:
            candidates.append(address)
    return tuple(candidates)


def _validate_non_bracket_host(host):
    if ".." in host or host.startswith("."):
        raise ValueError("External TTS server URL has a malformed host.")
    normalized_host = host[:-1] if host.endswith(".") else host
    if not normalized_host:
        raise ValueError("External TTS server URL is missing a host.")
    if (normalized_host in _DISALLOWED_EXTERNAL_HOSTS
            or any(normalized_host.endswith("." + blocked) for blocked in _DISALLOWED_EXTERNAL_HOSTS)):
        raise ValueError("External TTS server URL host is not allowed.")
    try:
        ip_obj = ipaddress.ip_address(normalized_host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        # Gradio prints http://0.0.0.0:PORT for a server bound to every interface. It is
        # this computer, which 127.0.0.1 already reaches, so refusing it protects nothing.
        if _is_disallowed_ip(ip_obj) and ip_obj != _IPV4_ANY:
            raise ValueError("External TTS server URL host is not allowed.")
        return
    if _parse_legacy_ipv4_candidates(normalized_host):
        raise ValueError("External TTS server URL host is not allowed.")


def validate_external_tts_url(url):
    """Validate an external Gradio TTS server URL while preserving localhost and LAN access."""
    if not isinstance(url, str):
        raise ValueError("External TTS server URL must be a string.")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch == "\xa0" for ch in url):
        raise ValueError("External TTS server URL contains invalid whitespace or control characters.")
    candidate = url.strip(" ")
    if not candidate:
        raise ValueError("External TTS server URL cannot be empty.")
    if any(ch.isspace() or ord(ch) < 33 or ord(ch) == 127 for ch in candidate):
        raise ValueError("External TTS server URL contains invalid whitespace or control characters.")
    if "\\" in candidate:
        raise ValueError("External TTS server URL cannot contain backslashes.")
    try:
        parsed = urlsplit(candidate)
    except ValueError as error:
        raise ValueError("External TTS server URL is malformed.") from error
    if parsed.scheme not in ("http", "https"):
        raise ValueError("External TTS server URL must use http or https.")
    prefix = f"{parsed.scheme}://"
    if not candidate.lower().startswith(prefix):
        raise ValueError("External TTS server URL must include '://'.")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("External TTS server URL cannot contain embedded credentials.")
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("External TTS server URL has an invalid port.") from error
    if port == 0:
        raise ValueError("External TTS server URL cannot use port 0.")
    host = parsed.hostname
    if not host:
        raise ValueError("External TTS server URL is missing a host.")
    if "%" in host:
        raise ValueError("External TTS server URL host cannot contain percent escapes or zone IDs.")
    if "[" in parsed.netloc or "]" in parsed.netloc:
        match = _BRACKET_NETLOC_RE.fullmatch(parsed.netloc)
        if match is None:
            raise ValueError("External TTS server URL has a malformed IPv6 host.")
        if match.group(2) == "":
            raise ValueError("External TTS server URL has an invalid port.")
        try:
            ip_obj = ipaddress.IPv6Address(match.group(1))
        except ValueError as error:
            raise ValueError("External TTS server URL has a malformed IPv6 host.") from error
        if _is_disallowed_ip(ip_obj):
            raise ValueError("External TTS server URL host is not allowed.")
    else:
        if parsed.netloc.endswith(":"):
            raise ValueError("External TTS server URL has an invalid port.")
        _validate_non_bracket_host(host)
        if not host.isascii():
            try:
                idna_host = host.encode("idna").decode("ascii").lower()
            except UnicodeError as error:
                raise ValueError("External TTS server URL has an invalid internationalized host.") from error
            _validate_non_bracket_host(idna_host)
    # Normalize scheme to lowercase so gradio_client always recognizes http(s)://
    # rather than falling back to Hugging Face Space lookup.
    return prefix + candidate[len(prefix):]


def _parse_external_timeout_seconds(raw_timeout, default_timeout):
    if raw_timeout is None:
        return default_timeout
    if isinstance(raw_timeout, bool):
        raise ValueError("Saved TTS timeout is invalid.")
    if isinstance(raw_timeout, int):
        timeout_value = raw_timeout
    elif isinstance(raw_timeout, float):
        if (not math.isfinite(raw_timeout) or not raw_timeout.is_integer()
                or raw_timeout < 1 or raw_timeout > MAX_EXTERNAL_TIMEOUT_SECONDS):
            raise ValueError("Saved TTS timeout is invalid.")
        timeout_value = int(raw_timeout)
    elif isinstance(raw_timeout, str):
        stripped = raw_timeout.strip()
        if not stripped:
            return default_timeout
        if not stripped.isascii() or not stripped.isdigit() or len(stripped.lstrip("0")) > 6:
            raise ValueError("Saved TTS timeout is invalid.")
        timeout_value = int(stripped, 10)
    else:
        raise ValueError("Saved TTS timeout is invalid.")
    if timeout_value < 1 or timeout_value > MAX_EXTERNAL_TIMEOUT_SECONDS:
        raise ValueError("Saved TTS timeout must be a positive integer.")
    return timeout_value


def _is_external_tts_mode(mode):
    return isinstance(mode, str) and mode.strip().lower() == "external"


def get_external_tts_settings(tts_settings):
    from config_settings import TTSConfig
    if not isinstance(tts_settings, dict):
        raise ValueError("Saved TTS settings are invalid.")
    settings = {name: tts_settings.get(name, field.get_default(call_default_factory=True))
                for name, field in TTSConfig.model_fields.items()
                if name in ('mode', 'url', 'external_urls', 'external_timeout_seconds')}
    default_timeout = TTSConfig.model_fields['external_timeout_seconds'].default
    external_mode = _is_external_tts_mode(settings['mode'])
    raw_pool = tts_settings.get("external_urls")
    pool = ([] if raw_pool is None else raw_pool) if external_mode else (raw_pool or [])
    if not isinstance(pool, list) or any(not isinstance(url, str) for url in pool):
        raise ValueError("Saved TTS server pool is invalid.")
    if not external_mode:
        settings['external_urls'] = [url.strip() for url in pool if url.strip()]
        settings['external_timeout_seconds'] = int(settings['external_timeout_seconds'] or default_timeout)
        return settings
    # Validate every active URL while keeping the trimmed user spelling in
    # settings so Setup's exact-string comparison still matches saved values.
    validated_pool = []
    for url in pool:
        if url.strip():
            validate_external_tts_url(url)
            validated_pool.append(url.strip())
    settings['external_urls'] = validated_pool
    raw_url = settings['url']
    if not isinstance(raw_url, str):
        raise ValueError("Saved TTS server URL is invalid.")
    if settings['external_urls']:
        settings['url'] = raw_url.strip()  # A pool replaces the single URL; nothing connects to it.
    else:
        if raw_url.strip():
            validate_external_tts_url(raw_url)
        settings['url'] = raw_url.strip()
    settings['external_timeout_seconds'] = _parse_external_timeout_seconds(
        settings['external_timeout_seconds'], default_timeout)
    return settings


def get_external_tts_urls(tts_settings):
    settings = get_external_tts_settings(tts_settings)
    if not _is_external_tts_mode(settings['mode']):
        return settings['external_urls'] or [settings['url']]
    if settings['external_urls']:
        return [validate_external_tts_url(url) for url in settings['external_urls']]
    return [validate_external_tts_url(settings['url'])]


_clone_delivery_lock = threading.Lock()
_clone_delivery_observations = {}


def _get_clone_delivery_observation(response):
    """A worker response's clone delivery fields, or None when it has none or they are invalid."""
    fields = response.get("clone_delivery")
    if (not isinstance(fields, list)
            or not all(isinstance(field, str) and field in external_tts_capabilities.NEW_CLONE_PARAMETERS
                       for field in fields)
            or len(set(fields)) != len(fields)):
        return None
    return tuple(fields)


def _save_clone_delivery_observation(url, fields):
    """Remember what the latest live schema check of `url` says clone calls send; None forgets it."""
    with _clone_delivery_lock:
        if fields is None:
            _clone_delivery_observations.pop(url, None)
        else:
            _clone_delivery_observations[url] = tuple(fields)


def get_clone_delivery_state(urls):
    """Whether clone requests to these servers carry per-line instruct, from the
    latest live check of each: the Setup check or a clone request. One answer
    for the editor's delivery box: 'supported' (every server accepts it),
    'unsupported' (none does), 'partial' (some do) or 'unchecked' (a server has
    no check since the app started)."""
    with _clone_delivery_lock:
        observed = [_clone_delivery_observations.get(url) for url in urls]
    checked = [fields for fields in observed if fields is not None]
    if not checked or len(checked) != len(observed):
        return "unchecked"
    accepting = ["instruct" in fields for fields in checked]
    if all(accepting):
        return "supported"
    return "partial" if any(accepting) else "unsupported"


@contextmanager
def ensure_external_request_control(deadline, cancelled):
    token = _REQUEST_CONTROL.set((deadline, cancelled))
    try:
        yield
    finally:
        _REQUEST_CONTROL.reset(token)


def get_bounded_json(path, limit):
    with open(path, "rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("External TTS protocol document exceeds its byte limit")
    return json.loads(raw)


def _get_safe_input_suffix(source):
    suffix = source.suffix
    if suffix and _SAFE_SUFFIX_RE.fullmatch(suffix):
        return suffix
    return ""


def _copy_regular_file(source_path, destination_path, *, max_bytes=None):
    """Copy a local regular file without following symlinks, blocking on FIFOs, or exceeding max_bytes."""
    limit = MAX_INPUT_FILE_BYTES if max_bytes is None else max_bytes
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("External TTS file byte limit is invalid.")
    info = os.lstat(source_path)
    if stat.S_ISLNK(info.st_mode):
        raise ValueError("External TTS file cannot be a symbolic link.")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("External TTS file must be a regular file.")
    if info.st_size > limit:
        raise ValueError("External TTS file exceeds its byte limit.")
    open_flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0)
                  | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        src_fd = os.open(source_path, open_flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError("External TTS file cannot be a symbolic link.") from error
        raise
    src_stream = None
    try:
        opened = os.fstat(src_fd)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError("External TTS file must be a regular file.")
        if (opened.st_ino != 0 and info.st_ino != 0
                and (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino)):
            raise ValueError("External TTS file changed during open.")
        if opened.st_size > limit:
            raise ValueError("External TTS file exceeds its byte limit.")
        src_stream = os.fdopen(src_fd, "rb")
        src_fd = None
        dst_flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL
                     | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
        dst_fd = os.open(destination_path, dst_flags, 0o600)
        dst_stream = None
        try:
            dst_stream = os.fdopen(dst_fd, "wb")
            dst_fd = None
            copied_bytes = 0
            while True:
                remaining = limit - copied_bytes
                chunk = src_stream.read(min(_COPY_CHUNK_BYTES, remaining + 1))
                if not chunk:
                    break
                copied_bytes += len(chunk)
                if copied_bytes > limit:
                    raise ValueError("External TTS file exceeds its byte limit.")
                dst_stream.write(chunk)
            dst_stream.close()
            dst_stream = None
            return copied_bytes
        except BaseException:
            if dst_stream is not None:
                dst_stream.close()
            elif dst_fd is not None:
                os.close(dst_fd)
            try:
                os.unlink(destination_path)
            except FileNotFoundError:
                pass
            raise
    finally:
        if src_stream is not None:
            src_stream.close()
        elif src_fd is not None:
            os.close(src_fd)


def copy_external_inputs(value, directory, *, max_file_bytes=None):
    """Capture public FileData uploads under the SDK process's retained owner."""
    limit = MAX_INPUT_FILE_BYTES if max_file_bytes is None else max_file_bytes
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("External TTS file byte limit is invalid.")
    target_dir = Path(directory)
    copied = 0
    total_bytes = 0
    staged = []

    def capture(item):
        nonlocal copied, total_bytes
        if isinstance(item, dict):
            meta = item.get("meta")
            if isinstance(meta, dict) and meta.get("_type") == "gradio.FileData":
                path = item.get("path")
                if (not isinstance(path, str) or not path.strip()
                        or "\x00" in path
                        or _FILE_URL_SCHEME_RE.match(path.strip()) is not None):
                    raise ValueError("External TTS upload path must be a local regular file.")
                source = Path(path)
                suffix = _get_safe_input_suffix(source)
                destination = target_dir / f"input-{copied}{suffix}"
                copied += 1
                remaining = limit - total_bytes
                written = _copy_regular_file(source, destination, max_bytes=remaining)
                staged.append(destination)
                total_bytes += written
                return dict(item, path=str(destination))
            return {key: capture(entry) for key, entry in item.items()}
        if isinstance(item, (list, tuple)):
            return [capture(entry) for entry in item]
        return item

    try:
        return capture(value)
    except BaseException:
        for staged_path in staged:
            try:
                os.unlink(staged_path)
            except FileNotFoundError:
                pass
        raise


class ExternalPrediction(tuple):
    """A copied provider result whose private files belong to the caller."""

    def __new__(cls, path, directory, owner=None):
        result = super().__new__(cls, (path,))
        result.directory = directory
        result.owner = owner
        return result

    def close(self):
        if self.directory is not None:
            if self.owner is not None:
                self.owner.cleanup()
                self.owner = None
                self.directory = None
                return
            try:
                shutil.rmtree(self.directory)
            except FileNotFoundError:
                pass  # A concurrent client close already removed the private root.
            self.directory = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def stop_external_client_worker(process):
    """Stop a disposable SDK and confirm its owned process scope has exited."""
    owner = getattr(process, "_alexandria_windows_owner", None)
    if owner is None:
        stop_owned_subprocess(process, timeout=1)
        return
    # The existing graceful taskkill request fails for these headless SDK
    # workers. Terminate the admitted Job Object and confirm zero membership.
    owner.terminate()
    deadline = time.monotonic() + 1
    while is_subprocess_tree_running(process):
        if time.monotonic() >= deadline:
            raise TimeoutError("External TTS Windows job did not stop within its deadline")
        time.sleep(.01)
    process.wait(timeout=1)


class _ClientResources:
    def __init__(self):
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.process = None
        self.directory = None
        self.pending_cleanup = False

    def stop(self, *, close=False):
        with self.lock:
            if close:
                self.closed.set()
            self.pending_cleanup = True
            if self.process is not None:
                # Retain both ownership and private files if termination fails.
                stop_external_client_worker(self.process)
                control = getattr(self.process, "_alexandria_control", None)
                if control is not None:
                    control.close()
                self.process = None
            if self.directory is not None:
                self.directory.cleanup()
                self.directory = None
            self.pending_cleanup = False


def _close_resources(resources):
    resources.stop(close=True)


class ExternalTTSClient:
    """One owned endpoint slot; generic calls cache SDKs, compatible calls refresh."""

    def __init__(self, url, timeout=300, *, environment=None):
        self.url = validate_external_tts_url(url)
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or (isinstance(timeout, float) and not math.isfinite(timeout))
                or timeout <= 0 or timeout > MAX_EXTERNAL_TIMEOUT_SECONDS):
            raise ValueError("External TTS timeout must be a positive finite number.")
        self.timeout = timeout
        self._environment = environment
        self._call_lock = threading.Lock()
        self._resources = _ClientResources()
        self._finalizer = weakref.finalize(self, _close_resources, self._resources)

    def _start(self):
        resources = self._resources
        with resources.lock:
            if resources.closed.is_set():
                raise RuntimeError("External TTS client is closed")
            if resources.pending_cleanup:
                resources.stop()  # Do not queue more work behind an unreaped SDK.
            if resources.process is not None:
                return
            resources.directory = tempfile.TemporaryDirectory(prefix="external-tts-client-")
            command = [sys.executable, str(Path(__file__).resolve()), resources.directory.name]
            environment = dict(os.environ if self._environment is None else self._environment)
            environment['HF_HUB_DISABLE_TELEMETRY'] = '1'
            try:
                resources.process = start_owned_subprocess(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, env=environment,
                    start_new_session=(os.name == "posix"),
                    creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0),
                    termination_grace=1)
            except BaseException:
                resources.stop()
                raise

    def predict(self, *args, **kwargs):
        response, directory = self._dispatch("predict", args, kwargs, retire_worker=False)
        return self._prediction_from_response(response, directory)

    def get_capabilities(self):
        try:
            response, _directory = self._dispatch("capabilities", (), {}, retire_worker=True)
        except BaseException:
            _save_clone_delivery_observation(self.url, None)
            raise
        _save_clone_delivery_observation(self.url, _get_clone_delivery_observation(response))
        return response['capabilities']

    def get_design_capability(self):
        """The design row that gates a preview, read from the server schema alone."""
        response, _directory = self._dispatch("design_capability", (), {}, retire_worker=True)
        return response['design']

    def predict_compatible(self, *args, **kwargs):
        response, directory = self._dispatch("compatible_predict", args, kwargs, retire_worker=True)
        if "clone_delivery" in response:
            # The schema this clone call was built from is the newest check.
            _save_clone_delivery_observation(self.url, _get_clone_delivery_observation(response))
        return self._prediction_from_response(response, directory)

    def predict_design(self, description, sample_text, language=None, language_hint=None, seed=-1, instruct=None, model_size=None):
        """Call the server's voice-design endpoint; return (prediction, effective language).

        The worker resolves the language against the schema it dispatches
        with (external_tts_capabilities.build_design_preview_call) and returns
        the language it submitted. `language` is an explicit choice;
        `language_hint` is sent only if that schema accepts it.
        """
        kwargs = external_tts_capabilities.design_preview_kwargs(
            description, sample_text, seed=seed, instruct=instruct, model_size=model_size)
        kwargs["language"] = language or None
        kwargs["language_hint"] = language_hint or None
        response, directory = self._dispatch("design_predict", (), kwargs, retire_worker=True)
        prediction = self._prediction_from_response(response, directory)
        refusal = response.get("design_language_error")
        effective = response.get("language")
        if response.get("design_language_too_long") is True:
            prediction.close()
            raise external_tts_capabilities.DesignLanguageSizeError(
                "External TTS design language is too long for the worker response.")
        if refusal is not None:
            prediction.close()
            if (not isinstance(refusal, dict) or not isinstance(refusal.get("declared"), bool)
                    or not isinstance(refusal.get("truncated"), bool)
                    or not (refusal.get("language") is None or isinstance(refusal.get("language"), str))
                    or not isinstance(refusal.get("choices"), list)
                    or not all(isinstance(choice, str) for choice in refusal["choices"])):
                raise ValueError("External TTS worker returned an invalid language refusal")
            raise external_tts_capabilities.DesignLanguageError(
                "External TTS design endpoint cannot take the preview language.",
                language=refusal["language"], choices=refusal["choices"], declared=refusal["declared"],
                truncated=refusal["truncated"])
        if not (effective is None or isinstance(effective, str)):
            prediction.close()
            raise ValueError("External TTS worker returned an invalid design language")
        return prediction, effective

    def _prediction_from_response(self, response, directory):
        path = str(directory / "audio.wav") if response.get("audio") else None
        return ExternalPrediction(path, directory, response.get('_output_owner'))

    def _dispatch(self, operation, args, kwargs, retire_worker):
        control = _REQUEST_CONTROL.get()
        deadline, cancelled = (control if control is not None
                               else (time.monotonic() + self.timeout, threading.Event()))
        while not self._call_lock.acquire(timeout=.02):
            self._check_active(deadline, cancelled)
        try:
            self._check_active(deadline, cancelled)
            request_url = validate_external_tts_url(self.url)
            request_id = uuid.uuid4().hex
            request = {"version": PROTOCOL_VERSION, "id": request_id, "url": request_url, "operation": operation, "args": args, "kwargs": kwargs}
            if external_tts_capabilities.get_protocol_document_bytes(request) > MAX_REQUEST_BYTES:
                raise ValueError("External TTS request exceeds its byte limit")
            if retire_worker:
                self._resources.stop()
            self._start()
            resources = self._resources
            try:
                with resources.lock:
                    self._check_active(deadline, cancelled)
                    if resources.directory is None or resources.process is None:
                        raise RuntimeError("External TTS worker failed to start")
                    root = Path(resources.directory.name)
                    process = resources.process
                    directory = root / ("request-" + request_id)
                    directory.mkdir()
                # SDK termination can fail. Its uploads must then outlive the
                # render's parent-owned clone snapshot, just like the SDK itself.
                request.update(copy_external_inputs({"args": args, "kwargs": kwargs}, directory))
                if external_tts_capabilities.get_protocol_document_bytes(request) > MAX_REQUEST_BYTES:
                    raise ValueError("External TTS request exceeds its byte limit")
                with resources.lock:
                    self._check_active(deadline, cancelled)
                    atomic_json_write(request, str(root / "request.json"), allow_nonatomic_fallback=False)
                response_path = directory / "response.json"
                while not response_path.exists():
                    self._check_active(deadline, cancelled)
                    if process.poll() is not None:
                        raise RuntimeError("External TTS worker exited before returning a result")
                    time.sleep(.01)
                response = get_bounded_json(response_path, MAX_RESPONSE_BYTES)
                self._check_active(deadline, cancelled)
                if (not isinstance(response, dict)
                        or type(response.get("version")) is not int
                        or response.get("version") != PROTOCOL_VERSION):
                    raise ValueError("External TTS worker returned an unsupported protocol version")
                if response.get("id") != request_id:
                    raise ValueError("External TTS worker returned a mismatched response")
                if "error" in response:
                    error = TimeoutError if response.get("type") == "TimeoutError" else RuntimeError
                    raise error(response["error"] or response.get("type") or "External TTS provider failed")
                if operation == "capabilities":
                    if not isinstance(response.get("capabilities"), dict):
                        raise ValueError("External TTS worker returned an incomplete capability report")
                    resources.stop()
                elif operation == "design_capability":
                    if not isinstance(response.get("design"), dict):
                        raise ValueError("External TTS worker returned an incomplete design capability")
                    resources.stop()
                elif "audio" not in response or response["audio"] not in (None, "audio.wav"):
                    raise ValueError("External TTS worker returned an invalid audio response")
                else:
                    owner = tempfile.TemporaryDirectory(prefix='external_prediction_')
                    try:
                        output_directory = Path(owner.name)
                        if response['audio']:
                            shutil.move(str(directory / 'audio.wav'), str(output_directory / 'audio.wav'))
                        shutil.rmtree(directory)
                        if operation in ('compatible_predict', 'design_predict'):
                            resources.stop()
                    except BaseException:
                        owner.cleanup()
                        raise
                    directory = output_directory
                    response['_output_owner'] = owner
                return response, directory
            except BaseException:
                resources.stop()
                raise
        finally:
            self._call_lock.release()

    def _check_active(self, deadline, cancelled):
        if self._resources.closed.is_set():
            raise RuntimeError("External TTS client is closed")
        if cancelled.is_set() or time.monotonic() >= deadline:
            raise TimeoutError("External TTS request reached its submission deadline or was cancelled")

    def close(self):
        self._resources.stop(close=True)
        self._finalizer.detach()


_REFUSAL_TEXT_CHARS = 80
_REFUSAL_CHOICES = 21
_REFUSAL_BYTES = 8 * 1024


def _get_design_language_refusal(error):
    """A bounded description of a design language refusal for the worker response.

    `truncated` marks a choices list shorter than the server's, so the
    display can say it is partial however few choices fit.
    """
    def text(value):
        return None if value is None else str(value)[:_REFUSAL_TEXT_CHARS]
    declared_choices = list(error.choices)
    refusal = {"language": text(error.language), "declared": bool(error.declared), "truncated": False,
               "choices": [text(choice) for choice in declared_choices[:_REFUSAL_CHOICES]]}
    while refusal["choices"] and external_tts_capabilities.get_protocol_document_bytes(refusal) > _REFUSAL_BYTES:
        refusal["choices"].pop()
    refusal["truncated"] = len(refusal["choices"]) < len(declared_choices)
    return refusal


def _get_prediction_audio_path(result):
    """Extract a local file path string from a Gradio client.predict result."""
    if isinstance(result, str):
        source = result
    elif isinstance(result, (tuple, list)):
        if not result:
            raise ValueError("External TTS provider returned an empty result.")
        # Qwen3-TTS servers answer (None, "Error: ...") when a render fails: no audio, not a bad path.
        source = "" if result[0] is None else result[0]
    else:
        raise ValueError("External TTS provider returned a malformed result.")
    if not isinstance(source, str):
        raise ValueError("External TTS provider returned a non-string audio path.")
    if "\x00" in source:
        raise ValueError("External TTS provider returned an invalid audio path.")
    return source


def run_client_worker(directory):
    """Only the owned worker imports/constructs the SDK and its thread pools."""
    root = Path(directory)
    client = None
    while True:
        request_path = root / "request.json"
        if not request_path.exists():
            time.sleep(.01)
            continue
        request = get_bounded_json(request_path, MAX_REQUEST_BYTES)
        request_path.unlink()
        if (not isinstance(request, dict)
                or type(request.get("version")) is not int
                or request.get("version") != PROTOCOL_VERSION):
            raise ValueError("Unsupported external TTS protocol version")
        request_id = request.get("id")
        if (not isinstance(request_id, str) or len(request_id) != 32
                or any(ch not in "0123456789abcdef" for ch in request_id)):
            raise ValueError("Invalid external TTS request ID")
        workspace = root / ("request-" + request_id)
        if not workspace.is_dir() or workspace.is_symlink():
            raise ValueError("Invalid external TTS request workspace")
        response = {"version": PROTOCOL_VERSION, "id": request_id}
        operation = request.get("operation") or "predict"
        if not isinstance(request.get("url"), str):
            request["url"] = ""
        try:
            if operation not in ('predict', 'capabilities', 'design_capability', 'compatible_predict', 'design_predict'):
                raise ValueError("Unsupported external TTS worker operation")
            request["url"] = validate_external_tts_url(request["url"])
            if client is None:
                from gradio_client import Client
                client = Client(request["url"])
            if operation == 'capabilities':
                metadata = client.view_api(return_format="dict", print_info=False)
                response['capabilities'] = external_tts_capabilities.build_capability_report(request['url'], metadata)
                try:
                    response['clone_delivery'] = external_tts_capabilities.get_clone_delivery_fields(request['url'], metadata)
                except ValueError:
                    pass  # The report already says why; the record stays unchecked.
            elif operation == 'design_capability':
                metadata = client.view_api(return_format="dict", print_info=False)
                response['design'] = external_tts_capabilities.build_design_dispatch_report(request['url'], metadata)
            else:
                call_args, call_kwargs = tuple(request['args']), dict(request['kwargs'])
                refusal = None
                language_too_long = False
                if operation == 'compatible_predict':
                    metadata = client.view_api(return_format="dict", print_info=False)
                    clone_call = call_kwargs.get('api_name') in external_tts_capabilities.ENDPOINT_ALIASES['clone']
                    call_args, call_kwargs = external_tts_capabilities.build_compatible_call(request['url'], metadata, call_args, call_kwargs)
                    if clone_call:
                        response['clone_delivery'] = external_tts_capabilities.get_clone_delivery_fields(request['url'], metadata)
                elif operation == 'design_predict':
                    # The schema read here is the one that dispatches, so it
                    # alone decides the language and the recorded value.
                    language = call_kwargs.pop('language', None)
                    language_hint = call_kwargs.pop('language_hint', None)
                    metadata = client.view_api(return_format="dict", print_info=False)
                    try:
                        call_args, call_kwargs, response['language'] = external_tts_capabilities.build_design_preview_call(
                            request['url'], metadata, call_kwargs, language=language, language_hint=language_hint)
                    except external_tts_capabilities.DesignLanguageError as error:
                        refusal = _get_design_language_refusal(error)
                    else:
                        # The recorded language must fit the success response this
                        # worker would write, so check before any prediction.
                        success = {"audio": "audio.wav", "language": response['language']}
                        if external_tts_capabilities.get_protocol_response_bytes(success) > MAX_RESPONSE_BYTES:
                            del response['language']
                            language_too_long = True
                if language_too_long:
                    response.update(audio=None, design_language_too_long=True)
                elif refusal is not None:
                    # Refused before any prediction; the client raises it as a keyed error.
                    response.update(audio=None, design_language_error=refusal)
                else:
                    result = client.predict(*call_args, **call_kwargs)
                    source = _get_prediction_audio_path(result)
                    if source:
                        try:
                            _copy_regular_file(source, workspace / "audio.wav")
                        except OSError as error:
                            if error.errno in (errno.ENOENT, errno.ENAMETOOLONG):
                                response["audio"] = None
                            else:
                                raise
                        else:
                            response["audio"] = "audio.wav"
                    else:
                        response["audio"] = None
        except Exception as error:
            if operation == 'capabilities':
                response['capabilities'] = external_tts_capabilities.make_unknown_capability_report(request['url'], external_tts_capabilities.UNAVAILABLE_ERROR)
            else:
                response.update(error=redact_text(str(error)), type=type(error).__name__)
        if 'clone_delivery' in response and external_tts_capabilities.get_protocol_document_bytes(response) > MAX_RESPONSE_BYTES:
            del response['clone_delivery']  # Never at the cost of the report; the record stays unchecked.
        if operation == 'capabilities' and external_tts_capabilities.get_protocol_document_bytes(response) > MAX_RESPONSE_BYTES:
            response['capabilities'] = external_tts_capabilities.make_unknown_capability_report(request['url'], external_tts_capabilities.MALFORMED_ERROR)
        atomic_json_write(response, str(workspace / "response.json"), allow_nonatomic_fallback=False)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Expected a private external TTS worker directory")
    run_client_worker(sys.argv[1])

import errno
import os
import json
import shutil
import time
import tempfile
import contextlib
import re
import sys
import logging
import hashlib
import hmac
import base64
import uuid
import unicodedata
from functools import lru_cache

from json_depth import JSONDepthError, STATE_MAX_JSON_DEPTH, check_json_depth, loads_bounded

logger = logging.getLogger(__name__)


def _get_stat_file_identity(snapshot):
    fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    return tuple(getattr(snapshot, field) for field in fields)


@lru_cache(maxsize=1)
def _get_windows_file_cache_api():
    import ctypes
    from windows_export_staging_directory import _api, _FileInformation

    class FileBasicInformation(ctypes.Structure):
        _fields_ = [('created', ctypes.c_int64), ('accessed', ctypes.c_int64),
                    ('written', ctypes.c_int64), ('changed', ctypes.c_int64),
                    ('attributes', ctypes.c_uint32)]

    api = _api()
    api.GetFileInformationByHandleEx.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                ctypes.c_void_p, ctypes.c_uint32]
    api.GetFileInformationByHandleEx.restype = ctypes.c_int
    return api, FileBasicInformation, _FileInformation


def _get_windows_file_cache_token(path, descriptor):
    assert sys.platform == 'win32'
    import ctypes
    import msvcrt

    api, basic_type, information_type = _get_windows_file_cache_api()
    owned = descriptor is None
    handle = (api.CreateFileW(os.fsdecode(path), 0x80, 7, None, 3, 0, None)
              if owned else msvcrt.get_osfhandle(descriptor))
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        basic, information = basic_type(), information_type()
        if not api.GetFileInformationByHandleEx(handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not api.GetFileInformationByHandle(handle, ctypes.byref(information)):
            raise ctypes.WinError(ctypes.get_last_error())
        return (information.volume, (information.index_high << 32) | information.index_low,
                (information.size_high << 32) | information.size_low, basic.written, basic.changed)
    finally:
        if owned and not api.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())


def get_file_cache_token(path, *, descriptor=None):
    """Return a cheap change identity, or None to require a content snapshot.

    POSIX ctime is a change time. Windows requires FileBasicInfo.ChangeTime,
    not os.stat's creation time; failed native queries never authorize a hit.
    """
    if sys.platform == 'win32':
        try:
            return _get_windows_file_cache_token(path, descriptor)
        except (OSError, AttributeError):
            return None
    return _get_stat_file_identity(os.stat(path) if descriptor is None else os.fstat(descriptor))


def is_file_cache_token_trusted(token, captured_at_ns):
    """Allow metadata-only hits only after a capture outside the racy window.

    Windows FILETIME and Python's wall clock share the system-time source;
    convert its 100 ns ticks since 1601 to Unix nanoseconds before comparing.
    A two-second margin covers coarse/lazy timestamps on both platforms.
    """
    if token is None or captured_at_ns is None:
        return False
    changed_at_ns = ((token[4] - 116444736000000000) * 100
                     if sys.platform == 'win32' else token[4])
    return (changed_at_ns > 0 and captured_at_ns - changed_at_ns > 2_000_000_000
            and time.time_ns() >= captured_at_ns)


def read_file_snapshot(path, *, opener=None):
    """Capture bytes and (stat identity, SHA-256, cheap token, capture time).

    Hash and parsing consumers use the same bytes. Reads use 64 KiB blocks;
    O(file size) snapshot memory is temporary and is never stored in caches.
    Capture-start wall time makes long reads conservative for racy-clean checks.
    """
    captured_at_ns = time.time_ns()
    before = os.stat(path)
    version = _get_stat_file_identity(before)
    token = get_file_cache_token(path)
    digest = hashlib.sha256()
    blocks = []
    with (opener or open)(path, 'rb') as source:
        opened = os.fstat(source.fileno())
        for block in iter(lambda: source.read(64 * 1024), b''):
            digest.update(block)
            blocks.append(block)
        after = os.fstat(source.fileno())
        descriptor_token = get_file_cache_token(path, descriptor=source.fileno())
    current = os.stat(path)
    current_token = get_file_cache_token(path)
    payload = b''.join(blocks)
    if (len(payload) != before.st_size or
            any(_get_stat_file_identity(snapshot) != version for snapshot in (opened, after, current)) or
            token is not None and (descriptor_token != token or current_token != token)):
        raise OSError(errno.EAGAIN, 'File changed while capturing snapshot', os.fspath(path))
    return payload, (version, digest.digest(), token, captured_at_ns)


def get_unsafe_text_controls(text):
    """Return controls, surrogates and explicit bidi overrides as code points.

    Ordinary whitespace and multilingual joiners/marks remain valid text.
    """
    return sorted({f"U+{ord(char):04X}" for char in text
                   if (unicodedata.category(char) in {"Cc", "Cs"}
                       or char in "\u202d\u202e")
                   and char not in "\n\r\t"})


def is_nonverbal_text(text):
    """Return whether text contains no speakable letter or number."""
    return not any(char.isalnum() for char in str(text or ""))


def get_unique_id(prefix: str) -> str:
    """Return a readable, collision-resistant identifier for a saved artifact."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def get_runtime_data_dir(root_dir: str) -> str:
    """Return the single mutable-data root for this application instance.

    The root is captured in one admitted spelling so later paths and workers
    do not resolve an ancestor alias again; a spelling the trust policy
    refuses is left as written for book-root admission to report rather than
    silently following it.
    """
    from direct_path_admission import get_direct_spelling
    configured = os.environ.get("ALEXANDRIA_DATA_DIR", "").strip()
    return get_direct_spelling(configured or root_dir)


def get_app_storage_path(data_dir: str, root_dir: str, app_dir: str, name: str) -> str:
    """Keep legacy app-local storage while isolating configured runtimes.

    A captured data root spells the repo root differently when an admitted
    ancestor alias is involved, so equality is decided on normalized paths and
    the legacy location keeps its canonical spelling.
    """
    normalize = os.path.abspath if os.name == 'nt' else os.path.realpath
    if normalize(data_dir) == normalize(root_dir):
        return os.path.join(normalize(app_dir), name)
    return os.path.join(data_dir, name)


def get_app_config_path(data_dir: str, root_dir: str, app_dir: str) -> str:
    """Keep legacy local config placement while isolating configured runtimes."""
    return get_app_storage_path(data_dir, root_dir, app_dir, "config.json")


# --- GPU stats (rocm-smi) ---
# Canonical implementation lives in gpu_stats.py at the repo root, shared
# with the standalone alexandria_*.py scripts which can't import from
# inside this package. Re-exported here so existing `from utils import
# run_rocm_smi_json` call sites in app/ keep working unchanged.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpu_stats import run_rocm_smi_json, system_has_gpu, is_oom_failure, rocm_smi_utilization  # noqa: F401


# --- Path containment ---

def is_path_inside(path: str, base_dir: str) -> bool:
    """True if the realpath of `path` is base_dir itself or somewhere under it.

    Canonical realpath-containment check, shared by every caller that needs
    to confirm a path doesn't escape (or doesn't merely resolve inside) a
    given directory - app.py's traversal/denylist guards and train_lora.py's
    dataset-path guards previously each carried their own copy of this same
    comparison.
    """
    base = os.path.realpath(base_dir)
    target = os.path.realpath(path)
    return target == base or target.startswith(base if base.endswith(os.sep) else base + os.sep)


# --- Balanced-bracket text extraction ---

# Characters examined by the fallback brace scan plus characters handed to
# json.loads before extract_json_object gives up on a reply. A normal reply
# stays far below this; the budget only refuses pathological brace storms
# whose repeated full-length rescans would already cost a second or more
# (measured at roughly 1.5e7 characters/second of Python scan). It is a work
# bound rather than a candidate cap, so a real object behind thousands of
# stray braced spans is still found while the total work stays below it.
#
# The ceiling for an object embedded in free-form prose follows from that: the
# failed whole-text json.loads, one scan and one parse cost about 3x the
# object's length, so the largest embedded object that survives is roughly
# 6.67 MB (EXTRACT_JSON_OBJECT_WORK_BUDGET / 3). A clean top-level object is
# parsed before any of this and is not subject to the budget.
EXTRACT_JSON_OBJECT_WORK_BUDGET = 20_000_000


def extract_balanced(text, open_char, close_char, search_from=0):
    """Find the first `open_char ... close_char`-balanced span in `text`
    starting the search at or after `search_from`, tracking string-escaping
    so a quoted brace/bracket doesn't desync the depth count. Returns the
    matched substring, or None if `open_char` never appears (at or after
    `search_from`) or never balances back to depth 0.

    Shared by clean_json_string ([...]) and extract_json_object ({...}) -
    both need the same escape-aware bracket-matching, just for a different
    delimiter pair.

    `search_from` lets a caller retry past a span that turned out not to be
    the real value (see extract_json_object) - it does NOT mean "assume
    we're inside a string at this position"; in_string tracking still always
    starts fresh at `open_char`'s position, same as before, since a caller
    only ever retries from a point known to be outside any string (right
    after a previous open_char that was itself found outside a string).

    A backslash only escapes the next character while inside a string
    (real JSON has no escape meaning outside one) - this is stricter than
    clean_json_string's original bracket-loop, which treated any backslash
    as an escape everywhere. That's intentional: it matches actual JSON
    semantics, so a stray unescaped backslash in malformed LLM output
    outside a string no longer causes a real closing bracket to be missed.
    """
    start = text.find(open_char, search_from)
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False

    for i in range(start, len(text)):
        ch = text[i]

        if escape_next:
            escape_next = False
            continue

        if ch == '\\':
            if in_string:
                escape_next = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_json_object(text):
    """Extract the first JSON object from text using robust parsing.

    Tries standard json.loads first, then falls back to escape-aware
    brace-matching (extract_balanced) for free-form LLM output that wraps
    the object in other text.

    The first '{' in the text isn't necessarily the real object's start -
    free-form LLM prose can contain an earlier, incidental balanced
    brace-pair (e.g. "I'll use {category} mapping: {...}") that bracket-
    matches cleanly but isn't JSON. If a candidate span fails to parse,
    retry from just past that span's opening brace instead of giving up,
    so a real object later in the text still gets found.

    The retries are bounded by EXTRACT_JSON_OBJECT_WORK_BUDGET characters of
    scanning and parsing, so a reply of stray braces can no longer cost
    quadratic time. A RecursionError anywhere refuses the reply (None): a
    depth-over-limit document is not a usable object, and rescanning for a
    deeper candidate would only return a truncated inner object.
    """
    return _extract_json_object_with_work(
        text, EXTRACT_JSON_OBJECT_WORK_BUDGET)[0]


def _extract_json_object_with_work(text, work_budget):
    """extract_json_object with an explicit budget; returns (result, work)."""
    if not text:
        return None, 0

    try:
        check_json_depth(text, STATE_MAX_JSON_DEPTH)
    except JSONDepthError:
        # json.loads reads a whole-reply array as "no object", and a truncated
        # deep JSON object must not hand back an inner object. Stray opening
        # brackets or braces in prose never balance as a JSON document and stay
        # recoverable.
        body = text.strip()
        if body.startswith('['):
            array = extract_balanced(body, '[', ']')
            if array == body:
                return None, 2 * len(text)
            if array is not None:
                # Trailing prose must not expose a deep array's inner objects.
                # Check the array alone in case only the prose exceeded the limit.
                try:
                    check_json_depth(array, STATE_MAX_JSON_DEPTH)
                except JSONDepthError:
                    return None, 2 * len(text) + len(array)
        if body.startswith('{') and body[1:].lstrip()[:1] == '"':
            balanced = extract_balanced(body, '{', '}', search_from=0)
            if balanced is None or balanced == body:
                return None, 2 * len(text)
    else:
        try:
            parsed = json.loads(text)
            return (parsed if isinstance(parsed, dict) else None), len(text)
        except RecursionError:
            return None, len(text)
        except json.JSONDecodeError:
            pass

    # work starts at the characters the failed full-text json.loads examined.
    work = len(text)

    # extract_balanced scans to the end of the text when an opening brace never
    # balances, so retrying from every "{" costs O(n) each. Once past the last
    # closing brace no later candidate can balance either, so one rfind skips
    # that whole shape without spending work budget on it. The budget, not the
    # rfind, is what bounds the remaining quadratic rescans.
    last_close = text.rfind('}')
    search_from = 0
    while True:
        start = text.find('{', search_from)
        if start == -1 or start > last_close:
            return None, work
        span = extract_balanced(text, '{', '}', search_from=start)
        if span is None:
            # The scan ran from this "{" to the end without balancing.
            work += len(text) - start
            if work > work_budget:
                return None, work
            search_from = start + 1
            continue
        # One scan and one json.loads, charged together before the parse.
        work += 2 * len(span)
        if work > work_budget:
            return None, work
        try:
            return loads_bounded(span, max_depth=STATE_MAX_JSON_DEPTH), work
        except RecursionError:
            return None, work
        except json.JSONDecodeError:
            search_from = start + 1


def warn_unparseable_llm_json(what: str, raw: str, fallback_action: str) -> None:
    """Print a consistent warning when extract_json_object found no JSON
    object in an LLM response, for CLI scripts (find_nicknames.py,
    review_script.py) whose convention is print() rather than logging."""
    print(f"  Warning: could not parse a JSON object from the LLM's {what} "
          f"response ({len(raw)} chars); {fallback_action}.")


# --- Filename Sanitization ---

def is_windows_reserved_device_name(filename: str) -> bool:
    """Return whether a filename component names a reserved Windows device."""
    device_name = filename.split(".", 1)[0].split(":", 1)[0].rstrip(" ").upper()
    return re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]",
                        device_name) is not None


def secure_filename(filename: str) -> str:
    """Sanitize a filename to prevent path-traversal attacks.

    Removes path separators and null bytes, keeps only safe characters,
    and caps length well under the ~255-byte filesystem component limit
    (leaving room for a caller-appended suffix, e.g. "sample_001.wav").
    Two different inputs that only differ after the cap get a short hash
    of the full original appended, so truncation can't make them collide
    on the same output.
    """
    if not filename:
        return ""
    original = filename
    for sep in ("/", "\\", "\0"):
        filename = filename.replace(sep, "_")
    filename = filename.lstrip(". ")
    filename = re.sub(r"[^\w\-. ]", "_", filename)
    filename = filename.rstrip(". ")
    if is_windows_reserved_device_name(filename):
        filename = "_" + filename
    encoded = filename.encode("utf-8")
    if len(encoded) > 150:
        suffix = hashlib.sha1(
            original.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
        filename = encoded[:150 - len(suffix) - 1].decode("utf-8", errors="ignore") + "_" + suffix
    if not filename:
        return ""
    return filename


# --- Atomic JSON write (write-to-temp + rename) ---

def safe_load_json(path, default=None, *, content=None, record_diagnostics=True,
                   raise_on_recursion=False, max_depth=STATE_MAX_JSON_DEPTH):
    """Load JSON from `path`, returning `default` if missing, empty, or corrupted.

    Optional binary `content` is an already validated snapshot, parsed without
    reopening the path. If `default` is a dict/list, a value of a different
    type (e.g. a config.json truncated to "null" or "[]") is also treated as
    corrupted. Most callers pass a dict/list default and call .get()/iterate
    on the result immediately with no type check of their own - without this,
    a type mismatch surfaces as an uncaught AttributeError/TypeError deep in
    the caller instead of the same graceful fallback every other corruption
    case already gets. Callers that want the raw value regardless of type
    (e.g. to distinguish a missing file from a non-dict one themselves) should
    pass default=None, which skips this check entirely.

    Set raise_on_recursion when excessive nesting must stop the operation
    even if other malformed JSON can use the default.
    """
    if content is None and not os.path.exists(path):
        return default
    try:
        if content is None:
            with open(path, "rb") as f:
                content = f.read()
        check_json_depth(content, max_depth)
        data = json.loads(content.decode('utf-8'))
    except (OSError, json.JSONDecodeError, ValueError, RecursionError) as e:
        if raise_on_recursion and isinstance(e, RecursionError):
            raise
        logger.warning('Corrupted/unreadable JSON; using default (%s)', type(e).__name__)
        if record_diagnostics:
            from review_startup import record_failure
            record_failure('json_load_failed', e, task='storage', resource=path, level=logging.WARNING)
        return default
    if default is not None and not isinstance(data, type(default)):
        logger.warning('Unexpected JSON shape (expected %s, got %s); using default',
                       type(default).__name__, type(data).__name__)
        if record_diagnostics:
            from review_startup import record_failure
            record_failure('json_shape_invalid', task='storage', resource=path, level=logging.WARNING,
                           expected_type=type(default).__name__, actual_type=type(data).__name__)
        return default
    return data


def _fsync_copied_file(path):
    """Flush a file published by copy, then (best-effort) its directory entry.

    O_RDWR because Windows refuses fsync on a read-only descriptor; it opens
    without truncating. The file fsync raises on failure; the directory fsync
    is best-effort, as on the os.replace path.
    """
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        dir_fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except (OSError, AttributeError):
        pass


def is_same_review_file(first, second):
    """Whether two path spellings name one existing physical file.

    Lexical abspath is deliberately not trusted: a symlinked parent followed by
    ``..`` can collapse to the same spelling while naming different inodes.
    """
    if first is None or second is None:
        return False
    try:
        return os.path.samefile(first, second)
    except (OSError, ValueError):
        return False


def atomic_json_write(data, target_path, max_retries=5, *, sort_keys=False, trailing_newline=False,
                      newline=None, allow_nonatomic_fallback=True, return_written_bytes=False,
                      encoder=None, before_replace=None):
    """Atomically write JSON data using a temp file and os.replace.

    Includes retry logic with exponential backoff for Windows file locking
    (Access is denied / file in use errors).  On cross-device paths (e.g.
    Linux bind mounts or NAS shares) os.replace raises EXDEV; in that case
    the function falls back to shutil.move (copy + delete) so the write
    succeeds rather than raising an unhandled OSError.
    Set allow_nonatomic_fallback=False when publication must refuse a
    cross-device rename instead of risking partial replacement by copying.
    When the fallback is used it records a `nonatomic_json_fallback` storage
    diagnostic (at most once a minute per file) BEFORE copying, logs a warning,
    and fsyncs the copied file before returning: the copy is not atomic, so a
    crash during it can leave a truncated destination that a later
    safe_load_json sees as a default value.
    newline is passed to the text stream: None (the default) keeps each
    platform's native line ending; newline="\\n" writes the LF bytes a
    byte-pinned artifact was committed with regardless of platform.
    return_written_bytes captures the actual staged bytes before publication,
    so callers can bind the write without rereading a mutable destination.
    encoder optionally selects a JSONEncoder without changing atomic publication.
    before_replace, when supplied, is called at the start of every replacement
    attempt (including retries) so a caller can revalidate evidence that may
    have changed while the staged bytes were being written.
    """
    if not isinstance(max_retries, int) or max_retries < 1:
        raise ValueError("max_retries must be a positive integer")
    if newline is not None and (not isinstance(newline, str)
                                or newline not in ("", "\n", "\r", "\r\n")):
        raise ValueError("newline must be None or a valid text-stream line ending")
    directory = os.path.dirname(target_path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=directory)
    written_bytes = None
    try:
        with os.fdopen(fd, "w+" if return_written_bytes else "w", encoding="utf-8", newline=newline) as f:
            # dump() makes one write for each value. dumps() gives the same text in one.
            f.write(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=sort_keys, cls=encoder))
            if trailing_newline:
                f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            if return_written_bytes:
                f.seek(0)
                written_bytes = f.buffer.read()

        for attempt in range(max_retries):
            if before_replace is not None:
                before_replace()
            try:
                os.replace(tmp_path, target_path)
                # Also fsync the directory so the rename itself is durable across
                # power loss (POSIX) — the file fsync above doesn't cover the
                # directory entry. Best-effort; unsupported/needless on Windows.
                try:
                    dir_fd = os.open(os.path.dirname(target_path) or ".", os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except (OSError, AttributeError):
                    pass
                return written_bytes
            except OSError as e:
                if e.errno == errno.EXDEV:
                    if not allow_nonatomic_fallback:
                        raise
                    # Cross-device rename is not supported by the kernel, so
                    # os.replace can't be used across filesystems - fall
                    # back to copy+delete, which is not atomic but avoids a
                    # hard failure. Refuse if target_path is already a
                    # symlink: unlike os.replace (which atomically retargets
                    # the symlink itself), shutil.move's copy step follows a
                    # symlink and writes through to whatever it points at -
                    # not a complete guarantee against a same-instant TOCTOU
                    # swap, but a real mitigation against a symlink already
                    # sitting there.
                    if os.path.islink(target_path):
                        raise OSError(
                            f"Refusing cross-device fallback write through a symlink at {target_path}"
                        ) from e
                    # The fallback is safe against a pre-existing symlink but is
                    # NOT atomic: a crash/OOM during shutil.move's copy can leave
                    # a truncated destination while this call has not returned.
                    # Record that publication lost atomicity — callers that
                    # reread the file would otherwise see safe_load_json fall
                    # back to a believable empty/default state with no trace.
                    logger.warning(
                        'Non-atomic JSON fallback: cross-device rename for %s; '
                        'publishing by copy (a crash during the copy may truncate it)',
                        target_path)
                    # `operation` is on the trace's field allow-list; any other
                    # keyword is dropped silently and never reaches the log.
                    # Rate-limited per file: on a mount where every write lands
                    # here, an unthrottled record per write fills the 256 KB
                    # diagnostics log and rotates real failures out of it.
                    from review_startup import record_failure
                    record_failure('nonatomic_json_fallback', e, task='storage',
                                   resource=target_path, level=logging.WARNING,
                                   operation='copy_fallback', rate_limit_seconds=60)
                    try:
                        shutil.move(tmp_path, target_path)
                    except OSError as move_err:
                        # Let the same retry/backoff check below apply to a
                        # transient failure during the fallback copy too
                        # (e.g. destination momentarily locked) - tmp_path
                        # is untouched unless copy_function fully succeeded,
                        # so retrying shutil.move again is safe.
                        e = move_err
                    else:
                        # shutil.move's copy does not fsync. Returning success
                        # with the bytes still in the page cache let a power
                        # loss AFTER this call leave an empty or truncated
                        # file. Flush it before reporting success; a failure
                        # here propagates, because the write is not durable.
                        _fsync_copied_file(target_path)
                        return written_bytes
                # ERROR_ACCESS_DENIED (5) / ERROR_SHARING_VIOLATION (32) are raw
                # Windows error codes, which only ever show up on e.winerror -
                # e.errno holds the CRT's translated POSIX-equivalent (EACCES=13
                # for both), so checking e.errno here would never match. The
                # string checks below already catch this in practice, but
                # checking winerror directly doesn't depend on the exception's
                # message text staying in this exact wording.
                if attempt < max_retries - 1 and (
                    getattr(e, "winerror", None) in (5, 32)
                    or "Access is denied" in str(e)
                    or "being used by another process" in str(e)
                    or "The process cannot access the file" in str(e)
                ):
                    delay = 0.05 * (2 ** attempt)
                    time.sleep(delay)
                    continue
                raise
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def atomic_json_write_pair(first_data, first_path, second_data, second_path):
    """Replace two JSON files while the caller holds both read/write locks.

    Roll back replaced targets on failure. Keep a failed restoration's owned
    backup for recovery instead of deleting the last copy of the old data.
    """
    if os.path.normcase(os.path.realpath(first_path)) == os.path.normcase(os.path.realpath(second_path)):
        raise ValueError("Paired JSON targets must be distinct")
    staged, backups, replaced = [], [], []
    retained = set()
    try:
        for data, path in ((first_data, first_path), (second_data, second_path)):
            directory = os.path.dirname(os.path.abspath(path))
            os.makedirs(directory, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".pair-", suffix=".json", dir=directory)
            staged.append(tmp)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(data, indent=2, ensure_ascii=False))
                handle.flush()
                os.fsync(handle.fileno())
            existed = os.path.exists(path)
            backup = None
            if existed:
                fd, backup = tempfile.mkstemp(prefix=".pair-backup-", suffix=".json", dir=directory)
                os.close(fd)
            backups.append((path, backup, existed))
            if backup is not None:
                shutil.copy2(path, backup)
        for index, (path, _backup, _existed) in enumerate(backups):
            os.replace(staged[index], path)
            staged[index] = None
            replaced.append(index)
    except BaseException as error:
        failures = []
        for index in reversed(replaced):
            path, backup, existed = backups[index]
            try:
                if existed:
                    os.replace(backup, path)
                else:
                    os.remove(path)
            except OSError as rollback_error:
                if backup is not None:
                    retained.add(backup)
                failures.append(f"{path}: {rollback_error}; recovery backup: {backup}")
        if failures:
            raise RuntimeError("Paired JSON rollback failed: " + "; ".join(failures)) from error
        raise
    finally:
        for tmp in staged:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
        for _path, backup, _existed in backups:
            if backup and backup not in retained and os.path.exists(backup):
                os.remove(backup)


def get_timestamped_backup_path(path):
    """Return a collision-resistant sibling name without creating the backup."""
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000_000:09d}"
    return f"{path}.bak-{stamp}"


def backup_file_with_timestamp(path):
    """Copy ``path`` to a collision-resistant timestamped sibling backup."""
    backup = get_timestamped_backup_path(path)
    # A short write must never expose a timestamped backup with partial bytes.
    with tempfile.TemporaryDirectory(prefix=".backup-", dir=os.path.dirname(backup) or ".") as stage:
        staged = os.path.join(stage, "copy")
        with open(path, "rb") as source, open(staged, "wb") as target:
            shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        shutil.copystat(path, staged)
        os.replace(staged, backup)
    return backup


def open_or_create_file(name, flags, mode=0o600, *, dir_fd=None):
    """Open name, creating it if missing, safely against a concurrent creator.

    macOS fails a descriptor-relative (dir_fd) O_CREAT open with ENOENT while
    another thread or process creates the same new name: measured on an Apple
    M4, one of two racers failed every time, while O_CREAT|O_EXCL never did and
    path-based opens were unaffected (Linux: neither). So create exclusively,
    and open the existing name if that loses. flags must not include O_CREAT,
    O_EXCL or O_TRUNC.
    """
    if flags & (os.O_CREAT | os.O_EXCL | os.O_TRUNC):
        raise ValueError('open_or_create_file decides creation; pass access flags only')
    try:
        return os.open(name, flags | os.O_CREAT | os.O_EXCL, mode, dir_fd=dir_fd)
    except FileExistsError:
        return os.open(name, flags, dir_fd=dir_fd)


@contextlib.contextmanager
def file_lock(target_path, timeout=10, stale_after=120, *, lock_handle=None):
    """Hold a kernel-owned advisory lock for a read-modify-write operation.

    The sibling .lock file remains on disk so every waiter locks the same
    inode. Ownership ends when the descriptor closes, including process death;
    file age never grants permission to enter a live critical section.
    stale_after is retained for caller compatibility, but is no longer used.
    Existing application processes must be restarted when upgrading from the
    old exclusive-create marker protocol; the two protocols cannot coordinate.

    A caller that securely opened the sibling lock file may supply its binary
    lock_handle. That caller owns its lifetime and must open an independent
    descriptor for each admission; sharing/nesting one descriptor is unsupported.
    target_path remains the diagnostic name in this case; no path is reopened.
    """
    lock_path = os.fspath(target_path) + ".lock"
    deadline = time.monotonic() + timeout
    acquired = False
    handle_context = (open(lock_path, "a+b") if lock_handle is None
                      else contextlib.nullcontext(lock_handle))
    with handle_context as handle:
        if os.name == "nt":
            import msvcrt
            # Windows byte-range locks need a byte and always start at offset 0.
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            def acquire():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            def release():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            def acquire():
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            def release():
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        while True:
            try:
                acquire()
                acquired = True
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Could not acquire file lock on {lock_path} within {timeout} seconds."
                    ) from error
                time.sleep(min(0.05, remaining))
        try:
            yield
        finally:
            if acquired:
                release()


# --- Generic speaker de-collision ---

# Common generic character labels that collide across books (a voice assigned to
# "man" in one book would otherwise bleed into "man" in another).
_GENERIC_SPEAKER_WORDS = {
    "man", "woman", "old man", "young woman", "boy", "girl", "child", "person",
    "someone", "stranger", "soldier", "guard", "voice", "villager", "crowd",
    "villagers", "guards", "soldiers", "police", "officer", "doctor", "nurse",
    "waiter", "driver", "maid", "servant", "priest",
}


def is_generic_speaker(name):
    """Return whether name is a book-local generic character label."""
    value = (name or "").strip().lower()
    if value.startswith("the "):
        value = value[4:].strip()
    # Annotation models commonly disambiguate incidental roles as "Man 1" or
    # "Guard #2".  Only accept a numeric suffix on a known generic base so
    # proper names containing digits are not accidentally scoped to one book.
    value = re.sub(r"\s+#?\d+$", "", value).strip()
    return value in _GENERIC_SPEAKER_WORDS


def check_basic_auth(header_value, username, password):
    """Constant-time verify an 'Authorization: Basic <base64>' header value
    against the expected username/password. Returns False on any missing or
    malformed input (wrong scheme, bad base64, no colon)."""
    if not header_value or header_value[:6].lower() != "basic ":
        return False
    try:
        decoded = base64.b64decode(header_value[6:].strip(), validate=True).decode("utf-8")
    except Exception:
        return False
    supplied_user, sep, supplied_pw = decoded.partition(":")
    if not sep:
        return False
    # Evaluate both comparisons before combining so the response time does not
    # reveal which of username/password mismatched.
    user_ok = hmac.compare_digest(supplied_user.encode("utf-8"), username.encode("utf-8"))
    pw_ok = hmac.compare_digest(supplied_pw.encode("utf-8"), password.encode("utf-8"))
    return user_ok and pw_ok


# ── Voice seeding ────────────────────────────────────────────────────────

def character_voice_seed(character):
    """A stable, per-character generation seed derived from the name.

    WHY THIS EXISTS. `generate_lora_voice` ignored the seed field entirely
    until 2026-08-04, so every line of every LoRA voice was an independent
    draw. The user identified it by ear as "multiple narrators" before any
    metric did. Fixing the plumbing made the field WORK; it did not make
    anything SET one, and 70 of 71 characters in the shipped voice_config
    still carried "-1" - meaning a character's voice was still redrawn per
    line, just now on purpose rather than by accident.

    Measured: seeded generation is byte-identical across fresh processes;
    unseeded, one adapter's pitch moves across a 32.4 Hz median band, which is
    larger than the separation between many pairs of distinct voices in the
    pool.

    DERIVED FROM THE NAME rather than allocated, for three reasons: the same
    character sounds the same across regenerations and across books; nothing
    has to be stored or migrated; and two characters cannot collide onto one
    draw the way a single global seed would make everybody collide.

    Returns a positive int; callers store it as a string, matching the
    existing config shape. Seeds are compared as `int(...) >= 0`, so this must
    stay non-negative - -1 is the sentinel meaning "draw randomly".
    """
    import hashlib
    name = str(character or "").strip().casefold()
    if not name:
        return 0
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    # 31 bits: comfortably inside torch.manual_seed's accepted range and
    # never negative, so it cannot be mistaken for the -1 sentinel.
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()

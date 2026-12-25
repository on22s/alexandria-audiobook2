"""Opt-in local translation preview for a saved Script, as a reviewable proposal.

This module is text-only and read-only toward the book: it reads the saved
Script bytes, builds a translation proposal for a bounded excerpt through an
injected translator, and saves the proposal under the book's own proposals
folder. It never writes Script or source, never changes any language
setting, and never produces audio.

Argos Translate is an optional import, never a dependency. ``get_installed_pairs``
reports only directly installed packages (never the remote index, never a
download) and never pivots through intermediate languages: a pair is reported
only when its own package is installed, and the preview refuses any pair
without a direct package.

CPU only: upstream Argos reads its device from ``ARGOS_DEVICE_TYPE``
(``argostranslate/settings.py``: ``device = get_setting("ARGOS_DEVICE_TYPE",
"cpu")``). It reaches inference in two places, both gated on that one
setting: ``argostranslate/translate.py`` passes ``settings.device`` to the
CTranslate2 model, and ``argostranslate/sbd.py`` passes
``use_gpu=(settings.device == "cuda")`` to the sentence splitters it hands
the text to (Stanza/MiniSBD). A user setting ``cuda`` would run inference
on the GPU outside ``process_state`` and the GPU lock (project rule);
``build_argos_translator`` therefore refuses any effective device that is
not ``cpu``, the local (OpenNMT) model provider, and a spaCy sentence
splitter (whose import can download its model), and the router allows only
one preview at a time.

No downloads: the preview never fetches a pair, an index or a package
(``get_installed_packages`` only reads the local install folder), and it
refuses to start when upstream would have to fetch a sentence-splitter
model (``require_local_sentence_splitter``): MiniSBD's
``minisbd.models.get_model_file`` downloads a missing ``<lang>.onnx``, and
Stanza fetches missing pipeline resources. The check reads the same local
files upstream would use and never calls the downloading function, so a
pair without a locally present splitter model is refused with a clear
message instead of starting a download.

Excerpt bound: the first ``PROPOSAL_ROW_LIMIT`` (25) Script rows. A proposal
is never labelled complete when any row is unsupported, failed, skipped,
flagged for review, or cancelled. When every excerpt row translated but the
Script has more rows than the excerpt covers, the status is
``excerpt_complete`` and never ``complete``.

Book binding: the Script is read and the proposal saved under the book
operation lock (``ensure_book_state``), with the book operation token
rechecked before publication. A proposal whose saved ``book_id`` is not the
current book is refused on read.

Everything here is a proposal until separately reviewed and admitted; nothing
in this module approves or publishes a translation.
"""
import contextlib
import errno
import importlib
import json
import math
import os
import re
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path

from book_state_transaction import (ensure_book_state, get_book_operation_token,
                                    get_book_snapshot)
from link_check import is_link_or_junction
from utils import atomic_json_write

PROPOSAL_ROW_LIMIT = 25
MAX_PROPOSAL_BYTES = 8 * 1024 * 1024
PROPOSALS_DIR = "translation_proposals"
PROPOSAL_KIND = "translation_proposal"
PROPOSAL_LABEL = "proposal, not approved"

_MAX_JSON_DEPTH = 100
_NAME_SURROGATE_TAG_BIT = 0x20000000
_CONTROL_PATTERN = re.compile(r"\[[^\]\n]{1,64}\]|<[^>\n]{1,80}>|\{[A-Za-z_][A-Za-z0-9_]*\}|\\[a-zA-Z]+")
_NUMBER_PATTERN = re.compile(r"\d+(?:[,.]\d+)*")
_PROPOSAL_ID_PATTERN = re.compile(r"\A[0-9a-f]{32,64}\Z")
_LANGUAGE_CODE_PATTERN = re.compile(r"\A[A-Za-z][A-Za-z0-9_-]{0,19}\Z")


def _reject_nonfinite_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _parse_finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _json_nesting_exceeds(value, limit=_MAX_JSON_DEPTH):
    """Iteratively check whether dict/list nesting exceeds ``limit``."""
    stack = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, dict):
            depth += 1
            if depth > limit:
                return True
            stack.extend((item, depth) for item in current.values())
        elif isinstance(current, list):
            depth += 1
            if depth > limit:
                return True
            stack.extend((item, depth) for item in current)
    return False


def _parse_json_bytes(raw_bytes, error_message):
    """Decode UTF-8 JSON with consistent depth and finite-number bounds."""
    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise ValueError(error_message)
    try:
        parsed = json.loads(
            raw_bytes.decode("utf-8"),
            parse_constant=_reject_nonfinite_constant,
            parse_float=_parse_finite_float,
        )
    except (ValueError, TypeError, UnicodeDecodeError, RecursionError) as error:
        raise ValueError(error_message) from error
    if _json_nesting_exceeds(parsed, _MAX_JSON_DEPTH):
        raise ValueError(error_message)
    return parsed


def _is_reparse_link(stat_result):
    return bool(
        stat.S_ISLNK(stat_result.st_mode)
        or getattr(stat_result, "st_reparse_tag", 0) & _NAME_SURROGATE_TAG_BIT
    )


_OS_SUPPORTS_DIR_FD_READS = (
    os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks
)
_OS_SUPPORTS_DIR_FD_WRITES = (
    os.rename in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
)
_OS_SUPPORTS_LISTDIR_FD = os.listdir in os.supports_fd


def _supports_dir_fd_reads():
    return (
        os.name != "nt"
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
        and _OS_SUPPORTS_DIR_FD_READS
    )


def _stat_no_follow(target, dir_fd=None):
    if dir_fd is not None:
        return os.stat(target, dir_fd=dir_fd, follow_symlinks=False)
    return os.lstat(target)


def _ensure_proposals_dir(root):
    """Ensure ``root/translation_proposals`` exists as a real directory, not a link."""
    proposals_dir = Path(root) / PROPOSALS_DIR
    if is_link_or_junction(proposals_dir):
        raise ValueError("Translation proposals directory must not be a link")
    try:
        info = os.lstat(proposals_dir)
    except FileNotFoundError:
        try:
            proposals_dir.mkdir(exist_ok=True)
        except OSError as error:
            raise ValueError("Translation proposals directory could not be created") from error
        if is_link_or_junction(proposals_dir):
            raise ValueError("Translation proposals directory must not be a link") from None
        try:
            info = os.lstat(proposals_dir)
        except OSError as error:
            raise ValueError("Translation proposals directory could not be verified") from error
    except OSError as error:
        raise ValueError("Translation proposals directory could not be inspected") from error
    if _is_reparse_link(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError("Translation proposals directory must be a directory")
    return proposals_dir


def _write_proposal_json(root, proposal):
    """Atomically write a proposal without following a swapped proposals dir."""
    target_dir = _ensure_proposals_dir(root)
    final_name = f"{proposal['proposal_id']}.json"
    if not (_supports_dir_fd_reads() and _OS_SUPPORTS_DIR_FD_WRITES):
        atomic_json_write(proposal, str(target_dir / final_name),
                          allow_nonatomic_fallback=False)
        return
    dir_flags = (
        os.O_RDONLY
        | os.O_DIRECTORY
        | os.O_NOFOLLOW
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        dir_fd = os.open(target_dir, dir_flags)
    except OSError as error:
        raise ValueError("Translation proposals directory must not be a link") from error
    tmp_name = None
    try:
        try:
            dir_info = os.fstat(dir_fd)
        except OSError as error:
            raise ValueError("Translation proposals directory could not be verified") from error
        if not stat.S_ISDIR(dir_info.st_mode):
            raise ValueError("Translation proposals directory must be a directory")
        payload = json.dumps(
            proposal, indent=2, ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        file_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_NOFOLLOW
            | getattr(os, "O_BINARY", 0)
        )
        file_fd = None
        for _ in range(5):
            candidate = f".tmp_{uuid.uuid4().hex}.json"
            try:
                file_fd = os.open(candidate, file_flags, 0o600, dir_fd=dir_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        if file_fd is None or tmp_name is None:
            raise OSError(errno.EEXIST, "Could not create temporary proposal file")
        try:
            handle = os.fdopen(file_fd, "wb")
            file_fd = None
        finally:
            if file_fd is not None:
                os.close(file_fd)
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, final_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
        with contextlib.suppress(OSError):
            os.fsync(dir_fd)
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
        os.close(dir_fd)


@contextlib.contextmanager
def _open_proposals_dir(root):
    """Open ``root/translation_proposals`` without following a link, or yield None if absent."""
    proposals_dir = Path(root) / PROPOSALS_DIR
    if is_link_or_junction(proposals_dir):
        raise ValueError("Saved translation proposal cannot be read")
    if _supports_dir_fd_reads():
        flags = (
            os.O_RDONLY
            | os.O_DIRECTORY
            | os.O_NOFOLLOW
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            dir_fd = os.open(proposals_dir, flags)
        except FileNotFoundError:
            yield None
            return
        except OSError as error:
            raise ValueError("Saved translation proposal cannot be read") from error
        try:
            try:
                dir_info = os.fstat(dir_fd)
            except OSError as error:
                raise ValueError("Saved translation proposal cannot be read") from error
            if not stat.S_ISDIR(dir_info.st_mode):
                raise ValueError("Saved translation proposal cannot be read")
            yield (proposals_dir, dir_fd)
        finally:
            os.close(dir_fd)
        return
    try:
        info = os.lstat(proposals_dir)
    except FileNotFoundError:
        yield None
        return
    except OSError as error:
        raise ValueError("Saved translation proposal cannot be read") from error
    if _is_reparse_link(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError("Saved translation proposal cannot be read")
    yield (proposals_dir, None)


def _read_bounded_stream(stream, max_bytes):
    chunks = []
    total = 0
    while True:
        chunk = stream.read(min(65536, max_bytes - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError("Saved translation proposal cannot be read")
        chunks.append(chunk)
    return b"".join(chunks)


def _read_regular_proposal_bytes(target, *, max_bytes=None, dir_fd=None):
    """Read a bounded regular proposal file without following links or blocking.

    Returns ``(raw_bytes, st_mtime)``. Raises ``FileNotFoundError`` when the
    entry is absent, and ``ValueError`` for links, FIFOs, directories, devices,
    oversized files, concurrent swaps, or unreadable files.
    """
    limit = MAX_PROPOSAL_BYTES if max_bytes is None else max_bytes
    try:
        before = _stat_no_follow(target, dir_fd=dir_fd)
    except FileNotFoundError:
        raise
    except OSError as error:
        raise ValueError("Saved translation proposal cannot be read") from error
    if _is_reparse_link(before) or not stat.S_ISREG(before.st_mode):
        raise ValueError("Saved translation proposal cannot be read")
    if before.st_size > limit:
        raise ValueError("Saved translation proposal cannot be read")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = (os.open(target, flags, dir_fd=dir_fd) if dir_fd is not None
              else os.open(target, flags))
    except FileNotFoundError:
        raise
    except OSError as error:
        raise ValueError("Saved translation proposal cannot be read") from error
    stream = None
    try:
        opened = os.fstat(fd)
        if (not stat.S_ISREG(opened.st_mode)
                or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
                or opened.st_size > limit):
            raise ValueError("Saved translation proposal cannot be read")
        stream = os.fdopen(fd, "rb")
        fd = None
        raw = _read_bounded_stream(stream, limit)
        return raw, opened.st_mtime
    except OSError as error:
        raise ValueError("Saved translation proposal cannot be read") from error
    finally:
        if stream is not None:
            stream.close()
        elif fd is not None:
            os.close(fd)


def get_installed_pairs():
    """Report directly installed Argos language pairs, or unavailable.

    Pure read of the local Argos install directory via
    ``argostranslate.package.get_installed_packages``. Never touches the
    remote package index, never downloads, never pivots through another
    language, and never raises for a missing package: a missing import is
    reported as ``available`` False so the UI can say so plainly.
    """
    try:
        from argostranslate import package as argos_package
    except Exception as error:
        return {"available": False, "reason": "unavailable",
                "error": str(error)[:200], "pairs": [],
                "runtime_version": None}
    try:
        runtime_version = None
        try:
            from importlib.metadata import version as _metadata_version
            runtime_version = _metadata_version("argostranslate")
        except Exception:
            runtime_version = None
        packages = argos_package.get_installed_packages()
    except Exception as error:
        return {"available": False, "reason": "unavailable",
                "error": str(error)[:200], "pairs": [],
                "runtime_version": None}
    pairs = []
    for pkg in packages:
        if getattr(pkg, "type", None) != "translate":
            continue
        from_code = getattr(pkg, "from_code", None)
        to_code = getattr(pkg, "to_code", None)
        if not from_code or not to_code or from_code == to_code:
            continue
        pairs.append({"from_code": str(from_code), "to_code": str(to_code),
                      "from_name": str(getattr(pkg, "from_name", "") or ""),
                      "to_name": str(getattr(pkg, "to_name", "") or ""),
                      "package_version": str(getattr(pkg, "package_version", "") or "")})
    pairs.sort(key=lambda pair: (pair["from_code"], pair["to_code"]))
    return {"available": True, "reason": "ready", "error": None,
            "pairs": pairs, "runtime_version": runtime_version}


def is_pair_supported(pairs, from_code, to_code):
    """One answer to 'is this exact pair directly installed?' (Rule 15)."""
    if not isinstance(from_code, str) or not isinstance(to_code, str):
        return False
    if (not _LANGUAGE_CODE_PATTERN.fullmatch(from_code)
            or not _LANGUAGE_CODE_PATTERN.fullmatch(to_code)):
        return False
    return any(pair.get("from_code") == from_code and pair.get("to_code") == to_code
               for pair in pairs or [])


_SPLITTER_MODEL_ABSENT = (
    "Argos sentence-splitter model is not installed locally ({path}); it "
    "would be downloaded on first use, so the preview is refused. Install "
    "it separately; nothing was downloaded.")
_SPLITTER_STANZA = (
    "Argos would use its Stanza sentence splitter, which can fetch missing "
    "resources on first use; this preview refuses it")
_SPLITTER_UNDETERMINED = (
    "Cannot confirm that Argos' sentence-splitter model is already installed "
    "locally, so the preview is refused; nothing was downloaded")


def _unsupported_splitter(chunk_name):
    return (f"Argos sentence-splitter setting {chunk_name!r} is not supported "
            "by this preview; refused")


def _get_installed_package(from_code, to_code):
    """The installed Argos package for a direct pair, or None (local read)."""
    try:
        from argostranslate import package as argos_package
        packages = argos_package.get_installed_packages()
    except Exception:
        return None
    for pkg in packages:
        if (getattr(pkg, "type", None) == "translate"
                and getattr(pkg, "from_code", None) == from_code
                and getattr(pkg, "to_code", None) == to_code):
            return pkg
    return None


def require_local_sentence_splitter(from_code, to_code, chunk_type):
    """Refuse unless the splitter model Argos would use is already on disk.

    Upstream resolves one sentence splitter per package
    (``argostranslate/translate.py``: ``PackageTranslation.__init__``) and
    builds it lazily on the first ``translate`` call. Two of them can fetch
    over the network:

    - ``MiniSBDSentencizer.split_sentences`` builds ``minisbd.SBDetect``,
      whose first statement is ``get_model_file(lang)``. That downloads
      ``<lang>.onnx`` (``minisbd/models.py``) into
      ``minisbd_models.cache_dir`` unless the model is already a file there
      or the package bundles one under ``<package>/minisbd/``.
    - ``StanzaSentencizer`` builds a ``stanza.Pipeline(dir=<package>/stanza)``,
      which fetches missing resources.

    This mirrors the selection in ``PackageTranslation.__init__`` and reads
    the same file MiniSBD would read, using upstream's own
    ``MiniSBDSentencizer`` and ``minisbd_models`` values so the mapping and
    cache location cannot drift. It never calls ``get_model_file`` (the
    function that downloads) and it fails closed: an unknown chunk type, a
    Stanza splitter, a missing package, or a splitter that cannot be
    resolved is refused rather than tried.

    Importing ``argostranslate.sbd`` runs its module-level ``cache_spacy()``
    when the chunk type is spaCy, so a spaCy setting must already have been
    refused before this is called (``build_argos_translator`` does that).
    """
    chunk_name = getattr(chunk_type, "name", None)
    if chunk_name == "STANZA":
        raise ValueError(_SPLITTER_STANZA)
    if chunk_name not in ("DEFAULT", "ARGOSTRANSLATE", "MINISBD"):
        # spaCy is refused earlier; anything else (NONE, unknown, missing)
        # has no proven local splitter.
        raise ValueError(_unsupported_splitter(chunk_name))
    pkg = _get_installed_package(from_code, to_code)
    if pkg is None:
        raise ValueError(f"Language pair is not installed: {from_code} -> {to_code}")
    try:
        from argostranslate import sbd
    except Exception as error:
        raise ValueError("Translation runtime is unavailable") from error
    try:
        packaged = str(getattr(pkg, "packaged_sbd_path", "") or "")
        if (chunk_name in ("DEFAULT", "ARGOSTRANSLATE")
                and "stanza" in packaged
                and getattr(sbd, "stanza", None) is not None):
            # The default branch prefers a stanza model bundled in the
            # package, exactly as PackageTranslation.__init__ does.
            raise ValueError(_SPLITTER_STANZA)
        language = sbd.MiniSBDSentencizer(pkg).lang
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(_SPLITTER_UNDETERMINED) from error
    minisbd_models = getattr(sbd, "minisbd_models", None)
    models = getattr(minisbd_models, "MODELS", None)
    cache_dir = getattr(minisbd_models, "cache_dir", None)
    filename = models.get(language) if isinstance(models, dict) else None
    if filename is None:
        # Upstream's get_model_file returns an existing file path as-is,
        # which is how a package-bundled model is used.
        if isinstance(language, str) and os.path.isfile(language):
            return
        raise ValueError(_SPLITTER_UNDETERMINED)
    if not isinstance(cache_dir, str) or not cache_dir:
        raise ValueError(_SPLITTER_UNDETERMINED)
    path = os.path.join(cache_dir, str(filename))
    if not os.path.isfile(path):
        raise ValueError(_SPLITTER_MODEL_ABSENT.format(path=path))


def build_argos_translator(from_code, to_code):
    """Return a local Argos text translator for one directly installed pair.

    Pure read plus local inference on demand. Raises ValueError, without
    downloading anything, when the package is unavailable, the pair has no
    direct package (pivoting is never used silently), or the sentence
    splitter Argos would use is not already installed locally (see
    ``require_local_sentence_splitter``). Also raises ValueError unless
    every effective Argos setting keeps the preview local and CPU-only: the
    device (``argostranslate.settings.device``, from
    ``ARGOS_DEVICE_TYPE``, default ``cpu``) must be ``cpu`` — anything else
    would run model inference on the GPU (``translate.py`` passes
    ``settings.device`` to CTranslate2 and ``sbd.py`` passes
    ``use_gpu=(settings.device == "cuda")`` to the sentence splitters)
    outside ``process_state`` and the GPU lock; the model provider
    (``argostranslate.settings.model_provider``) must be the local OpenNMT
    provider, never a cloud one; and the sentence splitter
    (``argostranslate.settings.chunk_type``) must not be spaCy, whose import
    downloads its model. Refusing here keeps the preview provably local and
    CPU-only on any machine, whatever the user's Argos settings.
    """
    installed = get_installed_pairs()
    if not installed["available"]:
        raise ValueError("Translation package is unavailable")
    if not is_pair_supported(installed["pairs"], from_code, to_code):
        raise ValueError(f"Language pair is not installed: {from_code} -> {to_code}")
    try:
        # Read settings before importing the translate module: importing it
        # pulls in the sentence-splitter module, whose spaCy branch can
        # download a model at import time, so the checks must run first.
        argos_settings = importlib.import_module("argostranslate.settings")
    except Exception as error:
        raise ValueError("Translation runtime is unavailable") from error
    device = getattr(argos_settings, "device", None)
    if device != "cpu":
        raise ValueError(
            f"Translation device is not CPU ({device!r}); GPU inference is refused")
    provider = getattr(argos_settings, "model_provider", None)
    if getattr(provider, "name", None) != "OPENNMT":
        raise ValueError(
            "Translation model provider is not the local OpenNMT provider; "
            "cloud translation is refused")
    chunk_type = getattr(argos_settings, "chunk_type", None)
    if getattr(chunk_type, "name", None) == "SPACY":
        raise ValueError(
            "Translation sentence splitter is spaCy, which downloads its "
            "model; refused")
    # The splitter runs on the first translate() call, and two of Argos'
    # splitters fetch their resources then. Prove the needed model is local
    # before the translate module (and thus a build) is reachable.
    require_local_sentence_splitter(from_code, to_code, chunk_type)
    try:
        argos_translate = importlib.import_module("argostranslate.translate")
    except Exception as error:
        # A partially installed runtime must read as unavailable, never as a
        # server error that hides why the preview could not start.
        raise ValueError("Translation runtime is unavailable") from error

    def translate(text):
        return argos_translate.translate(text, from_code, to_code)

    return translate


def validate_language_code(code, field):
    """Reject anything that is not a short language-code-shaped token."""
    if not isinstance(code, str) or not _LANGUAGE_CODE_PATTERN.fullmatch(code):
        raise ValueError(f"Invalid {field}")
    return code


def get_proposal_package_version(pairs, from_code, to_code):
    """Find the installed package version for a pair, or None (Rule 15 read)."""
    for pair in pairs or []:
        if pair.get("from_code") == from_code and pair.get("to_code") == to_code:
            return pair.get("package_version") or None
    return None


def _get_script_rows(script_bytes):
    """Parse the saved Script, refusing any row without string ``text``.

    The refusal covers the whole Script, not only the excerpt. Traced
    provenance (2026-11-06): every app path that writes a saved Script makes
    ``text`` a string — ``generate_script.py`` records are built with
    ``text.strip()``, the manual-injection route coerces with
    ``str(e.get("text") or "")`` and requires it non-empty, and the three-pass
    entries take ``text`` from the deterministic source split. The Editor
    edits ``chunks.json`` (derived), not the Script, and its ``ChunkUpdate``
    model types ``text`` as a non-null string. ``app/project.py:386``
    tolerating ``str(entry.get("text") or "")`` operates on those chunks, so
    it is not evidence a saved Script can carry a non-string row. A non-string
    row therefore means the file was hand-edited or corrupted; refusing loudly
    (Rule 8) beats silently coerce-translating it.
    """
    rows = _parse_json_bytes(script_bytes, "Saved Script is not valid JSON")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Saved Script has no rows")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError("Saved Script rows need inspection")
    return rows


def _get_numbers(text):
    return _NUMBER_PATTERN.findall(text)


def _check_translated_row(source_text, translated_text):
    """Known-bad controls: dropped/changed numbers, empty, copied source.

    Numbers are compared as written (``\\d+(?:[,.]\\d+)*``), deliberately with
    no locale or numeral-system knowledge: a translated ``1,000`` written
    ``1.000`` and an ASCII ``3`` written ``٣`` are both flagged
    ``number_changed`` for a human to read. This is a review-only flag on a
    proposal that is never approved automatically, so a false positive costs a
    glance, while a silent false negative could hide a real number change.
    """
    flags = []
    if not translated_text.strip():
        flags.append("empty_translation")
    if translated_text == source_text:
        flags.append("copied_source")
    if _get_numbers(source_text) != _get_numbers(translated_text):
        flags.append("number_changed")
    return flags


def build_proposal(data_dir, *, source_language, target_language, translate_fn,
                   installed_pairs, row_limit=PROPOSAL_ROW_LIMIT, cancel_check=None,
                   runtime_version=None):
    """Build and atomically save a translation proposal for a bounded excerpt.

    The caller injects the translator. Speaker labels are carried
    untranslated; rows with control tags or markup are flagged unsupported
    and carried over unchanged; changed numbers and other known-bad outputs
    are flagged for review. ``translate_fn`` failures become per-row failures,
    never a silent success. The book operation lock is held for the initial
    read and for publication, never during translation, the book token is
    rechecked before the proposal is saved, and a cancel that arrived before
    publication is saved as cancelled. Returns the saved proposal dict.
    """
    validate_language_code(source_language, "source_language")
    validate_language_code(target_language, "target_language")
    if not callable(translate_fn):
        raise ValueError("A translator is required")
    if not isinstance(row_limit, int) or isinstance(row_limit, bool) or row_limit < 1:
        raise ValueError("Row limit must be a positive integer")
    if is_pair_supported(installed_pairs, source_language, target_language) is False:
        raise ValueError(f"Language pair is not installed: {source_language} -> {target_language}")
    try:
        with ensure_book_state(data_dir) as root:
            snapshot = get_book_snapshot(root, include_voices=False)
            book_token = get_book_operation_token(root)
    except FileNotFoundError as error:
        raise ValueError("Saved Script is missing") from error
    except TimeoutError as error:
        raise ValueError("Book is busy; the preview was not started") from error
    script_bytes = snapshot["script_bytes"]
    if script_bytes is None:
        raise ValueError("Saved Script is missing")
    script_sha256 = snapshot["script_sha256"]

    rows = _get_script_rows(script_bytes)
    excerpt = rows[:row_limit]
    proposal_rows = []
    cancelled = False
    for index, row in enumerate(excerpt):
        if cancel_check is not None and cancel_check():
            cancelled = True
        speaker = row.get("speaker")
        if speaker is not None and not isinstance(speaker, str):
            raise ValueError("Saved Script speaker labels need inspection")
        source_text = row["text"]
        if cancelled:
            proposal_rows.append({"index": index, "speaker": speaker,
                                  "source_text": source_text, "translated_text": "",
                                  "status": "cancelled", "flags": [], "error": None})
            continue
        if not source_text.strip():
            proposal_rows.append({"index": index, "speaker": speaker,
                                  "source_text": source_text, "translated_text": "",
                                  "status": "skipped", "flags": [], "error": "empty source row"})
            continue
        if _CONTROL_PATTERN.search(source_text):
            proposal_rows.append({"index": index, "speaker": speaker,
                                  "source_text": source_text, "translated_text": source_text,
                                  "status": "unsupported", "flags": [],
                                  "error": "control tags or markup are not translated"})
            continue
        try:
            translated_text = translate_fn(source_text)
        except Exception as error:
            proposal_rows.append({"index": index, "speaker": speaker,
                                  "source_text": source_text, "translated_text": "",
                                  "status": "failed", "flags": [],
                                  "error": str(error)[:200]})
            continue
        if not isinstance(translated_text, str):
            proposal_rows.append({"index": index, "speaker": speaker,
                                  "source_text": source_text, "translated_text": "",
                                  "status": "failed", "flags": [],
                                  "error": "translator returned a non-text value"})
            continue
        flags = _check_translated_row(source_text, translated_text)
        proposal_rows.append({"index": index, "speaker": speaker,
                              "source_text": source_text, "translated_text": translated_text,
                              "status": "translated", "flags": flags, "error": None})
    counts = {"translated": 0, "unsupported": 0, "failed": 0,
              "skipped": 0, "cancelled": 0, "flagged": 0}
    for proposal_row in proposal_rows:
        counts[proposal_row["status"]] += 1
        if proposal_row["flags"]:
            counts["flagged"] += 1
    if cancelled:
        status = "cancelled"
    elif counts["translated"] != len(excerpt) or counts["flagged"]:
        status = "partial"
    elif counts["translated"] == len(rows):
        status = "complete"
    else:
        # Every row in the bounded excerpt was translated, but the excerpt is
        # a prefix: this is not a complete edition and must not say it is.
        status = "excerpt_complete"
    proposal = {"kind": PROPOSAL_KIND, "label": PROPOSAL_LABEL,
                "proposal_id": uuid.uuid4().hex, "status": status,
                "source_language": source_language, "target_language": target_language,
                "source_script_sha256": script_sha256, "book_id": snapshot["book_id"],
                "row_limit": row_limit,
                "excerpt": {"start": 0, "row_count": len(excerpt), "total_rows": len(rows)},
                "package_version": get_proposal_package_version(
                    installed_pairs, source_language, target_language),
                "runtime_version": runtime_version if isinstance(runtime_version, str) else None,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "counts": counts, "rows": proposal_rows}
    try:
        with ensure_book_state(data_dir) as root:
            try:
                current = get_book_snapshot(root, include_voices=False)
            except (FileNotFoundError, OSError) as error:
                raise ValueError("Book changed during preview; proposal was not saved") from error
            if (get_book_operation_token(root) != book_token
                    or current["identity"] != snapshot["identity"]
                    or current["script_sha256"] != script_sha256):
                raise ValueError("Book changed during preview; proposal was not saved")
            if cancel_check is not None and cancel_check():
                # A cancel that arrived before this publication point
                # (including while waiting for the lock) must never be saved
                # as complete. A cancel racing the write below can only be
                # reported honestly by the caller, not known here.
                proposal["status"] = "cancelled"
            _write_proposal_json(root, proposal)
    except TimeoutError as error:
        raise ValueError("Book is busy; the proposal was not saved") from error
    return proposal


_COUNT_KEYS = ("translated", "unsupported", "failed", "skipped", "cancelled",
               "flagged")
# "flagged" is a count key, never a row status: build_proposal only writes
# the five statuses below. Accepting "flagged" as a row status would show a
# hand-edited file the builder could never produce.
_ROW_STATUSES = frozenset(("translated", "unsupported", "failed", "skipped",
                           "cancelled"))


def _is_count(value):
    return type(value) is int and value >= 0


def _saved_proposal_problem(proposal, proposal_id=None):
    """Say why a saved proposal document cannot be shown, or None if it can.

    One read contract for both read paths (Rule 15). The panel dereferences
    ``counts``, ``excerpt.row_count``/``total_rows``, the source SHA and each
    row's ``status``/``flags``/``text`` values, so a document missing any of
    them would raise there and leave the review pane blank. ``build_proposal``
    always writes this shape; only a hand-edited or corrupt file is refused.
    ``proposal_id`` (the filename stem) also has to match the document's own id.
    """
    if not isinstance(proposal, dict):
        return "not an object"
    if proposal.get("kind") != PROPOSAL_KIND:
        return "wrong kind"
    proposal_id_value = proposal.get("proposal_id")
    if (not isinstance(proposal_id_value, str)
            or not _PROPOSAL_ID_PATTERN.fullmatch(proposal_id_value)):
        return "invalid proposal id"
    if proposal_id is not None and proposal_id_value != proposal_id:
        return "proposal id differs from its filename"
    if not isinstance(proposal.get("status"), str):
        return "missing status"
    if not _valid_sha(proposal.get("source_script_sha256")):
        return "missing or invalid source script SHA"
    if not isinstance(proposal.get("target_language"), str):
        return "missing target language"
    excerpt = proposal.get("excerpt")
    if (not isinstance(excerpt, dict) or not _is_count(excerpt.get("row_count"))
            or not _is_count(excerpt.get("total_rows"))):
        return "invalid excerpt bounds"
    counts = proposal.get("counts")
    if not isinstance(counts, dict) or any(
            not _is_count(counts.get(key)) for key in _COUNT_KEYS):
        return "invalid counts"
    rows = proposal.get("rows")
    if not isinstance(rows, list):
        return "rows are not a list"
    for row in rows:
        if not isinstance(row, dict) or not _is_count(row.get("index")):
            return "invalid row"
        if row.get("status") not in _ROW_STATUSES:
            return "invalid row status"
        if not isinstance(row.get("source_text"), str) or not isinstance(
                row.get("translated_text"), str):
            return "invalid row text"
        if not isinstance(row.get("flags"), list) or any(
                not isinstance(flag, str) for flag in row["flags"]):
            return "invalid row flags"
        if row.get("speaker") is not None and not isinstance(row.get("speaker"), str):
            return "invalid row speaker"
        if row.get("error") is not None and not isinstance(row.get("error"), str):
            return "invalid row error"
    return None


def get_proposal(data_dir, proposal_id):
    """Read one saved proposal by id.

    The read holds the book operation lock and refuses a proposal whose
    ``book_id`` is not the current book, so a preview left in a reused
    workspace is never shown as if it belonged to this book. A document
    missing any field the panel renders is refused too
    (``_saved_proposal_problem``), never handed on to break the panel. To
    re-open a kept proposal without knowing its id, see ``get_latest_proposal``.
    """
    if not isinstance(proposal_id, str) or not _PROPOSAL_ID_PATTERN.fullmatch(proposal_id):
        raise ValueError("Invalid proposal id")
    try:
        with ensure_book_state(data_dir) as root:
            snapshot = get_book_snapshot(root, allow_missing_script=True,
                                         include_voices=False, include_script=False)
            with _open_proposals_dir(root) as opened_dir:
                if opened_dir is None:
                    raise ValueError("Translation proposal not found")
                proposals_dir, dir_fd = opened_dir
                filename = f"{proposal_id}.json"
                target = filename if dir_fd is not None else (proposals_dir / filename)
                raw_bytes, _modified = _read_regular_proposal_bytes(
                    target, dir_fd=dir_fd)
            proposal = _parse_json_bytes(
                raw_bytes, "Saved translation proposal cannot be read")
            if _saved_proposal_problem(proposal, proposal_id) is not None:
                raise ValueError("Saved translation proposal needs inspection")
            if proposal.get("book_id") != snapshot["book_id"]:
                raise ValueError("Translation proposal belongs to a different book")
    except FileNotFoundError as error:
        raise ValueError("Translation proposal not found") from error
    except TimeoutError as error:
        raise ValueError("Book is busy; the proposal was not read") from error
    return proposal


def get_latest_proposal(data_dir):
    """Return the active book's most recent saved proposal, or None.

    One lookup for the panel's re-open path: a kept proposal (same-book
    reload, page refresh) is otherwise unreachable because the in-memory copy
    was cleared and ids are not listed in any UI. The read holds the book
    operation lock across the whole scan and reads every ``<id>.json``
    candidate in the book's proposals folder, so its cost grows linearly with
    the previews kept for this book (they are only removed when a different
    saved book is loaded). The Script itself is not read: only the book
    identity is needed to select candidates. Only proposals whose
    ``book_id`` is the current book are candidates — a proposal belonging to
    another book is refused exactly as ``get_proposal`` refuses it (never
    returned, never shown as this book's).
    "Most recent" is the greatest ``created_at``; a missing or non-string
    ``created_at`` sorts as oldest, and the file mtime breaks ties.
    Returns ``{"proposal": <dict or None>, "malformed_proposals": [...]}``;
    a malformed proposal file (unreadable, wrong kind, id mismatch, or missing
    a field the panel renders) is reported by name and never crashes the
    lookup or hides a good one.
    """
    try:
        with ensure_book_state(data_dir) as root:
            snapshot = get_book_snapshot(root, allow_missing_script=True,
                                         include_voices=False, include_script=False)
            malformed = []
            candidates = []
            with _open_proposals_dir(root) as opened_dir:
                if opened_dir is not None:
                    proposals_dir, dir_fd = opened_dir
                    try:
                        names = sorted(
                            os.listdir(dir_fd)
                            if dir_fd is not None and _OS_SUPPORTS_LISTDIR_FD
                            else os.listdir(proposals_dir)
                        )
                    except OSError as error:
                        raise ValueError(
                            "Saved translation proposal cannot be read") from error
                    for name in names:
                        entry_path = proposals_dir / name
                        if entry_path.suffix != ".json":
                            continue
                        target = name if dir_fd is not None else entry_path
                        try:
                            entry_info = _stat_no_follow(target, dir_fd=dir_fd)
                        except FileNotFoundError:
                            continue
                        except OSError:
                            malformed.append(name)
                            continue
                        if not _is_reparse_link(entry_info) and stat.S_ISDIR(entry_info.st_mode):
                            continue
                        if not _PROPOSAL_ID_PATTERN.fullmatch(entry_path.stem):
                            malformed.append(name)
                            continue
                        try:
                            # The mtime comes from the opened descriptor: a
                            # candidate that disappears mid-scan must not turn
                            # the whole lookup (and a good proposal beside it)
                            # into a 409.
                            raw_bytes, modified = _read_regular_proposal_bytes(
                                target, dir_fd=dir_fd)
                            proposal = _parse_json_bytes(
                                raw_bytes, "Saved translation proposal cannot be read")
                        except FileNotFoundError:
                            continue
                        except ValueError:
                            malformed.append(name)
                            continue
                        if _saved_proposal_problem(proposal, entry_path.stem) is not None:
                            malformed.append(name)
                            continue
                        if proposal.get("book_id") != snapshot["book_id"]:
                            # Another book's proposal: refused, never a candidate.
                            continue
                        created_at = proposal.get("created_at")
                        candidates.append((
                            created_at if isinstance(created_at, str) else "",
                            modified, proposal))
            candidates.sort(key=lambda item: (item[0], item[1]))
            latest = candidates[-1][2] if candidates else None
    except FileNotFoundError as error:
        raise ValueError("Translation proposal not found") from error
    except TimeoutError as error:
        raise ValueError("Book is busy; the proposal was not read") from error
    return {"proposal": latest, "malformed_proposals": malformed}


def _valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(
        char in "0123456789abcdef" for char in value)


def is_proposal_stale(data_dir, proposal):
    """True when the saved Script no longer matches the proposal's source.

    Raises ValueError when the book is busy, because a re-check that did not
    run is not evidence that the proposal is stale.
    """
    if not isinstance(proposal, dict) or not _valid_sha(proposal.get("source_script_sha256")):
        return True
    return get_current_script_sha(data_dir) != proposal["source_script_sha256"]


def get_current_script_sha(data_dir):
    """The current saved Script SHA, or None when the Script is missing.

    Single dispatch for the stale check; ``is_proposal_stale`` compares
    against this value. Read under the book operation lock like every other
    book snapshot. A busy book is raised, never reported as a stale Script.
    """
    try:
        with ensure_book_state(data_dir) as root:
            snapshot = get_book_snapshot(root, include_voices=False)
    except TimeoutError as error:
        # TimeoutError is an OSError; it must be answered before the
        # unreadable-data branch below, which would otherwise claim "stale".
        raise ValueError("Book is busy; the proposal was not rechecked") from error
    except (OSError, ValueError):
        return None
    sha256 = snapshot.get("script_sha256")
    return sha256 if _valid_sha(sha256) else None

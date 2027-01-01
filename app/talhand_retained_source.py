"""Retained EPUB lookup, provenance refusal messages, and source normalization metadata.

Layer 1 of the read-along export module split (#4261 Wave Talhand).
Depends only on talhand_bounded_io.
"""
import hashlib
import json
import logging
import os
from pathlib import Path

from json_depth import JSONDepthError, STATE_MAX_JSON_DEPTH, loads_bounded
from readalong_sidecar import get_audio_file_sha256
from review_startup import get_safe_file_name
from script_selection_binding import SELECTION_STATE_RESTORE_ADVICE
from talhand_bounded_io import (
    MAX_RETAINED_EPUB_BYTES,
    _HEX64_RE,
    get_retained_epub_bytes,
    get_retained_epub_sha256,
)
from tts import ExportCancelled, ensure_audio_export_active

logger = logging.getLogger("readalong_export")


# The resolver's refusal codes, in words a user can act on. The recovery text
# below is chosen from the code so a message only offers a route that works for
# that case (#2355 L1/L2): a re-upload cannot reattach a saved book whose
# binding chain the upload route would also refuse. The ``active_*`` codes name
# the root active binding rather than the saved book's companion file.
_SAVED_SOURCE_REFUSAL_REASONS = {
    'missing_binding': "The saved book has no original-source binding",
    'missing_source': "The saved book's bound source file is missing",
    'changed_source': "The saved script or its source changed after they were linked",
    'damaged_binding': "The saved book's source binding is damaged",
    'outside_library': "The saved book's source binding points outside the library",
    'cycle': "The saved book's source binding chain loops",
    'hop_limit': "The saved book's source binding chain is too long",
    'unverifiable': "The saved book's source binding cannot be verified",
    # The root active binding is a different file from the saved companion.
    # Naming it separately keeps a refusal from blaming the saved book's
    # intact binding (#2419 review).
    'active_missing_binding': "The active book has no original-source binding",
    'active_damaged_binding': "The active book's source binding is damaged",
    'active_changed_source': "The active book was loaded from an earlier copy of the saved script",
    'active_changed_token': "The active book's binding names an earlier book generation",
    'active_changed_script': "The active book's script has unpublished changes that no longer match its published binding",
    'active_pending_selection': "The active book is waiting for a published script",
    'active_missing_script': "The active book has no published script",
    'active_damaged_script': "The active book's published script cannot be read or validated",
    'active_unverifiable_state': "The active book's selection state cannot be verified",
}

# The active selection and the saved chain report refusals independently.
_ACTIVE_BINDING_STATE = {
    'missing_binding': 'active_missing_binding',
    'damaged_binding': 'active_damaged_binding',
    'changed_token': 'active_changed_token',
    'changed_script': 'active_changed_script',
    'pending_selection': 'active_pending_selection',
    'missing_script': 'active_missing_script',
    'damaged_script': 'active_damaged_script',
    'unverifiable_state': 'active_unverifiable_state',
}
_READALOUD_STATE_RESTORE_ADVICE = f"{SELECTION_STATE_RESTORE_ADVICE} before retrying the export."


def _active_binding_state(code):
    """Tag a refusal from the active selection or its published script."""
    return _ACTIVE_BINDING_STATE.get(code, 'active_damaged_binding')


def _saved_script_source_name(source_txt):
    """The source spelling when it is a saved script, else None.

    One check for the message builder, the locator and the candidate scan
    (Rule 15). Path-like inputs are accepted so callers need not normalize the
    selected source first.
    """
    if not isinstance(source_txt, (str, os.PathLike)):
        return None
    try:
        source_name = os.fspath(source_txt)
    except TypeError:
        return None
    if not isinstance(source_name, str) or not source_name.lower().endswith('.json'):
        return None
    return source_name


def _is_saved_script_source(source_txt):
    """True when the selected source is a saved script (the only kind with a chain)."""
    return _saved_script_source_name(source_txt) is not None


def _retained_epub_candidate(origin):
    """The canonical retained EPUB named by a verified origin, if it exists."""
    source_path = origin.get('source_path') if isinstance(origin, dict) else None
    if not isinstance(source_path, str) or not source_path:
        return None
    from source_upload_publication import get_retained_epub_path
    retained_path = get_retained_epub_path(source_path)
    return retained_path if os.path.isfile(retained_path) else None


def _saved_book_origin_state(data_dir, source_txt, cancel_check=None):
    """Walk a saved book's chain once: ``(origin, state, source_file_missing)``.

    This is the one walk the retained-EPUB locator and the recovery text share
    (#2355, #2419). ``origin`` is the resolver's verified result, or None when
    the source is not a saved script or the chain is refused; the canonical
    retained file is derived from it by ``_retained_epub_candidate``. A missing
    terminal source file is not a refusal here: the upload route trusts the
    saved binding's recorded digest. ``state`` is ``'not_saved_script'``,
    ``'verified'``, a resolver refusal code for the saved companion, an
    ``active_*`` code for the root active binding, or ``'unverifiable'`` for an
    unexpected read failure. ``source_file_missing`` is true when the verified
    walk did not end at a real terminal file.

    The saved chain is walked without the active digest, so a stale active
    binding cannot hide a canonical retained EPUB whose saved chain verifies
    (#2419 review). The active book's reattachment gates are read
    independently: the recorded digest, book token and published Editor
    script must all still match (#2529), then that digest is compared with the
    digest the walk recorded for hop 0. A mismatch only refuses the
    reattachment advice, never the retained file. Missing or unreadable active
    bindings likewise refuse that advice while the saved chain can still
    locate the bytes. Cancellation from any read propagates by its own type
    instead of becoming a fallback case.
    """
    source_name = _saved_script_source_name(source_txt)
    if source_name is None:
        return None, 'not_saved_script', False
    from script_selection_binding import (
        SavedSourceResolutionError, get_active_reattachment_digest,
        resolve_saved_book_reattachment)
    active_state = None
    active_sha256 = None
    try:
        active_sha256 = get_active_reattachment_digest(
            data_dir, source_name, cancel_check=cancel_check)
    except SavedSourceResolutionError as error:
        logger.debug("retained EPUB: active script binding refused (%s)",
                     error.code)
        active_state = _active_binding_state(error.code)
    except (OSError, ValueError) as error:
        logger.debug("retained EPUB: active script binding failed (%s)",
                     type(error).__name__)
        active_state = 'active_damaged_binding'
    else:
        if active_sha256 is None:
            active_state = _active_binding_state('missing_binding')
    try:
        origin = resolve_saved_book_reattachment(
            data_dir, source_txt, cancel_check=cancel_check)
    except SavedSourceResolutionError as error:
        # An unverifiable saved chain is a fallback case, never a build
        # failure; the code names why (missing_binding, changed_source, ...).
        logger.debug("retained EPUB: saved-source reattachment refused (%s)",
                     error.code)
        return None, error.code, False
    except (OSError, ValueError) as error:
        logger.debug("retained EPUB: saved-source reattachment failed (%s)",
                     type(error).__name__)
        return None, 'unverifiable', False
    source_path = origin.get('source_path') if isinstance(origin, dict) else None
    hop0_script_sha256 = (origin.get('hop0_script_sha256')
                          if isinstance(origin, dict) else None)
    # Preserve the settled contract: only None means the walk ended without a
    # terminal file; the resolver never returns an empty-string path.
    source_file_missing = source_path is None
    if active_state is None and active_sha256 != hop0_script_sha256:
        active_state = 'active_changed_source'
    return origin, active_state or 'verified', source_file_missing


def _saved_book_reattachment_state(data_dir, source_txt, cancel_check=None):
    """The upload route's answer: ``(state, source_file_missing)``.

    Uses ``_saved_book_origin_state``, the same single walk the locator uses
    and the upload route performs (``require_terminal_file=False``), so the
    recovery text only ever offers a route that route accepts. ``state`` is
    ``'verified'`` when the chain resolves and the active binding's recorded
    digest, book token and published Editor script all still match what the
    route requires, else a refusal code that names the refused file:
    ``active_*`` for the root active binding, otherwise the resolver's
    saved-companion code (#2355 gate 2, #2419 review, #2529).
    ``source_file_missing`` is true when that walk did not end at a real
    terminal file, which is what makes a leftover companion force the re-upload
    under a new name; it never decides whether the re-upload works.
    """
    _origin, state, source_file_missing = _saved_book_origin_state(
        data_dir, source_txt, cancel_check=cancel_check)
    return state, source_file_missing


def get_retained_epub_receipt_sha256(receipt):
    """The receipt's retained-EPUB digest, one access shape for every consumer.

    ``get_validated_epub_receipt`` always supplies the key, but the Editor's
    timing check is also reachable with a synthetic receipt in tests. A missing
    digest refuses loudly instead of silently skipping the hash gate.
    """
    digest = receipt.get("retained_epub_sha256") if isinstance(receipt, dict) else None
    if not isinstance(digest, str) or _HEX64_RE.fullmatch(digest) is None:
        raise ValueError("EPUB read-aloud receipt has no retained EPUB digest; rebuild it.")
    return digest


def _source_folder_is_uploads(source_txt, uploads_dir):
    """True when the source already lives in the upload folder it was scanned for.

    Only then does the upload route reuse the canonical TXT (and reattach a
    missing retained file) for byte-identical bytes, which is what makes the
    re-upload advice safe. An outside source (batch/library file) is not
    reachable by that reuse path.

    ``uploads_dir`` is required and is the one directory the caller scanned
    with; it is not re-read from ``core`` here, so the message can never
    compare against a different folder than the scan used (Rule 15). Passing
    ``None`` raises instead of silently selecting the "imports a new book"
    wording (#2355 N-a).
    """
    if uploads_dir is None:
        raise TypeError(
            "uploads_dir is required to decide the saved-source recovery wording")
    try:
        folder = os.path.dirname(os.path.abspath(os.fspath(source_txt)))
        return (_retained_scan_key(folder)
                == _retained_scan_key(os.path.abspath(os.fspath(uploads_dir))))
    except (OSError, TypeError, ValueError):
        return False


def _retained_epub_missing_message(source_txt, uploads_dir, saved_chain_state=None, *,
                                   source_file_missing=False):
    """The missing-bytes refusal, honest for every saved-book state (#2355).

    The upload route reattaches the retained file for byte-identical bytes, so
    re-uploading the identical EPUB is valid recovery exactly when the shared
    upload-route check (``_saved_book_reattachment_state``) verifies. That holds
    even when the terminal source file is gone: the upload route trusts the
    saved binding's recorded digest, so ``missing_source`` from the
    retained-locating walk is no longer worded as "cannot reattach". When the
    chain itself is refused (no binding, changed script/source, damaged or
    foreign binding, loop, hop limit), the upload route refuses the same chain
    and leaves the selection pending, so the message names the actual reason
    and offers restoring the retained file. Unverifiable active state also
    needs to be restored before export can verify the selected source.

    ``source_file_missing`` records that the original source file is gone while
    its stale companion may remain: the re-upload then keeps rendered audio but
    can return the book under a new name (for example ``book_2``).
    """
    if _is_saved_script_source(source_txt):
        head = ("Retained EPUB bytes are missing for this book: no '.source.epub' "
                "file matching its recorded EPUB origin was found in the source's "
                "folder or the upload folder.")
        if saved_chain_state == 'verified':
            tail = ("keeps rendered audio when the saved script is unchanged (the "
                    "re-upload becomes the selected source instead of the saved "
                    "script). ")
            if source_file_missing:
                tail += ("The book may return under a new name (for example "
                         "'book_2') while a companion file left by the missing "
                         "source is still in the upload folder. ")
            else:
                tail += "It is reattached under the same book. "
            return (head + " Restore the original EPUB there as a matching "
                    "'.source.epub' file, or re-upload the byte-identical EPUB: it "
                    + tail + "Re-uploading a different edition starts a new book and "
                    "resets rendered audio.")
        reason = _SAVED_SOURCE_REFUSAL_REASONS.get(saved_chain_state)
        if reason is not None:
            state_recovery = (
                " " + _READALOUD_STATE_RESTORE_ADVICE
                if saved_chain_state == 'active_unverifiable_state' else "")
            return (head + " %s, so re-uploading the EPUB cannot reattach this saved "
                    "book. Restore the original EPUB there as a matching "
                    "'.source.epub' file." % reason + state_recovery)
        return head + (" Restore the original EPUB there as a matching '.source.epub' "
                       "file.")
    head = ("Retained EPUB bytes are missing for this book: no '.source.epub' file "
            "matching its recorded EPUB origin was found in the source's folder.")
    if _source_folder_is_uploads(source_txt, uploads_dir):
        return (head + " Restore the original EPUB there as a matching '.source.epub' "
                "file, or re-upload the byte-identical EPUB: it is reattached under the "
                "same book, so the retained bytes are restored. Re-uploading a different "
                "edition resets rendered audio.")
    return (head + " Restore the original EPUB there as a matching '.source.epub' "
            "file. Re-uploading the EPUB imports a new book and does not restore this one.")


def _stale_source_provenance_message(source_txt, uploads_dir, *,
                                     companion_present=False,
                                     saved_chain_state=None,
                                     source_file_missing=False):
    """The stale-provenance refusal with a recovery that does not lie (#2355).

    A saved script can be stale because its ``.publication.json`` companion no
    longer matches the script (edited script), because the companion is
    missing, or because it never had one (a pre-companion save). The
    missing-companion case recovers through the byte-identical re-upload exactly
    when the shared upload-route check (``_saved_book_reattachment_state``)
    verifies, including when the terminal source file is gone; the other cases
    say what actually helps. ``source_file_missing`` adds the possible new book
    name that a leftover companion causes.
    """
    if _is_saved_script_source(source_txt):
        if companion_present:
            return ("Source provenance is stale: the saved book's '.publication.json' "
                    "companion no longer matches the saved script (the script was "
                    "edited or the companion was replaced). Restore the saved script's "
                    "original bytes, or restore a companion that matches it, before "
                    "EPUB read-aloud export.")
        if saved_chain_state == 'verified':
            placed = ("It may return under a new name (for example 'book_2') while "
                      "a companion file left by the missing source is still in the "
                      "upload folder. " if source_file_missing
                      else "It is reattached under the same book. ")
            return ("Source provenance is stale: the saved book's '.publication.json' "
                    "companion is missing. Restore that companion file, or re-upload "
                    "the byte-identical source book: it keeps rendered audio when the "
                    "saved script is unchanged (the re-upload becomes the selected "
                    "source instead of the saved script). " + placed +
                    "Re-uploading a changed source or a different edition starts a "
                    "new book and resets rendered audio.")
        reason = _SAVED_SOURCE_REFUSAL_REASONS.get(saved_chain_state)
        if reason is not None:
            return ("Source provenance is stale: the saved book has no "
                    "'.publication.json' companion. %s, so its EPUB origin cannot be "
                    "checked. Restore the saved book's '.publication.json' companion "
                    "if you have a copy; re-uploading the source cannot reattach this "
                    "saved book." % reason)
        return ("Source provenance is stale: the saved book's '.publication.json' "
                "companion is missing. Restore that companion file before EPUB "
                "read-aloud export; re-uploading the source does not restore it.")
    if _source_folder_is_uploads(source_txt, uploads_dir):
        return ("Source provenance is stale; re-upload the byte-identical source file "
                "to rebind it without creating a new book or resetting rendered audio "
                "before EPUB read-aloud export. Re-uploading a changed source resets "
                "rendered audio.")
    return ("Source provenance is stale; restore the source's '.publication.json' "
            "beside it before EPUB read-aloud export. Re-uploading the source imports "
            "a new book.")


def _retained_scan_key(path):
    """One spelling per directory: symlinks resolved, case folded (Windows)."""
    return os.path.normcase(os.path.realpath(path))


def _dedupe_retained_scan_dirs(primary_dir, extras, key=None):
    """Primary directory plus extras, one spelling each.

    ``key`` is injectable only so tests can prove the case-folding contract on
    a case-sensitive filesystem; production always uses the realpath+normcase
    key. A duplicate spelling would otherwise match every retained file twice
    and report a false "Multiple retained EPUB files".
    """
    key = key or _retained_scan_key
    directories = [primary_dir]
    known = {key(primary_dir)}
    for directory in extras:
        if not isinstance(directory, str) or not directory or not os.path.isdir(directory):
            continue
        marker = key(directory)
        if marker in known:
            continue
        known.add(marker)
        directories.append(directory)
    return directories


def get_verified_retained_epub(source_txt, expected_sha256, cancel_check=None, *,
                               data_dir=None, uploads_dir,
                               read_bytes=False):
    """Return ``(path, bytes_or_None)`` whose bytes carry an expected sha.

    One resolver -> hash gate -> bounded fallback sequence shared by the
    read-aloud build and both Editor lookup sites (Rule 15, #2355). A saved
    script's binding may name the canonical retained EPUB, but it only
    supplies a candidate: the bytes read from it must hash to one of
    ``expected_sha256``, and anything missing, unreadable or mismatching falls
    through to the origin-gated scan. ``read_bytes`` returns the exact verified
    bytes for callers that parse them (the build and the Editor's EPUB-language
    check), which must never re-read the retained file; the Editor's download
    provenance check streams the same version-fenced hash instead.

    ``uploads_dir`` is required: it is the one folder the fallback scan and the
    recovery wording use, so a caller that forgets it fails loudly (#2355 N-a).

    Raises ValueError (the caller-owned refusal, including the recovery
    message) when nothing verifies.
    """
    if isinstance(expected_sha256, str):
        expected_sha256 = (expected_sha256,)
    wants = frozenset(value for value in (expected_sha256 or ())
                      if isinstance(value, str) and _HEX64_RE.fullmatch(value))
    if not wants:
        raise ValueError("This book has no retained EPUB provenance.")

    def verify(path):
        if read_bytes:
            content = get_retained_epub_bytes(path, cancel_check)
            return hashlib.sha256(content).hexdigest(), content
        return get_retained_epub_sha256(path, cancel_check), None

    # One chain walk supplies both the canonical candidate and the recovery
    # state; a missing terminal file does not stop an identical re-upload from
    # reattaching the saved book (#2355 gate 2, #2419).
    origin, reattachment_state, source_file_missing = (
        _saved_book_origin_state(data_dir, source_txt, cancel_check)
        if data_dir else (None, 'not_saved_script', False))
    candidate = _retained_epub_candidate(origin)
    if candidate is not None:
        try:
            digest, content = verify(candidate)
        except (OSError, ValueError):
            digest, content = None, None
        if digest in wants:
            return candidate, content
    retained_path = get_retained_epub_candidate_path(
        source_txt, cancel_check, origin_hashes=wants,
        uploads_dir=uploads_dir, saved_chain_state=reattachment_state,
        source_file_missing=source_file_missing)
    digest, content = verify(retained_path)
    if digest not in wants:
        raise ValueError("Retained EPUB bytes do not match the source provenance; refusing to export.")
    return retained_path, content


def get_retained_epub_candidate_path(source_txt, cancel_check=None, *, origin_hashes,
                                     uploads_dir, saved_chain_state=None,
                                     source_file_missing=False):
    """Locate a candidate; callers verify the actual bytes they consume.

    Canonical paths keep legacy download semantics. A renamed fallback
    requires current provenance and exhaustive, bounded ambiguity checks.
    ``origin_hashes`` is always supplied by the shared lookup; the bytes still
    have to match one of them. ``uploads_dir`` is required and is the upload
    folder the caller's scan uses. For a loaded saved script it is added as a
    scan directory, because the selected ``input_file_path`` is the script
    rather than the extracted TXT beside which the retained EPUB lives
    (#2349). The same directory decides the recovery wording, so message and
    scan can never name two different folders (Rule 15). A direct TXT already
    has its own folder as the primary directory, so extra directories are
    ignored for it; otherwise an identical copy in uploads could turn an
    unambiguous batch source into a false duplicate. ``saved_chain_state`` is
    the upload route's reattachment answer from the shared lookup, so a refusal
    can name its real reason; ``source_file_missing`` lets a verified chain say
    the book may return under a new name.
    """
    import stat
    from archive_utils import MAX_ARCHIVE_MEMBERS, MAX_ARCHIVE_BYTES
    from source_upload_publication import get_retained_epub_path
    if cancel_check is not None:
        ensure_audio_export_active(cancel_check)
    retained_path = get_retained_epub_path(source_txt)
    if os.path.isfile(retained_path):
        return retained_path
    wants = frozenset(origin_hashes)
    if not wants:
        raise ValueError("This book has no retained EPUB provenance.")
    matches = []
    scanned = 0
    scanned_bytes = 0
    extras = []
    if _is_saved_script_source(source_txt):
        extras.append(uploads_dir)
    directories = _dedupe_retained_scan_dirs(
        os.path.dirname(retained_path), extras)
    for directory in directories:
        with os.scandir(directory) as candidates:
            for entry in candidates:
                if cancel_check is not None:
                    ensure_audio_export_active(cancel_check)
                scanned += 1
                if scanned > MAX_ARCHIVE_MEMBERS:
                    raise ValueError("Retained-source search exceeds its entry budget; restore the source filename or re-upload.")
                if not entry.name.endswith(".source.epub"):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError as error:
                    raise ValueError("Retained-source search could not inspect every candidate; restore the source filename or re-upload.") from error
                if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_RETAINED_EPUB_BYTES:
                    continue
                size = info.st_size
                scanned_bytes += size
                if scanned_bytes > MAX_ARCHIVE_BYTES:
                    raise ValueError("Retained-source search exceeds its byte budget; restore the source filename or re-upload.")
                try:
                    # Exact initial-size cap: growth cannot escape the cumulative
                    # budget, and cancellation is polled between bounded reads.
                    if get_audio_file_sha256(entry.path, limit=size, cancel_check=cancel_check)[0] in wants:
                        matches.append(entry.path)
                except ExportCancelled:
                    raise
                except (OSError, ValueError) as error:
                    raise ValueError("Retained-source search could not inspect every candidate; restore the source filename or re-upload.") from error
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError("Multiple retained EPUB files match this source provenance; refusing to guess. Resolve the duplicate retained files first.")
    raise ValueError(_retained_epub_missing_message(
        source_txt, uploads_dir, saved_chain_state,
        source_file_missing=source_file_missing))


# Saved metadata and run manifests nest about six containers deep. A deeper
# document is refused at read time, so the saved-metadata rewrite never
# re-serializes one near the recursion limit. Without this bound the only
# limit is the decoder's, which runs about two stack frames deeper than that
# write (#2459).
_MAX_JSON_DOCUMENT_DEPTH = STATE_MAX_JSON_DEPTH


def _read_bounded_json_document(path, cancel_check):
    """-> (document, error). ``error`` is None for an absent candidate.

    Read failures are reported by the caller (Rule 8) instead of being shaped
    like "this book recorded no normalizations". A parse failure here covers
    every way ``json.loads`` can reject the bytes: invalid UTF-8, invalid JSON,
    recursion beyond the decoder's limit, and a plain ``ValueError`` such as
    CPython's integer-string conversion limit for an oversized number. An
    object that nests deeper than ``_MAX_JSON_DOCUMENT_DEPTH`` is refused too.
    """
    from project_scope_files import capture_scope_file

    target = Path(path)
    try:
        _facts, raw = capture_scope_file(
            target.parent, target.name, limit=16 * 1024**2,
            include_bytes=True, cancel_check=cancel_check)
    except (OSError, ValueError) as error:
        return None, f"cannot be read ({error.__class__.__name__})"
    if raw is None:
        return None, None
    try:
        doc = loads_bounded(raw)
    except JSONDepthError:
        return None, f"nests deeper than {_MAX_JSON_DOCUMENT_DEPTH} levels"
    except (ValueError, RecursionError) as error:
        # UnicodeDecodeError and json.JSONDecodeError are ValueErrors, and the
        # integer-string conversion limit raises a plain ValueError, so every
        # decoder rejection is reported as unreadable rather than escaping.
        return None, f"is not valid JSON ({error.__class__.__name__})"
    if not isinstance(doc, dict):
        return None, "is not a JSON object"
    return doc, None


def _get_bounded_file_sha256(path, cancel_check):
    """Digest a file through the same bounded no-follow capture as its metadata."""
    from project_scope_files import capture_scope_file

    target = Path(path)
    _facts, raw = capture_scope_file(
        target.parent, target.name, limit=16 * 1024**2,
        include_bytes=True, cancel_check=cancel_check)
    if raw is None:
        raise OSError("file is missing")
    return hashlib.sha256(raw).hexdigest()


def _get_three_pass_binding_error(doc, source_txt, strip_front_matter=None):
    """Why a complete three-pass manifest does not describe this book, or None.

    The book may have been generated with or without front-matter stripping;
    either prepared text is this source. A caller that already knows the book's
    recorded policy passes it first. Preparation stops at the first policy that
    matches, so a book without removable front matter (both policies produce
    the same text) is prepared once per export/save call instead of twice.
    """
    if doc.get("status") != "complete":
        return "generation is not complete"
    completion = doc.get("completion")
    if not isinstance(completion, dict):
        return "completion record is missing"
    script_sha256 = completion.get("script_sha256")
    if not isinstance(script_sha256, str) or _HEX64_RE.fullmatch(script_sha256) is None:
        return "completion record is not bound to a script"
    fingerprint = doc.get("fingerprint")
    if not isinstance(fingerprint, dict):
        return "source fingerprint is missing"
    expected = fingerprint.get("source_sha256")
    if not isinstance(expected, str) or _HEX64_RE.fullmatch(expected) is None:
        return "source fingerprint is invalid"
    if not isinstance(source_txt, str) or not source_txt:
        return "the current source is unavailable"
    policies = (True, False)
    if type(strip_front_matter) is bool:
        policies = (strip_front_matter, not strip_front_matter)
    try:
        from three_pass_generate import get_prepared_source
        for policy in policies:
            book, _report = get_prepared_source(
                source_txt, strip_front_matter=policy,
                report=lambda message: None)
            if hashlib.sha256(book.encode("utf-8")).hexdigest() == expected:
                return None
    except (OSError, ValueError) as error:
        return f"the current source cannot be read ({error.__class__.__name__})"
    return "the manifest belongs to a different source"


def _get_generation_quality_binding_error(doc, source_txt):
    """Why a complete single-pass quality manifest does not describe this book, or None."""
    if doc.get("status") != "complete":
        return "generation is not complete"
    artifact = doc.get("completion_artifact")
    if (not isinstance(artifact, dict) or type(artifact.get("version")) is not int
            or artifact["version"] != 1):
        return "completion artifact is missing or invalid"
    output_sha256 = artifact.get("output_sha256")
    if not isinstance(output_sha256, str) or _HEX64_RE.fullmatch(output_sha256) is None:
        return "completion artifact is not bound to an output"
    expected = artifact.get("input_sha256")
    if not isinstance(expected, str) or _HEX64_RE.fullmatch(expected) is None:
        return "completion artifact is not bound to a source"
    if not isinstance(source_txt, str) or not source_txt:
        return "the current source is unavailable"
    try:
        from script_selection_binding import _source_digest
        actual = _source_digest(source_txt)
    except (OSError, ValueError) as error:
        return f"the current source cannot be read ({error.__class__.__name__})"
    if actual != expected:
        return "the manifest belongs to a different source"
    return None


def _get_saved_meta_binding_error(doc, source_txt, cancel_check):
    """Why saved-script ``.meta.json`` records do not belong to this saved script."""
    expected = doc.get("source_normalizations_script_sha256")
    if not isinstance(expected, str) or _HEX64_RE.fullmatch(expected) is None:
        return "records are not bound to the saved script"
    try:
        actual = _get_bounded_file_sha256(source_txt, cancel_check)
    except (OSError, ValueError) as error:
        return f"the saved script cannot be read ({error.__class__.__name__})"
    if actual != expected:
        return "the records belong to a different saved script"
    return None


def get_recorded_source_normalizations(script_path, source_txt=None, cancel_check=None,
                                      strip_front_matter=None):
    """Read recorded preprocessing normalizations from completed generation metadata.

    Checks the active three-pass manifest, the single-pass generation-quality
    manifest, and (for a loaded saved script) its ``.meta.json`` companion,
    using bounded no-follow reads. Records are accepted only when the metadata
    is complete AND bound to the current book: the three-pass source
    fingerprint, the single-pass completion artifact's input digest, or the
    saved script's recorded byte digest. ``strip_front_matter`` is the book's
    own recorded preparation policy when the caller already knows it; the
    three-pass check tries it first to avoid preparing the whole source under
    the other policy. Anything absent, incomplete, unreadable or bound to
    another source returns ``[]`` so callers fail closed on any unrecorded
    text difference; a present but rejected candidate is logged rather than
    silently treated as "no records" (Rule 8).
    """
    from generate_script import get_generation_quality_path
    from script_recovery_facts import three_pass_manifest_path

    saved_script_name = _saved_script_source_name(source_txt)
    candidates = []
    if saved_script_name is None and isinstance(script_path, str) and script_path:
        candidates.append((three_pass_manifest_path(script_path), "three_pass"))
        candidates.append((get_generation_quality_path(script_path), "quality"))
    if saved_script_name is not None:
        candidates.append((os.path.splitext(saved_script_name)[0] + ".meta.json", "saved"))
    for path, kind in candidates:
        doc, error = _read_bounded_json_document(path, cancel_check)
        if error is not None:
            logger.warning("Recorded source normalizations unavailable from %s: %s", get_safe_file_name(path), error)
            continue
        if doc is None:
            continue
        changes = doc.get("source_normalizations")
        if not isinstance(changes, list):
            continue
        if not changes:
            return []
        if kind == "three_pass":
            error = _get_three_pass_binding_error(doc, source_txt, strip_front_matter)
        elif kind == "quality":
            error = _get_generation_quality_binding_error(doc, source_txt)
        else:
            error = _get_saved_meta_binding_error(doc, source_txt, cancel_check)
        if error is not None:
            logger.warning("Ignoring recorded source normalizations from %s: %s", get_safe_file_name(path), error)
            continue
        return changes
    return []


def get_running_generation_source_normalizations(source_txt, expected_source_sha256=None):
    """Recorded normalizations for a generation that is still running.

    A mid-run snapshot has a checkpoint but no completed manifest, so it
    cannot read stored evidence. Recompute it through the same preprocessing
    authority generation used. ``expected_source_sha256`` fences the read to
    the selection the snapshot route captured, so bytes that change between
    that capture and this read are refused instead of recorded under stale
    coordinates.
    """
    from three_pass_generate import get_prepared_source_with_preprocessing
    _book, _report, preprocessing = get_prepared_source_with_preprocessing(
        source_txt, report=lambda message: None,
        expected_source_sha256=expected_source_sha256)
    return preprocessing["source_normalizations"]


def get_saved_script_normalization_metadata(recorded_normalizations, script_bytes):
    """The ``.meta.json`` fields carrying recorded source normalizations.

    One producer for every saved-script writer (Rule 15): the digest binds the
    records to the exact script bytes stored beside them, so a copied or
    replaced ``.meta.json`` cannot authorize normalizations for another script.
    """
    if not recorded_normalizations:
        return {}
    return {
        "source_normalizations": list(recorded_normalizations),
        "source_normalizations_script_sha256": hashlib.sha256(script_bytes).hexdigest(),
    }


def get_refreshed_saved_script_metadata(script_path, script_bytes, *, cancel_check=None):
    """-> rewritten ``.meta.json`` bytes for a saved script about to be replaced.

    Every path that rewrites ``scripts/<name>.json`` keeps its companion
    ``.meta.json``. Without refreshing it, ``source_normalizations_script_sha256``
    would name the previous bytes and the recorded normalizations would be
    dropped. Reads the records from the current companion (validated against
    the script bytes still on disk) and rebinds them to ``script_bytes`` through
    the one producer above (Rule 15). A companion with neither normalization
    field nor authorized records is left byte-identical. Returns None when the
    book has no ``.meta.json``; a companion that is unreadable, is not a JSON
    object, nests deeper than ``_MAX_JSON_DOCUMENT_DEPTH``, or cannot be parsed
    — invalid UTF-8, invalid JSON, recursion beyond the decoder limit, or a
    plain ``ValueError`` such as an oversized integer — is left unchanged and
    reported in the log, so the rewrite still proceeds and the stale companion
    keeps failing closed at read time. A parseable companion
    is re-serialized the way Save writes it (ASCII-escaped), so a value such as
    a hand-edited lone-surrogate escape round-trips instead of failing the write.
    """
    meta_path = os.path.splitext(script_path)[0] + ".meta.json"
    doc, error = _read_bounded_json_document(meta_path, cancel_check)
    if doc is None:
        if error is not None:
            logger.warning("Saved script metadata cannot be refreshed: %s: %s",
                           get_safe_file_name(meta_path), error)
        return None
    recorded = get_recorded_source_normalizations(
        None, script_path, cancel_check=cancel_check)
    if (not recorded and "source_normalizations" not in doc
            and "source_normalizations_script_sha256" not in doc):
        # Nothing to carry or retire: leave the companion byte-identical.
        return None
    doc = dict(doc)
    doc.pop("source_normalizations", None)
    doc.pop("source_normalizations_script_sha256", None)
    doc.update(get_saved_script_normalization_metadata(recorded, script_bytes))
    return json.dumps(doc, indent=2).encode("utf-8")


def _locate_retained_epub(manager, cancel_check, source_txt=None, *, uploads_dir):
    """Return (retained_bytes, source_txt_path) verifying provenance hashes.

    ``source_txt`` may be the snapshot-captured original for the build;
    otherwise it is read from state.json. Either way the retained bytes
    are hash-verified against the publication capture (origin sha) and
    the build uses those in-memory bytes — the retained file is never
    re-read after this point. That is the immutable-provenance guard:
    later mutation of the retained file cannot change the built EPUB,
    and the snapshot separately guards the original TXT identity.

    ``uploads_dir`` is required and lets a loaded saved script reach the
    retained EPUB, which lives in the upload folder rather than beside the
    script (#2349). A verified saved-book binding is preferred first; the upload
    search is the bounded fallback when that chain is missing or no longer
    current.
    """
    from publication_source import get_publication_source_capture
    if source_txt is None:
        state_doc, state_error = _read_bounded_json_document(
            os.path.join(manager.root_dir, "state.json"), cancel_check)
        if state_error is not None:
            raise ValueError(f"Book state {state_error}; cannot locate retained EPUB.")
        state = state_doc or {}
        source_txt = state.get("input_file_path")
    if not isinstance(source_txt, str) or not source_txt:
        raise ValueError("No source book is selected. Select a book that came from an EPUB upload.")
    captured = get_publication_source_capture(source_txt)
    if captured is None or captured.get("binding_status") != "current":
        # Wording comes from the upload route's own check, not from a
        # retained-locating walk: a missing terminal source still lets an
        # identical re-upload reattach the saved book (#2355 gate 2).
        reattachment_state, source_file_missing = _saved_book_reattachment_state(
            manager.root_dir, source_txt, cancel_check)
        raise ValueError(_stale_source_provenance_message(
            source_txt, uploads_dir,
            companion_present=captured is not None,
            saved_chain_state=reattachment_state,
            source_file_missing=source_file_missing))
    origins = captured["document"].get("candidates", [])
    if not origins:
        raise ValueError("This book did not come from an EPUB upload; EPUB read-aloud needs the retained source EPUB.")
    wants = {row["origin"]["sha256"] for row in origins}
    # One shared lookup for the build and both Editor sites (#2355): a saved
    # script's binding may name the canonical retained EPUB first, but the
    # origin hashes remain the final authority and a missing or mismatching
    # candidate still falls back to the hash-gated upload scan. The returned
    # bytes are the immutable provenance used for the build.
    _, retained_bytes = get_verified_retained_epub(
        source_txt, wants, cancel_check, data_dir=manager.root_dir,
        uploads_dir=uploads_dir, read_bytes=True)
    # Script text staleness: extracted TXT must still hash to the binding.
    from project_scope_files import capture_scope_file, MAX_SCRIPT_BYTES
    source_path = Path(source_txt)
    source_facts, _ = capture_scope_file(
        source_path.parent.resolve(), source_path.name,
        limit=MAX_SCRIPT_BYTES, cancel_check=cancel_check)
    if not source_facts['exists'] or source_facts['sha256'] != captured["document"]["binding"]["sha256"]:
        raise ValueError("Source text changed since upload; mappings would be stale.")
    return retained_bytes, source_txt

"""Shared bootstrap helpers for Alexandria Atheris fuzz harnesses.

These harnesses live under tools/fuzz/ (outside app/tests/) so unittest
discovery never collects or runs them. They are Linux-only and require
`app/requirements-fuzz.txt` (`atheris==3.1.0`).
"""
from __future__ import annotations

from collections.abc import Callable
import functools
import os
from pathlib import Path
import signal
import sys
import tempfile
import types
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = REPO_ROOT / "app"
CORPUS_ROOT = Path(__file__).resolve().parent / "corpus"

_ZIPFILE_PATH = Path(zipfile.__file__).resolve()

# Keep instrumentation scoped to the target importer/normalizer modules so
# startup stays fast (~1 s) and coverage feedback stays focused instead of
# instrumenting FastAPI, Pydantic, NumPy, or stdlib networking.
EPUB_INSTRUMENT_MODULES = [
    "ruijerd_epub_text_import",
    "routers.script",
    "epub_package",
    "epub_extraction_report",
    "ruby_text",
    "alexandria_alignment",
    "nanahoshi_alignment_text_match",
    "nanahoshi_epub_html_flow",
    "nanahoshi_epub_text_decode",
    "nanahoshi_epub_markup_cleanup",
    "nanahoshi_epub_navigation_text",
    "source_normalization",
]

TXT_INSTRUMENT_MODULES = [
    "source_encoding",
    "ruijerd_epub_text_import",
    "routers.script",
    "three_pass_generate",
    "sylphiette_three_pass_settings",
    "sylphiette_cast_context",
    "sylphiette_segment_step",
    "sylphiette_annotate_steps",
    "sylphiette_segment_cut_plan",
    "sylphiette_three_pass_checkpoint",
    "sylphiette_three_pass_preflight",
    "dialogue_spans",
    "aisha_quote_conventions",
    "lucy_quote_marks",
    "lucy_quote_shapes",
    "lucy_inch_marks",
    "lucy_quote_pairing",
    "lucy_reply_attribution",
    "lucy_paired_spans",
    "aisha_dash_dialogue",
    "repair_source_encoding",
    "script_preflight",
    "zenith_text_normalization",
    "zenith_source_index",
    "zenith_contained_duplicates",
    "zenith_duplicate_checks",
    "silent_word_characters",
    "speech_text",
    "orsted_chapter_export_plan",
    "orsted_chapter_headings",
    "orsted_chunk_builder",
    "utils",
    "source_normalization",
]

PARITY_INSTRUMENT_MODULES = [
    "ruijerd_epub_text_import",
    "routers.script",
    "epub_package",
    "epub_extraction_report",
    "ruby_text",
    "alexandria_alignment",
    "nanahoshi_alignment_text_match",
    "nanahoshi_epub_html_flow",
    "nanahoshi_epub_text_decode",
    "nanahoshi_epub_markup_cleanup",
    "nanahoshi_epub_navigation_text",
]


def configure_sys_path() -> None:
    """Expose app/ and repo root without requiring callers to set PYTHONPATH."""
    for entry in (str(APP_DIR), str(REPO_ROOT)):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def _corpus_has_inputs(path: Path) -> bool:
    """Find inputs in a corpus directory and its subdirectories."""
    try:
        return any((Path(directory) / name).is_file()
                   for directory, _, names in os.walk(path) for name in names)
    except OSError:
        return False


def default_fuzz_argv(argv: list[str], *, corpus_name: str,
                      timeout_seconds: int = 5,
                      rss_limit_mb: int = 2048,
                      max_len: int = 65536) -> list[str]:
    """Build libFuzzer argv with safe defaults unless the caller overrides them.

    libFuzzer requires ``-flag=value`` syntax (single dash, equals sign). Space-
    separated flags such as ``-max_total_time 60`` are rejected instead of
    silently treating ``60`` as a corpus directory.

    When the caller does not pass any positional corpus directory or replay
    file, libFuzzer receives a fresh temporary scratch directory first followed
    by the checked-in seed directory, so newly discovered units are written to
    the scratch directory and never dirty ``tools/fuzz/corpus/``.

    An explicit positional corpus that contains no files would otherwise start
    libFuzzer from an empty corpus: fuzzed bytes almost never parse as a ZIP
    container, so coverage stays far below what the synthetic seeds reach. When
    every positional corpus directory is empty (and no replay file was passed),
    the checked-in seed directory is appended read-only after it, so the run
    still enters ordinary EPUB/TXT parsing and the explicit directory remains
    the writable output. If the checked-in seed corpus is also missing or empty,
    the run prints a warning that coverage will be limited instead of silently
    pretending the empty corpus is representative.

    ``atheris.Fuzz()`` terminates the process inside libFuzzer, so Python
    ``atexit`` handlers and ``finally`` blocks after it never run: the scratch
    directory is deliberately left behind and its path is printed so a local
    run can be cleaned up by hand. CI always passes an explicit corpus
    directory (see ``.github/workflows/fuzz.yml``) and leaves nothing behind.
    """
    if not argv:
        args: list[str] = ["fuzz"]
    else:
        args = [argv[0]]

    flags: set[str] = set()
    positional_args: list[str] = []
    after_double_dash = False

    for idx, arg in enumerate(argv[1:], start=1):
        if after_double_dash:
            positional_args.append(arg)
            args.append(arg)
            continue
        if arg == "--":
            after_double_dash = True
            args.append(arg)
            continue
        if arg in ("-h", "-help", "--help"):
            flags.add("-help")
            args.append("-help=1")
            continue
        if arg.startswith("-"):
            if "=" not in arg:
                next_arg = argv[idx + 1] if idx + 1 < len(argv) else None
                hint = (
                    f"{arg.lstrip('-')}={next_arg}"
                    if next_arg is not None and not next_arg.startswith("-")
                    else f"{arg.lstrip('-')}=<value>"
                )
                raise SystemExit(
                    f"Invalid libFuzzer flag {arg!r}: libFuzzer requires '-flag=value' "
                    f"syntax (use '-{hint}' instead of space-separated arguments)."
                )
            if arg.startswith("--"):
                raise SystemExit(
                    f"Invalid libFuzzer flag {arg!r}: libFuzzer requires single-dash "
                    f"'-flag=value' syntax (use '-{arg.lstrip('-')}' instead)."
                )
            flags.add(arg.split("=", 1)[0])
            args.append(arg)
        else:
            positional_args.append(arg)
            args.append(arg)

    if "-timeout" not in flags:
        args.append(f"-timeout={timeout_seconds}")
    if "-rss_limit_mb" not in flags:
        args.append(f"-rss_limit_mb={rss_limit_mb}")
    if "-max_len" not in flags:
        args.append(f"-max_len={max_len}")

    seed_dir = CORPUS_ROOT / corpus_name
    if "-help" not in flags and not positional_args:
        if seed_dir.is_dir():
            scratch = tempfile.mkdtemp(prefix=f"aa2-fuzz-{corpus_name}-")
            print(
                f"aa2-fuzz: writing grown corpus units to {scratch} "
                "(remove it when done; atheris.Fuzz does not run atexit handlers)",
                file=sys.stderr,
            )
            # First corpus directory receives new inputs; seed_dir stays read-only.
            args.append(scratch)
            args.append(str(seed_dir))
    elif "-help" not in flags:
        # A replay file is a single input, not a corpus directory: leave it alone.
        replaying = any(Path(arg).is_file() for arg in positional_args)
        if not replaying and not any(_corpus_has_inputs(Path(arg)) for arg in positional_args):
            if _corpus_has_inputs(seed_dir):
                print(
                    f"aa2-fuzz: explicit corpus {', '.join(positional_args)} is empty; "
                    f"adding checked-in synthetic seeds from {seed_dir} so the run "
                    "still reaches ordinary parsing",
                    file=sys.stderr,
                )
                # Appended last, so the first explicit corpus stays writable.
                args.append(str(seed_dir))
            else:
                print(
                    f"aa2-fuzz: WARNING explicit corpus {', '.join(positional_args)} "
                    f"is empty and checked-in seed corpus {seed_dir} is missing or "
                    "empty; libFuzzer will start from an empty corpus, so coverage "
                    "will be limited",
                    file=sys.stderr,
                )
    return args


def _traceback_frames(exc: BaseException) -> list[types.TracebackType]:
    frames: list[types.TracebackType] = []
    tb = exc.__traceback__
    while tb is not None:
        frames.append(tb)
        tb = tb.tb_next
    return frames


def _resolved_path(filename: str) -> Path | None:
    if not filename or filename.startswith("<"):
        return None
    try:
        return Path(filename).resolve()
    except OSError:
        return None


# Known-bug and stdlib-refusal filters below match the *throwing* function by
# source file and function name, plus the exception type. They deliberately do
# not decode CPython bytecode at ``tb.tb_lasti``: opcode names and call layouts
# differ across interpreter versions (``LOAD_METHOD`` is gone in 3.12,
# ``CALL_METHOD`` in 3.13), and Atheris rewrites the code objects it
# instruments, so an instruction window is a CPython-3.10-only assumption.
# Each filtered function has one reachable failure site, so file+function+type
# is exactly as narrow there while staying portable across CPython versions and
# Atheris instrumentation. The #2367/#2368/#2370/#2375/#2377 exemptions are
# retired: those fixes are now in the harness, so a recurrence must crash it.
def _is_zipfile_frame(tb: types.TracebackType) -> bool:
    return _resolved_path(tb.tb_frame.f_code.co_filename) == _ZIPFILE_PATH


def is_expected_zip_runtime_error(exc: RuntimeError) -> bool:
    """Return whether a RuntimeError is stdlib zipfile's encrypted/compression refusal."""
    msg = str(exc).lower()
    if not ("encrypted" in msg or "password" in msg or "compression" in msg):
        return False
    frames = _traceback_frames(exc)
    if not frames:
        return False
    last = frames[-1]
    return (
        _is_zipfile_frame(last)
        and last.tb_frame.f_code.co_name in ("open", "__init__", "_check_compression")
    )


def is_expected_missing_member_key_error(exc: KeyError) -> bool:
    """Return whether a KeyError is stdlib zipfile.ZipFile.getinfo's missing-member refusal."""
    if not (bool(exc.args) and isinstance(exc.args[0], str) and "There is no item named" in exc.args[0]):
        return False
    frames = _traceback_frames(exc)
    if not frames:
        return False
    last = frames[-1]
    return _is_zipfile_frame(last) and last.tb_frame.f_code.co_name == "getinfo"


def is_expected_zip_bz2_error(exc: OSError) -> bool:
    """Return whether OSError is stdlib bz2's corrupt-stream error during zipfile decompression."""
    if "Invalid data stream" not in str(exc):
        return False
    frames = _traceback_frames(exc)
    if not frames:
        return False
    last = frames[-1]
    return _is_zipfile_frame(last) and last.tb_frame.f_code.co_name == "_read1"


def is_expected_zip_filename_unicode_error(exc: UnicodeError) -> bool:
    """Return whether UnicodeDecodeError is stdlib zipfile rejecting corrupt UTF-8 header filenames."""
    if not isinstance(exc, UnicodeDecodeError):
        return False
    frames = _traceback_frames(exc)
    if not frames:
        return False
    last = frames[-1]
    return _is_zipfile_frame(last) and last.tb_frame.f_code.co_name in ("_RealGetContents", "open")


# A ZIP whose central directory points at a negative/out-of-range member
# offset makes the underlying file object's seek() raise ValueError ("negative
# seek value -N" / "seek out of range") from inside zipfile's read path. That
# is stdlib's malformed-archive refusal, the same class as BadZipFile, not an
# application failure: the upload route already answers it with HTTP 400.
_ZIP_CORRUPT_OFFSET_VALUE_ERROR_PREFIXES = (
    "negative seek value ",
    "seek out of range",
)


def is_expected_zip_value_error(exc: BaseException) -> bool:
    """Return whether ValueError is stdlib zipfile/BytesIO's corrupt-offset refusal."""
    if not isinstance(exc, ValueError):
        return False
    if not str(exc).startswith(_ZIP_CORRUPT_OFFSET_VALUE_ERROR_PREFIXES):
        return False
    frames = _traceback_frames(exc)
    if not frames:
        return False
    return _is_zipfile_frame(frames[-1])


# ---------------------------------------------------------------------------
# Documented ValueError refusals.
#
# ValueError is far too broad to catch wholesale: a planted
# `raise ValueError("planted-unexpected-valueerror")` in the code under test
# would be swallowed and the harness would report success. Each tuple below is
# the closed set of refusal messages the fuzzed production functions document,
# matched by prefix so the dynamic suffix (spine index, resource path, parser
# reason) does not matter. Anything else is a genuine unexpected ValueError and
# must crash the harness.
# ---------------------------------------------------------------------------

# alexandria_alignment.validate_epub_archive: archive admission before parsing.
_ARCHIVE_ADMISSION_VALUE_ERROR_PREFIXES = (
    "captured EPUB archive must be bytes",
    "EPUB archive exceeds the 512 MB input limit",
    "EPUB archive has an entry with an empty filename",
    "EPUB archive has too many entries",
    "EPUB archive expands beyond 256 MB",
    "EPUB archive has an excessive expansion ratio",
    "EPUB archive entry is a symbolic link: ",
    "EPUB archive entry is encrypted: ",
    "EPUB archive entry has an unsupported compression method: ",
)

# parse_epub_xml and the shared markup decoder can both raise these refusals.
_MARKUP_VALUE_ERROR_PREFIXES = (
    # Both an unreadable declaration with invalid UTF-8 and a legacy
    # declaration contradicted by strict UTF-8 start with this prefix.
    "EPUB resource declares ",
    # alexandria_alignment.get_epub_markup_refusal's documented refusals
    # (#2448): EPUB 3.3 forbids UTF-32, XML 1.0 forbids a leading U+0000, and
    # a BOM-first UTF-16 member that decodes to U+0000 is not well-formed; a
    # whole BOM-less UTF-16 member cut mid code unit is malformed UTF-16
    # (review 6 NIT-2). All may be raised at a package member
    # (container/OPF) as well as inside the per-resource wrapper below.
    "EPUB resource is UTF-32 encoded",
    "EPUB resource is not well-formed: it starts with U+0000",
    # Covers embedded U+0000 and other C0 controls named by code point.
    "EPUB resource is not well-formed: it contains U+",
    "EPUB resource is malformed UTF-16",
    "EPUB resource looks mostly UTF-8 but declares ",
    # A lone surrogate is named for itself (#2654), and bytes a usable or
    # absent declaration's codec cannot decode are refused by codec instead
    # of being narrated as U+FFFD (#2449).
    "EPUB resource is not well-formed: it contains an unpaired UTF-16 surrogate",
    "EPUB resource is not valid ",
)

_EXTRACT_VALUE_ERROR_PREFIXES = _ARCHIVE_ADMISSION_VALUE_ERROR_PREFIXES + _MARKUP_VALUE_ERROR_PREFIXES + (
    "EPUB exceeds source upload limit",
    "Invalid EPUB: duplicate manifest id ",
    # Missing spine manifest items or archive members (#2324, #2325).
    "Missing EPUB spine resource at spine index ",
    # EpubNamespaceGuard stops a container or OPF with huge namespace names (#4192).
    "EPUB resource has XML namespace names beyond the safe size",
)

_HTML_LIMIT_VALUE_ERROR_PREFIXES = (
    "EPUB HTML chapter exceeds tag count limit",
    "EPUB HTML chapter exceeds nesting depth limit",
)

# extract_epub_text's per-spine-resource wrapper (app/routers/script.py). The
# prefix alone is not a refusal: an unexpected ValueError from anywhere in the
# XHTML extraction try block is wrapped in it too, so acceptance also requires
# the documented inner message as ``__cause__``.
_MALFORMED_RESOURCE_VALUE_ERROR_PREFIX = "Malformed EPUB resource at spine index "
_EXTRACT_RESOURCE_VALUE_ERROR_PREFIXES = (
    "EPUB resource declares ",
    "invalid Unicode: ",
    "invalid XML: ",
    "invalid XML while ",
    "unclosed <",
    # alexandria_alignment.get_epub_markup_refusal (#2448, review 6 NIT-2).
    "EPUB resource is UTF-32 encoded",
    "EPUB resource is not well-formed: it starts with U+0000",
    "EPUB resource is not well-formed: it contains U+0000",
    # A BOM-less UTF-16 member whose real text contains another C0 control is
    # named for that control (review 7 NIT-D).
    "EPUB resource is not well-formed: it contains U+",
    "EPUB resource is malformed UTF-16",
    "EPUB resource looks mostly UTF-8 but declares ",
    # A lone surrogate is named for itself (#2654), and bytes a usable or
    # absent declaration's codec cannot decode are refused by codec instead
    # of being narrated as U+FFFD (#2449).
    "EPUB resource is not well-formed: it contains an unpaired UTF-16 surrogate",
    "EPUB resource is not valid ",
) + _HTML_LIMIT_VALUE_ERROR_PREFIXES

# Only the throwing function can issue its own package refusals. In particular,
# a parser error that looks like a ZIP entry refusal must still reach Atheris.
_COMPRESSION_ERROR = "Invalid EPUB package member: unsupported or unavailable compression method"
_XML_ENCODING_ERRORS = frozenset({
    "XML declaration is not at the start of the document",
    "XML declaration does not end within the read limit",
    "multi-byte encodings are not supported",
})
_UNUSABLE_XML_ENCODING_PREFIX = "XML declaration names an unusable encoding: "
_PACKAGE_REFUSALS = {
    "get_epub_package": {
        "Invalid EPUB: no rootfile found in container.xml",
        "Invalid EPUB: container.xml declares an unknown encoding",
        "Invalid EPUB: package document declares an unknown encoding",
        "Invalid EPUB: container.xml: XML declaration is not at the start of the document",
        "Invalid EPUB: package document: XML declaration is not at the start of the document",
    },
    "read_member": {"Invalid EPUB package member", "Unsafe EPUB package member"},
    "_validate_zip_member_entry": {_COMPRESSION_ERROR},
    "_read_bounded_zip_member": {
        _COMPRESSION_ERROR,
        "Invalid EPUB package member: invalid size",
        "EPUB package XML exceeds the review limit",
        "EPUB package XML exceeds the review limit or changed",
    },
}

# alexandria_alignment.load_epub: archive admission, manifest ID validation,
# then spine and markup refusals. This reader has its own call path.
_LOAD_EPUB_VALUE_ERROR_PREFIXES = _ARCHIVE_ADMISSION_VALUE_ERROR_PREFIXES + (
    "EPUB spine references missing document: ",
    "EPUB has no readable spine documents",
    "Invalid EPUB: duplicate manifest id ",
    "Invalid EPUB: manifest item is missing href",
    "Invalid EPUB: package document is missing ",
    # A second fault beside the damaged Sigil attribute (#4618).
    "Invalid EPUB: package document is not well-formed XML: ",
    "Invalid EPUB: META-INF/container.xml has no root element",
    # The checks of the container and the package before EbookLib reads them (#4430).
    "EPUB resource has XML namespace names beyond the safe size",
    "EPUB resource declares ",
    # alexandria_alignment.get_epub_markup_refusal (#2448, review 6 NIT-2).
    "EPUB resource is UTF-32 encoded",
    "EPUB resource is not well-formed: it starts with U+0000",
    "EPUB resource is not well-formed: it contains U+0000",
    # A BOM-less UTF-16 member whose real text contains another C0 control is
    # named for that control (review 7 NIT-D).
    "EPUB resource is not well-formed: it contains U+",
    "EPUB resource is malformed UTF-16",
    "EPUB resource looks mostly UTF-8 but declares ",
    # A lone surrogate is named for itself (#2654), and bytes a usable or
    # absent declaration's codec cannot decode are refused by codec instead
    # of being narrated as U+FFFD (#2449).
    "EPUB resource is not well-formed: it contains an unpaired UTF-16 surrogate",
    "EPUB resource is not valid ",
) + _HTML_LIMIT_VALUE_ERROR_PREFIXES


_EPUB_TEXT_IMPORT = APP_DIR / "ruijerd_epub_text_import.py"
_SCRIPT = APP_DIR / "routers" / "script.py"
_ALIGNMENT = REPO_ROOT / "alexandria_alignment.py"
_HTML_FLOW = REPO_ROOT / "nanahoshi_epub_html_flow.py"
_TEXT_DECODE = REPO_ROOT / "nanahoshi_epub_text_decode.py"
_MARKUP_CLEANUP = REPO_ROOT / "nanahoshi_epub_markup_cleanup.py"
_PACKAGE = APP_DIR / "epub_package.py"
_TEXT_DECODE_SITES = {"_decode_epub_markup_text", "_decode_bomless_utf16_markup_text"}
_MARKUP_CLEANUP_SITES = {"_decode_epub_markup_checked"}
_RESOURCE_SITES = {
    _EPUB_TEXT_IMPORT: {"_ensure_skipped_elements_closed", "_omit_xml_ignored_subtrees"},
    _HTML_FLOW: {"_raise_html_limit"},
    _TEXT_DECODE: _TEXT_DECODE_SITES,
    _MARKUP_CLEANUP: _MARKUP_CLEANUP_SITES | {
        "cut_xml_subtrees", "_xml_start_tag_end", "processing_instruction",
        "start_element", "end_element"},
}
_EXTRACT_SITES = {
    _EPUB_TEXT_IMPORT: {"extract_epub_text"},
    _TEXT_DECODE: _TEXT_DECODE_SITES | {"_refuse"},
    _MARKUP_CLEANUP: _MARKUP_CLEANUP_SITES,
    _ALIGNMENT: {"validate_epub_archive", "validate_epub_manifest_ids"},
}
_LOAD_SITES = {
    _HTML_FLOW: {"_raise_html_limit"},
    _TEXT_DECODE: _TEXT_DECODE_SITES | {
        "_refuse", "check_epub_element_namespaces", "check_epub_metadata_names"},
    _MARKUP_CLEANUP: _MARKUP_CLEANUP_SITES,
    _ALIGNMENT: {"validate_epub_archive", "validate_epub_manifest_ids",
                 "_load_container", "_load_manifest", "_require_package_element", "_load_epub",
                 "_read_epub_opf"},
}


def _get_epub_refusal_site(exc):
    """Match the throwing function, never a caller that happens to wrap it."""
    frames = _traceback_frames(exc)
    if not frames:
        return None, None
    code = frames[-1].tb_frame.f_code
    return _resolved_path(code.co_filename), code.co_name


def _is_epub_refusal_site(exc, sites):
    path, function = _get_epub_refusal_site(exc)
    return function in sites.get(path, ())


def _is_expected_package_refusal(function, exc):
    # Import only after Atheris has instrumented the target modules.
    import epub_package

    message = str(exc)
    if message in _PACKAGE_REFUSALS.get(function, ()):
        return True
    if function == "_validate_zip_member_entry":
        # Container and OPF errors omit the name. Navigation errors include it.
        subject, _, reason = message.rpartition(": ")
        if reason not in {"encrypted", "symlink", "directory", "not a regular file"}:
            return False
        prefix = "Unsafe EPUB archive member: "
        return subject == "Unsafe EPUB package member" or (subject.startswith(prefix) and subject != prefix)
    if function == "_read_bounded_zip_member":
        # The default navigation reader names the byte limit.
        limit = f"Invalid EPUB package member: exceeds {epub_package.MAX_EPUB_XML_MEMBER_BYTES}-byte limit"
        return message in (limit, limit + " or changed")
    if function in {"get_epub_navigation_omissions", "validate_retained_member_name"}:
        return (isinstance(exc, epub_package.UnsafeEpubMember)
                and message == f"Unsafe EPUB archive member: {exc.member}")
    if function == "resolve":
        return (isinstance(exc, epub_package.EpubAmbiguousResourceError)
                and message.startswith("Ambiguous EPUB resource"))
    if function == "parse_epub_xml":
        # A package refusal keeps the original parser exception as its cause.
        if isinstance(exc, epub_package.EpubXmlEncodingError):
            return (
                message in _XML_ENCODING_ERRORS
                or (message.startswith(_UNUSABLE_XML_ENCODING_PREFIX)
                    and message != _UNUSABLE_XML_ENCODING_PREFIX)
            )
        return (isinstance(exc, epub_package.EpubMarkupRefusal)
                and message.startswith(_MARKUP_VALUE_ERROR_PREFIXES))
    return False


def is_expected_epub_extract_value_error(exc: BaseException) -> bool:
    """Return whether a ValueError is a documented extract_epub_text refusal.

    The per-resource wrapper is accepted only when its ``__cause__`` is one of
    the documented markup or parser messages; an unexpected ValueError
    from the extraction try block is wrapped in the same prefix and must still
    crash the harness.

    Beyond the production messages, the stdlib zipfile corrupt-offset refusal
    is accepted: it is a malformed-archive refusal like ``BadZipFile`` (raised
    from ``zipfile``'s read path, and the upload route already answers it with
    HTTP 400), not an unexpected extractor failure.
    """
    if not isinstance(exc, ValueError):
        return False
    path, function = _get_epub_refusal_site(exc)
    if path == _PACKAGE:
        return _is_expected_package_refusal(function, exc)
    message = str(exc)
    if message.startswith(_MALFORMED_RESOURCE_VALUE_ERROR_PREFIX):
        cause = exc.__cause__
        return (
            path == _EPUB_TEXT_IMPORT and function == "extract_epub_text"
            and isinstance(cause, ValueError)
            and str(cause).startswith(_EXTRACT_RESOURCE_VALUE_ERROR_PREFIXES)
            and _is_epub_refusal_site(cause, _RESOURCE_SITES)
        )
    return ((message.startswith(_EXTRACT_VALUE_ERROR_PREFIXES)
             and function in _EXTRACT_SITES.get(path, ()))
            or is_expected_zip_value_error(exc))


def is_expected_load_epub_value_error(exc: BaseException) -> bool:
    """Return whether a ValueError is a documented load_epub refusal."""
    if not isinstance(exc, ValueError):
        return False
    message = str(exc)
    # The name is empty for a rootfile with full-path="".
    if message.startswith('Unsafe EPUB package member: '):
        return _is_epub_refusal_site(exc, {_ALIGNMENT: {'_get_epub_package_path'}})
    if message in ('EPUB package XML exceeds the size limit',
                   'EPUB package XML exceeds the size limit or changed'):
        return _is_epub_refusal_site(exc, {_PACKAGE: {'_read_bounded_zip_member'}})
    if message.startswith('Unsafe EPUB archive member: '):
        return (
            _is_epub_refusal_site(exc, {_ALIGNMENT: {'read_file'}})
            or (message in ('Unsafe EPUB archive member: directory',
                            'Unsafe EPUB archive member: not a regular file')
                and _is_epub_refusal_site(exc, {_PACKAGE: {'_validate_zip_member_entry'}}))
        )
    if message.startswith('EPUB package has too many attributes or namespace names: '):
        return _is_epub_refusal_site(exc, {_ALIGNMENT: {'_check_opf_attribute_budget'}})
    return ((message.startswith(_LOAD_EPUB_VALUE_ERROR_PREFIXES)
             and _is_epub_refusal_site(exc, _LOAD_SITES))
            or is_expected_zip_value_error(exc))


def share_html5_helper() -> None:
    """Read the ``text/html`` chapters of all inputs in one helper process (#4425).

    The app starts a process for each book, because a damaged page can crash or
    fill it. A fuzzed book has one or two short chapters, so a target spent most
    of its time in process starts. Call this after the instrumented imports.

    Only a process that answered its last page reads another input. If a process
    from an earlier input fails, a new one reads the page again, so the result
    of an input does not depend on the inputs before it.
    """
    # Import only after Atheris has instrumented the target modules.
    import epub_html5

    process = epub_html5._Helper
    idle = []

    class SharedHelper:
        def __init__(self):
            self._is_reused = bool(idle)
            self._helper = idle.pop() if idle else process()
            self._answered = False

        def get_answer(self, *page):
            is_reused, self._is_reused, self._answered = self._is_reused, False, False
            try:
                answer = self._helper.get_answer(*page)
            except Exception:
                if not is_reused:
                    raise
                self._helper.close()
                self._helper = process()
                answer = self._helper.get_answer(*page)
            self._answered = True
            return answer

        def close(self):
            if self._answered:
                self._answered = False
                idle.append(self._helper)
            else:
                self._helper.close()

    epub_html5._Helper = SharedHelper


def disarm_alarm_on_crash(target: Callable[[bytes], None]) -> Callable[[bytes], None]:
    """Disarm libFuzzer's alarm timer before an uncaught crash leaves the target.

    With ``-timeout=N``, libFuzzer runs an ``ITIMER_REAL`` interval timer that
    delivers ``SIGALRM`` periodically. When an uncaught exception triggers Python
    teardown before libFuzzer writes the crash artifact, a ``SIGALRM`` arriving
    during teardown kills the process with exit code 142 and loses the crash file
    (#3919). Disarming ``ITIMER_REAL`` only on exception propagation preserves
    normal timeout detection for slow or hanging inputs.
    """
    @functools.wraps(target)
    def wrapped(data: bytes) -> None:
        try:
            target(data)
        except BaseException:
            if hasattr(signal, "setitimer") and hasattr(signal, "ITIMER_REAL"):
                signal.setitimer(signal.ITIMER_REAL, 0)
            raise

    return wrapped


def require_linux() -> None:
    if sys.platform != "linux":
        raise SystemExit(f"Atheris fuzz harnesses are Linux-only (current platform: {sys.platform})")


def set_headless_env() -> None:
    """Prevent accidental GPU/network probing when importing app modules."""
    os.environ.setdefault("ALEXANDRIA_GPU_LOCK_HELD", "0")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("ROCR_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

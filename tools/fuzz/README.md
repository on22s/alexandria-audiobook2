# Atheris Fuzzing for EPUB and TXT Importers

Linux-only, coverage-guided fuzz harnesses using [Atheris](https://github.com/google/atheris) (`atheris==3.1.0`, pinned in `app/requirements-fuzz.txt`, with prebuilt wheels for Python 3.12, 3.13 and 3.14).

These harnesses live outside `app/tests/` so `unittest discover` never collects or runs them.

## Harnesses

1. **`fuzz_epub_raw.py`** — Raw-byte fuzzing of `routers.script.extract_epub_text(..., archive_bytes=data, include_report=True, include_navigation_only=True)` plus report vs non-report text parity.
2. **`fuzz_epub_structured.py`** — Structure-aware EPUB fuzzing via `atheris.FuzzedDataProvider`, building a valid ZIP (`mimetype`, `META-INF/container.xml`, OPF manifest/spine, nav/NCX, XHTML/HTML chapters) and mutating attributes, properties, encodings, XML prologs, markup, anchors, and text.
3. **`fuzz_txt_import.py`** — Raw-byte fuzzing of the TXT decoding, newline/invisible normalization, and preflight pipeline (`source_encoding.get_decoded_source_text`, `get_normalized_source_newlines`, `routers.script.normalize_extracted_text`, `three_pass_generate.prepare_source_text`).
4. **`fuzz_epub_alignment_parity.py`** — Structure-aware parity fuzzing comparing `alexandria_alignment.load_epub` against `routers.script.extract_epub_text` on navigation-document skipping decisions (PR #2348 parity).

The three EPUB targets call `_common.share_html5_helper()`. The app starts a new
process for the `text/html` chapters of each book (`epub_html5.py`). A fuzzed
book has one or two short chapters, so a target spent most of its time in
process starts (#4425). The targets read all inputs in one process, and start a
new one after a failure. `app/tests/test_epub_html5_helper.py` tests the process
for each book.

## Running locally (Linux, Python 3.12 or newer)

Install the pinned fuzz dependency into `app/env` (never into `app/requirements.txt`):

```bash
app/env/bin/python -m pip install -r app/requirements-fuzz.txt
```

Run any harness directly with libFuzzer `-flag=value` options (space-separated forms like `-max_total_time 60` are rejected with an error). When no positional corpus directory is passed, the harness automatically writes newly discovered inputs into a fresh temporary scratch directory while reading the checked-in seeds under `tools/fuzz/corpus/` read-only. `atheris.Fuzz()` exits inside libFuzzer, so `atexit` handlers and `finally` blocks never run: the harness prints the scratch directory path on startup and leaves it behind for you to remove (CI passes an explicit corpus directory instead):

```bash
app/env/bin/python tools/fuzz/fuzz_epub_structured.py \
  -max_total_time=600 -print_final_stats=1
```

Or pass an explicit scratch corpus and artifact directory (as `.github/workflows/fuzz.yml` does) to retain grown corpus units or crash artifacts after the run:

```bash
SCRATCH=$(mktemp -d /var/tmp/aa2-fuzz.XXXXXX)
mkdir -p "$SCRATCH/corpus" "$SCRATCH/artifacts"
cp tools/fuzz/corpus/epub_structured/* "$SCRATCH/corpus/"
app/env/bin/python tools/fuzz/fuzz_epub_structured.py \
  -max_total_time=600 -print_final_stats=1 \
  -artifact_prefix="$SCRATCH/artifacts/" "$SCRATCH/corpus"
```

`tools/fuzz/.gitignore` also ignores stray `crash-*`, `timeout-*`, `oom-*`, `slow-unit-*`, `fuzz*.log`, and locally grown 40-hex libFuzzer corpus files under `tools/fuzz/corpus/*/`.

An explicitly passed corpus directory is normally used as-is. If every
positional corpus directory is empty (for example a fresh `mktemp -d` that was
never populated),
the harness appends the checked-in `tools/fuzz/corpus/<target>/` seeds read-only
after it and prints a notice, so the run still reaches ordinary EPUB/TXT parsing
while the explicit directory remains the writable output. If the checked-in
seed directory is also missing or empty, the harness prints a warning that
libFuzzer starts from an empty corpus and coverage will be limited. A positional
path that is a file is treated as a replay input and never gets seeds added.

To replay a single crash artifact:

```bash
app/env/bin/python tools/fuzz/fuzz_epub_raw.py /path/to/crash-artifact
```

## Exception filters

The harnesses ignore only exceptions that the fuzzed production code documents
as malformed-input refusals; everything else crashes the run:

- The #2367, #2368, #2370, #2375, and #2377 exemptions were retired in #2438.
  The multi-token navigation fix retires the #2371 exemption. A recurrence now
  fails the harness.
- **`ValueError` refusals** are scoped to the documented message prefixes from
  `validate_epub_archive`, `get_epub_package`, `decode_epub_markup` and
  `extract_epub_text` (including the `#2375` malformed-package refusals and the
  `#2368` strict-UTF-8 fallback refusal), plus the stdlib `zipfile`
  corrupt-offset refusal. `LookupError`/multi-byte `ValueError` encoding
  refusals no longer escape: `epub_package.parse_epub_xml` maps both to
  `EpubXmlEncodingError`, which every reader handles as its documented
  malformed-input refusal or fallback.
- **ZIP/XML refusal exceptions** (`BadZipFile`, `ET.ParseError`, stdlib
  ZIP `RuntimeError`/`KeyError`/`OSError`/`UnicodeError` paths) are scoped to
  the exact stdlib `zipfile`/`ElementTree` frame; `UnicodeError` is always
  caught before `ValueError`.

## Seed corpus

`tools/fuzz/corpus/` contains small **synthetic** seed inputs only (including minimized synthetic regression seeds for bugs discovered by Atheris). Never place user data or copyrighted book text here.

`tools/fuzz/corpus/epub_raw/` includes both #2375 arms
(`regression_2375_opf_unknown_xml_encoding.epub`,
`regression_2375_container_unknown_xml_encoding.epub`), the multi-byte variants
`regression_2375_container_multibyte_xml_encoding.epub` (#2375) and
`regression_2370_nav_multibyte_xml_encoding.epub` (#2370), plus
`regression_2368_embedded_null_encoding.epub` (NUL inside the declared codec
name), `regression_2377_ipv6_manifest_href.epub` (a manifest `href` of
`http://[`, which makes `urlsplit` raise `ValueError: Invalid IPv6 URL`),
`seed_corrupt_zip_central_directory.epub` (a ZIP member offset that makes
stdlib `BytesIO.seek` refuse with `ValueError`), and
`seed_corrupt_zstandard_member.epub` (a damaged Zstandard member, which Python
3.14 refuses with `ZstdError`, and older versions with `NotImplementedError`).

`tools/fuzz/corpus/epub_structured/` includes `seed_05_chapter_decode.bin`, a
synthetic input whose generated EPUB has a spine chapter that reaches the XHTML
decode (`get_epub_xhtml_text` → `alexandria_alignment.decode_epub_markup`) and
chapter decoding (the original `seed_01`/`seed_04`
only exercise container/OPF handling because their generated chapters are
absent or non-HTML).

`tools/fuzz/corpus/epub_parity/` includes the #2350 regression seeds
`regression_2350_non_nav_linear_no.bin` (a non-navigation nav-candidate spine
document with `linear="no"`, which extraction used to narrate while
`load_epub` skipped it) and `regression_2350_non_linear_chapter.bin` (two
`linear="no"` story chapters). The target fails if either reader emits a
story chapter sentinel for the second seed.

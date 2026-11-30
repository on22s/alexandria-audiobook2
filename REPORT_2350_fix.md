# EPUB non-linear spine documents are not narrated (#2350)

## Summary

Text extraction narrated every HTML spine document. Read-aloud and
`alexandria_alignment.load_epub` skipped documents marked `linear="no"`, so a
book with a non-navigation `linear="no"` document produced a script with text
its read-aloud EPUB had no document for. The mapping then failed or could place
audio against the wrong chapter.

Extraction now makes the same decision as read-aloud and `load_epub`. One shared
predicate in `app/epub_package.py` answers "is this spine item linear?", and
extraction records the skip as a spine row with reason
`non_linear_spine_item`.

## Pin

- Base: `origin/main` at `cf842f1acf30e19069b1186c89e8bcb455567d0f`.
  The branch started at `0b377d3f4e49d88d685bdebf545078e4570780b5` and was
  rebased onto the later main after #2513 merged.
- Branch: `t3/fix-2350-epub-spine`
- Code and tests commit: `4483792ce`
- The report is a follow-up commit on the same branch.

## Decision

`epub_package.is_linear_spine_item` returns true unless the `itemref` carries
the exact value `linear="no"`. A missing attribute, `yes`, and any other
(invalid) value are linear. This matches the interpretation `load_epub` and
read-aloud already used.

| Spine entry | Extraction | `load_epub` | Read-aloud |
|---|---|---|---|
| HTML navigation document, in the spine | Skipped, `navigation_document` | Skipped | No overlay |
| HTML document, `linear="no"` | Skipped, `non_linear_spine_item` | Skipped | No overlay, document bytes kept |
| HTML document, linear | Narrated | Narrated | Overlay built |
| `linear="no"` with a missing member | Refuses | Refuses | Refuses |
| `linear="no"` with an ambiguous member | Refuses | Refuses | Refuses |

The non-linear entry is resolved before it is skipped. A missing or ambiguous
archive member therefore keeps the same refusal and the same spine index as a
linear entry. A non-linear HTML document still counts as a declared text
document for the navigation-only classification, so a book with a nav and only
non-linear chapters is not reported as navigation-only.

## Reproduce

A synthetic EPUB 3 with spine `chapter1, notes (linear="no"), chapter2`.
Before the fix:

```text
EXTRACTED: 'Chapter one words.\n\nChapter two words.\n\nChapter three words.'
READALOUD REFUSED: No unambiguous synchronization for spine text:
  'Chapter three words.' (no exact contiguous normalized coverage;
  first difference after 'chapter': EPUB 'three', spoken 'two', at audio chunk 2)
```

After the fix:

```text
EXTRACTED: 'Chapter one words.\n\nChapter three words.'
READALOUD OK: 2
SMIL: ['OPS/one.smil', 'OPS/three.smil']
```

The notes document is still present in the exported EPUB, but it has no SMIL
overlay. `tests/test_epub_non_linear_spine.py` builds the fixture from synthetic
sentences and asserts extraction, alignment and read-aloud agree on the
narrated chapters.

## Checks

Run from `app/` with the project interpreter:

```bash
python -m unittest tests.test_epub_non_linear_spine \
  tests.test_epub_navigation_document tests.test_epub_readaloud \
  tests.test_epub_extraction_report tests.test_epub_captured_bytes \
  tests.test_epub_package tests.test_improvement_content_integrity \
  tests.test_alignment_regressions tests.test_epub_hidden_attribute
```

Result on the rebased base: 309 tests, OK. The new module contributes 12 tests.
It covers the reproduction, missing and explicit linear settings, in-spine
navigation, order and manifest membership, missing and ambiguous members,
malformed `linear` values, a normal book, a stale saved script, and parity
between extraction, alignment and the exported read-aloud.

Fuzz parity seeds:

```bash
python tools/fuzz/fuzz_epub_alignment_parity.py \
  tools/fuzz/corpus/epub_parity/*.bin
```

All eight replay inputs execute without a crash. Two seeds are new for #2350:

- `regression_2350_non_nav_linear_no.bin` is the pre-fix disagreement. With the
  old extraction decision forced on, it raises
  `Parity disagreement: extract_epub_text narrated non-nav spine item ...
  linear='no'`. With the fix it passes.
- `regression_2350_non_linear_chapter.bin` makes parity mode generate a
  non-linear story chapter.

The parity harness no longer exempts `linear="no"`, and parity mode now
generates `chapter_linear="no"`.

Derived files: `tools/regen_derived.sh` reports no drift, and
`app/tests/unit_test_inventory.json` includes the 12 new test identities.

`./ready.sh` regenerated the derived files, compiled the tree, and ran the
local unit gate: 17,778 tests, 0 failures, 0 errors, 2 skips. The gate reports
failure because both skips are the same host limitation, not a test failure:

```text
tests.test_book_state_transaction.BookStateTransactionTests.test_linux_generation_distinguishes_a_reused_inode_number
  (protocol='v3') skipped: filesystem does not report inode generations
  (protocol='v4') skipped: filesystem does not report inode generations
```

The verifier allows skips only on a native Windows shard. On this host's
`/tmp`, `get_book_file_generation` returns `None`, so the test skips before its
assertion. The `/home` filesystem reports a generation but does not reuse the
inode after unlink and rewrite, so it cannot reach the assertion there either.
`git diff cf842f1ac..HEAD` is empty for
`app/tests/test_book_state_transaction.py`, `app/book_state_transaction.py` and
`app/books.py`, so the skip predates this branch. The same run's 0 failures and
0 errors are the relevant signal for this change.

## Overlap with open PRs

- #2506 (`t3/align-html-spine-selection`) changes `alexandria_alignment.py`
  and edits the same #2350 exemption block in
  `tools/fuzz/fuzz_epub_alignment_parity.py`. No landing order is required. If
  #2506 lands first, rebase this branch, delete the remaining
  `spec.nav_linear != "no"` exemption lines, and keep #2506's removal of
  `canonical_xhtml_nav`. If this lands first, #2506's harness hunks conflict
  textually and resolve the same way.
- #2512 (`t3/epub-scene-pause-repair`) edits `app/routers/script.py` inside
  `_HTMLTextExtractor`, not the spine loop. Both changes can merge.
- #2513 (`t3/fix-issue-2409`) merged into the base before this draft was
  rebased. It changes `alexandria_alignment.py` hidden handling only.
- `app/tests/unit_test_inventory.json` overlaps with all three. It is a derived
  file and the merge hooks rebuild it.

The branches for #2506, #2512 and #2513 were not modified.

## Limits

- The shared rule reads only the exact EPUB value `no`. Uppercase `No`, `NO`,
  an empty value, and unknown values stay linear. This preserves the old
  behavior of read-aloud and `load_epub`; the change does not widen the EPUB
  vocabulary.
- A script saved before this fix still contains the non-linear document's text.
  Read-aloud now fails closed because that text has no document to map against.
  It does not silently drop or move the audio. The book must be re-imported to
  get a script that matches.
- This covers EPUB input parsing, not audio placement quality. The tests use
  synthetic, public-domain-safe fixtures and run on CPU. No real book, browser
  layout, model, or listening check is claimed.
- `alexandria_alignment.load_epub` still reads the spine through EbookLib. #2506
  widens which HTML media types it reads; it keeps the same `linear == 'no'`
  skip, so the parity claim holds after that change.

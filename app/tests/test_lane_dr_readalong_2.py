"""Regression and property tests for DR-ReadAlong-2 (#4721, #4745, #4797).

Synthetic fixtures only. Covers:
- #4721: numbered TOC entries matching split chapter headings, linear-time
  _ADDRESS_WORD matching on repeated web addresses, and contents lists whose
  first title repeats across parts without stripping story text.
- #4745: read-along EPUB export tolerating inline-image dashes/alt text (#4711)
  and rejoined drop-capital initials (#4713) in chunk-timed and aligned modes
  while keeping pre-fix scripts working and refusing genuine mismatches.
- #4797: split-title printed notices beside advert introductions, residual
  publisher credit/disclaimer layouts, and the three boundary coverage gaps
  (Ltd trademark suffix, 12-credit gap boundary, two-letter lowercase threshold
  after catalog notes).
"""
import io
import re
import sys
import time
import unicodedata
import unittest
import xml.etree.ElementTree as ET
import zipfile

from hypothesis import example, given, strategies as st
from PIL import Image

import source_normalization as sn
from epub_readaloud import (
    SMIL_NS,
    build_epub_readaloud,
    get_entries_to_align,
    validate_epub_readaloud,
)
from generate_script import get_preprocessed_source
from ruijerd_epub_text_import import extract_epub_text
from source_normalization import strip_publisher_matter
from tests import hypothesis_profile
from tests.test_epub_hidden_attribute import make_epub
from tests.test_epub_readaloud import _put_member
from tests.test_epub_readaloud_title_prefix import _make_epub as _make_multi_epub
from tests.test_epub_readaloud_removed_pages import (
    CHAPTERS,
    RIGHTS as EPUB_RIGHTS,
    _book as _removed_book,
    _get_highlights,
    _get_skipped,
    _get_spoken,
)
from tests.test_readaloud_source_normalization import (
    _extract_and_normalize,
    _make_entries_from_texts,
)
from tests.test_source_prep_clean_text import STORY
from tests.test_source_prep_front_pages import get_chapters

BODY = "\n\n".join(STORY)
RIGHTS = ["Copyright © 2025 Gull Press", "All rights reserved.", "ISBN 9780000000000"]


def _picture(width=48, height=10, fmt="PNG"):
    stream = io.BytesIO()
    Image.new("RGB", (width, height)).save(stream, format=fmt)
    return stream.getvalue()


def _inline_book(body, label="Opening", **options):
    return make_epub(body, toc_links=[("ch1.xhtml", label)] if label else [], **options)


def _build_readaloud(raw, texts, *, qwen, **options):
    entries, aligned = _make_entries_from_texts(texts)
    if qwen:
        for entry, row in zip(entries, aligned, strict=True):
            nfc = unicodedata.normalize("NFC", entry["prepared_text"])
            if nfc != entry["prepared_text"]:
                words = re.findall(r"[\w']+", nfc.replace("’", "'"))
                row["tokens"] = [
                    {"text": word, "start_time": i * 0.2, "end_time": (i + 1) * 0.2}
                    for i, word in enumerate(words)
                ]
    output, report = build_epub_readaloud(
        retained_epub_bytes=raw,
        audio_bytes=b"\xff\xfbmp3",
        audio_filename="audiobook.mp3",
        script_entries=entries,
        aligned_rows=aligned if qwen else None,
        **options,
    )
    validate_epub_readaloud(output)
    return output, report


def _extract_paragraphs(raw):
    text = extract_epub_text("book.epub", archive_bytes=raw)
    return [line for line in text.splitlines() if line.strip()]


class Issue4721SourceNormalizationTests(unittest.TestCase):
    """#4721: numbered TOC split headings, _ADDRESS_WORD backtracking, repeated first TOC title."""

    def strip(self, paragraphs, *, strip_contents=True):
        source = "\n\n".join(paragraphs)
        text, report = strip_publisher_matter(source, strip_contents=strip_contents)
        self.assertEqual(text, get_preprocessed_source(source, strip_front_matter=strip_contents)[0])
        return text.strip().split("\n\n"), report

    def test_numbered_toc_entries_match_split_chapter_headings(self):
        toc = ["Contents", "I. THE GATE", "II. THE ROAD", "III. ACROSS THE MOOR"]
        for sep in ("\n\n", "\n", " "):
            body = [
                part
                for num, title in (("I.", "THE GATE"), ("II.", "THE ROAD"), ("III.", "ACROSS THE MOOR"))
                for part in (
                    *(f"CHAPTER {num}{sep}{title}".split("\n\n")),
                    *(f"Mara walked past marker {num}.{i} on the moor. Nobody followed." for i in range(8)),
                )
            ]
            with self.subTest(sep=repr(sep)):
                got, report = self.strip([*toc, *body])
                self.assertEqual(body, got)
                self.assertEqual({"front_paragraphs": len(toc), "back_paragraphs": 0}, report)
                kept, kept_report = self.strip([*toc, *body], strip_contents=False)
                self.assertEqual([*toc, *body], kept)
                self.assertEqual({"front_paragraphs": 0, "back_paragraphs": 0}, kept_report)

    def test_numbered_toc_variants_match_split_body_headings(self):
        cases = (
            (
                ["1. The Gate", "2. The Road", "3. Across the Moor"],
                [("Chapter 1", "The Gate"), ("Chapter 2", "The Road"), ("Chapter 3", "Across the Moor")],
            ),
            (
                ["I.—THE GATE", "II.—THE ROAD", "III.—ACROSS THE MOOR"],
                [("CHAPTER I.", "THE GATE"), ("CHAPTER II.", "THE ROAD"), ("CHAPTER III.", "ACROSS THE MOOR")],
            ),
            (
                ["I. THE GATE .... 5", "II. THE ROAD .... 19", "III. ACROSS THE MOOR .... 37"],
                [("CHAP. I.", "THE GATE"), ("CHAP. II.", "THE ROAD"), ("CHAP. III.", "ACROSS THE MOOR")],
            ),
            (
                ["I. THE GATE", "II. ACROSS\nTHE MOOR", "III. THE SEA"],
                [("PART I.", "THE GATE"), ("PART II.", "ACROSS THE MOOR"), ("PART III.", "THE SEA")],
            ),
            (
                ["1) Dawn Harbor", "2) Night Watch", "3) Clear Water"],
                [("BOOK 1", "Dawn Harbor"), ("BOOK 2", "Night Watch"), ("BOOK 3", "Clear Water")],
            ),
        )
        for entries, headings in cases:
            body = [
                part
                for num, title in headings
                for part in (num, title, *(f"Tobin checked lantern {num}.{i} at dusk." for i in range(8)))
            ]
            with self.subTest(first=entries[0]):
                got, report = self.strip(["Contents", *entries, *body])
                self.assertEqual(body, got)
                self.assertEqual(1 + len(entries), report["front_paragraphs"])

    def test_numbered_toc_prefix_expansion_never_strips_bare_section_or_prose(self):
        # A bare section number "1" opening the story must not match "Chapter 1" later,
        # even when "Chapter 1" was omitted from the TOC.
        for toc, body in (
            (
                ["Contents", "Prologue", "Chapter 1", "Chapter 2"],
                ["1", *STORY[:6], *get_chapters(["Prologue", "Chapter 1", "Chapter 2"], size=6)],
            ),
            (
                ["Contents", "Prologue", "Chapter 1"],
                ["2", *STORY[:6], *get_chapters(["Prologue", "Chapter 1", "Chapter 2"], size=6)],
            ),
        ):
            with self.subTest(toc=toc):
                got, _ = self.strip([*toc, *body])
                self.assertEqual(body, got)

        # "I went home." starts with "I " and must stay a sentence line, not a numbered title.
        self.assertTrue(sn._is_sentence_line("I went home."))
        self.assertFalse(sn._is_numbered_title("I went home."))

        # Mismatched body titles must not be stripped.
        wrong_toc = ["It was dark.", "Contents", "I. THE GATE", "II. THE ROAD", "III. ACROSS THE MOOR"]
        wrong_body = [
            part
            for num, title in (("I.", "THE BAY"), ("II.", "THE HILL"), ("III.", "THE CLIFF"))
            for part in (f"CHAPTER {num}", title, *(f"Rain fell on stone {num}.{i}." for i in range(8)))
        ]
        got_wrong, report_wrong = self.strip([*wrong_toc, *wrong_body])
        self.assertEqual([*wrong_toc, *wrong_body], got_wrong)
        self.assertEqual({"front_paragraphs": 0, "back_paragraphs": 0}, report_wrong)

    def test_address_word_is_linear_on_repeated_web_addresses(self):
        # Direct loop over _ADDRESS_WORD reproduces the exponential backtracking
        # when URL and plain-domain branches overlap on www.*.com.
        loop_re = re.compile(rf"(?:[\s,:]+{sn._ADDRESS_WORD})*\Z", re.IGNORECASE)
        for label, payload in (
            ("www.a.com x30", " " + "www.a.com, " * 30 + "!"),
            ("www.a.com x100", " " + "www.a.com, " * 100 + "!"),
            ("www.a.com colon x100", " " + "www.a.com: " * 100 + "!"),
            ("www.a.com/a:Press x100", " " + "www.a.com/a:Press, " * 100 + "!"),
            ("https://a.com/a:Press x100", " " + "https://a.com/a:Press, " * 100 + "!"),
            ("a.com/a:Press x100", " " + "a.com/a:Press, " * 100 + "!"),
            ("www.a@b.com x100", " " + "www.a@b.com, " * 100 + "!"),
        ):
            with self.subTest(label=label):
                t0 = time.perf_counter()
                self.assertIsNone(loop_re.match(payload))
                self.assertLess(time.perf_counter() - t0, 0.25)

        # Verify through strip_publisher_matter as well.
        for count in (30, 100):
            notice = "All rights reserved. For permissions contact " + "www.a.com, " * count + "folded"
            t0 = time.perf_counter()
            got, _ = self.strip([notice, *STORY])
            self.assertEqual([notice, *STORY], got)
            self.assertLess(time.perf_counter() - t0, 0.25)

        # Valid rights notices with web addresses still match and strip cleanly.
        valid = (
            "All rights reserved. For permissions contact Lantern Press at "
            "www.a.com, https://lantern.example.com:80/a, lantern.example.com/a:Press, "
            "or contact@lantern.example.com."
        )
        got, report = self.strip(["Copyright", valid, *STORY])
        self.assertEqual(STORY, got)
        self.assertEqual({"front_paragraphs": 2, "back_paragraphs": 0}, report)

    def test_contents_list_continues_when_first_title_repeats_across_parts(self):
        cases = (
            ["Chapter 1", "Chapter 2", "Part Two", "Chapter 1", "Chapter 2"],
            ["Chapter 1", "Chapter 2", "Part Two", "Chapter 1", "Chapter 2", "Part Three", "Chapter 1", "Chapter 2"],
            ["Chapter 1", "Chapter 2", "Part Two", "Chapter 1", "Epilogue"],
            ["Chapter 1", "Chapter 2", "Part Two", "Chapter 1"],
            ["Chapter 1", "Chapter 2", "Chapter 1", "Chapter 2"],
            ["I", "II", "Part Two", "I", "II"],
        )
        for titles in cases:
            body = get_chapters(titles, size=6)
            with self.subTest(titles=titles):
                got, report = self.strip(["Contents", *titles, *body])
                self.assertEqual(body, got)
                self.assertEqual({"front_paragraphs": 1 + len(titles), "back_paragraphs": 0}, report)

        # Trailing newsletter label after repeated first title.
        titles = ["Chapter 1", "Chapter 2", "Part Two", "Chapter 1"]
        body = get_chapters(titles, size=6)
        got, report = self.strip(["Contents", *titles, "Harbor Newsletter", *body])
        self.assertEqual(body, got)
        self.assertEqual({"front_paragraphs": 2 + len(titles), "back_paragraphs": 0}, report)

    def test_combined_split_heading_and_repeated_first_toc_entry(self):
        toc = ["Contents", "I. THE GATE", "II. THE ROAD", "PART TWO", "I. THE GATE", "II. THE ROAD"]
        body = [
            "CHAPTER I.", "THE GATE", *(f"Mara watched gate 1.{i}." for i in range(6)),
            "CHAPTER II.", "THE ROAD", *(f"Mara walked road 1.{i}." for i in range(6)),
            "PART TWO", *(f"Winter arrived on day {i}." for i in range(6)),
            "CHAPTER I.", "THE GATE", *(f"Mara watched gate 2.{i}." for i in range(6)),
            "CHAPTER II.", "THE ROAD", *(f"Mara walked road 2.{i}." for i in range(6)),
        ]
        got, report = self.strip([*toc, *body])
        self.assertEqual(body, got)
        self.assertEqual({"front_paragraphs": len(toc), "back_paragraphs": 0}, report)

    def test_repeated_first_title_guard_never_strips_real_story_chapters(self):
        # 1. TOC only lists Part One; body has Part One + Part Two. Body Part One must stay.
        toc = ["Contents", "Chapter 1", "Chapter 2"]
        body = get_chapters(["Chapter 1", "Chapter 2", "Part Two", "Chapter 1", "Chapter 2"], size=6)
        got, report = self.strip([*toc, *body])
        self.assertEqual(body, got)
        self.assertEqual(len(toc), report["front_paragraphs"])

        # 2. Duplicated book (whole book twice in one file) with Chapter 1 / Chapter 2.
        book = get_chapters(["Chapter 1", "Chapter 2"], size=6)
        got_dup, report_dup = self.strip([*toc, *book, *toc, *book])
        self.assertEqual([*book, *toc, *book], got_dup)
        self.assertEqual(len(toc), report_dup["front_paragraphs"])

        # 3. Duplicated book with POV subheading ("MARA") or "Section 1" directly under every chapter.
        for sub1, sub2 in (("MARA", "TOBIN"), ("Section 1", "Section 1")):
            with self.subTest(sub1=sub1, sub2=sub2):
                sub_book = [
                    "Chapter 1", sub1, *(f"Mara watched lantern 1.{i}." for i in range(6)),
                    "Chapter 2", sub2, *(f"Tobin watched lantern 2.{i}." for i in range(6)),
                ]
                got_sub, report_sub = self.strip([*toc, *sub_book, *toc, *sub_book])
                self.assertEqual([*sub_book, *toc, *sub_book], got_sub)
                self.assertEqual(len(toc), report_sub["front_paragraphs"])

        # 4. Two-part book whose TOC only lists Part One, where Part One's Chapter 1 opens with
        # a non-sentence heading that also appears later (count guard <= seen[key]).
        non_sentence_body = [
            "Chapter 1", "Epilogue", *(f"Mara watched lantern 1.{i}." for i in range(6)),
            "Chapter 2", *(f"Tobin watched lantern 2.{i}." for i in range(6)),
            "Part Two", *(f"Winter arrived on day {i}." for i in range(6)),
            "Chapter 1", *(f"Mara watched lantern 3.{i}." for i in range(6)),
            "Chapter 2", *(f"Tobin watched lantern 4.{i}." for i in range(6)),
            "Epilogue", *(f"The harbor slept on day {i}." for i in range(6)),
        ]
        got_ns, report_ns = self.strip([*toc, *non_sentence_body])
        self.assertEqual(non_sentence_body, got_ns)
        self.assertEqual(len(toc), report_ns["front_paragraphs"])

    @given(
        parts=st.integers(2, 3),
        chapters=st.integers(2, 4),
        split_body=st.booleans(),
    )
    @example(parts=2, chapters=2, split_body=True)
    @example(parts=2, chapters=2, split_body=False)
    def test_multi_part_numbered_toc_strips_exact_list_without_losing_body(self, parts, chapters, split_body):
        roman = ("I", "II", "III", "IV")
        titles = ("THE GATE", "THE ROAD", "ACROSS THE MOOR", "THE SEA")
        toc = ["Contents"]
        body = []
        for part in range(1, parts + 1):
            if part > 1:
                toc.append(f"Part {part}")
                body.append(f"Part {part}")
                body.extend(f"Part {part} opened at dusk {i}." for i in range(4))
            for idx in range(chapters):
                toc.append(f"{roman[idx]}. {titles[idx]}")
                if split_body:
                    body.extend([f"CHAPTER {roman[idx]}.", titles[idx]])
                else:
                    body.append(f"{roman[idx]}. {titles[idx]}")
                body.extend(f"Mara walked mile {part}.{idx}.{i}." for i in range(4))
        got, report = self.strip([*toc, *body])
        self.assertEqual(body, got)
        self.assertEqual({"front_paragraphs": len(toc), "back_paragraphs": 0}, report)


class Issue4745ReadAloudInlineSyncTests(unittest.TestCase):
    """#4745: epub_readaloud tolerates #4711 inline images and #4713 drop-cap initials."""

    def test_wide_inline_image_dashes_export_in_both_modes_and_media_types(self):
        sentence = "Tomas carried the lamp—up all nine stairs."
        for media in ("application/xhtml+xml", "text/html"):
            for fmt in ("PNG", "JPEG", "GIF"):
                tag = f'<span><img alt="image" src="../Art/a%20rule.{fmt}#x"/></span>'
                raw = _put_member(
                    _inline_book(f"<p>Opening.</p><p>{sentence.replace('—', tag)} Then he rested.</p>", media_type=media),
                    f"Art/a rule.{fmt}",
                    _picture(fmt=fmt),
                )
                paragraphs = _extract_paragraphs(raw)
                self.assertEqual(["Opening.", f"{sentence} Then he rested."], paragraphs)
                for qwen in (False, True):
                    with self.subTest(media=media, fmt=fmt, qwen=qwen):
                        output, report = _build_readaloud(raw, paragraphs, qwen=qwen)
                        self.assertEqual(1, report["spine_documents"])
                        with zipfile.ZipFile(io.BytesIO(output)) as built:
                            xhtml = built.read("OEBPS/ch1.xhtml").decode("utf-8")
                            self.assertIn("<img", xhtml)

    def test_inline_image_alt_text_exports_in_both_modes(self):
        body = (
            "<p>Opening.</p>"
            '<p>We reached V<img alt="ō" src="dash.png"/>rn.</p>'
            '<p>Turn <img alt="left &amp; down"/> now.</p>'
            '<p>Take<img alt="the bridge"/>home.</p>'
            '<p>Wait<img alt="…" src="absent"/>then go.</p>'
        )
        raw = _put_member(_inline_book(body), "OEBPS/dash.png", _picture())
        paragraphs = _extract_paragraphs(raw)
        self.assertEqual(
            [
                "Opening.",
                "We reached Vōrn.",
                "Turn left & down now.",
                "Take the bridge home.",
                "Wait…then go.",
            ],
            paragraphs,
        )
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                output, report = _build_readaloud(raw, paragraphs, qwen=qwen)
                self.assertEqual(1, report["spine_documents"])
                with zipfile.ZipFile(io.BytesIO(output)) as built:
                    xhtml = built.read("OEBPS/ch1.xhtml").decode("utf-8")
                    self.assertEqual(4, xhtml.count("<img"))

    def test_rejoined_drop_capital_initials_export_in_both_modes(self):
        for media in ("application/xhtml+xml", "text/html"):
            body = (
                "<p><span>B</span> <span>EFORE THE STORM</span> came. We lit the fire.</p>"
                '<p><span class="dropcap">T</span>\n<span>he</span> lamp went out.</p>'
                "<p><span>W </span><span>HEN dawn</span> came we left.</p>"
            )
            raw = _inline_book(body, label="BEFORE THE STORM", media_type=media)
            paragraphs = _extract_paragraphs(raw)
            self.assertEqual(
                [
                    "BEFORE THE STORM came. We lit the fire.",
                    "The lamp went out.",
                    "WHEN dawn came we left.",
                ],
                paragraphs,
            )
            for qwen in (False, True):
                with self.subTest(media=media, qwen=qwen):
                    output, report = _build_readaloud(raw, paragraphs, qwen=qwen)
                    self.assertEqual(1, report["spine_documents"])
                    with zipfile.ZipFile(io.BytesIO(output)) as built:
                        smil = ET.fromstring(built.read("OEBPS/ch1.smil"))
                        pars = list(smil.iter(f"{{{SMIL_NS}}}par"))
                        self.assertEqual(4 if qwen else 3, len(pars))

    def test_cross_chapter_drop_cap_evidence_and_combining_accents_export(self):
        first = (
            '<p><span><b>“L</b></span>\u00a0<em>anterns</em>!”</p>'
            '<p><span class="initial">F</span> lint broke.</p>'
            '<p><span class="initial">E\u0301</span> clair tiede.</p>'
        )
        later = (
            "<p>We lit lanterns. We carried lanterns.</p>"
            "<p>Flint and flint. \u00c9clair and \u00e9clair.</p>"
        )
        raw = _make_multi_epub(
            {
                "first.xhtml": f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{first}</body></html>',
                "later.xhtml": f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{later}</body></html>',
            },
            [("first.xhtml", "Lanterns"), ("later.xhtml", "We lit lanterns")],
        )
        paragraphs = _extract_paragraphs(raw)
        self.assertEqual("“Lanterns!”", paragraphs[0])
        self.assertEqual("Flint broke.", paragraphs[1])
        self.assertEqual("E\u0301clair tiede.", paragraphs[2])
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                _output, report = _build_readaloud(raw, paragraphs, qwen=qwen)
                self.assertEqual(2, report["spine_documents"])

    def test_prefix_saved_scripts_still_export_alongside_corrected_scripts(self):
        cases = (
            ('Day<img src="line.png"/>night.', "Daynight.", "Day—night."),
            ('V<img alt="ō"/>rn.', "Vrn.", "Vōrn."),
            ("<span>B</span> <span>EFORE dawn.</span>", "B EFORE dawn.", "BEFORE dawn."),
        )
        for body, old_text, new_text in cases:
            raw = _put_member(_inline_book(f"<p>Opening.</p><p>{body}</p>"), "OEBPS/line.png", _picture())
            self.assertEqual(["Opening.", new_text], _extract_paragraphs(raw))
            for label, texts in (("pre-fix", ["Opening.", old_text]), ("corrected", ["Opening.", new_text])):
                for qwen in (False, True):
                    with self.subTest(body=body, label=label, qwen=qwen):
                        _build_readaloud(raw, texts, qwen=qwen)

    def test_combined_inline_image_drop_cap_span_group_removed_pages_and_normalizations(self):
        # 1. Combined drop-cap + inline image in one span group chunk.
        raw_span = _put_member(
            _inline_book(
                '<p><span>B</span> <span>EFORE dawn.</span></p><p>Day<img src="line.png"/>night.</p>',
                label="BEFORE dawn",
            ),
            "OEBPS/line.png",
            _picture(),
        )
        for qwen in (False, True):
            with self.subTest(case="span_group", qwen=qwen):
                _build_readaloud(raw_span, ["BEFORE dawn. Day—night."], qwen=qwen)

        # 2. Combined with #4720 removed rights page (including an inline image on the rights page!).
        rights_with_img = EPUB_RIGHTS.replace("All rights", 'All<img src="line.png"/>rights')
        chapters = {
            **CHAPTERS,
            "ch1.xhtml": (
                "<h1>The Lantern</h1>"
                "<p><span>B</span> <span>EFORE dawn</span> Mara lit the lamp.</p>"
                '<p>Day<img src="line.png"/>night she watched the quay.</p>'
                "<p>She counted nine boats.</p>"
            ),
        }
        raw_removed = _put_member(
            _removed_book([rights_with_img], [EPUB_RIGHTS], chapters=chapters),
            "OEBPS/line.png",
            _picture(),
        )
        spoken = _get_spoken(raw_removed)
        self.assertIn("BEFORE dawn", " ".join(spoken))
        self.assertIn("Day—night", " ".join(spoken))
        for qwen in (False, True):
            with self.subTest(case="removed_pages", qwen=qwen):
                _output, report = _build_readaloud(raw_removed, spoken, qwen=qwen)
                self.assertEqual(
                    [("front0.xhtml", "removed_from_source"), ("back0.xhtml", "removed_from_source")],
                    _get_skipped(report),
                )

        # 3. Combined with #2560 inserted TOC title prefix.
        raw_toc = _put_member(
            make_epub(
                '<p>Day<img src="line.png"/>night.</p><p id="s2">The storm broke.</p>',
                toc_links=[("ch1.xhtml#s2", "Part Two")],
            ),
            "OEBPS/line.png",
            _picture(),
        )
        for qwen in (False, True):
            with self.subTest(case="toc_prefix", qwen=qwen):
                _build_readaloud(raw_toc, ["Day—night.", "Part Two The storm broke."], qwen=qwen)

        # 4. Combined with #2440 recorded source_normalizations.
        repeated = " ".join(["Hello"] * 20)
        raw_norm = _put_member(
            _inline_book(f'<p>Day<img src="line.png"/>night.</p><p>“{repeated}?”</p>', label="Day—night"),
            "OEBPS/line.png",
            _picture(),
        )
        _extracted, normalized, changes = _extract_and_normalize(raw_norm)
        norm_lines = [line for line in normalized.splitlines() if line.strip()]
        for qwen in (False, True):
            with self.subTest(case="source_normalizations", qwen=qwen):
                _build_readaloud(raw_norm, norm_lines, qwen=qwen, source_normalizations=changes)

        # 5. get_entries_to_align succeeds on corrected EPUBs.
        entries, _ = _make_entries_from_texts(["BEFORE dawn. Day—night."])
        aligned_entries = get_entries_to_align(
            script_entries=entries,
            retained_epub_bytes=raw_span,
            audio_bytes=b"\xff\xfbmp3",
            audio_filename="audiobook.mp3",
        )
        self.assertEqual(entries, aligned_entries)

    def test_genuine_mismatches_and_unqualified_edits_still_refuse(self):
        # 1. Altered word beside valid inline image refuses with helpful diagnostic.
        raw_img = _put_member(_inline_book('<p>Day<img src="line.png"/>night.</p>', label="Day—night"), "OEBPS/line.png", _picture())
        for qwen in (False, True):
            with self.subTest(case="altered_word", qwen=qwen):
                with self.assertRaises(ValueError) as caught:
                    _build_readaloud(raw_img, ["Day—morning."], qwen=qwen)
                self.assertIn("'night'", str(caught.exception))
                self.assertIn("'morning'", str(caught.exception))

        # 2. Narrow image (47x10), missing image, truncated JPEG, display:block, hidden, pagebreak must NOT accept em-dash.
        truncated_jpg = _picture(fmt="JPEG")[:-2]
        disallowed_img_cases = (
            ("narrow", '<p>Day<img src="line.png"/>night.</p>', "OEBPS/line.png", _picture(47, 10)),
            ("missing", '<p>Day<img src="gone.png"/>night.</p>', None, None),
            ("truncated_jpg", '<p>Day<img src="line.jpg"/>night.</p>', "OEBPS/line.jpg", truncated_jpg),
            ("display_block", '<p>Day<img style="display: block" src="line.png"/>night.</p>', "OEBPS/line.png", _picture()),
            ("hidden", '<p>Day<img hidden="" src="line.png"/>night.</p>', "OEBPS/line.png", _picture()),
            ("aria_hidden", '<p>Day<span aria-hidden="true"><img src="line.png"/></span>night.</p>', "OEBPS/line.png", _picture()),
            ("pagebreak", '<p>Day<span role="doc-pagebreak"><img src="line.png"/></span>night.</p>', "OEBPS/line.png", _picture()),
            ("no_image", "<p>Daynight.</p>", None, None),
        )
        for name, body, member, payload in disallowed_img_cases:
            raw = _inline_book(body, label="Daynight")
            if member is not None:
                raw = _put_member(raw, member, payload)
            for qwen in (False, True):
                with self.subTest(case=name, qwen=qwen):
                    with self.assertRaises(ValueError):
                        _build_readaloud(raw, ["Day—night."], qwen=qwen)

        # 3. Wrong alt text refuses.
        raw_alt = _inline_book('<p>We reached V<img alt="ō"/>rn.</p>', label="We reached")
        for qwen in (False, True):
            with self.assertRaises(ValueError):
                _build_readaloud(raw_alt, ["We reached Varn."], qwen=qwen)

        # 4. Disallowed drop-cap joins must refuse.
        disallowed_dropcap_cases = (
            ("a_way", '<p><span class="initial">A</span> way home.</p><p>Away away away.</p>', ["Away home.", "Away away away."]),
            (
                "a_bout_styled",
                '<p><span class="initial">B</span> efore dawn.</p>'
                '<p><span class="initial">A</span> bout started.</p>'
                '<p>Before before about about.</p>',
                ["Before dawn.", "About started.", "Before before about about."],
            ),
            ("proper_name", "<p><span>B</span> Reed left.</p><p>Breed breed.</p>", ["BReed left.", "Breed breed."]),
            ("tie_vote", "<p><span>F</span> lint rolls.</p><p>Flint ends.</p>", ["Flint rolls.", "Flint ends."]),
            ("br_break", "<p><span>B</span><br/>EFORE dawn.</p>", ["BEFORE dawn."]),
            ("nel_control", "<p><span>B</span>\x85EFORE dawn.</p>", ["BEFORE dawn."]),
        )
        for name, body, bad_texts in disallowed_dropcap_cases:
            raw = _inline_book(body, label="Opening")
            for qwen in (False, True):
                with self.subTest(case=name, qwen=qwen):
                    with self.assertRaises(ValueError):
                        _build_readaloud(raw, bad_texts, qwen=qwen)

    @given(width=st.integers(4, 80), height=st.integers(4, 16))
    @example(width=19, height=4)
    @example(width=47, height=10)
    def test_inline_image_aspect_ratio_matches_import_exactly(self, width, height):
        raw = _put_member(
            _inline_book('<p>Opening.</p><p>Day<img src="glyph.png" alt="image"/>night.</p>', label="Opening"),
            "OEBPS/glyph.png",
            _picture(width, height),
        )
        wide = width * 4 >= height * 19
        self.assertEqual(["Opening.", "Day—night." if wide else "Daynight."], _extract_paragraphs(raw))
        if wide:
            _build_readaloud(raw, ["Opening.", "Day—night."], qwen=False)
            _build_readaloud(raw, ["Opening.", "Day—night."], qwen=True)
            _build_readaloud(raw, ["Opening.", "Daynight."], qwen=False)
        else:
            _build_readaloud(raw, ["Opening.", "Daynight."], qwen=False)
            with self.assertRaises(ValueError):
                _build_readaloud(raw, ["Opening.", "Day—night."], qwen=False)


class Issue4797SourceNormalizationFollowupsTests(unittest.TestCase):
    """#4797: split-title notices with intro, residual credits/disclaimers, and 3 boundary gaps."""

    def check(self, before, kept, after, option=True):
        source = "\n\n".join([*before, kept, *after])
        text, report = get_preprocessed_source(source, strip_front_matter=option)
        self.assertEqual(kept + ("\n\n" if after else ""), text)
        self.assertEqual(
            {"front_paragraphs": len(before), "back_paragraphs": len(after)},
            report["publisher_matter"],
        )

    def test_split_title_printed_notice_beside_advert_intro_is_kept(self):
        intro_ad = [
            "Thank you for buying this ebook.",
            "Sign up for our newsletter!",
            "https://example.org/join",
        ]
        for option in (True, False):
            for split_notice in (
                ["Mara read the notice:", "Harbor", "Newsletter", *intro_ad],
                ["Mara read the notice:", "The", "Harbor", "Newsletter", *intro_ad],
                ["Mara read the notice:", "Harbor", "Letter", *intro_ad],
                ["Mara read the notice —", "Harbor", "Newsletter", *intro_ad],
                ["Mara read the notice:\nHarbor", "Newsletter", *intro_ad],
            ):
                with self.subTest(split_notice=split_notice[:3], option=option):
                    self.check([], "\n\n".join([BODY, *split_notice]), RIGHTS, option)

            # Author signature above a complete multi-word advert title with intro still strips the advert.
            full_advert = [
                "Harbor Newsletter",
                "Thank you for buying this ebook, published by Gull Press.",
                "Sign up for our newsletter!",
                "https://example.org/join",
            ]
            for ending in ("On a cold, rainy spring day—", "With love:"):
                self.check([], "\n\n".join([BODY, "Afterword", ending, "Ada Moss"]), full_advert, option)

    def test_split_title_printed_notice_keeps_readaloud_highlights(self):
        ending = (
            "<p>Mara read the notice:</p>"
            "<p>Harbor</p>"
            "<p>Newsletter</p>"
            "<p>Thank you for buying this ebook.</p>"
            "<p>Sign up for our newsletter!</p>"
            "<p>https://example.org/join</p>"
        )
        raw = _removed_book(after=[ending, EPUB_RIGHTS])
        texts = _get_spoken(raw)
        self.assertIn("Newsletter", " ".join(texts))
        self.assertIn("Sign up for our newsletter!", " ".join(texts))
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                output, report = _build_readaloud(raw, texts, qwen=qwen)
                self.assertEqual([("back1.xhtml", "removed_from_source")], _get_skipped(report))
                highlights = " ".join(_get_highlights(output)["back0.xhtml"])
                self.assertIn("Newsletter", highlights)
                self.assertIn("Sign up for our newsletter!", highlights)

    def test_residual_publisher_credits_and_disclaimers_are_safely_trimmed(self):
        residual_pages = (
            [
                "This is a work of fiction. Names, characters, places, and incidents are the product of "
                "the author’s imagination or are used fictitiously.",
                "Copyright © 2025 by Gull Press, Inc.",
                "All rights reserved.",
                "Gull Press\n1745 Broadway, New York, NY 10019\nVisit our website at www.example.org",
                "Gull On is a division of Gull Press, Inc.",
                "The Gull Press colophon is a registered trademark of Gull Press, Inc.",
                "The publisher does not have any control over and does not assume any responsibility "
                "for author or third-party websites or their content.",
                "Cover design by Mira Moss and Ada Lake",
                "Book design by Mara Venn\nInterior design by Tobin Ash",
                "First published in the United States in 2025 by Gull Press, Inc.",
                "First printing, July 2025",
                "ISBN 978-1-234-56789-0",
            ],
            [
                "Copyright © 2025 by Gull Press, Ltd.",
                "Names, characters, places, and incidents are the product of the author's imagination "
                "or are used fictitiously. Any resemblance to actual persons, living or dead, is coincidental.",
                "If you purchased this book without a cover, you should be aware that this book is stolen property.",
                "P.O. Box 1234, Boston, MA 02110",
                "Cover art: Mira Moss",
                "Cover photograph by Ada Moss",
                "Typeset by Gull Studio",
                "First published by Gull Press, Ltd.",
                "ISBN 978-1-234-56789-0",
            ],
        )
        for page in residual_pages:
            for option in (True, False):
                with self.subTest(first=page[0][:40], option=option):
                    self.check(page, BODY, [], option)
                    self.check([], BODY, page, option)

        # Ordinary prose lookalikes must never be stripped.
        for prose in (
            "This is a work of fiction, Mara thought.",
            "Cover design by the harbor was slow work.",
            "Book design by moonlight made no sense.",
            "First edition was found in 2025.",
            "Published in May, she sold her books.",
            "Names, characters, places, and incidents in the harbor surprised her.",
            "The Gull Press colophon is what she remembered.",
        ):
            with self.subTest(prose=prose):
                self.check(
                    [],
                    "\n\n".join([BODY, RIGHTS[0], "12 Harbor Street", prose]),
                    RIGHTS[-1:],
                )

    def test_three_boundary_gaps_ltd_twelve_credits_and_two_letter_catalog_threshold(self):
        # 1. Ltd trademark suffix (with and without "registered"), plus negative lowercase suffix.
        for tm_line in (
            "The Gull On name and logo are trademarks of Gull Press, Ltd.",
            "The Gull On name and logo are registered trademarks of Gull Press, Ltd.",
        ):
            page = [
                "Copyright © 2025 by Gull Press, Ltd.",
                "All rights reserved.",
                "12 Harbor Street",
                "Boston, MA 02110",
                tm_line,
                "ISBN 978-1-234-56789-0",
            ]
            for option in (True, False):
                with self.subTest(tm_line=tm_line, option=option):
                    self.check(page, BODY, [], option)
                    self.check([], BODY, page, option)
        for bad_tm in (
            "The Gull On name and logo are trademarks of Gull Press, ltdx.",
            "The Gull On name and logo are trademarks of Gull Press, Harbor.",
        ):
            self.check([], "\n\n".join([BODY, RIGHTS[0], "12 Harbor Street", bad_tm]), RIGHTS[-1:])

        # 2. Exact 12-credit gap boundary: 12 credits bridge, 13 credits do not.
        twelve = [f"Edited by Editor {chr(64 + n)}" for n in range(1, 13)]
        thirteen = [f"Edited by Editor {chr(64 + n)}" for n in range(1, 14)]
        for option in (True, False):
            with self.subTest(boundary="12_vs_13", option=option):
                self.check([RIGHTS[0], *twelve, RIGHTS[-1]], BODY, [RIGHTS[0], *twelve, RIGHTS[-1]], option)
                self.check(
                    RIGHTS[:1],
                    "\n\n".join([*thirteen, RIGHTS[-1], BODY, RIGHTS[0], *thirteen]),
                    RIGHTS[-1:],
                    option,
                )

        # 3. Two-letter lowercase word threshold after a catalog note.
        base_id = "Identifiers: LCCN 2025123456 | ISBN 978-1-234-56789-0 (trade paperback)"
        for two_letter_prose in (f"{base_id} is on the key.", f"{base_id} at dawn."):
            with self.subTest(prose=two_letter_prose):
                self.check([], f"{two_letter_prose}\n\n{BODY}\n\n{two_letter_prose}", [])
        # Single lowercase letter or uppercase token does not trip the 2-letter lowercase prose guard.
        for allowed_suffix in (" a", " X"):
            line = base_id + allowed_suffix
            with self.subTest(allowed=line[-20:]):
                self.check([line], BODY, [line])


class ProfileTests(unittest.TestCase):
    def test_uses_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(2, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()

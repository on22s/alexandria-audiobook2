"""Section-level first-person narrators (#4258). All book text here is synthetic (Rule 27)."""
import contextlib
import copy
import hashlib
import io
import itertools
import json
from itertools import pairwise
import re
import shutil
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import badigadi_artifacts
import badigadi_llm
import generate_script
import lilia_turn_slip as lts
import review_script as rs
import ruijerd_batch_script_jobs as jobs
import sara_pov_context as pov
import sylphiette_three_pass_preflight as preflight
import three_pass_generate as tp
from generate_script import LLMGenParams
from routers import script
from dialogue_spans import _normalize
from generation_checkpoint_deltas import load_generation_checkpoint_document
from narrator_prompt import add_narrator_prior, replace_narrator_prior
from silent_word_characters import SILENT_WORD_CHARACTERS
from tests import hypothesis_profile
from tests.refactor_patch_helpers import patch_family
from tests.test_recovery_validation_matrix import _Harness, _config
from tests.test_support import write_three_pass_completion_manifest
from utils import atomic_json_write


def setUpModule():
    """Keep the response log of every run here out of the checkout's logs/ (#4427)."""
    stack = contextlib.ExitStack()
    unittest.addModuleCleanup(stack.close)
    folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), "get_response_log_path",
                                     side_effect=lambda name: str(folder / name)))


def _get_chapter(heading, other, number):
    return (f"{heading}\n\nI met {other} at the old mill. {other} carried lamp {number}.\n\n"
            f"“Good evening number {number},” I said.\n\n{other} nodded and left by gate {number}.\n\n")


BOOK = (_get_chapter("Chapter 1", "Tobin", 1) + _get_chapter("Chapter 2", "Tobin", 2)
        + _get_chapter("Interlude: The Harbor", "Alice", 3) + _get_chapter("Chapter 3", "Alice", 4)).strip()
INTERLUDE = [{"chapter_index": 2, "pov_speaker": "Tobin"}]
_PRIOR_RE = re.compile(r"narrated in the first person by ([A-Z ]+)\.")


def _get_batch(message):
    return json.loads(message[message.rindex("\n["):])


def make_client():
    """-> (client, Step 2 requests). Step 2 believes the narrator in its system prompt."""
    attribute_requests = []

    def create(**kwargs):
        system, message = (kwargs["messages"][0]["content"], kwargs["messages"][-1]["content"])
        if "Assign a speaker" in message:
            attribute_requests.append((system, message))
            teller = _PRIOR_RE.search(system)
            answer = [{"n": row["n"], "speaker": "NARRATOR" if row["type"] != "SPOKEN"
                       else teller[1] if teller else "UNKNOWN"} for row in _get_batch(message)]
        else:
            answer = [{"n": row["n"], "instruct": "Calm."} for row in _get_batch(message)]
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(answer, ensure_ascii=False)),
            finish_reason="stop")], usage=None)
    return (SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), attribute_requests)


def run_book(source=BOOK, **fields):
    client, requests = make_client()
    with contextlib.redirect_stdout(io.StringIO()):
        entries = tp.run_three_pass(client, "m", source, LLMGenParams(
            max_tokens=2000, temperature=0.1, segmentation="quotes"), 6000, **fields)
    return entries, requests


def get_speaker_of(entries, text):
    return next(row["speaker"] for row in entries if text in row["text"])


class ValidMapTests(unittest.TestCase):
    def test_no_map_is_none_and_entries_become_canonical(self):
        self.assertIsNone(pov.get_valid_pov_map(None))
        self.assertIsNone(pov.get_valid_pov_map([]))
        self.assertEqual(
            [{"chapter_index": 2, "pov_speaker": "TOBIN", "source": "explicit"},
             {"char_offset": 0, "pov_speaker": None, "source": "detected"}],
            pov.get_valid_pov_map([{"chapter_index": 2, "pov_speaker": " tobin "},
                                   {"char_offset": 0, "pov_speaker": None, "source": "detected"}]))

    def test_malformed_maps_are_refused_by_name_of_the_problem(self):
        good = {"chapter_index": 0, "pov_speaker": "TOBIN"}
        for value, message in [
            ({}, "must be a list"), ("x", "must be a list"), (0, "must be a list"), (False, "must be a list"),
            ([good] * (pov.MAX_POV_ENTRIES + 1), "at most"), ([None], "must be an object"),
            ([{**good, "voice": 1}], "unknown field"), ([{**good, "entry_start": 3}], "unknown field"),
            ([{"pov_speaker": "TOBIN"}], "exactly one of"), ([{**good, "char_offset": 1}], "exactly one of"),
            ([{**good, "chapter_index": -1}], "whole number"), ([{**good, "chapter_index": True}], "whole number"),
            ([{**good, "chapter_index": 1.0}], "whole number"), ([{**good, "chapter_index": "1"}], "whole number"),
            ([{**good, "chapter_index": None}], "whole number"), ([{"chapter_index": 0}], "name or null"),
            ([{**good, "pov_speaker": " "}], "name or null"), ([{**good, "pov_speaker": ["TOBIN"]}], "name or null"),
            ([{**good, "pov_speaker": "narrator"}], "exact character name"),
            ([{**good, "pov_speaker": "A" * 101}], "100 characters"),
            ([{**good, "pov_speaker": "\ud800"}], "valid UTF-8"),
            ([{**good, "source": "guess"}], "explicit or detected"), ([{**good, "source": []}], "explicit or detected"),
        ]:
            with self.subTest(value=str(value)[:70]), self.assertRaisesRegex(ValueError, message):
                pov.get_valid_pov_map(value)

    @given(st.recursive(st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=8),
                        lambda inner: st.lists(inner, max_size=4) | st.dictionaries(
                            st.sampled_from(["chapter_index", "char_offset", "pov_speaker", "source", "x"]),
                            inner, max_size=4), max_leaves=12))
    @example([{"chapter_index": 0, "pov_speaker": "TOBIN", "source": {}}])
    @example([{"char_offset": 10**30, "pov_speaker": "TOBIN"}])
    def test_any_value_is_a_map_or_a_value_error(self, value):
        try:
            entries = pov.get_valid_pov_map(value)
            pov.get_pov_sections(value, BOOK)
        except ValueError:
            return
        self.assertEqual(entries, pov.get_valid_pov_map(json.loads(json.dumps(entries))))


class ChapterTests(unittest.TestCase):
    def test_alternate_headings_are_candidates_and_prose_is_not(self):
        for label in ("Interlude", "INTERLUDE II", "Interlude: The Harbor", "Extra 2", "Extra Chapter", "Bonus Chapter 1",
                      "Side Story 3: The Cat", "Chapter 7: Interlude", "Mira's POV", "POV: Mira", "幕間", "番外編 港町",
                      "闲话", "Интерлюдия"):
            with self.subTest(label=label):
                self.assertTrue(pov.is_alternate_pov_heading(label))
        for label in ("", "Chapter 7", "Extra - we paid more", "The interlude was long", "Extra, extra",
                      "“Interlude,” he said.", "Extraordinary", "Side " + "x" * 200):
            with self.subTest(label=label):
                self.assertFalse(pov.is_alternate_pov_heading(label))

    def test_sections_count_headings_in_source_order(self):
        chapters = pov.get_pov_chapters(BOOK)
        self.assertEqual(["Chapter 1", "Chapter 2", "Interlude: The Harbor", "Chapter 3"],
                         [chapter.heading for chapter in chapters])
        self.assertEqual([0, 1, 2, 3], [chapter.chapter_index for chapter in chapters])
        self.assertEqual([False, False, True, False], [chapter.is_candidate for chapter in chapters])
        for chapter in chapters:
            self.assertTrue(BOOK.startswith(chapter.heading, chapter.char_offset))

    def test_a_table_of_contents_is_one_section_and_keeps_the_real_headings(self):
        source = "Contents\n\nChapter 1\nChapter 2\nInterlude: The Harbor\nChapter 3\n\n" + BOOK
        shift = len(source) - len(BOOK)
        self.assertEqual([chapter.char_offset + shift for chapter in pov.get_pov_chapters(BOOK)],
                         [chapter.char_offset for chapter in pov.get_pov_chapters(source)[1:]])
        self.assertFalse(pov.get_pov_chapters(source)[0].is_candidate)

    def test_toc_before_front_prose_and_stacked_opening_heading_stay_intact(self):
        with_prose = (
            "Contents\n\nChapter 1\n\nChapter 2\n\nChapter 3\n\nInterlude\n\n"
            "Copyright 2026.\n\n"
            "Chapter 1\n\nBody 1.\n\nChapter 2\n\nBody 2.\n\n"
            "Chapter 3\n\nBody 3.\n\nInterlude\n\nBody 4.")
        self.assertEqual(
            [("Chapter 1 / Chapter 2 / Chapter 3", False), ("Chapter 1", False),
             ("Chapter 2", False), ("Chapter 3", False), ("Interlude", True)],
            [(chapter.heading, chapter.is_candidate) for chapter in pov.get_pov_chapters(with_prose)])
        with_stacked = (
            "Contents\n\nChapter 1\nChapter 2\n\nPart One\n\nInterlude\n\n"
            "The sea was loud.\n\nChapter 2\n\nIt rained.")
        self.assertEqual(
            [("Chapter 1 / Chapter 2", False), ("Part One / Interlude", True), ("Chapter 2", False)],
            [(chapter.heading, chapter.is_candidate) for chapter in pov.get_pov_chapters(with_stacked)])

    def test_contents_lines_are_told_apart_from_the_headings_that_open_a_section(self):
        body = "\n\nThe sea was loud.\n\n"
        for name, source, expected in [
            ("the contents name titles that the headings leave out",
             "Chapter 1: Home\n\nInterlude: The Pier\n\nChapter 2: Away\n\nChapter 3: Back\n\nChapter 1" + body
             + "Interlude" + body + "Chapter 2" + body + "Chapter 3" + body,
             [("Chapter 1: Home / Interlude: The Pier / Chapter 2: Away", False), ("Chapter 1", False),
              ("Interlude", True), ("Chapter 2", False), ("Chapter 3", False)]),
            ("the first section has a label that comes again later",
             "Interlude\n\nChapter 1\n\nInterlude\n\nChapter 2\n\nInterlude" + body + "Chapter 1" + body
             + "Interlude" + body + "Chapter 2" + body,
             [("Interlude / Chapter 1 / Interlude", False), ("Interlude", True), ("Chapter 1", False),
              ("Interlude", True), ("Chapter 2", False)]),
            ("the contents and the first section both start with a part",
             "Part One\n\nChapter 1\n\nChapter 2\n\nPart One\n\nChapter 1" + body + "Chapter 2" + body,
             [("Part One / Chapter 1 / Chapter 2", False), ("Part One / Chapter 1", False), ("Chapter 2", False)]),
        ]:
            with self.subTest(name):
                self.assertEqual(expected, [(chapter.heading, chapter.is_candidate)
                                            for chapter in pov.get_pov_chapters(source)])

    def test_stacked_headings_are_one_section(self):
        source = "Part Two\n\nInterlude\n\nTobin's POV\n\nThe sea was loud.\n\nChapter 9\n\nIt rained."
        self.assertEqual([("Part Two / Interlude / Tobin's POV", True), ("Chapter 9", False)],
                         [(chapter.heading, chapter.is_candidate) for chapter in pov.get_pov_chapters(source)])

    def test_labeled_contents_keeps_short_and_titled_entries_out_of_the_body(self):
        first_chapter = "Chapter 1\n\nTobin nodded. Tobin left. Tobin waved.\n\n"
        interlude = "Interlude\n\nI rang the bell."
        later_chapters = "Chapter 2\n\nI crossed the bridge.\n\nChapter 3\n\nI took a breath.\n\n"
        for label, listing, front_matter, middle in (
            ("Contents", "Chapter 1\n\nInterlude", "", ""),
            ("Table of Contents", "Chapter 1\n\nInterlude", "", ""),
            ("Contents", "Chapter 1\n\nInterlude\n\nChapter 2\n\nChapter 3", "Copyright 2026.\n\n", later_chapters),
            ("Contents", "Chapter 1: The Pier\n\nChapter 2: The Road\n\nChapter 3: The Sea\n\nInterlude: The Inn",
             "Copyright 2026.\n\n", later_chapters),
        ):
            prefix = f"{label}\n\n{listing}\n\n{front_matter}"
            source = prefix + first_chapter + middle + interlude
            with self.subTest(label=label, listing=listing):
                chapters = pov.get_pov_chapters(source)
                self.assertFalse(chapters[0].is_candidate)
                self.assertEqual(len(prefix), chapters[1].char_offset)
                self.assertEqual("Chapter 1", chapters[1].heading)
                self.assertEqual([source.rindex(interlude)], [
                    chapter.char_offset for chapter in chapters if chapter.is_candidate])
                sections = pov.get_pov_sections([{"chapter_index": 1, "pov_speaker": "TOBIN"}], source)
                self.assertEqual([(len(prefix), len(prefix + first_chapter))],
                                 [(section.start, section.end) for section in sections])

    def test_a_book_of_many_contents_lists_is_read_in_linear_time(self):
        source = "".join(f"Contents\n\nChapter {number}\n\nThe rain went on.\n\n" for number in range(20_000))
        start = time.process_time()
        self.assertEqual(20_000, len(pov.get_pov_chapters(source)))
        self.assertLess(time.process_time() - start, 10)

    def test_each_volume_keeps_its_own_first_titled_chapter(self):
        for label in ("Contents", "Table of Contents"):
            with self.subTest(label=label):
                titles = ["Chapter 1: The Mill", "Chapter 2: The Bell", "Chapter 3: The Road", "Chapter 4: The Gate"]
                opening = "\n\n".join([label, *titles, ""])
                first = "Chapter 1: The Mill\n\nTobin nodded. Tobin waved. Tobin rang the bell."
                middle = "\n\n".join(f"{title}\n\nThe rain fell." for title in titles[1:])
                second = ("Book Two\n\nContents\n\nChapter 1: The Harbor\n\nChapter 2: The Ship\n\n"
                          "Chapter 1: The Harbor\n\nI crossed the harbor.\n\nChapter 2: The Ship\n\nI saw the ship.")
                source = opening + "\n\n".join([first, middle, second])
                chapters = pov.get_pov_chapters(source)
                self.assertEqual((len(opening), titles[0]), (chapters[1].char_offset, chapters[1].heading))
                sections = pov.get_pov_sections([{"chapter_index": 1, "pov_speaker": "TOBIN"}], source)
                self.assertEqual([(len(opening), len(opening) + len(first) + 2)],
                                 [(section.start, section.end) for section in sections])

    @given(st.sampled_from(["Contents", "Table of Contents"]),
           st.sampled_from(["", ": The Mill"]), st.integers(2, 5))
    @example("Contents", ": The Mill", 3)
    @example("Table of Contents", "", 2)
    def test_each_contents_list_matches_its_own_volume(self, label, title, volume_count):
        parts = []
        expected = []
        for number in range(1, volume_count + 1):
            chapter = f"Chapter 1{title}"
            prefix = f"Volume {number}\n\n{label}\n\n{chapter}\n\nChapter 2\n\n"
            expected.append(sum(map(len, parts)) + len(prefix))
            parts.append(f"{prefix}{chapter}\n\nI crossed the bridge.\n\nChapter 2\n\nI walked away.\n\n")
        chapters = pov.get_pov_chapters("".join(parts))
        self.assertEqual(expected, [entry.char_offset for entry in chapters if entry.heading == chapter])

    def test_the_body_title_can_differ_from_its_own_contents_entry(self):
        for label, title in itertools.product(
            ("Contents", "Table of Contents"),
            ("The Miller’s Bell", "The Miller's Bell — A Long Night"),
        ):
            with self.subTest(label=label, title=title):
                prefix = f"{label}\n\nChapter 1: The Miller's Bell\n\nChapter 2\n\n"
                first = f"Chapter 1: {title}\n\nI crossed the bridge.\n\n"
                source = prefix + first + "Chapter 2\n\nTobin waved. Tobin followed me. Tobin asked me to wait."
                chapters = pov.get_pov_chapters(source)
                self.assertEqual((len(prefix), f"Chapter 1: {title}"), (chapters[1].char_offset, chapters[1].heading))
                sections = pov.get_pov_sections([{"chapter_index": 1, "pov_speaker": "TOBIN"}], source)
                self.assertEqual([(len(prefix), len(prefix) + len(first))],
                                 [(section.start, section.end) for section in sections])

    @given(st.sampled_from(["Contents", "Table of Contents"]), st.sampled_from(["Volume", "Book"]))
    @example("Contents", "Volume")
    def test_the_book_wide_contents_can_list_chapters_past_a_local_contents(self, label, division):
        prefix = f"{label}\n\nChapter 1: The Mill\n\nChapter 2\n\nChapter 1: The Harbor\n\n"
        opening = (f"{division} 1\n\nChapter 1: The Mill\n\n"
                   "I met Tobin on the bridge. Tobin waved. Tobin asked me to wait.\n\n")
        source = (f"{prefix}{opening}Chapter 2\n\nI walked away.\n\n"
                  f"{division} 2\n\nContents\n\nChapter 1: The Harbor\n\n"
                  "Chapter 1: The Harbor\n\nI came back.")
        chapters = pov.get_pov_chapters(source)
        self.assertEqual((len(prefix), f"{division} 1 / Chapter 1: The Mill"),
                         (chapters[1].char_offset, chapters[1].heading))
        sections = pov.get_pov_sections([{"chapter_index": 1, "pov_speaker": "TOBIN"}], source)
        self.assertEqual([(len(prefix), len(prefix) + len(opening))],
                         [(section.start, section.end) for section in sections])

    def test_later_and_front_matter_contents_entries_tolerate_body_title_differences(self):
        for label, body_title in itertools.product(
            ("Contents", "Table of Contents"),
            ("The Miller’s Bell", "The Miller's Bell — A Long Night"),
        ):
            with self.subTest(case="later_inline", label=label, body_title=body_title):
                prefix = f"{label}\n\nChapter 1: The Road\n\nChapter 2: The Miller's Bell\n\nChapter 3: The Sea\n\n"
                first = "Chapter 1: The Road\n\nTobin nodded. Tobin waved. Tobin waited.\n\n"
                source = prefix + first + f"Chapter 2: {body_title}\n\nBody 2.\n\nChapter 3: The Sea\n\nBody 3."
                chapters = pov.get_pov_chapters(source)
                self.assertEqual((len(prefix), "Chapter 1: The Road"), (chapters[1].char_offset, chapters[1].heading))
            with self.subTest(case="last_with_copyright", label=label, body_title=body_title):
                prefix = (f"{label}\n\nChapter 1: The Road\n\nChapter 2: The Gate\n\n"
                          "Chapter 3: The Sea\n\nInterlude: The Miller's Bell\n\nCopyright 2026.\n\n")
                source = (prefix + "Chapter 1: The Road\n\nBody 1.\n\nChapter 2: The Gate\n\nBody 2.\n\n"
                          f"Chapter 3: The Sea\n\nBody 3.\n\nInterlude: {body_title}\n\nBody 4.")
                chapters = pov.get_pov_chapters(source)
                self.assertEqual(5, len(chapters))
                self.assertFalse(chapters[0].is_candidate)
                self.assertEqual((len(prefix), "Chapter 1: The Road"), (chapters[1].char_offset, chapters[1].heading))
                self.assertEqual([4], [chapter.chapter_index for chapter in chapters if chapter.is_candidate])
            with self.subTest(case="short_with_copyright", label=label, body_title=body_title):
                prefix = (f"{label}\n\nChapter 1: The Miller's Bell\n\nInterlude: The Pier\n\n"
                          "Chapter 2: The Gate\n\nCopyright 2026.\n\n")
                source = (prefix + f"Chapter 1: {body_title}\n\nBody 1.\n\n"
                          "Interlude: The Pier\n\nBody 2.\n\nChapter 2: The Gate\n\nBody 3.")
                chapters = pov.get_pov_chapters(source)
                self.assertFalse(chapters[0].is_candidate)
                self.assertEqual((len(prefix), f"Chapter 1: {body_title}"),
                                 (chapters[1].char_offset, chapters[1].heading))
            with self.subTest(case="stacked_opening", label=label, body_title=body_title):
                prefix = f"{label}\n\nPart One\n\nChapter 1: The Miller's Bell\n\n"
                source = prefix + f"Part One\n\nChapter 1: {body_title}\n\nI crossed the bridge."
                chapters = pov.get_pov_chapters(source)
                self.assertEqual((len(prefix), f"Part One / Chapter 1: {body_title}"),
                                 (chapters[1].char_offset, chapters[1].heading))
        # Unindexed later volumes that restart Chapter 1 with different titles still cannot absorb Book 1's opening.
        multi_unindexed = (
            "Contents\n\nChapter 1: The Mill\n\nChapter 2: The Bell\n\n"
            "Chapter 1: The Mill\n\nBody 1.\n\nChapter 2: The Bell\n\nBody 2.\n\n"
            "Book Two\n\nChapter 1: The Harbor\n\nBody 3.\n\n"
            "Book Three\n\nChapter 1: The Pier\n\nBody 4.")
        chapters = pov.get_pov_chapters(multi_unindexed)
        self.assertEqual((multi_unindexed.rindex("Chapter 1: The Mill"), "Chapter 1: The Mill"),
                         (chapters[1].char_offset, chapters[1].heading))
        # An omnibus with a short master contents list and per-volume lists keeps the master list
        # out of candidates and isolates each volume's Chapter 1 even when later volumes have front prose.
        omnibus = (
            "Contents\n\nChapter 1: The Miller's Bell\n\nInterlude: The Pier\n\nCopyright 2026.\n\n"
            "Volume 1\n\nContents\n\nChapter 1: The Miller’s Bell\n\nInterlude: The Pier\n\n"
            "Chapter 1: The Miller’s Bell\n\nBody 1.\n\nInterlude: The Pier\n\nBody 2.\n\n"
            "Volume 2\n\nContents\n\nChapter 1: The Miller’s Bell\n\nChapter 2\n\nCopyright 2026.\n\n"
            "Chapter 1: The Miller’s Bell\n\nBody 3.\n\nChapter 2\n\nBody 4.\n\n"
            "Volume 3\n\nContents\n\nChapter 1: The Miller’s Bell\n\nChapter 2\n\nCopyright 2026.\n\n"
            "Chapter 1: The Miller’s Bell\n\nBody 5.\n\nChapter 2\n\nBody 6.")
        omni_chapters = pov.get_pov_chapters(omnibus)
        self.assertFalse(omni_chapters[0].is_candidate)
        self.assertEqual(3, sum(c.heading == "Chapter 1: The Miller’s Bell" for c in omni_chapters))

    def test_a_list_of_contents_ends_where_it_accounts_for_the_body(self):
        # A list is written as "label|entry|entry|heading|text". "-" is a line of body text, and "©" one of
        # the front matter. Each expected number counts the lines before the start of a section.
        for name, book, expected in (
            ("two volumes of one chapter", "Contents|Chapter 1|Chapter 1|Chapter 1|-|Chapter 1|-", (1, 3, 5)),
            ("an unlisted part", "Contents|Chapter 1|Chapter 1|Part 1|Chapter 1|-|Part 2|Chapter 1|-", (1, 3, 6)),
            ("a list after the book-wide list", "Contents|Chapter 1|Chapter 2|Chapter 1|©|Contents|Chapter 1|Chapter 2|"
             "Chapter 1|-|Chapter 2|-|Contents|Chapter 1|Chapter 1|-", (1, 6, 8, 10, 13, 14)),
            ("one chapter in each list", "Contents|Chapter 1|Chapter 1|-|Contents|Chapter 1|Chapter 1|-", (1, 2, 5, 6)),
            ("one volume left out", "Contents|Chapter 1|Chapter 2|Chapter 1|-|Chapter 2|-|Book 2|Chapter 1|-", (1, 3, 5, 7)),
            ("two volumes left out", "Contents|Chapter 1|Chapter 2|Chapter 1|-|Chapter 2|-|Book 2|Chapter 1|-|Chapter 2|-|"
             "Book 3|Chapter 1|-|Chapter 2|-", (1, 3, 5, 7, 10, 12, 15)),
            ("a longer volume left out", "Contents|Part 1|Chapter 1|©|Part 1|Chapter 1|-|Part 2|Chapter 1|-|Chapter 2|-",
             (1, 4, 7, 10)),
            ("the title shows the volume", "Contents|Chapter 1: The Bell|Chapter 2|Chapter 1: The Bell of Rain|-|Chapter 2|-|"
             "Book 2|Chapter 1: The Sea|-|Book 3|Chapter 1: The Hill|-", (1, 3, 5, 7, 10)),
            ("only the start of the book", "Contents|Chapter 1|Chapter 2|Chapter 3|©|Chapter 1|-", (1, 5)),
            ("only the start, no front matter", "Contents|Chapter 1|Chapter 2|Chapter 3|Chapter 1|-", (1, 4)),
            ("an entry that the body lost", "Contents|Chapter 1|Chapter 2|Epilogue|Chapter 1|-|Chapter 2|-", (1, 4, 6)),
            ("an unlisted prologue", "Contents|Chapter 1|Chapter 2|Prologue|-|Chapter 1|-|Chapter 2|-", (1, 3, 5, 7)),
            ("another apostrophe", "Contents|Mira’s POV|Tobin’s POV|Mira's POV|-|Tobin's POV|-", (1, 3, 5)),
            ("short title is not a substring of later titles",
             "Contents|Chapter 1: Art|Chapter 2: The Bell|Chapter 1: Art|-|Chapter 2: The Bell|-|"
             "Book 2|Chapter 1: Departure|-|Book 3|Chapter 1: Heart|-", (1, 3, 5, 7, 10)),
            ("an unlisted Russian volume",
             "Contents|Глава 1: Утро|Глава 2: Вечер|Том 1|Глава 1: Утро|-|Глава 2: Вечер|-", (1, 3, 6)),
        ):
            with self.subTest(name):
                text = {"-": "I crossed the bridge.", "©": "Copyright 2026."}
                lines = [text.get(line, line) for line in book.split("|")]
                starts = [sum(len(line) + 2 for line in lines[:count]) for count in expected]
                self.assertEqual(starts, [chapter.char_offset for chapter in pov.get_pov_chapters("\n\n".join(lines))])

    def test_a_label_before_the_first_heading_is_not_a_list(self):
        source = "Contents\n\nInterlude: The Pier\n\nI crossed the bridge.\n\nChapter 1\n\nI came back."
        self.assertEqual([True, False], [chapter.is_candidate for chapter in pov.get_pov_chapters(source)])

    def test_long_lists_of_contents_are_read_in_linear_time(self):
        for name, number, entry, heading in (
            ("numbered", 4000, "Chapter {0}: Mill {0}", "Chapter {0}: Mill {0} at Night"),
            ("one number", 15000, "Chapter 1: Mill {0}", "Chapter 1: Road {0}"),
        ):
            with self.subTest(name):
                lines = ["Contents", *(entry.format(index) for index in range(1, number))]
                for index in range(1, number):
                    lines += [heading.format(index), "I crossed the bridge."]
                started = time.process_time()
                chapters = pov.get_pov_chapters("\n\n".join(lines))
                self.assertLess(time.process_time() - started, 10)
                self.assertEqual(number, len(chapters))

    def test_repeated_bare_numbers_are_parts_of_a_chapter(self):
        part = "1\n\nIt rained.\n\n2\n\nIt snowed.\n\n"
        self.assertEqual(["Chapter 1", "Chapter 2"], [chapter.heading for chapter in pov.get_pov_chapters(
            f"Chapter 1\n\nA road.\n\n{part}Chapter 2\n\nA hill.\n\n{part}")])

    def test_a_book_without_headings_has_no_sections(self):
        self.assertEqual((), pov.get_pov_chapters("It rained.\n\nIt snowed."))
        self.assertEqual((), pov.get_pov_chapters(""))


class SectionTests(unittest.TestCase):
    def setUp(self):
        self.starts = [chapter.char_offset for chapter in pov.get_pov_chapters(BOOK)]

    def _speaker(self, sections, offset):
        return pov.get_pov_speaker(sections, offset, "ALICE")

    def test_an_override_covers_its_chapter_exactly(self):
        sections = pov.get_pov_sections(INTERLUDE, BOOK)
        _, _, start, end = self.starts
        self.assertEqual(
            ["ALICE", "ALICE", "TOBIN", "TOBIN", "ALICE", "ALICE"],
            [self._speaker(sections, offset) for offset in (0, start - 1, start, end - 1, end, len(BOOK) - 1)])

    def test_an_offset_inside_a_chapter_runs_to_the_next_entry_or_the_chapter_end(self):
        start, end = self.starts[1:3]
        sections = pov.get_pov_sections([
            {"char_offset": start + 90, "pov_speaker": None}, {"char_offset": start + 20, "pov_speaker": "TOBIN"}], BOOK)
        self.assertEqual([(start + 20, start + 90, "TOBIN"), (start + 90, end, None)],
                         [(section.start, section.end, section.pov_speaker) for section in sections])

    def test_explicit_wins_over_detected(self):
        start, end = self.starts[1:3]
        same = [{"chapter_index": 1, "pov_speaker": "TOBIN", "source": "explicit"},
                {"chapter_index": 1, "pov_speaker": None, "source": "detected"}]
        for entries in (same, same[::-1]):
            self.assertEqual([("TOBIN", "explicit")], [
                (section.pov_speaker, section.source) for section in pov.get_pov_sections(entries, BOOK)])
        sections = pov.get_pov_sections([{"chapter_index": 1, "pov_speaker": None, "source": "detected"},
                                         {"char_offset": start + 40, "pov_speaker": "TOBIN"}], BOOK)
        self.assertEqual([(start, start + 40, None), (start + 40, end, "TOBIN")],
                         [(section.start, section.end, section.pov_speaker) for section in sections])
        # A detected entry inside an explicit section changes nothing.
        self.assertEqual(1, len(pov.get_pov_sections([
            {"chapter_index": 1, "pov_speaker": "TOBIN"},
            {"char_offset": start + 40, "pov_speaker": None, "source": "detected"}], BOOK)))

    def test_rows_are_cut_only_where_the_effective_narrator_changes(self):
        first, second, third = self.starts[1:]
        for names, default, cuts in [
            (["Alice"], "Alice", []),
            (["Alice", "Tobin"], "alice", [second, third]),
            (["Tobin", "Tobin"], "Alice", [first, third]),
            (["Alice", "Tobin"], None, [first, second, third]),
            ([None], "", []),
        ]:
            with self.subTest(names=names, default=default):
                sections = pov.get_pov_sections([{"chapter_index": index, "pov_speaker": name}
                                                 for index, name in enumerate(names, 1)], BOOK)
                self.assertEqual(len(names), len(sections))
                self.assertEqual(cuts, pov.get_pov_cuts(sections, default, len(BOOK)))

    def test_places_and_names_outside_the_book_are_refused(self):
        for entries, message in [
            ([{"chapter_index": 4, "pov_speaker": "TOBIN"}], "this book has 4 sections"),
            ([{"char_offset": len(BOOK), "pov_speaker": "TOBIN"}], "past the end"),
            ([{"chapter_index": 1, "pov_speaker": "ZELDA"}], "at least three times"),
            (INTERLUDE * 2, "same place"),
            ([*INTERLUDE, {"char_offset": self.starts[2], "pov_speaker": None}], "same place"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                pov.get_pov_sections(entries, BOOK)

    def test_identity_follows_the_resolved_sections(self):
        self.assertEqual({}, pov.get_pov_identity_fields(None, BOOK))
        by_chapter = pov.get_pov_identity_fields(INTERLUDE, BOOK)
        self.assertEqual(by_chapter, pov.get_pov_identity_fields(
            [{"char_offset": self.starts[2], "pov_speaker": "TOBIN"}], BOOK))
        self.assertNotEqual(by_chapter, pov.get_pov_identity_fields([{"chapter_index": 2, "pov_speaker": None}], BOOK))
        # Progress saved under the earlier row layout can hold rows with the wrong narrator.
        for layout in range(1, 8):
            earlier = json.dumps({"row_layout": layout, "sections": [[*self.starts[2:4], "TOBIN"]]}).encode("ascii")
            self.assertNotEqual({"pov_map_sha256": hashlib.sha256(earlier).hexdigest()}, by_chapter)
        current = json.dumps({"row_layout": 8, "sections": [[*self.starts[2:4], "TOBIN"]]}).encode("ascii")
        self.assertEqual({"pov_map_sha256": hashlib.sha256(current).hexdigest()}, by_chapter)

    @given(st.lists(st.tuples(st.integers(0, len(BOOK) - 1), st.sampled_from(["TOBIN", "ALICE", None]),
                              st.sampled_from(pov.POV_SOURCES)), max_size=8, unique_by=lambda item: (item[0], item[2])))
    @example([(0, "TOBIN", "explicit")])
    @example([(5, None, "detected"), (30, "TOBIN", "explicit"), (60, "ALICE", "detected")])
    def test_every_character_has_the_narrator_of_the_nearest_entry_in_its_chapter(self, items):
        sections = pov.get_pov_sections([{"char_offset": offset, "pov_speaker": speaker, "source": source}
                                         for offset, speaker, source in items], BOOK)
        for left, right in pairwise(sections):
            self.assertLessEqual(left.end, right.start)
        for place in range(0, len(BOOK), 7):
            chapter = max(start for start in self.starts if start <= place)
            expected = "ALICE"
            for wanted in ("explicit", "detected"):
                before = [item for item in items if item[2] == wanted and chapter <= item[0] <= place]
                if before:
                    expected = max(before, key=lambda item: item[0])[1]
                    break
            self.assertEqual(expected, self._speaker(sections, place), (place, sections))


class RowTests(unittest.TestCase):
    def _narrators(self, rows, source=BOOK, entries=INTERLUDE):
        return pov.get_row_narrators(rows, source, pov.get_pov_sections(entries, source), "ALICE")

    def test_rows_follow_their_place_in_the_source(self):
        rows = [{"text": part} for part in BOOK.split("\n\n")]
        self.assertEqual(["ALICE"] * 8 + ["TOBIN"] * 4 + ["ALICE"] * 4, self._narrators(rows))

    def test_changed_and_repeated_rows_keep_their_section(self):
        parts = BOOK.split("\n\n")
        parts[8] = "Interlude - the harbour"
        parts[9] = "Words that Step 1 made up."
        rows = [{"text": part} for part in parts]
        self.assertEqual(["ALICE"] * 8 + ["TOBIN"] * 4 + ["ALICE"] * 4, self._narrators(rows))
        source = (
            "Chapter 1\n\nFirst line here. Wait. Then Alice left Alice and Alice.\n\n"
            "Interlude\n\nWait.\n\nTobin watched Tobin and Tobin at the pier.")
        sections = pov.get_pov_sections([{"chapter_index": 1, "pov_speaker": "TOBIN"}], source)
        drifted = [
            {"text": "Chapter 1"},
            {"text": "First line here! Wait. Then Alice left Alice and Alice."},
            {"text": "Interlude - Harbor"},
            {"text": "Wait."},
            {"text": "Tobin watched Tobin and Tobin at the pier."},
        ]
        self.assertEqual(["ALICE", "ALICE", "TOBIN", "TOBIN", "TOBIN"],
                         pov.get_row_narrators(drifted, source, sections, "ALICE"))

    def test_a_changed_row_does_not_pull_short_lines_to_another_page(self):
        pages = [f"The tide came in over stone {number} and the lamp burned low." for number in range(20)]
        source = "\n\n".join(["Chapter 1", "Yes.", *pages, "Interlude", "Yes.", "No.", "Tobin, Tobin, Tobin."])
        sections = pov.get_pov_sections([{"chapter_index": 1, "pov_speaker": "TOBIN"}], source)
        expected = ["ALICE"] * 22 + ["TOBIN"] * 4
        for name, changed in (("grown", {0: "Chapter 1, in which it rains"}),
                              ("short", {1: "No."}), ("grown before", {21: pages[-1] + " It was late by then."})):
            rows = [{"text": changed.get(index, text)} for index, text in enumerate(source.split("\n\n"))]
            with self.subTest(name):
                self.assertEqual(expected, pov.get_row_narrators(rows, source, sections, "ALICE"))

    def test_a_short_line_is_found_at_the_nearest_match(self):
        for name, parts, changed, expected in [
            ("just before the expected place", ["Chapter 1", "Rain fell on the old road.", "Yes.", "Interlude", "Yes."],
             {1: "Rain fell on the old wet road."}, ["ALICE"] * 3 + ["TOBIN"] * 3),
            ("at the expected place", ["Chapter 1", "No. It was late on that long road.", "Interlude", "No."],
             {1: "No? It was late on that long road.", 2: "INTERLUDE"}, ["ALICE"] * 2 + ["TOBIN"] * 3),
        ]:
            source = "\n\n".join([*parts, "Tobin, Tobin, Tobin."])
            sections = pov.get_pov_sections([{"chapter_index": 1, "pov_speaker": "TOBIN"}], source)
            rows = [{"text": changed.get(index, text)} for index, text in enumerate(source.split("\n\n"))]
            with self.subTest(name):
                self.assertEqual(expected, pov.get_row_narrators(rows, source, sections, "ALICE"))

    @given(st.sampled_from(["…", "...", "……"]), st.integers(4, 12),
           st.sampled_from([" ", "\n\n", "\u00a0"]), st.sampled_from(["No.", "Wait.", "Yes."]))
    @example("…", 5, " ", "No.")
    def test_pause_edits_keep_the_first_occurrence_of_repeated_dialogue(self, pause, dots, space, spoken):
        edited = "." * dots
        parts = [f"I shut the door{pause}", spoken, f"I nodded{pause}", "The bell rang.", spoken,
                 f"I nodded{edited}", "Tobin watched Tobin and Tobin at the pier."]
        source = space.join(parts)
        anchor = source.rindex(spoken)
        sections = pov.get_pov_sections([{"char_offset": anchor, "pov_speaker": "TOBIN"}], source)
        parts[0] = f"I shut the door{edited}"
        parts[2] = f"I nodded{edited}"
        rows = [{"text": text} for text in parts]
        self.assertEqual(["ALICE", "TOBIN"],
                         [name for row, name in zip(rows, pov.get_row_narrators(rows, source, sections, "ALICE"),
                                                    strict=True)
                          if row["text"] == spoken])

    def test_edited_narration_around_two_or_three_repeated_lines_keeps_every_speaker(self):
        edits = {"I opened it.": ("I opened it.", "I opened the latch.", "Then I opened it."),
                 "I waited…": ("I waited…", "I waited.....", "I waited there."),
                 "For a moment I waited.": ("For a moment I waited.", "I waited.", "I waited a moment."),
                 "The bell rang.": ("The bell rang.", "The old bell rang on.", "A bell was ringing.")}
        end = "Tobin watched Tobin and Tobin at the pier."
        for count in (2, 3):
            for narration in itertools.permutations(edits, count + 1):
                source = " ".join([*(f"{text} “No.”" for text in narration[:-1]), narration[-1], end])
                starts = [match.start() for match in re.finditer("“No.”", source)]
                sections = [pov.get_pov_sections([{"char_offset": start, "pov_speaker": "TOBIN"}], source)
                            for start in starts[1:]]
                for texts in itertools.product(*(edits[text] for text in narration)):
                    rows = [{"text": part} for text in texts[:-1] for part in (text, "No.")]
                    rows += [{"text": texts[-1]}, {"text": end}]
                    for first, section in enumerate(sections, 1):
                        names = pov.get_row_narrators(rows, source, section, "ALICE")
                        if names[1:2 * count:2] != ["ALICE"] * first + ["TOBIN"] * (count - first):
                            self.fail(f"{source!r}, {texts}, cut at line {first + 1}: {names}")

    def test_rows_are_placed_together_between_the_rows_that_can_have_one_place_only(self):
        anchor = "Tobin sat by the pier and watched the boats."
        long = "I walked along the old road to the mill, and I saw the lamp on the hill."
        gap = "The snow fell on the mill again. " * 20
        other = "Alice closed the window and went to the gate."
        for name, source, rows, expected in (
            ("more words fit", "I shut the door. I waited. I waited. Tobin left.",
             ["I waited there.", "I waited.", "Tobin left."], [None, 27, 37]),
            ("the nearest to its share of the text", "No. No. No. Tobin left.", ["No.", "Tobin left."], [4, 12]),
            ("the nearest before a row with one place", f"No. No. No. {anchor}", ["No.", anchor], [4, 12]),
            ("text before the line was dropped", f"{long} {gap}No. {anchor}", [long, "No.", anchor],
             [0, len(long) + len(gap) + 1, len(long) + len(gap) + 5]),
            ("a long row that Step 1 wrote twice", f"{long} Yes. No. {anchor}", [long, "Yes.", long, "No.", anchor],
             [0, len(long) + 1, None, len(long) + 6, len(long) + 10]),
            ("a long row that the source has twice", f"{long} Yes. {long} No.", [long, "Yes.", "No."],
             [0, len(long) + 1, 2 * len(long) + 7]),
            ("a long row that moved up", f"{long} {anchor} Yes. {other}", [long, other, anchor, "Yes."],
             [0, None, len(long) + 1, len(long) + len(anchor) + 2]),
            ("the end of a row again", f"{long} Yes.", [long, long[20:], "Yes."], [0, None, len(long) + 1]),
        ):
            with self.subTest(name):
                places = list(pov._iter_text_places(rows, source))
                self.assertEqual(expected, [start if found else None for start, found in places])
                self.assertEqual(sorted(start for start, _ in places), [start for start, _ in places])

    def test_the_next_rows_can_still_change_the_end_of_a_window(self):
        source = "Yes. No. Yes. No. No. Yes. Tobin left."
        with patch.object(pov, "MAX_ROWS_TOGETHER", 4):
            places = list(pov._iter_text_places(["Yes.", "No.", "Yes.", "No.", "Yes.", "Tobin left."], source))
        self.assertEqual([0, 5, 9, 18, 22, 27], [start for start, _ in places])

    def test_rows_that_step_1_changed_stay_on_their_side_of_a_boundary(self):
        end = "Tobin watched Tobin and Tobin at the pier."
        for name, before, rows in (
            ("a longer row", "I waited.", ["I waited by the old door, and then I waited there again for the bell."]),
            ("the last rows of a part of the book", "I waited. I sang a song. The old bell rang.",
             ["I waited.", "I sang it.", "A bell rang."]),
        ):
            source = f"{before} Interlude {end} {'The snow fell on the mill. ' * 9}"
            sections = pov.get_pov_sections([{"char_offset": len(before) + 1, "pov_speaker": "TOBIN"}], source)
            later = [] if len(rows) > 1 else ["Interlude", end]
            with self.subTest(name):
                self.assertEqual(["ALICE"] * len(rows) + ["TOBIN"] * len(later), pov.get_row_narrators(
                    [{"text": text} for text in [*rows, *later]], source, sections, "ALICE"))

    def test_repeated_rows_are_placed_in_linear_time(self):
        for name, text in (("short", "No."), ("long", "I walked along the same road to the old mill again.")):
            with self.subTest(name):
                started = time.process_time()
                places = list(pov._iter_text_places([text] * 20000, " ".join([text] * 20000)))
                self.assertLess(time.process_time() - started, 20)
                self.assertEqual([(number * (len(text) + 1), True) for number in range(20000)], places)

    def test_rows_without_a_match_are_placed_in_linear_time(self):
        started = time.process_time()
        places = list(pov._iter_text_places(["Nope!"] * 60000, " ".join(["No."] * 60000)))
        self.assertLess(time.process_time() - started, 10)
        self.assertEqual(60000, len(places))
        self.assertFalse(any(found for _, found in places))
        self.assertEqual(sorted(places), places)

    def test_many_quotation_marks_in_one_row_are_read_in_linear_time(self):
        source = "\n\n".join(f"{number} I read {'„ ' * 300}」 « MILL" for number in range(200))
        row = " ".join(f"{number} I read {'„ ' * 299}」 « MILL" for number in range(200))
        cuts = [match.start() for match in re.finditer("«", source)]
        started = time.process_time()
        found = list(pov.iter_pov_chunk_cuts(source, [row], cuts))
        self.assertLess(time.process_time() - started, 10)
        self.assertEqual([[match.start() for match in re.finditer("«", row)]], found)

    def test_open_span_tracks_repeated_long_rows_and_bounds_gap_memory(self):
        rep_long = "I walked along the stone wall to the harbor gate again."
        dropped = "The cold wind blew across the empty road for miles. " * 6
        source = (f"Chapter 1\n\n{rep_long}\n\nTobin watched Tobin and Tobin at the pier by the lamp.\n\n"
                  f"{dropped}\n\n{rep_long}\n\nNo.\n\nInterlude\n\nWait.")
        rows = [
            {"type": "NARRATOR", "text": "Chapter 1"},
            {"type": "NARRATOR", "text": rep_long},
            {"type": "NARRATOR", "text": "Tobin watched Tobin and Tobin at the pier by the lamp."},
            {"type": "NARRATOR", "text": rep_long},
            {"type": "NARRATOR", "text": "No.\n\nInterlude\n\nWait."},
        ]
        split = pov.split_rows_at_pov_cuts(rows, source, [source.index("Interlude")])
        self.assertEqual(["No.", "Interlude\n\nWait."], [row["text"] for row in split[4:]])
        # Without anchors or matching rows in between, ROW_SEARCH_SLACK keeps a changed short row from jumping pages.
        unanchored_pages = ["The tide came in over the stone wall."] * 8
        edited_pages = ["The tide rose over the old stone wall."] * 8
        unanchored_source = "\n\n".join(["Chapter 1", "Yes.", *unanchored_pages, "No.", "Interlude"])
        unanchored_rows = ["Chapter 1", "No.", *edited_pages, "Interlude"]
        unanchored_places = list(pov._iter_text_places(
            unanchored_rows, pov._get_normalized(unanchored_source)[0]))
        self.assertFalse(unanchored_places[1][1])
        self.assertTrue(unanchored_places[-1][1])
        # Large gaps above MAX_COMPARED_CHARS use length arithmetic instead of caching huge gap slices.
        anc1 = "ANCHOR START unique opening paragraph forty plus characters long."
        anc2 = "ANCHOR END unique closing paragraph forty plus characters long."
        repeated = [f"Row {number:02d} repeated across the big gap in the manuscript text." for number in range(24)]
        blocks = [part for rep in range(6) for number, row in enumerate(repeated)
                  for part in (row, f"Spacer {rep}-{number}: " + "word " * 400)]
        big_source = " ".join([anc1, *blocks, anc2])
        self.assertGreater(len(big_source), 250_000)
        tracemalloc.start()
        try:
            places = list(pov._iter_text_places([anc1, *repeated, anc2], big_source))
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(len(repeated) + 2, len(places))
        self.assertLess(peak_bytes, 20_000_000)

    def test_only_narration_is_split_and_only_between_words(self):
        source = "I left the mill. I came to the pier."
        halves = ["I left the mill.", "I came to the pier."]
        for cuts, expected in (([17], halves), ([16], halves), ([16, 17], halves), ([9], [source]), ([0], [source])):
            self.assertEqual(expected, [row["text"] for row in pov.split_rows_at_pov_cuts(
                [{"type": "NARRATOR", "text": source}], source, cuts)], cuts)
        quoted = "I left the mill. “The Harbor” was loud."
        for cut in (17, 18):
            self.assertEqual(["I left the mill.", "“The Harbor” was loud."], [row["text"] for row in (
                pov.split_rows_at_pov_cuts([{"type": "NARRATOR", "text": quoted}], quoted, [cut]))])
        for row in ({"type": "SPOKEN", "text": source}, {"type": "SYSTEM", "text": source},
                    {"type": "NARRATOR", "text": source, "bracket_role": "system"},
                    {"type": "NARRATOR", "text": "I left the hill. I came to the pier."}):
            self.assertEqual([row], pov.split_rows_at_pov_cuts([row], source, [17]))

    @given(st.lists(st.tuples(st.sampled_from(["NARRATOR", "SPOKEN"]), st.integers(1, 3)), min_size=1, max_size=12),
           st.lists(st.integers(0, len(BOOK) - 1), max_size=6), st.integers(1, 4))
    @example([("NARRATOR", 3)], [BOOK.index("Interlude")], 2)
    @example([("SPOKEN", 3)], [BOOK.index("Interlude")], 1)
    @example([("NARRATOR", 1)], [BOOK.index("“Good evening number 3")], 1)
    def test_split_rows_keep_the_text_and_hold_one_narrator(self, shape, cuts, per_chunk):
        parts, rows = iter(BOOK.split("\n\n")), []
        for kind, size in [*shape, *[("NARRATOR", 2)] * 16]:
            if text := "\n\n".join(itertools.islice(parts, size)):
                rows.append({"type": kind, "text": text})
        chunks = [rows[start:start + per_chunk] for start in range(0, len(rows), per_chunk)]
        texts = ["\n".join(row["text"] for row in chunk) for chunk in chunks]
        split = [row for chunk, text, places in zip(
            chunks, texts, pov.iter_pov_chunk_cuts(BOOK, texts, cuts), strict=True)
            for row in pov.split_rows_at_pov_cuts(chunk, text, places)]
        # The preflight splits the rows of the whole book, the run those of each chunk.
        self.assertEqual(split, pov.split_rows_at_pov_cuts(rows, BOOK, cuts))
        self.assertEqual(_normalize(BOOK), " ".join(_normalize(row["text"]) for row in split))
        self.assertEqual([row for row in rows if row["type"] == "SPOKEN"],
                         [row for row in split if row["type"] == "SPOKEN"])
        place = 0
        for row in split:
            start = BOOK.index(row["text"], place)
            place = start + len(row["text"])
            inner = [cut for cut in cuts if start < cut < place and (BOOK[cut - 1].isspace() or BOOK[cut].isspace())]
            self.assertTrue(row["type"] == "SPOKEN" or not inner, (row, inner))

    def test_batches_split_only_where_the_narrator_changes(self):
        batch = [(index, None) for index in range(5)]
        self.assertEqual([batch], list(pov.iter_pov_batches([batch], None)))
        self.assertEqual([batch[:2], batch[2:3], batch[3:]],
                         list(pov.iter_pov_batches([batch], ["A", "A", None, "A", "A"])))

    def test_saved_narrators_survive_added_rows_and_damaged_values(self):
        self.assertIsNone(pov.get_saved_row_narrators([{"text": "a"}]))
        rows = [{}, {"pov_speaker": "TOBIN"}, "pov_speaker", {"pov_speaker": None}, {}, {"pov_speaker": 7},
                {"pov_speaker": "x" * 500}]
        self.assertEqual(["TOBIN", "TOBIN", "TOBIN", None, None, None, None], pov.get_saved_row_narrators(rows))

    @given(st.lists(st.sampled_from(["TOBIN", "ALICE", None, "absent"]), max_size=20), st.integers(1, 6))
    @example(["absent", "TOBIN", None], 2)
    def test_windows_keep_every_row_once_and_hold_one_narrator(self, values, size):
        rows = [{} if value == "absent" else {"pov_speaker": value} for value in values]
        plain = [(start, min(start + size, len(rows))) for start in range(0, len(rows), size)]
        windows = pov.get_pov_windows(plain, rows)
        self.assertEqual(list(range(len(rows))), [index for start, end in windows for index in range(start, end)])
        narrators = pov.get_saved_row_narrators(rows)
        if narrators is None:
            self.assertEqual(plain, windows)
        else:
            self.assertTrue(all(len(set(narrators[start:end])) == 1 for start, end in windows))


class PromptTests(unittest.TestCase):
    def test_the_section_prior_replaces_the_book_prior(self):
        book = add_narrator_prior("Rules.", "ALICE")
        self.assertTrue(book.startswith("Rules.\n\nThis book is narrated in the first person by ALICE. "))
        section = replace_narrator_prior(book, "ALICE", "TOBIN")
        self.assertIn("This section is narrated in the first person by TOBIN.", section)
        self.assertNotIn("ALICE", section)
        self.assertEqual("Rules.", replace_narrator_prior(book, "ALICE", None))
        self.assertEqual("Rules.", replace_narrator_prior("Rules.", None, None))
        self.assertEqual(section, replace_narrator_prior("Rules.", None, "TOBIN"))


class GenerationTests(unittest.TestCase):
    def _run_model_rows_with_pov(self, source, rows, anchor, *, narrator=None):
        client, _ = make_client()
        create = client.chat.completions.create

        def answer(**kwargs):
            if "SOURCE TEXT:" not in kwargs["messages"][-1]["content"]:
                return create(**kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(rows)), finish_reason="stop")], usage=None)

        client.chat.completions.create = answer
        params = LLMGenParams(max_tokens=2000, segmentation="llm", quoted_must_be_spoken=False)
        params, _ = tp.get_attribution_prompt_params(params, "default", None, narrator)
        with contextlib.redirect_stdout(io.StringIO()):
            return tp.run_three_pass(client, "m", source, params, 6000, first_person_narrator=narrator,
                                     pov_map=[{"char_offset": anchor, "pov_speaker": "TOBIN"}])

    def test_a_padded_opening_quote_stays_in_the_new_section(self):
        before = "Chapter 1\n\nTobin washed a cup. Tobin closed the window. Tobin took a breath.\n\nI left the mill."
        after = "“ The Harbor ” was painted on the old sign."
        source = before + " " + after
        entries = self._run_model_rows_with_pov(source, [{"type": "NARRATOR", "text": source}], source.index(after))
        self.assertEqual([(before, None), (after, "TOBIN")],
                         [(row["text"], row["pov_speaker"]) for row in entries])

    def test_an_edited_pause_does_not_move_the_first_repeated_row(self):
        intro = ("Tobin washed a cup. Tobin closed the window. Tobin took a breath. "
                 "Alice poured the tea. Alice checked the fire. Alice went to the door.")
        source = f"Chapter 1\n\n{intro}\n\nI nodded… “No.” “No.” The door was shut."
        texts = ("Chapter 1", intro, "I nodded.....", "No.", "No.", "The door was shut.")
        rows = [{"type": "SPOKEN" if text == "No." else "NARRATOR", "text": text} for text in texts]
        entries = self._run_model_rows_with_pov(
            source, rows, source.index("“No.” The door"), narrator="ALICE")
        self.assertEqual([("ALICE", "ALICE"), ("TOBIN", "TOBIN")],
                         [(row["speaker"], row["pov_speaker"]) for row in entries if row["text"] == "No."])

    def test_the_next_rows_edit_does_not_send_two_lines_to_the_later_narrator(self):
        intro = ("Tobin washed a cup. Tobin closed the window. Tobin took a breath. "
                 "Alice poured the tea. Alice checked the fire. Alice went to the door.")
        source = (f"Chapter 1\n\n{intro}\n\nI shut the door… “No.” I nodded… The bell rang. "
                  "“No.” I nodded..... I left the mill.")
        texts = ("Chapter 1", intro, "I shut the door.....", "No.", "I nodded.....", "The bell rang.",
                 "No.", "I nodded.....", "I left the mill.")
        rows = [{"type": "SPOKEN" if text == "No." else "NARRATOR", "text": text} for text in texts]
        entries = self._run_model_rows_with_pov(source, rows, source.rindex("“No.”"), narrator="ALICE")
        self.assertEqual([("ALICE", "ALICE"), ("TOBIN", "TOBIN")],
                         [(row["speaker"], row["pov_speaker"]) for row in entries if row["text"] == "No."])

    def test_word_edits_before_repeated_lines_preserve_both_speakers(self):
        intro = ("Tobin washed a cup. Tobin closed the window. Tobin took a breath. "
                 "Alice poured the tea. Alice checked the fire. Alice went to the door.")
        for before, edited in (
            ("I locked it.", ("I locked the door then.",)),
            ("I locked it. I looked.", ("I locked the door.", "I looked up.")),
        ):
            with self.subTest(edited=edited):
                source = f"Chapter 1\n\n{intro}\n\n{before} “No.” I said. “No.” The door was shut."
                texts = ("Chapter 1", intro, *edited, "No.", "I said.", "No.", "The door was shut.")
                rows = [{"type": "SPOKEN" if text == "No." else "NARRATOR", "text": text} for text in texts]
                entries = self._run_model_rows_with_pov(source, rows, source.rindex("“No.”"), narrator="ALICE")
                self.assertEqual([("ALICE", "ALICE"), ("TOBIN", "TOBIN")],
                                 [(row["speaker"], row["pov_speaker"]) for row in entries if row["text"] == "No."])

    @given(st.sampled_from(("“No.”", '"No."', "「No.」")), st.booleans())
    @example("“No.”", True)
    @example("“No.”", False)
    def test_edited_context_cannot_use_both_copies_of_a_spoken_row(self, speech, edit_words):
        intro = ("Tobin washed a cup. Tobin closed the window. Tobin took a breath. "
                 "Alice poured the tea. Alice checked the fire. Alice went to the door. "
                 "Rain slid down the window. The kettle steamed on the stove. I left my coat on the chair. "
                 "A cart stopped outside our house. Someone rang the bell twice. The dog fell asleep by the fire.")
        before, edited = ("I opened it.", "I opened the latch.") if edit_words else ("I waited…", "I waited.....")
        source = f"Chapter 1\n\n{intro}\n\n{before} {speech} For a moment I waited. {speech} I waited."
        texts = ("Chapter 1", intro, edited, "No.", "I waited.", "No.", "I waited.")
        rows = [{"type": "SPOKEN" if text == "No." else "NARRATOR", "text": text} for text in texts]
        entries = self._run_model_rows_with_pov(source, rows, source.rindex(speech), narrator="ALICE")
        self.assertEqual([("ALICE", "ALICE"), ("TOBIN", "TOBIN")],
                         [(row["speaker"], row["pov_speaker"]) for row in entries if row["text"] == "No."])

    def test_a_cut_at_an_opening_quote_leaves_the_previous_closing_quote_in_place(self):
        before = ('Chapter 1\n\nTobin washed a cup. Tobin closed the window. Tobin took a breath.\n\n'
                  'I read "THE MILL "')
        for label in ('"The Harbor"', '" The Harbor "'):
            with self.subTest(label=label):
                after = f"{label} was painted on the next sign."
                source = before + "\n\n" + after
                entries = self._run_model_rows_with_pov(source, [{"type": "NARRATOR", "text": source}],
                                                       source.index(after))
                self.assertEqual([(before, None), (after, "TOBIN")],
                                 [(row["text"], row["pov_speaker"]) for row in entries])

    @given(st.sampled_from(['""', "“”", "「」"]), st.sampled_from([" ", "\u00a0", "\n\n"]))
    @example('""', "\n\n")
    def test_removing_padding_before_the_closing_quote_keeps_both_pairs(self, pair, separator):
        intro = "Chapter 1\n\nTobin washed a cup. Tobin closed the window. Tobin took a breath.\n\n"
        before = f"{intro}I read {pair[0]}THE MILL{pair[1]}"
        source_before = f"{before[:-1]} {pair[1]}"
        after = f"{pair[0]} The Harbor {pair[1]} was painted on the next sign."
        source = f"{source_before}\n\n{after}"
        row_text = f"{before}{separator}{after}"
        entries = self._run_model_rows_with_pov(source, [{"type": "NARRATOR", "text": row_text}], source.index(after))
        self.assertEqual([(before, None), (after, "TOBIN")],
                         [(row["text"], row["pov_speaker"]) for row in entries])
        self.assertEqual([[len(before) + len(separator)]],
                         list(pov.iter_pov_chunk_cuts(source, [row_text], [source.index(after)])))

    @given(st.sampled_from(['""', "“”", "「」", "『』"]), st.sampled_from([" ", "\u00a0", "\n\n"]), st.booleans())
    @example("“”", "\n\n", True)
    def test_edited_title_quotes_keep_the_following_opening_quote(self, pair, separator, add_quotes):
        start = "Chapter 1\n\nTobin washed a cup. Tobin closed the window. Tobin took a breath.\n\nI read "
        plain_title, quoted_title = "THE MILL", f"{pair[0]}THE MILL{pair[1]}"
        before = start + (quoted_title if add_quotes else plain_title)
        after = f"{pair[0]} The Harbor {pair[1]} was painted on the next sign."
        source_before = start + (plain_title if add_quotes else quoted_title)
        source = f"{source_before}\n\n{after}"
        row_text = f"{before}{separator}{after}"
        entries = self._run_model_rows_with_pov(source, [{"type": "NARRATOR", "text": row_text}], source.index(after))
        self.assertEqual([(before, None), (after, "TOBIN")],
                         [(row["text"], row["pov_speaker"]) for row in entries])
        self.assertEqual([[len(before) + len(separator)]],
                         list(pov.iter_pov_chunk_cuts(source, [row_text], [source.index(after)])))

    def test_leading_quote_padding_can_move_before_the_quote(self):
        source = "I read 「THE MILL」「 The Harbor 」 was painted on the next sign."
        chunk = "I read 「THE MILL」 「The Harbor 」 was painted on the next sign."
        self.assertEqual([[chunk.index("「The Harbor")]],
                         list(pov.iter_pov_chunk_cuts(source, [chunk], [source.index("「 The Harbor")])))

    def _run(self, **fields):
        params = {"first_person_narrator": "Alice", **fields}
        # main() folds the book's narrator into the prompt before the run.
        real = tp.run_three_pass

        def run(client, model, source, llm, chunk, **options):
            llm, _ = tp.get_attribution_prompt_params(llm, "default", None, options["first_person_narrator"])
            return real(client, model, source, llm, chunk, **options)
        with patch.object(tp, "run_three_pass", side_effect=run):
            return run_book(**params)

    def test_edited_narration_between_three_spoken_lines_keeps_every_speaker(self):
        intro = ("Tobin washed a cup. Tobin closed the window. Tobin took a breath. "
                 "Alice poured the tea. Alice checked the fire. Alice went to the door. "
                 "Rain slid down the window. The kettle steamed on the stove. I left my coat on the chair. "
                 "A cart stopped outside our house. Someone rang the bell twice. The dog fell asleep by the fire.")
        source = (f"Chapter 1\n\n{intro}\n\nI opened it. “No.” For a moment I waited. “No.” I waited… "
                  "“No.” I left the mill.")
        texts = ("Chapter 1", intro, "I opened the latch.", "No.", "I waited.", "No.", "I waited.....",
                 "No.", "I left the mill.")
        rows = [{"type": "SPOKEN" if text == "No." else "NARRATOR", "text": text} for text in texts]
        starts = [match.start() for match in re.finditer("“No.”", source)]
        for first in (1, 2):
            with self.subTest(first=first):
                entries = self._run_model_rows_with_pov(source, rows, starts[first], narrator="ALICE")
                expected = ["ALICE"] * first + ["TOBIN"] * (3 - first)
                self.assertEqual(list(zip(expected, expected, strict=True)),
                                 [(row["speaker"], row["pov_speaker"]) for row in entries if row["text"] == "No."])

    def test_marks_added_to_or_removed_from_the_words_before_never_move_a_quote_cut(self):
        for (opener, closer), title, edited, separator in itertools.product(
                ('""', "“”", "「」", "『』", "«»"), ("MILL", "{}MILL{}", "{}MILL {}"), ("MILL", "{}MILL{}", "{}MILL {}"),
                (" ", "\n\n")):
            with self.subTest(opener=opener, title=title, edited=edited, separator=separator):
                after = f"{opener}The Harbor{closer} was painted on the next sign."
                source = f"I read {title.format(opener, closer)}{separator}{after}"
                row = f"I read {edited.format(opener, closer)}{separator}{after}"
                self.assertEqual([[row.index(after)]],
                                 list(pov.iter_pov_chunk_cuts(source, [row], [source.index(after)])))

    def test_a_changed_number_of_opening_marks_never_takes_the_mark_of_the_words_before(self):
        # "|" shows the cut in the source, and where the same cut belongs in the row.
        for source, row in (
            ('I read "MILL" |""Harbor"" is', 'I read MILL |""Harbor"" is'),
            ('I read "MILL"|" Harbor" is', 'I read "MILL"|" Harbor" is'),
            ('I read "MILL" |"Harbor" is', 'I read "MILL" |Harbor is'),
            ("I read MILL |“Harbor” is", "I read “MILL ” |Harbor is"),
            ("I read « MILL » |« Harbor » is", "I read « MILL » |Harbor is"),
            ("I read » MILL « |» Harbor « is", "I read » MILL « |Harbor is"),
            ("I read „ MILL “ |„ Harbor “ is", "I read „ MILL “ |Harbor is"),
        ):
            with self.subTest(row):
                self.assertEqual([[row.index("|")]], list(pov.iter_pov_chunk_cuts(
                    source.replace("|", ""), [row.replace("|", "")], [source.index("|")])))

    @given(st.sampled_from(("“”", "„“", "„”", "「」", "『』", "«»", "»«")),
           st.sampled_from((" ", "\xa0", "\u202f")), st.sampled_from((" ", "\n\n", "\xa0")))
    @example("«»", "\u202f", "\n\n")
    @example("„“", " ", " ")
    @example("“”", " ", "\n\n")
    def test_asymmetric_padded_closers_and_whitespace_cuts_keep_quote_pairs(self, pair, pad, sep):
        opener, closer = pair
        # 1. Dropped opening mark after a padded closing mark never steals the closer.
        before = f"I read {opener}{pad}MILL{pad}{closer}"
        after_plain = "Harbor was painted."
        src_drop = f"{before}\n\n{opener}{pad}Harbor{pad}{closer} was painted."
        row_drop = f"{before} {after_plain}"
        split_drop = pov.split_rows_at_pov_cuts(
            [{"type": "NARRATOR", "text": row_drop}], src_drop, [src_drop.index(f"{opener}{pad}Harbor")])
        self.assertEqual([before, after_plain], [row["text"] for row in split_drop])
        # 2. Nested opening quotes reduced by one layer cut at the remaining opening mark.
        src_nested = f"{before}\n\n{opener}{opener}Harbor{closer}{closer} was painted."
        after_nested = f"{opener}Harbor{closer} was painted."
        row_nested = f"{before} {after_nested}"
        split_nested = pov.split_rows_at_pov_cuts(
            [{"type": "NARRATOR", "text": row_nested}], src_nested, [src_nested.index(f"{opener}{opener}Harbor")])
        self.assertEqual([before, after_nested], [row["text"] for row in split_nested])
        # 3. A cut on whitespace immediately before a padded opening quote keeps the quote pair whole.
        lead = "I left the mill."
        after_pad = f"{opener}{pad}The Harbor{pad}{closer} was loud."
        src_ws = f"{lead}{sep}{after_pad}"
        split_ws = pov.split_rows_at_pov_cuts([{"type": "NARRATOR", "text": src_ws}], src_ws, [len(lead)])
        self.assertEqual([lead, after_pad], [row["text"] for row in split_ws])

    def test_an_edited_opening_cannot_move_the_previous_paragraphs_closing_quote(self):
        intro = "Chapter 1\n\nTobin washed a cup. Tobin closed the window. Tobin took a breath.\n\n"
        tail = " was painted on the next sign."
        for pair, separator, new_marks in (
            ("«»", "\n\n", ""),
            ("»«", " ", ""),
            ("«»", "\u00a0", ""),
            ('""', "\r\n\r\n", "「」"),
            ("「」", "\n\n", "『』"),
            ("“”", " ", "「」"),
        ):
            with self.subTest(pair=pair, separator=separator):
                opener, closer = pair
                before = f"{intro}I read {opener}THE MILL {closer}"
                inner = f"{new_marks[:1]}The Harbor{new_marks[1:]}"
                source_after = f"{opener}{inner}{closer}{tail}"
                row_after = f"{opener}The Harbor{closer}{tail}" if new_marks else f"The Harbor{tail}"
                source = f"{before}\n\n{source_after}"
                row = f"{before}{separator}{row_after}"
                cut = len(before) + 2
                self.assertEqual([[len(before) + len(separator)]],
                                 list(pov.iter_pov_chunk_cuts(source, [row], [cut])))
                entries = self._run_model_rows_with_pov(source, [{"type": "NARRATOR", "text": row}], cut)
                self.assertEqual([(before, None), (row_after, "TOBIN")],
                                 [(entry["text"], entry["pov_speaker"]) for entry in entries])

    def test_a_different_opening_style_stays_with_the_new_paragraph(self):
        source_before = "I read „THE MILL “"
        after = "“The Harbor” was painted on the next sign."
        for before, separator in ((source_before, "\n\n"), ("I read THE MILL", " ")):
            with self.subTest(before=before):
                source = f"{before}\n\n„The Harbor“ was painted on the next sign."
                row = f"{before}{separator}{after}"
                self.assertEqual([[len(before) + len(separator)]],
                                 list(pov.iter_pov_chunk_cuts(source, [row], [len(before) + 2])))

    def test_marks_between_spaces_go_to_the_quotation_that_they_open_or_close(self):
        # "|" shows the cut in the source, and where the same cut belongs in the row.
        for source, row in (
            ('I read "MILL " |"Harbor" is', 'I read "MILL " |Harbor is'),
            ('I read "MILL " |"Harbor" is', 'I read "MILL " |" Harbor " is'),
            ('I read MILL |""Harbor"" is', 'I read "MILL " |"Harbor" is'),
            ('I read ""MILL" " |"Harbor" is', 'I read ""MILL" " |Harbor is'),
            ('I read "MILL ". "ROAD " |"Harbor" is', 'I read " MILL ". "ROAD " |Harbor is'),
            ("I read «“MILL” » |“Harbor” is", "I read «“MILL” » |Harbor is"),
            ("I read „MILL “ |„Harbor“ is", "I read „MILL “ |“Harbor” is"),
            ("I read „MILL“ |„ Harbor “ is", "I read „MILL“ |“ Harbor ” is"),
            ("I read MILL |„ Harbor “ is", "I read MILL |“ Harbor ” is"),
            ("I read MILL |“Harbor” is", "I read MILL |““Harbor”” is"),
            ("I read „MILL “ |„ Harbor “ is", "I read „MILL “ |“ Harbor ” is"),
            ("I read „MILL“ |„ Harbor “ is", "I read MILL |“ Harbor ” is"),
            ('I read "MILL " |"Harbor" is', 'I read MILL |" Harbor " is'),
            ('I read MILL |" “Harbor” " is', 'I read "MILL" |" “Harbor” " is'),
            # The cut can also stand between two opening marks, and the row can lose more than one.
            ("I read MILL « |« Harbor » » is", "I read MILL « |«Harbor» » is"),
            ("I read MILL |«««Harbor»»» is", "I read MILL |«Harbor» is"),
            # A quotation that stays open in the paragraph before does not change a mark in this one.
            ('"I left.\n\n"I read MILL." |"Harbor" is', '"I left.\n\n"I read MILL." |" Harbor " is'),
            ("I read MILL |« Harbor » is", "I read MILL |“\n\nHarbor ” is"),
            ('I read MILL |\u2060"Harbor" is', 'I read MILL |"Harbor" is'),
            ("« THE MILL » |« Harbor » is", "MILL » |Harbor is"),
            ("« THE MILL » |“Harbor” is", "MILL » |Harbor is"),
            ("„ THE MILL. „ROAD“ HOUSE “ |„Harbor“ is", "MILL. „ROAD“ HOUSE “ |Harbor is"),
        ):
            with self.subTest(row):
                start = len(source) - len(source.split("THE ", 1)[-1]) if row.startswith("MILL") else 0
                chunks = [source[:start].replace("|", ""), row.replace("|", "")]
                self.assertEqual([[], [row.index("|")]], list(pov.iter_pov_chunk_cuts(
                    source.replace("|", ""), chunks, [source.index("|")])))

    def test_marks_that_step_1_kept_never_move_a_cut(self):
        # The row starts inside the first title, so only the source shows which marks open and close one.
        for pair, pad, separator in itertools.product(
                ('""', "“”", "„“", "„”", "「」", "『』", "＂＂", "«»", "»«"), ("", " ", "\u202f"), (" ", "\n\n")):
            opener, closer = pair
            before, after = f"MILL{pad}{closer}", f"{opener}{pad}Harbor{pad}{closer} is"
            source = f"I read {opener}{pad}THE {before}\n\n{after}"
            rows = [{"type": "NARRATOR", "text": "I read THE"}, {"type": "NARRATOR", "text": before + separator + after}]
            with self.subTest(pair=pair, pad=pad, separator=separator):
                self.assertEqual(["I read THE", before, after], [row["text"] for row in pov.split_rows_at_pov_cuts(
                    rows, source, [source.index(after)])])

    def test_silent_characters_before_an_opening_mark_start_the_new_row(self):
        for silent in sorted(SILENT_WORD_CHARACTERS):
            before, source_after = "I read MILL.", f"{silent}“Harbor” is"
            source = f"{before}\n\n{source_after}"
            for after, cut in itertools.product((source_after, f"{silent}„Harbor“ is", f"{silent}““Harbor”” is"), (14, 15)):
                with self.subTest(after=ascii(after), cut=cut):
                    self.assertEqual([before, after], [row["text"] for row in pov.split_rows_at_pov_cuts(
                        [{"type": "NARRATOR", "text": f"{before} {after}"}], source, [cut])])

    def test_a_row_without_a_space_at_the_cut_stays_whole(self):
        source, row = "I read MILL “Harbor” is", "I read “MILL ”Harbor is"
        self.assertEqual([row], [part["text"] for part in pov.split_rows_at_pov_cuts(
            [{"type": "NARRATOR", "text": row}], source, [source.index("“")])])

    @given(st.sampled_from(('""', "“”", "„“", "„”", "「」", "『』", "＂＂", "«»", "»«")),
           st.sampled_from(("", " ", "\xa0", "\u202f")), st.sampled_from((" ", "\n")))
    @example("“”", "", " ")
    @example('""', "", "\n")
    @example("«»", "\u202f", " ")
    def test_inserted_paragraph_breaks_keep_closing_marks_with_previous_section(self, pair, pad, source_sep):
        opener, closer = pair
        before = f"I read {opener}{pad}MILL{pad}{closer}"
        # 1. Step 1 inserts a paragraph break at a mid-paragraph or single-newline cut and drops opening marks.
        src_drop = f"{before}{source_sep}{opener}{pad}Harbor{pad}{closer} was painted."
        row_drop = f"{before}\n\nHarbor was painted."
        split_drop = pov.split_rows_at_pov_cuts(
            [{"type": "NARRATOR", "text": row_drop}], src_drop, [len(before) + len(source_sep)])
        self.assertEqual([before, "Harbor was painted."], [row["text"] for row in split_drop])
        # 2. Step 1 inserts a paragraph break and reduces nested opening marks by one layer.
        src_nested = f"{before}{source_sep}{opener}{opener}{pad}Harbor{pad}{closer}{closer} was painted."
        after_nested = f"{opener}{pad}Harbor{pad}{closer} was painted."
        row_nested = f"{before}\n\n{after_nested}"
        split_nested = pov.split_rows_at_pov_cuts(
            [{"type": "NARRATOR", "text": row_nested}], src_nested, [len(before) + len(source_sep)])
        self.assertEqual([before, after_nested], [row["text"] for row in split_nested])

    def test_inserted_paragraph_breaks_prefixes_silent_chars_and_nested_orphans_keep_narrator_cuts(self):
        intro = "Chapter 1\n\nTobin washed a cup. Tobin closed the window. Tobin took a breath.\n\n"
        # 1. Production worker: inserted paragraph breaks at mid-paragraph and single-newline quote cuts.
        for source_body, row_body, marker, exp_before, exp_after in (
            ("I read “THE MILL” “The Harbor” was painted.", "I read “THE MILL”\n\nThe Harbor was painted.",
             "“The Harbor", "I read “THE MILL”", "The Harbor was painted."),
            ('I read "THE MILL" "The Harbor" was painted.', 'I read "THE MILL"\n\nThe Harbor was painted.',
             '"The Harbor', 'I read "THE MILL"', "The Harbor was painted."),
            ("I read “THE MILL”\n“The Harbor” was painted.", "I read “THE MILL”\n\nThe Harbor was painted.",
             "“The Harbor", "I read “THE MILL”", "The Harbor was painted."),
            ("I read “THE MILL” ““The Harbor”” was painted.", "I read “THE MILL”\n\n“The Harbor” was painted.",
             "““The Harbor", "I read “THE MILL”", "“The Harbor” was painted."),
            ("J'ai lu « Le Moulin » « Le Port » était peint.", "J'ai lu « Le Moulin »\n\nLe Port était peint.",
             "« Le Port", "J'ai lu « Le Moulin »", "Le Port était peint."),
            # 2. Opening quote before non-alphanumeric prefixes (single quote, apostrophe, ellipsis, dash, ¿, ¡, $, ().
            ("I read „THE MILL “\n\n„‘The Harbor’“ was painted.", "I read THE MILL “‘The Harbor’” was painted.",
             "„‘The Harbor", "I read THE MILL", "“‘The Harbor’” was painted."),
            ("I read „THE MILL “\n\n„'Tis Harbor“ was painted.", "I read THE MILL “'Tis Harbor” was painted.",
             "„'Tis Harbor", "I read THE MILL", "“'Tis Harbor” was painted."),
            ("I read „THE MILL “\n\n„…The Harbor“ was painted.", "I read THE MILL “…The Harbor” was painted.",
             "„…The Harbor", "I read THE MILL", "“…The Harbor” was painted."),
            ("I read » THE MILL «\n\n»¿Qué pasa?« dijo.", "I read THE MILL «¿Qué pasa?» dijo.",
             "»¿Qué", "I read THE MILL", "«¿Qué pasa?» dijo."),
        ):
            source = intro + source_body
            with self.subTest(body=row_body):
                entries = self._run_model_rows_with_pov(
                    source, [{"type": "NARRATOR", "text": intro + row_body}], source.index(marker))
                self.assertEqual([(intro + exp_before, None), (exp_after, "TOBIN")],
                                 [(entry["text"], entry["pov_speaker"]) for entry in entries])
        # 3. Orphan nested padded closers keep both inner and outer closing marks with the previous section.
        for source_body, prefix, tail, marker, exp_before, exp_after in (
            ("« THE “MILL” »\n\n« The Harbor » was painted.", "« THE “", "MILL” » The Harbor was painted.",
             "« The Harbor", "MILL” »", "The Harbor was painted."),
            ("„ THE „MILL“ “\n\n„ The Harbor “ was painted.", "„ THE „", "MILL“ “ The Harbor was painted.",
             "„ The Harbor", "MILL“ “", "The Harbor was painted."),
            ("« THE „ MILL “ »\n\n« The Harbor » was painted.", "« THE „", "MILL “ » The Harbor was painted.",
             "« The Harbor", "MILL “ »", "The Harbor was painted."),
            ("» THE “MILL” «\n\n» The Harbor « was painted.", "» THE “", "MILL” « The Harbor was painted.",
             "» The Harbor", "MILL” «", "The Harbor was painted."),
        ):
            source = intro + source_body
            with self.subTest(orphan=tail):
                entries = self._run_model_rows_with_pov(
                    source,
                    [{"type": "NARRATOR", "text": intro + prefix}, {"type": "NARRATOR", "text": tail}],
                    source.index(marker))
                self.assertEqual([(intro + prefix, None), (exp_before, None), (exp_after, "TOBIN")],
                                 [(entry["text"], entry["pov_speaker"]) for entry in entries])
        # 4. Silent characters beside padded or style-changed opening quotes stay with the new section.
        for silent in sorted(SILENT_WORD_CHARACTERS):
            for source, row, marker, expected in (
                (f"I read MILL.\n\n{silent}«« Harbor »» is", f"I read MILL. {silent}« Harbor » is",
                 f"{silent}««", ["I read MILL.", f"{silent}« Harbor » is"]),
                (f"I read MILL.\n\n{silent}« Harbor » is", f"I read MILL. {silent}“ Harbor ” is",
                 f"{silent}«", ["I read MILL.", f"{silent}“ Harbor ” is"]),
                (f"I read „MILL “\n\n{silent}„Harbor“ is", f"I read MILL {silent}“Harbor” is",
                 f"{silent}„", ["I read MILL", f"{silent}“Harbor” is"]),
                (f"I read „MILL “\n\n„{silent}Harbor“ is", f"I read MILL “{silent}Harbor” is",
                 f"„{silent}", ["I read MILL", f"“{silent}Harbor” is"]),
            ):
                with self.subTest(silent=ascii(silent), row=ascii(row)):
                    split = pov.split_rows_at_pov_cuts(
                        [{"type": "NARRATOR", "text": row}], source, [source.index(marker)])
                    self.assertEqual(expected, [part["text"] for part in split])
        # 5. Unclosed quote before an inserted paragraph break does not steal an opening quote after it.
        src_unclosed = 'I read "MILL "Harbor" is'
        row_unclosed = 'I read "MILL\n\n" Harbor " is'
        split_unclosed = pov.split_rows_at_pov_cuts(
            [{"type": "NARRATOR", "text": row_unclosed}], src_unclosed, [src_unclosed.index('"Harbor')])
        self.assertEqual(['I read "MILL', '" Harbor " is'], [part["text"] for part in split_unclosed])
        # 6. Padded closing guillemets followed by clause punctuation still close their quotation.
        for src_punct, row_punct, marker, exp_punct in (
            ('I read « MILL », « ROAD » « Harbor » is', 'I read « MILL », « ROAD » Harbor is',
             "« Harbor", ['I read « MILL », « ROAD »', "Harbor is"]),
            ("I read « MILL »,et\n\n«« Harbor »» is", "I read « MILL »,et « Harbor » is",
             "«« Harbor", ["I read « MILL »,et", "« Harbor » is"]),
            ('"First.\n\n"Second."\n\n""\'Tis Harbor"" is', '"First. "Second." "\'Tis Harbor" is',
             '""\'Tis', ['"First. "Second."', '"\'Tis Harbor" is']),
        ):
            with self.subTest(punct=row_punct):
                split_punct = pov.split_rows_at_pov_cuts(
                    [{"type": "NARRATOR", "text": row_punct}], src_punct, [src_punct.index(marker)])
                self.assertEqual(exp_punct, [part["text"] for part in split_punct])
        # 7. Padded opening quotes matched by a closing mark ahead are not stolen by orphan closers.
        for src_case, row_case, marker, exp_split in (
            ("I read „MILL “\n\n„ Harbor “ was painted.", "I read MILL “ Harbor ” was painted.",
             "„ Harbor", ["I read MILL", "“ Harbor ” was painted."]),
            ("I read „MILL “\n\n„ Harbor “ was painted.", "I read “MILL ” “ Harbor ” was painted.",
             "„ Harbor", ["I read “MILL ”", "“ Harbor ” was painted."]),
            ('I read "MILL "\n\n“Harbor” was painted.', 'I read MILL " Harbor " was painted.',
             "“Harbor", ["I read MILL", '" Harbor " was painted.']),
        ):
            with self.subTest(ahead=row_case):
                split_ahead = pov.split_rows_at_pov_cuts(
                    [{"type": "NARRATOR", "text": row_case}], src_case, [src_case.index(marker)])
                self.assertEqual(exp_split, [part["text"] for part in split_ahead])
        # Orphan German closer followed by padded English opening quote keeps the closer with MILL.
        src_mix = "„ THE MILL “\n\n„ Harbor “ was painted."
        split_mix = pov.split_rows_at_pov_cuts(
            [{"type": "NARRATOR", "text": "„ THE"}, {"type": "NARRATOR", "text": "MILL “ “ Harbor ” was painted."}],
            src_mix, [src_mix.index("„ Harbor")])
        self.assertEqual(["„ THE", "MILL “", "“ Harbor ” was painted."], [part["text"] for part in split_mix])

    def test_i_said_goes_to_the_narrator_of_its_section(self):
        entries, requests = self._run(pov_map=INTERLUDE)
        self.assertEqual(["ALICE", "ALICE", "TOBIN", "ALICE"],
                         [get_speaker_of(entries, f"Good evening number {n}") for n in (1, 2, 3, 4)])
        for system, message in requests:
            texts = [row["text"] for row in _get_batch(message)]
            is_interlude = any("number 3" in text for text in texts)
            teller = _PRIOR_RE.search(system)
            self.assertEqual("TOBIN" if is_interlude else "ALICE", teller[1] if teller else None)
            self.assertFalse(is_interlude and any("number 4" in text or "number 2" in text for text in texts))
        self.assertEqual({"ALICE", "TOBIN"}, {row["pov_speaker"] for row in entries})
        self.assertEqual({"TOBIN"}, {row["pov_speaker"] for row in entries if row["speaker"] == "TOBIN"})

    def test_a_narration_row_splits_at_the_section_heading(self):
        entries, _ = self._run(pov_map=INTERLUDE)
        heading = next(index for index, row in enumerate(entries) if "Interlude:" in row["text"])
        self.assertTrue(entries[heading]["text"].startswith("Interlude:"))
        self.assertEqual("ALICE", entries[heading - 1]["pov_speaker"])
        self.assertEqual("TOBIN", entries[heading]["pov_speaker"])

    def test_without_a_map_the_run_is_the_scalar_run(self):
        plain = self._run()
        self.assertEqual(plain, self._run(pov_map=None))
        self.assertEqual(plain, self._run(pov_map=[]))
        self.assertTrue(all(set(row) == {"speaker", "text", "instruct"} for row in plain[0]))
        self.assertEqual("ALICE", get_speaker_of(plain[0], "Good evening number 3"))

    def test_a_third_person_section_has_no_narrator_hint(self):
        entries, requests = self._run(pov_map=[{"chapter_index": 2, "pov_speaker": None}])
        systems = [system for system, message in requests
                   if any("number 3" in row["text"] for row in _get_batch(message))]
        self.assertTrue(systems)
        self.assertFalse(any(_PRIOR_RE.search(system) for system in systems))
        self.assertIsNone(next(row for row in entries if "number 3" in row["text"])["pov_speaker"])

    def test_a_section_narrator_works_without_a_book_narrator_and_with_a_prompt_variant(self):
        for variant in ("default", "incremental", "continuity"):
            with self.subTest(variant=variant):
                entries, _ = run_book(pov_map=INTERLUDE, attribute_prompt_variant=variant)
                self.assertEqual("TOBIN", get_speaker_of(entries, "Good evening number 3"))
                self.assertNotEqual("TOBIN", get_speaker_of(entries, "Good evening number 4"))

    def test_a_section_prior_keeps_attribution_language_notes(self):
        params = LLMGenParams(segmentation="quotes", prompt_language="fr")
        system = tp.get_section_attribution_prompt(params, "default", None, None, "TOBIN")
        self.assertIn("LANGUAGE ATTRIBUTION NOTES (French):", system)
        self.assertIn("This section is narrated in the first person by TOBIN.", system)

    def test_the_planned_system_prompt_is_the_one_that_the_run_sends(self):
        for variant, language, narrator in itertools.product(("default", "incremental", "continuity"),
                                                             ("off", "fr"), (None, "ALICE")):
            params, _ = tp.get_attribution_prompt_params(LLMGenParams(
                max_tokens=2000, temperature=0.1, segmentation="quotes", prompt_language=language),
                variant, None, narrator)
            settings = {"chunk_size": 6000, "segmentation": "quotes", "pov_map": INTERLUDE,
                        "first_person_narrator": narrator, "attribute_prompt_variant": variant}
            _, predicted, _, _ = tp.get_three_pass_planning_entries(BOOK, settings, params)
            with patch.object(preflight, "iter_planned_attribute_requests",
                              wraps=preflight.iter_planned_attribute_requests) as plan:
                tp.build_three_pass_request_preflight(BOOK, settings, 32768, 1, params=params)
            planned = [system for system, _, _ in tp.iter_planned_attribute_requests(
                *plan.call_args.args, **plan.call_args.kwargs)]
            client, requests = make_client()
            with contextlib.redirect_stdout(io.StringIO()):
                entries = tp.run_three_pass(client, "m", BOOK, params, 6000, first_person_narrator=narrator,
                                            attribute_prompt_variant=variant, pov_map=INTERLUDE)
            with self.subTest(variant=variant, language=language, narrator=narrator):
                self.assertEqual([row["text"] for row in predicted], [row["text"] for row in entries])
                self.assertEqual(planned, [system for system, _ in requests])
                # Every window of a book has the notes, or none has them.
                self.assertEqual(1, len({"LANGUAGE ATTRIBUTION NOTES" in system for system in planned}))

    def test_a_run_with_split_rows_resumes_from_every_checkpoint(self):
        cuts = [*INTERLUDE, {"char_offset": BOOK.index("Tobin carried lamp 2"), "pov_speaker": None}]
        real, saved = tp._save_three_pass_checkpoint, []
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run" / "script.json"
            output.parent.mkdir()

            def save(*args, **kwargs):
                real(*args, **kwargs)
                saved.append(Path(shutil.copytree(output.parent, Path(tmp) / str(len(saved)))) / output.name)
            options = {"pov_map": cuts, "first_person_narrator": "Alice"}
            with patch.object(tp, "_save_three_pass_checkpoint", side_effect=save):
                whole, _ = run_book(output_path=str(output), **options)
            self.assertIn("Tobin carried lamp 2.", [row["text"] for row in whole])
            chunks = [BOOK]
            controls = vars(LLMGenParams(segmentation="quotes"))
            for path in saved:
                state = load_generation_checkpoint_document(tp.three_pass_checkpoint_path(str(path)))
                self.assertTrue(tp.is_completed_prefix_matching(
                    state["segmented"], chunks, 1, segment_controls=controls,
                    quote_resolutions=tp.get_step1_quote_resolutions(chunks, controls, 1),
                    resolutions=state["resolutions"], segment_chunk_counts=state["segment_chunk_counts"]))
                self.assertEqual(whole, run_book(output_path=str(path), require_matching_checkpoint=True, **options)[0])

    def test_the_second_look_keeps_the_section_speakers(self):
        with patch.object(tp, "recheck_turn_slips", wraps=tp.recheck_turn_slips) as look:
            entries, _ = self._run(pov_map=INTERLUDE, turn_slip_recheck=True)
        self.assertEqual("TOBIN", get_speaker_of(entries, "Good evening number 3"))
        self.assertEqual({index for index, row in enumerate(entries) if row["pov_speaker"] == "TOBIN"},
                         set(look.call_args.kwargs["by_hand"]))
        self.assertEqual(set(look.call_args.kwargs["by_hand"]), set(look.call_args.kwargs["teller_excluded"]))

    def test_second_look_does_not_infer_global_teller_from_interlude(self):
        third_book = (
            "Chapter 1\n\n"
            "Tobin and Mr. Gareth and Alice stood by the gate. Tobin checked the lantern. Tobin nodded.\n\n"
            "“Watch the north door,” he said.\n\n“I will,” Alice replied.\n\n"
            "“The road is clear,” Mr. Gareth said.\n\n“Good,” Alice replied.\n\n"
            "“Check the lock,” he said.\n\n“Already locked,” Alice said.\n\n"
            "Interlude: Tobin's POV\n\nI waited by the harbor gate with Alice.\n\n"
            "“The ship is late,” I said.\n\n“It is,” Alice said.\n\n"
            "“We wait anyway,” I said.\n\n“Fine,” Alice said.\n\n"
            "“There is the lantern,” I said.\n\n“I see it,” Alice said.\n\n"
            "“Let us go,” I said.")
        turn_slip_calls = []

        def create(**kwargs):
            message = kwargs["messages"][-1]["content"]
            if "Assign a speaker" in message:
                answer = []
                for row in _get_batch(message):
                    if row["type"] != "SPOKEN":
                        answer.append({"n": row["n"], "speaker": "NARRATOR"})
                    elif any(word in row["text"] for word in ("Watch", "Check", "ship", "wait", "lantern", "Let us")):
                        answer.append({"n": row["n"], "speaker": "TOBIN"})
                    elif "road is clear" in row["text"]:
                        answer.append({"n": row["n"], "speaker": "MR. GARETH"})
                    else:
                        answer.append({"n": row["n"], "speaker": "ALICE"})
            elif "TURN MAP" in message:
                turn_slip_calls.append(message)
                answer = [{"n": 0, "speaker": "MR. GARETH"}]
            else:
                answer = [{"n": row["n"], "instruct": "Calm."} for row in _get_batch(message)]
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(answer, ensure_ascii=False)),
                finish_reason="stop")], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with contextlib.redirect_stdout(io.StringIO()):
            entries = tp.run_three_pass(
                client, "m", third_book, LLMGenParams(max_tokens=2000, temperature=0.1, segmentation="quotes"),
                6000, pov_map=[{"chapter_index": 1, "pov_speaker": "TOBIN"}], turn_slip_recheck=True)
        self.assertEqual([], turn_slip_calls)
        self.assertEqual("TOBIN", get_speaker_of(entries, "Watch the north door"))
        self.assertEqual("TOBIN", get_speaker_of(entries, "Check the lock"))
        # Free split-paragraph repair (turn_slip_recheck=False) still repairs Tobin's own tag in Ch 1.
        split_book = (
            "Chapter 1\n\nTobin stood with Alice. Tobin nodded. Tobin waited.\n\n"
            "“Watch the north door,” Tobin said, “and check the lock.”\n\n"
            "Interlude\n\nI waited.\n\n"
            "“One,” I said.\n\n“Two,” I said.\n\n“Three,” I said.")
        seg = [
            {"type": "NARRATOR", "text": "Chapter 1\n\nTobin stood with Alice. Tobin nodded. Tobin waited."},
            {"type": "SPOKEN", "text": "“Watch the north door,”"},
            {"type": "NARRATOR", "text": "Tobin said,"},
            {"type": "SPOKEN", "text": "“and check the lock.”"},
            {"type": "NARRATOR", "text": "Interlude\n\nI waited."},
            {"type": "SPOKEN", "text": "“One,”"}, {"type": "NARRATOR", "text": "I said."},
            {"type": "SPOKEN", "text": "“Two,”"}, {"type": "NARRATOR", "text": "I said."},
            {"type": "SPOKEN", "text": "“Three,”"}, {"type": "NARRATOR", "text": "I said."},
        ]
        speakers = ["NARRATOR", "TOBIN", "NARRATOR", "ALICE", "NARRATOR",
                    "TOBIN", "NARRATOR", "TOBIN", "NARRATOR", "TOBIN", "NARRATOR"]
        other_pov = set(range(4, len(seg)))
        plan = lts.build_recheck_plan(seg, speakers, split_book, settled=other_pov, narrator="",
                                      asks=False, teller_excluded=other_pov)
        self.assertIsNone(plan["found"]["teller"])
        self.assertEqual({3: "TOBIN"}, plan["repairs"])

    def test_a_checked_answer_is_judged_without_the_teller_of_another_section(self):
        # Tobin tells the interlude. In the third-person chapter, "he said" can still be Tobin's tag.
        lines = [("NARRATOR", "Tobin stood by the gate with Alice.", "NARRATOR"),
                 ("SPOKEN", "“Watch the north door,”", "ALICE"), ("NARRATOR", "he said.", "NARRATOR"),
                 ("SPOKEN", "“I will,”", "ALICE"), ("NARRATOR", "Alice replied.", "NARRATOR"),
                 ("NARRATOR", "Interlude", "NARRATOR")]
        interlude = range(len(lines) - 1, len(lines) + 6)
        for text in ("“One,”", "“Two,”", "“Three,”"):
            lines += [("SPOKEN", text, "TOBIN"), ("NARRATOR", "I said.", "NARRATOR")]
        rows = [{"type": kind, "text": text} for kind, text, _ in lines]
        source = "".join(text + (" " if kind == "SPOKEN" else "\n\n") for kind, text, _ in lines)
        plan = lts.build_recheck_plan(rows, [speaker for *_, speaker in lines], source, settled=interlude,
                                      teller_excluded=interlude)
        self.assertEqual([[1, 3]], [piece["targets"] for piece in plan["slices"]])
        checked = lts.get_checked_speakers(
            plan["page"], plan["found"], plan["slices"][0], ["TOBIN", "ALICE"], {"ALICE", "TOBIN"})
        self.assertEqual(["TOBIN", "ALICE"], [checked["speakers"][index] for index in (1, 3)])
        self.assertIsNone(checked["teller"])
        self.assertEqual(frozenset(interlude), checked["teller_excluded"])

    def test_the_second_look_reads_a_section_without_the_teller_of_the_book(self):
        source = "“One,” Alice said.\n\n“Two,” I said.\n\n“Three,” Alice said.\n\n“Four,” I said."
        rows = [{"type": "SPOKEN" if "“" in part else "NARRATOR", "text": part}
                for part in re.findall(r"“[^”]*”|[^“”\n]+\.", source)]
        speakers = ["ALICE", "NARRATOR", "TOBIN", "NARRATOR"] * 2
        page = lts.build_page(rows, source, ())
        self.assertEqual({}, lts.find_turn_slips(page, speakers, narrator="ALICE", teller_excluded=range(8))["cues"])
        # Without the exclusion the same right answers look wrong: a teller is never "Alice said".
        self.assertEqual({0, 2, 4, 6}, set(lts.find_turn_slips(page, speakers, narrator="ALICE")["cues"]))

    def test_the_fingerprint_moves_only_with_a_map(self):
        def fingerprint(**fields):
            return tp.three_pass_fingerprint(BOOK, "m", 6000, LLMGenParams(), first_person_narrator="ALICE", **fields)
        self.assertEqual(fingerprint(), fingerprint(pov_map=None))
        self.assertEqual(fingerprint(), fingerprint(pov_map=[]))
        self.assertNotEqual(fingerprint(), fingerprint(pov_map=INTERLUDE))

    def test_the_preflight_plans_the_requests_that_the_run_sends(self):
        params = LLMGenParams(max_tokens=2000, temperature=0.1, segmentation="quotes")
        third = [{"chapter_index": 2, "pov_speaker": None}]
        alice = [{"chapter_index": 1, "pov_speaker": "ALICE"}]
        for count, narrator, pov_map in ((1, None, None), (3, None, INTERLUDE), (3, "Alice", INTERLUDE),
                                         (1, None, third), (3, "Alice", third), (1, "Alice", alice)):
            _, requests = run_book(pov_map=pov_map, first_person_narrator=narrator)
            self.assertEqual(count, len(requests))
            settings = {"chunk_size": 6000, "segmentation": "quotes", "pov_map": pov_map,
                        "first_person_narrator": narrator}
            report = tp.build_three_pass_request_preflight(BOOK, settings, 32768, 1, params=params)
            planned = [row for row in report["requests"] if row["stage"] == "attribute"]
            self.assertEqual(len(requests), len(planned))
            self.assertEqual(len(requests), tp.get_three_pass_planned_calls(BOOK, settings, params)[2])
        # Direct iter_planned_attribute_requests normalizes narrator and enforces pov_map in check_only mode.
        predicted = [{"type": "SPOKEN" if "“" in part else "NARRATOR", "text": part} for part in BOOK.split("\n\n")]
        params_alice, _ = tp.get_attribution_prompt_params(params, "default", None, "ALICE")
        mixed = list(tp.iter_planned_attribute_requests(BOOK, predicted, params_alice, narrator="Alice", pov_map=INTERLUDE))
        upper = list(tp.iter_planned_attribute_requests(BOOK, predicted, params_alice, narrator="ALICE", pov_map=INTERLUDE))
        self.assertEqual(upper, mixed)
        long_name = "A" * 40 + " " + "B" * 40
        long_book = f"Chapter 1\n\n{long_name} met {long_name} and {long_name}.\n\n“Hi,” I said."
        long_pred = [{"type": "NARRATOR", "text": f"Chapter 1\n\n{long_name} met {long_name} and {long_name}."},
                     {"type": "SPOKEN", "text": "“Hi,” I said."}]
        base_req = next(tp.iter_planned_attribute_requests(long_book, long_pred, params))
        base_tokens = (len(base_req[0]) + len(base_req[1]) + 2) // 3
        tight = LLMGenParams(max_tokens=500, segmentation="quotes", max_input_tokens=base_tokens + 5)
        self.assertTrue(tp.does_attribute_layout_fit(long_book, long_pred, tight))
        self.assertFalse(tp.does_attribute_layout_fit(
            long_book, long_pred, tight, pov_map=[{"chapter_index": 0, "pov_speaker": long_name}]))


class CommandLineTests(unittest.TestCase):
    def _main(self, *extra):
        """-> the pov_map of each run that main() starts."""
        maps = []

        def run(_client, _model, text, _params, _size, **options):
            maps.append(options["pov_map"])
            entries = [{"speaker": "NARRATOR", "text": text, "instruct": "Calm."}]
            write_three_pass_completion_manifest(tp.three_pass_manifest_path(options["output_path"]), entries,
                                                 status="complete", run_id=options.get("run_id"))
            return entries
        config = {"llm_mode": "local", "llm_local": {"model_name": "m", "base_url": "http://localhost:1234/v1"}}
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            source = Path(tmp) / "book.txt"
            source.write_text(BOOK, encoding="utf-8")
            stack.enter_context(patch.object(tp.sys, "argv", [
                "three_pass_generate", str(source), "--output", str(Path(tmp) / "out.json"),
                "--segmentation", "quotes", "--no-strip-front-matter", *extra]))
            stack.enter_context(patch.object(tp, "load_app_config", return_value=config))
            stack.enter_context(patch.object(tp, "ensure_ideal_settings",
                                             return_value=(None, {"context_length": 32768}, "m")))
            stack.enter_context(patch.object(tp, "make_run_client", return_value=object()))
            stack.enter_context(patch.object(tp, "run_three_pass", side_effect=run))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            try:
                tp.main()
                code = 0
            except SystemExit as error:
                code = error.code
        return code, maps

    def test_the_run_gets_the_map_and_the_samples_do_not(self):
        option = ("--pov-map", json.dumps(INTERLUDE))
        self.assertEqual((0, [pov.get_valid_pov_map(INTERLUDE)]), self._main(*option))
        code, maps = self._main(*option, "--preflight", "--chunk-size", "300")
        self.assertEqual((0, {None}), (code, set(maps)))

    def test_a_bad_map_stops_before_the_run(self):
        for value in ("{", "{}", '[{"chapter_index": 9, "pov_speaker": "TOBIN"}]',
                      "[" * 1100 + "]" * 1100):
            with self.subTest(value=value):
                self.assertEqual((2, []), self._main("--pov-map", value))


class ReviewTests(unittest.TestCase):
    def _review(self, entries):
        """Review every window with a model that believes the narrator rule it gets."""
        seen, reviewed = [], []

        def answer(_client, _model, system, _user, *_args, **_kwargs):
            teller = re.search(r"SECTION NARRATOR: ([A-Z]+) tells", system)
            seen.append((system, teller and teller[1]))
            return [{**row, "speaker": (teller[1] if teller else "ALICE") if "Good evening" in row["text"]
                     else row["speaker"]} for row in copy.deepcopy(batch)]
        windows = rs.get_review_entry_windows(entries, {})
        for number, (start, end) in enumerate(windows, 1):
            batch = entries[start:end]
            with patch.object(rs, "call_llm_for_entries", side_effect=answer), \
                    contextlib.redirect_stdout(io.StringIO()):
                reviewed += rs.review_batch(None, "m", copy.deepcopy(batch), number, len(windows), LLMGenParams())
        return reviewed, seen, windows

    def test_review_reads_the_narrator_that_generation_used(self):
        entries, _ = run_book(pov_map=INTERLUDE, first_person_narrator="Alice")
        for row in entries:
            if "Good evening" in row["text"]:
                row["speaker"] = row["pov_speaker"]
        reviewed, seen, _ = self._review(entries)
        self.assertEqual(["ALICE", "TOBIN", "ALICE"], [teller for _, teller in seen])
        self.assertEqual(["ALICE", "ALICE", "TOBIN", "ALICE"],
                         [get_speaker_of(reviewed, f"Good evening number {n}") for n in (1, 2, 3, 4)])
        self.assertEqual([row["pov_speaker"] for row in entries], [row["pov_speaker"] for row in reviewed])

    def test_a_script_without_a_map_gets_the_same_review_as_before(self):
        entries, _ = run_book(first_person_narrator="Alice")
        _, seen, windows = self._review(entries)
        self.assertEqual([(0, len(entries))], windows)
        self.assertNotIn("SECTION NARRATOR", seen[0][0])

    def _review_cli(self, entries, concurrency, *extra):
        """Run the Review command with one row per window. -> [(row text, narrator rule)] in row order."""
        seen = []

        def answer(_client, _model, system, _user, *_args, **_kwargs):
            batch = batches.batch
            teller = re.search(r"SECTION NARRATOR: ([A-Z]+) tells", system)
            seen.append((batch[0]["text"], teller and teller[1]))
            return copy.deepcopy(batch)

        batches, real = threading.local(), rs.review_batch

        def review_batch(client, model, batch, *args, **kwargs):
            batches.batch = batch
            return real(client, model, batch, *args, **kwargs)
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            source, config = Path(tmp) / "annotated_script.json", Path(tmp) / "config.json"
            atomic_json_write(entries, source)
            atomic_json_write({"llm_mode": "local", "llm_local": {
                "base_url": "http://localhost:1234/v1", "model_name": "m", "api_key": "local", "on_this_gpu": False},
                "generation": {"review_batch_size": 1}}, config)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            for name, value in {"get_runtime_data_dir": tmp, "get_app_config_path": str(config),
                                "ensure_ideal_settings": (False, {}, "fixture"), "make_run_client": object(),
                                "get_current_status": {"loaded": False},
                                "ensure_cached_or_benchmarked_concurrency": concurrency}.items():
                stack.enter_context(patch.object(rs, name, return_value=value))
            stack.enter_context(patch.object(rs, "review_batch", side_effect=review_batch))
            stack.enter_context(patch.object(rs, "call_llm_for_entries", side_effect=answer))
            stack.enter_context(patch.object(rs.sys, "argv", ["review_script.py", "--input", str(source), *extra]))
            rs.main()
        order = {row["text"]: index for index, row in enumerate(entries)}
        return sorted(seen, key=lambda item: order[item[0]])

    def test_a_row_that_the_user_added_keeps_its_section_in_its_own_window(self):
        rows = [{"speaker": "NARRATOR", "text": f"The lamp was out on night {number}.", "instruct": "calm", **saved}
                for number, saved in enumerate([{"pov_speaker": "ALICE"}, {}, {"pov_speaker": "TOBIN"}, {},
                                                {"pov_speaker": None}])]
        for concurrency, *extra in ((1,), (3,), (1, "--context-window", "2"), (1, "--context-chars", "200")):
            with self.subTest(concurrency=concurrency, extra=extra):
                self.assertEqual(["ALICE", "ALICE", "TOBIN", "TOBIN", None],
                                 [teller for _, teller in self._review_cli(rows, concurrency, *extra)])

    def _review_in_halves(self, batch, **options):
        """Review two rows that do not fit one request. -> the system prompt of each request."""
        systems = []

        def answer(_client, _model, system, _user, *_args, attempt_observer, **_kwargs):
            systems.append(system)
            if len(systems) == 1:
                attempt_observer({"error_category": "context_budget"})
                return None
            return [copy.deepcopy(batch[len(systems) - 2])]
        with patch.object(rs, "call_llm_for_entries", side_effect=answer), contextlib.redirect_stdout(io.StringIO()):
            rs.review_batch(SimpleNamespace(switched=True), "m", copy.deepcopy(batch), 1, 1, LLMGenParams(), **options)
        return systems

    def test_the_halves_of_a_window_that_was_too_long_keep_its_narrator(self):
        saved = {"speaker": "NARRATOR", "text": "The lamp was out.", "instruct": "calm", "pov_speaker": "TOBIN"}
        added = {"speaker": "NARRATOR", "text": "The gate was shut.", "instruct": "calm"}
        for batch, options in (([added, saved], {}), ([added, added], {"section_pov_speaker": "TOBIN"})):
            self.assertEqual([True] * 3, ["SECTION NARRATOR: TOBIN tells" in system
                                          for system in self._review_in_halves(batch, **options)])

    def test_reviewed_rows_of_two_sections_are_never_joined(self):
        rows = [{"speaker": "NARRATOR", "text": "I left.", "instruct": "calm", "pov_speaker": "ALICE"},
                {"speaker": "NARRATOR", "text": "I came.", "instruct": "calm", "pov_speaker": "TOBIN"}]
        bound, _ = rs.get_review_source_binding(
            copy.deepcopy(rows), [{"speaker": "NARRATOR", "text": "I left. I came.", "instruct": "calm"}])
        self.assertEqual(["ALICE", "TOBIN"], [row["pov_speaker"] for row in bound])
        self.assertIsNone(pov.get_review_pov_rule(rows))
        self.assertIsNone(pov.get_review_pov_rule([rows[0], {**rows[1], "pov_speaker": None}]))

    def test_the_review_identity_moves_only_with_saved_narrators(self):
        config = {"llm_local": {"provider": "openai-compatible", "model_name": "m",
                                "base_url": "http://localhost:1234/v1"}, "generation": {}}
        args = SimpleNamespace(context_window=0, context_chars=0, labels_only=False, force_review=False,
                               review_pass="forward", dedupe_speakers=False, alias_registry=None,
                               remap_voice_config=None)
        row = {"speaker": "NARRATOR", "text": "I left.", "instruct": "calm"}

        def fingerprint(*rows):
            return rs.get_completed_review_fingerprint(
                config, config["llm_local"], LLMGenParams(), args, None, "m", entries=rows)
        self.assertEqual(fingerprint(), fingerprint(row))
        self.assertNotEqual(fingerprint(row), fingerprint({**row, "pov_speaker": "TOBIN"}))
        self.assertNotEqual(rs._entries_fingerprint([{**row, "pov_speaker": "TOBIN"}]),
                            rs._entries_fingerprint([{**row, "pov_speaker": "ALICE"}]))


class PropertyBudgetTests(unittest.TestCase):
    def test_every_property_runs_on_the_suite_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(12, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


class _RouteHarness(unittest.TestCase):
    def get_harness(self, source=BOOK, **config):
        harness = _Harness({}, config=_config(**config), source_text=source)
        self.addCleanup(harness.close)
        return harness


class RouteTests(_RouteHarness):
    def test_the_sections_route_lists_what_chapter_index_counts(self):
        response = self.get_harness().api("get", "/api/generate_script/pov_sections?strip_front_matter=false")
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual([(0, "Chapter 1", False), (1, "Chapter 2", False), (2, "Interlude: The Harbor", True),
                          (3, "Chapter 3", False)],
                         [(row["chapter_index"], row["heading"], row["is_candidate"])
                          for row in response.json()["sections"]])

    def test_the_sections_route_refuses_without_a_readable_source(self):
        harness = self.get_harness()
        harness.source.write_bytes(b"Chapter 1\x00")
        self.assertEqual(400, harness.api("get", "/api/generate_script/pov_sections").status_code)
        harness.source.unlink()
        self.assertEqual(400, harness.api("get", "/api/generate_script/pov_sections").status_code)
        atomic_json_write({}, harness.root / "state.json")
        self.assertEqual(400, harness.api("get", "/api/generate_script/pov_sections").status_code)

    def test_the_sections_route_refuses_a_malformed_saved_source_path(self):
        harness = self.get_harness()
        for path in (["book.txt"], [], {"x": 1}, {}, 123, 0, 1.5, True, False, None, "", "book\x00.txt", "\ud800.txt"):
            with self.subTest(path=path):
                (harness.root / "state.json").write_text(json.dumps({**harness.state, "input_file_path": path}))
                response = harness.api("get", "/api/generate_script/pov_sections")
                self.assertEqual(400, response.status_code, response.text)

    def test_bad_maps_are_a_400_that_starts_nothing(self):
        harness = self.get_harness()
        before = harness.snapshot()
        for bad in ("x", 7, {"a": 1}, [{}], [{"chapter_index": 99, "pov_speaker": "TOBIN"}],
                    [{"chapter_index": 2, "pov_speaker": "ZELDA"}], INTERLUDE * 2, INTERLUDE * 101,
                    [{"char_offset": 10**40, "pov_speaker": None}]):
            with self.subTest(bad=str(bad)[:60]):
                response = harness.api("post", "/api/generate_script", {"pov_map": bad})
                self.assertEqual(400, response.status_code, response.text)
                self.assertIn("pov_map", response.json()["detail"])
        app = FastAPI()
        app.include_router(script.router)
        with TestClient(app) as client:
            for endpoint in ("/api/generate_script", "/api/generate_script/preflight"):
                lone = client.post(endpoint, headers={"Content-Type": "application/json"},
                                   content='{"pov_map": [{"chapter_index": 2, "pov_speaker": "\\ud800"}]}')
                self.assertEqual(400, lone.status_code, lone.text)
                self.assertIn("pov_map", lone.json()["detail"])
        self.assertEqual((before, []), (harness.snapshot(), harness.scheduled))

    def test_the_map_reaches_the_worker_the_receipt_and_retry(self):
        harness = self.get_harness()
        response = harness.api("post", "/api/generate_script", {"first_person_narrator": "alice", "pov_map": INTERLUDE})
        self.assertEqual(200, response.status_code, response.text)
        command = harness.scheduled[-1][4]
        canonical = pov.get_valid_pov_map(INTERLUDE)
        self.assertEqual(canonical, json.loads(command[command.index("--pov-map") + 1]))
        state = json.loads((harness.root / "state.json").read_text())
        self.assertEqual(canonical, state["script_generation_options"]["pov_map"])
        broken = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(side_effect=RuntimeError("model stopped")))))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = harness.worker(command, lambda *_args, **_kwargs: broken, policy="fail")
            except RuntimeError:
                code = 1
        self.assertNotEqual(0, code)
        retry = harness.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, retry.status_code, retry.text)
        command = harness.scheduled[-1][4]
        self.assertEqual(canonical, json.loads(command[command.index("--pov-map") + 1]))
        client, _ = make_client()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, harness.worker(command, lambda *_args, **_kwargs: client))
        self.assertEqual(["ALICE", "ALICE", "TOBIN", "ALICE"],
                         [get_speaker_of(harness.rows(), f"Good evening number {n}") for n in (1, 2, 3, 4)])

    def test_skip_after_a_failed_step_1_keeps_the_map(self):
        harness = self.get_harness(force_segment_llm=True)
        response = harness.api("post", "/api/generate_script", {"first_person_narrator": "alice", "pov_map": INTERLUDE})
        self.assertEqual(200, response.status_code, response.text)
        broken = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_kwargs: (
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="[]"), finish_reason="stop")],
                            usage=None)))))
        client, _ = make_client()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertNotEqual(0, harness.worker(harness.scheduled[-1][4], lambda *_args, **_kwargs: broken))
            skip = harness.api("post", "/api/generate_script/skip", {"chunk": 1})
            self.assertEqual(200, skip.status_code, skip.text)
            retry = harness.api("post", "/api/generate_script/retry", {})
            self.assertEqual(200, retry.status_code, retry.text)
            self.assertEqual(0, harness.worker(harness.scheduled[-1][4], lambda *_args, **_kwargs: client))
        self.assertEqual({"ALICE", "TOBIN"}, {row["pov_speaker"] for row in harness.rows()})

    def test_retry_matches_progress_that_was_saved_without_a_receipt(self):
        harness = self.get_harness()
        canonical = pov.get_valid_pov_map(INTERLUDE)
        harness.state["script_generation_options"]["pov_map"] = canonical
        command = [*harness.admit_legacy(), "--pov-map", json.dumps(canonical)]
        broken = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(side_effect=RuntimeError("model stopped")))))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with contextlib.suppress(RuntimeError):
                harness.worker(command, lambda *_args, **_kwargs: broken, policy="fail")
        retry = harness.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, retry.status_code, retry.text)

    def test_admission_sizes_the_requests_of_the_map(self):
        settings = jobs.get_script_sizing_settings(_config())
        sizes = [jobs.get_batch_script_sizing({"filename": "book.txt", **job}, BOOK, settings, 32768, None, "missing-cast.json")
                 for job in ({}, {"pov_map": INTERLUDE})]
        self.assertEqual([1, 3], [sum(row["stage"] == "attribute" for row in report["requests"])
                                  for report, _ in sizes])
        self.assertNotEqual(sizes[0][1], sizes[1][1])

    def test_a_request_without_a_map_records_none(self):
        harness = self.get_harness()
        command, _, _, receipt = harness.admit()
        self.assertNotIn("--pov-map", command)
        self.assertNotIn("pov_map", receipt["options"])
        self.assertNotIn("pov_map", json.dumps(receipt["spec"]["settings"]))


if __name__ == "__main__":
    unittest.main()

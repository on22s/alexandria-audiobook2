"""Saves of a book that four builds wrote together. Synthetic text only (Rule 27).

`JOIN` is from before #3191, #3245 and #4525, `MARK` has those three, `NAME` has #3073, #4275, #4292 and #4605 too, and `NOW`
also has #4693 and #4696. The rows of each build are written out here as that build saved them, so a change of the current
reading cannot change them.
"""
import itertools
import unittest
from unittest import mock

from tests import hypothesis_profile  # noqa: F401
from hypothesis import given, strategies as st

import roxy_checkpoint_legacy as legacy
import roxy_checkpoint_prefix as prefix
import roxy_quote_regions as regions
import roxy_system_quotes as system
import three_pass_generate as tp
from tests.test_issue_3091_straight_quote_reading import _resumes
from tests.test_issue_4693_4695_4696_source_labels import MODES, _get_params, _get_resume_checks
from tests.test_older_source_label_resume import _get_rows
from tests.test_quote_reading_versions import DAMAGED, DAMAGED_NEW, DAMAGED_OLD, NEW_SPLIT
from tests.test_single_quote_boundaries import JOINED, OLD_SPLIT

BUILDS = JOIN, MARK, NAME, NOW = range(4)
CUE = "Huh? “I left it here.”"
NAMED, UNNAMED = ("Huh?+I left it here.",), ("-Huh?", "+I left it here.")
# The chunk, its rows from each build in the order of BUILDS, and its label in a quotes run of the older builds and of this one.
PARTS = {
    "joined": (JOINED, (OLD_SPLIT, NEW_SPLIT, NEW_SPLIT, NEW_SPLIT), ("quote_presegmented",) * 2),
    "damaged": (DAMAGED, (DAMAGED_OLD, DAMAGED_OLD, DAMAGED_NEW, DAMAGED_NEW), ("quote_forced",) * 2),
    "cue": (CUE, (NAMED, NAMED, NAMED, UNNAMED), ("quote_forced", "quote_presegmented")),
    "all": (f"{JOINED}\n\n{DAMAGED}\n\n{CUE}",
            ((*OLD_SPLIT, *DAMAGED_OLD, *NAMED), (*NEW_SPLIT, *DAMAGED_OLD, *NAMED), (*NEW_SPLIT, *DAMAGED_NEW, *NAMED),
             (*NEW_SPLIT, "+It is 6” wide", "-Ma said.\n\nHuh?", "+I left it here.")), ("quote_forced",) * 2),
    "cue first": (f"{CUE}\n\n{DAMAGED}\n\n{JOINED}",
                  ((*NAMED, "+It is 6", "-wide Ma said.\n\n‘He said", *OLD_SPLIT[1:]), (*NAMED, *DAMAGED_OLD, *NEW_SPLIT),
                   (*NAMED, *DAMAGED_NEW, *NEW_SPLIT), (*UNNAMED, *DAMAGED_NEW, *NEW_SPLIT)), ("quote_forced",) * 2),
}
PLAN_KEYS = "auto_quote_roles", "earlier_reading", "before_paragraph_join", "before_label_doubts"
WAYS = "counted", "recovery", "route with counts", "route without counts"


def _flip(row):
    """The row with the other role. Narration has no name."""
    name, sign, text = row.partition("+")
    return f"-{text}" if sign else f"+{row[1:]}"


def _get_save(mode, names, builds):
    """-> the chunks, the rows of each chunk and the labels of a run that went on from build to build"""
    chunks, parts, labels = [], [], []
    for name, build in zip(names, builds, strict=True):
        chunk, rows, marks = PARTS[name]
        chunks, parts = [*chunks, chunk], [*parts, rows[build]]
        settled = name == "joined" and build == JOIN and mode in ("auto", "lexical")  # the marks alone settled that split once
        labels.append(marks[build == NOW] if mode == "quotes" else "quote_presegmented" if settled else "clean")
    return chunks, parts, labels


def _get_answers(mode, chunks, parts, labels):
    """Both resume checks, each with and without row counts."""
    rows = _get_rows(parts)
    checks = _get_resume_checks(chunks, mode, rows, [len(part) for part in parts], labels)
    with mock.patch("tests.test_issue_3091_straight_quote_reading._read", lambda *shown: _get_rows([shown])):
        route = [_resumes(chunks, parts, mode, labels, counted=counted) for counted in (True, False)]
    return dict(zip(WAYS, (checks["counted"], checks["recovery"], *route), strict=True))


class CombinedReadingResumeTests(unittest.TestCase):
    def check(self, expected, mode, names, builds, flipped=None):
        """`flipped` is the place of a row with the wrong role: the index of its chunk and of the row in it."""
        chunks, parts, labels = _get_save(mode, names, builds)
        if flipped:
            at, index = flipped
            parts[at] = (*parts[at][:index], _flip(parts[at][index]), *parts[at][index + 1:])
        with self.subTest(mode=mode, names=names, builds=builds, flipped=flipped):
            self.assertEqual(dict.fromkeys(WAYS, expected), _get_answers(mode, chunks, parts, labels))

    def test_one_chunk_with_every_change_resumes_from_each_build(self):
        for mode, name, build in itertools.product(MODES, ("all", "cue first"), BUILDS):
            self.check(True, mode, [name], [build])

    def test_one_wrong_role_in_such_a_chunk_is_refused(self):
        for build in BUILDS:
            for index, mode in zip(range(len(PARTS["all"][1][build])), itertools.cycle((*MODES[build:], *MODES[:build]))):
                self.check(False, mode, ["all"], [build], (0, index))

    def test_no_build_joined_the_rows_of_two_readings_in_one_chunk(self):
        chunk = PARTS["all"][0]
        for mode, label in (("quotes", "quote_forced"), ("lexical", "clean"), ("llm", "clean")):
            for rows in ((*OLD_SPLIT, *DAMAGED_NEW, *NAMED), (*OLD_SPLIT, *DAMAGED_NEW[:1], "-Ma said.\n\nHuh?", "+I left it here.")):
                with self.subTest(mode=mode, rows=rows):
                    self.assertEqual(dict.fromkeys(WAYS, False), _get_answers(mode, [chunk], [rows], [label]))

    def test_each_build_goes_on_with_the_chunks_of_the_builds_before_it(self):
        names = ["joined", "damaged", "cue"]
        for mode in MODES:
            for builds in ((JOIN, JOIN, JOIN), (JOIN, MARK, NAME), (JOIN, MARK, NOW), (JOIN, NAME, NOW), (MARK, MARK, NOW)):
                self.check(True, mode, names, builds)
                self.check(False, mode, names, builds, (0, 0))
            # The chunk that needs the oldest names stands before or behind the one that needs the oldest split.
            self.check(True, mode, ["cue", "damaged", "joined"], (JOIN, JOIN, JOIN))
            self.check(True, mode, ["cue", "joined", "cue"], (NAME, NAME, NOW))

    @given(st.data(), st.sampled_from(MODES), st.lists(st.sampled_from(sorted(PARTS)), min_size=1, max_size=3))
    def test_any_run_of_the_builds_resumes_and_a_wrong_role_does_not(self, data, mode, names):
        builds = sorted(data.draw(st.lists(st.sampled_from(BUILDS), min_size=len(names), max_size=len(names))))
        self.check(True, mode, names, builds)
        # Outside a quotes run the gate leaves some roles of the other chunks to the model.
        places = [at for at, name in enumerate(names) if mode == "quotes" or name == "joined"]
        if places:
            at = data.draw(st.sampled_from(places))
            self.check(False, mode, names, builds, (at, data.draw(st.integers(0, len(PARTS[names[at]][1][builds[at]]) - 1))))

    def test_a_false_name_that_only_the_earlier_marks_show_resumes(self):
        """Since #3073 the credit inside the damaged speech keeps its marks, and then the name behind it is part of a row."""
        credit = "— Excerpt from “War and Peace”."
        chunk = f"“I said ‘go\n\n{credit}\n\nFinally:\n“Go on,” said Rin.\n\n{credit}"
        saved = ("+I said ‘go", "+— Excerpt from War and Peace", "-.", "Finally+Go on,", "-said Rin.\n\n— Excerpt from",
                 "+War and Peace", "-.")
        for mode in MODES:
            label = "quote_forced" if mode == "quotes" else "clean"
            for rows, expected in ((saved, True), ((*saved[:4], "+said Rin.\n\n— Excerpt from", *saved[5:]), False),
                                   ((*saved[:3], "Rin+Go on,", *saved[4:]), False)):
                with self.subTest(mode=mode, rows=rows):
                    self.assertEqual(dict.fromkeys(WAYS, expected), _get_answers(mode, [chunk], [rows], [label]))

    def test_a_false_name_inside_a_pre_join_single_quote_resumes(self):
        """Since #3191 the single-quoted speech joins the second paragraph, so only the pre-join reading sees `Huh?`."""
        chunk = "‘He said “run” and ran.\n\nHuh? “I left it here.” Then we left,’ she said. “Fine,” Ma said."
        saved = ("-‘He said", "+run", "-and ran.", "Huh?+I left it here.", "-Then we left,’ she said.", "+Fine,", "-Ma said.")
        for mode in MODES:
            label = "clean" if mode == "llm" else "quote_presegmented"
            with self.subTest(mode=mode):
                self.assertEqual(dict.fromkeys(WAYS, True), _get_answers(mode, [chunk], [saved], [label]))
                self.assertEqual(dict.fromkeys(WAYS, False), _get_answers(
                    mode, [chunk], [(*saved[:3], "Rin+I left it here.", *saved[4:])], [label]))
                for index in range(len(saved)):
                    flipped = (*saved[:index], _flip(saved[index]), *saved[index + 1:])
                    self.assertEqual(dict.fromkeys(WAYS, False), _get_answers(mode, [chunk], [flipped], [label]))

    def test_a_stale_label_quotes_save_with_an_earlier_unclosed_split_resumes(self):
        """An older quotes save with an unclosed split under a stale label matches `before_settled`'s unclosed split."""
        chunk = (
            '“It is 6” wide Ma said.\n\n"Go on!" "Wait," said Rin. "No.\n\n'
            'Meanwhile, "Nobody leaves this room until\n\nShe read, "The Lamp That Wept!"'
        )
        saved = ("+It is 6", "-wide Ma said.", "+Go on!", "+Wait,", "-said Rin.", "+No.",
                 "-Meanwhile,", "+Nobody leaves this room until", "-She read,", "+The Lamp That Wept!")
        self.assertEqual(dict.fromkeys(WAYS, True), _get_answers("quotes", [chunk], [saved], ["accepted"]))
        self.assertEqual(dict.fromkeys(WAYS, False), _get_answers("quotes", [chunk], [(*saved[:2], "-Go on!", *saved[3:])], ["accepted"]))

    def test_a_lexical_label_that_the_marks_did_not_earn_is_refused_beside_an_older_name(self):
        """The marks settled this split before #3073, so the label `quote_presegmented` vouches for that split only."""
        chunk, tail = "— Is 서울 “big”?\n\nInez thought, ‘Never again!’", "?\n\nInez thought, ‘Never again!’"
        prior = ("-— Is 서울", "+big", f"-{tail}")
        for cue in (NAMED, UNNAMED):
            for rows, expected in ((prior, True), ((*prior[:2], f"+{tail}"), False), (("+— Is 서울 big ?\n\nInez thought, ‘Never again!’",), False)):
                with self.subTest(cue=cue, rows=rows):
                    self.assertEqual(dict.fromkeys(WAYS, expected), _get_answers(
                        "lexical", [CUE, chunk], [cue, rows], ["clean", "quote_presegmented"]))

    def test_no_check_reads_the_book_twice_in_one_way(self):
        for mode, damaged in itertools.product(MODES, (False, True)):
            chunks, parts, labels = _get_save(mode, ["joined", "damaged", "cue"], (JOIN, JOIN, JOIN))
            rows = _get_rows(parts)
            if damaged:
                rows[0]["text"] = "Lost."
            read = mock.Mock(wraps=system.iter_chunk_quote_analyses)
            with (self.subTest(mode=mode, damaged=damaged), mock.patch.object(legacy, "iter_chunk_quote_analyses", read),
                  mock.patch.object(system, "iter_chunk_quote_analyses", read)):
                params = _get_params(mode)
                self.assertEqual(not damaged, prefix.is_completed_prefix_matching(
                    rows, chunks, 3, auto_quote_roles=tp.get_segment_auto_quote_policy(params), segment_controls=params,
                    quote_resolutions=tp.get_step1_quote_resolutions(chunks, params), resolutions=labels,
                    segment_chunk_counts=[len(part) for part in parts]))
                plans = [tuple(call.kwargs.get(key, False) for key in PLAN_KEYS) for call in read.call_args_list]
                self.assertIn(regions.BEFORE_LABEL_DOUBTS, [plan[1] for plan in plans])
                self.assertEqual(len(plans), len(set(plans)), plans)

"""Saves of a book from three builds: before #3191, #3245 and #4525, with those three, and with #3073, #4275, #4292 and #4605 too.

Synthetic text only (Rule 27). The rows of each build are written out here as that build saved them, so a change of the
current reading cannot change them.
"""
import itertools
import unittest
from unittest import mock

import pass_quality as pq
import roxy_checkpoint_prefix as prefix
import roxy_system_quotes as quotes
from three_pass_generate import quote_regions_decision
from tests.test_issue_3091_straight_quote_reading import _get_params, _resumes as _resumes_book
from tests.test_single_quote_boundaries import JOINED, LOST_WORD, MARKS, NEW_REPLY, OLD_SPLIT, RAIN, REPLY, WAYS, _flip

DAMAGED = "“It is 6” wide Ma said."
DAMAGED_OLD, DAMAGED_NEW = ("+It is 6", "-wide Ma said."), ("+It is 6” wide", "-Ma said.")
# In a quotes run the marks inside the joined speech are gone.
NEW_SPLIT = ("+He said run and ran.\n\nThen we left,", *NEW_REPLY[1:])
BOTH = f"{JOINED}\n\n{DAMAGED}"
# What the first, the second and the third build saved for `BOTH`.
FIRST, SECOND, THIRD = (*OLD_SPLIT, *DAMAGED_OLD), (*NEW_SPLIT, *DAMAGED_OLD), (*NEW_SPLIT, *DAMAGED_NEW)
LABELS = {"quotes": "quote_forced", "auto": REPLY, "lexical": REPLY, "llm": REPLY}


class QuoteReadingVersionTests(unittest.TestCase):
    def check_save(self, expected, mode, chunks, saved, labels, ways=WAYS):
        for way, has_labels, counted in ways:
            with self.subTest(mode=mode, chunks=[chunk[:20] for chunk in chunks], saved=saved, way=way):
                self.assertEqual(expected, _resumes_book(chunks, saved, mode, labels if has_labels else None, counted=counted))

    def test_the_readings_have_one_order(self):
        """No build had the later rules without the earlier three, so the oldest reading has neither."""
        for policy in (True, False):
            with self.subTest(policy=policy):
                def read(policy=policy, **options):
                    return next(pq.iter_chunk_quote_analyses([BOTH], auto_quote_roles=policy, style="", marks=None, **options))

                now, second = read(), read(earlier_reading=quotes.BEFORE_SETTLED_MARKS)
                first = read(before_paragraph_join=True)
                self.assertEqual([True, False, False], [bool(one.get("reads_settled_marks")) for one in (now, second, first)])
                self.assertEqual([True, True, False], [bool(one.get("joined_single_quote_paragraphs")) for one in (now, second, first)])
                self.assertEqual([True, False, False], [quotes.UNSETTLED_READING_KEY in one for one in (now, second, first)])
                self.assertEqual([False, True, True], [quotes.is_before_settled_marks(one) for one in (now, second, first)])
                self.assertEqual(second["regions"], now[quotes.UNSETTLED_READING_KEY]["regions"])
                self.assertEqual(first["regions"], quotes._get_analysis_before("before_paragraph_join", BOTH, now, policy)["regions"])
                self.assertEqual(first["regions"], read(before_paragraph_join=True, earlier_reading=quotes.BEFORE_SETTLED_MARKS)["regions"])

    def test_a_part_that_the_gate_reads_for_the_oldest_build_has_none_of_the_rules(self):
        from roxy_quote_vocabulary import QuoteReadingPolicy

        reading = next(pq.iter_chunk_quote_analyses(
            [BOTH], auto_quote_roles=False, style="",
            reading_policy=QuoteReadingPolicy(before_paragraph_join=True)))
        self.assertNotIn("reads_settled_marks", reading)
        self.assertTrue(quotes.is_before_settled_marks(reading))
        self.assertIn("reads_settled_marks", next(pq.iter_chunk_quote_analyses([BOTH], auto_quote_roles=False, style="")))

    def test_the_save_of_each_build_resumes_with_its_own_rows_only(self):
        for mode, label in LABELS.items():
            for rows in (FIRST, SECOND, THIRD):
                self.check_save(True, mode, [BOTH], [rows], [label], WAYS[:2])
                # Beside a mark that has no partner, Auto of the first build took any roles.
                for index in range(len(rows) if (mode, rows) != ("auto", FIRST) else 0):
                    self.check_save(False, mode, [BOTH], [_flip(rows, index)], [label], WAYS[:2])
                self.check_save(False, mode, [BOTH], [rows[:-1]], [label], WAYS[:2])

    def test_no_build_mixed_the_roles_of_two_readings(self):
        """The oldest split of the speech beside the newest one of the damaged speech is from no build."""
        for mode, label in LABELS.items():
            if mode != "auto":  # See above.
                self.check_save(False, mode, [BOTH], [(*OLD_SPLIT, *DAMAGED_NEW)], [label], WAYS[:2])

    def test_each_build_can_go_on_with_the_save_of_an_earlier_one(self):
        for mode, label in LABELS.items():
            for builds in itertools.combinations_with_replacement((FIRST, SECOND, THIRD), 3):
                chunks = [BOTH, "The rain fell.", BOTH, BOTH]
                saved = [builds[0], ("-The rain fell.",), *builds[1:]]
                labels = [label, *(["quote_forced"] if mode == "quotes" else [REPLY]), label, label]
                self.check_save(True, mode, chunks, saved, labels, WAYS[:2])
                if (mode, builds[2]) != ("auto", FIRST):
                    self.check_save(False, mode, chunks, [*saved[:3], _flip(saved[3], 0)], labels, WAYS[:1])
                if (mode, builds[0]) != ("auto", FIRST):
                    self.check_save(False, mode, chunks, [_flip(saved[0], 0), *saved[1:]], labels, WAYS[:1])

    def test_the_latest_build_can_go_on_where_only_its_own_rules_change_the_next_chunk(self):
        """The first chunk reads anew since #3191 and the next one only since #3073, so no single reading has both."""
        for mode, label in LABELS.items():
            labels = [label if mode == "llm" else MARKS, label]
            for resumes, first, later in ((True, OLD_SPLIT, DAMAGED_NEW), (False, OLD_SPLIT, _flip(DAMAGED_NEW, 1)),
                                          (False, _flip(OLD_SPLIT, 1), DAMAGED_NEW)):
                self.check_save(resumes, mode, [JOINED, DAMAGED], [first, later], labels, WAYS[:2])

    def test_a_reply_that_kept_a_dash_line_whole_resumes_beside_a_speech_with_a_later_reading(self):
        """Lexical splits `‘Go!’` from its dash line since #4466. Only #3073 changes the speech beside it."""
        dash, speech = "—He left. ‘Go!’—said Paul.", ("+We read «Home again,", "-Jem called.")
        for chunk, saved in ((f"{dash}\n“We read «Home again,” Jem called.", (f"-{dash}", *speech)),
                             (f"“We read «Home again,” Jem called.\n{dash}", (*speech, f"-{dash}"))):
            self.check_save(True, "lexical", [chunk], [saved], [REPLY], WAYS[:2])
            for index in (saved.index(f"-{dash}"), saved.index(speech[0])):
                self.check_save(False, "lexical", [chunk], [_flip(saved, index)], [REPLY], WAYS[:2])
            self.check_save(False, "lexical", [chunk], [saved], [MARKS], WAYS[:2])

    def test_a_damaged_save_stays_cheap_in_a_book_that_every_build_reads_differently(self):
        for count in (4, 12):
            with mock.patch.object(prefix, "_matches_completed_prefix", wraps=prefix._matches_completed_prefix) as match:
                longer = (*OLD_SPLIT[:-1], "-Mai said.")
                self.check_save(False, "quotes", [JOINED] * count + [DAMAGED], [OLD_SPLIT] * (count - 1) + [longer, DAMAGED_OLD],
                                [MARKS] * (count + 1), WAYS[1:2])
                self.assertLessEqual(match.call_count, 3)

    def test_only_the_chunks_that_changed_with_the_join_are_read_as_before_it(self):
        """#3073 changes `DAMAGED`, but #3191 does not. A book without such a chunk needs no reading that mixes the builds."""
        for later, row, expected in ((RAIN, "-The rain fell.", [set(), {0, 1}]),
                                     (DAMAGED, "-It is 6” wide Ma said.", [set(), {0, 1}, {0}])):
            with mock.patch.object(prefix, "_matches_completed_prefix", wraps=prefix._matches_completed_prefix) as match:
                self.check_save(False, "quotes", [JOINED, later], [OLD_SPLIT, ("+Rain", row)], [MARKS] * 2, WAYS[:1])
            self.assertEqual(expected, [set(call.kwargs.get("older_chunks", ())) for call in match.call_args_list])

    def test_a_book_without_single_quote_marks_is_never_read_as_before_the_join(self):
        """#3191, #3245 and #4525 all need such a mark, so an old split beside a lexical question needs no second reading."""
        chunk = "“Yes,” Ma said. He wore the “hero of the day” badge."
        params = _get_params("lexical")
        analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False, style="", marks=None))
        before, = prefix._get_unasked_analyses([chunk], [analysis], params)
        rows = quote_regions_decision("lexical", chunk, before)[0]
        with (mock.patch.object(prefix, "_matches_exact_completed_prefix", wraps=prefix._matches_exact_completed_prefix) as match,
              mock.patch.object(prefix, "iter_chunk_quote_analyses", wraps=prefix.iter_chunk_quote_analyses) as read):
            self.assertTrue(pq.is_completed_prefix_matching(
                rows, [chunk], 1, auto_quote_roles=False, segment_controls=params, quote_resolutions=[None], resolutions=[MARKS],
                segment_chunk_counts=[len(rows)]))
            # Each reading refuses a damaged save, so the check also reaches the search for older saves.
            self.assertFalse(pq.is_completed_prefix_matching(
                rows[:-1], [chunk], 1, auto_quote_roles=False, segment_controls=params, quote_resolutions=[None],
                resolutions=[MARKS], segment_chunk_counts=[len(rows) - 1]))
        self.assertTrue(match.called)
        self.assertFalse(any(call.kwargs["older_chunks"] for call in match.call_args_list))
        self.assertFalse(any(call.kwargs.get("before_paragraph_join") for call in read.call_args_list))

    def test_a_restart_asks_for_proof_only_where_both_readings_settle_a_single_quoted_speech(self):
        params = _get_params("llm")
        go = "‘Go home,’ Ann said."
        for expected, chunks in ((True, [go]), (True, [f"{go}\n\n{DAMAGED}"]), (False, [JOINED]), (False, [BOTH]),
                                 (True, [f"{DAMAGED}\n\n{go}"]), (True, [BOTH, go]),
                                 # Before #3073 this speech ran on and hid the one behind it.
                                 (False, [f"“We read «Home again,” Jem called.\n\n{go}"]),
                                 # The later reading takes the whole line of the credit as narration, with the tag in it.
                                 (False, ["The word “closed” hung there.\n\n— Excerpt from “War and Peace”. Ann said, ‘Go home.’"])):
            with self.subTest(chunks=chunks):
                self.assertEqual(expected, prefix.has_required_llm_single_quote_roles(chunks, len(chunks), params))
                self.assertFalse(prefix.has_required_llm_single_quote_roles(chunks, 0, params))

    def test_the_second_build_can_go_on_where_the_latest_build_changes_the_label(self):
        """A chunk from the second build must be matched against that build's own label, not the latest build's."""
        credit = "The word “closed” hung there.\n\n— Excerpt from “War and Peace”."
        second_rows = (
            *NEW_SPLIT[:-1],
            "-Ma said.\n\nThe word",
            "+closed",
            "-hung there.\n\n— Excerpt from",
            "+War and Peace",
            "-.",
        )
        chunks = [JOINED, f"{JOINED}\n\n{credit}"]
        labels = [MARKS, "quote_forced"]
        self.check_save(True, "quotes", chunks, [OLD_SPLIT, second_rows], labels, WAYS[:2])
        self.check_save(False, "quotes", chunks, [_flip(OLD_SPLIT, 1), second_rows], labels, WAYS[:2])
        self.check_save(False, "quotes", chunks, [OLD_SPLIT, _flip(second_rows, 4)], labels, WAYS[:2])

    def test_rows_from_before_a_new_lexical_question_keep_the_title_roles_of_their_build(self):
        """Since #4275 Lexical asks about the thought. #4525 had changed which `“Home”` is speech before that."""
        chunk = "‘Home,’ Ann said. “Home” is a novel.\nIt was named “Home”.\nJo thought, ‘Not yet!’"
        first = ("+Home,", "-Ann said.", "-Home", "-is a novel.\nIt was named", "+Home", "-.\nJo thought, ‘Not yet!’")
        second = _flip(_flip(first, 2), 4)
        for rows in (first, second):
            self.check_save(True, "lexical", [chunk], [rows], [MARKS], WAYS[:2])
            self.check_save(True, "lexical", [JOINED, chunk], [OLD_SPLIT, rows], [MARKS] * 2, WAYS[:2])
            for index in range(len(rows)):
                self.check_save(False, "lexical", [chunk], [_flip(rows, index)], [MARKS], WAYS[:2])
        self.check_save(True, "lexical", [chunk, JOINED], [second, NEW_REPLY], [MARKS, REPLY], WAYS[:2])
        # The first build saved the chunk with the dash line, and the second build went on.
        dash = ("-—He left.", "+Go!", "-—said Paul.\n\n‘He said", *OLD_SPLIT[1:])
        chunks = [f"—He left. ‘Go!’—said Paul.\n\n{JOINED}", chunk]
        self.check_save(True, "lexical", chunks, [dash, second], [MARKS] * 2, WAYS[:2])
        for index in range(len(second)):
            self.check_save(False, "lexical", chunks, [dash, _flip(second, index)], [MARKS] * 2, WAYS[:2])

    def test_rows_that_lost_a_word_beside_the_saves_of_two_builds(self):
        """Without row counts the lost word hides the cuts, so the walk finds where the later build went on."""
        for mode in ("auto", "lexical"):
            for new in (SECOND, THIRD):
                self.check_save(True, mode, [BOTH, RAIN, BOTH], [FIRST, LOST_WORD, new], [REPLY] * 3, WAYS[:2])
                self.check_save(False, mode, [BOTH, RAIN, BOTH], [FIRST, LOST_WORD, _flip(new, 0)], [REPLY] * 3, WAYS[:2])


if __name__ == "__main__":
    unittest.main()

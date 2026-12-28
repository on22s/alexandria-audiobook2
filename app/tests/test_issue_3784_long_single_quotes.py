"""A ‘…’ speech that is long, that goes on in the next paragraph, or that holds a possessive is no narration (#3784)."""
import unittest
from dataclasses import replace
from unittest import mock

import aisha_dash_dialogue
import aisha_quote_conventions
import dialogue_spans
import lazy_regex
import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.test_issue_2928_comma_quotes import get_client, get_part_client
from tests.test_quote_role_parse_gate import CARD, HEARD, UNPARSED
from tests.test_text_check_growth import count_calls
from tests.three_pass_family import THREE_PASS_FAMILY

LIMIT = pq._SINGLE_QUOTE_MAX_SPAN
WALK = "I walked down to the harbour and counted the boats, and then I walked back again. "
TAG = "‘Good morning,’ said Mara.\n\n"
TAG_ROWS = ("+Good morning,", "-said Mara.")
END = "‘Go home,’ said Idris."
MOTTO = "He copied the old motto “We never close,” in blue."
END_ROWS = ("+Go home,", "-said Idris.")


def read_rows(*rows):
    return [{"type": "SPOKEN" if row[0] == "+" else "NARRATOR", "text": row[1:]} for row in rows]


def get_speech(length):
    return (WALK * (length // len(WALK) + 1))[:length - 1].rstrip(" ,.").ljust(length - 1, "s") + "."


def put_straight(text):
    return text.replace("‘", "'").replace("’", "'")


class Step1TestCase(unittest.TestCase):
    params = LLMGenParams(segmentation="auto")

    def run_step1(self, chunk, rows, later=()):
        """-> (the saved rows, was the first reply accepted?) for a chunk that the chunks `later` follow"""
        client = get_client(rows)
        # Without a style, because the chunk is no book. `test_quotation_style` has these shapes in a book with a clear style.
        analysis = next(pq.iter_chunk_quote_analyses([chunk, *later], style=""))
        saved = worker.segment_chunk_adaptively(client, "stub", chunk, self.params, quote_analysis=analysis)
        return saved, client.chat.completions.create.call_count == 1

    def assert_replies(self, chunk, right, *wrong, later=()):
        self.assertEqual((read_rows(*right), True), self.run_step1(chunk, read_rows(*right), later))
        for rows in wrong:
            with self.subTest(wrong=[row[:50] for row in rows]):
                self.assertFalse(self.run_step1(chunk, read_rows(*rows), later)[1])


class LongSingleQuotesTests(Step1TestCase):
    def test_a_long_speech_is_speech_and_never_narration(self):
        for length in (LIMIT - 2, LIMIT, LIMIT + 1, LIMIT + 2, 900, 4000):
            speech = get_speech(length)
            self.assertEqual(length, len(speech))
            for spell in (str, put_straight):
                with self.subTest(length=length, spell=spell.__name__):
                    self.assert_replies(
                        spell(TAG + f"‘{speech}’ said Idris."), (*TAG_ROWS, "+" + speech, "-said Idris."),
                        (*TAG_ROWS, "-" + spell(f"‘{speech}’ said Idris.")), (*TAG_ROWS, "+" + speech, "+said Idris."))

    def test_apostrophes_in_a_long_speech_are_not_its_end(self):
        speech = get_speech(600) + " The boys’ boats were gone, and ‘Tern’ was the last of them. " + get_speech(400)
        # `boys’` can end it, so the reply decides the speech. The tag after its last possible end is narration.
        self.assert_replies(TAG + f"‘{speech}’ said Idris.", (*TAG_ROWS, "+" + speech, "-said Idris."),
                            (*TAG_ROWS, "+" + speech, "+said Idris."))

    def test_a_speech_over_paragraphs_is_speech_in_all_of_them(self):
        chunk = TAG + "‘The tide came in.\n\n‘The boats went out.\n\n‘Then it rained,’ said Idris."
        rest = ("+Then it rained,", "-said Idris.")
        self.assert_replies(
            chunk, (*TAG_ROWS, "+The tide came in.", "+The boats went out.", *rest),
            (*TAG_ROWS, "+The tide came in.", "+The boats went out.", "+Then it rained,", "+said Idris."),
            ("-‘Good morning,’ said Mara.", "+The tide came in.", "+The boats went out.", *rest),
            (*TAG_ROWS, "+The tide came in.", "+The boats left.", *rest),
            (*TAG_ROWS, "-‘The tide came in.", "-‘The boats went out.", *rest),
            (*TAG_ROWS, "+The tide came in.", "-‘The boats went out.", *rest))
        # One row can hold the whole turn.
        self.assert_replies(chunk, (*TAG_ROWS, "+The tide came in. The boats went out. Then it rained,", "-said Idris."))

    def test_a_lost_closer_leaves_only_its_own_paragraph_to_the_model(self):
        for paragraph, reply in (("‘The tide came in. He nodded.", ("+The tide came in.", "-He nodded.")),
                                 ("‘" + WALK * 8 + "He nodded.", ("+" + (WALK * 8).strip(), "-He nodded."))):
            chunk = f"{TAG}{paragraph}\n\nThe cat slept.\n\n‘Go home,’ said Idris."
            rest = ("-The cat slept.", "+Go home,", "-said Idris.")
            with self.subTest(paragraph=paragraph[:20]):
                self.assert_replies(chunk, (*TAG_ROWS, *reply, *rest),
                                    (*TAG_ROWS, *reply, "+The cat slept.", *rest[1:]),
                                    (*TAG_ROWS, *reply, rest[0], "-‘Go home,’ said Idris."))
                self.assertTrue(self.run_step1(chunk, read_rows(*TAG_ROWS, "-" + paragraph, *rest))[1])

    def test_an_apostrophe_never_takes_more_than_its_paragraph(self):
        # A straight mark before `Tis` is an apostrophe. A curly one can also open a speech.
        for mark, wrong in (("'", "+"), ("‘", None)):
            for more in ("", WALK * 8):
                paragraph = f"{mark}Tis cold in the yard, and the gate is shut. {more}".strip()
                rest = ("-The cat slept.", "+Go home,", "-said Idris.")
                with self.subTest(mark=mark, length=len(paragraph)):
                    self.assert_replies(f"{TAG}{paragraph}\n\nThe cat slept.\n\n‘Go home,’ said Idris.",
                                        (*TAG_ROWS, "-" + paragraph, *rest),
                                        (*TAG_ROWS, "-" + paragraph, "+The cat slept.", *rest[1:]),
                                        (*TAG_ROWS, "-" + paragraph, rest[0], "-‘Go home,’ said Idris."),
                                        *([(*TAG_ROWS, wrong + paragraph, *rest)] if wrong else ()))

    def test_only_a_reopened_paragraph_joins_the_row_of_the_open_one(self):
        chunk = TAG + "‘The tide came in.\n\nHe nodded.\n\n‘Go home.’ ‘Run,’ said Idris."
        lead = (*TAG_ROWS, "+The tide came in.", "-He nodded.")
        self.assert_replies(chunk, (*lead, "+Go home.", "+Run,", "-said Idris."), (*lead, "+Go home. Run,", "-said Idris."))

    def test_a_pause_in_an_open_speech_is_still_the_pause_of_a_character(self):
        chunk = TAG + "‘The tide came in.\n\n‘…’\n\n‘Go home,’ said Idris."
        rest = ("+Go home,", "-said Idris.")
        self.assert_replies(chunk, (*TAG_ROWS, "+The tide came in.", "+…", *rest),
                            (*TAG_ROWS, "+The tide came in.", "-‘…’", *rest))

    def test_a_double_quote_in_another_speech_keeps_the_open_one_for_the_model(self):
        # Here the older check of quote regions decides, not the one that compares every word.
        chunk = TAG + "‘The tide came in.\n\n‘Then he said “run” to me,’ said Idris."
        self.assert_replies(
            chunk, (*TAG_ROWS, "+The tide came in.", "+Then he said “run” to me,", "-said Idris."),
            (*TAG_ROWS, "+The tide came in.", "+Then he said “run” to me,", "+said Idris."))

    def test_double_quotes_are_the_speech_marks_of_a_book_that_pairs_them(self):
        chunk = "“Good morning,” said Mara.\n\nIt was the boys' boat. 'Twas old.\n\nHe saw ‘The Tern and left."
        analysis = next(pq.iter_chunk_quote_analyses([chunk]))
        self.assertNotIn("open_single_ranges", analysis)
        self.assert_replies("He saw ‘The Tern and left.\n\n“‘Tis late,” he told her, “I go” and he went.",
                            ("-He saw ‘The Tern and left.", "+‘Tis late,", "-he told her,", "+I go", "-and he went."),
                            ("+He saw ‘The Tern and left.", "+‘Tis late,", "-he told her,", "+I go", "-and he went."))

    def test_a_refusal_points_at_the_first_wrong_role(self):
        # The reply drops the mark of the open speech. That is no mistake, so the retry log must not name it.
        chunk = TAG + "‘The tide came in.\n\n" + END
        rows = read_rows(*TAG_ROWS, "+The tide came in.", "+Go home,", "+said Idris.")
        found = next(pq.iter_chunk_quote_analyses([chunk]))
        words = pq._get_auto_span_words(chunk, found["auto_quote_spans"], found["auto_quote_continuations"])
        self.assertEqual((5, chunk.index("said Idris")), pq._get_first_role_divergence(rows, words))

    def test_only_native_auto_reads_open_speeches(self):
        sure, still_open = (TAG + f"‘The tide came in.\n\n{rest}" for rest in ("‘Then it rained,’ said Idris.", "He nodded."))
        self.assertEqual([(28, 64, (48,))], next(pq.iter_chunk_quote_analyses([sure]))["single_speeches"])
        self.assertEqual([(28, 46, (), False, 28)], next(pq.iter_chunk_quote_analyses([still_open]))["open_single_ranges"])
        for chunk, reason in ((sure, "auto_quote_roles_disagree"), (still_open, "auto_quote_role_undecided")):
            self.assertEqual(reason, worker.quote_regions_decision(
                "auto", chunk, next(pq.iter_chunk_quote_analyses([chunk])), auto_quote_roles=True, with_reason=True)[2])
            for options in (dict(auto_quote_roles=False), dict(auto_quote_roles=pq.LEGACY_AUTO_QUOTE_ROLES), dict(earlier_reading=True)):
                with self.subTest(chunk=chunk, options=options):
                    analysis = next(pq.iter_chunk_quote_analyses([chunk], **options))
                    self.assertFalse({"single_speeches", "open_single_ranges"} & set(analysis))

    def test_a_book_that_stopped_before_this_change_resumes(self):
        # Main accepted only narration for a long speech. Those saved rows still count, and so do the right ones.
        speech = get_speech(900)
        chunks = [TAG + f"‘{speech}’ said Idris.", TAG + "‘The tide came in.\n\n‘Then it rained,’ said Idris."]
        half = (*TAG_ROWS, "-‘The tide came in.", "+Then it rained,", "-said Idris.")
        for first, second, accepted in (
                (("-" + f"‘{speech}’ said Idris.",), half, True),
                (("+" + speech, "-said Idris."), half, True),
                (("+" + speech, "-said Idris."), (*TAG_ROWS, "+The tide came in.", "+Then it rained,", "-said Idris."), True),
                (("+" + speech, "+said Idris."), half, False),
                (("+" + speech, "-said Idris."), (*TAG_ROWS, "+The tide came in.", "-‘Then it rained,’ said Idris."), False)):
            batches = [read_rows(*TAG_ROWS, *first), read_rows(*second)]
            for counts in (None, list(map(len, batches))):
                with self.subTest(first=first[0][:9], second=second[2][:9], counts=counts):
                    self.assertIs(accepted, pq.is_completed_prefix_matching(
                        sum(batches, []), chunks, 2, auto_quote_roles=True, segment_controls=self.params,
                        quote_resolutions=worker.get_step1_quote_resolutions(chunks, self.params, 2),
                        resolutions=["clean", "clean"], segment_chunk_counts=counts))

    def test_the_plan_of_a_book_reads_a_long_speech_as_speech(self):
        # The cuts come from the earlier reading. The rows that the plan expects do not.
        speech, params = get_speech(900), LLMGenParams(
            segmentation="auto", max_tokens=2048, hard_max_tokens=2048, context_length=8192)
        source = "\n\n".join([f"‘{speech}’ said Idris.", END] * 6)
        _, entries, _, _ = worker.get_three_pass_planning_entries(
            source, dict(chunk_size=6000, segmentation="auto", max_tokens=2048, hard_max_tokens=2048), params)
        self.assertEqual(["SPOKEN"] * 6, [row["type"] for row in entries if speech[:-1] in row["text"]])

    def test_the_reach_of_ranges_before_a_position(self):
        get_reach = pq.get_range_reach([(60, 70), (2, 50), (20, 30)])
        self.assertEqual([-1, 50, 50, 50, 70], [get_reach(position) for position in (2, 3, 20, 40, 61)])
        self.assertEqual(-1, pq.get_range_reach([])(5))

    def test_a_long_chunk_of_open_speeches_takes_no_square_of_steps(self):
        # Counted, because a slow computer once failed the same test with a time limit.
        # Warm lazy regexes first so a cold compile never inflates the short count.
        for mod in PASS_QUALITY_FAMILY:
            lazy_regex.compile_all(mod)
        lazy_regex.compile_all(aisha_quote_conventions)
        lazy_regex.compile_all(aisha_dash_dialogue)
        lazy_regex.compile_all(dialogue_spans)
        for piece in ("‘ab ", "‘The boys’ boats\n\n", "‘" + WALK, "'tis ‘so ", "‘a “b” c\n\n", "‘a “…” b\n\n", "‘…’ ‘x ",
                      "‘heaps’ of ", "‘The boys’ boats, ‘so.’\n\n"):
            for style in ("", "''" if piece.startswith("'") else "‘’"):
                samples = [(TAG + piece * (size // len(piece)))[:size] for size in (5_000, 10_000)]
                short, long = (count_calls(lambda text=sample, style=style: next(
                    pq.iter_chunk_quote_analyses([text], style=style))) for sample in samples)
                with self.subTest(piece=piece[:12], style=style):
                    self.assertLess(long, 2.6 * short)


class EarlyEndTests(Step1TestCase):
    """The scan ends a speech at the first mark that can close it, also at a possessive or a dropped letter."""

    # (the words up to the mark that ends no speech, the rest of the speech, the tag)
    CUT = [("Put it by the boys’", "boat,", "said Idris."), ("I was goin’", "home,", "said Idris."),
           ("Bring the lamp an’", "come home.", "Idris nodded."), ("He said “Run!” an’", "went home,", "said Idris."),
           ("The guests’", "coats are wet, an’ so are the boys’ shoes.", "He left.")]
    TERMS = "The ‘sacking’ went on, and Idris trusted the men and their riggin’."

    def test_a_speech_goes_on_after_a_possessive_and_a_dropped_letter(self):
        for head, rest, tag in self.CUT:
            for spell in (str, put_straight):
                with self.subTest(head=head, spell=spell.__name__):
                    head_, rest_ = spell(head), spell(rest)
                    self.assert_replies(
                        spell(TAG) + f"{spell('‘')}{head_} {rest_}{spell('’')} {tag}", (*TAG_ROWS, f"+{head_} {rest_}", f"-{tag}"),
                        (*TAG_ROWS, f"+{head_} {rest_}", f"+{tag}"), (*TAG_ROWS, f"-{spell('‘')}{head_}", f"+{rest_}", f"-{tag}"))

    def test_the_reply_decides_between_two_ends(self):
        # The search is wrong here, and the scan is right: a term, and then a dropped letter before the full stop.
        right = ("-The", "+sacking", "-went on, and Idris trusted the men and their riggin’.")
        for before, rows in (("", ()), (TAG, TAG_ROWS)):
            with self.subTest(before=before):
                self.assert_replies(before + self.TERMS, (*rows, *right),
                                    (*rows, "-The", "+sacking’ went on, and Idris", "-trusted the men and their riggin’."))
        # Here the marks are sure: the first one is a dropped letter, and a reply that ends the speech there loses it.
        chunk = TAG + "‘I was goin’ home by the pier,’ said Idris."
        self.assert_replies(chunk, (*TAG_ROWS, "+I was goin’ home by the pier,", "-said Idris."),
                            (*TAG_ROWS, "+I was goin", "-home by the pier,’ said Idris."),
                            (*TAG_ROWS, "+I was goin’", "-home by the pier,’ said Idris."),
                            (*TAG_ROWS, "+I was goin’ home", "-by the pier,’ said Idris."))

        # A speech that itself holds a term.
        chunk = TAG + "‘He said ‘run’ to me.’ and all,’ said Idris."
        self.assertTrue(self.run_step1(chunk, read_rows(*TAG_ROWS, "+He said ‘run’ to me.’ and all,", "-said Idris."))[1])
        self.assertFalse(self.run_step1("‘I met the boys’ he said, “stop”, the boys’ dog ran.",
                                        read_rows("-‘I met the boys’ he said,", "+stop", "-the boys’ dog ran."))[1])

    def test_a_refusal_names_the_row_behind_the_proved_end(self):
        chunk = TAG + "‘I was goin’ home,’ said Idris."
        analysis = next(pq.iter_chunk_quote_analyses([chunk]))
        for rows, number in ((("+I was goin’ home,", "+said Idris."), 4), (("+I was goin", "-home,’ said Idris."), 4)):
            with self.subTest(rows=rows):
                report = worker.validate_segment_for_params(chunk, read_rows(*TAG_ROWS, *rows), self.params, analysis)
                self.assertEqual((False, [number]), (report["passed"], [item["entry_number"] for item in report["findings"]]))

    def test_only_the_auto_gate_ends_the_speech_at_its_last_mark(self):
        chunk = TAG + "‘I was goin’ home,’ said Idris."
        self.assertEqual((28, 46), next(pq.iter_chunk_quote_analyses([chunk]))["outer_quote_pairs"][1][:2])
        for options in (dict(auto_quote_roles=False), dict(auto_quote_roles=pq.LEGACY_AUTO_QUOTE_ROLES), dict(earlier_reading=True)):
            with self.subTest(options=options):
                self.assertEqual((28, 39), next(pq.iter_chunk_quote_analyses([chunk], **options))["outer_quote_pairs"][1][:2])

    def test_a_half_finished_book_resumes_with_the_end_that_was_saved(self):
        chunks = [TAG + "‘I was goin’ home,’ said Idris.", TAG + self.TERMS, "Mara nodded."]
        for first, accepted in ((("+I was goin’ home,", "-said Idris."), True), (("+I was goin", "-home,’ said Idris."), True),
                                (("+I was goin’ home,", "+said Idris."), False)):
            batches = [read_rows(*TAG_ROWS, *first),
                       read_rows(*TAG_ROWS, "-The", "+sacking", "-went on, and Idris trusted the men and their riggin’.")]
            for counts in (None, list(map(len, batches))):
                with self.subTest(first=first, counts=counts):
                    self.assertIs(accepted, pq.is_completed_prefix_matching(
                        sum(batches, []), chunks, 2, auto_quote_roles=True, segment_controls=self.params,
                        quote_resolutions=worker.get_step1_quote_resolutions(chunks, self.params, 2),
                        resolutions=["clean", "clean"], segment_chunk_counts=counts))


class SavedCutsTests(unittest.TestCase):
    """The marks settled Mara's line as narration before. Now the model is asked, but the cuts of a book do not move."""

    LINE = "‘I was goin’ home,’ Mara said. "
    CALL = "“Go!” Mara said."

    def get_params(self, output, context):
        return LLMGenParams(segmentation="auto", max_tokens=output, hard_max_tokens=output, context_length=context)

    def get_chunks(self, book, size, plan, output=1024, context=8192):
        return [record["text"] for record in worker.get_segment_chunk_records(
            book, size, self.get_params(output, context), relocate_source_cuts=plan)]

    def test_every_plan_keeps_its_cuts(self):
        walk = "Mira saw the dog sleeping by the old gate in the dark "
        start = f"Her badge read Rev. Alder. {self.CALL} {self.LINE}{walk * 60}again. Mira ran past the Rev."
        book = f"‘The boys’ boat came in. {walk * 50}again.\n\n{start} Alder. {self.LINE}{self.CALL}"
        for plan in (worker.AUTO_QUOTE_CUT_PLAN, worker.TAIL_AUTO_CUT_PLAN, worker.BINARY_TAIL_AUTO_CUT_PLAN, True):
            with self.subTest(plan=plan), patch_family(
                    THREE_PASS_FAMILY, "analyze_outer_quote_regions", wraps=worker.analyze_outer_quote_regions) as read:
                chunks = self.get_chunks(book, len(start), plan)
                self.assertEqual((3, "Mira ran past the Rev. Alder."), (len(chunks), chunks[-1][:29]))
                self.assertEqual({True}, {call.kwargs.get("earlier_reading", True) for call in read.call_args_list} or {True})
        book = "\n\n".join([self.LINE + (WALK * 6).strip(), self.CALL] * 40)
        # The binary plans judge each size with the earlier reading. Only the last call reads the finished plan for the run.
        with patch_family(THREE_PASS_FAMILY, "iter_chunk_quote_analyses", wraps=worker.iter_chunk_quote_analyses) as read:
            self.assertEqual([len(book)], list(map(len, self.get_chunks(book, 60000, worker.BINARY_TAIL_AUTO_CUT_PLAN))))
        self.assertEqual([True, False], [call.kwargs.get("earlier_reading", False) for call in read.call_args_list])
        for plan, size in ((worker.AUTO_QUOTE_CUT_PLAN, 40000), (worker.NATIVE_AUTO_QUOTE_PLAN, 24000)):
            with self.subTest(plan=plan):
                self.assertEqual([len(book)], list(map(len, self.get_chunks(book, size, plan))))

    def test_a_chunk_that_is_too_long_for_one_request(self):
        # The marks settled this book in one chunk, so nothing ever counted its length.
        parts = [self.LINE + (WALK * 6).strip(), self.CALL]
        rows = [read_rows("+I was goin’ home,", "-Mara said. " + (WALK * 6).strip()), read_rows("+Go!", "-Mara said.")]
        book = "\n\n".join(parts * 40)
        params = self.get_params(2048, 8192)
        chunks, planned, unresolved, _ = worker.get_three_pass_planning_entries(
            book, dict(chunk_size=24000, segmentation="auto", max_tokens=2048, hard_max_tokens=2048), params)
        self.assertEqual(([len(book)], []), (list(map(len, chunks)), unresolved))
        self.assertEqual(read_rows("-" + parts[0], "+Go!"), planned[:2])

        def run_step1(chunk, client):
            labels = []
            saved = worker.segment_chunk_adaptively(client, "stub", chunk, params, resolution_sink=labels)
            return saved, labels, client.chat.completions.create.call_count

        # The model is asked about the halves.
        saved, labels, calls = run_step1(book, get_part_client(dict(zip(parts, rows, strict=True))))
        self.assertEqual((["adaptive_split"], True), (labels, saved == sum(rows * 40, [])))
        self.assertGreater(calls, 1)
        # Where it gives no answer, or where the chunk can't be split, the marks still decide, as the earlier reading has them.
        whole = "\n\n".join([self.LINE.strip(), (WALK * 300).strip(), self.CALL])
        for chunk, label in ((book, "quote_continuation_fallback"), (whole, "quote_continuation_fallback")):
            with self.subTest(size=len(chunk)):
                saved, labels, _ = run_step1(chunk, get_client("no answer"))
                self.assertEqual([label], labels)
                self.assertEqual({"NARRATOR"}, {row["type"] for row in saved if "goin’" in row["text"]})
                self.assertTrue(pq.is_completed_prefix_matching(
                    saved, [chunk], 1, auto_quote_roles=True, segment_controls=params, resolutions=labels,
                    quote_resolutions=worker.get_step1_quote_resolutions([chunk], params, 1)))
        # A reply that is almost right is better evidence than the marks.
        close = read_rows("+I was goin’ home,", "-Mara said.")
        with patch_family(THREE_PASS_FAMILY, "segment_chunk", side_effect=lambda *args, near_miss_sink, **options:
                               near_miss_sink.append((close, {
                                   "findings": [{"code": "low_ordered_trigram_recall"}],
                                   "metrics": {"ordered_trigram_recall": 0.89}})) or []):
            self.assertEqual((close, ["near_miss"]), run_step1(whole, get_client([]))[:2])
        # The marks never answer for a request that fits.
        self.assertEqual(([], ["fail"]), run_step1("\n\n".join(parts), get_client("no answer"))[:2])

    def test_only_native_auto_falls_back_to_an_earlier_reading(self):
        chunk = "The word “stop” was red. " + WALK * 200
        for change in (dict(), dict(segmentation="llm"), dict(auto_quote_roles=pq.EVENT_AUTO_QUOTE_ROLES)):
            params, labels = replace(self.get_params(1024, 4096), **change), []
            with self.subTest(change=change), patch_family(
                    THREE_PASS_FAMILY, "get_earlier_quote_analysis", wraps=pq.get_earlier_quote_analysis) as read:
                self.assertEqual([], worker.segment_chunk_adaptively(
                    get_client("no answer"), "stub", chunk, params, resolution_sink=labels))
                self.assertEqual((["fail"], not change), (labels, read.called))


class UndecidedEndTests(Step1TestCase):
    """The marks do not show where a speech ends that holds a possessive and has no closer of its own. The reply does.

    Where the next paragraph opens with the same mark, the speech goes on there. That explains the missing closer and the
    possessive, so nothing is open.
    """

    def test_the_reply_picks_the_mark_that_ends_the_speech(self):
        speech = "The boys’ tide came in. The girls’ boat left. He sat."
        ended = ("+The boys", "-tide came in. The girls’ boat left. He sat."), ("+The boys’ tide came in. The girls", "-boat left. He sat.")
        wrong = (("+The", "-boys’ tide came in. The girls’ boat left. He sat."), ("-‘The boys’", "+tide came in. The girls’ boat left. He sat."),
                 ("+The boys’", "-tide came in.", "+The girls’ boat left. He sat."), ("+The boys’", "-tide came in. The girls’", "+boat left. He sat."),
                 ("+The boys’ tide came in. The girls’", "-boat left. He sat."), ("+The boys tide came in. The girls’ boat left. He sat.",))
        lost = ("+The boys’ tide came in.", "-The girls’ boat left. He sat."), ("+The boys’ tide came in. The girls’ boat left.", "-He sat.")
        told = ("-‘" + speech,)
        for spell in (str, put_straight):
            for after, right, refused in (((), (("+" + speech,),), (*ended, *lost, told, *wrong)),
                                          (("-The cat slept.",), (("+" + speech,), *ended, *lost, told), wrong)):
                chunk = spell(TAG + "‘" + "\n\n".join([speech, *(row[1:] for row in after), END]))
                for rows in right:
                    with self.subTest(spell=spell.__name__, after=after, rows=rows):
                        self.assert_replies(chunk, *(tuple(map(spell, (*TAG_ROWS, *reply, *after, *END_ROWS))) for reply in (rows, *refused)))

    def test_the_marks_of_one_paragraph_say_nothing_about_the_next(self):
        chunk = TAG + "‘The boys’ tide came in.\n\n‘The rain stopped.\n\n‘The girls’ boat left.\n\n" + END
        first, second, third = "+The boys’ tide came in.", "+The rain stopped.", "+The girls’ boat left."
        self.assert_replies(
            chunk, (*TAG_ROWS, first, second, third, *END_ROWS),
            (*TAG_ROWS, "-‘The boys’", "+tide came in.", second, third, *END_ROWS),
            (*TAG_ROWS, first, second, "-‘The girls’", "+boat left.", *END_ROWS),
            (*TAG_ROWS, first, second, "+The girls’ boat", "-left.", *END_ROWS),
            (*TAG_ROWS, "+The boys", "-tide came in.", second, third, *END_ROWS),
            (*TAG_ROWS, first, second, "+The girls", "-boat left.", *END_ROWS),
            (*TAG_ROWS, first, second, third, "+Go home,", "+said Idris."),
            (*TAG_ROWS, first, second, third, "-‘Go home,’ said Idris."))

    def test_a_double_quotation_inside_the_speech(self):
        # In the first paragraph only the check of quote regions can read the chunk, and in the second every word is compared.
        for speech, *wrong in (
                ("So “go,” he said. The boys’ tide came in.",
                 ("-‘So “go,” he said. The boys’ tide came in.",), ("-‘So", "+go,", "-he said. The boys’ tide came in."),
                 ("+So “go,”", "-he said.", "+The boys’ tide came in.")),
                ("The boys’ “long” tide came in.", ("-‘The boys’", "+“long” tide came in."), ("+The", "-boys’ “long” tide came in.")),
                ("The boys’ tide was “long.”", ("-‘The boys’", "+tide was “long.”"))):
            with self.subTest(speech=speech):
                self.assert_replies(
                    f"{TAG}‘{speech}\n\n{END}", (*TAG_ROWS, "+" + speech, *END_ROWS),
                    (*TAG_ROWS, "+" + speech, "+Go home,", "+said Idris."), *((*TAG_ROWS, *rows, *END_ROWS) for rows in wrong))

    def test_an_open_paragraph_with_a_double_quotation_leaves_the_rest_certain(self):
        chunk = "He sat.\n\n‘The case has points,’ said he.\n\n‘I knew “him” well.\n\n‘Then I got"
        rest = ("+I knew “him” well.", "+Then I got")
        self.assert_replies(chunk, ("-He sat.", "+The case has points,", "-said he.", *rest),
                            ("-He sat.", "+The case has points,", "+said he.", *rest),
                            ("-He sat.", "+The case has points,", "-said he.", "+I knew her well.", "+Then I got"),
                            later=["there late,’ said Idris."])
        # Nobody hears the marks around `him`, so a reply may leave them out. The book's own text is saved.
        saved, is_first = self.run_step1(
            chunk, read_rows("-He sat.", "+The case has points,", "-said he.", "+I knew him well.", "+Then I got"), ["there late,’ said Idris."])
        self.assertEqual((read_rows("-He sat.", "+The case has points,", "-said he.", *rest), True), (saved, is_first))
        # The person who tells it says all of it, also the words of others and their tags.
        chunk = TAG + "‘We rode on.\n\n‘“Set me down, George,” she said, and he laughed.\n\n‘It rained."
        rows = (*TAG_ROWS, "+We rode on.", "+“Set me down, George,” she said, and he laughed.", "+It rained.")
        self.assert_replies(
            chunk, rows, *(tuple(row.replace(*words) for row in rows) for words in (("rode on", "rode off"), ("down, G", "down G"))),
            (*rows[:3], "+Set me down, George,", "-she said, and he laughed.", rows[-1]),
            (*TAG_ROWS, "-‘We rode on.", *rows[3:]), (*rows[:-1], "-‘It rained."), later=["‘Then it stopped,’ said Idris."])
        # One paragraph of such a speech can be a chunk of its own, with no other mark in it.
        for speech in ("He said, “Look, a sail!”", "“Look, a sail!” he said, and wept."):
            with self.subTest(speech=speech):
                self.assert_replies("‘" + speech, ("+" + speech,), ("+" + speech.replace("sail", "boat"),),
                                    later=["‘Then it rained,’ said Idris."])
        # Only a chunk without the check of every word is uncertain as a whole.
        self.assertFalse(next(pq.iter_chunk_quote_analyses([TAG + "‘We rode on. “Go home,” she said."]))["uncertain_single_quoted_speech"])
        # The marks alone never settle such a chunk.
        for chunk in ("He saw ‘The Tern and left. “Go home,” said Mara.", "‘The rain came in. “Go home,” said Mara."):
            with self.subTest(chunk=chunk):
                self.assertEqual("auto_quote_role_undecided", worker.quote_regions_decision(
                    "auto", chunk, next(pq.iter_chunk_quote_analyses([chunk])), auto_quote_roles=True, with_reason=True)[2])

    def test_a_speech_told_in_an_open_paragraph_is_no_narration(self):
        # She or the person who tells of her says it, so the tag settles this much.
        told = "“Set me down, George,” she said, and he laughed."
        lead, end = (*TAG_ROWS, "+We rode on."), "-It rained."
        chunk = TAG + f"‘We rode on.\n\n‘{told}\n\nIt rained."
        for right in (("+Set me down, George,", "-she said, and he laughed."), ("+" + told,)):
            with self.subTest(right=right):
                self.assert_replies(chunk, (*lead, *right, end), (*lead, "-‘" + told, end), (*lead, "-" + told, end),
                                    (*lead, "-Set me down, George,", "+she said, and he laughed.", end),
                                    (*lead, "+Set me down, George, she said, and he laughed.", end))
        # The check of quote regions knows it too.
        chunk = "‘The rain came in. “Go home,” said Mara."
        for right in (("-‘The rain came in.", "+Go home,", "-said Mara."), ("+The rain came in. “Go home,” said Mara.",)):
            with self.subTest(right=right):
                self.assert_replies(chunk, right, *(("-‘The rain came in.", "-“Go home,”", tag) for tag in ("-said Mara.", "+said Mara.")))
        # That holds on both sides of a mark that can end the paragraph's own speech.
        speech = "I met the boys’ dog. “Go home,” she said."
        told, split = ("+" + speech,), ("+I met the boys", "-dog.", "+Go home,", "-she said.")
        lost = (*TAG_ROWS, "+I met the boys", "-dog. “Go home,” she said.")
        for right in (told, split):
            with self.subTest(right=right):
                self.assert_replies(TAG + f"‘{speech}\n\nHe left.", (*TAG_ROWS, *right, "-He left."), (*lost, "-He left."))
        self.assert_replies(TAG + f"‘{speech}\n\n{END}", (*TAG_ROWS, *told, *END_ROWS), (*TAG_ROWS, *split, *END_ROWS), (*lost, *END_ROWS))
        # No tag settles a word or a phrase, so the reply does.
        for old, *replies in (("The old “Tern” lay there.", ("-‘The old", "+Tern", "-lay there.")),
                              ("The “big” dog ran.", ("-‘The", "+big", "-dog ran."))):
            for right in (*replies, ("+" + old,), ("-‘" + old,)):
                with self.subTest(right=right):
                    self.assert_replies(f"{TAG}‘{old}\n\nIt rained.", (*TAG_ROWS, *right, "-It rained."))

    def test_a_speech_can_lose_its_closer_before_the_next_one(self):
        # The next paragraph explains the missing closer as well, so ‘Run home’ can also be a quotation inside the speech.
        rest, wrong = ("+Run home,", "-said Mara."), "-tide came in."
        for after, after_rows in ((END, END_ROWS), ("He sat.", ("-He sat.",))):
            chunk = TAG + "‘The boys’ tide came in. ‘Run home,’ said Mara.\n\n" + after
            for right in (("+The boys’ tide came in.", *rest), ("+The boys’ tide came in. ‘Run home,’ said Mara.",)):
                with self.subTest(after=after, right=right):
                    self.assert_replies(
                        chunk, (*TAG_ROWS, *right, *after_rows), (*TAG_ROWS, "+The boys’ tide came in.", "-‘Run home,’ said Mara.", *after_rows),
                        (*TAG_ROWS, "+The boys’", wrong, *rest, *after_rows), (*TAG_ROWS, "+The boys’ tide", "-came in.", *rest, *after_rows),
                        (*TAG_ROWS, "+The boys’ tide came in. Run home,", "-said Mara.", *after_rows))

    def test_a_term_does_not_hide_the_speeches_behind_it(self):
        # The end of `‘heaps’ of brains` is not sure, and a later chunk can still hold it.
        speech = get_speech(900)
        chunk = f"He had ‘heaps’ of brains. It was all ‘fun’ to him. Idris said, ‘{speech}’ He nodded."
        lead = ("-He had ‘heaps’ of brains. It was all ‘fun’ to him. Idris said,",)
        self.assert_replies(chunk, (*lead, "+" + speech, "-He nodded."), (*lead, f"-‘{speech}’ He nodded."),
                            (*lead, "+" + speech, "+He nodded."), later=["Mara left. ‘Good night,’ she said."])

    def test_the_reply_decides_a_speech_that_reaches_a_later_chunk(self):
        chunk = TAG + "He sat. ‘The boys’ tide came in. The girls’ boat"
        for right in (("+The boys’ tide came in. The girls’ boat",), ("+The boys’ tide came in. The girls", "-boat")):
            with self.subTest(right=right):
                self.assert_replies(
                    chunk, (*TAG_ROWS, "-He sat.", *right), (*TAG_ROWS, "-He sat.", "+The boys’ tide", "-came in. The girls’ boat"),
                    (*TAG_ROWS, "-He sat.", "-‘The boys’", "+tide came in. The girls’ boat"),
                    (*TAG_ROWS, "-He sat.", "+The boys’ tide came in. The girls’", "-boat"), later=["left,’ said Idris."])

    def test_a_space_can_follow_the_opener(self):
        for spell in (str, put_straight):
            def rows(*texts, spell=spell):
                return tuple(map(spell, texts))

            for space in " \u2009\u200a\xa0":
                with self.subTest(spell=spell.__name__, space=space):
                    self.assert_replies(
                        spell(TAG + f"‘{space}“Go,” he said, “and be quick.”’ said Idris."),
                        rows(*TAG_ROWS, "+“Go,” he said, “and be quick.”", "-said Idris."),
                        rows(*TAG_ROWS, "+Go,", "-he said,", "+and be quick.", "-said Idris."),
                        rows(*TAG_ROWS, "+“Go,”", "-he said,", "+“and be quick.”", "-said Idris."))
                    self.assert_replies(
                        spell(TAG + f"‘{space}’Tis late, an’ cold.’ He left."),
                        rows(*TAG_ROWS, "+’Tis late, an’ cold.", "-He left."), rows(*TAG_ROWS, "+Tis late, an’ cold.", "-He left."),
                        rows(*TAG_ROWS, "+’Tis late, an’", "-cold.’ He left."), rows(*TAG_ROWS, "+’Tis late, an’ cold.", "+He left."))
                    self.assert_replies(
                        spell(TAG + f"‘{space}—Very young? Yes,’ said Idris."),
                        rows(*TAG_ROWS, "+—Very young? Yes,", "-said Idris."), rows(*TAG_ROWS, f"-‘{space}—Very young? Yes,’ said Idris."))
                    self.assert_replies(
                        spell(TAG + f"‘{space}“Go,” he said. The boys’ tide came in.\n\n" + END),
                        rows(*TAG_ROWS, "+“Go,” he said. The boys’ tide came in.", *END_ROWS),
                        rows(*TAG_ROWS, "+“Go,”", "-he said. The boys’ tide came in.", *END_ROWS))
        # Behind a word, or before a plain word, it opens nothing.
        self.assert_replies(TAG + "The word‘ “go” was his.\n\n" + END, (*TAG_ROWS, "-The word‘ “go” was his.", *END_ROWS),
                            (*TAG_ROWS, "-The word", "+“go” was his.", *END_ROWS))
        self.assert_replies(TAG + "He saw it ‘ and left.’\n\n" + END, (*TAG_ROWS, "-He saw it ‘ and left.’", *END_ROWS),
                            (*TAG_ROWS, "-He saw it", "+and left.", *END_ROWS))

    def test_a_doubled_mark_opens_one_speech(self):
        for spell in (str, put_straight):
            for tail, rows in ((".\n\n" + END, ("+‘Tis cold.", *END_ROWS)), (",’ said Idris.", ("+‘Tis cold,", "-said Idris."))):
                with self.subTest(spell=spell.__name__, tail=tail):
                    rows = tuple(map(spell, (*TAG_ROWS, *rows)))
                    self.assert_replies(spell(TAG + "‘‘Tis cold" + tail), rows)

    def test_only_native_auto_knows_these_ranges(self):
        for text in ("‘The boys’ tide came in.\n\n" + END, "‘So “go,” he said. The boys’ tide came in.\n\n" + END,
                     "‘ “Go,” he said.’\n\n" + END, "‘ ’Tis late.’ He left."):
            def get_openers(ranges, text=text, **options):
                analysis = next(pq.iter_chunk_quote_analyses([TAG + text], **options))
                return [start for key in ranges for start, *_ in analysis.get(key, ())]

            ranges = ("single_speeches", "open_single_ranges")
            self.assertIn(28, get_openers((*ranges, "outer_quote_pairs")))
            for options in (dict(auto_quote_roles=False), dict(auto_quote_roles=pq.LEGACY_AUTO_QUOTE_ROLES), dict(earlier_reading=True)):
                with self.subTest(text=text, options=options):
                    self.assertEqual([], get_openers(ranges, **options))
                    if text[1] == " ":
                        self.assertNotIn(28, get_openers(("outer_quote_pairs",), **options))

    def test_every_other_reader_of_the_marks_keeps_its_reading(self):
        # Skip, the dialogue map and the other modes read a text without the gate of native Auto.
        for text in (TAG + f"‘{get_speech(900)}’ said Idris.", TAG + "‘The boys’ boat came in,’ said Idris.", MOTTO):
            with self.subTest(text=text[:60]):
                plain, before = pq.analyze_outer_quote_regions(text), next(pq.iter_chunk_quote_analyses([text], earlier_reading=True))
                self.assertEqual({**before, "chunk_quote_context": None}, {**plain, "chunk_quote_context": None})
                self.assertFalse(pq.is_same_quote_reading(text, plain, next(pq.iter_chunk_quote_analyses([text]))))

    def test_a_chunk_without_a_ready_analysis_gets_the_reading_of_the_gate(self):
        speech = get_speech(900)
        chunk = TAG + f"‘{speech}’ said Idris."
        right, wrong = read_rows(*TAG_ROWS, "+" + speech, "-said Idris."), read_rows(*TAG_ROWS, f"-‘{speech}’ said Idris.")
        for roles in (None, {"square": "system", "angle": "narration"}):
            params = replace(self.params, bracket_roles=roles)
            with self.subTest(roles=roles):
                self.assertTrue(worker.validate_segment_for_params(chunk, right, params)["passed"])
                self.assertFalse(worker.validate_segment_for_params(chunk, wrong, params)["passed"])
                self.assertEqual(right, worker.segment_chunk(get_client(right), "stub", chunk, params))
            # The prompt says that the model decides, also for a mention that only #2928 leaves to it.
            for text in (chunk, MOTTO):
                self.assertEqual(worker.apply_segment_gate_controls("Rules.", params, chunk=text, quote_analysis=next(
                    pq.iter_chunk_quote_analyses([text]))), worker.apply_segment_gate_controls("Rules.", params, chunk=text))

    def test_a_half_finished_book_resumes_with_either_reading(self):
        chunks = [TAG + "‘The boys’ tide came in.\n\n" + END, "Mara nodded."]
        for rows, accepted in ((("+The boys", "-tide came in."), True), (("+The boys’ tide came in.",), True),
                               (("-‘The boys’ tide came in.",), True), (("-‘The boys’", "+tide came in."), False)):
            rows = read_rows(*TAG_ROWS, *rows, *END_ROWS)
            for counts in (None, [len(rows)]):
                with self.subTest(rows=rows[2], counts=counts):
                    self.assertIs(accepted, pq.is_completed_prefix_matching(
                        rows, chunks, 1, auto_quote_roles=True, segment_controls=self.params,
                        quote_resolutions=worker.get_step1_quote_resolutions(chunks, self.params, 1),
                        resolutions=["clean"], segment_chunk_counts=counts))

    def test_rows_saved_without_the_inner_quotation_marks_resume(self):
        # Before this change the marks gave these rows: the speech without its inner double quotes.
        told = "‘Don’t say “go” if she’s here,’ said Mara. He called it ‘the hut’ again."
        rows = ("+Don’t say go if she’s here,", "-said Mara. He called it ‘the hut’ again.")
        # Only the gate can accept the row of this chunk: the model dropped a comma.
        plain = ("Mira walked along the narrow stone path beside the harbor, watching the brass lanterns sway in the "
                 "evening breeze. She paused beside the wooden gate, and stepped onto the wet cobblestones.")
        gated = ("-" + plain.replace("harbor,", "harbor"),)

        def get_answers(chunks, saved, policy, labels):
            """-> does the saved book resume without the settings of the run, with them, and with the row counts too?"""
            rows, controls = sum(saved, []), LLMGenParams(segmentation="auto", auto_quote_roles=policy)
            own = worker.get_step1_quote_resolutions(chunks, controls, len(chunks))
            known = dict(segment_controls=controls, quote_resolutions=own, resolutions=labels or worker.get_missing_resolutions(own))
            return [pq.is_completed_prefix_matching(rows, chunks, len(chunks), auto_quote_roles=policy, **settings)
                    for settings in ({}, known, dict(known, segment_chunk_counts=list(map(len, saved))))]

        for spell in (str, put_straight):
            chunks, saved = [spell(told), plain], [read_rows(*map(spell, rows)), read_rows(*gated)]
            narrated = [read_rows("-" + spell(told).replace("“", "").replace("”", "")), saved[1]]
            for policy in (True, False, pq.GROUNDED_AUTO_QUOTE_ROLES):
                for labels in (["clean", "clean"], None):
                    with self.subTest(spell=spell.__name__, policy=policy, labels=labels):
                        self.assertEqual([policy in (True, False), True, True],
                                         get_answers(chunks[:1], saved[:1], policy, labels and labels[:1]))
                        self.assertEqual([False, True, True], get_answers(chunks, saved, policy, labels))
                        self.assertEqual([False] * 3, get_answers(chunks, narrated, policy, labels))

    def test_replies_to_short_texts(self):
        # With this limit a short text reaches it.
        sea = "it was late and the sea was grey and the wind blew from the north all day"
        crowd = f"‘I met the boys, {sea}, and the girls’ dog. ‘Go home,’ said Idris. ‘Run,’ said Mara. He left the boys’ room."
        paragraphs = "‘I am going,’\n\n‘And ‘Tis late. O’ them. O’ them.\n\n‘Go home, the boys’ dog ran."
        cases = [
            # A speech that is certain stays one beside a paragraph that is open.
            (["‘Go home,’ said Idris.\n\n‘I heard “Run,” and I ran."],
             [("+Go home,", "-said Idris.", "+I heard “Run,” and I ran.")],
             [("-‘Go home,’ said Idris.", "+I heard “Run,” and I ran.")]),
            ([crowd], [], [(f"+I met the boys, {sea}, and the girls’ dog.", "-‘Go home,’ said Idris.", "+Run,",
                            "-said Mara. He left the boys’ room.")]),
            (["Goin’ ‘And so ‘Go home,’ said Idris. he said. O’ them.\n\n‘Tis late. ‘I was goin’ home by.’"], [],
             [("-Goin’ ‘And so", "+Go home,", "-said Idris. he said. O’ them.\n\n‘Tis late. ‘I was goin’ home by.’")]),
            (["‘He said ‘run’ to me.’\n\n‘And ‘And so ‘He said “run” to the boys’\n\n’"], [],
             [("+He said ‘run’ to me.", "-‘And ‘And so ‘He said “run” to the boys’\n\n’")]),
            (["“Run,” he said. ‘The boys’ tide came in. The boys’ dog ran."], [],
             [("+Run,", "-he said.", "+The boys", "-tide came in. The boys’ dog ran.")]),
            (["O’ them. I know ’em. ‘I met the boys’ ''round He left. and all.’\n\n‘And"], [],
             [("-O’ them. I know ’em. ‘I met the boys’", "+'round He left. and all.’\n\n‘And")]),
            # Each paragraph of a longer speech can be the one that holds its possible end.
            ([paragraphs], [("+I am going,", "+And ‘Tis late. O’ them. O’ them.", "+Go home, the boys’ dog ran."),
                            ("+I am going,", "+And ‘Tis late. O’ them. O’ them. Go home, the boys’ dog ran.")], []),
            (["‘ ’Tis so, o’ them. ‘ ’Tis so, he said, “stop”, ''round ’Tis"],
             [("+’Tis so, o’ them. ‘ ’Tis so, he said, “stop”, ''round ’Tis",)], []),
            (["‘The boys’ dog ran.’", "he said. ‘What? I know ’em. ‘He said “run” to the boys’ I know ’em. ‘And so"
              "\n\n‘I was goin’ home by"],
             [("-he said.", "+What? I know ’em. ‘He said “run” to the boys’ I know ’em. ‘And so", "+I was goin’ home by")], []),
            # A pause splits the speech around it.
            ([f"‘I met them, {sea}. ‘…’ {sea}, the girls’ dog and the boys’ dog ran."],
             [(f"+I met them, {sea}. ‘…’", f"-{sea}, the girls’ dog and the boys’ dog ran.")], []),
            # The end is one of the marks that can close a speech, and no mark is one before a word of its own.
            (["‘Go home, goin’ to the boys’ school. ‘…’"], [("+Go home, goin’ to the boys", "-school.", "+…")], []),
            (["‘Go home, o’ them. ‘Go home.’"], [], [("+Go home, o’", "-them. ‘Go home.’")]),
            (["‘Go home, o’ them. He said, “stop”, I know ’em. ‘Go home.’ ‘Go home.’"], [],
             [("+Go home, o", "-them. He said, “stop”, I know ’em. ‘Go home.’ ‘Go home.’")]),
            (["I know ’em. And all.’ Goin’ ‘He said ‘run’ to me.’ goin’ home goin’ she said."], [],
             [("-I know ’em. And all.’ Goin’", "+He said", "-‘run’ to me.’ goin’ home goin’ she said.")]),
            (["he said. .’", "I know ’em. ‘Go home.’ ‘I was goin’ home by ‘The boys’ tide came in.", "he said. .’"], [],
             [("-I know ’em. ‘Go home.’ ‘I was goin’ home by", "+The boys’ tide came in.")]),
            (["‘What? o’ them. “Run,” he said."], [("+What? o’ them. “Run,” he said.",)], [("-‘What? o’ them. “Run,” he said.",)]),
            # A possessive and an inner quotation come before the last mark that can end this paragraph.
            (["‘Run,’ she said.", "‘The boys’ boat “came” in to the girls’ pier.", "‘And that was all,’ said Mara."],
             [("+The boys’ boat “came” in to the girls’ pier.",)],
             [("-‘The boys’ boat “came” in to the girls’ pier.",), ("-‘The boys’ boat", "+came", "-in to the girls’ pier.")]),
            (["‘I met the boys’ he said, “stop”, o’ them. ‘Go home.’"], [],
             [("-‘I met the boys’ he said, “stop”, o’ them. ‘Go home.’",)]),
            # The next paragraph goes on with the speech, so nothing ends at the possessive.
            (["‘The boys’ boat “came” in.\n\n‘Is it “late”?’"],
             [("+The boys’ boat “came” in.", "+Is it “late”?")], [("+The boys", "-boat “came” in.", "+Is it “late”?")]),
            (["‘And so o’ them."], [("+And so o’ them.",), ("-‘And so o’ them.",)], [("-‘And so o", "+them.")]),
            # Each open speech is found, also behind another one, behind `‘tis`, and before a pause.
            (["‘The boys’ tide came in.\n\n‘Go home,’ said Idris.\n\n‘The tide came in."],
             [("+The boys’ tide came in.", "+Go home,", "-said Idris.", "+The tide came in.")], []),
            (["‘Go home,’ said Idris.\n\n‘We rode on, ‘tis true.\n\n‘The tide came in."],
             [("+Go home,", "-said Idris.", "+We rode on, ‘tis true.", "+The tide came in.")], []),
            (["‘Go home,’ said Idris.\n\n‘We rode on, ‘tis true. “Run,” he said."],
             [("+Go home,", "-said Idris.", "+We rode on, ‘tis true. “Run,” he said."),
              ("+Go home,", "-said Idris.", "-‘We rode on, ‘tis true.", "+Run,", "-he said.")],
             [("+Go home,", "+said Idris.", "+We rode on, ‘tis true. “Run,” he said."),
              ("+Go home,", "-said Idris.", "-‘We rode on, ‘tis true. “Run,” he said.")]),
            (["‘We rode on.\n\n‘The tide came in.\n\n‘…’"], [("+We rode on.", "+The tide came in.", "+…")], []),
            # A mark that opens or stands inside a word ends no speech, and the outer speech holds the inner one.
            (["‘And goin’ I know ’em. ‘Go home.’ he said. goin’"], [], [("+And goin’ I know", "-em.", "+Go home.", "-he said. goin’")]),
            (["‘And o’ them. “Run,” he said."], [("+And o’ them. “Run,” he said.",)], [("-‘And o’ them.", "+Run,” he said.")]),
            (["‘He said “run” to the boys’ the boys’ dog. “Run,” he said."], [],
             [("-‘He said “run” to the boys’ the boys’ dog. “Run,” he said.",)]),
            # A pause in an open speech, and a speech with an end of its own behind a doubted one.
            (["‘We rode on, “…” she said.\n\n‘…’"], [("-‘We rode on,", "+…", "-she said.", "+…")], [("-‘We rode on, “…” she said.", "+…")]),
            (["‘The boys’ “Go,” he said.\n\n‘He said “run” to the boys’"],
             [("+The boys’ “Go,” he said.", "+He said “run” to the boys"), ("+The boys", "+Go,", "-he said.", "+He said “run” to the boys")],
             [("+The boys", "-“Go,” he said.", "+He said “run” to the boys")]),
            # The apostrophe of `‘em` opens no speech, although a “…” comes after it in its paragraph.
            (["I saw ‘em run. ‘…’ ‘Tell ‘em “no.”’ he said."], [("-I saw ‘em run.", "+…", "+Tell ‘em “no.”", "-he said.")], []),
            # A paragraph behind the sure end of a speech is no part of it.
            (["‘I met the boys’ \n\n‘And “Run,” he said. \n\n‘Go home.’ and all.’ \n\n‘And ‘…’ she said. ‘…’"], [],
             [("+I met the boys’ \n\n‘And “Run,", "-he said. \n\n‘Go home.’ and all.’ \n\n‘And ‘…’ she said. ‘…’")]),
            # The only mark that can close this speech stands inside the “…” pair.
            (["‘Hello “world’ there” Tom said."], [("+Hello “world’ there” Tom said.",)],
             [("-‘Hello “world’ there” Tom said.",), ("+Hello “world", "-there” Tom said.")]),
            (["‘ “Run, it was late, o’ them.\n\n‘And"], [], [("-‘ “Run, it was late, o", "+them.\n\n‘And")]),
            # The scan ends a mention at `ring’` and at `Roll’`. Another end leaves the text outside as certain as it was.
            (["Mara nodded. Notice ‘ring’ here— nothin’"],
             [("-Mara nodded. Notice ‘ring’ here— nothin’",), ("-Mara nodded. Notice", "+ring’ here— nothin"),
              ("-Mara nodded. Notice", "+ring", "-here— nothin’")],
             [("+Mara nodded.", "-Notice ‘ring’ here— nothin’"), ("+Mara nodded. Notice ‘ring’ here— nothin’",)]),
            (["‘They said “run” to me.’ He left. she said.", "‘He said ‘run’ to me.’ ’ he said, “stop”, He left."], [],
             [("+He said", "-run’ to me.’ ’ he said,", "+stop", "-, He left.")]),
            (["‘What? the boys’ dog. ‘…’ ’\n\nand all.’ the boys’ dog. ‘Tis late. ‘And so"],
             [("+What? the boys’ dog. ‘…’", "-and all.’ the boys’ dog. ‘Tis late. ‘And so")], []),
            (["Mara nodded. She sang ‘ ‘Rock’n’ Roll’ all day."],
             [("-Mara nodded. She sang ‘ ‘Rock’n’ Roll’ all day.",)],
             [("+Mara nodded.", "-She sang ‘ ‘Rock’n’ Roll’ all day."), ("+Mara nodded. She sang ‘ ‘Rock’n’ Roll’ all day.",)]),
        ]
        with patch_family(PASS_QUALITY_FAMILY, "_SINGLE_QUOTE_MAX_SPAN", 60):
            for chunks, right, wrong in cases:
                number = len(chunks) // 2
                analysis = list(pq.iter_chunk_quote_analyses(chunks))[number]
                for rows, accepted in [*((rows, True) for rows in right), *((rows, False) for rows in wrong)]:
                    with self.subTest(chunk=chunks[number], rows=rows):
                        self.assertIs(accepted, worker.validate_segment_for_params(
                            chunks[number], read_rows(*rows), self.params, analysis)["passed"])

    def test_the_ranges_of_a_chunk_hold_text(self):
        for text in (f"‘{WALK * 7}The girls’ dog and the boys’ dog ran. ‘…’", f"‘{WALK * 7}The boys’ dog ran. ‘…’ {WALK}The girls’ dog."):
            spans = next(pq.iter_chunk_quote_analyses([text, "‘Go home,’ he said."]))["auto_quote_spans"]
            self.assertIn("SPOKEN", [role for _, _, role in spans])
            for start, end, role in spans:
                with self.subTest(role=role, start=start):
                    self.assertTrue(text[start:end + 1].strip())

    def test_a_quote_that_the_parser_leaves_to_the_model_counts_once(self):
        text = f"{UNPARSED}{CARD} ‘Shut the east gate!’ {HEARD}\n\n‘The boys’ tide came in.\n\n{END}"
        found = next(pq.iter_chunk_quote_analyses([text]))
        self.assertEqual([text.index("‘Shut")], [item["start"] for item in found["auto_quote_abstentions"]])

    def test_a_chunk_that_starts_inside_a_quotation_is_read_as_before(self):
        chunks = ["He stopped. “…", "—»\n\n‘The witches’ feast was over.", "‘Then the boys’ dog"]
        now, before = (list(pq.iter_chunk_quote_analyses(chunks, earlier_reading=earlier))[1] for earlier in (False, True))
        self.assertEqual(1, now["initial_depth"])
        self.assertTrue(pq.is_same_quote_reading(chunks[1], before, now))

    def test_the_search_over_chunks_finds_the_same_turns(self):
        # A pause that an edge cuts is read with this search. The new openers and the longer turns are for one chunk only.
        long = "‘The boys’ dog ran.\n\n‘He met the girls’ dog.\n\n‘Then he left the boys’ room.\n\n‘He ran.’ Mara left."
        for text, turns, scanned in (
                ("' 'Tis late,' he said.", [], [(0, 12, 12, True)]), ("‘ “Go,” he said.’ Mara left.", [], [(0, 16, 16, True)]),
                (long, [(0, 9, 38, False), (46, 68, 85, False)], [(0, 85, 85, True)]),
                ("He wrote x‘ “go” on it. ‘Come,’ he said.", [(24, 30, 30, True)], [(24, 30, 30, True)])):
            with self.subTest(text=text):
                self.assertEqual(turns, pq._get_single_turns([text]))
                self.assertEqual(scanned, pq._get_single_turns([text], scanned={}))


if __name__ == "__main__":
    unittest.main()

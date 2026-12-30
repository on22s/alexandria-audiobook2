"""Step 1 reads a lost, doubled or padded quotation mark without turning the roles around (#3194, #4413, #4597, #4603, #4608)."""
import itertools
import unittest

from hypothesis import example, given, strategies as st

import three_pass_generate as tp
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests.test_issue_3091_straight_quote_reading import (
    MODES, _GateCase, _get_analyses, _get_quotes_rows, _passes, _resumes, _show)
from tests.test_issue_4562_4382_4408_4424_resume import _checkpoint, _params, _retries, _rows

HAIR = "\u200a"
TURN = "'Well, that is fine,' said Ann."
VERSE = '"Verse one\n"Verse two" she sang.'


def _decide(chunks, mode, at=-1):
    """-> (rows or None, label) of the marks for one chunk."""
    rows, label = tp.quote_regions_decision(mode, chunks[at], _get_analyses(chunks, mode)[at])[:2]
    return (None if rows is None else _show(rows)), label


class AdjacentSpeechTests(_GateCase):
    """#3194: a curly opener glued to the sentence before it starts another speech."""

    def test_two_speeches_keep_their_words_apart_with_or_without_a_space(self):
        rows = ["+Yes.", "+No,", "-she said."]
        for chunk in ("“Yes.“No,” she said.", "“Yes. “No,” she said.", "“Yes.”“No,” she said.", "“Yes.” “No,” she said."):
            self.check_gate([chunk], rows, [("+Yes.No,", "-she said."), ("+Yes.", "-No, she said."), ("+Yes.", "-No,", "+she said.")])
            self.assertEqual([rows], _get_quotes_rows([chunk]))

    def test_without_a_sentence_stop_the_model_decides_and_the_words_stay_apart(self):
        chunk = "“Yes“No,” she said."
        for mode in ("auto", "lexical"):
            self.assertIsNone(_decide([chunk], mode)[0], mode)
        self.assertEqual([["+Yes No,", "-she said."]], _get_quotes_rows([chunk]))
        self.check_gate([chunk], ("+Yes", "+No,", "-she said."), [("+Yes", "-No,", "-she said."), ("+Yes", "+No,", "+she said.")])

    def test_a_quotation_with_its_own_closer_stays_in_the_speech(self):
        chunk = "“He said.“No,” and left.” Ann sat."
        self.assertEqual([["+He said. No, and left.", "-Ann sat."]], _get_quotes_rows([chunk]))
        self.check_gate([chunk], ("+He said. No, and left.", "-Ann sat."), [("+He said.No, and left.", "-Ann sat."), ("+He said. No, and left.", "+Ann sat.")])

    def test_marks_that_say_nothing_new_leave_the_words_alone(self):
        for chunk, rows in (("“Ha!”Haha!”Hahaha!”", ["+Ha!Haha!Hahaha!"]), ("“Yes—“No,” she said.", ["+Yes—No,", "-she said."]),
                            ("“你好“世界”她说。", ["+你好世界", "-她说。"]), ("“Yes“ No,” she said.", ["+Yes No,", "-she said."])):
            with self.subTest(chunk=chunk):
                self.assertEqual([rows], _get_quotes_rows([chunk]))
                self.assertFalse(_get_analyses([chunk], "quotes")[0].get("reads_damaged_marks"))

    def test_a_carried_speech_beside_a_single_quoted_turn_keeps_the_replies_of_auto(self):
        # Auto can't check the single-quoted turn beside a closer that is only inferred.
        good = ("+Yes.", "+No,", "-she said.", "+Go,", "-he said.")
        self.check_gate(["“Wait.", "“Yes.“No,” she said. ‘Go,’ he said."], good, [(*good[:4], "+he said.")], ("auto", "lexical"))

    @given(st.sampled_from(("Yes.", "Go on!", "Who is it?", "Well…")), st.sampled_from(("No,", "Come here,", "Stop!")),
           st.sampled_from(("she said.", "Tom asked.")), st.booleans())
    @example("Yes.", "No,", "she said.", False)
    def test_the_glued_opener_reads_like_a_spaced_one(self, first, second, tag, carried):
        lead = ["“Wait."] if carried else []
        for mode in MODES:
            glued, spaced = ([*lead, f"“{first}{space}“{second}” {tag}"] for space in ("", " "))
            self.assertEqual(_decide(spaced, mode), _decide(glued, mode), mode)
            self.assertTrue(_passes(glued, ("+" + first, "+" + second, "-" + tag), mode), mode)
            self.assertFalse(_passes(glued, ("+" + first, "+" + second, "+" + tag), mode), mode)


class DoubledStraightCloserTests(_GateCase):
    """#4597: one straight closer too many does not start a speech."""

    def test_the_tag_behind_two_closers_stays_with_the_narrator(self):
        rows = ("+No.", "-she said.", "+Go,", "-he said.")
        wrong = [("+No.", "+she said.", "+Go,", "-he said."), ("+No.", "+she said.", "-Go,", "+he said.")]
        for chunk in ('"No."" she said.\n\n"Go," he said.', '"No."" she said. "Go," he said.', '"No.""" she said.\n\n"Go," he said.',
                      '“No.”" she said.\n\n"Go," he said.'):
            self.check_gate([chunk], rows, wrong)
            self.assertEqual([[*rows]], _get_quotes_rows([chunk]))
        self.check_gate(['"No."" she said.'], rows[:2], [("+No.", "+she said.")])

    def test_lexical_settles_it_like_one_closer_and_auto_asks(self):
        chunk = '"No."" she said.\n\n"Go," he said.'
        self.assertEqual(_decide([chunk.replace('""', '"')], "lexical"), _decide([chunk], "lexical"))
        self.assertIsNone(_decide([chunk], "auto")[0])

    def test_a_single_quoted_turn_beside_two_closers_keeps_its_role(self):
        for (left, right), lead, space in itertools.product(("‘’", "''"), ([], ['"Hold on. We are not there yet.']), ("", " ")):
            chunk = f'"No.""{space and " she said."}\n\nTom sat down. {left}Wait here,{right} he said.'
            told = ("-she said.",) if space else ()
            good = ("+No.", *told, "-Tom sat down.", "+Wait here,", "-he said.")
            self.check_gate([*lead, chunk], good, [(*good[:-2], "-Wait here, he said."), (*good[:-1], "+he said.")])
            # The marks beside a mark too many can't settle the roles in Auto.
            self.assertTrue(_get_analyses([*lead, chunk], "auto")[-1].get("auto_quote_unverified"))

    def test_a_second_mark_with_its_own_closer_still_opens(self):
        for chunk, rows in (('"He said ""go"" to me."', ["+He said", "+go", "+to me."]),
                            ('"No.""Yes," she said.', ["+No.", "+Yes,", "-she said."]),
                            ('"I heard "No."" he told her.', ['+I heard "No."', "-he told her."]),
                            ('"""Hello,""" he said.', ["+Hello,", "-he said."]),
                            ('"No.""Yes, and then we left.\n\n"So there!" she said.',
                             ["+No.", "+Yes, and then we left.", "+So there!", "-she said."])):
            with self.subTest(chunk=chunk):
                self.assertEqual([rows], _get_quotes_rows([chunk]))

    def test_the_second_mark_can_be_the_lost_opener_of_the_next_paragraph(self):
        first, second, last = '"Girls stay at home.""', 'They might," said the stone floor.', '"I am sure," said Ann.'
        rows, tag = ["+Girls stay at home."], ["+They might,", "-said the stone floor."]
        for chunks, saved in (([f"{first}\n\n{second}\n\n{last}"], [rows + tag + ["+I am sure,", "-said Ann."]]),
                              ([first, f"{second}\n\n{last}"], [rows, tag + ["+I am sure,", "-said Ann."]])):
            self.assertEqual(saved, _get_quotes_rows(chunks))
        for after in ("She left.", 'She heard "yes" twice.', '"Go," he said.', f"She left.\n\n{second}"):
            for chunks in ([f"{first}\n\n{after}"], [first, after]):
                single = [chunk.replace('""', '"') for chunk in chunks]
                self.assertEqual(_get_quotes_rows(single), _get_quotes_rows(chunks), after)

    def test_a_closer_with_its_own_opener_says_nothing_about_the_second_mark(self):
        rows = [["+Stay here.", "-We went on, and he said:", "+Look up there.", "-I looked."]]
        for gap in ("\n\n", " "):
            chunk = f'»Stay here.""{gap}We went on, and he said: »Look up there."" I looked.'
            self.assertEqual(rows, _get_quotes_rows([chunk]))

    def test_the_closer_can_belong_to_a_speech_from_the_last_chunk(self):
        self.check_gate(['"Go, and', 'come home."" she said.'], ("+come home.", "-she said."), [("+come home.", "+she said.")])

    def test_two_speeches_without_a_space_stay_two_speeches_in_chinese(self):
        self.assertEqual([["+你好。", "+再见。", "-她说。"]], _get_quotes_rows(['"你好。""再见。"她说。']))

    @given(st.sampled_from(("No.", "Go on,", "Who is it?", "I can’t stay—")), st.sampled_from(("she said.", "Tom asked, and sat down.")),
           st.sampled_from((" ", "\n\n")), st.sampled_from(('"Go," he said.', "The door shut.", "")),
           st.sampled_from((None, "", "He sat.\n\n")))
    @example("No.", "she said.", "\n\n", '"Go," he said.', None)
    @example("No.", "she said.", "\n\n", "The door shut.", "He sat.\n\n")
    def test_no_mode_voices_the_tag(self, speech, tag, gap, more, carried):
        # `carried` is what the chunk has in front of the speech when the last chunk left another one open.
        lead = [] if carried is None else ['"Hold on. We are not there yet.']
        doubled, single = ([*lead, f'{carried or ""}"{speech}{closer} {tag}{gap + more if more else ""}'] for closer in ('""', '"'))
        good = _get_quotes_rows(single)[-1]
        self.assertEqual(good, _get_quotes_rows(doubled)[-1])
        at = good.index("+" + speech) + 1
        for mode in MODES:
            self.assertTrue(_passes(doubled, good, mode), mode)
            self.assertFalse(_passes(doubled, [*good[:at], "+" + good[at][1:], *good[at + 1:]], mode), mode)


class LostStraightCloserTests(_GateCase):
    """#4603: the next paragraph repeats the mark, so the speech inside an open speech is not narration."""

    HEAD, LAST = '"Go on," said Tom, ', '\n\n"It is a game," said Ann.'

    def test_the_quoted_words_stay_speech_and_the_model_decides_the_rest(self):
        for tag, gap in (("He added,", "\n"), ("He added,", " "), ("Tom looked at the gate and laughed:", " ")):
            chunk = f'{self.HEAD}"you can walk home alone. {tag}{gap}"So there!"{self.LAST}'
            lead, rest = ("+Go on,", "-said Tom,"), ("+It is a game,", "-said Ann.")
            good = (*lead, "+you can walk home alone.", "-" + tag, "+So there!", *rest)
            self.check_gate([chunk], good, [
                (*lead, "+you can walk home alone. " + tag, "-So there!", *rest),
                (*lead, "+you can walk home alone.", f"-{tag} So there!", *rest),
                (*lead, "-you can walk home alone.", "-" + tag, "+So there!", *rest),
                (*lead, "+you can walk home alone.", "-" + tag, "+So there!", rest[0], "+said Ann."),
                (*lead, "+you can walk home alone.", "-" + tag, "+So there!", "-It is a game,", rest[1])])
            for mode in ("auto", "lexical"):
                self.assertIsNone(_decide([chunk], mode)[0], mode)
            [rows] = _get_quotes_rows([chunk])
            self.assertFalse(any("So there!" in row for row in rows if row[0] == "-"), rows)
            self.assertEqual([*rest], rows[-2:])

    def test_a_tag_behind_a_comma_is_for_the_model_too(self):
        chunk = f'"Go home, she said, and left the room, "So there!"{self.LAST}'
        rest = ("+It is a game,", "-said Ann.")
        self.check_gate([chunk], ("+Go home,", "-she said, and left the room,", "+So there!", *rest), [
            ("+Go home, she said, and left the room,", "-So there!", *rest), ("-Go home, she said, and left the room,", "+So there!", *rest)])
        # Marks without words beside them leave nothing to decide.
        [analysis] = _get_analyses([f'"Go home. "So there!".{self.LAST}'], "auto")
        self.assertFalse(analysis.get("unverified_carried_ranges"))

    def test_the_words_behind_the_quoted_ones_can_be_speech_or_narration(self):
        rest = ("+It is a game,", "-said Ann.")
        for lead, tag in (("Go home.", "He said,"), ("Go home,", "he said,")):
            chunk = f'"{lead} {tag} "So there!" and left the room.{self.LAST}'
            self.check_gate([chunk], ("+" + lead, "-" + tag, "+So there!", "-and left the room.", *rest), [
                ("+" + lead, "-" + tag, "-So there! and left the room.", *rest), ("-" + lead, "-" + tag, "+So there!", "-and left the room.", *rest)])
            for mode in MODES:
                self.assertTrue(_passes([chunk], (f"+{lead} {tag} So there! and left the room.", *rest), mode), mode)

    def test_a_cited_line_in_a_speech_that_goes_on_stays_in_that_speech(self):
        speech = '"I am to copy out the "Book of Names." There is the first part of it.'
        words = "I am to copy out the Book of Names. There is the first part of it."
        chunk = speech + '\n\n"Will you be ready?" he asked.'
        self.check_gate([chunk], ("+" + words, "+Will you be ready?", "-he asked."),
                        [("+I am to copy out the", "-Book of Names.", "+There is the first part of it.", "+Will you be ready?", "-he asked.")])

    def test_the_next_paragraph_can_be_in_the_next_chunk(self):
        chunks = ['"Go home. He added, "So there!"', '"It is a game," said Ann.']
        for mode in MODES:
            self.assertTrue(_passes(chunks, ("+Go home.", "-He added,", "+So there!"), mode, at=0), mode)
            self.assertFalse(_passes(chunks, ("+Go home. He added,", "-So there!"), mode, at=0), mode)
            self.assertTrue(_passes(chunks, ("+It is a game,", "-said Ann."), mode), mode)

    def test_the_speech_can_run_into_the_chunk(self):
        chunks = ['"He took the blindfold, and I laughed, because it was no use if',
                  'the driver knew the "Book of Names" by heart.\n\n"So we went in," she said.']
        rest = ("+So we went in,", "-she said.")
        self.check_gate(chunks, ("+the driver knew the Book of Names by heart.", *rest), [
            ("+the driver knew the", "-Book of Names", "+by heart.", *rest),
            ("+the driver knew the Book of Names by heart.", "-So we went in,", "+she said.")])
        self.assertIn("+Book of Names", _get_quotes_rows(chunks)[1])

    def test_marks_that_pair_keep_their_reading(self):
        for chunk, rows in (
                ('"He said "no" and left," she said.\n\n"Go."', ["+He said \"no\" and left,", "-she said.", "+Go."]),
                ('"Go home." He added, "So there!"\n\n"It is a game," said Ann.',
                 ["+Go home.", "-He added,", "+So there!", "+It is a game,", "-said Ann."]),
                ('"Go home.\n\n"It is a game," said Ann.', ["+Go home.", "+It is a game,", "-said Ann."]),
                ('"Go home," she said," and left.\n\n"It is a game," said Ann.',
                 ["+Go home,", "-she said,", "+and left.", "+It is a game,", "-said Ann."]),
                ('"Go home. He added, "So there!"\n\nAnn left.', ["+Go home. He added,", "-So there!", "-Ann left."]),
                ('"Go home. "So there!" he said, "and come back.\n\n"It is a game," said Ann.',
                 ["+Go home.", "-So there!", "+he said,", "-and come back.", "+It is a game,", "-said Ann."])):
            with self.subTest(chunk=chunk):
                self.assertEqual([rows], _get_quotes_rows([chunk]))
                self.assertFalse(_get_analyses([chunk], "lexical")[0].get("reads_damaged_marks"))


class CarriedStraightMarkTests(_GateCase):
    """#4413: a space behind the first mark of a chunk does not always make it a closer."""

    def test_a_mark_with_one_space_reopens_the_speech_if_the_next_one_only_closes(self):
        first = '"Then she looked at me.'
        for space in (" ", "\u00a0", "\u2009"):
            for tail, more in (("the truth.\"", ()), ('the truth," she said.', ("-she said.",))):
                chunks = [first, f'"{space}And then he told me {tail}']
                speech = "+And then he told me " + tail.split('"')[0]
                self.check_gate(chunks, (speech, *more), [("-" + speech[1:], *(("+she said.",) if more else ()))])
                self.assertEqual([speech, *more], _get_quotes_rows(chunks)[-1])
        chunks = ['"Go home.', '" And then," she said, "I left."']
        self.check_gate(chunks, ("+And then,", "-she said,", "+I left."), [("-And then,", "+she said,", "-I left.")])

    def test_a_closer_with_a_tag_or_a_pair_behind_it_still_closes(self):
        for chunk, rows in (('" she said. The door shut.', ["-she said. The door shut."]),
                            ('" she said. "Come on," he said.', ["-she said.", "+Come on,", "-he said."]),
                            ('" She left. "Goodbye,', ["-She left.", "+Goodbye,"]),
                            ('" She left.', ["-She left."]),
                            ('" she said. Come on," he said.', ["-she said. Come on,", "+he said."])):
            with self.subTest(chunk=chunk):
                self.assertEqual(rows, _get_quotes_rows(['"Go home.', chunk])[-1])
                self.assertFalse(_get_analyses(['"Go home.', chunk], "quotes")[-1].get("reads_damaged_marks"))

    def test_a_cut_inside_a_nested_turn_keeps_the_speech_open(self):
        for space, (left, right) in itertools.product((" ", "\u00a0", "\u2009", "\u202f"), ("‘’", "''")):
            body = f"{left}Wait here,{right} said the guard; {left}and hold the lamp."
            chunks = ['"He got up, and I followed him.', f'"{space}{body}', "Nobody answered him.", '"So we left," she said.']
            for mode in MODES:
                with self.subTest(space=space, left=left, mode=mode):
                    self.assertTrue(_passes(chunks, ("+" + body,), mode, at=1))
                    self.assertFalse(_passes(chunks, ("-" + body,), mode, at=1))

    def test_the_first_nested_turn_can_be_the_cut_one(self):
        chunks = ['"He got up, and I followed him.', '" ‘Wait here, and hold the', "lamp,’ said the guard."]
        for mode in MODES:
            self.assertTrue(_passes(chunks, ("+Wait here, and hold the",), mode, at=1), mode)
            self.assertFalse(_passes(chunks, ("-Wait here, and hold the",), mode, at=1), mode)
        self.assertEqual(1, _get_analyses(chunks, "quotes")[2]["initial_depth"])
        # Without the cut, or with a turn that ends behind the next blank line, nothing shows that the speech goes on.
        for others in ([chunks[0], '" ‘Wait here,’ said the guard; ‘and hold the lamp.\n\nNobody answered.'],
                       [chunks[0], chunks[1], "lamp.\n\nThen he left,’ said the guard."]):
            self.assertFalse(_get_analyses(others, "quotes")[1].get("reads_damaged_marks"), others)

    def test_a_label_or_an_elision_behind_the_closer_stays_with_the_narrator(self):
        for body in ("‘Red’ Mira left the room.", "‘Closed’ was the word on the sign.", "’Twas late, and the road was long."):
            chunks = ['"He got up, and I followed him.', '" ' + body, "Nobody answered him.", '"So we left," she said.']
            self.assertEqual(["-" + body], _get_quotes_rows(chunks)[1])

    def test_a_third_level_of_quotation_keeps_the_speech_open(self):
        # The report that somebody reads aloud quotes a man who speaks. No mark ends the report here.
        chunks = ['"The others listened.', f'"{HAIR}‘{HAIR}"Well," asked the guard, "what do you say to this?"',
                  f'"{HAIR}‘The men went in.{HAIR}’{HAIR}" Ann sat down.']
        for mode in MODES:
            with self.subTest(mode=mode):
                for reply in (("+Well, asked the guard, what do you say to this?",), ("+Well,", "-asked the guard,", "+what do you say to this?")):
                    self.assertTrue(_passes(chunks, reply, mode, at=1), reply)
                for reply in (("-Well,", "+asked the guard,", "-what do you say to this?"), ("-Well, asked the guard, what do you say to this?",)):
                    self.assertFalse(_passes(chunks, reply, mode, at=1), reply)
                self.assertEqual(1, _get_analyses(chunks, mode)[2]["initial_depth"])
                self.assertTrue(_passes(chunks, ("+The men went in.", "-Ann sat down."), mode))

    def test_a_third_mark_that_is_not_paired_keeps_its_reading(self):
        for chunk, rows in ((f'"{HAIR}‘{HAIR}"Wait until I return.', ["-‘", "+Wait until I return."]),
                            (f'"{HAIR}’{HAIR}" she asked.', ["+’", "-she asked."]),
                            (f'"{HAIR}‘{HAIR}" she asked. "Go on.', ["-‘", "+she asked.", "-Go on."]),
                            (f'"{HAIR}‘{HAIR}"Wait," he said. "Go on.', ["-‘", "+Wait,", "-he said.", "+Go on."]),
                            (f'"{HAIR}‘{HAIR}"Well," asked the guard.\n\nHe left.', ["-‘", "+Well,", "-asked the guard.\n\nHe left."])):
            with self.subTest(chunk=chunk):
                chunks = ['"The others listened.', chunk, '"So we left," she said.']
                self.assertEqual(rows, _get_quotes_rows(chunks)[1])
                self.assertFalse(_get_analyses(chunks, "quotes")[1].get("reads_damaged_marks"))

    def test_a_repeated_nested_paragraph_keeps_each_inner_speech_at_the_end(self):
        chunks = [
            '"The others listened.',
            f'"{HAIR}‘{HAIR}"I have spoken," he said. The guard went back to the door.',
            f'"{HAIR}‘{HAIR}"Bring the lamps," he said. The guard took one.'
            f'\n\n"{HAIR}‘He turned to me. "Tell the others." She waited, then said, "Stay here," and closed the door.',
        ]
        good = ("+Bring the lamps, he said.", "-The guard took one.", "+He turned to me.",
                "+Tell the others.", "-She waited, then said,", "+Stay here,", "-and closed the door.")
        self.check_gate(chunks, good, [(*good[:3], "-Tell the others.", *good[4:])])


class OlderSavesTests(unittest.TestCase):
    """#4608: a book that an older version left half done goes on."""

    # What main wrote after #3244 and before #3091.
    TURN_AND_VERSE = ("+Well, that is fine,", "-said Ann.", "+Verse one", "-Verse two", "+she sang.")
    CONTINUATION, FORCED, SETTLED = "quote_presegmented_continuation", "quote_forced", "quote_presegmented"

    def check_save(self, chunks, saved, labels, *, others=(), unlabelled=True):
        """Each part of this save resumes, and a changed one does not. `others` has the rows that another version can have saved.

        Every run since #3645 saved its labels, so the rows of such a run are never `unlabelled`.
        """
        for done in range(1, len(saved) + 1):
            with self.subTest(chunk=chunks[done - 1][:40], done=done):
                self.assertTrue(_resumes(chunks, saved[:done], "quotes", labels[:done]))
                self.assertTrue(not unlabelled or _resumes(chunks, saved[:done], "quotes"))
                self.assertTrue(_resumes(chunks, saved[:done], "quotes", labels[:done], counted=False))
                rows = saved[done - 1]
                for at, row in enumerate(rows):
                    flipped = (*rows[:at], ("-" if row[0] == "+" else "+") + row[1:], *rows[at + 1:])
                    if flipped not in others:
                        self.assertFalse(_resumes(chunks, [*saved[:done - 1], flipped], "quotes", labels[:done]), flipped)
                self.assertFalse(_resumes(chunks, [*saved[:done - 1], (*rows[:-1], rows[-1] + " Edited.")], "quotes", labels[:done]))

    def test_a_tagged_single_turn_beside_a_verse_resumes(self):
        inverted, turn = self.TURN_AND_VERSE[2:], self.TURN_AND_VERSE[:2]
        for chunk, rows, label in ((f"{TURN}\n\n{VERSE}", (*turn, *inverted), self.CONTINUATION),
                                   (f"{VERSE}\n\n{TURN}", (*inverted, *turn), self.FORCED)):
            self.check_save([chunk, "He sat. “No,” she said."], [rows, ("-He sat.", "+No,", "-she said.")], [label, self.FORCED])

    def test_the_verse_can_be_behind_an_upgrade(self):
        # The second chunk is from this version, so the whole save fits no single older one.
        chunks = [f"{TURN}\n\n{VERSE}", VERSE]
        now = _get_quotes_rows(chunks)[1]
        self.assertEqual(["+Verse one\nVerse two", "-she sang."], now)
        self.check_save(chunks, [self.TURN_AND_VERSE, (*now,)], [self.CONTINUATION] * 2, unlabelled=False)

    def test_a_book_that_was_upgraded_twice_resumes(self):
        nested = "'Hello!' Bob said.\n\n'She yelled \"Go!\"' said Paul.\n\n\"Wait for me at the corner.\n\nHe left."
        # The first chunk is from before #3244, and the second from before #3091.
        rows = ("-'Hello!' Bob said.", "+She yelled Go!", "-said Paul.", "+Wait for me at the corner.")
        chunks = [nested, '"Stay here.\n\nThe rain fell.']
        self.check_save(chunks, [(*rows, "+He left."), ("+Stay here.", "-The rain fell.")], [self.FORCED] * 2,
                        others=[(*rows, "-He left."), ("+Stay here.", "+The rain fell.")])

    def test_the_rows_from_before_the_new_rules_resume(self):
        lead, rest = ("+Go on,", "-said Tom,", "+you can walk home alone. He added,"), ("+It is a game,", "-said Ann.")
        for chunk, rows, now in (
                ('"No."" she said.\n\n"Go," he said.', ("+No.", "+she said.", "+Go,", "-he said."),
                 ("+No.", "-she said.", "+Go,", "-he said.")),
                ('"Go on," said Tom, "you can walk home alone. He added,\n"So there!"\n\n"It is a game," said Ann.',
                 (*lead, "-So there!", *rest), (*lead, "+So there!", *rest)),
                ("“He said.“No,” and left.” Ann sat.", ("+He said.No, and left.", "-Ann sat."), None),
                ("“Yes.“No,” she said.", ("+Yes.No,", "-she said."), None),
                ("“Yes.”“No“Go,” she said.", ("+Yes.", "+NoGo,", "-she said."), None)):
            self.check_save([chunk, "The rain fell."], [rows, ("-The rain fell.",)], [self.SETTLED, self.FORCED], others=[now])

    def test_the_rows_of_a_carried_speech_from_before_the_new_rules_resume(self):
        lead = '"He got up, and I followed him.'
        for chunk, after, rows, now in (
                (f'"{HAIR}‘{HAIR}"Well," asked the guard, "what do you say to this?"', '"So we left," she said.',
                 ("-‘", "+Well,", "-asked the guard,", "+what do you say to this?"), None),
                ('" ‘Wait here, and hold the', "lamp,’ said the guard.", ("-‘Wait here, and hold the",), ("+‘Wait here, and hold the",)),
                ('" And then," she said, "I left."', "The rain fell.", ("-And then,", "+she said,", "-I left."), None)):
            self.check_save([lead, chunk, after], [("+" + lead[1:],), rows], [self.CONTINUATION] * 2, others=[now])

    def test_a_nested_turn_with_a_tag_beside_a_verse_resumes(self):
        # Before #4536 the turn that holds a quotation took the tag from the other one.
        chunk = f"'Hello!' Bob said.\n\n'She yelled \"Go!\"' said Paul.\n\n{VERSE}"
        rows = ("-'Hello!' Bob said.", "+She yelled Go!", "-said Paul.", "+Verse one", "-Verse two", "+she sang.")
        self.check_save([chunk, "The rain fell."], [rows, ("-The rain fell.",)], [self.FORCED] * 2,
                        others=[("+The rain fell.",)])  # a run from before #3244 let the verse run on

    def test_a_save_with_marks_that_several_changes_read_anew_resumes(self):
        # Each of these is what an older version wrote for the chunks. No single other reading explains the whole save.
        nested = "'She yelled \"Go!\"' said Paul."
        for mode, chunks, saved, labels in (
                ("quotes", ["“Yes.“No,” she said.", "'Hello!' Bob said."],  # before this change
                 [("+Yes.No,", "-she said."), ("+Hello!", "-Bob said.")], [self.SETTLED, self.FORCED]),
                ("quotes", [f'{VERSE}\n\n"No."" she said.'],
                 [("+Verse one\n\"Verse two\" she sang.", "+No.", "+she said.")], [self.FORCED]),
                ("quotes", [f"{nested}\n\n'Hello!' Bob said.\n\n\" ‘Wait here, and hold the", '" And then," she said, "I left."', nested],
                 # before #4536
                 [("+She yelled Go!", "-said Paul.\n\n'Hello!' Bob said.", "+‘Wait here, and hold the"),
                  ("-And then,", "+she said,", "-I left."), ("+'She yelled", "-Go!", "+' said Paul.")],
                 [self.FORCED, self.CONTINUATION, self.FORCED]),
                ("lexical", [f"{TURN}\n\n{VERSE}"], [self.TURN_AND_VERSE], ["quote_presegmented_repaired"]),  # before #3091
                ("quotes", ['"Go home.', '" she said. The door shut.', "He left."],  # before #3244
                 [("+Go home.",), ("+she said. The door shut.",), ("+He left.",)], [self.CONTINUATION] * 2 + [self.FORCED])):
            with self.subTest(mode=mode, chunks=chunks):
                self.assertTrue(_resumes(chunks, saved, mode, labels))
                rows = saved[-1]
                changed = [*saved[:-1], (*rows[:-1], rows[-1] + " Edited.")]
                self.assertFalse(_resumes(chunks, changed, mode, labels))

    def test_the_rows_from_before_a_carried_mark_could_close_resume(self):
        # Before #4329 each mark at the start of a paragraph repeated the one of the open speech (#4413).
        for chunk, rows, now in (('" she said. The door shut.', ("+she said. The door shut.",), ("-she said. The door shut.",)),
                                 (f'"{HAIR}‘{HAIR}"Wait until I return.', ("+‘", "-Wait until I return."), ("-‘", "+Wait until I return."))):
            for mode in ("quotes", "lexical"):
                with self.subTest(chunk=chunk, mode=mode):
                    chunks, saved = ['"Go home.', chunk], [("+Go home.",), rows]
                    self.assertTrue(_resumes(chunks, saved, mode, [self.CONTINUATION, self.CONTINUATION]))
                    self.assertFalse(_resumes(chunks, [("-Go home.",), rows], mode, [self.CONTINUATION, self.CONTINUATION]))
            self.assertEqual([*now], _get_quotes_rows(chunks)[1])

    def test_a_save_that_ends_behind_the_rows_of_two_versions_resumes(self):
        # A tagged single-quoted turn beside a mark of this change. Only the reading right before this change has these rows.
        chunks = [f'{TURN}\n\n"No."" she said.\n\n"Go," he said.', "“Yes.“No,” she said."]
        rows = ("+Well, that is fine,", "-said Ann.", "+No.", "+she said.", "+Go,", "-he said.")
        now = (*rows[:3], "-she said.", *rows[4:])
        self.assertEqual([[*now], ["+Yes.", "+No,", "-she said."]], _get_quotes_rows(chunks))
        self.check_save(chunks, [rows, ("+Yes.", "+No,", "-she said.")], [self.SETTLED, "quote_presegmented_repaired"], others=[now])

    def test_a_lexical_save_with_replies_of_the_model_resumes(self):
        # Such a save is checked chunk by chunk. Each of these is what an older version accepted.
        reply, no, more = "clean", ("+No.", "+she said."), '"No."" she said.'
        for chunks, saved, labels in (
                # before this change: the second closer opened a speech that ran into the next chunk
                ([more, '" And then," she said, "I left."'], [no, ("-And then,", "+she said,", "-I left.")], [reply, reply]),
                (['"The others listened.', f'"{HAIR}‘{HAIR}"Well," asked the guard, "what do you say to this?"', '"So we left," she said.'],
                 [("+The others listened.",), ("-‘", "+Well,", "-asked the guard,", "+what do you say to this?"),
                  ("+So we left,", "-she said.")], [self.CONTINUATION, reply, "quote_presegmented"]),
                # before #3091: the marks of a title paired in another way
                ([more, '"I read "Book of Names" twice," he said.'],
                 [no, ("+I read", "-Book of Names", "+twice,", "-he said.")], [reply, reply]),
                # before #3091: the marks settled a tagged turn beside the new speech
                ([f'The "Book of Names" was old.\n\n" she said. The door shut.\n\n{more}', '"It is a game," said Ann.\n\n\'Hello!\' Bob said.'],
                 [("-The", "+Book of Names", "-was old.", "+she said. The door shut.", *no),
                  ("+It is a game,", "-said Ann.", "+Hello!", "-Bob said.")], [reply, self.CONTINUATION])):
            with self.subTest(chunks=chunks):
                self.assertTrue(_resumes(chunks, saved, "lexical", labels))
                rows = saved[-1]
                self.assertFalse(_resumes(chunks, [*saved[:-1], (*rows[:-1], rows[-1] + " Edited.")], "lexical", labels))

    def test_a_lexical_save_of_a_chunk_that_no_run_asked_about_then_resumes(self):
        # Before #3244 lexical settled each quotation.
        chunks, labels = ["“Yes.“No,” she said.", "He left."], ["quote_presegmented", "clean"]
        self.assertTrue(_resumes(chunks, [("+Yes.No,", "-she said."), ("-He left.",)], "lexical", labels))
        self.assertFalse(_resumes(chunks, [("+Yes.No,", "+she said."), ("-He left.",)], "lexical", labels))

    def test_lexical_model_reply_keeps_the_latest_older_reading(self):
        chunks = [f'"No."" she said.\n\n"Go," he said.\n\n{TURN}\n\n{VERSE}', "The rain fell."]
        params = _params("lexical", model_system=True)
        rows = _rows(("S", "No."), ("S", "she said."), ("S", "Go,"), ("N", "he said."),
                     ("S", "Well, that is fine,"), ("N", "said Ann."), ("S", "Verse one\nVerse two"), ("N", "she sang."))
        for counted in (False, True):
            with self.subTest(counted=counted):
                self.assertTrue(_retries(chunks, _checkpoint([rows], ["clean"], counted), params))
                edited = [*rows[:-1], dict(rows[-1], text="she sang. Edited.")]
                self.assertFalse(_retries(chunks, _checkpoint([edited], ["clean"], counted), params))

    def test_the_older_readings_stop_where_they_agree_with_the_new_one(self):
        first, *others = _get_analyses(['"No."" she said.', '"Go," he said.', "He left."], "quotes")
        self.assertIn("last_quote_analysis", first)
        for analysis in others[1:]:
            self.assertFalse({"last_quote_analysis", "older_quote_analysis"} & {*analysis})

    def test_a_saved_reply_decides_only_the_words_that_two_older_readings_give_different_roles(self):
        chunks = ['"No."" she said.', '"I read "Book of Names" twice," he said.\n\n"Go," said Tom.']
        first, labels = ("+No.", "+she said."), ["clean", "clean"]
        good = ("+I read", "-Book of Names", "+twice,", "-he said.", "+Go,", "-said Tom.")
        self.assertTrue(_resumes(chunks, [first, good], "lexical", labels))
        for wrong in ((*good[:4], "-Go,", "+said Tom."), (*good[:4], "+Go, said Tom.")):
            self.assertFalse(_resumes(chunks, [first, wrong], "lexical", labels), wrong)

    def test_a_part_of_a_speech_without_a_closer_keeps_the_reading_of_its_time(self):
        chunks = ['" she said. The door shut.\n\n"No."" she said.', "'Hello!' Bob said."]
        first, labels = ("+she said. The door shut.", "+No.", "+she said."), [self.CONTINUATION, self.FORCED]
        self.assertTrue(_resumes(chunks, [first, ("+Hello!", "-Bob said.")], "quotes", labels))
        # No version saved the tagged turn as narration (#3215).
        self.assertFalse(_resumes(chunks, [first, ("-'Hello!' Bob said.",)], "quotes", labels))
        chunks = ['- Come in.\n- "Not now."', '"Wait for me at the corner.\n\n— Come in, she said.\n\n"Yes, and\n"No, and\n"so on," he sang.',
                  f'"{HAIR}‘{HAIR}"Wait until I return.\n\n"No."" she said.']
        saved = [("-- Come in.\n-", "+Not now."),
                 ("+Wait for me at the corner.", "-— Come in, she said.", "+Yes, and", "-No, and", "+so on,", "-he sang."),
                 ("+‘", "-Wait until I return.", "+No.", "-she said.")]
        self.assertTrue(_resumes(chunks, saved, "quotes", ["quote_presegmented", self.FORCED, "quote_presegmented"]))

    def test_a_book_that_an_upgrade_met_halfway_resumes(self):
        nested = "'She yelled \"Go!\"' said Paul."
        for chunks, saved, labels in (
                ([f'{TURN}\n\n"No."" she said.', '"No."" she said.'],
                 [("+Well, that is fine,", "-said Ann.", "+No.", "+she said."), ("+No.", "-she said.")], [self.CONTINUATION, "quote_presegmented"]),
                ([f"{VERSE}\n\n‘Go on,’ he said.", '"I read the "Book of Names" twice.\n\n"Stay here," she said.'],
                 [("+Verse one", "-Verse two", "+she sang.", "+Go on,", "-he said."),
                  ('+I read the "Book of Names" twice.', "+Stay here,", "-she said.")], [self.FORCED, self.FORCED]),
                (['"Stay here," she said.\n\n"Wait for me at the corner.', '«Come in, she said.\n\n" ‘Wait here, and hold the', 'come home."" he said.'],
                 [("+Stay here,", "-she said.", "+Wait for me at the corner."), ("+Come in, she said.", "-‘Wait here, and hold the"),
                  ("+come home.", "-he said.")], [self.CONTINUATION, self.FORCED, self.FORCED]),
                (['" she said. The door shut.', f"\" ‘ \"Well.\"\n\n{nested}\n\n'Hello!' Bob said."],  # before #4536
                 [("+she said. The door shut.",), ("-‘", "+Well.", "+She yelled Go!", "-said Paul.\n\n'Hello!' Bob said.")],
                 [self.CONTINUATION, self.FORCED]),
                (['"The others listened.', f'"{HAIR}‘{HAIR}"Go home " she said.\n\n"The rest.'],  # before this change
                 [("+The others listened.",), ("-‘", "+Go home", "-she said.", "+The rest.")], [self.CONTINUATION, "quote_presegmented_repaired"]),
                (['"Go home. He added, "So there!"\n\n"The others listened.', 'The "Book of Names" was old.\n\n‘Go on,’ he said.\n\n— Come in, she said.'],
                 [("+Go home. He added,", "-So there!", "+The others listened."),
                  ("+The", "-Book of Names", "+was old.", "+‘Go on,’ he said.", "+— Come in, she said.")], None)):
            with self.subTest(chunks=chunks):
                self.assertTrue(_resumes(chunks, saved, "quotes", labels))


if __name__ == "__main__":
    unittest.main()

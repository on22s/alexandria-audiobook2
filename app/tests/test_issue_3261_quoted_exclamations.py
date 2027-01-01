"""High-precision allowlist for quoted cries, orders, thoughts, and aloud reads (#3261)."""
import contextlib
import io
import time
import unittest

from hypothesis import example, given, strategies as st

from lara_auto_role_readings import _get_grounded_auto_quote_role
import pass_quality as pq
from quotation_style import get_book_style
from roxy_system_quotes import _get_analysis_before
from tests import hypothesis_profile  # noqa: F401 - install the shared test profile
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.test_issue_2928_comma_quotes import get_client
from tests.test_issue_3784_long_single_quotes import read_rows
from tests.test_support import assert_linear_time, get_cpu_seconds
from tests.test_text_check_growth import count_calls
import three_pass_generate as tp


MARKS = ('""', '“”')
ALL_MARKS = (*MARKS, "‘’", "''")
# One wording for each written context of #4289.
WRITTEN_WORDINGS = (
    ("He scrolled down to {the}", "Help!", "{noun}."),
    ("His eyes fell on {the}", "Help!", "{noun}."),
    ("{The}", "Help!", "{noun} stood out in red."),
    ("{The}", "Help!", "{noun} was in Latin."),
    ("{The}", "Help!", "{noun} was missing its last letter."),
    ("{The}", "Help!", "{noun} ran along the wall."),
    ("{The}", "Help!", "{noun} was laid down in tiles."),
    ("{The}", "Help!", "{noun} was cut back into the stone."),
    ("{The}", "Help!", "{noun} covered half the bus."),
    ("He ignored {the}", "Keep out!", "{noun} when he saw the sign."),
    ("He read the poster but ignored {the}", "To arms!", "cry."),
    ("He read the message and ignored {the}", "Come home!", "order."),
    ("He saw a hoarding giving {the}", "Keep out!", "{noun}."),
    ("He saw a sign, rusty and bent, giving {the}", "Keep out!", "{noun}."),
)


class QuotedExclamationTests(unittest.TestCase):
    def setUp(self):
        self.params = tp.LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        self.params.auto_quote_roles = tp.get_auto_quote_policy(tp.NATIVE_AUTO_QUOTE_PLAN)

    def assert_reading(self, lead, body, tail, marks, role):
        text = f"{lead} {marks[0]}{body}{marks[1]} {tail}"
        self.assertEqual("", get_book_style(text))
        analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=self.params.auto_quote_roles))
        start = len(lead) + 1
        self.assertEqual([(start, start + len(body) + 1, role)], analysis.get("auto_quote_spans"))
        spoken = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": body},
                  {"type": "NARRATOR", "text": tail}]
        narration = [{"type": "NARRATOR", "text": text}]
        report = tp.validate_segment_for_params(text, spoken, self.params, analysis)
        if role is None:
            self.assertEqual((None, None, "auto_quote_role_undecided"),
                             tp.quote_regions_decision("auto", text, analysis, with_reason=True))
            self.assertTrue(report["passed"], report["findings"])
        else:
            self.assertFalse(report["passed"])
            self.assertIn("quote_region_misclassified", [finding["code"] for finding in report["findings"]])
        report = tp.validate_segment_for_params(text, narration, self.params, analysis)
        self.assertTrue(report["passed"], report["findings"])

    def assert_step1(self, lead, body, tail, marks, *, spoken):
        text = f"{lead} {marks[0]}{body}{marks[1]} {tail}"
        speech = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": body},
                  {"type": "NARRATOR", "text": tail}]
        narration = [{"type": "NARRATOR", "text": text}]
        client = get_client(speech)
        create = client.chat.completions.create
        create.side_effect = [create.return_value, get_client(narration).chat.completions.create.return_value]
        attempts = []
        with contextlib.redirect_stdout(io.StringIO()):
            rows = tp.segment_chunk_adaptively(client, "stub", text, self.params, attempt_sink=attempts)
        self.assertEqual(speech if spoken else narration,
                         [{key: row[key] for key in ("type", "text")} for row in rows], text)
        self.assertEqual(["accepted"] if spoken else ["quality_rejected", "accepted"],
                         [attempt["outcome"] for attempt in attempts], text)
        if not spoken:
            self.assertIn("quote_region_misclassified", attempts[0]["failure_codes"], text)

    def test_core_audible_cries_and_thoughts_stay_open(self):
        for marks in MARKS:
            for lead, body, tail in (
                ("She heard the", "Oh! Mr Vane, you will never guess what has happened!",
                 "which burst from the doorway before she saw who spoke."),
                ("She heard the", "Help! Come quick!", "cry which burst from the doorway."),
                ("She heard the", "Help!", "cries from the alley."),
                ("She heard the", "Help!", "cry from behind the door."),
                ("She heard the", "Stop right there!", "shout from the alley."),
                ("She heard the", "Quiet, please.", "whisper from the doorway."),
                ("She overheard the", "Help!", "warning over the radio."),
                ("She barely heard the", "Help!", "voice from the hall."),
                ("She heard the", "To arms!", "battle cry from the hill."),
                ("She heard the", "Mayday!", "distress call from the ship."),
                ("The", "Wait!", "cry rang out."),
                ("The", "Help!", "cry burst from the doorway."),
                ("The", "Help!", "cry echoed from the alley."),
                ("The", "Help!", "cry came from the yard."),
                ("The", "Help!", "cry came out."),
                ("The", "Help!", "cry was shouted from the tower."),
                ("The", "Help!", "cry was heard from the alley."),
                ("The", "Help!", "cry broke the silence."),
                ("She waited. The", "Halt!", "order rang out."),
                ("The", "Stay!", "thought flashed through her mind."),
                ("The", "It's Tom", "thought crossed his mind."),
                ("The", "Oh, I am doomed!", "thought echoed in her head."),
                ("The", "Don't look back!", "fear struck him."),
                ("The", "Oh, I am doomed!", "thoughts crossed her mind."),
            ):
                with self.subTest(marks=marks, lead=lead, body=body, tail=tail):
                    self.assert_reading(lead, body, tail, marks, None)

    def test_plain_immediate_speakers_keep_vocal_orders_open(self):
        for marks in MARKS:
            for lead, tail in (
                ("I gave the", "order."),
                ("You shouted the", "warning."),
                ("He barked the", "command."),
                ("She gave the", "order."),
                ("We whispered the", "plea."),
                ("They yelled the", "threat."),
                ("Nora gave the", "order."),
                ("Tom snapped the", "reply."),
                ("Captain Vane gave the", "order."),
                ("Dr. Smith gave the", "command."),
                ("old Nora gave the", "warning."),
                ("Old Nora quietly gave the", "warning."),
                ("The captain gave the", "order."),
                ("The old sergeant gave the", "order."),
                ("A guard shouted the", "warning to her."),
                ("Her father gave the", "order."),
                ("The driver gave the", "warning."),
                ("The sentry gave the", "challenge."),
                ("The scout gave the", "warning."),
                ("The twins gave the", "greeting."),
                ("My mother gave the", "answer."),
                ("The guide gave the", "order."),
                ("The notices fell silent. . . †[7] Nora gave the", "order."),
                ("The placards fell silent...‖ Captain Nora gave the", "order."),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_reading(lead, "Stay close!", tail, marks, None)

    def test_explicit_aloud_reading_is_open_and_unvoiced_reading_narrates(self):
        for marks in MARKS:
            for tail in (
                "cry was easy to read aloud.",
                "cry was hard to read out loud.",
                "cry was hard to read out tonight.",
                "cry was hard to read out to the crew.",
                "cry was hard for her to read out to Nora.",
                "cry was read aloud to Nora.",
            ):
                with self.subTest(marks=marks, tail=tail, role=None):
                    self.assert_reading("The", "Stay close!", tail, marks, None)
            for tail in (
                "cry was too faint to read.",
                "cry was too faint to read for her.",
                "cry was hard to read out by the gate.",
                "cry was too faint to read out to sea.",
                "cry was too faint to read audibly.",
                "cry was too faint to read loudly printed as it was.",
                "cry was too faint to read out loudly coloured paper.",
                "cry was too faint to read out to the poster.",
                "cry was barely readable.",
                "cry was too faint to make out.",
                "cry was printed in red.",
            ):
                with self.subTest(marks=marks, tail=tail, role="NARRATOR"):
                    self.assert_reading("The", "Stay close!", tail, marks, "NARRATOR")

    def test_written_depicted_citation_title_and_complex_clauses_abstain(self):
        for marks in MARKS:
            for lead, body, tail in (
                # Titles and media names
                ("The", "I, Robot", "thought crossed her mind."),
                ("The", "Don't Stop Me Now!", "cry rang out."),
                ("He kept the", "Help!", "voice."),
                ("She heard the", "North Wind", "voice from the hall."),
                # Non-speaker capitalized titles and platforms
                ("Third Rule gave the", "Halt!", "order."),
                ("Table Four gave the", "Halt!", "order."),
                ("Act Two gave the", "Halt!", "order."),
                ("Scene One gave the", "Halt!", "order."),
                ("Chapter Three gave the", "Halt!", "order."),
                ("Section Five gave the", "Halt!", "order."),
                ("Rule One gave the", "Halt!", "order."),
                ("Exhibit A gave the", "Halt!", "order."),
                ("Figure Two gave the", "Halt!", "order."),
                ("Notice Four gave the", "Halt!", "order."),
                ("Article Six gave the", "Halt!", "order."),
                ("Slide Three gave the", "Halt!", "order."),
                ("Line Two gave the", "Halt!", "order."),
                ("The Tribune gave the", "Halt!", "order."),
                ("The New York Times gave the", "Halt!", "order."),
                ("The Red Plinth gave the", "Halt!", "order."),
                ("Windows gave the", "Access denied!", "warning."),
                ("Facebook gave the", "Update now!", "request."),
                ("Leviticus gave the", "Love thy neighbour!", "command."),
                ("Graffiti gave the", "Keep out!", "warning."),
                ("It gave the", "Keep out!", "warning."),
                # Noun compounds and document contexts
                ("The scout rules gave the", "Halt!", "order."),
                ("The guard rules gave the", "Halt!", "order."),
                ("The volunteer guidelines gave the", "Halt!", "order."),
                ("The cadet handbook gave the", "Halt!", "order."),
                ("The user guide gave the", "Turn it off!", "command."),
                ("The witness gave the", "Never!", "answer in her statement."),
                ("Captain Vane's will gave the", "Halt!", "order."),
                ("Captain Vane's last letter gave the", "Halt!", "order."),
                ("Nora fell silent. . . †[7] The rules gave the", "Stay close!", "order."),
                # Fronted text, scene, act, and stage references
                ("In scene mvi the captain gave the", "Halt!", "order."),
                ("In the final act of Hamlet the captain gave the", "Halt!", "order."),
                ("In the last line of the poem the captain gave the", "Halt!", "order."),
                ("In stage four of the printed rehearsal directions the guard gave the", "Stay close!", "order."),
                ("On page nine Nora gave the", "Come home!", "order."),
                # Multi-clause, relative, aside, and depicted subjects
                ("The captain slept while the sign flashed and gave the", "Stop!", "order."),
                ("The captain turned away while the newly printed updated regulations, as always, gave the",
                 "Stay close!", "order."),
                ("The guard waited while the notices that Nora printed tore and gave the", "Stay close!", "order."),
                ("The instructions the captain was still drafting gave the", "Stay close!", "order."),
                ("Tess folded the notice, and the", "Stay close!",
                 "order was shouted by the guard who appeared in the illustration."),
                ("The captain, as always, gave the", "Halt!", "order."),
                ("The captain (his eyes on the map) gave the", "Halt!", "order."),
                ("The captain... slowly, gave the", "Halt!", "order."),
                ("The guard [sketched in charcoal on the poster] gave the", "Stay close!", "order."),
                # Written media, surfaces, and ambiguous echo sources
                ("He read the sign, and the", "Keep out!", "warning made him pause."),
                ("He read the", "Keep out!", "warning on the door."),
                ("She heard the", "Help!", "cry on the wall."),
                ("She heard the", "Help!", "cry from the poster."),
                ("She saw the", "Help!", "cry on the screen."),
                ("The", "Stay close!", "order echoed from Nora."),
                ("The", "Stay close!", "order echoed from Exodus."),
                ("The", "Help!", "cry echoed in her nightmares."),
                ("The", "Help!", "cry rang out in her nightmares."),
                ("She heard the", "Help!", "cry lingered quietly."),
                ("She heard the", "Help!", "cry on the door."),
                ("Nora remembered the", "Stay!", "thought crossed her mind."),
                ("Nora gave the", "Stay close!", "order quietly."),
                ("The", "Stay close!", "cry was hard to read aloud printed in red."),
                ("The", "Help!", "cry label peeled off."),
                ("She read the letter from Mr. Vane\nand heard the", "Help!", "cry."),
                ("She read the letter from Rev. Brown and Messrs. Hale on Jan. 5 and heard the", "Help!", "cry."),
            ):
                with self.subTest(marks=marks, lead=lead, body=body, tail=tail):
                    self.assert_reading(lead, body, tail, marks, "NARRATOR")

    def test_earlier_quotation_does_not_hide_a_written_medium(self):
        text = '''The sign said "Danger" in red, but he ignored the "Keep out!" warning.'''
        analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=self.params.auto_quote_roles))
        self.assertEqual("NARRATOR", analysis.get("auto_quote_spans")[-1][2])
        heard_text = '''The sign said "Danger" in red, so she heard the "Help!" cry.'''
        heard_analysis = next(pq.iter_chunk_quote_analyses([heard_text], auto_quote_roles=self.params.auto_quote_roles))
        self.assertEqual("NARRATOR", heard_analysis.get("auto_quote_spans")[-1][2])

    def test_a_reading_that_did_not_happen_narrates(self):
        for marks in MARKS:
            for tail in (
                "order was too faint to read aloud.",
                "order was too faint to read out loud.",
                "order was too smudged for her to read out to Nora.",
                "warning was too long to read aloud.",
                "warning was nearly impossible to read out loud.",
                "warning she failed to read aloud.",
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_reading("The", "Stay close!", tail, marks, "NARRATOR")
            with self.subTest(marks=marks, lead="On the wall"):
                self.assert_reading("Painted on the wall, the", "Stay close!", "order was hard to read aloud.", marks,
                                    "NARRATOR")

    def test_a_quoted_word_that_is_not_speech_narrates(self):
        for marks in MARKS:
            for lead, body, tail in (
                ("He gave the", "right", "answer."),
                ("She gave the", "polite", "reply."),
                ("The captain gave the", "final", "order."),
                ("She let out the", "silent", "scream."),
                ("She heard the", "official", "answer."),
                ("The", "romantic", "whisper came from the hall."),
            ):
                with self.subTest(marks=marks, lead=lead, body=body):
                    self.assert_reading(lead, body, tail, marks, "NARRATOR")
            for body in ("Yes", "yes!", "Halt"):
                with self.subTest(marks=marks, body=body):
                    self.assert_reading("She gave the", body, "answer.", marks, None)

    def test_only_an_open_place_or_a_listener_may_follow_the_noun(self):
        for marks in MARKS:
            for lead, tail in (
                ("The captain gave the", "order in the picture."),
                ("The captain gave the", "order in the photograph, and the film ended."),
                ("The captain gave the", "order in the third panel."),
                ("The captain gave the", "order in the transcript."),
                ("The captain gave the", "order in the margin."),
                ("The captain gave the", "order in the epilogue."),
                ("The witness gave the", "answer in the deposition."),
                ("She heard the", "order in the last reel."),
                ("She heard the", "cry that echoed in her nightmares."),
                ("She heard the", "cry that burst from the photograph."),
                ("The", "order came out."),
                ("The", "order came out of the printer."),
                ("The", "order came out of the machine."),
                ("The", "order came out in March."),
                ("The", "order came out last week."),
                ("The", "order came down from the window."),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_reading(lead, "Stay close!", tail, marks, "NARRATOR")
            for lead, tail in (
                ("The captain gave the", "order from the tower."),
                ("The captain gave the", "order at the gate."),
                ("The captain gave the", "order in the dark, and the men ran."),
                ("The captain gave the", "order from the tower to the men."),
                ("My aunt gave the", "call from the kitchen."),
                ("She heard the", "cry from the window."),
                ("She heard the", "cry from Nora."),
                ("The", "cry came out of the alley."),
                ("The", "cry echoed through the tunnel."),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail, role=None):
                    self.assert_reading(lead, "Stay close!", tail, marks, None)

    def test_plans_and_programs_are_not_speakers(self):
        for marks in MARKS:
            for lead in ("Plan B", "Plan Alpha", "Group B", "Option C", "General Orders", "Standing Orders", "Proverbs", "Chrome", "Reuters", "Lights"):
                with self.subTest(marks=marks, lead=lead):
                    self.assert_reading(f"{lead} gave the", "Stay close!", "order.", marks, "NARRATOR")
            with self.subTest(marks=marks, lead="Mr. K"):
                self.assert_reading("Mr. K gave the", "Stay close!", "order.", marks, None)

    def test_step1_requires_affirmative_evidence_of_aloud_reading(self):
        for marks in MARKS:
            for tail, spoken in (
                ("warning was read aloud at roll call.", True),
                ("warning was read out loud at roll call.", True),
                ("warning she managed to read aloud.", True),
                ("warning was hard to read out loud.", True),
                ("warning was too faint to read out loud.", False),
                ("warning was too faint for her to read out to Nora.", False),
                ("warning was too dark to read aloud.", False),
                ("warning she was unable to read aloud.", False),
                ("warning she failed to read aloud.", False),
                ("warning she tried to read aloud.", False),
                ("warning was easy to read aloud, but she stayed silent.", False),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("The", "Stay close!", tail, marks, spoken=spoken)

    def test_step1_distinguishes_audible_predicates_from_titles_and_depictions(self):
        for marks in MARKS:
            for lead, body, tail, spoken in (
                ('The sign read "Old exit." Captain Vane gave the', "Halt!", "order.", True),
                ('The sign read "Old exit." She heard the', "Help!", "cry from the hall.", True),
                ('The sign read "Old exit." The', "Wait!", "cry rang out.", True),
                ('The sign read "Old exit." The', "Wait!", "thought flashed through her mind.", True),
                ('The sign read "Old exit." It gave the', "Stay close!", "order.", False),
                ("The", "Wait!", "cry rang out from the tower.", True),
                ("The", "Wait!", "cry rang out from behind her.", True),
                ("The", "Stay close!", "cry rang out from the sculpture.", False),
                ("She never heard the", "Stay close!", "warning.", False),
                ("She heard the", "Stay close!", "cry in her imagination.", False),
                ("Her imaginary commander gave the", "Stay close!", "order.", False),
                ("Nora gave the", "A Walk in Winter!", "order.", False),
                ("Captain Vane gave the", "Halt, Nora!", "order.", True),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, body, tail, marks, spoken=spoken)

    def test_a_reading_that_is_doubted_or_taken_back_narrates(self):
        for marks in MARKS:
            for lead, tail in (
                ("Nobody claimed the", "order was read aloud."),
                ("He denied that the", "order was read aloud."),
                ("If the", "order was read aloud, they would run."),
                ("Before the", "order was read aloud, the men had fled."),
                ("The", "order was read aloud by nobody."),
                ("The", "order was read aloud by no one."),
                ("The", "order was read aloud by no man."),
                ("The", "order was read aloud by neither man."),
                ("The", "order was read aloud in her head."),
                ("The", "order was read aloud, but nobody listened."),
                ("The", "order was read aloud, if only once."),
                ("The", "order was read aloud, so no one heard."),
                ("The", "order was hard to read aloud, so she skipped it."),
                ("The", "order was hard to read aloud, and no one tried."),
                ("The", "order was hard to read aloud; she stayed silent."),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Stay close!", tail, marks, spoken=False)
            for tail in ("order was read aloud.", "order was read aloud by the teacher.",
                         "order was read aloud, and the men obeyed.", "order was hard to read aloud."):
                with self.subTest(marks=marks, tail=tail, spoken=True):
                    self.assert_step1("The", "Stay close!", tail, marks, spoken=True)

    def test_an_order_that_nobody_gave_aloud_narrates(self):
        for marks in MARKS:
            for adverb, role in (
                ("nearly", "NARRATOR"), ("rarely", "NARRATOR"), ("hardly", "NARRATOR"), ("supposedly", "NARRATOR"),
                ("silently", "NARRATOR"), ("wordlessly", "NARRATOR"), ("mentally", "NARRATOR"),
                ("barely", "NARRATOR"), ("almost", "NARRATOR"),
                ("firmly", None), ("finally", None), ("hoarsely", None), ("quickly", None),
            ):
                with self.subTest(marks=marks, adverb=adverb):
                    self.assert_reading(f"The captain {adverb} gave the", "Fire!", "order.", marks, role)

    def test_an_audible_predicate_needs_a_closed_clause(self):
        for marks in MARKS:
            for tail in (
                "order was shouted by nobody.", "order was shouted by no man.", "order was shouted down.",
                "order was heard only in the play.", "order rang out only in legend.", "order sounds clear enough.",
                "answer rose from forty percent to sixty.", "answer rose in the northern towns.",
                "call boomed in the thirties.", "promise rang in the new year.",
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_reading("The", "Stay close!", tail, marks, "NARRATOR")
            for tail in (
                "order rang out again.", "order rang out across the valley.", "order rang out above the noise.",
                "order was shouted by the captain.", "order was heard by the men.", "order boomed over the square.",
                "shout rang out behind them.", "cry was heard by everyone.", "cry rose from the street below the window.",
                "cry rose from the crowd.", "cry sounded faint.",
            ):
                with self.subTest(marks=marks, tail=tail, role=None):
                    self.assert_reading("The", "Stay close!", tail, marks, None)

    def test_the_next_sentence_does_not_decide_the_quote(self):
        for marks in MARKS:
            for lead, tail in (
                ("The", "cry rang out. A dark figure ran down the steps."),
                ("The", "cry rang out. He turned his head."),
                ("The captain gave the", "order. The guard dropped his book."),
                ("She heard the", "cry from the alley. She put the letter down."),
                ("The", "thought crossed his mind. He read the letter again."),
                ("The", "order was read aloud to Mr. Vane. The table shook."),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Stay close!", tail, marks, spoken=True)
            with self.subTest(marks=marks, title="Mr."):
                self.assert_reading("The captain gave the", "Halt!", "order to Mr. Vane in the photograph.", marks, "NARRATOR")
        self.assertFalse(pq._is_auto_utterance_noun(
            "The ", "Stay close!", " cry rang out", article_start=0, suffix_truncated=True))
        self.assertTrue(pq._is_auto_utterance_noun(
            "The ", "Stay close!", " cry rang out. Next.", article_start=0, suffix_truncated=True))

    def test_a_fronted_title_is_no_sentence_end(self):
        for lead, role in (('In the comic "Wham!" Nora gave the', "NARRATOR"),
                           ('On the poster "Stop!" Nora gave the', "NARRATOR"),
                           ('He cried "Wait!" The captain gave the', None)):
            with self.subTest(lead=lead):
                analysis = next(pq.iter_chunk_quote_analyses([f'{lead} "Halt!" order.'],
                                                             auto_quote_roles=self.params.auto_quote_roles))
                self.assertEqual(role, analysis.get("auto_quote_spans")[-1][2])

    def test_step1_accepts_an_exclamation_addressed_to_a_person(self):
        for marks in MARKS:
            for lead, body, tail, spoken in (
                ("She heard the", "Wait, Captain Vane!", "cry from the hall.", True),
                ("The", "Stop, Nora Vale!", "warning rang out.", True),
                ("The guard gave the", "Halt, Private Moss!", "order.", True),
                ("The", "Why Now, Nora?", "thought crossed her mind.", True),
                ('The sign read "Old exit." Captain Moss gave the', "Wait, Nora Vale!", "order.", True),
                ("She gave the", "Wait, My Darling!", "order.", False),
                ("She gave the", "A Walk in Winter!", "order.", False),
            ):
                with self.subTest(marks=marks, body=body):
                    self.assert_step1(lead, body, tail, marks, spoken=spoken)

    def test_step1_closed_delivery_keeps_silent_orders_in_narration(self):
        for marks in MARKS:
            for tail, spoken in (
                ("order as three flashes of light.", False),
                ("order, a silent gesture.", False),
                ("order, without saying a word.", False),
                ("order before anyone spoke.", False),
                ("order" + " " * 130 + "as three flashes of light.", False),
                ("order." + " " * 130 + "Nora folded the paper.", True),
                ("order, then stood back.", True),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("She gave the", "Halt!", tail, marks, spoken=spoken)

    def test_step1_requires_a_reading_beyond_a_hypothesis_or_obligation(self):
        for marks in MARKS:
            for tail, spoken in (
                ("warning was easy to read aloud if anyone had tried.", False),
                ("warning was easy to read aloud unless the hall filled.", False),
                ("warning was hard to read aloud, so no one did.", False),
                ("warning was read aloud in theory only.", False),
                ("warning she had to read aloud the next day.", False),
                ("warning she managed to read aloud the next day.", True),
                ("warning was read aloud at roll call.", True),
                ("warning was hard to read aloud.", True),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("The", "Stay close!", tail, marks, spoken=spoken)

    @given(
        marks=st.sampled_from(MARKS),
        lead_and_tail=st.sampled_from((
            ("She gave the", "order"),
            ("She heard the", "warning from the hall"),
            ("The", "cry rang out"),
            ("The", "cry echoed"),
            ("The", "warning was read aloud"),
            ("The", "thought crossed her mind"),
        )),
        next_sentence=st.sampled_from((
            "A sign swung in the wind.", "She clutched her heart.", "Nora folded the paper.",
        )),
    )
    @example(marks='""', lead_and_tail=("The", "cry rang out"), next_sentence="She clutched her heart.")
    def test_a_following_sentence_keeps_its_own_quote_evidence(self, marks, lead_and_tail, next_sentence):
        lead, tail = lead_and_tail
        self.assert_step1(lead, "Stay close!", f"{tail}. {next_sentence}", marks, spoken=True)

    def test_step1_accepts_core_speech_and_retries_written_or_complex_prose(self):
        for marks in MARKS:
            for lead, body, tail, spoken in (
                ("She heard the", "Oh! Mr Vane, you will never guess what has happened!",
                 "which burst from the doorway before she saw who spoke.", True),
                ("Captain Vane gave the", "Halt!", "order.", True),
                ("The", "Stay!", "thought flashed through her mind.", True),
                ("The", "Stay close!", "cry was hard to read out tonight.", True),
                ("The notices fell silent. . . †[7] Nora gave the", "Stay close!", "order.", True),
                ("The scout rules gave the", "Halt!", "order.", False),
                ("In the final act of Hamlet the captain gave the", "Halt!", "order.", False),
                ("Tess folded the notice, and the", "Stay close!",
                 "order was shouted by the guard who appeared in the illustration.", False),
                ("The", "Stay close!", "order echoed from Nora.", False),
                ("The", "Help!", "cry was too faint to read.", False),
                ("The", "Help!", "cry was too faint to read out loud.", False),
                ("He gave the", "right", "answer.", False),
                ("The captain gave the", "Halt!", "order in the photograph.", False),
                ("The", "Halt!", "order came out of the printer.", False),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, body, tail, marks, spoken=spoken)

    def test_relative_clause_after_a_noun_is_not_a_plain_object_ending(self):
        for tail in (
            " button which the guards had put there.",
            " sign which lit in red.",
            " boxes which burst from the hall.",
        ):
            with self.subTest(tail=tail):
                self.assertIsNotNone(pq._AUTO_LABEL_RELATIVE.match(tail))
        text = 'Nora chose the "Stop! don\'t start" button which lit in red.'
        analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=self.params.auto_quote_roles))
        self.assertEqual("NARRATOR", analysis.get("auto_quote_spans")[0][2])

    def test_older_auto_policies_keep_their_reading(self):
        policies = sorted({
            value for mod in PASS_QUALITY_FAMILY for name, value in vars(mod).items()
            if name.endswith("_AUTO_QUOTE_ROLES") and isinstance(value, str)
        })
        self.assertGreaterEqual(len(policies), 26)
        text = 'She heard the "Help!" cries from the alley.'
        for policy in policies:
            with self.subTest(policy=policy):
                if policy != pq.LEGACY_AUTO_QUOTE_ROLES:
                    self.assertEqual("NARRATOR", pq._get_grounded_auto_quote_role(
                        'She heard the ', 'Help!', ' cries from the alley.', False, policy, earlier_reading=False))
                else:
                    analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=policy))
                    self.assertIsNone(analysis.get("auto_quote_spans"))
        self.assertEqual("NARRATOR", pq._get_grounded_auto_quote_role(
            'She heard the ', 'Help!', ' cries from the alley.', False, True, earlier_reading=True))
        analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=True, earlier_reading=True))
        self.assertEqual("NARRATOR", analysis.get("auto_quote_spans")[0][2])

    def test_saved_button_reading_from_before_the_relative_rule_can_resume(self):
        text = 'Nora chose the "Stop! don\'t start" button which lit in red.'
        rows = [{"type": "NARRATOR", "text": "Nora chose the"}, {"type": "SPOKEN", "text": "Stop! don't start"},
                {"type": "NARRATOR", "text": "button which lit in red."}]
        self.assertTrue(pq.is_completed_prefix_matching(
            rows, [text], 1, auto_quote_roles=True, segment_controls=self.params,
            quote_resolutions=[None], resolutions=["clean"], segment_chunk_counts=[len(rows)]))

    def test_a_very_long_lead_stays_cheap(self):
        """The CPU time counts and not the clock on the wall, which also runs while other programs work (#4791)."""
        def read(texts):
            lead, tail, article_start = texts
            return pq._is_auto_utterance_noun(lead, "Help!", tail, article_start=article_start)

        def get_lead(make):
            def get_texts(count):
                lead = make(count)
                return lead, " cry.", max(0, len(lead) - 4)
            return get_texts

        for make in (
            lambda n: "in the letter from t" * n,
            lambda n: "He to not to not to " * n,
            lambda n: "The guard " + "(" * 5 * n + "a" + ")" * 5 * n + " ",
            lambda n: "Captain " + "Vane " * 5 * n + "gave the ",
            lambda n: "The notices fell silent." + ". " * 5 * n + "Nora gave the ",
        ):
            get_texts = get_lead(make)
            with self.subTest(lead=make(4000)[:24]):
                self.assertLess(get_cpu_seconds(lambda get_texts=get_texts: read(get_texts(4000))), 0.25)
                assert_linear_time(self, read, get_texts, 4000)
                # A longer lead starts no more functions, on any computer.
                steps = [count_calls(lambda count=count, get_texts=get_texts: read(get_texts(count))) for count in (4000, 16000)]
                self.assertEqual(steps[0], steps[1])

        def get_tail(count):
            return "She heard the ", " cry" + " " * count + "x", 10
        self.assertLess(get_cpu_seconds(lambda: read(get_tail(20000))), 0.25)
        assert_linear_time(self, read, get_tail, 20000)

    def test_singular_noun_and_veto_edge_cases(self):
        self.assertEqual("cry", pq._singular_auto_noun("cries"))
        self.assertEqual("reply", pq._singular_auto_noun("replies"))
        self.assertEqual("order", pq._singular_auto_noun("orders"))
        self.assertEqual("", pq._singular_auto_noun("label"))
        self.assertFalse(pq._is_auto_plain_speaker_subject(""))
        self.assertFalse(pq._is_auto_plain_speaker_subject("One two three four five"))
        self.assertFalse(pq._is_auto_plain_speaker_subject("The old tired angry guard"))
        self.assertFalse(pq._is_auto_plain_speaker_subject("Nora's"))
        self.assertFalse(pq._is_auto_plain_speaker_subject("The who guard"))
        self.assertFalse(pq._is_auto_utterance_noun(
            "She heard the ", "Help!", " cry from Nora on the door.", article_start=10))
        self.assertFalse(pq._is_auto_plain_speaker_subject("The horse"))
        self.assertFalse(pq._is_auto_plain_speaker_subject("Paper"))
        self.assertFalse(pq._is_auto_plain_speaker_subject("Captain Vane and Nora"))
        self.assertFalse(pq._is_auto_plain_speaker_subject("The painted guard"))
        self.assertFalse(pq._is_auto_plain_speaker_subject("The stone captain"))
        self.assertFalse(pq._is_auto_plain_speaker_subject("Captain IV"))
        self.assertTrue(pq._is_auto_plain_speaker_subject("she"))
        self.assertTrue(pq._is_auto_plain_speaker_subject("The old captain"))
        self.assertTrue(pq._is_auto_plain_speaker_subject("Dr. Smith"))

    @given(
        marks=st.sampled_from(MARKS),
        speaker=st.sampled_from(("Nora", "Captain Vane", "The captain", "The old sergeant", "She", "They")),
        noun=st.sampled_from(("order", "command", "warning", "cry")),
        medium=st.sampled_from(("poster", "sign", "letter", "notice", "rules", "handbook")),
    )
    @example(marks='""', speaker="The captain", noun="order", medium="poster")
    def test_plain_speakers_stay_open_unless_a_written_medium_is_named(self, marks, speaker, noun, medium):
        self.assert_reading(f"{speaker} gave the", "Stay clear!", f"{noun}.", marks, None)
        self.assert_reading(f"{speaker} read the {medium} and gave the", "Stay clear!", f"{noun}.", marks, "NARRATOR")

    def test_a_clause_with_as_ends_the_delivery_phrase(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("The", "cry rang out as they reached the gate.", True),
                ("The", "cry rang out just as they reached the gate.", True),
                ("The captain gave the", "order as they came over the hill.", True),
                ("She heard the", "cry from the alley as she passed.", True),
                ("The", "cry came from the well as Nora turned.", True),
                ("The", "order was shouted as the gate opened.", True),
                ("She gave the", "order as three flashes of light.", False),
                ("She gave the", "order as two raised fingers.", False),
                ("She gave the", "order as he had typed it.", False),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Stay close!", tail, marks, spoken=spoken)

    def test_an_aloud_reading_may_go_on_without_a_comma(self):
        for marks in MARKS:
            for tail, spoken in (
                ("order was read aloud and the men obeyed.", True),
                ("order was read aloud when the king arrived.", True),
                ("order was read aloud while they stood there.", True),
                ("order was read aloud to the men and they obeyed.", True),
                ("order was read aloud so no one could hear.", False),
                ("order was read aloud, or so he claimed.", False),
                ("order was read aloud, though only in his mind.", False),
                ("order was read aloud only in his mind.", False),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("The", "Stay close!", tail, marks, spoken=spoken)

    def test_aloud_reading_keeps_factual_manner_and_checks_uncertainty(self):
        for marks in MARKS:
            for ending, spoken in (
                ("order was finally read aloud.", True),
                ("order was read clearly aloud.", True),
                ("order was read aloud only once.", True),
                ("order was read aloud by the guard.", True),
                ("order was easy to read aloud in principle.", False),
                ("order was easy to read aloud hypothetically.", False),
                ("order was read aloud by zero people.", False),
                ("order was read aloud, supposedly.", False),
                ("order was read aloud allegedly.", False),
            ):
                with self.subTest(marks=marks, ending=ending):
                    self.assert_step1("The", "Get back!", ending, marks, spoken=spoken)

    @given(
        marks=st.sampled_from(MARKS),
        command=st.sampled_from(("Get Back", "Wake Up", "Hold Your Fire", "Wait for Me")),
        address_first=st.booleans(),
    )
    @example(marks='""', command="Get Back", address_first=False)
    def test_plain_commands_can_address_a_person(self, marks, command, address_first):
        body = f"Captain Vane, {command}!" if address_first else f"{command}, Captain Vane!"
        self.assert_step1("Nora gave the", body, "order.", marks, spoken=True)

    def test_ordinary_openings_and_questions_address_a_person(self):
        for marks in MARKS:
            for body, spoken in (
                ("No, Captain Vane!", True), ("Please, Mr. Vane!", True), ("Hey, Nora Vale!", True),
                ("Hurry, Captain Vane!", True), ("Goodbye, Miss Vale!", True), ("It's Captain Vane!", True),
                ("Where's Captain Vane?", True), ("Wake Up, Nora!", True),
                ("It's Always Sunny!", False), ("No, My Darling!", False),
                ("It's Mr. Plan!", False),
                ("Wait, My Darling!", False), ("A Walk in Winter!", False),
            ):
                with self.subTest(marks=marks, body=body):
                    self.assert_step1("She heard the", body, "cry from the hall.", marks, spoken=spoken)
            with self.subTest(marks=marks, question="Was That You, Nora?"):
                self.assert_step1("The", "Was That You, Nora?", "thought crossed her mind.", marks, spoken=True)
                self.assert_step1("She picked up the", "Wake Up, Nora!", "comic.", marks, spoken=False)

    def test_the_previous_sentence_does_not_decide_the_quote(self):
        for lead, role in (
            ('In the hall Nora shouted "Wait!" The captain gave the', None),
            ('On the stairs she whispered "Run." The captain gave the', None),
            ('In the comic "Wham!" Nora gave the', "NARRATOR"),
            ('On the painted sign "Stop!" Nora gave the', "NARRATOR"),
            ('On the sign that said "Stop!" Nora gave the', "NARRATOR"),
            ('On the sign which said "Stop!" Nora gave the', "NARRATOR"),
        ):
            with self.subTest(lead=lead):
                analysis = next(pq.iter_chunk_quote_analyses([f'{lead} "Halt!" order.'],
                                                             auto_quote_roles=self.params.auto_quote_roles))
                self.assertEqual(role, analysis.get("auto_quote_spans")[-1][2])
        for marks in MARKS:
            for prior, body, tail in (
                ("At once she shouted", "Run!", "order."),
                ("In the hall she shouted", "Run!", "order."),
                ("At dawn he yelled", "Run!", "thought crossed her mind."),
            ):
                between = "Nora gave the" if tail == "order." else "The"
                previous_quote = f"{marks[0]}{body}{marks[1]}"
                current_quote = f"{marks[0]}Halt!{marks[1]}"
                text = f"{prior} {previous_quote} {between} {current_quote} {tail}"
                speech = [{"type": "NARRATOR", "text": prior}, {"type": "SPOKEN", "text": body},
                          {"type": "NARRATOR", "text": between}, {"type": "SPOKEN", "text": "Halt!"},
                          {"type": "NARRATOR", "text": tail}]
                retry = [*speech[:2], {"type": "NARRATOR", "text": f"{between} {current_quote} {tail}"}]
                client = get_client(speech)
                create = client.chat.completions.create
                create.side_effect = [create.return_value, get_client(retry).chat.completions.create.return_value]
                attempts = []
                with self.subTest(text=text), contextlib.redirect_stdout(io.StringIO()):
                    rows = tp.segment_chunk_adaptively(client, "stub", text, self.params, attempt_sink=attempts)
                    self.assertEqual(["accepted"], [attempt["outcome"] for attempt in attempts])
                    self.assertEqual(["Run!", "Halt!"], [row["text"] for row in rows if row["type"] == "SPOKEN"])

    def test_a_word_of_doubt_is_no_first_name(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("Perhaps Nora gave the", "order.", False),
                ("Suppose Nora gave the", "order.", False),
                ("Had Nora heard the", "order, she would have run.", False),
                ("Would Nora hear the", "cry?", False),
                ("Nora Vale gave the", "order.", True),
                ("Finally Nora gave the", "order.", True),
            ):
                with self.subTest(marks=marks, lead=lead):
                    self.assert_step1(lead, "Stay close!", tail, marks, spoken=spoken)

    def test_explicit_silent_manner_overrides_the_issuing_verb(self):
        for marks in MARKS:
            for ending, spoken in (
                ("order, without a word.", False),
                ("order, without a sound.", False),
                ("order, without saying anything.", False),
                ("order, in silence.", False),
                ("order, without saying a single word.", False),
                ("order, wordlessly.", False),
                ("order, mouthing the words.", False),
                ("order, using gestures.", False),
                ("order silently.", False),
                ("order, silently.", False),
                ("order again, wordlessly.", False),
                ("order above the noise.", True),
                ("order, then stepped back.", True),
                ("order. Nora obeyed without a word.", True),
            ):
                with self.subTest(marks=marks, ending=ending):
                    self.assert_step1("The captain gave the", "Get back!", ending, marks, spoken=spoken)
            self.assert_step1("The", "Get back!", "thought crossed her mind in silence.", marks, spoken=True)
            self.assert_step1("The", "Get back!", "cry rang out, wordlessly.", marks, spoken=False)
            self.assert_step1("The", "Get back!", "cry rang out over the silence.", marks, spoken=True)
            self.assert_step1("The captain gave the", "Get back!", "order in complete silence.", marks, spoken=True)

    def test_shared_thoughts_and_repeated_orders_stay_open(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("The", "thought crossed their minds.", True),
                ("The", "thought flashed through their minds.", True),
                ("The", "thought ran through their heads.", True),
                ("The", "thought entered her mind.", True),
                ("The", "thought occurred to her.", True),
                ("The", "thought entered her mind in the comic.", False),
                ("The captain gave the", "order again.", True),
                ("She heard the", "cry once more.", True),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Stay close!", tail, marks, spoken=spoken)
            self.assert_step1("The", "Is That You, Nora?", "thought entered her mind.", marks, spoken=True)

    def test_a_noise_before_sound_stays_with_the_narrator(self):
        for marks in MARKS:
            for lead, body, tail in (
                ("I heard a", "Bang!", "sound from the hall."),
                ("She heard the", "Click!", "sound from the door."),
                ("The", "Bang!", "sound rang out."),
                ("A", "Clang!", "sound echoed down the street."),
                ("The", "Beep! Beep!", "sounds came from the hall."),
            ):
                with self.subTest(marks=marks, lead=lead, body=body):
                    self.assert_step1(lead, body, tail, marks, spoken=False)
            self.assert_step1("She heard the", "Who goes there?", "voice from the hall.", marks, spoken=True)

    def test_a_fronted_title_with_a_reporting_word_keeps_its_context(self):
        for marks in MARKS:
            for lead, title in (("In the comic called", "Wham!"), ("In the play called", "Watch out!"),
                                ("In an old book called", "Run!")):
                previous = f"{lead} {marks[0]}{title}{marks[1]}"
                with self.subTest(marks=marks, lead=lead):
                    self.assert_step1(f"{previous} Nora gave the", "Get back!", "order.", marks, spoken=False)
            for lead in (
                f"On the sign which clearly said {marks[0]}Exit!{marks[1]} Nora gave the",
                f"On the sign that clearly said {marks[0]}Exit!{marks[1]} Nora gave the",
                f"In the note that Nora wrote {marks[0]}Exit!{marks[1]} Nora gave the",
                f"In the hall the comic called {marks[0]}Wham!{marks[1]} Nora gave the",
            ):
                text = f"{lead} {marks[0]}Get back!{marks[1]} order."
                analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=self.params.auto_quote_roles))
                self.assertEqual("NARRATOR", analysis["auto_quote_spans"][-1][2])
            for lead in (
                'In the hall Nora called "Wait!" The captain gave the',
                'At dawn he called "Wait!" The captain gave the',
                'At the gate the boys called "Hurry!" The captain gave the',
                'Under the bridge a sailor called "Ahoy!" Tom heard the',
                'In the yard my brother called "Hurry!" The sergeant gave the',
                'At noon someone called "Stop!" The sergeant gave the',
            ):
                with self.subTest(lead=lead):
                    analysis = next(pq.iter_chunk_quote_analyses([f'{lead} "Halt!" order.'],
                                                                 auto_quote_roles=self.params.auto_quote_roles))
                    self.assertIsNone(analysis["auto_quote_spans"][-1][2])

    @given(
        marks=st.sampled_from(MARKS),
        place=st.sampled_from(("from the hall", "from the yard", "from the courtyard", "to his men")),
        manner=st.sampled_from(("wordlessly", "silently", "using gestures", "without a sound", "with a nod",
                                "saying nothing")),
    )
    @example(marks='""', place="from the hall", manner="wordlessly")
    def test_a_place_does_not_hide_a_silent_manner(self, marks, place, manner):
        self.assert_step1("Nora gave the", "Stay close!", f"order {place}, {manner}.", marks, spoken=False)
        self.assert_step1("Nora gave the", "Stay close!", f"order {place}, then stepped back {manner}.",
                          marks, spoken=True)

    def test_silence_around_a_cry_does_not_mute_it(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("The", "cry rang out in complete silence.", True),
                ("The", "cry rang out in silence.", False),
                ("He shouted the", "order, without a word of warning.", True),
                ("He gave the", "order, without a sound from the men.", True),
                ("He gave the", "order, without a word.", False),
                ("He gave the", "order, with a nod.", False),
                ("He gave the", "order, saying nothing.", False),
                ("The", "cry rang out, wordlessly.", False),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Stay close!", tail, marks, spoken=spoken)

    def test_plain_uncertainty_does_not_establish_speech(self):
        for marks in MARKS:
            for suffix in ("maybe", "perhaps", "possibly", "or was it", "we think", "reportedly", "apparently"):
                with self.subTest(marks=marks, suffix=suffix):
                    self.assert_step1("The", "Get back!", f"order was read aloud, {suffix}.", marks, spoken=False)
            for lead, tail in (
                ("Guess Nora gave the", "order."),
                ("Pity Nora gave the", "order."),
                ("Surely Nora gave the", "order?"),
                ("Can Nora hear the", "cry?"),
                ("Cannot Nora hear the", "cry?"),
                ("Assume Nora gave the", "order."),
                ("Conceivably Nora gave the", "order."),
            ):
                with self.subTest(marks=marks, lead=lead):
                    self.assert_step1(lead, "Get back!", tail, marks, spoken=False)

    def test_time_place_and_repetition_can_limit_a_completed_reading(self):
        for marks in MARKS:
            for ending in ("only once by the guard", "only at noon", "only in the hall", "but only once"):
                with self.subTest(marks=marks, ending=ending):
                    self.assert_step1("The", "Get back!", f"order was read aloud {ending}.", marks, spoken=True)
            self.assert_step1("The", "Get back!", "order was read aloud only in her head.", marks, spoken=False)

    def test_several_short_sentences_are_no_title(self):
        for marks in MARKS:
            for body, spoken in (
                ("Help! Help! Help!", True), ("Mayday! Mayday! Mayday!", True), ("Fire! Fire! Fire!", True),
                ("Ah! Miss Vale!", True), ("A Walk in Winter!", False),
            ):
                with self.subTest(marks=marks, body=body):
                    self.assert_step1("The", body, "cry rang out.", marks, spoken=spoken)

    def test_flat_vocatives_and_thought_predicates_are_open(self):
        for marks in MARKS:
            for lead, body, tail in (
                ("She heard the", "Stand Back, Nora!", "cry from the hall."),
                ("She heard the", "Captain Vale, Take Cover!", "cry from the hall."),
                ("Nora gave the", "Sit Down, Captain Vale!", "order."),
                ("The", "Are You There, Nora?", "thought crossed her mind."),
                ("The", "Stay close!", "thought never left her mind."),
                ("The", "Stay close!", "thought came to her."),
                ("The", "Stay close!", "thought crosses her mind."),
            ):
                with self.subTest(marks=marks, body=body, tail=tail):
                    self.assert_step1(lead, body, tail, marks, spoken=True)
            self.assert_step1("The", "Stay close!", "thought came to life in the novel.", marks, spoken=False)

    def test_an_immediate_doubt_qualifies_the_same_event(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("Nora gave the", "order, or did she?", False),
                ("The", "order rang out, or so it seemed.", False),
                ("She heard the", "cry, maybe.", False),
                ("The", "order was read aloud, she hoped.", False),
                ("The", "order was read aloud, or would it be?", False),
                ("The", "thought came to her, or so he guessed.", False),
                ("The", "thought crosses her mind, perhaps.", False),
                ("The", "cry rang out, if anyone was listening.", False),
                ("The", "cry rang out, if memory serves.", False),
                ("Nora gave the", "order, and maybe she left.", True),
                ("The", "cry rang out, and perhaps someone heard.", True),
                ("The", "cry rang out, if you must know.", True),
                ("Nora gave the", "order. Or did she leave before dawn?", True),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Get back!", tail, marks, spoken=spoken)

    def test_silent_manner_does_not_confirm_delivery(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("Nora gave the", "order, without opening her mouth.", False),
                ("Nora gave the", "order from the hall, without making a noise.", False),
                ("Nora gave the", "order, never opening her mouth.", False),
                ("Nora gave the", "order, by flashing a light.", False),
                ("Nora gave the", "order, by blinking twice.", False),
                ("The", "order was read aloud, without moving her lips.", False),
                ("The", "cry came out, without opening her mouth.", False),
                ("Nora shouted the", "order, then withdrew without saying a thing.", True),
                ("Nora gave the", "order. She gestured without opening her mouth.", True),
                ("The", "cry rang out in total silence.", True),
                ("The", "order rang out, without a sound from the crew.", True),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Get back!", tail, marks, spoken=spoken)

    def test_a_nod_can_accompany_an_explicit_shout(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("Nora shouted the", "order, with a nod.", True),
                ("The", "order was shouted with a nod.", True),
                ("Nora shouted the", "order to her, with a nod.", True),
                ("Nora gave the", "order, with a nod.", False),
                ("Nora shouted the", "order with a nod, wordlessly.", True),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Get back!", tail, marks, spoken=spoken)

    def test_plain_thoughts_allow_present_tense_and_temporal_adverbs(self):
        for marks in MARKS:
            for tail, spoken in (
                ("thought enters her mind.", True),
                ("thought suddenly came to her.", True),
                ("thought possibly came to her.", False),
                ("thought suddenly came to her in the comic.", False),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("The", "Get back!", tail, marks, spoken=spoken)

    def test_a_named_idea_is_no_thought(self):
        for marks in MARKS:
            for body, noun, tail, spoken in (
                ("New Deal", "idea", "came to him.", False), ("Home Rule", "idea", "never left his mind.", False),
                ("Plan B", "thought", "came to her.", False), ("Run away!", "idea", "came to him.", True),
                ("I'm doomed", "thought", "came to him.", True), ("What Now?", "thought", "came to her.", True),
            ):
                with self.subTest(marks=marks, body=body):
                    self.assert_step1("The", body, f"{noun} {tail}", marks, spoken=spoken)

    def test_a_reading_that_happened_nowhere_narrates(self):
        for marks in MARKS:
            for ending, spoken in (
                ("only in legend", False), ("only in name", False), ("only in the plan", False),
                ("only in some old and forgotten dream", False), (", I believe", False), (", he claimed", False),
                (", it seems", False), (", wasn't it", False), ("only in the old courtyard", True),
                ("only in public", True), (", and he wept", True),
            ):
                with self.subTest(marks=marks, ending=ending):
                    self.assert_step1("The", "Get back!", f"order was read aloud{'' if ending[0] == ',' else ' '}{ending}.",
                                      marks, spoken=spoken)

    def test_the_last_subject_before_the_verb_speaks(self):
        for lead, role in (
            ('At the foot of the hill Nora shouted "Wait!" She gave the', None),
            ('At the end of the long road he shouted "Wait!" She gave the', None),
            ('At the edge of the old town the captain shouted "Wait!" He gave the', None),
            ('In the hall she cried out "Wait!" The captain gave the', None),
            ('In the hall Nora called "Wait!" The captain gave the', None),
            ('In the comic Nora called "Wham!" Captain Vane gave the', "NARRATOR"),
            ('In the play Nora wrote "Murder!" Captain Vane gives the', "NARRATOR"),
            ('In the film everyone called "Fire!" Nora gave the', "NARRATOR"),
        ):
            with self.subTest(lead=lead):
                analysis = next(pq.iter_chunk_quote_analyses([f'{lead} "Halt!" order.'],
                                                             auto_quote_roles=self.params.auto_quote_roles))
                self.assertEqual(role, analysis["auto_quote_spans"][-1][2])

    def test_a_negated_question_has_no_first_name(self):
        for marks in MARKS:
            for lead in ("Didn't Nora hear the", "Can’t Nora hear the", "Let Nora hear the", "Likely Nora heard the"):
                with self.subTest(marks=marks, lead=lead):
                    self.assert_step1(lead, "Get back!", "cry from the hall.", marks, spoken=False)
            self.assert_step1("He gave the", "Get back!", "order, saying nothing more.", marks, spoken=True)

    def test_an_order_given_after_a_comma_needs_a_voice_or_a_new_clause(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("Nora gave the", "order, with a curt nod.", False),
                ("Nora gave the", "order, not saying a word.", False),
                ("Nora gave the", "order, holding up a flag.", False),
                ("Nora issued the", "order, signed and sealed.", False),
                ("Nora issued the", "order, by post.", False),
                ("The", "order came from the captain, by hand.", False),
                ("Nora gave the", "order, and the men stood still.", True),
                ("Nora gave the", "order, which nobody obeyed.", True),
                ("Nora gave the", "order; his men stood still.", True),
                ("Nora gave the", "order, in a hoarse whisper.", True),
                ("Nora gave the", "order, the guard obeyed.", True),
                ("Nora gave the", "order, without raising her voice.", True),
                ("Nora gave the", "order, by radio.", True),
                ("Nora gave the", "order, not me.", True),
                ("Nora shouted the", "order, holding up a flag.", True),
                ("Nora gave the", "cry, holding up a flag.", True),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Get back!", tail, marks, spoken=spoken)

    def test_the_opening_of_a_comment_shows_its_doubt(self):
        for marks in MARKS:
            for tail, spoken in (
                ("cry rang out -- or did it?", False),
                ("cry rang out… or did it?", False),
                ("cry rang out… it seemed.", False),
                ("cry rang out, had it?", False),
                ("cry rang out, or was it the wind?", False),
                ("cry rang out, or had she dreamed it?", False),
                ("cry rang out, didn’t it?", False),
                ("cry rang out, it seemed.", False),
                ("cry rang out, unless it was the wind.", False),
                ("cry rang out, though nobody had spoken.", False),
                ("cry rang out, if only faintly.", True),
                ("cry rang out, or even closer.", True),
                ("cry rang out -- and the men ran.", True),
                ("cry rang out, though faintly.", True),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("The", "Get back!", tail, marks, spoken=spoken)

    def test_a_silent_listener_does_not_silence_the_cry(self):
        for marks in MARKS:
            for tail, spoken in (
                ("cry and, without a word, ran to the door.", True),
                ("cry as he ran, without a sound.", True),
                ("cry -- silently.", False),
                ("cry, without a word.", False),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("Nora heard the", "Get back!", tail, marks, spoken=spoken)

    def test_words_of_doubt_before_a_name_are_no_first_name(self):
        for marks in MARKS:
            for word in ("Arguably", "Doubtless", "Evidently", "Granted", "Hopefully", "Potentially", "Reputedly",
                         "Once", "Whenever", "Wherever"):
                with self.subTest(marks=marks, word=word):
                    self.assert_step1(f"{word} Nora heard the", "Get back!", "cry.", marks, spoken=False)

    def test_same_event_silent_manner_keeps_orders_in_narration(self):
        for marks in MARKS:
            for tail, spoken in (
                ("order, by raising two fingers.", False),
                ("order, her lips never moving.", False),
                ("order, and her lips never moved.", False),
                ("order from the hall, without ever opening her mouth.", False),
                ("order, without a murmur.", False),
                ("order but only in her head.", False),
                ("order, but only in her imagination.", False),
                ("order, then waved without moving her lips.", True),
                ("order, and Iris imagined the doors slamming in her mind.", True),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("Nora gave the", "Get back!", tail, marks, spoken=spoken)
        for marks in MARKS:
            for tail in ("order, without a murmur.", "order from the hall, without ever opening her mouth.",
                         "order, by raising two fingers."):
                with self.subTest(marks=marks, whispered=tail):
                    self.assert_step1("Nora whispered the", "Get back!", tail, marks, spoken=False)

    def test_same_event_qualifiers_can_follow_a_place_or_predicate(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("Nora gave the", "order, or had she?", False),
                ("Nora gave the", "order, or not.", False),
                ("Nora gave the", "order, or so Iris thought.", False),
                ("Nora gave the", "order, at the gate, or did she?", False),
                ("Nora gave the", "order, if I remember correctly.", False),
                ("The", "thought entered her mind if the account can be trusted.", False),
                ("The", "thought entered her mind, or had it?", False),
                ("Nora gave the", "order, at the gate, and stepped inside.", True),
                ("The", "thought entered her mind, and Iris fled, perhaps.", True),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1(lead, "Get back!", tail, marks, spoken=spoken)

    def test_sentence_case_idea_labels_keep_narration(self):
        for marks in MARKS:
            for body, tail, spoken in (
                ("Free trade", "idea crossed her mind.", False),
                ("Zero-Tolerance", "idea entered her mind.", False),
                ("No smoking", "idea came to him.", False),
                ("I ought to run.", "idea suddenly came to her.", True),
                ("It's time", "thought entered her mind.", True),
            ):
                with self.subTest(marks=marks, body=body):
                    self.assert_step1("The", body, tail, marks, spoken=spoken)

    def test_explicit_corrections_can_retract_delivery(self):
        for marks in MARKS:
            for tail, spoken in (
                ("warning, but it was only in her head.", False),
                ("warning, but only in a dream.", False),
                ("warning, but she did so only in her imagination.", False),
                ("warning, but only to herself, in her head.", False),
                ("warning, which never left her head.", False),
                ("warning, but it was only in her head that she could hear the answer.", True),
                ("warning and slipped through the door without a whisper.", True),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("Nora whispered the", "Keep still!", tail, marks, spoken=spoken)

    def test_restrictions_on_an_unspecified_order_need_audible_evidence(self):
        for marks in MARKS:
            for tail, spoken in (
                ("order, but only by tracing the words on my palm.", False),
                ("order, and only by squeezing my wrist twice.", False),
                ("order, and did it without a whisper.", False),
                ("order, but not with her voice.", False),
                ("order, quickly tracing the words on my palm.", False),
                ("order, quietly whispering to the guard.", True),
                ("order, but only by shouting through the hatch.", True),
                ("order, but only by radio.", True),
                ("order, saying not a word.", False),
                ("order, and the guard moved without a whisper.", True),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("Nora gave the", "Keep still!", tail, marks, spoken=spoken)

    @given(marks=st.sampled_from(MARKS), separator=st.sampled_from((",", ";", " —", " --")))
    @example(marks='""', separator=";")
    def test_a_finite_followup_needs_a_hedge_to_retract_audible_delivery(self, marks, separator):
        for aside, spoken in (
            ("it echoed.", True),
            ("she flinched.", True),
            ("it seemed.", False),
            ("then again, perhaps.", False),
        ):
            self.assert_step1("The", "Help!", f"cry rang out{separator} {aside}", marks, spoken=spoken)

    def test_the_speaker_stays_silent_past_a_time_clause(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("Nora gave the", "order as she always did, without a word.", False),
                ("Nora gave the", "order as he passed, silently.", False),
                ("Nora gave the", "order before anyone moved, without a sound.", False),
                ("Nora gave the", "order until they obeyed, using gestures.", False),
                ("Nora gave the", "order when they reached the gate, without a word.", False),
                ("The captain gave the", "order while he smoked, never moving his lips.", False),
                ("The", "order came from the captain as he stood there, without a word.", False),
                ("Nora heard the", "cry when she woke, or did she?", False),
                ("Nora gave the", "order as she always did, and the men stood still.", True),
                ("Nora heard the", "cry as he ran, without a sound.", True),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Get back!", tail, marks, spoken=spoken)

    def test_a_comparison_or_choice_does_not_doubt_the_cry(self):
        for marks in MARKS:
            for lead, tail, spoken in (
                ("Nora shouted the", "order, as if she meant it.", True),
                ("Nora gave a", "cry, as if she had seen a ghost.", True),
                ("The", "cry rang out, even if nobody listened.", True),
                ("The", "cry rang out, though no one came.", True),
                ("Nora heard the", "cry again, once or twice.", True),
                ("Nora heard the", "cry as she wondered if she should go.", True),
                ("The", "cry rang out, if it was a cry.", False),
                ("The", "cry rang out, evidently.", False),
                ("The", "cry rang out, seemingly.", False),
                ("The", "cry rang out, though no one had cried.", False),
                ("The", "cry rang out, though no sound came.", False),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    self.assert_step1(lead, "Get back!", tail, marks, spoken=spoken)

    def test_an_adverb_before_a_silent_gesture_names_no_voice(self):
        for marks in MARKS:
            for tail, spoken in (
                ("order, quickly raising two fingers.", False),
                ("order, just by raising two fingers.", False),
                ("order, just a wave of the hand.", False),
                ("order, again with a wave.", False),
                ("order, but silently.", False),
                ("order, and silently they stopped.", True),
                ("order, calmly and without a word.", False),
                ("order, loudly and clearly.", True),
                ("order, quickly shouting it twice.", True),
                ("order, then the men stood still.", True),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("Nora gave the", "Get back!", tail, marks, spoken=spoken)

    def test_the_following_clause_can_explicitly_deny_the_words_were_spoken(self):
        for marks in MARKS:
            for tail, spoken in (
                ("warning, but the words never left her lips.", False),
                ("warning, but it never left her mouth.", False),
                ("warning, but her voice never rose above a whisper.", True),
                ("warning, but the words never reached the guard.", True),
            ):
                with self.subTest(marks=marks, tail=tail):
                    self.assert_step1("Nora whispered the", "Keep still!", tail, marks, spoken=spoken)

    @given(marks=st.sampled_from(MARKS), join=st.sampled_from((" ", " and ", " but ")))
    @example(marks='""', join=" and ")
    def test_adverbs_describe_the_method_that_follows_them(self, marks, join):
        for method, spoken in (
            ("tracing the words on my palm.", False),
            ("whispering the words in my ear.", True),
            ("by pressing a finger to her lips.", False),
            ("by radio.", True),
            ("enough for me to hear.", True),
        ):
            tail = f"order, quietly{join}carefully {method}"
            self.assert_step1("Nora gave the", "Keep still!", tail, marks, spoken=spoken)

    def assert_open(self, lead, body, tail, marks):
        """Step 1 takes the model's word for the quote: speech and narration both pass."""
        text = f"{lead} {marks[0]}{body}{marks[1]} {tail}"
        analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=self.params.auto_quote_roles))
        speech = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": body}, {"type": "NARRATOR", "text": tail}]
        for rows in (speech, [{"type": "NARRATOR", "text": text}]):
            report = tp.validate_segment_for_params(text, rows, self.params, analysis)
            self.assertTrue(report["passed"], (text, report["findings"]))

    def test_written_cries_and_orders_stay_in_narration(self):
        # The wordings that #4289 lists. "The" touches the quote in each of them.
        for lead, body, tail in WRITTEN_WORDINGS:
            lead, tail = lead.format(the="the", The="The"), tail.format(noun="cry" if body == "Help!" else "warning")
            for marks in MARKS:
                with self.subTest(marks=marks, lead=lead, body=body, tail=tail):
                    self.assert_reading(lead, body, tail, marks, "NARRATOR")

    def test_a_describing_word_does_not_force_a_written_cry_into_a_voice(self):
        for lead, body, tail in WRITTEN_WORDINGS:
            tail = tail.format(noun="cry" if body == "Help!" else "warning")
            # A word for writing can stand before the quote or elsewhere in its sentence.
            is_written = any(word in lead + tail for word in ("poster", "message", "hoarding", "sign", "letter", "wall", "stone"))
            for words in ("faded", "big painted", "hand-lettered", *(("last", "same old", "captain's") if is_written else ())):
                case = lead.format(the=f"the {words}", The=f"The {words}")
                for marks in ALL_MARKS:
                    with self.subTest(marks=marks, lead=case, body=body, tail=tail):
                        self.assert_open(case, body, tail, marks)
        for determiner in ("its", "one", "another", "every", "no", "Nora's"):
            for marks in ALL_MARKS:
                with self.subTest(determiner=determiner, marks=marks):
                    self.assert_open(f"He read the poster but ignored {determiner}", "To arms!", "cry.", marks)
        self.assert_open("He read the poster but ignored the last", "To arms!", "\ncry.", "“”")
        for lead in ("He saw a battered", "He saw a big red", "He saw the Crown"):
            self.assert_open(lead, "Keep out!", "sign.", "“”")

    @given(marks=st.sampled_from(ALL_MARKS), article=st.sampled_from(("a", "the", "that", "his", "another", "Nora's")),
           words=st.lists(st.sampled_from(("big", "rusty", "red", "old", "small")), min_size=1, max_size=3, unique=True),
           body=st.sampled_from(("Keep out!", "No entry.", "Stop!", "Who goes there?", "Beware, traveller!")),
           medium=st.sampled_from(("sign", "signs", "notice", "poster", "sticker", "hoarding", "label", "headline")),
           tail=st.sampled_from((".", " by the gate.", " and turned back.", " hung over the door.")))
    @example(marks="“”", article="a", words=["rusty"], body="Keep out!", medium="sign", tail=" by the gate.")
    def test_the_words_on_a_described_sign_are_not_forced_into_a_voice(self, marks, article, words, body, medium, tail):
        self.assert_open(" ".join(["He saw", article, *words]), body, medium + tail, marks)

    def test_described_speech_keeps_its_voice(self):
        for lead, body, tail in (
            ("She heard the loud", "Help!", "cry from the alley."),
            ("Then came the usual", "Not again!", "chant from the back row."),
            ("He ran at the last", "Help!", "cry."),
            ("The last", "Help!", "cry rang out."),
            ("The faded", "Help!", "cry echoed from the alley."),
            ("The old sergeant barked the usual", "Halt!", "order."),
            ("The crowd chanted", "Out!", "slogans at the gate."),
            ("The old crier barked", "Halt!", "notices at them."),
            ("He read the poster and ran past the gate with", "Help!", "cries."),
            ("Since he read the poster the old men who guard us give", "Halt!", "orders."),
            ("He gave a loud", "Halt!", "signal and ran."),
            ("He gave a loud", "Hello!", "and sat down."),
            ("A thundering", "Silence!", "stopped them."),
            ("He gave the sign with a loud", "Now!", "and ran."),
            ("The painted lady cried", "Help!", "cry after cry."),
            ("The old painter shouted", "Stop!", "signs or no signs."),
            ("He had painted the sign. He ran at the last", "Stop!", "order."),
            ("He ran at the last", "Stop!", "order. The sign fell."),
        ):
            text = f"{lead} “{body}” {tail}"
            analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=self.params.auto_quote_roles))
            rows = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": body}, {"type": "NARRATOR", "text": tail}]
            narrated = [rows[0], dict(rows[1], type="NARRATOR"), rows[2]]
            with self.subTest(text=text):
                self.assertTrue(tp.validate_segment_for_params(text, rows, self.params, analysis)["passed"])
                self.assertFalse(tp.validate_segment_for_params(text, narrated, self.params, analysis)["passed"])

    def test_a_described_thought_or_term_keeps_its_old_reading(self):
        for lead, body, tail in (
            ("The sudden", "Oh, I am doomed!", "thought crossed his mind."),
            ("She heard a low", "Help!", "voice from the hall."),
            ("The poster gave him a loud", "Hurrah!", "feeling."),
            ("He read the letter to the old", "Hurrah!", "crowd."),
            ("The girl sang", "Help", "slogans at them."),
        ):
            for marks in MARKS:
                text = f"{lead} {marks[0]}{body}{marks[1]} {tail}"
                now, before = (next(pq.iter_chunk_quote_analyses(
                    [text], auto_quote_roles=self.params.auto_quote_roles, earlier_reading=earlier)).get("auto_quote_spans")
                    for earlier in (False, True))
                with self.subTest(text=text):
                    self.assertEqual(before, now)

    def test_a_book_saved_with_the_described_cry_as_speech_can_resume(self):
        for text, body in (("His eyes fell on the faded “Help!” cry.", "Help!"),
                           ("He saw a rusty “Keep out!” sign by the gate.", "Keep out!"),
                           ("He saw a rusty ‘Keep out!’ sign by the gate.", "Keep out!")):
            lead, tail = (part.strip(" “”‘’") for part in text.split(body))
            chunks = [text, "Then he went home."]
            for mode in ("auto", "llm", "lexical"):
                # Only Auto drops the single marks from its rows.
                words = f"‘{body}’" if "‘" in text and mode != "auto" else body
                rows = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": words}, {"type": "NARRATOR", "text": tail}]
                params = tp.LLMGenParams(segmentation=mode)
                for counts in (None, [3, 1]):
                    with self.subTest(text=text, mode=mode, counts=counts):
                        self.assertTrue(pq.is_completed_prefix_matching(
                            [*rows, {"type": "NARRATOR", "text": chunks[1]}], chunks, 2,
                            auto_quote_roles=tp.get_segment_auto_quote_policy(params), segment_controls=params,
                            quote_resolutions=tp.get_step1_quote_resolutions(chunks, params),
                            resolutions=["quote_presegmented" if mode != "llm" and "“" in text else "clean",
                                         "quote_presegmented"], segment_chunk_counts=counts))

    def test_a_british_book_saved_with_the_described_sign_as_speech_can_resume(self):
        # The second chunk has one more comma than its source, so only the gate can accept it.
        chunks = ["He saw a rusty ‘Keep out!’ sign by the gate.", "Then she walked away slowly."]
        saved = [{"type": "NARRATOR", "text": "He saw a rusty"}, {"type": "SPOKEN", "text": "Keep out!"},
                 {"type": "NARRATOR", "text": "sign by the gate."}, {"type": "NARRATOR", "text": "Then she walked away, slowly."}]
        params = tp.LLMGenParams(segmentation="auto", quotation_style="‘’")
        for swap, counts in ((False, [3, 1]), (True, [1, 3]), (False, None), (True, None)):
            def is_matching(rows, labels, chunks=chunks[::-1] if swap else chunks, swap=swap, counts=counts):
                return pq.is_completed_prefix_matching(
                    rows[3:] + rows[:3] if swap else rows, chunks, 2, auto_quote_roles=tp.get_segment_auto_quote_policy(params),
                    segment_controls=params, quote_resolutions=tp.get_step1_quote_resolutions(chunks, params),
                    resolutions=labels[::-1] if swap else labels, segment_chunk_counts=counts)

            with self.subTest(swap=swap, counts=counts):
                self.assertTrue(is_matching(saved, ["quote_presegmented", "clean"]))
                narrated = [saved[0], dict(saved[1], type="NARRATOR"), *saved[2:]]
                self.assertTrue(is_matching(narrated, ["clean", "clean"]))
                # The marks alone never made these rows.
                self.assertFalse(is_matching(narrated, ["quote_presegmented", "clean"]))
                for index in (0, 2):
                    wrong = [*saved]
                    wrong[index] = dict(wrong[index], type="SPOKEN")
                    self.assertFalse(is_matching(wrong, ["quote_presegmented", "clean"]), index)

    def test_a_sign_beside_a_speech_that_goes_on_in_the_next_chunk_can_resume(self):
        # The base saved these labels. Its reading is newer than #2928, so the reading from before #2928 is no help here.
        last = "Then she walked away slowly."
        story = ["«…", "—» Then ‘Stay quiet.\n\n‘Meet me by the gate.’ He saw a rusty ‘Keep out!’ sign.", last]
        for chunks, labels, *batches in (
            (["He saw a rusty ‘Keep out!’ sign. ‘I will go.", "‘Look,’ she said.", last],
             ["quote_presegmented_continuation", "quote_presegmented", "clean"],
             ("-He saw a rusty", "+Keep out!", "-sign.", "+I will go."), ("+Look,", "-she said."), ("-Then she walked away, slowly.",)),
            (story, ["clean"] * 3, ("+«…",), ("-—» Then", "+Stay quiet.", "+Meet me by the gate.", "-He saw a rusty", "+Keep out!", "-sign."),
             ("-Then she walked away, slowly.",)),
        ):
            params = tp.LLMGenParams(segmentation="auto", quotation_style="‘’")
            rows = [read_rows(*batch) for batch in batches]
            for counts in (None, list(map(len, rows))):
                def is_matching(rows, chunks=chunks, labels=labels, params=params, counts=counts):
                    return pq.is_completed_prefix_matching(
                        rows, chunks, 3, auto_quote_roles=True, segment_controls=params, resolutions=labels,
                        quote_resolutions=tp.get_step1_quote_resolutions(chunks, params), segment_chunk_counts=counts)

                saved = sum(rows, [])
                with self.subTest(chunks=chunks, counts=counts):
                    self.assertTrue(is_matching(saved))
                    for index, row in enumerate(saved):
                        if row["text"] not in ("«…", "Then she walked away, slowly."):
                            wrong = [*saved]
                            wrong[index] = dict(row, type="NARRATOR" if row["type"] == "SPOKEN" else "SPOKEN")
                            self.assertFalse(is_matching(wrong), row)

    def test_the_reading_from_before_the_described_signs_is_the_one_that_the_base_had(self):
        turn = ["«…", "—» Then ‘Stay quiet.\n\n‘Meet me", "by the gate.’ He saw a rusty “Keep out!” sign."]
        for style, chunks, number, roles, rows in (
            ("‘’", ["He saw a rusty ‘Keep out!’ sign. ‘I will go.", "‘Look,’ she said."], 0, ["SPOKEN", "SPOKEN"],
             ("-He saw a rusty", "+Keep out!", "-sign.", "+I will go.")),
            ("‘’", ["She said, ‘I will stay here ", "and wait.’ He saw a rusty ‘Keep out!’ sign."], 1, ["SPOKEN", "SPOKEN"],
             ("+and wait.", "-He saw a rusty", "+Keep out!", "-sign.")),
            ("", turn, 2, [], ("+by the gate.’", "-He saw a rusty", "+Keep out!", "-sign.")),
            ("", ["«…", "—» He saw a rusty “Keep out!” sign. ‘Go home.\n\n‘And then", "and wait.’ She left."], 1, [],
             ("-He saw a rusty", "+Keep out!", "-sign.", "+‘Go home.", "+‘And then")),
            # The inch mark leaves two ways to pair the marks.
            ("", ["He saw a rusty “Keep out!” sign. “First.\n\n“Second,” he said. It was 6” tall."], 0, [],
             ("-He saw a rusty", "+Keep out!", "-sign.", "+First.", "+Second,", "-he said. It was 6” tall.")),
            ("", ["He asked her “Ready?” She nodded."], 0, ["NARRATOR"], ("-He asked her", "+Ready?", "-She nodded.")),
        ):
            with self.subTest(chunks=chunks):
                now = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True, style=style))[number]
                chunk = now["marks"].copy if "marks" in now else chunks[number]
                before = _get_analysis_before("before_asked_her", chunk, now, True)
                self.assertEqual(roles, [role for *_, role in before.get("auto_quote_spans") or ()])
                self.assertEqual(read_rows(*rows), before["regions"])
                self.assertFalse(pq.is_same_quote_reading(chunk, before, now))

    def test_older_auto_policies_keep_their_reading_of_a_described_sign(self):
        policies = {value for module in PASS_QUALITY_FAMILY for name, value in vars(module).items()
                    if name.endswith("_AUTO_QUOTE_ROLES") and isinstance(value, str)}
        self.assertGreaterEqual(len(policies), 26)
        for text in ("He saw a rusty “Keep out!” sign.", "His eyes fell on the faded “Help!” cry."):
            for options in (*(dict(auto_quote_roles=policy, earlier_reading=False) for policy in sorted(policies)),
                            dict(auto_quote_roles=True, earlier_reading=True)):
                with self.subTest(text=text, options=options):
                    analysis = next(pq.iter_chunk_quote_analyses([text], **options))
                    self.assertEqual({"SPOKEN"}, {span[2] for span in analysis.get("auto_quote_spans") or ((0, 0, "SPOKEN"),)})
        for policy in policies - {"mixed_v1"}:  # The legacy policy has a reader of its own.
            with self.subTest(policy=policy):
                self.assertIsNone(_get_grounded_auto_quote_role("He saw a rusty ", "Keep out!", " sign.", False, policy))

    def test_a_long_description_stays_cheap(self):
        for words in ("very " * 20_000, " " * 50_000, "old-" * 20_000, "the " * 20_000):
            text = f"He saw a {words}“Keep out!” sign."
            started = time.perf_counter()
            next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=self.params.auto_quote_roles))
            with self.subTest(words=words[:5]):
                self.assertLess(time.perf_counter() - started, 5)

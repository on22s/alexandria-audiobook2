"""High-precision allowlist for quoted cries, orders, thoughts, and aloud reads (#3261)."""
import contextlib
import io
import time
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
from quotation_style import get_book_style
from tests import hypothesis_profile  # noqa: F401 - install the shared test profile
from tests.test_issue_2928_comma_quotes import get_client
import three_pass_generate as tp


MARKS = ('""', '“”')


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
            value for name, value in vars(pq).items()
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
        for lead in (
            "in the letter from t" * 4000,
            "He to not to not to " * 4000,
            "The guard " + "(" * 20000 + "a" + ")" * 20000 + " ",
            "Captain " + "Vane " * 20000 + "gave the ",
            "The notices fell silent." + ". " * 20000 + "Nora gave the ",
        ):
            with self.subTest(lead=lead[:24]):
                start = time.perf_counter()
                pq._is_auto_utterance_noun(lead, "Help!", " cry.", article_start=max(0, len(lead) - 4))
                self.assertLess(time.perf_counter() - start, 0.25)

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

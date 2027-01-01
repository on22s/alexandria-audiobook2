"""Step 1 Auto must admit the source roles it sends to Pass 2 (#2625)."""
import io
import json
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import core
import pass_quality
import three_pass_generate as worker
from generate_script import LLMGenParams
from routers import script
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads, _prompt_batch
from tests.test_support import HANG_SECONDS
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY

MODIFIER = 'The “weatherproof” crate leaked from every seam.'
FIRST = '“Keep the spare dry,” Tavi said.'
SECOND = 'Nella yelled, ‘Open the west gate!’'
LAST = '“Bring the cart,” Tavi added.'
SOURCE = ' '.join((MODIFIER, FIRST, SECOND, LAST))


def narrator(text):
    return {"type": "NARRATOR", "text": text}


def spoken(text):
    return {"type": "SPOKEN", "text": text}


TRUTH = [narrator(MODIFIER), spoken("Keep the spare dry,"), narrator("Tavi said. Nella yelled,"),
         spoken("Open the west gate!"), spoken("Bring the cart,"), narrator("Tavi added.")]


class AutoQuoteRoleTests(unittest.TestCase):
    def test_source_roles_and_conventions(self):
        params = LLMGenParams(segmentation="auto")
        for text, rows in (
                (SOURCE, TRUTH),
                (MODIFIER, [narrator(MODIFIER)]),
                (' '.join((FIRST, SECOND)), TRUTH[1:4]),
                (SECOND, [narrator("Nella yelled,"), spoken("Open the west gate!")]),
                ('She inspected the term “North”. “North,” he said.',
                 [narrator('She inspected the term North.'), spoken('North,'), narrator('he said.')]),
                ('Nella cried, \'Don\'t go!\' “Wait!” ‘I can’t!’ Tavi replied.',
                 [narrator('Nella cried,'), spoken("Don't go!"), spoken('Wait!'), spoken('I can’t!'),
                  narrator('Tavi replied.')])):
            with self.subTest(text=text):
                analysis = worker.analyze_outer_quote_regions(text)
                self.assertEqual((None, None), worker.quote_regions_decision("auto", text, analysis))
                self.assertTrue(worker.validate_segment_for_params(text, rows, params, analysis)["passed"])
                wrong = [dict(row) for row in rows]
                wrong[0]["type"] = "SPOKEN" if wrong[0]["type"] == "NARRATOR" else "NARRATOR"
                self.assertFalse(worker.validate_segment_for_params(text, wrong, params, analysis)["passed"])

    def test_every_auto_gate_site_asks_the_one_policy_function(self):
        # #2755: Step 1's route, the segment gate and the run's policy all ask
        # get_auto_quote_gate_policy whether Auto quote roles apply (Rule 15).
        import pass_quality as pq
        analysis = worker.analyze_outer_quote_regions(SOURCE, auto_quote_roles=True)
        self.assertTrue(analysis.get("auto_quote_spans"))
        wrong = [narrator(SOURCE)]
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True)
        self.assertEqual("auto_quote_roles_disagree", worker.quote_regions_decision(
            "auto", SOURCE, analysis, auto_quote_roles=True, with_reason=True)[2])
        self.assertIs(True, worker.get_segment_auto_quote_policy(params))
        self.assertEqual(["quote_region_misclassified"], [f["code"] for f in pq.validate_segment_quality(
            SOURCE, wrong, analysis, auto_quote_roles=True)["findings"]])
        with patch_family(THREE_PASS_FAMILY, "get_auto_quote_gate_policy", return_value=False), \
                patch_family(PASS_QUALITY_FAMILY, "get_auto_quote_gate_policy", return_value=False):
            self.assertEqual("segment_gate_passed", worker.quote_regions_decision(
                "auto", SOURCE, analysis, auto_quote_roles=True, with_reason=True)[2])
            self.assertIs(False, worker.get_segment_auto_quote_policy(params))
            self.assertNotIn("quote_region_misclassified", [f["code"] for f in pq.validate_segment_quality(
                SOURCE, wrong, analysis, auto_quote_roles=True)["findings"]])

    def test_only_the_ambiguous_quotation_can_take_either_role(self):
        text = "“Stay,” Tavi said. ‘North!’ “Wait!”"
        for middle in ([narrator("Tavi said. ‘North!’")], [narrator("Tavi said."), spoken("North!")]):
            rows = [spoken("Stay,"), *middle, spoken("Wait!")]
            self.assertEqual((None, None), worker.quote_regions_decision(
                "auto", text, worker.analyze_outer_quote_regions(text)))
            self.assertTrue(worker.validate_segment_for_params(text, rows, LLMGenParams(segmentation="auto"))["passed"])
        lead = "The guide beside the singers read:"
        tail = "Their voices echoed through the hall."
        body = "Use the “East” door!"
        passage = f"{lead} ‘{body}’ {tail}"
        for rows in ([narrator(passage)], [narrator(lead), spoken(body), narrator(tail)]):
            self.assertTrue(worker.validate_segment_for_params(
                f'“Stand by,” Mira said. {passage}', [spoken("Stand by,"), narrator("Mira said."), *rows],
                LLMGenParams(segmentation="auto"))["passed"])

        for rows in (TRUTH[1:], TRUTH + TRUTH[-1:], TRUTH[:3] + TRUTH[4:5] + TRUTH[3:4] + TRUTH[5:],
                     TRUTH[:3] + [spoken("Open the west gate! Bring the cart,")] + TRUTH[5:],
                     [dict(TRUTH[0], text=MODIFIER.replace("The ", "")), *TRUTH[1:]],
                     [*TRUTH[:3], dict(TRUTH[3], source_label="Tavi"), *TRUTH[4:]]):
            self.assertFalse(worker.validate_segment_for_params(SOURCE, rows, LLMGenParams(segmentation="auto"))["passed"])

    def test_display_and_speech_tags_are_scoped_to_their_own_quotation(self):
        params = LLMGenParams(segmentation="auto")
        for opening, closing in (("“", "”"), ("‘", "’"), ("'", "'"), ('"', '"')):
            quote = opening + "Move!" + closing
            for lead, tail, spoken_role in (
                    ("A brass notice read ", "", False), ("The warning read: ", "", False),
                    ("The warning on the gate read ", "", False),
                    ("The guard beside the notice read ", "", None),
                    ("", " the notice read.", False), ("", " the guard read aloud.", True),
                    ("Élodie read the red notice aloud, ", "", True),
                    ("Élodie suddenly yelled, ", "", True), ("", " replied Élodie softly.", True),
                    ("A young guard yelled, ", "", True), ("Lian read ", "", None)):
                source = lead + quote + tail
                voiced = ([narrator(lead.strip())] if lead else []) + [spoken("Move!")]
                if tail:
                    voiced.append(narrator(tail.strip()))
                with self.subTest(source=source):
                    for rows, expected in ((voiced, spoken_role is not False),
                                           ([narrator(source)], spoken_role is not True)):
                        self.assertEqual(expected, worker.validate_segment_for_params(source, rows, params)["passed"])
        source = '“Wait!” The notice read “Go!” “Go!” Dana shouted.'
        rows = [spoken("Wait!"), narrator('The notice read “Go!”'), spoken("Go!"), narrator("Dana shouted.")]
        self.assertTrue(worker.validate_segment_for_params(source, rows, params)["passed"])

    def test_quoted_subjects_and_modifiers_with_the_same_words(self):
        params = LLMGenParams(segmentation="auto")
        for lead, tail, role in (
                ("The ", " echoed through the hall.", "SPOKEN"),
                ("The ", " echoes in the newly painted hall.", "SPOKEN"),
                ("The ", " echoes faded in the tunnel.", "NARRATOR"),
                ("The ", " echoes beside the door had faded.", "NARRATOR"),
                ("The ", " rings in the tunnel died away.", "NARRATOR"),
                ("The ", " rings in the tunnel.", "SPOKEN"),
                ("The ", " rings in the tunnel beneath the bridge finally died away.", "NARRATOR"),
                ("The ", " echoes reverberate each evening.", "NARRATOR"),
                ("The ", " echoes that came from the stairwell kept us awake.", "NARRATOR"),
                ("The ", " echoes the words that reached the stairwell.", "SPOKEN"),
                ("The ", " echoes recorded music.", None),
                ("The ", " echoes filled the hall.", "NARRATOR"),
                ("The ", " came from the actors’ mouths.", "SPOKEN"),
                ("The ", " came from all three children at once.", "SPOKEN"),
                ("The ", " came from Elin’s mouth.", "SPOKEN"),
                ("The ", " icon came from an earlier edition.", "NARRATOR"),
                ("She pressed the ", " lever.", "NARRATOR"),
                ("The ", " crate beside the wall leaked.", "NARRATOR"),
                ("The ", " button rang out when pressed.", "NARRATOR"),
                ("The ", " switch beneath the console was jammed.", "NARRATOR"),
                ("", " the panel clearly displayed.", "NARRATOR"),
                ("The panel read ", "", None),
                ("The board of directors read: ", " Their voices crackled over the microphone.", "SPOKEN"),
                ("The board of directors read: ", "", None),
                ("The board of polished brass read: ", "", "NARRATOR"),
                ("The notice board above the stairs read: ", " Their voices carried through the hall.", "NARRATOR"),
                ("The board of governors read: ", " Their voices carried through the hall.", "SPOKEN"),
                ("The board of governors read: ", " Each member kept silent.", "NARRATOR"),
                ("The board of governors read: ", " Their voices carried other news.", None),
                ("The board of governors read: ", " The porters remained silent.", None),
                ("The committee beside the singers read: ", " Their voices echoed through the hall.", None),
                ("The review board read: ", "", None),
                ("The delegates read: ", " Each member kept silent about the missing report.", None),
                ("The sign between the guide and the guard read: ", "", "NARRATOR"),
                ("The guide between the sign and the board read aloud: ", "", "SPOKEN"),
                ("The sign hanging just beyond the guide read: ", "", "NARRATOR"),
                ("The guide standing just beyond the sign read aloud: ", "", "SPOKEN"),
                ("The guide standing just beyond the sign read: ", "", None),
                ("The sign on the rail and the board of oak both read: ", "", "NARRATOR"),
                ("The ", " echoes from the stairs did not wake her.", "NARRATOR"),
                ("The ", " echoes from the stairs didn’t wake her.", "NARRATOR"),
                ("The ", " echoes through the hall but does not wake her.", "SPOKEN"),
                ("The ", " echoes warnings that did not wake her.", "SPOKEN"),
                ("The ", " echoes around the corner did not reach her.", "NARRATOR"),
                ("The ", " echoes around the corner but does not reach her.", "SPOKEN"),
                ("The ", " echoes in the newly painted hall did not wake her.", "NARRATOR"),
                ("The ", " rings around the corner had died away.", "NARRATOR"),
                ("The ", " rings around the corner until the door shuts.", "SPOKEN"),
                ("The ", " echoes frightened visitors.", None),
                ("The notice board of the old hall read: ", "", "NARRATOR"),
                ("The board of the old hall read: ", "", None),
                ("The sign hanging around the corner read: ", "", "NARRATOR"),
                ("The guide standing around the corner read aloud: ", "", "SPOKEN"),
                ("The guide standing around the corner read: ", "", None),
                ("The placard standing midway between the guide and the porter read: ", "", "NARRATOR"),
                ("The musicians gathered around the lectern. The board of trustees read: ",
                 " Their voices carried through the chapel.", None),
                ("The lamps lit up around the lectern. The board of trustees read: ",
                 " Their voices carried through the chapel.", "SPOKEN"),
                ("The board of trustees behind the musicians read: ",
                 " The trustees' voices carried the words to the far wall.", "SPOKEN"),
                ("The board of trustees behind the musicians read: ",
                 " The musicians' voices carried through the chapel.", None),
                ("The board of trustees read: ",
                 " Every trustee remained silent while reading the warning.", "NARRATOR"),
                ("The board of trustees read: ",
                 " Every musician remained silent while the trustees read the warning.", None),
                ("The board of trustees read: ",
                 " Their voices carried through the chapel when they sang the closing hymn.", None),
                ("The board of trustees read: ",
                 " Their voices carried through the chapel during the closing hymn.", None),
                ("The board of trustees read: ",
                 " Their voices carried through the chapel as they read the warning together.", "SPOKEN"),
                ("The board of trustees read: ",
                 " They kept silent while they read the warning.", "NARRATOR"),
                ("The ", " echoes past the gate repainted twice.", "SPOKEN"),
                ("The ", " echoes past the gate faded twice.", "NARRATOR"),
                ("The guards read: ", " Those four words were audible.", "SPOKEN"),
                ("Two guards arrived. The second guard read: ", " The second guard's voice carried.", "SPOKEN"),
                ("Two guards arrived. The second guard read: ", " The guard's voice carried.", None),
                ("Mara cried, ", " Read the sign beside the gate.", "SPOKEN"),
                ("", " read the sign beside the gate.", "NARRATOR"),
                ("The ", " echoes through the wooden stairwell went quiet.", "NARRATOR"),
                ("The ", " echoes through the wooden stairwell rang twice.", "NARRATOR"),
                ("The ", " echoes through the wooden stairwell until dusk.", "SPOKEN"),
                ("The ", " echoes past the old rose garden until dusk.", "SPOKEN"),
                ("The trustees read: ", " Their voices carried down the long loading ramp.", "SPOKEN"),
                ("The trustees read: ", " Their voices carried down the ramp loading parcels.", None),
                ("The trustees read: ", " Their voices carried during the reading of the parking announcement.", None),
                ("The trustees read: ", " Their voices carried during the reading of those instructions.", "SPOKEN"),
                ("Another clerk waited. The clerk read: ", " The clerk's voice carried down the hall.", None),
                ("The clerk waited. Another clerk read: ", " The clerk's voice carried down the hall.", None),
                ("Another guard at the gate waited. The guard at the desk read: ",
                 " The voice of the guard at the desk carried down the hall.", "SPOKEN"),
                ("The ", " echoes around the old left entrance until the porter wakes.", "SPOKEN"),
                ("The ", " echoes around the old left entrance did not wake the porter.", "NARRATOR"),
                ("The ", " rings behind the lost property office until the porter wakes.", "SPOKEN"),
                ("The ", " rings behind the lost property office left her uneasy.", "NARRATOR"),
                ("The ", " echoes under the rafters make it difficult to think.", "NARRATOR"),
                ("The ", " echoes near the old lost and found counter until dawn.", "SPOKEN"),
                ("The ", " echoes near the old lost and found counter did not wake her.", "NARRATOR"),
                ("The ", " echoes near the counter faded and died away.", "NARRATOR"),
                ("The clerk read: ", " My voice carried the instruction.", None),
                ("I read: ", " My voice carried the instruction.", "SPOKEN"),
                ("The panel mounted beneath the painted transom read: ", "", "NARRATOR"),
                ("The panel waiting beneath the painted transom read: ", "", None),
                ("", " read the placard propped just to the left of the arch.", "NARRATOR"),
                ("", " read aloud the archivist standing just to the left of the arch.", "SPOKEN"),
                ("The clerk read: ", " The clerk's voice carried the instruction that morning.", "SPOKEN"),
                ("The clerk read: ", " The clerk stayed silent while reading the instruction that morning.", "NARRATOR"),
                ("The clerk read: ", " The clerk stayed silent while counting coins that morning.", None),
                ("The trustees read: ", " Their voices carried through the foyer counting coins.", None),
                ("The trustees read: ", " Their voices carried during the reading of the instruction.", "SPOKEN"),
                ("The trustees read: ", " Their voices carried during the reading of the other instruction.", None),
                ("She read: ", " Her voice carried the words through the hall.", "SPOKEN"),
                ("She read: ", " His voice carried the words through the hall.", None),
                ("The guide and the clerk read: ", " The clerk kept silent while reading the words.", None),
                ("The northern trustees waited. The southern trustees read: ",
                 " The trustees' voices echoed through the hall.", None),
                ("The northern trustees waited. The southern trustees read: ",
                 " The southern trustees' voices echoed through the hall.", "SPOKEN"),
                ("The trustees from the east wing waited. The trustees from the east annex read: ",
                 " The voices of the trustees from the east annex carried the warning.", "SPOKEN"),
                ("The court of three magistrates read aloud: ", "", "SPOKEN"),
                ("The sign bolted above the hatch and the placard both read: ", "", "NARRATOR"),
                ("", " the notice mounted above the hatch read.", "NARRATOR"),
                ("The notice and the reader both read: ", "", None),
                ("The notice mounted above the hatch she read: ", "", None),
                ("The notice beside the gate plainly read ", "", "NARRATOR"),
                ("The sign right above the door read: ", "", "NARRATOR"),
                ("The notice of polished brass clearly displayed: ", "", "NARRATOR"),
                ("The notice of polished brass Dana read: ", "", None),
                ("The notice of polished brass she read aloud: ", "", "SPOKEN"),
                ("The guard right above the sign read ", "", None),
                ("The guard right above the sign read aloud: ", "", "SPOKEN"),
                ("", " the sign clearly read.", "NARRATOR"),
                ("The guard beside the sign quietly read ", "", None),
                ("The guard beside the sign quietly read aloud, ", "", "SPOKEN"),
                ("Elin explained the phrase ", " could make a fine heading.", "NARRATOR"),
                ("Elin said ", " would make a fine heading.", "NARRATOR"),
                ("A voice called from the landing, ", "", "SPOKEN"),
                ("", " called a voice from the landing.", "SPOKEN"),
                ("", " hoarsely called Elin.", "SPOKEN")):
            for opener, closer in (("“", "”"), ("‘", "’"), ("«", "»")):
                source = lead + opener + "Wait!" + closer + tail
                voiced = ([narrator(lead.strip())] if lead else []) + [spoken("Wait!")]
                if tail:
                    voiced.append(narrator(tail.strip()))
                analysis = worker.analyze_outer_quote_regions(source)
                with self.subTest(source=source):
                    for rows, expected in ((voiced, role != "NARRATOR"), ([narrator(source)], role != "SPOKEN")):
                        for supplied in (None, analysis):
                            self.assertEqual(expected, worker.validate_segment_for_params(
                                source, rows, params, supplied)["passed"])
                    decision, _ = worker.quote_regions_decision("auto", source, analysis)
                    if decision:
                        self.assertEqual(voiced if role == "SPOKEN" else [narrator(source)], decision)

    def test_saved_grounded_quote_policies_keep_the_issuing_gate(self):
        source = 'The “Help!” came from Elin’s mouth.'
        truth = [narrator("The"), spoken("Help!"), narrator("came from Elin’s mouth.")]
        for plan in (worker.GROUNDED_NATIVE_QUOTE_PLAN, worker.GROUNDED_QUOTE_CUT_PLAN,
                     worker.NATIVE_AUTO_QUOTE_PLAN, worker.AUTO_QUOTE_CUT_PLAN):
            policy = worker.get_auto_quote_policy(plan)
            params = LLMGenParams(segmentation="auto", auto_quote_roles=policy)
            current = plan in (worker.NATIVE_AUTO_QUOTE_PLAN, worker.AUTO_QUOTE_CUT_PLAN)
            with self.subTest(plan=plan):
                self.assertEqual(plan, worker.get_source_cut_plan(worker.get_saved_plan_fields(plan)))
                self.assertEqual(current, worker.validate_segment_for_params(source, truth, params)["passed"])
                self.assertEqual(not current, worker.validate_segment_for_params(
                    source, [narrator(source)], params)["passed"])

        source = 'The ‘Retreat!’ echoes faded in the tunnel.'
        voiced = [narrator("The"), spoken("Retreat!"), narrator("echoes faded in the tunnel.")]
        for plan, saved_speech in ((worker.ATTACHED_NATIVE_QUOTE_PLAN, True),
                                   (worker.ATTACHED_QUOTE_CUT_PLAN, True),
                                   (worker.NATIVE_AUTO_QUOTE_PLAN, False), (worker.AUTO_QUOTE_CUT_PLAN, False)):
            params = LLMGenParams(segmentation="auto", auto_quote_roles=worker.get_auto_quote_policy(plan))
            with self.subTest(plan=plan):
                self.assertEqual(plan, worker.get_source_cut_plan(worker.get_saved_plan_fields(plan)))
                self.assertEqual(saved_speech, worker.validate_segment_for_params(source, voiced, params)["passed"])
                self.assertEqual(not saved_speech, worker.validate_segment_for_params(
                    source, [narrator(source)], params)["passed"])

        source = 'The “Move!” rings in the tunnel died away.'
        voiced = [narrator("The"), spoken("Move!"), narrator("rings in the tunnel died away.")]
        for plan in (worker.GOVERNING_NATIVE_QUOTE_PLAN, worker.GOVERNING_QUOTE_CUT_PLAN,
                     worker.NATIVE_AUTO_QUOTE_PLAN, worker.AUTO_QUOTE_CUT_PLAN):
            params = LLMGenParams(segmentation="auto", auto_quote_roles=worker.get_auto_quote_policy(plan))
            issued_speech = plan in (worker.GOVERNING_NATIVE_QUOTE_PLAN, worker.GOVERNING_QUOTE_CUT_PLAN)
            with self.subTest(plan=plan):
                self.assertEqual(plan, worker.get_source_cut_plan(worker.get_saved_plan_fields(plan)))
                self.assertEqual(issued_speech, worker.validate_segment_for_params(source, voiced, params)["passed"])
                self.assertEqual(not issued_speech, worker.validate_segment_for_params(
                    source, [narrator(source)], params)["passed"])

        source = 'The “Move!” echoes from the stairs did not wake her.'
        voiced = [narrator("The"), spoken("Move!"), narrator("echoes from the stairs did not wake her.")]
        for plan in (worker.CLAUSE_NATIVE_QUOTE_PLAN, worker.CLAUSE_QUOTE_CUT_PLAN,
                     worker.NATIVE_AUTO_QUOTE_PLAN, worker.AUTO_QUOTE_CUT_PLAN):
            params = LLMGenParams(segmentation="auto", auto_quote_roles=worker.get_auto_quote_policy(plan))
            issued_speech = plan in (worker.CLAUSE_NATIVE_QUOTE_PLAN, worker.CLAUSE_QUOTE_CUT_PLAN)
            with self.subTest(plan=plan):
                self.assertEqual(plan, worker.get_source_cut_plan(worker.get_saved_plan_fields(plan)))
                self.assertEqual(issued_speech, worker.validate_segment_for_params(source, voiced, params)["passed"])
                self.assertEqual(not issued_speech, worker.validate_segment_for_params(
                    source, [narrator(source)], params)["passed"])

        source = 'The “Move!” echoes around the corner did not reach her.'
        voiced = [narrator("The"), spoken("Move!"), narrator("echoes around the corner did not reach her.")]
        for plan in (worker.READING_NATIVE_QUOTE_PLAN, worker.READING_QUOTE_CUT_PLAN,
                     worker.NATIVE_AUTO_QUOTE_PLAN, worker.AUTO_QUOTE_CUT_PLAN):
            params = LLMGenParams(segmentation="auto", auto_quote_roles=worker.get_auto_quote_policy(plan))
            issued_speech = plan in (worker.READING_NATIVE_QUOTE_PLAN, worker.READING_QUOTE_CUT_PLAN)
            with self.subTest(plan=plan):
                self.assertEqual(plan, worker.get_source_cut_plan(worker.get_saved_plan_fields(plan)))
                self.assertEqual(issued_speech, worker.validate_segment_for_params(source, voiced, params)["passed"])
                self.assertEqual(not issued_speech, worker.validate_segment_for_params(
                    source, [narrator(source)], params)["passed"])

        source = 'The “Move!” echoes around the old left entrance until the porter wakes.'
        voiced = [narrator("The"), spoken("Move!"), narrator("echoes around the old left entrance until the porter wakes.")]
        for plan in (worker.BOUND_NATIVE_QUOTE_PLAN, worker.BOUND_QUOTE_CUT_PLAN,
                     worker.NATIVE_AUTO_QUOTE_PLAN, worker.AUTO_QUOTE_CUT_PLAN):
            params = LLMGenParams(segmentation="auto", auto_quote_roles=worker.get_auto_quote_policy(plan))
            issued_speech = plan in (worker.NATIVE_AUTO_QUOTE_PLAN, worker.AUTO_QUOTE_CUT_PLAN)
            with self.subTest(plan=plan):
                self.assertEqual(plan, worker.get_source_cut_plan(worker.get_saved_plan_fields(plan)))
                self.assertEqual(issued_speech, worker.validate_segment_for_params(source, voiced, params)["passed"])
                self.assertEqual(not issued_speech, worker.validate_segment_for_params(
                    source, [narrator(source)], params)["passed"])

        source = 'Mara cried, ‘Move!’ Read the sign.'
        voiced = [narrator("Mara cried,"), spoken("Move!"), narrator("Read the sign.")]
        for plan in (worker.READER_EVENT_NATIVE_QUOTE_PLAN, worker.READER_EVENT_QUOTE_CUT_PLAN,
                     worker.NATIVE_AUTO_QUOTE_PLAN, worker.AUTO_QUOTE_CUT_PLAN):
            params = LLMGenParams(segmentation="auto", auto_quote_roles=worker.get_auto_quote_policy(plan))
            issued_speech = plan in (worker.NATIVE_AUTO_QUOTE_PLAN, worker.AUTO_QUOTE_CUT_PLAN)
            with self.subTest(plan=plan):
                self.assertEqual(plan, worker.get_source_cut_plan(worker.get_saved_plan_fields(plan)))
                self.assertEqual(issued_speech, worker.validate_segment_for_params(source, voiced, params)["passed"])
                self.assertEqual(not issued_speech, worker.validate_segment_for_params(
                    source, [narrator(source)], params)["passed"])

    def test_silence_clears_an_emitter_only_when_asserted_for_the_same_time(self):
        card = "Only four words appeared on the only card. The attendants read:"
        body = "Shut the east gate!"
        heard = "Those distinct words were audible in the gallery today."
        radio = "The brass radio repeated a separate warning today. "
        past = "Yesterday the brass radio repeated a separate warning. "
        filler = ("Fog lifted.", "Dust fell.", "A tile lay flat.", "The floor looked gritty.",
                  "A light flickered overhead.", "Drizzle streaked the glass.", "A loose shutter hung askew.",
                  "The latch had a faint scratch.", "Rust streaked the railing.", "The varnish had cracked.",
                  "A nail protruded from the ledge.", "A mat curled at one corner.", "The sill was damp.",
                  "Paint flaked under the eaves.", "A cobweb sagged near the hinge.", "Sand coated the step.",
                  "The wallpaper had faded.", "A loose flap rustled in the draft.", "A pane looked cloudy.",
                  "The marble was pale.", "Some mortar crumbled.", "The bare bulb hung low.",
                  "Black soot settled on the grate.", "The bent bracket had a sharp edge.",
                  "A bead of water rolled down the jamb.", "The gutter sagged under its own weight.")

        def spaced(event, distance):
            # The event starts ``distance`` characters before the quotation.
            fills = {0: ""}
            for sentence in filler:
                fills.update({size + len(sentence) + 1: prior + sentence + " "
                              for size, prior in list(fills.items())})
            return event + fills[distance - len(event) - len(card) - 1] + card

        both, speech = {"NARRATOR", "SPOKEN"}, {"SPOKEN"}
        # (lead, current Auto, device_event markers issued by round 16)
        cases = (
            (radio + "No radio was audible yesterday. " + card, both, speech),
            (radio + "The same radio stayed muted yesterday. " + card, both, speech),
            (radio + "Yesterday no radio was audible. " + card, both, speech),
            (radio + "The log denied that no radio was audible during the reading. " + card, both, speech),
            (radio + "No radio was audible during the reading, the log denied. " + card, both, speech),
            (radio + "The log denied that the brass radio stayed muted during the reading. " + card, both, speech),
            (radio + "No radio was audible during the reading. " + card, speech, speech),
            (radio + "During the reading no radio was audible. " + card, speech, speech),
            (radio + "The log confirmed that no radio was audible during the reading. " + card, speech, speech),
            (radio + "The same radio stayed muted during the reading today. " + card, speech, speech),
            (spaced(past, 480), speech, speech),
            (spaced(past, 485), speech, both),
            (spaced(past, 500), speech, both),
            (spaced(radio, 500), both, speech),
        )
        dated_cases = (
            ("The brass radio repeated a warning today, which the clerk drafted last night. " + card,
             both, speech),
            (radio + "No radio was audible today during the reading that they rehearsed last night. " + card,
             speech, both),
        )
        quoted = f"“{body}”"
        # (lead, current Auto, main_clause_v1, assertion_time_v1): an aside is
        # its own span, so its emitter or silence stays evidence while its
        # words neither date nor negate the host clause.
        aside_cases = (
            ("The rehearsal began (the brass radio repeated a separate warning today). " + card,
             both, speech, both),
            (radio + "The rehearsal began (no radio was audible today). " + card, speech, both, speech),
            ("The rehearsal began—the brass radio repeated a separate warning today—and the visitors filed in. "
             + card, both, speech, both),
            ("The rehearsal began—quietly. The brass radio repeated a separate warning today—and the visitors"
             " filed in. " + card, both, speech, both),
            (radio + "The keeper asked whether the rehearsal began (no radio was audible today). " + card,
             both, both, both),
            ("The brass radio repeated a separate warning last night (the steel radio repeated another warning"
             " today). " + card, both, speech, speech),
            ("The brass radio repeated a separate warning (which the keeper of the pier (an old friend) had"
             " written earlier) last night. " + card, speech, both, both),
            # A later comma does not close a relative that runs into an intact main clause.
            ("During the rehearsal that the harbor keeper planned earlier the brass radio repeated a separate"
             " warning today, then the keeper nodded. " + card, both, speech, both),
            ("During the rehearsal that the keeper planned last night the brass radio repeated a separate"
             " warning, then the keeper nodded. " + card, both, speech, speech),
            (radio + "During the rehearsal that the harbor keeper planned earlier, no radio was audible today,"
             " then the keeper nodded. " + card, speech, speech, both),
        )
        # en_core_web_sm gives these subjects a nominal ROOT. With no parse
        # verb, the parse gate leaves the quote to the Step 1 model (#2625).
        unparsed = ("As the guide we never trusted disputed",
                    "as the guide we suspected before noon guessed just then",
                    "as the man we suspected after the hearing guessed just then")
        # Each of these leads has an aside or continuation whose verb is not on
        # the report list ("both were offline", "the crew would have heard"),
        # which the fresh policy leaves to the Step 1 model (#2625 round 30).
        unlisted = ("By noon (the brass radio repeated a warning today), no radio was audible. ",
                    "Neither radio (both were offline) played a warning. ",
                    "Neither the bell nor the brass radio (both were offline) played a warning. ",
                    radio + "During the rehearsal that the harbor keeper planned earlier, no radio was audible today,"
                    " then the keeper nodded. ",
                    radio + "The brass radio was turned (as nobody watched) off before the reading. ",
                    radio + "The brass radio was turned (as the dispute ended) off before the reading. ",
                    # A bracketed aside with no verb the rules name is never an agreement (#2625 round 31).
                    radio + "As the clerk guessed [the answer] a moment earlier, the brass radio was turned off. ")
        # A qualifier that would mark the device's own emission unasserted never
        # forces speech in the fresh policy: the Step 1 model decides (#2625 round 32).
        emission_frame = ("The brass radio was (as the clerk guessed) still playing a warning today. ",
                          "The brass radio was (as the clerk disputed) still playing a warning today. ",
                          "The brass radio was (as the clerk guessed just then) still playing a warning today. ",
                          "As the clerk guessed a minute earlier, the brass radio played a warning. ",
                          "As the very widely disputed account suggested just then, the brass radio played a warning. ",
                          "As the archivist we suspected of fraud suggested just then, the brass radio played a warning. ",
                          "As the much disputed report on the desk suggested just then, the brass radio played a warning. ",
                          "As reported yesterday, the brass radio played a warning. ",
                          "As rumored weeks ago, the brass radio played a warning. ",
                          "The brass radio was [as reported yesterday] still playing a warning today. ",
                          "The brass radio was [as rumored weeks ago] still playing a warning today. ",
                          # A condition on the emission itself is no exception: "if" and "had" do
                          # not deny it, so these lose a speech decision to the Step 1 model (#2625 round 33).
                          "Had the brass radio (which was tested) played a warning, the crew would have heard. ",
                          "If the brass radio [which was offline] played a warning, the trial would fail. ")
        for plan in (worker.AUTO_QUOTE_CUT_PLAN, worker.NATIVE_AUTO_QUOTE_PLAN,
                     worker.REPORT_SUBJECT_QUOTE_CUT_PLAN, worker.REPORT_SUBJECT_NATIVE_QUOTE_PLAN,
                     worker.MATRIX_REPORT_QUOTE_CUT_PLAN, worker.MATRIX_REPORT_NATIVE_QUOTE_PLAN,
                     worker.TIMED_QUALIFIER_QUOTE_CUT_PLAN, worker.TIMED_QUALIFIER_NATIVE_QUOTE_PLAN,
                     worker.ATTACHED_QUALIFIER_QUOTE_CUT_PLAN, worker.ATTACHED_QUALIFIER_NATIVE_QUOTE_PLAN,
                     worker.QUALIFIED_PREDICATE_QUOTE_CUT_PLAN, worker.QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN,
                     worker.HOST_PREDICATE_QUOTE_CUT_PLAN, worker.HOST_PREDICATE_NATIVE_QUOTE_PLAN,
                     worker.ORDERED_ASIDE_QUOTE_CUT_PLAN, worker.ORDERED_ASIDE_NATIVE_QUOTE_PLAN,
                     worker.ASIDE_SPAN_QUOTE_CUT_PLAN, worker.ASIDE_SPAN_NATIVE_QUOTE_PLAN,
                     worker.MAIN_CLAUSE_QUOTE_CUT_PLAN, worker.MAIN_CLAUSE_NATIVE_QUOTE_PLAN,
                     worker.ASSERTION_QUOTE_CUT_PLAN, worker.ASSERTION_NATIVE_QUOTE_PLAN,
                     worker.TIME_QUOTE_CUT_PLAN, worker.TIME_NATIVE_QUOTE_PLAN,
                     worker.EVENT_QUOTE_CUT_PLAN, worker.EVENT_NATIVE_QUOTE_PLAN):
            self.assertEqual(plan, worker.get_source_cut_plan(worker.get_saved_plan_fields(plan)))
            policy = worker.get_auto_quote_policy(plan)
            params = LLMGenParams(segmentation="auto", auto_quote_roles=policy)
            round16 = plan in (worker.EVENT_QUOTE_CUT_PLAN, worker.EVENT_NATIVE_QUOTE_PLAN)
            expected_cases = [(lead, issued if round16 else current) for lead, current, issued in cases]
            if not round16:
                expected_cases.extend((lead, issued if policy == worker.TIME_AUTO_QUOTE_ROLES else current)
                                      for lead, current, issued in dated_cases)
            report_subject = policy in (True, worker.REPORT_SUBJECT_AUTO_QUOTE_ROLES)
            matrix_report = report_subject or policy == worker.MATRIX_REPORT_AUTO_QUOTE_ROLES

            def gated(report, expected):
                return both if policy is True and report in unparsed else expected
            timed = matrix_report or policy == worker.TIMED_QUALIFIER_AUTO_QUOTE_ROLES
            attached = timed or policy == worker.ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES
            scoped = attached or policy == worker.QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES
            joined = scoped or policy == worker.HOST_PREDICATE_AUTO_QUOTE_ROLES
            ordered = joined or policy == worker.ORDERED_ASIDE_AUTO_QUOTE_ROLES
            span_policy = ordered or policy == worker.ASIDE_SPAN_AUTO_QUOTE_ROLES
            dated_aside = span_policy or policy == worker.MAIN_CLAUSE_AUTO_QUOTE_ROLES
            if dated_aside or policy == worker.ASSERTION_AUTO_QUOTE_ROLES:
                expected_cases.extend((
                    ("The brass radio repeated a warning (which the keeper drafted earlier) last night. " + card,
                     speech if dated_aside else both),
                    (radio + "No radio was audible during rehearsal (which the keeper planned) last night. " + card,
                     both if dated_aside else speech),
                ))
                column = 1 if span_policy else 2 if dated_aside else 3
                expected_cases.extend((case[0], case[column]) for case in aside_cases)
            if span_policy:
                expected_cases.extend((
                    ("After dawn (no radio was audible), the brass radio repeated a warning today. " + card,
                     both if ordered else speech),
                    ("By noon (the brass radio repeated a warning today), no radio was audible. " + card,
                     speech if ordered else both),
                    (radio + "The rehearsal began—the keeper claimed (no radio was audible today)—before noon. "
                     + card, both if ordered else speech),
                    ("During the rehearsal that the brass radio announced today, the brass radio was muted. "
                     + card, speech if ordered else both),
                ))
            if ordered:
                relative = "during the fair that the brass radio announced today, "
                expected_cases.extend((
                    ("The brass radio (which the keeper tested) played a warning today. " + card,
                     both if joined else speech),
                    (radio + "The brass radio was [as the keeper confirmed] muted. " + card,
                     speech if joined else both),
                    (radio + "The keeper claimed that " + relative + "the brass radio was muted. " + card,
                     both if joined else speech),
                    (radio + "If " + relative + "the brass radio was muted, the test failed. " + card,
                     both if joined else speech),
                    (radio + "The meter confirmed that " + relative + "the brass radio was muted. " + card, speech),
                    ("The brass radio (the log confirmed [the brass radio was muted]) played a warning. "
                     + card, both if joined else speech),
                ))
            if joined:
                expected_cases.extend((
                    ("Neither radio (both were offline) played a warning. " + card,
                     speech if scoped else both),
                    ("Neither the bell nor the brass radio (both were offline) played a warning. " + card,
                     speech if scoped else both),
                    ("Had the brass radio (which was tested) played a warning, the crew would have heard. " + card,
                     speech if scoped else both),
                    ("If the brass radio [which was offline] played a warning, the trial would fail. " + card,
                     speech if scoped else both),
                    ("If the clock was right, the brass radio [which was tested] played a warning. " + card, both),
                    (radio + "The brass radio was (according to an unverified rumor) muted. " + card,
                     both if scoped else speech),
                    ("The brass radio (which was tested) played a warning, then the clerk asked if it worked. "
                     + card, both),
                    (radio + "The lights dimmed (the clerk quoted a rumor [the brass radio was muted]). " + card,
                     both if scoped else speech),
                    ("During the fair that the brass radio announced today, was the brass radio muted? "
                     + card, both),
                    ("Neither radio (the steel speaker played a warning) played a warning. " + card, both),
                    (radio + "The brass radio was [as the keeper verified] muted. " + card, speech),
                ))
            if scoped:
                expected_cases.extend((
                    ("The brass radio was (as nobody disputed) still playing a warning today. " + card,
                     both if attached else speech),
                    ("The brass radio was (as no one doubted) still playing a warning today. " + card,
                     both if attached else speech),
                    ("The brass radio was (as the clerk guessed) still playing a warning today. " + card, speech),
                    ("The brass radio was (as the clerk disputed) still playing a warning today. " + card, speech),
                    (radio + "The brass radio was turned (as nobody disputed) off before the reading. " + card,
                     speech if attached else both),
                    (radio + "The steel radio was turned (as nobody disputed) off before the reading. " + card, both),
                    (radio + "The brass radio was turned (as soon as the clerk guessed the code) off before the reading. "
                     + card, speech if attached else both),
                    (radio + "The brass radio was turned (as the clerk guessed the code) off before the reading. "
                     + card, speech if attached else both),
                    (radio + "The brass radio was turned (as nobody watched) off before the reading. " + card,
                     speech if attached else both),
                    (radio + "The brass radio was turned (after the clerk guessed) off before the reading. " + card,
                     speech if attached else both),
                    (radio + "The brass radio was turned (as the clerk guessed at the time) off before the reading. "
                     + card, both),
                    (radio + "The brass radio was turned (as the log did not confirm) off before the reading. "
                     + card, both),
                    (radio + "The brass radio was turned (as the log supposedly confirmed) off before the reading. "
                     + card, both if attached else speech),
                    (radio + "The brass radio was turned (as far as the clerk knew) off before the reading. "
                     + card, both if attached else speech),
                    (radio + "The brass radio was turned [the clerk suspected] off before the reading. "
                     + card, both if attached else speech),
                    (radio + "The brass radio was turned [nobody disputed] off before the reading. "
                     + card, speech if attached else both),
                    ("The brass radio was (the clerk guessed [the brass radio was muted]) still playing today. "
                     + card, both if attached else speech),
                    (radio + "The brass radio was turned (as the dispute ended) off before the reading. "
                     + card, speech if attached else both),
                    (radio + "As nobody disputed, the brass radio was turned off before the reading. "
                     + card, speech if attached else both),
                    (radio + "The brass radio was turned off before the reading, as soon as the clerk guessed the code. "
                     + card, speech if attached else both),
                    (radio + "The brass radio was turned off before the reading, as the clerk guessed. " + card, both),
                ))
            if attached:
                expected_cases.extend((
                    ("The brass radio was (as the clerk guessed just then) still playing a warning today. " + card,
                     speech if timed else both),
                    ("As the clerk guessed a minute earlier, the brass radio played a warning. " + card,
                     speech if timed else both),
                    ("As the clerk guessed the code a minute earlier, the brass radio played a warning. " + card, both),
                    (radio + "The brass radio was turned [as the guard suspected two hours ago] off. " + card,
                     both if timed else speech),
                    (radio + "As the clerk had guessed a moment earlier, the brass radio was turned off. " + card,
                     both if timed else speech),
                    (radio + "As the clerk guessed a second code earlier, the brass radio was turned off. " + card, speech),
                    (radio + "As soon as the clerk guessed just then, the brass radio was turned off. " + card, speech),
                    (radio + "As soon as the clerk guessed the code yesterday, the brass radio was turned off. "
                     + card, both),
                    (radio + "As the clerk guessed [the answer] a moment earlier, the brass radio was turned off. "
                     + card, speech),
                    (radio + "While the clerk guessed a moment earlier, the brass radio was turned off. " + card,
                     speech if timed else both),
                ))
            if timed:
                # Only a gap in the matrix report qualifies the device claim.
                # Saved timed policies can still bind the embedded verb instead.
                for report in (
                        "as the clerk guessed that Lena had guessed a moment earlier",
                        "as the clerk said Lena had suspected just then",
                        "as the clerk guessed who had guessed just then",
                        "as the clerk guessed several of her visitors had suspected just then",
                        "as the clerk guessed inspectors had guessed a moment earlier",
                        "as the clerk who wore a hat guessed Lena had suspected just then",
                        "as the clerk learned that Lena had guessed just then"):
                    assertion = report[0].upper() + report[1:]
                    expected_cases.extend((
                        (radio + assertion + ", the brass radio was turned off. " + card,
                         speech if matrix_report else both),
                        ("The brass radio was [" + report + "] still playing a warning today. " + card,
                         both if matrix_report else speech),
                    ))
                expected_cases.extend((
                    (radio + "As the newly appointed clerk guessed just then, the brass radio was turned off. "
                     + card, both),
                    (radio + "As the clerk who guessed the code suspected just then, the brass radio was turned off. "
                     + card, both),
                ))
            if matrix_report:
                # Words inside the subject cannot be its report verb, and a
                # relative's negation does not negate that verb.
                for report in ("As the very widely disputed account suggested",
                               "As the archivist we suspected of fraud suggested",
                               "As the much disputed report on the desk suggested",
                               "As the guide we never trusted disputed"):
                    expected_cases.extend((
                        (radio + report + " just then, the brass radio was turned off. " + card,
                         both if report_subject else speech),
                        (report + " just then, the brass radio played a warning. " + card,
                         gated(report, speech if report_subject else both)),
                        (radio + report + " Lina had guessed just then, the brass radio was turned off. " + card,
                         gated(report, speech)),
                    ))
                # A bare passive keeps its report, and a relative followed by
                # a possible clause keeps the earlier reading in both policies.
                for report in ("as reported yesterday", "as rumored weeks ago",
                               "as the guide we suspected before noon guessed just then",
                               "as the man we suspected after the hearing guessed just then"):
                    front = report[0].upper() + report[1:]
                    expected_cases.extend((
                        (radio + front + ", the brass radio was turned off. " + card, both),
                        (front + ", the brass radio played a warning. " + card, gated(report, speech)),
                        (radio + "The brass radio was turned [" + report + "] off. " + card, both),
                        ("The brass radio was [" + report + "] still playing a warning today. " + card,
                         gated(report, speech)),
                    ))
            for lead, expected in expected_cases:
                left = policy is True and lead[:-len(card)] in unlisted
                framed = policy is True and lead[:-len(card)] in emission_frame
                if left or framed:
                    expected = both
                # One chunk, then the same text across a cut before the quotation.
                for chunks, index in (([f"{lead} {quoted} {heard}"], 0), ([lead, f"{quoted} {heard}"], 1)):
                    analysis = list(worker.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))[index]
                    source = chunks[index]
                    voiced = ([narrator(lead)] if index == 0 else []) + [spoken(body), narrator(heard)]
                    with self.subTest(plan=plan, lead=lead[:70], length=len(lead) + 1, chunks=len(chunks)):
                        if left or framed:
                            self.assertIn("no_rules_verb" if left else "emission_frame_qualifier",
                                          [item["reason"] for item in analysis.get("auto_quote_abstentions", ())])
                        self.assertEqual("SPOKEN" in expected, worker.validate_segment_for_params(
                            source, voiced, params, analysis)["passed"])
                        self.assertEqual("NARRATOR" in expected, worker.validate_segment_for_params(
                            source, [narrator(source)], params, analysis)["passed"])

    def test_event_prefix_keeps_or_drops_a_clipped_sentence_whole(self):
        from pass_quality import _get_auto_event_prefix
        text = "Yesterday Mr. Vale tested the radio. " + "Fog lifted. " * 3
        # Within reach: start at the clipped sentence, not after a title abbreviation.
        self.assertEqual(text, _get_auto_event_prefix(text, len(text) - 12, 20))
        # Beyond reach: the partial sentence is dropped rather than read as current.
        self.assertEqual("Fog lifted. " * 3, _get_auto_event_prefix(text, len(text) - 12, 5))
        self.assertEqual(text, _get_auto_event_prefix(text, len(text), 0))
        for cue in ("the attendants read silently:", "the attendants read aloud:", "the attendants read:"):
            prefix = "Yesterday the radio rang " + "during rehearsal " * 45 + ", " + cue
            self.assertEqual(cue, _get_auto_event_prefix(prefix, 480, 240))
        # One unbroken sentence has no whole sentence to keep.
        self.assertEqual("", _get_auto_event_prefix("many words", 5, 0))
        self.assertEqual("words", _get_auto_event_prefix("many words", 5, 0, whole_sentences=False))

    def test_reporting_clauses_across_cuts_constrain_the_gate_and_saved_prefix(self):
        params = LLMGenParams(segmentation="auto")
        for chunks, index, correct in (
                (["Dana suddenly yelled,", "‘Cross now!’"], 1, [narrator("Dana suddenly yelled,"), spoken("Cross now!")]),
                (["‘Cross now!’", "the guard replied softly."], 0, [spoken("Cross now!"), narrator("the guard replied softly.")]),
                (["A voice called from the landing,", "‘Cross now!’"], 1,
                 [narrator("A voice called from the landing,"), spoken("Cross now!")]),
                (["‘Cross now!’", "softly called Iona Vale."], 0,
                 [spoken("Cross now!"), narrator("softly called Iona Vale.")]),
                (["‘Cross now!’", "softly called Captain Dana."], 0,
                 [spoken("Cross now!"), narrator("softly called Captain Dana.")]),
                (["‘Cross now!’", "called Captain Dana softly."], 0,
                 [spoken("Cross now!"), narrator("called Captain Dana softly.")]),
                (["‘Cross now!’", "hoarsely yelled Mira."], 0,
                 [spoken("Cross now!"), narrator("hoarsely yelled Mira.")])):
            analysis = list(worker.iter_chunk_quote_analyses(chunks))[index]
            wrong = narrator(chunks[index])
            with self.subTest(chunks=chunks):
                for reply, expected in ((correct[index], True), (wrong, False)):
                    self.assertEqual(expected, worker.validate_segment_for_params(
                        chunks[index], [reply], params, analysis)["passed"])
                    saved = list(correct)
                    saved[index] = reply
                    self.assertEqual(expected, worker.is_completed_prefix_matching(
                        saved, chunks, len(chunks), auto_quote_roles=True))

    def test_later_pass_estimates_count_tagged_turns_after_a_model_split(self):
        source = MODIFIER + " " + " ".join(f'“Locker {i},” Mira said.' for i in range(48))
        harness = _Harness({}, config=_config(custom_prompts=True), source_text=source)
        self.addCleanup(harness.close)
        _, _, _, receipt = harness.admit()
        spec = receipt["spec"]
        params = LLMGenParams(**spec["params"])
        settings = spec["settings"]
        capacity = worker.build_three_pass_request_preflight(source, settings, params.context_length, 1, params=params)
        expected = {1: 1, 2: 4, 3: 48}
        self.assertEqual(expected, worker.planned_calls_from_preflight(capacity))
        self.assertEqual(expected, worker.get_three_pass_planned_calls(source, settings, params))

    def test_literal_presets_and_resolved_shortcuts(self):
        analysis = worker.analyze_outer_quote_regions(SOURCE)
        for mode in ("quotes", "lexical"):
            self.assertEqual((analysis["regions"], "quote_presegmented"),
                             worker.quote_regions_decision(mode, SOURCE, analysis))
        self.assertEqual((None, None), worker.quote_regions_decision("llm", SOURCE, analysis))
        for text in ('She whispered, “weatherproof” and left.', '“She yelled ‘Go!’ twice,” Tavi said.',
                     "Tavi’s crates aren't dry. “Don’t wait!”", 'The sign read ‘Open the gate!’ ' + FIRST):
            analysis = worker.analyze_outer_quote_regions(text)
            self.assertEqual((analysis["regions"], "quote_presegmented"),
                             worker.quote_regions_decision("auto", text, analysis))

    def test_mixed_completed_chunks_retain_their_source_and_roles(self):
        chunks = ["At noon.", SOURCE, "Dusk fell.", SECOND]
        rows = [narrator("At noon."), *TRUTH, narrator("Dusk fell."),
                narrator("Nella yelled,"), spoken("Open the west gate!")]
        for count, length in ((0, 0), (1, 1), (2, 7), (3, 8), (4, 10)):
            self.assertTrue(worker.is_completed_prefix_matching(
                rows[:length], chunks, count, auto_quote_roles=True))
        for changed in ([*rows[:4], narrator("Open the west gate!"), *rows[5:]],
                        rows[:-1], rows + rows[-1:], [narrator("At moon."), *rows[1:]]):
            self.assertFalse(worker.is_completed_prefix_matching(
                changed, chunks, 4, auto_quote_roles=True))

    def test_bracketed_chunk_before_a_rules_chunk_keeps_its_saved_prefix(self):
        # #2730: the ordinary comparison before an Auto chunk strips 「」 too.
        for first, quoted, edited in (("He cast 「Ice Bolt」 at the wall.", "Ice Bolt", "Ice Lance"),
                                      ("He said 「Run」. She ran.", "Run", "Ran"),
                                      ("He shouted 「Run」。 Then he ran.", "Run", "Ran"),
                                      ("彼は「走れ」。と言った。", "走れ", "走る")):
            chunks = [first, SOURCE]
            rows = worker.split_outer_quote_regions(first) + TRUTH
            changed = [spoken(edited) if row == spoken(quoted) else row for row in rows]
            with self.subTest(first=first):
                self.assertNotEqual(rows, changed)
                self.assertTrue(worker.is_completed_prefix_matching(
                    rows, chunks, 2, auto_quote_roles=True))
                self.assertFalse(worker.is_completed_prefix_matching(
                    changed, chunks, 2, auto_quote_roles=True))

    def test_unspaced_rows_before_a_rules_chunk_pair_with_the_spaced_source(self):
        # #2741: the ordinary rows before an Auto chunk keep 「待て」 with no
        # space beside it, next to a row cut at 「走れ」。. Only the spaced
        # rows match the spaced source; stripped rows do not.
        first = "「走れ」。彼は「待て」と言った。"
        rows = [spoken("走れ"), narrator("。彼は"), spoken("「待て」"), narrator("と言った。"), *TRUTH]
        self.assertTrue(worker.is_completed_prefix_matching(
            rows, [first, SOURCE], 2, auto_quote_roles=True))
        # A row that narrates the speech joins two roles (#4321).
        self.assertFalse(worker.is_completed_prefix_matching(
            [spoken("走れ"), narrator("。彼は「待て」と言った。"), *TRUTH], [first, SOURCE], 2, auto_quote_roles=True))
        self.assertFalse(worker.is_completed_prefix_matching(
            [spoken("走れ"), narrator("。彼は「待つ」と言った。"), *TRUTH], [first, SOURCE], 2, auto_quote_roles=True))
        changed = [spoken("走れ"), narrator("。彼は"), spoken("「待つ」"), narrator("と言った。"), *TRUTH]
        self.assertFalse(worker.is_completed_prefix_matching(
            changed, [first, SOURCE], 2, auto_quote_roles=True))

    def test_admitted_worker_and_pasted_recovery(self):
        self._assert_worker_and_pasted_recovery(sealed=True)

    def test_native_worker_and_pasted_recovery(self):
        self._assert_worker_and_pasted_recovery(sealed=False)

    def _assert_worker_and_pasted_recovery(self, *, sealed):
        harness = _Harness({}, config=_config(custom_prompts=True), source_text=SOURCE)
        self.addCleanup(harness.close)
        if sealed:
            command, _, _, receipt = harness.admit()
            params = LLMGenParams(**receipt["spec"]["params"])
            settings = receipt["spec"]["settings"]
            plan = worker.build_three_pass_request_preflight(SOURCE, settings, params.context_length, 1, params=params)
            self.assertEqual(1, plan["segmentation"]["llm_chunks"])
        else:
            command = harness.admit_legacy()
        requests = []
        segment_rows = TRUTH

        def create(**kwargs):
            system, prompt = [message["content"] for message in kwargs["messages"]]
            rows = _prompt_batch(prompt)
            if rows and "type" in rows[0]:
                stage = "attribute"
                answer = [{"n": row["n"], "speaker": ("NELLA" if "west gate" in row["text"] else
                                                      "TAVI" if row["type"] == "SPOKEN" else "NARRATOR")}
                          for row in rows]
            elif rows:
                stage = "instruct"
                answer = [{"n": row["n"], "instruct": "Calm."} for row in rows]
            else:
                stage = "segment"
                answer = segment_rows
            requests.append((stage, system, prompt, rows))
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(answer)), finish_reason="stop")], usage=None)

        def factory(*args, **kwargs):
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        def checkpoint():
            return worker.load_generation_delta_checkpoint(harness.artifact_paths()["checkpoint"])

        # First produce a real failure. The old literal split must not be saved,
        # either by a model retry or by the paste endpoint.
        segment_rows = worker.analyze_outer_quote_regions(SOURCE)["regions"]
        self.assertEqual(1, harness.worker(command, factory))
        self.assertTrue(requests)
        self.assertEqual({"segment"}, {stage for stage, *_ in requests})
        self.assertIn(SOURCE, requests[0][2])
        self.assertIn("override the mechanical quote rule", requests[0][1])
        self.assertEqual("segment_failed", checkpoint()["stage"])
        detail = harness.api("get", "/api/generate_script/recovery/detail")
        self.assertEqual(200, detail.status_code, detail.text)
        self.assertIn("override the mechanical quote rule", detail.json()["prompt"]["system"])
        token = script.get_script_recovery_token(checkpoint())
        before, scheduled, calls = harness.snapshot(), len(harness.scheduled), len(requests)
        api = "/api/generate_script"
        for wrong in (segment_rows, TRUTH[:-1], TRUTH + TRUTH[3:4]):
            response = harness.api("post", api + "/inject", {"chunk": 1, "entries": wrong})
            self.assertEqual(422, response.status_code, response.text)
            self.assertEqual(before, harness.snapshot())
            self.assertEqual(token, script.get_script_recovery_token(checkpoint()))
            self.assertEqual(SOURCE, harness.source.read_text())
            self.assertEqual((scheduled, calls), (len(harness.scheduled), len(requests)))
        response = harness.api("post", api + "/inject", {"chunk": 1, "entries": TRUTH})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(TRUTH, checkpoint()["segmented"])
        self.assertNotEqual(token, script.get_script_recovery_token(checkpoint()))
        response = harness.api("post", api + "/retry", {})
        self.assertEqual(200, response.status_code, response.text)
        requests.clear()
        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], factory))
        self.assertEqual("attribute", requests[0][0])
        self.assertEqual(TRUTH, checkpoint()["segmented"])

        # Start Over asks the model again and its truthful reply survives the
        # native repair and fidelity gate before reaching the attribution request.
        requests.clear()
        segment_rows = TRUTH
        threads = []
        start = core.start_claimed_task_thread

        def start_thread(*args):
            thread = start(*args)
            threads.append(thread)
            return thread

        with patch.object(core, "start_claimed_task_thread", side_effect=start_thread), patch_family(
                SCRIPT_ROUTER_FAMILY, "run_process", side_effect=lambda cmd, task: harness.worker(cmd, factory)):
            self.assertEqual(200, harness.api("post", api, {"start_over": True}).status_code)
            self.assertEqual(1, len(threads))
            threads[0].join(HANG_SECONDS)
            self.assertFalse(threads[0].is_alive())
        self.assertEqual(["segment", "attribute", "instruct"], [request[0] for request in requests])
        self.assertEqual(TRUTH, checkpoint()["segmented"])
        self.assertEqual([r["text"] for r in TRUTH if r["type"] == "SPOKEN"],
                         [r["text"] for r in requests[1][3] if r["type"] == "SPOKEN"])
        self.assertEqual(["NARRATOR", "TAVI", "NARRATOR", "NELLA", "TAVI", "NARRATOR"],
                         [r["speaker"] for r in harness.rows()])
        manifest = json.loads(Path(harness.artifact_paths()["manifest"]).read_text())
        self.assertEqual("clean", manifest["chunks"][0]["resolution"])

    def test_sealed_predecessor_keeps_its_resolved_rows(self):
        source = ' '.join((FIRST, SECOND, LAST)).replace('Tavi', 'MIRA')
        split = pass_quality._iter_single_quote_regions

        def keep(text, regions, in_speech=None):
            return enumerate(regions) if in_speech is None else split(text, regions, in_speech)

        # Auto without the quote classifier splits a tagged single quotation off (#3215). An earlier version left it in the
        # narrator's row, and a run that it saved has to go on too.
        for reading, options in ((split, dict(auto_quote_roles=False, earlier_reading=False)), (keep, {})):
            with self.subTest(saved_by_an_earlier_version=reading is keep):
                self.check_sealed_predecessor(source, worker.analyze_outer_quote_regions(source, **options)["regions"], reading)

    def check_sealed_predecessor(self, source, old_rows, reading):
        harness = _Harness({}, config=_config(custom_prompts=True), source_text=source)
        self.addCleanup(harness.close)
        canonical = script.three_pass_run_spec.canonical_spec
        with patch.object(script.three_pass_run_spec, "canonical_spec", side_effect=lambda **kw: canonical(
                **dict(kw, relocate_source_cuts=worker.EVENT_PHRASE_RANK_CUT_PLAN))):
            command, _, _, receipt = harness.admit()
        settings = dict(receipt["spec"]["settings"], relocate_source_cuts=worker.EVENT_PHRASE_RANK_CUT_PLAN)
        params = LLMGenParams(**receipt["spec"]["params"])
        self.assertEqual([], worker.get_three_pass_planning_entries(source, settings, params)[2])
        self.assertEqual([source], worker.get_three_pass_planning_entries(
            source, dict(settings, relocate_source_cuts=True), params)[2])
        calls = []
        legacy_marker = (patch.object(worker, "get_step1_reading_version", return_value=None)
                         if reading is not pass_quality._iter_single_quote_regions
                         else nullcontext())
        with patch_family(PASS_QUALITY_FAMILY, "_iter_single_quote_regions", reading), legacy_marker:
            self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=("attribute",), calls=calls),
                                               policy="fail"))
        self.assertNotIn("segment", calls)
        checkpoint_path = harness.artifact_paths()["checkpoint"]
        self.assertEqual(old_rows, worker.load_generation_delta_checkpoint(checkpoint_path)["segmented"])
        response = harness.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, response.status_code, response.text)
        resumed = script.run_spec_receipt.load_receipt(str(harness.root))
        for key in ("relocate_source_cuts", "chunk_digests", "params"):
            self.assertEqual(receipt["spec"][key], resumed["spec"][key])
        calls.clear()
        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads(), calls=calls)))
        self.assertNotIn("segment", calls)
        self.assertEqual(old_rows, worker.load_generation_delta_checkpoint(checkpoint_path)["segmented"])

    def test_pass1_split_closer_requires_matching_pair(self):
        # #3107: Pass 1 mixed-row splitting must close an open quote only with
        # its matching PAIRED closer, never an inner closer of another pair.
        def run_segment_with_draft(text, draft, params=None):
            def create(**_kwargs):
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(draft, ensure_ascii=False)),
                    finish_reason="stop")], usage=None)

            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            with redirect_stdout(io.StringIO()):
                return worker.segment_chunk(
                    client, "stub", text, params or LLMGenParams(segmentation="auto"), max_retries=0)

        nested_en = 'He said “«Blue sky» is fine” loudly.'
        self.assertEqual(
            [narrator("He said"), spoken("«Blue sky» is fine"), narrator("loudly.")],
            run_segment_with_draft(nested_en, [narrator(nested_en)]),
        )

        # Direct Pass 1 repair check on nested Japanese corner brackets before
        # the independent gate rejects nested corner brackets inside SPOKEN.
        def run_repair_only(source_text):
            def capture_repair(*_args, transform_entries, **_kwargs):
                return transform_entries([narrator(source_text)])["entries"]

            with patch_family(THREE_PASS_FAMILY, "call_llm_for_entries", side_effect=capture_repair):
                return worker.segment_chunk(None, "stub", source_text, LLMGenParams(segmentation="auto"))

        for text, expected in (
            ('彼は「『青い空』を読め」と言った。',
             [narrator("彼は"), spoken("『青い空』を読め"), narrator("と言った。")]),
            ('「『青い空』を読め」と言った。',
             [spoken("『青い空』を読め"), narrator("と言った。")]),
        ):
            with self.subTest(text=text):
                self.assertEqual(expected, run_repair_only(text))

        # Contrast: when a hint elsewhere in the chunk keeps Auto roles open,
        # repair leaves a narrator row holding nested quotes intact.
        hinted = '彼は「出口」を見た。「『青い空』を読め」と言った。'
        self.assertTrue(worker.analyze_outer_quote_regions(hinted).get("auto_quote_spans"))
        self.assertEqual([narrator(hinted)], run_repair_only(hinted))

    def test_narrator_row_keeps_quote_marks_when_quoted_must_be_spoken_is_off(self):
        # #3107 / #3086: with quoted_must_be_spoken off, a NARRATOR row wrapped
        # in paired quote marks keeps its marks while a SPOKEN row still strips them.
        def run_segment_with_draft(text, draft, mode):
            def create(**_kwargs):
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(draft, ensure_ascii=False)),
                    finish_reason="stop")], usage=None)

            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            params = LLMGenParams(segmentation=mode, quoted_must_be_spoken=False)
            with redirect_stdout(io.StringIO()):
                return worker.segment_chunk(client, "stub", text, params, max_retries=0)

        for mode in ("auto", "llm"):
            for text in ('“Hello”', '"Hello"', '「Hello」'):
                with self.subTest(mode=mode, text=text):
                    self.assertEqual([narrator(text)], run_segment_with_draft(text, [narrator(text)], mode))
                    self.assertEqual([spoken("Hello")], run_segment_with_draft(text, [spoken(text)], mode))

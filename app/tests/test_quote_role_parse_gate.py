"""#2625: Auto's quote roles accept a reporting clause only when the rules and a parse agree.

The fresh policy reads each candidate reporting aside with report_subject_v1's
hand-written grammar and with an en_core_web_sm dependency parse. Auto keeps
its decision only when both pick the same matrix report verb token. Any
disagreement, a parse with no verbal ROOT, or no parser at all leaves the
quote to the Step 1 model, the way an ambiguous reading already is.
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pass_quality as pq
import quote_role_parser
import three_pass_generate as worker
from generate_script import LLMGenParams
import ruijerd_script_recovery_admission
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY

APP = Path(__file__).resolve().parent.parent
CLAUSES = json.loads((APP / "tests" / "fixtures" / "quote_role_gate_clauses.json").read_text(encoding="utf-8"))["clauses"]

CARD = "Only four words appeared on the only card. The attendants read:"
RADIO = "The brass radio repeated a separate warning today. "
QUOTE = "“Shut the east gate!”"
HEARD = "Those distinct words were audible in the gallery today."
# sm parses this subject with a nominal ROOT ("guide"), so the parse has no verb.
UNPARSED = "As the guide we never trusted disputed just then, the brass radio played a warning. "
# Silence frame: an emission frame would abstain whatever the parse says (round 32).
PARSED = f"{RADIO}As the hotly disputed memo suggested just then, the brass radio was turned off. "


def get_fresh_reading(clause):
    """The fresh policy's rules reading: report_subject_v1 with the longer report list and past-day tails."""
    return pq._get_auto_predicate_qualifier_reading(
        clause, qualifier_policy=True, report_verbs=pq._AUTO_FRESH_QUALIFIER_VERB)


def get_gate_verdict(clause):
    try:
        return pq._is_auto_predicate_qualifier(clause, qualifier_policy=True)
    except pq.AutoQuoteRoleAbstention as abstention:
        return "abstain:" + abstention.reason


@contextlib.contextmanager
def parser_load_failure():
    """Simulate a missing model: the next load fails, and the real state returns afterwards."""
    saved = dict(quote_role_parser._loaded)
    quote_role_parser._loaded.clear()
    try:
        with patch("spacy.load", side_effect=OSError("[E050] Can't find model 'en_core_web_sm'")):
            yield
    finally:
        quote_role_parser._loaded.clear()
        quote_role_parser._loaded.update(saved)


class ParseGateClauseTests(unittest.TestCase):
    def test_every_fixture_clause_gets_its_recorded_gate_verdict(self):
        # 188 reviewer fixture clauses, 50 frozen probe clauses, 29 more frozen controls.
        self.assertEqual(267, len(CLAUSES))
        for case in CLAUSES:
            with self.subTest(set=case["set"], clause=case["clause"]):
                self.assertEqual(case["gate"], get_gate_verdict(case["clause"]))

    def test_the_fixture_still_separates_the_gate_from_the_rules_alone(self):
        # Rules alone answer every one of these clauses; the gate abstains on
        # some, including one where the outcome would agree but the verb does not.
        rules = {case["clause"]: get_fresh_reading(case["clause"]) for case in CLAUSES}
        abstained = [case for case in CLAUSES if isinstance(case["gate"], str)]
        self.assertGreaterEqual(len(abstained), 15)
        self.assertTrue(all(rules[case["clause"]][1] is not None for case in abstained))
        reasons = {case["gate"] for case in abstained}
        self.assertEqual({"abstain:no_parse_verb", "abstain:disagree", "abstain:no_rules_verb"}, reasons)
        # Same outcome, different verb: the rules read "seemed" as the report,
        # the parse follows the catenative to "suspect".
        self.assertEqual((True, ("the porter seemed to suspect", 11, 17)),
                         rules["as the porter seemed to suspect"])
        self.assertEqual("abstain:disagree", get_gate_verdict("as the porter seemed to suspect"))

    def test_every_decided_clause_matches_its_label(self):
        wrong = [case["clause"] for case in CLAUSES
                 if isinstance(case["gate"], bool) and case["gate"] != case["label"]]
        self.assertEqual([], wrong)

    def test_a_subject_verb_chosen_by_the_rules_is_not_confirmed(self):
        # The rules read the object noun "report" as the report verb; the parse's verb is "mentioned".
        clause = "as the guide mentioned the disputed report two days earlier"
        self.assertTrue(pq._is_auto_predicate_qualifier(clause, qualifier_policy=pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES))
        self.assertEqual("abstain:disagree", get_gate_verdict(clause))

    def test_subject_internal_verbal_participle_is_not_accepted_as_matrix(self):
        # Kills the any_verb mutant directly inside the gate test module: both
        # clauses have a VERB token inside the subject ("reported", "called")
        # that the rules pick while the parse's ROOT is "suspected".
        for clause in ("as the man reported missing suspected",
                       "as the woman called Harrow suspected"):
            with self.subTest(clause=clause):
                self.assertFalse(pq._is_auto_predicate_qualifier(
                    clause, qualifier_policy=pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES))
                self.assertEqual("abstain:disagree", get_gate_verdict(clause))

    def test_naming_participle_and_unexamined_report_clauses_never_bypass_the_parse(self):
        # F2: every reporting-clause path that contains a report-lexicon word
        # must consult the parse instead of returning a rules-only False.
        expected = (
            ("as the woman called Harrow suspected", "abstain:disagree"),
            ("as the porter named Harrow guessed", "abstain:disagree"),
            ("as the woman called Harrow believed", "abstain:disagree"),
            ("as the woman called Harrow suspected just then", "abstain:no_parse_verb"),
            # Round 29 pinned False here, a known wrong answer (the porter's report
            # qualifies the host). The "as" parse now roots "suspected", so Auto abstains.
            ("as the porter dubbed the Owl suspected", "abstain:disagree"),
            ("as the porter nicknamed the Owl suspected", "abstain:disagree"),
            # The rules name no matrix verb (head subordinator, subject span, noun prefix).
            ("as the clerk after the storm suspected", "abstain:no_rules_verb"),
            ("as the clerk after the storm suspected just then", "abstain:no_rules_verb"),
            ("as the clerk who left before noon suspected", "abstain:no_rules_verb"),
            ("as the man the clerk suspected", "abstain:no_rules_verb"),
            ("as the dispute ended", "abstain:no_rules_verb"),
            ("the clerk quoted a rumor [the amber radio was muted today]", "abstain:no_rules_verb"),
            # A non-report governor with an overt clause after it: both parses root it.
            ("as the reviewer learned Inez had guessed just then", False),
            # With "as" kept the parse roots "surmised", so the two parses differ.
            ("as the archivist wrote Nola had surmised the cause just then", "abstain:disagree"),
        )
        for clause, verdict in expected:
            with self.subTest(clause=clause):
                self.assertEqual(verdict, get_gate_verdict(clause))
        # None of these paths may decide without the parser when it is missing.
        with parser_load_failure(), contextlib.redirect_stdout(io.StringIO()):
            for clause, _ in expected:
                with self.subTest(unavailable=clause):
                    self.assertEqual("abstain:parser_unavailable", get_gate_verdict(clause))

    def test_a_decision_without_a_rules_verb_is_never_agreement(self):
        # Round 29 accepted these False answers whenever the parse's ROOT was
        # any non-report verb; spaCy roots the participle inside the subject.
        for clause in ("as the man found after the storm suspected",
                       "as the boy sent home before noon guessed",
                       "as everyone gathered since dawn believed",
                       "as the clerk kept waiting since noon suspected",
                       "as the man brought in after the storm claimed",
                       "as the woman freed after the trial claimed",
                       "as the woman freed after the trial believed",
                       "so the man found after the storm suspected"):
            with self.subTest(clause=clause):
                self.assertEqual((False, (clause.split(" ", 1)[1], None, None)), get_fresh_reading(clause))
                self.assertEqual("abstain:no_rules_verb", get_gate_verdict(clause))
                with parser_load_failure(), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual("abstain:parser_unavailable", get_gate_verdict(clause))
        # No parse is consulted at all, whatever verb it would root.
        self.assertEqual(quote_role_parser.NO_RULES_VERB, quote_role_parser.get_report_verb_disagreement(
            "the dispute ended", None, None, report_verb_pattern=pq._AUTO_FRESH_QUALIFIER_VERB))

    def test_a_parse_never_decides_that_an_aside_has_no_verb(self):
        # Round 30 accepted the rules' False when neither parse had a verbal
        # ROOT, but en_core_web_sm tags "figures", "bets", "wagers", "posits"
        # and "ventures" as nouns, so those report clauses forced speech. With
        # "as"/"so", with no lead, and inside "as far as" alike (#2625 round 31).
        for clause in ("as the clerk figures", "as Mara figures", "as the clerk bets", "as the clerk bet",
                       "as the clerk wagers today", "as the clerk posits", "as the clerk ventures",
                       "so the clerk figures", "as the old porter figures today", "so Inez bets",
                       "the clerk figures", "Mara figures", "the steward wagers", "the clerk posits",
                       "as far as the clerk figures", "as far as Mara figures", "as far as the steward bets"):
            with self.subTest(clause=clause):
                self.assertIsNone(get_fresh_reading(clause)[1][1])
                self.assertEqual("abstain:no_rules_verb", get_gate_verdict(clause))
                with parser_load_failure(), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual("abstain:parser_unavailable", get_gate_verdict(clause))
        # Verbless asides cost a decision: the rules' False is right here, but
        # nothing tells these from the clauses above without the parse's tags.
        for clause in ("the old one", "the answer", "the tax figures", "as far as the gate", "as usual", "so far"):
            with self.subTest(verbless=clause):
                self.assertEqual("abstain:no_rules_verb", get_gate_verdict(clause))
        # The parse is not asked: a start=None reading never reaches it.
        with patch.object(quote_role_parser, "_get_matrix_verb_spans", side_effect=AssertionError("parsed")):
            for clause in ("the clerk figures", "the answer"):
                with self.subTest(unparsed=clause):
                    self.assertEqual(quote_role_parser.NO_RULES_VERB, quote_role_parser.get_report_verb_disagreement(
                        clause, None, None, report_verb_pattern=pq._AUTO_FRESH_QUALIFIER_VERB))

    def test_a_naming_participle_must_also_be_the_matrix_verb_with_as_kept(self):
        # Without "as", "the people called the Hands believed" parses as subject,
        # verb and object, so both checks once agreed on "called".
        for clause in ("as the people called the Hands believed",
                       "as the porter called the Owl claimed",
                       "as the porter christened Harrow guessed",
                       "as the porter titled the Owl suspected",
                       "as the porter dubbed the Owl claimed",
                       "so the people called the Hands believed"):
            with self.subTest(clause=clause):
                result, verb = get_fresh_reading(clause)
                self.assertFalse(result)
                self.assertIsNone(quote_role_parser._get_token_disagreement(*verb))
                self.assertEqual("abstain:disagree", get_gate_verdict(clause))
        # A report-verb token is not re-parsed: "as" demotes "guessed" to advcl
        # here, and the bare parse alone decides this correct False.
        clause = "as the clerk guessed Lena had guessed a moment earlier"
        result, verb = get_fresh_reading(clause)
        self.assertEqual(quote_role_parser.DISAGREE, quote_role_parser._get_token_disagreement(
            "as " + verb[0], verb[1] + 3, verb[2] + 3))
        self.assertIs(False, get_gate_verdict(clause))

    def test_a_verb_off_the_report_list_is_left_to_pass_2(self):
        # The rules cannot tell a report they do not list from an ordinary verb,
        # so a clause with no listed verb abstains instead of answering False.
        for clause in ("as the clerk told us", "as the clerk whispered", "as the clerk wrote",
                       "as the clerk feared", "as the sun rose", "as the clerk ended the meeting",
                       "as the porter called the Owl", "as far as the clerk could judge",
                       "both were offline", "the crew would have heard",
                       # Only the "as" parse finds this verb; only the bare parse finds this one.
                       "as the clerk expected yesterday", "then according to the clerk"):
            with self.subTest(clause=clause):
                self.assertEqual("abstain:no_rules_verb", get_gate_verdict(clause))
                with parser_load_failure(), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual("abstain:parser_unavailable", get_gate_verdict(clause))
        # A clause the rules read no verb in is never an agreement, verbless or
        # not. "the answer according to Harrow" (label True) was a known wrong
        # False through round 30: "according to" opens a qualifier only at the
        # start of the aside. It is now left to the Step 1 model.
        for clause in ("the answer", "the old one", "as far as the gate", "the answer according to Harrow",
                       "per Harrow"):
            with self.subTest(verbless=clause):
                self.assertEqual("abstain:no_rules_verb", get_gate_verdict(clause))
                with parser_load_failure(), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual("abstain:parser_unavailable", get_gate_verdict(clause))
        # Report verbs taken from the public-verb list are decided once the parse agrees.
        for clause in ("as the clerk announced", "as the clerk announced just then", "as the clerk testified",
                       "as the clerk explained", "as the clerk explained to us", "as the clerk declared",
                       "as the clerk stated", "as the clerk maintained", "as the clerk asserted",
                       "as the clerk mentioned", "as the clerk hinted", "as the clerk swore",
                       "as the clerk remarked", "as the clerk had testified a moment earlier"):
            with self.subTest(clause=clause):
                self.assertIs(True, get_gate_verdict(clause))
                with parser_load_failure(), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual("abstain:parser_unavailable", get_gate_verdict(clause))
        # An overt object or complement still answers False.
        # The last reaches the bound-governor check only through a public verb.
        for clause in ("as the clerk announced the verdict", "as the clerk declared the session open",
                       "as the clerk announced the verdict had come",
                       "as the reviewer learned Inez had announced just then"):
            with self.subTest(clause=clause):
                self.assertIs(False, get_gate_verdict(clause))

    def test_the_longer_report_list_is_the_fresh_policy_only(self):
        added = ("affirmed", "announced", "asserted", "boasted", "commented", "complained", "contended",
                 "declared", "explained", "hinted", "maintained", "mentioned", "proclaimed", "protested",
                 "remarked", "stated", "swore", "sworn", "testified", "testifies", "announces", "states")
        # Factive, commissive, predictive, person-object and multi-sense verbs stay off it.
        left_out = ("admitted", "acknowledged", "confessed", "disclosed", "conceded", "promised", "vowed",
                    "predicted", "warned", "told", "added", "repeated", "replied", "wrote", "whispered")
        for word in added:
            with self.subTest(added=word):
                self.assertEqual("report", pq._AUTO_FRESH_QUALIFIER_VERB.fullmatch(word).lastgroup)
                self.assertIsNone(pq._AUTO_QUALIFIER_VERB.fullmatch(word))
        for word in left_out:
            with self.subTest(left_out=word):
                self.assertIsNone(pq._AUTO_FRESH_QUALIFIER_VERB.fullmatch(word))
        # Every listed verb keeps its group.
        for word in ("claimed", "said", "denied", "confirmed", "unclear"):
            with self.subTest(kept=word):
                self.assertEqual(pq._AUTO_QUALIFIER_VERB.fullmatch(word).lastgroup,
                                 pq._AUTO_FRESH_QUALIFIER_VERB.fullmatch(word).lastgroup)
        # Saved grammars read the old list, so an archived run replays unchanged.
        self.assertEqual((False, ("the clerk announced", None, None)), pq._get_auto_predicate_qualifier_reading(
            "as the clerk announced", qualifier_policy=pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES))
        self.assertIs(False, pq._is_auto_predicate_qualifier(
            "as the clerk announced", qualifier_policy=pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES))

    def test_lead_word_asides_are_decided_without_the_parser(self):
        # Nit kept: these asides are settled by a closed-class opening before any
        # subject or verb is read, so there is no matrix verb for a parse to
        # confirm, and the subject-shape misreadings cannot reach them. A lead
        # that can also name the host's source is not among them (below).
        lead = re.compile(r"(?:according\s+to|(?:only\s+)?if|as\s+(?:soon|early|quickly)\s+as|"
                          r"while|which|after|although|because)\b")
        decided = [case for case in CLAUSES if get_fresh_reading(case["clause"])[1] is None]
        self.assertEqual(23, len(decided))
        with parser_load_failure(), contextlib.redirect_stdout(io.StringIO()):
            unavailable = {case["clause"]: get_gate_verdict(case["clause"]) for case in decided}
        for case in decided:
            with self.subTest(clause=case["clause"]):
                self.assertRegex(case["clause"], lead)
                self.assertEqual(case["label"], case["gate"])
                self.assertEqual(case["gate"], unavailable[case["clause"]])
        for clause, verdict in (("according to the woman called Harrow", True), ("or so the clerk claimed", True),
                                ("as if the clerk knew", True), ("as far as the clerk knew", True),
                                ("while the clerk suspected", False), ("as soon as the clerk suspected", False),
                                ("as quick as a hare", False), ("as for the clerk", False), ("as to the gate", False),
                                ("as against the clerk", False), ("even though the clerk claimed", False),
                                ("even if the clerk claimed", False), ("when the bell rang", False)):
            with self.subTest(clause=clause), parser_load_failure(), contextlib.redirect_stdout(io.StringIO()):
                self.assertIs(verdict, get_gate_verdict(clause))

    def test_a_lead_that_can_name_the_source_does_not_decide_alone(self):
        # #2625 round 31. "as per the report" means "according to the report",
        # and "as in", "as of", "as at", "as with" and "even (as)" can name the
        # host's source too, while "as per usual" and "as of noon" do not: the
        # lead word cannot tell them apart, so these abstain. So does "as Tom
        # as well as Harrow believed", whose second "as" opens the coordinator
        # "as well as" rather than closing an equative.
        for clause in ("as per the report", "as per Harrow", "as per the clerk's account", "as per Inez",
                       "as per usual", "as per instructions", "as in the report", "as in the old days",
                       "as of today's report", "as of noon", "as at the last count", "as with the clerk's other claims",
                       "even as the clerk suspected", "even the clerk claimed",
                       "as Tom as well as Harrow believed", "as Tom as much as Harrow suspected",
                       "as Inez as well as the porter guessed",
                       # Round 32 (L1): "as well" alone is "too", not an equative's standard.
                       "as Tom as well believed", "as he as well believed", "as Mara as much suspected"):
            with self.subTest(clause=clause):
                self.assertIsNone(get_fresh_reading(clause)[1][1])
                self.assertEqual("abstain:no_rules_verb", get_gate_verdict(clause))
                with parser_load_failure(), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual("abstain:parser_unavailable", get_gate_verdict(clause))
                # Saved grammars keep their False, so archived runs replay unchanged.
                for policy in (pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, pq.MATRIX_REPORT_AUTO_QUOTE_ROLES,
                               pq.TIMED_QUALIFIER_AUTO_QUOTE_ROLES, pq.ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES):
                    self.assertIs(False, pq._is_auto_predicate_qualifier(clause, qualifier_policy=policy))
        # A real equative and a coordinated subject read as a comment clause stay decided.
        for clause, verdict in (("as quick as a hare", False), ("as fast as ever", False),
                                ("as much as Harrow suspected", False), ("as the clerk as well as Harrow believed", True),
                                ("as Tom and Harrow believed", True)):
            with self.subTest(decided=clause):
                self.assertIs(verdict, get_gate_verdict(clause))

    def test_a_stranded_preposition_leaves_the_report_object_open(self):
        # #2625 round 31: "hinted at" with nothing after the preposition reports
        # the host; the rules read the preposition as an overt object and the
        # parse agreed on the verb, so speech was forced. Now the Step 1 model decides.
        for clause in ("as the clerk hinted at", "as the clerk hinted at just then", "as the clerk testified to",
                       "as the clerk complained of", "as the clerk argued for", "as the clerk insisted on",
                       "as the clerk boasted about", "as the clerk argued about", "as the clerk insisted upon"):
            with self.subTest(clause=clause):
                self.assertEqual("abstain:no_rules_verb", get_gate_verdict(clause))
                self.assertIs(False, pq._is_auto_predicate_qualifier(
                    clause, qualifier_policy=pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES))
        # An object after the preposition is still overt; a dating adjunct is not an object.
        for clause, verdict in (("as the clerk hinted at the cause", False), ("as the clerk argued for the plan", False),
                                ("as the clerk complained about the noise", False),
                                ("as the clerk insisted upon the rule", False),
                                ("as the clerk testified to the court", True), ("as the clerk claimed at noon", True)):
            with self.subTest(decided=clause):
                self.assertIs(verdict, get_gate_verdict(clause))

    def test_blanked_aside_space_collapse_preserves_the_parse(self):
        # F3: blanking a parenthesised aside leaves a run of spaces that causes
        # en_core_web_sm to insert a SPACE token and lose the verbal ROOT unless
        # _collapse_space normalises the gap first.
        cases = (
            "as the porter (the old one) suspected a minute earlier",
            "as the clerk (the old one) disputed yesterday",
            "as the porter (the old one) disputed just then",
        )
        for clause in cases:
            with self.subTest(clause=clause):
                self.assertIs(True, get_gate_verdict(clause))
                _, verb = get_fresh_reading(clause)
                self.assertIsNone(quote_role_parser._get_matrix_verb_spans(verb[0].rstrip()))

    def test_simple_timed_clause_abstention_rate_is_pinned(self):
        # N1: en_core_web_sm parses a bare timed clause like "the clerk suspected
        # yesterday" as a noun phrase when "as" is stripped. Keeping "as" makes the
        # fixture worse (239/27/1 vs 244/22/1), capitalising+period breaks stress
        # clauses, and retrying with "as" would weaken single-parse soundness.
        # Keep the single bare-clause parse and pin the measured 22/288 (7.6%) rate.
        # "feared" is not on the report list, so the rules name no verb and its
        # 48 clauses abstain as well (#2625 round 30: 70/288 in all).
        subjects = ("the clerk", "the porter", "the guard", "Harrow",
                    "everyone", "the old clerk", "she", "the archivist")
        verbs = ("suspected", "guessed", "claimed", "believed", "feared", "had suspected")
        tails = ("", " just then", " yesterday", " at dawn", " a minute earlier", " later")
        abstained = []
        for tail in tails:
            for subject in subjects:
                for verb in verbs:
                    clause = f"as {subject} {verb}{tail}"
                    verdict = get_gate_verdict(clause)
                    if verb == "feared":
                        self.assertEqual("abstain:no_rules_verb", verdict)
                    elif isinstance(verdict, str):
                        self.assertEqual("abstain:no_parse_verb", verdict)
                        self.assertIn(tail, (" just then", " yesterday", " at dawn", " later"))
                        abstained.append(clause)
                    else:
                        self.assertIs(True, verdict)
        self.assertEqual(22, len(abstained))

    def test_older_policies_never_consult_the_parser(self):
        with parser_load_failure(), contextlib.redirect_stdout(io.StringIO()) as out:
            for policy in (pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, pq.MATRIX_REPORT_AUTO_QUOTE_ROLES,
                           pq.TIMED_QUALIFIER_AUTO_QUOTE_ROLES, pq.ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES):
                for case in CLAUSES[:40]:
                    pq._is_auto_predicate_qualifier(case["clause"], qualifier_policy=policy)
            self.assertEqual({}, quote_role_parser._loaded)
        self.assertEqual("", out.getvalue())

    def test_a_missing_parser_abstains_on_every_gated_clause_and_is_reported_once(self):
        with parser_load_failure(), contextlib.redirect_stdout(io.StringIO()) as out:
            verdicts = [get_gate_verdict(case["clause"]) for case in CLAUSES]
            # A clause decided before any report verb is read still stands.
            self.assertTrue(pq._is_auto_predicate_qualifier("according to an unverified rumor", qualifier_policy=True))
        gated = [verdict for verdict, case in zip(verdicts, CLAUSES) if get_fresh_reading(case["clause"])[1] is not None]
        self.assertGreater(len(gated), 200)
        self.assertEqual({"abstain:parser_unavailable"}, set(gated))
        self.assertEqual(1, out.getvalue().count("parser is unavailable"))
        # The notice says exactly what is still decided without a parser.
        self.assertIn("depends on the verb of a reporting clause is left to the Step 1 model", out.getvalue())
        self.assertIn("only asides settled by their opening words", out.getvalue())


class ParseGateChunkTests(unittest.TestCase):
    def get_analysis(self, lead, policy):
        source = f"{lead}{CARD} {QUOTE} {HEARD}"
        return source, list(worker.iter_chunk_quote_analyses([source], auto_quote_roles=policy))[0]

    def test_an_abstention_leaves_the_quote_to_pass_2_and_is_recorded(self):
        source, gated = self.get_analysis(UNPARSED, True)
        start = source.index(QUOTE)
        self.assertEqual([{"start": start, "end": start + len(QUOTE) - 1, "reason": "no_parse_verb"}],
                         gated["auto_quote_abstentions"])
        self.assertEqual([(start, start + len(QUOTE) - 1, None)], gated["auto_quote_spans"])
        # report_subject_v1, the rules alone, decides the same quote.
        _, rules = self.get_analysis(UNPARSED, worker.REPORT_SUBJECT_AUTO_QUOTE_ROLES)
        self.assertNotIn("auto_quote_abstentions", rules)
        self.assertNotIn(None, [role for _, _, role in rules.get("auto_quote_spans", [])])
        # Both labels pass the segment gate only where Auto abstained.
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True)
        narrated = [{"type": "NARRATOR", "text": source}]
        self.assertTrue(worker.validate_segment_for_params(source, narrated, params, gated)["passed"])
        rules_params = LLMGenParams(segmentation="auto", auto_quote_roles=worker.REPORT_SUBJECT_AUTO_QUOTE_ROLES)
        self.assertFalse(worker.validate_segment_for_params(source, narrated, rules_params, rules)["passed"])

    def test_an_agreed_clause_keeps_the_rules_decision(self):
        _, gated = self.get_analysis(PARSED, True)
        _, rules = self.get_analysis(PARSED, worker.REPORT_SUBJECT_AUTO_QUOTE_ROLES)
        self.assertNotIn("auto_quote_abstentions", gated)
        # Only the native gate reads the marks in the later way (#2928, #3784).
        self.assertEqual({**rules, "later_quote_reading": True}, gated)

    def test_the_job_log_and_manifest_name_each_abstention(self):
        source = f"{UNPARSED}{CARD} {QUOTE} {HEARD}"
        start = source.index(QUOTE)

        def create(**kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="not json"),
                                                            finish_reason="stop")], usage=None)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "annotated_script.json")
            with contextlib.redirect_stdout(io.StringIO()) as log, self.assertRaises(RuntimeError):
                worker.run_three_pass(client, "m", source, LLMGenParams(
                    max_tokens=500, temperature=0.0, segmentation="auto"), 6000, output_path=output)
            manifest = json.loads(Path(worker.three_pass_manifest_path(output)).read_text(encoding="utf-8"))
        self.assertIn("Step 1: chunk 1: Auto left 1 quote(s) to the Step 1 model (parse gate: no_parse_verb 1)", log.getvalue())
        self.assertEqual([{"chunk": 1, "start": start, "end": start + len(QUOTE) - 1, "reason": "no_parse_verb"}],
                         manifest["telemetry"]["auto_quote_abstentions"])

    def test_naming_participle_subject_abstains_in_both_quote_styles_and_across_a_seam(self):
        # F2 production check: naming-participle subjects must leave the quote to
        # Pass 2 instead of forcing SPOKEN via a rules-only False.
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True)
        body = "Shut the east gate!"
        for report, reason in (("As the woman called Harrow suspected", "no_parse_verb"),
                               ("As the porter named Harrow guessed", "disagree")):
            lead = f"{RADIO}{report} just then, the brass radio was turned off. {CARD}"
            for quoted in (f"“{body}”", f"‘{body}’"):
                for chunks, index in (([f"{lead} {quoted} {HEARD}"], 0), ([lead, f"{quoted} {HEARD}"], 1)):
                    with self.subTest(report=report, quoted=quoted, seam=index == 1):
                        analysis = list(worker.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[index]
                        src = chunks[index]
                        voiced = (([{"type": "NARRATOR", "text": lead}] if index == 0 else [])
                                  + [{"type": "SPOKEN", "text": body}, {"type": "NARRATOR", "text": HEARD}])
                        self.assertEqual([reason], [a["reason"] for a in analysis.get("auto_quote_abstentions", [])])
                        self.assertTrue(worker.validate_segment_for_params(src, voiced, params, analysis)["passed"])
                        self.assertTrue(worker.validate_segment_for_params(
                            src, [{"type": "NARRATOR", "text": src}], params, analysis)["passed"])

    def test_round_30_subjects_and_unlisted_verbs_leave_both_labels_open(self):
        # Rounds 27-29 forced speech for every one of these: Pass 2 now decides,
        # in both quote styles and across a seam, and without a parser too.
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True)
        body = "Shut the east gate!"
        for report, reason in (("As the man found after the storm suspected", "no_rules_verb"),
                               ("As the people called the Hands believed", "disagree"),
                               ("As the clerk told us", "no_rules_verb"),
                               ("As the clerk announced", None)):
            lead = f"{RADIO}{report} just then, the brass radio was turned off. {CARD}"
            for quoted in (f"“{body}”", f"‘{body}’"):
                for chunks, index in (([f"{lead} {quoted} {HEARD}"], 0), ([lead, f"{quoted} {HEARD}"], 1)):
                    for missing in (False, True):
                        with self.subTest(report=report, quoted=quoted, seam=index == 1, missing=missing):
                            with contextlib.ExitStack() as stack:
                                if missing:
                                    stack.enter_context(parser_load_failure())
                                    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                                analysis = list(worker.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[index]
                            src = chunks[index]
                            voiced = (([{"type": "NARRATOR", "text": lead}] if index == 0 else [])
                                      + [{"type": "SPOKEN", "text": body}, {"type": "NARRATOR", "text": HEARD}])
                            expected = "parser_unavailable" if missing else reason
                            self.assertEqual([expected] if expected else [],
                                             [a["reason"] for a in analysis.get("auto_quote_abstentions", [])])
                            self.assertTrue(worker.validate_segment_for_params(src, voiced, params, analysis)["passed"])
                            self.assertTrue(worker.validate_segment_for_params(
                                src, [{"type": "NARRATOR", "text": src}], params, analysis)["passed"])


    def get_labels(self, lead, *, missing=False, lead_rows=None):
        """Which voicings pass the segment gate, per quote style and with a seam before the quote."""
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True)
        body = "Shut the east gate!"
        for quoted in (f"“{body}”", f"‘{body}’"):
            for chunks, index in (([f"{lead} {quoted} {HEARD}"], 0), ([lead, f"{quoted} {HEARD}"], 1)):
                with contextlib.ExitStack() as stack:
                    if missing:
                        stack.enter_context(parser_load_failure())
                        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    analysis = list(worker.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[index]
                src = chunks[index]
                prefix = (lead_rows or [{"type": "NARRATOR", "text": lead}]) if index == 0 else []
                voiced = prefix + [{"type": "SPOKEN", "text": body}, {"type": "NARRATOR", "text": HEARD}]
                narrated = (prefix + [{"type": "NARRATOR", "text": f"{quoted} {HEARD}"}]
                            if lead_rows else [{"type": "NARRATOR", "text": src}])
                labels = {label for label, segments in (("speech", voiced), ("narration", narrated))
                          if worker.validate_segment_for_params(src, segments, params, analysis)["passed"]}
                yield (quoted[0], index), labels, [a["reason"] for a in analysis.get("auto_quote_abstentions", [])]

    def test_round_31_leads_leave_both_labels_open(self):
        # Every one forced speech in round 30 (#2625 round 31 F1, F2, F3 and the
        # stranded preposition), in both quote styles, across a seam, and with
        # no parser.
        for report in ("As Mara figures just then, the brass radio was turned off.",
                       "As the clerk posits just then, the brass radio was turned off.",
                       "The brass radio (the clerk figures) was turned off just then.",
                       "The brass radio (Inez bet) was turned off just then.",
                       "As far as the clerk figures just then, the brass radio was turned off.",
                       "As per the report just then, the brass radio was turned off.",
                       "As per Inez, the brass radio was turned off just then.",
                       "As in the report, the brass radio was turned off just then.",
                       "As Tom as well as Harrow believed just then, the brass radio was turned off.",
                       "As Tom as well believed just then, the brass radio was turned off.",
                       "As the clerk hinted at just then, the brass radio was turned off.",
                       # A fronted comment clause with no lead reached only a word list.
                       "Mara figures just then, the brass radio was turned off.",
                       "So the clerk wagers just then, the brass radio was turned off."):
            for missing in (False, True):
                for where, labels, reasons in self.get_labels(f"{RADIO}{report} {CARD}", missing=missing):
                    with self.subTest(report=report, where=where, missing=missing):
                        self.assertEqual({"speech", "narration"}, labels)
                        self.assertEqual(["parser_unavailable" if missing else "no_rules_verb"], reasons)
        # A verbless parenthetical or fronted adverbial now costs its decision too; the Step 1 model decides.
        # So does a fronted clause whose verb is off the list ("nodded", "stood up"): telling it
        # from "Mara figures just then" would take a word list or a part of speech, and the
        # owner's rule allows neither. Each was a correct speech decision in round 30.
        for report in ("The brass radio (the old one) was turned off just then.",
                       "Yesterday, the brass radio was turned off.",
                       "Meanwhile, the brass radio was turned off.",
                       "The clerk nodded just then, the brass radio was turned off.",
                       "The clerk stood up, the brass radio was turned off.",
                       "The clerk arrived just then, the brass radio was turned off."):
            for where, labels, reasons in self.get_labels(f"{RADIO}{report} {CARD}"):
                with self.subTest(verbless=report, where=where):
                    self.assertEqual(({"speech", "narration"}, ["no_rules_verb"]), (labels, reasons))
        # Saved grammars never ask the gate, so their archived answer stands.
        source = f"{RADIO}Mara figures just then, the brass radio was turned off. {CARD} {QUOTE} {HEARD}"
        saved = list(worker.iter_chunk_quote_analyses([source], auto_quote_roles=worker.REPORT_SUBJECT_AUTO_QUOTE_ROLES))[0]
        self.assertNotIn("auto_quote_abstentions", saved)
        self.assertNotIn(None, [role for _, _, role in saved.get("auto_quote_spans", [])])
        # A listed verb the word list misses: the fresh policy's gate agrees on
        # "surmised" and leaves the host unasserted; saved grammars still force speech.
        lead = f"{RADIO}The clerk surmised just then, the brass radio was turned off. {CARD}"
        for where, labels, reasons in self.get_labels(lead):
            with self.subTest(fronted=where):
                self.assertEqual(({"speech", "narration"}, []), (labels, reasons))
        source = f"{lead} {QUOTE} {HEARD}"
        saved = list(worker.iter_chunk_quote_analyses([source], auto_quote_roles=worker.REPORT_SUBJECT_AUTO_QUOTE_ROLES))[0]
        self.assertNotIn(None, [role for _, _, role in saved.get("auto_quote_spans", [])])

    def test_a_qualifier_never_forces_speech_in_the_emission_frame(self):
        # #2625 round 32. Where the device's own emission follows, a qualifier
        # read as True would mark it unasserted and force speech. A temporal
        # ("as the sun appeared") or manner ("as if in reply") reading asserts
        # it, and neither the rules nor the parse can tell, so the fresh policy
        # abstains on every path: bracketed, dashed or comma aside, fronted
        # span, and lead word, with or without the parser.
        frame = "EMISSION_FRAME_QUALIFIER"
        self.assertEqual("emission_frame_qualifier", getattr(pq, frame))
        for lead, missing_reason in (
                ("The brass radio (as the crowd protested) played a warning.", "parser_unavailable"),
                ("The brass radio (as the men swore) played a warning.", "parser_unavailable"),
                ("The brass radio (as the crowd complained) played a warning just then.", "parser_unavailable"),
                ("The brass radio [as the sun appeared] played a warning.", "parser_unavailable"),
                ("The old loudspeaker — as the dockers protested — announced a delay.", "parser_unavailable"),
                ("As the sun appeared, the brass radio played a warning.", "parser_unavailable"),
                ("As a ship appeared, the brass radio was still playing.", "parser_unavailable"),
                ("As the men argued, the brass radio played a warning.", "parser_unavailable"),
                ("As the guards reported to the desk, the brass radio played a warning.", "parser_unavailable"),
                # Comment clauses: speech was right here, and is the cost of the rule.
                ("As the clerk claimed just then, the brass radio played a warning.", "parser_unavailable"),
                ("The brass radio (as the clerk explained) played a warning.", "parser_unavailable"),
                # Lead words decide without a parse, so the frame itself abstains.
                ("As if in answer to what the clerk claimed, the brass radio played a warning.", frame),
                ("As though the clerk had claimed it, the brass radio played a warning.", frame),
                ("The brass radio (as if in reply) played a warning.", frame),
                ("The brass radio (according to the clerk) played a warning.", frame),
                # A comma aside hid the emission itself, in every round so far.
                ("The brass radio, as the sun rose, played a warning.", frame),
                ("The brass radio, old and dented, played a warning.", frame),
                ("The old loudspeaker, without warning, announced a delay.", frame)):
            for missing in (False, True):
                expected = pq.EMISSION_FRAME_QUALIFIER if not missing or missing_reason == frame else missing_reason
                for where, labels, reasons in self.get_labels(f"{lead} {CARD}", missing=missing):
                    with self.subTest(lead=lead, where=where, missing=missing):
                        self.assertEqual(({"speech", "narration"}, [expected]), (labels, reasons))
        # Saved grammars keep forcing speech on the leads they always forced, so archives replay.
        for lead in ("As the sun appeared, the brass radio played a warning.",
                     "The brass radio (as if in reply) played a warning.",
                     "The brass radio, old and dented, played a warning."):
            source = f"{lead} {CARD} {QUOTE} {HEARD}"
            narrated = [{"type": "NARRATOR", "text": source}]
            for policy in (pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, pq.MATRIX_REPORT_AUTO_QUOTE_ROLES,
                           pq.TIMED_QUALIFIER_AUTO_QUOTE_ROLES):
                saved = list(worker.iter_chunk_quote_analyses([source], auto_quote_roles=policy))[0]
                params = LLMGenParams(segmentation="auto", auto_quote_roles=policy)
                with self.subTest(saved=lead, policy=policy):
                    self.assertNotIn("auto_quote_abstentions", saved)
                    self.assertFalse(worker.validate_segment_for_params(source, narrated, params, saved)["passed"])
        # Paired controls: nothing marks these emissions unasserted, so nothing is recorded.
        for lead, reasons_expected in (("As the sun rose, the brass radio played a warning.", []),
                                       ("When the sun appeared, the brass radio played a warning.", []),
                                       ("As if on cue, the brass radio played a warning.", []),
                                       ("The brass radio played a warning, as the sun rose.", []),
                                       ("The brass radio (as the sun rose) played a warning.", ["no_rules_verb"])):
            for where, labels, reasons in self.get_labels(f"{lead} {CARD}"):
                with self.subTest(control=lead, where=where):
                    self.assertEqual(({"speech", "narration"}, reasons_expected), (labels, reasons))
        # In the silence frame a True reading only widens, so it is still decided there,
        # fronted or bracketed, and nothing is recorded.
        for report in ("As the crowd protested", "As the man swore"):
            self.assertIs(True, get_gate_verdict(report.lower()))
            for where, labels, reasons in self.get_labels(f"{RADIO}{report} just then, the brass radio was turned off. {CARD}"):
                with self.subTest(off=report, where=where):
                    self.assertEqual(({"speech", "narration"}, []), (labels, reasons))
        for lead in (f"{RADIO}The brass radio (as the clerk claimed) was turned off. {CARD}",
                     f"{RADIO}The brass radio was turned (as the crowd protested) off. {CARD}"):
            for where, labels, reasons in self.get_labels(lead):
                with self.subTest(bracketed_off=lead, where=where):
                    self.assertEqual(({"speech", "narration"}, []), (labels, reasons))
        # Silence with no qualifier still clears the earlier emission: speech stays decided.
        for where, labels, reasons in self.get_labels(f"{RADIO}When the sun rose, the brass radio was turned off. {CARD}"):
            with self.subTest(cleared=where):
                self.assertEqual(({"speech"}, []), (labels, reasons))

    def test_a_condition_or_hedge_never_forces_speech_in_the_emission_frame(self):
        # #2625 round 33. The attached-condition test matched the "if" of "as if"
        # and "even if", a "whether ... or" adjunct and a trailing hedge, dropped
        # the emission and forced speech. The comma rule saw one comma segment
        # only. Every such path now abstains in the fresh policy, parser or not:
        # none of these words denies the emission.
        frame = pq.EMISSION_FRAME_QUALIFIER
        leads = (
            # M1: no comma after the lead word.
            "As if on cue the brass radio played a warning.",
            "Almost as if on cue the brass radio played a warning.",
            "Just then, as if on cue the brass radio played a warning.",
            "As if on cue the loudspeaker announced a warning.",
            "The brass radio played a warning as if on cue.",
            "The brass radio played a warning as if nobody were listening.",
            "The brass radio played a warning even if nobody listened.",
            "Even if nobody listened the brass radio played a warning.",
            "Whether by chance or design the brass radio played a warning.",
            "The brass radio was still playing as if nothing had happened.",
            # L1: a trailing hedge, with or without its comma.
            "The brass radio played a warning, if the log is right.",
            "The brass radio played a warning if the log is right.",
            "The brass radio played a warning, unless the log lies.",
            "The brass radio played a warning, only if the ledger is right.",
            # A real condition or inversion shares the words. Speech was right here,
            # and is the cost of the rule.
            "If the brass radio played a warning, nobody noticed.",
            "Had the brass radio played a warning, nobody would have noticed.",
            "The brass radio played a warning only if the gate was open.",
            # L2: any comma material between the device and its verb.
            "The brass radio, old, dented and rusty, played a warning.",
            "The brass radio, as the clerk said, as if in reply, played a warning.",
            "The brass radio, as the sun appeared, and as the men argued, played a warning.",
            "The old loudspeaker, rusty, dented, half broken, announced a delay.",
            # The same rule reaches a device that is not the subject: a lost decision.
            "Beside the radio, the clerk, tired, played a game.",
            # Nit N2: the comma rule reads the whole narration, not its opening.
            "The clerk walked slowly along the quiet corridor past the doors. The brass radio, as if in reply, "
            "played a warning.")
        for lead in leads:
            for missing in (False, True):
                for where, labels, reasons in self.get_labels(f"{lead} {CARD}", missing=missing):
                    with self.subTest(lead=lead, where=where, missing=missing):
                        self.assertEqual(({"speech", "narration"}, [frame]), (labels, reasons))
        # A qualifier's own date ("as the clerk said yesterday") made the emission
        # past, and today's confirmation then dropped it. The gate reads the segment
        # that carries the date; a verb path needs the parser.
        for lead, missing_reason in (
                ("The brass radio played a warning, as the clerk said yesterday.", "parser_unavailable"),
                ("The brass radio played a warning, the clerk claimed yesterday.", "parser_unavailable"),
                ("The brass radio played a warning, according to yesterday's log.", frame),
                ("The brass radio played a warning according to yesterday's log.", frame),
                ("The brass radio played a warning, or so the log said last night.", frame),
                ("As if it were yesterday, the brass radio played a warning.", frame),
                # A dated adverbial the rules name no verb for: a lost decision.
                ("Yesterday morning, the brass radio played a warning.", "parser_unavailable")):
            for missing in (False, True):
                expected = missing_reason if missing else frame
                if lead.startswith("Yesterday morning") and not missing:
                    expected = "no_rules_verb"
                for where, labels, reasons in self.get_labels(f"{lead} {CARD}", missing=missing):
                    with self.subTest(dated=lead, where=where, missing=missing):
                        self.assertEqual(({"speech", "narration"}, [expected]), (labels, reasons))
        # The emission's own date still makes it past, so speech stays decided.
        for lead in ("Yesterday, the brass radio played a warning.",
                     "The brass radio played a warning yesterday.",
                     "When the sun rose yesterday, the brass radio played a warning.",
                     "The brass radio played a warning last night, as the clerk said.",
                     "The brass radio played a warning before the clerk arrived yesterday."):
            for missing in (False, True):
                for where, labels, reasons in self.get_labels(f"{lead} {CARD}", missing=missing):
                    with self.subTest(own_date=lead, where=where, missing=missing):
                        self.assertEqual(({"speech"}, []), (labels, reasons))
        # Nit N1: the bracketed qualifier inside the emission is the second aside.
        for lead in ("The brass radio (as the clerk claimed) was muted, the old radio (as the crowd protested) "
                     "played a warning.",
                     "The old radio (as the crowd protested) played a warning, the brass radio (as the clerk "
                     "claimed) was muted."):
            for where, labels, reasons in self.get_labels(f"{lead} {CARD}"):
                with self.subTest(two_asides=lead, where=where):
                    self.assertEqual(({"speech", "narration"}, [frame]), (labels, reasons))
        # Paired controls. A comma twin asserts the emission and records nothing; a
        # negated emission is denied, not qualified, so speech stays decided.
        for lead, expected in (("As if on cue, the brass radio played a warning.", ({"speech", "narration"}, [])),
                               ("The brass radio played a warning, even if nobody listened.",
                                ({"speech", "narration"}, [])),
                               ("Whether by chance or design, the brass radio played a warning.",
                                ({"speech", "narration"}, [])),
                               ("The brass radio played a warning as though on cue.", ({"speech", "narration"}, [])),
                               ("The brass radio played a warning, as the sun rose.", ({"speech", "narration"}, [])),
                               ("No radio played a warning.", ({"speech"}, [])),
                               ("Neither the clerk nor the radio played a warning.", ({"speech"}, [])),
                               ("Beside the radio, the clerk waited.", ({"speech"}, []))):
            for missing in (False, True):
                for where, labels, reasons in self.get_labels(f"{lead} {CARD}", missing=missing):
                    with self.subTest(control=lead, where=where, missing=missing):
                        self.assertEqual(expected, (labels, reasons))
        # Saved grammars keep forcing speech on the leads they always forced, so archives replay.
        for lead in ("As if on cue the brass radio played a warning.",
                     "The brass radio played a warning, if the log is right.",
                     "If the brass radio played a warning, nobody noticed.",
                     "The brass radio, old, dented and rusty, played a warning.",
                     "The brass radio played a warning, according to yesterday's log."):
            source = f"{lead} {CARD} {QUOTE} {HEARD}"
            narrated = [{"type": "NARRATOR", "text": source}]
            for policy in (pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, pq.MATRIX_REPORT_AUTO_QUOTE_ROLES,
                           pq.TIMED_QUALIFIER_AUTO_QUOTE_ROLES):
                saved = list(worker.iter_chunk_quote_analyses([source], auto_quote_roles=policy))[0]
                params = LLMGenParams(segmentation="auto", auto_quote_roles=policy)
                with self.subTest(saved=lead, policy=policy):
                    self.assertNotIn("auto_quote_abstentions", saved)
                    self.assertFalse(worker.validate_segment_for_params(source, narrated, params, saved)["passed"])

    def test_dash_asides_abbreviations_and_past_day_tails_never_force_speech(self):
        # #2625 round 34: close the remaining emission-frame paths in the fresh
        # policy: ASCII "--" and spaced en-dash asides (L1), abbreviations inside
        # asides and clauses via qwen_align.split_sentences (L2), and every
        # _AUTO_PAST_DAY phrase in qualifier tails (L3), plus nits N1-N3.
        frame = pq.EMISSION_FRAME_QUALIFIER
        # L1 + L2 + L3 rows that abstain with emission_frame_qualifier or no_rules_verb.
        for lead, expected_with_parser, expected_missing in (
                # L1: -- and spaced en-dash asides between device and verb.
                ("The brass radio--as if in reply--played a warning.", frame, frame),
                ("The brass radio -- as if in reply -- played a warning.", frame, frame),
                ("The brass radio – as if in reply – played a warning.", frame, frame),
                ("The brass radio--as the clerk said--played a warning.", frame, "parser_unavailable"),
                ("The loudspeaker--as if on cue--announced a warning.", frame, frame),
                ("The brass radio--old and dented--played a warning.", "no_rules_verb", "parser_unavailable"),
                ("The brass radio – old and dented – played a warning.", "no_rules_verb", "parser_unavailable"),
                ("The brass radio --old and dented-- played a warning.", "no_rules_verb", "parser_unavailable"),
                ("The brass radio--well-known and old--played a warning.", "no_rules_verb", "parser_unavailable"),
                ("The brass radio – in 1914–1918 – played a warning.", "no_rules_verb", "parser_unavailable"),
                ("The old loudspeaker – as the clerk said – announced a delay.", frame, "parser_unavailable"),
                # Audit catch: abbreviations inside em-, double-hyphen and en-dash asides.
                ("The brass radio — as Mrs. Hale had said — played a warning.", frame, "parser_unavailable"),
                ("The brass radio--as Mrs. Hale had said--played a warning.", frame, "parser_unavailable"),
                ("The brass radio – as Dr. Hale claimed – played a warning.", frame, "parser_unavailable"),
                # L2: abbreviations inside comma asides and comma relatives.
                ("The brass radio, as Mrs. Hale had said, played a warning.", frame, frame),
                ("The brass radio, as Mr. Brown said, played a warning.", frame, frame),
                ("The loudspeaker, as Dr. Hale claimed, announced a warning.", frame, frame),
                ("The brass radio, old and dented, as Dr. Hale said, played a warning.", frame, frame),
                ("The brass radio, which Mr. Brown owned, played a warning.", frame, frame),
                ("The brass radio, as Ms. Vance claimed, played a warning.", frame, frame),
                ("The brass radio, as Prof. Hale said, played a warning.", frame, frame),
                ("The brass radio, near St. Jude, played a warning.", frame, frame),
                ("The brass radio, as J. Hale had said, played a warning.", frame, frame),
                ("The brass radio, as Mr. Hale Jr. claimed, played a warning.", frame, frame),
                ("The brass radio, at 5 p.m., played a warning.", frame, frame),
                # L2: clause boundary splitter keeps abbreviations whole in fronted/trailing clauses.
                ("As Mrs. Hale had said, the brass radio played a warning.", frame, "parser_unavailable"),
                ("The brass radio played a warning, as Mrs. Hale had said yesterday.", frame, "parser_unavailable"),
                ("The brass radio played a warning, as Mrs. Hale had said the day before.",
                 frame, "parser_unavailable"),
                # L3: every _AUTO_PAST_DAY phrase is allowed in fresh qualifier tails (Rule 15).
                ("The brass radio played a warning, as the clerk had said the day before.",
                 frame, "parser_unavailable"),
                ("The brass radio played a warning as the clerk had said the day before.",
                 frame, "parser_unavailable"),
                ("The brass radio played a warning, as the clerk said the previous day.",
                 frame, "parser_unavailable"),
                ("The brass radio played a warning, as the clerk said the prior evening.",
                 frame, "parser_unavailable"),
                ("The brass radio played a warning, as the clerk said the prior week.",
                 frame, "parser_unavailable"),
                ("The brass radio played a warning, as the clerk claimed the prior day.",
                 frame, "parser_unavailable"),
                ("The brass radio played a warning, as the clerk said the prior night.",
                 frame, "parser_unavailable"),
                ("As the porter had claimed the prior morning, the loudspeaker announced a delay.",
                 frame, "parser_unavailable"),
                ("As the clerk had said the day before, the brass radio played a warning.",
                 frame, "parser_unavailable"),
                ("As the clerk said the previous day, the brass radio played a warning.",
                 frame, "parser_unavailable"),
                ("The brass radio played a warning, the clerk had said the day before.",
                 frame, "parser_unavailable"),
                ("The loudspeaker announced a warning, as the porter had said the day before.",
                 frame, "parser_unavailable"),
                ("The brass radio--as the clerk had said the day before--played a warning.",
                 frame, "parser_unavailable"),
                # Nit N1 (kills lead_opener_only): no-comma trailing "as <report> <date>".
                ("The brass radio played a warning as the clerk said yesterday.", frame, "parser_unavailable"),
                ("The brass radio played a warning as the clerk had claimed last night.", frame, "parser_unavailable"),
                # Nit N2 (kills cond_negative_first): condition abstains before negative-device check.
                ("Neither the clerk nor the radio played a warning, if the log is right.", frame, frame),
                ("Not a single radio played a warning, unless the log lies.", frame, frame),
                # Nit N3 (kills src_to_dating): blanked comma-relative in dating differs from original source.
                ("Yesterday, which the clerk claimed, the brass radio played a warning.",
                 "no_parse_verb", "parser_unavailable")):
            for missing in (False, True):
                expected = expected_missing if missing else expected_with_parser
                for where, labels, reasons in self.get_labels(f"{lead} {CARD}", missing=missing):
                    with self.subTest(lead=lead, where=where, missing=missing):
                        self.assertEqual(({"speech", "narration"}, [expected]), (labels, reasons))
        # Rule 15 check: every _AUTO_PAST_DAY spelling qualifies in the fresh tail.
        for phrase in ("yesterday", "last night", "last evening", "last week", "the day before",
                       "the previous day", "the previous night", "the previous evening",
                       "the previous morning", "the previous week",
                       "the prior day", "the prior night", "the prior evening",
                       "the prior morning", "the prior week"):
            clause = f"as the clerk had said {phrase}"
            with self.subTest(past_day=phrase):
                self.assertIsNotNone(pq._AUTO_PAST_DAY.fullmatch(phrase))
                self.assertIs(True, get_gate_verdict(clause))
        # Negative controls that must still decide speech (no spurious aside or split).
        for lead in (
                f"{RADIO}The brass radio was muted in the well-known and well-worn hall today.",
                f"{RADIO}The brass radio was muted from 1914–1918 to 1920–1925.",
                f"{RADIO}The brass radio, which Mr. Brown owned, was muted today.",
                f"{RADIO}Although Mrs. Hale doubted it, the brass radio was muted today.",
                "The clerk stopped--he waited a moment--before the attendants came.",
                "The clerk walked past the radio, as Mrs. Hale said. The attendant, tired, waited.",
                "The clerk said no. The attendant waited.",
                "The clerk stood near the radio, no. The attendant, tired, played a game.",
                "The day before, the brass radio played a warning.",
                "The previous day, the brass radio played a warning.",
                "The prior evening, the brass radio played a warning.",
                "The brass radio played a warning the day before.",
                "The brass radio played a warning the previous day, as the clerk said.",
                "No radio played a warning, if the log is right."):
            for missing in (False, True):
                for where, labels, reasons in self.get_labels(f"{lead} {CARD}", missing=missing):
                    with self.subTest(decided=lead, where=where, missing=missing):
                        self.assertEqual(({"speech"}, []), (labels, reasons))
        # Overt object before a past-day phrase still rejects the qualifier reading with the parser.
        for where, labels, reasons in self.get_labels(
                f"The brass radio played a warning, as the clerk said the code the day before. {CARD}"):
            with self.subTest(overt_object=where):
                self.assertEqual(({"speech"}, []), (labels, reasons))
        # Standalone negative controls outside any device frame: real "--" breaks and dotted titles.
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True)
        for src, voiced in (
                ("Mr. Hale said, “Shut the east gate!”",
                 [{"type": "NARRATOR", "text": "Mr. Hale said,"}, {"type": "SPOKEN", "text": "Shut the east gate!"}]),
                ("Mrs. Hale replied, “Shut the east gate!”",
                 [{"type": "NARRATOR", "text": "Mrs. Hale replied,"},
                  {"type": "SPOKEN", "text": "Shut the east gate!"}]),
                ("“Wait--don’t go!” Mara shouted.",
                 [{"type": "SPOKEN", "text": "Wait--don’t go!"}, {"type": "NARRATOR", "text": "Mara shouted."}]),
                ("“Wait--” Mara said, “--don’t go!”",
                 [{"type": "SPOKEN", "text": "Wait--"}, {"type": "NARRATOR", "text": "Mara said,"},
                  {"type": "SPOKEN", "text": "--don’t go!"}]),
                ("“Wait – don’t go!” Mara shouted.",
                 [{"type": "SPOKEN", "text": "Wait – don’t go!"}, {"type": "NARRATOR", "text": "Mara shouted."}])):
            for missing in (False, True):
                with self.subTest(standalone=src, missing=missing), contextlib.ExitStack() as stack:
                    if missing:
                        stack.enter_context(parser_load_failure())
                        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    analysis = list(worker.iter_chunk_quote_analyses([src], auto_quote_roles=True))[0]
                    self.assertEqual([], analysis.get("auto_quote_abstentions", []))
                    self.assertTrue(worker.validate_segment_for_params(src, voiced, params, analysis)["passed"])
                    self.assertFalse(worker.validate_segment_for_params(
                        src, [{"type": "NARRATOR", "text": src}], params, analysis)["passed"])
        # Saved grammars keep forcing speech on the new round-34 leads, so archives replay byte-identically.
        for lead in ("The brass radio--as if in reply--played a warning.",
                     "The brass radio--old and dented--played a warning.",
                     "The brass radio – old and dented – played a warning.",
                     "The brass radio, as Mrs. Hale had said, played a warning.",
                     "The brass radio played a warning, as the clerk had said the day before.",
                     "As the clerk had said the day before, the brass radio played a warning.",
                     "The brass radio played a warning, as the clerk said the previous day.",
                     "The brass radio played a warning, as the clerk said the prior evening."):
            source = f"{lead} {CARD} {QUOTE} {HEARD}"
            narrated = [{"type": "NARRATOR", "text": source}]
            for policy in (pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, pq.MATRIX_REPORT_AUTO_QUOTE_ROLES,
                           pq.TIMED_QUALIFIER_AUTO_QUOTE_ROLES):
                saved = list(worker.iter_chunk_quote_analyses([source], auto_quote_roles=policy))[0]
                saved_params = LLMGenParams(segmentation="auto", auto_quote_roles=policy)
                with self.subTest(saved=lead, policy=policy):
                    self.assertNotIn("auto_quote_abstentions", saved)
                    self.assertFalse(worker.validate_segment_for_params(source, narrated, saved_params, saved)["passed"])
        # Saved grammars keep their old tail and unmasked-dot rules on clauses where they used to decide False.
        for policy in (pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, pq.MATRIX_REPORT_AUTO_QUOTE_ROLES,
                       pq.TIMED_QUALIFIER_AUTO_QUOTE_ROLES):
            with self.subTest(saved_tail=policy):
                self.assertIs(False, pq._is_auto_predicate_qualifier(
                    "as the clerk had said the day before", qualifier_policy=policy))
                self.assertIs(False, pq._is_auto_predicate_qualifier(
                    "as the clerk said the prior evening", qualifier_policy=policy))
            source = f"{RADIO}The brass radio, which Mr. Brown owned, was muted today. {CARD} {QUOTE} {HEARD}"
            saved = list(worker.iter_chunk_quote_analyses([source], auto_quote_roles=policy))[0]
            saved_params = LLMGenParams(segmentation="auto", auto_quote_roles=policy)
            with self.subTest(saved_dot=policy):
                self.assertTrue(worker.validate_segment_for_params(
                    source, [{"type": "NARRATOR", "text": source}], saved_params, saved)["passed"])

    def assert_leads(self, rows, expected_labels, missing_labels=None):
        """Each row is (lead, reasons with the parser, reasons without it), checked in every variant."""
        for lead, with_parser, missing_reasons in rows:
            for missing in (False, True):
                expected = missing_reasons if missing else with_parser
                label_set = (missing_labels or expected_labels) if missing else expected_labels
                for where, labels, reasons in self.get_labels(f"{lead} {CARD}", missing=missing):
                    with self.subTest(lead=lead, where=where, missing=missing):
                        self.assertEqual((label_set, expected), (labels, reasons))

    def test_a_date_never_crosses_a_sentence_end_after_an_abbreviation(self):
        # #2625 round 35 M1: the TTS splitter keeps "5 p.m. Somewhere" together,
        # so masking every period it keeps merged two sentences and the first
        # one's date made the radio's emission past. The Step 1 model decides these, and
        # no reason is recorded: the date is in another sentence (N3).
        both = {"speech", "narration"}
        rows = [(lead, [], []) for lead in (
            "The ferry, yesterday, left at 5 p.m. Somewhere a radio played a warning.",
            "Yesterday, the ferry left at 5 p.m. Somewhere a radio played a warning.",
            "Last night, we packed rope, lamps, etc. Somewhere a radio played a warning.",
            "The day before, Hale had visited Brown Inc. Somewhere a radio played a warning.",
            "Somewhere a radio played a warning at 5 p.m. Mara, yesterday, had warned us.",
            "Somewhere a radio played a warning at 5 p.m. Mara had warned us yesterday.",
            "The clerk said yesterday that the ferry left at 5 p.m. Somewhere a radio played a warning.",
            "Yesterday he said no. Somewhere a radio played a warning.",
            # Fresh members: other abbreviations that can end a sentence.
            "Yesterday, the clerk wrote to Brown and Co. Somewhere a radio played a warning.",
            "Yesterday the order went to Smith Ltd. Upstairs a radio played a warning.",
            "The clerk came yesterday at 9 a.m. Faintly a radio played a warning.",
            "The day before, the clerk visited Hale Jr. Somewhere a radio played a warning.",
            "Last night, the clerk walked down Main St. Somewhere a radio played a warning.",
            "Yesterday the clerk moved to the U.S. Somewhere a radio played a warning.",
            "Last week the clerk chose plan B. Somewhere a radio played a warning.",
            "Somewhere a radio played a warning at 5 p.m. Yesterday Mara had warned us.",
            # A comma relative cannot close in the next sentence.
            "Yesterday we thanked Hale, who left at 5 p.m. Somewhere a radio played a warning, and the hall fell silent.",
            "Yesterday we thanked Hale, who lives on Main St. Somewhere a radio played a warning, and the hall fell silent.",
            "Yesterday we thanked Hale, who lives on Main St. Somewhere the loudspeaker announced a delay, and all was still.",
            # N3: this used to abstain as no_rules_verb on the other sentence's date.
            "We had arrived yesterday at 6 p.m. Down the hall a radio played a warning.",
            # A period followed at once by a letter is not an abbreviation.
            "The ferry left yesterday.Somewhere a radio played a warning.",
            # The same rows without an abbreviation period.
            "The ferry, yesterday, left at 5 pm. Somewhere a radio played a warning.",
            "Last night, we packed rope, lamps, and so on. Somewhere a radio played a warning.",
            "Somewhere a radio played a warning at 5 pm. Mara had warned us yesterday.",
            "Yesterday he said nothing. Somewhere a radio played a warning.",
            "Last night, the clerk walked down Main Street. Somewhere a radio played a warning.",
            "We had arrived yesterday at 6 pm. Down the hall a radio played a warning.")]
        self.assert_leads(rows, both)
        # The emission's own sentence still carries its date, so these decide speech.
        self.assert_leads([(lead, [], []) for lead in (
            "We left at 5 p.m. Yesterday the brass radio played a warning.",
            "The brass radio played a warning at 5 p.m. yesterday.",
            "The day before, Mr. Hale's brass radio played a warning.",
            "We packed rope, lamps, etc. The day before, the brass radio played a warning.",
            "Although it rang at 5 p.m. Yesterday, the brass radio played a warning.",
            f"{RADIO}The brass radio, which Mr. Brown said was broken, was muted today.",
            # A relative names no device after its abbreviation, so it stays one aside.
            f"{RADIO}The brass radio, which Capt. Hale owned, was muted today.",
            f"{RADIO}The brass radio, which St. John owned, was muted today.",
            f"{RADIO}The brass radio, which J. Hale owned, was muted today.",
            f"{RADIO}The brass radio, which Prof. Hale owned, was muted today, and the loudspeaker was silent.",
            f"{RADIO}The brass radio, which Dr. Hale doubted, was muted today.",
            f"{RADIO}The brass radio, which Mr. Brown muted yesterday, was silent today.",
            # A title inside a fronted adjunct relative keeps the relative whole, like its no-dot twin.
            f"{RADIO}During the hearing which Mr. Brown said the radio announced, no radio was audible today.",
            f"{RADIO}During the hearing which Mr Brown said the radio announced, no radio was audible today.")],
            {"speech"})
        # The condition before such a relative keeps its title: "If Mr. Hale" is one lead, as "If Mr Hale" is.
        self.assert_leads([(lead, [], []) for lead in (
            f"{RADIO}If Mr. Hale is right, during the hearing which the radio announced, the brass radio was muted today.",
            f"{RADIO}If Mr Hale is right, during the hearing which the radio announced, the brass radio was muted today.",
            f"{RADIO}Unless Mr. Hale lied, during the hearing which the radio announced, the brass radio was muted today.",
            # A title and a lowercase word keep the trailing clause whole; its date stays in the clause.
            "The brass radio played a warning, as Mr. and Mrs. Hale had said yesterday.")],
            {"speech", "narration"})
        # Round 34's recoveries stay: a title, an initial or a lowercase word
        # after the period keeps one sentence ("Mr. Somers" is not a starter).
        frame = pq.EMISSION_FRAME_QUALIFIER
        self.assert_leads([
            ("As Mr. Somers had said yesterday, the brass radio played a warning.", [frame], ["parser_unavailable"]),
            ("The brass radio played a warning, as Mr. Somers had said yesterday.", [frame], ["parser_unavailable"]),
            ("As St. John had said yesterday, the brass radio played a warning.", [frame], ["parser_unavailable"]),
            ("As J. Hale had said the day before, the brass radio played a warning.", [frame], ["parser_unavailable"]),
            ("As Hale Jr. had said yesterday, the brass radio played a warning.", [frame], ["parser_unavailable"]),
            ("The brass radio played a warning, as the U.S. clerk had said yesterday.", [frame], ["parser_unavailable"]),
            ("The brass radio, as St. John said, played a warning.", [frame], [frame]),
            ("The brass radio, as the U.S. clerk said, played a warning.", [frame], [frame]),
            ("The brass radio, as Mr. and Mrs. Hale said, played a warning.", [frame], [frame]),
            ("The brass radio – as St. John said – played a warning.", [frame], ["parser_unavailable"]),
            ("The brass radio–as J. Hale had said–played a warning.", [frame], ["parser_unavailable"])], both)
        # The mask itself: only a period that cannot end a sentence is hidden from the clause splitter.
        for text, kept in (("left at 5 p.m. Somewhere a radio", [13]),
                           ("left at 5 p.m.” Somewhere a radio", [13]),
                           ("moved to the U.S. Somewhere", [16]),
                           ("visited Hale Jr. Somewhere", [15]),
                           ("left yesterday.Somewhere", [14]),
                           ("As Mr. Somers had said", []),
                           ("as the U.S. clerk said", []),
                           ("as Hale Jr. had said", []),
                           ("the clerk of No. 3 said", []),
                           ("at 5 p.m., the radio", [])):
            with self.subTest(mask=text):
                masked = pq._mask_auto_abbreviation_dots(text)
                self.assertEqual(kept, [index for index, char in enumerate(masked) if char == "."])
                self.assertEqual(len(text), len(masked))
        # A span closed by its own delimiters cannot hold a sentence end.
        self.assertEqual("near St\x00 Jude", pq._mask_auto_abbreviation_dots("near St. Jude", spans=True))
        self.assertEqual("at 5 p\x00m\x00 Somewhere", pq._mask_auto_abbreviation_dots("at 5 p.m. Somewhere", spans=True))

    def test_every_dash_spelling_closes_an_aside_in_the_emission_frame(self):
        # #2625 round 35 L1: a run of two or more hyphens, and an en dash or
        # horizontal bar with a letter or a space on each side, close an aside
        # like an em dash does.
        frame = pq.EMISSION_FRAME_QUALIFIER
        both = {"speech", "narration"}
        self.assert_leads([
            ("The brass radio–as if in reply–played a warning.", [frame], [frame]),
            ("The brass radio---as if in reply---played a warning.", [frame], [frame]),
            ("The brass radio----as if in reply----played a warning.", [frame], [frame]),
            ("The brass radio--as if in reply---played a warning.", [frame], [frame]),
            ("The brass radio―as if in reply―played a warning.", [frame], [frame]),
            ("The brass radio ― as if in reply ― played a warning.", [frame], [frame]),
            ("The brass radio–as if in reply – played a warning.", [frame], [frame]),
            ("The loudspeaker–as the porter claimed–announced a warning.", [frame], ["parser_unavailable"]),
            ("The brass radio---as Mrs. Hale had said the day before---played a warning.",
             [frame], ["parser_unavailable"]),
            ("The brass radio–old and dented–played a warning.", ["no_rules_verb"], ["parser_unavailable"]),
            ("The brass radio―old and dented―played a warning.", ["no_rules_verb"], ["parser_unavailable"]),
            ("The brass radio–in 1914–1918–played a warning.", ["no_rules_verb"], ["parser_unavailable"]),
            # A closing spaced en dash may be followed by punctuation (N1).
            ("The brass radio – as if on cue –, played a warning.", ["no_rules_verb"], ["parser_unavailable"]),
            ("The brass radio–as if on cue–, played a warning.", ["no_rules_verb"], ["parser_unavailable"])], both)
        # Each spelling gives the em dash's answer when the emission has its own date.
        for dash in ("—", "--", "---", "–", "―"):
            with self.subTest(own_date=dash):
                self.assertEqual(
                    list(self.get_labels(f"The day before, the brass radio—old and dented—played a warning. {CARD}")),
                    list(self.get_labels(f"The day before, the brass radio{dash}old and dented{dash}played a warning. {CARD}")))
        # A dash between digits and a hyphen inside a word are not dashes.
        self.assert_leads([(lead, [], []) for lead in (
            f"{RADIO}The brass radio was muted from 1914–1918 to 1920–1925.",
            f"{RADIO}The brass radio was muted in the well-known and well-worn hall today.")], {"speech"})
        self.assert_leads([("In 1914–1918 the brass radio played a warning.", [], [])], both)
        # Real dialogue breaks outside a device frame keep their voicing.
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True)
        for src, spoken in (("“Wait---don’t go!” Mara shouted.", "Wait---don’t go!"),
                            ("“Wait–don’t go!” Mara shouted.", "Wait–don’t go!"),
                            ("“Wait―don’t go!” Mara shouted.", "Wait―don’t go!")):
            voiced = [{"type": "SPOKEN", "text": spoken}, {"type": "NARRATOR", "text": "Mara shouted."}]
            with self.subTest(standalone=src):
                analysis = list(worker.iter_chunk_quote_analyses([src], auto_quote_roles=True))[0]
                self.assertEqual([], analysis.get("auto_quote_abstentions", []))
                self.assertTrue(worker.validate_segment_for_params(src, voiced, params, analysis)["passed"])
                self.assertFalse(worker.validate_segment_for_params(
                    src, [{"type": "NARRATOR", "text": src}], params, analysis)["passed"])
        # Saved grammars keep em dashes only, so archives replay byte-identically.
        for lead in ("The brass radio–as if in reply–played a warning.",
                     "The brass radio---as if in reply---played a warning.",
                     "The brass radio―as if in reply―played a warning."):
            source = f"{lead} {CARD} {QUOTE} {HEARD}"
            for policy in (pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, pq.MATRIX_REPORT_AUTO_QUOTE_ROLES,
                           pq.TIMED_QUALIFIER_AUTO_QUOTE_ROLES):
                saved = list(worker.iter_chunk_quote_analyses([source], auto_quote_roles=policy))[0]
                saved_params = LLMGenParams(segmentation="auto", auto_quote_roles=policy)
                with self.subTest(saved=lead, policy=policy):
                    self.assertNotIn("auto_quote_abstentions", saved)
                    self.assertFalse(worker.validate_segment_for_params(
                        source, [{"type": "NARRATOR", "text": source}], saved_params, saved)["passed"])

    def test_other_device_events_leave_the_reader_undecided(self):
        both = {"speech", "narration"}
        frame = pq.EMISSION_FRAME_QUALIFIER
        self.assert_leads([(lead, [], []) for lead in (
            "The radio sounded a warning.", "The loudspeaker blared a warning.",
            "The brass radio began to play a warning.", "The radio had been playing a warning.",
            "The intercom played a warning.")], both)
        self.assert_leads([(lead, [frame], [frame]) for lead in (
            "A warning was played by the brass radio.", "The radio of Capt. Hale played a warning.",
            "A warning was played by the radio yesterday.",
            "The radio of Captain Hale played a warning.")], both)
        self.assert_leads([(lead, [], []) for lead in (
            "The radio blared a warning yesterday.", "No intercom played a warning.",
            "The intercom played a warning. The intercom was muted.",
            "A warning was played by the clerk.", "The radio of Capt. Hale broke.")], {"speech"})

    def test_separated_device_emissions_leave_both_labels_open(self):
        frame = pq.EMISSION_FRAME_QUALIFIER
        self.assert_leads([(lead, [frame], [frame]) for lead in (
            "The radio suddenly played a warning.", "The radio then played a warning.",
            "The radio in the hall played a warning.", "The old radio near the door blared a warning.",
            "The radio in the corner was playing a warning.", "The radios played a warning.",
            "A warning was played over the radio.", "A warning came over the radio.",
            "A warning was played over the radios.", "A warning was played by the radios.")],
            {"speech", "narration"})
        self.assert_leads([(lead, [], []) for lead in (
            "The radio in the hall broke.", "The clerk then played a warning.",
            "The radio was silent. The clerk played a warning.")], {"speech"})

    def test_damaged_device_asides_do_not_force_speech(self):
        frame = pq.EMISSION_FRAME_QUALIFIER
        for left, right in (("–", "—"), ("—", "--"), ("(", "]"), ("[", ""), ("—", ""),
                            ("‒", "‒"), ("⸺", "⸺"), ("⸻", "⸻")):
            lead = f"The brass radio {left}as if in reply{right} played a warning."
            self.assert_leads([(lead, [frame], [frame])], {"speech", "narration"})
        self.assert_leads([("The brass radio – as if in reply—fell silent.", [], [])], {"speech"})

    def test_only_the_devices_own_date_can_rule_it_out(self):
        frame = pq.EMISSION_FRAME_QUALIFIER
        both = {"speech", "narration"}
        self.assert_leads([(lead, [frame], [frame]) for lead in (
            "The brass radio played yesterday's warning.",
            "The brass radio played last night’s warning.",
            "The brass radio played a warning the clerk had recorded yesterday.",
            "The brass radio played a warning as loud as yesterday.",
            "The brass radio played a warning louder than last night.")], both)
        self.assert_leads([(lead, [frame], ["parser_unavailable"]) for lead in (
            "The brass radio played a warning, as the archivist had surmised a fortnight earlier.",
            "As the clerk claimed in 1914 – 1918, the brass radio played a warning yesterday.",
            "As the clerk claimed in 1914 to 1918, the brass radio played a warning yesterday.")], both)
        self.assert_leads([(lead, [], []) for lead in (
            "The radio played a warning yesterday.", "The radio played a warning a fortnight earlier.",
            "The radio played a warning, a fortnight earlier.",
            "The radio played a warning before the clerk arrived yesterday.")], {"speech"})

    def test_a_quoted_lead_is_voiced_separately_from_the_reading(self):
        before = "The ferry, yesterday, left at 5 p.m."
        after = f"a radio played a warning. {CARD}"
        lead = f"{before} “Somewhere” {after}"
        rows = [{"type": "NARRATOR", "text": before}, {"type": "SPOKEN", "text": "Somewhere"},
                {"type": "NARRATOR", "text": after}]
        for where, labels, reasons in self.get_labels(lead, lead_rows=rows):
            with self.subTest(where=where):
                self.assertEqual(({"speech", "narration"}, []), (labels, reasons))

    def test_a_clock_time_or_adverb_before_a_qualifiers_past_day_never_forces_speech(self):
        # #2691: a preposition with up to two words, or an -ly adverb, may come
        # before the past day, so the date stays the qualifier's own.
        frame = pq.EMISSION_FRAME_QUALIFIER
        self.assert_leads([(lead, [frame], ["parser_unavailable"]) for lead in (
            "As the clerk had claimed at 5 pm yesterday, the brass radio played a warning.",
            "As the clerk had claimed at 5 p.m. yesterday, the brass radio played a warning.",
            "As the clerk had claimed at six yesterday, the brass radio played a warning.",
            "As the clerk had said at 9 am last night, the brass radio played a warning.",
            "As the clerk had claimed loudly yesterday, the brass radio played a warning.",
            "The brass radio played a warning, as the clerk had claimed at 5 pm yesterday.")],
            {"speech", "narration"})
        # An overt object before the past day still dates the emission.
        self.assert_leads([(lead, [], ["parser_unavailable"]) for lead in (
            "As the clerk had said it loudly yesterday, the brass radio played a warning.",
            "As the clerk had claimed the code at six yesterday, the brass radio played a warning.")],
            {"speech"}, {"speech", "narration"})

    def test_round_35_review_leftovers(self):
        # #2692 review nits. The marks are synthetic.
        frame = pq.EMISSION_FRAME_QUALIFIER
        both = {"speech", "narration"}
        # Nit 1: a non-title abbreviation ends the fronted qualifier's sentence,
        # so the host's own date decides speech. The no-dot twin abstains.
        self.assert_leads([("As Capt. Hale had claimed, the brass radio played a warning yesterday.", [], [])],
                          {"speech"})
        self.assert_leads([("As Capt Hale had claimed, the brass radio played a warning yesterday.",
                            [frame], ["parser_unavailable"])], both)
        # Nit 2: the killers of three scorer mutants. A period before a quote
        # mark may end a sentence; a dash aside is lazy and stops at a period.
        self.assert_leads([
            ("The ferry, yesterday, left at 5 p.m. ‘Somewhere’ a radio played a warning.", [], []),
            ("The brass radio–old and dented–played a warning–as if in reply–to the bell.",
             ["no_rules_verb"], ["parser_unavailable"]),
            ("Hale left–quietly. The brass radio–as if in reply–played a warning.", [frame], [frame])], both)
        # Nit 3: an en dash printed as a minus sign is not an aside dash, so the
        # host keeps its date, as the twin without minus signs does.
        self.assert_leads([(lead, [], []) for lead in (
            "The brass radio played a warning at –5 degrees yesterday and at –3 degrees today.",
            "The brass radio played a warning at 5 degrees yesterday and at 3 degrees today.")], {"speech"})
        # A censored word's hyphens still read as a dash pair. The marks cannot
        # tell "D---n" from "radio---as", and the result is only an abstention.
        self.assert_leads([("The brass radio played a warning yesterday, D---n it, and the clerk swore B---s today.",
                            ["no_parse_verb"], ["parser_unavailable"])], both)
        # Nit 4: "U.S." before a capital may end a sentence, so the date is in
        # another sentence and the quote is left to the Step 1 model.
        self.assert_leads([("Last night the U.S. Army radio played a warning.", [], [])], both)
        self.assert_leads([("Last night the US Army radio played a warning.", [], [])], {"speech"})

    def test_a_factive_comment_clause_with_its_own_past_date_never_forces_speech(self):
        # #2692, owner decision option B: a comment clause that governs the
        # emission never forces speech, factive verb or not. Its date is the
        # noting's, so the quote is left to the Step 1 model, with or without
        # the parser.
        frame = pq.EMISSION_FRAME_QUALIFIER
        self.assert_leads([(lead, [frame], ["parser_unavailable"]) for lead in (
            "The brass radio played a warning, as the clerk had noted yesterday.",
            "The brass radio played a warning, as the clerk had noted the day before.",
            "As the clerk had noted the previous week, the brass radio played a warning.",
            "The brass radio played a warning, as the clerk had confirmed the day before.",
            "The brass radio played a warning, as the clerk had recorded the day before.")],
            {"speech", "narration"})
        # The emission's own date, and an overt object before the clause's
        # date, still date the emission.
        self.assert_leads([("The brass radio played a warning yesterday, as the clerk had noted.", [], [])],
                          {"speech"})
        self.assert_leads([("The brass radio played a warning, as the clerk had noted it the day before.",
                            [], ["parser_unavailable"])], {"speech"}, {"speech", "narration"})


class ParseGatePolicyTests(unittest.TestCase):
    def test_the_requirements_pin_the_parser_the_policy_records(self):
        requirements = (APP / "requirements.txt").read_text(encoding="utf-8")
        side = ">=" if sys.version_info >= (3, 14) else "<"
        spacy = re.search(rf'^spacy==(\S+); python_version {side} "3\.14"$', requirements, re.M)[1]
        model = re.search(r"^en_core_web_sm @ https://github\.com/explosion/spacy-models/releases/download/"
                          r"en_core_web_sm-(\S+)/en_core_web_sm-\1-py3-none-any\.whl$", requirements, re.M)[1]
        identity = f"spacy=={spacy};en_core_web_sm=={model}"
        self.assertEqual(identity, quote_role_parser.get_parser_identity())
        for plan in (worker.AUTO_QUOTE_CUT_PLAN, worker.NATIVE_AUTO_QUOTE_PLAN, True):
            with self.subTest(plan=plan):
                self.assertEqual(identity, worker.get_saved_plan_fields(plan)["auto_quote_parser"])
                self.assertIs(True, worker.get_auto_quote_policy(worker.get_source_cut_plan(
                    worker.get_saved_plan_fields(plan))))

    def test_older_markers_keep_their_fields_and_policies(self):
        for plan, policy in ((worker.REPORT_SUBJECT_QUOTE_CUT_PLAN, pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES),
                             (worker.REPORT_SUBJECT_NATIVE_QUOTE_PLAN, pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES),
                             (worker.MATRIX_REPORT_QUOTE_CUT_PLAN, pq.MATRIX_REPORT_AUTO_QUOTE_ROLES),
                             (worker.MATRIX_REPORT_NATIVE_QUOTE_PLAN, pq.MATRIX_REPORT_AUTO_QUOTE_ROLES)):
            with self.subTest(plan=plan):
                fields = worker.get_saved_plan_fields(plan)
                self.assertEqual(1, len(fields))
                self.assertEqual(plan, worker.get_source_cut_plan(fields))
                self.assertEqual(policy, worker.get_auto_quote_policy(plan))
        self.assertEqual("report_subject_quote_roles_bounded_splits", worker.REPORT_SUBJECT_QUOTE_CUT_PLAN)
        self.assertEqual("report_subject_quote_roles_original_cuts", worker.REPORT_SUBJECT_NATIVE_QUOTE_PLAN)

    def test_a_changed_parser_refuses_an_admitted_run_before_any_call(self):
        def create(**kwargs):
            raise AssertionError("no call may be dispatched")
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        receipt = {"spec": {"relocate_source_cuts": worker.AUTO_QUOTE_CUT_PLAN,
                            "auto_quote_parser": "spacy==3.7.0;en_core_web_sm==3.7.1"}}
        with self.assertRaisesRegex(RuntimeError, "quote-role parser changed after admission"):
            worker.run_three_pass(client, "m", f"{RADIO}{CARD} {QUOTE}", LLMGenParams(segmentation="auto"),
                                  6000, run_spec_receipt=receipt)

    def test_a_changed_parser_starts_a_new_job_on_the_native_route(self):
        # N3: on the native route (no run_spec_receipt), auto_quote_parser is part
        # of the checkpoint fingerprint, consistent with every other native run
        # setting: a parser upgrade starts a fresh job instead of reusing or refusing.
        source = f"{UNPARSED}{CARD} {QUOTE} {HEARD}"
        params = LLMGenParams(max_tokens=500, temperature=0.0, segmentation="auto")
        old_parser = "spacy==3.7.0;en_core_web_sm==3.7.1"
        narrated = [{"type": "NARRATOR", "text": source}]
        calls = []

        def make_client(fail_segment=False):
            n = {"count": 0}

            def create(**kwargs):
                calls.append(kwargs)
                n["count"] += 1
                if fail_segment:
                    return SimpleNamespace(choices=[SimpleNamespace(
                        message=SimpleNamespace(content="not json"), finish_reason="stop")], usage=None)
                payload = narrated if n["count"] == 1 else [{"n": 0, "instruct": "Plain."}]
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload)), finish_reason="stop")], usage=None)
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "annotated_script.json")
            with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser), \
                    contextlib.redirect_stdout(io.StringIO()):
                worker.run_three_pass(make_client(), "m", source, params, 6000, output_path=output)
            ckpt = json.loads(Path(worker.three_pass_checkpoint_path(output)).read_text(encoding="utf-8"))
            self.assertEqual("done", ckpt["stage"])
            self.assertEqual(old_parser, ckpt["fingerprint"]["auto_quote_parser"])
            fp_new = dict(ckpt["fingerprint"], auto_quote_parser=quote_role_parser.get_parser_identity())
            self.assertNotEqual(ckpt["fingerprint"], fp_new)
            self.assertIsNone(worker._load_three_pass_checkpoint(output, fp_new, chunk_count=1))
            calls.clear()
            # With the current parser identity, the native route does not reuse the
            # old completed checkpoint and does not raise a parser-change refusal:
            # it starts a fresh job from pass 1.
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "pass 1"):
                worker.run_three_pass(make_client(fail_segment=True), "m", source, params, 6000, output_path=output)
        self.assertGreater(len(calls), 0)

    def _route_fixture(self, source_text, *, segmentation="quotes", chunk_size=500,
                       quoted_must_be_spoken=True, unquoted_must_be_narrator=True):
        import core
        from routers import script
        from utils import atomic_json_write

        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        source = root / "book.txt"
        source.write_text(source_text, encoding="utf-8")
        atomic_json_write({"input_file_path": str(source),
                           "script_generation_input_file": str(source)},
                          root / "state.json")
        atomic_json_write({
            "llm_mode": "local",
            "generation": {
                "three_pass_segmentation": segmentation,
                "three_pass_chunk_size": chunk_size,
                "three_pass_attribute_context_chars": 0,
                "three_pass_attribute_prompt_variant": "default",
                "three_pass_delivery_direction": "off",
                "three_pass_quoted_must_be_spoken": quoted_must_be_spoken,
                "three_pass_unquoted_must_be_narrator": unquoted_must_be_narrator,
            },
            "llm": {
                "model_name": "fixture-model",
                "base_url": "http://localhost:1234/v1",
                "context_length": 8192,
                "retry_initial_delay_seconds": 0,
                "retry_multiplier": 1,
                "retry_max_delay_seconds": 0.01,
                "retry_jitter": 0,
            },
        }, root / "config.json")
        states = {"script": {"running": False, "logs": [], "cancel": False}}
        scheduled = []
        claim_counter = {"n": 0}

        def reserve(_name, **_kwargs):
            claim_counter["n"] += 1
            claim_id = f"{claim_counter['n']:032x}"
            core._task_claims["script"] = {"id": claim_id, "phase": "pending"}
            return claim_id

        patches = [
            patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)),
            patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(root / "annotated_script.json")),
            patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")),
            patch_family(SCRIPT_ROUTER_FAMILY, "check_global_gpu_lock"),
            patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None),
            patch_family(SCRIPT_ROUTER_FAMILY, "reserve_background_task", side_effect=reserve),
            patch_family(SCRIPT_ROUTER_FAMILY, "register_claimed_background_task",
                         side_effect=lambda *a, **kw: scheduled.append(a)),
            patch.object(core, "process_state", states),
            patch_family(SCRIPT_ROUTER_FAMILY, "process_state", states),
            patch.object(core, "_task_claims", {}),
            patch.object(core, "_gpu_leases", {}),
            patch.object(core, "acquire_gpu_lock", return_value=None),
            patch_family(THREE_PASS_FAMILY, "get_runtime_data_dir", return_value=str(root)),
        ]
        for item in patches:
            item.__enter__()
        self.addCleanup(tmp.cleanup)
        for item in reversed(patches):
            self.addCleanup(item.__exit__, None, None, None)
        return root, source, scheduled, claim_counter

    @staticmethod
    def _run_admitted_worker(command, claim_counter, client, *, stop_after_chunk=None):
        import sys
        import core

        argv = [command[0]] + list(command[3:])
        orig_save = worker._save_three_pass_checkpoint

        class _StopAfterChunk(BaseException):
            pass

        def wrapped_save(*args, **kwargs):
            res = orig_save(*args, **kwargs)
            if stop_after_chunk is not None and args[2] == "segment" and args[4] == stop_after_chunk:
                raise _StopAfterChunk()
            return res

        out = io.StringIO()
        save_patch = (patch.object(worker, "_save_three_pass_checkpoint", side_effect=wrapped_save)
                      if stop_after_chunk is not None else contextlib.nullcontext())
        with save_patch, patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            try:
                worker.main(client_factory=lambda *_a: client)
                return 0, out.getvalue()
            except _StopAfterChunk:
                return "stopped", out.getvalue()
            except SystemExit as exc:
                return exc.code, out.getvalue()
            finally:
                core.release_gpu_task_claim("script", f"{claim_counter['n']:032x}", pending_only=True)

    @staticmethod
    def _quotes_two_chunk_source():
        p1 = ('"Where is the lantern?" asked Mara. "On the shelf," said Owen. '
              + "Mara checked every wooden crate along the stone corridor while rain tapped on the glass. " * 6)
        p2 = ('"Bring it quickly," asked Mara. "Right away," said Owen. '
              + "Owen lifted the brass handle and carried the warm light toward the cellar stairs. " * 6)
        return p1.strip() + "\n\n" + p2.strip()

    @staticmethod
    def _stub_attribution_client(calls, *, fail_attribute=False):
        def create(**kwargs):
            messages = kwargs.get("messages", [])
            text = "\n".join(str(m.get("content", "")) for m in messages)
            lower = text.lower()
            calls.append(text)
            if "source text:" in lower and "speaker" not in lower:
                raise AssertionError("Quotes mode must not make Pass 1 LLM calls")
            match = re.search(r'\[\s*\{\s*"n"\s*:.*?\}\s*\]', text, re.DOTALL)
            batch = json.loads(match.group(0)) if match else []
            if "instruct" in lower or "delivery" in lower:
                payload = [{"n": row["n"], "instruct": "Calm and measured."} for row in batch]
            else:
                if fail_attribute:
                    raise RuntimeError("deterministic attribution failure")
                payload = [
                    {"n": row["n"],
                     "speaker": "NARRATOR" if row.get("type") != "SPOKEN"
                     else ("Mara" if row["n"] % 2 == 0 else "Owen")}
                    for row in batch
                ]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)),
                                         finish_reason="stop")],
                usage=None,
            )
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def test_quotes_mode_resume_after_parser_change_succeeds_and_omits_parser_policy(self):
        import generation_checkpoint_deltas as ckpt_deltas
        from routers import script

        old_parser = "spacy==3.7.0;en_core_web_sm==3.7.1"
        new_parser = "spacy==3.9.0;en_core_web_sm==3.9.0"
        root, source, scheduled, claims = self._route_fixture(
            self._quotes_two_chunk_source(), segmentation="quotes", chunk_size=500)
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser), \
                patch.object(quote_role_parser, "get_parser_identity", return_value=old_parser):
            script.start_script_generation(script.BackgroundTasks(), str(source), None)
        cmd1 = scheduled[-1][4]
        receipt1 = json.loads(Path(cmd1[cmd1.index("--run-spec-receipt") + 1]).read_text(encoding="utf-8"))
        self.assertEqual(worker.EVENT_PHRASE_RANK_CUT_PLAN, receipt1["spec"]["relocate_source_cuts"])
        self.assertNotIn("auto_quote_parser", receipt1["spec"])
        self.assertGreater(receipt1["chunk_count"], 1)

        calls = []
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser), \
                patch.object(quote_role_parser, "get_parser_identity", return_value=old_parser), \
                patch.object(quote_role_parser, "get_report_verb_disagreement",
                             side_effect=AssertionError("Quotes mode must not call parser")):
            code, _ = self._run_admitted_worker(cmd1, claims, self._stub_attribution_client(calls),
                                                stop_after_chunk=1)
        self.assertEqual("stopped", code)
        self.assertEqual([], calls)
        ckpt, _ = ckpt_deltas.get_generation_checkpoint_snapshot(
            worker.three_pass_checkpoint_path(str(root / "annotated_script.json")))
        self.assertEqual(("segment", 1), (ckpt["stage"], ckpt["chunks_done"]))

        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=new_parser), \
                patch.object(quote_role_parser, "get_parser_identity", return_value=new_parser), \
                patch.object(quote_role_parser, "get_report_verb_disagreement",
                             side_effect=AssertionError("Quotes mode must not call parser")):
            script.start_script_generation(script.BackgroundTasks(), str(source), None)
            cmd2 = scheduled[-1][4]
            code, out = self._run_admitted_worker(cmd2, claims, self._stub_attribution_client(calls))
        self.assertEqual(0, code, out)
        final_ckpt, _ = ckpt_deltas.get_generation_checkpoint_snapshot(
            worker.three_pass_checkpoint_path(str(root / "annotated_script.json")))
        self.assertEqual("done", final_ckpt["stage"])

    def test_old_quotes_receipt_holding_parser_field_resumes_after_parser_change(self):
        import generation_checkpoint_deltas as ckpt_deltas
        import run_spec_receipt
        import three_pass_run_spec
        from fastapi import FastAPI, HTTPException
        from fastapi.testclient import TestClient
        from routers import script
        from utils import atomic_json_write

        old_parser = "spacy==3.7.0;en_core_web_sm==3.7.1"
        new_parser = "spacy==3.9.0;en_core_web_sm==3.9.0"
        # Include a reporting-clause aside so any accidental parser call is caught.
        source_text = f"{PARSED}{CARD} {QUOTE} {HEARD}\n\n{self._quotes_two_chunk_source()}"
        root, source, scheduled, claims = self._route_fixture(
            source_text, segmentation="quotes", chunk_size=500)

        # Simulate a pre-#2733 receipt that already recorded AUTO_QUOTE_CUT_PLAN and auto_quote_parser.
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser), \
                patch.object(quote_role_parser, "get_parser_identity", return_value=old_parser):
            script.start_script_generation(script.BackgroundTasks(), str(source), None)
        cmd1 = scheduled[-1][4]
        receipt_path = Path(cmd1[cmd1.index("--run-spec-receipt") + 1])
        legacy_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        legacy_spec = dict(legacy_receipt["spec"],
                           relocate_source_cuts=worker.AUTO_QUOTE_CUT_PLAN,
                           auto_quote_parser=old_parser)
        body = {k: v for k, v in legacy_receipt.items() if k != "sha256"}
        body["spec"] = legacy_spec
        body["settings"] = dict(legacy_receipt["settings"], digest=three_pass_run_spec.spec_digest(legacy_spec))
        signed_legacy = run_spec_receipt._sign_receipt(body)
        receipt_path.write_bytes(run_spec_receipt.receipt_bytes(signed_legacy))
        state = json.loads((root / "state.json").read_text(encoding="utf-8"))
        state[run_spec_receipt.STATE_DIGEST] = signed_legacy["sha256"]
        atomic_json_write(state, root / "state.json")
        cmd1 = list(cmd1)
        cmd1[cmd1.index("--run-spec-digest") + 1] = signed_legacy["sha256"]

        calls = []
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser), \
                patch.object(quote_role_parser, "get_parser_identity", return_value=old_parser), \
                patch.object(quote_role_parser, "get_report_verb_disagreement",
                             side_effect=AssertionError("Quotes mode must not call parser")):
            code, _ = self._run_admitted_worker(cmd1, claims, self._stub_attribution_client(calls),
                                                stop_after_chunk=1)
        self.assertEqual("stopped", code)
        self.assertEqual([], calls)

        # Resume after spaCy upgrade through the real route and fail in Pass 2 to check recovery GET + retry too.
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=new_parser), \
                patch.object(quote_role_parser, "get_parser_identity", return_value=new_parser), \
                patch.object(quote_role_parser, "get_report_verb_disagreement",
                             side_effect=AssertionError("Quotes mode must not call parser")):
            script.start_script_generation(script.BackgroundTasks(), str(source), None)
            cmd2 = scheduled[-1][4]
            code, _ = self._run_admitted_worker(
                cmd2, claims, self._stub_attribution_client(calls, fail_attribute=True))
            self.assertEqual(1, code)

            app = FastAPI()
            app.include_router(script.router)
            with TestClient(app, raise_server_exceptions=False) as client:
                rec = client.get("/api/generate_script/recovery")
                self.assertEqual(200, rec.status_code, rec.text)
                self.assertTrue(rec.json()["recoverable"])
                retry = client.post("/api/generate_script/retry", json={})
                self.assertEqual(200, retry.status_code, retry.text)
            cmd3 = scheduled[-1][4]
            code, out = self._run_admitted_worker(cmd3, claims, self._stub_attribution_client(calls))
        self.assertEqual(0, code, out)
        final_ckpt, _ = ckpt_deltas.get_generation_checkpoint_snapshot(
            worker.three_pass_checkpoint_path(str(root / "annotated_script.json")))
        self.assertEqual("done", final_ckpt["stage"])

        # Tampered receipts: attaching auto_quote_parser to a non-parse-agreement plan or with a non-string value must stay refused.
        for bad_plan, bad_parser in (
            (worker.EVENT_PHRASE_RANK_CUT_PLAN, old_parser),
            (worker.AUTO_QUOTE_CUT_PLAN, 123),
        ):
            with self.subTest(bad_plan=bad_plan, bad_parser=bad_parser):
                tampered_root, tampered_source, tampered_sched, tampered_claims = self._route_fixture(
                    self._quotes_two_chunk_source(), segmentation="quotes", chunk_size=500)
                with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser), \
                        patch.object(quote_role_parser, "get_parser_identity", return_value=old_parser):
                    script.start_script_generation(script.BackgroundTasks(), str(tampered_source), None)
                    tcmd = list(tampered_sched[-1][4])
                treceipt_path = Path(tcmd[tcmd.index("--run-spec-receipt") + 1])
                treceipt = json.loads(treceipt_path.read_text(encoding="utf-8"))
                tspec = dict(treceipt["spec"],
                             relocate_source_cuts=bad_plan,
                             auto_quote_parser=bad_parser)
                tbody = {k: v for k, v in treceipt.items() if k != "sha256"}
                tbody["spec"] = tspec
                tbody["settings"] = dict(treceipt["settings"], digest=three_pass_run_spec.spec_digest(tspec))
                tsigned = run_spec_receipt._sign_receipt(tbody)
                treceipt_path.write_bytes(run_spec_receipt.receipt_bytes(tsigned))
                tstate = json.loads((tampered_root / "state.json").read_text(encoding="utf-8"))
                tstate[run_spec_receipt.STATE_DIGEST] = tsigned["sha256"]
                atomic_json_write(tstate, tampered_root / "state.json")
                tcmd[tcmd.index("--run-spec-digest") + 1] = tsigned["sha256"]
                with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser), \
                        patch.object(quote_role_parser, "get_parser_identity", return_value=old_parser):
                    tcode, _ = self._run_admitted_worker(tcmd, tampered_claims, self._stub_attribution_client([]),
                                                         stop_after_chunk=1)
                self.assertEqual("stopped", tcode)
                with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=new_parser), \
                        patch.object(quote_role_parser, "get_parser_identity", return_value=new_parser), \
                        self.assertRaises(HTTPException) as exc:
                    script.start_script_generation(script.BackgroundTasks(), str(tampered_source), None)
                self.assertEqual(409, exc.exception.status_code)

    def test_auto_mode_resume_after_parser_change_still_refuses(self):
        from fastapi import HTTPException
        from routers import script
        from utils import atomic_json_write

        old_parser = "spacy==3.7.0;en_core_web_sm==3.7.1"
        new_parser = "spacy==3.9.0;en_core_web_sm==3.9.0"
        chunk1 = f"{PARSED}{CARD} {QUOTE} {HEARD} " + "The gallery lamps flickered gently along the wall. " * 7
        chunk2 = self._quotes_two_chunk_source()
        source_text = chunk1.strip() + "\n\n" + chunk2
        root, source, scheduled, claims = self._route_fixture(
            source_text, segmentation="auto", chunk_size=500)

        parser_calls = []
        orig_disagreement = quote_role_parser.get_report_verb_disagreement

        def spy_disagreement(*args, **kwargs):
            parser_calls.append(args)
            return orig_disagreement(*args, **kwargs)

        def make_auto_stub(calls_log):
            def create(**kwargs):
                messages = json.dumps(kwargs.get("messages", []))
                calls_log.append(messages)
                match = re.search(r"SOURCE TEXT:\s*(.*)", kwargs["messages"][-1]["content"], re.DOTALL)
                chunk_text = match.group(1).strip() if match else ""
                payload = [{"type": "NARRATOR", "text": chunk_text}]
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)),
                                             finish_reason="stop")],
                    usage=None,
                )
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser), \
                patch.object(quote_role_parser, "get_parser_identity", return_value=old_parser), \
                patch.object(quote_role_parser, "get_report_verb_disagreement", side_effect=spy_disagreement):
            script.start_script_generation(script.BackgroundTasks(), str(source), None)
            cmd1 = scheduled[-1][4]
            receipt1 = json.loads(Path(cmd1[cmd1.index("--run-spec-receipt") + 1]).read_text(encoding="utf-8"))
            self.assertEqual(worker.CONTEXT_BINARY_AUTO_CUT_PLAN, receipt1["spec"]["relocate_source_cuts"])
            self.assertEqual(old_parser, receipt1["spec"]["auto_quote_parser"])
            code, _ = self._run_admitted_worker(
                cmd1, claims, make_auto_stub([]), stop_after_chunk=1)
        self.assertEqual("stopped", code)
        self.assertGreater(len(parser_calls), 0, "Auto job must actually consult the parser on chunk 1")

        # After a parser upgrade, resuming through the real route and directly via the worker must refuse.
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=new_parser), \
                patch.object(quote_role_parser, "get_parser_identity", return_value=new_parser):
            with self.assertRaises(HTTPException) as exc:
                script.start_script_generation(script.BackgroundTasks(), str(source), None)
            self.assertEqual(409, exc.exception.status_code)
            calls = []
            wcode, wout = self._run_admitted_worker(cmd1, claims, self._stub_attribution_client(calls))
            self.assertEqual(1, wcode)
            self.assertIn("quote-role parser changed after admission", wout)
            self.assertEqual([], calls)

            # Switching Setup to Quotes mode cannot bypass the Auto parser refusal either.
            cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
            cfg["generation"]["three_pass_segmentation"] = "quotes"
            atomic_json_write(cfg, root / "config.json")
            with self.assertRaises(HTTPException) as exc2:
                script.start_script_generation(script.BackgroundTasks(), str(source), None)
            self.assertEqual(409, exc2.exception.status_code)

    def test_non_parser_modes_omit_parser_identity_and_parse_agreement_policy(self):
        from routers import script

        identity = quote_role_parser.get_parser_identity()
        auto_on = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        auto_spec_params = {k: v for k, v in vars(auto_on).items() if k != "auto_quote_roles"}
        self.assertIs(True, worker.get_segment_auto_quote_policy(auto_on, True))
        self.assertIs(True, worker.get_segment_auto_quote_policy(auto_spec_params, worker.AUTO_QUOTE_CUT_PLAN))
        self.assertEqual(
            pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES,
            worker.get_segment_auto_quote_policy(auto_spec_params, worker.REPORT_SUBJECT_QUOTE_CUT_PLAN),
        )
        self.assertEqual(
            {"relocate_source_cuts": worker.AUTO_QUOTE_CUT_PLAN, "auto_quote_parser": identity},
            worker.get_saved_plan_fields(True, params=auto_on),
        )
        self.assertEqual(
            pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES,
            worker.get_segment_auto_quote_policy(auto_on, worker.REPORT_SUBJECT_QUOTE_CUT_PLAN),
        )
        self.assertEqual(
            {"relocate_source_cuts": worker.REPORT_SUBJECT_QUOTE_CUT_PLAN},
            worker.get_saved_plan_fields(worker.REPORT_SUBJECT_QUOTE_CUT_PLAN, params=auto_on),
        )
        self.assertIs(True, ruijerd_script_recovery_admission.get_spec_auto_quote_policy({
            "params": auto_spec_params, "relocate_source_cuts": worker.AUTO_QUOTE_CUT_PLAN}))

        for label, params in (
            ("quotes", LLMGenParams(segmentation="quotes")),
            ("llm", LLMGenParams(segmentation="llm")),
            ("auto_quoted_off", LLMGenParams(segmentation="auto", quoted_must_be_spoken=False)),
            ("auto_unquoted_off", LLMGenParams(segmentation="auto", unquoted_must_be_narrator=False)),
        ):
            with self.subTest(label=label):
                self.assertFalse(worker.get_segment_auto_quote_policy(params, True))
                self.assertFalse(worker.get_segment_auto_quote_policy(vars(params), worker.AUTO_QUOTE_CUT_PLAN))
                self.assertFalse(ruijerd_script_recovery_admission.get_spec_auto_quote_policy({
                    "params": vars(params), "relocate_source_cuts": worker.AUTO_QUOTE_CUT_PLAN}))
                self.assertEqual(
                    {"relocate_source_cuts": worker.EVENT_PHRASE_RANK_CUT_PLAN},
                    worker.get_saved_plan_fields(True, params=params),
                )
                self.assertEqual(
                    {"relocate_source_cuts": worker.AUTO_QUOTE_CUT_PLAN},
                    worker.get_saved_plan_fields(worker.AUTO_QUOTE_CUT_PLAN, params=params),
                )


    def _make_pre_2733_legacy_receipt(self, receipt, source, *, parser):
        """Re-issue an admitted receipt as a native legacy_runtime receipt, as main wrote it before #2733."""
        import run_spec_receipt
        import three_pass_run_spec
        from routers import script

        prepared = source.read_text(encoding="utf-8")
        captured = {"book_token": receipt["book_token"], "source_sha256": receipt["source_sha256"]}
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=parser):
            legacy = script.resolve_authoritative_run_spec(
                prepared, str(source), receipt["options"], captured, receipt["run_id"],
                legacy_runtime=True, native_plan=worker.AUTO_QUOTE_CUT_PLAN)
        self.assertTrue(legacy["spec"]["legacy_runtime"])
        self.assertEqual(worker.AUTO_QUOTE_CUT_PLAN, legacy["spec"]["relocate_source_cuts"])
        spec = legacy["spec"]
        fingerprint = legacy["fingerprint"]
        if "auto_quote_parser" not in spec:
            # The fixed code no longer writes the field for this mode; before
            # #2733 the spec and the native fingerprint both held it.
            spec = dict(spec, auto_quote_parser=parser)
            fingerprint = dict(fingerprint, auto_quote_parser=parser)
        body = {key: value for key, value in receipt.items() if key != "sha256"}
        body.update(spec=spec, fingerprint=fingerprint,
                    settings=dict(receipt["settings"], digest=three_pass_run_spec.spec_digest(spec)))
        return run_spec_receipt._sign_receipt(body)

    @staticmethod
    def _verifies_legacy_receipt(receipt, source, *, parser):
        import hashlib
        import run_spec_receipt
        from routers import script

        prepared = source.read_text(encoding="utf-8")
        captured = {"book_token": receipt["book_token"], "source_sha256": receipt["source_sha256"]}
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=parser):
            recomputed = script.resolve_authoritative_run_spec(
                prepared, str(source), receipt["options"], captured, receipt["run_id"],
                legacy_runtime=True, saved_receipt=receipt)
        return run_spec_receipt.get_receipt_mismatch(
            receipt, book_token=receipt["book_token"], source_path=str(source),
            source_sha256=receipt["source_sha256"],
            prepared_sha256=hashlib.sha256(prepared.encode("utf-8")).hexdigest(),
            options=receipt["options"], fingerprint=recomputed["fingerprint"],
            chunk_count=recomputed["chunk_count"], spec=recomputed["spec"]) is None

    def test_pre_2733_legacy_runtime_quotes_receipt_verifies_and_resumes(self):
        # Review 1 L1: a native receipt upgraded to legacy_runtime also holds
        # the inert parser field in its fingerprint, which the worker compares.
        import generation_checkpoint_deltas as ckpt_deltas
        import run_spec_receipt
        from routers import script
        from utils import atomic_json_write

        old_parser = "spacy==3.7.0;en_core_web_sm==3.7.1"
        new_parser = "spacy==3.9.0;en_core_web_sm==3.9.0"
        root, source, scheduled, claims = self._route_fixture(
            self._quotes_two_chunk_source(), segmentation="quotes", chunk_size=500)
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser):
            script.start_script_generation(script.BackgroundTasks(), str(source), None)
        cmd1 = list(scheduled[-1][4])
        receipt_path = Path(cmd1[cmd1.index("--run-spec-receipt") + 1])
        legacy = self._make_pre_2733_legacy_receipt(
            json.loads(receipt_path.read_text(encoding="utf-8")), source, parser=old_parser)
        self.assertEqual(old_parser, legacy["spec"]["auto_quote_parser"])
        self.assertEqual(old_parser, legacy["fingerprint"]["auto_quote_parser"])
        self.assertTrue(self._verifies_legacy_receipt(legacy, source, parser=old_parser))
        self.assertTrue(self._verifies_legacy_receipt(legacy, source, parser=new_parser))
        # The carried field is the saved one: a different saved value is not
        # replaced by the current parser, and a tampered value still fails.
        for key in ("spec", "fingerprint"):
            with self.subTest(tampered=key):
                body = {k: v for k, v in legacy.items() if k != "sha256"}
                body[key] = dict(legacy[key], auto_quote_parser=7)
                self.assertFalse(self._verifies_legacy_receipt(
                    run_spec_receipt._sign_receipt(body), source, parser=old_parser))

        receipt_path.write_bytes(run_spec_receipt.receipt_bytes(legacy))
        state = json.loads((root / "state.json").read_text(encoding="utf-8"))
        state[run_spec_receipt.STATE_DIGEST] = legacy["sha256"]
        atomic_json_write(state, root / "state.json")
        cmd1[cmd1.index("--run-spec-digest") + 1] = legacy["sha256"]
        calls = []
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser):
            code, out = self._run_admitted_worker(cmd1, claims, self._stub_attribution_client(calls),
                                                  stop_after_chunk=1)
        self.assertEqual("stopped", code, out)

        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=new_parser), \
                patch.object(quote_role_parser, "get_report_verb_disagreement",
                             side_effect=AssertionError("Quotes mode must not call parser")):
            script.start_script_generation(script.BackgroundTasks(), str(source), None)
            cmd2 = scheduled[-1][4]
            code, out = self._run_admitted_worker(cmd2, claims, self._stub_attribution_client(calls))
        self.assertEqual(0, code, out)
        self.assertIn("Resuming saved progress", out)
        final_ckpt, _ = ckpt_deltas.get_generation_checkpoint_snapshot(
            worker.three_pass_checkpoint_path(str(root / "annotated_script.json")))
        self.assertEqual("done", final_ckpt["stage"])

    def test_legacy_runtime_auto_receipt_still_refuses_a_parser_change(self):
        from routers import script

        old_parser = "spacy==3.7.0;en_core_web_sm==3.7.1"
        _, source, scheduled, _ = self._route_fixture(
            self._quotes_two_chunk_source(), segmentation="auto", chunk_size=500)
        with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=old_parser):
            script.start_script_generation(script.BackgroundTasks(), str(source), None)
        cmd = scheduled[-1][4]
        receipt = json.loads(Path(cmd[cmd.index("--run-spec-receipt") + 1]).read_text(encoding="utf-8"))
        legacy = self._make_pre_2733_legacy_receipt(receipt, source, parser=old_parser)
        self.assertTrue(self._verifies_legacy_receipt(legacy, source, parser=old_parser))
        self.assertFalse(self._verifies_legacy_receipt(
            legacy, source, parser="spacy==3.9.0;en_core_web_sm==3.9.0"))

    def test_native_quotes_checkpoint_fingerprint_omits_parser(self):
        # Review 1 L3: the native CLI checkpoint identity of a mode that never
        # parses records the event-phrase plan and no parser version.
        source = self._quotes_two_chunk_source()
        for segmentation, plan, has_parser in (
                ("quotes", worker.EVENT_PHRASE_RANK_CUT_PLAN, False),
                ("auto", worker.AUTO_QUOTE_CUT_PLAN, True)):
            with self.subTest(segmentation=segmentation), tempfile.TemporaryDirectory() as tmp:
                output = os.path.join(tmp, "annotated_script.json")
                params = LLMGenParams(max_tokens=500, temperature=0.0, segmentation=segmentation)
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises((worker.PassExhausted, RuntimeError)):
                    # The run stops after the native checkpoint has been written.
                    worker.run_three_pass(self._stub_attribution_client([], fail_attribute=True), "m",
                                          source, params, 500, output_path=output, relocate_source_cuts=True)
                ckpt = json.loads(Path(worker.three_pass_checkpoint_path(output)).read_text(encoding="utf-8"))
                self.assertEqual(plan, ckpt["fingerprint"]["relocate_source_cuts"])
                self.assertEqual(has_parser, "auto_quote_parser" in ckpt["fingerprint"])

    def test_saved_plan_not_the_callers_flag_decides_the_parser_policy(self):
        # Review 1 N2: the policy comes from the plan the run will use. A caller
        # whose params.auto_quote_roles is stale cannot drop the parser field
        # from a fresh Auto receipt or skip the parser-change refusal.
        identity = quote_role_parser.get_parser_identity()
        stale = LLMGenParams(segmentation="auto", auto_quote_roles=False)
        self.assertEqual({"relocate_source_cuts": worker.AUTO_QUOTE_CUT_PLAN, "auto_quote_parser": identity},
                         worker.get_saved_plan_fields(True, params=stale))
        self.assertEqual(worker.AUTO_QUOTE_CUT_PLAN, worker.get_saved_cut_plan(True, params=stale))

        def create(**kwargs):
            raise AssertionError("no call may be dispatched")
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        receipt = {"spec": {"relocate_source_cuts": worker.AUTO_QUOTE_CUT_PLAN,
                            "auto_quote_parser": "spacy==3.7.0;en_core_web_sm==3.7.1"}}
        with self.assertRaisesRegex(RuntimeError, "quote-role parser changed after admission"):
            worker.run_three_pass(client, "m", f"{RADIO}{CARD} {QUOTE}", stale, 6000, run_spec_receipt=receipt)

    def test_mapping_controls_without_a_plan_use_their_policy_field(self):
        # Review 1 N1 and L2: get_interrupted_checkpoint_cut passes vars(params)
        # or the route's controls with no plan, so the Mapping branch reads the
        # policy from the auto_quote_roles field.
        on = {"segmentation": "auto", "quoted_must_be_spoken": True, "unquoted_must_be_narrator": True}
        self.assertEqual("grounded_v1", worker.get_segment_auto_quote_policy(dict(on, auto_quote_roles="grounded_v1")))
        self.assertFalse(worker.get_segment_auto_quote_policy(on))
        self.assertFalse(worker.get_segment_auto_quote_policy(dict(on, auto_quote_roles=False)))
        for label, controls in (
                ("auto", dict(on, auto_quote_roles=True)),
                ("auto_policy_off", dict(on, auto_quote_roles=False)),
                ("quotes", dict(on, segmentation="quotes", auto_quote_roles=True)),
                ("llm", dict(on, segmentation="llm", auto_quote_roles=True)),
                ("auto_quoted_off", dict(on, quoted_must_be_spoken=False, auto_quote_roles=True)),
                ("auto_unquoted_off", dict(on, unquoted_must_be_narrator=False, auto_quote_roles=True))):
            with self.subTest(label=label), \
                    patch_family(THREE_PASS_FAMILY, "get_checkpoint_segment_cut", return_value={"message": "cut"}), \
                    patch_family(THREE_PASS_FAMILY, "is_completed_prefix_matching", return_value=True) as matching:
                checkpoint = {"chunks_done": 1, "segmented": [], "stage": "segment"}
                worker.get_interrupted_checkpoint_cut([{"text": "One."}], checkpoint, controls)
                self.assertIs(label == "auto", matching.call_args.kwargs["auto_quote_roles"])

    def test_non_parser_modes_never_run_the_parser_when_a_chunk_is_split(self):
        # Review 1 N3: an old receipt's plan leaves params.auto_quote_roles set in
        # LLM mode or in Auto with a gate off. Their quote analyses ignore the
        # parser's spans, so an adaptive split must not run it.
        chunk = (f"{PARSED}{CARD} {QUOTE} {HEARD} "
                 + "The gallery lamps flickered gently along the wall. " * 20).strip()

        def create(**kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="not json"), finish_reason="stop")], usage=None)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        for label, params, expect_parser in (
                ("llm", LLMGenParams(segmentation="llm", auto_quote_roles=True, max_tokens=500), False),
                ("auto_quoted_off", LLMGenParams(segmentation="auto", quoted_must_be_spoken=False,
                                                 auto_quote_roles=True, max_tokens=500), False),
                ("auto_unquoted_off", LLMGenParams(segmentation="auto", unquoted_must_be_narrator=False,
                                                   auto_quote_roles=True, max_tokens=500), False),
                ("auto", LLMGenParams(segmentation="auto", auto_quote_roles=True, max_tokens=500), True)):
            first = worker.analyze_outer_quote_regions(
                chunk, auto_quote_roles=worker.get_segment_auto_quote_policy(params))
            for call in ("adaptive", "adaptive_unanalysed", "segment", "context"):
                calls = []
                original = quote_role_parser.get_report_verb_disagreement

                def spy(*args, **kwargs):
                    calls.append(args)
                    return original(*args, **kwargs)
                with self.subTest(label=label, call=call), \
                        patch.object(quote_role_parser, "get_report_verb_disagreement", side_effect=spy), \
                        contextlib.redirect_stdout(io.StringIO()) as out:
                    if call == "adaptive":
                        worker.segment_chunk_adaptively(client, "m", chunk, params, quote_analysis=first)
                        self.assertIn("Adaptive split", out.getvalue())
                    elif call == "adaptive_unanalysed":
                        worker.segment_chunk_adaptively(client, "m", chunk, params)
                        self.assertIn("Adaptive split", out.getvalue())
                    elif call == "segment":
                        worker.segment_chunk(client, "m", chunk, params, max_retries=1)
                    else:
                        worker.segment_chunk_with_context(client, "m", chunk, "", "", params, max_retries=1)
                    self.assertEqual(expect_parser, bool(calls))


    def test_admission_chunking_runs_the_parser_only_for_auto_with_both_gates(self):
        # Review 1 N3 (W5, W6): fitting a large target to the context analyses
        # each proposed piece. Auto with a gate off never reads the parser's
        # spans, so the layout is the same and the parser must not run.
        para = (f"{PARSED}{CARD} {QUOTE} {HEARD} "
                + "The gallery lamps flickered gently along the wall. " * 6).strip()
        source = "\n\n".join([para] * 40)

        def chunk(text, size, context, **gates):
            calls = []
            original = quote_role_parser.get_report_verb_disagreement

            def spy(*args, **kwargs):
                calls.append(args)
                return original(*args, **kwargs)
            params = LLMGenParams(segmentation="auto", context_length=context, max_tokens=300, **gates)
            with patch.object(quote_role_parser, "get_report_verb_disagreement", side_effect=spy):
                records = worker.get_segment_chunk_records(text, size, params, relocate_source_cuts=True)
            return records, len(calls)

        # The second layout moves a cut after "Rev." whose first piece does not
        # fit a 2880-token context, so each proposed piece is analysed. The Auto
        # prompt is longer than the gates-off prompt, so each sentence is longer
        # than that difference. Otherwise the prompt text alone moves the cut.
        sentence = ("Mira saw the dog sleeping by the old gate, and the lamp above the old gate, and the path "
                    "beside the old gate, and the river below the old gate, and the hills beyond the old gate. ")
        relocated = f"{PARSED}{CARD} {QUOTE} {HEARD} " + sentence * 9 + "Mira hurried past the Rev."
        with self.assertRaisesRegex(worker.TokenBudgetError, "Pass-1"):
            chunk(relocated + " Alder. Mira went home.", len(relocated), 1600)
        for label, text, size, context in (
                ("bounded", source, 40000, 4096),
                ("relocated_cut", relocated + " Alder. Mira went home.", len(relocated), 2880),
                # A chunk before the moved cut is read only for its quote depth.
                ("later_relocated_cut", f"{PARSED}{CARD} {QUOTE} {HEARD}\n\n{relocated} Alder. Mira went home.",
                 len(relocated), 2880)):
            auto_records, auto_calls = chunk(text, size, context)
            self.assertGreater(len(auto_records), 1)
            self.assertGreater(auto_calls, 0)
            for gates in ({"quoted_must_be_spoken": False}, {"unquoted_must_be_narrator": False}):
                with self.subTest(label, **gates):
                    records, calls = chunk(text, size, context, **gates)
                    self.assertEqual(0, calls)
                    if label == "bounded":
                        # With either quote gate off, Pass 2 forecasting cannot split
                        # unresolved chunks on quote marks, so binary sizing may need
                        # smaller chunks than the both-gates layout to fit Pass 2.
                        self.assertGreaterEqual(len(records), len(auto_records))
                        self.assertEqual(
                            "\n\n".join(r["text"] for r in auto_records),
                            "\n\n".join(r["text"] for r in records),
                        )
                    else:
                        self.assertEqual(auto_records, records)


    def test_native_checkpoint_upgrade_keeps_its_inert_parser_field(self):
        # Review 1 L1, upgrade step: a native failure becomes a legacy_runtime
        # receipt only when the rebuilt identity equals its checkpoint's.
        from routers import script

        old_parser = "spacy==3.7.0;en_core_web_sm==3.7.1"
        new_parser = "spacy==3.9.0;en_core_web_sm==3.9.0"
        for segmentation in ("quotes", "auto"):
            with self.subTest(segmentation=segmentation):
                _, source, _, _ = self._route_fixture(
                    self._quotes_two_chunk_source(), segmentation=segmentation, chunk_size=500)
                prepared = source.read_text(encoding="utf-8")
                captured = {"book_token": "fixture-book", "source_sha256": "0" * 64}

                def upgrade(parser, identity=None):
                    with patch_family(THREE_PASS_FAMILY, "get_parser_identity", return_value=parser):
                        return script.resolve_authoritative_run_spec(
                            prepared, str(source), {}, captured, "1" * 32, legacy_runtime=True,
                            native_plan=worker.AUTO_QUOTE_CUT_PLAN, native_identity=identity)["fingerprint"]

                current = upgrade(old_parser)
                if segmentation == "quotes":
                    self.assertNotIn("auto_quote_parser", current)
                    # A checkpoint written before #2733 holds the field. One
                    # written after it does not, and must not gain one.
                    old_checkpoint = dict(current, auto_quote_parser=old_parser)
                    for parser in (old_parser, new_parser):
                        self.assertEqual(old_checkpoint, upgrade(parser, old_checkpoint))
                        self.assertEqual(current, upgrade(parser, current))
                    self.assertNotEqual(old_checkpoint, upgrade(old_parser, dict(current, auto_quote_parser=1)))
                else:
                    self.assertEqual(old_parser, current["auto_quote_parser"])
                    self.assertEqual(current, upgrade(old_parser, current))
                    self.assertNotEqual(current, upgrade(new_parser, current))


    def test_legacy_recovery_readers_rebuild_from_the_checkpoint_identity(self):
        # Review 1 L1: both readers of an unreceipted native checkpoint pass its
        # plan and its saved fingerprint, so its inert parser field carries over.
        from routers import script

        class Rebuilt(Exception):
            pass

        fingerprint = {"relocate_source_cuts": worker.AUTO_QUOTE_CUT_PLAN,
                       "auto_quote_parser": "spacy==3.7.0;en_core_web_sm==3.7.1"}
        checkpoint = {"stage": "segment", "chunks_done": 1, "segmented": [], "fingerprint": fingerprint}
        state = {"input_file_path": "book.txt", "script_generation_input_file": "book.txt",
                 "script_generation_run_id": "1" * 32, "script_generation_options": {},
                 "script_generation_selection": {"source_sha256": "0" * 64, "book_token": "fixture-book"}}
        with tempfile.TemporaryDirectory() as tmp, \
                patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", os.path.join(tmp, "annotated_script.json")), \
                patch_family(SCRIPT_ROUTER_FAMILY, "_strict_artifact"), \
                patch.object(ruijerd_script_recovery_admission, "_ensure_checkpoint_admission_shape"), \
                patch.object(ruijerd_script_recovery_admission, "_ensure_current_recovery_selection"), \
                patch_family(SCRIPT_ROUTER_FAMILY, "get_prepared_source", return_value=("Text.", None)), \
                patch_family(SCRIPT_ROUTER_FAMILY, "resolve_authoritative_run_spec", side_effect=Rebuilt) as rebuild:
            with self.assertRaises(Rebuilt):
                script._get_interrupted_legacy_cut(checkpoint, state)
            with self.assertRaises(Rebuilt):
                ruijerd_script_recovery_admission._get_verified_recovery_source(state, None, legacy_runtime=True,
                                                     native_checkpoint=checkpoint)
        for call in rebuild.call_args_list:
            self.assertTrue(call.kwargs["legacy_runtime"])
            self.assertEqual(worker.AUTO_QUOTE_CUT_PLAN, call.kwargs["native_plan"])
            self.assertIs(fingerprint, call.kwargs["native_identity"])
        self.assertEqual(2, rebuild.call_count)



# A native worker as main ran it before #2733: the plan fields ignore the
# quote mode, so a Quotes checkpoint records the parse-agreement plan and the
# parser. Pass 2 then fails, which leaves a native failure to upgrade.
_PRE_2733_NATIVE_WORKER = """
from contextlib import ExitStack
from unittest.mock import patch

import three_pass_generate as worker
from tests import test_recovery_validation_matrix as fixtures

fields = worker.get_saved_plan_fields
with ExitStack() as stack:
    stack.enter_context(patch.object(worker, 'ensure_ideal_settings', return_value=(None, {}, 'offline')))
    stack.enter_context(patch.object(worker, 'get_saved_plan_fields',
                                     side_effect=lambda plan, params=None: fields(plan)))
    worker.main(client_factory=fixtures._factory(fixtures._payloads(), fail=('attribute',)))
"""


class Pre2733NativeUpgradeTests(unittest.TestCase):
    def test_pre_2733_native_quotes_failure_upgrades_and_resumes(self):
        # Review 1 L1, upgrade step, through the real routes.
        from utils import atomic_json_write
        from tests import test_review12_regressions as children
        from tests import test_review14_regressions as gap
        from tests import test_review15_regressions as http

        case = http.Review15Regressions()
        self.addCleanup(case.doCleanups)
        case._harness(gap.fixtures.SOURCE)
        h = case.h
        h.config["generation"]["three_pass_segmentation"] = "quotes"
        atomic_json_write(h.config, h.root / "config.json")
        legacy = h.admit_legacy() + ["--relocate-source-cuts"]
        failed = children.Review12Regressions()._child(h, _PRE_2733_NATIVE_WORKER, legacy[3:])
        self.assertEqual(1, failed.returncode, failed.stdout + failed.stderr)
        checkpoint = gap.script.get_current_generation_checkpoint()
        self.assertEqual("attribute_failed", checkpoint["stage"])
        self.assertEqual(worker.AUTO_QUOTE_CUT_PLAN, checkpoint["fingerprint"]["relocate_source_cuts"])
        self.assertEqual(quote_role_parser.get_parser_identity(), checkpoint["fingerprint"]["auto_quote_parser"])
        self.assertFalse(case.receipt.exists())

        recovery = case._get("recovery")
        self.assertEqual(200, recovery.status_code, recovery.text)
        self.assertTrue(recovery.json()["recoverable"], recovery.text)
        response = case._post("retry")
        self.assertEqual(200, response.status_code, response.text)
        receipt = gap.script.run_spec_receipt.load_receipt(h.root)
        self.assertTrue(receipt["spec"]["legacy_runtime"])
        self.assertEqual(checkpoint["fingerprint"], receipt["fingerprint"])
        # The upgraded receipt keeps the parser in its fingerprint only. Pass 2
        # fails again, and a second Retry must still verify it (#2754).
        self.assertNotIn("auto_quote_parser", receipt["spec"])
        self.assertIn("auto_quote_parser", receipt["fingerprint"])
        command = case.dispatched.call_args.args[0]
        failed_again = children.Review12Regressions()._child(
            h, gap._WORKER, ["attribute", "settled", *command[3:]])
        self.assertEqual(1, failed_again.returncode, failed_again.stdout + failed_again.stderr)
        self.assertEqual("attribute_failed", gap.script.get_current_generation_checkpoint()["stage"])
        recovery = case._get("recovery")
        self.assertEqual(200, recovery.status_code, recovery.text)
        self.assertTrue(recovery.json()["recoverable"], recovery.text)
        response = case._post("retry")
        self.assertEqual(200, response.status_code, response.text)
        command = case.dispatched.call_args.args[0]
        resumed = children.Review12Regressions()._child(h, gap._WORKER, ["", "settled", *command[3:]])
        self.assertEqual(0, resumed.returncode, resumed.stdout + resumed.stderr)
        self.assertEqual("done", gap.script.get_current_generation_checkpoint()["stage"])


if __name__ == "__main__":
    unittest.main()

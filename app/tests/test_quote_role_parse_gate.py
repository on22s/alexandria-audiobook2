"""#2625: Auto's quote roles accept a reporting clause only when the rules and a parse agree.

The fresh policy reads each candidate reporting aside with report_subject_v1's
hand-written grammar and with an en_core_web_sm dependency parse. Auto keeps
its decision only when both pick the same matrix report verb token. Any
disagreement, a parse with no verbal ROOT, or no parser at all leaves the
quote to Pass 2, the way an ambiguous reading already is.
"""
import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pass_quality as pq
import quote_role_parser
import three_pass_generate as worker
from generate_script import LLMGenParams

APP = Path(__file__).resolve().parent.parent
CLAUSES = json.loads((APP / "tests" / "fixtures" / "quote_role_gate_clauses.json").read_text(encoding="utf-8"))["clauses"]

CARD = "Only four words appeared on the only card. The attendants read:"
RADIO = "The brass radio repeated a separate warning today. "
QUOTE = "“Shut the east gate!”"
HEARD = "Those distinct words were audible in the gallery today."
# sm parses this subject with a nominal ROOT ("guide"), so the parse has no verb.
UNPARSED = "As the guide we never trusted disputed just then, the brass radio played a warning. "
PARSED = "As the hotly disputed memo suggested just then, the brass radio played a warning. "


def get_fresh_reading(clause):
    """The fresh policy's rules reading: report_subject_v1 with the longer report list."""
    return pq._get_auto_predicate_qualifier_reading(
        clause, qualifier_policy=pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, report_verbs=pq._AUTO_FRESH_QUALIFIER_VERB)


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

    def test_only_the_known_inherited_miss_is_decided_wrongly(self):
        wrong = [case["clause"] for case in CLAUSES
                 if isinstance(case["gate"], bool) and case["gate"] != case["label"]]
        # The tail grammar has no "fortnight"; the rules and the parse agree on "surmised".
        self.assertEqual(["as the archivist had surmised a fortnight earlier"], wrong)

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
        # With no verb in the bare or the "as" parse there is no report to miss.
        # The last is an inherited known miss (label True, unchanged since round
        # 27): "according to" opens a qualifier only at the start of the aside.
        for clause in ("the answer", "the old one", "as far as the gate", "the answer according to Harrow"):
            with self.subTest(verbless=clause):
                self.assertIs(False, get_gate_verdict(clause))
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
        # confirm, and the subject-shape misreadings cannot reach them.
        lead = re.compile(r"(?:according\s+to|(?:only\s+)?if|as\s+(?:soon|early|quickly)\s+as|as\s+of|"
                          r"while|which|after|although|because)\b")
        decided = [case for case in CLAUSES if get_fresh_reading(case["clause"])[1] is None]
        self.assertEqual(25, len(decided))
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
                                ("as quick as a hare", False), ("as of noon", False), ("when the bell rang", False)):
            with self.subTest(clause=clause), parser_load_failure(), contextlib.redirect_stdout(io.StringIO()):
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
        self.assertIn("depends on the verb of a reporting clause is left to Pass 2", out.getvalue())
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
        self.assertEqual(rules, gated)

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
        self.assertIn("Step 1: chunk 1: Auto left 1 quote(s) to Pass 2 (parse gate: no_parse_verb 1)", log.getvalue())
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


class ParseGatePolicyTests(unittest.TestCase):
    def test_the_requirements_pin_the_parser_the_policy_records(self):
        requirements = (APP / "requirements.txt").read_text(encoding="utf-8")
        spacy = re.search(r"^spacy==(\S+)$", requirements, re.M)[1]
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
            with patch.object(worker, "get_parser_identity", return_value=old_parser), \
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


if __name__ == "__main__":
    unittest.main()

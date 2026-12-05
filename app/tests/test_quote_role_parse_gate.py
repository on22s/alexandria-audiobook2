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
        rules = {case["clause"]: pq._get_auto_predicate_qualifier_reading(
            case["clause"], qualifier_policy=pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES) for case in CLAUSES}
        abstained = [case for case in CLAUSES if isinstance(case["gate"], str)]
        self.assertGreaterEqual(len(abstained), 15)
        self.assertTrue(all(rules[case["clause"]][1] is not None for case in abstained))
        reasons = {case["gate"] for case in abstained}
        self.assertEqual({"abstain:no_parse_verb", "abstain:disagree"}, reasons)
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
        gated = [verdict for verdict, case in zip(verdicts, CLAUSES) if pq._get_auto_predicate_qualifier_reading(
            case["clause"], qualifier_policy=pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES)[1] is not None]
        self.assertGreater(len(gated), 200)
        self.assertEqual({"abstain:parser_unavailable"}, set(gated))
        self.assertEqual(1, out.getvalue().count("parser is unavailable"))
        self.assertIn("left to Pass 2", out.getvalue())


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


if __name__ == "__main__":
    unittest.main()

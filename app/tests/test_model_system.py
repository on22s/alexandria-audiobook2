"""Step 1 model SYSTEM labels (#3130). Synthetic source and fixture replies only."""
import contextlib
import hashlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import assume, example, given, seed, strategies as st

import book_state_transaction
import bracket_roles
import compact_pass1
import three_pass_generate as tp
import three_pass_run_spec
from pass_quality import get_system_quote_analysis, is_completed_prefix_matching
from routers import script, scripts_library, voices
from tests import bracket_roles_support as support
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests import test_bracket_roles as brackets
from tests import test_bracket_setup_js as setup
from tests import test_ui_api_error_js as ui
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads
from utils import atomic_json_write
import ruijerd_script_recovery_admission
from tests.script_router_family import NO_CAST_YET, SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY


def setUpModule():
    """Log every pipeline run into a temporary folder, as test_bracket_roles does (#4432)."""
    brackets.setUpModule()


def get_rows(*pairs):
    return [{"type": kind, "text": text} for kind, text in pairs]


SOURCE = '[Listen!]\n\n[New skill.]\n\nLevel up!\n\n“Ready?” Mara asked.'
REPLY = get_rows(("SPOKEN", "[Listen!]"), ("SYSTEM", "[New skill.]"), ("SYSTEM", "Level up!"),
                 ("SPOKEN", "Ready?"), ("NARRATOR", "Mara asked."))
ROLES = {"square": "speech"}


class ResponseLogTests(brackets.ResponseLogTests):
    """The same check for the runs of this module."""


class ModelSystemTests(unittest.TestCase):
    def test_literal_straight_mark_does_not_supply_a_spaced_closer(self):
        for message in ('HP "+10', "HP +10"):
            source = f'now," he said.\n\n{message}\n\nBob said, "Now."\n\n“Stop!” Bob said. “Who\'s there?”'
            rows = get_rows(("SPOKEN", "now,"), ("NARRATOR", "he said."), ("SYSTEM", message),
                            ("NARRATOR", "Bob said,"), ("SPOKEN", "Now."), ("SPOKEN", "Stop!"),
                            ("NARRATOR", "Bob said."), ("SPOKEN", "Who's there?"))
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)
                analysis = list(tp.iter_chunk_quote_analyses(
                    ['Bob turned. "Listen to me', source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
                with self.subTest(message=message, mode=mode):
                    self.assertTrue(tp.validate_segment_for_params(source, rows, params, analysis)["passed"])
                    # At admitted depth 1, `"` before `Now.` is an opener, not a closer.
                    retyped = [*rows[:3], dict(rows[3], type="SYSTEM"), *rows[4:]]
                    self.assertTrue(tp.validate_segment_for_params(source, retyped, params, analysis)["passed"])
                    swallowed = [*rows[:3], {"type": "SYSTEM", "text": 'Bob said, "'}, *rows[4:]]
                    report = tp.validate_segment_for_params(source, swallowed, params, analysis)
                    self.assertIn("segment_text_mismatch", [f["code"] for f in report["findings"]])
                    if '"' in message:
                        dropped = [*rows[:2], {"type": "SYSTEM", "text": "HP +10"}, *rows[3:]]
                        report = tp.validate_segment_for_params(source, dropped, params, analysis)
                        self.assertIn("segment_text_mismatch", [f["code"] for f in report["findings"]])

    def test_silent_characters_before_a_literal_mark_keep_word_positions(self):
        # A soft hyphen, a word joiner or a decomposed accent folds away in the
        # word count. The mark must still be found, and pairs read at the same offsets.
        for said in ("sa\u00addid", "sa\u2060id", "sa\u0301id"):
            for level in ("Level", "Le\u00advel", "Le\u0301vel"):
                for opener, closer, mark in (("„", "“", "”"), ("«", "»", "»")):
                    source = f"now,{closer} he {said}.\n\nMara read it. {mark}{level} up."
                    prefix = [("SPOKEN", "now,"), ("NARRATOR", f"he {said}."), ("NARRATOR", "Mara read it.")]
                    for mode in ("llm", "lexical", "auto"):
                        params = support.get_params(mode, model_system=True)
                        analysis = list(tp.iter_chunk_quote_analyses(
                            [f"Bob turned. {opener}Listen to me", source],
                            auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
                        with self.subTest(said=said, level=level, mark=mark, mode=mode):
                            report = tp.validate_segment_for_params(
                                source, get_rows(*prefix, ("SYSTEM", f"{mark}{level} up.")), params, analysis)
                            self.assertTrue(report["passed"], report["findings"])
                            report = tp.validate_segment_for_params(
                                source, get_rows(*prefix, ("SYSTEM", f"{level} up.")), params, analysis)
                            self.assertIn("segment_text_mismatch", [f["code"] for f in report["findings"]])
        # The same characters inside the SYSTEM row, before its own mark.
        for fold in (chr(0xad), chr(0x2060), chr(0x301)):
            source = f"now,» he said.\n\nMa{fold}ra read it. »Level up."
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)
                analysis = list(tp.iter_chunk_quote_analyses(
                    ["Bob turned. «Listen to me", source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
                with self.subTest(row_fold=hex(ord(fold)), mode=mode):
                    for text, valid in ((f"Ma{fold}ra read it. »Level up.", True), (f"Ma{fold}ra read it. Level up.", False)):
                        reply = get_rows(("SPOKEN", "now,"), ("NARRATOR", "he said."), ("SYSTEM", text))
                        self.assertEqual(valid, tp.validate_segment_for_params(source, reply, params, analysis)["passed"])
        # A whole-message pair after folded characters is read at its folded offsets,
        # with the same verdicts as the plain spelling.
        for message, closer in (("“Level up.”", " Bob nodded."), ("“Level up”.", " Bob nodded.")):
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)
                verdicts = {}
                for said in ("said", "sa\u00addid", "sa\u0301id"):
                    source = f"Mara {said}.\n\n{message}{closer}"
                    for text in (message, "Level up."):
                        reply = get_rows(("NARRATOR", f"Mara {said}."), ("SYSTEM", text), ("NARRATOR", closer.strip()))
                        verdicts.setdefault(text, set()).add(
                            tp.validate_segment_for_params(source, reply, params)["passed"])
                with self.subTest(message=message, mode=mode):
                    self.assertEqual({"Level up.": {True}, message: {False}}, verdicts)

    def test_analysis_without_recorded_pairs_is_read_at_its_admitted_depth(self):
        # An analysis built outside analyze_outer_quote_regions has no pair record.
        # It is read once, at its own carried depth, with the same verdicts.
        source = "now,“ he said.\n\nMara read it. ” Level up."
        prefix = [("SPOKEN", "now,"), ("NARRATOR", "he said."), ("NARRATOR", "Mara read it.")]
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            analysis = list(tp.iter_chunk_quote_analyses(
                ["Bob turned. „Listen to me", source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
            bare = {key: value for key, value in analysis.items()
                    if key not in ("outer_quote_pairs", "outer_quote_closers")}
            for reading in (analysis, bare):
                with self.subTest(mode=mode, recorded=reading is analysis):
                    report = tp.validate_segment_for_params(
                        source, get_rows(*prefix, ("SYSTEM", "” Level up.")), params, reading)
                    self.assertTrue(report["passed"], report["findings"])
                    report = tp.validate_segment_for_params(
                        source, get_rows(*prefix, ("SYSTEM", "Level up.")), params, reading)
                    self.assertIn("segment_text_mismatch", [f["code"] for f in report["findings"]])

    def test_continued_system_message_drops_each_paragraph_opener(self):
        for opener, closer in (("“", "”"), ('"', '"')):
            source = f"Bob nodded.\n\n{opener}Level up.\n\n{opener}Skill gained.{closer}\n\nShe ran."
            replies = {
                "split": (True, [("SYSTEM", "Level up."), ("SYSTEM", "Skill gained.")]),
                "merged": (True, [("SYSTEM", "Level up.\n\nSkill gained.")]),
                "last keeps its pair": (False, [("SYSTEM", "Level up."), ("SYSTEM", f"{opener}Skill gained.{closer}")]),
                "words joined": (False, [("SYSTEM", "Level up. Skill gained")]),
            }
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)
                for name, (valid, middle) in replies.items():
                    reply = get_rows(("NARRATOR", "Bob nodded."), *middle, ("NARRATOR", "She ran."))
                    with self.subTest(opener=opener, mode=mode, reply=name):
                        report = tp.validate_segment_for_params(source, reply, params)
                        self.assertEqual(valid, report["passed"], report["findings"])

    def test_spaced_carried_closer_stays_with_the_speech_before_a_system_message(self):
        for opener, closer in (("“", "”"), ("„", "“")):
            source = f"now {closer} Level up.\n\nShe ran."
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)
                analysis = list(tp.iter_chunk_quote_analyses(
                    [f"Bob turned. {opener}Listen to me", source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
                reply = get_rows(("SPOKEN", "now"), ("SYSTEM", "Level up."), ("NARRATOR", "She ran."))
                with self.subTest(opener=opener, mode=mode):
                    report = tp.validate_segment_for_params(source, reply, params, analysis)
                    self.assertTrue(report["passed"], report["findings"])

    def test_in_paragraph_system_message_keeps_unpaired_closer_after_german_carried_speech(self):
        previous = "Bob turned. „Listen to me"
        for middle, middle_rows in (("", []), ("\n\n“Go home!”", [("SPOKEN", "Go home!")])):
            source = f"now,“ he said.{middle}\n\nMara read it. ”Level up."
            prefix = [("SPOKEN", "now,"), ("NARRATOR", "he said."), *middle_rows, ("NARRATOR", "Mara read it.")]
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)
                analysis = list(tp.iter_chunk_quote_analyses(
                    [previous, source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
                with self.subTest(mode=mode, middle=bool(middle)):
                    faithful = get_rows(*prefix, ("SYSTEM", "”Level up."))
                    self.assertTrue(tp.validate_segment_for_params(source, faithful, params, analysis)["passed"])
                    dropped = get_rows(*prefix, ("SYSTEM", "Level up."))
                    report = tp.validate_segment_for_params(source, dropped, params, analysis)
                    self.assertFalse(report["passed"])
                    self.assertIn("segment_text_mismatch", [f["code"] for f in report["findings"]])
        # After a carried restart, a later stray closer stays with its SYSTEM row too.
        for restart_src, msg in (
                ("The door shut. 「Fine.」 she said.\n\nMara read it. 」Level up.", "」Level up."),
                ("The door shut. 「Fine.」 she said.\n\nMara read it. 」 Level up.", "」 Level up.")):
            restart_prefix = [("NARRATOR", "The door shut."), ("SPOKEN", "Fine."), ("NARRATOR", "she said."),
                              ("NARRATOR", "Mara read it.")]
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)
                analysis = list(tp.iter_chunk_quote_analyses(
                    ["「Go home.", restart_src], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
                with self.subTest(mode=mode, restart=restart_src):
                    self.assertTrue(tp.validate_segment_for_params(
                        restart_src, get_rows(*restart_prefix, ("SYSTEM", msg)), params, analysis)["passed"])
                    report = tp.validate_segment_for_params(
                        restart_src, get_rows(*restart_prefix, ("SYSTEM", "Level up.")), params, analysis)
                    self.assertIn("segment_text_mismatch", [f["code"] for f in report["findings"]])
        # Without a restart, a closer glued directly to the next word still stays with its SYSTEM row.
        glued_src = "now and\n\nMara read it. ”Level up."
        glued_prefix = [("SPOKEN", "now and"), ("NARRATOR", "Mara read it.")]
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            analysis = list(tp.iter_chunk_quote_analyses(
                ["Bob turned. “Listen to me", glued_src], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
            with self.subTest(mode=mode, glued=True):
                self.assertTrue(tp.validate_segment_for_params(
                    glued_src, get_rows(*glued_prefix, ("SYSTEM", "”Level up.")), params, analysis)["passed"])
                report = tp.validate_segment_for_params(
                    glued_src, get_rows(*glued_prefix, ("SYSTEM", "Level up.")), params, analysis)
                self.assertIn("segment_text_mismatch", [f["code"] for f in report["findings"]])

    def test_merged_system_row_with_misprinted_closer_matches_masked_chunk(self):
        cases = (
            ("Skill “Dash acquired.“\n\nBob said: “Stop!”", "Skill  Dash acquired. \n\nBob said: “Stop!”",
             "Stop!", None),
            ("Skill “Dash acquired.“\n\nBob said: [Stop!]", "Skill  Dash acquired. \n\nBob said: [Stop!]",
             "[Stop!]", ROLES),
        )
        for raw_src, clean_src, spoken, roles in cases:
            unmerged_raw = get_rows(("SYSTEM", "Skill “Dash acquired.“"), ("NARRATOR", "Bob said:"), ("SPOKEN", spoken))
            unmerged_clean = get_rows(("SYSTEM", "Skill  Dash acquired."), ("NARRATOR", "Bob said:"), ("SPOKEN", spoken))
            merged_raw = get_rows(("SYSTEM", "Skill “Dash acquired.“\n\nBob said:"), ("SPOKEN", spoken))
            merged_clean = get_rows(("SYSTEM", "Skill  Dash acquired. \n\nBob said:"), ("SPOKEN", spoken))
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True, bracket_roles=roles)
                policy = tp.get_segment_auto_quote_policy(params)
                raw_a = next(tp.iter_chunk_quote_analyses([raw_src], auto_quote_roles=policy, bracket_roles=roles))
                clean_a = next(tp.iter_chunk_quote_analyses([clean_src], auto_quote_roles=policy, bracket_roles=roles))
                for name, r_rows, c_rows in (("unmerged", unmerged_raw, unmerged_clean),
                                             ("merged", merged_raw, merged_clean)):
                    with self.subTest(mode=mode, roles=roles, name=name):
                        expected = tp.validate_segment_for_params(clean_src, c_rows, params, clean_a)["passed"]
                        report = tp.validate_segment_for_params(raw_src, r_rows, params, raw_a)
                        self.assertTrue(expected)
                        self.assertTrue(report["passed"], report["findings"])
        # Mirror: a blank line before a misprinted opener inside a merged row must not pair it either.
        mirror_raw = "Mara waited.\n\n”Level up.”\n\nBob said: [Stop!]"
        mirror_clean = "Mara waited.\n\n Level up. \n\nBob said: [Stop!]"
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True, bracket_roles=ROLES)
            policy = tp.get_segment_auto_quote_policy(params)
            raw_a = next(tp.iter_chunk_quote_analyses([mirror_raw], auto_quote_roles=policy, bracket_roles=ROLES))
            clean_a = next(tp.iter_chunk_quote_analyses([mirror_clean], auto_quote_roles=policy, bracket_roles=ROLES))
            r_rows = get_rows(("SYSTEM", "Mara waited.\n\n”Level up.”"), ("NARRATOR", "Bob said:"), ("SPOKEN", "[Stop!]"))
            c_rows = get_rows(("SYSTEM", "Mara waited.\n\n Level up."), ("NARRATOR", "Bob said:"), ("SPOKEN", "[Stop!]"))
            with self.subTest(mode=mode, mirror=True):
                self.assertTrue(tp.validate_segment_for_params(mirror_clean, c_rows, params, clean_a)["passed"])
                report = tp.validate_segment_for_params(mirror_raw, r_rows, params, raw_a)
                self.assertTrue(report["passed"], report["findings"])

    def test_opened_speech_system_row_matches_straight_and_curly(self):
        for opener, closer in (('"', '"'), ("“", "”")):
            for lead, lead_rows, modes in (
                    ("Bob nodded.", [("NARRATOR", "Bob nodded.")], ("llm", "lexical", "auto")),
                    ("The sign read “Closed” in red.", [("NARRATOR", "The sign read “Closed” in red.")], ("auto",))):
                continued = f"{lead}\n\n{opener}Level up.\n\n{opener}Stop!{closer} Bob said."
                unclosed = f"{lead}\n\n{opener}Level up.\n\nShe ran."
                for mode in modes:
                    params = support.get_params(mode, model_system=True)
                    policy = tp.get_segment_auto_quote_policy(params)
                    cont_a = next(tp.iter_chunk_quote_analyses([continued], auto_quote_roles=policy))
                    unc_a = next(tp.iter_chunk_quote_analyses([unclosed], auto_quote_roles=policy))
                    with self.subTest(opener=opener, lead=lead, mode=mode):
                        for text, valid in ((f"{opener}Level up.", True), ("Level up.", True), ("Level up", False)):
                            rows = get_rows(*lead_rows, ("SYSTEM", text), ("SPOKEN", "Stop!"), ("NARRATOR", "Bob said."))
                            report = tp.validate_segment_for_params(continued, rows, params, cont_a)
                            self.assertEqual(valid, report["passed"], (text, report["findings"]))
                        for text, valid in ((f"{opener}Level up.", True), ("Level up.", False)):
                            rows = get_rows(*lead_rows, ("SYSTEM", text), ("NARRATOR", "She ran."))
                            report = tp.validate_segment_for_params(unclosed, rows, params, unc_a)
                            self.assertEqual(valid, report["passed"], (text, report["findings"]))

    def test_restart_narrowing_applies_only_to_replies_with_a_system_row(self):
        previous = "„Geh nach Hause."
        source = "Die Tür fiel zu. „Komm“, rief sie.\n\nFähigkeit Sprint erhalten.\n\nSie lief."
        base = [("NARRATOR", "Die Tür fiel zu."), ("SPOKEN", "Komm"), ("NARRATOR", ", rief sie.")]
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            analysis = list(tp.iter_chunk_quote_analyses(
                [previous, source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
            with self.subTest(mode=mode):
                self.assertIn("carried_speech_restart", analysis)
                with_system = get_rows(*base, ("SYSTEM", "Fähigkeit Sprint erhalten."), ("SPOKEN", "Sie lief."))
                with_narrator = get_rows(*base, ("NARRATOR", "Fähigkeit Sprint erhalten."), ("SPOKEN", "Sie lief."))
                self.assertFalse(tp.validate_segment_for_params(source, with_system, params, analysis)["passed"])
                expected = tp.validate_segment_for_params(
                    source, with_narrator, support.get_params(mode, model_system=False), analysis)["passed"]
                self.assertEqual(expected, tp.validate_segment_for_params(source, with_narrator, params, analysis)["passed"])
                self.assertTrue(expected)

    def test_restart_keeps_later_unfinished_speech_uncertainty(self):
        previous = "“Go home."
        source = "The door shut. “Come,” she said.\n\nSkill Dash acquired.\n\n“Stay here.\n\nShe ran."
        prefix = [("NARRATOR", "The door shut."), ("SPOKEN", "Come,"), ("NARRATOR", "she said."),
                  ("SYSTEM", "Skill Dash acquired."), ("SPOKEN", "Stay here.")]
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            analysis = list(tp.iter_chunk_quote_analyses(
                [previous, source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
            with self.subTest(mode=mode):
                self.assertIn("carried_speech_restart", analysis)
                for tail_kind in ("NARRATOR", "SPOKEN"):
                    reply = get_rows(*prefix, (tail_kind, "She ran."))
                    report = tp.validate_segment_for_params(source, reply, params, analysis)
                    self.assertTrue(report["passed"], (tail_kind, report["findings"]))

    def test_dash_line_keeps_interior_dashes_and_strips_two_char_separators(self):
        weak_sep = "— Stop! -- Bob said."
        self.assertEqual([0, 8, 9], tp.analyze_outer_quote_regions(weak_sep)["dialogue_dashes"])
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            with self.subTest(mode=mode):
                reply = get_rows(("SPOKEN", "Stop!"), ("SYSTEM", "Bob said."))
                self.assertTrue(tp.validate_segment_for_params(weak_sep, reply, params)["passed"])
                two_gaps = "— Stop—now! — Bob said. — Wait."
                good = get_rows(("SYSTEM", "Stop—now!"), ("NARRATOR", "Bob said."), ("SPOKEN", "Wait."))
                dropped = get_rows(("SYSTEM", "Stop now!"), ("NARRATOR", "Bob said."), ("SPOKEN", "Wait."))
                self.assertTrue(tp.validate_segment_for_params(two_gaps, good, params)["passed"])
                self.assertFalse(tp.validate_segment_for_params(two_gaps, dropped, params)["passed"])

    def test_auto_reply_spans_read_masked_source_for_hint_context(self):
        source = "The sign read “Closed” in red.\n\nMara saw Skill Dash” “Hero” today."
        reply = get_rows(("NARRATOR", "The sign read “Closed” in red."),
                         ("SYSTEM", "Mara saw Skill Dash”"),
                         ("NARRATOR", "“Hero” today."))
        params = support.get_params("auto", model_system=True)
        analysis = tp.get_segment_analysis(source, params)
        report = tp.validate_segment_for_params(source, reply, params, analysis)
        self.assertTrue(report["passed"], report["findings"])
        saved = bracket_roles.get_model_system_rows(reply)
        self.assertTrue(is_completed_prefix_matching(saved, [source], 1, auto_quote_roles=True, model_system=True))
        client, _ = support.make_client(reply)
        rows = tp.segment_chunk(client, "m", source, params, max_retries=0, quote_analysis=analysis)
        self.assertEqual(reply, rows)

    def test_lexical_mode_reclassifies_narrated_terms_after_literal_opener(self):
        source = "Skill “Dash acquired.\n\nThe word “Closed” meant danger."
        params = support.get_params("lexical", model_system=True)
        analysis = tp.classify_lexical_quote_regions(source, tp.analyze_outer_quote_regions(source))
        good = get_rows(("SYSTEM", "Skill “Dash acquired."), ("NARRATOR", "The word"),
                        ("NARRATOR", "Closed"), ("NARRATOR", "meant danger."))
        wrong = get_rows(("SYSTEM", "Skill “Dash acquired."), ("NARRATOR", "The word"),
                         ("SPOKEN", "Closed"), ("NARRATOR", "meant danger."))
        self.assertTrue(tp.validate_segment_for_params(source, good, params, analysis)["passed"])
        self.assertFalse(tp.validate_segment_for_params(source, wrong, params, analysis)["passed"])

    def test_literal_mark_preserves_html_hints_and_roles(self):
        source = "<Menu>\n\n<Map>\n\nSkill “Dash acquired.\n\n“Run!”"
        reply = get_rows(("NARRATOR", "<Menu>"), ("NARRATOR", "<Map>"),
                         ("SYSTEM", "Skill “Dash acquired."), ("SPOKEN", "Run!"))
        roles = {"angle": "speech"}
        params = support.get_params("auto", bracket_roles=roles, model_system=True)
        analysis = tp.get_segment_analysis(source, params)
        self.assertTrue(analysis.get("html_hints"))
        view = get_system_quote_analysis(source, reply, analysis, auto_quote_roles=True)
        self.assertEqual(roles, view.get("html_roles"))
        self.assertEqual(analysis["html_hints"], view.get("html_hints"))

    def test_introduced_character_check_uses_masked_source(self):
        source = "Notice “Alpha ” ok.\n\nOne two three four Alpha five six seven."
        reply = get_rows(("SYSTEM", "Notice “Alpha"), ("SYSTEM", "” ok."),
                         ("NARRATOR", "One two three four Alpha Alpha Alpha five six seven."))
        report = tp.validate_segment_for_params(source, reply, support.get_params("llm", model_system=True))
        self.assertNotIn("source_unsupported_duplicate", [f["code"] for f in report["findings"]])

    def test_system_row_pair_test_includes_leading_word_context(self):
        import pass_quality
        self.assertEqual({}, pass_quality._get_system_literal_marks(
            "Skill ‘Dash’ acquired.", get_rows(("SYSTEM", "Skill ‘Dash’ acquired."))))
        source = '6" wide and "tall"\n\nShe ran.'
        reply = get_rows(("SYSTEM", '6" wide and "tall"'), ("NARRATOR", "She ran."))
        flipped = get_rows(("SYSTEM", '6" wide and "tall"'), ("SPOKEN", "She ran."))
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            with self.subTest(mode=mode):
                report = tp.validate_segment_for_params(source, reply, params)
                self.assertTrue(report["passed"], report["findings"])
                self.assertFalse(tp.validate_segment_for_params(source, flipped, params)["passed"])

    def test_paste_without_admitted_records_keeps_auto_policy_without_literal_marks(self):
        source = "The sign read “Closed” in red.\n\nLevel up!"
        harness = _Harness({}, config=_config(), source_text=source)
        self.addCleanup(harness.close)
        path = harness.root / "state.json"
        atomic_json_write({**json.loads(path.read_bytes()), "model_system": True}, path)
        command, _, _, _ = harness.admit()
        self.assertNotEqual(0, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail"))
        real_pair = script.ensure_recovery_identity_pair
        def without_records(*args, **kwargs):
            fp, count, text, _, cut, spec = real_pair(*args, **kwargs)
            return fp, count, text, None, cut, spec
        wrong = get_rows(("NARRATOR", "The sign read"), ("SPOKEN", "Closed"),
                         ("NARRATOR", "in red."), ("SYSTEM", "Level up!"))
        good = get_rows(("NARRATOR", "The sign read “Closed” in red."), ("SYSTEM", "Level up!"))
        with patch_family(SCRIPT_ROUTER_FAMILY, "ensure_recovery_identity_pair", side_effect=without_records):
            self.assertEqual(422, harness.api("post", "/api/generate_script/inject",
                                              {"chunk": 1, "entries": wrong}).status_code)
            self.assertEqual(200, harness.api("post", "/api/generate_script/inject",
                                              {"chunk": 1, "entries": good}).status_code)

    def test_paste_must_pass_under_every_smallest_system_mask(self):
        # A pasted recovery reply is gated like a model reply: under each
        # smallest SYSTEM mask (#3130 round 15). Each message has two; the
        # reply that narrates the speech before it fails under the second
        # mask of the first message and under the first mask of the second.
        for message in ("Skill “„ring “ring mark“ Hero” done", "Quest „“ ring ring“ now"):
            source = "‘Run home,’ Mara said.\n\nBob nodded.\n\n" + message
            harness = _Harness({}, config=_config(), source_text=source)
            self.addCleanup(harness.close)
            path = harness.root / "state.json"
            atomic_json_write({**json.loads(path.read_bytes()), "model_system": True}, path)
            command, _, _, _ = harness.admit()
            self.assertNotEqual(0, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail"))
            flipped = get_rows(("NARRATOR", "Run home,"), ("NARRATOR", "Mara said."),
                               ("NARRATOR", "Bob nodded."), ("SYSTEM", message))
            views = []
            real = ruijerd_script_recovery_admission.get_system_mask_views
            with self.subTest(message=message), patch.object(
                    ruijerd_script_recovery_admission, "get_system_mask_views",
                    side_effect=lambda a, views=views, real=real: views.append(len(real(a))) or real(a)):
                self.assertEqual(422, harness.api("post", "/api/generate_script/inject",
                                                  {"chunk": 1, "entries": flipped}).status_code)
                self.assertEqual([2], views)

    def test_run_three_pass_forwards_auto_policy_to_bracket_paragraphs(self):
        source = "Mara waited.\n\nSkill “Dash acquired.\n\n[Over here!]"
        reply = get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", "Skill “Dash acquired."), ("SPOKEN", "[Over here!]"))
        with patch_family(THREE_PASS_FAMILY, "get_bracket_paragraphs", wraps=bracket_roles.get_bracket_paragraphs) as seen:
            rows, _ = support.run_book("auto", source, reply, model_system=True, bracket_roles=ROLES)
        self.assertEqual([("NARRATOR", "Mara waited."), ("SYSTEM", "Skill “Dash acquired."), ("MARA", "[Over here!]")],
                         [(r["speaker"], r["text"]) for r in rows])
        self.assertTrue(any(call.kwargs.get("auto_quote_roles") is True for call in seen.call_args_list))

    @seed(3130)
    @example(mark="'", pair="‘’", carried="", layout=["message", "turn", "other"], other="square",
             fill="", in_paragraph=False, inner="", inner_pos="before")
    @given(mark=st.sampled_from(tuple('“”"«»‘’\'「」『„')),
           pair=st.sampled_from(("“”", '""', "‘’", "''", "«»", "»«", "「」", "『』", "„“")),
           carried=st.sampled_from(("", "«»", "„“", "「」", '""')),
           layout=st.permutations(("message", "turn", "other")),
           other=st.sampled_from(("dash", "square", "angle", "term", "notice", "narration")),
           fill=st.sampled_from(("", " ")),
           in_paragraph=st.booleans(),
           inner=st.sampled_from(("", "“key”", "「key」", "‘key’", "«key»", "‘Find “key”’")),
           inner_pos=st.sampled_from(("before", "after", "inside")))
    def test_literal_mark_parity(self, mark, pair, carried, layout, other, fill, in_paragraph, inner, inner_pos):
        # Build the controls independently of the production mask and its choice of pairs.
        paragraphs = {
            "turn": (f"{pair[0]}Stop!{pair[1]} Bob said.", [("SPOKEN", "Stop!"), ("NARRATOR", "Bob said.")]),
            "dash": ("— Now. — Bob said.", [("SPOKEN", "— Now."), ("NARRATOR", "— Bob said.")]),
            "square": ("[Go home!]", [("SPOKEN", "[Go home!]")]),
            "angle": ("<Over here.>", [("SPOKEN", "<Over here.>")]),
            "term": ("The sign read “Closed” in red.", [("NARRATOR", "The sign read “Closed” in red.")]),
            "notice": ("„Level up.”", [("SYSTEM", "Level up.")]),
            "narration": ("Mara waited.", [("NARRATOR", "Mara waited.")]),
        }
        # An inner pair beside or enclosing the unpaired mark stays a pair (#3130 rounds 11-12).
        # Skip marks that can pair with the inner pair's own marks.
        assume(not set(mark) & set(inner) and not (mark in "„“”" and ("“" in inner or "”" in inner))
               and not (mark in "«»" and "«" in inner)
               and not (mark in "‘’'" and ("‘" in inner or "’" in inner)))
        if not inner:
            template = "Skill {}Dash acquired."
        elif inner_pos == "before":
            template = f"Skill {inner} Dash{{}} acquired."
        elif inner_pos == "after":
            template = f"Skill {{}}Dash {inner} acquired."
        else:
            at_key = inner.index("key")
            template = f"Skill {inner[:at_key]}the {{}}{inner[at_key:]} acquired."
        message, cleaned = template.format(mark), template.format(fill)
        paragraphs["message"] = (
            ("Mara read it. " + message, [("NARRATOR", "Mara read it."), ("SYSTEM", message)])
            if in_paragraph else (message, [("SYSTEM", message)])
        )
        paragraphs["other"] = paragraphs[other]
        parts = [paragraphs[name] for name in layout]
        previous = []
        if carried:
            previous.append(f"Bob turned. {carried[0]}Listen to me")
            parts.insert(0, (f"now,{carried[1]} he said.", [("SPOKEN", "now,"), ("NARRATOR", "he said.")]))
        source = "\n\n".join(text for text, _ in parts)
        clean = source.replace(message, cleaned)
        rows = get_rows(*(row for _, group in parts for row in group))
        index = next(i for i, row in enumerate(rows) if row["text"] == message)
        variants = [rows]
        for i, row in enumerate(rows):
            if row["type"] != "SYSTEM":
                for label in ("SYSTEM", "NARRATOR" if row["type"] == "SPOKEN" else "SPOKEN"):
                    variants.append([*rows[:i], dict(row, type=label), *rows[i + 1:]])
            if i + 1 < len(rows) and rows[i + 1]["type"] != "SYSTEM":
                # A merge that retypes the notice as ordinary text no longer contains a SYSTEM mark.
                system = row["type"] == "SYSTEM"
                text = row["text"] + ("\n\n" if system else " ") + rows[i + 1]["text"]
                for label in (("SYSTEM",) if system else ("SPOKEN", "NARRATOR")):
                    variants.append([*rows[:i], dict(type=label, text=text), *rows[i + 2:]])
        roles = {"angle": "speech", "square": "speech"}
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True, bracket_roles=roles)
            policy = tp.get_segment_auto_quote_policy(params)
            raw, masked = [list(tp.iter_chunk_quote_analyses(
                [*previous, chunk], auto_quote_roles=policy, bracket_roles=roles))[-1] for chunk in (source, clean)]
            for reply in variants:
                control = [dict(row, text=row["text"].replace(message, cleaned)) for row in reply]
                expected = tp.validate_segment_for_params(clean, control, params, masked)["passed"]
                actual = tp.validate_segment_for_params(source, reply, params, raw)["passed"]
                self.assertEqual(expected, actual, (mode, source, reply))
            at = message.index(mark)
            for text in (template.format(""), message[:at] + message[at + 1] + mark + message[at + 2:], message + "”",
                         message.replace("acquired", "lost")):
                edited = [*rows[:index], dict(rows[index], text=text), *rows[index + 1:]]
                self.assertFalse(tp.validate_segment_for_params(source, edited, params, raw)["passed"], (mode, edited))

    def test_auto_keeps_a_single_opener_inside_a_system_row_on_resume(self):
        # Folding copied marks does not turn mismatched source marks into an outer pair.
        for message, dropped, turn in (("New ability ‘Glide unlocked.", "New ability Glide unlocked.", "'Hold on!'"),
                                       ("‘Level up.'", "Level up.", "'Hold on!'"),
                                       ("'Level up.’", "Level up.", "‘Hold on!’")):
            source = f"{message}\n\n{turn} Lee said."
            for text, valid in ((message, True), (dropped, False)):
                reply = get_rows(("SYSTEM", text), ("SPOKEN", "Hold on!"), ("NARRATOR", "Lee said."))
                with self.subTest(message=message, text=text):
                    saved = bracket_roles.get_model_system_rows(reply)
                    self.assertEqual(valid, is_completed_prefix_matching(
                        saved, [source], 1, auto_quote_roles=True, model_system=True))
                    for mode in ("llm", "lexical", "auto"):
                        params = support.get_params(mode, model_system=True)
                        self.assertEqual(valid, tp.validate_segment_for_params(source, reply, params)["passed"], mode)

    def test_auto_system_open_speech_keeps_internal_edge_and_folded_marks(self):
        params = support.get_params("auto", model_system=True)
        skill = "Skill ‘Kings’ Blade’ unlocked.\n\n‘Hold on!’ Lee said."
        split = "‘boys’ dogs’ run.\n\n'Hold on!' Lee said."
        outer = "‘Kings’ Blade’\n\n‘Hold on!’ Lee said."
        for source, system_rows, valid in (
                # Both the possessive and the closing mark belong to the message.
                (skill, ("Skill ‘Kings’ Blade’ unlocked.",), True),
                (skill, ("Skill ‘Kings Blade’ unlocked.",), False),
                (skill, ("Skill ‘Kings’ Blade unlocked.",), False),
                (skill, ("Skill Kings’ Blade’ unlocked.",), False),
                (skill, ("Skill ‘Kings' Blade’ unlocked.",), True),
                (skill, ("Skill ‘Kings’ Blade' unlocked.",), True),
                # A row break cannot swallow a possible closer, even for a lost speech.
                (split, ("‘boys’ dogs’", "run."), True),
                (split, ("‘boys’ dogs", "run."), False),
                (split, ("‘boys", "dogs’ run."), False),
                # Unpaired or non-enclosing leading single marks stay with the SYSTEM row.
                ("‘Level up.\n\n'Hold on!' Lee said.", ("Level up.",), False),
                ("‘Level up.\n\n'Hold on!' Lee said.", ("'Level up.",), True),
                ("‘Level up.'\n\n'Hold on!' Lee said.", ("Level up.'",), False),
                ("‘Level up.' More text.\n\n'Hold on!' Lee said.", ("Level up.' More text.",), False),
                ("+‘Kings’ Blade’\n\n‘Hold on!’ Lee said.", ("+Kings’ Blade",), False),
                ("‘Kings’ Blade’ gained.\n\n‘Hold on!’ Lee said.", ("Kings’ Blade gained.",), False),
                # Only a matching pair around a whole row can disappear.
                (outer, ("‘Kings’ Blade’",), True),
                (outer, ("'Kings' Blade'",), True),
                (outer, ("Kings’ Blade",), True),
                (outer, ("Kings' Blade",), True),
                (outer, ("Kings", "Blade’"), True),
                (outer, ("Kings’ Blade’",), False),
                (outer, ("‘Kings’ Blade",), False),
                (outer, ("Kings Blade’",), False),
                ("'Kings' Blade'\n\n'Hold on!' Lee said.", ("Kings’ Blade",), True)):
            reply = get_rows(*(("SYSTEM", text) for text in system_rows), ("SPOKEN", "Hold on!"),
                             ("NARRATOR", "Lee said."))
            with self.subTest(source=source.splitlines()[0], system_rows=system_rows):
                saved = bracket_roles.get_model_system_rows(reply)
                self.assertEqual(valid, is_completed_prefix_matching(
                    saved, [source], 1, auto_quote_roles=True, model_system=True))
                self.assertEqual(valid, tp.validate_segment_for_params(source, reply, params)["passed"])

        # No surrounding dialogue to settle the leading mark.
        edge_source = "Mara waited.\n\n‘Skill Dash acquired.\n\nShe ran."
        for text, valid in (("‘Skill Dash acquired.", True), ("Skill Dash acquired.", False)):
            reply = get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", text), ("NARRATOR", "She ran."))
            with self.subTest(edge_text=text):
                saved = bracket_roles.get_model_system_rows(reply)
                self.assertEqual(valid, is_completed_prefix_matching(
                    saved, [edge_source], 1, auto_quote_roles=True, model_system=True))
                self.assertEqual(valid, tp.validate_segment_for_params(edge_source, reply, params)["passed"])

    def test_repeated_regions_restore_only_the_copied_mark(self):
        source = "Skill  Dash acquired.\n\n“Run!”\n\nSkill “Dash acquired."
        reply = get_rows(("NARRATOR", "Skill  Dash acquired."), ("SPOKEN", "Run!"), ("SYSTEM", "Skill “Dash acquired."))
        view = get_system_quote_analysis(source, reply, tp.analyze_outer_quote_regions(source))
        self.assertEqual([r["text"] for r in reply], [r["text"] for r in view["regions"]])

    def test_literal_mark_keeps_html_attributes_out_of_speech(self):
        source = '<p class="note">\n\nSkill “Dash acquired.\n\n“Run!”'
        reply = get_rows(("NARRATOR", '<p class="note">'), ("SYSTEM", "Skill “Dash acquired."), ("SPOKEN", "Run!"))
        params = support.get_params("auto", bracket_roles={"angle": "speech"}, model_system=True)
        analysis = tp.get_segment_analysis(source, params)
        self.assertTrue(analysis.get("html_attributes"))
        view = get_system_quote_analysis(source, reply, analysis, auto_quote_roles=True)
        self.assertEqual(get_rows(("NARRATOR", '<p class="note">\n\nSkill “Dash acquired.'), ("SPOKEN", "Run!")),
                         view["regions"])

    def test_literal_closer_uses_admitted_open_end(self):
        source = "Bob said, “Run.\n\nSkill Dash” acquired.\n\nShe ran."
        reply = get_rows(("NARRATOR", "Bob said,"), ("SPOKEN", "Run."), ("SYSTEM", "Skill Dash” acquired."),
                         ("NARRATOR", "She ran."))
        for after in ([], ["Wait!”"]):
            raw = next(tp.iter_chunk_quote_analyses([source, *after]))
            self.assertEqual(0, raw["final_depth"])
            view = get_system_quote_analysis(source, reply, raw)
            self.assertEqual(int(bool(after)), view["final_depth"])

    def test_literal_mark_cannot_make_a_carried_closer_uncertain(self):
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for opener, closer, tail, rows in (
                    ("«", "»", "Skill »Dash acquired.\n\n“Now.”\n\nBob's cart rolled on.",
                     [("SYSTEM", "Skill »Dash acquired."), ("SPOKEN", "Now."), ("NARRATOR", "Bob's cart rolled on.")]),
                    ("„", "“", "Mara waited.\n\nNotice: ”Gate open.\n\n‘Level up.\n\nTitle “Hero earned.\n\nThe door shut.",
                     [("NARRATOR", "Mara waited."), ("SYSTEM", "Notice: ”Gate open."), ("SYSTEM", "‘Level up."),
                      ("SYSTEM", "Title “Hero earned."), ("NARRATOR", "The door shut.")])):
                source = f"now,{closer} he said.\n\n{tail}"
                analysis = list(tp.iter_chunk_quote_analyses(
                    [f"Bob turned. {opener}Listen to me", source],
                    auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
                with self.subTest(mode=mode, opener=opener):
                    reply = get_rows(("SPOKEN", "now,"), ("NARRATOR", "he said."), *rows)
                    self.assertTrue(tp.validate_segment_for_params(source, reply, params, analysis)["passed"])
                    wrong = [dict(reply[0], type="NARRATOR"), *reply[1:]]
                    report = tp.validate_segment_for_params(source, wrong, params, analysis)
                    self.assertIn(1, [f["entry_number"] for f in report["findings"]])

    def test_literal_closer_does_not_excuse_narration_between_turns(self):
        source = "Bob said, «Go home!»\n\n»Level up.\n\nShe ran. »Fine.« Bob said.\n\n[Fine.] Bob said."
        reply = get_rows(("NARRATOR", "Bob said,"), ("SPOKEN", "Go home!"), ("SYSTEM", "»Level up."),
                         ("NARRATOR", "She ran."), ("SPOKEN", "Fine."), ("NARRATOR", "Bob said."),
                         ("SPOKEN", "[Fine.]"), ("NARRATOR", "Bob said."))
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True, bracket_roles={"square": "speech", "angle": "speech"})
            for notice in ("Level up.", "»Level up."):
                chunk = source.replace("»Level up.", notice)
                rows = [*reply[:2], dict(reply[2], text=notice), *reply[3:]]
                with self.subTest(mode=mode, notice=notice):
                    self.assertTrue(tp.validate_segment_for_params(chunk, rows, params)["passed"])
                    rows[3] = dict(rows[3], type="SPOKEN")
                    # Auto leaves the unpaired reversed guillemet to the model in both readings.
                    self.assertEqual(mode == "auto", tp.validate_segment_for_params(chunk, rows, params)["passed"])

    def test_stray_marks_cannot_unpair_a_different_message(self):
        for mode in ("llm", "lexical", "auto"):
            for roles in (None, ROLES):
                extra = [("SPOKEN", "[Go home!]")] if roles else []
                reply = get_rows(("SYSTEM", "Quest „Find the key"), ("NARRATOR", "Mara waited."),
                                 ("SYSTEM", "„Level up.”"), *extra, ("SYSTEM", "Title 」Hero earned."))
                source = "\n\n".join(row["text"] for row in reply)
                params = support.get_params(mode, model_system=True, bracket_roles=roles)
                for text in ("Level up.", "„Level up.”"):
                    for label in ("SPOKEN", "NARRATOR"):
                        with self.subTest(mode=mode, roles=roles, text=text, label=label):
                            rows = [reply[0], dict(reply[1], type=label), dict(reply[2], text=text), *reply[3:]]
                            report = tp.validate_segment_for_params(source, rows, params)
                            self.assertEqual(text == "Level up." and label == "NARRATOR", report["passed"])
                            if label == "SPOKEN":
                                self.assertIn(2, [f["entry_number"] for f in report["findings"]])
                if not roles:
                    good = [*reply[:2], dict(reply[2], text="Level up."), reply[3]]
                    saved, _ = support.run_book(mode, source, good, model_system=True)
                    self.assertEqual([(r["type"], r["text"]) for r in good],
                                     [(r["speaker"], r["text"]) for r in saved])
                    with self.assertRaisesRegex(RuntimeError, "pass 1"):
                        support.run_book(mode, source, [reply[0], dict(reply[1], type="SPOKEN"), *reply[2:]],
                                         model_system=True)

    def test_dash_line_keeps_trailing_system_marks(self):
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for mark in ("”", "’", "'", "」"):
                for lead, rows in (("— Now. — Bob said.", [("SPOKEN", "— Now."), ("NARRATOR", "— Bob said.")]),
                                   ("Mara waited.", [("NARRATOR", "Mara waited.")])):
                    source = f"{lead}\n\nLevel up{mark}"
                    for suffix in ("", mark):
                        with self.subTest(mode=mode, source=source, suffix=suffix):
                            reply = get_rows(*rows, ("SYSTEM", "Level up" + suffix))
                            report = tp.validate_segment_for_params(source, reply, params)
                            self.assertEqual(bool(suffix), report["passed"], report["findings"])

    def test_system_dash_decision_uses_masked_message(self):
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for mark in ("“", '"', "«", "‘", "「", "„", "”"):
                message = f"Skill {mark}Dash acquired."
                for before in (True, False):
                    for dash in ("— ", ""):
                        turn = get_rows(("SYSTEM", dash + "Go home!"), ("NARRATOR", dash + "Bob said."))
                        notice = get_rows(("SYSTEM", message))
                        parts = [message, "— Go home! — Bob said."]
                        source = "\n\n".join(["Mara waited.", *(parts if before else parts[::-1]), "She ran."])
                        rows = [*get_rows(("NARRATOR", "Mara waited.")), *(notice + turn if before else turn + notice),
                                *get_rows(("NARRATOR", "She ran."))]
                        with self.subTest(mode=mode, source=source, dash=dash):
                            self.assertEqual(not dash, tp.validate_segment_for_params(source, rows, params)["passed"])

    def test_whole_bracket_speech_after_literal_mark(self):
        for mode in ("llm", "lexical", "auto"):
            for bracket in ("[Over here!]", "<Over here.>"):
                for quoted in (True, False):
                    lead = "“Run!” Bob said." if quoted else "Mara waited."
                    prefix = [("SPOKEN", "Run!"), ("NARRATOR", "Bob said.")] if quoted else [("NARRATOR", lead)]
                    source = f"{lead}\n\nSkill “Dash acquired.\n\n{bracket}\n\nShe ran."
                    rows = get_rows(*prefix, ("SYSTEM", "Skill “Dash acquired."), ("SPOKEN", bracket),
                                    ("NARRATOR", "She ran."))
                    params = support.get_params(mode, model_system=True,
                                                bracket_roles={"square": "speech", "angle": "speech"})
                    analysis = tp.get_segment_analysis(source, params)
                    with self.subTest(mode=mode, source=source):
                        with patch_family(PASS_QUALITY_FAMILY, "analyze_outer_quote_regions", wraps=tp.analyze_outer_quote_regions) as read:
                            report = tp.validate_segment_for_params(source, rows, params, analysis)
                        self.assertTrue(report["passed"], report["findings"])
                        calls = [c for c in read.call_args_list if c.args[0] == source.replace("Skill “", "Skill  ")]
                        self.assertEqual([tp.get_segment_auto_quote_policy(params)],
                                         [c.kwargs["auto_quote_roles"] for c in calls])

    def test_auto_prefix_checks_terms_hidden_by_a_literal_opener(self):
        message = "Skill “Dash acquired."
        term = "The sign read “Closed” in red."
        source = message + "\n\n" + term
        self.assertFalse(next(tp.iter_chunk_quote_analyses([source])).get("auto_quote_spans"))
        good = get_rows(("SYSTEM", message), ("NARRATOR", term))
        wrong = get_rows(("SYSTEM", message), ("NARRATOR", "The sign read"), ("SPOKEN", "Closed"),
                         ("NARRATOR", "in red."))
        for rows in (good, wrong):
            saved = bracket_roles.get_model_system_rows(rows)
            self.assertEqual(rows == good, is_completed_prefix_matching(
                saved, [source], 1, auto_quote_roles=True, model_system=True))

    def test_leading_literal_opener_recomputes_unmarked_carried_start(self):
        previous = "Bob turned. “Listen to me"
        source = "“Level up. Mara waited.\n\n“Stop!” Bob said."
        clean = " Level up. Mara waited.\n\n“Stop!” Bob said."
        rows = get_rows(("SYSTEM", "“Level up."), ("NARRATOR", "Mara waited."),
                        ("SPOKEN", "Stop!"), ("NARRATOR", "Bob said."))
        clean_rows = [dict(rows[0], text="Level up."), *rows[1:]]
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            policy = tp.get_segment_auto_quote_policy(params)
            raw = list(tp.iter_chunk_quote_analyses([previous, source], auto_quote_roles=policy))[1]
            masked_clean = list(tp.iter_chunk_quote_analyses([previous, clean], auto_quote_roles=policy))[1]
            with self.subTest(mode=mode):
                self.assertFalse(raw.get("unmarked_start"))
                view = get_system_quote_analysis(source, rows, raw, auto_quote_roles=policy)
                self.assertTrue(view.get("unmarked_start"))
                self.assertTrue(tp.validate_segment_for_params(clean, clean_rows, params, masked_clean)["passed"])
                self.assertTrue(tp.validate_segment_for_params(source, rows, params, raw)["passed"])

    def test_prefix_preserves_line_break_after_spaced_system_symbol(self):
        source = "Warning—low mana.\n\nHP +\n\nMara waited."
        saved = bracket_roles.get_model_system_rows(get_rows(
            ("SYSTEM", "Warning — low mana."), ("SYSTEM", "HP +"), ("NARRATOR", "Mara waited.")))
        self.assertTrue(is_completed_prefix_matching(saved, [source], 1, auto_quote_roles=False, model_system=True))
        self.assertTrue(is_completed_prefix_matching(saved, [source], 1, auto_quote_roles=True, model_system=True))

    def test_literal_mark_preserves_dash_and_bracket_speech(self):
        cases = (
            (None, "— Stop! — Bob said.", [("SPOKEN", "— Stop!"), ("NARRATOR", "— Bob said.")]),
            (None, "— Stop!", [("SPOKEN", "— Stop!")]),
            (ROLES, "[Over here!] Bob said.", [("SPOKEN", "[Over here!]"), ("NARRATOR", "Bob said.")]),
            (ROLES, "Bob said: [Over here!]", [("NARRATOR", "Bob said:"), ("SPOKEN", "[Over here!]")]),
            ({"angle": "speech"}, "<Over here.> Bob said.", [("SPOKEN", "<Over here.>"), ("NARRATOR", "Bob said.")]),
            (ROLES, "[Over here!]", [("SPOKEN", "[Over here!]")]),
        )
        for roles, paragraph, turn in cases:
            for mark in ("“", '"', "«", "‘", "「"):
                message = f"Skill {mark}Dash acquired."
                for before in (True, False):
                    middle = [(message, [("SYSTEM", message)]), (paragraph, turn)]
                    if before:
                        middle.reverse()
                    source = "\n\n".join(["Mara waited.", *(s for s, _ in middle), "She ran."])
                    reply = get_rows(("NARRATOR", "Mara waited."), *(r for _, rows in middle for r in rows),
                                     ("NARRATOR", "She ran."))
                    for mode in ("llm", "lexical", "auto"):
                        with self.subTest(mode=mode, source=source):
                            params = support.get_params(mode, model_system=True, bracket_roles=roles)
                            report = tp.validate_segment_for_params(source, reply, params)
                            self.assertTrue(report["passed"], report["findings"])
                            self.assert_clean_roles(source, reply, params, mark)

    def assert_clean_roles(self, source, reply, params, mark, previous=None):
        def verdict(text, rows):
            analysis = None
            if previous:
                analysis = list(tp.iter_chunk_quote_analyses(
                    [previous, text], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
            return tp.validate_segment_for_params(text, rows, params, analysis)["passed"]

        clean = source
        plain = list(reply)
        for i, row in enumerate(reply):
            if row["type"] == "SYSTEM":
                text = row["text"].replace(mark, "")
                clean = clean.replace(row["text"], text)
                plain[i] = dict(row, text=text)
        for i, row in enumerate(reply):
            if row["type"] == "SYSTEM":
                continue
            flip = dict(row, type="NARRATOR" if row["type"] == "SPOKEN" else "SPOKEN")
            self.assertEqual(verdict(clean, [*plain[:i], flip, *plain[i + 1:]]),
                             verdict(source, [*reply[:i], flip, *reply[i + 1:]]), (i, source))

    def test_paired_system_term_keeps_the_books_quote_convention(self):
        message = "Skill “Dash” acquired."
        source = f"Mara waited.\n\n{message}\n\n— Stop! — Bob said.\n\nShe ran."
        reply = get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", message), ("SPOKEN", "— Stop!"),
                         ("NARRATOR", "— Bob said."), ("NARRATOR", "She ran."))
        for mode in ("llm", "lexical", "auto"):
            with self.subTest(mode=mode):
                params = support.get_params(mode, model_system=True)
                self.assertFalse(tp.validate_segment_for_params(source, reply, params)["passed"])

    def test_literal_mark_preserves_auto_narrated_terms(self):
        params = support.get_params("auto", model_system=True)
        message = "Skill “Dash acquired."
        for lead, term, tail in (("The sign read", "“Closed”", "in red."),
                                 ("The sign read", '"Closed"', "in red."),
                                 ("He called it a", "“miracle”", "twice.")):
            sentence = f"{lead} {term} {tail}"
            for before in (True, False):
                middle = [("NARRATOR", sentence), ("SYSTEM", message)]
                if before:
                    middle.reverse()
                reply = get_rows(("NARRATOR", "Mara waited."), *middle, ("NARRATOR", "She ran."))
                source = "\n\n".join(r["text"] for r in reply)
                with self.subTest(source=source):
                    report = tp.validate_segment_for_params(source, reply, params)
                    self.assertTrue(report["passed"], report["findings"])
                    saved, _ = support.run_book("auto", source, reply, model_system=True)
                    self.assertEqual([(r["type"], r["text"]) for r in reply],
                                     [(r["speaker"], r["text"]) for r in saved])
                    split = get_rows(("NARRATOR", lead), ("SPOKEN", term[1:-1]), ("NARRATOR", tail))
                    i = 2 if before else 1
                    wrong = [*reply[:i], *split, *reply[i + 1:]]
                    self.assertFalse(tp.validate_segment_for_params(source, wrong, params)["passed"])
                    self.assertTrue(is_completed_prefix_matching(
                        bracket_roles.get_model_system_rows(reply), [source], 1, auto_quote_roles=True, model_system=True))

    def test_literal_single_mark_after_carried_speech(self):
        previous = "Bob turned. “Listen to me"
        message = "Quest ‘Find the key!"
        for tail, rows in (
                ("Mara waited. “Run!” Bob said.", [("NARRATOR", "Mara waited."), ("SPOKEN", "Run!"),
                                                   ("NARRATOR", "Bob said.")]),
                ("She ran.", [("NARRATOR", "She ran.")]),
                ("“Stay here.\n\nWait for me.", [("SPOKEN", "Stay here."), ("SPOKEN", "Wait for me.")]),
                ("— Halt! — Bob said.", [("SPOKEN", "— Halt!"), ("NARRATOR", "— Bob said.")])):
            source = f"now,” he said.\n\n{message}\n\n{tail}"
            reply = get_rows(("SPOKEN", "now,"), ("NARRATOR", "he said."), ("SYSTEM", message), *rows)
            for mode in ("llm", "lexical", "auto"):
                with self.subTest(tail=tail, mode=mode):
                    params = support.get_params(mode, model_system=True)
                    analysis = list(tp.iter_chunk_quote_analyses(
                        [previous, source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
                    report = tp.validate_segment_for_params(source, reply, params, analysis)
                    self.assertTrue(report["passed"], report["findings"])
                    self.assert_clean_roles(source, reply, params, "‘", previous)

    def assert_system_marks(self, previous, source, before, message, after, dropped, accept="drop"):
        """Accept one SYSTEM reading, `dropped` or `message` with its marks, and refuse the other, in every mode."""
        rows = {"drop": dropped, "keep": message}
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            chunks = [previous, source] if previous else [source]
            analysis = list(tp.iter_chunk_quote_analyses(
                chunks, auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[-1]
            for reading, text in rows.items():
                with self.subTest(source=source, mode=mode, reading=reading):
                    reply = get_rows(*before, ("SYSTEM", text), *after)
                    report = tp.validate_segment_for_params(source, reply, params, analysis)
                    self.assertEqual(reading == accept, report["passed"], report["findings"])

    def test_whole_quoted_single_message_after_carried_speech_drops_its_marks(self):
        # Once the carried speech closes, a later single-quoted message is a
        # whole-quoted SYSTEM line and must drop its pair.
        for opener, closer in (("“", "”"), ("«", "»"), ("„", "“"), ('"', '"'), ("「", "」")):
            for message in ("‘Level up.’", "'Level up.'"):
                for gap in ("\n\n", " "):
                    self.assert_system_marks(
                        f"Bob turned. {opener}Listen to me", f"now,{closer} he said.{gap}{message}{gap}She ran.",
                        [("SPOKEN", "now,"), ("NARRATOR", "he said.")], message, [("NARRATOR", "She ran.")],
                        "Level up.")

    def test_single_quoted_message_inside_carried_speech_keeps_its_marks(self):
        # Before the carried speech closes, the single pair is a quotation
        # inside that speech, not a whole-quoted SYSTEM line.
        for opener, closer in (("“", "”"), ("«", "»"), ("„", "“"), ('"', '"'), ("「", "」")):
            for message in ("‘Level up.’", "'Level up.'"):
                self.assert_system_marks(
                    f"Bob turned. {opener}Listen", f"now. {message} Go,{closer} he said.", [("SPOKEN", "now.")],
                    message, [("SPOKEN", "Go,"), ("NARRATOR", "he said.")], "Level up.", accept="keep")

    def test_single_quoted_message_after_an_unclosed_opener_keeps_its_marks(self):
        # The speech opened before the message never closes in this chunk,
        # so the single pair is quoted inside it.
        for opener in ("“", "«", '"', "「"):
            for message in ("‘Level up.’", "'Level up.'"):
                for gap in (": ", ".\n\n"):
                    self.assert_system_marks(
                        None, f"Bob said, {opener}Read it{gap}{message}",
                        [("NARRATOR", "Bob said,"), ("SPOKEN", f"Read it{gap.strip()}")], message, [], "Level up.",
                        accept="keep")

    def test_whole_quoted_message_after_crossing_marks_drops_its_marks(self):
        # Crossing marks before it must not hide the message's own pair.
        for message in ("‘Level up.’", "“Level up.”", "«Level up.»", "「Level up.」", "'Level up.'"):
            for gap in (" ", "\n\n"):
                self.assert_system_marks(
                    None, f"“Run ‘now,” Bob said.’{gap}{message}",
                    [("SPOKEN", "Run ‘now,"), ("NARRATOR", "Bob said.’")], message, [], "Level up.")

    def test_paragraph_opener_followed_by_another_convention_keeps_its_mark(self):
        # Item 4 drops only an opener that the next paragraph continues. A
        # paragraph that opens a different mark does not continue it.
        for opener in ("“", "«", '"'):
            for later in ("«Wait here.»", "“Wait here.”", "「Wait here.」"):
                if later[0] == opener:
                    continue
                for previous, head, before in (
                        (None, "", []),
                        ("“Go home.", "The door shut. “Fine.” she said.\n\n",
                         [("NARRATOR", "The door shut."), ("SPOKEN", "Fine."), ("NARRATOR", "she said.")])):
                    self.assert_system_marks(previous, f"{head}{opener}Level up.\n\n{later}", before,
                                             f"{opener}Level up.", [("SPOKEN", "Wait here.")], "Level up.",
                                             accept="keep")

    def test_whole_quoted_message_after_an_inferred_close_drops_its_marks(self):
        # A new “ while a speech is open infers the missing close. The
        # message it opens is a whole-quoted SYSTEM line.
        for head, before in (("“Run now. ", [("SPOKEN", "Run now.")]),
                             ("Bob said, “Run now. ", [("NARRATOR", "Bob said,"), ("SPOKEN", "Run now.")])):
            for tail, after in ((" Bob said.", [("NARRATOR", "Bob said.")]), ("", [])):
                self.assert_system_marks(None, f"{head}“Level up.”{tail}", before, "“Level up.”", after, "Level up.")

    def test_row_mark_pairs_only_inside_its_own_paragraph(self):
        # The row dropped the opener two paragraphs up. Its closer cannot
        # pair with that opener, so the closer is masked as a stray mark.
        for opener, closer in (("“", "”"), ("«", "»"), ('"', '"'), ("「", "」")):
            source = f"Level up.\n\nSkill {opener}acquired.\n\nDash{closer} now"
            reply = get_rows(("SYSTEM", f"Level up.\n\nSkill acquired.\n\nDash{closer} now"))
            for mode in ("llm", "auto"):
                with self.subTest(opener=opener, mode=mode):
                    params = support.get_params(mode, model_system=True)
                    analysis = list(tp.iter_chunk_quote_analyses(
                        [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[0]
                    self.assertEqual(f"Level up.\n\nSkill {opener}acquired.\n\nDash  now",
                                     get_system_quote_analysis(source, reply, analysis).get("system_masked_source"))

    def test_literal_mark_keeps_wordless_and_unfinished_regions_once(self):
        message = "Skill “Dash acquired."
        source = f"now,” he said.\n\n{message}\n\nShe ran. “!”"
        reply = get_rows(("SPOKEN", "now,"), ("NARRATOR", "he said."), ("SYSTEM", message),
                         ("NARRATOR", "She ran."), ("SPOKEN", "!"))
        analysis = list(tp.iter_chunk_quote_analyses(["He said, “Start", source]))[1]
        self.assertEqual(get_rows(("SPOKEN", "now,"), ("NARRATOR", f"he said.\n\n{message}\n\nShe ran."),
                                  ("SPOKEN", "!")), get_system_quote_analysis(source, reply, analysis)["regions"])
        source = f"{message}\n\n‘Stop! «Wait for me,’ he said"
        reply = get_rows(("SYSTEM", message), ("NARRATOR", "‘Stop!"), ("SPOKEN", "Wait for me,’ he said"))
        view = get_system_quote_analysis(source, reply, tp.analyze_outer_quote_regions(source))
        self.assertEqual(get_rows(("NARRATOR", f"{message}\n\n‘Stop!"), ("SPOKEN", "Wait for me,’ he said")),
                         view["regions"])

    def test_literal_mark_at_checkpoint_boundary(self):
        import pass_quality
        first = 'The sign read “Closed” in red.\n\nLevel up "'
        second = '"Next quest.'
        rows = get_rows(("NARRATOR", "The sign read “Closed” in red."), ("SYSTEM", 'Level up "'),
                        ("SYSTEM", second))
        self.assertEqual({len(first) - 1: 1}, pass_quality._get_system_literal_marks(first, rows, first=0))
        saved = bracket_roles.get_model_system_rows(rows)
        self.assertTrue(is_completed_prefix_matching(saved, [first, second], 2, auto_quote_roles=True,
                                                     model_system=True))
        # A leading mark in a later message cannot claim a real speech closer.
        first = 'The sign read “Closed” in red. "Go!"'
        rows[1] = {"type": "SPOKEN", "text": "Go!"}
        self.assertEqual({}, pass_quality._get_system_literal_marks(first, rows, first=0))
        self.assertTrue(is_completed_prefix_matching(bracket_roles.get_model_system_rows(rows),
                                                     [first, second], 2, auto_quote_roles=True, model_system=True))

    def test_leading_system_mark_follows_identical_misprinted_closer(self):
        import pass_quality
        message = "«Level up."
        source = f"Bob said, «Run!«\n\n{message}\n\nShe ran."
        reply = get_rows(("NARRATOR", "Bob said,"), ("SPOKEN", "Run!"), ("SYSTEM", message),
                         ("NARRATOR", "She ran."))
        self.assertEqual({source.index(message): 2}, pass_quality._get_system_literal_marks(source, reply))
        reply[2] = dict(reply[2], text="“Level up.")
        self.assertEqual({}, pass_quality._get_system_literal_marks(source, reply))

    def test_literal_mark_cannot_defer_narration_after_a_complete_turn(self):
        message = "Quest 『Find the key!"
        source = f"Rain fell.\n\n{message}\n\nRain fell. „Stop!“ Bob said.\n\nMara waited. „Run!“ Bob said."
        reply = get_rows(("NARRATOR", "Rain fell."), ("SYSTEM", message), ("NARRATOR", "Rain fell."),
                         ("SPOKEN", "Stop!"), ("NARRATOR", "Bob said."), ("NARRATOR", "Mara waited."),
                         ("SPOKEN", "Run!"), ("NARRATOR", "Bob said."))
        for mode in ("llm", "lexical", "auto"):
            with self.subTest(mode=mode):
                params = support.get_params(mode, model_system=True)
                report = tp.validate_segment_for_params(source, reply, params)
                self.assertTrue(report["passed"], report["findings"])
                wrong = list(reply)
                wrong[5] = dict(reply[5], type="SPOKEN")
                report = tp.validate_segment_for_params(source, wrong, params)
                self.assertIn(6, [f["entry_number"] for f in report["findings"]])

    def test_later_unfinished_speech_keeps_its_carried_range(self):
        message = 'Skill "Dash acquired.'
        source = f'{message}\n\nMara waited. "Stop!" Bob said.\n\n“Stay here.\n\nWait for me.'
        reply = get_rows(("SYSTEM", message), ("NARRATOR", "Mara waited."), ("SPOKEN", "Stop!"),
                         ("NARRATOR", "Bob said."), ("SPOKEN", "Stay here."), ("SPOKEN", "Wait for me."))
        earlier = (source.index("Mara"), source.index('"Stop!'))
        later = (source.index("Wait for"), len(source))
        analysis = dict(tp.analyze_outer_quote_regions(source), unverified_carried_ranges=[earlier, later])
        view = get_system_quote_analysis(source, reply, analysis)
        self.assertEqual([later], view["unverified_carried_ranges"])

    def test_literal_straight_mark_cannot_defer_the_next_paragraph(self):
        first = 'Skill "Dash acquired.'
        tag = "Mara waited."
        source = f'{first}\n\n{tag} "Stop!" Bob said. "Now."'
        reply = get_rows(("SYSTEM", first), ("NARRATOR", tag), ("SPOKEN", "Stop!"),
                         ("NARRATOR", "Bob said."), ("SPOKEN", "Now."))
        for mode in ("llm", "lexical", "auto"):
            with self.subTest(mode=mode):
                params = support.get_params(mode, model_system=True)
                analysis = tp.get_segment_analysis(source, params)
                view = get_system_quote_analysis(source, reply, analysis)
                self.assertTrue(analysis.get("unverified_carried_ranges"))
                self.assertFalse(view.get("unverified_carried_ranges"))
                for flip in (None, 1, 2, 3, 4):
                    rows = list(reply)
                    if flip is not None:
                        rows[flip] = dict(rows[flip], type="SPOKEN" if flip in (1, 3) else "NARRATOR")
                    report = tp.validate_segment_for_params(source, rows, params, analysis)
                    self.assertEqual(flip is None, report["passed"], (flip, report["findings"]))

    def test_literal_system_opener_drops_only_its_own_uncertainty(self):
        message = "Skill “Dash acquired."
        tail = f"\n\n{message}\n\nShe ran."
        cases = (
            (["Mara waited." + tail], [("NARRATOR", "Mara waited.")], []),
            (["Bob turned. “Listen to me", "now,” he said." + tail],
             [("SPOKEN", "now,"), ("NARRATOR", "he said.")], []),
            (["Bob turned. “Listen to me", "now and" + tail], [("SPOKEN", "now and")], [(0, 15)]),
            (['Bob turned. "Listen to me', 'now," he said.' + tail],
             [("SPOKEN", "now,"), ("NARRATOR", "he said.")], [(0, 4)]),
            (["Bob turned. «Listen to me", "now,» he said." + tail],
             [("SPOKEN", "now,"), ("NARRATOR", "he said.")], []),
        )
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for chunks, prefix, kept in cases:
                with self.subTest(mode=mode, chunks=chunks):
                    source = chunks[-1]
                    reply = get_rows(*prefix, ("SYSTEM", message), ("NARRATOR", "She ran."))
                    analysis = list(tp.iter_chunk_quote_analyses(
                        chunks, auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[-1]
                    original = [*kept, (source.index("She ran."), len(source))]
                    self.assertEqual(original, analysis["unverified_carried_ranges"])
                    view = get_system_quote_analysis(source, reply, analysis)
                    incoming = [(0, len(source))] if source.startswith("now and") else []
                    expected = incoming or kept
                    self.assertEqual(expected, view.get("unverified_carried_ranges", []))
                    # Even a raw range crossing the notice must not survive on its own.
                    crossing = (0, source.index(message) + len(message))
                    mixed = dict(analysis, unverified_carried_ranges=[crossing, original[-1]])
                    self.assertEqual(expected, get_system_quote_analysis(
                        source, reply, mixed).get("unverified_carried_ranges", []))
                    self.assertEqual(original, analysis["unverified_carried_ranges"])
                    for flip in (None, *range(len(prefix)), len(reply) - 1):
                        rows = list(reply)
                        if flip is not None:
                            kind = "SPOKEN" if rows[flip]["type"] == "NARRATOR" else "NARRATOR"
                            rows[flip] = dict(rows[flip], type=kind)
                        report = tp.validate_segment_for_params(source, rows, params, analysis)
                        # With no speech evidence the clean gate leaves roles open.
                        self.assertEqual(flip is None or not view["regions"] or bool(incoming)
                                         or (flip == 0 and bool(kept)), report["passed"], (flip, report["findings"]))

    def test_restart_preserves_narration_after_a_literal_system_opener(self):
        cases = (
            ("“Go home.", "The door shut. “Come,” she said.", "Skill “Dash acquired.", "She ran.",
             [("NARRATOR", "The door shut."), ("SPOKEN", "Come,"), ("NARRATOR", "she said.")]),
            ("„Geh nach Hause.", "Die Tür fiel zu. „Komm“, rief sie.", "Fähigkeit „Sprint erhalten.", "Sie lief.",
             [("NARRATOR", "Die Tür fiel zu."), ("SPOKEN", "Komm"), ("NARRATOR", ", rief sie.")]),
            ("„Geh nach Hause.", "Die Tür fiel zu. „Lauf, Junge.\n\nEr ging. „Komm“, rief sie.",
             "Fähigkeit „Sprint erhalten.", "Sie lief.",
             [("NARRATOR", "Die Tür fiel zu."), ("SPOKEN", "Lauf, Junge."), ("NARRATOR", "Er ging."),
              ("SPOKEN", "Komm"), ("NARRATOR", ", rief sie.")]),
        )
        for mode in ("llm", "lexical", "auto"):
            for enabled in (False, True):
                params = support.get_params(mode, model_system=enabled)
                for previous, lead, message, tail, prefix in cases:
                    source = "\n\n".join((lead, message, tail))
                    analysis = list(tp.iter_chunk_quote_analyses(
                        [previous, source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[-1]
                    reply = get_rows(*prefix, ("SYSTEM" if enabled else "NARRATOR", message), ("NARRATOR", tail))
                    with self.subTest(mode=mode, enabled=enabled, lead=lead):
                        self.assertIn("carried_speech_restart", analysis)
                        report = tp.validate_segment_for_params(source, reply, params, analysis)
                        self.assertEqual(enabled, report["passed"], report["findings"])
                        if enabled:
                            for i in (-1, -3):
                                wrong = list(reply)
                                wrong[i] = dict(reply[i], type="SPOKEN")
                                report = tp.validate_segment_for_params(source, wrong, params, analysis)
                                self.assertIn(len(reply) + i + 1, [f["entry_number"] for f in report["findings"]])

    def test_system_closer_does_not_claim_the_next_unpaired_opener(self):
        source = "Skill «Dash»\n\n“Wait.\n\nShe ran."
        reply = get_rows(("SYSTEM", "Skill «Dash»"), ("SPOKEN", "“Wait."), ("NARRATOR", "She ran."))
        # The two marks share a word position. Only Auto lets the model
        # resolve the unrelated unpaired speech, even without a saved analysis.
        for auto in (False, True):
            with self.subTest(auto=auto):
                report = tp.validate_segment_quality(source, reply, model_system=True, auto_quote_roles=auto)
                self.assertEqual(auto, report["passed"], report["findings"])

    def test_system_opener_keeps_later_speech(self):
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for mark in ('“', '"', '«', '„', '「', '『'):
                message = f"Skill {mark}Dash acquired."
                for quote in ("‘Stop!’", "'Stop!'", '“Stop!”', '"Stop!"', '«Stop!»', '「Stop!」', '„Stop!“', '『Stop!』'):
                    source = f"Mara waited.\n\n{message}\n\nShe ran. {quote} Bob said."
                    reply = get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", message),
                                     ("NARRATOR", "She ran."), ("SPOKEN", "Stop!"), ("NARRATOR", "Bob said."))
                    with self.subTest(mode=mode, mark=mark, quote=quote):
                        report = tp.validate_segment_for_params(source, reply, params)
                        self.assertTrue(report["passed"], report["findings"])
                        bad = [*reply[:3], dict(reply[3], type="NARRATOR"), reply[4]]
                        report = tp.validate_segment_for_params(source, bad, params)
                        self.assertEqual(mode != "auto" and quote in ("‘Stop!’", "'Stop!'"),
                                         report["passed"], report["findings"])
                        if mark == "“":
                            rows, _ = support.run_book(mode, source, reply, model_system=True)
                            self.assertEqual([("NARRATOR", "Mara waited."), ("SYSTEM", message),
                                              ("NARRATOR", "She ran."), ("MARA", "Stop!"), ("NARRATOR", "Bob said.")],
                                             [(r["speaker"], r["text"]) for r in rows])

    def test_system_opener_preserves_multiple_speeches_and_narrated_term(self):
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for first, second in (('"Stop!"', '"Now."'), ("‘Stop!’", "‘Now.’")):
                message = 'Skill "Dash acquired.'
                lead = "She learned ‘Leap’ at dawn."
                source = f"“Go,” she said.\n\n{message}\n\n{lead} {first} Bob said. {second}"
                reply = get_rows(("SPOKEN", "Go,"), ("NARRATOR", "she said."), ("SYSTEM", message),
                                 ("NARRATOR", lead), ("SPOKEN", "Stop!"), ("NARRATOR", "Bob said."),
                                 ("SPOKEN", "Now."))
                with self.subTest(mode=mode, first=first):
                    report = tp.validate_segment_for_params(source, reply, params)
                    # With mixed conventions the clean LLM and Lexical
                    # readings keep the unadopted single quotes in narration.
                    self.assertEqual(mode == "auto" or first == '"Stop!"', report["passed"], report["findings"])
                    self.assert_clean_roles(source, reply, params, '"')

    def test_two_system_openers_leave_both_paragraphs_in_narration(self):
        reply = get_rows(("SYSTEM", "Skill “Dash acquired."), ("NARRATOR", "Mara nodded."),
                         ("SYSTEM", "Skill “Leap acquired."), ("NARRATOR", "She ran."))
        source = "\n\n".join(row["text"] for row in reply)
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            with self.subTest(mode=mode):
                self.assertTrue(tp.validate_segment_for_params(source, reply, params)["passed"])
                view = get_system_quote_analysis(source, reply, tp.get_segment_analysis(source, params))
                self.assertEqual([], view["regions"])
                self.assert_clean_roles(source, reply, params, "“")

    def test_speech_before_system_mark_keeps_its_speaker(self):
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for quote in ("‘Stop!’", "'Stop!'"):
                for mark in ('“', '"', '«', '„', '「', '『', '‘', "'"):
                    message = f"Skill {mark}Dash acquired."
                    source = f"{quote} Bob said.\n\n{message}\n\nMara waited."
                    reply = get_rows(("SPOKEN", "Stop!"), ("NARRATOR", "Bob said."),
                                     ("SYSTEM", message), ("NARRATOR", "Mara waited."))
                    with self.subTest(mode=mode, quote=quote, mark=mark):
                        report = tp.validate_segment_for_params(source, reply, params)
                        self.assertTrue(report["passed"], report["findings"])
                        wrong = [dict(reply[0], type="NARRATOR"), *reply[1:]]
                        report = tp.validate_segment_for_params(source, wrong, params)
                        self.assertEqual(mode != "auto", report["passed"], report["findings"])
                        if mark == '“':
                            rows, _ = support.run_book(mode, source, reply, model_system=True)
                            self.assertEqual(["MARA", "NARRATOR", "SYSTEM", "NARRATOR"],
                                             [r["speaker"] for r in rows])

    def test_system_marks_do_not_capture_other_rows(self):
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for mark, quote in (('"', '"Fine."'), ("'", "'Fine.'"), ("«", "«Fine.»")):
                first, second = f"Quest {mark}Find the key!", f"Skill {mark}Leap acquired."
                for source, reply in (
                        (f"{first}\n\nMara nodded.\n\n{second}\n\nShe ran.",
                         get_rows(("SYSTEM", first), ("NARRATOR", "Mara nodded."),
                                  ("SYSTEM", second), ("NARRATOR", "She ran."))),
                        (f"{first}\n\n{quote} Mara said.\n\nLevel up.",
                         get_rows(("SYSTEM", first), ("SPOKEN", "Fine."),
                                  ("NARRATOR", "Mara said."), ("SYSTEM", "Level up."))),
                        (f"{first}\n\n{second}\n\n{quote} Mara said.",
                         get_rows(("SYSTEM", first), ("SYSTEM", second),
                                  ("SPOKEN", "Fine."), ("NARRATOR", "Mara said.")))):
                    with self.subTest(mode=mode, source=source):
                        report = tp.validate_segment_for_params(source, reply, params)
                        self.assertTrue(report["passed"], report["findings"])
                        rows, _ = support.run_book(mode, source, reply, model_system=True)
                        self.assertEqual([("MARA" if r["type"] == "SPOKEN" else r["type"], r["text"])
                                          for r in reply], [(r["speaker"], r["text"]) for r in rows])
                        self.assert_clean_roles(source, reply, params, mark)

    def test_system_mark_shares_a_word_position_with_real_speech(self):
        import pass_quality
        message = 'Skill Dash"'
        source = message + '\n\n"Go!" Mara said.'
        reply = get_rows(("SYSTEM", message), ("SPOKEN", "Go!"), ("NARRATOR", "Mara said."))
        self.assertEqual({len(message) - 1: 0},
                         pass_quality._get_system_literal_marks(source, reply))
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for source, reply in (
                    ('"Go!"\n\n"Level up.\n\nShe ran.',
                     get_rows(("SPOKEN", "Go!"), ("SYSTEM", '"Level up.'), ("NARRATOR", "She ran."))),
                    ('Skill "Dash"\n\n"Go!" Mara said.',
                     get_rows(("SYSTEM", 'Skill "Dash"'), ("SPOKEN", "Go!"), ("NARRATOR", "Mara said."))),
                    ("‘Stop’ Bob said.\n\nSkill “Dash acquired.\n\nMara waited.",
                     get_rows(("SPOKEN", "Stop"), ("NARRATOR", "Bob said."),
                              ("SYSTEM", "Skill “Dash acquired."), ("NARRATOR", "Mara waited."))),
                    ("Skill ‘Dash acquired.\n\n“Fine.” Mara said.\n\n‘Level up.",
                     get_rows(("SYSTEM", "Skill ‘Dash acquired."), ("SPOKEN", "Fine."),
                              ("NARRATOR", "Mara said."), ("SYSTEM", "‘Level up."))),
                    ('“Wait!”\n\nSkill “Dash acquired.\n\nWait!',
                     get_rows(("SPOKEN", "Wait!"), ("SYSTEM", "Skill “Dash acquired."), ("NARRATOR", "Wait!"))),
                    ("‘Go!’\n\nSkill ‘Dash acquired.\n\n‘Wait!’ Mara said.",
                     get_rows(("SPOKEN", "Go!"), ("SYSTEM", "Skill ‘Dash acquired."),
                              ("SPOKEN", "Wait!"), ("NARRATOR", "Mara said.")))):
                with self.subTest(mode=mode, source=source):
                    report = tp.validate_segment_for_params(source, reply, params)
                    self.assertTrue(report["passed"], report["findings"])
                    saved = bracket_roles.get_model_system_rows(reply)
                    self.assertTrue(is_completed_prefix_matching(
                        saved, [source], 1, auto_quote_roles=tp.get_segment_auto_quote_policy(params), model_system=True))
                    mark = next(c for r in reply if r["type"] == "SYSTEM" for c in r["text"] if c in '“‘"')
                    self.assert_clean_roles(source, reply, params, mark)

    def test_literal_mark_preserves_each_region_once(self):
        import pass_quality
        source = "‘Stop!’ Bob said.\n\nSkill “Dash acquired.\n\nShe ran. «Go!»"
        reply = get_rows(("SPOKEN", "Stop!"), ("NARRATOR", "Bob said."), ("SYSTEM", "Skill “Dash acquired."),
                         ("NARRATOR", "She ran."), ("SPOKEN", "Go!"))
        for auto in (False, True):
            analysis = tp.analyze_outer_quote_regions(source, auto_quote_roles=auto)
            corrected = pass_quality.get_system_quote_analysis(source, reply, analysis)
            self.assertEqual(get_rows(("NARRATOR", "‘Stop!’ Bob said.\n\nSkill “Dash acquired.\n\nShe ran."),
                                      ("SPOKEN", "Go!")), corrected["regions"])

    def test_literal_mark_preserves_speech_open_at_chunk_end(self):
        first = "Skill “Dash acquired."
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for end in ("\n\n„Wait for me", " «Wait for me", "\n\n«Wait for me. ‘Now,’ he said"):
                nested = "Now" in end
                source = first + "\n\nShe ran." + ("" if nested else " “Stop!” Bob said.") + end
                reply = get_rows(("SYSTEM", first), ("NARRATOR", "She ran."))
                if not nested:
                    reply.extend(get_rows(("SPOKEN", "Stop!"), ("NARRATOR", "Bob said.")))
                reply.append({"type": "SPOKEN", "text": end.strip()[1:]})
                with self.subTest(mode=mode, end=end):
                    report = tp.validate_segment_for_params(source, reply, params)
                    self.assertTrue(report["passed"], report["findings"])
                    # Auto leaves the separate unmatched tail to the model.
                    if mode != "auto":
                        wrong = [*reply[:-1], dict(reply[-1], type="NARRATOR")]
                        report = tp.validate_segment_for_params(source, wrong, params)
                        self.assertFalse(report["passed"])

    def test_system_suffix_allows_a_dash_but_keeps_a_symbol(self):
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for suffix in ("—", "+"):
                source = f"“Level up”{suffix} the window said."
                for left, right in ((suffix, ""), ("", suffix), ("", "")):
                    with self.subTest(mode=mode, suffix=suffix, left=left, right=right):
                        rows = get_rows(("SYSTEM", "Level up" + left),
                                        ("NARRATOR", (right + " the window said.").strip()))
                        report = tp.validate_segment_for_params(source, rows, params)
                        self.assertEqual(suffix == "—" or left == "+", report["passed"], report["findings"])

    def test_paste_after_literal_mark_preserves_auto_term(self):
        message = "Skill “Dash acquired."
        sentence = "The sign read “Closed” in red."
        source = f"MIRA waited.\n\n{message}\n\n{sentence}\n\nShe ran."
        harness = _Harness({}, config=_config(force_segment_llm=False), source_text=source)
        self.addCleanup(harness.close)
        atomic_json_write(dict(harness.state, model_system=True), harness.root / "state.json")
        command, _, _, _ = harness.admit()
        brackets._capture_run_info(self, lambda: self.assertNotEqual(
            0, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail")))
        reply = get_rows(("NARRATOR", "MIRA waited."), ("SYSTEM", message),
                         ("NARRATOR", sentence), ("NARRATOR", "She ran."))
        api = "/api/generate_script/inject"
        wrong = [*reply[:2], *get_rows(("NARRATOR", "The sign read"), ("SPOKEN", "Closed"),
                                      ("NARRATOR", "in red.")), reply[-1]]
        rejected = harness.api("post", api, {"chunk": 1, "entries": wrong})
        self.assertEqual(422, rejected.status_code, rejected.text)
        self.assertIn("quote_region_misclassified", [f["code"] for f in rejected.json()["detail"]["findings"]])
        response = harness.api("post", api, {"chunk": 1, "entries": reply})
        self.assertEqual(200, response.status_code, response.text)
        checkpoint = Path(tp.three_pass_checkpoint_path(str(harness.script_path)))
        saved = json.loads(checkpoint.read_bytes())["segmented"]
        self.assertEqual(("NARRATOR", sentence), (saved[2]["type"], saved[2]["text"]))

    def test_paste_after_system_opener_keeps_angle_speech(self):
        message = "Skill “Dash acquired."
        source = f"MIRA waited.\n\n{message}\n\n<Over here.>\n\nShe ran."
        harness = _Harness({}, config=_config(force_segment_llm=True), source_text=source)
        self.addCleanup(harness.close)
        path = harness.root / "state.json"
        atomic_json_write({**json.loads(path.read_bytes()), "model_system": True,
                           bracket_roles.BRACKET_ROLES_KEY: {"angle": "speech"}}, path)
        command, _, _, _ = harness.admit()
        brackets._capture_run_info(self, lambda: self.assertNotEqual(
            0, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail")))
        reply = get_rows(("NARRATOR", "MIRA waited."), ("SYSTEM", message),
                         ("SPOKEN", "<Over here.>"), ("NARRATOR", "She ran."))
        api = "/api/generate_script/inject"
        response = harness.api("post", api, {"chunk": 1, "entries": reply})
        self.assertEqual(200, response.status_code, response.text)
        checkpoint = Path(tp.three_pass_checkpoint_path(str(harness.script_path)))
        saved = json.loads(checkpoint.read_bytes())["segmented"]
        self.assertEqual([("NARRATOR", "MIRA waited.", None), ("NARRATOR", message, "system"),
                          ("SPOKEN", "<Over here.>", "speech"), ("NARRATOR", "She ran.", None)],
                         [(r["type"], r["text"], r.get("bracket_role")) for r in saved])

    def test_requests_and_rejection_match_the_disabled_golden_only_when_off(self):
        # SDK arguments for ordinary, context and compact requests on 791bb82e0.
        source = '[Access granted.]\n\n“Ready?” Mara asked.'
        ordinary = support.get_marks_rows(source)
        labels = [{"n": n, "type": role} for n, role in enumerate(("NARRATOR", "SPOKEN", "NARRATOR"), 1)]
        for enabled in (False, True):
            params = support.get_params("llm")
            params.model_system = enabled
            requests = []
            for call, reply, context in ((tp.segment_chunk, ordinary, ()),
                                         (tp.segment_chunk_with_context, ordinary, ("before", "after")),
                                         (compact_pass1.segment_chunk_compact, labels, ())):
                client, _ = support.make_client(reply)
                with patch.object(client.chat.completions, "create", wraps=client.chat.completions.create) as create:
                    self.assertTrue(call(client, "m", source, *context, params))
                    create.assert_called_once()
                    requests.append(create.call_args.kwargs)
            for request in requests:
                prompt = request["messages"][0]["content"]
                for phrase in ('"SYSTEM"', "game windows", "status screens", "system announcements",
                               "with or without brackets"):
                    self.assertEqual(enabled, phrase in prompt, phrase)
            if not enabled:
                digest = hashlib.sha256(json.dumps(requests, ensure_ascii=False, sort_keys=True).encode())
                self.assertEqual("a85c2370c78f68c49223d1cae62c715ce6ceddbf32a44e1d9affe4dd69cb5742", digest.hexdigest())
                # Main also reports the mixed quote boundary on this invalid label.
                rejected = tp.validate_segment_for_params(source, get_rows(("SYSTEM", source)), params)
                digest = hashlib.sha256(json.dumps(rejected, ensure_ascii=False, sort_keys=True).encode())
                self.assertEqual("0da88ffbc02bdaeef3753f2dcc8d2c0e3f1e2b7ff26b4bf4caf73c69b77437bc", digest.hexdigest())
            report = tp.validate_segment_for_params("Level up.", get_rows(("SYSTEM", "Level up.")), params)
            self.assertEqual(enabled, report["passed"])
            self.assertEqual([] if enabled else ["invalid_type"], [f["code"] for f in report["findings"]])

    def test_model_overrides_speech_for_one_row_and_keeps_both_brackets(self):
        for mode in ("auto", "llm", "lexical"):
            with self.subTest(mode=mode):
                with contextlib.redirect_stdout(io.StringIO()) as log:
                    rows, calls = support.run_book(mode, SOURCE, REPLY, bracket_roles=ROLES, model_system=True)
                self.assertIn("bracketed paragraphs in this run: 1 given the book's choice, 1 left as the rows read",
                              log.getvalue())
                self.assertIn("SOURCE TEXT:", calls[0])
                self.assertEqual([r["text"] for r in REPLY], [r["text"] for r in rows])
                self.assertEqual(["MARA", "SYSTEM", "SYSTEM", "MARA", "NARRATOR"], [r["speaker"] for r in rows])
                self.assertEqual(["speech", "system", "system"], [r.get("bracket_role") for r in rows[:3]])
                voice = next(v for v in voices.get_voice_rows(rows, {}) if v["name"] == "SYSTEM")
                self.assertEqual("system", voice["reserved_role"])

    def test_exact_text_and_other_roles_still_bind(self):
        for mode in ("llm", "auto"):
            params = support.get_params(mode, bracket_roles=ROLES)
            params.model_system = True
            def passed(source, rows, params=params):
                return tp.validate_segment_for_params(source, rows, params)["passed"]
            self.assertTrue(passed(SOURCE, REPLY))
            self.assertFalse(passed(SOURCE, [*REPLY[:3], dict(REPLY[3], type="NARRATOR"), REPLY[4]]))
            self.assertFalse(passed(SOURCE, [*REPLY[:4], dict(REPLY[4], type="SPOKEN")]))
            for text, changed in (("Rank up", "up Rank"), ("[New skill.]", "New skill."),
                                  ("Rank up!", "rank up!"), ("Power 32", "Power 33"),
                                  (" ".join(str(i) for i in range(100)), " ".join(str(i) for i in range(99)))):
                with self.subTest(mode=mode, text=text):
                    self.assertTrue(passed(text, get_rows(("SYSTEM", text))))
                    self.assertFalse(passed(text, get_rows(("SYSTEM", changed))))
            self.assertFalse(passed("Rank up", get_rows(("ADMIN", "Rank up"))))
            self.assertFalse(passed("Rank up", get_rows(("SYSTEM", "\u2060"), ("NARRATOR", "Rank up"))))
            self.assertFalse(passed("Rank up. Rank up!", get_rows(("NARRATOR", "Rank up."), ("SYSTEM", "Rank up."))))

    def test_typography_folds_with_and_without_system_rows(self):
        for mode in ("llm", "auto", "lexical"):
            for source, reply in (
                    ("Mara’s cat waited. “It’s late,” Tom said.",
                     get_rows(("NARRATOR", "Mara's cat waited."), ("SPOKEN", "It's late,"), ("NARRATOR", "Tom said."))),
                    ("Mara waited… “Nice,” Tom said.",
                     get_rows(("NARRATOR", "Mara waited..."), ("SPOKEN", "Nice,"), ("NARRATOR", "Tom said.")))):
                for enabled in (False, True):
                    with self.subTest(mode=mode, source=source, enabled=enabled):
                        params = support.get_params(mode, model_system=enabled)
                        report = tp.validate_segment_for_params(source, reply, params)
                        self.assertTrue(report["passed"], report["findings"])
                params = support.get_params(mode, model_system=True)
                mixed = [reply[0], {"type": "SYSTEM", "text": "[It's ready...]"}, *reply[1:]]
                chunk = source.replace(" “", " [It’s ready…] “")
                report = tp.validate_segment_for_params(chunk, mixed, params)
                self.assertTrue(report["passed"], report["findings"])
                for text in ("It's ready...", "[It's ready!]", "[ready... It's]"):
                    changed = [reply[0], dict(mixed[1], text=text), *reply[1:]]
                    self.assertFalse(tp.validate_segment_for_params(chunk, changed, params)["passed"])

    def test_system_keeps_inner_marks_and_ignores_dash_spacing(self):
        for mode in ("llm", "auto", "lexical"):
            params = support.get_params(mode, model_system=True)
            for line, text, valid in (
                    ("Skill “Dash” acquired.", "Skill “Dash” acquired.", True),
                    ("[Skill “Dash” acquired.]", "[Skill “Dash” acquired.]", True),
                    ("Title ‘Hero’ earned.", "Title ‘Hero’ earned.", True),
                    ("Skill “Dash” acquired.", "Skill Dash acquired.", False),
                    ("“Dash” acquired.", "“Dash” acquired.", True),
                    ("“Dash” acquired.", "Dash acquired.", False),
                    ("“Skill ‘Dash’ acquired.”", "Skill ‘Dash’ acquired.", True),
                    ("Warning—low mana.", "Warning — low mana.", True),
                    ("HP +", "HP +", True),
                    ("HP +", "HP", False),
                    ("[It’s ready…]", "[It's  ready ...]", True),
                    ("« Ready! »", "Ready!", True),
                    ("‘Level up!’", "Level up!", True),
                    ("“Ready?” “Go!”", "“Ready?” “Go!”", True),
                    ("“Ready?” “Go!”", "Ready?” “Go!", False),
                    ("Warning—low mana.", "Warning — low stamina.", False),
                    ("Warning—low mana.", "warning — low mana.", False),
                    ("Warning—low mana.", "Warning — low mana!", False)):
                with self.subTest(mode=mode, line=line, text=text):
                    source = f"Mara waited.\n\n{line}\n\nShe ran."
                    reply = get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", text), ("NARRATOR", "She ran."))
                    report = tp.validate_segment_for_params(source, reply, params)
                    self.assertEqual(valid, report["passed"], report["findings"])
                    if not valid and mode == "llm":
                        mismatch, = [f for f in report["findings"] if f["code"] == "segment_text_mismatch"]
                        self.assertEqual(2, mismatch.get("entry_number"))
                    if valid:
                        saved = bracket_roles.get_model_system_rows(reply)
                        self.assertTrue(is_completed_prefix_matching(
                            saved, [source], 1, auto_quote_roles=tp.get_segment_auto_quote_policy(params),
                            model_system=True))
                        rows, _ = support.run_book(mode, source, reply, model_system=True)
                        self.assertEqual(("SYSTEM", text), (rows[1]["speaker"], rows[1]["text"]))

    def test_outer_system_marks_end_before_the_following_punctuation(self):
        first = "Mara waited."
        sign = "The sign read “Closed” in red."
        for mode in ("llm", "auto", "lexical"):
            for lead, source, message, tail, valid in (
                    (first, "“HP +”, the window said.", "HP+,", "the window said.", True),
                    (first, "“Level up,” the window said.", "Level up", "the window said.", False),
                    (first, "“Level up”, the window said.", "Level up", ", the window said.", True),
                    (first, "“Level up”, the window said.", "Level up,", "the window said.", True),
                    (first, "“Level up”, the window said.", "“Level up”,", "the window said.", False),
                    (first, "“Level up”.\n\nShe ran.", "Level up", ". She ran.", True),
                    (first, "« Ready! » the window said.", "Ready!", "the window said.", True),
                    (sign, "“Level up”. Mara ran.", "Level up", ". Mara ran.", True),
                    (sign, "“Level up”. Mara ran.", "Level up.", "Mara ran.", True),
                    (sign, "“Level up”. Mara ran.", "“Level up”.", "Mara ran.", False),
                    (sign, "“Dash” acquired.", "“Dash” acquired.", "", True),
                    (sign, "“Dash” acquired.", "Dash acquired.", "", False),
                    (sign, "« Ready! » the window said.", "Ready!", "the window said.", True),
                    (sign, "“Ready?” Mara asked.", "ready?", "Mara asked.", False),
                    (sign, "Skill “Dash” acquired.", "Skill“Dash”acquired.", "", False),
                    (sign, "Loading… 50%", "Loading…50%", "", False)):
                with self.subTest(mode=mode, source=source, message=message, lead=lead):
                    params = support.get_params(mode, model_system=True)
                    chunk = lead + (" " if lead == sign else "\n\n") + source
                    prefix = get_rows(("NARRATOR", lead)) if lead == first or mode == "auto" else support.get_marks_rows(lead)
                    if lead == sign and mode == "auto":
                        self.assertTrue(tp.get_segment_analysis(chunk, params)["auto_quote_spans"])
                    reply = [*prefix, {"type": "SYSTEM", "text": message}]
                    if tail:
                        reply.append({"type": "NARRATOR", "text": tail})
                    report = tp.validate_segment_for_params(chunk, reply, params)
                    self.assertEqual(valid, report["passed"], report["findings"])
                    if valid and (lead == first or mode == "auto"):
                        rows, _ = support.run_book(mode, chunk, reply, model_system=True)
                        self.assertEqual([message], [r["text"] for r in rows if r["speaker"] == "SYSTEM"])
            spoken = get_rows(("SPOKEN", "Level up"), ("NARRATOR", ", the window said."))
            self.assertTrue(tp.validate_segment_for_params(
                "“Level up”, the window said.", spoken, support.get_params(mode))["passed"])

    def test_outer_system_suffix_splits_and_drops_follow_speech(self):
        for mode in ("llm", "auto", "lexical"):
            for lead in ("Mara waited.", "The sign read “Closed” in red."):
                params = support.get_params(mode, model_system=True)
                prefix = (support.get_marks_rows(lead) if "sign" in lead and mode != "auto"
                          else get_rows(("NARRATOR", lead)))
                for suffix, left, right, valid in (
                        ("!?", "!", "?", True), ("!?", "!?", "", True), ("!?", "", "!?", True),
                        ("!?", "?", "!", False), (",", "!", "", False),
                        (",", "", "", None), (",", ",", ",", None), (".", ".", ".", None)):
                    chunk = lead + "\n\n“Level up”" + suffix + " the window said."
                    tail = (right + " the window said.").strip()
                    with self.subTest(mode=mode, lead=lead, suffix=suffix, left=left, right=right):
                        if valid is None:
                            speech = [*prefix, *get_rows(("SPOKEN", "Level up" + left), ("NARRATOR", tail))]
                            valid = tp.validate_segment_for_params(chunk, speech, support.get_params(mode))["passed"]
                            # The comma may be left out everywhere (#3784). Twice is another sign than the book has.
                            self.assertEqual(mode != "auto" or "sign" not in lead or not left, valid)
                        reply = [*prefix, *get_rows(("SYSTEM", "Level up" + left), ("NARRATOR", tail))]
                        report = tp.validate_segment_for_params(chunk, reply, params)
                        self.assertEqual(valid, report["passed"], report["findings"])
                        if valid:
                            self.assertTrue(is_completed_prefix_matching(
                                reply, [chunk], 1, auto_quote_roles=tp.get_segment_auto_quote_policy(params),
                                model_system=True))

    def test_adjacent_system_rows_share_only_the_outside_punctuation(self):
        for mode in ("llm", "auto", "lexical"):
            params = support.get_params(mode, model_system=True)
            for left, right, valid in (("!", "? More.", True), ("!?", "More.", True),
                                       ("", "!? More.", True), ("", "More.", True),
                                       ("!", "! More.", False), ("", "? More.", False)):
                with self.subTest(mode=mode, left=left, right=right):
                    source = "Mara waited.\n\n“Level up”!? More."
                    reply = get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", "Level up" + left),
                                     ("SYSTEM", right))
                    report = tp.validate_segment_for_params(source, reply, params)
                    self.assertEqual(valid, report["passed"], report["findings"])

    def test_system_opener_preserves_angle_speech_and_saved_speakers(self):
        roles = {"angle": "speech"}
        for mode in ("llm", "auto", "lexical"):
            for message in ("Skill “Dash acquired.", "“Skill Dash acquired.", "Skill Dash acquired “"):
                source = f"Mara waited.\n\n{message}\n\n<Over here.>\n\nShe ran."
                reply = get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", message),
                                 ("SPOKEN", "<Over here.>"), ("NARRATOR", "She ran."))
                with self.subTest(mode=mode, message=message):
                    params = support.get_params(mode, model_system=True, bracket_roles=roles)
                    analysis = tp.get_segment_analysis(source, params)
                    with patch_family(PASS_QUALITY_FAMILY, "analyze_outer_quote_regions", wraps=tp.analyze_outer_quote_regions) as parse:
                        report = tp.validate_segment_for_params(source, reply, params, analysis)
                    self.assertTrue(report["passed"], report["findings"])
                    self.assertTrue(any(call.args[0] == source.replace("“", " ") for call in parse.call_args_list))
                    rows, _ = support.run_book(mode, source, reply, model_system=True, bracket_roles=roles)
                    self.assertEqual("speech", rows[2].get("bracket_role"))
                    self.assertEqual([("NARRATOR", "Mara waited."), ("SYSTEM", message),
                                      ("MARA", "<Over here.>"), ("NARRATOR", "She ran.")],
                                     [(r["speaker"], r["text"]) for r in rows])

    def test_system_opener_preserves_speech_across_chunk_cuts(self):
        message = "Skill “Dash acquired."
        for mode in ("llm", "auto", "lexical"):
            params = support.get_params(mode, model_system=True)
            for index, chunks, reply in (
                    (1, ["Bob turned. “Listen to me", f"now,” he said.\n\n{message}\n\nShe ran."],
                     get_rows(("SPOKEN", "now,"), ("NARRATOR", "he said."), ("SYSTEM", message),
                              ("NARRATOR", "She ran."))),
                    (0, [f"Mara waited.\n\n{message}\n\n“Wait here,” Bob said. “Stay", "still,” he added."],
                     get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", message), ("SPOKEN", "Wait here,"),
                              ("NARRATOR", "Bob said."), ("SPOKEN", "Stay")))):
                with self.subTest(mode=mode, index=index):
                    analysis = list(tp.iter_chunk_quote_analyses(
                        chunks, auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[index]
                    self.assertEqual(1, analysis["initial_depth" if index else "final_depth"])
                    with patch_family(PASS_QUALITY_FAMILY, "analyze_outer_quote_regions", wraps=tp.analyze_outer_quote_regions) as parse:
                        report = tp.validate_segment_for_params(chunks[index], reply, params, analysis)
                    self.assertTrue(report["passed"], report["findings"])
                    masked = chunks[index].replace(message, "Skill  Dash acquired.")
                    calls = [call for call in parse.call_args_list if call.args[0] == masked]
                    self.assertTrue(calls)
                    call = calls[0]
                    self.assertEqual(analysis["initial_depth"], call.kwargs["initial_depth"])
                    self.assertEqual(bool(analysis["final_depth"]), call.kwargs["allow_open_end"])
                    bad = list(reply)
                    pos = 0 if index else -1
                    bad[pos] = dict(reply[pos], type="NARRATOR")
                    report = tp.validate_segment_for_params(chunks[index], bad, params, analysis)
                    self.assertIn("quote_region_misclassified", [f["code"] for f in report["findings"]])

    def test_system_edge_mark_stays_with_the_message(self):
        for mode in ("llm", "auto", "lexical"):
            params = support.get_params(mode, model_system=True)
            for message in ("“Skill Dash acquired.", "Skill Dash acquired “",
                            "Skill 「Dash acquired.", "Skill 『Dash acquired."):
                source = f"Mara waited.\n\n{message}\n\nShe ran."
                for text, kind, valid in ((message, "NARRATOR", True), (message, "SPOKEN", True),
                                          ("Skill Dash acquired.", "NARRATOR", False)):
                    with self.subTest(mode=mode, message=message, text=text, kind=kind):
                        reply = get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", text), (kind, "She ran."))
                        report = tp.validate_segment_for_params(source, reply, params)
                        self.assertEqual(valid, report["passed"], report["findings"])

    def test_unmatched_mark_in_system_does_not_open_speech_in_the_next_paragraph(self):
        source = "Mara waited.\n\nSkill “Dash acquired.\n\nShe ran."
        for mode in ("llm", "auto", "lexical"):
            for roles in (None, ROLES):
                params = support.get_params(mode, model_system=True, bracket_roles=roles)
                for message, kind, valid in (("Skill “Dash acquired.", "NARRATOR", True),
                                             ("Skill Dash acquired.", "NARRATOR", False),
                                             ("Skill “Dash acquired.", "SPOKEN", True)):
                    with self.subTest(mode=mode, roles=roles, message=message, kind=kind):
                        reply = get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", message), (kind, "She ran."))
                        report = tp.validate_segment_for_params(source, reply, params)
                        self.assertEqual(valid, report["passed"], report["findings"])

        # Auto still leaves an unrelated unpaired stretch to the model.
        source = "Mara waited.\n\nSkill “Dash” acquired.\n\n“Wait.\n\nShe ran."
        reply = get_rows(("NARRATOR", "Mara waited."), ("SYSTEM", "Skill “Dash” acquired."),
                         ("SPOKEN", "“Wait."), ("NARRATOR", "She ran."))
        params = support.get_params("auto", model_system=True)
        report = tp.validate_segment_for_params(source, reply, params)
        self.assertTrue(report["passed"], report["findings"])

    def test_system_alignment_refuses_inconsistent_label_evidence(self):
        source = "Mara left. Ready!"
        reply = get_rows(("NARRATOR", "Mara left."), ("SYSTEM", "Ready!"))
        analysis = {"regions": [dict(reply[0], source_label="Mara", text="Tom left."), reply[1]]}
        # A reply that drops the printed label is read against the label text.
        labelled = [dict(reply[0], source_label="Mara"), reply[1]]
        report = tp.validate_segment_for_params(source, labelled, support.get_params("llm", model_system=True), analysis)
        self.assertIn("segment_text_mismatch", [f["code"] for f in report["findings"]])
        # A resumed prefix counts the chunk's own words, which the label text contradicts.
        import pass_quality
        self.assertIsNone(pass_quality._get_system_checkpoint_end(labelled, 0, source, analysis))
        # A reply that keeps the label words is read against the chunk as written.
        report = tp.validate_segment_for_params(source, reply, support.get_params("llm", model_system=True), analysis)
        self.assertNotIn("segment_text_mismatch", [f["code"] for f in report["findings"]])

    def test_inner_pair_beside_unpaired_marks_keeps_the_chunk_speech(self):
        # Only the unpaired marks are literal. The inner pair still marks speech,
        # so a narration row relabelled SPOKEN is refused (#3130 round 11).
        def judge(source, rows, mode):
            params = support.get_params(mode, model_system=True)
            analysis = next(tp.iter_chunk_quote_analyses(
                [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
            return tp.validate_segment_for_params(source, get_rows(*rows), params, analysis)["passed"]

        import pass_quality
        for message, masked, modes in (
                # Two smallest masks fit; the lowest offsets break the tie (#3130 round 14).
                ('Quest "Find the “key””', "Quest  Find the “key ”", ("llm", "lexical", "auto")),
                # Both stray marks after a spaced pair: the pair keeps its marks.
                ("Quest „ Find the key “ « now ”", "Quest   Find the key “   now ”", ("llm", "lexical", "auto")),
                ("Quest 「Find the “key”»", "Quest  Find the “key” ", ("llm", "lexical", "auto")),
                # Stray marks that pair with each other cross the found pair: keep the pair.
                ('Quest " “Find the key” » ” now', "Quest   “Find the key    ” now", ("llm", "lexical", "auto")),
                ("Skill ‘Dash ‘Hero’ acquired.", "Skill  Dash ‘Hero’ acquired.", ("auto",)),
                # A stray mark inside the pair: only the stray mark is literal.
                ("Skill ‘Hero 'Dash acquired.’", "Skill ‘Hero  Dash acquired.’", ("auto",)),
                ("Skill ‘Hero 'o'clock acquired.’", "Skill ‘Hero  o'clock acquired.’", ("auto",)),
                # Two stray marks: neither alone lets the pair be read.
                ("Skill ‘Dash ‘Run ‘Hero’ acquired.", "Skill  Dash  Run ‘Hero’ acquired.", ("auto",)),
                # The `'` after `it` closes no span, so main does not read it
                # and it is not set aside (#3130 round 15).
                ("Quest ‘Find it' 'Level up’ 'Run now' done.", "Quest ‘Find it'  Level up’ 'Run now' done.", ("auto",))):
            for narration in ("Bob nodded.", "Bob's cart rolled on."):
                source = f"{narration}\n\n{message}"
                reply = get_rows(("NARRATOR", narration), ("SYSTEM", message))
                view = get_system_quote_analysis(source, reply, pass_quality.analyze_outer_quote_regions(source))
                with self.subTest(message=message, narration=narration):
                    self.assertEqual(f"{narration}\n\n{masked}", view["system_masked_source"])
                for mode in ("llm", "lexical", "auto"):
                    with self.subTest(message=message, narration=narration, mode=mode):
                        self.assertTrue(judge(source, [("NARRATOR", narration), ("SYSTEM", message)], mode))
                        if mode in modes:
                            self.assertFalse(judge(source, [("SPOKEN", narration), ("SYSTEM", message)], mode))

    def test_long_stretch_of_stray_marks_keeps_its_inner_pair(self):
        # The stretch from the stray `"` to the last `”` spans the whole long
        # message. Reading it must not recurse once per character (#3130 round 11).
        import pass_quality
        message = 'Quest "' + " up" * 2000 + " “Find” » ” now"
        source = f"Bob nodded.\n\n{message}"
        reply = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", message))
        view = get_system_quote_analysis(source, reply, pass_quality.analyze_outer_quote_regions(source))
        masked = 'Quest  ' + " up" * 2000 + " “Find    ” now"
        self.assertEqual(f"Bob nodded.\n\n{masked}", view["system_masked_source"])

    def test_stray_mark_inside_pair_and_single_wrapped_double_pair_keep_speech(self):
        # Stray marks inside any quote family or nested pair, or a single pair
        # wrapping a double pair, keep all paired marks unmasked (#3130 round 12).
        def judge(source, rows, mode):
            params = support.get_params(mode, model_system=True)
            analysis = next(tp.iter_chunk_quote_analyses(
                [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
            return tp.validate_segment_for_params(source, get_rows(*rows), params, analysis)["passed"]

        import pass_quality
        cases = (
            ("Quest Find “the »key” now", "Quest Find “the  key” now", ("llm", "lexical", "auto")),
            ("Quest Find „the 』key“ now", "Quest Find „the  key“ now", ("llm", "lexical", "auto")),
            ("Quest ‘Find the “key”’ now", None, ("llm", "lexical", "auto")),
            ("Quest 'Find the „key“' now", None, ("llm", "lexical", "auto")),
            ("Quest 'Find the „the »key« now“' now", None, ("llm", "lexical", "auto")),
            ('Quest Find “the "key” now', "Quest Find “the  key” now", ("llm", "lexical", "auto")),
            ("Quest Find «the ”key» now", "Quest Find «the  key» now", ("llm", "lexical", "auto")),
            ("Quest Find 「the »key」 now", "Quest Find 「the  key」 now", ("llm", "lexical", "auto")),
            ("Quest Find “the «key” now", "Quest Find “the  key” now", ("llm", "lexical", "auto")),
            ('Quest Find "the »key" now', 'Quest Find "the  key" now', ("llm", "lexical", "auto")),
            ("Quest Find „the »key“ now", "Quest Find „the  key“ now", ("llm", "lexical", "auto")),
            ("Quest Find “the «the 』key»” now", "Quest Find “the «the  key»” now", ("llm", "lexical", "auto")),
            ("Quest Find “the «the 『key»” now", "Quest Find “the «the  key»” now", ("llm", "lexical", "auto")),
            ("«Notice « “„Quest »Skill Hero«”” acquired", " Notice   “„Quest »Skill Hero«”” acquired",
             ("llm", "lexical", "auto")),
            ("Quest „“ring ring“ now", "Quest „ ring ring“ now", ("llm", "lexical", "auto")),
            ("Quest „“ ring ring“ now", "Quest „  ring ring“ now", ("llm", "lexical", "auto")),
            ("Quest „the »key “ now", "Quest „the  key “ now", ("llm", "lexical", "auto")),
            ('Quest »wait "Find 「wait gold Skill"« acquired', 'Quest »wait "Find  wait gold Skill"« acquired',
             ("llm", "lexical", "auto")),
            ("Skill “„ring “ring mark“ Hero” done", "Skill  „ring “ring mark“ Hero” done",
             ("llm", "lexical", "auto")),
            ("Quest ‘Find “the’ key” now", None, ("llm", "lexical", "auto")),
            # Main does not read the second `‘` (it follows a mark) as an opener,
            # so `‘‘wait wait’` is one span and nothing is masked. In `’'key`
            # main reads neither mark, so the chunk holds no quotation at all,
            # as with the option off (#3130 round 15).
            ("Skill ‘‘wait wait’ done", None, ("auto",)),
            ("Notice ’'key Dash ring the' now", None, ()),
        )
        for message, masked, modes in cases:
            source = f"Bob nodded.\n\n{message}"
            reply = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", message))
            view = get_system_quote_analysis(source, reply, pass_quality.analyze_outer_quote_regions(source))
            with self.subTest(message=message, mask_check=True):
                expected_masked = None if masked is None else f"Bob nodded.\n\n{masked}"
                self.assertEqual(expected_masked, view.get("system_masked_source"))
            for mode in ("llm", "lexical", "auto"):
                with self.subTest(message=message, mode=mode):
                    self.assertTrue(judge(source, [("NARRATOR", "Bob nodded."), ("SYSTEM", message)], mode))
                    if mode in modes:
                        self.assertFalse(judge(source, [("SPOKEN", "Bob nodded."), ("SYSTEM", message)], mode))

    def test_trailing_stray_marks_stay_with_system_row(self):
        # Every trailing run of mark-only pieces and punctuation stays with its
        # SYSTEM row when no word follows on the same line (#3130 round 12).
        messages = (
            "Quest Level up » ”",
            "Quest Level up « »",
            "Quest Level up ' '",
            "Quest Level up ”.",
            "Quest Level up 」」",
            "Quest Level up »”",
            "Quest Level up ” ”",
            "Quest Level up ” ”.",
            "Level up! ” »",
            "Quest “Find the key” » ”",
        )
        for tail in ("", "\n\nShe ran."):
            after = [("NARRATOR", "She ran.")] if tail else []
            for message in messages:
                source = f"Bob nodded.\n\n{message}{tail}"
                reply = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", message), *after)
                for mode in ("llm", "lexical", "auto"):
                    params = support.get_params(mode, model_system=True)
                    analysis = next(tp.iter_chunk_quote_analyses(
                        [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
                    with self.subTest(message=message, tail=bool(tail), mode=mode):
                        report = tp.validate_segment_for_params(source, reply, params, analysis)
                        self.assertTrue(report["passed"], report["findings"])
        # A spaced mark run before another word on the same line belongs to that
        # later row, and marks across a newline stay out of the earlier row.
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            same_line = "Mara read it. » ” Level up."
            good = get_rows(("NARRATOR", "Mara read it."), ("SYSTEM", "» ” Level up."))
            dropped = get_rows(("NARRATOR", "Mara read it."), ("SYSTEM", "Level up."))
            with self.subTest(boundary="same_line", mode=mode):
                self.assertTrue(tp.validate_segment_for_params(same_line, good, params)["passed"])
                self.assertFalse(tp.validate_segment_for_params(same_line, dropped, params)["passed"])
            cross_line = "Bob nodded.\n\nReady!\n\n» ”"
            short = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", "Ready!"))
            narr_short = get_rows(("SYSTEM", "Bob nodded."), ("NARRATOR", "Ready!"))
            with self.subTest(boundary="cross_line", mode=mode):
                self.assertFalse(tp.validate_segment_for_params(cross_line, short, params)["passed"])
                self.assertFalse(tp.validate_segment_for_params(cross_line, narr_short, params)["passed"])

    def test_stray_closer_before_same_line_text_stays_with_system_row(self):
        # A detached closing mark behind the message belongs to its row, also when words follow on the line (#3248).
        lead, said = ("NARRATOR", "Bob nodded."), ("NARRATOR", "Mara said.")
        run = ("SPOKEN", "Run!")
        cases = [(f"[Skill acquired] {mark} {opener}Run!{closer} Mara said.",
                  [("SYSTEM", f"[Skill acquired] {mark}"), run, said], True)
                 for mark, opener, closer in (("»", "«", "»"), ("”", "“", "”"), ("’", "‘", "’"), ("」", "「", "」"),
                                              ("“", "„", "“"), ("«", "»", "«"), ("» »", "«", "»"), ("” ’", "“", "”"),
                                              ("»”", "“", "”"))]
        cases += [
            ("[Skill acquired] » Mara said.", [("SYSTEM", "[Skill acquired] »"), said], True),
            ("[Alpha] » [Beta] Mara said.", [("SYSTEM", "[Alpha] »"), ("SYSTEM", "[Beta]"), said], True),
            ("[Alpha] » [Beta] Mara said.", [("SYSTEM", "[Alpha]"), ("SYSTEM", "» [Beta]"), said], True),
            # Only one row can have the mark, and only as often as it is printed.
            ("[Alpha] » [Beta] Mara said.", [("SYSTEM", "[Alpha] »"), ("SYSTEM", "» [Beta]"), said], False),
            ("[Skill acquired] » «Run!» Mara said.", [("SYSTEM", "[Skill acquired] » »"), run, said], False),
            ("[Skill acquired] » «Run!» Mara said.", [("SYSTEM", "[Skill acquired] ”"), run, said], False),
            ("[Skill acquired] » «Run!» Mara said.", [("SYSTEM", "[Skill acquired] !»"), run, said], False),
            ("[Skill acquired] » «Run!» Mara said.", [("SYSTEM", "[skill acquired] »"), run, said], False),
            # The row cannot take the opener of the speech, paired or not.
            ("[Skill acquired] «Run!» Mara said.", [("SYSTEM", "[Skill acquired] «"), run, said], False),
            ("[Skill acquired] » «Run!» Mara said.", [("SYSTEM", "[Skill acquired] » «"), run, said], False),
            ("[Skill acquired] « Run! » Mara said.", [("SYSTEM", "[Skill acquired] «"), run, said], False),
            ("[Skill acquired] « Run! Mara said.", [("SYSTEM", "[Skill acquired] «"), run, said], False),
            ("[Skill acquired] “Run! Mara said.", [("SYSTEM", "[Skill acquired] “"), run, said], False),
            ("[Skill acquired] «“Run!”» Mara said.",
             [("SYSTEM", "[Skill acquired] «"), run, said], False),
            # A mark that has its opening mark in the text, or that touches the message, can be the message's own.
            ("“ Level up! ” «Run!» Mara said.", [("SYSTEM", "Level up! ”"), run, said], False),
            ("‘Level up!’ » «Run!» Mara said.", [("SYSTEM", "‘Level up!’ »"), run, said], False),
            ("«Level up!» » «Run!» Mara said.", [("SYSTEM", "«Level up!» »"), run, said], False),
            ("[Skill “Iron” acquired] ” “Run!” Mara said.", [("SYSTEM", "[Skill “Iron” acquired] ”"), run, said], True),
            ("[Skill acquired] » «Run!» Mara said.", [("SYSTEM", "[Skill acquired]»"), run, said], False),
            ("‘ Guards’ vote ’ « Mara said.", [("SYSTEM", "‘ Guards’ vote ’ «"), said], False),
            # It can also close the speech in front of the message. An apostrophe closes nothing.
            ("“Go now. [Skill acquired] ” Mara said.",
             [("SPOKEN", "Go now."), ("SYSTEM", "[Skill acquired] ”"), said], False),
            ("‘Stay by the guards’ gate. [Skill acquired] ’ Mara said.",
             [("SPOKEN", "Stay by the guards’ gate."), ("SYSTEM", "[Skill acquired] ’"), said], False),
            ("‘Go now,’ Bob said. [Skill acquired] ’ ‘Run!’ Mara said.",
             [("SPOKEN", "Go now,"), ("NARRATOR", "Bob said."), ("SYSTEM", "[Skill acquired] ’"), run, said], True),
            ("[Skill acquired] \" \"Run!\" Mara said.", [("SYSTEM", "[Skill acquired] \""), run, said], False),
            # A dash can be the narrator's.
            ("[Skill acquired] — Mara said.", [("SYSTEM", "[Skill acquired] —"), said], False),
            # The other gates still apply.
            ("[Skill acquired] » «Run!» Mara said.",
             [("SYSTEM", "[Skill acquired] »"), ("NARRATOR", "Run!"), said], False)]
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            for text, rows, accepted in cases:
                source = "Bob nodded. " + text
                analysis = next(tp.iter_chunk_quote_analyses(
                    [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
                with self.subTest(source=source, rows=rows, mode=mode):
                    report = tp.validate_segment_for_params(source, get_rows(lead, *rows), params, analysis)
                    self.assertEqual(accepted, report["passed"], report["findings"])
            # The same after speech that the chunk before this one opened.
            chunks = ["Tom said, «Wait", "for now.»\n\n[Skill acquired] » «Run!» Mara said."]
            analysis = list(tp.iter_chunk_quote_analyses(
                chunks, auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[1]
            for text, accepted in (("[Skill acquired] »", True), ("[Skill acquired] » »", False)):
                with self.subTest(text=text, mode=mode, carried=True):
                    rows = get_rows(("SPOKEN", "for now."), ("SYSTEM", text), run, said)
                    report = tp.validate_segment_for_params(chunks[1], rows, params, analysis)
                    self.assertEqual(accepted, report["passed"], report["findings"])

    def test_malformed_row_beside_a_stray_closer_is_reported(self):
        # The place of a stray mark comes from the rows, so a broken row must still end in a finding (#3248).
        source = "Bob nodded. [Skill acquired] » «…?» Mara said."
        good = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", "[Skill acquired] »"), ("SYSTEM", "…?"),
                        ("NARRATOR", "Mara said."))
        params = support.get_params("auto", model_system=True)
        analysis = next(tp.iter_chunk_quote_analyses(
            [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
        self.assertTrue(tp.validate_segment_for_params(source, good, params, analysis)["passed"])
        for index in range(len(good)):
            for row in (None, "Mara", {}, {"type": "SYSTEM"}, {"type": "SYSTEM", "text": None},
                        {"type": "SYSTEM", "text": ""}, {"type": "SYSTEM", "text": "»"}):
                with self.subTest(index=index, row=row):
                    rows = [*good[:index], row, *good[index + 1:]]
                    self.assertFalse(tp.validate_segment_for_params(source, rows, params, analysis)["passed"])

    def test_empty_and_blank_pairs_keep_quote_region_unmasked(self):
        # Main's `_paired_quote_intervals` pairs empty and whitespace-only pairs.
        # SYSTEM pairing uses the same function, so nothing is masked and flips
        # stay refused across all three modes (#3130 round 13, finding 1).
        import pass_quality
        messages = (
            "Title: 「 」",
            "Name: “ ”",
            "Quest Level up « »",
            "Quest «» now",
            "Quest „“ now",
            "Quest “” now",
            'Quest "" now',
            "Quest ＂＂ now",
        )
        for message in messages:
            source = f"Bob nodded.\n\n{message}"
            faithful = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", message))
            flip = get_rows(("SPOKEN", "Bob nodded."), ("SYSTEM", message))
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)
                policy = tp.get_segment_auto_quote_policy(params)
                analysis = next(tp.iter_chunk_quote_analyses(
                    [source], auto_quote_roles=policy, bracket_roles=params.bracket_roles))
                with self.subTest(message=message, mode=mode):
                    view = get_system_quote_analysis(source, faithful, analysis, auto_quote_roles=policy)
                    self.assertIsNone(view.get("system_masked_source"))
                    self.assertEqual({}, pass_quality._get_system_literal_marks(source, faithful))
                    self.assertTrue(tp.validate_segment_for_params(source, faithful, params, analysis)["passed"])
                    self.assertFalse(tp.validate_segment_for_params(source, flip, params, analysis)["passed"])

    def test_guillemet_stray_in_single_pair_elisions_and_generator_shapes(self):
        # Round 13 finding 2: stray guillemet inside `»…«` inside a single pair
        # (2a), elision apostrophe after a single opener (2b), and the two
        # score12 generator cases keep all paired marks unmasked and refuse flips.
        import pass_quality

        def judge(source, rows, mode, *, on=True):
            params = support.get_params(mode, **({"model_system": True} if on else {}))
            policy = tp.get_segment_auto_quote_policy(params)
            analysis = next(tp.iter_chunk_quote_analyses(
                [source], auto_quote_roles=policy, bracket_roles=params.bracket_roles))
            return tp.validate_segment_for_params(source, get_rows(*rows), params, analysis)["passed"]

        # 2a: stray `»` inside `»…«` inside `‘…’` (alone and with a later speech turn).
        msg_2a = "Skill gold ‘»Go!» Go!«’ done"
        src_2a = f"Bob nodded.\n\n{msg_2a}"
        faith_2a = [("NARRATOR", "Bob nodded."), ("SYSTEM", msg_2a)]
        flip_2a = [("SPOKEN", "Bob nodded."), ("SYSTEM", msg_2a)]
        view_2a = get_system_quote_analysis(src_2a, get_rows(*faith_2a),
                                            pass_quality.analyze_outer_quote_regions(src_2a))
        with self.subTest(case="2a-mask"):
            self.assertEqual("Bob nodded.\n\nSkill gold ‘»Go!  Go!«’ done", view_2a.get("system_masked_source"))
        for mode in ("llm", "lexical", "auto"):
            with self.subTest(case="2a-alone", mode=mode):
                self.assertTrue(judge(src_2a, faith_2a, mode))
                self.assertFalse(judge(src_2a, flip_2a, mode))

        msg_2a_turn = "Skill level gold ‘»Run!» Run!«’. done!"
        src_2a_turn = f"Bob nodded.\n\n{msg_2a_turn}\n\n“Run!” Mara said."
        faith_2a_turn = [("NARRATOR", "Bob nodded."), ("SYSTEM", msg_2a_turn),
                         ("SPOKEN", "Run!"), ("NARRATOR", "Mara said.")]
        flip_a_2a_turn = [("SPOKEN", "Bob nodded."), ("SYSTEM", msg_2a_turn),
                          ("SPOKEN", "Run!"), ("NARRATOR", "Mara said.")]
        flip_b_2a_turn = [("NARRATOR", "Bob nodded."), ("SYSTEM", msg_2a_turn),
                          ("NARRATOR", "Run!"), ("NARRATOR", "Mara said.")]
        for mode in ("llm", "lexical", "auto"):
            with self.subTest(case="2a-turn", mode=mode):
                self.assertTrue(judge(src_2a_turn, faith_2a_turn, mode))
                self.assertFalse(judge(src_2a_turn, flip_a_2a_turn, mode))
                self.assertFalse(judge(src_2a_turn, flip_b_2a_turn, mode))

        # 2b: elision apostrophe directly after a single opener (never masked).
        for msg_2b in ("Quest ‘’Tis done’ now", "Notice ''Tis done' now", "Skill ''em' Quest acquired."):
            src_2b = f"Bob nodded.\n\n{msg_2b}"
            faith_2b = [("NARRATOR", "Bob nodded."), ("SYSTEM", msg_2b)]
            flip_2b = [("SPOKEN", "Bob nodded."), ("SYSTEM", msg_2b)]
            flip_2b_off = [("SPOKEN", "Bob nodded."), ("NARRATOR", msg_2b)]
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)
                policy = tp.get_segment_auto_quote_policy(params)
                analysis = next(tp.iter_chunk_quote_analyses(
                    [src_2b], auto_quote_roles=policy, bracket_roles=params.bracket_roles))
                with self.subTest(case="2b", message=msg_2b, mode=mode):
                    view = get_system_quote_analysis(src_2b, get_rows(*faith_2b), analysis, auto_quote_roles=policy)
                    self.assertIsNone(view.get("system_masked_source"))
                    self.assertTrue(judge(src_2b, faith_2b, mode))
                    self.assertEqual(judge(src_2b, flip_2b_off, mode, on=False), judge(src_2b, flip_2b, mode))
                    if mode == "auto":
                        self.assertFalse(judge(src_2b, flip_2b, mode))

        # Score12 generator case 1 (long tail layout) and case 2 (German + non-German strays).
        msg_tail = (
            'Notice x2 the "Run! wait? ＂’twas Hero… 「key \'em」 key. '
            '『now, ring』.”『＂,"! level 「『don\'t Quest "level level"』 now,＂ 」 key'
        )
        src_tail = f"{msg_tail}\n\nBob nodded."
        faith_tail = [("SYSTEM", msg_tail), ("NARRATOR", "Bob nodded.")]
        flip_tail = [("SYSTEM", msg_tail), ("SPOKEN", "Bob nodded.")]
        for mode in ("llm", "lexical", "auto"):
            with self.subTest(case="gen-tail", mode=mode):
                self.assertTrue(judge(src_tail, faith_tail, mode))
                self.assertFalse(judge(src_tail, flip_tail, mode))

        msg_german = "Quest „'em ’twas “＂Hero… Hero…＂」”＂ Run!“ 'ring“ key.', done!"
        src_german = f"Bob nodded.\n\n{msg_german}\n\n“Run!” Mara said."
        faith_german = [("NARRATOR", "Bob nodded."), ("SYSTEM", msg_german),
                        ("SPOKEN", "Run!"), ("NARRATOR", "Mara said.")]
        flip_a_german = [("SPOKEN", "Bob nodded."), ("SYSTEM", msg_german),
                         ("SPOKEN", "Run!"), ("NARRATOR", "Mara said.")]
        flip_b_german = [("NARRATOR", "Bob nodded."), ("SYSTEM", msg_german),
                         ("NARRATOR", "Run!"), ("NARRATOR", "Mara said.")]
        for mode in ("llm", "lexical", "auto"):
            with self.subTest(case="gen-german", mode=mode):
                self.assertTrue(judge(src_german, faith_german, mode))
                self.assertFalse(judge(src_german, flip_a_german, mode))
                self.assertFalse(judge(src_german, flip_b_german, mode))

        # Additional edge shapes pinned from round 13 generators and mutants:
        # closer-shaped guillemet stray without enclosing single quote, nested
        # single quote with stray `’`, German opener-shaped stray `”`, and
        # German deeper closer before a second English pair.
        for msg_extra, expected_extra in (
                ("Quest »Go!» Go!« now", "Quest  Go!» Go!« now"),
                # Main pairs `'don't x2’'` inside `‘…’`; the `’` closes no span,
                # so it is neutral and nothing is masked (#3130 round 15).
                ("Notice Run! Quest ‘x2 x2 'don't x2’', ring’ now", None),
                ('Quest Dash „＂Run! "gate" ‘Hero…’!＂ ”Run!”!',
                 'Quest Dash „＂Run! "gate" ‘Hero…’!＂  Run!”!'),
                ("Quest Find „the »key“ “ok” now", "Quest Find „the  key“ “ok” now")):
            src_extra = f"Bob nodded.\n\n{msg_extra}"
            faith_extra = [("NARRATOR", "Bob nodded."), ("SYSTEM", msg_extra)]
            flip_extra = [("SPOKEN", "Bob nodded."), ("SYSTEM", msg_extra)]
            view_extra = get_system_quote_analysis(
                src_extra, get_rows(*faith_extra), pass_quality.analyze_outer_quote_regions(src_extra))
            with self.subTest(case="extra", message=msg_extra):
                self.assertEqual(expected_extra and f"Bob nodded.\n\n{expected_extra}",
                                 view_extra.get("system_masked_source"))
                self.assertTrue(judge(src_extra, faith_extra, "auto"))
                flip_extra_off = [("SPOKEN", "Bob nodded."), ("NARRATOR", msg_extra)]
                if not judge(src_extra, flip_extra_off, "auto", on=False):
                    self.assertFalse(judge(src_extra, flip_extra, "auto"))

    def test_long_single_quote_stray_message_runs_in_linear_time(self):
        # Single-quote and German-stray pairing must stay linear (ratio check on
        # 1,500 vs 3,000 marks rather than a fixed wall-clock bound on the whole
        # gate, #3130 round 13 nit 4 & nit 5), and elision apostrophes stay unmasked.
        import pass_quality

        def time_call(fn):
            start = time.perf_counter()
            fn()
            return time.perf_counter() - start

        # The smallest-mask search reads at most `_SYSTEM_MASK_SEARCH_BUDGET`
        # characters per window (#3130 round 14). A row of many strays passes
        # the budget and keeps every mark (fail closed), so the cost of finding
        # its marks grows with the row's length, not with the number of masks.
        def literal_marks(message):
            return lambda: pass_quality._get_system_literal_marks(
                f"Bob nodded.\n\n{message}", get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", message)))

        s_1500 = "Skill " + "‘Dash " * 1500 + "‘Hero’ acquired."
        s_3000 = "Skill " + "‘Dash " * 3000 + "‘Hero’ acquired."
        g_1500 = "Quest " + "„ " * 1500 + "„key“ now"
        g_3000 = "Quest " + "„ " * 3000 + "„key“ now"
        for name, short, long in (("single", s_1500, s_3000), ("German", g_1500, g_3000)):
            with self.subTest(shape=name):
                self.assertEqual({}, literal_marks(short)())
                t_1 = time_call(literal_marks(short))
                t_2 = time_call(literal_marks(long))
                self.assertLessEqual(t_2, max(t_1 * 3.0, 0.05),
                                     f"{name} stray search grew superlinearly: 1500={t_1:.4f}s 3000={t_2:.4f}s")

        # Past the budget the row's marks are unverifiable: nothing is masked
        # and the gate refuses the reply, faithful or flipped (fail closed).
        # Elision apostrophes are no quote marks, so that row needs no search.
        for message, unverified in ((s_1500, True), ("Skill ‘Hero’ " + "'em " * 1500 + "acquired.", False)):
            source = f"Bob nodded.\n\n{message}"
            faithful = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", message))
            flip = get_rows(("SPOKEN", "Bob nodded."), ("SYSTEM", message))
            for mode in ("llm", "auto"):
                params = support.get_params(mode, model_system=True)
                policy = tp.get_segment_auto_quote_policy(params)
                analysis = next(tp.iter_chunk_quote_analyses([source], auto_quote_roles=policy))
                view = get_system_quote_analysis(source, faithful, analysis, auto_quote_roles=policy)
                with self.subTest(unverified=unverified, mode=mode):
                    self.assertIsNone(view.get("system_masked_source"))
                    self.assertEqual((1,) if unverified else (), view.get("system_unverified_rows", ()))
                    report = tp.validate_segment_for_params(source, faithful, params, analysis)
                    self.assertEqual(not unverified, report["passed"])
                    self.assertEqual([2] if unverified else [], [
                        finding["entry_number"] for finding in report["findings"]
                        if finding["code"] == "system_marks_unverified"])
                    if unverified or mode == "auto":
                        self.assertFalse(tp.validate_segment_for_params(source, flip, params, analysis)["passed"])

    def test_stray_marks_are_masked_together_on_the_whole_message(self):
        # Doubles and singles are masked in one set, so a guillemet pair is
        # read on the fully masked message, and an empty pair's closer that
        # touches a word still pairs (#3130 round 14, score13 findings 1 to 3).
        # When several smallest sets fit, each is listed and a reply passes
        # only when it passes under every one (#3130 round 15). Each verdict
        # equals the verdict on the chunks with only each set's marks removed,
        # combined that way.
        import pass_quality

        layouts = {
            "alone": lambda m: ("Bob nodded.\n\n" + m, [("NARRATOR", "Bob nodded."), ("SYSTEM", m)], 0, None),
            "inline": lambda m: ("Bob nodded. " + m, [("NARRATOR", "Bob nodded."), ("SYSTEM", m)], 0, None),
            "tail": lambda m: (m + "\n\nBob nodded.", [("SYSTEM", m), ("NARRATOR", "Bob nodded.")], 1, None),
            "single_turn": lambda m: ("‘Run home,’ Mara said.\n\nBob nodded.\n\n" + m,
                                      [("SPOKEN", "Run home,"), ("NARRATOR", "Mara said."),
                                       ("NARRATOR", "Bob nodded."), ("SYSTEM", m)], 2, 0),
            "inline_speech": lambda m: ("Bob nodded. " + m + " “Run!” Mara said.",
                                        [("NARRATOR", "Bob nodded."), ("SYSTEM", m), ("SPOKEN", "Run!"),
                                         ("NARRATOR", "Mara said.")], 0, 2),
        }
        # (layout, message, [masked offsets in the message, per smallest set], {mode: (faithful, flip A, flip B)})
        refused = {mode: (True, False, None) for mode in ("llm", "lexical", "auto")}
        turn = {"llm": (False, False, True), "lexical": (False, False, True), "auto": (True, False, False)}
        tie = {"llm": (False, False, True), "lexical": (False, False, True), "auto": (False, False, False)}
        # #3215 reads the tagged single-quoted turn in the non-Auto modes too.
        turn_single = {**turn, "llm": (True, False, False), "lexical": (True, False, False)}
        tie_single = {**tie, "llm": (True, False, False), "lexical": (True, False, False)}
        # A reply that keeps a whole-quoted message's pair is refused.
        whole = {mode: (False, False, False) for mode in ("llm", "lexical", "auto")}
        free = {"llm": (True, True, None), "lexical": (True, True, None), "auto": (True, False, None)}
        inner_speech = {mode: (True, False, False) for mode in ("llm", "lexical", "auto")}
        cases = (
            ("alone", "Quest «\" »‘", [{7, 10}], refused),
            ("alone", "Quest Dash «\" »‘", [{12, 15}], refused),
            ("alone", "Quest «\"x »‘", [{7, 11}], refused),
            # The `‘` after `now,` is no opener and touches no guillemet:
            # main does not read it, so it stays (#3130 round 15).
            ("tail", "Skill now, ‘ Dash «\" »‘", [{19, 22}], refused),
            ("single_turn", "Quest »‘“”Run’« now”", [{19}], turn_single),
            ("single_turn", "Quest »‘“”n’«”", [{13}], turn_single),
            ("single_turn", "Quest »“”Run« now”", [{17}], turn_single),
            ("tail", "Quest key «'« '“ ” …'» Run! »x3", [{11}, {14}], refused),
            ("single_turn", "System Quest path »Hero… ‘Dash gate\" “go— ring” 'Run!’ 「„the“. 6\"」« "
                            "「Dash \"HP+10\" … »the« „the”,\" o'clock」, x3", [{35, 48}], turn_single),
            ("single_turn", "System\" „HP+10\" HP+10\"‘ ＂\" \"” … ＂＂", [{6, 24}], turn_single),
            ("single_turn", "Quest \" gold x2 ＂'em 'Tis ‘gold’ Dash 'Mrs. „\" HP+10\"”'＂", [{6, 45}], turn_single),
            # The row's trailing ` …` is read with it: a `«` that ends the
            # text would read as a closer.
            ("alone", "Notice path «„ ” key» « …", [{22}], refused),
            ("tail", "Notice path «„ ” key» « …", [{22}], refused),
            # Main reads the `'` after `‘` as no opener, so either `‘` or the
            # `'` before `’` is the stray: two readings, both checked.
            ("single_turn", "Quest ‘'HP+10\"'’ \"’Twas\" x3", [{6}, {14}], turn_single),
            # Score14 finding 2: the smallest sets disagree, so both are read and
            # Auto refuses flip B (and the faithful reply one reading refuses).
            ("single_turn", "Skill “„ring “ring mark“ Hero” done", [{6}, {13}], tie_single),
            ("single_turn", "Quest „“ ring ring“ now", [{7}, {18}], tie_single),
            # Score14 finding 1: a word-final apostrophe closes no span, so main
            # does not read it. These rows need no mask; the verdicts are option off's.
            ("alone", "Quest ‘Find the ring’ for the Knights’ guild", [set()], free),
            ("inline", "Skill ‘Hunter’s Eye’ acquired, goin’ strong", [set()], free),
            ("tail", "Notice: the ‘Old Mill’ is closed till mornin’", [set()], free),
            # Single quotes are the only marks here, so outside Auto just the tagged turn is settled (#3215).
            ("single_turn", "Title ‘Wolf Friend’ granted by the players’ vote", [set()],
             {"llm": (True, True, False), "lexical": (True, True, False), "auto": (True, False, False)}),
            # Only `「` is unpaired; `‘ring’` keeps its marks, so Auto refuses flip A.
            ("inline", "「Notice ‘ring’ go— mornin’", [{0}], free),
            # Score14 finding 3: in the whole text `‘n’ x’` is one span (`rock
            # ’n’ roll`), so only the last mark is the stray.
            ("alone", "Skill ‘n’ x’ ”", [{13}], free),
            ("alone", "Quest ‘n’ gold’ »", [{16}], free),
            # A masked stray before a whole-quoted message: the row still
            # starts at the quote, so a reply keeping its pair is refused as
            # on the chunk without the stray (#3130 round 15).
            ("single_turn", "„ «Skill an» ’", [{0}], whole),
            ("single_turn", "“ 『Notice wait? 6\" 『x2 now,』", [{0, 2}, {0, 19}], whole),
            # Whether `“` after `x2` is an inch mark depends on the other
            # marks, so it may be masked: two marks, not four.
            ("alone", "Skill ＂ Dash key „「x2“」 'em“. done!", [{6, 21}],
             {mode: (True, False, None) for mode in ("llm", "lexical", "auto")}),
            # Score15 finding 1 + round 17 nit 3: main's single scan runs once on
            # the whole text without re-scanning span content and pops empty
            # pairs (`''`, `‘’`) at every depth. These five rows have `’‘` (not
            # an opener) and a top-level empty `‘’` that main pops with no failed
            # range, so nothing is masked (matching main's unmasked reading).
            ("tail", "Skill ’‘Iron ‘’ Skin’ acquired", [set()],
             {mode: (True, True, None) for mode in ("llm", "lexical", "auto")}),
            ("tail", "Quest ’‘Rock ‘’ Roll’ for the Mages’ guild", [set()],
             {mode: (True, True, None) for mode in ("llm", "lexical", "auto")}),
            ("alone", "Quest ’'Fire ‘’ Ice' for the players' guild", [set()],
             {mode: (True, True, None) for mode in ("llm", "lexical", "auto")}),
            ("inline", "Title ’‘Lord ‘’ Lady’ granted by the Knights‘’ vote", [set()],
             {mode: (True, True, None) for mode in ("llm", "lexical", "auto")}),
            ("tail", "Quest ’'Lord ‘’ Lady': bring goin’ the ring", [set()],
             {mode: (True, True, None) for mode in ("llm", "lexical", "auto")}),
            # Single_turn row from score15 finding 1 (round 17 nit 3): with the
            # top-level empty `‘’` (34, 35) paired by main's scan, two 3-mark
            # sets suffice instead of six 4-mark sets. Auto refused the right reply until #3784.
            ("single_turn", 'Quest Hero… ‘“ "go— nothin’” „ 6" ‘’„o’”＂ gate',
             [{15, 29, 40}, {15, 36, 40}], turn_single),
            # Score15 finding 1 stray-free and context-loss rows: consistent as
            # written under main's single scan, so nothing is masked.
            ("tail", "Title ‘Lord ‘’ Lady’ granted", [set()], free),
            ("tail", "Title ‘Dragon’s Bane ‘’ granted by the Guards’ vote", [set()], free),
            ("alone", "Quest key ‘‘Dash ’ome 'o'clock' …’", [set()], free),
            # Round 17 nit 3: four top-level empty pairs cost no ties and pass
            # in every mode instead of overflowing `_SYSTEM_MASK_TIE_LIMIT`.
            ("alone", "Skill '' Dash '' Dash '' Dash '' Dash done", [set()],
             {mode: (True, True, None) for mode in ("llm", "lexical", "auto")}),
            ("alone", "Skill ‘’ Dash ‘’ Dash ‘’ Dash ‘’ Dash done", [set()],
             {mode: (True, True, None) for mode in ("llm", "lexical", "auto")}),
            # Score15 finding 2 & score16 finding 1 (rounds 16 and 17): every
            # quote mark is a candidate, including marks inside multi-character
            # word tokens (`Rock'n'`, `rock’n’`). Masking the first mark of an
            # attached or spaced `’n’` / `'n'` elision lets the second close a
            # span, so Auto refuses flip A under the tie rule. The comma in the
            # quote leaves its role to the reply, but not the text outside (#2928).
            ("alone", "Status: Knights’ HP ‘+10, ‘rock ’n’ roll’ active", [{20}, {26}, {32}], free),
            ("alone", "Status: Knights’ HP ‘+10, ‘rock’n’ roll’ active", [{20}, {26}, {31}], free),
            ("single_turn", "Title 「Old ＂ ‘Mill」 and „rock ’n’ roll“ granted", [{11, 13}, {11, 30}], tie_single),
            ("single_turn", "Title 「Old ＂ ‘Mill」 and „rock’n’ roll“ granted", [{11, 13}, {11, 29}], tie_single),
            ("inline", "[Skill ‘ 'Rock'n' Roll’ acquired]", [{9}, {14}], free),
            # Auto reads `‘ … ’` whole here (#3784). Its role is only a guess, so no row of the chunk is checked, as for
            # `Status: ‘It is fine’ active`.
            ("alone", "Status: Guards’ HP +10,’ ‘ 'Rock'n' Roll’ active", [{27}, {32}], {**free, "auto": (True, True, None)}),
            ("alone", "【Notice】 ‘ 'Rock'n'「 Roll’ for the Joneses’ party", [{11, 19}, {16, 19}], free),
            ("tail", "[Skill ‘ 'Rock'n' Roll’ acquired]", [{9}, {14}], free),
            ("alone", "[Skill ‘ 'Salt'n' Pepper’ acquired]", [{9}, {14}], free),
            ("alone", "[Skill ‘ 'Rock 'n' Roll’ acquired]", [{9}, {15}], free),
            ("alone", "[Skill ‘ ‘Rock’n’ Roll’ acquired]", [set()], free),
            ("alone", "’ ‘Title '' „rock’n’ roll“ granted ’cause", [{2}, {17}], refused),
            # Score17 nit 5 (round 18): every mark inside one word is a
            # candidate, not only the first (`'Rock'n'Roll'n'`).
            ("inline_speech", "[Skill 'Rock'n'Roll'n' acquired]", [{7}, {19}], inner_speech),
        )

        def judge(source, rows, mode):
            params = support.get_params(mode, model_system=True)
            analysis = next(tp.iter_chunk_quote_analyses(
                [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
            passed = tp.validate_segment_for_params(source, get_rows(*rows), params, analysis)["passed"]
            # The book's bracket choice reads each smallest mask's own bracket view.
            bracketed = support.get_params(mode, model_system=True, bracket_roles=ROLES)
            self.assertEqual(passed, tp.validate_segment_for_params(source, get_rows(*rows), bracketed)["passed"])
            return passed

        def verdicts(source, rows, flip_a, flip_b, mode):
            spoken = [("SPOKEN" if i == flip_a else kind, text) for i, (kind, text) in enumerate(rows)]
            result = [judge(source, rows, mode), judge(source, spoken, mode), None]
            if flip_b is not None:
                result[2] = judge(source, [("NARRATOR" if i == flip_b else kind, text)
                                           for i, (kind, text) in enumerate(rows)], mode)
            return tuple(result)

        for layout, message, masks, expected in cases:
            source, rows, flip_a, flip_b = layouts[layout](message)
            offset = source.index(message)
            view = get_system_quote_analysis(source, get_rows(*rows), pass_quality.analyze_outer_quote_regions(source))
            got = [{i - offset for i, (raw, seen) in enumerate(zip(source, other.get("system_masked_source", source),
                                                                   strict=True)) if raw != seen}
                   for other in (view, *view.get("system_mask_alternatives", ()))]
            cleans = [layouts[layout](" ".join("".join(" " if i in masked else char
                                                       for i, char in enumerate(message)).split()))
                      for masked in masks]
            with self.subTest(message=message, layout=layout):
                self.assertEqual(masks, got)
            for mode, want in expected.items():
                with self.subTest(message=message, layout=layout, mode=mode):
                    self.assertEqual(want, verdicts(source, rows, flip_a, flip_b, mode))
                    each = [verdicts(clean[0], clean[1], flip_a, flip_b, mode) for clean in cleans]
                    self.assertEqual(want, tuple(None if want[i] is None else all(v[i] for v in each)
                                                 for i in range(3)))

        # Score15 finding 1 faithful-refusal rows (round 16): under main's single
        # scan (no re-scan), masking only the real stray leaves the empty inner
        # `‘’` paired. The two whole-quoted rows accept the dropped-pair reply and
        # refuse the verbatim reply in all three modes; the two-message chunk
        # drops from 12 views (over the tie cap) to 3 views and accepts verbatim.
        for label, source, rows, dropped, flip_a, flip_b, expected_masks, want in (
                ("alone-drop", "Bob nodded.\n\n‘Warning: ‘Lord ‘’ Lady’ expires„ mornin’",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "‘Warning: ‘Lord ‘’ Lady’ expires„ mornin’")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "Warning: ‘Lord ‘’ Lady’ expires„ mornin")],
                 0, None, [{13 + 32}], (False, True, False, None)),
                ("speech-before-drop",
                 "«Halt!» Mara said.\n\nBob nodded.\n\n‘Notice: the ‘ „‘Fire ‘’ Ice’ is closed till o’",
                 [("SPOKEN", "Halt!"), ("NARRATOR", "Mara said."), ("NARRATOR", "Bob nodded."),
                  ("SYSTEM", "‘Notice: the ‘ „‘Fire ‘’ Ice’ is closed till o’")],
                 [("SPOKEN", "Halt!"), ("NARRATOR", "Mara said."), ("NARRATOR", "Bob nodded."),
                  ("SYSTEM", "Notice: the ‘ „‘Fire ‘’ Ice’ is closed till o")],
                 2, 0, [{33 + 15}], (False, True, False, False)),
                ("two-msgs",
                 "Bob nodded.\n\nTitle ‘Rock ‘’ Roll’ and』 'Fire ‘’ Ice' 'granted\n\n"
                 "Title «»Knight o’ the Vale»» and „Wolf Friend“ granted",
                 [("NARRATOR", "Bob nodded."),
                  ("SYSTEM", "Title ‘Rock ‘’ Roll’ and』 'Fire ‘’ Ice' 'granted"),
                  ("SYSTEM", "Title «»Knight o’ the Vale»» and „Wolf Friend“ granted")],
                 None, 0, None,
                 [{13 + 24, 13 + 40, 63 + 7, 63 + 26},
                  {13 + 24, 13 + 40, 63 + 7, 63 + 27},
                  {13 + 24, 13 + 40, 63 + 26, 63 + 27}],
                 (True, None, False, None)),
        ):
            view = get_system_quote_analysis(source, get_rows(*rows), pass_quality.analyze_outer_quote_regions(source))
            got = [{i for i, (raw, seen) in enumerate(zip(source, other.get("system_masked_source", source),
                                                          strict=True)) if raw != seen}
                   for other in (view, *view.get("system_mask_alternatives", ()))]
            with self.subTest(faithful_repro=label):
                self.assertEqual(expected_masks, got)
                self.assertNotIn("system_unverified_rows", view)
            for mode in ("llm", "lexical", "auto"):
                with self.subTest(faithful_repro=label, mode=mode):
                    got_v = (judge(source, rows, mode),
                             None if dropped is None else judge(source, dropped, mode),
                             judge(source, [("SPOKEN" if i == flip_a else k, t) for i, (k, t) in enumerate(rows)], mode),
                             None if flip_b is None else judge(
                                 source, [("NARRATOR" if i == flip_b else k, t) for i, (k, t) in enumerate(rows)], mode))
                    self.assertEqual(want, got_v)

        # Score16 finding 2 (round 17): an inline whole-quoted SYSTEM row with
        # a space after its outer opener (or before its closer) widens its
        # window across same-line spaces to the matching outer mark, so the
        # dropped-pair reply passes in all three modes and the verbatim reply
        # stays refused. Adjacent earlier or later quotations are never stolen.
        for label, source, verbatim, dropped, expected_drop_masks, want_v, want_d in (
                ("noted-inline-spaced", 'Bob nodded. 『 „Skill „Swift Step“ "Lv. 2 x3』',
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", '『 „Skill „Swift Step“ "Lv. 2 x3』')],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", '„Skill „Swift Step“ "Lv. 2 x3')],
                 [{14, 34}, {21, 34}], False, True),
                ("noted-inline-unspaced", 'Bob nodded. 『„Skill „Swift Step“ "Lv. 2 x3』',
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", '『„Skill „Swift Step“ "Lv. 2 x3』')],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", '„Skill „Swift Step“ "Lv. 2 x3')],
                 [{13, 33}, {20, 33}], False, True),
                ("noted-alone", 'Bob nodded.\n\n『 „Skill „Swift Step“ "Lv. 2 x3』',
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", '『 „Skill „Swift Step“ "Lv. 2 x3』')],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", '„Skill „Swift Step“ "Lv. 2 x3')],
                 [{15, 35}, {22, 35}], False, True),
                ("noted-no-stray", "Bob nodded. 『 Skill „Swift Step“ Lv. 2 x3』",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "『 Skill „Swift Step“ Lv. 2 x3』")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "Skill „Swift Step“ Lv. 2 x3")],
                 [set()], False, True),
                ("noted-one-stray", "Bob nodded. 『 „Skill „Swift Step“ Lv. 2 x3』",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "『 „Skill „Swift Step“ Lv. 2 x3』")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "„Skill „Swift Step“ Lv. 2 x3")],
                 [{14}, {21}], False, True),
                ("noted-corner-keep", "Bob nodded. 「 “Skill “Swift Step” acquired」",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "「 “Skill “Swift Step” acquired」")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "“Skill “Swift Step” acquired")],
                 [{14}, {21}], True, False),
                ("french-guillemet-inline", "Bob nodded. « „Quest „Old Mill“ done»",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "« „Quest „Old Mill“ done»")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "„Quest „Old Mill“ done")],
                 [{14}, {21}], False, True),
                ("french-guillemet-both-spaces", "Bob nodded. « „Quest „Old Mill“ done »",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "« „Quest „Old Mill“ done »")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "„Quest „Old Mill“ done")],
                 [{14}, {21}], False, True),
                ("inline-both-spaces-empty-pair", "Bob nodded. 『 »Skill '' „Hunter’s Eye“ Lv. 3» 』",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "『 »Skill '' „Hunter’s Eye“ Lv. 3» 』")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "»Skill '' „Hunter’s Eye“ Lv. 3»")],
                 [{14, 44}], False, True),
                ("inline-space-before-closer-with-tail", "Bob nodded. «„Quest „Old Mill“ done » She ran.",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "«„Quest „Old Mill“ done »"),
                  ("NARRATOR", "She ran.")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "„Quest „Old Mill“ done"),
                  ("NARRATOR", "She ran.")],
                 [{13}, {20}], False, True),
                ("inline-single-neutral", "Bob nodded. 『 Skill 'Swift Step' ‘ acquired』",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "『 Skill 'Swift Step' ‘ acquired』")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "Skill 'Swift Step' ‘ acquired")],
                 [set()], False, True),
                ("adj-quote-no-steal-left", '"Run!" „Skill „Dash“ done"',
                 [("SPOKEN", "Run!"), ("SYSTEM", '„Skill „Dash“ done"')],
                 [("SPOKEN", "Run!"), ("SYSTEM", "„Skill „Dash“ done")],
                 [set()], True, False),
                ("adj-quote-no-steal-right", 'Bob nodded. "„Skill „Dash“ done "Run!"',
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", '"„Skill „Dash“ done'), ("SPOKEN", "Run!")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "„Skill „Dash“ done"), ("SPOKEN", "Run!")],
                 [set()], True, False),
                # Score17 low 1 (round 18): a spaced quotation beside the row
                # keeps its own marks, because main's double walk pairs them
                # with each other. The dropped-pair reply passes, as on
                # `0fc100e08` and on the chunk without the row's strays.
                ("adj-spaced-quote-no-steal-left", 'Bob nodded. " Run! " „Skill „Dash“ done"',
                 [("NARRATOR", "Bob nodded."), ("SPOKEN", "Run!"), ("SYSTEM", '„Skill „Dash“ done"')],
                 [("NARRATOR", "Bob nodded."), ("SPOKEN", "Run!"), ("SYSTEM", "Skill „Dash“ done")],
                 [set()], True, True),
                ("adj-spaced-fullwidth-no-steal-left", "Bob nodded. ＂ Run! ＂ „Skill „Dash“ done＂",
                 [("NARRATOR", "Bob nodded."), ("SPOKEN", "Run!"), ("SYSTEM", "„Skill „Dash“ done＂")],
                 [("NARRATOR", "Bob nodded."), ("SPOKEN", "Run!"), ("SYSTEM", "Skill „Dash“ done")],
                 [set()], True, True),
                ("adj-spaced-quote-no-steal-right",
                 "Bob nodded. „Level up! «Hit’n’Run» »reached Lv. 5“ “ Run! ” Mara said.",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "„Level up! «Hit’n’Run» »reached Lv. 5“"),
                  ("SPOKEN", "Run!"), ("NARRATOR", "Mara said.")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "Level up! «Hit’n’Run» »reached Lv. 5"),
                  ("SPOKEN", "Run!"), ("NARRATOR", "Mara said.")],
                 [{33}, {35}], False, True),
                # The walk reads the whole paragraph: the quotation's opener on
                # the line above pairs the `"` before the row.
                ("adj-spaced-quote-line-above", 'Bob nodded. " Run!\nNow " „Skill „Dash“ done"',
                 [("NARRATOR", "Bob nodded."), ("SPOKEN", "Run! Now"), ("SYSTEM", '„Skill „Dash“ done"')],
                 [("NARRATOR", "Bob nodded."), ("SPOKEN", "Run! Now"), ("SYSTEM", "Skill „Dash“ done")],
                 [set()], True, True),
                # The row's own marks are left out of the walk, so an outer
                # opener whose closer the right edge took is still reached.
                ("own-outer-pair-spaced", "Bob nodded. “ „Skill „Dash“ done“ ”",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "“ „Skill „Dash“ done“ ”")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "„Skill „Dash“ done“")],
                 [set()], False, True),
                # Score17 nit 5: only a mark that can open the pair the right
                # edge took is reached (`„` for `“`), not any partner of it: the
                # `”` that ends carried speech stays out of the window.
                ("partner-is-not-an-opener", "“Run!\n\nNow! ” „Notice: the „Wolf Friend“ ＂is closed’ till ’ome“",
                 [("SPOKEN", "Run!"), ("SPOKEN", "Now!"),
                  ("SYSTEM", "„Notice: the „Wolf Friend“ ＂is closed’ till ’ome“")],
                 [("SPOKEN", "Run!"), ("SPOKEN", "Now!"),
                  ("SYSTEM", "Notice: the „Wolf Friend“ ＂is closed’ till ’ome")],
                 [{41}], False, True),
                # Score17 nit 5: the left edge crosses every space, not one.
                ("two-spaces-after-opener", "Bob nodded. «  „Quest „Old Mill“ done»",
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "«  „Quest „Old Mill“ done»")],
                 [("NARRATOR", "Bob nodded."), ("SYSTEM", "„Quest „Old Mill“ done")],
                 [{15}, {22}], False, True),
        ):
            view = get_system_quote_analysis(source, get_rows(*dropped),
                                             pass_quality.analyze_outer_quote_regions(source))
            got = [{i for i, (raw, seen) in enumerate(zip(source, other.get("system_masked_source", source),
                                                          strict=True)) if raw != seen}
                   for other in (view, *view.get("system_mask_alternatives", ()))]
            with self.subTest(spaced_outer=label):
                self.assertEqual(expected_drop_masks, got)
                self.assertNotIn("system_unverified_rows", view)
            for mode in ("llm", "lexical", "auto"):
                with self.subTest(spaced_outer=label, mode=mode):
                    self.assertIs(want_v, judge(source, verbatim, mode))
                    self.assertIs(want_d, judge(source, dropped, mode))
        # A strictly-opening mark (`『`) with no preceding space still pairs.
        no_pre_space = 'Bob nodded.『 „Skill „Swift Step“ "Lv. 2 x3』'
        no_pre_view = get_system_quote_analysis(
            no_pre_space,
            get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", '„Skill „Swift Step“ "Lv. 2 x3')),
            pass_quality.analyze_outer_quote_regions(no_pre_space))
        self.assertEqual(
            [{13, 33}, {20, 33}],
            [{i for i, (raw, seen) in enumerate(zip(no_pre_space, other.get("system_masked_source", no_pre_space),
                                                    strict=True)) if raw != seen}
             for other in (no_pre_view, *no_pre_view.get("system_mask_alternatives", ()))])
        # Widening across same-line spaces only takes an opener that pairs with
        # the right edge's dropped closer (`«` does not pair with `”`).
        non_pair = "Bob nodded. « »Skill „Lv. 2 x3”"
        non_pair_view = get_system_quote_analysis(
            non_pair,
            get_rows(("NARRATOR", "Bob nodded. «"), ("SYSTEM", "»Skill „Lv. 2 x3")),
            pass_quality.analyze_outer_quote_regions(non_pair))
        self.assertEqual(
            [{14}],
            [{i for i, (raw, seen) in enumerate(zip(non_pair, other.get("system_masked_source", non_pair),
                                                    strict=True)) if raw != seen}
             for other in (non_pair_view, *non_pair_view.get("system_mask_alternatives", ()))])
        # The right edge does not take the opener of a spaced quotation after
        # the row: main pairs it with the mark after `Run!` (score17 low 1).
        # Nothing is masked, as on `0fc100e08`.
        after = 'Bob nodded. "„Skill „Dash“ done " Run! " Mara said.'
        after_view = get_system_quote_analysis(
            after,
            get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", "„Skill „Dash“ done"), ("SPOKEN", "Run!"),
                     ("NARRATOR", "Mara said.")),
            pass_quality.analyze_outer_quote_regions(after))
        self.assertEqual(
            [set()],
            [{i for i, (raw, seen) in enumerate(zip(after, other.get("system_masked_source", after),
                                                    strict=True)) if raw != seen}
             for other in (after_view, *after_view.get("system_mask_alternatives", ()))])
        # Main's walk reads inside an outer pair too: the `"` after `Run!` is
        # paired inside `『…』`, so the window does not take it. The walk stops
        # at a blank line, as the window does, so the `"` after `Now` is the
        # row's own opener and not the closer of the speech in the paragraph
        # before. A partner past the window's far edge encloses the row, so
        # the edge still crosses the spaces: the `«` before the row and the
        # `"` after `done` are the row's own. These chunks are refused either
        # way; only the masks differ.
        for source, rows, expected in (
                ("Bob nodded. « „Quest „Old Mill“ done» » Run! « Mara said.",
                 (("NARRATOR", "Bob nodded."), ("SYSTEM", "„Quest „Old Mill“ done"), ("SPOKEN", "Run!"),
                  ("NARRATOR", "Mara said.")), [{14}, {21}]),
                ('Mara said, " Run! "„Skill „Dash“ done " Bob nodded.',
                 (("NARRATOR", "Mara said,"), ("SPOKEN", "Run!"), ("SYSTEM", "„Skill „Dash“ done"),
                  ("NARRATOR", "Bob nodded.")), [{19}, {26}]),
                ('Bob nodded. 『Mara: " Run! " „Skill „Dash“ done" she said』',
                 (("NARRATOR", "Bob nodded."), ("SPOKEN", "Mara:"), ("SPOKEN", "Run!"),
                  ("SYSTEM", "Skill „Dash“ done"), ("SPOKEN", "she said")), [set()]),
                ('Bob said, "Run!\n\nNow " „Skill „Dash“ done"',
                 (("NARRATOR", "Bob said,"), ("SPOKEN", "Run!"), ("NARRATOR", "Now"),
                  ("SYSTEM", "Skill „Dash“ done")), [{30}]),
        ):
            walk_view = get_system_quote_analysis(source, get_rows(*rows),
                                                  pass_quality.analyze_outer_quote_regions(source))
            with self.subTest(walk_scope=source):
                self.assertEqual(
                    expected,
                    [{i for i, (raw, seen) in enumerate(zip(source, other.get("system_masked_source", source),
                                                            strict=True)) if raw != seen}
                     for other in (walk_view, *walk_view.get("system_mask_alternatives", ()))])
        # Word-internal marks belong only to their own SYSTEM row, never the
        # first word of the following row (`position == end`).
        next_word = "Skill ‘ 'Hero Rock'n' Roll’"
        next_word_view = get_system_quote_analysis(
            next_word,
            get_rows(("SYSTEM", "Skill ‘ 'Hero"), ("NARRATOR", "Rock'n' Roll’")),
            pass_quality.analyze_outer_quote_regions(next_word))
        self.assertEqual(
            [{8}],
            [{i for i, (raw, seen) in enumerate(zip(next_word, other.get("system_masked_source", next_word),
                                                    strict=True)) if raw != seen}
             for other in (next_word_view, *next_word_view.get("system_mask_alternatives", ()))])

    def test_a_hidden_stray_before_a_whole_quoted_message_keeps_the_row_start(self):
        # The mask hides `„`, so `«Skill an»` is the whole message. Each reply
        # gets the verdict it gets on the chunk without `„`, where the hidden
        # mark is plain text, in every mode (#3130 round 15).
        lead = "‘Run home,’ Mara said.\n\nBob nodded.\n\n"
        rows = [("SPOKEN", "Run home,"), ("NARRATOR", "Mara said."), ("NARRATOR", "Bob nodded.")]

        def judge(source, text, mode):
            params = support.get_params(mode, model_system=True)
            analysis = next(tp.iter_chunk_quote_analyses(
                [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
            report = tp.validate_segment_for_params(source, get_rows(*rows, ("SYSTEM", text)), params, analysis)
            return report["passed"]

        for mode in ("llm", "lexical", "auto"):
            for kept in (False, True):
                with self.subTest(mode=mode, kept=kept):
                    clean = "«Skill an» ’" if kept else "Skill an ’"
                    self.assertEqual(judge(lead + "«Skill an» ’", clean, mode),
                                     judge(lead + "„ «Skill an» ’", "„ " + clean, mode))
        self.assertTrue(judge(lead + "„ «Skill an» ’", "„ Skill an ’", "auto"))
        # A resumed checkpoint walks the saved rows the same way.
        for auto in (False, True):
            for kept in (False, True):
                with self.subTest(checkpoint=auto, kept=kept):
                    clean = "«Skill an» ’" if kept else "Skill an ’"
                    saved = [get_rows(*rows, ("SYSTEM", text)) for text in (clean, "„ " + clean)]
                    self.assertEqual(
                        is_completed_prefix_matching(saved[0], [lead + "«Skill an» ’"], 1,
                                                     auto_quote_roles=auto, model_system=True),
                        is_completed_prefix_matching(saved[1], [lead + "„ «Skill an» ’"], 1,
                                                     auto_quote_roles=auto, model_system=True))

    def test_system_reading_is_main_strict_walk_and_span_scan(self):
        # The predicate is built from main's walkers with default arguments
        # (#3130 round 14). The strict walk returns None exactly when a list
        # passed as `unpaired` would receive a stretch.
        import pass_quality
        for text in ("Quest “a” ‘b’ now", "Quest „ „ „key“ now", "Quest «\" »‘", "Quest »‘“”Run’« now”",
                     "Quest “a\n\n“b” now", "Quest a” now", "HP+10\" now", "Quest «» „“ \"\" ＂＂ now",
                     "Skill “„ring “ring mark“ Hero” done", "Quest 「a」」 『b』 now"):
            unpaired = []
            pass_quality._paired_quote_intervals(text, 0, len(text), unpaired=unpaired)
            with self.subTest(text=text):
                self.assertEqual(not unpaired, pass_quality._paired_quote_intervals(text, 0, len(text)) is not None)
        # A single mark counts as main reads it (#3130 rounds 15 and 16): main's
        # single scan runs once on the whole text with no re-scan of span
        # content; it must report no failed range and every `_is_single_quote_opener`
        # mark must lie inside a returned span. A closer-shaped mark that closes
        # no span (`b’`, `Knights’`, `mornin’`, a lone `‘`) is neutral.
        for text, consistent in (("Quest “a” ‘b’ now", True), ("HP+10\" now", True),
                                 ("Quest «» „“ \"\" ＂＂ now", True), ("Skill ‘‘wait wait’ done", True),
                                 # Main's single scan gives one span (6, 27), no failed range,
                                 # and openers at 6 and 21 both inside (6, 27): the opener at 21
                                 # is the `‘` of the empty inner pair `‘’`, which main's stack
                                 # pushes and pops without recording an empty span (score15 finding 1).
                                 ("Quest ‘Hero’em''tisa ‘’  ! ’ now", True),
                                 ("Title ‘Lord ‘’ Lady’ granted", True),
                                 ("Title ‘Dragon’s Bane ‘’ granted by the Guards’ vote", True),
                                 ("Quest key ‘‘Dash ’ome 'o'clock' …’", True),
                                 ("Quest ‘a ‘b’", False),
                                 # Top-level empty pairs (`''`, `‘’`) are pushed and popped
                                 # by main's single scan with no failed range (round 17 nit 3).
                                 ("Skill '' done", True),
                                 ("Skill ‘’ done", True),
                                 ("Skill '' Dash '' Dash '' Dash '' Dash done", True),
                                 ("Quest ‘'Tis done’ now", True), ("Quest ‘'HP+10\" ’ x3", True),
                                 ("Quest ‘’Tis done’ now", True), ("Quest “a «b» c” now", True),
                                 ("Quest “a now", False), ("Quest a” now", False), ("Quest ‘a now", False),
                                 ("Quest «\" »", False), ("Quest “a «b c” now", False), ("Quest ‘a ’ b’ now", True),
                                 ("Quest ‘a b' c’ now", True), ("Quest ‘Find the ring’ for the Knights’ guild", True),
                                 ("Notice: the ‘Old Mill’ is closed till mornin’", True), ("Quest a ’ now ‘", True),
                                 ("Skill ''Dash done", False), ("Skill ' Dash done", True), ("Skill ‘n’ x’ ”", False),
                                 ("Skill ‘n’ x’ ", True), ("Quest ‘He said ‘run’ now’ done", True),
                                 # The walk pairs `„…“` here, but read alone the
                                 # inside of `「…“` is unbalanced.
                                 ("Skill „Hero… “level” x2“  「ring」“  x3", False)):
            with self.subTest(text=text):
                self.assertEqual(consistent, pass_quality.is_system_reading_consistent(text))

    def test_stray_search_is_smallest_then_lowest_and_bounded(self):
        # Sizes are tried in order and every smallest set is listed, lowest
        # offsets first (#3130 round 15). Only candidates
        # may be masked. Past the budget or the tie limit the marks are
        # unverifiable (#3130 round 14).
        import pass_quality

        def search(text, candidates=None):
            if candidates is None:
                candidates = [i for i, char in enumerate(text) if char in pass_quality._SYSTEM_PAIR_MARKS]
            return pass_quality.get_system_stray_marks(text, candidates)

        cases = (("Quest “a” now", [set()]), ("Quest »Go!» Go!« now", [{6}, {10}]),
                 ('Quest "Find the “key””', [{6, 20}, {6, 21}]), ("Quest „“ ring ring“ now", [{7}, {18}]),
                 ('Quest " “Find the key” » ” now', [{6, 21, 23}, {6, 23, 25}]),
                 ("Skill ''Dash done", [{7}]), ("Skill ‘‘wait wait’ done", [set()]),
                 ("Quest ‘'HP+10\"'’ \"’Twas\" x3", [{6}, {14}]),
                 ("Skill „Hero… “level” x2“ “「ring」“『 x3", [{23, 25, 33}, {23, 32, 33}, {25, 32, 33}]),
                 # Score14 finding 3: the whole text reads `‘n’ x’` as one span.
                 ("Skill ‘n’ x’ ”", [{13}]), ("Quest ‘n’ gold’ »", [{16}]),
                 # Score14 finding 1: word-final apostrophes need no mask.
                 ("Quest ‘Find the ring’ for the Knights’ guild", [set()]),
                 ("Notice mornin’ sign", [set()]),
                 # Score15 finding 1: empty inner `‘’` and context-sensitive span are consistent.
                 ("Title ‘Lord ‘’ Lady’ granted", [set()]),
                 ("Title ‘Dragon’s Bane ‘’ granted by the Guards’ vote", [set()]),
                 ("Quest key ‘‘Dash ’ome 'o'clock' …’", [set()]),
                 # Score15 finding 2: every quote mark is a candidate, including `’` before `n’`.
                 ("Status: Knights’ HP ‘+10, ‘rock ’n’ roll’ active", [{20}, {26}, {32}]),
                 ("Quest ‘‘ now", [{6}, {7}]),
                 ("Quest ‘‘‘’don't now", [{6, 8}, {7, 8}, {7, 9}]))
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(expected, search(text))
                with patch_family(PASS_QUALITY_FAMILY, "_get_system_forced_marks", return_value=()):
                    self.assertEqual(expected, search(text))
        self.assertTrue(pass_quality.is_system_reading_consistent("Notice mornin’ sign"))
        # No set of the candidates fits: nothing is masked.
        self.assertEqual([set()], search("Quest “a” ” now", [6]))
        # The budget counts characters read; one read short of the answer is None.
        text = 'Quest " “Find the key” » ” now'
        reads = []
        real = pass_quality.is_system_reading_consistent
        with patch_family(PASS_QUALITY_FAMILY, "is_system_reading_consistent",
                          side_effect=lambda t, **k: reads.append(t) or real(t, **k)):
            self.assertEqual([{6, 21, 23}, {6, 23, 25}], search(text))
        needed = len(text) * (len(reads) + 1)
        with patch_family(PASS_QUALITY_FAMILY, "_SYSTEM_MASK_SEARCH_BUDGET", needed):
            self.assertEqual([{6, 21, 23}, {6, 23, 25}], search(text))
        # The forced marks are charged one read, and each set tried one read
        # (#3130 round 18: no seed walk).
        with patch_family(PASS_QUALITY_FAMILY, "_SYSTEM_MASK_SEARCH_BUDGET", needed - 1):
            self.assertIsNone(search(text))
        with patch_family(PASS_QUALITY_FAMILY, "_SYSTEM_MASK_SEARCH_BUDGET", len(text) * 4):
            self.assertIsNone(search(text))
        # One read for the unmasked text and one per set tried.
        reads.clear()
        with patch_family(PASS_QUALITY_FAMILY, "is_system_reading_consistent",
                          side_effect=lambda t, **k: reads.append(t) or real(t, **k)):
            self.assertEqual([{6}], search("Quest “ now"))
        self.assertEqual(2, len(reads))
        # Past the tie limit the marks are unverifiable (fail closed).
        self.assertEqual(8, pass_quality._SYSTEM_MASK_TIE_LIMIT)
        ties = "Quest „“ ring ring“ now"
        with patch_family(PASS_QUALITY_FAMILY, "_SYSTEM_MASK_TIE_LIMIT", 1):
            self.assertIsNone(search(ties))
        with patch_family(PASS_QUALITY_FAMILY, "_SYSTEM_MASK_TIE_LIMIT", 2):
            self.assertEqual([{7}, {18}], search(ties))

    def test_forced_marks_are_masked_before_the_search(self):
        # A mark no other mark could ever pair is in every consistent set, so
        # it is masked first and costs no combinations (#3130 round 15).
        import pass_quality

        def forced(text):
            candidates = tuple(i for i, char in enumerate(text) if char in pass_quality._SYSTEM_PAIR_MARKS)
            return pass_quality._get_system_forced_marks(text, candidates)

        # Twenty `„` with no `“` or `”` anywhere: each is forced, and the
        # search reads the text three times however many there are.
        many = "Quest " + "„a " * 20 + "now"
        self.assertEqual(tuple(range(6, 66, 3)), forced(many))
        reads = []
        real = pass_quality.is_system_reading_consistent
        with patch_family(PASS_QUALITY_FAMILY, "is_system_reading_consistent",
                          side_effect=lambda t, **k: reads.append(t) or real(t, **k)):
            self.assertEqual([set(range(6, 66, 3))], pass_quality.get_system_stray_marks(many, forced(many)))
        self.assertEqual(2, len(reads))
        for text, expected in (
                # A partner anywhere in the text may pair it: not forced.
                ("Quest „a now “b", ()), ("Quest 」a now", (6,)), ("Quest 」a 「b", ()),
                # A mark main may read as an inch mark is never forced.
                ("Quest “a now", ()), ("Quest \"a now", ()), ("Quest ＂a now", ()),
                # A `‘` with no closer after it is forced; one before `’` or `'` is not.
                ("Quest ‘a now", (6,)), ("Quest ‘a now’", ()), ("Quest ‘a now 'b", (13,)),
                # A `‘` whose next mark is a candidate may stop opening once that is masked.
                ("Quest ‘„a now", (7,)),
                # A `'` must be followed by a letter or digit, so it cannot close:
                # in `'a '…` the second `'` closes the first.
                ("Quest 'a now", (6,)), ("Quest '„a now", (7,)), ("Quest 'a '… „", (12,)),
                # A `‘` before a space is no opener, so it is never forced.
                ("Quest ‘’em’„»‘ now", (11, 12))):
            with self.subTest(text=text):
                self.assertEqual(expected, forced(text))
        # The search's result does not depend on the forced step.
        for text in ("Quest ‘„a now", "Skill ‘n’ x’ ”", "Quest „a „b “c” now", "Quest 「a 』b」 ‘c", "Quest 'a '… „",
                     "Quest ‘’em’„»‘ now"):
            candidates = [i for i, char in enumerate(text) if char in pass_quality._SYSTEM_PAIR_MARKS]
            with self.subTest(text=text):
                with patch_family(PASS_QUALITY_FAMILY, "_get_system_forced_marks", return_value=()):
                    plain = pass_quality.get_system_stray_marks(text, candidates)
                self.assertEqual(plain, pass_quality.get_system_stray_marks(text, candidates))
        # The forced marks are part of every set tried, so a forced mark that
        # needs other marks with it is never returned alone.
        text = "Quest “a” „b now"
        with patch_family(PASS_QUALITY_FAMILY, "_get_system_forced_marks", return_value=(6,)):
            self.assertEqual([{6, 8, 10}], pass_quality.get_system_stray_marks(text, [6, 8, 10]))

    def test_tied_rows_combine_up_to_the_tie_limit(self):
        # Two rows with three smallest sets each give nine readings of the
        # chunk, one more than `_SYSTEM_MASK_TIE_LIMIT`: both rows are
        # unverifiable and the gate refuses the reply (#3130 round 15).
        import pass_quality
        message = "Skill „Hero… “level” x2“ “「ring」“『 x3"
        source = f"Bob nodded.\n\n{message}\n\n{message}"
        rows = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", message), ("SYSTEM", message))
        view = get_system_quote_analysis(source, rows, pass_quality.analyze_outer_quote_regions(source))
        self.assertEqual((1, 2), view.get("system_unverified_rows"))
        self.assertNotIn("system_mask_alternatives", view)
        params = support.get_params("llm", model_system=True)
        report = tp.validate_segment_for_params(source, rows, params)
        self.assertEqual([2, 3], [finding["entry_number"] for finding in report["findings"]
                                  if finding["code"] == "system_marks_unverified"])
        with patch_family(PASS_QUALITY_FAMILY, "_SYSTEM_MASK_TIE_LIMIT", 9):
            view = get_system_quote_analysis(source, rows, pass_quality.analyze_outer_quote_regions(source))
        self.assertNotIn("system_unverified_rows", view)
        self.assertEqual(8, len(view["system_mask_alternatives"]))
        # One row alone has three readings, within the limit.
        alone = get_system_quote_analysis(f"Bob nodded.\n\n{message}", rows[:2], pass_quality.analyze_outer_quote_regions(
            f"Bob nodded.\n\n{message}"))
        self.assertEqual(2, len(alone["system_mask_alternatives"]))

    def test_budget_refuses_thirteen_real_strays_and_spares_apostrophes(self):
        # Thirteen `“` that nothing can pair, none forced (an inch mark may
        # change), cost 2^13 checks of a 171-character row: past 1,000,000
        # characters, so the row is unverifiable. Ten times the budget would
        # find them (#3130 round 15, score14 nit 5).
        import pass_quality
        self.assertEqual(1_000_000, pass_quality._SYSTEM_MASK_SEARCH_BUDGET)
        row = "Skill " + "“Hero level " * 13 + "acquired."
        candidates = [i for i, char in enumerate(row) if char == "“"]
        self.assertEqual((), pass_quality._get_system_forced_marks(row, tuple(candidates)))
        self.assertIsNone(pass_quality.get_system_stray_marks(row, candidates))
        with patch_family(PASS_QUALITY_FAMILY, "_SYSTEM_MASK_SEARCH_BUDGET", 10_000_000):
            self.assertEqual([set(candidates)], pass_quality.get_system_stray_marks(row, candidates))
        # Every quote mark is a candidate (#3130 round 16): forced strays among
        # twenty elisions are masked before combinations, and three unforced `“`
        # among twenty elisions still stay within the budget.
        for count in (13, 20):
            prefix = "Sign: " + " ".join((["goin’", "nothin’", "mornin’", "o’", "wi’"] * 4)[:count]) + " road"
            for mark, stray_count in (("„", 5), ("“", 3)):
                message = prefix + f" {mark}Hero" * stray_count + "."
                source = "Bob nodded.\n\n" + message
                masks, unverified, _ = pass_quality._get_system_mark_reading(
                    source, [{"type": "NARRATOR", "text": "Bob nodded."}, {"type": "SYSTEM", "text": message}])
                with self.subTest(count=count, mark=mark):
                    self.assertEqual(((), stray_count), (unverified, len(masks)))
                    self.assertTrue(all(source[offset] == mark for offset in masks))
        # A sign or a roll of apostrophes holds no quote mark main reads, so
        # the row is consistent as written: no mask is tried, and the row
        # passes as SYSTEM in every mode (score14 finding 1).
        for count in (13, 20):
            for message in ("Notice " + " ".join((["mornin’", "o’", "goin’", "nothin’"] * 5)[:count]) + " sign",
                            "Roll " + " ".join((["Knights’", "players'", "Guards’", "Mages’"] * 5)[:count]) + " vote"):
                source = "Bob nodded.\n\n" + message
                rows = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", message))
                with self.subTest(count=count, message=message):
                    self.assertEqual(count, sum(1 for c in message if c in "’'"))
                    self.assertTrue(pass_quality.is_system_reading_consistent(message))
                for mode in ("llm", "lexical", "auto"):
                    params = support.get_params(mode, model_system=True)
                    analysis = next(tp.iter_chunk_quote_analyses(
                        [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
                    reads = []
                    real = pass_quality.is_system_reading_consistent
                    with patch_family(
                            PASS_QUALITY_FAMILY, "is_system_reading_consistent",
                            side_effect=lambda t, reads=reads, real=real, **k: reads.append(t) or real(t, **k)):
                        report = tp.validate_segment_for_params(source, rows, params, analysis)
                    with self.subTest(count=count, message=message, mode=mode):
                        self.assertTrue(report["passed"], report["findings"])
                        # Every read is of the window as written: no mask was tried.
                        self.assertTrue(reads)
                        self.assertTrue(all(sum(1 for c in text if c in "’'") == count for text in reads))

    def test_system_masks_follow_the_chunk_scene_sibling_reading(self):
        # The span scan joins a speech across a scene break only when the
        # chunk reads scene siblings; the SYSTEM masks use the chunk's own
        # setting (#3130 round 14).
        message = "Quest ‘Rain fell.\n\n* * *\n\nThe hall emptied.’ 'Who called?' done"
        source = "Bob nodded.\n\n" + message
        rows = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", " ".join(message.split())))
        # Without siblings the `‘` opens no span; the `’` then closes none, so
        # main does not read it and it stays (#3130 round 15).
        for siblings, masked in ((True, []), (False, [source.index("‘")])):
            analysis = next(tp.iter_chunk_quote_analyses([source], mixed_siblings=siblings))
            view = get_system_quote_analysis(source, rows, analysis)
            with self.subTest(siblings=siblings):
                self.assertEqual(masked, [i for i, (raw, seen) in enumerate(
                    zip(source, view.get("system_masked_source", source), strict=True)) if raw != seen])

    def test_row_marks_are_read_with_the_marks_its_line_starts_with(self):
        # The reply dropped the `«` that starts the line. Read with it, `»`
        # closes it and `＂` is the stray (#3130 round 14).
        from pass_quality import analyze_outer_quote_regions
        source = "Bob nodded.\n\n« System gold＂ »"
        view = get_system_quote_analysis(source, get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", "System gold＂ »")),
                                         analyze_outer_quote_regions(source))
        self.assertEqual(source.replace("＂", " "), view.get("system_masked_source", source))

    def test_only_counted_marks_enter_the_stray_search(self):
        # Elisions and inch marks are not candidates, so 40 of them before
        # three stray `„` cost the search nothing (#3130 round 14).
        from pass_quality import analyze_outer_quote_regions
        message = "Quest " + "'em 6\" " * 20 + "„a „b „c now"
        source = "Bob nodded.\n\n" + message
        rows = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", message))
        view = get_system_quote_analysis(source, rows, analyze_outer_quote_regions(source))
        self.assertEqual(source.replace("„", " "), view.get("system_masked_source", source))
        self.assertNotIn("system_unverified_rows", view)
        for mode in ("llm", "lexical", "auto"):
            params = support.get_params(mode, model_system=True)
            analysis = next(tp.iter_chunk_quote_analyses(
                [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
            with self.subTest(mode=mode):
                self.assertTrue(tp.validate_segment_for_params(source, rows, params, analysis)["passed"])

    def test_a_reply_that_drops_the_label_reads_its_region_with_strays_masked(self):
        # The region text `'Skill 'em 'gate',` pairs `'gate'` once the first
        # `'` is masked, and pairs `'Skill 'em '` once the last is: the reply
        # must match under both readings (#3130 rounds 14 and 15). In
        # `'go— ''em'.` main pairs `'go— '`, so nothing is masked and a reply
        # that splits that span between two rows is refused; the chunk without
        # the first `'` holds no span and accepts it.
        for raw, reply, want_raw, want_clean in (
                ("Quest 「'Skill 'em 'gate',」", ("'Skill 'em", "'gate',"), False, False),
                ("Quest 「'go— ''em'. now, acquired.」", ("'go—", "''em'. now, acquired."), False, True),
                # Only the first reading accepts this split.
                ("Quest 「'a 'b 'c'」", ("'a", "'b 'c'"), False, False),
                # Round 17 nit 4: masking the first `’` of `’n’` closes `‘rock  n’`
                # around row 1, so `’` must stay a candidate in `_get_system_outer_pair_readings`.
                ("Quest 「‘rock ’n’ roll」", ("‘rock ’n’", "roll"), False, True)):
            clean = raw.replace("「'", "「").replace("「‘", "「")
            for mode in ("llm", "lexical"):
                params = support.get_params(mode, model_system=True)
                for chunk, first, want in ((raw, reply[0], want_raw), (clean, reply[0][1:], want_clean)):
                    source = "Bob nodded.\n\n" + chunk
                    analysis = next(tp.iter_chunk_quote_analyses(
                        [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
                    rows = [dict(type="NARRATOR", text="Bob nodded.")] + [
                        dict(type="SYSTEM", text=text, source_label="Quest") for text in (first, reply[1])]
                    with self.subTest(chunk=chunk, mode=mode):
                        self.assertIs(want, tp.validate_segment_for_params(source, rows, params, analysis)["passed"])

    def test_label_prefixed_cjk_message_keeps_its_label_in_a_system_row(self):
        # A row that keeps the printed name is read against the chunk as written.
        for message, speech in (("Quest 「Find the 『key』」」", None), ("Quest 「Find the key」", "Find the key")):
            source = f"Bob nodded.\n\n{message}"
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)
                analysis = next(tp.iter_chunk_quote_analyses(
                    [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
                with self.subTest(message=message, mode=mode):
                    faithful = get_rows(("NARRATOR", "Bob nodded."), ("SYSTEM", message))
                    report = tp.validate_segment_for_params(source, faithful, params, analysis)
                    self.assertTrue(report["passed"], report["findings"])
                    flip = get_rows(("SPOKEN", "Bob nodded."), ("SYSTEM", message))
                    self.assertFalse(tp.validate_segment_for_params(source, flip, params, analysis)["passed"])
                    if speech and mode != "auto":
                        # A row that drops the name still reads the label text.
                        labelled = [faithful[0], dict(type="SYSTEM", text=speech, source_label="Quest")]
                        report = tp.validate_segment_for_params(source, labelled, params, analysis)
                        self.assertTrue(report["passed"], report["findings"])

    def test_format_character_before_the_first_mark_keeps_the_row_mark_rules(self):
        tail = [("SPOKEN", "Run!"), ("NARRATOR", "Bob said.")]
        for lead in ("​", "﻿", "‎", "‏", "؜", "⁦", "⁩", "‪", "‬",
                     "︎", "️", "‍", "‌"):
            for mode in ("llm", "lexical", "auto"):
                params = support.get_params(mode, model_system=True)

                def judge(source, rows, params=params):
                    analysis = next(tp.iter_chunk_quote_analyses(
                        [source], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))
                    return tp.validate_segment_for_params(source, get_rows(*rows), params, analysis)["passed"]

                with self.subTest(lead=hex(ord(lead)), mode=mode):
                    # A whole-quoted line drops its pair, as speech does.
                    source = f"Mara said.\n\n{lead}“Level up.”\n\n“Run!” Bob said."
                    for text, valid in ((f"{lead}Level up.", True), (f"{lead}“Level up.”", False),
                                        (f"{lead}Level up.”", False), (f"{lead}“Level up.", False)):
                        self.assertEqual(valid, judge(source, [("NARRATOR", "Mara said."), ("SYSTEM", text)] + tail))
                    # An opener the next paragraph continues may be dropped (item 4).
                    source = f'Mara read it. {lead}"Level up.\n\n"Run!" Bob said.'
                    for text in (f"{lead}Level up.", f'{lead}"Level up.'):
                        self.assertTrue(judge(source, [("NARRATOR", "Mara read it."), ("SYSTEM", text)] + tail))
                    # A whole-quoted message continued over two paragraphs keeps its
                    # format character, and its marks read as they do without one.
                    # Masking either `“` fits, so the reply must pass under both
                    # (#3130 round 15): one reading pairs `“…”` over both paragraphs,
                    # which a row must drop as the prompt asks, so the row that keeps
                    # every mark is refused and the row that drops them passes.
                    source = f"Mara said.\n\n{lead}“Level up.\n\n“Skill acquired.”\n\n“Run!” Bob said."
                    for text, valid in ((f"{lead}Level up.\n\nSkill acquired.", True),
                                        (f"{lead}Level up. Skill acquired.", True),
                                        ("Level up.\n\nSkill acquired.", False),
                                        (f"{lead}Level up.\n\n“Skill acquired.", False),
                                        (f"{lead}“Level up.\n\n“Skill acquired.”", False)):
                        self.assertEqual(valid, judge(source, [("NARRATOR", "Mara said."), ("SYSTEM", text)] + tail))

    def test_order_and_trailing_symbols_bind_even_when_recall_passes(self):
        params = support.get_params("llm", model_system=True)
        first = " ".join(str(i) for i in range(100))
        reply = get_rows(("NARRATOR", first), ("SYSTEM", "Ready!"))
        for source in (first.replace("50 51", "51 50") + "\n\nReady!", first + "\n\nReady!\n\n+"):
            report = tp.validate_segment_for_params(source, reply, params)
            self.assertEqual(["segment_text_mismatch"], [f["code"] for f in report["findings"]])
        self.assertFalse(is_completed_prefix_matching(
            get_rows(("NARRATOR", "Warning — low mana.")), ["Warning—low mana."], 1, model_system=True))

    def test_disabled_auto_keeps_ordinary_boundaries_and_bracket_system_narration(self):
        sign = "The sign read “Closed” in red."
        params = support.get_params("auto")
        source = "[Rank up!]\n\n" + sign + " Wait... “Go!” “Now!”"
        self.assertTrue(tp.get_segment_analysis(source, params)["auto_quote_spans"])
        rows = get_rows(("NARRATOR", "[Rank up!]"), ("NARRATOR", sign + " Wait."),
                        ("NARRATOR", ".."), ("SPOKEN", "Go!"), ("SPOKEN", "Now!"))
        rows[0]["bracket_role"] = "system"
        self.assertTrue(is_completed_prefix_matching(rows, [source], 1, auto_quote_roles=True))
        merged = [*rows[:-2], {"type": "SPOKEN", "text": "Go! Now!"}]
        self.assertFalse(is_completed_prefix_matching(merged, [source], 1, auto_quote_roles=True))

    def test_mixed_rows_keep_ordinary_word_normalization(self):
        first = "Mara waited by the gate—then she sighed."
        notice = "Level up! Strength increased."
        source = f"{first}\n\n{notice}\n\n“It’s late,” Tom said. “Come on.”"
        for mode in ("llm", "auto", "lexical"):
            for enabled, kind in ((False, "NARRATOR"), (True, "NARRATOR"), (True, "SYSTEM")):
                params = support.get_params(mode, model_system=enabled)
                for narration, spoken in ((first.replace("—", "--"), "It’s late,"),
                                          ("m" + first[1:], "It’s late,"), (first, "It’s late")):
                    with self.subTest(mode=mode, enabled=enabled, kind=kind, narration=narration, spoken=spoken):
                        reply = get_rows(("NARRATOR", narration), (kind, notice), ("SPOKEN", spoken),
                                         ("NARRATOR", "Tom said."), ("SPOKEN", "Come on."))
                        report = tp.validate_segment_for_params(source, reply, params)
                        self.assertTrue(report["passed"], report["findings"])

    def test_quoted_system_drops_outer_marks_and_keeps_brackets(self):
        for mode, first in (("llm", "Mara waited."), ("auto", "The sign read “Closed” in red.")):
            with self.subTest(mode=mode):
                source = first + ' “[Level up!]” “Nice,” Mara said.'
                params = support.get_params(mode, model_system=True)
                self.assertEqual(mode == "auto", bool(tp.get_segment_analysis(source, params).get("auto_quote_spans")))
                reply = get_rows(("NARRATOR", first), ("SYSTEM", "[Level up!]"),
                                 ("SPOKEN", "Nice,"), ("NARRATOR", "Mara said."))
                report = tp.validate_segment_for_params(source, reply, params)
                self.assertTrue(report["passed"], report["findings"])
                for changed in ("“[Level up!]”", "Level up!"):
                    bad = [reply[0], dict(reply[1], text=changed), *reply[2:]]
                    self.assertFalse(tp.validate_segment_for_params(source, bad, params)["passed"])
                rows, calls = support.run_book(mode, source, reply, model_system=True)
                self.assertEqual(("SYSTEM", "[Level up!]"), (rows[1]["speaker"], rows[1]["text"]))
                self.assertEqual(1, sum("SOURCE TEXT:" in call for call in calls))
                self.assertIn("Drop the quotation marks around a SYSTEM line", tp.get_model_system_prompt(params))
                self.assertIn("Keep quotation marks inside the line", tp.get_model_system_prompt(params))

    def test_system_rows_preserve_nested_quotes_and_dash_openings(self):
        import pass_quality
        # A nested quotation belongs to the message. The repair must not split it into speech.
        source = """‘The bell says “wait”, so listen’ 'Bring it!' She opened the gate."""
        params = support.get_params("llm", model_system=True)
        analysis = tp.get_segment_analysis(source, params)
        self.assertTrue(analysis["exact_sibling_regions"])
        reply = get_rows(("SYSTEM", "The bell says “wait”, so listen"), ("SPOKEN", "Bring it!"),
                         ("NARRATOR", "She opened the gate."))
        regions = analysis["regions"]
        self.assertTrue(pass_quality._matches_region_partition(regions, reply, model_system=True))
        self.assertFalse(pass_quality._matches_region_partition(regions, reply, model_system=False))
        client, _ = support.make_client(reply)
        rows = tp.segment_chunk(client, "m", source, params, max_retries=0)
        self.assertEqual(reply, rows)
        source = "She smiled.\n— Wait — I forgot the keys."
        reply = get_rows(("NARRATOR", "She smiled."), ("SYSTEM", "Wait"), ("NARRATOR", "— I forgot the keys."))
        analysis = tp.get_segment_analysis(source, params)
        self.assertTrue(analysis["unverified_dash"])
        self.assertTrue(tp.validate_segment_for_params(source, reply, params, analysis)["passed"])
        reply[1]["type"] = "NARRATOR"
        self.assertFalse(tp.validate_segment_for_params(source, reply, params, analysis)["passed"])

    def test_resume_after_quoted_system_sends_only_the_failed_chunk(self):
        opening = ("MIRA walked along the long road for most of the morning and thought about the village. " * 3).strip()
        second = ("DANA counted the coins on the table and said nothing more about the long trip. " * 6).strip()
        for mode in ("auto", "llm"):
            for route in ("", "/retry"):
                with self.subTest(mode=mode, route=route), contextlib.ExitStack() as stack:
                    notice = "Level up!" if not route else "It’s ready…"
                    first = opening + f'\n\nThe sign read “Closed” in red. “{notice}” a voice said. MIRA smiled at it.'
                    text = "Level up!" if not route else "It's ready..."
                    sign = (get_rows(("NARRATOR", "The sign read “Closed” in red.")) if mode == "auto"
                            else support.get_marks_rows("The sign read “Closed” in red."))
                    reply = [*get_rows(("NARRATOR", opening)), *sign, *get_rows(
                        ("SYSTEM", text), ("NARRATOR", "a voice said. MIRA smiled at it."))]
                    cfg = _config(custom_chunk=500, force_segment_llm=mode == "llm")
                    harness = _Harness({}, config=cfg, source_text=first + "\n\n" + second)
                    stack.callback(harness.close)
                    atomic_json_write(dict(harness.state, model_system=True), harness.root / "state.json")
                    command, _, _, receipt = harness.admit()
                    self.assertEqual(2, receipt["chunk_count"])
                    broken = dict(_payloads(), segment_by_source={first: reply, second: []})
                    self.assertEqual(1, harness.worker(command, _factory(broken), policy="fail"))
                    checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(str(harness.script_path))).read_bytes())
                    self.assertEqual(("segment_failed", 1, second),
                                     (checkpoint["stage"], checkpoint["chunks_done"], checkpoint["failed"]["source"]))
                    self.assertEqual(bracket_roles.get_model_system_rows(reply), checkpoint["segmented"])
                    response = harness.api("post", "/api/generate_script" + route, {})
                    self.assertEqual(200, response.status_code, response.text)
                    calls = []
                    self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads(), calls=calls)))
                    self.assertEqual(1, calls.count("segment"))
                    self.assertEqual([text], [row["text"] for row in harness.rows() if row["speaker"] == "SYSTEM"])

    def test_resume_preserves_a_spaced_symbol_at_the_end_of_an_earlier_chunk(self):
        opening = ("MIRA walked along the long road for most of the morning and thought about the village. " * 3).strip()
        second = ("DANA counted the coins on the table and said nothing more about the long trip. " * 5).strip()
        last = ("TOM sat by the fire and listened to the rain on the roof of the small house. " * 5).strip()
        for notice, text in (("Warning—low mana.", "Warning — low mana."), ("Loading…", "Loading ...")):
            first = opening + f"\n\n{notice}\n\nHP +"
            reply = get_rows(("NARRATOR", opening), ("SYSTEM", text), ("SYSTEM", "HP +"))
            middle = get_rows(("NARRATOR", second))
            for mode in ("auto", "llm"):
                for route in ("", "/retry"):
                    with self.subTest(notice=notice, mode=mode, route=route), contextlib.ExitStack() as stack:
                        cfg = _config(custom_chunk=500, force_segment_llm=mode == "llm")
                        harness = _Harness({}, config=cfg, source_text="\n\n".join((first, second, last)))
                        stack.callback(harness.close)
                        atomic_json_write(dict(harness.state, model_system=True), harness.root / "state.json")
                        command, _, _, receipt = harness.admit()
                        self.assertEqual(3, receipt["chunk_count"])
                        broken = dict(_payloads(), segment_by_source={first: reply, second: middle, last: []})
                        self.assertEqual(1, harness.worker(command, _factory(broken), policy="fail"))
                        checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(str(harness.script_path))).read_bytes())
                        self.assertEqual((2, last), (checkpoint["chunks_done"], checkpoint["failed"]["source"]))
                        response = harness.api("post", "/api/generate_script" + route, {})
                        self.assertEqual(200, response.status_code, response.text)
                        calls = []
                        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads(), calls=calls)))
                        self.assertEqual(1, calls.count("segment"))
                        self.assertEqual([text, "HP +"], [r["text"] for r in harness.rows() if r["speaker"] == "SYSTEM"])

    def test_auto_prefix_accepts_folded_apostrophe_before_quote_spans(self):
        first = "Mara’s cat waited by the door all morning."
        second = "The sign read “Closed” in red. “Nice,” Tom said."
        params = support.get_params("auto", model_system=True)
        self.assertFalse(tp.get_segment_analysis(first, params).get("auto_quote_spans"))
        self.assertTrue(tp.get_segment_analysis(second, params)["auto_quote_spans"])
        saved = get_rows(("NARRATOR", first.replace("’", "'")), ("NARRATOR", "The sign read “Closed” in red."),
                         ("SPOKEN", "Nice,"), ("NARRATOR", "Tom said."))
        policy = tp.get_segment_auto_quote_policy(params)
        self.assertTrue(is_completed_prefix_matching(saved, [first, second], 2,
                                                     auto_quote_roles=policy, model_system=True))
        self.assertTrue(is_completed_prefix_matching([*saved[1:], saved[0]], [second, first], 2,
                                                     auto_quote_roles=policy, model_system=True))
        notice = "Warning—low mana."
        message = bracket_roles.get_model_system_rows(get_rows(("SYSTEM", "Warning — low mana.")))
        self.assertTrue(is_completed_prefix_matching([*message, *saved[1:]], [notice, second], 2,
                                                     auto_quote_roles=policy, model_system=True))
        self.assertTrue(is_completed_prefix_matching(
            [*message, *bracket_roles.get_model_system_rows(get_rows(("SYSTEM", "HP +"))), *saved],
            [notice + "\n\nHP +", first, second], 3, auto_quote_roles=policy, model_system=True))
        message[0]["text"] = "Warning — low stamina."
        self.assertFalse(is_completed_prefix_matching([*message, *saved[1:]], [notice, second], 2,
                                                      auto_quote_roles=policy, model_system=True))
        saved[0]["text"] = "Mara's dog waited by the door all morning."
        self.assertFalse(is_completed_prefix_matching(saved, [first, second], 2,
                                                      auto_quote_roles=policy, model_system=True))

    def test_quoted_system_survives_auto_prefix_validation(self):
        source = 'The sign read “Closed” in red. “Ready?” Mara asked.'
        reply = get_rows(("NARRATOR", "The sign read “Closed” in red."),
                         ("SYSTEM", "Ready?"), ("NARRATOR", "Mara asked."))
        params = support.get_params("auto")
        params.model_system = True
        self.assertTrue(tp.get_segment_analysis(source, params)["auto_quote_spans"])
        self.assertTrue(tp.validate_segment_for_params(source, reply, params)["passed"])
        self.assertFalse(tp.validate_segment_for_params(source, [reply[0], dict(reply[1], text="Ready!"),
                                                                 reply[2]], params)["passed"])
        saved = bracket_roles.get_model_system_rows(reply)
        self.assertTrue(is_completed_prefix_matching(saved, [source], 1, auto_quote_roles=True, model_system=True))
        self.assertFalse(is_completed_prefix_matching(saved, [source], 1, auto_quote_roles=True))
        rows, _ = support.run_book("auto", source, reply, model_system=True)
        self.assertEqual("SYSTEM", rows[1]["speaker"])

        # Only brackets surround the term, so counting the words cannot locate the outer pair.
        bracketed = "The sign read “Closed” in red. [“Dash”]"
        for text, valid in (("[“Dash”]", True), ("[Dash]", False)):
            rows = [reply[0], {"type": "SYSTEM", "text": text}]
            self.assertEqual(valid, tp.validate_segment_for_params(bracketed, rows, params)["passed"])
        spaced = get_rows(("NARRATOR", "The sign read “Closed” in red."), ("SYSTEM", "Warning — low mana."))
        self.assertTrue(tp.validate_segment_for_params(
            "The sign read “Closed” in red. Warning—low mana.", spaced, params)["passed"])
        merged = get_rows(("NARRATOR", "The sign read “Closed”"), ("SYSTEM", "in red. “Ready?”"),
                          ("NARRATOR", "Mara asked."))
        self.assertTrue(tp.validate_segment_for_params(source, merged, params)["passed"])
        merged[1]["text"] = "in red. Ready?"
        self.assertFalse(tp.validate_segment_for_params(source, merged, params)["passed"])
        wrong = [reply[0], reply[1], dict(reply[2], type="SPOKEN")]
        report = tp.validate_segment_for_params(source, wrong, params)
        self.assertEqual(3, report["findings"][0]["entry_number"])

        # The interrupted worker consults its prefix only at a risky cut.
        lead = "Her badge read Rev. Reed. The sign read “Closed” in red."
        chunk = lead + " “Ready?” Mara ran past the Rev."
        records = [{"text": chunk, "continues_paragraph_to_next": True},
                   {"text": "Reed.", "continues_paragraph_from_previous": True}]
        prefix = get_rows(("NARRATOR", lead), ("SYSTEM", "Ready?"), ("NARRATOR", "Mara ran past the Rev."))
        checkpoint = dict(stage="segment", chunks_done=1, segmented=bracket_roles.get_model_system_rows(prefix))
        cut = tp.get_interrupted_checkpoint_cut(records, checkpoint, vars(params))
        self.assertEqual("unresolved_source_cut", cut["code"])
        with self.assertRaisesRegex(ValueError, "interrupted source prefix"):
            tp.get_interrupted_checkpoint_cut(records, checkpoint, dict(vars(params), model_system=False))

    def test_compact_labels_reach_the_script_without_a_full_text_retry(self):
        mixed = compact_pass1.get_compact_entries(
            [{"n": 1, "type": "SYSTEM"}], ["Notice “Run!” now."], tp.analyze_outer_quote_regions,
            params=support.get_params("llm", model_system=True))
        self.assertEqual(get_rows(("SYSTEM", "Notice"), ("SYSTEM", "Run!"), ("SYSTEM", "now.")), mixed["entries"])
        source = "Rank up!\n\n[Skill unlocked.]"
        labels = [{"n": 1, "type": "SYSTEM"}, {"n": 2, "type": "SYSTEM"}]
        self.assertTrue(compact_pass1.parse_compact(json.dumps(labels), 2)[1])
        rows, calls = support.run_book("auto", source, labels, model_system=True, pass1_format="compact",
                                       bracket_roles=ROLES)
        self.assertIn("N1: Rank up!", calls[0])
        self.assertFalse(any("SOURCE TEXT:" in call or "Assign a speaker" in call for call in calls))
        self.assertEqual([("SYSTEM", "Rank up!"), ("SYSTEM", "[Skill unlocked.]")],
                         [(row["speaker"], row["text"]) for row in rows])

    def test_sizing_and_identity_follow_the_setting_and_quotes_only_stays_local(self):
        prints = set()
        for enabled in (False, True):
            params = support.get_params("auto")
            params.model_system = enabled
            spec = three_pass_run_spec.canonical_spec(
                prepared_text=SOURCE, model_name="m", chunk_size=3000, params=params, options={})
            self.assertEqual(enabled, "model_system" in spec["spec"]["params"])
            prints.add(spec["fingerprint"]["settings_sha256"])
            settings = script.get_script_sizing_settings(_config())
            report, _ = script.get_batch_script_sizing({"model_system": enabled}, SOURCE, settings, 32768, None, NO_CAST_YET)
            self.assertEqual(int(enabled), sum(r["stage"] == "segment" for r in report["requests"]))
        self.assertEqual(2, len(prints))
        self.assertEqual(support.run_book("quotes", SOURCE), support.run_book("quotes", SOURCE, model_system=True))

    def test_setup_saves_clears_and_reports_the_change(self):
        harness = _Harness({}, config=_config(), source_text=SOURCE)
        self.addCleanup(harness.close)
        url = "/api/generate_script/bracket_roles"
        original = harness.api("get", url).json()
        self.assertNotIn("model_system", original)
        body = {"expected_book_token": original["book_token"], "bracket_roles": ROLES}
        self.assertEqual(422, harness.api("post", url, dict(body, model_system="true")).status_code)
        self.assertEqual(200, harness.api("post", url, dict(body, model_system=True)).status_code)
        self.assertTrue(harness.api("get", url).json()["model_system"])
        self.assertTrue(harness.api("post", url, body).json()["model_system"])
        with patch_family(SCRIPT_ROUTER_FAMILY, "schedule_claimed_background_task", return_value="claim") as schedule, \
                patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", return_value=(1, [])) as launch:
            response = harness.api("post", "/api/generate_script/preflight", {})
            self.assertEqual(200, response.status_code, response.text)
            schedule.call_args.args[-1]()
            self.assertIn("--model-system", launch.call_args.args[0])
        current = {"settings": {"model_system": True}}
        change, = ruijerd_script_recovery_admission.get_setup_changes({}, current)
        self.assertEqual(("setup.strategy.tp-bracket-model-system.label", False, True),
                         (change["label_key"], change["was"], change["now"]))
        self.assertIn("SYSTEM (was on, now off)", ruijerd_script_recovery_admission.format_setup_change(ruijerd_script_recovery_admission.get_setup_changes(current, {})[0]))
        self.assertEqual(200, harness.api("post", url, dict(body, model_system=False)).status_code)
        self.assertNotIn("model_system", harness.api("get", url).json())
        self.assertNotIn("model_system", json.loads((harness.root / "state.json").read_bytes()))

    def test_malformed_saved_choice_refuses_setup(self):
        harness = _Harness({}, config=_config(), source_text=SOURCE)
        self.addCleanup(harness.close)
        path = harness.root / "state.json"
        self.assertFalse(bracket_roles.is_model_system_row({"type": "SYSTEM"}, "yes"))
        atomic_json_write(dict(harness.state, model_system="yes"), path)
        before = path.read_bytes()
        response = harness.api("get", "/api/generate_script/bracket_roles")
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual(before, path.read_bytes())

    def test_paste_and_retry_use_the_admitted_choice(self):
        source = 'MIRA waited.\n\n[Rank up!]\n\n“Ready?” MIRA asked.'
        harness = _Harness({}, config=_config(), source_text=source)
        self.addCleanup(harness.close)
        path = harness.root / "state.json"
        atomic_json_write({**json.loads(path.read_bytes()), "model_system": True,
                           bracket_roles.BRACKET_ROLES_KEY: ROLES}, path)
        command, _, _, receipt = harness.admit()
        self.assertIn("--model-system", command)
        for record in (receipt["options"], receipt["spec"]["settings"], receipt["spec"]["params"]):
            self.assertIs(record["model_system"], True)
        info = brackets._capture_run_info(self, lambda: self.assertNotEqual(
            0, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail")))
        self.assertTrue(info[-1]["model_system"])
        state = json.loads(path.read_bytes())
        state.pop("model_system")
        atomic_json_write(state, path)
        api = "/api/generate_script"
        changed = harness.api("post", api, {})
        self.assertEqual(409, changed.status_code, changed.text)
        self.assertIn("SYSTEM (was on, now off)", changed.text)
        checkpoint = Path(tp.three_pass_checkpoint_path(str(harness.script_path)))
        saved = json.loads(checkpoint.read_bytes())
        for value in (False, "yes"):
            atomic_json_write(dict(saved, failed=dict(saved["failed"], model_system=value)), checkpoint)
            self.assertEqual(409, harness.api("get", api + "/recovery/detail").status_code)
        atomic_json_write(saved, checkpoint)
        detail = harness.api("get", api + "/recovery/detail").json()
        self.assertIn("SYSTEM", detail["prompt"]["system"])
        reply = get_rows(("NARRATOR", "MIRA waited."), ("SYSTEM", "[Rank up!]"),
                         ("SPOKEN", "Ready?"), ("NARRATOR", "MIRA asked."))
        before = harness.snapshot()
        invalid = harness.api("post", api + "/inject", {"chunk": 1, "entries": get_rows(("OTHER", source))})
        self.assertEqual(422, invalid.status_code)
        self.assertIn("SYSTEM", invalid.text)
        bad = [reply[0], dict(reply[1], text="[Rank up?]"), *reply[2:]]
        self.assertEqual(422, harness.api("post", api + "/inject", {"chunk": 1, "entries": bad}).status_code)
        self.assertEqual(before, harness.snapshot())
        response = harness.api("post", api + "/inject", {"chunk": 1, "entries": reply})
        self.assertEqual(200, response.status_code, response.text)
        response = harness.api("post", api + "/retry", {})
        self.assertEqual(200, response.status_code, response.text)
        command = harness.scheduled[-1][4]
        self.assertIn("--model-system", command)
        calls = []
        self.assertEqual(0, harness.worker(command, _factory(_payloads(), calls=calls)))
        self.assertNotIn("segment", calls)
        self.assertEqual("SYSTEM", harness.rows()[1]["speaker"])

    def test_old_run_stays_off_after_setup_opts_in(self):
        source = "Level up!"
        harness = _Harness({}, config=_config(force_segment_llm=True), source_text=source)
        self.addCleanup(harness.close)
        command, _, _, receipt = harness.admit()
        self.assertNotIn("model_system", receipt["spec"]["params"])
        self.assertNotEqual(0, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail"))
        path = harness.root / "state.json"
        atomic_json_write({**json.loads(path.read_bytes()), "model_system": True}, path)
        api = "/api/generate_script"
        response = harness.api("post", api, {})
        self.assertEqual(409, response.status_code, response.text)
        self.assertIn("SYSTEM (was off, now on)", response.text)
        before = harness.snapshot()
        response = harness.api("post", api + "/inject", {"chunk": 1, "entries": get_rows(("SYSTEM", source))})
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual("Entry 1: type must be NARRATOR or SPOKEN and text non-empty.", response.json()["detail"])
        self.assertEqual(before, harness.snapshot())
        self.assertEqual(200, harness.api("post", api + "/retry", {}).status_code)
        self.assertNotIn("--model-system", harness.scheduled[-1][4])

    def test_system_on_a_borderline_angle_line_keeps_the_editor_choice(self):
        source = "<Menu>\n\n<Map>\n\n“Stop,” Mara said."
        reply = get_rows(("SYSTEM", "<Menu>"), ("NARRATOR", "<Map>"),
                         ("SPOKEN", "Stop,"), ("NARRATOR", "Mara said."))
        rows, _ = support.run_book("auto", source, reply, model_system=True, bracket_roles={"angle": "speech"})
        self.assertEqual("SYSTEM", rows[0]["speaker"])
        self.assertEqual({"model": "story", "role": "system", "origin": "model"}, rows[0]["html_choice"])
        self.assertEqual("html", rows[1]["html_choice"]["model"])

    def test_saved_book_keeps_the_switch_and_new_input_resets_it(self):
        from tests.test_saved_book_publication import SavedBookPublicationTests
        from fastapi.testclient import TestClient
        with SavedBookPublicationTests().fixture() as (root, api), TestClient(api) as client, contextlib.ExitStack() as stack:
            for key in ("AUDIOBOOK_PATH", "M4B_PATH", "CHUNKS_PATH"):
                stack.enter_context(patch.object(scripts_library, key, str(
                    root / Path(getattr(scripts_library, key)).name)))
            path = root / "state.json"
            path.write_text(json.dumps({"active_book_id": "book", "model_system": True}))
            self.assertEqual(200, client.post("/api/scripts/save", json={"name": "story"}).status_code)
            path.write_text(json.dumps({"active_book_id": "other"}))
            self.assertEqual(200, client.post("/api/scripts/save", json={"name": "other"}).status_code)
            self.assertEqual(200, client.post("/api/scripts/load", json={"name": "story"}).status_code)
            self.assertIs(json.loads(path.read_bytes())["model_system"], True)
            self.assertEqual(200, client.post("/api/scripts/load", json={"name": "other"}).status_code)
            self.assertNotIn("model_system", json.loads(path.read_bytes()))
            self.assertEqual(200, client.post("/api/scripts/load", json={"name": "story"}).status_code)
            self.assertIs(json.loads(path.read_bytes())["model_system"], True)
            source = root / "other.txt"
            source.write_text("A different story.")
            book_state_transaction.apply_book_input_selection(str(root), str(source), "other")
            self.assertNotIn("model_system", json.loads(path.read_bytes()))

    def test_batch_jobs_send_the_flag_only_for_the_selected_book(self):
        request = script.BatchScriptRequest(tasks=[script.BatchScriptTask(filename="a.txt", model_system=True),
                                                   script.BatchScriptTask(filename="b.txt")])
        self.assertNotIn("model_system", request.tasks[1].model_dump())
        with tempfile.TemporaryDirectory() as tmp, patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", tmp), \
                patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", tmp):
            for task in request.tasks:
                (Path(tmp) / task.filename).write_text("Energy restored.")
            jobs = script.get_batch_script_request_jobs(request, _config())
            for job, enabled in zip(jobs, (True, False), strict=True):
                with patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", return_value=(0, [])) as launch:
                    script._run_batch_script_from_snapshot(
                        dict(job, index=0, safe_stem="result"), {"logs": [], "tasks": [{}]},
                        None, {}, job["input_path"], "digest", None, "config")
                self.assertEqual(enabled, "--model-system" in launch.call_args.args[0])

    def test_native_cli_reads_the_flag_without_a_receipt(self):
        harness = _Harness({}, config=_config(), source_text="Level up!")
        self.addCleanup(harness.close)
        command = harness.admit_legacy() + ["--model-system"]
        payloads = dict(_payloads(), segment_by_source={"Level up!": get_rows(("SYSTEM", "Level up!"))})
        self.assertEqual(0, harness.worker(command, _factory(payloads)))
        self.assertEqual("SYSTEM", harness.rows()[0]["speaker"])

    def test_snapshot_uses_the_admitted_choice(self):
        from fastapi.testclient import TestClient
        from tests.test_snapshot_publication_source import SnapshotPublicationSourceTests
        with SnapshotPublicationSourceTests().fixture() as (root, api, _), TestClient(api) as client:
            state = root / "state.json"
            atomic_json_write({**json.loads(state.read_bytes()), "script_generation_options": {"model_system": True}},
                              state)
            response = client.post("/api/generate_script/snapshot", json={"name": "snapshot"})
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(json.loads((root / "scripts" / "snapshot.meta.json").read_bytes())["model_system"])

    def test_setup_javascript_round_trip(self):
        html = (setup.STATIC / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="tp-bracket-model-system"', html)
        ui.ApiErrorTranslationJsTests.run_js(self, setup.BRACKET_SETUP + r"""
const input=group.appendChild(new Element('input',{id:'tp-bracket-model-system'}));
context.API.post=async (path,body)=>{
    posts.push([path,body]);
    return response={...response,...body};
};
await switchBook('A.txt');
assert.strictEqual(input.checked,false);
input.checked=true;
await group.onchange();
assert.strictEqual(posts[0][1].model_system,true);
assert.strictEqual(posts[0][1].expected_book_token,'A');
await switchBook('A.txt');
assert.strictEqual(input.checked,true);
select('square').value='system';
await group.onchange();
assert.strictEqual(posts[1][1].model_system,true);
input.checked=false;
await group.onchange();
assert.strictEqual(posts[2][1].model_system,false);
response={...view('B'),model_system:true};
await switchBook('B.txt');
assert.strictEqual(input.checked,true);
let release;
response=new Promise(resolve=>{release=resolve;});
await switchBook('C.txt');
assert.strictEqual(input.checked,false);
release(view('C'));
await new Promise(setImmediate);
assert.strictEqual(input.checked,false);
""")

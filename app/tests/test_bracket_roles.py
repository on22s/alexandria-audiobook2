"""Whole-bracket paragraphs read by the book's choice (#2808, #2838).

Every text here is synthetic (Rule 27). The default-parity golden,
tests/fixtures/bracket_roles_default_golden.json, is
`tests.bracket_roles_support.get_golden()` with the original rows from 8afe4e2c8
and the Auto settings digest updated for the quote override (#4280).
"""
import asyncio
import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import typing
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi import BackgroundTasks, FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import bracket_roles as br
import core
import review_startup
import three_pass_generate as tp
import three_pass_run_spec
from dialogue_spans import apply_source_narration
from generate_script import LLMGenParams
from pass_quality import (analyze_outer_quote_regions, get_auto_quote_reply_spans,
                          is_completed_prefix_matching, iter_chunk_quote_analyses)
from routers import editor, script, scripts_library, voices
from tests import bracket_roles_support as support
from tests import test_book_state_transaction as book_state_tests
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads
from three_pass_generate import validate_three_pass_checkpoint
from utils import atomic_json_write
from tests.test_support import HANG_SECONDS, get_deep_json_array
import ruijerd_script_recovery_admission
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import NO_CAST_YET, SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY
import badigadi_artifacts
import badigadi_llm
import generate_script
from badigadi_artifacts import get_request_log_path, get_response_log_path
from tests.refactor_patch_helpers import get_editor_family, patch_family
from tests.refactor_patch_helpers import patch_target

GOLDEN = Path(__file__).parent / "fixtures" / "bracket_roles_default_golden.json"
ALL_SPEECH = dict.fromkeys(br.BRACKET_SHAPES, "speech")
# One whole-bracket paragraph per shape in support.SOURCE.
SHAPE_TEXT = {"square": "[Hello?]", "angle": "<Over here.>",
              "double_angle": "《Who goes?》", "lenticular": "【Level up】"}
# A chunk the Auto policy sends to the model with two quote-mark spans.
AUTO_CHUNK = "The sign read “Closed” in red.\n\n[Hello?]\n\n“Stay back,” Mara said."


def setUpModule():
    """Every pipeline run here logs into a temporary folder, not into the checkout's logs/ (#4427)."""
    stack = contextlib.ExitStack()
    unittest.addModuleCleanup(stack.close)
    folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path',
                                     side_effect=lambda name: str(folder / name)))


def _row(entries, text):
    matches = [entry for entry in entries if entry["text"] == text]
    if len(matches) != 1:
        raise AssertionError(f"{len(matches)} rows read {text!r}: {[e['text'] for e in entries]}")
    return matches[0]


def _paragraphs(chunk, roles, analysis=None):
    return br.get_bracket_paragraphs(
        chunk, analysis if analysis is not None else analyze_outer_quote_regions(chunk),
        br.get_bracket_roles(roles))


def _attribute_types(requests):
    """-> {text: type} for every row the Pass 2 requests carried."""
    return {entry["text"]: entry["type"] for message in requests if "Assign a speaker" in message
            for entry in json.loads(message[message.rindex("\n["):])}


class DetectionTests(unittest.TestCase):
    def test_every_shape_and_variant_is_a_whole_paragraph(self):
        variants = {"square": ("[]", "［］"), "angle": ("<>", "〈〉", "＜＞", "⟨⟩"),
                    "double_angle": ("《》", "≪≫"), "lenticular": ("【】", "〖〗")}
        for shape, pairs in variants.items():
            for opener, closer in pairs:
                for body in (f"{opener}Hello?{closer}", f"{opener}Hi{closer} {opener}Bye{closer}",
                             f"{opener}Hello?{closer}...", f"*{opener}Run!{closer}*"):
                    chunk = f"He waited.\n\n{body}\n\nNothing moved."
                    with self.subTest(shape=shape, body=body):
                        self.assertEqual([shape], [p[2] for p in _paragraphs(chunk, ALL_SPEECH)])

    def test_brackets_that_are_not_a_whole_paragraph_stay_narration(self):
        for paragraph in ("He used [Appraisal] on it.", "<Can you hear me?> the voice asked.",
                          "[Hello?] <Hi.>", "[" + "x" * 601 + "]", "[Hel\nlo?]", "[]",
                          "Status: 【Level up】"):
            chunk = f"He waited.\n\n{paragraph}\n\nNothing moved."
            with self.subTest(paragraph=paragraph[:30]):
                self.assertEqual([], _paragraphs(chunk, ALL_SPEECH))

    def test_ornaments_and_markup_do_not_get_voices(self):
        for role in ("speech", "system"):
            roles = dict.fromkeys(br.BRACKET_SHAPES, role)
            for text in ("[...]", "[*]", "[?]", "[ ]", "[_]", "[A] [*]", "【…】", "《！》",
                         "<!-- note -->", "<!DOCTYPE html>"):
                with self.subTest(role=role, text=text):
                    self.assertEqual([], _paragraphs(text, roles))
            for text in ("<br>", "<BR />", "<hr>", "<a href=x>", "</a>", "[1]", "【声】", "<Hello>", "<Over here.>", "<〈x〉>", "<2 + 2 = 4>"):
                with self.subTest(role=role, text=text):
                    self.assertEqual([role], [p[3] for p in _paragraphs(text, roles)])

    def test_the_html_table_accepts_valid_tags_before_context(self):
        from bracket_html import get_html_tag
        for text in ("<p>", "<i>", "<div>", "<span>", "<em>", "<b>", "<a>", "<center>",
                     "<h2>", "<table>", "<img>", "<script>", "<!-- note -->", "<MENU>", "<MAP>", "<P>", "<BR>", "<H2>", "<Mark>", "<Ruby>", "<Em>",
                     "<Search>", "<Map>", "<MENU id=1>", '<A HREF="x">',
                     "<p >", "<p class>", "<td nowrap>", "<option selected>", "<input checked disabled>",
                     "<details open>", "<dialog open>", "<th nowrap>", "<audio controls autoplay>",
                     "<input readonly required>", "<img src alt>", "<a href>",
                     "<p id hidden>", "<script defer async>", "<select required multiple>",
                     "<textarea readonly>", "<video controls autoplay>", "<td NOWRAP>",
                     "<!ENTITY x>", "<![CDATA[x]]>", "<!DOCTYPE html>", '<?xml version="1.0"?>', "<svg>", "<math>"):
            with self.subTest(text=text):
                self.assertIsNotNone(get_html_tag(text))
        for text in ("<Hello>", "<p> <Hello>",
                     "<i see you>", "<a little closer>", "<time to go>", "<search the cave>",
                     "<select a skill>", "<map updated>", "<menu open>", "<i know>",
                     "<i open>", "<p nowrap>", "<td selected>", "<input selected>", "<option checked>",
                     "<a src>", "<img href>", "<menu class open>", "<video controls selected>",
                     "<STATUS WINDOW>"):
            with self.subTest(text=text):
                self.assertIsNone(get_html_tag(text))

    def test_stats_are_messages_unless_both_tag_and_attributes_are_html(self):
        from bracket_html import get_html_tag
        for text in ("<Max HP=120>", "<Level up = 5>", "<STR = 14>", "<map hp=50>",
                     '<p href="x">', '<img href="x">', '<a src="x">', '<menu open="yes">',
                     '<a href="x" hp=20>', '<input class="hero" selected>', '<time left = 10>',
                     "<div data-=20>", "<a aria-hp=5>", "<quest id=18>", "<input required required>",
                     "<p xmlns:=1>", '<p align="center" hp=20>', '<span epub:hp="3">'):
            with self.subTest(text=text):
                self.assertIsNone(get_html_tag(text))
        for text in ('<p class="x">', '<a href="y">', "<a HREF = 'two words'>", "<img src=x />",
                     '<input checked type="checkbox">', '<span lang="en" id="note">',
                     '<p style="color: red" dir="ltr" title="a title">', '<video muted loop>',
                     '<div data-id="1">', '<button aria-label="Close">', '<time datetime="12:00">',
                     # XML, EPUB and WHATWG section 16 obsolete attributes.
                     '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="x">', '<p xml:lang="ja">',
                     '<section epub:type="chapter">', '<a name="chap01">', '<p align="center">',
                     '<br clear="all">', '<hr size="2" noshade>', '<table border="0" cellpadding="2">',
                     '<td valign="top" align="left" width="50%">',
                     # One row each from the per-tag table.
                     '<td colspan="2">', '<label for="name">', '<blockquote cite="x">',
                     '<progress value="1" max="2">', '<div role="note">', '<p onclick="go()">'):
            with self.subTest(text=text):
                self.assertIsNotNone(get_html_tag(text))

    def test_nested_spans_do_not_consume_adjacent_prose(self):
        self.assertEqual([], _paragraphs("<〈x〉>end", ALL_SPEECH))
        self.assertEqual(["angle"], [p[2] for p in _paragraphs("<[Hello?]>", ALL_SPEECH)])

    def test_a_bracket_inside_a_quotation_stays_with_its_speaker(self):
        # Inside one paragraph's quotation, inside a quotation that runs across
        # paragraphs, and in a chunk the run enters inside a quotation.
        self.assertEqual([], _paragraphs("“Did it just say [Appraisal]?” Mara asked.", ALL_SPEECH))
        self.assertEqual([], _paragraphs("“Wait.\n\n[Halt!]\n\nGo,” Tomas said.", ALL_SPEECH))
        chunks = ["“Wait.", "[Halt!]\n\nGo,” Tomas said."]
        analysis = list(iter_chunk_quote_analyses(chunks))[1]
        self.assertTrue(analysis["initial_depth"])
        self.assertEqual([], _paragraphs(chunks[1], ALL_SPEECH, analysis))
        # The same paragraph outside any quotation counts.
        self.assertEqual(1, len(_paragraphs("Wait.\n\n[Halt!]\n\nGo.", ALL_SPEECH)))

    def test_only_the_chosen_shapes_count(self):
        chunk = "A.\n\n[One.]\n\n<Two.>\n\n《Three.》\n\n【Four.】"
        found = _paragraphs(chunk, {"angle": "system", "lenticular": "speech"})
        self.assertEqual([("angle", "system"), ("lenticular", "speech")],
                         [(p[2], p[3]) for p in found])
        self.assertEqual([], _paragraphs(chunk, None))
        self.assertEqual([], _paragraphs(chunk, dict.fromkeys(br.BRACKET_SHAPES, "narration")))

    def test_choice_validation(self):
        self.assertIsNone(br.get_bracket_roles(None))
        self.assertIsNone(br.get_bracket_roles({}))
        self.assertIsNone(br.get_bracket_roles(dict.fromkeys(br.BRACKET_SHAPES, "narration")))
        self.assertEqual({"square": "speech", "angle": "narration", "double_angle": "narration",
                          "lenticular": "narration"}, br.get_bracket_roles({"square": "speech"}))
        for bad in ({"round": "speech"}, {"square": "shout"}, ["square"], "speech"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                br.get_bracket_roles(bad)
        self.assertIsNone(br.get_book_bracket_roles({"active_book_id": "a"}))
        with self.assertRaises(ValueError):
            br.get_book_bracket_roles({br.BRACKET_ROLES_KEY: {"square": "loud"}})


class RowTests(unittest.TestCase):
    CHUNK = "The goblin tilted its head.\n\n[Hello?]\n\nIt was the only word it knew."

    def test_collapsed_words_need_whitespace_in_the_source(self):
        self.assertIsNone(br._find_collapsed("Hi.Run.", "Hi. Run.", 0))
        self.assertEqual((0, 9), br._find_collapsed("Hi.\n\nRun.", "Hi. Run.", 0))

    def test_a_narration_row_is_split_at_the_paragraph(self):
        rows = [{"type": "NARRATOR", "text": self.CHUNK}]
        for role, kind in (("speech", "SPOKEN"), ("system", "NARRATOR")):
            with self.subTest(role=role):
                before = copy.deepcopy(rows)
                out, counts = br.get_bracket_role_rows(
                    self.CHUNK, rows, _paragraphs(self.CHUNK, {"square": role}))
                self.assertEqual(before, rows)
                self.assertEqual([
                    {"type": "NARRATOR", "text": "The goblin tilted its head."},
                    {"type": kind, "text": "[Hello?]", "bracket_role": role},
                    {"type": "NARRATOR", "text": "It was the only word it knew."}], out)
                self.assertEqual({"applied": 1, "unapplied": 0}, counts)

    def test_edges_and_neighbours_make_no_empty_rows_and_keep_the_words(self):
        chunk = "[One.]\n\n[Two.]\n\nMiddle words.\n\n<Three.>"
        rows = [{"type": "NARRATOR", "text": chunk}]
        out, counts = br.get_bracket_role_rows(chunk, rows, _paragraphs(
            chunk, {"square": "speech", "angle": "system"}))
        self.assertEqual([("SPOKEN", "[One.]", "speech"), ("SPOKEN", "[Two.]", "speech"),
                          ("NARRATOR", "Middle words.", None), ("NARRATOR", "<Three.>", "system")],
                         [(row["type"], row["text"], row.get("bracket_role")) for row in out])
        self.assertEqual({"applied": 3, "unapplied": 0}, counts)
        self.assertEqual(chunk.split(), " ".join(row["text"] for row in out).split())

    def test_a_row_joined_with_spaces_still_splits(self):
        text = "The goblin tilted its head. [Hello?] It was the only word it knew."
        out, _ = br.get_bracket_role_rows(self.CHUNK, [{"type": "NARRATOR", "text": text}],
                                          _paragraphs(self.CHUNK, {"square": "speech"}))
        self.assertEqual(["The goblin tilted its head.", "[Hello?]", "It was the only word it knew."],
                         [row["text"] for row in out])

    def test_rows_that_already_hold_the_paragraph_are_retyped(self):
        rows = [{"type": "NARRATOR", "text": "The goblin tilted its head."},
                {"type": "SPOKEN", "text": "[Hello?]"},
                {"type": "NARRATOR", "text": "It was the only word it knew."}]
        out, counts = br.get_bracket_role_rows(self.CHUNK, rows,
                                               _paragraphs(self.CHUNK, {"square": "system"}))
        self.assertEqual({"type": "NARRATOR", "text": "[Hello?]", "bracket_role": "system"}, out[1])
        self.assertEqual([rows[0], rows[2]], [out[0], out[2]])
        self.assertEqual(1, counts["applied"])

    def test_a_row_missing_either_bracket_stays_unapplied(self):
        paragraphs = _paragraphs(self.CHUNK, {"square": "speech"})
        for text in ("Hello?", "[Hello?", "Hello?]"):
            with self.subTest(text=text):
                rows = [{"type": "SPOKEN", "text": text}]
                self.assertEqual(rows, br.get_bracket_gate_rows(self.CHUNK, rows, paragraphs))
                self.assertEqual((rows, {"applied": 0, "unapplied": 1}),
                                 br.get_bracket_role_rows(self.CHUNK, rows, paragraphs))

    def test_gate_and_retyping_require_the_whole_paragraph_across_rows(self):
        chunk = "[‘Hi.’] [Wait.] [Run.]"
        paragraphs = _paragraphs(chunk, {"square": "speech"})
        for parts in (["Hi."], ["[‘Hi.’]", "[Run.]"], ["[‘Hi.’]", "[Wait.", "[Run.]"],
                      ["[‘Hi.’]", "extra", "[Wait.]", "[Run.]"], ["[‘Hi.’]", "[Wait.]", "[Run.]"]):
            with self.subTest(parts=parts):
                rows = [{"type": "SPOKEN", "text": text} for text in parts]
                covered = " ".join(parts) == chunk
                view = br.get_bracket_gate_rows(chunk, rows, paragraphs)
                self.assertEqual([dict(row, type="NARRATOR") for row in rows] if covered else rows, view)
                out, counts = br.get_bracket_role_rows(chunk, rows, paragraphs)
                self.assertEqual([dict(row, bracket_role="speech") for row in rows] if covered else rows, out)
                self.assertEqual({"applied": int(covered), "unapplied": int(not covered)}, counts)

    def test_narration_rows_covering_a_paragraph_all_take_the_role(self):
        chunk = "He waited.\n\n[Hello? Is anyone there?]\n\nNothing moved."
        rows = [{"type": "NARRATOR", "text": text}
                for text in ("He waited.", "[Hello?", "Is anyone there?]", "Nothing moved.")]
        out, counts = br.get_bracket_role_rows(chunk, rows, _paragraphs(chunk, {"square": "system"}))
        self.assertEqual([rows[0], dict(rows[1], bracket_role="system"),
                          dict(rows[2], bracket_role="system"), rows[3]], out)
        self.assertEqual({"applied": 1, "unapplied": 0}, counts)

    def test_a_speech_row_holding_more_than_the_paragraph_stays_unapplied(self):
        # The row holds the paragraph and the next one's "Hi.". Retyping the
        # whole row would give the bracket's role to that "Hi." too.
        chunk = "He waited.\n\n[Hi.]\n\nHi. Mara waved."
        rows = [{"type": "NARRATOR", "text": "He waited."}, {"type": "SPOKEN", "text": "[Hi.] Hi."},
                {"type": "NARRATOR", "text": "Mara waved."}]
        for role in ("system", "speech"):
            with self.subTest(role=role):
                self.assertEqual((rows, {"applied": 0, "unapplied": 1}), br.get_bracket_role_rows(
                    chunk, rows, _paragraphs(chunk, {"square": role})))

    def test_a_holder_row_can_split_at_punctuation_without_a_space(self):
        for first, second, paragraph, shape in (
                ("彼は走った。", "彼は止まった。", "【レベルアップ】", "lenticular"),
                ("He ran—", "and stopped.", "[Hello?]", "square"),
                ("He ran…", "and stopped.", "[Hello?]", "square"),
                ("He ran.", "And stopped.", "[Hello?]", "square")):
            with self.subTest(first=first):
                chunk = f"{first}{second}\n\n{paragraph}"
                rows = [{"type": "NARRATOR", "text": first},
                        {"type": "NARRATOR", "text": f"{second} {paragraph}"}]
                out, counts = br.get_bracket_role_rows(chunk, rows, _paragraphs(chunk, {shape: "system"}))
                self.assertEqual([rows[0], {"type": "NARRATOR", "text": second},
                                  {"type": "NARRATOR", "text": paragraph, "bracket_role": "system"}], out)
                self.assertEqual({"applied": 1, "unapplied": 0}, counts)

        chunk = "[Hello?]\n\nHe ran—and stopped."
        rows = [{"type": "NARRATOR", "text": "[Hello?] He ran—"}, {"type": "NARRATOR", "text": "and stopped."}]
        out, counts = br.get_bracket_role_rows(chunk, rows, _paragraphs(chunk, {"square": "speech"}))
        self.assertEqual([{"type": "SPOKEN", "text": "[Hello?]", "bracket_role": "speech"},
                          {"type": "NARRATOR", "text": "He ran—"}, rows[1]], out)
        self.assertEqual({"applied": 1, "unapplied": 0}, counts)

    def test_duplicate_paragraphs_are_located_in_reply_order(self):
        chunk = "“Run,” she said.\n\n[Hello?]\n\nThey ran.\n\n[Hello?]\n\nIt followed."
        reply = [{"type": "SPOKEN", "text": "Run,"},
                 {"type": "NARRATOR", "text": "she said. [Hello?] They ran."},
                 {"type": "NARRATOR", "text": "[Hello?]"}, {"type": "NARRATOR", "text": "It followed."}]
        rows, counts = br.get_bracket_role_rows(chunk, reply, _paragraphs(chunk, {"square": "system"}))
        self.assertEqual({"applied": 2, "unapplied": 0}, counts)
        self.assertEqual(["[Hello?]", "[Hello?]"], [row["text"] for row in rows
                                                      if row.get("bracket_role") == "system"])

    def test_rows_that_drop_part_of_the_paragraph_leave_it_unapplied(self):
        chunk = "He waited.\n\n[Hello?] [Anyone?]\n\nNothing moved."
        rows = [{"type": "NARRATOR", "text": "He waited."}, {"type": "SPOKEN", "text": "[Hello?]"},
                {"type": "NARRATOR", "text": "Nothing moved."}]
        out, counts = br.get_bracket_role_rows(chunk, rows, _paragraphs(chunk, {"square": "speech"}))
        self.assertEqual((rows, {"applied": 0, "unapplied": 1}), (out, counts))

    def test_changed_words_leave_the_rows_and_count_unapplied(self):
        rows = [{"type": "NARRATOR", "text": "The goblin tilted its head. [Hullo?] It was the only word it knew."}]
        out, counts = br.get_bracket_role_rows(self.CHUNK, rows,
                                               _paragraphs(self.CHUNK, {"square": "speech"}))
        self.assertEqual(rows, out)
        self.assertEqual({"applied": 0, "unapplied": 1}, counts)

    def test_the_gate_view_retypes_only_speech_rows_and_keeps_numbering(self):
        rows = [{"type": "NARRATOR", "text": "The goblin tilted its head."},
                {"type": "SPOKEN", "text": "[Hello?]"},
                {"type": "NARRATOR", "text": "It was the only word it knew."}]
        before = copy.deepcopy(rows)
        view = br.get_bracket_gate_rows(self.CHUNK, rows, _paragraphs(self.CHUNK, {"square": "speech"}))
        self.assertEqual(before, rows)
        self.assertEqual(["NARRATOR"] * 3, [row["type"] for row in view])
        self.assertEqual([row["text"] for row in rows], [row["text"] for row in view])
        self.assertEqual(rows, br.get_bracket_gate_rows(
            self.CHUNK, rows, _paragraphs(self.CHUNK, {"square": "system"})))


class GateTests(unittest.TestCase):
    """A reply that voices the paragraph passes the Step 1 gate only on Speech."""

    CHUNK = "The goblin tilted its head.\n\n[Hello?]\n\n“Stay back,” Mara said."
    REPLY = [{"type": "NARRATOR", "text": "The goblin tilted its head."},
             {"type": "SPOKEN", "text": "[Hello?]"},
             {"type": "SPOKEN", "text": "Stay back,"},
             {"type": "NARRATOR", "text": "Mara said."}]

    def test_llm_path(self):
        chunk = self.CHUNK
        for roles, passed in ((None, False), ({"square": "system"}, False),
                              ({"angle": "speech"}, False), ({"square": "speech"}, True)):
            with self.subTest(roles=roles):
                params = support.get_params("llm", bracket_roles=br.get_bracket_roles(roles))
                report = tp.validate_segment_for_params(chunk, self.REPLY, params)
                self.assertEqual(passed, report["passed"], report.get("findings"))
                if not passed:
                    # The gate names the reply's own row: the view never renumbers.
                    self.assertEqual([("quote_region_misclassified", 2)],
                                     [(finding["code"], finding.get("entry_number"))
                                      for finding in report["findings"]])

    def test_auto_path_with_quote_mark_spans(self):
        params = support.get_params("auto")
        policy = tp.get_segment_auto_quote_policy(params)
        analysis = analyze_outer_quote_regions(AUTO_CHUNK, auto_quote_roles=policy)
        self.assertTrue(get_auto_quote_reply_spans(AUTO_CHUNK, analysis, policy))
        reply = [{"type": "NARRATOR", "text": "The sign read “Closed” in red."},
                 {"type": "SPOKEN", "text": "[Hello?]"},
                 {"type": "SPOKEN", "text": "Stay back,"},
                 {"type": "NARRATOR", "text": "Mara said."}]
        for roles, passed in ((None, False), ({"square": "system"}, False), ({"square": "speech"}, True)):
            with self.subTest(roles=roles):
                params = support.get_params("auto", bracket_roles=br.get_bracket_roles(roles))
                self.assertEqual(passed, tp.validate_segment_for_params(
                    AUTO_CHUNK, reply, params, analysis)["passed"])


class DefaultParityTests(unittest.TestCase):
    def test_a_default_run_is_byte_identical_to_the_base(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.assertEqual(json.dumps(golden, ensure_ascii=False, sort_keys=True),
                         json.dumps(support.get_golden(), ensure_ascii=False, sort_keys=True))

    def test_the_golden_tells_a_choice_apart(self):
        # Rule 21: the parity fixture would notice the feature switched on.
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        for segmentation in ("auto", "llm"):
            with self.subTest(segmentation=segmentation):
                entries, _ = support.run_book(segmentation, bracket_roles=br.get_bracket_roles({"square": "speech"}))
                self.assertNotEqual(golden[segmentation], entries)

    def test_identity_gains_a_key_only_off_the_default(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["settings_sha256"]
        self.assertEqual("3800498dfa6fe7345db5d2fca88b17fb6309442e4c5e610e422525c63f6d6fce", golden)

        def fingerprint(roles):
            return tp.three_pass_fingerprint(support.SOURCE, "m", support.CHUNK_SIZE, support.get_params(
                "auto", bracket_roles=br.get_bracket_roles(roles)))["settings_sha256"]
        prints = {name: fingerprint(roles) for name, roles in (
            ("default", None), ("speech", {"square": "speech"}), ("system", {"square": "system"}),
            ("other", {"angle": "speech"}))}
        self.assertEqual(golden, prints["default"])
        # The version 1 choice is part of the saved checkpoint identity.
        self.assertEqual("7a3826ff965591af88a7f5b09e54c7cfb32e9ff32b0b50786dbb26334f31326e", prints["speech"])
        self.assertEqual(4, len(set(prints.values())), prints)

        def spec_params(roles):
            return three_pass_run_spec.canonical_spec(
                prepared_text=support.SOURCE, model_name="m", chunk_size=support.CHUNK_SIZE,
                params=support.get_params("auto", bracket_roles=br.get_bracket_roles(roles)),
                options={}, settings={}, llm_profile={})["spec"]["params"]
        self.assertNotIn("bracket_roles", spec_params(None))
        self.assertEqual(br.get_bracket_roles({"square": "speech"}),
                         spec_params({"square": "speech"})["bracket_roles"])

    def test_settings_and_commands_carry_the_choice_only_off_the_default(self):
        config = {"llm": {"model_name": "m"}}
        self.assertNotIn("bracket_roles", tp.resolve_three_pass_generation_settings(config))
        self.assertNotIn("bracket_roles", tp.resolve_three_pass_generation_settings(
            config, bracket_roles=dict.fromkeys(br.BRACKET_SHAPES, "narration")))
        roles = br.get_bracket_roles({"lenticular": "system"})
        self.assertEqual(roles, tp.resolve_three_pass_generation_settings(
            config, bracket_roles={"lenticular": "system"})["bracket_roles"])
        with self.assertRaises(ValueError):
            tp.resolve_three_pass_generation_settings(config, bracket_roles={"square": "loud"})
        self.assertNotIn("--bracket-roles", script.build_generate_script_command("book.txt"))
        command = script.build_generate_script_command("book.txt", bracket_roles={"lenticular": "system"})
        self.assertEqual(json.dumps(roles, sort_keys=True),
                         command[command.index("--bracket-roles") + 1])


class PipelineTests(unittest.TestCase):
    def test_a_dropped_paragraph_keeps_the_following_quote_with_mara(self):
        filler = " ".join(["The road wound on past the old mill and the quiet farms."] * 30)
        for paragraph, words, shape in (
                ("[Hi.]", "Hi.", "square"), ("[Warning. Hi. Run.]", "Hi.", "square"),
                ("[‘Hi.’]", "Hi.", "square"), ("<‘Over here.’>", "Over here.", "angle"),
                ("[Don't go.]", "t go.", "square"), ("【Hi!】", "Hi!", "lenticular"),
                ("[Hi.] [Run.]", "Hi.", "square")):
            self._check_mara(filler, paragraph, words, shape)

    def _check_mara(self, filler, paragraph, words, shape):
        source = f"{filler}\n\n{paragraph}\n\n“{words}” Mara waved.\n\n{filler}"
        narration = {"type": "NARRATOR", "text": filler}
        for role in ("system", "speech"):
            for present in (False, True):
                with self.subTest(paragraph=paragraph, role=role, present=present):
                    reply = [narration, {"type": "SPOKEN", "text": words},
                             {"type": "NARRATOR", "text": "Mara waved."}, narration]
                    if present:
                        reply.insert(1, {"type": "NARRATOR", "text": paragraph})
                    roles = br.get_bracket_roles({shape: role})
                    gate = tp.validate_segment_for_params(source, reply, support.get_params("llm", bracket_roles=roles))
                    self.assertTrue(gate["passed"], gate["findings"])
                    with contextlib.redirect_stdout(io.StringIO()) as log:
                        entries, _ = support.run_book("llm", source, reply, bracket_roles=roles)
                    quote = _row(entries, words)
                    self.assertEqual("MARA", quote["speaker"])
                    self.assertNotIn("bracket_role", quote)
                    self.assertEqual([(paragraph, role)] if present else [],
                                     [(e["text"], e["bracket_role"]) for e in entries if "bracket_role" in e])
                    self.assertIn(f"Step 1: chunk 1: bracketed paragraphs: {int(present)} given the book's "
                                  f"choice, {int(not present)} left as the rows read", log.getvalue())

    def test_attested_speech_speakers_can_join_the_roster(self):
        row = {"speaker": "MARA", "text": "[Hello?]", "bracket_role": "speech"}
        self.assertEqual(["MARA"], tp.attested_new_speakers([row], set(), "Mara sat. Mara rose. Mara left."))
        self.assertEqual([], tp.attested_new_speakers([row], set(), "Nobody moved."))

    def test_each_shape_and_choice_on_both_paths(self):
        for segmentation in ("llm", "auto"):
            for shape, text in SHAPE_TEXT.items():
                for role in ("speech", "system"):
                    with self.subTest(segmentation=segmentation, shape=shape, role=role):
                        entries, requests = support.run_book(
                            segmentation, bracket_roles=br.get_bracket_roles({shape: role}))
                        row = _row(entries, text)
                        self.assertEqual(role, row.get("bracket_role"))
                        sent = _attribute_types(requests).get(text)
                        if role == "speech":
                            # Pass 2 is asked to name it, and its answer stands.
                            self.assertEqual(("SPOKEN", "MARA"), (sent, row["speaker"]))
                        else:
                            # Kept in the window as narration context, as narration
                            # is; the speaker is fixed without the model.
                            self.assertEqual("NARRATOR", sent)
                            self.assertEqual(br.SYSTEM_SPEAKER, row["speaker"])
                        others = [entry for entry in entries
                                  if entry.get("bracket_role") and entry is not row]
                        self.assertEqual([], others)

    def test_brackets_that_are_not_whole_paragraphs_keep_their_reading(self):
        for segmentation in ("auto", "llm"):
            default, _ = support.run_book(segmentation)
            entries, requests = support.run_book(segmentation, bracket_roles=ALL_SPEECH)
            with self.subTest(segmentation=segmentation):
                self.assertEqual(sorted(SHAPE_TEXT.values()),
                                 sorted(entry["text"] for entry in entries if "bracket_role" in entry))
                for part in ("[Appraisal]?", "He used [Appraisal]", "<Can you hear me?>", "[Hello?] <Hi.>"):
                    with self.subTest(part=part):
                        before = [entry["speaker"] for entry in default if part in entry["text"]]
                        after = [entry["speaker"] for entry in entries if part in entry["text"]]
                        self.assertEqual((1, before), (len(after), after))
                # The paragraph inside Tomas's quotation stays the quotation's
                # row: Step 1 types it SPOKEN, the same as on the default.
                self.assertEqual("SPOKEN", _attribute_types(requests)["[Halt!]"])
                self.assertEqual(_row(default, "[Halt!]"), _row(entries, "[Halt!]"))

    def test_the_dialogue_map_keeps_the_choice_and_still_resets_guesses(self):
        entries, _ = support.run_book("auto", bracket_roles={"square": "speech", "lenticular": "speech",
                                                             "angle": "narration", "double_angle": "narration"})
        hello = _row(entries, "[Hello?]")
        self.assertIs(False, hello["spoken"])  # the map ran, and the marks call it narration
        self.assertEqual("MARA", hello["speaker"])
        rows = [{"text": "[Hello?]", "speaker": "MARA", "spoken": False, "bracket_role": "speech"},
                {"text": "It was.", "speaker": "MARA", "spoken": False}]
        updated, changes = apply_source_narration(rows)
        self.assertEqual(["MARA", "NARRATOR"], [row["speaker"] for row in updated])
        self.assertEqual(1, len(changes))

    def test_system_rows_are_context_not_names(self):
        system = {"type": "NARRATOR", "text": "【Level up】", "bracket_role": "system"}
        cast = {"alias_groups": [["SYSTEM", "VOICE"]]}
        self.assertEqual({"speaker": "SYSTEM", "text": "【Level up】", "bracket_role": "system"},
                         tp.get_deterministic_named_entry(system, cast))
        self.assertFalse(tp.attested_new_speakers(
            [{**system, "speaker": "SYSTEM"}], set(), "The System chimed. The System glowed. The System went dark."))
        entries, requests = support.run_book("llm", bracket_roles={"lenticular": "system"})
        self.assertEqual("SYSTEM", _row(entries, "【Level up】")["speaker"])
        # Pass 2 still sees the System line as context around the rows it names.
        self.assertTrue(any("Level up" in message and "Assign a speaker" in message for message in requests))
        self.assertFalse(any("SYSTEM" in message for message in requests if "Assign a speaker" in message))

    def test_the_planner_counts_the_choice_as_the_run_applies_it(self):
        source = ("He waited by the door.\n\n[Hello?]\n\nNothing moved.\n\n"
                  "“Stay back,” Mara said.\n\n【Level up】\n\nHe left.")
        calls, spoken, attribute = {}, {}, {}
        for name, roles in (("default", None), ("speech", {"square": "speech", "lenticular": "speech"}),
                            ("system", {"square": "system", "lenticular": "system"})):
            harness = _Harness({}, config=_config(), source_text=source)
            self.addCleanup(harness.close)
            if roles:
                state = json.loads((harness.root / "state.json").read_text())
                atomic_json_write({**state, br.BRACKET_ROLES_KEY: br.get_bracket_roles(roles)},
                                  harness.root / "state.json")
            receipt = harness.admit()[3]
            settings, params = receipt["spec"]["settings"], LLMGenParams(**receipt["spec"]["params"])
            calls[name] = tp.get_three_pass_planned_calls(source, settings, params)
            predicted = tp.get_three_pass_planning_entries(source, settings, params)[1]
            spoken[name] = [entry["text"] for entry in predicted if entry["type"] == "SPOKEN"]
            plan = tp.build_three_pass_request_preflight(source, settings, params.context_length, 1, params=params)
            attribute[name] = [request["prompt_tokens"] for request in plan["requests"]
                               if request["stage"] == "attribute"]
            # Admission sizing builds its own params from the settings alone.
            unbuilt = tp.build_three_pass_request_preflight(source, settings, params.context_length, 1)
            attribute[name + "_settings"] = [request["prompt_tokens"] for request in unbuilt["requests"]
                                             if request["stage"] == "attribute"]
        self.assertEqual(calls["default"], calls["system"])
        self.assertEqual(calls["default"][1], calls["speech"][1])
        self.assertEqual(["Stay back,"], spoken["default"])
        self.assertEqual(["Stay back,"], spoken["system"])
        self.assertEqual(["[Hello?]", "Stay back,", "【Level up】"], spoken["speech"])
        # A System row is narration context in the Pass 2 window, as at run time.
        self.assertEqual(len(attribute["default"]), len(attribute["system"]))
        # A System row sits in the planned Pass 2 window as narration context,
        # the way the run's `deterministic` rows do, not as a missing context.
        windows, real = [], tp.get_attribute_sizing_request

        def capture(entries, *args, **kwargs):
            windows.append([entry["text"] for entry in entries])
            return real(entries, *args, **kwargs)
        roles = {"square": "system", "lenticular": "system"}
        with patch_family(THREE_PASS_FAMILY, "get_attribute_sizing_request", side_effect=capture):
            tp.build_three_pass_request_preflight(
                source, {**settings, "bracket_roles": br.get_bracket_roles(roles)}, params.context_length, 1)
        self.assertEqual(["He waited by the door.", "[Hello?]", "Nothing moved.", "Stay back,",
                          "Mara said.", "【Level up】", "He left."], windows[0])
        self.assertGreater(sum(attribute["speech"]), sum(attribute["default"]))
        self.assertGreater(sum(attribute["speech_settings"]), sum(attribute["default_settings"]))


class ResponseLogTests(unittest.TestCase):
    def test_a_run_writes_no_response_log_into_the_checkout(self):
        # Search for a text of this run only: another process may write to the checkout's logs/ meanwhile.
        marker = f"The road passed {uuid.uuid4().hex} old mills."

        def get_logs_with_marker(response_log):
            paths = [Path(response_log), Path(get_request_log_path(response_log))]
            return [path for path in paths if path.is_file() and marker in path.read_text(encoding="utf-8")]

        support.run_book("llm", marker, [{"type": "NARRATOR", "text": marker}])
        # This module's own import of get_response_log_path is the real one: setUpModule does not patch it.
        self.assertEqual([], get_logs_with_marker(get_response_log_path("llm_responses.log")))
        self.assertEqual(2, len(get_logs_with_marker(badigadi_llm.get_response_log_path("llm_responses.log"))))


class CheckpointTests(unittest.TestCase):
    def test_the_prefix_walk_reads_speech_rows_as_the_marks_do(self):
        params = support.get_params("auto")
        policy = tp.get_segment_auto_quote_policy(params)
        analysis = analyze_outer_quote_regions(AUTO_CHUNK, auto_quote_roles=policy)
        rows = tp.get_forecast_quote_entries(AUTO_CHUNK, get_auto_quote_reply_spans(AUTO_CHUNK, analysis, policy))
        rows, counts = br.get_bracket_role_rows(AUTO_CHUNK, rows,
                                                _paragraphs(AUTO_CHUNK, {"square": "speech"}, analysis))
        self.assertEqual(1, counts["applied"])
        self.assertTrue(is_completed_prefix_matching(rows, [AUTO_CHUNK], 1, auto_quote_roles=policy))
        plain = "He waited.\n\n[Hello?]\n\nNothing moved."
        plain_rows, _ = br.get_bracket_role_rows(plain, [{"type": "NARRATOR", "text": plain}],
                                                 _paragraphs(plain, {"square": "speech"}))
        self.assertTrue(is_completed_prefix_matching(plain_rows, [plain], 1, auto_quote_roles=policy))
        self.assertFalse(is_completed_prefix_matching(plain_rows[:1], [plain], 1, auto_quote_roles=policy))


def _capture_run_info(test, run):
    """Run `run` and return the settings each run-info record carried."""
    infos, real = [], review_startup.record_run_info

    def capture(task, resume, **kwargs):
        infos.append(kwargs.get("settings") or {})
        return real(task, resume, **kwargs)
    with patch.object(review_startup, "record_run_info", side_effect=capture):
        run()
    test.assertTrue(infos)
    return infos


SOURCE_E2E = ('MIRA looked at the door.\n\n[Hello?]\n\nNothing moved.\n\n'
              '"Who is there?" asked MIRA.\n\n【Level up】\n\n"Gone," said DANA.')


OMITTED_ENDS = (
    "<ul>\n\n<li>\n\nOne\n\n<li>\n\nTwo\n\n</ul>",
    "<table>\n\n<tr>\n\n<td>\n\nA\n\n<td>\n\nB\n\n</table>",
    "<select>\n\n<option>\n\nRed\n\n<option>\n\nBlue\n\n</select>",
    "<div>\n\nIntro.\n\n<p>\n\nBody.\n\n</div>",
)


DISTANT_PAIRS = (
    ("b", "<menu>", "<dialog open>"),
    ("s", "<main>", "<header>"),
    ("div", "<Tr>", "<Td>"),
    ("b", "<Li>", "<Option>"),
)


def _get_window_source(tag, first, second):
    return (f"Mara typed:\n\n<{tag}>\n\nLater that day the window opened.\n\n{first}\n\n"
            f"Mara frowned.\n\n{second}\n\nMara left.\n\n</{tag}>\n\n“Gone,” said Mara.")


def _get_window_reply(source, first, second):
    return [{"type": "SPOKEN" if line in (first, second) else "NARRATOR", "text": line}
            for line in source.split("\n\n")[:-1]] + support.get_marks_rows(source.split("\n\n")[-1])


class RecoveryTests(unittest.TestCase):
    """Admission, a failed Step 1, Skip or paste, then Retry, on the real routes."""

    ROLES = {"square": "speech", "lenticular": "system"}

    def _failed(self, source=None):
        harness = _Harness({}, config=_config(force_segment_llm=True), source_text=source or SOURCE_E2E)
        self.addCleanup(harness.close)
        state = json.loads((harness.root / "state.json").read_text())
        atomic_json_write({**state, br.BRACKET_ROLES_KEY: self.ROLES}, harness.root / "state.json")
        command, _, _, receipt = harness.admit()
        roles = br.get_bracket_roles(self.ROLES)
        self.assertEqual(json.dumps(roles, sort_keys=True), command[command.index("--bracket-roles") + 1])
        self.assertEqual(roles, receipt["options"]["bracket_roles"])
        self.assertEqual(roles, receipt["spec"]["params"]["bracket_roles"])
        infos = _capture_run_info(self, lambda: self.assertNotEqual(0, harness.worker(
            command, _factory(_payloads(), fail=("segment",)), policy="fail")))
        self.assertEqual(roles, harness.worker_observed["params"].bracket_roles)
        self.assertEqual(roles, infos[-1]["bracket_roles"])
        return harness, receipt

    def test_paste_restores_the_hint_with_the_admitted_angle_choice(self):
        source = 'MIRA waited.\n\n<input disabled>\n\n<audio muted>\n\n“Gone,” said DANA.'
        self.ROLES = {"angle": "system"}
        harness, _ = self._failed(source)
        failed = self._checkpoint(harness)
        self.assertEqual([3, 5], failed["failed"].get("html_hints"))
        self.assertIn("HTML markup is NARRATOR", ruijerd_script_recovery_admission.build_recovery_detail(failed)["prompt"]["system"])
        self._change_book_choice(harness, {"angle": "speech"})
        paste = [{"type": "NARRATOR", "text": "MIRA waited."},
                 {"type": "SPOKEN", "text": "<input disabled>"},
                 {"type": "NARRATOR", "text": "<audio muted>"},
                 {"type": "SPOKEN", "text": "Gone,"}, {"type": "NARRATOR", "text": "said DANA."}]
        with self._client() as client:
            response = client.post("/api/generate_script/inject", json={"chunk": 1, "entries": paste})
            self.assertEqual(200, response.status_code, response.text)
            rows = self._checkpoint(harness)["segmented"]
            self.assertEqual("system", rows[1]["bracket_role"])
            self.assertEqual("html", rows[2]["html_choice"]["model"])
            self._change_book_choice(harness, self.ROLES)
            response = client.post("/api/generate_script", json={})
            self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads())))
        self.assertEqual("SYSTEM", _row(harness.rows(), "<input disabled>")["speaker"])
        for tag in ("<input disabled>", "<audio muted>"):
            self.assertEqual("paste", _row(harness.rows(), tag)["html_choice"].get("origin"))
        self.assertEqual("html", _row(harness.rows(), "<audio muted>")["html_choice"]["model"])

    def test_omitted_end_tags_stay_narrated_on_paste_and_skip(self):
        self.ROLES = {"angle": "speech"}
        for fragment in OMITTED_ENDS:
            source = f'MIRA read the page source:\n\n{fragment}\n\n“Gone,” said DANA.'
            for action in ("inject", "skip"):
                with self.subTest(fragment=fragment, action=action):
                    harness, _ = self._failed(source)
                    body = {"chunk": 1}
                    if action == "inject":
                        body["entries"] = support.get_marks_rows(source)
                    with self._client() as client:
                        response = client.post("/api/generate_script/" + action, json=body)
                    self.assertEqual(200, response.status_code, response.text)
                    rows = self._checkpoint(harness)["segmented"]
                    self.assertEqual(support.get_marks_rows(source), rows)
                    self.doCleanups()

    def test_distant_closer_leaves_story_windows_voiced_on_paste_and_skip(self):
        self.ROLES = {"angle": "speech"}
        for tag, first, second in DISTANT_PAIRS:
            source = _get_window_source(tag, first, second)
            for action in ("inject", "skip"):
                with self.subTest(tag=tag, action=action):
                    harness, _ = self._failed(source)
                    body = {"chunk": 1}
                    if action == "inject":
                        body["entries"] = _get_window_reply(source, first, second)
                    with self._client() as client:
                        response = client.post("/api/generate_script/" + action, json=body)
                    self.assertEqual(200, response.status_code, response.text)
                    rows = self._checkpoint(harness)["segmented"]
                    self.assertEqual([first, second, "Gone,"], [r["text"] for r in rows if r["type"] == "SPOKEN"])
                    for message in (first, second):
                        self.assertEqual("speech", _row(rows, message)["bracket_role"])
                    self.assertFalse(any("html_choice" in r for r in rows))
                    self.doCleanups()

    def test_skip_keeps_attribute_quotes_and_records_the_marks(self):
        self.ROLES = {"angle": "speech"}
        source = '<a title="One">\n\nWait.\n\n</a>\n\nLater.\n\n<input disabled>\n\n<audio muted>'
        harness, _ = self._failed(source)
        with self._client() as client:
            response = client.post("/api/generate_script/skip", json={"chunk": 1})
        self.assertEqual(200, response.status_code, response.text)
        rows = self._checkpoint(harness)["segmented"]
        self.assertEqual(source, "\n\n".join(row["text"] for row in rows))
        self.assertEqual({"NARRATOR"}, {row["type"] for row in rows})
        for tag in ("<input disabled>", "<audio muted>"):
            self.assertEqual({"model": "html", "origin": "marks", "role": "speech"},
                             _row(rows, tag)["html_choice"])

    def test_a_default_run_records_no_choice(self):
        harness = _Harness({}, config=_config(force_segment_llm=True), source_text=SOURCE_E2E)
        self.addCleanup(harness.close)
        command, _, _, receipt = harness.admit()
        self.assertNotIn("--bracket-roles", command)
        self.assertNotIn("bracket_roles", receipt["options"])
        self.assertNotIn("bracket_roles", receipt["spec"]["params"])
        self.assertNotIn("bracket_roles", receipt["spec"]["settings"])
        infos = _capture_run_info(self, lambda: self.assertEqual(0, harness.worker(command, _factory(_payloads()))))
        self.assertNotIn("bracket_roles", infos[-1])
        self.assertFalse(any("bracket_role" in row for row in harness.rows()))

    def _client(self):
        app = FastAPI()
        app.include_router(script.router)
        return TestClient(app)

    def _checkpoint(self, harness):
        return json.loads(Path(tp.three_pass_checkpoint_path(str(harness.script_path))).read_text())

    def _finish(self, harness):
        # Plain Generate resumes only with the original book settings.
        self._change_book_choice(harness, self.ROLES)
        with self._client() as client:
            response = client.post("/api/generate_script", json={})
        self.assertEqual(200, response.status_code, response.text)
        command = harness.scheduled[-1][4]
        self.assertIn("--bracket-roles", command)
        self.assertEqual(0, harness.worker(command, _factory(_payloads())))
        rows = harness.rows()
        self.assertEqual(("speech", "MIRA"), (_row(rows, "[Hello?]")["bracket_role"],
                                              _row(rows, "[Hello?]")["speaker"]))
        self.assertEqual(("system", "SYSTEM"), (_row(rows, "【Level up】")["bracket_role"],
                                                _row(rows, "【Level up】")["speaker"]))

    def _change_book_choice(self, harness, roles):
        path = harness.root / "state.json"
        state = json.loads(path.read_text())
        atomic_json_write({**state, br.BRACKET_ROLES_KEY: roles}, path)

    def test_skip_carries_the_choice(self):
        harness, _ = self._failed()
        self._change_book_choice(harness, {"square": "system"})
        with self._client() as client:
            response = client.post("/api/generate_script/skip", json={"chunk": 1})
        self.assertEqual(200, response.status_code, response.text)
        checkpoint = self._checkpoint(harness)
        validate_three_pass_checkpoint(checkpoint, 1)
        rows = checkpoint["segmented"]
        self.assertEqual("speech", _row(rows, "[Hello?]")["bracket_role"])
        self.assertEqual("system", _row(rows, "【Level up】")["bracket_role"])
        self._finish(harness)

    def test_a_pasted_reply_that_voices_the_paragraph_is_accepted(self):
        harness, _ = self._failed()
        self._change_book_choice(harness, {"square": "system"})
        paste = [{"type": "NARRATOR", "text": "MIRA looked at the door."},
                 {"type": "SPOKEN", "text": "[Hello?]"},
                 {"type": "NARRATOR", "text": "Nothing moved."},
                 {"type": "SPOKEN", "text": "Who is there?"},
                 {"type": "NARRATOR", "text": "asked MIRA.\n\n【Level up】"},
                 {"type": "SPOKEN", "text": "Gone,"},
                 {"type": "NARRATOR", "text": "said DANA."}]
        with self._client() as client:
            response = client.post("/api/generate_script/inject", json={"chunk": 1, "entries": paste})
        self.assertEqual(200, response.status_code, response.text)
        rows = self._checkpoint(harness)["segmented"]
        self.assertEqual(("SPOKEN", "speech"), (_row(rows, "[Hello?]")["type"], _row(rows, "[Hello?]")["bracket_role"]))
        self.assertEqual("system", _row(rows, "【Level up】")["bracket_role"])
        self._finish(harness)

    def test_a_damaged_choice_refuses_admission(self):
        harness = _Harness({}, config=_config(), source_text=SOURCE_E2E)
        self.addCleanup(harness.close)
        state = json.loads((harness.root / "state.json").read_text())
        atomic_json_write({**state, br.BRACKET_ROLES_KEY: {"square": "loud"}}, harness.root / "state.json")
        with self.assertRaises(script.HTTPException) as refused:
            harness.admit()
        self.assertEqual(400, refused.exception.status_code)
        self.assertEqual([], harness.scheduled)

    def test_a_run_without_a_receipt_reads_the_flag(self):
        # Batch children and older admissions have no run-spec receipt; for
        # them the command-line value is the run's choice.
        harness = _Harness({}, config=_config(force_segment_llm=True), source_text=SOURCE_E2E)
        self.addCleanup(harness.close)
        command = harness.admit_legacy() + ["--bracket-roles", json.dumps(self.ROLES)]
        self.assertEqual(0, harness.worker(command, _factory(_payloads())))
        self.assertEqual(br.get_bracket_roles(self.ROLES), harness.worker_observed["params"].bracket_roles)
        self.assertEqual("SYSTEM", _row(harness.rows(), "【Level up】")["speaker"])

    def test_retry_refuses_damaged_stored_roles_and_preserves_the_checkpoint(self):
        harness, _ = self._failed()
        path = harness.root / "state.json"
        state = json.loads(path.read_text())
        state["script_generation_options"]["bracket_roles"] = {"square": "loud"}
        atomic_json_write(state, path)
        before = harness.snapshot()
        scheduled = len(harness.scheduled)
        with self._client() as client, patch_family(SCRIPT_ROUTER_FAMILY, "record_recovery_refusal") as refusal:
            response = client.post("/api/generate_script/retry", json={})
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual(("identity", "options.bracket_roles"), refusal.call_args.args[:2])
        self.assertEqual(scheduled, len(harness.scheduled))
        self.assertEqual(before, harness.snapshot())

    def test_retry_keeps_the_run_value_after_the_book_choice_changes(self):
        harness, _ = self._failed()
        self._change_book_choice(harness, {"square": "system"})
        with self._client() as client:
            response = client.post("/api/generate_script/retry", json={})
        self.assertEqual(200, response.status_code, response.text)
        command = harness.scheduled[-1][4]
        self.assertEqual(json.dumps(br.get_bracket_roles(self.ROLES), sort_keys=True),
                         command[command.index("--bracket-roles") + 1])


class StorageApiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "state.json").write_text(json.dumps({"active_book_id": "book"}))
        active = patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(self.root))
        active.__enter__()
        self.addCleanup(active.__exit__, None, None, None)
        app = FastAPI()
        app.include_router(script.router)
        self.client = TestClient(app)

    def test_read_save_and_clear(self):
        view = self.client.get("/api/generate_script/bracket_roles").json()
        self.assertEqual(dict.fromkeys(br.BRACKET_SHAPES, "narration"), view["bracket_roles"])
        self.assertEqual((list(br.BRACKET_SHAPES), list(br.BRACKET_ROLES)), (view["shapes"], view["roles"]))
        saved = self.client.post("/api/generate_script/bracket_roles", json={
            "bracket_roles": {"square": "speech", "lenticular": "system"},
            "expected_book_token": view["book_token"]})
        self.assertEqual(200, saved.status_code, saved.text)
        expected = br.get_bracket_roles({"square": "speech", "lenticular": "system"})
        self.assertEqual(expected, saved.json()["bracket_roles"])
        self.assertEqual({"active_book_id": "book", br.BRACKET_ROLES_KEY: expected},
                         json.loads((self.root / "state.json").read_text()))
        self.assertEqual(expected, self.client.get("/api/generate_script/bracket_roles").json()["bracket_roles"])
        cleared = self.client.post("/api/generate_script/bracket_roles", json={
            "bracket_roles": {}, "expected_book_token": view["book_token"]})
        self.assertEqual(200, cleared.status_code, cleared.text)
        self.assertEqual({"active_book_id": "book"}, json.loads((self.root / "state.json").read_text()))

    def test_book_faults_use_the_retry_route_details(self):
        url = "/api/generate_script/bracket_roles"
        payload = {"bracket_roles": {}, "expected_book_token": self.client.get(url).json()["book_token"]}
        for error, status, detail in ((TimeoutError, 409, books.BOOK_STATE_BUSY_DETAIL),
                                      (books.BookTransactionError, 500, books.BookTransactionError.DETAIL)):
            for method in ("GET", "POST"):
                with self.subTest(error=error, method=method), patch_family(
                        SCRIPT_ROUTER_FAMILY, "ensure_book_state", side_effect=error("private path")):
                    response = self.client.request(method, url, json=payload if method == "POST" else None)
                    self.assertEqual((status, detail), (response.status_code, response.json()["detail"]))

    def test_no_selection_cannot_save_a_choice(self):
        url = "/api/generate_script/bracket_roles"
        path = self.root / "state.json"
        path.unlink()
        for previous in (None, b'{"other": true}'):
            with self.subTest(previous=previous):
                if previous:
                    path.write_bytes(previous)
                token = self.client.get(url).json()["book_token"]
                response = self.client.post(url, json={"bracket_roles": {"square": "speech"},
                                                       "expected_book_token": token})
                self.assertEqual(400, response.status_code, response.text)
                self.assertEqual("No input file selected", response.json()["detail"])
                self.assertEqual(previous, path.read_bytes() if path.exists() else None)

    def test_refusals_leave_the_state_as_found(self):
        token = self.client.get("/api/generate_script/bracket_roles").json()["book_token"]
        before = (self.root / "state.json").read_bytes()
        for payload, status in (
                ({"bracket_roles": {"square": "speech"}, "expected_book_token": "0" * 64}, 409),
                ({"bracket_roles": {"square": "loud"}, "expected_book_token": token}, 422),
                ({"bracket_roles": {"round": "speech"}, "expected_book_token": token}, 422),
                ({"bracket_roles": {"square": "speech"}}, 422)):
            with self.subTest(payload=payload):
                response = self.client.post("/api/generate_script/bracket_roles", json=payload)
                self.assertEqual(status, response.status_code, response.text)
                self.assertEqual(before, (self.root / "state.json").read_bytes())
        with self.assertRaises(core.AppError) as refused:
            script.save_bracket_roles(script.BracketRolesRequest(
                bracket_roles={"square": "speech"}, expected_book_token="0" * 64))
        self.assertEqual(("safety.generation.bracket_roles_book_changed", 409),
                         (refused.exception.message_key, refused.exception.status_code))
        (self.root / "state.json").write_text(json.dumps({br.BRACKET_ROLES_KEY: {"square": "loud"}}))
        self.assertEqual(409, self.client.get("/api/generate_script/bracket_roles").status_code)

    def test_the_book_preflight_reads_the_choice(self):
        source = self.root / "book.txt"
        source.write_text("A synthetic source.")
        (self.root / "state.json").write_text(json.dumps({
            "input_file_path": str(source), br.BRACKET_ROLES_KEY: {"square": "speech"}}))
        (self.root / "config.json").write_text("{}")
        seen = []

        def build(*args, **kwargs):
            seen.append(kwargs.get("bracket_roles"))
            raise ValueError("stop after the command is built")
        states = copy.deepcopy(core.process_state)
        for value in states.values():
            value["running"] = False
        with contextlib.ExitStack() as stack:
            for owner, name, value in ((core, "process_state", states), (script, "process_state", states),
                                       (core, "_task_claims", {}), (core, "_gpu_leases", {}),
                                       (core, "DATA_DIR", str(self.root)),
                                       (script, "CONFIG_PATH", str(self.root / "config.json"))):
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, value) if owner is script else patch_target(owner, name, value))
            stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_active_book_id", return_value="book"))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "build_generate_script_command", side_effect=build))
            with self.assertRaisesRegex(ValueError, "stop after"):
                script.start_book_preflight(BackgroundTasks(), None)
        self.assertEqual([br.get_bracket_roles({"square": "speech"})], seen)

    def test_a_new_book_starts_at_narration_and_reselection_keeps_it(self):
        published = book_state_tests.InputSelectionDateOrderTests
        roles = br.get_bracket_roles({"square": "speech"})
        for changed in (False, True):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp:
                root, source = published.published_book(published, tmp, date_order=None)
                state = json.loads((root / "state.json").read_text())
                (root / "state.json").write_text(json.dumps({**state, br.BRACKET_ROLES_KEY: roles}))
                if changed:
                    source.write_bytes(b"Different bytes under the same filename.\n")
                book_state_tests.books.apply_book_input_selection(str(root), str(source), "source")
                state = json.loads((root / "state.json").read_text())
                self.assertEqual(None if changed else roles, state.get(br.BRACKET_ROLES_KEY))


class SavedBookTests(unittest.TestCase):
    def test_save_as_and_load_carry_the_choice(self):
        from tests.test_saved_book_publication import SavedBookPublicationTests as saved
        roles = br.get_bracket_roles({"double_angle": "system"})
        fixture = saved.fixture(saved)
        with fixture as (root, api), contextlib.ExitStack() as stack, TestClient(api) as client:
            for key in ("AUDIOBOOK_PATH", "M4B_PATH", "CHUNKS_PATH"):
                stack.enter_context(patch.object(scripts_library, key, str(
                    root / Path(getattr(scripts_library, key)).name)))
            (root / "state.json").write_text(json.dumps({"active_book_id": "new-book",
                                                         br.BRACKET_ROLES_KEY: roles}))
            self.assertEqual(200, client.post("/api/scripts/save", json={"name": "book"}).status_code)
            self.assertEqual({"book_id": "new-book", br.BRACKET_ROLES_KEY: roles},
                             json.loads((root / "scripts" / "book.meta.json").read_text()))
            (root / "state.json").write_text(json.dumps({"active_book_id": "other",
                                                         br.BRACKET_ROLES_KEY: br.get_bracket_roles(ALL_SPEECH)}))
            loaded = client.post("/api/scripts/load", json={"name": "book"})
            self.assertEqual(200, loaded.status_code, loaded.text)
            self.assertEqual(roles, json.loads((root / "state.json").read_text())[br.BRACKET_ROLES_KEY])
            (root / "scripts" / "book.meta.json").write_text('{"book_id":"new-book"}')
            self.assertEqual(200, client.post("/api/scripts/load", json={"name": "book"}).status_code)
            self.assertNotIn(br.BRACKET_ROLES_KEY, json.loads((root / "state.json").read_text()))
            (root / "scripts" / "book.meta.json").write_text(json.dumps(
                {"book_id": "new-book", br.BRACKET_ROLES_KEY: {"square": "loud"}}))
            before = (root / "state.json").read_bytes()
            self.assertEqual(409, client.post("/api/scripts/load", json={"name": "book"}).status_code)
            self.assertEqual(before, (root / "state.json").read_bytes())


class BatchTests(unittest.TestCase):
    def test_each_book_runs_with_its_own_choice(self):
        tasks = [script.BatchScriptTask(filename="book-1.txt",
                                        bracket_roles={"square": "speech"}),
                 script.BatchScriptTask(filename="book-2.txt",
                                        bracket_roles={"lenticular": "system"}),
                 script.BatchScriptTask(filename="book-3.txt")]
        self.assertEqual("speech", tasks[0].model_dump()["bracket_roles"]["square"])
        self.assertNotIn("bracket_roles", tasks[2].model_dump())
        commands = []

        def stream(command, *args, **kwargs):
            commands.append(command)
            if "--output" in command:
                Path(command[command.index("--output") + 1]).write_text('[{"text":"generated"}]')
            return 0, []

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            for task in tasks:
                (root / task.filename).write_text("A short source story.")
            (root / "api-logs").mkdir()
            states = copy.deepcopy(core.process_state)
            for value in states.values():
                value["running"] = False
            for owner, name, value in (
                    (core, "process_state", states), (script, "process_state", states),
                    (core, "_task_claims", {}), (core, "_gpu_leases", {}),
                    (script, "UPLOADS_DIR", str(root)), (script, "SCRIPTS_DIR", str(root)),
                    (core, "DATA_DIR", str(data)),
                    (script, "DATA_DIR", str(data)), (scripts_library, "DATA_DIR", str(data)),
                    (core, "RUN_HISTORY_DIR", str(root / "run_history")),
                    (core, "API_LOG_DIR", str(root / "api-logs"))):
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, value) if owner is script else patch_target(owner, name, value))
            stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={}))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "_get_batch_script_workers", return_value=(1, 100, 4096)))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "ensure_ideal_settings",
                                             return_value=(True, {}, "CPU test provider")))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", side_effect=stream))
            background = BackgroundTasks()
            try:
                response = asyncio.run(script.generate_script_batch_start(
                    script.BatchScriptRequest(tasks=tasks), background))
                self.assertEqual("started", response["status"])
                asyncio.run(background())
            finally:
                core.release_pending_task_claims()
        chosen = {Path(command[command.index("--input") + 1]).name if "--input" in command
                  else next(part for part in command if part.endswith(".txt")).rsplit("/", 1)[-1]:
                  (json.loads(command[command.index("--bracket-roles") + 1])
                   if "--bracket-roles" in command else None) for command in commands}
        self.assertEqual({"book-1.txt": br.get_bracket_roles({"square": "speech"}),
                          "book-2.txt": br.get_bracket_roles({"lenticular": "system"}),
                          "book-3.txt": None}, chosen)

    def test_each_book_runs_with_its_own_choice_ignores_real_task_lock(self):
        from task_ownership import acquire_task_lease

        def stat_key(path):
            try:
                st = path.stat()
            except FileNotFoundError:
                return None
            return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

        with tempfile.TemporaryDirectory() as shared_tmp:
            shared_lock = Path(shared_tmp) / ".task_ownership" / "task-batch_script.lock"
            with patch.object(core, "DATA_DIR", shared_tmp), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", shared_tmp), \
                    patch.object(scripts_library, "DATA_DIR", shared_tmp):
                self.assertEqual(os.path.realpath(shared_tmp), os.path.realpath(core.DATA_DIR))
                with acquire_task_lease(core.DATA_DIR, "batch_script", ["batch_script"]):
                    self.assertTrue(shared_lock.exists())
                    before_lock = stat_key(shared_lock)
                    self.assertIsNotNone(before_lock)
                    self.test_each_book_runs_with_its_own_choice()
                    self.assertEqual(before_lock, stat_key(shared_lock))

    def test_two_copies_run_at_once_without_task_lock_collision(self):
        app_dir = str(Path(__file__).resolve().parents[1])
        child_code = """
import contextlib
import os
from pathlib import Path
import sys
import time
import unittest
from tests import test_bracket_roles as module

rendezvous = Path(os.environ['RENDEZVOUS_DIR'])
slot = int(os.environ['COPY_SLOT'])
arrived = rendezvous / f'arrived-{slot}'
peer_arrived = rendezvous / f'arrived-{1 - slot}'
failed = rendezvous / f'failed-{slot}'
peer_failed = rendezvous / f'failed-{1 - slot}'
original_ensure = module.script.ensure_saved_book_state
entered = False

@contextlib.contextmanager
def barrier_ensure(data_dir, scripts_dir):
    global entered
    if not entered:
        entered = True
        arrived.touch()
        deadline = time.monotonic() + 20.0
        while not peer_arrived.exists():
            if peer_failed.exists():
                raise AssertionError(f'peer {1 - slot} failed before overlapping')
            if time.monotonic() >= deadline:
                raise AssertionError('copies did not overlap while holding task lease')
            time.sleep(0.02)
    with original_ensure(data_dir, scripts_dir) as value:
        yield value

suite = unittest.defaultTestLoader.loadTestsFromName(
    'tests.test_bracket_roles.BatchTests.test_each_book_runs_with_its_own_choice'
)
try:
    with module.patch_family(module.SCRIPT_ROUTER_FAMILY, 'ensure_saved_book_state', barrier_ensure):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
except BaseException:
    failed.touch()
    raise
if not result.wasSuccessful():
    failed.touch()
    sys.exit(1)
"""
        with tempfile.TemporaryDirectory() as shared_tmp, \
                tempfile.TemporaryDirectory() as rendezvous_tmp:
            rendezvous = Path(rendezvous_tmp)
            command = [sys.executable, "-c", child_code]
            procs = [
                subprocess.Popen(
                    command, cwd=app_dir,
                    env=dict(os.environ, ALEXANDRIA_DATA_DIR=shared_tmp,
                             RENDEZVOUS_DIR=rendezvous_tmp, COPY_SLOT=str(slot)),
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for slot in range(2)
            ]
            try:
                outputs = [proc.communicate(timeout=HANG_SECONDS) for proc in procs]
            finally:
                for proc in procs:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=10)
                    for stream in (proc.stdout, proc.stderr):
                        if stream is not None and not stream.closed:
                            stream.close()
            failures = [
                f"copy {slot} rc={proc.returncode}:\n{out}{err}"
                for slot, (proc, (out, err)) in enumerate(zip(procs, outputs, strict=True))
                if proc.returncode != 0
            ]
            self.assertEqual([], failures, "\n---\n".join(failures))
            self.assertTrue((rendezvous / "arrived-0").exists())
            self.assertTrue((rendezvous / "arrived-1").exists())
            self.assertFalse((rendezvous / "failed-0").exists())
            self.assertFalse((rendezvous / "failed-1").exists())


class BatchOutputTests(unittest.TestCase):
    """A batch book reloads with the choice it ran with (#2987)."""
    SCRIPT = [{"speaker": "NARRATOR", "text": "[Hello?]", "instruct": "Read."}]
    OLD = [{"speaker": "Old", "text": "Old book.", "instruct": "Read."}]

    @contextlib.contextmanager
    def fixture(self, failing=(), cancelling=()):
        from tests.test_batch_replace_metadata import config, run_worker
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            scripts, uploads = root / "scripts", root / "uploads"
            scripts.mkdir()
            uploads.mkdir()
            (root / "api-logs").mkdir()
            (root / "state.json").write_text('{"active_book_id": "start"}')
            states = copy.deepcopy(core.process_state)
            for value in states.values():
                value["running"] = False
            paths = {"DATA_DIR": root, "SCRIPTS_DIR": scripts, "UPLOADS_DIR": uploads,
                     "SCRIPT_PATH": root / "annotated_script.json",
                     "VOICE_CONFIG_PATH": root / "voice_config.json"}
            for owner in (core, *SCRIPT_ROUTER_FAMILY, scripts_library):
                for name, value in paths.items():
                    if hasattr(owner, name):
                        stack.enter_context(patch_target(owner, name, str(value)))
            for key in ("AUDIOBOOK_PATH", "M4B_PATH", "CHUNKS_PATH"):
                stack.enter_context(patch.object(scripts_library, key, str(
                    root / Path(getattr(scripts_library, key)).name)))
            for owner, name, value in (
                    (core, "process_state", states), (script, "process_state", states),
                    (scripts_library, "process_state", states),
                    (core, "_task_claims", {}), (core, "_gpu_leases", {}),
                    (core, "RUN_HISTORY_DIR", str(root / "run_history")),
                    (core, "API_LOG_DIR", str(root / "api-logs"))):
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, value) if owner is script else patch_target(owner, name, value))

            def stream(command, *args, **kwargs):
                if any(name in " ".join(command) for name in failing):
                    return 1, []
                if "--batch-backup-output" in command:
                    run_worker(root, command, self.SCRIPT)
                else:
                    Path(command[command.index("--output") + 1]).write_text(json.dumps(self.SCRIPT))
                if any(name in " ".join(command) for name in cancelling):
                    states["batch_script"]["cancel"] = True
                return 0, []

            stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value=config()))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "_get_batch_script_workers", return_value=(1, 100, 4096)))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "ensure_ideal_settings",
                                             return_value=(True, {}, "CPU test provider")))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", side_effect=stream))
            api = FastAPI()
            api.include_router(script.router)
            api.include_router(scripts_library.router)
            try:
                with TestClient(api) as client:
                    yield root, client, states
            finally:
                core.release_pending_task_claims()

    def saved(self, root, name, meta):
        (root / "scripts" / f"{name}.json").write_text(json.dumps(self.OLD))
        if meta is not None:
            (root / "scripts" / f"{name}.meta.json").write_text(
                meta if isinstance(meta, str) else json.dumps(meta))

    def family(self, root, name):
        return {path.name: path.read_bytes() for path in (root / "scripts").glob(f"{name}.*")
                if path.suffix != ".lock"}

    def run_batch(self, client, root, tasks):
        for task in tasks:
            (root / "uploads" / task["filename"]).write_text("He waited.\n\n[Hello?]\n\nNothing moved.")
        response = client.post("/api/generate_script/batch/start",
                               json={"tasks": tasks, "collision_policy": "replace"})
        self.assertEqual(200, response.status_code, response.text)

    def view(self, client, name):
        loaded = client.post("/api/scripts/load", json={"name": name})
        self.assertEqual(200, loaded.status_code, loaded.text)
        return client.get("/api/generate_script/bracket_roles").json()

    def test_each_reloaded_book_returns_the_choice_it_ran_with(self):
        narration = dict.fromkeys(br.BRACKET_SHAPES, "narration")
        with self.fixture(failing=("fails.txt",)) as (root, client, states):
            self.saved(root, "replaced", {"book_id": "old", br.BRACKET_ROLES_KEY: {"angle": "system"},
                                          br.MODEL_SYSTEM_KEY: True})
            self.saved(root, "cleared", {"book_id": "kept", br.BRACKET_ROLES_KEY: {"square": "speech"}})
            failed_meta = {"book_id": "old-failed", br.BRACKET_ROLES_KEY: {"double_angle": "speech"}}
            self.saved(root, "fails", failed_meta)
            before = self.family(root, "fails")
            self.run_batch(client, root, [
                {"filename": "replaced.txt", "bracket_roles": {"square": "speech"}},
                {"filename": "fresh.txt", "bracket_roles": {"lenticular": "system"}, "model_system": True},
                {"filename": "cleared.txt"},
                {"filename": "fails.txt", "bracket_roles": {"square": "system"}},
                {"filename": "plain.txt"}])
            self.assertEqual(["done", "done", "done", "failed", "done"],
                             [task["status"] for task in states["batch_script"]["tasks"]])
            meta = {path.name: json.loads(path.read_text()) for path in (root / "scripts").glob("*.meta.json")}
            self.assertEqual({"strip_front_matter": True, br.BRACKET_ROLES_KEY: br.get_bracket_roles({"square": "speech"})},
                             meta["replaced.meta.json"])
            self.assertEqual({"strip_front_matter": True}, meta["cleared.meta.json"])
            self.assertNotIn("plain.meta.json", meta)
            self.assertEqual(before, self.family(root, "fails"))
            expected = {"replaced": ({**narration, "square": "speech"}, False),
                        "fresh": ({**narration, "lenticular": "system"}, True),
                        "cleared": (narration, False),
                        "fails": ({**narration, "double_angle": "speech"}, False),
                        "plain": (narration, False)}
            for name, (roles, model_system) in expected.items():
                with self.subTest(book=name):
                    view = self.view(client, name)
                    self.assertEqual(roles, view["bracket_roles"])
                    if name in ("replaced", "cleared"):
                        self.assertEqual(name, json.loads((root / "state.json").read_bytes())["active_book_id"])
                    self.assertEqual(model_system, view.get(br.MODEL_SYSTEM_KEY, False))

    def test_a_book_published_as_cancel_arrives_keeps_its_choice(self):
        with self.fixture(cancelling=("late.txt",)) as (root, client, states):
            self.run_batch(client, root, [{"filename": "late.txt", "bracket_roles": {"angle": "speech"}}])
            self.assertEqual(["cancelled"], [task["status"] for task in states["batch_script"]["tasks"]])
            states["batch_script"]["cancel"] = False
            self.assertEqual({**dict.fromkeys(br.BRACKET_SHAPES, "narration"), "angle": "speech"},
                             self.view(client, "late")["bracket_roles"])

    def test_damaged_metadata_is_left_as_found_and_reported(self):
        with self.fixture() as (root, client, states):
            self.saved(root, "damaged", "not json")
            self.saved(root, "listed", '["not", "an", "object"]')
            self.saved(root, "folder", None)
            (root / "scripts" / "folder.meta.json").mkdir()
            self.saved(root, "nested", "[" * 100000 + "]" * 100000)
            # Exercise #2987's non-replacement path with orphan companions.
            for name in ("damaged", "listed", "folder", "nested"):
                (root / "scripts" / f"{name}.json").unlink()
            self.run_batch(client, root, [{"filename": f"{name}.txt", "bracket_roles": {"square": "speech"}}
                                          for name in ("damaged", "listed", "folder", "nested")])
            self.assertEqual(["done"] * 4, [task["status"] for task in states["batch_script"]["tasks"]])
            self.assertEqual("not json", (root / "scripts" / "damaged.meta.json").read_text())
            self.assertEqual('["not", "an", "object"]', (root / "scripts" / "listed.meta.json").read_text())
            self.assertEqual([], list((root / "scripts" / "folder.meta.json").iterdir()))
            logs = "\n".join(states["batch_script"]["logs"])
            self.assertEqual("[" * 100000 + "]" * 100000,
                             (root / "scripts" / "nested.meta.json").read_text())
            for name in ("damaged", "listed", "folder", "nested"):
                self.assertIn(f"'{name}' was saved, but its bracket choice was not recorded", logs)
            self.assertNotIn(str(root), logs)

    def test_save_batch_bracket_choice_locks_metadata_and_refuses_nonatomic_fallback(self):
        from contextlib import contextmanager
        with self.fixture() as (root, _client, _states):
            self.saved(root, "locked", {"book_id": "old"})
            meta_path = str(root / "scripts" / "locked.meta.json")
            events = []
            real_lock = script.file_lock
            real_write = script.atomic_json_write
            real_read_bytes = Path.read_bytes

            @contextmanager
            def spy_lock(path, *args, **kwargs):
                events.append(("lock_enter", str(Path(path).resolve())))
                with real_lock(path, *args, **kwargs):
                    try:
                        yield
                    finally:
                        events.append(("lock_exit", str(Path(path).resolve())))

            def spy_read_bytes(path_self):
                resolved = str(Path(path_self).resolve())
                if resolved == expected_path:
                    events.append(("read", resolved))
                return real_read_bytes(path_self)

            def spy_write(data, path, *args, **kwargs):
                events.append(("write", str(Path(path).resolve()), kwargs.get("allow_nonatomic_fallback")))
                return real_write(data, path, *args, **kwargs)

            expected_path = str(Path(meta_path).resolve())
            with patch_family(SCRIPT_ROUTER_FAMILY, "file_lock", spy_lock), \
                 patch.object(Path, "read_bytes", spy_read_bytes), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "atomic_json_write", spy_write):
                script.save_batch_bracket_choice({"safe_stem": "locked", "bracket_roles": {"square": "speech"}})
            self.assertEqual([
                ("lock_enter", expected_path),
                ("read", expected_path),
                ("write", expected_path, False),
                ("lock_exit", expected_path),
            ], events)
            saved = json.loads(Path(meta_path).read_text())
            self.assertEqual({"book_id": "old", br.BRACKET_ROLES_KEY: br.get_bracket_roles({"square": "speech"})},
                             saved)


class BatchSizingTests(unittest.TestCase):
    def test_sizing_counts_each_book_with_its_own_choice(self):
        source = ("He waited by the door.\n\n[Hello?]\n\nNothing moved.\n\n"
                  "“Stay back,” Mara said.\n\n【Level up】\n\nHe left.")
        settings = script.get_script_sizing_settings(_config())
        sized = {}
        for name, job in (("default", {}), ("speech", {"bracket_roles": br.get_bracket_roles(ALL_SPEECH)})):
            report, identity = script.get_batch_script_sizing(job, source, settings, 32768, None, NO_CAST_YET)
            sized[name] = (identity, sum(request["prompt_tokens"] for request in report["requests"]
                                         if request["stage"] == "attribute"))
        self.assertNotEqual(sized["default"][0], sized["speech"][0])
        self.assertGreater(sized["speech"][1], sized["default"][1])


class VoicesAndSchemaTests(unittest.TestCase):
    def test_the_system_speaker_is_an_ordinary_voice_marked_system(self):
        script_data = [{"speaker": "SYSTEM", "text": "【Level up】", "bracket_role": "system"},
                       {"speaker": "MARA", "text": "Stay back,"},
                       {"speaker": "MARA", "text": "[Hello?]", "bracket_role": "system"},
                       {"speaker": "GOBLIN", "text": "[Hello?]", "bracket_role": "speech"}]
        rows = {row["name"]: row for row in voices.get_voice_rows(script_data, {})}
        self.assertEqual("system", rows["SYSTEM"].get("reserved_role"))
        self.assertNotIn("reserved_role", rows["MARA"])
        self.assertNotIn("reserved_role", rows["GOBLIN"])
        # A character a book happens to call SYSTEM is not the reserved one.
        plain = voices.get_voice_rows([{"speaker": "SYSTEM", "text": "Hi."}], {})
        self.assertNotIn("reserved_role", plain[0])

    def test_the_request_model_matches_the_module(self):
        fields = script.BracketRolesChoice.model_fields
        self.assertEqual(list(br.BRACKET_SHAPES), list(fields))
        for name, field in fields.items():
            self.assertEqual(br.BRACKET_ROLES, typing.get_args(field.annotation))
            self.assertEqual("narration", field.default)


class HtmlContextTests(unittest.TestCase):
    ROLES = {"angle": "system"}
    SOURCE = '<input disabled>\n\n<audio muted>\n\n“Stop,” Mara said.'
    REPLY = [{"type": "SPOKEN", "text": "<input disabled>"},
             {"type": "NARRATOR", "text": "<audio muted>"},
             {"type": "SPOKEN", "text": "Stop,"},
             {"type": "NARRATOR", "text": "Mara said."}]

    def test_lone_tags_are_messages_and_invalid_attributes_never_gain_protection(self):
        for tag in ("<input disabled>", "<INPUT DISABLED>", "<details open>", "<audio muted>",
                    "<menu open>", "<i see you>", "<Max HP=120>", "<p>", "<MENU>"):
            with self.subTest(tag):
                text = f"He stopped.\n\n{tag}\n\nNothing happened."
                self.assertEqual(["system"], [p[3] for p in _paragraphs(text, self.ROLES)])
        for tag in ("<input selected>", "<menu open>", "<Max HP=120>"):
            text = f"<form>\n\n{tag}\n\n</form>"
            self.assertEqual([tag], [text[p[0]:p[1]] for p in _paragraphs(text, self.ROLES)])
        self.assertEqual([], _paragraphs("<form>\n\n<input required required>\n\n</form>", self.ROLES))
        self.assertFalse(_paragraphs('“Wait.\n\n<input disabled>\n\nLeave,” Mara said.', self.ROLES))

    def test_omitted_end_tags_keep_every_tag_with_the_narrator(self):
        for fragment in OMITTED_ENDS:
            source = f'Mara read the page source:\n\n{fragment}\n\n“Gone,” said Mara.'
            for mode in ("auto", "quotes", "llm"):
                with self.subTest(fragment=fragment, mode=mode):
                    rows, _ = support.run_book(mode, source, support.get_marks_rows(source),
                                               bracket_roles={"angle": "speech"})
                    self.assertEqual(["Gone,"], [r["text"] for r in rows if r["speaker"] != "NARRATOR"])
                    self.assertEqual("MARA", _row(rows, "Gone,")["speaker"])
                    self.assertEqual(source.split("“")[0].strip(), rows[0]["text"])
                    self.assertFalse(any("html_choice" in r for r in rows))

    def test_distant_closer_keeps_unrelated_windows_in_the_story(self):
        for tag, first, second in DISTANT_PAIRS:
            source = _get_window_source(tag, first, second)
            for mode in ("auto", "quotes", "llm"):
                with self.subTest(tag=tag, mode=mode):
                    rows, _ = support.run_book(mode, source, _get_window_reply(source, first, second),
                                               bracket_roles={"angle": "speech"})
                    self.assertEqual([first, second, "Gone,"], [r["text"] for r in rows if r["speaker"] == "MARA"])
                    self.assertFalse(any("html_choice" in r for r in rows))
                    narration = " ".join(r["text"] for r in rows if r["speaker"] == "NARRATOR")
                    self.assertIn(f"<{tag}>", narration)
                    self.assertIn(f"</{tag}>", narration)

    def test_implicit_ends_need_a_fitting_parent(self):
        from bracket_html import get_html_lines
        for child in ("<Li>", "<Option>", "<Td>", "<Th>", "<Tr>", "<Dt>", "<Dd>", "<Html>", "<Head>", "<Body>"):
            with self.subTest(child=child):
                lines = ["<div>", "Page one.", child, "Page two.", "</div>"]
                self.assertEqual(["markup", "story", "markup"], [line[0] for line in get_html_lines(lines) if line])
                lines = ["<b>", "Page one.", child, "Page two.", "</b>", "Later.", "</" + child[1:]]
                self.assertEqual(["markup"] * 4, [line[0] for line in get_html_lines(lines) if line])
        for lines in (["<dl>", "Text.", "<dt>", "Word.", "<dd>", "Meaning.", "</dl>"],
                      ["<table>", "Text.", "<tr>", "Row.", "<th>", "Title.", "<td>", "Value.", "</table>"],
                      ["<select>", "Text.", "<option>", "Red.", "</select>"],
                      ["<datalist>", "Text.", "<option>", "Red.", "</datalist>"]):
            with self.subTest(lines=lines):
                self.assertEqual(["markup"] * sum(t.startswith("<") for t in lines),
                                 [line[0] for line in get_html_lines(lines) if line])

    def test_a_misnested_list_still_has_its_own_explicit_closer(self):
        from bracket_html import get_html_lines
        lines = ["<div>", "<ul>", "<li>", "A", "</div>", "<li>", "B", "</ul>"]
        self.assertEqual(["markup"] * 6, [line[0] for line in get_html_lines(lines) if line])

    def test_parent_fit_crosses_an_intervening_tag_but_stops_at_the_closer(self):
        from bracket_html import get_html_lines
        chunks = ["<form>", "Intro.", "<div>", "Name:", "<input>", "End.", "</form>", "Later.", "<input>"]
        self.assertEqual(["markup", "story", "markup", "markup", "story"],
                         [line[0] for line in get_html_lines(chunks) if line])

        chunks = ["<form>", "A different chapter.", "<Input>", "<Map>"]
        self.assertEqual(["story", "borderline", "borderline"], [line[0] for line in get_html_lines(chunks) if line])

        # Only the nearer list closes. An unpaired outer list cannot
        # override that fit or make the later item markup.
        chunks = ["<ol>", "Text.", "<ul>", "Text.", "<li/>", "End.", "</ul>", "Later.", "<li/>"]
        self.assertEqual(["story", "markup", "markup", "markup", "story"],
                         [line[0] for line in get_html_lines(chunks) if line])

    def test_html_evidence_and_malformed_attribute_separators(self):
        from bracket_html import get_html_lines
        for lines, expected in (
                (["<form>", "<input>"], ["markup", "markup"]),
                (['<audio src="tone.ogg">'], ["markup"]),
                (['<video src="clip.mp4">'], ["markup"]),
                (["</div>", "<main title=x>"], ["borderline", "borderline"]),
                (["</div>", "</span>"], ["borderline", "borderline"]),
                (["<br>", "Text.", "</br>"], ["story", None, "story"]),
                (["<div/>", "Text.", "</div>"], ["story", None, "story"]),
                (['<p title="x"class="y">', "</p>"], [None, "story"])):
            with self.subTest(lines=lines):
                self.assertEqual(expected, [line.get(0) for line in get_html_lines(lines)])

    def test_standalone_segment_keeps_inherited_speech_depth(self):
        chunk = '<input disabled>\n\nGo,” Mara said.'
        inherited = analyze_outer_quote_regions(chunk, initial_depth=1)
        params = support.get_params("auto", bracket_roles=self.ROLES)
        analysis = tp.get_segment_analysis(chunk, params, inherited)
        self.assertEqual(1, analysis["initial_depth"])
        self.assertEqual({"type": "SPOKEN", "text": "<input disabled>"}, analysis["regions"][0])

    def test_auto_sends_prose_among_tags_to_the_model(self):
        source = "<form>\n\nHello.\n\n</form>"
        analysis = next(iter_chunk_quote_analyses([source], bracket_roles=self.ROLES))
        self.assertEqual((None, None, "no_quote_boundaries"),
                         tp.quote_regions_decision("auto", source, analysis, with_reason=True))

    def test_quotes_uses_marks_for_borderline_lines_without_a_segment_request(self):
        with patch_family(THREE_PASS_FAMILY, "segment_chunk", wraps=tp.segment_chunk) as request:
            rows, _ = support.run_book("quotes", self.SOURCE, self.REPLY, bracket_roles=self.ROLES)
        request.assert_not_called()
        for tag in ("<input disabled>", "<audio muted>"):
            row = _row(rows, tag)
            self.assertEqual("NARRATOR", row["speaker"])
            self.assertEqual({"model": "html", "role": "system", "origin": "marks"}, row["html_choice"])

    def test_bare_tag_names_alone_prompt_for_each_line_and_reach_the_editor(self):
        from project import group_into_chunks
        for left, right in (("<Menu>", "<Map>"), ("<Title>", "<Summary>"), ("<S>", "<B>"),
                            ("<Header>", "<Footer>"), ("<MENU>", "<MAP>"), ("<BR>", "<HR>"),
                            ("<Menu>", "<Dialog open>"), ("<Header>", "<Input disabled>"),
                            ("<Title>", "<Option selected>"), ("<Input>", "<Form>"),
                            ("<Menu>", "<Input type=text>"), ("<Input type=text>", "<Menu>")):
            with self.subTest(left=left, right=right):
                source = f"{left}\n\n{right}\n\n“Stop,” Mara said."
                reply = [dict(self.REPLY[0], text=left), dict(self.REPLY[1], text=right), *self.REPLY[2:]]
                params = support.get_params("auto", bracket_roles=self.ROLES)
                system, _ = tp.get_segment_request_prompts(params, chunk=source)
                self.assertIn("target lines 1, 3", system)
                with patch_family(THREE_PASS_FAMILY, "segment_chunk", wraps=tp.segment_chunk) as request:
                    rows, _ = support.run_book("auto", source, reply, bracket_roles=self.ROLES)
                request.assert_called_once()
                self.assertEqual(["SYSTEM", "NARRATOR"], [r["speaker"] for r in rows[:2]])
                with tempfile.TemporaryDirectory() as root, patch_family(get_editor_family(), "SCRIPT_PATH", Path(root) / "book.json"):
                    atomic_json_write(rows, editor.SCRIPT_PATH)
                    views = editor._get_editor_chunk_views(group_into_chunks(rows), "book")
                for view, reading in zip(views[:2], ("story", "html"), strict=True):
                    self.assertEqual(reading, view["html_choice"]["model"])
                    self.assertEqual("model", view["html_choice"]["origin"])

    def test_bare_names_across_cuts_need_independent_markup_evidence(self):
        from bracket_html import get_html_lines
        for lines, expected in (
                (["<Menu>", "<Input type=text>"], "borderline"),
                (["<Option value=x>", "<Title>"], "borderline"),
                (["<Form>", "<Input type=text>", "<Menu>"], "markup"),
                (["<Menu>", "<Map>", "<Search>"], "borderline"),
                (["<Menu>", "<Map>", "<Dialog open>"], "borderline"),
                (["<Dialog open>", "<Menu>"], "borderline"),
                (["<Input>", "<Form>"], "borderline"),
                (["<Source>", "<Audio>"], "borderline"),
                (["<Form/>", "<Input>"], "borderline"),
                (['<Main title="">', "<Title>"], "markup"),
                (['<Main title=x>', "<Title>"], "markup"),
                (["<form>", "<input>"], "markup"),
                (["<select>", "<option>"], "markup"),
                (["<audio>", "<source>"], "markup"),
                (["<Menu>", "</Menu>"], "markup"),
                (["<!DOCTYPE html>", "<html>"], "markup"),
                (["<!-- note -->", "<b>"], "markup")):
            with self.subTest(lines=lines):
                self.assertEqual([{0: expected}] * len(lines), get_html_lines(lines))

    def test_markup_relationships_survive_admitted_cuts(self):
        chunks = ["<FORM>", "Name:", "<INPUT DISABLED>", "</form>", '<A HREF="x">', "Name", "</a>",
                  "<audio muted>", '<source src="song.ogg">', "</audio>"]
        # Run through the same context iterator the worker and recovery use.
        self.assertFalse(_paragraphs("\n\n".join(chunks), self.ROLES))
        for chunk, analysis in zip(chunks, iter_chunk_quote_analyses(chunks, bracket_roles=self.ROLES), strict=True):
            self.assertFalse(_paragraphs(chunk, self.ROLES, analysis))
            self.assertFalse(analysis.get("html_hints"))
            if "<" in chunk:
                self.assertEqual("markup", analysis["html_lines"][0])
        self.assertFalse(_paragraphs("<form>\n<input disabled>\n</form>", self.ROLES))
        # The trailing bare names have no pair or fitting parent of their own.
        trailing = [*chunks, "<BR>", "<HR>"]
        analyses = list(iter_chunk_quote_analyses(trailing, bracket_roles=self.ROLES))
        self.assertEqual([[1], [1]], [a["html_hints"] for a in analyses[-2:]])

    def test_adaptive_split_preserves_html_lines_and_renumbers_hints(self):
        prose = " ".join(f"Lamp {i} went dark." for i in range(40))
        source = prose + "\n\n<input disabled>\n\n<audio muted>\n\n" + prose
        params = support.get_params("lexical", bracket_roles={"angle": "speech"})
        with patch_family(THREE_PASS_FAMILY, "segment_chunk", return_value=[]) as request:
            self.assertEqual([], tp.segment_chunk_adaptively(None, "stub", source, params))
        whole, left, right = request.call_args_list
        self.assertEqual(source, whole.args[2])
        for call, tag, hints in ((left, "<input disabled>", [3]), (right, "<audio muted>", [1])):
            analysis = call.kwargs["quote_analysis"]
            self.assertEqual({call.args[2].index(tag): "borderline"}, analysis.get("html_lines"))
            self.assertEqual(hints, analysis.get("html_hints"))

    def test_pure_markup_is_local_and_compact_numbers_the_hint_units(self):
        source = "<FORM>\n\n<input disabled>\n\n</FORM>"
        params = support.get_params("auto", bracket_roles=self.ROLES)
        with patch_family(THREE_PASS_FAMILY, "segment_chunk", return_value=[]) as request:
            rows = tp.segment_chunk_adaptively(None, "stub", source, params)
        request.assert_not_called()
        self.assertEqual([{"type": "NARRATOR", "text": source}], rows)
        self.assertFalse(_paragraphs("<p><br></p>", self.ROLES))
        import compact_pass1 as compact
        mixed = "Mara waited.\n\n<input disabled>\n\n<audio muted>"
        with patch_family((badigadi_llm, generate_script), 'call_llm_for_entries', return_value=[]) as request:
            compact.segment_chunk_compact(None, "stub", mixed, params)
        self.assertIn("target lines 2, 3", request.call_args.args[2])
        self.assertIn("N2: <input disabled>", request.call_args.args[3])

        # A single newline still separates two choices. Attribute quotes
        # must survive the rebuild from the compact model's numbered labels.
        stacked = '<input title="Ready">\n<audio muted>'
        with patch_family((badigadi_llm, generate_script), 'call_llm_for_entries', return_value=[]) as request:
            compact.segment_chunk_compact(None, "stub", stacked, params)
        self.assertIn("target lines 1, 2", request.call_args.args[2])
        self.assertIn("N2: <audio muted>", request.call_args.args[3])
        options = request.call_args.kwargs
        labels = [{"n": 1, "type": "SPOKEN"}, {"n": 2, "type": "NARRATOR"}]
        rows = options["transform_entries"](labels)["entries"]
        self.assertEqual([{"type": label["type"], "text": line}
                          for line, label in zip(stacked.splitlines(), labels, strict=True)], rows)
        self.assertTrue(options["validate_entries"](rows)["passed"])

    def test_attributes_do_not_turn_into_dialogue(self):
        for opening, end, speaker in (('<A HREF="x">', 'The gate closed.', 'SYSTEM'),
                                      ('<A HREF="x">', '</a>', 'NARRATOR')):
            source = f'{opening}\n\nWait.\n\n{end}\n\n“Stop,” Mara said.'
            draft = [{"type": "NARRATOR", "text": source.split("“")[0].strip()}, *self.REPLY[2:]]
            with patch_family(THREE_PASS_FAMILY, "segment_chunk", wraps=tp.segment_chunk) as request:
                rows, _ = support.run_book("auto", source, draft, bracket_roles=self.ROLES)
            request.assert_not_called()
            matches = [r for r in rows if opening in r["text"]]
            self.assertEqual([speaker], [r["speaker"] for r in matches])
            self.assertEqual("MARA", _row(rows, "Stop,")["speaker"])

            self.assertFalse(tp.validate_segment_for_params(source, [{"type": "NARRATOR", "text": source}],
                                                            support.get_params("auto", bracket_roles=self.ROLES))["passed"])

    def test_mixed_evidence_reaches_the_model_and_saves_each_pick(self):
        for role, speaker in (("system", "SYSTEM"), ("speech", "MARA")):
            params = support.get_params("auto", bracket_roles={"angle": role})
            system, _ = tp.get_segment_request_prompts(params, chunk=self.SOURCE)
            self.assertIn("HTML markup is NARRATOR", system)
            self.assertIn("lines 1, 3", system)
            settings = {"chunk_size": 6000, "segmentation": "auto"}
            self.assertEqual([self.SOURCE], tp.get_three_pass_planning_entries(self.SOURCE, settings, params)[2])
            rows, _ = support.run_book("auto", self.SOURCE, self.REPLY, bracket_roles=params.bracket_roles)
            for line, model, voice in (("<input disabled>", "story", speaker), ("<audio muted>", "html", "NARRATOR")):
                self.assertEqual({"model": model, "role": role, "origin": "model"},
                                 _row(rows, line).get("html_choice"))
                self.assertEqual(voice, _row(rows, line)["speaker"])
            self.assertEqual(role, _row(rows, "<input disabled>").get("bracket_role"))
            self.assertNotIn("html_choice", _row(rows, "Stop,"))
            self.assertEqual("MARA", _row(rows, "Stop,")["speaker"])
            self.assertFalse(tp.validate_segment_for_params(self.SOURCE, [dict(r, type="NARRATOR")
                                                                         for r in self.REPLY], params)["passed"])

    def test_delivery_replacement_keeps_the_accepted_story_role(self):
        def replace_entry(prior, item, direction):
            return {"text": prior["text"], "speaker": prior["speaker"], "instruct": item["instruct"]}

        with patch_family(THREE_PASS_FAMILY, "get_directed_entry", side_effect=replace_entry) as delivery:
            rows, _ = support.run_book("auto", self.SOURCE, self.REPLY, bracket_roles={"angle": "speech"})
        self.assertTrue(any(call.args[0]["text"] == "<input disabled>" for call in delivery.call_args_list))
        story = _row(rows, "<input disabled>")
        self.assertEqual("speech", story.get("bracket_role"))
        self.assertEqual({"model": "story", "role": "speech", "origin": "model"}, story.get("html_choice"))

    def test_editor_limits_flags_to_valid_single_rows_and_keeps_the_named_speaker(self):
        from project import group_into_chunks
        choice = {"model": "story", "role": "speech", "origin": "paste"}
        rows = [{"text": "First.", "speaker": "MARA", "html_choice": choice},
                {"text": "Second.", "speaker": "MARA"},
                {"text": "<audio muted>", "speaker": "DANA", "html_choice": dict(choice, role="other")},
                {"text": "<input disabled>", "speaker": "MARA", "html_choice": choice},
                {"text": "<Menu>", "speaker": "DANA", "html_choice": dict(choice, origin="other")}]
        chunks = group_into_chunks(rows)
        self.assertEqual("First. Second.", chunks[0]["text"])
        with tempfile.TemporaryDirectory() as root, patch_family(get_editor_family(), "SCRIPT_PATH", Path(root) / "book.json"):
            atomic_json_write(rows, editor.SCRIPT_PATH)
            views = editor._get_editor_chunk_views(chunks, "book")
        self.assertEqual([None, None, dict(choice, speaker="MARA"),
                          {"model": "story", "role": "speech", "speaker": "DANA"}],
                         [v.get("html_choice") for v in views])

    def test_markup_rewritten_as_a_flagged_occurrence_never_borrows_its_reading(self):
        from narration_markup_edit import apply_saved_narration_markup, get_saved_narration_markup_preview
        from project import ProjectManager
        rows = [{"text": "Ready.[[pause:200ms]]", "speaker": "NARRATOR"},
                {"text": "Ready.", "speaker": "SYSTEM", "html_choice": {"model": "story", "role": "system"}}]
        for prior in (None, [0]):
            with self.subTest(prior=prior), tempfile.TemporaryDirectory() as root:
                manager = ProjectManager(root)
                atomic_json_write(rows, manager.script_path)
                with patch_family(get_editor_family(), "SCRIPT_PATH", manager.script_path), patch_family(get_editor_family(), "project_manager", manager):
                    chunks = manager.load_chunks()
                    if prior is not None:
                        chunks[0]["source_entry_indices"] = prior
                        manager.save_chunks(chunks)
                    uid = chunks[0]["uid"]
                    token = books.get_book_operation_token(root)
                    preview = get_saved_narration_markup_preview(manager, 0, token, uid)
                    editor._apply_chunk_edit(apply_saved_narration_markup, manager, 0, token, uid,
                                             preview["binding"], "apply", recover=False)
                    saved = ProjectManager(root).load_chunks()
                    self.assertEqual(saved[1]["text"], saved[0]["text"])
                    self.assertEqual(prior or [], saved[0].get("source_entry_indices"))
                    views = editor._get_editor_chunk_views(saved, token)
                    self.assertNotIn("html_choice", views[0])
                    self.assertEqual("story", views[1].get("html_choice", {}).get("model"))

    def test_markup_changes_only_its_own_duplicate_reading(self):
        from narration_markup_edit import apply_saved_narration_markup, get_saved_narration_markup_preview
        from project import ProjectManager
        rows = [{"text": "<br>[[pause:200ms]]", "speaker": speaker,
                 "html_choice": {"model": model, "role": "system"}}
                for speaker, model in (("NARRATOR", "html"), ("SYSTEM", "story"))]
        with tempfile.TemporaryDirectory() as root:
            manager = ProjectManager(root)
            atomic_json_write(rows, manager.script_path)
            with patch_family(get_editor_family(), "SCRIPT_PATH", manager.script_path), patch_family(get_editor_family(), "project_manager", manager):
                chunks = manager.load_chunks()
                uid = chunks[0]["uid"]
                token = books.get_book_operation_token(root)
                preview = get_saved_narration_markup_preview(manager, 0, token, uid)
                args = (manager, 0, token, uid, preview["binding"], "apply")
                result = editor._apply_chunk_edit(apply_saved_narration_markup, *args, recover=False)
                self.assertEqual("applied", result["status"])
                saved = ProjectManager(root).load_chunks()
                self.assertEqual(preview["spoken_text"], saved[0]["text"])
                views = editor._get_editor_chunk_views(saved, token)
                self.assertNotIn("html_choice", views[0])
                self.assertEqual("story", views[1].get("html_choice", {}).get("model"))
                self.assertEqual("already_applied", apply_saved_narration_markup(*args)["status"])

    def test_unbound_survivor_and_mixed_rows_never_guess_a_reading(self):
        from project import ProjectManager
        rows = [{"text": "<input disabled>", "speaker": speaker,
                 "html_choice": {"model": model, "role": "system"}}
                for speaker, model in (("NARRATOR", "html"), ("SYSTEM", "story"))]
        with tempfile.TemporaryDirectory() as root:
            manager = ProjectManager(root)
            atomic_json_write(rows, manager.script_path)
            with patch_family(get_editor_family(), "SCRIPT_PATH", manager.script_path), patch_family(get_editor_family(), "project_manager", manager):
                first, second = manager.load_chunks()
                self.assertNotIn("source_entry_indices", second)
                self.assertNotIn("html_choice", editor._get_editor_chunk_views([second], "book")[0])
                mixed = [dict(second, source_entry_indices=[1]), first]
                views = editor._get_editor_chunk_views(mixed, "book")
                self.assertEqual("story", views[0]["html_choice"]["model"])
                self.assertNotIn("html_choice", views[1])

    def test_editor_keeps_the_surviving_reading_across_delete_reload_and_undo(self):
        from project import ProjectManager
        rows = [{"text": "<input disabled>", "speaker": speaker,
                 "html_choice": {"model": model, "role": "system"}}
                for speaker, model in (("NARRATOR", "html"), ("SYSTEM", "story"))]
        for removed in (0, 1):
            with self.subTest(removed=removed), tempfile.TemporaryDirectory() as root:
                manager = ProjectManager(root)
                atomic_json_write(rows, manager.script_path)
                with patch_family(get_editor_family(), "SCRIPT_PATH", manager.script_path), patch_family(get_editor_family(), "project_manager", manager):
                    chunks = manager.load_chunks()
                    uid = chunks[removed]["uid"]
                    token = books.get_book_operation_token(root)
                    deleted, _, undo = editor._apply_chunk_edit(
                        editor.apply_chunk_deletion, removed, token, uid, recover=False)
                    saved = ProjectManager(root).load_chunks()
                    self.assertEqual([chunks[1 - removed]["uid"]], [row["uid"] for row in saved])
                    views = editor._get_editor_chunk_views(saved, token)
                    self.assertEqual(rows[1 - removed]["html_choice"]["model"],
                                     views[0].get("html_choice", {}).get("model"))
                    restored = editor._apply_chunk_edit(editor.apply_chunk_restore,
                        editor.ChunkRestoreRequest(chunk=deleted, at_index=removed, undo_token=undo))
                    self.assertEqual(["html", "story"], [row["html_choice"]["model"]
                        for row in editor._get_editor_chunk_views(restored, token)])
                    editor._apply_chunk_edit(editor.apply_chunk_update, removed, {"text": "Edited."}, token, uid)
                    views = editor._get_editor_chunk_views(manager.load_chunks(), token)
                    self.assertNotIn("html_choice", views[removed])
                    self.assertEqual(rows[1 - removed]["html_choice"]["model"],
                                     views[1 - removed]["html_choice"]["model"])

    def test_editor_text_edits_preserve_the_other_uid_without_flagging_a_replacement(self):
        from project import ProjectManager
        rows = [{"text": "<input disabled>", "speaker": speaker,
                 "html_choice": {"model": model, "role": "system"}}
                for speaker, model in (("NARRATOR", "html"), ("SYSTEM", "story"))]
        rows.extend([{"text": "Other.", "speaker": "MARA"}, {"text": "Else.", "speaker": "DANA"},
                     {"text": "<audio muted>", "speaker": "NARRATOR",
                      "html_choice": {"model": "html", "role": "speech"}}])
        with tempfile.TemporaryDirectory() as root:
            manager = ProjectManager(root)
            atomic_json_write(rows, manager.script_path)
            with patch_family(get_editor_family(), "SCRIPT_PATH", manager.script_path), patch_family(get_editor_family(), "project_manager", manager):
                chunks = manager.load_chunks()
                token = books.get_book_operation_token(root)
                def edit(index, text):
                    editor._apply_chunk_edit(editor.apply_chunk_update, index, {"text": text},
                                             token, chunks[index]["uid"])
                    return editor._get_editor_chunk_views(manager.load_chunks(), token)
                changed = edit(0, "Different.")
                self.assertNotIn("html_choice", changed[0])
                self.assertEqual("story", changed[1].get("html_choice", {}).get("model"))
                edit(1, "Changed too.")
                edit(4, "Gone.")
                self.assertNotIn("html_choice", edit(2, chunks[4]["text"])[2])
                edit(2, chunks[0]["text"])
                moved = edit(3, chunks[1]["text"])
                self.assertFalse(any("html_choice" in view for view in moved))

    def test_editor_lists_each_grouped_reading_without_a_whole_row_choice(self):
        from project import group_into_chunks
        rows = [{"text": "First.", "speaker": "MARA", "html_choice": {"model": "story", "role": "speech"}},
                {"text": "Prose.", "speaker": "MARA"},
                {"text": "Last.", "speaker": "MARA", "html_choice": {"model": "html", "role": "system"}}]
        with tempfile.TemporaryDirectory() as root, patch_family(get_editor_family(), "SCRIPT_PATH", Path(root) / "book.json"):
            atomic_json_write(rows, editor.SCRIPT_PATH)
            for mapped in (True, False):
                chunks = group_into_chunks(rows, include_source_indices=mapped)
                view, = editor._get_editor_chunk_views(chunks, "book")
                self.assertNotIn("html_choice", view)
                self.assertEqual([(0, "story"), (2, "html")],
                                 [(flag["source_index"], flag["model"]) for flag in view.get("html_choices", [])])
                stale = dict(chunks[0], source_entry_indices=[1], html_choices=[{"model": "html"}])
                self.assertNotIn("html_choices", editor._get_editor_chunk_views([stale], "book")[0])

    def test_editor_keeps_a_reading_on_a_line_cut_by_the_former_rules(self):
        """A flagged line saved before #2491 can be cut inside a quotation."""
        from editor_html_sources import get_active_html_choices, get_bound_html_rows, get_editor_html_choices
        from project import group_into_chunks
        text = ("He walked along the lane until the light went. " * 10
                + '"I will not go back there. Not for them. Not for anyone in that house." He left.')
        rows = [{"text": text, "speaker": "NARRATOR", "html_choice": {"model": "html", "role": "speech"}},
                {"text": "Other.", "speaker": "MARA"}]
        with tempfile.TemporaryDirectory() as root, patch_family(get_editor_family(), "SCRIPT_PATH", Path(root) / "book.json"):
            atomic_json_write(rows, editor.SCRIPT_PATH)
            layouts = get_active_html_choices(editor.SCRIPT_PATH)
            for keep_together in (True, False):
                for mapped in (True, False):
                    chunks = group_into_chunks(rows, include_source_indices=mapped, keep_together=keep_together)
                    with self.subTest(keep_together=keep_together, mapped=mapped):
                        views = editor._get_editor_chunk_views(chunks, "book")
                        self.assertEqual([True, True, False], ["html_choice" in view for view in views])
                # Before a text edit, each row gets the entry that it came from.
                bound = get_bound_html_rows(chunks, layouts, 0, "Edited.")
                self.assertEqual([[0], [0], None], [row.get("source_entry_indices") for row in bound])
                # A row that repeats a flagged part of either layout is not a reading of it.
                repeated = get_bound_html_rows([*chunks, dict(chunks[1])], layouts, 0, "Edited.")
                self.assertEqual([[0], [], None, []], [row.get("source_entry_indices") for row in repeated])
                # Nor is a row that an edit turns into such a repeat. The other rows stay as they are.
                plain = [{"text": "Other."}, {"text": "Plain."}, {}]
                for new_text, pin in ((chunks[1]["text"], []), ("Edited.", None)):
                    edited = get_bound_html_rows(plain, layouts, 1, new_text)
                    self.assertEqual([None, pin, None], [row.get("source_entry_indices") for row in edited])
            # One index is enough when both rules cut the flagged line alike, and none without such a line.
            for row, count in ((dict(rows[0], text="Short."), 1), (rows[1], 0)):
                atomic_json_write([row], editor.SCRIPT_PATH)
                layouts = get_active_html_choices(editor.SCRIPT_PATH)
                self.assertEqual(count, len(layouts))
                self.assertEqual(count, len(get_editor_html_choices(group_into_chunks([row]), layouts)))

    def test_editor_shows_but_does_not_edit_lines_when_the_script_is_too_deep(self):
        """An edit must not go ahead before the readings are bound to their rows."""
        from project import group_into_chunks
        rows = [{"text": "Ready.", "speaker": "MARA", "html_choice": {"model": "html", "role": "speech"}}]
        with tempfile.TemporaryDirectory() as root, patch_family(get_editor_family(), "SCRIPT_PATH", Path(root) / "book.json"):
            Path(editor.SCRIPT_PATH).write_bytes(json.dumps(rows).encode()[:-1] + b"," + get_deep_json_array() + b"]")
            view, = editor._get_editor_chunk_views(group_into_chunks(rows), "book")
            self.assertEqual("Ready.", view["text"])
            self.assertNotIn("html_choice", view)
            with self.assertRaises(RecursionError):
                editor._ensure_editor_html_sources(0, "u0", new_text="Set.")

    def test_editor_keeps_a_reading_on_a_line_cut_at_a_drawn_dash(self):
        """A flagged line saved before #3768 is cut at the dash."""
        from project import group_into_chunks
        rows = [{"text": "It was─a lamp.", "speaker": "NARRATOR", "html_choice": {"model": "html", "role": "speech"}},
                {"text": "Other.", "speaker": "MARA"}]
        with tempfile.TemporaryDirectory() as root, patch_family(get_editor_family(), "SCRIPT_PATH", Path(root) / "book.json"):
            atomic_json_write(rows, editor.SCRIPT_PATH)
            for contextual, flags in ((True, [True, False]), (False, [True, True, False])):
                for mapped in (True, False):
                    with self.subTest(contextual=contextual, mapped=mapped):
                        chunks = group_into_chunks(rows, include_source_indices=mapped, contextual_breaks=contextual)
                        views = editor._get_editor_chunk_views(chunks, "book")
                        self.assertEqual(flags, ["html_choice" in view for view in views])

    def test_editor_keeps_picks_separate_on_repeated_lines(self):
        from project import group_into_chunks
        line = "<input disabled>"
        script_rows = [{"text": line, "speaker": "NARRATOR"},
                       {"text": line, "speaker": "SYSTEM", "html_choice": {"model": "story", "role": "system"}},
                       {"text": "<audio muted>", "speaker": "NARRATOR", "html_choice": {"model": "html", "role": "speech"}}]
        chunks = group_into_chunks(script_rows)
        with tempfile.TemporaryDirectory() as root, patch_family(get_editor_family(), "SCRIPT_PATH", Path(root) / "book.json"):
            atomic_json_write(script_rows, editor.SCRIPT_PATH)
            views = editor._get_editor_chunk_views(chunks, "book")
            self.assertNotIn("html_choice", views[0])
            self.assertEqual("story", views[1].get("html_choice", {}).get("model"))
            self.assertEqual("html", views[2]["html_choice"]["model"])
            changed = [chunks[0], dict(chunks[1], speaker="NARRATOR"), chunks[2]]
            self.assertEqual("story", editor._get_editor_chunk_views(changed, "book")[1]["html_choice"]["model"])
            self.assertNotIn("html_choice", editor._get_editor_chunk_views(chunks[1:], "book")[0])
            extra = editor._get_editor_chunk_views([chunks[0], *chunks], "book")
            self.assertNotIn("html_choice", extra[1])
            self.assertFalse(any("html_choice" in c for c in chunks))


if __name__ == "__main__":
    unittest.main()

"""Compact Pass 1 (#744): the evaluated splitter/parser, and the per-chunk fallback.

WHAT THIS VERIFIES. The splitter never cuts inside a quote and never loses text;
the parser rejects malformed output instead of guessing; a compact reply is only
accepted when the shipped segment gate accepts it, otherwise the chunk falls back
to the ordinary full-text path; the default "ordinary" never calls compact and
does not change the run identity. All text is synthetic.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests import hypothesis_profile
from hypothesis import example, given, strategies as st

import compact_pass1 as cp
import three_pass_generate as tp
from generate_script import LLMGenParams
from pass_quality import analyze_outer_quote_regions
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY


class SplitUnitsTest(unittest.TestCase):
    def test_sentence_end_inside_closing_quote_cuts_after_the_quote(self):
        self.assertEqual(cp.split_units("He frowned. “No,” I said, “not yet.” She left."),
                         ["He frowned.", "“No,” I said, “not yet.”", "She left."])

    def test_quote_spanning_two_sentences_is_one_unit(self):
        self.assertEqual(cp.split_units("“I tried. It failed,” he said."),
                         ["“I tried. It failed,” he said."])

    def test_straight_quotes(self):
        self.assertEqual(cp.split_units('"Stop." He ran. "Why?" she asked.'),
                         ['"Stop."', "He ran.", '"Why?"', "she asked."])

    def test_paragraph_break_always_cuts(self):
        self.assertEqual(cp.split_units("One.\n\nTwo here. Three."), ["One.", "Two here.", "Three."])

    def test_no_text_is_lost(self):
        for text in ("He frowned. “No,” I said, “not yet.” She left.",
                     "“I tried. It failed,” he said.", '"Stop." He ran. "Why?" she asked.',
                     "One.\n\nTwo here. Three.", "no terminator at all"):
            self.assertEqual(cp.norm("".join(cp.split_units(text))), cp.norm(text), text)

    def test_unterminated_quote_never_splits_inside(self):
        self.assertEqual(len(cp.split_units("He said, “I went. Then I stopped. And then")), 1)


class ParseCompactTest(unittest.TestCase):
    def test_accepts_fenced_json_after_a_think_block(self):
        types, problems = cp.parse_compact(
            '<think>hm</think>\n```json\n[{"n":1,"type":"NARRATOR"},{"n":2,"type":"spoken"}]\n```', 2)
        self.assertEqual((types, problems), (["NARRATOR", "SPOKEN"], []))

    def test_missing_unit_is_reported_not_filled_in(self):
        types, problems = cp.parse_compact('[{"n":1,"type":"SPOKEN"}]', 3)
        self.assertEqual(types, ["SPOKEN", None, None])
        self.assertIn("missing_units", problems)

    def test_rejects_duplicates_bad_labels_and_out_of_range(self):
        types, problems = cp.parse_compact(
            '[{"n":1,"type":"SPOKEN"},{"n":1,"type":"NARRATOR"},{"n":2,"type":"THOUGHT"},{"n":9,"type":"SPOKEN"}]', 2)
        self.assertEqual(types, ["SPOKEN", None])
        self.assertIn("duplicate_n", problems)
        self.assertIn("bad_label_or_n", problems)

    def test_rejects_deep_json_and_preserves_string_brackets(self):
        self.assertEqual(([None], ["bad_json"]), cp.parse_compact("[" * 1500 + "]" * 1500, 1))
        deep_extra = '[{"n": 1, "type": "SPOKEN", "x": ' + "[" * 1500 + "]" * 1500 + "}]"
        self.assertEqual(([None], ["bad_json"]), cp.parse_compact(deep_extra, 1))

        # Depth 64 (root array + row object + 62 nested containers) is accepted; 65 is rejected.
        at_limit = '[{"n": 1, "type": "SPOKEN", "x": ' + "[" * 62 + "]" * 62 + "}]"
        over_limit_arr = '[{"n": 1, "type": "SPOKEN", "x": ' + "[" * 63 + "]" * 63 + "}]"
        over_limit_obj = '[{"n": 1, "type": "SPOKEN", "x": ' + '{"a":' * 63 + "1" + "}" * 63 + "}]"
        self.assertEqual((["SPOKEN"], []), cp.parse_compact(at_limit, 1))
        self.assertEqual(([None], ["bad_json"]), cp.parse_compact(over_limit_arr, 1))
        self.assertEqual(([None], ["bad_json"]), cp.parse_compact(over_limit_obj, 1))

        # Sibling nested values (both arrays and objects) do not accumulate depth once closed.
        sibling_arrays = (
            '[{"n": 1, "type": "SPOKEN", "a": ' + "[" * 62 + "]" * 62
            + ', "b": ' + "[" * 62 + "]" * 62 + "}]"
        )
        sibling_objects = (
            '[{"n": 1, "type": "SPOKEN", "a": ' + '{"k":' * 62 + "1" + "}" * 62
            + ', "b": ' + '{"k":' * 62 + "1" + "}" * 62 + "}]"
        )
        self.assertEqual((["SPOKEN"], []), cp.parse_compact(sibling_arrays, 1))
        self.assertEqual((["SPOKEN"], []), cp.parse_compact(sibling_objects, 1))

        # Brackets inside JSON strings (including escaped quotes and backslashes) do not count.
        string_brackets = '[{"n": 1, "type": "SPOKEN", "note": "' + "[" * 200 + "{" * 200 + '"}]'
        escaped_quote_stays_in_str = '[{"n": 1, "type": "SPOKEN", "note": "a\\\\\\"' + "[" * 200 + '"}]'
        escaped_backslash_closes_str = (
            '[{"n": 1, "type": "SPOKEN", "note": "a\\\\", "x": ' + "[" * 63 + "]" * 63 + "}]"
        )
        self.assertEqual((["SPOKEN"], []), cp.parse_compact(string_brackets, 1))
        self.assertEqual((["SPOKEN"], []), cp.parse_compact(escaped_quote_stays_in_str, 1))
        self.assertEqual(([None], ["bad_json"]), cp.parse_compact(escaped_backslash_closes_str, 1))
        self.assertTrue(cp._exceeds_json_depth("}" * 10 + "[" * (cp._MAX_JSON_DEPTH + 1)))
        self.assertEqual(([None], ["bad_json"]), cp.parse_compact('note "oops ' + "[" * 65 + "]" * 65, 1))

    def test_catches_recursion_error_from_json_loads(self):
        with patch.object(cp.json, "loads", side_effect=RecursionError("deep")):
            self.assertEqual(([None], ["bad_json"]), cp.parse_compact('[{"n": 1, "type": "SPOKEN"}]', 1))

    def test_rejects_boolean_float_and_string_row_numbers(self):
        bad_payloads = (
            '[{"n": true, "type": "SPOKEN"}]',
            '[{"n": false, "type": "SPOKEN"}]',
            '[{"n": 1.0, "type": "SPOKEN"}]',
            '[{"n": 1.9, "type": "SPOKEN"}]',
            '[{"n": -1.0, "type": "SPOKEN"}]',
            '[{"n": "1", "type": "SPOKEN"}]',
            '[{"n": " 1 ", "type": "SPOKEN"}]',
            '[{"n": null, "type": "SPOKEN"}]',
            '[{"n": [1], "type": "SPOKEN"}]',
            '[{"n": {}, "type": "SPOKEN"}]',
        )
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                self.assertEqual(([None], ["bad_row", "missing_units"]), cp.parse_compact(payload, 1))

        for bad_n in (0, -1, 2):
            with self.subTest(bad_n=bad_n):
                payload = json.dumps([{"n": bad_n, "type": "SPOKEN"}])
                self.assertEqual(([None], ["bad_label_or_n", "missing_units"]), cp.parse_compact(payload, 1))

    def test_rejects_non_finite_json_constants(self):
        for payload in (
            '[{"n": NaN, "type": "SPOKEN"}]',
            '[{"n": Infinity, "type": "SPOKEN"}]',
            '[{"n": -Infinity, "type": "SPOKEN"}]',
            '[{"n": 1, "type": "SPOKEN", "score": NaN}]',
            '[{"n": 1, "type": "SPOKEN", "score": Infinity}]',
            '[{"n": 1, "type": "SPOKEN", "score": -Infinity}]',
            '[{"n": 1e309, "type": "SPOKEN"}]',
            '[{"n": -1e309, "type": "SPOKEN"}]',
            '[{"n": 1, "type": "SPOKEN", "score": 1e309}]',
            '[{"n": 1, "type": "SPOKEN", "score": -1e309}]',
        ):
            with self.subTest(payload=payload):
                self.assertEqual(([None], ["bad_json"]), cp.parse_compact(payload, 1))
        self.assertEqual((["SPOKEN"], []), cp.parse_compact('[{"n": 1, "type": "SPOKEN", "score": 1e308}]', 1))

    def test_rejects_duplicate_json_keys(self):
        for payload in (
            '[{"n": 1, "type": "NARRATOR", "type": "SPOKEN"}]',
            '[{"n": 2, "n": 1, "type": "SPOKEN"}]',
            '[{"n": true, "n": 1, "type": "SPOKEN"}]',
        ):
            with self.subTest(payload=payload):
                self.assertEqual(([None], ["bad_json"]), cp.parse_compact(payload, 1))

    def test_rejects_non_dict_rows_non_string_types_confusables_and_huge_ints(self):
        for payload in (
            "[1]",
            '["SPOKEN"]',
            "[null]",
            '[[1, "SPOKEN"]]',
            '[{"n": 1, "type": 123}]',
            '[{"n": 1, "type": null}]',
            '[{"n": 1, "type": true}]',
            '[{"n": 1, "type": ["SPOKEN"]}]',
            '[{"n": 1}]',
            '[{"type": "SPOKEN"}]',
        ):
            with self.subTest(payload=payload):
                self.assertEqual(([None], ["bad_row", "missing_units"]), cp.parse_compact(payload, 1))

        # U+017F (long s) uppercases to "S" in Python, so "ſpoken" must not pass as SPOKEN.
        self.assertEqual(
            ([None], ["bad_label_or_n", "missing_units"]),
            cp.parse_compact('[{"n": 1, "type": "\\u017fpoken"}]', 1),
        )
        for bad_content in (None, 123, b'[{"n": 1, "type": "SPOKEN"}]', [{"n": 1, "type": "SPOKEN"}]):
            with self.subTest(bad_content=bad_content):
                self.assertEqual(([None], ["no_json_array"]), cp.parse_compact(bad_content, 1))
        self.assertEqual(([None], ["bad_json"]), cp.parse_compact('[{"n": ' + "9" * 5000 + ', "type": "SPOKEN"}]', 1))
        self.assertEqual(
            ([None], ["bad_label_or_n", "missing_units"]),
            cp.parse_compact('[{"n": ' + "9" * 1000 + ', "type": "SPOKEN"}]', 1),
        )

    def test_respects_model_system_opt_in(self):
        payload = '[{"n": 1, "type": "system"}]'
        self.assertEqual(([None], ["bad_label_or_n", "missing_units"]), cp.parse_compact(payload, 1))
        self.assertEqual((["SYSTEM"], []), cp.parse_compact(payload, 1, params={"model_system": True}))
        with self.assertRaises(ValueError):
            cp.parse_compact("[]", 0, params={"model_system": "true"})


class EntriesFromLabelsTest(unittest.TestCase):
    def test_strips_quote_delimiters_and_merges_narration(self):
        units = ["The door opened.", "The wind rose.", "“Who is there?”"]
        entries = cp.entries_from_labels(units, ["NARRATOR", "NARRATOR", "SPOKEN"],
                                         analyze_outer_quote_regions)
        self.assertEqual(entries, [{"type": "NARRATOR", "text": "The door opened. The wind rose."},
                                   {"type": "SPOKEN", "text": "Who is there?"}])

    def test_mixed_unit_keeps_the_quote_parser_regions(self):
        # One label cannot describe quoted and unquoted words; the parser's own split wins.
        unit = "“Not yet,” she said."
        entries = cp.entries_from_labels([unit], ["SPOKEN"], analyze_outer_quote_regions)
        self.assertEqual({e["type"] for e in entries}, {"SPOKEN", "NARRATOR"})

    def test_bad_rows_become_unresolved(self):
        out = cp.get_compact_entries([{"n": 1, "type": "SPOKEN"}], ["A.", "B."], analyze_outer_quote_regions)
        self.assertEqual([], out["entries"])
        self.assertIn("missing_units", out["unresolved"])

    def test_get_compact_entries_rejects_malformed_python_rows(self):
        deep_list = []
        cursor = deep_list
        for _ in range(1500):
            nxt = []
            cursor.append(nxt)
            cursor = nxt
        circular = []
        circular.append(circular)

        for label, rows in (
            ("wrapper_dict", {"x": [{"n": 1, "type": "SPOKEN"}]}),
            ("none_rows", None),
            ("tuple_rows", ({"n": 1, "type": "SPOKEN"},)),
            ("deep_list", deep_list),
            ("circular", circular),
            ("nan_n", [{"n": float("nan"), "type": "SPOKEN"}]),
            ("inf_n", [{"n": float("inf"), "type": "SPOKEN"}]),
            ("neg_inf_extra", [{"n": 1, "type": "SPOKEN", "x": float("-inf")}]),
            ("non_serializable", [{"n": 1, "type": "SPOKEN", "x": object()}]),
            ("huge_int", [{"n": 10**5000, "type": "SPOKEN"}]),
        ):
            with self.subTest(label=label):
                out = cp.get_compact_entries(rows, ["Hello."], analyze_outer_quote_regions)
                self.assertEqual({"entries": [], "unresolved": ["bad_json"]}, out)

        for label, rows in (
            ("bool_n", [{"n": True, "type": "SPOKEN"}]),
            ("float_n", [{"n": 1.9, "type": "SPOKEN"}]),
            ("str_n", [{"n": "1", "type": "SPOKEN"}]),
        ):
            with self.subTest(label=label):
                out = cp.get_compact_entries(rows, ["Hello."], analyze_outer_quote_regions)
                self.assertEqual({"entries": [], "unresolved": ["bad_row", "missing_units"]}, out)

        with patch.object(cp, "parse_compact") as mock_parse:
            out = cp.get_compact_entries([{"n": float("nan"), "type": "SPOKEN"}], ["Hello."], analyze_outer_quote_regions)
            self.assertEqual({"entries": [], "unresolved": ["bad_json"]}, out)
            mock_parse.assert_not_called()


def _client(content):
    class Msg:
        pass

    class Choice:
        finish_reason = "stop"

    class Resp:
        usage = None

    def create(**_kw):
        msg = Msg(); msg.content = content
        choice = Choice(); choice.message = msg
        resp = Resp(); resp.choices = [choice]
        return resp
    return type("C", (), {"chat": type("Ch", (), {"completions": type("Co", (), {"create": staticmethod(create)})()})()})()


class SegmentChunkCompactTest(unittest.TestCase):
    CHUNK = "The door opened. “Who is there?” The wind rose."

    @example(marks="‘’", words="Keep going,", tag="Inez said.", system=False)
    @example(marks="''", words="Don't stop!", tag="she cried.", system=True)
    @given(marks=st.sampled_from(("‘’", "''")), words=st.sampled_from(("Keep going,", "Don't stop!", "Ready?")),
           tag=st.sampled_from(("Inez said.", "she cried.", "asked Ada.")), system=st.booleans())
    def test_compact_narration_cannot_swallow_tagged_speech(self, marks, words, tag, system):
        params = LLMGenParams(segmentation="llm", pass1_format="compact", model_system=True)
        speech = marks[0] + words + marks[1]
        chunk = ("[Level up.]\n\n" if system else "") + speech + " " + tag
        labels = [dict(n=i, type="SYSTEM" if system and i == 1 else "NARRATOR")
                  for i in range(1, len(cp.split_units(chunk)) + 1)]
        attempts = []
        self.assertEqual([], cp.segment_chunk_compact(
            _client(json.dumps(labels)), "m", chunk, params, attempt_sink=attempts))
        self.assertEqual(["quote_region_misclassified"], attempts[0]["failure_codes"])
        split = [dict(type="SYSTEM", text="[Level up.]")] if system else []
        split.extend([dict(type="SPOKEN", text=words), dict(type="NARRATOR", text=tag)])
        self.assertEqual(split, tp.segment_chunk(_client(json.dumps(split)), "m", chunk, params, max_retries=0))

    def test_compact_keeps_a_spoken_unit_and_its_tag_separate_with_system_allowed(self):
        params = LLMGenParams(segmentation="llm", pass1_format="compact", model_system=True)
        chunk = "[Level up.]\n\n‘Don’t go!’ she said."
        labels = [dict(n=1, type="SYSTEM"), dict(n=2, type="SPOKEN"), dict(n=3, type="NARRATOR")]
        self.assertEqual([dict(type="SYSTEM", text="[Level up.]"), dict(type="SPOKEN", text="‘Don’t go!’"),
                          dict(type="NARRATOR", text="she said.")],
                         cp.segment_chunk_compact(_client(json.dumps(labels)), "m", chunk, params))

    def test_compact_keeps_narrated_single_marks_with_system_allowed(self):
        params = LLMGenParams(segmentation="llm", pass1_format="compact", model_system=True)
        for chunk in ("O'Neil couldn't find James' old shoes.", "Maya’s brother hadn’t taken the girls’ coats.",
                      "He saw the word ‘stop’ on the wall.", "She filed the story 'The Fox' under F.",
                      "‘The Long Mile’ was her favourite song."):
            with self.subTest(chunk=chunk):
                reply = _client('[{"n": 1, "type": "NARRATOR"}]')
                self.assertEqual([dict(type="NARRATOR", text=chunk)],
                                 cp.segment_chunk_compact(reply, "m", chunk, params))

    def test_compact_narration_rejects_tagged_single_speech_across_non_auto_modes(self):
        mode_params = (
            ("lexical", LLMGenParams(segmentation="lexical", pass1_format="compact", model_system=True)),
            ("quotes", LLMGenParams(segmentation="quotes", pass1_format="compact", model_system=True)),
            ("auto_unquoted_off", LLMGenParams(segmentation="auto", pass1_format="compact", model_system=True,
                                               unquoted_must_be_narrator=False)),
            ("auto_roles_off", LLMGenParams(segmentation="auto", pass1_format="compact", model_system=True,
                                            auto_quote_roles=False)),
        )
        for name, params in mode_params:
            for chunk, labels, expected_code in (
                ("‘Keep going,’ Inez said.", ["NARRATOR"], "quote_region_misclassified"),
                ("‘Keep going,’ Inez said. “Ready?” Ada asked.",
                 ["NARRATOR", "SPOKEN", "NARRATOR"], "crosses_quote_boundary"),
            ):
                with self.subTest(mode=name, chunk=chunk):
                    attempts = []
                    payload = json.dumps([dict(n=i, type=t) for i, t in enumerate(labels, 1)])
                    self.assertEqual([], cp.segment_chunk_compact(
                        _client(payload), "m", chunk, params, attempt_sink=attempts))
                    self.assertEqual([expected_code], attempts[0]["failure_codes"])

    def test_compact_narration_rejects_tagged_single_speech_after_system_line_single_mark(self):
        params = LLMGenParams(segmentation="llm", pass1_format="compact", model_system=True)
        for chunk, labels, expected_code in (
            ("[Go 'head!]\n'Keep going,' Inez said.", ["SYSTEM", "NARRATOR"], "quote_region_misclassified"),
            ("[Go ‘em!]\n‘Keep going,’ Inez said.", ["SYSTEM", "NARRATOR"], "quote_region_misclassified"),
            ("[Notice: ‘Active.]\n‘Keep going,’ Inez said.", ["SYSTEM", "NARRATOR"], "quote_region_misclassified"),
            ("[Notice: ‘Active.]\n‘Stop!’ Inez said. “Ready?” Ada asked.",
             ["SYSTEM", "NARRATOR", "NARRATOR", "SPOKEN", "NARRATOR"], "crosses_quote_boundary"),
        ):
            with self.subTest(chunk=chunk):
                attempts = []
                payload = json.dumps([dict(n=i, type=t) for i, t in enumerate(labels, 1)])
                self.assertEqual([], cp.segment_chunk_compact(
                    _client(payload), "m", chunk, params, attempt_sink=attempts))
                self.assertEqual([expected_code], attempts[0]["failure_codes"])
        # Legitimate narration and valid splits after the same SYSTEM line still pass.
        narr = "[Notice: ‘Active.]\nHe saw the word ‘stop’ on the wall."
        narr_reply = _client('[{"n": 1, "type": "SYSTEM"}, {"n": 2, "type": "NARRATOR"}]')
        self.assertEqual([dict(type="SYSTEM", text="[Notice: ‘Active.]"),
                          dict(type="NARRATOR", text="He saw the word ‘stop’ on the wall.")],
                         cp.segment_chunk_compact(narr_reply, "m", narr, params))
        split_chunk = "[Notice: ‘Active.]\n‘Don’t go!’ she said."
        split_reply = _client('[{"n": 1, "type": "SYSTEM"}, {"n": 2, "type": "SPOKEN"}, {"n": 3, "type": "NARRATOR"}]')
        self.assertEqual([dict(type="SYSTEM", text="[Notice: ‘Active.]"),
                          dict(type="SPOKEN", text="‘Don’t go!’"),
                          dict(type="NARRATOR", text="she said.")],
                         cp.segment_chunk_compact(split_reply, "m", split_chunk, params))

    def test_accepts_labels_the_gate_passes_and_tags_the_attempt(self):
        attempts = []
        reply = json.dumps([{"n": 1, "type": "NARRATOR"}, {"n": 2, "type": "SPOKEN"}, {"n": 3, "type": "NARRATOR"}])
        entries = cp.segment_chunk_compact(_client(reply), "m", self.CHUNK,
                                           LLMGenParams(max_tokens=500, temperature=0.1), attempt_sink=attempts)
        self.assertEqual(["NARRATOR", "SPOKEN", "NARRATOR"], [e["type"] for e in entries])
        self.assertEqual("Who is there?", entries[1]["text"])
        self.assertTrue(attempts and all(a.get("pass") == "segment_compact" for a in attempts))

    def test_unusable_reply_returns_empty_for_fallback(self):
        for reply in (
            "not json",
            json.dumps([{"n": 1, "type": "NARRATOR"}]),
            '[{"n": true, "type": "NARRATOR"}, {"n": 2, "type": "SPOKEN"}, {"n": 3, "type": "NARRATOR"}]',
            '[{"n": 1.9, "type": "NARRATOR"}, {"n": 2, "type": "SPOKEN"}, {"n": 3, "type": "NARRATOR"}]',
            '[{"n": 1.0, "type": "NARRATOR"}, {"n": 2, "type": "SPOKEN"}, {"n": 3, "type": "NARRATOR"}]',
            '[{"n": Infinity, "type": "NARRATOR"}, {"n": 2, "type": "SPOKEN"}, {"n": 3, "type": "NARRATOR"}]',
        ):
            with self.subTest(reply=reply):
                self.assertEqual([], cp.segment_chunk_compact(
                    _client(reply), "m", self.CHUNK, LLMGenParams(max_tokens=500, temperature=0.1)))

    def test_gate_rejection_returns_empty_for_fallback(self):
        reply = json.dumps([{"n": 1, "type": "NARRATOR"}, {"n": 2, "type": "SPOKEN"}, {"n": 3, "type": "NARRATOR"}])
        with patch_family(THREE_PASS_FAMILY, "validate_segment_for_params",
                          return_value={"passed": False, "findings": [{"code": "low_source_token_recall"}],
                                        "metrics": {}}):
            self.assertEqual([], cp.segment_chunk_compact(
                _client(reply), "m", self.CHUNK, LLMGenParams(max_tokens=500, temperature=0.1)))


class RunThreePassHookTest(unittest.TestCase):
    SOURCE = "First paragraph here."
    ENTRIES = [{"type": "NARRATOR", "text": "First paragraph here."}]

    def run_book(self, fmt, compact_result):
        params = LLMGenParams(max_tokens=500, temperature=0.1, pass1_format=fmt)
        with tempfile.TemporaryDirectory() as d, \
             patch.object(tp, "segment_chunk_compact", return_value=compact_result) as compact, \
             patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", return_value=self.ENTRIES) as ordinary:
            out = os.path.join(d, "book.json")
            entries = tp.run_three_pass(_client("[]"), "m", self.SOURCE, params, chunk_size=6000,
                                        output_path=out)
            with open(tp.three_pass_manifest_path(out)) as handle:
                manifest = json.load(handle)
        return entries, manifest, compact, ordinary

    def test_compact_success_skips_the_ordinary_path(self):
        entries, manifest, compact, ordinary = self.run_book("compact", self.ENTRIES)
        compact.assert_called_once()
        ordinary.assert_not_called()
        self.assertIn("compact", json.dumps(manifest))
        self.assertEqual("First paragraph here.", entries[0]["text"])

    def test_compact_failure_falls_back_to_ordinary(self):
        entries, manifest, compact, ordinary = self.run_book("compact", [])
        compact.assert_called_once()
        ordinary.assert_called_once()
        self.assertEqual("First paragraph here.", entries[0]["text"])

    def test_default_ordinary_never_calls_compact(self):
        _, _, compact, ordinary = self.run_book("ordinary", self.ENTRIES)
        compact.assert_not_called()
        ordinary.assert_called_once()

    def test_parser_settled_chunks_never_call_compact(self):
        # A chunk the quote marks settle (resolution quote_presegmented in auto mode).
        source = "“Hello,” she said. The door shut."
        params = LLMGenParams(max_tokens=500, temperature=0.1, pass1_format="compact", segmentation="auto")
        with patch.object(tp, "segment_chunk_compact") as compact, \
             patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", wraps=tp.segment_chunk_adaptively) as ordinary, \
             patch_family(THREE_PASS_FAMILY, "attribute_batch", return_value=[{"n": 0, "speaker": "SHE"}]), \
             patch_family(THREE_PASS_FAMILY, "instruct_batch", return_value=[]):
            try:
                tp.run_three_pass(_client("[]"), "m", source, params, chunk_size=6000)
            except Exception:
                pass  # later passes are irrelevant here; only Pass 1's choice is under test
        ordinary.assert_called_once()  # Pass 1 really ran on this chunk (no vacuous pass)
        compact.assert_not_called()


class FingerprintTest(unittest.TestCase):
    def settings_for(self, fmt):
        captured = []
        real = json.dumps

        def capture(obj, *a, **k):
            if isinstance(obj, dict) and "model_name" in obj:
                captured.append(obj)
            return real(obj, *a, **k)
        with patch.object(tp.json, "dumps", side_effect=capture):
            fp = tp.three_pass_fingerprint("text", "m", 3000,
                                           params=LLMGenParams(max_tokens=500, pass1_format=fmt))
        return fp, captured[-1]

    def test_default_leaves_identity_unchanged_and_compact_changes_it(self):
        ordinary_fp, ordinary_settings = self.settings_for("ordinary")
        compact_fp, compact_settings = self.settings_for("compact")
        self.assertNotIn("pass1_format", ordinary_settings)
        self.assertEqual("compact", compact_settings["pass1_format"])
        self.assertNotEqual(ordinary_fp, compact_fp)


class SettingsTest(unittest.TestCase):
    def resolve(self, gen, profile=None):
        config = {"llm": {"model_name": "m"}, "generation": gen}
        if profile is not None:
            config["generation"]["three_pass_model_profiles"] = {"m": profile}
        with patch_family(THREE_PASS_FAMILY, "get_active_llm_config", return_value=config["llm"]):
            return tp.resolve_three_pass_generation_settings(config)["pass1_format"]

    def test_default_global_and_profile_override(self):
        self.assertEqual("ordinary", self.resolve({}))
        self.assertEqual("compact", self.resolve({"three_pass_pass1_format": "compact"}))
        self.assertEqual("ordinary", self.resolve({"three_pass_pass1_format": "compact"},
                                                  profile={"pass1_format": "ordinary"}))

    def test_config_schema_accepts_only_known_formats(self):
        from config_settings import GenerationConfig
        self.assertEqual("ordinary", GenerationConfig().three_pass_pass1_format)
        self.assertEqual("compact", GenerationConfig(three_pass_pass1_format="compact").three_pass_pass1_format)
        with self.assertRaises(Exception):
            GenerationConfig(three_pass_pass1_format="labels")

    def test_cli_flag_overrides_config(self):
        with open(tp.__file__, encoding="utf-8") as handle:
            self.assertIn("--pass1-format", handle.read())
        self.assertEqual(("ordinary", "compact"), tp.PASS1_FORMATS)


class ParseCompactPropertyTest(unittest.TestCase):
    def test_property_tests_use_the_shared_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, item in configured.items():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item, name)

    @given(
        labels=st.lists(
            st.sampled_from(("SPOKEN", "spoken", "Spoken", "NARRATOR", "narrator", "Narrator")),
            min_size=1,
            max_size=12,
        ),
        notes=st.lists(st.text(alphabet='abc[]{}()\\"\' ', max_size=24), min_size=1, max_size=12),
        with_think=st.booleans(),
        with_fence=st.booleans(),
    )
    @example(labels=["NARRATOR", "spoken"], notes=['[{{}}]"\\', "plain"], with_think=True, with_fence=True)
    def test_valid_compact_payloads_round_trip(self, labels, notes, with_think, with_fence):
        rows = [
            {"n": idx, "type": label, "note": notes[(idx - 1) % len(notes)]}
            for idx, label in enumerate(labels, 1)
        ]
        body = json.dumps(rows, ensure_ascii=False)
        if with_fence:
            body = f"```json\n{body}\n```"
        if with_think:
            body = f"<think>reasoning [{{}}]</think>\n{body}"
        types, problems = cp.parse_compact(body, len(labels))
        self.assertEqual([label.upper() for label in labels], types)
        self.assertEqual([], problems)

    @given(
        bad_n=st.one_of(
            st.booleans(),
            st.floats(allow_nan=True, allow_infinity=True),
            st.text(alphabet="0123456789 +-.", max_size=8),
            st.none(),
            st.lists(st.integers(min_value=1, max_value=3), max_size=3),
            st.dictionaries(st.text(alphabet="ab", max_size=3), st.integers(min_value=1, max_value=2), max_size=2),
        ),
        label=st.sampled_from(("SPOKEN", "NARRATOR")),
    )
    @example(bad_n=True, label="SPOKEN")
    @example(bad_n=False, label="SPOKEN")
    @example(bad_n=1.0, label="SPOKEN")
    @example(bad_n=1.9, label="SPOKEN")
    @example(bad_n=float("nan"), label="SPOKEN")
    @example(bad_n=float("inf"), label="SPOKEN")
    @example(bad_n="1", label="SPOKEN")
    def test_non_int_row_numbers_are_always_rejected(self, bad_n, label):
        payload = json.dumps([{"n": bad_n, "type": label}], allow_nan=True)
        types, problems = cp.parse_compact(payload, 1)
        self.assertEqual([None], types)
        self.assertTrue(problems)
        self.assertTrue("bad_row" in problems or "bad_json" in problems, problems)

    @given(
        depth=st.integers(min_value=65, max_value=1600),
        count=st.integers(min_value=1, max_value=4),
    )
    @example(depth=65, count=1)
    @example(depth=1500, count=1)
    def test_over_depth_json_always_returns_bad_json(self, depth, count):
        payload = "[" * depth + "]" * depth
        self.assertEqual(([None] * count, ["bad_json"]), cp.parse_compact(payload, count))

    @given(
        content=st.one_of(
            st.text(alphabet='[]{}"\\:,nt10truefalsNaNIySpok ', max_size=120),
            st.integers(min_value=65, max_value=1600).map(lambda d: "[" * d + "]" * d),
        ),
        count=st.integers(min_value=1, max_value=5),
    )
    @example(content="[" * 1500 + "]" * 1500, count=1)
    @example(content='[{"n": 1, "type": "NARRATOR", "type": "SPOKEN"}]', count=1)
    def test_arbitrary_payloads_never_raise(self, content, count):
        types, problems = cp.parse_compact(content, count)
        self.assertEqual(count, len(types))
        self.assertIsInstance(problems, list)
        for item in types:
            self.assertIn(item, (None, "SPOKEN", "NARRATOR"))


if __name__ == "__main__":
    unittest.main()

"""Unit and property tests for alexandria_compare malformed-input handling (#4048)."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - installs bounded CI profile

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import alexandria_compare as compare  # noqa: E402


_JSON_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10_000, 10_000),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=12),
)
_JSON_VALUES = st.recursive(
    _JSON_SCALARS,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(
            st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=8),
            children,
            max_size=4,
        ),
    ),
    max_leaves=10,
)
# Checkpoints near the real shape: random JSON alone never holds a decision.
_KEYS = st.one_of(st.integers(-2, 12).map(str), st.sampled_from(("01", "\u0662", "x", "")))
_ACTIONS = st.one_of(st.sampled_from(("keep", "accept", "merge", "edit", "skip")), _JSON_SCALARS, st.lists(_JSON_SCALARS, max_size=2))
_DECISIONS = st.fixed_dictionaries({"action": _ACTIONS}, optional={
    "text": st.one_of(st.text(max_size=4), _JSON_SCALARS),
    "cursor_after": st.one_of(st.integers(0, 9), _JSON_SCALARS),
    "auto": st.one_of(st.booleans(), _JSON_SCALARS)})
_CHECKPOINTS = st.fixed_dictionaries({"decisions": st.dictionaries(_KEYS, _DECISIONS, max_size=3)}, optional={
    "cursor": st.one_of(st.integers(0, 9), _JSON_SCALARS)})
_NON_DICT_JSON = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-100, 100),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=12),
    st.lists(_JSON_SCALARS, max_size=4),
)


class CompareCheckpointValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.jsonl = str(self.root / "metadata.jsonl")
        Path(self.jsonl).write_text('{"text":"alpha"}\n{"text":"beta"}\n', encoding="utf-8")

    def _write_cp(self, payload):
        cp = compare.checkpoint_path(self.jsonl)
        cp.write_text(json.dumps(payload), encoding="utf-8")
        return cp

    def test_load_checkpoint_rejects_bool_negative_and_non_int_cursors(self):
        for bad_cursor in (True, False, -1, -99, 1.5, "0", None, [], {}):
            with self.subTest(cursor=bad_cursor):
                cp = self._write_cp({"decisions": {}, "cursor": bad_cursor})
                journal = compare.checkpoint_journal_path(self.jsonl)
                journal.unlink(missing_ok=True)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    loaded = compare.load_checkpoint(self.jsonl)
                self.assertEqual({"decisions": {}, "cursor": 0}, loaded)
                self.assertIs(type(loaded["cursor"]), int)
                self.assertIn("WARNING: checkpoint", out.getvalue())

                journal_bytes = b'{"generation":"g1","key":"0","decision":{"action":"keep"},"cursor":1}\n'
                journal.write_bytes(journal_bytes)
                cp_bytes = cp.read_bytes()
                with self.assertRaisesRegex(SystemExit, "Cannot recover checkpoint.*Files preserved"):
                    compare.load_checkpoint(self.jsonl)
                self.assertEqual(cp_bytes, cp.read_bytes())
                self.assertEqual(journal_bytes, journal.read_bytes())
                journal.unlink()

    def test_load_checkpoint_rejects_malformed_decision_keys_and_never_crashes_undo(self):
        bad_keys = ("bad_key", "abc", "1a", "-1", "01", "00", "\u0662", "", " 0", "0 ", "1.0", "1_0", "9" * 5000)
        for key in bad_keys:
            with self.subTest(key=key[:20]):
                self._write_cp({"decisions": {key: {"action": "keep"}}, "cursor": 0})
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    loaded = compare.load_checkpoint(self.jsonl)
                self.assertEqual({"decisions": {}, "cursor": 0}, loaded)
                self.assertIn("WARNING: checkpoint", out.getvalue())
                self.assertIsNone(compare.find_last_manual_idx(loaded["decisions"]))
        cp = compare.checkpoint_path(self.jsonl)
        cp.write_text('{"decisions":{},"cursor":0}', encoding="utf-8")
        with patch.object(compare.json, "loads", side_effect=RecursionError("too deep")):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                loaded = compare.load_checkpoint(self.jsonl)
            self.assertEqual({"decisions": {}, "cursor": 0}, loaded)
            self.assertIn("WARNING: checkpoint", out.getvalue())
        cp.write_text('{"a":' * 2000 + '1' + '}' * 2000, encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            loaded = compare.load_checkpoint(self.jsonl)
        self.assertEqual({"decisions": {}, "cursor": 0}, loaded)
        self.assertIn("WARNING: checkpoint", out.getvalue())

    def test_load_checkpoint_rejects_malformed_decision_shapes(self):
        bad_decisions = (
            "keep",
            None,
            ["keep"],
            42,
            {},
            {"action": "invented"},
            {"action": ["keep"]},
            {"action": {"keep": 1}},
            {"action": "keep", "text": 123},
            {"action": "edit", "text": None},
            {"action": "edit"},
            {"action": "accept"},
            {"action": "merge"},
            {"action": "keep", "cursor_after": True},
            {"action": "keep", "cursor_after": False},
            {"action": "keep", "cursor_after": -1},
            {"action": "keep", "cursor_after": "3"},
            {"action": "skip", "cursor_before": True},
            {"action": "skip", "cursor_before": -2},
            {"action": "keep", "auto": "yes"},
            {"action": "keep", "pre_anchor": 1},
        )
        for bad_decision in bad_decisions:
            with self.subTest(decision=bad_decision):
                self._write_cp({"decisions": {"0": bad_decision}, "cursor": 0})
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    loaded = compare.load_checkpoint(self.jsonl)
                self.assertEqual({"decisions": {}, "cursor": 0}, loaded)
                self.assertIn("WARNING: checkpoint", out.getvalue())
                self.assertIsNone(compare.find_last_manual_idx(loaded["decisions"]))

    def test_a_checkpoint_of_other_inputs_is_refused_even_with_a_bad_decision(self):
        for decision in ({"action": "edit"}, {"action": "keep", "auto": 1}, {"action": ["keep"]}):
            with self.subTest(decision=decision):
                cp = self._write_cp({"decisions": {"0": decision}, "cursor": 1, "identity": {"jsonl": "old"}})
                original = cp.read_bytes()
                with self.assertRaisesRegex(SystemExit, "different or older inputs"):
                    compare.load_checkpoint(self.jsonl, {"jsonl": "new"})
                self.assertEqual(original, cp.read_bytes())

    def test_a_damaged_checkpoint_is_kept_beside_the_new_one(self):
        payload = {"decisions": {"0": {"action": "edit", "text": "hours of work"},
                                 "1": {"action": "keep", "auto": 1}}, "cursor": 9}
        cp = self._write_cp(payload)
        original = cp.read_bytes()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            compare.load_checkpoint(self.jsonl)
            loaded = compare.load_checkpoint(self.jsonl)
        compare.save_checkpoint(self.jsonl, loaded["decisions"], loaded["cursor"])
        kept = list(self.root.glob(cp.name + ".damaged-*"))
        self.assertEqual([original], [path.read_bytes() for path in kept])
        self.assertIn(kept[0].name, out.getvalue())

        cp.write_bytes(original)
        with patch.object(Path, "write_bytes", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(SystemExit, "could not be copied.*Nothing was changed"):
                compare.load_checkpoint(self.jsonl)
        self.assertEqual(original, cp.read_bytes())

    def test_load_checkpoint_accepts_valid_canonical_decisions_and_defaults_missing_fields(self):
        decisions = {
            "0": {"action": "keep", "text": "alpha", "cursor_after": 1, "auto": True},
            "1": {"action": "edit", "text": "beta fixed", "cursor_after": 2},
            "10": {"action": "skip", "text": "ten", "cursor_before": 2, "cursor_after": 3},
        }
        self._write_cp({"decisions": decisions, "cursor": 3})
        loaded = compare.load_checkpoint(self.jsonl)
        self.assertEqual(decisions, loaded["decisions"])
        self.assertEqual(3, loaded["cursor"])
        self.assertEqual(10, compare.find_last_manual_idx(loaded["decisions"]))

        # Minimal checkpoints omitting cursor or decisions still normalize cleanly.
        self._write_cp({"decisions": {"0": {"action": "keep"}}})
        loaded_no_cursor = compare.load_checkpoint(self.jsonl)
        self.assertEqual(0, loaded_no_cursor["cursor"])
        self.assertEqual({"0": {"action": "keep"}}, loaded_no_cursor["decisions"])

        self._write_cp({"cursor": 7})
        loaded_no_decisions = compare.load_checkpoint(self.jsonl)
        self.assertEqual({}, loaded_no_decisions["decisions"])
        self.assertEqual(7, loaded_no_decisions["cursor"])

    def test_load_decision_journal_rejects_noncanonical_keys_and_bad_shapes(self):
        bad_overrides = (
            {"key": "01"},
            {"key": "\u0662"},
            {"key": "9" * 5000},
            {"cursor": True},
            {"cursor": False},
            {"cursor": -1},
            {"decision": {"action": "edit"}},
            {"decision": {"action": ["keep"]}},
            {"decision": {"action": {"keep": 1}}},
            {"decision": {"action": "keep", "cursor_after": True}},
            {"decision": {"action": "keep", "text": 99}},
            {"decision": {"action": "skip", "cursor_before": -1}},
            {"decision": {"action": "keep", "auto": 1}},
        )
        for overrides in bad_overrides:
            with self.subTest(overrides=list(overrides)):
                generation = compare.save_checkpoint(self.jsonl, {}, 0)
                record = {
                    "generation": generation,
                    "key": "0",
                    "decision": {"action": "keep", "text": "alpha"},
                    "cursor": 1,
                }
                record.update(overrides)
                journal = compare.checkpoint_journal_path(self.jsonl)
                payload = (json.dumps(record) + "\n").encode("utf-8")
                journal.write_bytes(payload)
                with self.assertRaisesRegex(SystemExit, "Invalid decision journal"):
                    compare.load_checkpoint(self.jsonl)
                self.assertEqual(payload, journal.read_bytes())
        generation = compare.save_checkpoint(self.jsonl, {}, 0)
        journal = compare.checkpoint_journal_path(self.jsonl)
        nested = (b'{"generation":"' + generation.encode("ascii") + b'","x":'
                  + b'[' * 2000 + b'1' + b']' * 2000 + b'}\n')
        journal.write_bytes(nested)
        with self.assertRaisesRegex(SystemExit, "Invalid decision journal"):
            compare.load_checkpoint(self.jsonl)
        self.assertEqual(nested, journal.read_bytes())
        journal.write_bytes(b'{"generation":"' + generation.encode("ascii") + b'"}\n')
        saved = {"decisions": {}, "cursor": 0, "generation": generation}
        with patch.object(compare.json, "loads", side_effect=RecursionError("too deep")):
            with self.assertRaisesRegex(SystemExit, "Invalid decision journal"):
                compare.load_decision_journal(self.jsonl, saved)


class CompareRemoveLogEntriesTests(unittest.TestCase):
    def test_remove_log_entries_preserves_non_object_unhashable_and_bool_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "review_log.jsonl"
            kept_expected = [
                "[1, 2, 3]",
                '"hello"',
                "null",
                "42",
                "true",
                "false",
                "{corrupt json",
                '{"entry_idx": [0]}',
                '{"entry_idx": {"nested": 0}}',
                '{"entry_idx": true}',
                '{"entry_idx": false}',
                '{"entry_idx": 0.0}',
                '{"entry_idx": "0"}',
                "{}",
                '{"entry_idx": 2, "action": "merge"}',
            ]
            all_lines = (
                kept_expected[:7]
                + ['{"entry_idx": 0, "action": "keep"}']
                + kept_expected[7:13]
                + ['{"entry_idx": 1, "action": "edit"}']
                + kept_expected[13:]
            )
            log.write_text("\n".join(all_lines) + "\n", encoding="utf-8")

            removed = compare.remove_log_entries(log, {0, 1})
            self.assertEqual(2, removed)
            self.assertEqual(kept_expected, log.read_text(encoding="utf-8").splitlines())

            raw_kept = [
                b"\xff\xfe",
                b'{"a":' * 2000 + b"1" + b"}" * 2000,
                b'{"entry_idx":1' + b"0" * 4300 + b"}",
            ]
            log.write_bytes(b"\n".join(raw_kept + [b'{"entry_idx":0}']) + b"\n")
            self.assertEqual(1, compare.remove_log_entries(log, {0}))
            self.assertEqual(b"\n".join(raw_kept) + b"\n", log.read_bytes())

            with patch.object(compare.json, "loads", side_effect=RecursionError("too deep")):
                self.assertEqual(0, compare.remove_log_entries(log, {0}))
                self.assertEqual(b"\n".join(raw_kept) + b"\n", log.read_bytes())


class CompareLoadJsonlTests(unittest.TestCase):
    def test_load_jsonl_reports_corrupt_json_with_line_number_without_leaking_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            secret = "PRIVATE_CANARY_TOKEN_98765"
            path = Path(tmp) / "book\u202e.jsonl"
            path.write_text(
                f'\n{{"text":"ok"}}\n\n{{"text":"{secret}"\n',
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as caught:
                compare.load_jsonl(str(path))
            msg = str(caught.exception)
            self.assertIn("line 4", msg)
            self.assertIn("book\\u202e.jsonl", msg)
            self.assertNotIn("\u202e", msg)
            self.assertNotIn(secret, msg)

    def test_load_jsonl_rejects_non_object_json_lines_with_line_number(self):
        cases = (
            ("[1, 2, 3]", "list"),
            ('"PRIVATE_CANARY_STR"', "str"),
            ("null", "NoneType"),
            ("42", "int"),
            ("true", "bool"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for payload, type_name in cases:
                with self.subTest(payload=payload):
                    path = Path(tmp) / "non_obj.jsonl"
                    path.write_text(f'{{"text":"ok"}}\n\n{payload}\n', encoding="utf-8")
                    with self.assertRaises(SystemExit) as caught:
                        compare.load_jsonl(str(path))
                    msg = str(caught.exception)
                    self.assertIn("line 3", msg)
                    self.assertIn("expected a JSON object", msg)
                    self.assertIn(type_name, msg)
                    self.assertNotIn("PRIVATE_CANARY_STR", msg)

    def test_load_jsonl_reports_invalid_utf8_and_missing_file_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_utf8 = Path(tmp) / "bad_utf8.jsonl"
            bad_utf8.write_bytes(b'{"text":"ok"}\n\xff\xfe\n')
            with self.assertRaises(SystemExit) as caught:
                compare.load_jsonl(str(bad_utf8))
            msg = str(caught.exception)
            self.assertIn("Invalid UTF-8", msg)
            self.assertIn("line 2", msg)

            missing = Path(tmp) / "does_not_exist.jsonl"
            with self.assertRaisesRegex(SystemExit, "Cannot read JSONL"):
                compare.load_jsonl(str(missing))

            payloads = [
                b'{"a":' * 2000 + b"1" + b"}" * 2000 + b"\n",
                b'{"x":' + b"9" * 4301 + b"}\n",
                b'{"text":"ok","start":NaN}\n',
                b'{"text":"ok","start":Infinity}\n',
                b'{"text":"ok","start":-Infinity}\n',
            ]
            for payload in payloads:
                with self.subTest(payload=payload[:30]):
                    edge = Path(tmp) / "edge.jsonl"
                    edge.write_bytes(payload)
                    with self.assertRaisesRegex(SystemExit, "Invalid JSONL.*line 1"):
                        compare.load_jsonl(str(edge))
            edge = Path(tmp) / "edge_rec.jsonl"
            edge.write_bytes(b'{"text":"ok"}\n')
            with patch.object(compare.json, "loads", side_effect=RecursionError("too deep")):
                with self.assertRaisesRegex(SystemExit, "Invalid JSONL.*line 1"):
                    compare.load_jsonl(str(edge))

    def test_load_jsonl_splits_lines_like_text_mode_and_names_a_non_string_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_bytes('{"text":"a\u2028b\x85c"}\r{"text":"two"}\r\n{"text":"three"}\n'.encode("utf-8"))
            self.assertEqual([{"text": "a\u2028b\x85c"}, {"text": "two"}, {"text": "three"}],
                             compare.load_jsonl(str(path)))
            for value, name in (("null", "NoneType"), ("5", "int")):
                path.write_text(f'{{"text":"ok"}}\n{{"text":{value}}}\n', encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, f"line 2: expected 'text' to be a string, got {name}"):
                    compare.load_jsonl(str(path))

    def test_fmt_time_shows_a_question_mark_for_an_unusable_time(self):
        for value in (None, "x", [], float("inf"), float("nan")):
            with self.subTest(value=value):
                self.assertEqual("?", compare.fmt_time(value))
        self.assertEqual("1h 01m 01s", compare.fmt_time(3661.9))

    def test_load_jsonl_preserves_valid_objects_and_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "good.jsonl"
            path.write_bytes(b'\r\n{"text":"one"}\r\n  \n{"text":"caf\xc3\xa9"}\n')
            self.assertEqual([{"text": "one"}, {"text": "café"}], compare.load_jsonl(str(path)))


class CompareResetRangeTests(unittest.TestCase):
    def test_reset_range_clamps_hi_to_last_entry_including_huge_bounds(self):
        # Check a modest out-of-bounds range first so fail-first / unmutated
        # runs fail fast with AssertionError instead of allocating huge sets.
        self.assertEqual({0, 1, 2}, compare.parse_reset_spec(None, None, "0:5000", 3))
        self.assertEqual({2, 3, 4}, compare.parse_reset_spec(None, None, "2:1000", 5))
        self.assertEqual({0, 1, 2}, compare.parse_reset_spec(None, None, "0:999999999999999", 3))
        self.assertEqual({4}, compare.parse_reset_spec(None, None, "4:4", 5))
        self.assertEqual({0}, compare.parse_reset_spec(None, None, "0:0", 1))
        self.assertEqual({1, 2, 3}, compare.parse_reset_spec(None, None, "1:3", 5))
        self.assertEqual({0, 2, 3, 4}, compare.parse_reset_spec("0", None, "2:999", 5))

    def test_reset_range_rejects_negative_inverted_empty_past_end_and_malformed_specs(self):
        for spec in ("-1:2", "-5:-1"):
            with self.subTest(negative=spec):
                with self.assertRaisesRegex(SystemExit, "start index must be"):
                    compare.parse_reset_spec(None, None, spec, 5)

        for spec in ("3:1", "5:-1"):
            with self.subTest(inverted=spec):
                with self.assertRaisesRegex(SystemExit, "lo > hi"):
                    compare.parse_reset_spec(None, None, spec, 5)

        for total in (0, -1):
            with self.subTest(empty_total=total):
                with self.assertRaisesRegex(SystemExit, "no entries"):
                    compare.parse_reset_spec(None, None, "0:0", total)

        for spec in ("5:5", "5:10", "100:200"):
            with self.subTest(past_end=spec):
                with self.assertRaisesRegex(SystemExit, "past the last entry"):
                    compare.parse_reset_spec(None, None, spec, 5)

        for spec in ("abc", "1", "1:", ":2", "1:2:3", "1.5:2", "0:" + "9" * 5000, "\x1b[2J:1"):
            with self.subTest(malformed=spec[:20]):
                with self.assertRaises(SystemExit) as caught:
                    compare.parse_reset_spec(None, None, spec, 5)
                msg = str(caught.exception)
                self.assertIn("expected N:M", msg)
                self.assertNotIn("\x1b", msg)

    def test_main_names_a_missing_input_and_finishes_with_a_non_utf8_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl, source = root / "book.jsonl", root / "book.txt"
            source.write_text("river stone lantern garden winter copper", encoding="utf-8")
            argv = ["compare", "--jsonl", str(jsonl), "--source", str(source), "--no-auto-anchor"]
            with patch.object(sys, "argv", argv), self.assertRaisesRegex(SystemExit, "Cannot read inputs.*book.jsonl"):
                compare.main()

            jsonl.write_text('{"text":"river stone lantern garden winter copper"}\n', encoding="utf-8")
            log = root / "book_corrected_review_log.jsonl"
            log.write_bytes(b"\xff\xfe\n")
            out = io.StringIO()
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                compare.main()
            self.assertIn("(1 manual decisions)", out.getvalue())
            self.assertEqual(b"\xff\xfe\n", log.read_bytes())

    def test_main_reset_range_clamped_and_past_end_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl = root / "book.jsonl"
            source = root / "book.txt"
            output = root / "out.jsonl"
            jsonl.write_text('{"text":"orig0"}\n{"text":"orig1"}\n{"text":"orig2"}\n', encoding="utf-8")
            source.write_text("orig0 orig1 orig2", encoding="utf-8")
            output.write_text('{"text":"edit0"}\n{"text":"edit1"}\n{"text":"edit2"}\n', encoding="utf-8")

            argv = [
                "compare",
                "--jsonl", str(jsonl),
                "--source", str(source),
                "--output", str(output),
                "--reset-range", "1:500",
            ]
            out = io.StringIO()
            with patch.object(sys, "argv", argv), \
                 patch.object(compare, "load_source", side_effect=AssertionError("should not load source")), \
                 contextlib.redirect_stdout(out), \
                 self.assertRaises(SystemExit) as caught:
                compare.main()
            self.assertEqual(0, caught.exception.code)
            self.assertIn("Reset 2 target(s):", out.getvalue())
            self.assertNotIn("Out of range", out.getvalue())
            self.assertEqual(
                [{"text": "edit0"}, {"text": "orig1"}, {"text": "orig2"}],
                compare.load_jsonl(str(output)),
            )

            argv_past = [
                "compare",
                "--jsonl", str(jsonl),
                "--source", str(source),
                "--output", str(output),
                "--reset-range", "10:20",
            ]
            with patch.object(sys, "argv", argv_past), \
                 patch.object(compare, "load_source", side_effect=AssertionError("should not load source")), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaises(SystemExit) as caught_past:
                compare.main()
            self.assertIn("past the last entry", str(caught_past.exception))


class ComparePropertyTests(unittest.TestCase):
    @given(
        total=st.integers(min_value=1, max_value=50),
        data=st.data(),
    )
    def test_property_parse_reset_range_clamps_to_valid_bounds(self, total, data):
        lo = data.draw(st.integers(min_value=0, max_value=total - 1))
        hi = data.draw(st.integers(min_value=lo, max_value=total + 500))
        result = compare.parse_reset_spec(None, None, f"{lo}:{hi}", total)
        expected_hi = min(hi, total - 1)
        self.assertEqual(set(range(lo, expected_hi + 1)), result)
        self.assertEqual(lo, min(result))
        self.assertEqual(expected_hi, max(result))

    @given(payload=st.one_of(_CHECKPOINTS, _JSON_VALUES))
    @example(payload={"decisions": {"0": {"action": ["keep"]}}})
    @example(payload={"decisions": {"01": {"action": "keep"}}})
    @example(payload={"decisions": {}, "cursor": -1})
    @example(payload={"decisions": {"0": {"action": "edit"}}})
    def test_property_load_checkpoint_always_yields_valid_state_and_safe_undo(self, payload):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = str(Path(tmp) / "book.jsonl")
            compare.checkpoint_path(jsonl).write_text(json.dumps(payload), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                loaded = compare.load_checkpoint(jsonl)
            self.assertIsInstance(loaded, dict)
            self.assertIsInstance(loaded["decisions"], dict)
            self.assertIs(type(loaded["cursor"]), int)
            self.assertGreaterEqual(loaded["cursor"], 0)
            for k, v in loaded["decisions"].items():
                self.assertIsInstance(k, str)
                self.assertTrue(k.isascii() and k.isdecimal() and (k == "0" or not k.startswith("0")))
                self.assertIsInstance(v, dict)
                self.assertIn(v.get("action"), ("keep", "accept", "merge", "edit", "skip"))
                if v["action"] in ("accept", "merge", "edit"):
                    self.assertIsInstance(v.get("text"), str)
            last_idx = compare.find_last_manual_idx(loaded["decisions"])
            self.assertTrue(last_idx is None or (type(last_idx) is int and last_idx >= 0))

    @given(
        records=st.lists(
            st.one_of(
                _NON_DICT_JSON.map(json.dumps),
                st.fixed_dictionaries({"entry_idx": st.one_of(
                    st.integers(-2, 8),
                    st.booleans(),
                    st.floats(min_value=-2, max_value=8, allow_nan=False, allow_infinity=False),
                    st.lists(st.integers(0, 3), max_size=2),
                    st.text(max_size=4),
                    st.none(),
                )}).map(json.dumps),
                st.just("{corrupt"),
            ),
            max_size=15,
        ),
        targets=st.sets(st.integers(0, 5), max_size=4),
    )
    def test_property_remove_log_entries_removes_only_exact_int_dict_matches(self, records, targets):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "review.jsonl"
            log.write_text("".join(line + "\n" for line in records), encoding="utf-8")
            expected_kept = []
            expected_removed = 0
            for line in records:
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    expected_kept.append(line)
                    continue
                if isinstance(parsed, dict):
                    idx = parsed.get("entry_idx")
                    if type(idx) is int and idx in targets:
                        expected_removed += 1
                        continue
                expected_kept.append(line)

            removed = compare.remove_log_entries(log, targets)
            self.assertEqual(expected_removed, removed)
            self.assertEqual(expected_kept, log.read_text(encoding="utf-8").splitlines())

    @given(
        prefix=st.lists(st.fixed_dictionaries({"text": st.text(max_size=12)}), max_size=5),
        bad=_NON_DICT_JSON,
        suffix=st.lists(st.fixed_dictionaries({"text": st.text(max_size=12)}), max_size=3),
    )
    def test_property_load_jsonl_round_trips_objects_and_rejects_non_dicts_with_line_number(
        self, prefix, bad, suffix
    ):
        with tempfile.TemporaryDirectory() as tmp:
            good_path = Path(tmp) / "good.jsonl"
            good_rows = prefix + suffix
            good_path.write_text("".join(json.dumps(r) + "\n" for r in good_rows), encoding="utf-8")
            self.assertEqual(good_rows, compare.load_jsonl(str(good_path)))

            bad_path = Path(tmp) / "bad.jsonl"
            lines = [json.dumps(r) for r in prefix] + [json.dumps(bad)] + [json.dumps(r) for r in suffix]
            bad_path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            expected_line_no = len(prefix) + 1
            with self.assertRaises(SystemExit) as caught:
                compare.load_jsonl(str(bad_path))
            self.assertIn(f"line {expected_line_no}", str(caught.exception))


class CompareJsonDepthGuardTests(unittest.TestCase):
    @staticmethod
    def _nested_objects(depth: int) -> str:
        return '{"a":' * depth + "1" + "}" * depth

    @staticmethod
    def _nested_arrays(depth: int) -> str:
        return "[" * depth + "1" + "]" * depth

    @staticmethod
    def _nested_mixed(depth: int) -> str:
        opens, closes = [], []
        for idx in range(depth):
            if idx % 2 == 0:
                opens.append('{"a":')
                closes.append("}")
            else:
                opens.append("[")
                closes.append("]")
        return "".join(opens) + "1" + "".join(reversed(closes))

    def test_check_json_depth_enforces_exact_boundary_and_leading_closers(self):
        limit = compare.MAX_JSON_DEPTH
        self.assertEqual(100, limit)

        for label, builder in (
            ("objects", self._nested_objects),
            ("arrays", self._nested_arrays),
            ("mixed", self._nested_mixed),
        ):
            with self.subTest(kind=label):
                compare._check_json_depth(builder(limit))
                with self.assertRaisesRegex(ValueError, f"JSON nesting depth exceeds {limit}"):
                    compare._check_json_depth(builder(limit + 1))

        # Wide sibling containers stay at depth 2 and must not accumulate depth.
        wide_arrays = "[" + ",".join("[]" for _ in range(limit + 25)) + "]"
        wide_objects = "{" + ",".join(f'"{i}":{{}}' for i in range(limit + 25)) + "}"
        compare._check_json_depth(wide_arrays)
        compare._check_json_depth(wide_objects)

        # Leading unmatched closers must never drive depth negative to hide overflow.
        for closer, opener in (("}", "{"), ("]", "[")):
            with self.subTest(leading=closer):
                compare._check_json_depth(closer * 5 + opener * limit + closer * limit)
                with self.assertRaisesRegex(ValueError, f"JSON nesting depth exceeds {limit}"):
                    compare._check_json_depth(closer * 20 + opener * (limit + 1))

        # Explicit custom max_depth boundary.
        compare._check_json_depth("[[]]", max_depth=2)
        with self.assertRaisesRegex(ValueError, "JSON nesting depth exceeds 2"):
            compare._check_json_depth("[[[]]]", max_depth=2)

    def test_check_json_depth_ignores_brackets_and_escapes_inside_strings(self):
        limit = compare.MAX_JSON_DEPTH
        # Escaped quotes, escaped backslashes, odd backslash runs before quotes,
        # and hundreds of braces/brackets inside string values must not count as depth.
        tricky_value = (
            '\\"'
            + "{" * (limit * 2)
            + "[" * (limit * 2)
            + "}" * (limit * 2)
            + "]" * (limit * 2)
            + '\\\\"'
            + '"quote"'
            + "\\u0022"
            + "\\"
        )
        encoded = json.dumps({"text": tricky_value})
        compare._check_json_depth(encoded)

        # Odd number of backslashes before a quote keeps the scanner inside the string.
        odd_slashes = '{"text":"\\\\\\"' + "[" * (limit + 20) + '"}'
        compare._check_json_depth(odd_slashes)

        # Even number of backslashes before a quote closes the string, so trailing
        # containers outside the string are counted and refused past the limit.
        even_slashes_overflow = '{"k":"\\\\","v":' + "[" * limit + "1" + "]" * limit + "}"
        with self.assertRaisesRegex(ValueError, f"JSON nesting depth exceeds {limit}"):
            compare._check_json_depth(even_slashes_overflow)

        # End-to-end string-escape acceptance across all four loaders.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl = root / "escaped.jsonl"
            jsonl.write_text(encoded + "\n", encoding="utf-8")
            self.assertEqual([{"text": tricky_value}], compare.load_jsonl(str(jsonl)))

            cp = compare.checkpoint_path(str(jsonl))
            cp.write_text(
                json.dumps({"decisions": {"0": {"action": "keep", "text": tricky_value}}, "cursor": 1}),
                encoding="utf-8",
            )
            loaded = compare.load_checkpoint(str(jsonl))
            self.assertEqual(tricky_value, loaded["decisions"]["0"]["text"])

            generation = compare.save_checkpoint(str(jsonl), {}, 0)
            compare.save_decision_checkpoint(
                str(jsonl), "0", {"action": "edit", "text": tricky_value}, 1, generation
            )
            replayed = compare.load_checkpoint(str(jsonl))
            self.assertEqual(tricky_value, replayed["decisions"]["0"]["text"])

            log = root / "review.jsonl"
            log.write_text(json.dumps({"entry_idx": 0, "annotated": tricky_value}) + "\n", encoding="utf-8")
            self.assertEqual(1, compare.remove_log_entries(log, {0}))
            self.assertEqual(b"", log.read_bytes())

    def test_all_loaders_enforce_exact_depth_boundary_without_invoking_json_loads_on_overflow(self):
        limit = compare.MAX_JSON_DEPTH
        inner_ok = "[" * (limit - 1) + "1" + "]" * (limit - 1)
        inner_over = "[" * limit + "1" + "]" * limit

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl = root / "book.jsonl"

            # 1. load_jsonl: exact limit accepted; limit + 1 refused before json.loads.
            ok_jsonl_line = '{"text":"ok","nested":' + inner_ok + "}\n"
            over_jsonl_line = '{"text":"ok","nested":' + inner_over + "}\n"
            jsonl.write_text(ok_jsonl_line, encoding="utf-8")
            entries = compare.load_jsonl(str(jsonl))
            self.assertEqual(1, len(entries))
            self.assertEqual("ok", entries[0]["text"])

            jsonl.write_text(over_jsonl_line, encoding="utf-8")
            with patch.object(compare.json, "loads", side_effect=AssertionError("json.loads must not run")):
                with self.assertRaisesRegex(
                    SystemExit, f"Invalid JSONL.*line 1: JSON nesting depth exceeds {limit}"
                ):
                    compare.load_jsonl(str(jsonl))

            # 2. load_checkpoint: exact limit accepted; limit + 1 refused before json.loads.
            cp = compare.checkpoint_path(str(jsonl))
            ok_cp = '{"decisions":{"0":{"action":"keep","text":"ok"}},"cursor":1,"nested":' + inner_ok + "}"
            over_cp = '{"decisions":{"0":{"action":"keep","text":"ok"}},"cursor":1,"nested":' + inner_over + "}"
            cp.write_text(ok_cp, encoding="utf-8")
            loaded_ok = compare.load_checkpoint(str(jsonl))
            self.assertEqual(1, loaded_ok["cursor"])
            self.assertEqual("ok", loaded_ok["decisions"]["0"]["text"])

            cp.write_text(over_cp, encoding="utf-8")
            out = io.StringIO()
            with patch.object(compare.json, "loads", side_effect=AssertionError("json.loads must not run")), \
                 contextlib.redirect_stdout(out):
                loaded_over = compare.load_checkpoint(str(jsonl))
            self.assertEqual({"decisions": {}, "cursor": 0}, loaded_over)
            self.assertIn(f"JSON nesting depth exceeds {limit}", out.getvalue())
            self.assertTrue(list(root.glob(cp.name + ".damaged-*")))

            journal = compare.checkpoint_journal_path(str(jsonl))
            journal_bytes = b'{"generation":"g1","key":"0","decision":{"action":"keep"},"cursor":1}\n'
            journal.write_bytes(journal_bytes)
            cp_bytes = cp.read_bytes()
            with patch.object(compare.json, "loads", side_effect=AssertionError("json.loads must not run")):
                with self.assertRaisesRegex(
                    SystemExit, f"Cannot recover checkpoint.*JSON nesting depth exceeds {limit}.*Files preserved"
                ):
                    compare.load_checkpoint(str(jsonl))
            self.assertEqual(cp_bytes, cp.read_bytes())
            self.assertEqual(journal_bytes, journal.read_bytes())
            journal.unlink()

            # 3. load_decision_journal: exact limit accepted; limit + 1 and bad UTF-8 refused.
            generation = compare.save_checkpoint(str(jsonl), {}, 0)
            ok_journal = (
                f'{{"generation":"{generation}","key":"0","decision":{{"action":"keep","text":"ok"}},'
                f'"cursor":1,"nested":{inner_ok}}}\n'
            ).encode("utf-8")
            journal.write_bytes(ok_journal)
            replayed = compare.load_checkpoint(str(jsonl))
            self.assertEqual("ok", replayed["decisions"]["0"]["text"])
            self.assertEqual(1, replayed["cursor"])

            over_journal = (
                f'{{"generation":"{generation}","key":"0","decision":{{"action":"keep","text":"ok"}},'
                f'"cursor":1,"nested":{inner_over}}}\n'
            ).encode("utf-8")
            journal.write_bytes(over_journal)
            saved_snapshot = {"decisions": {}, "cursor": 0, "generation": generation}
            with patch.object(compare.json, "loads", side_effect=AssertionError("json.loads must not run")):
                with self.assertRaisesRegex(
                    SystemExit, f"Invalid decision journal.*record 1: JSON nesting depth exceeds {limit}.*Files preserved"
                ):
                    compare.load_decision_journal(str(jsonl), saved_snapshot)
            self.assertEqual(over_journal, journal.read_bytes())

            bad_utf8_journal = b"\xff\xfe\n"
            journal.write_bytes(bad_utf8_journal)
            with self.assertRaisesRegex(SystemExit, "Invalid decision journal.*record 1.*Files preserved"):
                compare.load_decision_journal(str(jsonl), saved_snapshot)
            self.assertEqual(bad_utf8_journal, journal.read_bytes())
            journal.unlink()

            # 4. remove_log_entries: exact limit parsed & removed; limit + 1 preserved without json.loads.
            log = root / "review.jsonl"
            ok_log = ('{"entry_idx":0,"nested":' + inner_ok + "}\n").encode("utf-8")
            log.write_bytes(ok_log)
            self.assertEqual(1, compare.remove_log_entries(log, {0}))
            self.assertEqual(b"", log.read_bytes())

            over_log = ('{"entry_idx":0,"nested":' + inner_over + "}\n").encode("utf-8")
            log.write_bytes(over_log)
            with patch.object(compare.json, "loads", side_effect=AssertionError("json.loads must not run")):
                self.assertEqual(0, compare.remove_log_entries(log, {0}))
            self.assertEqual(over_log, log.read_bytes())

    def test_deep_payloads_refused_cleanly_under_high_recursion_limit(self):
        # Simulates Python 3.12+/3.14 deeper C recursion stacks by raising Python's
        # recursion limit above payload depth and confirming every loader refuses upfront.
        previous_limit = sys.getrecursionlimit()
        try:
            sys.setrecursionlimit(max(previous_limit, 5000))
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                jsonl = root / "deep.jsonl"
                cp = compare.checkpoint_path(str(jsonl))
                journal = compare.checkpoint_journal_path(str(jsonl))
                log = root / "deep_log.jsonl"

                for depth in (1200, 2000):
                    with self.subTest(depth=depth):
                        deep_obj = self._nested_objects(depth)

                        jsonl.write_text(deep_obj + "\n", encoding="utf-8")
                        with patch.object(compare.json, "loads", side_effect=AssertionError("json.loads must not run")):
                            with self.assertRaisesRegex(
                                SystemExit,
                                f"Invalid JSONL.*line 1: JSON nesting depth exceeds {compare.MAX_JSON_DEPTH}",
                            ):
                                compare.load_jsonl(str(jsonl))

                        cp.write_text(deep_obj, encoding="utf-8")
                        out = io.StringIO()
                        with patch.object(compare.json, "loads", side_effect=AssertionError("json.loads must not run")), \
                             contextlib.redirect_stdout(out):
                            loaded = compare.load_checkpoint(str(jsonl))
                        self.assertEqual({"decisions": {}, "cursor": 0}, loaded)
                        self.assertIn(f"JSON nesting depth exceeds {compare.MAX_JSON_DEPTH}", out.getvalue())

                        journal_payload = (deep_obj + "\n").encode("utf-8")
                        journal.write_bytes(journal_payload)
                        with patch.object(compare.json, "loads", side_effect=AssertionError("json.loads must not run")):
                            with self.assertRaisesRegex(
                                SystemExit,
                                f"Invalid decision journal.*record 1: JSON nesting depth exceeds {compare.MAX_JSON_DEPTH}",
                            ):
                                compare.load_decision_journal(
                                    str(jsonl), {"decisions": {}, "cursor": 0, "generation": "g1"}
                                )
                        self.assertEqual(journal_payload, journal.read_bytes())
                        journal.unlink()

                        log_payload = (deep_obj + "\n").encode("utf-8")
                        log.write_bytes(log_payload)
                        with patch.object(compare.json, "loads", side_effect=AssertionError("json.loads must not run")):
                            self.assertEqual(0, compare.remove_log_entries(log, {0}))
                        self.assertEqual(log_payload, log.read_bytes())
        finally:
            sys.setrecursionlimit(previous_limit)


if __name__ == "__main__":
    unittest.main()

"""Dedicated Hypothesis property tests for speaker_repair input validation (#4186).

Kept in its own module so no Windows-CI test module gains a top-level
``hypothesis`` import. Deterministic and bounded via ``tests.hypothesis_profile``.
"""
import copy
import sys
import unittest

import tests.hypothesis_profile as profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

import speaker_repair

_SAFE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
    max_size=40,
)
_SPEAKER_NAME = st.from_regex(r"[A-Za-z][A-Za-z0-9 _'-]{0,19}", fullmatch=True).map(str.strip).filter(bool)
_NON_INT_VALUES = st.one_of(
    st.booleans(),
    st.floats(allow_nan=True, allow_infinity=True),
    st.none(),
    _SAFE_TEXT,
    st.lists(st.integers(-5, 5), max_size=3),
    st.dictionaries(st.text(alphabet="ab", min_size=1, max_size=3), st.integers(0, 3), max_size=2),
)
_NON_STR_VALUES = st.one_of(
    st.booleans(),
    st.integers(-10**6, 10**6),
    st.floats(allow_nan=True, allow_infinity=True),
    st.none(),
    st.lists(st.text(alphabet="ab", max_size=4), max_size=3),
    st.dictionaries(st.text(alphabet="ab", min_size=1, max_size=3), st.integers(0, 3), max_size=2),
)
_NON_LIST_CONTAINERS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-100, 100),
    st.floats(allow_nan=True, allow_infinity=True),
    _SAFE_TEXT,
    st.dictionaries(st.text(alphabet="abc", min_size=1, max_size=4), st.integers(0, 5), max_size=3),
)
_ARBITRARY_JSON_VALUE = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-100, 100),
    st.floats(allow_nan=False, allow_infinity=False),
    _SAFE_TEXT,
    st.lists(st.integers(0, 3), max_size=3),
    st.dictionaries(st.text(alphabet="ab", min_size=1, max_size=3), st.integers(0, 3), max_size=2),
)


class SpeakerRepairPropertyTests(unittest.TestCase):
    def test_module_uses_shared_hypothesis_profile(self):
        configured = profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 5)
        for name, cfg in configured.items():
            self.assertEqual(profile.ACTIVE_SETTINGS, cfg, f"{name} bypassed shared profile")

    @given(bad_number=_NON_INT_VALUES)
    @example(bad_number=True)
    @example(bad_number=False)
    @example(bad_number=1.0)
    @example(bad_number=float("nan"))
    def test_non_int_entry_number_always_raises_value_error_without_mutation(self, bad_number):
        entries = [{"speaker": "Alice", "text": "Alice stepped forward."}]
        snapshot = copy.deepcopy(entries)
        with self.assertRaises(ValueError):
            speaker_repair.apply_speaker_selections(
                entries,
                [{"entry_number": bad_number, "expected_speaker": "Alice", "new_speaker": "NARRATOR"}],
            )
        self.assertEqual(snapshot, entries)

    @given(bad_expected=_NON_STR_VALUES)
    @example(bad_expected=True)
    @example(bad_expected=False)
    @example(bad_expected=None)
    def test_non_str_expected_speaker_always_raises_value_error(self, bad_expected):
        entries = [{"speaker": str(bad_expected or "").strip(), "text": "Alice stepped forward."}]
        snapshot = copy.deepcopy(entries)
        with self.assertRaises(ValueError):
            speaker_repair.apply_speaker_selections(
                entries,
                [{"entry_number": 1, "expected_speaker": bad_expected, "new_speaker": "NARRATOR"}],
            )
        self.assertEqual(snapshot, entries)

    @given(bad_new=_NON_STR_VALUES)
    @example(bad_new=True)
    @example(bad_new=123)
    def test_non_str_new_speaker_always_raises_value_error(self, bad_new):
        entries = [{"speaker": "Alice", "text": "Alice stepped forward."}]
        snapshot = copy.deepcopy(entries)
        with self.assertRaises(ValueError):
            speaker_repair.apply_speaker_selections(
                entries,
                [{"entry_number": 1, "expected_speaker": "Alice", "new_speaker": bad_new}],
            )
        self.assertEqual(snapshot, entries)

    @given(bad_entries=_NON_LIST_CONTAINERS)
    def test_non_list_entries_always_raises_value_error(self, bad_entries):
        with self.assertRaises(ValueError):
            speaker_repair.apply_speaker_selections(bad_entries, [])
        with self.assertRaises(ValueError):
            speaker_repair.build_speaker_review(bad_entries)

    @given(
        rows=st.lists(
            st.fixed_dictionaries({
                "speaker": _SPEAKER_NAME,
                "text": _SAFE_TEXT,
            }),
            min_size=1,
            max_size=12,
        ),
        targets=st.lists(st.tuples(st.integers(1, 12), _SPEAKER_NAME), max_size=12),
    )
    def test_valid_selections_preserve_immutability_and_exact_change_records(self, rows, targets):
        snapshot = copy.deepcopy(rows)
        seen = set()
        selections = []
        for idx, new_speaker in targets:
            if idx <= len(rows) and idx not in seen:
                seen.add(idx)
                selections.append({
                    "entry_number": idx,
                    "expected_speaker": rows[idx - 1]["speaker"],
                    "new_speaker": new_speaker,
                })
        result = speaker_repair.apply_speaker_selections(rows, selections)
        self.assertEqual(snapshot, rows)
        self.assertEqual(len(rows), len(result["entries"]))
        expected_changes = []
        selected_map = {item["entry_number"]: item["new_speaker"] for item in selections}
        for pos, (before_row, after_row) in enumerate(zip(snapshot, result["entries"], strict=True), start=1):
            if pos in selected_map:
                self.assertEqual(selected_map[pos], after_row["speaker"])
                self.assertEqual(before_row["text"], after_row["text"])
            else:
                self.assertEqual(before_row, after_row)
        for item in selections:
            before_speaker = snapshot[item["entry_number"] - 1]["speaker"]
            if item["new_speaker"] != before_speaker:
                expected_changes.append({
                    "entry_number": item["entry_number"],
                    "before": before_speaker,
                    "after": item["new_speaker"],
                })
        self.assertEqual(expected_changes, result["changes"])
        self.assertTrue(all(type(change["entry_number"]) is int for change in result["changes"]))

    @given(
        rows=st.lists(
            st.one_of(
                _ARBITRARY_JSON_VALUE,
                st.fixed_dictionaries({"speaker": _ARBITRARY_JSON_VALUE, "text": _ARBITRARY_JSON_VALUE}),
            ),
            max_size=15,
        )
    )
    def test_build_speaker_review_tolerates_arbitrary_row_shapes(self, rows):
        candidates = speaker_repair.build_speaker_review(rows)
        self.assertIsInstance(candidates, list)
        for item in candidates:
            self.assertIs(type(item["entry_number"]), int)
            self.assertGreaterEqual(item["entry_number"], 1)
            self.assertLessEqual(item["entry_number"], len(rows))
            self.assertIsInstance(item["current_speaker"], str)
            self.assertTrue(item["current_speaker"])
            self.assertIsInstance(item["text"], str)
            for ctx_key in ("previous", "next"):
                ctx = item[ctx_key]
                if ctx is not None:
                    self.assertIs(type(ctx["entry_number"]), int)
                    self.assertTrue(ctx["speaker"] is None or isinstance(ctx["speaker"], str))
                    self.assertTrue(ctx["text"] is None or isinstance(ctx["text"], str))


if __name__ == "__main__":
    unittest.main()

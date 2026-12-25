"""Hypothesis property tests for voice_profiler manifest locking and safe parsing (#4182)."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import tests.hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

from tests.test_voicelab_pipeline_scripts import voice_profiler
from voice_manifest import ADAPTER_ID_ALIASES_FILE

_SAFE_ID = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-",
    min_size=1,
    max_size=24,
).filter(lambda s: s not in (".", ".."))

_SAFE_VALUE = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-10**9, max_value=10**9),
    st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6),
    st.text(alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"), max_size=32),
)

_FINITE_FEATURE_FLOAT = st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1e4)

_VALID_FEATURES = st.fixed_dictionaries({
    "pitch_status": st.sampled_from(["measured", "unvoiced"]),
    "mean_f0": _FINITE_FEATURE_FLOAT,
    "std_f0": _FINITE_FEATURE_FLOAT,
    "mean_rms": _FINITE_FEATURE_FLOAT,
    "speaking_rate": _FINITE_FEATURE_FLOAT,
    "mean_centroid": _FINITE_FEATURE_FLOAT,
    "smoothness": _FINITE_FEATURE_FLOAT,
    "flatness": _FINITE_FEATURE_FLOAT,
})

_NON_STRING_DATASET_ID = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-10**6, max_value=10**6),
    st.floats(allow_nan=False, allow_infinity=False),
    st.lists(st.text(max_size=8), max_size=4),
    st.dictionaries(st.text(max_size=8), st.integers(), max_size=4),
)


_EXAMPLE_FEATURES = {
    "pitch_status": "measured",
    "mean_f0": 135.0,
    "std_f0": 18.0,
    "mean_rms": 0.04,
    "speaking_rate": 3.5,
    "mean_centroid": 1900.0,
    "smoothness": 0.42,
    "flatness": 0.03,
}


class VoiceProfilerPropertyTests(unittest.TestCase):
    @example(
        other_ids=["concurrent_voice"],
        target_id="v1",
        renamed_id=None,
        delete_target=False,
        extra_field=7,
        features=_EXAMPLE_FEATURES,
        profile_text="Warm baritone.",
    )
    @example(
        other_ids=["v2"],
        target_id="v1",
        renamed_id="v1_renamed",
        delete_target=False,
        extra_field="kept",
        features=_EXAMPLE_FEATURES,
        profile_text="Warm baritone.",
    )
    @example(
        other_ids=["v_keep"],
        target_id="v1",
        renamed_id=None,
        delete_target=True,
        extra_field=None,
        features=_EXAMPLE_FEATURES,
        profile_text="Should not resurrect.",
    )
    @given(
        other_ids=st.lists(_SAFE_ID, min_size=0, max_size=6, unique=True),
        target_id=_SAFE_ID,
        renamed_id=st.one_of(st.none(), _SAFE_ID),
        delete_target=st.booleans(),
        extra_field=_SAFE_VALUE,
        features=_VALID_FEATURES,
        profile_text=st.one_of(
            st.none(),
            st.text(alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"), min_size=1, max_size=64),
        ),
    )
    def test_locked_commit_preserves_all_concurrent_edits_and_never_resurrects_deleted_rows(
        self, other_ids, target_id, renamed_id, delete_target, extra_field, features, profile_text
    ):
        # Ensure unique, non-colliding IDs across other rows, target, and optional rename target.
        used = {target_id.casefold()}
        clean_others = []
        for oid in other_ids:
            if oid.casefold() not in used:
                used.add(oid.casefold())
                clean_others.append(oid)
        if renamed_id is not None and renamed_id.casefold() in used:
            renamed_id = None

        target_snapshot = {"id": target_id, "dataset_id": "narrator_test_book", "zip_source": "t.zip"}
        live_rows = [
            {"id": oid, "dataset_id": f"ds_{idx}", "custom": idx}
            for idx, oid in enumerate(clean_others)
        ]
        aliases = {}
        final_target_id = target_id
        if not delete_target:
            live_target = copy.deepcopy(target_snapshot)
            live_target["concurrent_meta"] = extra_field
            if renamed_id is not None:
                live_target["id"] = renamed_id
                live_target["previous_ids"] = [target_id]
                aliases[target_id] = renamed_id
                final_target_id = renamed_id
            live_rows.insert(len(live_rows) // 2, live_target)
        elif renamed_id is not None:
            aliases[target_id] = renamed_id

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(live_rows), encoding="utf-8")
            if aliases:
                (root / ADAPTER_ID_ALIASES_FILE).write_text(
                    json.dumps({"version": 1, "aliases": aliases}), encoding="utf-8"
                )
            before_bytes = manifest_path.read_bytes()

            committed = voice_profiler.apply_profile_manifest_update(
                str(manifest_path),
                target_snapshot,
                features,
                profile_text,
            )
            saved = voice_profiler.get_safe_voice_manifest(str(manifest_path))

            if delete_target:
                self.assertFalse(committed)
                self.assertEqual(before_bytes, manifest_path.read_bytes())
                self.assertEqual(clean_others, [row["id"] for row in saved])
            else:
                self.assertTrue(committed)
                saved_by_id = {row["id"]: row for row in saved}
                self.assertEqual(len(clean_others) + 1, len(saved))
                for idx, oid in enumerate(clean_others):
                    self.assertEqual({"id": oid, "dataset_id": f"ds_{idx}", "custom": idx}, saved_by_id[oid])
                updated_row = saved_by_id[final_target_id]
                self.assertEqual(extra_field, updated_row["concurrent_meta"])
                self.assertEqual(features, updated_row["voice_features"])
                if profile_text is not None:
                    self.assertEqual(profile_text, updated_row["voice_profile"])
                else:
                    self.assertNotIn("voice_profile", updated_row)

    @example(dataset_id=123)
    @example(dataset_id=None)
    @example(dataset_id="narrator_jane_q_public_example_book_b012345678_char1_vol01")
    @given(
        dataset_id=st.one_of(
            _NON_STRING_DATASET_ID,
            st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=80),
        )
    )
    def test_dataset_identity_parsers_never_crash_on_arbitrary_or_non_string_inputs(self, dataset_id):
        narrator, title, asin = voice_profiler.get_dataset_identity(dataset_id)
        self.assertIsInstance(narrator, str)
        self.assertIsInstance(title, str)
        self.assertTrue(asin is None or isinstance(asin, str))
        self.assertEqual(narrator, voice_profiler.parse_narrator_name(dataset_id))
        self.assertEqual(title, voice_profiler.parse_book_title(dataset_id))
        row = voice_profiler.profile_csv_row({
            "id": "prop",
            "dataset_id": dataset_id,
            "voice_profile": "Measured baritone",
            "voice_features": {"mean_f0": 140.0, "std_f0": 15.0, "speaking_rate": 3.5},
        })
        self.assertIsNotNone(row)
        self.assertEqual(narrator, row["narrator"])

    @example(depth=100)
    @example(depth=101)
    @given(depth=st.integers(min_value=2, max_value=140))
    def test_manifest_json_depth_bound_is_exact_at_max_manifest_json_depth(self, depth):
        # Construct [{"nested": [[[...]]]}] with total container nesting depth == `depth`.
        # Outer list = 1, dict = 2, so add (depth - 2) nested lists inside "nested".
        inner = "0"
        for _ in range(depth - 2):
            inner = f"[{inner}]"
        raw = f'[{{"id": "d", "nested": {inner}}}]'.encode("utf-8")
        if depth <= voice_profiler.MAX_MANIFEST_JSON_DEPTH:
            parsed = voice_profiler._loads_safe_json(raw, "manifest")
            self.assertEqual("d", parsed[0]["id"])
        else:
            with self.assertRaisesRegex(ValueError, "nesting depth"):
                voice_profiler._loads_safe_json(raw, "manifest")

    @example(bad_key="mean_f0", bad_val=float("nan"))
    @example(bad_key="mean_rms", bad_val=float("inf"))
    @given(
        bad_key=st.sampled_from([
            "mean_f0", "std_f0", "mean_rms", "speaking_rate", "mean_centroid", "smoothness", "flatness"
        ]),
        bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    )
    def test_non_finite_voice_features_are_always_refused_before_write(self, bad_key, bad_val):
        self.assertFalse(math.isfinite(bad_val))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            original = '[{"id": "v1"}]'
            path.write_text(original, encoding="utf-8")
            features = {
                "pitch_status": "measured",
                "mean_f0": 130.0,
                "std_f0": 15.0,
                "mean_rms": 0.04,
                "speaking_rate": 3.5,
                "mean_centroid": 1800.0,
                "smoothness": 0.4,
                "flatness": 0.03,
                bad_key: bad_val,
            }
            with self.assertRaises(ValueError):
                voice_profiler.apply_profile_manifest_update(str(path), {"id": "v1"}, features, "Profile")
            self.assertEqual(original, path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

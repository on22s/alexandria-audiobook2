"""Hypothesis property tests for voice dataset merge safety."""
import json
import os
from pathlib import Path
import tempfile
import unittest
import zipfile

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - installs shared profile
from tests.test_voice_dataset_merge import (
    _fit_utf8_zip_name,
    _make_sample_wav,
    _max_safe_filename_bytes,
)
import voice_dataset_merge
from voice_dataset_merge import get_source_records, is_reusable_merge, merge_voice_datasets

_JSON_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=20),
)
_NON_DICT_JSON = st.one_of(
    _JSON_SCALARS,
    st.lists(_JSON_SCALARS, max_size=5),
)
_BAD_PATH_VALUES = st.one_of(
    st.integers(),
    st.booleans(),
    st.lists(st.text(max_size=8), max_size=3),
    st.dictionaries(st.text(max_size=4), st.integers(), max_size=2),
    st.sampled_from(["", "   ", "../evil.wav", "/abs.wav", "train/../evil.wav",
                     "C:/abs.wav", "train\\a.wav", "a\x00b.wav"]),
)
_SAFE_NAME_CHARS = st.sampled_from(
    list("abcdefghijklmnopqrstuvwxyz0123456789-_") + ["é", "語", "д"]
)



class VoiceDatasetMergePropertyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wav = _make_sample_wav(200.0)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.shared_root = Path(cls._tmp.name)
        cls.source = cls.shared_root / "prop_source.zip"
        with zipfile.ZipFile(cls.source, "w") as archive:
            archive.writestr("train/a.wav", cls.wav)
            archive.writestr("metadata.jsonl", json.dumps({"audio_filepath": "train/a.wav", "text": "Property line."}) + "\n")
            archive.writestr("ref.wav", cls.wav)
        cls.sources = get_source_records([cls.source])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_property_tests_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(
            __import__(__name__, fromlist=["VoiceDatasetMergePropertyTests"])
        )
        self.assertTrue(configured)
        for name, item_settings in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, item_settings, name)

    @given(st.text(alphabet=_SAFE_NAME_CHARS, min_size=1, max_size=260))
    @example("a" * 245)
    @example("b" * 251)
    def test_property_valid_destination_names_up_to_os_limit_merge_and_reuse(self, raw_stem):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = _fit_utf8_zip_name(raw_stem, _max_safe_filename_bytes(root))
            destination = root / name
            result = merge_voice_datasets([self.source], destination)
            self.assertEqual("merged", result["status"])
            self.assertEqual([], list(root.glob(".*.tmp")))
            self.assertEqual("reused", merge_voice_datasets([self.source], destination)["status"])

    @given(st.one_of(
        _NON_DICT_JSON.map(json.dumps),
        _BAD_PATH_VALUES.map(lambda v: json.dumps({"audio_filepath": v, "text": "hi"})),
        _BAD_PATH_VALUES.filter(lambda v: v != "").map(
            lambda v: json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": v})),
    ))
    @example("[1, 2, 3]")
    @example(json.dumps({"audio_filepath": "train/a.wav", "text": "hi", "ref_audio": ["x"]}))
    def test_property_malformed_jsonl_rows_always_raise_value_error(self, row_line):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_source = root / "bad.zip"
            destination = root / "merged.zip"
            destination.write_bytes(b"prior")
            with zipfile.ZipFile(bad_source, "w") as archive:
                archive.writestr("metadata.jsonl", row_line + "\n")
                archive.writestr("train/a.wav", self.wav)
            with self.assertRaises(ValueError) as caught:
                merge_voice_datasets([bad_source], destination)
            self.assertIs(type(caught.exception), ValueError)
            self.assertEqual(b"prior", destination.read_bytes())
            self.assertEqual([], list(root.glob(".*.tmp")))

    @given(st.one_of(
        _NON_DICT_JSON.map(lambda v: json.dumps(v).encode("utf-8")),
        st.binary(max_size=64),
        st.dictionaries(st.text(max_size=10), _NON_DICT_JSON, max_size=5).map(lambda d: json.dumps(d).encode("utf-8")),
    ))
    @example(b"[]")
    @example(b'{"broken": "\xff"}')
    def test_property_malformed_manifests_never_crash_is_reusable_merge(self, manifest_bytes):
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "manifest.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("merge_manifest.json", manifest_bytes)
            self.assertFalse(is_reusable_merge(archive_path, self.sources))



if __name__ == '__main__':
    unittest.main()

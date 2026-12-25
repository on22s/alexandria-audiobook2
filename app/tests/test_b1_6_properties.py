"""Hypothesis property tests for Wave B1-6 (#3684, #3683, #4107, #3842)."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import generate_personas as gp
import routers.voices as voices
from tests import hypothesis_profile  # noqa: F401 - installs shared profile
import voice_candidates

JSON_SEEDS = st.one_of(
    st.integers(min_value=-1000, max_value=10**12),
    st.booleans(),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=24),
    st.none(),
    st.lists(st.integers(min_value=-5, max_value=5), max_size=3),
)

NON_DICT_VALUES = st.one_of(
    st.integers(min_value=-100, max_value=1000),
    st.booleans(),
    st.text(max_size=20),
    st.lists(st.integers(min_value=0, max_value=10), max_size=3),
    st.none(),
    st.floats(allow_nan=False, allow_infinity=False),
)


class B16PropertyTests(unittest.TestCase):
    @given(value=JSON_SEEDS)
    @example(value=-2)
    @example(value="-2")
    @example(value="\u0667")
    @example(value=True)
    @example(value=False)
    @example(value="9" * 5000)
    @example(value="-0")
    @example(value=-1)
    def test_property_voice_seed_rule_matches_across_router_and_candidates(self, value):
        valid = voice_candidates.is_valid_voice_seed(value)
        refused_in_candidates = "seed" in voice_candidates.get_refused_fields({"seed": value})
        self.assertEqual(not valid, refused_in_candidates)

        card = {"type": "custom", "voice": "Ryan", "seed": 5}
        if type(value) is int and value == 5:
            card["seed"] = 6
        try:
            voices.get_validated_voice_changes("ALICE", card, {**card, "seed": value})
            refused_in_router = False
        except HTTPException:
            refused_in_router = True
        self.assertEqual(not valid, refused_in_router)

    @given(value=JSON_SEEDS)
    @example(value="abc")
    @example(value=None)
    @example(value="")
    @example(value=" 7 ")
    @example(value=7.9)
    @example(value=True)
    @example(value=-2)
    @example(value="-2")
    @example(value="\u0667")
    def test_property_get_played_seed_always_yields_valid_seed(self, value):
        played = voice_candidates.get_played_seed({"seed": value})
        self.assertTrue(voice_candidates.is_valid_voice_seed(played))
        if voice_candidates.is_valid_voice_seed(value):
            self.assertEqual(value, played)
            self.assertIs(type(value), type(played))
        else:
            try:
                expected_int = int(value)
            except (TypeError, ValueError, OverflowError):
                expected_int = -1
            self.assertEqual(expected_int if expected_int >= 0 else -1, played)
            self.assertIs(int, type(played))

    @given(bad_versions=NON_DICT_VALUES, concurrent=st.booleans())
    @example(bad_versions=123, concurrent=False)
    @example(bad_versions=123, concurrent=True)
    @example(bad_versions=["bad"], concurrent=False)
    @example(bad_versions=None, concurrent=False)
    def test_property_save_generated_voice_config_survives_non_dict_versions(self, bad_versions, concurrent):
        v1 = {"type": "clone", "ref_audio": "designed_voices/v1.wav",
              "ref_text": "Hello.", "description": "Warm."}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice_config.json"
            if concurrent:
                initial = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": {}}}
                disk = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": bad_versions}}
            else:
                initial = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": bad_versions}}
                disk = initial
            path.write_text(json.dumps(disk), encoding="utf-8")
            generated = {"ALICE": {"type": "custom", "voice": "Ryan", "versions": {"v1": dict(v1)}}}
            merged = gp.save_generated_voice_config(str(path), generated, initial, ["ALICE"], {})
            if concurrent and bad_versions is not None:
                self.assertEqual(bad_versions, merged["ALICE"]["versions"])
            else:
                self.assertIsInstance(merged["ALICE"]["versions"], dict)
                self.assertEqual(v1, merged["ALICE"]["versions"]["v1"])

    @given(bad_card=NON_DICT_VALUES)
    @example(bad_card="text")
    @example(bad_card=123)
    @example(bad_card=["bad"])
    @example(bad_card=None)
    def test_property_get_selected_speakers_new_only_survives_non_dict_card(self, bad_card):
        script = [{"speaker": "PIP", "text": "Hi."}, {"speaker": "BOB", "text": "Yo."}]
        options = SimpleNamespace(new_only=True, speaker="", speakers="")
        selected = gp.get_selected_speakers(script, {"PIP": bad_card}, options, {})
        self.assertEqual(["PIP", "BOB"], selected)

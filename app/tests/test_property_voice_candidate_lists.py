"""Only null and lists are valid saved candidate collections (#3865)."""
import sys

from hypothesis import example, given, strategies as st

from routers import voices
from tests import hypothesis_profile
from tests.test_replaced_voices_stay import BASS, TENOR, VoiceCase
from tests.test_voice_collisions import api_client


class CandidateListTests(VoiceCase):
    @example(5)
    @example({})
    @example(False)
    @example("")
    @given(st.booleans() | st.integers() | st.text(max_size=12) | st.dictionaries(st.text(max_size=5), st.integers(), max_size=3))
    def test_adding_never_replaces_a_malformed_candidate_collection(self, value):
        before = self.write_book({"ANNA": {**BASS, "candidates": value}}, ["ANNA"])
        with api_client(voices.router) as client:
            response = client.post("/api/voices/ANNA/candidates", json={"candidate_id": "new", "config": TENOR})
        self.assert_refused(response, "error.voice.candidates_damaged", character="ANNA", file="voice_config.json")
        self.assertEqual(before, self.config.read_bytes())

    def test_the_shared_profile_is_in_force(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS], list(configured.values()))

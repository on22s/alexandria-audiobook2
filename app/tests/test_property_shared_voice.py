"""Rules for a script spelling that several saved cards could speak for (#3698).

`tts.get_voice_config_key` answers for the renderer, the Editor, the previews and the
audio reset. `voice_collisions.is_one_voice` answers for the check before audio starts.
Both must agree, or the page starts a line that then has no voice.
Synthetic names only. Deterministic and bounded for CI: `tests/hypothesis_profile.py`.
"""
import sys
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from speaker_identity import get_main_speaker_identity_key, get_speaker_identity_key
import tts
from voice_collisions import is_one_voice

NAMES = ("JOSE", "Jose", "José", "JOSÉ", "Jo se", "ANN ABELL", "ANNA BELL", "NARRATOR", "Narrator")
THIRD = ("jose", "josé", "anna bell", "narrator")
SPEAKERS = NAMES + THIRD * 2 + ("ZOE", "", "\u200b")
LINES = range(4)


def get_only_match(speaker, voices):
    """The lookup before #3698: an exact name, or the only card with its key."""
    if speaker in voices:
        return speaker
    for get_key in (get_main_speaker_identity_key, get_speaker_identity_key):
        matches = [name for name in voices if get_key(speaker) and get_key(name) == get_key(speaker)]
        if len(matches) == 1:
            return matches[0]
    return speaker


@st.composite
def cards(draw):
    kind = draw(st.sampled_from(("custom",) * 6 + ("clone", "clone", "alias", "empty", "damaged")))
    if kind in ("empty", "damaged"):
        return {} if kind == "empty" else draw(st.sampled_from(("text", ["Eric"], 5)))
    if kind == "alias":
        return {"alias_of": draw(st.sampled_from(NAMES))}
    card = ({"type": "custom", "voice": draw(st.sampled_from(("Eric",) * 5 + ("Ryan",)))} if kind == "custom"
            else {"type": "clone", "ref_audio": "designed_voices/a.wav"})
    card["seed"] = draw(st.integers(0, 3))
    if draw(st.integers(0, 3)) == 3:
        card["versions"] = {"older": {"type": "custom", "voice": "Dylan"}}
        card["version_timeline"] = [
            {"from_index": line, "version_id": version} for line, version in draw(st.lists(
                st.tuples(st.sampled_from(LINES), st.sampled_from(("older", None))), max_size=2))]
    return card


# Half of the casts have several cards for one person, the case of #3698. A free draw of names seldom gives it.
CASTS = (st.dictionaries(st.sampled_from(NAMES), cards(), max_size=5)
         | st.dictionaries(st.sampled_from(NAMES[:4]), cards(), min_size=2, max_size=3))
ERIC = {"type": "custom", "voice": "Eric"}
LATER = {**ERIC, "versions": {"older": {"type": "custom", "voice": "Dylan"}},
         "version_timeline": [{"from_index": 2, "version_id": "older"}]}
# Dylan speaks from line 1 on, and in BRIEF on line 1 only. The renderer sorts the points, so their order in the file says nothing.
LONG = {**LATER, "version_timeline": [{"from_index": 1, "version_id": "older"}]}
BRIEF = {**LATER, "version_timeline": [{"from_index": 2, "version_id": None}, {"from_index": 1, "version_id": "older"}]}


class SharedVoiceTests(unittest.TestCase):
    @given(voices=CASTS, speaker=st.sampled_from(SPEAKERS))
    def test_a_spelling_that_had_a_card_keeps_it(self, voices, speaker):
        before = get_only_match(speaker, voices)
        if before in voices:
            self.assertEqual(before, tts.get_voice_config_key(speaker, voices))

    @example(voices={"JOSE": ERIC, "Jose": {**ERIC, "seed": 3}}, speaker="jose")
    @example(voices={"JOSE": LATER, "Jose": ERIC}, speaker="jose")
    @example(voices={"JOSE": BRIEF, "Jose": LONG}, speaker="jose")
    @example(voices={"ANN ABELL": ERIC, "ANNA BELL": ERIC}, speaker="anna bell")
    @given(voices=CASTS, speaker=st.sampled_from(SPEAKERS))
    def test_cards_speak_for_a_spelling_when_they_have_one_voice(self, voices, speaker):
        found = tts.get_voice_config_key(speaker, voices)
        self.assertEqual(found, tts.get_voice_config_key(speaker, dict(reversed(voices.items()))))
        if get_only_match(speaker, voices) in voices:
            return
        candidates = [name for name in voices if get_speaker_identity_key(speaker)
                      and get_speaker_identity_key(name) == get_speaker_identity_key(speaker)]
        closest = [name for name in candidates if get_main_speaker_identity_key(name) == get_main_speaker_identity_key(speaker)]
        usable = [[name for name in names if all(tts.get_voice_sound(voices, name, line) for line in LINES)]
                  for names in (closest, candidates)]
        one_voice = [all(len({tts.get_voice_sound(voices, name, line) for name in names} - {None}) < 2 for line in LINES)
                     for names in (closest, candidates)]
        self.assertEqual(one_voice, [is_one_voice(voices, names) for names in (closest, candidates)])
        self.assertIn(found, next((names for names, same in zip(usable, one_voice, strict=True) if names and same), [speaker]))

    @example(voices={"JOSE": LATER, "Jose": LATER}, speaker="jose")
    @given(voices=CASTS, speaker=st.sampled_from(SPEAKERS))
    def test_the_resolved_line_names_the_same_card(self, voices, speaker):
        for line in LINES:
            try:
                name, resolved, _ = tts.get_chunk_render_voice_selection(voices, speaker, {}, line)
                speaking = tts.get_render_speaker(speaker, voices, resolved)
            except tts.VoiceAliasResolutionError:
                continue  # a loop of aliases, or a damaged card: the line is refused by name
            self.assertEqual(name, speaking)

    def test_the_shared_profile_is_in_force(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()

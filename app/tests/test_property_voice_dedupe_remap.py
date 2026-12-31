"""The second try of a speaker join: which card stays so that a line gets its voice back (#4647, #4792).

A join can leave a line without a voice. `_remapped_voice_config` then keeps one more joined card, as long as no other
line loses a voice that somebody chose and no person gets two voices. Every property here draws the names, the voices
and the line numbers, and checks what each line is heard with.
"""
import copy
import sys
import unittest

from hypothesis import example, given, strategies as st

import cliff_speaker_dedupe as dedupe
from tests import hypothesis_profile
from tests import test_voice_config_remap as remap
from utils import character_voice_seed

HELPER = remap.ChosenVoiceTests()
EMPTY_CLONE = remap.ChosenVoiceTests.EMPTY_CLONE
MISSING = {"alias_of": "Missing"}
# Invented names. Two of them never belong to one person.
NAMES = ("Mara", "Tomas Reed", "Łucja", "Zoë", "アヤ", "王明", "Олег", "Ελένη", "राज", "علي")
VOICES = ("Dylan", "Eric", "Ryan", "Serena", "Vivian")
names, voices = st.permutations(NAMES), st.permutations(VOICES)
leads = st.integers(0, 3)


def get_preset(voice, seed=42):
    return {"type": "custom", "voice": voice, "seed": seed}


def get_changes(*changes):
    """-> the card fields for (line, saved state) pairs."""
    return {"versions": {f"v{number}": state for number, (_, state) in enumerate(changes)},
            "version_timeline": [{"from_index": line, "version_id": f"v{number}"} for number, (line, _) in enumerate(changes)]}


def get_heard_lines(cards, mapping, speakers, silent_names=()):
    """Join the names of a script with one line for each speaker. -> what each line is heard with.

    `silent_names` are in the edited script's list of speakers, but have no line."""
    rows = [{"speaker": mapping.get(name, name), "text": f"Line number {index}."} for index, name in enumerate(speakers)]
    before = copy.deepcopy(cards)
    saved, _ = dedupe._remapped_voice_config(
        cards, mapping, original_speakers=set(speakers), reviewed_entries=rows,
        remaining_speakers={row["speaker"] for row in rows} | set(silent_names))
    assert cards == before, "a join must not change the cards that it was given"
    return [HELPER.get_heard(saved, row["speaker"], index) for index, row in enumerate(rows)]


class VoiceRetryProperties(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(found)
        for name, settings in found.items():
            self.assertIs(settings, hypothesis_profile.ACTIVE_SETTINGS, name)

    def get_borrowed_voice_that_breaks(self, people, sounds, lead):
        """The captain borrows the skipper's voice, which breaks on the last line. Only the card of a third name still works.

        -> the cards, the join of both names into the captain, and the speakers. The first try leaves the last line silent."""
        captain, skipper, third, other, *_ = people
        speakers = (captain, other) * lead + (captain, other, third, other, skipper, other, skipper)
        cards = {skipper: {**get_preset(sounds[0]), **get_changes((2 * lead + 6, MISSING))}, captain: {"alias_of": skipper},
                 third: get_preset(sounds[0], 7), other: get_preset(sounds[1])}
        return cards, {skipper: captain, third: captain}, speakers

    @given(names, voices, leads)
    def test_a_listed_speaker_without_lines_changes_nothing(self, people, sounds, lead):
        cards, mapping, speakers = self.get_borrowed_voice_that_breaks(people, sounds, lead)
        captain, other = sounds[0], sounds[1]
        expected = [captain, other] * lead + [captain, other, captain, other, captain, other, captain]
        self.assertEqual(expected, get_heard_lines(cards, mapping, speakers))
        self.assertEqual(expected, get_heard_lines(cards, mapping, speakers, silent_names=people[4:6]))

    @given(names, voices, leads, st.booleans())
    def test_a_person_with_two_saved_cards_and_one_spelling_in_the_script_changes_nothing(self, people, sounds, lead, card_for_spelling):
        """The unused spellings have two voices. The spelling in the script has a card, or generation cannot pick one of the two."""
        cards, mapping, speakers = self.get_borrowed_voice_that_breaks(people, sounds, lead)
        cards.update({"BEA": get_preset(sounds[2]), "bea": get_preset(sounds[3])})
        if card_for_spelling:
            cards["Bea"] = get_preset(sounds[4])
        heard = get_heard_lines(cards, mapping, (*speakers, "Bea"))
        self.assertEqual(get_heard_lines(cards, mapping, speakers), heard[:-1])
        self.assertEqual(sounds[0], heard[-2])
        self.assertEqual(sounds[4] if card_for_spelling else None, heard[-1])

    @given(names, voices, st.booleans())
    def test_a_person_who_had_two_voices_already_excuses_no_other_one(self, people, sounds, with_divided_person):
        """Mary and MARY are one person. Without the rule, a card that stays gives Mary another voice than MARY."""
        host, hill, dale, *_ = people
        cards = {host: {**get_preset(sounds[0]), **get_changes((5, EMPTY_CLONE))}, "Mary": {"alias_of": hill}, "MARY": {"alias_of": dale},
                 hill: get_preset(sounds[1]), dale: get_preset(sounds[1])}
        speakers = ("Mary", host, "MARY", hill, "Mary", dale, "Mary", host)
        if with_divided_person:
            cards.update({"Ann": get_preset(sounds[2]), "ANN": get_preset(sounds[3])})
            speakers += ("Ann", "ANN")
        heard = get_heard_lines(cards, {hill: host, dale: host}, speakers)
        self.assertEqual(1, len({heard[line] for line in (0, 2, 4, 6)}), heard)
        if with_divided_person:
            self.assertEqual([sounds[2], sounds[3]], heard[-2:])

    @given(names, voices)
    def test_a_card_may_stay_when_it_ends_the_two_voices_of_a_person(self, people, sounds):
        """The first try gives Tom the voice of Rose and leaves TOM an unfinished recording. One card that stays gives both the same voice."""
        rose, trio, *_ = people
        cards = {"Hub": {"alias_of": "HUB"}, "Tom": {"alias_of": "Hub"}, rose: get_preset(sounds[0]),
                 "TOM": {**EMPTY_CLONE, "versions": {"old": {"alias_of": "Hub"}}}, trio: get_preset(sounds[1]), "HUB": get_preset(sounds[1])}
        self.assertEqual([sounds[1]] * 2, get_heard_lines(cards, {"Hub": rose, trio: "TOM"}, ("Tom", "TOM")))

    @given(names, voices, st.integers(1, 3))
    def test_a_line_is_compared_with_the_voice_that_it_had_on_that_line(self, people, sounds, pairs):
        """The guest borrows the captain's voice only from the last line on, and has none before."""
        captain, skipper, third, other, guest, *_ = people
        last = 2 * pairs + 1
        cards = {skipper: MISSING, captain: {"alias_of": skipper}, third: get_preset(sounds[0]), other: get_preset(sounds[1]),
                 guest: {**MISSING, **get_changes((last, {"alias_of": captain}))}}
        self.assertEqual([sounds[1], sounds[0]] * pairs + [sounds[1], sounds[0]],
                         get_heard_lines(cards, {third: captain, skipper: captain}, (other, captain) * pairs + (other, guest)))

    @given(names, voices, leads)
    def test_only_a_voice_that_somebody_chose_holds_a_card_back(self, people, sounds, lead):
        """The page gives a character without a voice the first one of its list, with -1 or the seed of the name of its card."""
        captain, skipper, third, other, page, *_ = people
        start = 2 * lead
        speakers = (captain, other) * lead + (captain, other, third, other, skipper, other, skipper)
        for seed, chosen in ((-1, False), (str(character_voice_seed(page)), False), (character_voice_seed(captain), True), (5, True)):
            with self.subTest(seed=seed):
                cards = {page: get_preset("Aiden", seed), captain: {"alias_of": skipper}, third: get_preset(sounds[0]), other: get_preset(sounds[1]),
                         skipper: {**get_preset(sounds[2]), **get_changes((0, {"alias_of": page}), (start + 4, MISSING))}}
                heard = get_heard_lines(cards, {skipper: captain, third: captain}, speakers)
                self.assertEqual(["Aiden", "Aiden", None, None] if chosen else [sounds[0]] * 4, heard[start::2])

    @example(NAMES, VOICES, "late", 0)
    @given(names, voices, st.sampled_from(["late", None, 5, {}, {"from_index": "soon"}, {"from_index": None, "version_id": "v0"}]), st.integers(0, 2))
    def test_a_damaged_change_hides_no_change_that_comes_after_it(self, people, sounds, damaged, place):
        """The captain speaks with two chosen voices in turn. A card that stays would replace the second one on line 2."""
        captain, skipper, third, other, *_ = people
        cards = {skipper: {**get_preset(sounds[0]), **get_changes((2, get_preset(sounds[1])), (5, MISSING))},
                 captain: {"alias_of": skipper}, third: get_preset(sounds[0]), other: get_preset(sounds[2])}
        points = cards[skipper]["version_timeline"]
        lines = {0, 2, 5}
        self.assertEqual(sorted(lines), dedupe._get_take_change_lines(cards))
        points.insert(place, damaged)
        self.assertEqual(sorted(lines), dedupe._get_take_change_lines({}, cards))
        if isinstance(damaged, str):  # generation skips it, and the rest of the timeline still plays
            heard = get_heard_lines(cards, {skipper: captain, third: captain}, (captain, other, skipper, other, third, other, captain))
            self.assertEqual([sounds[0], sounds[1], sounds[1], None], heard[::2])


if __name__ == "__main__":
    unittest.main()

"""Casting library tags (#1532): keyword rules over persona descriptions, checked by hand.

Each expected value was read off the description by hand. The rejection cases are
the substring traps a careless matcher falls into ("female" contains "male",
"manly" contains "man", "her" inside "other"), so the rules must not regress to
substring matching.
"""
import importlib
import importlib.util
import re
import sys
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import casting_tags
from casting_tags import TEXTURE_VOCAB, TONE_VOCAB, get_age_tags, get_gender_tag, get_voice_tags
from tests import hypothesis_profile  # noqa: F401 (registers the shared profile)

ABEL = ("ABEL CARNEDAS should sound like: Young male; Bright, animated, cheerful delivery shifting quickly to "
        "flustered realization; Young male voice; Calm and slightly dry tone; Perplexed when dealing with reckless "
        "teammates; Enthusiastic; Academic; Encouraging; Pragmatic.")


class CastingTagTests(unittest.TestCase):
    def test_real_shaped_persona_description(self):
        tags = get_voice_tags(ABEL)
        self.assertEqual('Male', tags['gender'])
        self.assertEqual(['Young Adult'], tags['ages'])
        self.assertEqual(['cheerful', 'calm', 'academic'], tags['tones'])  # in the order they appear
        self.assertEqual([], tags['textures'])

    def test_gender_rules_and_their_traps(self):
        cases = {
            'An elderly woman with a warm, measured voice.': 'Female',
            'A gruff old man.': 'Male',
            'Androgynous, light and airy.': 'Ambiguous / mixed',
            'He speaks gently to his sister.': 'Ambiguous / mixed',  # both pronoun sets present
            'Neither male nor female; a hollow echo.': 'Ambiguous / mixed',
            'A female knight.': 'Female',             # "female" must not also count as "male"
            'A manly, booming bellow.': 'Not specified',  # "manly" is not "man"
            'Some other voice, crisp and clear.': 'Not specified',  # "other" holds "her"
            '': 'Not specified',
        }
        for description, expected in cases.items():
            with self.subTest(description=description):
                self.assertEqual(expected, get_gender_tag(description))

    def test_age_rules_keep_order_and_allow_several(self):
        cases = {
            'A young adult woman in her twenties.': ['Young Adult', 'Adult'],  # as the concept shows (A'DAL)
            'A middle-aged father, mature and steady.': ['Adult'],  # the concept also said Older / Elderly
            'An aged, frail scholar.': ['Older / Elderly'],  # "aged" on its own still counts
            'An ancient, ageless deity.': ['Ancient / Ageless'],
            'A little girl, childlike and bright.': ['Child'],
            'Teenaged boy, mature beyond his years.': ['Teen', 'Adult'],
            'An old woman, grey-haired and frail.': ['Older / Elderly'],
            'A crisp, clear narrator.': ['Not specified'],
            'Kidnapper with a cold voice.': ['Not specified'],  # "kid" only as a whole word
        }
        for description, expected in cases.items():
            with self.subTest(description=description):
                self.assertEqual(expected, get_age_tags(description))

    def test_tone_and_texture_match_whole_terms_including_hyphenated_ones(self):
        tags = get_voice_tags('Soft-spoken and matter-of-fact; a low-pitched, gravelly voice. Unsettling calm.')
        self.assertEqual(['soft-spoken', 'matter-of-fact', 'unsettling', 'calm'], tags['tones'])
        self.assertEqual(['low-pitched', 'gravelly'], tags['textures'])
        # Known-bad controls: terms inside longer words do not count.
        tags = get_voice_tags('Uncalmed, sharpened, warmly, coldness.')
        self.assertEqual([], tags['tones'])
        self.assertEqual([], tags['textures'])

    def test_vocabularies_match_the_concept_sizes(self):
        self.assertEqual(188, len(TONE_VOCAB))
        self.assertEqual(61, len(TEXTURE_VOCAB))
        self.assertEqual(len(TONE_VOCAB), len(set(TONE_VOCAB)))
        self.assertEqual(len(TEXTURE_VOCAB), len(set(TEXTURE_VOCAB)))

    def test_overlaps_repeats_and_terms_in_both_vocabularies(self):
        with patch.object(casting_tags, '_scan_regex', wraps=casting_tags._scan_regex) as fallback:
            tags = get_voice_tags('LOW voice; sharp heavy voice, singing voice. Natural_audiobook/voice! '
                                  'Melodious whispering. Heavy, low, sharp. 3calm warm2 soft-spoken.')
        self.assertEqual(importlib.util.find_spec('ahocorasick') is None, fallback.called)
        self.assertEqual(['sharp', 'singing', 'melodious', 'whispering', 'soft-spoken'], tags['tones'])
        self.assertEqual(['low', 'low voice', 'sharp', 'heavy', 'heavy voice', 'singing voice',
                          'natural', 'natural audiobook voice', 'melodious', 'whispering'], tags['textures'])

    def test_lazy_startup_and_cached_fallback_without_ahocorasick(self):
        with patch.dict(sys.modules):
            sys.modules.pop('casting_tags', None)
            sys.modules.pop('ahocorasick', None)
            with patch.object(re, 'compile', wraps=re.compile) as compile_pattern:
                fresh = importlib.import_module('casting_tags')
            compile_pattern.assert_not_called()
            self.assertNotIn('ahocorasick', sys.modules)
            self.assertEqual(0, fresh._matchers.cache_info().currsize)
            sys.modules['ahocorasick'] = None
            tags = fresh.get_voice_tags('LOW voice and sharp. Low-pitched, sharp.')
            self.assertEqual(['sharp'], tags['tones'])
            self.assertEqual(['low', 'low voice', 'sharp', 'low-pitched'], tags['textures'])
            self.assertIsNone(fresh._get_automaton())
            self.assertEqual(2, fresh._matchers.cache_info().currsize)
            self.assertEqual(tags, fresh.get_voice_tags('LOW voice and sharp. Low-pitched, sharp.'))
            self.assertEqual(2, fresh._matchers.cache_info().hits)

    @given(st.lists(st.tuples(
        st.sampled_from(TONE_VOCAB + TEXTURE_VOCAB + ('CALM', 'Low VOICE')),
        st.sampled_from(('', ' ', '-', '/', '4', 'x', '_', '\n', 'É', '—')),
    ).map(''.join), max_size=20).map(''.join))
    @example(' '.join(TONE_VOCAB + TEXTURE_VOCAB))
    @example('warm2éLOW—voice_calm sharp/low voice! warm calm-soft low')
    def test_matches_the_original_regexes(self, description):
        with patch.object(casting_tags, '_get_automaton', return_value=None):
            expected = get_voice_tags(description)
        self.assertEqual(expected, get_voice_tags(description))


if __name__ == '__main__':
    unittest.main()

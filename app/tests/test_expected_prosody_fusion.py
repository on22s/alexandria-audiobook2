import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from experiments import expected_prosody
from experiments.expected_prosody_fusion import (get_chinese_template,
                                                  get_japanese_template)
from tests import hypothesis_profile  # noqa: F401  (activates bounded CI profile)

_ONSET_CONSONANTS = (
    "", "n", "ny", "s", "k", "r", "t", "d", "sh", "ch", "ts",
    "h", "b", "p", "m", "y", "w", "g", "z", "j",
)
_VOWEL_MORAE = ("a", "i", "u", "e", "o", "A", "I", "U", "E", "O")
_STANDALONE_MORAE = ("N", "n:", "N:", "cl", "CL")

_MORA_STRATEGY = st.one_of(
    st.tuples(st.sampled_from(_ONSET_CONSONANTS), st.sampled_from(_VOWEL_MORAE)),
    st.tuples(st.just(""), st.sampled_from(_STANDALONE_MORAE)),
)


@st.composite
def _accent_phrases_strategy(draw):
    phrase_count = draw(st.integers(min_value=1, max_value=4))
    phrases = []
    for _ in range(phrase_count):
        morae = draw(st.lists(_MORA_STRATEGY, min_size=1, max_size=6))
        accent = draw(st.integers(min_value=0, max_value=len(morae)))
        phrases.append((morae, accent))
    return phrases


def _build_fullcontext_labels(phone_positions):
    """Build OpenJTalk-shaped full-context label strings from ``(phone, A)`` pairs."""
    padded = [("xx", None), ("xx", None), *phone_positions, ("xx", None), ("xx", None)]
    labels = []
    for index in range(2, len(padded) - 2):
        phone, position = padded[index]
        p1, p2 = padded[index - 2][0], padded[index - 1][0]
        n1, n2 = padded[index + 1][0], padded[index + 2][0]
        a_field = "xx" if position is None else str(position)
        labels.append(f"{p1}^{p2}-{phone}+{n1}={n2}/A:{a_field}+1+1/B:xx-xx_xx")
    return labels


def _run_japanese_accent(phone_positions):
    fake_openjtalk = SimpleNamespace(
        extract_fullcontext=lambda _text: _build_fullcontext_labels(phone_positions)
    )
    with patch.dict(sys.modules, {"pyopenjtalk": fake_openjtalk}):
        return expected_prosody.japanese_accent("fixture")


class ExpectedProsodyFusionTests(unittest.TestCase):
    def test_japanese_accent_templates_place_the_fall_after_the_nucleus(self):
        assert get_japanese_template([{"moras": 3, "accent": 2}]) == [0, 1, 0]
        assert get_japanese_template([{"moras": 3, "accent": 0}]) == [0, 1, 1]

    def test_chinese_templates_keep_canonical_directions(self):
        values = get_chinese_template("24")
        assert values[0] < values[4]
        assert values[5] > values[9]


class JapaneseAccentMoraFilterTests(unittest.TestCase):
    def test_consonant_onset_n_is_not_counted_as_a_mora(self):
        cases = {
            "sakana": (
                [("sil", None), ("s", -2), ("a", -2), ("k", -1), ("a", -1),
                 ("n", 0), ("a", 0), ("sil", None)],
                [{"moras": 3, "accent": 3}],
            ),
            "niku": (
                [("sil", None), ("n", -1), ("i", -1), ("k", 0), ("u", 0), ("sil", None)],
                [{"moras": 2, "accent": 2}],
            ),
            "nihongo": (
                [("sil", None), ("n", -3), ("i", -3), ("h", -2), ("o", -2),
                 ("N", -1), ("g", 0), ("o", 0), ("sil", None)],
                [{"moras": 4, "accent": 4}],
            ),
            "annai": (
                [("sil", None), ("a", -3), ("N", -2), ("n", -1), ("a", -1),
                 ("i", 0), ("sil", None)],
                [{"moras": 4, "accent": 4}],
            ),
            "onna": (
                [("sil", None), ("o", -2), ("N", -1), ("n", 0), ("a", 0), ("sil", None)],
                [{"moras": 3, "accent": 3}],
            ),
            "naninuneno": (
                [("sil", None), ("n", -2), ("a", -2), ("n", -1), ("i", -1),
                 ("n", 0), ("u", 0), ("n", 1), ("e", 1), ("n", 2), ("o", 2),
                 ("sil", None)],
                [{"moras": 5, "accent": 3}],
            ),
        }
        for name, (phones, expected) in cases.items():
            with self.subTest(word=name):
                self.assertEqual(expected, _run_japanese_accent(phones))

    def test_describe_reports_single_phrase_for_onset_n_word(self):
        labels = _build_fullcontext_labels([
            ("sil", None), ("s", -2), ("a", -2), ("k", -1), ("a", -1),
            ("n", 0), ("a", 0), ("sil", None),
        ])
        fake_openjtalk = SimpleNamespace(extract_fullcontext=lambda _text: labels)
        with patch.dict(sys.modules, {"pyopenjtalk": fake_openjtalk}):
            result = expected_prosody.describe("さかな", "ja")
        self.assertEqual(
            {"accent_phrases": [{"moras": 3, "accent": 3}],
             "phrase_count": 1, "accented": 1, "heiban": 0},
            result,
        )

    def test_moraic_nasals_devoiced_vowels_geminates_and_controls_are_counted(self):
        cases = {
            "shinbun_moraic_N": (
                [("sil", None), ("sh", -3), ("i", -3), ("N", -2), ("b", -1),
                 ("u", -1), ("N", 0), ("sil", None)],
                [{"moras": 4, "accent": 4}],
            ),
            "desu_devoiced_U": (
                [("sil", None), ("d", 0), ("e", 0), ("s", 1), ("U", 1), ("sil", None)],
                [{"moras": 2, "accent": 1}],
            ),
            "kiku_devoiced_I": (
                [("sil", None), ("k", -1), ("I", -1), ("k", 0), ("u", 0), ("sil", None)],
                [{"moras": 2, "accent": 2}],
            ),
            "shita_devoiced_I": (
                [("sil", None), ("sh", -1), ("I", -1), ("t", 0), ("a", 0), ("sil", None)],
                [{"moras": 2, "accent": 2}],
            ),
            "tsukue_devoiced_U": (
                [("sil", None), ("ts", -2), ("U", -2), ("k", -1), ("u", -1),
                 ("e", 0), ("sil", None)],
                [{"moras": 3, "accent": 3}],
            ),
            "sanpo_moraic_n_colon": (
                [("sil", None), ("s", -2), ("a", -2), ("n:", -1), ("p", 0),
                 ("o", 0), ("sil", None)],
                [{"moras": 3, "accent": 3}],
            ),
            "sanpo_moraic_N_colon": (
                [("sil", None), ("s", -2), ("a", -2), ("N:", -1), ("p", 0),
                 ("o", 0), ("sil", None)],
                [{"moras": 3, "accent": 3}],
            ),
            "kippu_geminate_cl": (
                [("sil", None), ("k", -2), ("i", -2), ("cl", -1), ("p", 0),
                 ("u", 0), ("sil", None)],
                [{"moras": 3, "accent": 3}],
            ),
            "gakkou_geminate_cl": (
                [("sil", None), ("g", -3), ("a", -3), ("cl", -2), ("k", -1),
                 ("o", -1), ("o", 0), ("sil", None)],
                [{"moras": 4, "accent": 4}],
            ),
            "kippu_uppercase_CL": (
                [("sil", None), ("k", -2), ("i", -2), ("CL", -1), ("p", 0),
                 ("u", 0), ("sil", None)],
                [{"moras": 3, "accent": 3}],
            ),
            "sakura_control": (
                [("sil", None), ("s", -2), ("a", -2), ("k", -1), ("u", -1),
                 ("r", 0), ("a", 0), ("sil", None)],
                [{"moras": 3, "accent": 3}],
            ),
            "nyanko_palatal_onset_and_moraic_N": (
                [("sil", None), ("ny", 0), ("a", 0), ("N", 1), ("k", 2),
                 ("o", 2), ("sil", None)],
                [{"moras": 3, "accent": 1}],
            ),
            "heiban_ignores_pau": (
                [("sil", None), ("k", -3), ("a", -3), ("m", -2), ("a", -2),
                 ("k", -1), ("a", -1), ("pau", 0), ("sil", None)],
                [{"moras": 3, "accent": 0}],
            ),
        }
        for name, (phones, expected) in cases.items():
            with self.subTest(case=name):
                self.assertEqual(expected, _run_japanese_accent(phones))

    @given(_accent_phrases_strategy())
    @example([([("s", "a"), ("k", "a"), ("n", "a")], 3)])
    @example([([("sh", "i"), ("", "N"), ("b", "u"), ("", "N")], 4)])
    @example([([("d", "e"), ("s", "U")], 1)])
    @example([([("k", "i"), ("", "cl"), ("p", "u")], 3)])
    @example([([("s", "a"), ("", "n:"), ("p", "o")], 3)])
    def test_mora_counts_and_accents_ignore_all_onset_consonants(self, phrases):
        phone_positions = [("sil", None)]
        expected = []
        prev_end = None
        for index, (morae, accent) in enumerate(phrases):
            if index:
                phone_positions.append(("pau", None))
            if accent > 0:
                start = 1 - accent
            else:
                start = 1 if prev_end is None else max(1, prev_end + 2)
            for offset, (onset, nucleus) in enumerate(morae):
                position = start + offset
                if onset:
                    phone_positions.append((onset, position))
                phone_positions.append((nucleus, position))
            prev_end = start + len(morae) - 1
            expected.append({"moras": len(morae), "accent": accent})
        phone_positions.append(("sil", None))
        self.assertEqual(expected, _run_japanese_accent(phone_positions))

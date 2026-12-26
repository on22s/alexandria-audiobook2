"""Property tests for issue #3914: accented tag names before a full stop.

All inputs are synthetic. Runs under ``tests.hypothesis_profile``.
"""
import sys
import unittest

from hypothesis import example, given, strategies as st

from pass_quality import get_attribution_tag_evidence, validate_attribution
from speaker_identity import get_person_key
from tests import hypothesis_profile

_ACCENTED_PAIRS = (
    ("José", "JOSE"),
    ("Jose\u0301", "JOSE"),
    ("Jose", "JOSÉ"),
    ("Josè", "JOSÉ"),
    ("María", "MARIA"),
    ("Sofía", "SOFIA"),
    ("René", "RENE"),
    ("Zoë", "ZOE"),
    ("Noël", "NOEL"),
    ("André", "ANDRE"),
    ("Élodie", "ELODIE"),
    ("Ángel", "ANGEL"),
    ("Ива\u0301н", "ИВАН"),
    ("ИВАН\u0301", "ИВАН"),
    ("Анна\u0301", "АННА"),
    ("Θεόδωρος", "ΘΕΟΔΩΡΟΣ"),
    ("Kılıç", "KILIC"),
    ("İbrahim", "IBRAHIM"),
    ("Jo-Ánn", "JO-ANN"),
    ("O'Néil", "O'NEIL"),
)

_DISTINCT_PAIRS = (
    ("Łukasz", "LUKASZ"),
    ("Øyvind", "OYVIND"),
    ("Đorđe", "DORDE"),
    ("カ", "ガ"),
)

_VERBS = ("said", "asked", "whispered", "replied")
_ABBREV_ACCENTED_CAST = (
    ("Gen", "GÉN"),
    ("Col", "CÓL"),
    ("Capt", "CÁPT"),
    ("Rev", "RÉV"),
    ("Prof", "PRÓF"),
)


class AccentedNamePeriodPropertyTests(unittest.TestCase):
    ROW = [{"type": "SPOKEN", "text": "Yes,"}]

    def test_uses_the_shared_profile(self):
        for item in hypothesis_profile.given_test_settings(sys.modules[__name__]).values():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item)

    @given(pair=st.sampled_from(_ACCENTED_PAIRS), verb=st.sampled_from(_VERBS))
    @example(pair=("José", "JOSE"), verb="said")
    @example(pair=("Ива\u0301н", "ИВАН"), verb="said")
    @example(pair=("Jose", "JOSÉ"), verb="said")
    def test_period_tag_matches_non_period_tag_for_accent_variant_cast_names(self, pair, verb):
        """A full stop after an accented whole cast name must agree with '!' (#3914)."""
        tag_name, cast_name = pair
        cast = {cast_name, "MIRA"}
        with_period = f"“Yes,” {verb} {tag_name}."
        with_bang = f"“Yes,” {verb} {tag_name}!"
        ev_period = dict(get_attribution_tag_evidence(self.ROW, with_period, cast, {}))
        ev_bang = dict(get_attribution_tag_evidence(self.ROW, with_bang, cast, {}))
        self.assertEqual({0: cast_name}, ev_bang)
        self.assertEqual(ev_bang, ev_period, (with_period, cast_name))
        wrong = validate_attribution(
            self.ROW, [{"n": 0, "speaker": "MIRA"}],
            source_text=with_period, known_names=cast)
        self.assertFalse(wrong["passed"], wrong)
        self.assertEqual(
            ["speaker_contradicts_source_tag"],
            [f["code"] for f in wrong["findings"]])

    @given(
        pair=st.sampled_from(_ACCENTED_PAIRS),
        surname=st.sampled_from(("VALE", "HUDDLE", "MARIA")),
    )
    @example(pair=("José", "JOSE"), surname="MARIA")
    @example(pair=("Ива\u0301н", "ИВАН"), surname="VALE")
    def test_partial_multiword_cast_name_still_blocked_before_period(self, pair, surname):
        """Partial multi-word cast names never satisfy the period guard."""
        tag_name, cast_first = pair
        cast = {f"{cast_first} {surname}", "MIRA"}
        source = f"“Yes,” said {tag_name}."
        self.assertEqual({}, dict(get_attribution_tag_evidence(self.ROW, source, cast, {})))

    @given(pair=st.sampled_from(_ABBREV_ACCENTED_CAST))
    @example(pair=("Gen", "GÉN"))
    def test_title_abbreviations_never_fold_onto_accented_cast_names(self, pair):
        """Title abbreviations like 'Gen.' stay blocked even if cast has 'GÉN'."""
        abbrev, accented_cast = pair
        source = f"“Yes,” says {abbrev}. Ben."
        self.assertEqual(
            {},
            dict(get_attribution_tag_evidence(self.ROW, source, {accented_cast, "BEN"}, {})))

    @given(pair=st.sampled_from(_DISTINCT_PAIRS))
    @example(pair=("Łukasz", "LUKASZ"))
    @example(pair=("カ", "ガ"))
    def test_non_accent_distinct_characters_never_fold_before_period(self, pair):
        """Distinct letters (Ł/Ø/Đ) and kana dakuten never match via accent fold."""
        tag_name, cast_name = pair
        self.assertNotEqual(get_person_key(tag_name), get_person_key(cast_name))
        source = f"“Yes,” said {tag_name}."
        self.assertEqual(
            {},
            dict(get_attribution_tag_evidence(self.ROW, source, {cast_name, "MIRA"}, {})))


if __name__ == "__main__":
    unittest.main()

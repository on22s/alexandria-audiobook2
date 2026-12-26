"""Regression tests for issue #3914: accented speaker tag before a full stop.

All fixtures are synthetic. This module intentionally does not import Hypothesis
so bare Python CI runs it without optional property-testing dependencies.
"""
import unittest

from pass_quality import (
    get_attribution_tag_evidence,
    get_attribution_tag_proofs,
    validate_attribution,
)


class AccentedNameBeforePeriodTests(unittest.TestCase):
    """Issue #3914: single-word accented tag before '.' matches whole cast names."""

    ROW = [{"type": "SPOKEN", "text": "Yes,"}]

    def test_issue_3914_reproducer_jose_matches_ascii_cast_before_period(self):
        cast = {"JOSE", "MIRA"}
        for source in (
            "“Yes,” said José.",
            "“Yes,” whispered José.",
            "“Yes,” said José!",
            "“Yes,” said José quietly.",
            "“Yes,” said Jose.",
            "“Yes,” said Jose\u0301.",
        ):
            with self.subTest(source=source):
                found = dict(get_attribution_tag_evidence(self.ROW, source, cast, {}))
                self.assertEqual({0: "JOSE"}, found)
                wrong = validate_attribution(
                    self.ROW, [{"n": 0, "speaker": "MIRA"}],
                    source_text=source, known_names=cast)
                self.assertFalse(wrong["passed"], wrong)
                self.assertEqual(
                    ["speaker_contradicts_source_tag"],
                    [f["code"] for f in wrong["findings"]])
                right = validate_attribution(
                    self.ROW, [{"n": 0, "speaker": "JOSE"}],
                    source_text=source, known_names=cast)
                self.assertTrue(right["passed"], right)

    def test_reverse_direction_plain_tag_matches_accented_cast_before_period(self):
        cast = {"JOSÉ", "MIRA"}
        source = "“Yes,” said Jose."
        self.assertEqual({0: "JOSÉ"}, dict(get_attribution_tag_evidence(self.ROW, source, cast, {})))
        wrong = validate_attribution(
            self.ROW, [{"n": 0, "speaker": "MIRA"}],
            source_text=source, known_names=cast)
        self.assertFalse(wrong["passed"], wrong)

    def test_cyrillic_greek_turkish_and_punctuated_accented_names_before_period(self):
        cases = (
            ("“Yes,” said Ива\u0301н.", {"ИВАН", "MIRA"}, "ИВАН"),
            ("“Yes,” said ИВАН\u0301.", {"ИВАН", "MIRA"}, "ИВАН"),
            ("“Yes,” said Θεόδωρος.", {"ΘΕΟΔΩΡΟΣ", "MIRA"}, "ΘΕΟΔΩΡΟΣ"),
            ("“Yes,” said Kılıç.", {"KILIC", "MIRA"}, "KILIC"),
            ("“Yes,” said İbrahim.", {"IBRAHIM", "MIRA"}, "IBRAHIM"),
            ("“Yes,” said Jo-Ánn.", {"JO-ANN", "MIRA"}, "JO-ANN"),
            ("“Yes,” said O'Néil.", {"O'NEIL", "MIRA"}, "O'NEIL"),
            ("“Yes,” said Jo\u00adsé.", {"JOSE", "MIRA"}, "JOSE"),
            ("“Yes,” said É1.", {"E1", "MIRA"}, "E1"),
        )
        for source, cast, expected in cases:
            with self.subTest(source=source, expected=expected):
                found = dict(get_attribution_tag_evidence(self.ROW, source, cast, {}))
                self.assertEqual({0: expected}, found)
                wrong = validate_attribution(
                    self.ROW, [{"n": 0, "speaker": "MIRA"}],
                    source_text=source, known_names=cast)
                self.assertFalse(wrong["passed"], wrong)

    def test_continuation_tag_with_accented_name_before_period(self):
        rows = [
            {"type": "SPOKEN", "text": "Yes,"},
            {"type": "SPOKEN", "text": "And now."},
        ]
        source = "“Yes,” said José. “And now.”"
        cast = {"JOSE", "MIRA"}
        found = dict(get_attribution_tag_evidence(rows, source, cast, {}))
        self.assertEqual({}, found)
        reply = [{"n": 0, "speaker": "JOSE"}, {"n": 1, "speaker": "MIRA"}]
        self.assertTrue(validate_attribution(
            rows, reply, source_text=source, known_names=cast)["passed"])
        exact = source.replace("José", "Jose")
        self.assertEqual({0: "JOSE", 1: "JOSE"}, get_attribution_tag_evidence(rows, exact, cast))

        # The paragraph check can read "Said" as the speaker's alias before
        # the verb "said". The bare reply still needs independent evidence.
        self.assertEqual(({}, {}), get_attribution_tag_proofs(
            [{"type": "SPOKEN", "text": "And now."}],
            "“Yes!” Said Said-Alí. “And now.”",
            {"SAID-ALI", "SAID", "MIRA"}, {"SAID": "SAID-ALI"}))

    def test_combining_stress_mark_alias_source_matches_main_key_before_period(self):
        # Main's pre-fold identity key already joins Ива́н / ИВАН́ onto ИВАН, so
        # even when ИВАН is an alias source, the period guard preserves parity
        # with main's key.
        cast = {"ИВАН", "MIRA"}
        aliases = {"ИВАН": "MIRA"}
        for source in ("“Yes,” said Ива\u0301н.", "“Yes,” said ИВАН\u0301."):
            with self.subTest(source=source):
                found = dict(get_attribution_tag_evidence(self.ROW, source, cast, aliases))
                self.assertEqual({0: "MIRA"}, found)

    def test_period_guard_still_blocks_initials_aliases_partials_abbreviations_and_distinct_letters(self):
        # Partial multi-word cast names (first or last word) must NOT bypass the period guard.
        self.assertEqual(
            {},
            dict(get_attribution_tag_evidence(
                self.ROW, "“Yes,” said José.", {"JOSE MARIA", "MIRA"}, {})))
        self.assertEqual(
            {},
            dict(get_attribution_tag_evidence(
                self.ROW, "“Yes,” said José.", {"MARIA JOSE", "MIRA"}, {})))
        self.assertEqual(
            {},
            dict(get_attribution_tag_evidence(
                self.ROW, "“Yes,” said J. P. Huddle.", {"J. P. HUDDLE", "MIRA"}, {})))
        # Dotted roster label "J." must NOT match undotted key "J".
        self.assertEqual(
            {},
            dict(get_attribution_tag_evidence(
                self.ROW, "“Yes,” said J. P. Huddle.", {"J.", "MIRA"}, {})))
        # Alias-only forms (not in established_names) must NOT bypass the period guard.
        self.assertEqual(
            {},
            dict(get_attribution_tag_evidence(
                self.ROW, "“Yes,” said J. P. Huddle.", {"JOHN HUDDLE", "MIRA"},
                {"J": "JOHN HUDDLE"})))
        self.assertEqual(
            {},
            dict(get_attribution_tag_evidence(
                self.ROW, "“Yes,” said José.", {"ANNA", "MR. JOSE"},
                {"MR. JOSE": "ANNA"})))
        # Fold-only match to an alias source with period-only mentions must stay blocked
        # (never fall through to period-only is_attested_name).
        self.assertEqual(
            {},
            dict(get_attribution_tag_evidence(
                self.ROW, "José. “Yes,” said José.", {"JOSE", "ANNA"},
                {"JOSE": "ANNA"})))
        # Known title abbreviations (e.g., "Gen.", "Capt.") must NOT cross an
        # accent fold onto an accented cast name like "GÉN", nor pass via an
        # undotted mention without an exact roster entry.
        self.assertEqual(
            ({}, {}),
            get_attribution_tag_proofs(
                self.ROW, "“Yes,” says Gen. Ben.", {"GÉN", "BEN"}, {}))
        self.assertEqual(
            ({}, {}),
            get_attribution_tag_proofs(
                self.ROW, "“Yes,” said Gen.", {"GÉN", "BEN"}, {}))
        self.assertEqual(
            ({}, {}),
            get_attribution_tag_proofs(
                self.ROW, "“Yes,” says Col. Ben.", {"CÓL", "BEN"}, {}))
        self.assertEqual(
            ({}, {}),
            get_attribution_tag_proofs(
                self.ROW, "Capt entered. “Yes,” said Capt.", set(), {}))
        # Silent word characters inside an undotted name still match undotted lookup.
        self.assertEqual(
            {0: "JO"},
            dict(get_attribution_tag_evidence(
                self.ROW, "Jo came. “Yes,” said J\u00ado.", set(), {})))
        # Non-accent distinct letters and kana dakuten stay distinct.
        for source, cast in (
            ("“Yes,” said Łukasz.", {"LUKASZ", "MIRA"}),
            ("“Yes,” said Øyvind.", {"OYVIND", "MIRA"}),
            ("“Yes,” said カ.", {"ガ", "MIRA"}),
        ):
            with self.subTest(source=source, cast=cast):
                self.assertEqual(
                    {},
                    dict(get_attribution_tag_evidence(self.ROW, source, cast, {})))

    def test_folded_initial_or_abbreviation_does_not_overrule_a_valid_reply(self):
        for tag, false_match, actual in (
            ("said É.", "E", "ÉTIENNE MARCH"),
            ("said É. March.", "E", "ÉTIENNE MARCH"),
            ("whispered E\u0301. March.", "E", "ÉTIENNE MARCH"),
            ("replied E. March.", "É", "ELIAS MARCH"),
            ("asked J. P. Huddle.", "Ĵ", "JOHN HUDDLE"),
            ("said Mr. West.", "MŔ", "MILO WEST"),
            ("said Dr. North.", "DŔ", "ALEX NORTH"),
            ("said St. Clair.", "ŚT", "CLARA"),
            ("asked Cmdr.", "ĆMDR", "MIRA"),
            ("said Gén. Ben.", "GEN", "BEN"),
            ("said Nô.", "NO", "NUMBER SEVEN"),
            ("said Nô. 7.", "NO", "NUMBER SEVEN"),
            ("said No. 7.", "NÓ", "NUMBER SEVEN"),
            ("asked Ch. Four.", "ĆH", "CHAPTER FOUR"),
            ("said Sra. Vega.", "ŚRA", "ANA VEGA"),
            ("said Sra. “Lola” Vega.", "ŚRA", "ANA VEGA"),
            ("said Sra. “L. V.” Vega.", "ŚRA", "ANA VEGA"),
            ("said Dra. “Lola!” Cruz.", "DRÁ", "ELENA CRUZ"),
            ("said Dra.\r\n“C.” Cruz.", "DRÁ", "ELENA CRUZ"),
            ("said Sra. 'Lola' Vega.", "ŚRA", "ANA VEGA"),
            ("said Sra. 't Hooft. “Wait.”", "ŚRA", "LUCIA 'T HOOFT"),
            ("replied Dra. Cruz.", "DRÁ", "ELENA CRUZ"),
            ("said Srta. Silva.", "SŔTA", "LUCIA SILVA"),
            ("said Mtr. Vale.", "MTŔ", "ANITA VALE"),
            ("said Lú. Bernardo.", "LU", "LUCAS BERNARDO"),
            ("said Dña. Vidal.", "DNA", "MARIA VIDAL"),
            ("asked Jo. Álvarez.", "JÓ", "JOSE ALVAREZ"),
            ("said Pág. 7.", "PAG", "PAGE SEVEN"),
            ("said Sra.\r\nVega.", "ŚRA", "ANA VEGA"),
            ("said Sra." + " " * 170 + "Vega.", "ŚRA", "ANA VEGA"),
        ):
            with self.subTest(tag=tag):
                source = f"“Yes,” {tag}"
                cast = {false_match, actual}
                self.assertEqual({}, get_attribution_tag_evidence(self.ROW, source, cast))
                right = validate_attribution(
                    self.ROW, [{"n": 0, "speaker": actual}],
                    source_text=source, known_names=cast)
                self.assertTrue(right["passed"], right)

    def test_period_needs_a_complete_tag_before_using_the_accent_match(self):
        cast = {"JOSE", "MIRA"}
        # The 160-character window includes the closing quote. Its end
        # cannot supply a paragraph break when more text follows.
        window = '” said José.'.ljust(160)
        for ending, expected in (
            ("” said José...", {}),
            ('” said José. "Unfinished', {}),
            ("” said José. “Go,” Mira said.", {0: "JOSE"}),
            ("” said José. “Go!” Mira\r\nsaid.", {0: "JOSE"}),
            ("” said José. “Go” Mira said.", {}),
            ("” said José. “Go!”\n\nMira said.", {}),
            ("” said José. Later, “Go,” Mira said.", {}),
            ("” said José. . .", {}),
            ("” said José. Mira went out.", {}),
            ("” said José.\r\nMira went out.", {}),
            ("” said José.\n\n" + "Mira went out. " * 12, {0: "JOSE"}),
            ("” said José.\u2029Mira went out.", {0: "JOSE"}),
            (window, {0: "JOSE"}),
            (window + "Vega.", {}),
            (window[:-1] + "“Wait.”", {}),
            (window[:-1] + "“Wait,” Mira said.", {0: "JOSE"}),
        ):
            with self.subTest(ending=ending):
                source = "“Yes," + ending
                self.assertEqual(expected, get_attribution_tag_evidence(self.ROW, source, cast))

        # A nickname can also be a row in the batch. The same boundary
        # must hold for continuation evidence as for direct proof.
        rows = self.ROW + [{"type": "SPOKEN", "text": "Lola"}]
        self.assertEqual(({}, {}), get_attribution_tag_proofs(
            rows, "“Yes,” said Sra. “Lola” Vega.", {"ŚRA", "ANA VEGA"}))

    def test_quoted_nickname_then_surname_with_verblike_word_keeps_speaker_open(self):
        for tag, false_match, speaker in (
            ('said Sra. “La Jefa!” Al Said.', "ŚRA", "LUCIA AL SAID"),
            ('said Dra. “N. A.” Said Ali.', "DRÁ", "NADIA SAID ALI"),
            ('said Sra. “L. V.” Vega Replied.', "ŚRA", "LUCIA VEGA REPLIED"),
            ('said Dra. “N. A.” Called Ali.', "DRÁ", "NADIA CALLED ALI"),
            ('said Dra. “N. A.” Ali Asked.', "DRÁ", "NADIA ALI ASKED"),
            ('said Dra. “N. A.” Ali Told Mira.', "DRÁ", "NADIA ALI TOLD MIRA"),
        ):
            with self.subTest(tag=tag):
                source = f"“Yes,” {tag}"
                cast = {false_match, speaker}
                self.assertEqual({}, get_attribution_tag_evidence(self.ROW, source, cast))
                self.assertTrue(validate_attribution(
                    self.ROW, [{"n": 0, "speaker": speaker}],
                    source_text=source, known_names=cast)["passed"])

        # Only the earlier quote needs a lowercase verb in the next tag.
        # The next quote keeps its own direct speaker in either case.
        rows = self.ROW + [{"type": "SPOKEN", "text": "Go!"}]
        for tag, expected in (
            ("Mira said.", {0: "JOSE", 1: "MIRA"}),
            ("said Mira.", {0: "JOSE", 1: "MIRA"}),
            ("Mira told him.", {0: "JOSE", 1: "MIRA"}),
            ("Mira tells him.", {0: "JOSE", 1: "MIRA"}),
            ("Mira Said.", {1: "MIRA"}),
            ("SAID Mira.", {1: "MIRA"}),
            ("Mira toLd him.", {1: "MIRA"}),
        ):
            with self.subTest(tag=tag):
                self.assertEqual(expected, get_attribution_tag_evidence(
                    rows, f"“Yes,” said José. “Go!” {tag}", {"JOSE", "MIRA"}))

    def test_accent_match_requires_the_resolved_speaker_to_be_a_direct_cast_name(self):
        # JO SE redirects the cast spelling. JOS É redirects the source spelling.
        for name, label, alias in (
            ("José", "JOSE", "JO SE"),
            ("José", "JOSE", "JOS É"),
            ("Jo-Ann", "JO-ÁNN", "JOÁNN"),
        ):
            with self.subTest(alias=alias):
                source = f"“Yes,” said {name}."
                cast = {label, alias, "MIRA"}
                self.assertEqual(
                    {}, get_attribution_tag_evidence(self.ROW, source, cast, {alias: "MIRA"}))
        # A cycle through two spaced aliases can resolve back to a cast
        # label. Neither label supplies independent evidence in that case.
        self.assertEqual(
            {},
            get_attribution_tag_evidence(
                self.ROW, "“Yes,” asked Josè.", {"JOSE", "JOSÉ", "JO SE", "JOS É"},
                {"JO SE": "JOSÉ", "JOS É": "JOSE"}))
        # A different accent on the alias leaves the direct match intact.
        self.assertEqual(
            {0: "JOSE"},
            get_attribution_tag_evidence(
                self.ROW, "“Yes,” said José.", {"JOSE", "JÔSE", "MIRA"},
                {"JÔSE": "MIRA"}))


if __name__ == "__main__":
    unittest.main()

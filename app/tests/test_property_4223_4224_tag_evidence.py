"""Pass 2 must read the whole reporting subject before contradicting a cast answer."""
import sys
import unittest

from hypothesis import example, given, strategies as st

from pass_quality import get_attribution_tag_evidence, get_attribution_tag_proofs, validate_attribution
from tests import hypothesis_profile


class TagEvidenceTests(unittest.TestCase):
    rows = [{"type": "SPOKEN", "text": "Wait,"}]

    def test_uses_the_shared_profile(self):
        for settings in hypothesis_profile.given_test_settings(sys.modules[__name__]).values():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, settings)

    def check_tag(self, source, cast, speaker, name, clause):
        proofs, continuations = get_attribution_tag_proofs(self.rows, source, cast)
        self.assertEqual({}, continuations)
        self.assertEqual({0: speaker}, get_attribution_tag_evidence(self.rows, source, cast))
        self.assertEqual(name, source[slice(*proofs[0]["name_bounds"])])
        self.assertEqual(" " + clause, source[slice(*proofs[0]["reporting_tag_bounds"])])
        for answer in (speaker, "MIRA"):
            result = validate_attribution(
                self.rows, [{"n": 0, "speaker": answer}], source_text=source, known_names=cast)
            self.assertEqual(answer == speaker, result["passed"], result)
            if answer != speaker:
                self.assertEqual(["speaker_contradicts_source_tag"],
                                 [item["code"] for item in result["findings"]])

    @given(pair=st.sampled_from((
        ("José M. Vale", "JOSE M", "JOSE M. VALE"),
        ("É. March", "É", "É. MARCH"),
        ("E\u0301. March", "É", "É MARCH"),
        ("No. 7", "NO", "NO. 7"),
        ("Ada J.\r\nStone", "ADA J", "ADA J STONE"),
        ("J. R. Moss", "J", "J. R. MOSS"),
        ("Dr. José M. Vale", "DR. JOSE M", "DR. JOSE M. VALE"),
        ("Dr. Watson", "DR", "DR WATSON"),
        ("Capt. Roberts", "CAPT", "CAPT ROBERTS"),
        ("St. John", "ST", "ST. JOHN"),
    )), inverted=st.booleans(), ending=st.sampled_from((".", "!", "…", "。")))
    @example(pair=("José M. Vale", "JOSE M", "JOSE M. VALE"), inverted=True, ending=".")
    @example(pair=("É. March", "É", "É. MARCH"), inverted=True, ending=".")
    @example(pair=("No. 7", "NO", "NO. 7"), inverted=True, ending=".")
    @example(pair=("Dr. José M. Vale", "DR. JOSE M", "DR. JOSE M. VALE"),
             inverted=True, ending=". Mira laughed.")
    @example(pair=("Ada J.\r\nStone", "ADA J", "ADA J STONE"), inverted=True, ending=".")
    @example(pair=("J. R. Moss", "J", "J. R. MOSS"), inverted=True, ending=".")
    def test_full_label_outranks_prefix(self, pair, inverted, ending):
        name, prefix, speaker = pair
        clause = f"said {name}" if inverted else f"{name} replied"
        self.check_tag(f"“Wait,” {clause}{ending}", {prefix, speaker, "MIRA"}, speaker, name, clause)

    @given(pair=st.sampled_from((("É. March", "É", "ÉTIENNE MARCH"),
                                 ("No. 7", "NO", "NUMBER SEVEN"),
                                 ("José M. Vale", "JOSE M", "JOSE MARTIN VALE"))),
           ending=st.sampled_from((".", "…", "。", " with a nod.", " without looking up.", " quietly.")))
    @example(pair=("É. March", "É", "ÉTIENNE MARCH"), ending=".")
    @example(pair=("No. 7", "NO", "NUMBER SEVEN"), ending=".")
    def test_unproved_expansion_does_not_prove_the_short_label(self, pair, ending):
        name, prefix, answer = pair
        source = f"“Wait,” said {name}{ending}"
        cast = {answer, prefix}
        self.assertEqual({}, get_attribution_tag_evidence(self.rows, source, cast))
        result = validate_attribution(
            self.rows, [{"n": 0, "speaker": answer}], source_text=source, known_names=cast)
        self.assertTrue(result["passed"], result)
        for clause in (f"said {name}", f"{name} said"):
            source = f"“First,” Mira said. “Wait,” {clause}."
            rows = [{"type": "SPOKEN", "text": "First,"}, *self.rows]
            self.assertEqual({0: "MIRA"}, get_attribution_tag_evidence(rows, source, cast | {"MIRA"}))

    @given(quote=st.sampled_from(("“Wait,”", "「Wait,」", "『Wait,』")),
           clause=st.sampled_from(("said Jose", "Jose replied", "Jose told her", "said Jose quietly")),
           ending=st.sampled_from(("...", "…", "。", "。」", "。』")))
    @example(quote="“Wait,”", clause="said Jose", ending="…")
    @example(quote="「Wait,」", clause="said Jose", ending="。」")
    @example(quote="“Wait,”", clause="said Jose", ending="...")
    def test_complete_reporting_clauses_bind_the_speaker(self, quote, clause, ending):
        self.check_tag(f"{quote} {clause}{ending}", {"JOSE", "MIRA"}, "JOSE", "Jose", clause)

    def test_real_sentence_boundary_ends_the_proof(self):
        for name in ("Jose", "Kit", "Gen", "K"):
            with self.subTest(name=name):
                clause = f"said {name}"
                self.check_tag(f"“Wait,” {clause}. Mira laughed.", {name.upper(), "MIRA"},
                               name.upper(), name, clause)
        self.check_tag("“Wait,” said Mara. Not today, she thought.", {"MARA", "MIRA"},
                       "MARA", "Mara", "said Mara")
        # The identity index ignores punctuation. A hypothetical label
        # spanning the stop must not turn either sentence into evidence.
        for clause in ("Jose. Mira replied.", "said Jose. Mira, however, laughed."):
            self.assertEqual({}, get_attribution_tag_evidence(
                self.rows, f"“Wait,” {clause}", {"JOSE MIRA", "MIRA"}))

    def test_incomplete_clauses_and_ambiguous_names_stay_open(self):
        cast = {"JOSE", "MIRA", "JO VALE", "LEE VALE"}
        for clause in ("said Jose", "said Jose to…", "Jose told…", "said Jose was tired…",
                       "Jose was waiting。", "said Jose and Mira…", "said Jose…phine.",
                       "said Vale…", "said Vale。"):
            with self.subTest(clause=clause):
                self.assertEqual({}, get_attribution_tag_evidence(self.rows, f"“Wait,” {clause}", cast))

    def test_dotted_names_need_a_whole_cast_spelling(self):
        for other in ("JOSE MVALE", "JOSE M. VALE JR", "JOSÉ M. VÁLE-SMITH"):
            with self.subTest(other=other):
                self.assertEqual({}, get_attribution_tag_evidence(
                    self.rows, "“Wait,” said José M. Vale.", {"JOSE M", other}))

    def test_medial_ellipsis_does_not_prove_a_speaker(self):
        cast = {"JOSE", "MIRA"}
        for mark in ("…", "..."):
            for clause in ("said Jose", "Jose replied"):
                for tail in (" and then Mira spoke.", " to her sister.", "phine.", "\r\nwith a nod."):
                    with self.subTest(mark=mark, clause=clause, tail=tail):
                        source = f"“Wait,” {clause}{mark}{tail}"
                        self.assertEqual({}, get_attribution_tag_evidence(self.rows, source, cast))
                        result = validate_attribution(
                            self.rows, [{"n": 0, "speaker": "MIRA"}],
                            source_text=source, known_names=cast)
                        self.assertTrue(result["passed"], result)

    def test_unicode_endings_share_the_period_guard_for_folded_short_labels(self):
        for ending in ("…", "。", "。」", "。』"):
            for tag, cast in (("É", {"E", "ÉTIENNE MARCH"}), ("Gen", {"GÉN", "BEN"})):
                with self.subTest(ending=ending, tag=tag):
                    source = f"“Wait,” said {tag}{ending}"
                    self.assertEqual({}, get_attribution_tag_evidence(self.rows, source, cast))
            self.check_tag(f"“Wait,” said José{ending}", {"JOSE", "MIRA"}, "JOSE", "José", "said José")

    def test_dotted_cast_label_cannot_cross_a_non_abbreviated_stop(self):
        cast = {"JOSE", "MIRA", "JOSE. MIRA"}
        for clause in ("said Jose. Mira.", "Jose. Mira said."):
            with self.subTest(clause=clause):
                self.assertNotEqual("JOSE. MIRA",
                                    get_attribution_tag_evidence(self.rows, f"“Wait,” {clause}", cast).get(0))

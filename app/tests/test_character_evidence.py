"""Tests for reading character gender out of narration.

Three cheaper approaches were tried on the live book and rejected with numbers,
and the tests below encode why, so nobody reintroduces one:

    own dialogue          Vunaro read FEMALE - his lines are full of "she" and
                          "her" because he talks about Nelora and Felt.
    pronouns near name    "Vunaro looked at her" - 71% masculine, unusable.
    single-name sentences "She waited. Vunaro saw her." - still only 74%.

What works better is two constructions that USUALLY bind to the clause subject
- a reflexive, and the possessor of a body part - plus an INTERVENING-NAME rule
that discards a match when another known character is named in between. The
constructions alone were not enough: an external review reproduced "Vunaro
watched Nelora raise her hand" scoring feminine for Vunaro, so the original
claim that they "cannot float to another referent" was wrong.

With the rule and a roster, on the live book: Vunaro 83/11 MALE, Tervalin 14/1
MALE, ROM 9/0 MALE, Nelora 0/9 FEMALE, LODVERA 3/12 FEMALE - all correct, and
cleaner than without it.

Abstention is a feature. FELT (9/14) comes back "unknown" rather than being
forced, because a wrong answer costs a main character their voice while silence
costs nothing - "unknown" already means "do not filter, do not penalise"
everywhere downstream.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from character_evidence import (aliases_for, gender_from_narration,
                                narration_text)


class TestGrammaticalBinding(unittest.TestCase):

    def test_body_part_possessive_binds_to_the_named_subject(self):
        text = ("Vunaro scratched his head. Vunaro rubbed his eyes. "
                "Vunaro clenched his fists.")
        gender, _, _ = gender_from_narration(text, "Vunaro")
        self.assertEqual(gender, "male")

    def test_reflexive_binds_to_the_named_subject(self):
        text = ("Nelora steadied herself. Nelora told herself to breathe. "
                "Nelora found herself alone.")
        gender, _, _ = gender_from_narration(text, "Nelora")
        self.assertEqual(gender, "female")

    def test_object_pronoun_is_not_counted(self):
        # The failure mode of every proximity approach: the pronoun belongs to
        # someone else entirely.
        text = ("Vunaro looked at her. Vunaro called out to her. "
                "Vunaro reached for her.")
        gender, confidence, ev = gender_from_narration(text, "Vunaro")
        self.assertEqual(gender, "unknown")
        self.assertEqual(ev["total"], 0)

    def test_another_characters_body_part_does_not_leak(self):
        text = "Nelora watched. Vunaro scratched his head. " * 3
        gender, _, _ = gender_from_narration(text, "Nelora")
        self.assertEqual(gender, "unknown")


class TestInterveningName(unittest.TestCase):
    """The rule that separates this from plain proximity.

    An external review reproduced the defect it fixes: "Vunaro watched Nelora
    raise her hand" repeated three times returned female for Vunaro, because
    the regex only required the name to precede `her <body part>` within a
    window. A nearer named character is the likelier subject, so the match is
    discarded.
    """

    REPRO = "Vunaro watched Nelora raise her hand. " * 3

    def test_another_named_character_blocks_the_match(self):
        gender, _, ev = gender_from_narration(self.REPRO, "Vunaro",
                                              roster=["Nelora"])
        self.assertEqual(gender, "unknown")
        self.assertEqual(ev["feminine"], 0)

    def test_the_rule_holds_without_a_roster(self):
        # This test previously asserted the OPPOSITE - that with no roster the
        # function fell back to proximity and answered "female" for Vunaro.
        # That degradation was documented rather than fixed, and an external
        # review was right that a rule which only works when the caller already
        # supplies the answer is barely a rule. Capitalised non-sentence-initial
        # tokens are now treated as intervening characters, so the review's own
        # reproduction abstains with no roster at all.
        gender, _, ev = gender_from_narration(self.REPRO, "Vunaro")
        self.assertEqual(gender, "unknown")
        self.assertEqual(ev["feminine"], 0)

    def test_the_true_referent_is_still_attributed(self):
        # Abstaining for Vunaro must not cost Nelora her evidence; a rule that
        # blocked both would be safe and useless.
        self.assertEqual(gender_from_narration(self.REPRO, "Nelora")[0],
                         "female")

    def test_a_sentence_initial_capital_is_not_a_name(self):
        # Every sentence starts capitalised. Treating those as intervening
        # characters would block essentially all evidence.
        text = "Vunaro shook his head. Rain fell. " * 3
        self.assertEqual(gender_from_narration(text, "Vunaro")[0], "male")

    def test_a_stoplisted_capital_does_not_block(self):
        # A capitalised weekday sitting inside the window is not a character,
        # and blocking on it would throw away good evidence. This is what the
        # stoplist is for.
        text = "Vunaro on Monday shook his head. " * 3
        self.assertEqual(gender_from_narration(text, "Vunaro")[0], "male")

    def test_only_a_name_BETWEEN_target_and_construction_blocks(self):
        # The rule is directional and scoped, and both halves matter.
        #
        # A name AFTER the construction, or outside the window, is not evidence
        # about who "his" refers to - blocking on it would abstain on nearly
        # every sentence in a populated scene.
        far = ("Vunaro shook his head. " + "The road went on for miles. " * 3
               + "Nelora was elsewhere. ") * 3
        self.assertEqual(gender_from_narration(far, "Vunaro")[0], "male")

        # A name BEFORE the target is not intervening either. In "Nelora saw
        # Vunaro shake his head" the pronoun really does bind to Vunaro, and
        # answering "male" is correct rather than lucky.
        before = "Nelora saw Vunaro shake his head. " * 3
        self.assertEqual(gender_from_narration(before, "Vunaro")[0], "male")

        # Only the sandwiched case is ambiguous, and that is the review's
        # reproduction asserted above.

    def test_direct_binding_survives_the_rule(self):
        text = "Vunaro scratched his head. " * 3
        self.assertEqual(
            gender_from_narration(text, "Vunaro", roster=["Nelora"])[0], "male")

    def test_unrelated_roster_names_do_not_block(self):
        text = "Vunaro scratched his head. " * 3
        self.assertEqual(
            gender_from_narration(text, "Vunaro",
                                  roster=["Tervalin", "Tilde"])[0], "male")

    def test_reflexive_is_blocked_too(self):
        text = "Vunaro watched Nelora steady herself. " * 3
        gender, _, ev = gender_from_narration(text, "Vunaro", roster=["Nelora"])
        self.assertEqual(ev["feminine"], 0)
        self.assertEqual(gender, "unknown")


class TestAbstention(unittest.TestCase):

    def test_thin_evidence_is_unknown(self):
        gender, conf, _ = gender_from_narration("Rom raised his hand.", "Rom")
        self.assertEqual(gender, "unknown")
        self.assertEqual(conf, "unknown")

    def test_mixed_evidence_is_unknown_not_forced(self):
        # An androgynous or non-human character SHOULD land here. Forcing a
        # majority verdict would invent a fact.
        text = ("Tibbo raised his hand. Tibbo lowered her head. "
                "Tibbo shook his head. Tibbo closed her eyes.")
        gender, _, ev = gender_from_narration(text, "Tibbo")
        self.assertEqual(gender, "unknown")
        self.assertEqual(ev["total"], 4)

    def test_empty_inputs_are_safe(self):
        self.assertEqual(gender_from_narration("", "X")[0], "unknown")
        self.assertEqual(gender_from_narration("text", "")[0], "unknown")

    def test_confidence_scales_with_evidence(self):
        thin = "A raised his hand. A rubbed his eyes. A shook his head."
        strong = " ".join(["A scratched his head."] * 12)
        self.assertEqual(gender_from_narration(thin, "A")[1], "medium")
        self.assertEqual(gender_from_narration(strong, "A")[1], "high")


class TestAliases(unittest.TestCase):

    def test_evidence_is_pooled_across_spellings(self):
        # 'VENTARI VUNARO' reads 0/0 alone because the prose says "Vunaro".
        text = " ".join(["Vunaro scratched his head."] * 5)
        aliases = {"VUNARO": "VENTARI VUNARO", "Vunaro": "VENTARI VUNARO"}
        gender, _, ev = gender_from_narration(text, "VENTARI VUNARO",
                                              aliases=aliases)
        self.assertEqual(gender, "male")
        self.assertGreaterEqual(ev["masculine"], 5)

    def test_alias_lookup_is_case_insensitive_and_bidirectional(self):
        aliases = {"VUNARO": "VENTARI VUNARO"}
        self.assertIn("VUNARO", {a.upper() for a in
                                 aliases_for("VENTARI VUNARO", aliases)})
        self.assertIn("VENTARI VUNARO",
                      {a.upper() for a in aliases_for("Vunaro", aliases)})

    def test_no_alias_map_is_safe(self):
        self.assertEqual(aliases_for("Vunaro", None), set())

    def test_aliases_for_and_intervening_checks_fold_dotless_i(self):
        import character_evidence as ce

        for query, lower_name, canonical, pronoun, expected_gender in (
            ("AYŞE", "Ayşe", "Ayşe Hanım", "herself", "female"),
            ("KILIÇ", "Kılıç", "Kılıç Bey", "himself", "male"),
        ):
            with self.subTest(query=query):
                self.assertEqual({canonical}, aliases_for(query, {lower_name: canonical}))
                self.assertEqual(set(), aliases_for("KALIÇ", {lower_name: canonical}))
                narration = " ".join([f"{lower_name} told {lower_name} to calm {pronoun}."] * 3)
                gender, _, ev = gender_from_narration(narration, query, roster=[lower_name, "Can"])
                self.assertEqual(expected_gender, gender)
                self.assertEqual(3, ev["total"])
                alias_narration = " ".join([f"{canonical} told {lower_name} to calm {pronoun}."] * 3)
                gender, _, ev = gender_from_narration(
                    alias_narration, query, aliases={lower_name: canonical},
                    roster=[lower_name, canonical, "Can"])
                self.assertEqual(expected_gender, gender)
                self.assertGreaterEqual(ev["total"], 3)
                masc, fem = ce._count(f"{lower_name} told {lower_name} to calm {pronoun}.",
                                      query, others=[lower_name])
                self.assertEqual((0, 1) if expected_gender == "female" else (1, 0), (masc, fem))
        self.assertFalse(ce._has_unknown_name("saw Kil", "Kıl"))
        self.assertTrue(ce._has_unknown_name("saw Can", "Kıl"))

    def test_a_respelling_edge_does_not_hide_the_edge_that_leaves_the_name(self):
        # P1 (#2717 round 2): both spellings fold to one key since #2706. When
        # `KILIÇ -> Kılıç` came after `Kılıç -> Hero`, it overwrote that edge
        # and `Hero` lost both spellings. Synthetic names.
        import core

        old, atomic = "\u0d30\u0d3e\u0d1c\u0d28\u0d4d\u200d", "\u0d30\u0d3e\u0d1c\u0d7b"
        for registry, spellings in (
                ({"KILIÇ": "Kılıç", "Kılıç": "Hero"}, {"KILIÇ", "Kılıç"}),
                ({"Kılıç": "Hero", "KILIÇ": "Kılıç"}, {"KILIÇ", "Kılıç"}),
                ({old: atomic, atomic: "Hero"}, {old, atomic}),
                ({atomic: "Hero", old: atomic}, {old, atomic})):
            with self.subTest(registry=ascii(registry)):
                self.assertEqual(spellings, aliases_for("Hero", registry))
                labels = core.get_member_labels({"name": "Hero"}, registry)
                self.assertEqual(2, len(labels), ascii(labels))
                self.assertEqual("Hero", labels[0])
                self.assertIn(labels[1], spellings)


class TestNarrationText(unittest.TestCase):

    def test_dialogue_is_excluded(self):
        entries = [{"speaker": "NARRATOR", "text": "He walked."},
                   {"speaker": "Vunaro", "text": "She is over there."}]
        joined = narration_text(entries)
        self.assertIn("He walked.", joined)
        self.assertNotIn("She is over there.", joined)

    def test_handles_missing_fields(self):
        entries = [{"speaker": "NARRATOR"}, {"text": "orphan"}, "junk"]
        self.assertEqual(narration_text(entries), "")


if __name__ == "__main__":
    unittest.main()

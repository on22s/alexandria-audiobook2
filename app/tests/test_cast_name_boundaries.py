"""A shared description cannot turn a fragment of a name into a family name (#4339)."""
import unittest

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given, strategies as st

import cast_list
import paul_cast_identity
import paul_cast_names
from tests.test_cast_identity_graph import build_parts, build_whole, write_text


class CastNameBoundaryTests(unittest.TestCase):
    def test_a_shared_description_does_not_join_two_names_by_their_last_fragment(self):
        for one, other in (
                ("Sato-san", "Tanaka-san"), ("sato-san", "tanaka-san"), ("蓮-san", "葵-san"),
                ("蓮-先生", "葵-先生"), ("蓮", "蓮見"), ("蓮", "葵"), ("蓮さん", "花蓮さん"),
                ("Jean-Luc", "Pierre-Luc"), ("Mrs. Smith-Jones", "Anne Bell-Jones"),
                ("O'Connor", "D’Connor"), ("Al-Mansoor", "El-Mansoor"),
                ("Sato-san", "San"), ("Sato-Kun", "Kun-Sato"), ("Mr. B.", "Mr. D."),
                ("Jean-Luc", "Luc"), ("Mrs. Smith-Jones", "Jones"), ("O’Connor", "Connor")):
            with self.subTest(one=one, other=other):
                text = write_text(f"{one}, {other}, the clerk")
                rows = [("THE CLERK", [name.upper()]) for name in (one, other)]
                cast, _ = build_whole(rows, text)
                self.assertEqual([{"name": name, "aliases": []} for name in ("THE CLERK", one.upper(), other.upper())], cast)
        self.assertFalse(paul_cast_names._can_be_one_name("राम शर्मा", "राम वर्मा"))
        self.assertEqual("name", paul_cast_names._get_label_style("SAN", "A-san, San is here."))
        self.assertIsNone(paul_cast_names._get_label_kind("SAN", "A-san, San is here."))
        self.assertEqual("words", paul_cast_names._get_label_style("SATO-SAN", "Now sato san spoke."))
        self.assertIs(cast_list.get_cast_label_attestation("SATO-SAN", "Tanaka-san spoke."), False)

    @given(st.sampled_from(["san", "kun", "chan", "sama", "senpai", "sensei", "dono", "殿", "さん"]),
           st.sampled_from(["-", "‐", "‑", "−", "－", "–"]), st.booleans())
    @example("san", "-", False)
    def test_shared_honorific_does_not_link_reply_rows(self, suffix, hyphen, reverse):
        first, second = (f"{stem}{hyphen}{suffix}" for stem in ("SATO", "TANAKA"))
        text = write_text(f"{first}, {second}, the clerk")
        if reverse:
            first, second = second, first
        cast = [{"name": first, "aliases": ["THE CLERK", second]}]
        replies = [[{"name": name, "aliases": ["THE CLERK"]} for name in (first, second)]]
        result, dropped = cast_list.get_cast_without_chance_joins(cast, [], replies, text)
        self.assertEqual([{"name": name, "aliases": []} for name in (first, "THE CLERK", second)], result)
        self.assertEqual([("THE CLERK", first, "the two names share this label"),
                          (second, first, "only a description joins the two names")], dropped)

    def test_two_windows_keep_each_name_when_the_model_cannot_resolve_the_description(self):
        for first, second in (("Sato-san", "Tanaka-san"), ("蓮-san", "葵-san"), ("Jean-Luc", "Pierre-Luc")):
            text = write_text(f"{first}, {second}, the clerk")
            rows = [[(first.upper(), ["THE CLERK"])], [("THE CLERK", [second.upper()])]]
            cast, _, _, report = build_parts(rows, text, clear=False)
            self.assertEqual(["completed", "completed"], [window["status"] for window in report])
            self.assertEqual([{"name": name, "aliases": []} for name in (first.upper(), "THE CLERK", second.upper())], cast)

    def test_single_kanji_names_before_japanese_particles(self):
        for title in ("", "さん", "君", "先輩", "-先生", "-san"):
            with self.subTest(title=title):
                text = f"「はい」と蓮{title}は答えた。葵{title}が笑った。庭の男が話した。"
                names = ["蓮" + title.upper(), "葵" + title.upper()]
                rows = [("庭の男", [name]) for name in names]
                for cast in (build_whole(rows, text)[0], build_parts([rows], text, clear=False)[0]):
                    self.assertCountEqual([{"name": name, "aliases": []} for name in ("庭の男", *names)], cast)
        self.assertTrue(cast_list.get_cast_label_attestation("蓮-SAN", "蓮-sanは来た。"))
        for text in ("花蓮-sanは来た。", "蓮-santaは来た。", "蓮見-sanは来た。"):
            self.assertFalse(cast_list.get_cast_label_attestation("蓮-SAN", text), text)
        self.assertIsNone(paul_cast_names._get_label_kind("蓮", write_text("蓮, 蓮見")))
        self.assertIsNone(paul_cast_names._get_label_style("蓮", "蓮見が来た。"))
        self.assertIsNone(paul_cast_names._get_label_style("私", write_text("私")))
        self.assertIsNone(paul_cast_names._get_label_style("민", write_text("민")))
        for name in ("﨑", "𠮷"):
            self.assertFalse(paul_cast_names._is_part_of(name, name + "野"))

    def test_full_compounds_and_titles_still_match(self):
        for one, other in (
                ("Mr. Hart", "Clara Hart"), ("Mrs. O'Connor", "Mae O’Connor"),
                ("Mrs. Smith-Jones", "Alice Smith‑Jones"), ("Jean-Luc", "Jean-Luc Petit"),
                ("Al-Mansoor", "Hadi Al-Mansoor"), ("Sato", "Sato-san"),
                ("蓮", "蓮さん"), ("蓮", "蓮-san"), ("田中", "田中太郎"), ("太郎", "田中太郎")):
            with self.subTest(one=one, other=other):
                rows = [("THE CLERK", [name.upper()]) for name in (one, other)]
                cast, dropped = build_whole(rows, write_text(f"{one}, {other}, the clerk"))
                self.assertEqual([{"name": "THE CLERK", "aliases": [one.upper(), other.upper()]}], cast)
                self.assertEqual([], dropped)

    def test_a_single_kanji_is_not_a_shared_family_name_inside_a_longer_word(self):
        for name in ("蓮見", "田蓮中", "花蓮", "蓮見さん", "蓮見-san"):
            with self.subTest(name=name):
                known = [{"name": name, "aliases": []}]
                rows = [{"name": name, "aliases": ["蓮"]}]
                self.assertEqual(["蓮"], paul_cast_identity._get_lost_names(known, rows, f"蓮が来た。{name}も来た。"))
                self.assertFalse(paul_cast_names._is_family_name_of_two("蓮", [name], ["蓮見花子"]))
        for name in ("蓮", "田中 蓮", "蓮君", "蓮ちゃん", "蓮-senpai"):
            self.assertTrue(paul_cast_names._is_part_of("蓮", name), name)
        for one, other in (("蓮", "花蓮"), ("田中", "田中太郎"), ("Jean", "Jean-Luc"), ("Luc", "Jean-Luc"), ("O", "O'Connor")):
            self.assertFalse(paul_cast_names._is_first_name_of(one, other))
        for one, other in (("太郎", "田中太郎"), ("Jean-Luc", "Jean-Luc Petit"), ("Sato", "Sato-san")):
            self.assertTrue(paul_cast_names._is_first_name_of(one, other))

    def test_both_builds_restore_an_unclaimed_single_kanji_and_keep_explicit_aliases(self):
        text = "蓮が来た。蓮見も来た。 Now the guards spoke."
        rows = [("蓮見", ["蓮"]), ("THE GUARDS", ["蓮", "蓮見"])]
        for cast in (build_whole(rows, text)[0], build_parts([rows], text)[0]):
            self.assertCountEqual([{"name": name, "aliases": []} for name in ("蓮見", "THE GUARDS", "蓮")], cast)
        for cast in (build_whole(rows[:1], text)[0], build_parts([rows[:1]], text)[0]):
            self.assertEqual([{"name": "蓮見", "aliases": ["蓮"]}], cast)

    def test_an_older_generated_cast_can_be_rebuilt(self):
        self.assertTrue(cast_list.is_cast_from_older_builder({"written": "then", "builder_version": 1}))
        self.assertFalse(cast_list.is_cast_from_older_builder({"written": "now", "builder_version": 2}))
        self.assertFalse(cast_list.is_cast_from_older_builder({"builder_version": 1}))

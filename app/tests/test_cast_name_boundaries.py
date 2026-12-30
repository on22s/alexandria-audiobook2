"""A shared description cannot turn a fragment of a name into a family name (#4339)."""
import unicodedata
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
        for version in range(1, cast_list.CAST_BUILDER_VERSION):
            self.assertTrue(cast_list.is_cast_from_older_builder({"written": "then", "builder_version": version}))
        self.assertFalse(cast_list.is_cast_from_older_builder({"written": "now", "builder_version": cast_list.CAST_BUILDER_VERSION}))
        self.assertFalse(cast_list.is_cast_from_older_builder({"builder_version": 1}))

    def test_unspaced_family_and_given_names_have_evidence_for_the_split(self):
        for family, given in (("佐藤", "蓮"), ("田中", "雪"), ("森", "太郎"), ("林", "花子"),
                              ("李", "明"), ("李", "雪"), ("陳", "雪"), ("王", "小明"), ("欧阳", "雪")):
            for full in (family + given, family + given + "さん", family + " " + given + "さん", family + given + "-san"):
                with self.subTest(full=full):
                    self.assertTrue(paul_cast_names._is_part_of(family, full))
                    self.assertTrue(paul_cast_names._is_part_of(given, full))
                    self.assertTrue(paul_cast_names._is_first_name_of(given, full))
                    self.assertFalse(paul_cast_names._is_first_name_of(family, full))
        for label, full in (("忍", "忍野"), ("忍", "忍野メメ"), ("忍", "忍野扇"), ("佐", "佐藤蓮"),
                            ("蓮", "佐藤花蓮"), ("雪", "李雪花"), ("王", "王子"), ("宮", "宮殿")):
            with self.subTest(label=label, full=full):
                self.assertFalse(paul_cast_names._is_part_of(label, full))
        self.assertFalse(paul_cast_names._is_family_name_of_two("忍", ["忍野メメ"], ["忍野扇"]))
        self.assertTrue(paul_cast_names._is_part_of("蓮", "秋篠 蓮さん"))
        self.assertTrue(paul_cast_names._is_part_of("蓮", "蓮殿"))
        self.assertTrue(paul_cast_names._is_part_of("민", "민수"))
        self.assertTrue(paul_cast_names._is_part_of("ア", "アイ"))

    def test_one_character_keeps_a_short_form_in_the_finished_cast(self):
        text = "佐藤蓮が来た。蓮は笑った。庭の男が話した。" * 4
        cast = [{"name": "佐藤蓮", "aliases": ["庭の男", "蓮"]}]
        reply = [{"name": name, "aliases": ["庭の男"]} for name in ("佐藤蓮", "蓮")]
        self.assertEqual((cast, []), cast_list.get_cast_without_chance_joins(cast, [], [reply], text))
        rows = [("庭の男", [name]) for name in ("佐藤蓮", "蓮")]
        self.assertEqual(([{"name": "庭の男", "aliases": ["佐藤蓮", "蓮"]}], []), build_whole(rows, text))
        parts, _, _, _ = build_parts([[row] for row in rows], text, people=[["庭の男", "佐藤蓮", "蓮"]])
        self.assertEqual(1, len(parts))
        self.assertCountEqual(["庭の男", "佐藤蓮", "蓮"], [parts[0]["name"], *parts[0]["aliases"]])

    def test_romanized_titles_keep_the_name_and_never_identify_two_people(self):
        for title in ("sempai", "shi", "onii-sama", "onii-san", "onee-san", "chan-san", "ojisan", "obasan",
                      "ojichan", "obachan", "tan", "chin", "pyon", "shishou", "hime", "oji", "heika", "denka", "kyou", "bozu"):
            with self.subTest(title=title):
                first, other = "SATŌ-" + title.upper(), "TANAKA-" + title.upper()
                self.assertTrue(paul_cast_names._is_part_of("SATO", first))
                self.assertTrue(paul_cast_names._is_first_name_of("SATO", first))
                self.assertFalse(paul_cast_names._can_be_one_name(first, other))
                self.assertFalse(paul_cast_names._is_part_of(title, first))
        for name, fused in (("Ki-sama", "Kisama"), ("Sato-san", "Satosan"), ("Ai-chan", "Aichan")):
            with self.subTest(name=name):
                self.assertFalse(paul_cast_names._can_be_one_name(name, fused))
                self.assertFalse(paul_cast_names._is_first_name_of(name, fused))
        rows = [("THE CLERK", ["SATO-ONII-SAN"]), ("THE CLERK", ["TANAKA-ONII-SAN"])]
        cast, _ = build_whole(rows, write_text("sato-onii-san, tanaka-onii-san, the clerk"))
        self.assertEqual(["THE CLERK", "SATO-ONII-SAN", "TANAKA-ONII-SAN"], [row["name"] for row in cast])

    def test_compound_spellings_and_short_forms_keep_their_direction(self):
        for left, right in (("SATO-SAN", "SATO SAN"), ("Jean-Luc", "Jean Luc"), ("Mrs. Smith-Jones", "Mrs. Smith Jones"),
                            ("OʻBrien", "O’Brien"), ("Liliʻuokalani", "Liliuokalani")):
            self.assertTrue(paul_cast_names._is_part_of(left, right), left)
            self.assertTrue(paul_cast_names._is_part_of(right, left), right)
        for first, full in (("Anne", "Anne-Marie"), ("Jean", "Jean-Luc"), ("Mary", "Mary-Anne")):
            self.assertTrue(paul_cast_names._is_part_of(first, full), first)
            self.assertTrue(paul_cast_names._can_be_one_name(first, full), first)
            self.assertFalse(paul_cast_names._is_part_of(full, first), first)
        for one, other in (("Al", "Al-Mansoor"), ("Anne", "Mary-Anne"), ("Mary-Anne", "Anne-Marie"),
                           ("Mrs. Smith-Jones", "Anne Bell-Jones"), ("OʻConnor", "D'Connor"), ("San", "Sato-san")):
            self.assertFalse(paul_cast_names._can_be_one_name(one, other), (one, other))

    def test_a_role_or_a_stem_in_a_word_does_not_prove_a_name(self):
        for word in ("男", "王", "神", "誰", "何", "敵", "月"):
            with self.subTest(word=word):
                self.assertIsNone(paul_cast_names._get_label_style(word, word + "が話した。"))
        for stem, text in (("走", "走る。"), ("茶", "お茶を飲む。")):
            self.assertIsNone(paul_cast_names._get_label_style(stem, text))
        self.assertEqual("name", paul_cast_names._get_label_style("月さん", "月さんが話した。"))
        rows = [("THE CLERK", [name]) for name in ("月", "雪")]
        cast, _ = build_whole(rows, write_text("月, 雪, the clerk"))
        self.assertEqual(["THE CLERK", "月", "雪"], [row["name"] for row in cast])
        for role in ("Oji-san", "Oba-san", "Onii-san", "Onee-san", "Kami-sama"):
            for form in (role, role.lower()):
                with self.subTest(form=form):
                    self.assertEqual("words", paul_cast_names._get_label_style(role.upper(), form + " spoke."))

    def test_kanji_titles_accept_printed_hyphens_but_require_the_whole_stem(self):
        for hyphen in ("-", "‐", "‑", "−", "－", "–"):
            for name in ("蓮", "蓮見", "佐藤蓮"):
                with self.subTest(hyphen=hyphen, name=name):
                    text = f"「はい」と{name}{hyphen}sanは答えた。"
                    self.assertTrue(cast_list.get_cast_label_attestation(name + "-SAN", text))
                    self.assertTrue(cast_list.get_cast_label_attestation(name + hyphen + "SAN", text.replace(hyphen, "-")))
                    self.assertFalse(cast_list.get_cast_label_attestation(name + "-SAN", "花" + name + hyphen + "sanは来た。"))
                    self.assertFalse(cast_list.get_cast_label_attestation(name + "-SAN", name + hyphen + "santaは来た。"))

    def test_two_kanji_need_evidence_for_a_family_and_given_name(self):
        pairs = [(family, given) for family in "森林原関" for given in "蓮蘭凛葵誠健零銀雪龍月花"]
        for family, given in pairs + [("林", "明"), ("金", "秀"), ("鄺", "寧"), ("辻", "航"), ("榊", "澪"), ("𠮷", "陽")]:
            with self.subTest(family=family, given=given):
                for title in ("", "さん", "-san"):
                    joined = family + given + title
                    self.assertFalse(paul_cast_names._is_part_of(family, joined))
                    self.assertFalse(paul_cast_names._is_part_of(given, joined))
                    self.assertFalse(paul_cast_names._is_first_name_of(given, joined))
                    full = family + " " + given + title
                    self.assertTrue(paul_cast_names._is_part_of(family, full))
                    self.assertTrue(paul_cast_names._is_part_of(given, full))
                    self.assertTrue(paul_cast_names._is_first_name_of(given, full))
                    self.assertFalse(paul_cast_names._is_first_name_of(family, full))
        for family, given in (("李", "明"), ("王", "雪"), ("李", "雪"), ("佐藤", "蓮"), ("林", "花子"),
                              ("李", "花子"), ("欧阳", "雪")):
            with self.subTest(family=family, given=given):
                self.assertTrue(paul_cast_names._is_part_of(family, family + given))
                self.assertTrue(paul_cast_names._is_first_name_of(given, family + given))
        self.assertTrue(paul_cast_names._is_part_of("森", "森美咲"))
        self.assertFalse(paul_cast_names._is_part_of("美", "森美咲"))
        for full in ("蓮見", "花蓮", "忍野", "宮殿", "王子", "佐藤", "田中", "中野", "欧阳",
                     "美咲", "太郎", "忍者", "長男", "蓮田", "蓮沼", "高山", "鈴村", "蓮子", "蓮華",
                     "忍術", "文字", "学校", "明日", "王国"):
            for part in full:
                with self.subTest(full=full, part=part):
                    self.assertFalse(paul_cast_names._is_part_of(part, full))
        for full, part in (("森 蓮", "森"), ("林 明", "明"), ("林 雪", "雪"), ("森美咲", "森"),
                           ("丁 蕾", "丁"), ("岸 蓮", "蓮"), ("秦 可", "可"), ("李明", "明"), ("森 蓮", "蓮")):
            rows = [("THE CLERK", [name]) for name in (full, part)]
            text = write_text(f"{full}, {part}, the clerk")
            expected = [{"name": "THE CLERK", "aliases": [full, part]}]
            self.assertEqual((expected, []), build_whole(rows, text))
            self.assertEqual(expected, build_parts([[row] for row in rows], text, people=[["THE CLERK", full, part]])[0])
        for name in ("蓮田", "蓮沼", "蓮華"):
            self.assertEqual(["蓮"], paul_cast_identity._get_lost_names(
                [{"name": name, "aliases": []}], [{"name": name, "aliases": ["蓮"]}], f"蓮が来た。{name}も来た。"))

    def test_a_shared_description_cannot_split_a_word_into_two_names(self):
        for full in ("蓮見", "月光", "花火", "森林", "竹林", "先輩", "叔父", "神父", "忍術", "文字", "学校", "明日",
                     "花蓮", "蓮花", "蓮華", "時間", "世界", "部屋", "仲間", "森蓮"):
            for part in full:
                with self.subTest(full=full, part=part):
                    self.assertFalse(paul_cast_names._is_part_of(part, full))
                    self.assertFalse(paul_cast_names._is_first_name_of(part, full))
                    rows = [("THE CLERK", [name]) for name in (full, part)]
                    text = write_text(f"{full}, {part}, the clerk")
                    expected = [{"name": name, "aliases": []} for name in ("THE CLERK", full, part)]
                    self.assertCountEqual(expected, build_whole(rows, text)[0])
                    self.assertCountEqual(expected, build_parts([rows], text, clear=False)[0])

    def test_explicit_aliases_keep_unspaced_names_together(self):
        for full, part in (("森蓮", "蓮"), ("森蓮", "森"), ("林明", "明"), ("林雪", "雪"),
                           ("丁蕾", "丁"), ("岸蓮", "蓮"), ("秦可", "可"), ("辻航太", "辻"), ("辻優花", "辻"), ("森優花", "森")):
            with self.subTest(full=full, part=part):
                rows = [(full, [part])]
                text = f"{full}が来た。{part}は笑った。" * 3
                expected = [{"name": full, "aliases": [part]}]
                self.assertEqual((expected, []), build_whole(rows, text))
                self.assertEqual((expected, []), build_parts([rows], text)[:2])
        for family, given in (("辻", "航太"), ("辻", "優花"), ("森", "優花")):
            self.assertTrue(paul_cast_names._is_part_of(family, family + " " + given))

    def test_kinship_titles_can_be_joined_or_stacked(self):
        for suffix in ("ojii-san", "obaa-san", "otou-san", "okaa-san", "ojou-sama", "ojiisan", "obaasan",
                       "otousan", "okaasan", "oniichan", "onii-chan-san", "onee-sama-chan-san",
                       "ojī-san", "obā-san", "otō-san", "okā-san", "onī-sama", "onē-san", "ojō-sama",
                       "ojī-chan", "obā-chan", "jiisan", "baasan", "jiichan", "baachan", "neesan",
                       "nee-san", "aniki", "anego", "otōsan", "oji\u0304-san", "bōzu", "shishō", "kyō"):
            with self.subTest(suffix=suffix):
                first = "Satō-" + suffix
                self.assertTrue(paul_cast_names._is_first_name_of("SATO", first))
                self.assertTrue(paul_cast_names._is_first_name_of("SATO", first.upper().replace("-", "‑")))
                self.assertFalse(paul_cast_names._can_be_one_name(first, "Tanaka-" + suffix))
                self.assertFalse(paul_cast_names._is_part_of(suffix, first))
        self.assertTrue(paul_cast_names._is_first_name_of("Jean-Luc", "Jean-Luc-ojii-san"))
        self.assertFalse(paul_cast_names._is_first_name_of("Jean", "Jean-Luc-ojii-san"))
        self.assertFalse(paul_cast_names._is_first_name_of("Sato", "Sato-unknown-san"))
        self.assertFalse(paul_cast_names._is_first_name_of("Sato", "Sato-ojii-santa"))
        self.assertEqual("Jean-Luc", paul_cast_names._get_romanized_name_stem("Jean-Luc-ojī-san"))
        for role in ("Oji-san", "Ojī-san", "Otō-san", "Onē-san", "Ojō-sama"):
            for text in (role + " spoke.", role.upper() + " spoke.", "Now " + role + " spoke."):
                with self.subTest(text=text):
                    self.assertEqual("words", paul_cast_names._get_label_style(role.upper(), text))
                    self.assertEqual("words", paul_cast_names._get_label_kind(role.upper(), text))

    def test_a_particle_can_border_a_bare_name_or_follow_its_title(self):
        for particle in ("から", "より", "や", "か", "ね", "よ", "ば", "まで", "だけ", "こそ", "さえ", "しか",
                         "ほど", "など", "くらい", "ながら", "けど", "けれど", "って", "さ", "な", "わ", "ぞ", "ぜ", "だの"):
            with self.subTest(particle=particle):
                for title in ("", "さん", "ちゃん", "くん", "君", "先生", "先輩"):
                    text = f"蓮{title}{particle}。"
                    self.assertEqual("name", paul_cast_names._get_label_style("蓮", text), text)
                    self.assertEqual("name", paul_cast_names._get_label_style("蓮" + title, text), text)
                self.assertTrue(cast_list.get_cast_label_attestation("蓮-SAN", f"蓮‑san{particle}。"))
        for text in ("蓮さんは来た。", "蓮ちゃんは来た。", "駅から蓮まで。", "蘭や蓮が来た。", "「蓮など。」", "「蓮さんなど。」"):
            self.assertEqual("name", paul_cast_names._get_label_style("蓮", text), text)
        for text in ("花蓮ちゃんは来た。", "蓮見さんから。", "蓮さんぽ。", "蓮しずか。"):
            self.assertIsNone(paul_cast_names._get_label_style("蓮", text), text)
        for text in ("宮殿も", "神様も", "王様が"):
            self.assertIsNone(paul_cast_names._get_label_style(text[0], text), text)
        for text in ("蓮殿も", "宮殿も宮さんも", "月さんが", "王先生が"):
            self.assertEqual("name", paul_cast_names._get_label_style(text[0], text), text)
        self.assertIsNone(paul_cast_names._get_label_kind("蓮", "蓮さんは来た。"))

    @given(st.sampled_from(["ojii", "obaa", "otou", "okaa", "onii", "onee", "ojou", "ojī", "obā", "otō", "onē"]),
           st.lists(st.sampled_from(["chan", "san", "sama", "kun"]), min_size=1, max_size=8),
           st.sampled_from(["-", "‐", "‑", "−", "－", "–"]), st.sampled_from(["より", "や", "か", "から"]))
    @example("ojii", ["san"], "-", "から")
    @example("onii", ["chan", "san"], "‑", "や")
    @example("otō", ["san"], "‑", "など")
    def test_a_title_chain_preserves_only_its_own_name(self, address, titles, dash, particle):
        suffix = dash + dash.join([address, *titles])
        label = "蓮" + suffix
        self.assertTrue(paul_cast_names._is_first_name_of("蓮", label))
        self.assertFalse(paul_cast_names._can_be_one_name(label, "葵" + suffix))
        self.assertTrue(cast_list.get_cast_label_attestation(label.upper(), f"駅から{label}{particle}。"))
        self.assertFalse(cast_list.get_cast_label_attestation(label.upper(), f"駅から花{label}{particle}。"))

    def test_japanese_role_honorifics_stay_descriptions_and_separate_characters(self):
        filler = "これは普通の長い物語の文章です。" * 250
        for role in ("王様", "神様", "姫様", "母さん", "父さん", "兄さん", "姉さん", "奥さん", "娘さん"):
            with self.subTest(role=role):
                short_text = f"{role}が話した。佐藤が答えた。田中も笑った。"
                long_text = filler + short_text + "佐藤が笑った。田中が答えた。" * 5
                self.assertEqual("words", paul_cast_names._get_label_style(role, short_text))
                self.assertEqual("words", paul_cast_names._get_label_style(role, long_text))
                cast, _ = build_whole([(role, ["佐藤"]), (role, ["田中"])], long_text)
                self.assertCountEqual([{"name": name, "aliases": []} for name in (role, "佐藤", "田中")], cast)
        self.assertEqual("name", paul_cast_names._get_label_style("王先生", "王先生が話した。"))
        self.assertEqual("name", paul_cast_names._get_label_style("蓮さん", "蓮さんが話した。"))

    def test_single_kanji_honorific_direction_preserves_lost_and_refused_names(self):
        for titled, bare in (("蓮さん", "蓮"), ("蓮君", "蓮"), ("蓮先輩", "蓮"), ("蓮殿", "蓮")):
            with self.subTest(titled=titled, bare=bare):
                self.assertTrue(paul_cast_names._is_part_of(bare, titled))
                self.assertFalse(paul_cast_names._is_part_of(titled, bare))
                self.assertFalse(paul_cast_names._is_first_name_of(titled, bare))
        for left, right in (("蓮君", "蓮先輩"), ("蓮先輩", "蓮君"), ("蓮さん", "佐藤蓮"), ("蓮君", "蓮さん")):
            self.assertFalse(paul_cast_names._is_part_of(left, right), (left, right))
        self.assertTrue(paul_cast_names._is_part_of("蓮さん", "佐藤蓮さん"))
        self.assertTrue(paul_cast_names._is_part_of("蓮さん", "佐藤 蓮さん"))
        for lead, alias in (("蓮君", "蓮"), ("蓮先輩", "蓮"), ("蓮殿", "蓮"), ("蓮君", "蓮先輩")):
            with self.subTest(lead=lead, alias=alias):
                text = f"{lead}が来た。{alias}も笑った。"
                self.assertEqual([lead], paul_cast_identity._get_lost_names([], [{"name": lead, "aliases": [alias]}], text))
        contested_text = "蓮君が来た。蓮も笑った。庭の男が言った。門の男が答えた。" * 3
        contested_cast, _ = build_whole([("庭の男", ["蓮君", "蓮"]), ("門の男", ["蓮君", "蓮"])], contested_text)
        self.assertCountEqual([{"name": name, "aliases": []} for name in ("庭の男", "門の男", "蓮君")], contested_cast)
        refused_text = "蓮君が来た。蓮先輩も笑った。蓮君は話した。蓮先輩は答えた。" * 5
        self.assertEqual(
            [["蓮君"], ["蓮先輩"]],
            paul_cast_names._get_names_behind("THE TWINS", [{"蓮君": "蓮君", "蓮先輩": "蓮先輩"}], lambda _: True, refused_text),
        )
        self.assertEqual(
            [["蓮君"]],
            paul_cast_names._get_names_behind(
                "THE STRANGER", [{"蓮君": "蓮君", "蓮先輩": "蓮先輩"}], lambda key: key != "蓮先輩", refused_text,
            ),
        )
        self.assertCountEqual(
            [{"name": "蓮君", "aliases": []}, {"name": "蓮先輩", "aliases": []}],
            build_whole([("THE TWINS", ["蓮君", "蓮先輩"])], refused_text)[0],
        )

    @given(
        st.sampled_from(["蓮", "蓮さん", "蓮君", "蓮先輩", "蓮殿", "蓮-san", "佐藤蓮", "佐藤蓮さん", "森 蓮"]),
        st.sampled_from(["蓮", "蓮さん", "蓮君", "蓮先輩", "蓮殿", "蓮-san", "佐藤蓮", "佐藤蓮さん", "森 蓮"]),
    )
    @example("蓮", "蓮君")
    @example("蓮君", "蓮先輩")
    def test_is_part_of_is_antisymmetric_for_distinct_identity_keys(self, first, second):
        if paul_cast_names.get_speaker_identity_key(first) != paul_cast_names.get_speaker_identity_key(second):
            self.assertFalse(
                paul_cast_names._is_part_of(first, second) and paul_cast_names._is_part_of(second, first),
                (first, second),
            )

    def test_foreign_middle_dot_names_with_romanized_titles_keep_first_name_order(self):
        for given, family, full in (
                ("ノラ", "ベルク", "ノラ・ベルク-san"),
                ("ジョン", "スミス", "ジョン・スミス-san"),
                ("ノラ", "ベルク", "ノラ・ベルクさん"),
        ):
            with self.subTest(full=full):
                self.assertTrue(paul_cast_names._is_first_name_of(given, full))
                self.assertFalse(paul_cast_names._is_first_name_of(family, full))
        self.assertTrue(paul_cast_names._is_family_name_of_two("ベルク", ["ノラ・ベルク-san"], ["アナ"]))
        self.assertFalse(paul_cast_names._is_family_name_of_two("ノラ", ["ノラ・ベルク-san"], ["アナ"]))
        held = [
            ("ノラ・ベルク-san", "ノラ・ベルク-san", "the reply had it next to a refused name"),
            ("ベルク", "ノラ・ベルク-san", "the reply had it next to a refused name"),
        ]
        cast_by_family, _ = paul_cast_identity._get_cast_with_waiting_names([{"name": "ベルク", "aliases": []}], held)
        self.assertEqual([{"name": "ベルク", "aliases": []}, {"name": "ノラ・ベルク-san", "aliases": []}], cast_by_family)
        held_given = [
            ("ノラ・ベルク-san", "ノラ・ベルク-san", "the reply had it next to a refused name"),
            ("ノラ", "ノラ・ベルク-san", "the reply had it next to a refused name"),
        ]
        cast_by_given, _ = paul_cast_identity._get_cast_with_waiting_names([{"name": "ノラ", "aliases": []}], held_given)
        self.assertEqual([{"name": "ノラ", "aliases": []}], cast_by_given)

    def test_combining_marks_three_kanji_surnames_and_spaced_boundaries(self):
        for labeled, expected in (("Jose\u0301-san", "Jose\u0301"), ("Sato\u0302-san", "Sato\u0302"), ("सीता-san", "सीता")):
            with self.subTest(labeled=labeled):
                self.assertEqual(expected, paul_cast_names._get_romanized_name_stem(labeled))
        for short, full in (("大", "大久保蓮"), ("大", "大久保花子"), ("田", "久保田"), ("美", "美和 太郎"), ("蓮", "蓮正 太郎")):
            with self.subTest(short=short, full=full):
                self.assertFalse(paul_cast_names._is_part_of(short, full))
        self.assertTrue(paul_cast_names._is_part_of("蓮", "大久保蓮"))
        self.assertEqual("words", paul_cast_names._get_label_kind("SATO-SAN", "Now sato-san spoke."))

    def test_multiword_descriptions_with_romanized_suffixes_stay_words_and_separate_characters(self):
        for role, surface in (
                ("THE OJI-SAN", "the oji-san"),
                ("THE OBA-SAN", "the oba-san"),
                ("MY ONII-SAN", "my onii-san"),
                ("HER ONEE-SAN", "her onee-san"),
                ("THE KAMI-SAMA", "the kami-sama"),
                ("THE OJOU-SAMA", "the ojou-sama"),
                ("OLD OJI-SAN", "old oji-san"),
                ("THE HERO-SAMA", "the hero-sama"),
                ("THE SHOPKEEPER-SAN", "the shopkeeper-san"),
                ("THE MAN WITH A DOUBLE-CHIN", "the man with a double-chin"),
        ):
            with self.subTest(role=role):
                text = f"Now {surface} spoke. Now Sato replied. Now Tanaka laughed. Sato smiled. Tanaka nodded."
                self.assertEqual("words", paul_cast_names._get_label_style(role, text))
                self.assertEqual("words", paul_cast_names._get_label_style(role, f"{surface[:1].upper()}{surface[1:]} spoke."))
                cast, _ = build_whole([(role, ["SATO"]), (role, ["TANAKA"])], text)
                self.assertCountEqual([{"name": name, "aliases": []} for name in (role, "SATO", "TANAKA")], cast)
        self.assertEqual("name", paul_cast_names._get_label_style("CLARA HART-SAN", "Now Clara Hart-san spoke."))
        self.assertEqual("name", paul_cast_names._get_label_style("ノラ・ベルク-SAN", "Now ノラ・ベルク-san spoke."))
        foreign_text = "Now ノラ・ベルク-san spoke. Now ジョン・スミス-san spoke. Now the clerk spoke." * 2
        foreign_cast, _ = build_whole([("THE CLERK", ["ノラ・ベルク-SAN"]), ("THE CLERK", ["ジョン・スミス-SAN"])], foreign_text)
        self.assertCountEqual(
            [{"name": name, "aliases": []} for name in ("THE CLERK", "ノラ・ベルク-SAN", "ジョン・スミス-SAN")],
            foreign_cast,
        )

    def test_two_kanji_surname_prefixes_and_spoken_roles_do_not_split(self):
        for short, full in (("伊", "伊藤太郎"), ("伊", "伊藤花子"), ("久", "久保太郎"), ("許", "許嫁"), ("嫁", "許嫁")):
            with self.subTest(short=short, full=full):
                self.assertFalse(paul_cast_names._is_part_of(short, full))

    def test_a_recurring_role_with_a_title_stays_a_description(self):
        for role in ("王様", "神様", "姫様", "母さん", "父さん", "兄さん", "姉さん", "奥さん", "娘さん", "王子様", "お母さん"):
            for count in (1, 2, 3, 6, 12):
                with self.subTest(role=role, count=count):
                    text = f"{role}が話した。" * count + "佐藤が笑った。田中が答えた。" * 6
                    self.assertEqual("words", paul_cast_names._get_label_style(role, text))
                    cast, _ = build_whole([(role, ["佐藤"]), (role, ["田中"])], text)
                    self.assertCountEqual([{"name": name, "aliases": []} for name in (role, "佐藤", "田中")], cast)
            self.assertIsNone(paul_cast_names._get_label_style(role, "佐藤が笑った。" * 6))
        for role in ("姫君", "校長先生", "隊長殿"):       # A build in parts must not link two replies through these either.
            with self.subTest(role=role):
                text = f"{role}が話した。佐藤が笑った。田中が答えた。" * 6
                self.assertIsNone(paul_cast_names._get_label_kind(role, text))
                cast = build_parts([[(role, ["佐藤"])], [(role, ["田中"])]], text, clear=False)[0]
                self.assertCountEqual([{"name": name, "aliases": []} for name in (role, "佐藤", "田中")], cast)

    def test_a_recurring_name_with_or_without_a_title_stays_a_name(self):
        for name in ("王先生", "王さん", "王君", "蓮さん", "神崎様", "姫野様", "母田さん", "父原さん", "佐藤蓮", "林花子",
                     "田中太郎", "王小明", "欧阳雪", "김민수", "박지영", "英雄"):
            for count in (3, 6, 12):
                with self.subTest(name=name, count=count):
                    self.assertEqual("name", paul_cast_names._get_label_style(name, f"{name}、話した。" * count))
        for name in ("王先生", "王さん", "王君", "蓮さん"):
            self.assertEqual("name", paul_cast_names._get_label_style(name, f"{name}が話した。"))

    @given(st.sampled_from(["José", "Satô", "Zoë", "ノラ", "ガブリエル", "ẹ\u0301", "रवि"]), st.sampled_from(["スミス", "ベルク", "ドゥガル"]),
           st.sampled_from(["・", "･", "·"]), st.sampled_from(["", "さん", "-san", "-onii-san", "‑sensei"]))
    @example("José", "スミス", "・", "-san")
    @example("Satô", "スミス", "・", "-san")
    @example("José", "スミス", "・", "さん")
    def test_an_accent_of_its_own_keeps_the_order_of_a_foreign_name(self, first, family, dot, title):
        for form in ("NFC", "NFD"):
            given_name, family_name, full = (unicodedata.normalize(form, part) for part in (first, family, first + dot + family + title))
            self.assertTrue(paul_cast_names._is_first_name_of(given_name, full), ascii(full))
            self.assertFalse(paul_cast_names._is_first_name_of(family_name, full), ascii(full))
            self.assertTrue(paul_cast_names._is_family_name_of_two(family_name, [full], ["アナ"]), ascii(full))
            self.assertFalse(paul_cast_names._is_family_name_of_two(given_name, [full], ["アナ"]), ascii(full))

    def test_a_voiced_kana_in_two_characters_keeps_the_family_name_first(self):
        for full, family, given_name in (("石田しずか", "石田", "しずか"), ("いしだ しずか", "いしだ", "しずか"), ("山田がく", "山田", "がく")):
            for form in ("NFC", "NFD"):
                with self.subTest(full=full, form=form):
                    family, given_name, full = (unicodedata.normalize(form, part) for part in (family, given_name, full))
                    self.assertTrue(paul_cast_names._is_first_name_of(given_name, full))
                    self.assertFalse(paul_cast_names._is_first_name_of(family, full))

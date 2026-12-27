"""Hypothesis property tests for the multilingual cast/speaker group guard (#3588).

Kept in a sibling ``test_property_*.py`` module so bare-Python CI shards without
Hypothesis never import Hypothesis from standard unit test modules.
"""

import json
import sys
import unicodedata
import unittest
from pathlib import Path

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import cast_list
import paul_cast_parsing
import speaker_identity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "faker_names.json"
FAKER_NAMES = sorted({
    name
    for pool in json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["names"].values()
    for name in pool
})

CJK_SINGLE_NAMES = (
    "林黛玉", "张三", "李四", "王熙凤", "诸葛亮", "郑和", "老和尚", "王和平",
    "二哥", "二小姐", "田中太郎", "田中花子", "太郎", "花子", "白石しのぶ",
    "さくら", "そら", "あきら", "佐藤ともこ", "田中和子", "伊達", "友達", "群衆の男",
    "ノラ・ベルク", "ジョン・スミス",
)

EU_SINGLE_NAMES = (
    "Le Comte", "L'Abbé", "La vieille femme", "Monsieur Morrel", "Le capitaine des gardes",
    "die alte Frau", "der Hauptmann", "der Schmied", "der Wächter", "das Mädchen",
    "der Hauptmann der Soldaten", "Frau Keller", "don Diego", "el Capitán", "el policía",
    "el capitán de los soldados", "Анна Петровна", "господин Крылов", "человек в толпе",
    "Les Brown", "Les Jones", "John Y. Smith", "ALICE", "BOB",
)

SINGLE_NAMES_ST = st.sampled_from(tuple(dict.fromkeys((*CJK_SINGLE_NAMES, *EU_SINGLE_NAMES, *FAKER_NAMES))))

MULTILINGUAL_GROUPS_ST = st.sampled_from((
    "众人", "村民们", "两兄弟", "一家人", "张三和李四", "张三／李四", "张三＆李四",
    "张三＋李四", "张三、李四", "两个村民", "一群村民", "村里的村民们",
    "みんな", "村人たち", "衛兵たち", "村人ら", "彼ら", "二人", "二人の男",
    "太郎と花子", "太郎・花子", "太郎、花子", "太郎／花子", "太郎＆花子",
    "les gardes", "les soldats", "les villageois", "la foule", "Alice et Bob",
    "die Soldaten", "die Wachen", "die Männer", "die Wächter", "Hans und Gretel",
    "los soldados", "las mujeres", "la multitud", "Juan y María",
    "толпа", "солдаты", "стражники", "близнецы", "Иван и Мария",
))

ALWAYS_SEPARATORS_ST = st.sampled_from(("/", "&", "+", "／", "＆", "＋", "、"))
KANJI_NAMES_ST = st.sampled_from(("张三", "李四", "王五", "林黛玉", "太郎", "花子", "田中太郎", "佐藤花子"))
CHINESE_NAMES_ST = st.sampled_from(("张三", "李四", "王五", "林黛玉", "薛宝钗"))
JAPANESE_NAMES_ST = st.sampled_from(("佐藤", "鈴木", "佐々木", "山田", "高橋"))
KATAKANA_PART_ST = st.sampled_from(("ノラ", "ベルク", "ジョン", "スミス", "アリス", "ボブ", "メアリー", "ホームズ"))


class MultilingualCastGroupPropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        """Every property test in this module stays on the shared CI profile."""
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(10, len(configured), sorted(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(
        group=MULTILINGUAL_GROUPS_ST,
        pair=st.lists(st.sampled_from(CJK_SINGLE_NAMES + EU_SINGLE_NAMES), min_size=2, max_size=2, unique=True),
        pad=st.sampled_from(("", " ", "  ", "\t")),
        use_nfd=st.booleans(),
        use_shy=st.booleans(),
    )
    @example(group="众人", pair=["张三", "李四"], pad="", use_nfd=False, use_shy=False)
    @example(group="村民们", pair=["张三", "李四"], pad="", use_nfd=False, use_shy=False)
    @example(group="两兄弟", pair=["张三", "李四"], pad="", use_nfd=False, use_shy=False)
    @example(group="一家人", pair=["张三", "李四"], pad="", use_nfd=False, use_shy=False)
    @example(group="张三和李四", pair=["张三", "李四"], pad="", use_nfd=False, use_shy=False)
    @example(group="张三／李四", pair=["张三", "李四"], pad="", use_nfd=False, use_shy=False)
    @example(group="张三＆李四", pair=["张三", "李四"], pad="", use_nfd=False, use_shy=False)
    @example(group="みんな", pair=["太郎", "花子"], pad="", use_nfd=False, use_shy=False)
    @example(group="村人たち", pair=["太郎", "花子"], pad="", use_nfd=False, use_shy=False)
    @example(group="二人", pair=["太郎", "花子"], pad="", use_nfd=False, use_shy=False)
    @example(group="太郎と花子", pair=["太郎", "花子"], pad="", use_nfd=False, use_shy=False)
    @example(group="太郎・花子", pair=["太郎", "花子"], pad="", use_nfd=False, use_shy=False)
    @example(group="真理子・ゆり子", pair=["真理子", "ゆり子"], pad="", use_nfd=False, use_shy=False)
    @example(group="老太太・老头子", pair=["老太太", "老头子"], pad="", use_nfd=False, use_shy=False)
    @example(group="部長・課長", pair=["太郎", "花子"], pad="", use_nfd=False, use_shy=False)
    @example(group="さくらとひなた", pair=["さくら", "ひなた"], pad="", use_nfd=False, use_shy=False)
    @example(group="兵士共", pair=["太郎", "花子"], pad="", use_nfd=False, use_shy=False)
    @example(group="太郎、花子", pair=["太郎", "花子"], pad="", use_nfd=False, use_shy=False)
    @example(group="les gardes", pair=["ALICE", "BOB"], pad="", use_nfd=False, use_shy=False)
    @example(group="die Soldaten", pair=["ALICE", "BOB"], pad="", use_nfd=False, use_shy=False)
    @example(group="los soldados", pair=["ALICE", "BOB"], pad="", use_nfd=False, use_shy=False)
    @example(group="толпа", pair=["ALICE", "BOB"], pad="", use_nfd=False, use_shy=False)
    def test_multilingual_groups_always_flagged_and_block_merges(self, group, pair, pad, use_nfd, use_shy):
        variant = unicodedata.normalize("NFD", group) if use_nfd else group
        if use_shy:
            variant = "\u00ad" + variant + "\u2060"
        variant = f"{pad}{variant}{pad}"
        self.assertIs(True, speaker_identity.is_group_speaker_label(variant), variant)
        self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(variant), variant)
        self.assertIs(False, speaker_identity.is_speaker_merge_allowed(variant, pair[0]), (variant, pair[0]))
        self.assertIs(False, speaker_identity.is_speaker_merge_allowed(pair[0], variant), (pair[0], variant))
        merged, dropped, _ = cast_list.merge_cast_window([], [{"name": variant, "aliases": pair}])
        self.assertEqual([], merged[0]["aliases"], (variant, merged))
        self.assertEqual(len(pair), len(dropped), (variant, dropped))

    @given(
        name=SINGLE_NAMES_ST,
        pad=st.sampled_from(("", " ", "  ")),
        use_nfd=st.booleans(),
        use_shy=st.booleans(),
    )
    @example(name="林黛玉", pad="", use_nfd=False, use_shy=False)
    @example(name="田中太郎", pad="", use_nfd=False, use_shy=False)
    @example(name="妹・ゆり子", pad="", use_nfd=False, use_shy=False)
    @example(name="课长・王", pad="", use_nfd=False, use_shy=False)
    @example(name="Une grande et très aimable dame", pad=" ", use_nfd=True, use_shy=True)
    @example(name="长子・李小明", pad="", use_nfd=False, use_shy=False)
    @example(name="ノラ・ベルク", pad="", use_nfd=False, use_shy=False)
    @example(name="die alte Frau", pad="", use_nfd=False, use_shy=False)
    @example(name="两位警察的女儿", pad=" ", use_nfd=False, use_shy=True)
    @example(name="Александр И. Петров", pad="", use_nfd=True, use_shy=False)
    @example(name="威廉・莎士比亚", pad=" ", use_nfd=False, use_shy=True)
    @example(name="芥川・龍之介", pad="", use_nfd=False, use_shy=False)
    @example(name="川端・康成", pad=" ", use_nfd=True, use_shy=True)
    @example(name="二人の母親である春子", pad="", use_nfd=False, use_shy=False)
    def test_individual_multilingual_names_stay_unblocked(self, name, pad, use_nfd, use_shy):
        variant = unicodedata.normalize("NFD", name) if use_nfd else name
        if use_shy:
            variant = "\u00ad" + variant + "\u2060"
        variant = f"{pad}{variant}{pad}"
        self.assertIs(False, speaker_identity.is_group_speaker_label(variant), variant)
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(variant), variant)
        self.assertIs(True, speaker_identity.is_speaker_merge_allowed(variant, "ALIAS"), variant)

    @given(count=st.sampled_from(("两位", "兩位", "三名", "几个", "一群")),
           adjective=st.sampled_from(("", "年轻的", "非常勇敢的", "年輕而高大的", "受傷的")),
           owner=st.sampled_from(("警察", "医生", "教练", "記者", "护士", "孩子")),
           head=st.sampled_from(("女儿", "翻译", "父亲", "老师")))
    @example(count="两位", adjective="", owner="警察", head="女儿")
    def test_mandarin_count_stops_at_a_possessor(self, count, adjective, owner, head):
        people = count + adjective + owner
        person = people + "的" + head
        for guard in (speaker_identity.is_group_speaker_label, paul_cast_parsing._is_cast_group_or_plural_label):
            self.assertTrue(guard(people), people)
            self.assertFalse(guard(person), person)
            self.assertTrue(guard(person + "们"), person)
        self.assertTrue(speaker_identity.is_speaker_merge_allowed(person, "ALIAS"))
        self.assertFalse(speaker_identity.is_speaker_merge_allowed(people, "ALIAS"))

    @given(number=st.integers(1, 99), noun=st.sampled_from(("гость", "стражник", "голос", "купец московский")),
           use_nfd=st.booleans(), upper=st.booleans())
    @example(number=1, noun="гость", use_nfd=False, upper=False)
    @example(number=2, noun="стражник", use_nfd=True, upper=True)
    def test_russian_numbered_speakers_are_one_person(self, number, noun, use_nfd, upper):
        def get_label(text):
            text = text.upper() if upper else text
            return unicodedata.normalize("NFD", text) if use_nfd else text
        one, both = get_label(f"{number}-й {noun}"), get_label(f"{number}-й {noun} и {number + 1}-й {noun}")
        for guard in (speaker_identity.is_group_speaker_label, paul_cast_parsing._is_cast_group_or_plural_label):
            self.assertFalse(guard(one), one)
            self.assertTrue(guard(both), both)

    @given(noun=st.sampled_from(("观众", "群众", "听众", "民众", "老百姓", "官兵", "觀眾")),
           one=st.sampled_from(("一名", "一位", "一个", "一個")), many=st.sampled_from(("两名", "几位", "一群", "所有")),
           adjective=st.sampled_from(("", "年轻的", "非常勇敢的", "受傷的", "又高又瘦的", "又累又饿的")))
    @example(noun="观众", one="一名", many="两名", adjective="")
    @example(noun="观众", one="一位", many="两位", adjective="又高又瘦的")
    def test_a_count_of_one_wins_over_a_crowd_noun(self, noun, one, many, adjective):
        for guard in (speaker_identity.is_group_speaker_label, paul_cast_parsing._is_cast_group_or_plural_label):
            self.assertFalse(guard(one + adjective + noun), one + adjective + noun)
            self.assertTrue(guard(many + adjective + noun), many + adjective + noun)
            self.assertTrue(guard(noun), noun)

    @given(
        left=KANJI_NAMES_ST,
        right=KANJI_NAMES_ST,
        sep=st.one_of(ALWAYS_SEPARATORS_ST, st.sampled_from(("・", "･", "と"))),
    )
    @example(left="张三", right="李四", sep="／")
    @example(left="张三", right="李四", sep="＆")
    @example(left="太郎", right="花子", sep="と")
    @example(left="太郎", right="花子", sep="・")
    @example(left="太郎", right="花子", sep="･")
    @example(left="太郎", right="花子", sep="、")
    def test_joined_cjk_names_always_blocked_in_both_helpers(self, left, right, sep):
        label = f"{left}{sep}{right}"
        self.assertIs(True, speaker_identity.is_group_speaker_label(label), label)
        self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(label), label)

    @given(left=CHINESE_NAMES_ST, right=CHINESE_NAMES_ST, sep=st.sampled_from("和与跟及"))
    @example(left="张三", right="李四", sep="和")
    @example(left="林平", right="李文", sep="和")
    def test_joined_chinese_names_always_blocked(self, left, right, sep):
        self.assertIs(True, speaker_identity.is_group_speaker_label(left + sep + right))
        self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(left + sep + right))

    @given(family=JAPANESE_NAMES_ST, given_name=st.sampled_from(("和佳奈", "和歌子", "和一郎", "与次郎", "与三郎")))
    @example(family="佐々木", given_name="与次郎")
    def test_japanese_given_names_with_a_joining_character_stay_unblocked(self, family, given_name):
        self.assertIs(False, speaker_identity.is_group_speaker_label(family + given_name))
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(family + given_name))

    @given(parts=st.lists(KATAKANA_PART_ST, min_size=2, max_size=3), initial=st.sampled_from(("", "H・", "J・R・")),
           title=st.sampled_from(("", "氏", "さん", "教授", "伯爵", "嬢")))
    @example(parts=["ノラ", "ベルク"], initial="", title="")
    @example(parts=["ジョン", "スミス"], initial="", title="")
    @example(parts=["ジョン", "ホームズ"], initial="H・", title="氏")
    def test_katakana_foreign_names_with_middle_dot_stay_unblocked(self, parts, initial, title):
        label = parts[0] + "・" + initial + "・".join(parts[1:]) + title
        self.assertIs(False, speaker_identity.is_group_speaker_label(label), label)
        self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(label), label)

    @given(
        label=st.one_of(MULTILINGUAL_GROUPS_ST, SINGLE_NAMES_ST),
        case_mode=st.sampled_from(("orig", "lower", "upper")),
    )
    @example(label="les gardes", case_mode="lower")
    @example(label="die Soldaten", case_mode="upper")
    @example(label="los soldados", case_mode="orig")
    @example(label="толпа", case_mode="upper")
    def test_single_source_agreement_and_case_invariance(self, label, case_mode):
        transformed = label.lower() if case_mode == "lower" else label.upper() if case_mode == "upper" else label
        si_result = speaker_identity.is_group_speaker_label(transformed)
        cl_result = paul_cast_parsing._is_cast_group_or_plural_label(transformed)
        self.assertEqual(speaker_identity.is_group_speaker_label(label), si_result, transformed)
        if si_result:
            self.assertIs(True, cl_result, transformed)


if __name__ == "__main__":
    unittest.main()

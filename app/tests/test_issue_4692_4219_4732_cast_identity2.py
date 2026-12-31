"""Regression tests for #4692, #4219, and #4732 (Lane DR-Cast-Identity-2).

Covers:
- #4692: Opposite-title follow-ups (title-surnames like MR. KING/MISS KING,
  abbreviated titles like SR./SRA. and M./MME., mixed-title undecided rows like
  TOBY HART [MR. TOBY HART, MISS HART], equivalent-title splits like
  MRS. LESLEY / MADAME LESLEY, rank-bearing relative chains like
  CAPTAIN HART [THE STRANGER] -> THE STRANGER [LADY HART, ANNE], and the
  crowd-row lost-name edge case).
- #4219: Multilingual cast group guard (Korean plurals, comma-joined CJK/Hangul
  speaker names, Italian/Portuguese/Spanish "e" pairs, and additional plural
  nouns) plus strict single-person false-positive controls across EN, ES, IT,
  PT, JA, ZH, KO.
- #4732: Whole-book cast build (--no-incremental) cut/filtered reply refusal
  and omitted-stop warning without leaking raw untrusted finish reasons.

All fixtures are synthetic or public/historical names.
"""

import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import badigadi_artifacts
import badigadi_llm
import cast_list
import generate_script
import paul_cast_identity
import paul_cast_names
import paul_cast_parsing
import paul_cast_parts
import speaker_identity
import three_pass_generate
from tests.refactor_patch_helpers import patch_family


class _CannedClient:
    """Minimal fake OpenAI client returning canned (content, finish_reason) tuples."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self._replies:
            item = self._replies.pop(0)
        else:
            item = ([], "stop")
        if isinstance(item, tuple):
            payload, finish_reason = item
        else:
            payload, finish_reason = item, "stop"
        content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    finish_reason=finish_reason,
                    message=types.SimpleNamespace(content=content),
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=200, completion_tokens=5),
        )


def _row_sets(cast):
    return [frozenset((row["name"], *row["aliases"])) for row in cast]


class Issue4692OppositeTitleFollowUpsTests(unittest.TestCase):
    """#4692: title-surnames, abbreviated titles, mixed rows, rank chains, crowd row."""

    def test_title_matching_surnames_split_opposite_titles_and_keep_same_person(self):
        for surname in ("KING", "PRINCE", "BISHOP", "MAJOR", "LORD", "DUKE", "BARON", "COUNT", "PASTOR", "GENERAL"):
            with self.subTest(surname=surname):
                self.assertTrue(paul_cast_names._are_two_of_a_family(f"MR. {surname}", f"MISS {surname}"))
                self.assertTrue(paul_cast_names._are_two_of_a_family(f"MR. TOBY {surname}", f"MISS {surname}"))
                self.assertFalse(paul_cast_names._are_two_of_a_family(f"MR. {surname}", f"MR. {surname}"))
                self.assertFalse(paul_cast_names._are_two_of_a_family(f"MISS {surname}", f"MRS. {surname}"))
                self.assertFalse(paul_cast_names._are_two_of_a_family(surname, f"MISS {surname}"))
                self.assertFalse(paul_cast_names._are_two_of_a_family(f"THE {surname}", f"MISS {surname}"))
                self.assertTrue(paul_cast_names._is_titled_name_of(f"MISS {surname}", f"MARY {surname}"))
                self.assertFalse(paul_cast_names._is_titled_name_of(
                    f"MISS {surname}", f"TOBY {surname}", (f"MR. {surname}",)))

        # Middle/double-barrel title-surname must not contradict itself.
        self.assertFalse(paul_cast_names._are_two_of_a_family("MISS KING HART", "MISS KING HART"))
        self.assertEqual(({"miss"}, "KING HART"), paul_cast_names._get_personal_titles_and_name("MISS KING HART"))
        self.assertEqual(({"king"}, ""), paul_cast_names._get_personal_titles_and_name("THE KING"))

        # End-to-end incremental build: MR. KING and MISS KING stay on separate rows.
        part = "Mr. King and Toby King and Miss King and the guard spoke."
        cast, _, _ = paul_cast_parts.request_incremental_cast(
            _CannedClient([
                [{"name": "TOBY KING", "aliases": ["MR. KING", "THE GUARD"]}],
                [{"name": "THE GUARD", "aliases": ["TOBY KING", "MISS KING"]}],
            ]),
            "fixture",
            f"{part}\n\n{part}",
            len(part) + 2,
            1000,
        )
        sets = _row_sets(cast)
        self.assertTrue(any({"TOBY KING", "MR. KING"} <= s and "MISS KING" not in s for s in sets), cast)
        self.assertTrue(any("MISS KING" in s and "MR. KING" not in s for s in sets), cast)

        # Mary King + Miles sharing THE GUARD must not give MISS KING to MILES.
        part2 = "Mary King and Miss King and Miles and the guard spoke."
        cast2, _, _ = paul_cast_parts.request_incremental_cast(
            _CannedClient([
                [{"name": "MARY KING", "aliases": ["THE GUARD"]}],
                [{"name": "MILES", "aliases": ["THE GUARD"]}],
                [{"name": "THE GUARD", "aliases": ["MISS KING", "MILES"]}],
            ]),
            "fixture",
            f"{part2}\n\n{part2}\n\n{part2}",
            len(part2) + 2,
            1000,
        )
        sets2 = _row_sets(cast2)
        self.assertFalse(any({"MILES", "MISS KING"} <= s for s in sets2), cast2)

    def test_abbreviated_and_european_opposite_titles_split_without_breaking_initials(self):
        for male, female in (
            ("SR. VEGA", "SRA. VEGA"),
            ("SR. VEGA", "SRTA. VEGA"),
            ("SR. VEGA", "SEÑORA VEGA"),
            ("M. LEBRUN", "MME. LEBRUN"),
            ("M. LEBRUN", "MADAME LEBRUN"),
            ("M. LEBRUN", "MLLE. LEBRUN"),
            ("SIGNOR CONTI", "SIGNORINA CONTI"),
            ("MR. HART", "MADAM HART"),
            ("SENHOR SILVA", "SENHORITA SILVA"),
        ):
            with self.subTest(male=male, female=female):
                self.assertTrue(paul_cast_names._are_two_of_a_family(male, female))
                self.assertTrue(paul_cast_names._are_two_of_a_family(female, male))

        # Same-person equivalences, English initial M., and bare M without period must NOT be split.
        for one, other in (
            ("SR. VEGA", "SEÑOR VEGA"),
            ("SRA. VEGA", "SEÑORA VEGA"),
            ("SRTA. VEGA", "SEÑORITA VEGA"),
            ("M. LEBRUN", "MONSIEUR LEBRUN"),
            ("M LEBRUN", "MME. LEBRUN"),
            ("MME. LEBRUN", "M LEBRUN"),
            ("M. HART", "MISS HART"),
            ("M. HART", "MRS. HART"),
            ("MADAM HART", "MRS. HART"),
            ("SISTER AGNES", "SR. AGNES"),
        ):
            with self.subTest(same=(one, other)):
                self.assertFalse(paul_cast_names._are_two_of_a_family(one, other))

        # End-to-end incremental build with SR. VEGA / SRA. VEGA.
        part = "Sr. Vega and Toby Vega and Sra. Vega and the guard spoke."
        cast, _, _ = paul_cast_parts.request_incremental_cast(
            _CannedClient([
                [{"name": "TOBY VEGA", "aliases": ["SR. VEGA", "THE GUARD"]}],
                [{"name": "THE GUARD", "aliases": ["TOBY VEGA", "SRA. VEGA"]}],
            ]),
            "fixture",
            f"{part}\n\n{part}",
            len(part) + 2,
            1000,
        )
        sets = _row_sets(cast)
        self.assertTrue(any({"TOBY VEGA", "SR. VEGA"} <= s and "SRA. VEGA" not in s for s in sets), cast)
        self.assertTrue(any("SRA. VEGA" in s and "SR. VEGA" not in s for s in sets), cast)

    def test_mixed_undecided_row_keeps_own_full_titled_name_and_splits_opposite(self):
        text = "Toby Hart and Mr. Toby Hart and Miss Hart spoke."
        cast, _, _, _ = paul_cast_parts._finalize_whole_book_cast(
            [{"name": "TOBY HART", "aliases": ["MR. TOBY HART", "MISS HART"]}], text
        )
        sets = _row_sets(cast)
        self.assertIn(frozenset({"TOBY HART", "MR. TOBY HART"}), sets)
        self.assertIn(frozenset({"MISS HART"}), sets)
        self.assertEqual(2, len(sets), cast)

        # Female equivalent: CLARA HART keeps MISS CLARA HART and CLARA, splits MR. HART.
        text_f = "Clara Hart and Miss Clara Hart and Clara and Mr. Hart spoke."
        cast_f, _, _, _ = paul_cast_parts._finalize_whole_book_cast(
            [{"name": "CLARA HART", "aliases": ["MISS CLARA HART", "CLARA", "MR. HART"]}], text_f
        )
        sets_f = _row_sets(cast_f)
        self.assertIn(frozenset({"CLARA HART", "MISS CLARA HART", "CLARA"}), sets_f)
        self.assertIn(frozenset({"MR. HART"}), sets_f)
        self.assertEqual(2, len(sets_f), cast_f)

        # Married-woman husband-name guard: MRS. TOBY HART must NOT claim TOBY HART over MR. HART.
        text_m = "Toby Hart and Mrs. Toby Hart and Mr. Hart spoke."
        cast_m, _, _, _ = paul_cast_parts._finalize_whole_book_cast(
            [{"name": "TOBY HART", "aliases": ["MRS. TOBY HART", "MR. HART"]}], text_m
        )
        sets_m = _row_sets(cast_m)
        self.assertFalse(any({"TOBY HART", "MRS. TOBY HART"} <= s for s in sets_m), cast_m)

        # LADY/PRINCESS courtesy-title guard: husband's given name stays split unless own first name is present.
        text_lady_husb = "John Russell and Lady John Russell and Mr. Russell spoke."
        cast_lh, _, _, _ = paul_cast_parts._finalize_whole_book_cast(
            [{"name": "JOHN RUSSELL", "aliases": ["LADY JOHN RUSSELL", "MR. RUSSELL"]}], text_lady_husb
        )
        self.assertFalse(any({"JOHN RUSSELL", "LADY JOHN RUSSELL"} <= s for s in _row_sets(cast_lh)), cast_lh)

        text_lady_own = "Catherine de Bourgh and Lady Catherine de Bourgh and Catherine and Mr. de Bourgh spoke."
        cast_lo, _, _, _ = paul_cast_parts._finalize_whole_book_cast(
            [{"name": "CATHERINE DE BOURGH", "aliases": ["LADY CATHERINE DE BOURGH", "CATHERINE", "MR. DE BOURGH"]}],
            text_lady_own,
        )
        sets_lo = _row_sets(cast_lo)
        self.assertIn(frozenset({"CATHERINE DE BOURGH", "LADY CATHERINE DE BOURGH", "CATHERINE"}), sets_lo)
        self.assertIn(frozenset({"MR. DE BOURGH"}), sets_lo)

        text_pr_husb = "Arthur Vane and Princess Arthur Vane and Mr. Vane spoke."
        cast_ph, _, _, _ = paul_cast_parts._finalize_whole_book_cast(
            [{"name": "ARTHUR VANE", "aliases": ["PRINCESS ARTHUR VANE", "MR. VANE"]}], text_pr_husb
        )
        self.assertFalse(any({"ARTHUR VANE", "PRINCESS ARTHUR VANE"} <= s for s in _row_sets(cast_ph)), cast_ph)

        text_pr_own = "Elena Vane and Princess Elena Vane and Elena and Mr. Vane spoke."
        cast_po, _, _, _ = paul_cast_parts._finalize_whole_book_cast(
            [{"name": "ELENA VANE", "aliases": ["PRINCESS ELENA VANE", "ELENA", "MR. VANE"]}], text_pr_own
        )
        sets_po = _row_sets(cast_po)
        self.assertIn(frozenset({"ELENA VANE", "PRINCESS ELENA VANE", "ELENA"}), sets_po)
        self.assertIn(frozenset({"MR. VANE"}), sets_po)

    def test_whole_book_and_parts_keep_equivalent_titles_together_when_split(self):
        text = "Lesley, Mr. Lesley, Mrs. Lesley, and Madame Lesley spoke."
        rows = [
            {"name": "LESLEY", "aliases": ["MR. LESLEY"]},
            {"name": "LESLEY", "aliases": ["MRS. LESLEY", "MADAME LESLEY"]},
        ]
        cast_w, _, _, _ = paul_cast_parts._finalize_whole_book_cast(rows, text)
        sets_w = _row_sets(cast_w)
        self.assertIn(frozenset({"MRS. LESLEY", "MADAME LESLEY"}), sets_w)
        self.assertIn(frozenset({"MR. LESLEY"}), sets_w)
        self.assertIn(frozenset({"LESLEY"}), sets_w)
        self.assertEqual(3, len(sets_w), cast_w)

        # Same in incremental parts.
        cast_p, _, _ = paul_cast_parts.request_incremental_cast(
            _CannedClient([
                [{"name": "LESLEY", "aliases": ["MR. LESLEY"]}],
                [{"name": "LESLEY", "aliases": ["MRS. LESLEY", "MADAME LESLEY"]}],
            ]),
            "fixture",
            f"{text}\n\n{text}",
            len(text) + 2,
            1000,
        )
        sets_p = _row_sets(cast_p)
        self.assertIn(frozenset({"MRS. LESLEY", "MADAME LESLEY"}), sets_p)
        self.assertTrue(any("MR. LESLEY" in s and "MRS. LESLEY" not in s for s in sets_p), cast_p)

        # An explicit "two people" answer keeps split equivalent titles on separate rows.
        combined = [{"name": "LESLEY", "aliases": ["MR. LESLEY", "MRS. LESLEY", "MADAME LESLEY"]}]
        _, _, split_without = paul_cast_identity._get_rows_without_two_of_a_family(combined, [rows], text, answers=())
        self.assertIn(frozenset({"MRS. LESLEY", "MADAME LESLEY"}), _row_sets(split_without))
        _, _, split_with = paul_cast_identity._get_rows_without_two_of_a_family(
            combined, [rows], text,
            answers=[(frozenset({"mrslesley"}), frozenset({"madamelesley"}), "two people")],
        )
        sets_split = _row_sets(split_with)
        self.assertIn(frozenset({"MRS. LESLEY"}), sets_split)
        self.assertIn(frozenset({"MADAME LESLEY"}), sets_split)
        self.assertFalse(any({"MRS. LESLEY", "MADAME LESLEY"} <= s for s in sets_split), split_with)

    def test_rank_bearing_relative_chain_keeps_anne_on_one_row(self):
        part = "Captain Hart and the stranger and Lady Hart and Anne spoke."
        for aliases in (["LADY HART", "ANNE"], ["ANNE", "LADY HART"]):
            with self.subTest(aliases=aliases):
                cast, _, _ = paul_cast_parts.request_incremental_cast(
                    _CannedClient([
                        [{"name": "CAPTAIN HART", "aliases": ["THE STRANGER"]}],
                        [{"name": "THE STRANGER", "aliases": aliases}],
                    ]),
                    "fixture",
                    f"{part}\n\n{part}",
                    len(part) + 2,
                    1000,
                )
                sets = _row_sets(cast)
                self.assertTrue(any({"ANNE", "LADY HART"} <= s and "CAPTAIN HART" not in s for s in sets), cast)
                self.assertTrue(any("CAPTAIN HART" in s and "ANNE" not in s and "LADY HART" not in s for s in sets), cast)

        # Safety control: when claimant HAS a given name (DR. CLARA HART), MISS HART must still split from MILES.
        part_ctrl = "Dr. Clara Hart and the guard and Miss Hart and Miles spoke."
        cast_ctrl, _, _ = paul_cast_parts.request_incremental_cast(
            _CannedClient([
                [{"name": "DR. CLARA HART", "aliases": ["THE GUARD"]}],
                [{"name": "THE GUARD", "aliases": ["MISS HART", "MILES"]}],
            ]),
            "fixture",
            f"{part_ctrl}\n\n{part_ctrl}",
            len(part_ctrl) + 2,
            1000,
        )
        self.assertFalse(any({"MISS HART", "MILES"} <= s for s in _row_sets(cast_ctrl)), cast_ctrl)

        # Safety control: when second name is a full name with a different surname (MILES VANE), keep split.
        part_full = "Captain Hart and the stranger and Lady Hart and Miles Vane spoke."
        cast_full, _, _ = paul_cast_parts.request_incremental_cast(
            _CannedClient([
                [{"name": "CAPTAIN HART", "aliases": ["THE STRANGER"]}],
                [{"name": "THE STRANGER", "aliases": ["LADY HART", "MILES VANE"]}],
            ]),
            "fixture",
            f"{part_full}\n\n{part_full}",
            len(part_full) + 2,
            1000,
        )
        self.assertFalse(any({"LADY HART", "MILES VANE"} <= s for s in _row_sets(cast_full)), cast_full)

    def test_crowd_row_next_to_existing_owner_preserves_other_person(self):
        # Whole-book base-parity edge case from #4692 comment.
        text = "Mr. Vane and Mr. Toby Hart and one of the crowd spoke."
        cast, _, _, _ = paul_cast_parts._finalize_whole_book_cast(
            [
                {"name": "MR. VANE", "aliases": []},
                {"name": "ONE OF THE CROWD", "aliases": ["MR. TOBY HART", "MR. VANE"]},
            ],
            text,
        )
        all_labels = {label for row in cast for label in (row["name"], *row["aliases"])}
        self.assertIn("MR. TOBY HART", all_labels, cast)
        self.assertIn("MR. VANE", all_labels, cast)

        # Incremental parts edge case from #4692 comment.
        text_p = "The guard, Miss Lucy Smith Jones, Mr. Smithjones, Mr. Toby Hart, and one of the crowd spoke."
        cast_p, _, _ = paul_cast_parts.request_incremental_cast(
            _CannedClient([[
                {"name": "THE GUARD", "aliases": ["MISS LUCY SMITH JONES", "MR. SMITHJONES"]},
                {"name": "ONE OF THE CROWD", "aliases": ["MR. TOBY HART", "MR. SMITHJONES"]},
            ]]),
            "fixture",
            text_p,
            len(text_p) + 50,
            1000,
        )
        all_labels_p = {label for row in cast_p for label in (row["name"], *row["aliases"])}
        self.assertIn("MR. TOBY HART", all_labels_p, cast_p)
        self.assertIn("MR. SMITHJONES", all_labels_p, cast_p)
        self.assertIn("MISS LUCY SMITH JONES", all_labels_p, cast_p)


class Issue4219MultilingualCastGroupGuardTests(unittest.TestCase):
    """#4219: Korean plurals, CJK comma-joined names, IT/PT/ES 'e' pairs, extra plurals, and FP controls."""

    POSITIVE_CASES = (
        # Korean plurals & collective nouns
        "사람들", "병사들", "학생들", "마을 사람들", "경비병들", "아이들", "아들들",
        "마을의 사람들", "마을의사람들", "마을의군중", "왕의 병사들", "모두", "군중", "쌍둥이",
        # Comma-joined CJK/Hangul speaker names
        "张三，李四", "张三,李四", "王五，赵六", "林黛玉，薛宝钗",
        "太郎，花子", "太郎,花子", "田中，佐藤", "김철수, 박영희", "철수，영희",
        # Italian / Portuguese / Spanish "e" pairs
        "Marco e Lucia", "MARCO E LUCIA", "Paolo e Francesca", "il re e la regina",
        "un uomo e una donna", "signor Rossi e signora Rossi",
        "João e Maria", "JOÃO E MARIA", "Pedro e Ana", "o homem e a mulher",
        "um homem e uma mulher", "senhor Silva e senhora Silva",
        "Juan e Inés", "JUAN E INÉS", "Carlos e Isabel", "Elena e Irene",
        "Pedro e Ignacio", "padre e hijo", "madre e hija",
        # Additional plural nouns
        "gli abitanti", "GLI ABITANTI", "gli stranieri", "gli esploratori", "i cittadini", "le ragazze", "gli ospiti",
        "os aldeões", "OS ALDEÕES", "os pais", "os exploradores", "os habitantes", "os cidadãos", "os vizinhos",
        "as crianças", "os amigos",
        "騎士団", "両親", "魔物ども", "悪党ども",
    )

    NEGATIVE_CONTROLS = (
        # English
        "Smith, Jr.", "Smith, Sr.", "John Smith, III", "John Smith, PhD",
        "John Smith, Captain", "Alice, the Maid",
        "Robert E Lee", "John E. Smith", "John E Martin", "Mary E Jones",
        # Spanish compound surnames & single names
        "Eduardo Dato e Iradier", "EDUARDO DATO E IRADIER",
        "Pedro Díaz e Ibarra", "Antonio Maura e Ibáñez", "Ana García e Hidalgo",
        "José Ortega y Gasset", "Carlos de los Santos", "el capitán",
        # Italian single names & descriptions
        "il figlio di Marco e Lucia", "la madre di Paolo e Francesca",
        "un uomo vecchio e saggio", "il re di Napoli e di Sicilia",
        "Le Comte", "il capitano", "Marco Rossi",
        # Portuguese single names & descriptions
        "o filho de João e Maria", "a mãe de Pedro e Ana",
        "o homem alto e magro", "o rei de Portugal e dos Algarves",
        "o aldeão", "o capitão", "João Silva",
        # Japanese single names + title/epithet after comma
        "太郎、隊長", "太郎，隊長", "太郎,隊長", "佐藤、課長", "鈴木一郎、探偵",
        "隊長、太郎", "花子、姫", "田中太郎", "若い、背の高い男",
        # Chinese single names + title/epithet after comma
        "张三，队长", "张三,队长", "王明，老师", "李四，老板", "队长，张三",
        "优雅，高贵的夫人", "张三", "王和平",
        # Korean singular words ending in 들 & singular descriptions
        "아들", "큰아들", "막내아들", "왕의 아들", "왕의아들", "병사들의 대장", "군중의대장",
        "버들", "산들", "김철수", "박영희", "김철수, 대장", "선생님",
    )

    def test_positive_group_labels_detected_across_all_guards(self):
        for label in self.POSITIVE_CASES:
            with self.subTest(label=label):
                self.assertIs(True, speaker_identity.is_group_speaker_label(label))
                self.assertIs(True, paul_cast_parsing._is_cast_group_or_plural_label(label))
                self.assertIs(False, three_pass_generate.is_cast_alias_allowed(label, "ALICE"))

    def test_negative_single_person_controls_stay_unblocked(self):
        for label in self.NEGATIVE_CONTROLS:
            with self.subTest(label=label):
                self.assertIs(False, speaker_identity.is_group_speaker_label(label))
                self.assertIs(False, paul_cast_parsing._is_cast_group_or_plural_label(label))
                self.assertIs(True, three_pass_generate.is_cast_alias_allowed(label, "ALICE"))

    def test_names_and_single_people_that_look_like_new_group_words_stay_unblocked(self):
        for label in (
            "JURI", "JÜRI", "GIOVANI", "CASAL", "VECCHI", "BANDO",                       # names of people
            "IL SIGNORE", "SIGNORE", "UN SIGNORE", "IL VECCHIO SIGNORE",                 # one gentleman
            "DER SOHN VON ANNA UND OTTO", "IL SERVO DI MARCO E LUCIA", "UN PADRE E MARITO",
            "诸葛亮，丞相", "张三，铁匠", "王五，厨师", "张三，士兵", "孙悟空，齐天大圣", "太郎，大工", "太郎，花子の父",
            "김철수, 대장장이", "박영희, 간호사", "김철수, 마을 대장장이", "이순신, 조선의 장군",
        ):
            with self.subTest(label=label):
                self.assertIs(False, speaker_identity.is_group_speaker_label(label))
                self.assertIs(True, three_pass_generate.is_cast_alias_allowed(label, "ALICE"))
        for label in ("LE SIGNORE", "LE DUE SIGNORE", "I SIGNORI", "O CASAL", "GLI ANZIANI", "国王，王后", "老师，学生"):
            with self.subTest(group=label):
                self.assertIs(True, speaker_identity.is_group_speaker_label(label))

    def test_single_people_keep_their_aliases_in_a_cast_build(self):
        for names, text in (
            (["JURI", "MISS HAN", "JURI HAN"], "Juri Han spoke. Juri spoke. Miss Han left."),
            (["IL SIGNORE", "PAOLO ROSSI", "SIGNOR ROSSI"], "Paolo Rossi parlava. Il signore disse. Il signor Rossi usciva."),
            (["SISTER AGNES", "SR. AGNES"], "Sister Agnes spoke. Sr. Agnes spoke. Sister Agnes left."),
        ):
            with self.subTest(names=names):
                cast, _, _ = paul_cast_parts.request_incremental_cast(
                    _CannedClient([[{"name": names[0], "aliases": names[1:]}]]), "fixture", text, len(text) + 2, 1000)
                self.assertEqual([frozenset(names)], _row_sets(cast))

    def test_cast_merge_blocks_aliasing_two_characters_under_new_group_labels(self):
        cases = (
            ("사람들", ["김철수", "박영희"], "사람들 김철수 박영희"),
            ("张三，李四", ["张三", "李四"], "张三，李四 说道。张三 说道。李四 说道。"),
            ("Marco e Lucia", ["Marco", "Lucia"], "Marco e Lucia spoke. Marco spoke. Lucia spoke."),
            ("João e Maria", ["João", "Maria"], "João e Maria spoke. João spoke. Maria spoke."),
            ("Juan e Inés", ["Juan", "Inés"], "Juan e Inés spoke. Juan spoke. Inés spoke."),
            ("gli abitanti", ["Marco", "Lucia"], "Gli abitanti spoke. Marco spoke. Lucia spoke."),
            ("os aldeões", ["João", "Maria"], "Os aldeões spoke. João spoke. Maria spoke."),
        )
        for group_label, aliases, text in cases:
            with self.subTest(group_label=group_label):
                rows = [{"name": group_label, "aliases": aliases}]
                reason = paul_cast_parts._get_group_rows_refusal_reason(rows, text, set())
                self.assertEqual(paul_cast_parsing._GROUP_TOO_MANY_ALIASES_REASON, reason)
                merged, _, _ = cast_list.merge_cast_window([], rows)
                self.assertEqual([], merged[0]["aliases"])
                # Whole-book finalization also preserves both speakers on separate rows without losing either (#4219).
                final_cast, _, _, _ = paul_cast_parts._finalize_whole_book_cast(
                    [{"name": aliases[1], "aliases": []}, {"name": group_label, "aliases": aliases}],
                    f"{text} {text} {text}",
                )
                present = {speaker_identity.get_speaker_identity_key(r["name"]) for r in final_cast}
                for alias in aliases:
                    self.assertIn(speaker_identity.get_speaker_identity_key(alias), present, final_cast)


class Issue4732WholeBookFinishReasonTests(unittest.TestCase):
    """#4732: whole-book cast build refuses filtered/interrupted replies and warns on omitted stop."""

    def _run_whole_book(self, content, finish_reason):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "book.txt"
            out = Path(directory) / "cast.json"
            private = Path(directory) / "responses.log"
            source.write_text("Alice and Bob spoke.\n", encoding="utf-8")
            out.write_bytes(b"previous complete cast")
            client = _CannedClient([(content, finish_reason)])
            stdout = io.StringIO()
            with patch("config_settings.load_app_config", return_value={}), \
                    patch("lmstudio_settings.get_active_llm_config", return_value={"model_name": "fixture"}), \
                    patch("llm_provider.make_run_client", return_value=client), \
                    patch_family((badigadi_artifacts, badigadi_llm, generate_script),
                                 "get_response_log_path", return_value=str(private)), \
                    patch("review_startup.get_failure_log_path", return_value=Path(directory) / "diag"), \
                    contextlib.redirect_stdout(stdout):
                code = cast_list.main([str(source), "--out", str(out), "--no-incremental"])
            saved = None if out.read_bytes() == b"previous complete cast" else json.loads(out.read_text(encoding="utf-8"))
            private_log = private.read_text(encoding="utf-8") if private.exists() else ""
            return code, stdout.getvalue(), private_log, saved

    def test_whole_book_refuses_content_filter_tool_calls_and_function_call(self):
        payload = json.dumps([{"name": "ALICE", "aliases": []}])
        for reason in ("content_filter", "tool_calls", "function_call"):
            with self.subTest(reason=reason):
                code, out_text, private_log, saved = self._run_whole_book(payload, reason)
                self.assertEqual(1, code, out_text)
                self.assertIsNone(saved, "Previous complete cast must be preserved on filtered/interrupted reply")
                self.assertIn(f'ended the reply with "{reason}", not with "stop"', out_text)
                self.assertIn("Nothing was saved.", out_text)
                self.assertIn(json.dumps(reason), private_log)

    def test_whole_book_warns_and_marks_provenance_when_stop_is_omitted_or_unknown(self):
        payload = json.dumps([{"name": "ALICE", "aliases": []}])
        for reason in (None, "", "eos", "PRIVATE-REASON\nError: forged"):
            with self.subTest(reason=reason):
                code, out_text, private_log, saved = self._run_whole_book(payload, reason)
                # Keeps #4636's documented whole-book escape hatch (exit 0), but alerts the user clearly.
                self.assertEqual(0, code, out_text)
                self.assertIsNotNone(saved)
                self.assertIn("WARNING:", out_text)
                self.assertIn('did not report "stop"', out_text)
                self.assertNotIn("PRIVATE-REASON", out_text)
                self.assertNotIn("forged", out_text)
                self.assertIs(True, saved["provenance"].get("finish_reason_warning"))
                self.assertIn(json.dumps(reason), private_log)

    def test_whole_book_stop_finish_reason_has_no_warning(self):
        payload = json.dumps([{"name": "ALICE", "aliases": []}])
        code, out_text, private_log, saved = self._run_whole_book(payload, "stop")
        self.assertEqual(0, code, out_text)
        self.assertIsNotNone(saved)
        self.assertNotIn("WARNING:", out_text)
        self.assertNotIn("finish_reason_warning", saved["provenance"])
        self.assertEqual("", private_log)
        # Unfinished reply advice no longer claims whole-book builds save a cut reply without a warning.
        advice = paul_cast_parts._get_unfinished_reply_text(None)
        self.assertIn("can save a cut reply.", advice)
        self.assertNotIn("without a warning", advice)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for Cast-in-Parts and whole-book cast identity (#4801, #4767, #4764, #4762).

All sentences and character sets are synthetic.
"""
import itertools
import unittest

import paul_cast_identity
import paul_cast_parts
from tests.test_cast_identity_graph import ENGLISH, build_parts, build_whole, get_groups, is_one_row, write_text
from tests.test_issue_4630_4594_4622_4626_cast_core import CROWD, GUARD, TALL, UNSPACED, WITH_CROWD, get_rows
from tests.test_issue_4679_cast_restatements import MILES, TEXT, read


class Issue4767NightlyCastIdentityTests(unittest.TestCase):
    """Four nightly Hypothesis cast-identity regressions (#4767)."""

    def test_contested_guard_row_preserves_competing_surname_and_miles(self):
        text = "Clara Hart spoke. Hart left. Miles stayed. The guard walked in."
        for names in (["HART", "MILES"], ["MILES", "HART"]):
            with self.subTest(names=names):
                cast, _, _, report = build_parts(
                    [[("CLARA HART", [GUARD])], [("HART", [GUARD])], [("CLARA HART", ["HART"])], [(GUARD, names)]],
                    text,
                    clear=False,
                )
                self.assertEqual(["completed"] * 4, [w["status"] for w in report])
                self.assertFalse(is_one_row(cast, "HART", "MILES"), cast)
                self.assertTrue(any("HART" in g for g in get_groups(cast)), cast)
                self.assertTrue(any("MILES" in g for g in get_groups(cast)), cast)
        # Positive control: after HART is contested with CLARA HART, THE GUARD [HART, TOBY HART] still links HART to TOBY HART.
        toby_text = "Clara Hart spoke. Hart left. Toby Hart arrived. The guard walked in."
        toby_cast, _, _, _ = build_parts(
            [[("CLARA HART", [GUARD])], [("HART", [GUARD])], [("CLARA HART", ["HART"])], [(GUARD, ["HART", "TOBY HART"])]],
            toby_text,
            clear=False,
        )
        self.assertTrue(is_one_row(toby_cast, "HART", "TOBY HART"), toby_cast)

    def test_whole_book_cast_preserves_disputed_speaker_from_group_mention(self):
        text = "A man in the crowd asked Toby to wait. The guard spoke to Hart."
        for rows in (
            [("A MAN IN THE CROWD", ["TOBY"]), (GUARD, ["TOBY", "HART"])],
            [(GUARD, ["TOBY", "HART"]), ("A MAN IN THE CROWD", ["TOBY"])],
        ):
            with self.subTest(rows=rows):
                cast, _ = build_whole(rows, text)
                groups = get_groups(cast)
                self.assertTrue(any("TOBY" in g for g in groups), cast)
                self.assertFalse(is_one_row(cast, "TOBY", "HART"), cast)
        # Negative control: a named lead claiming TOBY keeps TOBY out of standalone promotion.
        named_cast, _ = build_whole(
            [("A MAN IN THE CROWD", ["TOBY"]), ("MILES", ["TOBY"])],
            "A man in the crowd spoke to Toby. Miles answered Toby.",
        )
        self.assertFalse(any("TOBY" in g for g in get_groups(named_cast)), named_cast)
        # Guard checks: promote at most one speaker per group-mention row, skip group keys, and require a disputed pair.
        two_names_text = "A man in the crowd met Toby and Miles. The guard met Hart."
        two_names_cast, _ = build_whole(
            [("A MAN IN THE CROWD", ["TOBY", "MILES"]), (GUARD, ["TOBY", "MILES", "HART"])],
            two_names_text,
        )
        self.assertTrue(any("TOBY" in g for g in get_groups(two_names_cast)), two_names_cast)
        self.assertFalse(any("MILES" in g for g in get_groups(two_names_cast)), two_names_cast)
        rows_no_dispute = [{"name": "A MAN IN THE CROWD", "aliases": ["TOBY"]}, {"name": GUARD, "aliases": ["TOBY", "HART"]}]
        no_dispute_cast, _ = paul_cast_identity._get_finished_cast(
            [{"name": "HART", "aliases": []}], [], [rows_no_dispute], rows_no_dispute, two_names_text
        )
        self.assertFalse(any("TOBY" in g for g in get_groups(no_dispute_cast)), no_dispute_cast)
        group_text = "A man in the crowd heard Thecrowd. The guard met Hart. The crowd cheered."
        group_rows = [{"name": "A MAN IN THE CROWD", "aliases": [UNSPACED]}, {"name": GUARD, "aliases": [UNSPACED, "HART"]}]
        group_cast, _ = paul_cast_identity._get_finished_cast(
            [{"name": "HART", "aliases": []}],
            [(UNSPACED, "A MAN IN THE CROWD", "more than one character claims it")],
            [[*group_rows, {"name": CROWD, "aliases": []}]],
            group_rows,
            group_text,
        )
        self.assertFalse(any(UNSPACED in g for g in get_groups(group_cast)), group_cast)

    def test_repeating_known_labels_across_rows_keeps_part_and_miles(self):
        text = "The guard met Hart. Mabel saw the tall man. Miles waited."
        restated = [("MABEL", [GUARD, TALL]), (GUARD, ["HART"]), (TALL, [GUARD])]
        for perm in itertools.permutations(restated):
            with self.subTest(perm=perm):
                cast, dropped, model, report = build_parts(
                    [[(GUARD, ["HART", "MABEL", TALL])], [*perm, ("MILES", [])]],
                    text,
                )
                self.assertEqual([("completed", 1), ("completed", 1)], [(w["status"], w["attempts"]) for w in report])
                self.assertEqual({frozenset({GUARD, "HART", "MABEL", TALL}), frozenset({"MILES"})}, get_groups(cast))
                self.assertEqual(([], []), (model.questions, dropped))
        # Negative control: two named leads and a bare description row still refuse.
        _, _, _, bad_report = build_parts(
            [[(GUARD, ["CLARA HART", "MILES"])], [("CLARA HART", ["MILES"]), ("MILES", [GUARD]), (GUARD, [])]],
            ENGLISH,
        )
        self.assertEqual(["completed", "refused"], [w["status"] for w in bad_report])
        # Direct guard checks on _get_rows_per_known_person: neither two named leads nor a bare row collapses.
        prior_val = ("theguard", frozenset({"hart", "mabel", "thetallman"}), (GUARD, "HART", "MABEL", TALL))
        prior_map = {key: prior_val for key in ("theguard", "hart", "mabel", "thetallman")}
        two_named_leads = [{"name": "MABEL", "aliases": [GUARD]}, {"name": "HART", "aliases": [GUARD]}]
        self.assertEqual(2, len(paul_cast_identity._get_rows_per_known_person(two_named_leads, prior_map, text, frozenset())))
        with_bare_row = [{"name": "MABEL", "aliases": [GUARD, TALL]}, {"name": GUARD, "aliases": ["HART"]}, {"name": TALL, "aliases": []}]
        self.assertEqual(3, len(paul_cast_identity._get_rows_per_known_person(with_bare_row, prior_map, text, frozenset())))

    def test_unspaced_crowd_alias_with_description_does_not_link_toby_and_tall_man(self):
        text = "Toby passed the guard. The tall man nodded. The crowd roared. Thecrowd cheered."
        cast, _, _, report = build_parts(
            [[("TOBY", [UNSPACED])], [(UNSPACED, [CROWD, TALL])]],
            text,
        )
        self.assertEqual(["completed", "completed"], [w["status"] for w in report])
        self.assertFalse(is_one_row(cast, "TOBY", UNSPACED), cast)
        self.assertFalse(is_one_row(cast, "TOBY", TALL), cast)
        # Whole-book build also drops folded THECROWD from TOBY when THECROWD pairs with THE CROWD and THE TALL MAN.
        whole_cast, _ = build_whole([("TOBY", [UNSPACED]), (UNSPACED, [CROWD, TALL])], text)
        self.assertFalse(is_one_row(whole_cast, "TOBY", UNSPACED), whole_cast)
        self.assertFalse(is_one_row(whole_cast, "TOBY", TALL), whole_cast)
        # Separate rows without THE CROWD inside THECROWD's own row still keep THECROWD [THE TALL MAN].
        kept_cast, _, _, _ = build_parts([[(UNSPACED, [TALL]), (GUARD, [CROWD])]], WITH_CROWD)
        self.assertEqual([(GUARD,), (UNSPACED, TALL)], get_rows(kept_cast))


class Issue4764AccentOrderInvarianceTests(unittest.TestCase):
    """Accented vs unaccented reverse reply order invariance (#4764)."""

    def test_accented_and_unaccented_jose_stay_separate_in_both_orders(self):
        text = write_text(
            "Jose Moreno, el hombre viejo, Señor de León, José de León, Jose, Don Jose, "
            "el guardia, el hombre alto, José, el cocinero, Miles, Miles Vane"
        )
        first = [("JOSE MORENO", ["EL HOMBRE VIEJO"]), ("SEÑOR DE LEÓN", ["JOSÉ DE LEÓN"])]
        w2_short = [("JOSE", ["DON JOSE", "JOSE MORENO"]), ("EL GUARDIA", ["EL HOMBRE ALTO", "JOSÉ DE LEÓN", "JOSÉ"])]
        w2_full = read(
            "JOSE [DON JOSE, JOSE MORENO]; JOSE [DON JOSE, JOSE MORENO, EL HOMBRE VIEJO]; "
            "EL HOMBRE VIEJO []; EL HOMBRE ALTO [EL GUARDIA, JOSÉ DE LEÓN, SEÑOR DE LEÓN]; "
            "EL GUARDIA [JOSÉ DE LEÓN]; EL GUARDIA [EL HOMBRE ALTO, JOSÉ DE LEÓN, JOSÉ]"
        )
        for label, w2 in (("short", w2_short), ("full", [*w2_full, MILES])):
            casts = []
            for order_name, ordered in (("forward", w2), ("reverse", w2[::-1])):
                with self.subTest(case=label, order=order_name):
                    cast, _, _, report = build_parts([first, ordered], text)
                    self.assertEqual([("completed", 1), ("completed", 1)], [(w["status"], w["attempts"]) for w in report])
                    self.assertTrue(is_one_row(cast, "JOSE", "DON JOSE"), cast)
                    self.assertFalse(is_one_row(cast, "JOSÉ", "DON JOSE"), cast)
                    self.assertTrue(is_one_row(cast, "SEÑOR DE LEÓN", "JOSÉ DE LEÓN"), cast)
                    self.assertFalse(is_one_row(cast, "JOSE MORENO", "SEÑOR DE LEÓN"), cast)
                    casts.append(get_groups(cast))
            self.assertEqual(casts[0], casts[1])

        # Explicit bare JOSE [] vs description-derived JOSÉ stays order-invariant too.
        bare_w2 = [("JOSE", []), ("EL GUARDIA", ["EL HOMBRE ALTO", "JOSÉ DE LEÓN", "JOSÉ"])]
        bare_fwd = get_groups(build_parts([first, bare_w2], text)[0])
        bare_rev = get_groups(build_parts([first, bare_w2[::-1]], text)[0])
        self.assertEqual(bare_fwd, bare_rev)
        self.assertTrue(any("JOSE" in g for g in bare_rev), bare_rev)

    def test_description_derived_accent_rows_prefer_row_with_aliases_in_both_orders(self):
        text = write_text(
            "Jose Moreno, el hombre viejo, Señor de León, José de León, Jose, Don Jose, "
            "el guardia, el hombre alto, José"
        )
        first = [("JOSE MORENO", ["EL HOMBRE VIEJO"]), ("SEÑOR DE LEÓN", ["JOSÉ DE LEÓN"])]
        w2 = [
            ("EL GUARDIA", ["EL HOMBRE ALTO", "JOSÉ DE LEÓN", "JOSÉ"]),
            ("EL HOMBRE VIEJO", ["JOSE MORENO", "JOSE", "DON JOSE"]),
        ]
        fwd = get_groups(build_parts([first, w2], text)[0])
        rev = get_groups(build_parts([first, w2[::-1]], text)[0])
        self.assertEqual(fwd, rev)
        # Direct merge_cast_window check: bare JOSÉ [] before JOSE [DON JOSE] still preserves JOSE [DON JOSE].
        rows_a = [{"name": "JOSE", "aliases": ["DON JOSE"]}, {"name": "JOSÉ", "aliases": []}]
        rows_b = list(reversed(rows_a))
        self.assertEqual(
            [{"name": "JOSE", "aliases": ["DON JOSE"]}],
            paul_cast_parts.merge_cast_window([], rows_a)[0],
        )
        self.assertEqual(
            [{"name": "JOSE", "aliases": ["DON JOSE"]}],
            paul_cast_parts.merge_cast_window([], rows_b)[0],
        )


class Issue4762CastPartsFollowupsTests(unittest.TestCase):
    """Three Cast-in-Parts follow-up fixes (#4762)."""

    def test_longer_new_name_restatement_merges_without_splitting(self):
        wentworth_text = write_text("Captain Wentworth, Captain Frederick Wentworth, Miles, Miles Vane")
        for w2 in (
            [("CAPTAIN FREDERICK WENTWORTH", ["CAPTAIN WENTWORTH"]), MILES],
            [MILES, ("CAPTAIN FREDERICK WENTWORTH", ["CAPTAIN WENTWORTH"])],
        ):
            with self.subTest(case="wentworth", w2=w2):
                cast, _, model, report = build_parts(
                    [[("CAPTAIN WENTWORTH", [])], w2],
                    wentworth_text,
                    people=[{"CAPTAIN WENTWORTH", "CAPTAIN FREDERICK WENTWORTH"}],
                )
                self.assertEqual([("completed", 1), ("completed", 1)], [(w["status"], w["attempts"]) for w in report])
                self.assertTrue(is_one_row(cast, "CAPTAIN WENTWORTH", "CAPTAIN FREDERICK WENTWORTH"), cast)
                self.assertEqual([], model.questions)

        clara_w2 = [("CLARA", ["CLARA HART"]), ("CLARA HART", [GUARD]), MILES]
        for ordered in (clara_w2, clara_w2[::-1]):
            with self.subTest(case="clara", ordered=ordered):
                cast, _, model, report = build_parts(
                    [[("CLARA", [])], ordered],
                    TEXT,
                    people=[{"CLARA", "CLARA HART", GUARD}],
                )
                self.assertEqual([("completed", 1), ("completed", 1)], [(w["status"], w["attempts"]) for w in report])
                self.assertEqual({frozenset({"CLARA", "CLARA HART", GUARD}), frozenset({"MILES", "MILES VANE"})}, get_groups(cast))
                self.assertEqual([], model.questions)

        # Negative controls: shared first name or sisters must not merge.
        shared_text = TEXT + write_text("Clara Vane")
        shared_cast, _, _, _ = build_parts([[("CLARA", [])], clara_w2], shared_text)
        self.assertFalse(is_one_row(shared_cast, "CLARA", "CLARA HART"), shared_cast)

        sisters_text = write_text("Anne Hart, Mary Anne Hart, Miles, Miles Vane")
        sisters_cast, _, _, _ = build_parts([[("ANNE HART", [])], [("MARY ANNE HART", ["ANNE HART"]), MILES]], sisters_text)
        self.assertFalse(is_one_row(sisters_cast, "ANNE HART", "MARY ANNE HART"), sisters_cast)

        # Shared shorter titled name (two Captain Wentworths in text) must not merge with Captain Frederick Wentworth.
        two_captains_text = write_text("Captain Wentworth, Captain Frederick Wentworth, Captain Edward Wentworth, Miles, Miles Vane")
        two_captains_cast, _, _, _ = build_parts(
            [[("CAPTAIN WENTWORTH", [])], [("CAPTAIN FREDERICK WENTWORTH", ["CAPTAIN WENTWORTH"]), MILES]],
            two_captains_text,
        )
        self.assertFalse(is_one_row(two_captains_cast, "CAPTAIN WENTWORTH", "CAPTAIN FREDERICK WENTWORTH"), two_captains_cast)
        # Shared untitled 2-word name (Anne Hart Vane vs Anne Hart Stone) must check the shorter known key, not the longer new key.
        two_annes_text = write_text("Anne Hart, Anne Hart Vane, Anne Hart Stone, Miles, Miles Vane")
        two_annes_cast, _, _, _ = build_parts(
            [[("ANNE HART", [])], [("ANNE HART VANE", ["ANNE HART"]), ("ANNE HART STONE", [])]],
            two_annes_text,
        )
        self.assertFalse(is_one_row(two_annes_cast, "ANNE HART", "ANNE HART VANE"), two_annes_cast)

    def test_group_label_skips_one_person_question_and_completes_build(self):
        for windows in (
            [[(GUARD, ["CLARA HART"])], [(CROWD, [])], [(UNSPACED, ["CLARA HART"])], []],
            [[(GUARD, ["CLARA HART"])], [(UNSPACED, ["CLARA HART"])], [(CROWD, [])], []],
        ):
            with self.subTest(windows=windows):
                cast, _, model, report = build_parts(
                    windows,
                    TEXT,
                    people=[{GUARD, "CLARA HART", CROWD, UNSPACED}],
                )
                self.assertEqual(["completed"] * 4, [w["status"] for w in report])
                self.assertFalse(is_one_row(cast, "CLARA HART", CROWD), cast)
                if windows[1] == [(CROWD, [])]:
                    self.assertEqual([], model.questions)
        # Direct _get_people check: a group key leading a row naming two cast members skips the one-person question.
        row_labels = {"thecrowd": UNSPACED, "clarahart": "CLARA HART", "miles": "MILES"}
        row_cast = [{"name": "CLARA HART", "aliases": []}, {"name": "MILES", "aliases": []}]
        row_text = ENGLISH + " The speaker heard thecrowd cheer."
        _, group_doubts, _ = paul_cast_identity._get_people(
            row_cast, [(1, ["thecrowd", "clarahart", "miles"])], (), row_labels, row_text,
            group_keys=frozenset({"thecrowd"}),
        )
        self.assertEqual([], group_doubts)
        _, plain_doubts, _ = paul_cast_identity._get_people(
            row_cast, [(1, ["thecrowd", "clarahart", "miles"])], (), row_labels, row_text,
            group_keys=frozenset(),
        )
        self.assertTrue(plain_doubts)

    def test_titled_restatement_of_full_name_skips_redundant_question(self):
        cast, _, model, report = build_parts(
            [[(TALL, ["CLARA HART", GUARD])], [("CLARA HART", ["MISS CLARA HART", GUARD]), MILES]],
            TEXT,
            people=[{TALL, "CLARA HART", "MISS CLARA HART", GUARD}],
        )
        self.assertEqual([("completed", 1), ("completed", 1)], [(w["status"], w["attempts"]) for w in report])
        self.assertEqual({frozenset({TALL, "CLARA HART", "MISS CLARA HART", GUARD}), frozenset({"MILES", "MILES VANE"})}, get_groups(cast))
        self.assertEqual([], model.questions)
        # Negative control: bare family name HART with MISS HART keeps _get_row_links guard intact.
        near, claims = paul_cast_identity._get_row_links(
            [(1, ["hart", "misshart"])], {"hart": "HART", "misshart": "MISS HART"}
        )
        self.assertIn("misshart", claims["hart"])
        self.assertIn("misshart", near["hart"])


class Issue4801ThreePartMergeCastWindowTests(unittest.TestCase):
    """Three-part merge_cast_window label preservation and refusal fixes (#4801)."""

    def test_part3_competing_row_naming_owner_preserves_established_alias(self):
        people = (
            ("Clara Hart", "Miss Clara Hart", "Mrs. Clara Hart", "Clara", "the guard"),
            ("Toby Hart", "Mr. Toby Hart", "Toby", "Captain Toby Hart", "the cook"),
        )
        text = write_text(", ".join(itertools.chain(*people, ("Miles", "Miles Vane"))))
        part1 = [("CLARA HART", [GUARD]), ("CAPTAIN TOBY HART", ["THE COOK"])]
        part2 = [("MISS CLARA HART", [GUARD, "CLARA HART"]), (GUARD, []), ("CAPTAIN TOBY HART", ["THE COOK"])]
        part3 = [("CLARA HART", [GUARD]), ("CLARA", ["MISS CLARA HART", "CLARA HART"]), ("CAPTAIN TOBY HART", ["TOBY", "MR. TOBY HART"]), MILES]
        for ordered in (part3, part3[::-1]):
            with self.subTest(ordered=ordered):
                cast, _, _, report = build_parts([part1, part2, ordered], text, people=people)
                self.assertEqual(["completed"] * 3, [w["status"] for w in report])
                self.assertTrue(is_one_row(cast, "CLARA HART", "MISS CLARA HART"), cast)
                self.assertFalse(is_one_row(cast, "CLARA HART", "CAPTAIN TOBY HART"), cast)

    def test_part3_spanish_owner_and_alias_claim_does_not_refuse_part3(self):
        people = (
            ("José Moreno", "José", "Don José", "Señor Moreno", "el guardia"),
            ("Ana Moreno", "Ana", "Señora Moreno", "Doña Ana Moreno", "el hombre viejo"),
        )
        text = write_text(", ".join(itertools.chain(*people, ("Miles", "Miles Vane"))))
        part1 = [("SEÑOR MORENO", ["JOSÉ"]), ("DOÑA ANA MORENO", ["EL HOMBRE VIEJO"]), ("SEÑORA MORENO", ["DOÑA ANA MORENO", "EL HOMBRE VIEJO"])]
        part2 = [("DOÑA ANA MORENO", []), ("ANA MORENO", ["DOÑA ANA MORENO"])]
        part3 = [("SEÑORA MORENO", ["DOÑA ANA MORENO", "ANA MORENO"]), ("DON JOSÉ", []), ("ANA MORENO", ["ANA"]), MILES]
        for ordered in (part3, part3[::-1]):
            with self.subTest(ordered=ordered):
                cast, _, _, report = build_parts([part1, part2, ordered], text, people=people)
                self.assertEqual([("completed", 1)] * 3, [(w["status"], w["attempts"]) for w in report])
                self.assertTrue(is_one_row(cast, "DOÑA ANA MORENO", "ANA MORENO"), cast)
                self.assertTrue(is_one_row(cast, "DOÑA ANA MORENO", "ANA"), cast)
                self.assertTrue(any("DON JOSÉ" in g for g in get_groups(cast)), cast)
                self.assertTrue(is_one_row(cast, "MILES", "MILES VANE"), cast)

    def test_part3_japanese_honorific_pair_does_not_refuse_part3(self):
        people = (("山田花子", "花子", "花子さん", "山田花子さん"), ("佐藤太郎", "太郎", "太郎くん", "佐藤太郎さん"))
        other = ("次郎", ["山本次郎"])
        text = write_text(", ".join(itertools.chain(*people, (other[0], other[1][0]))), "今日は{}が来た。")
        part1 = [("山田花子", ["山田花子さん"]), ("花子さん", [])]
        part2 = [("山田花子さん", ["花子"]), ("山田花子", [])]
        part3 = [("花子", ["花子さん"]), ("花子さん", ["花子"]), ("佐藤太郎さん", ["佐藤太郎"]), other]
        for ordered in (part3, part3[::-1]):
            with self.subTest(ordered=ordered):
                cast, _, _, report = build_parts([part1, part2, ordered], text, people=people)
                self.assertEqual([("completed", 1)] * 3, [(w["status"], w["attempts"]) for w in report])
                self.assertTrue(is_one_row(cast, "佐藤太郎さん", "佐藤太郎"), cast)
                self.assertTrue(is_one_row(cast, "次郎", "山本次郎"), cast)
                self.assertFalse(is_one_row(cast, "山田花子", "佐藤太郎"), cast)
        # Negative control: unrelated canonical pair still triggers refusal.
        _, _, _, refused = build_parts(
            [[("MABEL", ["CLARA HART"]), ("MILES", [TALL])], [("CLARA HART", ["MILES"]), ("MILES", ["CLARA HART"])]],
            ENGLISH,
        )
        self.assertEqual(["completed", "refused"], [w["status"] for w in refused])
        # Direct guard check: a contested honorific alias that belonged to the same canonical owner still refuses.
        owner_dispute = paul_cast_parts._resolve_cast_window(
            [{"name": "花子", "aliases": ["花子さん"]}, {"name": "太郎", "aliases": []}],
            [{"name": "花子さん", "aliases": ["花子"]}, {"name": "太郎", "aliases": ["花子さん"]}],
            frozenset(),
        )
        self.assertIsNotNone(owner_dispute[3])

    def test_part3_unchanged_standalone_description_allows_restatement_rescue(self):
        people = (
            ("Toby Hart", "Mr. Toby Hart", "Captain Toby Hart", "Toby"),
            ("Clara Hart", "Miss Clara Hart", "Clara", "the guard"),
        )
        text = write_text(", ".join(itertools.chain(*people, ("Miles", "Miles Vane"))))
        part1 = [("TOBY HART", ["TOBY"]), ("CLARA HART", []), (GUARD, ["CLARA HART"])]
        part2 = [(GUARD, ["CLARA", "CLARA HART"]), (GUARD, []), ("CAPTAIN TOBY HART", ["TOBY HART"]), ("TOBY HART", ["TOBY", "CAPTAIN TOBY HART"])]
        part3 = [("MISS CLARA HART", [GUARD]), ("MR. TOBY HART", ["CAPTAIN TOBY HART"]), ("CAPTAIN TOBY HART", ["TOBY", "MR. TOBY HART"]), MILES]
        for ordered in (part3, part3[::-1]):
            with self.subTest(ordered=ordered):
                cast, _, _, report = build_parts([part1, part2, ordered], text, people=people)
                self.assertEqual([("completed", 1)] * 3, [(w["status"], w["attempts"]) for w in report])
                self.assertTrue(is_one_row(cast, "TOBY HART", "MR. TOBY HART"), cast)
                self.assertTrue(is_one_row(cast, "TOBY HART", "CAPTAIN TOBY HART"), cast)
                self.assertTrue(is_one_row(cast, "MILES", "MILES VANE"), cast)
                self.assertFalse(is_one_row(cast, "TOBY HART", "CLARA HART"), cast)
        # Direct _is_restatement check: standalone prior NAME (not description) cannot bypass duplicate-row rejection.
        prior_name_only = {
            "clara": ("clara", frozenset(), ("CLARA",)),
            "tobyhart": ("tobyhart", frozenset({"toby"}), ("TOBY HART", "TOBY")),
            "toby": ("tobyhart", frozenset({"toby"}), ("TOBY HART", "TOBY")),
        }
        self.assertFalse(paul_cast_parts._is_restatement(
            [{"name": "TOBY", "aliases": ["TOBY HART"]}, {"name": "CLARA", "aliases": [GUARD]}, {"name": "CLARA", "aliases": [TALL]}],
            [{"name": "TOBY HART", "aliases": ["TOBY"]}, {"name": "CLARA", "aliases": [GUARD]}, {"name": "CLARA", "aliases": [TALL]}],
            prior_name_only, ENGLISH, ENGLISH, frozenset(), is_refused=True,
        ))

    def test_part3_dispute_preserves_rewritten_part2_lead_and_longer_spanish_name(self):
        # Case 6: CAPTAIN TOBY HART led part 2, was folded into TOBY HART, then disputed in part 3.
        en_people = (
            ("Toby Hart", "Mr. Toby Hart", "Captain Toby Hart", "Toby"),
            ("Clara Hart", "Miss Clara Hart", "Clara", "the guard"),
        )
        en_text = write_text(", ".join(itertools.chain(*en_people, ("Miles", "Miles Vane"))))
        en_cast, _, _, en_rep = build_parts(
            [
                [("MISS CLARA HART", ["CLARA HART"]), ("TOBY HART", []), ("TOBY", [])],
                [("CAPTAIN TOBY HART", ["MR. TOBY HART", "TOBY HART"])],
                [("TOBY", ["CAPTAIN TOBY HART"]), ("MISS CLARA HART", []), MILES],
            ],
            en_text,
            people=en_people,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in en_rep])
        self.assertTrue(any("CAPTAIN TOBY HART" in g for g in get_groups(en_cast)), en_cast)

        # Case 8: DON PABLO led part 2 and stays preserved when part 3 introduces DON PABLO ORTEGA.
        es_people = (
            ("Lucía Ortega", "Lucía", "Señora Ortega", "Doña Lucía", "el guardia"),
            ("Pablo Ortega", "Pablo", "Señor Ortega", "Don Pablo", "Don Pablo Ortega", "el hombre viejo"),
        )
        es_text = write_text(", ".join(itertools.chain(*es_people, ("Miles", "Miles Vane"))))
        es_cast, _, _, es_rep = build_parts(
            [
                [("PABLO", ["PABLO ORTEGA"]), ("LUCÍA", ["DOÑA LUCÍA", "SEÑORA ORTEGA"]), ("LUCÍA", [])],
                [("SEÑORA ORTEGA", ["EL GUARDIA", "LUCÍA"]), ("SEÑORA ORTEGA", ["LUCÍA ORTEGA"]), ("DON PABLO", ["PABLO", "PABLO ORTEGA"])],
                [("DON PABLO ORTEGA", ["DON PABLO"]), ("LUCÍA", []), ("EL HOMBRE VIEJO", ["PABLO ORTEGA", "DON PABLO ORTEGA"]), MILES],
            ],
            es_text,
            people=es_people,
        )
        self.assertEqual(["completed"] * 3, [w["status"] for w in es_rep])
        self.assertTrue(any("DON PABLO" in g for g in get_groups(es_cast)), es_cast)
        self.assertFalse(is_one_row(es_cast, "PABLO", "LUCÍA"), es_cast)

    def test_merge_cast_window_does_not_contest_alias_when_owner_is_in_same_row(self):
        prev = [{"name": "CLARA HART", "aliases": ["MISS CLARA HART"]}]
        contrib = [{"name": "CLARA", "aliases": ["MISS CLARA HART", "CLARA HART"]}]
        merged, dropped, contested = paul_cast_parts.merge_cast_window(prev, contrib)
        self.assertEqual([{"name": "CLARA HART", "aliases": ["MISS CLARA HART"]}, {"name": "CLARA", "aliases": []}], merged)
        self.assertEqual(frozenset(), contested)
        self.assertIn(("MISS CLARA HART", "CLARA", "it is another character's name"), dropped)
        # Negative control: when the owner is NOT in the competing row, the alias IS still contested.
        merged2, _, contested2 = paul_cast_parts.merge_cast_window(prev, [{"name": "CLARA", "aliases": ["MISS CLARA HART"]}])
        self.assertEqual([{"name": "CLARA HART", "aliases": []}, {"name": "CLARA", "aliases": []}], merged2)
        self.assertEqual(frozenset({"missclarahart"}), contested2)

    def test_owner_and_alias_row_keeps_a_dispute_with_another_row_for_a_question(self):
        text = write_text("Hart, Toby, Toby Hart, Clara, Miss Vane, Clara Vane, the guard, Miles, Miles Vane")
        cases = (
            # TOBY [] rivals the claim of TOBY HART on TOBY. One question joins all three names.
            ([[("HART", ["TOBY"])], [("TOBY HART", ["HART", "TOBY"]), ("TOBY", [])]], {"HART", "TOBY", "TOBY HART"}, {"HART", "TOBY HART"}),
            # THE GUARD [MISS VANE] does the same for a description that repeats her title.
            ([[("CLARA", ["MISS VANE"])], [("CLARA VANE", [GUARD, "MISS VANE", "CLARA"]), (GUARD, ["MISS VANE"])]],
             {"CLARA", "MISS VANE", "CLARA VANE", GUARD}, {"CLARA", "CLARA VANE"}),
        )
        for (first, second), person, together in cases:
            for ordered in (second, second[::-1]):
                with self.subTest(ordered=ordered):
                    cast, _, model, report = build_parts([first, ordered], text, people=[person])
                    self.assertEqual([("completed", 1), ("completed", 1)], [(w["status"], w["attempts"]) for w in report])
                    self.assertTrue(is_one_row(cast, *together), cast)
                    self.assertTrue(model.questions)
        # Positive control: without the second claim, the alias stays with HART and one question joins TOBY HART.
        lone_cast, _, _, _ = build_parts([[("HART", ["TOBY"])], [("TOBY HART", ["TOBY", "HART"])]], text, people=[{"HART", "TOBY", "TOBY HART"}])
        self.assertEqual({frozenset({"HART", "TOBY", "TOBY HART"})}, get_groups(lone_cast))

    def test_lenient_admission_leaves_the_dispute_in_the_merge(self):
        prev = [{"name": "HART", "aliases": ["TOBY"]}]
        reply = [{"name": "TOBY HART", "aliases": ["HART", "TOBY"]}, {"name": "TOBY", "aliases": []}]
        for rows in (reply, reply[::-1]):
            with self.subTest(rows=rows):
                self.assertEqual(frozenset({"toby"}), paul_cast_parts.merge_cast_window(prev, rows)[2])
                lenient = paul_cast_parts._resolve_cast_window(prev, rows, frozenset(), is_lenient=True)
                self.assertEqual(frozenset(), lenient[2])

    def test_japanese_first_name_with_a_title_still_proves_whose_row_it_is(self):
        text = write_text("店の女, 美咲さん, 佐藤美咲, 美咲", "今日は{}が来た。")
        first, second = [("店の女", ["美咲さん", "佐藤美咲"])], [("美咲さん", ["佐藤美咲"]), ("美咲", ["店の女", "美咲さん"])]
        person = {"店の女", "美咲さん", "佐藤美咲", "美咲"}
        for ordered in (second, second[::-1]):
            with self.subTest(ordered=ordered):
                self.assertEqual({frozenset(person)}, get_groups(build_parts([first, ordered], text, people=[person])[0]))
        # 鈴木健さん has no space, so it can't show that 鈴木健 has a title. The row of 健さん keeps 鈴木さん.
        rows = [("鈴木健", ["鈴木健さん"]), ("健さん", ["鈴木さん", "鈴木健"])]
        text = write_text("鈴木健, 鈴木健さん, 健さん, 鈴木さん", "今日は{}が来た。")
        for ordered in (rows, rows[::-1]):
            with self.subTest(ordered=ordered):
                self.assertTrue(is_one_row(build_parts([ordered, []], text)[0], "健さん", "鈴木さん"))

    def test_reply_leads_name_labels_before_aliases_in_both_orders(self):
        text = write_text("el portero, Lucia, Señorita Vidal, Señorita Lucia Vidal")
        first = [("EL PORTERO", ["LUCIA"])]
        second = [("SEÑORITA VIDAL", ["EL PORTERO", "SEÑORITA LUCIA VIDAL"]), ("EL PORTERO", ["SEÑORITA LUCIA VIDAL"])]
        people = [{"EL PORTERO", "LUCIA", "SEÑORITA VIDAL", "SEÑORITA LUCIA VIDAL"}]
        casts = [get_groups(build_parts([first, rows], text, people=people)[0]) for rows in (second, second[::-1])]
        self.assertEqual(casts[0], casts[1])


if __name__ == "__main__":
    unittest.main()

"""Order-independent Cast Identity Graph tests and Hypothesis invariants.

Covers #3796, #3798, #3799, #3800, #3826, #3827, #3828, #3850, #3851 across
English, German, French, Spanish, Russian, Japanese, and Chinese synthetic texts.
"""
import json
import random
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import cast_list
from speaker_identity import get_speaker_identity_key
from three_pass_generate import get_cast_from_data, load_cast


def _is_question(req):
    return "PASSAGES:\n" in req["messages"][0]["content"]


def _get_question_names(req):
    head = req["messages"][0]["content"].split("PASSAGES:\n", 1)[0]
    return [json.loads(names) for names in re.findall(r'\["[^\]]*\](?!\})', head)[:2]]


def _write_rows(rows):
    return json.dumps([{"name": name, "aliases": aliases} for name, aliases in rows], ensure_ascii=False)


class _OracleClient:
    def __init__(self, windows, people=(), answers=None):
        self.windows = windows
        self.keyed = [{get_speaker_identity_key(n) for n in group} for group in people]
        self.answers = iter(answers) if answers is not None else None
        self.questions = []
        self.two_people_answers = []
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if _is_question(kwargs):
            known, new = _get_question_names(kwargs)
            self.questions.append((known, new))
            if self.answers is not None:
                content = next(self.answers, "[]")
            elif self.keyed:
                k_keys = {get_speaker_identity_key(x) for x in known}
                n_keys = {get_speaker_identity_key(x) for x in new}
                is_one = any((k_keys & g) and (n_keys & g) for g in self.keyed)
                if is_one:
                    content = _write_rows([(known[0], new)])
                else:
                    self.two_people_answers.append((known, new))
                    content = _write_rows([(known[0], known[1:]), (new[0], new[1:])])
            else:
                content = "[]"
        else:
            prompt = kwargs["messages"][0]["content"]
            idx = int(prompt.rsplit("Window ", 1)[1].split(".", 1)[0])
            content = _write_rows(self.windows[idx])
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


def _run_inc(windows, text, *, people=(), answers=None):
    parts = [f"Window {i}. {text}\n\n" for i in range(len(windows))]
    client = _OracleClient(windows, people=people, answers=answers)
    with patch.object(cast_list, "log_malformed_cast_reply"):
        cast, win_meta, dropped = cast_list.request_incremental_cast(
            client, "fixture", "".join(parts), len(parts[0]), 8000,
        )
    if cast:
        get_cast_from_data(cast)
    return cast, client, win_meta, dropped


def _key_groups(cast):
    return {
        frozenset(get_speaker_identity_key(lbl) for lbl in (row["name"], *row["aliases"]))
        for row in cast
    }


def _same_row(cast, a, b):
    ka, kb = get_speaker_identity_key(a), get_speaker_identity_key(b)
    return any({ka, kb} <= g for g in _key_groups(cast))


def _all_keys(cast):
    return {k for g in _key_groups(cast) for k in g}


_HYP_NAMES = ["TOBY", "MILES", "EDWARD", "LIONEL", "MABEL", "NED"]
_HYP_DESCS = ["THE GUARD", "THE PORTER", "THE TALL MAN", "A MAN IN THE CROWD"]
_HYP_TITLES = ["THE DOCTOR", "THE COLONEL"]
_HYP_TEXT = (
    "Now Toby spoke. Now Miles spoke. Now Edward spoke. Now Lionel spoke. "
    "Now Mabel spoke. Now Ned spoke. "
    "Now the guard spoke. Now the porter spoke. Now the tall man spoke. "
    "Now a man in the crowd spoke. "
    "Now the Doctor spoke. Now the Colonel spoke. "
) * 2


def _window_strategy():
    pool = _HYP_NAMES[:4] + _HYP_DESCS[:3] + _HYP_TITLES[:1]
    row_st = st.tuples(
        st.sampled_from(pool),
        st.lists(st.sampled_from(pool), min_size=0, max_size=2, unique=True),
    ).map(lambda pair: (pair[0], [a for a in pair[1] if a != pair[0]]))
    return st.lists(st.lists(row_st, min_size=1, max_size=2), min_size=2, max_size=4)


def _truth_strategy():
    items = _HYP_NAMES[:4] + _HYP_TITLES[:1]
    return st.lists(st.integers(min_value=0, max_value=len(items) - 1),
                    min_size=len(items), max_size=len(items)).map(
        lambda buckets: [
            [items[i] for i, b in enumerate(buckets) if b == target]
            for target in sorted(set(buckets))
        ]
    )


class CastIdentityGraphPropertyTests(unittest.TestCase):
    """Hypothesis property tests for Rules 1-6 of the Cast Identity Graph."""

    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(windows=_window_strategy(), truth=_truth_strategy())
    @example(
        windows=[[("A MAN IN THE CROWD", ["TOBY"])], [("A MAN IN THE CROWD", ["MILES"])]],
        truth=[["TOBY"], ["MILES"]],
    )
    @example(
        windows=[[("THE GUARD", ["TOBY"])], [("THE TALL MAN", ["TOBY"])]],
        truth=[["TOBY"]],
    )
    @example(
        windows=[[("EDWARD", [])], [("THE GUARD", ["TOBY"])], [("THE GUARD", ["EDWARD"])],
                 [("THE GUARD", ["MILES"])], [("MILES", ["EDWARD"])]],
        truth=[["EDWARD", "MILES"], ["TOBY"]],
    )
    @example(
        windows=[[("THE PORTER", ["LIONEL"])], [("THE PORTER", ["THE DOCTOR"])], [("THE PORTER", ["MABEL"])]],
        truth=[["LIONEL"], ["MABEL", "THE DOCTOR"]],
    )
    @example(
        windows=[[("THE PORTER", ["MABEL"])], [("THE PORTER", ["THE DOCTOR"]), ("THE PORTER", ["NED"])]],
        truth=[["MABEL", "NED"], ["THE DOCTOR"]],
    )
    def test_rules_1_2_3_6_on_incremental_builds(self, windows, truth):
        cast, client, win_meta, _ = _run_inc(windows, _HYP_TEXT, people=truth)
        # Rule 2: every key belongs to at most one row.
        seen = set()
        for row in cast:
            for lbl in (row["name"], *row["aliases"]):
                k = get_speaker_identity_key(lbl)
                self.assertNotIn(k, seen)
                seen.add(k)
        # Rule 1: no proper name from any accepted window is missing from the final cast.
        name_keys = {get_speaker_identity_key(n) for n in _HYP_NAMES}
        accepted_windows = [
            win for win, meta in zip(windows, win_meta, strict=True)
            if meta.get("status") == "completed"
        ]
        input_names = {
            get_speaker_identity_key(lbl)
            for win in accepted_windows for rn, als in win for lbl in (rn, *als)
            if get_speaker_identity_key(lbl) in name_keys
        }
        self.assertTrue(input_names <= seen, f"missing={input_names - seen} cast={cast}")
        # Rule 3: a "two people" answer is never undone by a third row or description.
        direct_pairs = {
            frozenset((get_speaker_identity_key(a), get_speaker_identity_key(b)))
            for win in windows for rn, als in win
            for a in (rn, *als) for b in (rn, *als)
            if get_speaker_identity_key(a) != get_speaker_identity_key(b)
        }
        groups = _key_groups(cast)
        for known, new in client.two_people_answers:
            ka, kb = get_speaker_identity_key(known[0]), get_speaker_identity_key(new[0])
            if frozenset((ka, kb)) in direct_pairs:
                continue
            self.assertFalse(any({ka, kb} <= g for g in groups), f"undone ({known[0]}, {new[0]}) in {cast}")
        # Rule 6: question count stays within MAX_NAME_QUESTIONS.
        self.assertLessEqual(len(client.questions), cast_list.MAX_NAME_QUESTIONS)

    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        rows=st.lists(
            st.tuples(
                st.sampled_from(_HYP_NAMES[:4] + _HYP_DESCS[:2] + _HYP_TITLES[:1]),
                st.lists(st.sampled_from(_HYP_NAMES[:4] + _HYP_DESCS[:2] + _HYP_TITLES[:1]),
                         min_size=0, max_size=2, unique=True),
            ).map(lambda p: (p[0], [a for a in p[1] if a != p[0]])),
            min_size=1, max_size=6,
        ),
        same_idx=st.lists(st.tuples(st.sampled_from(_HYP_NAMES[:4] + _HYP_TITLES[:1]),
                                    st.sampled_from(_HYP_NAMES[:4] + _HYP_TITLES[:1])), max_size=3),
        diff_idx=st.lists(st.tuples(st.sampled_from(_HYP_NAMES[:4] + _HYP_TITLES[:1]),
                                    st.sampled_from(_HYP_NAMES[:4] + _HYP_TITLES[:1])), max_size=3),
        seed=st.integers(min_value=0, max_value=10000),
    )
    def test_rule_5_graph_order_independence(self, rows, same_idx, diff_idx, seed):
        same_pairs = {frozenset((get_speaker_identity_key(a), get_speaker_identity_key(b)))
                      for a, b in same_idx if a != b}
        diff_pairs = {frozenset((get_speaker_identity_key(a), get_speaker_identity_key(b)))
                      for a, b in diff_idx if a != b} - same_pairs
        g1, _, _ = cast_list._resolve_cast_graph(rows, _HYP_TEXT, same_pairs=same_pairs, diff_pairs=diff_pairs)
        shuffled = list(rows)
        random.Random(seed).shuffle(shuffled)
        g2, _, _ = cast_list._resolve_cast_graph(shuffled, _HYP_TEXT, same_pairs=same_pairs, diff_pairs=diff_pairs)
        self.assertEqual(_key_groups(g1), _key_groups(g2))

    @settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        shared=st.sampled_from(_HYP_DESCS + _HYP_TITLES),
        pair=st.lists(st.sampled_from(_HYP_NAMES), min_size=2, max_size=2, unique=True),
        flip1=st.booleans(),
        flip2=st.booleans(),
    )
    def test_rule_4_description_or_title_joins_nobody_without_evidence(self, shared, pair, flip1, flip2):
        a, b = pair
        row1 = (a, [shared]) if flip1 else (shared, [a])
        row2 = (b, [shared]) if flip2 else (shared, [b])
        cast, client, _, _ = _run_inc([[row1], [row2]], _HYP_TEXT, answers=["[]"])
        self.assertEqual(1, len(client.questions))
        self.assertFalse(_same_row(cast, a, b))
        self.assertTrue({get_speaker_identity_key(a), get_speaker_identity_key(b)} <= _all_keys(cast))


class CastIdentityGraphRegressionTests(unittest.TestCase):
    """Targeted regression tests for all 9 issues and held-out multilingual cases."""

    def test_3799_all_three_row_orderings_match_and_ask_once(self):
        text = "Now Toby spoke. Now Tobias spoke. Now the guard spoke." * 2
        orderings = (
            [[("TOBY", ["THE GUARD"])], [("THE GUARD", ["TOBIAS"])]],
            [[("THE GUARD", ["TOBY"])], [("TOBIAS", ["THE GUARD"])]],
            [[("THE GUARD", ["TOBY"])], [("THE GUARD", ["TOBIAS"])]],
        )
        for truth, expected_same in (([["TOBY", "TOBIAS"]], True), ([["TOBY"], ["TOBIAS"]], False)):
            groups_list = []
            for windows in orderings:
                cast, client, _, _ = _run_inc(windows, text, people=truth)
                self.assertEqual(1, len(client.questions))
                self.assertEqual(expected_same, _same_row(cast, "TOBY", "TOBIAS"))
                groups_list.append(_key_groups(cast))
            self.assertEqual(groups_list[0], groups_list[1])
            self.assertEqual(groups_list[1], groups_list[2])

    def test_3800_contested_third_name_with_own_row_never_bridges(self):
        text = "Now Tom spoke. Now Harry spoke. Now Milo spoke. Now a man in the yard spoke." * 2
        windows = [
            [("TOM", ["A MAN IN THE YARD"])],
            [("A MAN IN THE YARD", ["HARRY"])],
            [("TOM", ["MILO"]), ("HARRY", ["MILO"]), ("MILO", [])],
        ]
        cast, _, _, _ = _run_inc(windows, text, people=[["TOM"], ["HARRY"], ["MILO"]])
        self.assertFalse(_same_row(cast, "TOM", "HARRY"))
        self.assertIn(get_speaker_identity_key("MILO"), _all_keys(cast))

    def test_3828_no_chance_join_through_character_with_own_row(self):
        text = "Now Edward spoke. Now Miles spoke. Now Toby spoke. Now the guard spoke." * 2
        windows = [
            [("EDWARD", [])],
            [("THE GUARD", ["TOBY"])],
            [("THE GUARD", ["EDWARD"])],
            [("THE GUARD", ["MILES"])],
            [("MILES", ["EDWARD"])],
        ]
        cast, _, _, _ = _run_inc(windows, text, people=[["EDWARD", "MILES"], ["TOBY"]])
        self.assertTrue(_same_row(cast, "EDWARD", "MILES"))
        self.assertFalse(_same_row(cast, "TOBY", "MILES"))
        self.assertFalse(_same_row(cast, "TOBY", "EDWARD"))

    def test_3850_and_3851_titles_under_shared_description(self):
        text = "Now Lionel spoke. Now Mabel spoke. Now Ned spoke. Now the Doctor spoke. Now the porter spoke." * 2
        # #3850 case 1
        c1, _, _, _ = _run_inc(
            [[("THE PORTER", ["LIONEL"])], [("THE PORTER", ["THE DOCTOR"])], [("THE PORTER", ["MABEL"])]],
            text, people=[["LIONEL"], ["MABEL", "THE DOCTOR"]],
        )
        self.assertTrue(_same_row(c1, "MABEL", "THE DOCTOR"))
        self.assertFalse(_same_row(c1, "LIONEL", "THE DOCTOR"))
        # #3850 case 2
        c2, _, _, _ = _run_inc(
            [[("THE PORTER", ["MABEL"]), ("THE PORTER", ["THE DOCTOR"])], [("THE PORTER", ["LIONEL"])]],
            text, people=[["LIONEL"], ["MABEL", "THE DOCTOR"]],
        )
        self.assertTrue(_same_row(c2, "MABEL", "THE DOCTOR"))
        self.assertFalse(_same_row(c2, "LIONEL", "THE DOCTOR"))
        # #3851
        c3, _, _, _ = _run_inc(
            [[("THE PORTER", ["MABEL"])], [("THE PORTER", ["THE DOCTOR"]), ("THE PORTER", ["NED"])]],
            text, people=[["MABEL", "NED"], ["THE DOCTOR"]],
        )
        self.assertTrue(_same_row(c3, "MABEL", "NED"))
        self.assertFalse(_same_row(c3, "MABEL", "THE DOCTOR"))
        self.assertFalse(_same_row(c3, "NED", "THE DOCTOR"))

    def test_3798_and_3826_no_proper_name_lost_under_group_mention_or_two_descriptions(self):
        # #3798 incremental & direct get_cast_with_held_aliases
        txt98 = "Now Toby spoke. Now Miles spoke. Now a man in the crowd spoke." * 2
        c98, _, _, _ = _run_inc(
            [[("A MAN IN THE CROWD", ["TOBY"])], [("A MAN IN THE CROWD", ["MILES"])]],
            txt98, people=[["TOBY"], ["MILES"]],
        )
        self.assertTrue({"toby", "miles"} <= _all_keys(c98))
        self.assertFalse(_same_row(c98, "TOBY", "MILES"))
        # #3826 incremental & whole-book
        txt26 = "Now Toby spoke. Now the guard spoke. Now the tall man spoke." * 2
        c26, _, _, _ = _run_inc([[("THE GUARD", ["TOBY"])], [("THE TALL MAN", ["TOBY"])]], txt26)
        self.assertEqual(1, len(c26))
        self.assertIn("toby", _all_keys(c26))
        wb_cast, *_ = cast_list._finalize_whole_book_cast(
            [{"name": "THE GUARD", "aliases": ["TOBY"]}, {"name": "THE TALL MAN", "aliases": ["TOBY"]}],
            txt26,
        )
        self.assertEqual(1, len(wb_cast))
        self.assertIn("toby", _all_keys(wb_cast))

    def test_3796_cjk_descriptions_never_taken_for_names_even_when_frequent(self):
        # Japanese: 庭の男 and 門番 x5
        for desc in ("庭の男", "門番", "見知らぬ男"):
            text = f"{desc}が太郎と次郎と話した。" * 5
            self.assertEqual("words", cast_list._get_label_style(desc, text))
            cast, client, _, _ = _run_inc(
                [[(desc, ["太郎"])], [(desc, ["次郎"])]], text, people=[["太郎"], ["次郎"]],
            )
            self.assertEqual(1, len(client.questions))
            self.assertFalse(_same_row(cast, "太郎", "次郎"))
        # Chinese: 花园里的男人, 门卫, 陌生人, 黑衣人 x5 (held-out descriptions included)
        for desc in ("花园里的男人", "门卫", "陌生人", "黑衣人", "戴帽子的老人"):
            text = f"{desc}和张三还有李四说话。" * 5
            self.assertEqual("words", cast_list._get_label_style(desc, text))
            cast, client, _, _ = _run_inc(
                [[(desc, ["张三"])], [(desc, ["李四"])]], text, people=[["张三"], ["李四"]],
            )
            self.assertEqual(1, len(client.questions))
            self.assertFalse(_same_row(cast, "张三", "李四"))
        # Near case: CJK surname+title (田中先生, 王医生) is still treated as a name, not a generic description.
        self.assertFalse(cast_list._is_cjk_description("田中先生"))
        self.assertFalse(cast_list._is_cjk_description("王医生"))

    def test_3827_shared_surname_relatives_ask_while_anna_keller_can_join(self):
        # Relatives stay apart when model says "two people"
        txt = "Now Toby Hart spoke. Now Mr. Hart spoke. Now Toby spoke. Now the guard spoke." * 2
        c1, cl1, _, _ = _run_inc(
            [[("THE GUARD", ["TOBY HART"])], [("THE GUARD", ["MR. HART"])]],
            txt, people=[["TOBY HART"], ["MR. HART"]],
        )
        self.assertEqual(1, len(cl1.questions))
        self.assertFalse(_same_row(c1, "TOBY HART", "MR. HART"))
        # "two people" answer not undone by later TOBY [TOBY HART]
        c2, _, _, _ = _run_inc(
            [[("THE GUARD", ["TOBY"])], [("THE GUARD", ["MR. HART"])], [("TOBY", ["TOBY HART"])]],
            txt, people=[["TOBY", "TOBY HART"], ["MR. HART"]],
        )
        self.assertTrue(_same_row(c2, "TOBY", "TOBY HART"))
        self.assertFalse(_same_row(c2, "TOBY HART", "MR. HART"))
        # German: Anna Keller and Frau Keller CAN be one person via question or direct row
        txt_de = "Nun sprach Anna Keller. Nun sprach Frau Keller. Nun sprach die alte Frau." * 2
        c_de, cl_de, _, _ = _run_inc(
            [[("DIE ALTE FRAU", ["ANNA KELLER"])], [("DIE ALTE FRAU", ["FRAU KELLER"])]],
            txt_de, people=[["ANNA KELLER", "FRAU KELLER"]],
        )
        self.assertEqual(1, len(cl_de.questions))
        self.assertTrue(_same_row(c_de, "ANNA KELLER", "FRAU KELLER"))

    def test_held_out_multilingual_cases(self):
        # Held-out French: Marie Dupont & M. Dupont under le portier (relatives apart) + le Docteur title (#3850)
        txt_fr = "Alors Marie Dupont parla. Alors M. Dupont parla. Alors le Docteur parla. Alors le portier parla." * 2
        c_fr, cl_fr, _, _ = _run_inc(
            [[("LE PORTIER", ["MARIE DUPONT"])], [("LE PORTIER", ["LE DOCTEUR"])], [("LE PORTIER", ["M. DUPONT"])]],
            txt_fr, people=[["MARIE DUPONT", "LE DOCTEUR"], ["M. DUPONT"]],
        )
        self.assertTrue(_same_row(c_fr, "MARIE DUPONT", "LE DOCTEUR"))
        self.assertFalse(_same_row(c_fr, "MARIE DUPONT", "M. DUPONT"))
        self.assertGreaterEqual(len(cl_fr.questions), 2)
        # Held-out Spanish: Sofía García & Sr. García under el guarda (relatives apart)
        txt_es = "Luego Sofía García habló. Luego Sr. García habló. Luego el guarda habló." * 2
        c_es, cl_es, _, _ = _run_inc(
            [[("EL GUARDA", ["SOFÍA GARCÍA"])], [("EL GUARDA", ["SR. GARCÍA"])]],
            txt_es, people=[["SOFÍA GARCÍA"], ["SR. GARCÍA"]],
        )
        self.assertEqual(1, len(cl_es.questions))
        self.assertFalse(_same_row(c_es, "SOFÍA GARCÍA", "SR. GARCÍA"))
        # Held-out Russian: Алексей and Саша sharing старый сторож in reversed row order (#3799)
        txt_ru = "Потом Алексей сказал. Потом Саша сказал. Потом старый сторож сказал." * 2
        c_ru1, _, _, _ = _run_inc(
            [[("АЛЕКСЕЙ", ["СТАРЫЙ СТОРОЖ"])], [("СТАРЫЙ СТОРОЖ", ["САША"])]],
            txt_ru, people=[["АЛЕКСЕЙ", "САША"]],
        )
        c_ru2, _, _, _ = _run_inc(
            [[("СТАРЫЙ СТОРОЖ", ["АЛЕКСЕЙ"])], [("САША", ["СТАРЫЙ СТОРОЖ"])]],
            txt_ru, people=[["АЛЕКСЕЙ", "САША"]],
        )
        self.assertEqual(_key_groups(c_ru1), _key_groups(c_ru2))
        self.assertTrue(_same_row(c_ru1, "АЛЕКСЕЙ", "САША"))

    def test_biconnected_conflict_breaker_removes_only_conflict_paths(self):
        # TOBIAS -- TOBY -- EDWARD -- MILES -- MILEY with diff(TOBY, MILES):
        # removes TOBY--EDWARD and EDWARD--MILES, keeps TOBIAS--TOBY and MILES--MILEY.
        adj = {
            "tobias": {"toby"},
            "toby": {"tobias", "edward"},
            "edward": {"toby", "miles"},
            "miles": {"edward", "miley"},
            "miley": {"miles"},
        }
        removed = cast_list._get_conflict_path_edges(adj, "toby", "miles")
        self.assertEqual({frozenset(("toby", "edward")), frozenset(("edward", "miles"))}, removed)

    def test_rule_7_old_saved_cast_and_partial_state_remain_compatible(self):
        # An old saved cast.json and partial.json produced before this change load/refuse cleanly.
        with tempfile.TemporaryDirectory() as directory:
            cast_path = Path(directory) / "old_cast.json"
            old_saved = {
                "cast": [{"name": "ANNA KELLER", "aliases": ["FRAU KELLER"]}, {"name": "THE GUARD", "aliases": []}],
                "provenance": {"incremental": True, "windows": [{"start": 0, "end": 100, "status": "completed"}]},
            }
            cast_path.write_text(json.dumps(old_saved), encoding="utf-8")
            loaded = load_cast(cast_path)
            self.assertEqual({"FRAU KELLER": "ANNA KELLER"}, loaded["alias_to_name"])
            partial_path = Path(directory) / "old_cast.json.partial.json"
            partial_path.write_text(json.dumps({"accepted_rows": old_saved["cast"], "provenance": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cast(partial_path)


if __name__ == "__main__":
    unittest.main()

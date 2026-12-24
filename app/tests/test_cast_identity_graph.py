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
_HYP_DESCS = ["THE GUARD", "THE PORTER", "THE TALL MAN", "THE OLD MAN", "A MAN IN THE CROWD"]
_HYP_TITLES = ["THE DOCTOR", "THE COLONEL", "THE CAPTAIN"]
_HYP_TEXT = (
    "Now Toby spoke. Now Miles spoke. Now Edward spoke. Now Lionel spoke. "
    "Now Mabel spoke. Now Ned spoke. "
    "Now the guard spoke. Now the porter spoke. Now the tall man spoke. "
    "Now the old man spoke. Now a man in the crowd spoke. "
    "Now the Doctor spoke. Now the Colonel spoke. Now the Captain spoke. "
) * 2


def _window_strategy():
    pool = _HYP_NAMES[:4] + _HYP_DESCS[:3] + _HYP_TITLES[:2]
    row_st = st.tuples(
        st.sampled_from(pool),
        st.lists(st.sampled_from(pool), min_size=0, max_size=2, unique=True),
    ).map(lambda pair: (pair[0], [a for a in pair[1] if a != pair[0]]))
    return st.lists(st.lists(row_st, min_size=1, max_size=3), min_size=2, max_size=4)


@st.composite
def _graph_order_input(draw):
    """Draw connected multi-row inputs across title-heavy, description-heavy, and mixed sub-pools."""
    mode = draw(st.sampled_from(["titles", "descs", "mixed"]))
    if mode == "titles":
        n_names, n_titles, n_descs = draw(st.integers(1, 2)), draw(st.integers(2, 3)), draw(st.integers(0, 1))
    elif mode == "descs":
        n_names, n_titles, n_descs = draw(st.integers(1, 2)), 0, draw(st.integers(3, 4))
    else:
        n_names, n_titles, n_descs = draw(st.integers(1, 3)), draw(st.integers(1, 3)), draw(st.integers(1, 3))
    pool = _HYP_NAMES[:n_names] + _HYP_TITLES[:n_titles] + _HYP_DESCS[:n_descs]
    row_st = st.tuples(
        st.sampled_from(pool),
        st.lists(st.sampled_from(pool), min_size=1, max_size=2, unique=True),
    ).map(lambda p: (p[0], [a for a in p[1] if a != p[0]]))
    rows = draw(st.lists(row_st, min_size=3, max_size=5))
    person_pool = _HYP_NAMES[:n_names] + _HYP_TITLES[:n_titles]
    pair_st = st.tuples(st.sampled_from(person_pool), st.sampled_from(person_pool))
    same_idx = draw(st.lists(pair_st, max_size=2))
    diff_idx = draw(st.lists(pair_st, max_size=2))
    seed = draw(st.integers(min_value=0, max_value=10000))
    return rows, same_idx, diff_idx, seed


def _truth_strategy():
    items = _HYP_NAMES[:4] + _HYP_TITLES[:2]
    return st.lists(st.integers(min_value=0, max_value=len(items) - 1),
                    min_size=len(items), max_size=len(items)).map(
        lambda buckets: [
            [items[i] for i, b in enumerate(buckets) if b == target]
            for target in sorted(set(buckets))
        ]
    )


class CastIdentityGraphPropertyTests(unittest.TestCase):
    """Hypothesis property tests for Rules 1-6 and save safety of the Cast Identity Graph."""

    @settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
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
    @example(
        windows=[[("THE DOCTOR", ["THE COLONEL"])], [("TOBY", ["THE COLONEL"])], [("MILES", ["THE COLONEL"])]],
        truth=[["THE DOCTOR"], ["TOBY"], ["MILES"]],
    )
    @example(
        windows=[[("THE GUARD", ["TOBY"]), ("THE PORTER", ["TOBY", "MILES"])],
                 [("THE TALL MAN", ["TOBY", "MILES"])]],
        truth=[["TOBY", "MILES"]],
    )
    def test_rules_1_2_3_6_on_incremental_builds(self, windows, truth):
        cast, client, win_meta, _ = _run_inc(windows, _HYP_TEXT, people=truth)
        # Rule 2 & H1: every key belongs to at most one row and get_cast_from_data accepts the cast.
        seen = set()
        for row in cast:
            for lbl in (row["name"], *row["aliases"]):
                k = get_speaker_identity_key(lbl)
                self.assertNotIn(k, seen)
                seen.add(k)
        # Rule 1 (updated): a proper name from an accepted window is never lost unless it was
        # contested as a shared alias by claimants where at least one already has a proper name
        # (including when a later window echoes that alias alone as a row name).
        name_keys = {get_speaker_identity_key(n) for n in _HYP_NAMES}
        accepted_windows = [
            win for win, meta in zip(windows, win_meta, strict=True)
            if meta.get("status") == "completed"
        ]
        independent_owners = set()
        named_alias_claimants = {}
        for win in accepted_windows:
            win_owners = {get_speaker_identity_key(rn) for rn, _ in win}
            for rn, als in win:
                ok = get_speaker_identity_key(rn)
                if ok in name_keys and ok not in named_alias_claimants:
                    independent_owners.add(ok)
                elif ok in name_keys and (named_alias_claimants.get(ok, set()) & win_owners):
                    independent_owners.add(ok)
                for a in als:
                    ak = get_speaker_identity_key(a)
                    if ak != ok and ak in name_keys:
                        named_alias_claimants.setdefault(ak, set()).add(ok)
        must_keep = {
            k for k in (independent_owners | set(named_alias_claimants))
            if k in name_keys and (
                k in independent_owners
                or not (len(named_alias_claimants.get(k, ())) >= 2
                        and (named_alias_claimants[k] & name_keys))
            )
        }
        self.assertTrue(must_keep <= seen, f"missing={must_keep - seen} cast={cast}")
        # Rule 3 (strengthened): a "two people" answer is NEVER undone, even by a later direct row.
        groups = _key_groups(cast)
        for known, new in client.two_people_answers:
            ka, kb = get_speaker_identity_key(known[0]), get_speaker_identity_key(new[0])
            self.assertFalse(any({ka, kb} <= g for g in groups), f"undone ({known[0]}, {new[0]}) in {cast}")
        # Rule 6: question count stays within MAX_NAME_QUESTIONS.
        self.assertLessEqual(len(client.questions), cast_list.MAX_NAME_QUESTIONS)

    @settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(data=_graph_order_input())
    def test_rule_5_graph_order_independence(self, data):
        rows, same_idx, diff_idx, seed = data
        same_pairs = {frozenset((get_speaker_identity_key(a), get_speaker_identity_key(b)))
                      for a, b in same_idx if a != b}
        diff_pairs = {frozenset((get_speaker_identity_key(a), get_speaker_identity_key(b)))
                      for a, b in diff_idx if a != b} - same_pairs
        g1, c1, k1 = cast_list._resolve_cast_graph(rows, _HYP_TEXT, same_pairs=same_pairs, diff_pairs=diff_pairs)
        base_groups = _key_groups(g1)
        base_cands = {(c[0], frozenset(c[1:])) for c in c1}
        if g1:
            get_cast_from_data(g1)
        rng = random.Random(seed)
        perms = [list(reversed(rows))]
        for _ in range(3):
            p = list(rows)
            rng.shuffle(p)
            perms.append(p)
        for shuffled in perms:
            g2, c2, k2 = cast_list._resolve_cast_graph(shuffled, _HYP_TEXT, same_pairs=same_pairs, diff_pairs=diff_pairs)
            self.assertEqual(base_groups, _key_groups(g2))
            self.assertEqual(base_cands, {(c[0], frozenset(c[1:])) for c in c2})
            self.assertEqual(k1, k2)
            if g2:
                get_cast_from_data(g2)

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

    @settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        rows=st.lists(
            st.tuples(
                st.sampled_from(_HYP_NAMES[:4] + _HYP_DESCS[:4] + _HYP_TITLES[:3] + ["THE GUARDS"]),
                st.lists(st.sampled_from(_HYP_NAMES[:4] + _HYP_DESCS[:4] + _HYP_TITLES[:3] + ["THE GUARDS"]),
                         min_size=0, max_size=2, unique=True),
            ).map(lambda p: {"name": p[0], "aliases": [a for a in p[1] if a != p[0]]}),
            min_size=1, max_size=6,
        ),
    )
    def test_random_whole_book_builds_never_refused_at_save(self, rows):
        wb_text = _HYP_TEXT + "Now the guards spoke. " * 2
        cast, _, _, _ = cast_list._finalize_whole_book_cast(rows, wb_text)
        if cast:
            get_cast_from_data(cast)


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

    def test_h1_shared_title_pair_never_refused_at_save_and_no_phantom_row(self):
        text = ("Now Toby spoke. Now Miles spoke. Now Edward spoke. "
                "Now the Doctor spoke. Now the Professor spoke. Now the guard spoke. Now the porter spoke. ") * 2
        # Parts build: title pair shared by two proper names never collides at save and emits no phantom row.
        cast, client, _, _ = _run_inc(
            [[("THE DOCTOR", ["THE PROFESSOR"])], [("TOBY", ["THE PROFESSOR"])], [("MILES", ["THE PROFESSOR"])]],
            text, people=[["TOBY"], ["MILES"], ["THE DOCTOR"]],
        )
        self.assertEqual({frozenset({"thedoctor"}), frozenset({"toby"}), frozenset({"miles"})}, _key_groups(cast))
        self.assertEqual(3, len(client.questions))
        # Whole build with shared title pair + #3826 desc-only name saves cleanly without phantom THE PROFESSOR.
        wb, *_ = cast_list._finalize_whole_book_cast([
            {"name": "THE DOCTOR", "aliases": ["THE PROFESSOR"]},
            {"name": "TOBY", "aliases": ["THE PROFESSOR"]},
            {"name": "MILES", "aliases": ["THE PROFESSOR"]},
            {"name": "THE GUARD", "aliases": ["EDWARD"]},
            {"name": "THE PORTER", "aliases": ["EDWARD"]},
        ], text)
        get_cast_from_data(wb)
        self.assertEqual(
            {frozenset({"thedoctor"}), frozenset({"toby"}), frozenset({"miles"}),
             frozenset({"edward", "theguard", "theporter"})},
            _key_groups(wb),
        )

    def test_m1_shared_name_with_named_claimant_gets_no_phantom_row(self):
        text = "Now Mabel spoke. Now Toby spoke. Now Miss Hart spoke. Now the Captain spoke. Now the guards spoke. Now the soldiers spoke. " * 2
        # Whole build: MABEL [MISS HART], TOBY [MISS HART] -> no third MISS HART row.
        wb, *_ = cast_list._finalize_whole_book_cast(
            [{"name": "MABEL", "aliases": ["MISS HART"]}, {"name": "TOBY", "aliases": ["MISS HART"]}], text
        )
        self.assertEqual({frozenset({"mabel"}), frozenset({"toby"})}, _key_groups(wb))
        # Parts build: same rule for shared name and alias-only shared title.
        c_parts, _, _, _ = _run_inc(
            [[("MABEL", ["MISS HART"])], [("TOBY", ["MISS HART"])]], text, people=[["MABEL"], ["TOBY"]],
        )
        self.assertEqual({frozenset({"mabel"}), frozenset({"toby"})}, _key_groups(c_parts))
        c_title, cl_title, _, _ = _run_inc(
            [[("MABEL", ["THE CAPTAIN"])], [("TOBY", ["THE CAPTAIN"])]], text, people=[["MABEL"], ["TOBY"]],
        )
        self.assertEqual(1, len(cl_title.questions))
        self.assertEqual({frozenset({"mabel"}), frozenset({"toby"})}, _key_groups(c_title))
        # Contrast: when NO claimant has a proper name of their own, the name keeps a row so it never vanishes.
        c_closed, _, _, _ = _run_inc(
            [[("THE GUARDS", ["MABEL"])], [("THE SOLDIERS", ["MABEL"])]], text, people=[["MABEL"]],
        )
        self.assertIn("mabel", _all_keys(c_closed))

    def test_m2_title_pair_and_description_chain_are_order_independent(self):
        text = ("Now Toby spoke. Now Miles spoke. Now the Doctor spoke. Now the Professor spoke. "
                "Now the guard spoke. Now the porter spoke. Now the tall man spoke. ") * 2
        c1, _, _, _ = _run_inc(
            [[("THE DOCTOR", ["THE PROFESSOR"])], [("TOBY", ["THE DOCTOR"])], [("MILES", ["THE PROFESSOR"])]],
            text, people=[["TOBY"], ["MILES"]],
        )
        c2, _, _, _ = _run_inc(
            [[("THE PROFESSOR", ["THE DOCTOR"])], [("MILES", ["THE PROFESSOR"])], [("TOBY", ["THE DOCTOR"])]],
            text, people=[["TOBY"], ["MILES"]],
        )
        self.assertEqual(_key_groups(c1), _key_groups(c2))
        self.assertFalse(_same_row(c1, "TOBY", "THE DOCTOR"))
        self.assertFalse(_same_row(c1, "MILES", "THE PROFESSOR"))
        r1 = [("TOBY", ["THE TALL MAN"]), ("THE PORTER", ["THE GUARD"]), ("THE GUARD", ["THE TALL MAN"])]
        r2 = [("TOBY", ["THE TALL MAN"]), ("THE GUARD", ["THE TALL MAN"]), ("THE PORTER", ["THE GUARD"])]
        g1, _, _ = cast_list._resolve_cast_graph(r1, text)
        g2, _, _ = cast_list._resolve_cast_graph(r2, text)
        self.assertEqual(_key_groups(g1), _key_groups(g2))

    def test_m3_two_people_answer_is_never_undone(self):
        text = ("Now Toby spoke. Now Tobias spoke. Now Miles spoke. Now Mr. Hart spoke. Now Mabel spoke. "
                "Now the guard spoke. Now the porter spoke. Now the guards spoke. ") * 2
        # Closed label alias on Miles must not rewrite THE GUARDS [MR. HART] into MILES [MR. HART].
        c1, _, _, _ = _run_inc(
            [[("THE PORTER", ["MABEL"]), ("THE GUARD", [])],
             [("MR. HART", ["THE PORTER"]), ("TOBY", [])],
             [("MILES", ["THE GUARDS", "THE PORTER"])],
             [("THE GUARDS", ["MR. HART"])]],
            text, people=[["MABEL"], ["MR. HART"], ["MILES"], ["TOBY"]],
        )
        self.assertFalse(_same_row(c1, "MR. HART", "MILES"))
        # Later alias row TOBIAS [MILES] must not undo (TOBY, MILES) and must keep TOBY with TOBIAS.
        c2, _, _, _ = _run_inc(
            [[("TOBY", ["TOBIAS"])], [("THE GUARD", ["TOBY"])], [("THE GUARD", ["MILES"])], [("TOBIAS", ["MILES"])]],
            text, people=[["TOBY", "TOBIAS"], ["MILES"]],
        )
        self.assertTrue(_same_row(c2, "TOBY", "TOBIAS"))
        self.assertFalse(_same_row(c2, "TOBY", "MILES"))
        self.assertFalse(_same_row(c2, "TOBIAS", "MILES"))

    def test_m4_names_with_small_first_letter_are_names(self):
        t_fr = "Then d'Artagnan spoke. Then Athos spoke. Then the musketeer spoke. " * 3
        c_fr, cl_fr, _, _ = _run_inc(
            [[("THE MUSKETEER", ["D'ARTAGNAN"])], [("THE MUSKETEER", ["ATHOS"])]],
            t_fr, people=[["D'ARTAGNAN"], ["ATHOS"]],
        )
        self.assertEqual(1, len(cl_fr.questions))
        self.assertFalse(_same_row(c_fr, "D'ARTAGNAN", "ATHOS"))
        t_es = "Ahora habló don Diego. Ahora Don Diego salió. Ahora habló Diego. Ahora habló Diego Vega. Ahora habló the rider. " * 2
        c_es, cl_es, _, _ = _run_inc(
            [[("DON DIEGO", ["DIEGO"])], [("DON DIEGO", ["THE RIDER"])], [("THE RIDER", ["DIEGO VEGA"])]],
            t_es, people=[["DON DIEGO", "DIEGO", "DIEGO VEGA"]],
        )
        self.assertEqual(1, len(cl_es.questions))
        self.assertTrue(_same_row(c_es, "DON DIEGO", "DIEGO VEGA"))
        t_de = "Then Baron von Aarfeld spoke. Then von Aarfeld spoke. Then Ludwig spoke. Then the guard spoke. " * 3
        c_de, cl_de, _, _ = _run_inc(
            [[("THE GUARD", ["VON AARFELD"])], [("THE GUARD", ["LUDWIG"])]],
            t_de, people=[["VON AARFELD"], ["LUDWIG"]],
        )
        self.assertEqual(1, len(cl_de.questions))
        self.assertFalse(_same_row(c_de, "VON AARFELD", "LUDWIG"))

    def test_l4_whole_book_closed_group_never_loses_valid_alias(self):
        text = "Now Mrs. Hart spoke. Now Mabel spoke. Now the guards spoke. Now a man in the crowd spoke. " * 2
        wb, *_ = cast_list._finalize_whole_book_cast([
            {"name": "THE GUARDS", "aliases": ["MRS. HART", "MABEL"]},
            {"name": "A MAN IN THE CROWD", "aliases": ["MABEL"]},
        ], text)
        get_cast_from_data(wb)
        self.assertEqual([{"name": "THE GUARDS", "aliases": ["MRS. HART"]},
                          {"name": "A MAN IN THE CROWD", "aliases": []}], wb)

    def test_l2_five_surviving_mutants_killed(self):
        text = ("Now Toby spoke. Now Toby Hart spoke. Now Miles Hart spoke. Now Hart spoke. "
                "Now Miles spoke. Now the guard spoke. Now the guards spoke. Now the Doctor spoke. Now I spoke. ") * 2
        # 1. Title respects "two people" answer even when co-occurring only with that person later.
        c_title, _, _, _ = _run_inc(
            [[("THE GUARD", ["TOBY"])], [("THE GUARD", ["THE DOCTOR"])], [("THE DOCTOR", ["TOBY"])]],
            text, people=[["TOBY"], ["THE DOCTOR"]],
        )
        self.assertFalse(_same_row(c_title, "TOBY", "THE DOCTOR"))
        # 2. Closed label respects separation / diff_pairs.
        g_closed, _, _ = cast_list._resolve_cast_graph(
            [("TOBY", ["THE GUARDS"])], text, diff_pairs={frozenset(("toby", "theguards"))},
        )
        self.assertFalse(_same_row(g_closed, "TOBY", "THE GUARDS"))
        # 3. Ambiguous name form (HART matching both TOBY HART and MILES HART) never bridges them.
        g_ambig, _, _ = cast_list._resolve_cast_graph(
            [("THE GUARD", ["TOBY HART"]), ("THE GUARD", ["MILES HART"]), ("THE GUARD", ["HART"])], text,
        )
        self.assertFalse(_same_row(g_ambig, "TOBY HART", "MILES HART"))
        self.assertFalse(_same_row(g_ambig, "TOBY HART", "HART"))
        self.assertFalse(_same_row(g_ambig, "MILES HART", "HART"))
        # 4. Contested 'other' label (pronoun I as both alias and owner) never bridges claimants.
        g_other, _, _ = cast_list._resolve_cast_graph(
            [("TOBY", ["I"]), ("MILES", ["I"]), ("I", ["TOBY"]), ("I", ["MILES"])], text,
        )
        self.assertFalse(_same_row(g_other, "TOBY", "MILES"))
        # 5. CJK prefix+suffix rule catches descriptions outside the fixed word list and without の/的.
        for desc in ("若い男", "老いた女", "年轻医生", "黑袍老者"):
            cjk_text = f"{desc}和张三还有李四说话。" * 5
            self.assertEqual("words", cast_list._get_label_style(desc, cjk_text))
            c_cjk, cl_cjk, _, _ = _run_inc(
                [[(desc, ["张三"])], [(desc, ["李四"])]], cjk_text, people=[["张三"], ["李四"]],
            )
            self.assertEqual(1, len(cl_cjk.questions))
            self.assertFalse(_same_row(c_cjk, "张三", "李四"))


if __name__ == "__main__":
    unittest.main()

"""Hypothesis rules for speaker identity (R13-R18) and cast/name merging (N1-N7).

N8 (equivalence between merging a whole cast at once vs across two incremental
windows in ``cast_list.merge_cast_window``) is intentionally omitted: same-window
alias-vs-name conflict refusal drops an alias that matches another row's
canonical name in the same window, whereas splitting across two windows merges
through the earlier alias (open product design question from REPORT_rules2.md).

All inputs are synthetic and built from ``tests.property_rules_pools``. Expected
person/role answers come from tables maintained outside the modules under test.
Bounded and deterministic in CI via ``tests.hypothesis_profile``.
"""
import copy
import sys
import unicodedata
import unittest

from hypothesis import given, strategies as st

import cast_list as cl
import speaker_identity as si
from tests import hypothesis_profile
from tests.property_rules_pools import (
    ACCENTED_PEOPLE,
    FULL_NAMES,
    GROUP_LABELS,
    PEOPLE,
    PROTECTED_LABELS,
    SINGLE_PERSON_GROUP_MENTIONS,
    strip_accents,
)

SINGLE_NAME_ST = st.sampled_from(FULL_NAMES)
PROTECTED_ST = st.sampled_from(PROTECTED_LABELS)
GROUP_ST = st.sampled_from(GROUP_LABELS)
MENTION_ST = st.sampled_from(SINGLE_PERSON_GROUP_MENTIONS)


def _strip_accents_upper(text: str) -> str:
    return strip_accents(text).strip().upper()


def _outside_edge_allowed(src: str, tgt: str, role_table: dict[str, str]) -> bool:
    r_src = role_table[src]
    r_tgt = role_table[tgt]
    if r_src == "protected" or r_tgt == "protected":
        return False
    if r_src == "group" or r_tgt == "group":
        return src.strip().upper() == tgt.strip().upper()
    return True


def _upper_groups_from_cast(cast: list[dict]) -> frozenset[frozenset[str]]:
    groups = []
    for row in cast:
        members = {row["name"].strip().upper()}
        for alias in row.get("aliases", ()):
            if alias and alias.strip():
                members.add(alias.strip().upper())
        groups.append(frozenset(members))
    return frozenset(groups)


def _upper_groups_from_proposals(roster: list[str], safe_map: dict[str, str]) -> frozenset[frozenset[str]]:
    by_root = {r.strip().upper(): {r.strip().upper()} for r in roster}
    for src, tgt in safe_map.items():
        root = tgt.strip().upper()
        by_root.setdefault(root, {root}).add(src.strip().upper())
    return frozenset(frozenset(v) for v in by_root.values())


@st.composite
def alias_graph_with_roles(draw):
    chosen = draw(st.lists(st.sampled_from(PEOPLE), min_size=4, max_size=6, unique=True))
    person_labels = []
    role_table: dict[str, str] = {}
    for p in chosen:
        lbl = p.full.upper()
        person_labels.append(lbl)
        role_table[lbl] = "person"
    prots = ["NARRATOR", "UNKNOWN"]
    grps = ["CROWD", "TWINS"]
    for p in prots:
        role_table[p] = "protected"
    for g in grps:
        role_table[g] = "group"

    all_targets = person_labels + prots + grps
    k = draw(st.integers(1, min(5, len(person_labels))))
    sources = draw(st.lists(st.sampled_from(person_labels), min_size=k, max_size=k, unique=True))
    mapping = {src: draw(st.sampled_from(all_targets)) for src in sources}
    cyc_people = draw(st.lists(
        st.sampled_from([p for p in PEOPLE if p not in chosen]),
        min_size=3, max_size=3, unique=True,
    ))
    cyc_labels = [p.full.upper() for p in cyc_people]
    return mapping, role_table, cyc_labels


@st.composite
def safe_proposal_with_people(draw):
    chosen = draw(st.lists(st.sampled_from(PEOPLE), min_size=7, max_size=9, unique=True))
    roster_people = chosen[:5]
    extra_person = chosen[5]
    roster = [p.full.upper() for p in roster_people]
    role_table: dict[str, str] = {lbl: "person" for lbl in roster}
    role_table[extra_person.full.upper()] = "person"

    existing: dict[str, str] = {}
    human_protected_keys: set[str] = set()
    if draw(st.booleans()):
        nick0 = f"{roster_people[0].nickname.upper()}_H0"
        root0 = roster[0]
        existing[nick0] = root0
        role_table[nick0] = "person"
        human_protected_keys.update((nick0, root0))
    if draw(st.booleans()):
        nick1 = f"{roster_people[1].nickname.upper()}_H1"
        root1 = roster[1]
        existing[nick1] = root1
        role_table[nick1] = "person"
        human_protected_keys.update((nick1, root1))

    extra_aliases = [f"{roster_people[i].nickname.upper()}_P{i}" for i in range(2, 5)]
    for a in extra_aliases:
        role_table[a] = "person"
    for p in ("NARRATOR", "UNKNOWN"):
        role_table[p] = "protected"
    for g in ("CROWD", "TWINS"):
        role_table[g] = "group"

    # Keep extra_aliases[0] -> extra_aliases[1] -> roster[2] free from random conflicts
    # so both flatten=True/False and safety checks always have non-empty accepted output.
    fuzz_sources = list(existing.keys()) + roster[3:] + [extra_aliases[2], "NARRATOR", "UNKNOWN", "CROWD", "TWINS"]
    fuzz_targets = list(existing.keys()) + roster + [extra_aliases[2], "NARRATOR", "UNKNOWN", "CROWD", "TWINS"]
    base_pm = {
        extra_aliases[0]: extra_aliases[1],
        extra_aliases[1]: roster[2],
        extra_aliases[2]: draw(st.sampled_from(["NARRATOR", "CROWD"])),
    }
    if existing:
        first_human = next(iter(existing))
        base_pm[first_human] = roster[3]
    proposals = [base_pm]
    if draw(st.booleans()):
        pm = {}
        for _ in range(draw(st.integers(1, 3))):
            k = draw(st.sampled_from(fuzz_sources))
            v = draw(st.sampled_from(fuzz_targets))
            pm[k] = v
        proposals.append(pm)
    return proposals, roster, existing, role_table, human_protected_keys, extra_person.full.upper()


@st.composite
def stabilize_cases(draw):
    triple = draw(st.lists(st.sampled_from(PEOPLE), min_size=3, max_size=3, unique=True))
    p1, p2, p3 = triple
    variants = [
        p1.full.upper(), p1.full, p1.full.lower(), f"  {p1.full}  ",
        p2.full.upper(), p2.full, p2.ascii_full.upper(),
        p3.full.upper(), "   ", "\u200b", "NARRATOR",
    ]
    speakers = draw(st.lists(st.sampled_from(variants), min_size=1, max_size=12))
    established = draw(st.sampled_from([None, [p1.full.upper(), p2.full.upper()], [p1.full, p2.full]]))
    return speakers, established, p1.full.upper(), p2.full.upper(), p3.full.upper()


def _make_shared_ambiguous_pair(draw, base_person, other_person):
    kind = draw(st.sampled_from(["sr_jr", "shared_surname", "shared_title_surname", "shared_nickname"]))
    if kind == "sr_jr":
        base = base_person.first.upper()
        return (
            kind,
            f"{base} SR.",
            f"{base} JR.",
            base,
            f"OLD {base} {base_person.surname.upper()}",
            f"YOUNG {base} {base_person.surname.upper()}",
        )
    if kind == "shared_surname":
        sur = base_person.surname.upper()
        return (
            kind,
            f"{base_person.first.upper()} {sur}",
            f"{other_person.first.upper()} {sur}",
            sur,
            base_person.nickname.upper(),
            other_person.nickname.upper(),
        )
    if kind == "shared_title_surname":
        sur = base_person.surname.upper()
        title = base_person.title.upper()
        return (
            kind,
            f"{base_person.first.upper()} {sur}",
            f"{other_person.first.upper()} {sur}",
            f"{title} {sur}",
            base_person.nickname.upper(),
            other_person.nickname.upper(),
        )
    return (
        kind,
        base_person.full.upper(),
        other_person.full.upper(),
        f"CAPTAIN {base_person.nickname.upper()}",
        f"MR. {base_person.surname.upper()}",
        f"MR. {other_person.surname.upper()}",
    )


@st.composite
def ambiguous_cast_case(draw):
    n_people = draw(st.integers(2, 5))
    chosen = draw(st.lists(st.sampled_from(PEOPLE), min_size=n_people, max_size=n_people, unique=True))
    kind, a_can, b_can, shared, a_alias, b_alias = _make_shared_ambiguous_pair(draw, chosen[0], chosen[1])

    rows = [
        {"name": a_can, "aliases": [a_alias, shared]},
        {"name": b_can, "aliases": [b_alias, shared]},
    ]
    roster = [a_can, b_can]
    proposals = [
        {a_alias: a_can, shared: a_can},
        {b_alias: b_can, shared: b_can},
    ]
    for p in chosen[2:]:
        can = p.full.upper()
        al = p.nickname.upper()
        rows.append({"name": can, "aliases": [al]})
        roster.append(can)
        proposals.append({al: can})

    perm_rows = draw(st.permutations(list(range(len(rows)))))
    perm_roster = draw(st.permutations(list(range(len(roster)))))
    return kind, a_can, b_can, shared, rows, roster, proposals, list(perm_rows), list(perm_roster)


@st.composite
def chain_group_case(draw):
    chosen = draw(st.lists(st.sampled_from(PEOPLE), min_size=3, max_size=5, unique=True))
    role_table: dict[str, str] = {}
    people = []
    for p in chosen:
        lbl = p.full.upper()
        people.append(lbl)
        role_table[lbl] = "person"
    prot = draw(st.sampled_from(["NARRATOR", "UNKNOWN", "NARRATION"]))
    grp1 = draw(st.sampled_from(["CROWD", "TWINS", "CHORUS", "GROUP"]))
    grp2 = draw(st.sampled_from(["VOICES", "UNISON", "EVERYONE"]))
    role_table[prot] = "protected"
    role_table[grp1] = "group"
    role_table[grp2] = "group"

    p0, p1, p2 = people[0], people[1], people[2]
    b1 = f"{chosen[0].nickname.upper()}_B1"
    b2 = f"{chosen[1].nickname.upper()}_B2"
    b3 = f"{chosen[2].nickname.upper()}_B3"
    for b in (b1, b2, b3):
        role_table[b] = "person"

    mode = draw(st.sampled_from(["person_to_prot", "person_to_group", "group_to_person", "mixed_all"]))
    mapping: dict[str, str] = {}
    if mode in ("person_to_prot", "mixed_all"):
        mapping[p0] = b1
        mapping[b1] = prot
    if mode in ("person_to_group", "mixed_all"):
        mapping[p1] = b2
        mapping[b2] = grp1
    if mode in ("group_to_person", "mixed_all"):
        mapping[grp2] = b3
        mapping[b3] = p2
    if len(people) >= 4:
        valid_nick = f"{chosen[3].nickname.upper()}_OK"
        role_table[valid_nick] = "person"
        mapping[valid_nick] = people[3]
    roster = list(people)
    cast_rows = [
        {"name": p0, "aliases": [b1, prot]},
        {"name": p1, "aliases": [b2, grp1]},
        {"name": p2, "aliases": [b3, grp2]},
    ]
    return mode, mapping, roster, cast_rows, role_table


@st.composite
def rename_equivariance_case(draw):
    n_people = draw(st.integers(2, 5))
    chosen = draw(st.lists(st.sampled_from(PEOPLE), min_size=n_people + 1, max_size=n_people + 1, unique=True))
    active = chosen[:n_people]
    fresh = chosen[n_people]
    idx = draw(st.integers(0, n_people - 1))
    old = active[idx]

    def make_cast_and_proposals(people_list):
        cast_rows = []
        roster = []
        proposals = []
        entries = []
        for p in people_list:
            full = p.full.upper()
            nick = f"{p.nickname.upper()} {p.surname.upper()}"
            cast_rows.append({"name": full, "aliases": [nick]})
            roster.append(full)
            proposals.append({nick: full})
            entries.append({"speaker": full, "text": f"Line by {full}."})
            entries.append({"speaker": p.full, "text": f"Second line by {full}."})
        return cast_rows, roster, proposals, entries

    renamed_list = list(active)
    renamed_list[idx] = fresh
    orig_data = make_cast_and_proposals(active)
    new_data = make_cast_and_proposals(renamed_list)
    sub_map = {
        old.full.upper(): fresh.full.upper(),
        old.full: fresh.full,
        f"{old.nickname.upper()} {old.surname.upper()}": f"{fresh.nickname.upper()} {fresh.surname.upper()}",
    }
    return orig_data, new_data, sub_map


@st.composite
def clear_pair_case(draw):
    clean_accented = [
        p for p in ACCENTED_PEOPLE
        if strip_accents(p.full) != p.full
        and not any(c in p.full for c in ("Ł", "ł", "Ø", "ø", "İ", "ı", "ß"))
    ]
    target = draw(st.sampled_from(clean_accented))
    n_others = draw(st.integers(1, 4))
    others = draw(st.lists(
        st.sampled_from([p for p in PEOPLE if p != target]),
        min_size=n_others, max_size=n_others, unique=True,
    ))
    variant_kind = draw(st.sampled_from(["case", "accent", "spacing", "nfd", "all_combined"]))
    base = target.full.upper()
    if variant_kind == "case":
        variant = target.full.lower()
    elif variant_kind == "accent":
        variant = strip_accents(target.full).upper()
    elif variant_kind == "spacing":
        variant = f"  {target.first}   {target.surname}  "
    elif variant_kind == "nfd":
        variant = unicodedata.normalize("NFD", target.full.upper())
    else:
        variant = f"  {strip_accents(target.first).lower()}   {strip_accents(target.surname)}  "
    return variant_kind, base, variant, others


@st.composite
def cast_closure_case(draw):
    n_people = draw(st.integers(2, 5))
    chosen = draw(st.lists(st.sampled_from(PEOPLE), min_size=n_people, max_size=n_people, unique=True))
    roster = [p.full.upper() for p in chosen]
    proposals = []
    for p in chosen:
        full = p.full.upper()
        mid = f"{p.first.upper()}_M{p.person_id}"
        leaf = f"{p.nickname.upper()}_L{p.person_id}"
        proposals.append({leaf: mid, mid: full})
    return roster, proposals


@st.composite
def shown_label_case(draw):
    n_people = draw(st.integers(2, 4))
    chosen = draw(st.lists(st.sampled_from(PEOPLE), min_size=n_people, max_size=n_people, unique=True))
    p0 = chosen[0]
    l0 = p0.full.upper()
    l1 = f"{p0.title.upper()} {p0.surname.upper()}"
    l2 = f"{p0.nickname.upper()} {p0.surname.upper()}"
    other_rows = [
        {"name": p.full.upper(), "aliases": [f"{p.nickname.upper()} {p.surname.upper()}"]}
        for p in chosen[1:]
    ]
    prev_a = [{"name": l0, "aliases": [l1]}] + copy.deepcopy(other_rows)
    prev_b = [{"name": l1, "aliases": [l0]}] + copy.deepcopy(other_rows)

    anchor = draw(st.sampled_from([l0, l1]))
    contrib = [{"name": anchor, "aliases": [l2]}]
    if len(chosen) >= 2 and draw(st.booleans()):
        p1 = chosen[1]
        contrib.append({
            "name": f"{p1.nickname.upper()} {p1.surname.upper()}",
            "aliases": [f"{p1.title.upper()} {p1.surname.upper()}"],
        })
    return prev_a, prev_b, contrib


class NamesAndIdentityRuleTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        """Every property test in this module stays on the shared CI profile."""
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(14, len(configured), sorted(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(SINGLE_NAME_ST, PROTECTED_ST, GROUP_ST, MENTION_ST)
    def test_r13_protected_and_group_merge_guards_and_case_invariance(self, single, prot, grp, mention):
        """If this breaks, narration or a crowd merges into a single character and gets read in that character's voice.

        Promise: app/speaker_identity.py (`is_speaker_merge_allowed`, `is_group_speaker_label`, `is_group_mention`).
        """
        self.assertFalse(si.is_speaker_merge_allowed(prot, single), (prot, single))
        self.assertFalse(si.is_speaker_merge_allowed(single, prot), (single, prot))
        self.assertTrue(si.is_group_speaker_label(grp), grp)
        self.assertFalse(si.is_group_speaker_label(single), single)
        self.assertFalse(si.is_speaker_merge_allowed(grp, single), (grp, single))
        self.assertFalse(si.is_speaker_merge_allowed(single, grp), (single, grp))
        self.assertEqual(si.is_group_speaker_label(grp), si.is_group_speaker_label(grp.lower()))
        self.assertEqual(si.is_group_speaker_label(grp), si.is_group_speaker_label(f"  {grp.title()}  "))
        self.assertEqual(si.is_group_speaker_label(single), si.is_group_speaker_label(single.lower()))
        self.assertTrue(si.is_group_mention(mention), mention)
        self.assertFalse(si.is_group_speaker_label(mention), mention)

    @given(alias_graph_with_roles())
    def test_r14_resolved_merge_map_outside_oracle_idempotent_and_cycle_safe(self, case):
        """If this breaks, circular or protected aliases survive and silently assign lines to the wrong voice or loop.

        Promise: app/speaker_identity.py (`get_resolved_speaker_merge_map`, `get_saveable_alias_graph`).
        """
        mapping, role_table, cyc_labels = case
        flat = si.get_resolved_speaker_merge_map(mapping)
        self.assertEqual(flat, si.get_resolved_speaker_merge_map(flat))
        for k, v in flat.items():
            self.assertTrue(_outside_edge_allowed(k, v, role_table), (k, v, mapping))
            self.assertNotEqual(k, v)
            self.assertNotIn(v, flat, (k, v, flat))

        cycled = dict(mapping)
        cx, cy, cz = cyc_labels
        cycled.update({cx: cy, cy: cx, cz: cx})
        flat_cycled = si.get_resolved_speaker_merge_map(cycled)
        for bad in (cx, cy, cz):
            self.assertNotIn(bad, flat_cycled)
        with self.assertRaises(ValueError):
            si.get_saveable_alias_graph(cycled)

        has_disallowed = any(not _outside_edge_allowed(k, v, role_table) for k, v in mapping.items())
        has_cycle = False
        for start in mapping:
            seen, cur = set(), start
            while cur in mapping:
                if cur in seen:
                    has_cycle = True
                    break
                seen.add(cur)
                nxt = mapping[cur]
                if nxt == cur:
                    break
                cur = nxt
            if has_cycle:
                break

        if has_disallowed or has_cycle:
            with self.assertRaises(ValueError):
                si.get_saveable_alias_graph(mapping)
        else:
            saved = si.get_saveable_alias_graph(mapping)
            saved_flat = si.get_resolved_speaker_merge_map(saved)
            non_self = {k for k, v in saved.items() if k != v}
            self.assertEqual(non_self, set(saved_flat.keys()))

    @given(safe_proposal_with_people())
    def test_r15_safe_alias_proposals_outside_person_oracle(self, case):
        """If this breaks, automatic alias suggestions overwrite the user's own alias choices or introduce voice loops.

        Promise: app/speaker_identity.py (`get_safe_alias_proposals`).
        """
        proposals, roster, existing, role_table, human_protected_keys, extra_speaker = case
        allowed_targets = set(roster) | set(existing.values())
        for flatten in (True, False):
            safe = si.get_safe_alias_proposals(proposals, roster, existing_aliases=existing, flatten=flatten)
            self.assertTrue(len(safe) >= 1, (flatten, proposals, roster, existing))
            for k, v in safe.items():
                self.assertNotIn(k.strip().upper(), human_protected_keys, (k, v, existing))
                self.assertTrue(_outside_edge_allowed(k, v, role_table), (k, v))
                if flatten:
                    self.assertIn(v, allowed_targets, (k, v, allowed_targets))
                else:
                    self.assertIn(v, [pm.get(k) for pm in proposals], (k, v, proposals))

            combined = dict(existing)
            combined.update(safe)
            for start in combined:
                seen, cur = set(), start
                while cur in combined:
                    self.assertNotIn(cur, seen, ("cycle in combined", combined))
                    seen.add(cur)
                    nxt = combined[cur]
                    if nxt == cur:
                        break
                    cur = nxt

            safe_with_extra = si.get_safe_alias_proposals(
                proposals, roster + [extra_speaker], existing_aliases=existing, flatten=flatten,
            )
            self.assertEqual(safe, safe_with_extra)

    @given(stabilize_cases())
    def test_r16_stabilize_speaker_identities_drawn_names_pure_idempotent(self, case):
        """If this breaks, stabilizing speaker names mutates script text, drifts on a second pass, or merges distinct people.

        Promise: app/speaker_identity.py (`stabilize_speaker_identities`).
        """
        speakers, established, n1, n2, n3 = case
        entries = [{"speaker": s, "text": f"Line {i}."} for i, s in enumerate(speakers)]
        before = copy.deepcopy(entries)
        res = si.stabilize_speaker_identities(entries, established_speakers=established)

        self.assertEqual(before, entries)
        out = res["entries"]
        self.assertEqual(len(entries), len(out))
        self.assertEqual([e["text"] for e in entries], [e["text"] for e in out])

        res2 = si.stabilize_speaker_identities(out, established_speakers=established)
        self.assertEqual([e["speaker"] for e in out], [e["speaker"] for e in res2["entries"]])

        pair_entries = [{"speaker": n1, "text": "One."}, {"speaker": n2, "text": "Two."}]
        r_pair = si.stabilize_speaker_identities(pair_entries, established_speakers=established)["entries"]
        r_triple = si.stabilize_speaker_identities(
            pair_entries + [{"speaker": n3, "text": "Three."}],
            established_speakers=established,
        )["entries"]
        self.assertNotEqual(r_pair[0]["speaker"], r_pair[1]["speaker"])
        self.assertEqual(r_pair[0]["speaker"], r_triple[0]["speaker"])
        self.assertEqual(r_pair[1]["speaker"], r_triple[1]["speaker"])

    def test_r17_fixed_unicode_examples(self):
        """If this breaks, Turkish dotted/dotless I or German eszett names silently merge or split voices.

        Promise: app/speaker_identity.py (`get_look_alike_key`, `get_case_folded`).
        """
        self.assertNotEqual(si.get_look_alike_key("ı"), si.get_look_alike_key("i"))
        self.assertNotEqual(si.get_look_alike_key("ß"), si.get_look_alike_key("ss"))
        self.assertEqual(si.get_case_folded("Kılıç"), si.get_case_folded("KILIÇ"))
        self.assertEqual(si.get_case_folded("İbrahim"), si.get_case_folded("IBRAHIM"))
        self.assertEqual(si.get_case_folded("İbrahim"), si.get_case_folded("ibrahim"))

    @given(
        SINGLE_NAME_ST,
        st.sampled_from(["\u200d", "\xad", "\u2060", "\ufeff", "\u200b", "\u200c"]),
        st.integers(0, 20),
    )
    def test_r17_look_alike_and_case_folded_drawn(self, name, invis, pos_raw):
        """If this breaks, invisible format characters or decomposed accents split one character into two voices.

        Promise: app/speaker_identity.py (`get_look_alike_key`, `get_case_folded`).
        """
        nfc = unicodedata.normalize("NFC", name)
        nfd = unicodedata.normalize("NFD", name)
        self.assertEqual(si.get_look_alike_key(nfc), si.get_look_alike_key(nfd))
        pos = pos_raw % (len(nfc) + 1)
        with_invis = nfc[:pos] + invis + nfc[pos:]
        self.assertEqual(si.get_look_alike_key(nfc), si.get_look_alike_key(with_invis))
        if any(c.islower() for c in nfc) and nfc.upper() != nfc:
            self.assertNotEqual(si.get_look_alike_key(nfc), si.get_look_alike_key(nfc.upper()))
        cf = si.get_case_folded(name)
        self.assertEqual(cf, si.get_case_folded(cf))
        self.assertEqual(cf, si.get_case_folded(name.upper()))
        self.assertEqual(cf, si.get_case_folded(name.lower()))

    def test_r18_fixed_accent_pairs(self):
        """If this breaks, conflicting accented and unaccented aliases silently pick one character's voice.

        Promise: app/speaker_identity.py (`get_alias_identity_review_rows`).
        """
        self.assertEqual([], si.get_alias_identity_review_rows({"JOSÉ": "TARGET_A", "JOSE": "TARGET_A"}))
        with self.assertRaises(ValueError):
            si.get_alias_identity_review_rows({"JOSÉ": "TARGET_A", "JOSE": "TARGET_B"})

    @given(
        st.sampled_from([
            p for p in ACCENTED_PEOPLE
            if _strip_accents_upper(p.first) != p.first.upper()
            and not any(ch in p.first.upper() for ch in ("Ł", "Ø", "İ", "I", "ß"))
        ]),
        st.lists(st.sampled_from(PEOPLE), min_size=2, max_size=2, unique=True),
    )
    def test_r18_alias_identity_review_drawn(self, acc_person, targets):
        """If this breaks, accented and plain spellings pointing to different voices go unflagged instead of refusing.

        Promise: app/speaker_identity.py (`get_alias_identity_review_rows`).
        """
        acc = acc_person.first.upper()
        plain = _strip_accents_upper(acc_person.first)
        t1 = f"T1_{targets[0].surname.upper()}"
        t2 = f"T2_{targets[1].surname.upper()}"

        self.assertEqual([], si.get_alias_identity_review_rows({acc: t1, plain: t1}))
        with self.assertRaises(ValueError):
            si.get_alias_identity_review_rows({acc: t1, plain: t2})
        chain_rows = si.get_alias_identity_review_rows({acc: plain, plain: t1})
        self.assertTrue(len(chain_rows) >= 1, (acc, plain, t1))
        named = {v for row in chain_rows for v in row.get("variants", [])}
        self.assertIn(acc, named)
        self.assertIn(plain, named)
        ts_rows = si.get_alias_identity_review_rows({t1: acc, plain: t2})
        self.assertTrue(len(ts_rows) >= 1, (t1, acc, plain, t2))
        ts_named = {v for row in ts_rows for v in row.get("variants", [])}
        self.assertIn(acc, ts_named)
        self.assertIn(plain, ts_named)

    @given(ambiguous_cast_case())
    def test_n1_order_invariance_with_ambiguous_shared_label(self, case):
        """If this breaks, the listener hears different voices on the next run simply because names arrived in another order.

        Promise: app/cast_list.py (`get_cast_without_refused_aliases`, `merge_cast_window`); app/speaker_identity.py (`get_safe_alias_proposals`).
        """
        kind, _a_can, _b_can, _shared, rows, roster, proposals, perm_rows, perm_roster = case
        c1, _ = cl.get_cast_without_refused_aliases(rows)
        c2, _ = cl.get_cast_without_refused_aliases([rows[i] for i in perm_rows])
        self.assertEqual(_upper_groups_from_cast(c1), _upper_groups_from_cast(c2), (kind, rows, perm_rows))

        m1, _, _ = cl.merge_cast_window([], rows)
        m2, _, _ = cl.merge_cast_window([], [rows[i] for i in perm_rows])
        self.assertEqual(_upper_groups_from_cast(m1), _upper_groups_from_cast(m2), (kind, rows, perm_rows))

        s1 = si.get_safe_alias_proposals(proposals, roster, flatten=True)
        s2 = si.get_safe_alias_proposals(
            [proposals[i] for i in perm_rows],
            [roster[i] for i in perm_roster],
            flatten=True,
        )
        self.assertEqual(
            _upper_groups_from_proposals(roster, s1),
            _upper_groups_from_proposals(roster, s2),
            (kind, proposals, roster),
        )

    @given(ambiguous_cast_case())
    def test_n2_ambiguous_label_never_joins_two_people_or_picks_first(self, case):
        """If this breaks, two characters who share a surname or short name get merged into one voice.

        Promise: app/cast_list.py (`get_cast_without_refused_aliases`, `merge_cast_window`); app/speaker_identity.py (`get_safe_alias_proposals`).
        """
        kind, a_can, b_can, shared, rows, roster, proposals, _perm_rows, _perm_roster = case
        rev_rows = [rows[1], rows[0]] + rows[2:]
        rev_props = [proposals[1], proposals[0]] + proposals[2:]

        for tag, r_in, p_in in (("forward", rows, proposals), ("reversed", rev_rows, rev_props)):
            cleaned, _ = cl.get_cast_without_refused_aliases(r_in)
            for grp in _upper_groups_from_cast(cleaned):
                self.assertFalse({a_can, b_can} <= grp, ("joined two people", tag, kind, grp))
                self.assertNotIn(shared, grp, ("ambiguous label assigned", tag, kind, grp))

            m_one, _, _ = cl.merge_cast_window([], r_in)
            for grp in _upper_groups_from_cast(m_one):
                self.assertFalse({a_can, b_can} <= grp, ("merge_cast_window joined", tag, kind, grp))
                self.assertNotIn(shared, grp, ("merge_cast_window assigned shared", tag, kind, grp))

            m_prev, _, c_prev = cl.merge_cast_window([], [r_in[0]])
            m_two, _, _ = cl.merge_cast_window(m_prev, r_in[1:], c_prev)
            for grp in _upper_groups_from_cast(m_two):
                self.assertFalse({a_can, b_can} <= grp, ("incremental merge joined", tag, kind, grp))
                self.assertNotIn(shared, grp, ("incremental merge kept shared", tag, kind, grp))

            safe = si.get_safe_alias_proposals(p_in, roster, flatten=True)
            self.assertNotIn(shared, safe, ("safe proposals assigned ambiguous label", tag, kind, safe))
            for grp in _upper_groups_from_proposals(roster, safe):
                self.assertFalse({a_can, b_can} <= grp, ("safe proposals joined", tag, kind, grp))

    @given(
        st.lists(st.sampled_from(PEOPLE), min_size=3, max_size=3, unique=True),
        st.permutations([0, 1, 2]),
    )
    def test_n2_disputed_alias_claimed_by_three_people_stays_unassigned(self, trio, order):
        """If this breaks, a third conflicting proposal wins a disputed alias that two earlier proposals already contested.

        Promise: app/speaker_identity.py (`get_safe_alias_proposals`).
        """
        roster = [p.full.upper() for p in trio]
        disputed = f"THE_{trio[0].surname.upper()}_GUIDE"
        proposals = [{disputed: roster[i]} for i in order]
        for flatten in (True, False):
            safe = si.get_safe_alias_proposals(proposals, roster, flatten=flatten)
            self.assertNotIn(disputed, safe, (order, flatten, safe))

    @given(chain_group_case())
    def test_n3_every_pair_in_merged_group_is_directly_allowed(self, case):
        """If this breaks, an indirect alias bridge merges a character with narration or a crowd voice.

        Promise: app/speaker_identity.py (`get_resolved_speaker_merge_map`, `get_safe_alias_proposals`); app/cast_list.py (`get_cast_without_refused_aliases`).
        """
        _mode, mapping, roster, cast_rows, role_table = case
        flat = si.get_resolved_speaker_merge_map(mapping)
        groups: dict[str, set[str]] = {}
        for k, v in flat.items():
            groups.setdefault(v, {v}).add(k)
        for members in groups.values():
            mlist = sorted(members)
            for i in range(len(mlist)):
                for j in range(i + 1, len(mlist)):
                    self.assertTrue(_outside_edge_allowed(mlist[i], mlist[j], role_table))

        safe = si.get_safe_alias_proposals([mapping], roster, flatten=True)
        sgroups: dict[str, set[str]] = {}
        for k, v in safe.items():
            sgroups.setdefault(v, {v}).add(k)
        for members in sgroups.values():
            mlist = sorted(members)
            for i in range(len(mlist)):
                for j in range(i + 1, len(mlist)):
                    self.assertTrue(_outside_edge_allowed(mlist[i], mlist[j], role_table))

        cleaned, _ = cl.get_cast_without_refused_aliases(cast_rows)
        for row in cleaned:
            members = [row["name"]] + list(row["aliases"])
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    self.assertTrue(_outside_edge_allowed(members[i], members[j], role_table))

    @given(rename_equivariance_case())
    def test_n4_rename_person_equivariance(self, case):
        """If this breaks, renaming a character everywhere loses their aliases or changes which voice reads their lines.

        Promise: rename equivariance across cast_list and speaker_identity.
        """
        (cast_a, roster_a, props_a, entries_a), (cast_b, roster_b, props_b, entries_b), sub_map = case

        def subst(s: str) -> str:
            return sub_map.get(s, s)

        ca, _ = cl.get_cast_without_refused_aliases(cast_a)
        cb, _ = cl.get_cast_without_refused_aliases(cast_b)
        ga_sub = frozenset(frozenset(subst(x) for x in g) for g in _upper_groups_from_cast(ca))
        self.assertEqual(ga_sub, _upper_groups_from_cast(cb))

        sa = si.get_safe_alias_proposals(props_a, roster_a, flatten=True)
        sb = si.get_safe_alias_proposals(props_b, roster_b, flatten=True)
        self.assertEqual({subst(k): subst(v) for k, v in sa.items()}, sb)

        sta = si.stabilize_speaker_identities(entries_a, established_speakers=roster_a)["entries"]
        stb = si.stabilize_speaker_identities(entries_b, established_speakers=roster_b)["entries"]
        self.assertEqual([subst(e["speaker"]) for e in sta], [e["speaker"] for e in stb])

    @given(clear_pair_case())
    def test_n5_clear_variant_pair_is_joined_to_one_voice(self, case):
        """If this breaks, one character whose name differs only by case, accent, or spacing gets split into two voices.

        Promise: app/speaker_identity.py (`stabilize_speaker_identities`); app/cast_list.py (`get_cast_without_refused_aliases`).
        """
        variant_kind, base, variant, others = case
        entries = [
            {"speaker": base, "text": "First line."},
            {"speaker": variant, "text": "Second line."},
        ] + [{"speaker": o.full.upper(), "text": f"Other {o.person_id}."} for o in others]

        out_no_roster = si.stabilize_speaker_identities(entries)["entries"]
        self.assertEqual(out_no_roster[0]["speaker"], out_no_roster[1]["speaker"], (variant_kind, base, variant))
        target_voice = out_no_roster[0]["speaker"]
        for row in out_no_roster[2:]:
            self.assertNotEqual(target_voice, row["speaker"])

        roster = [base] + [o.full.upper() for o in others]
        # The cast's own spelling wins, also when the book has the other one first.
        for rows in (entries, [entries[1], entries[0], *entries[2:]]):
            out_roster = si.stabilize_speaker_identities(rows, established_speakers=roster)["entries"]
            self.assertEqual([base, base], [row["speaker"] for row in out_roster[:2]], (variant_kind, base, variant))

        cast_in = [{"name": base, "aliases": ["THE FERRYMAN"]}, {"name": variant, "aliases": [others[0].full.upper(), "THE PILOT"]}] + [
            {"name": o.full.upper(), "aliases": []} for o in others
        ]
        cleaned, _ = cl.get_cast_without_refused_aliases(cast_in)
        self.assertEqual(1 + len(others), len(cleaned), (variant_kind, base, variant, cleaned))
        # Both spellings bring their aliases, and another person's name is no alias.
        self.assertEqual(["THE FERRYMAN", "THE PILOT"], cleaned[0]["aliases"])

    @given(cast_closure_case())
    def test_n6_each_label_ends_at_cast_name_and_cast_name_ends_at_itself(self, case):
        """If this breaks, a character's alias points outside the cast and leaves their lines without a voice.

        Promise: app/speaker_identity.py (`get_safe_alias_proposals`, `get_resolved_speaker_merge_map`, `resolve_speaker_label`, `resolve_alias_source`).
        """
        roster, proposals = case
        safe = si.get_safe_alias_proposals(proposals, roster, flatten=True)
        flat = si.get_resolved_speaker_merge_map(safe)
        roster_set = set(roster)
        self.assertEqual({label: name for name, chain in zip(roster, proposals, strict=True) for label in chain}, flat)

        for src, tgt in flat.items():
            self.assertIn(tgt, roster_set, (src, tgt, roster))
            self.assertEqual(tgt, si.resolve_speaker_label(tgt, roster))
            self.assertIsNone(si.resolve_alias_source(tgt, flat, roster))
            self.assertEqual(src, si.resolve_alias_source(src, flat, roster))

        for name in roster:
            self.assertEqual(name, si.resolve_speaker_label(name, roster))
            self.assertIsNone(si.resolve_alias_source(name, flat, roster))

    @given(shown_label_case())
    def test_n7_groups_do_not_depend_on_which_label_is_shown(self, case):
        """If this breaks, renaming a character's shown display name breaks matching of their aliases in later chapters.

        Promise: app/cast_list.py (`merge_cast_window`).
        """
        prev_a, prev_b, contrib = case
        ma, _, _ = cl.merge_cast_window(prev_a, contrib)
        mb, _, _ = cl.merge_cast_window(prev_b, contrib)
        self.assertEqual(_upper_groups_from_cast(ma), _upper_groups_from_cast(mb))


if __name__ == "__main__":
    unittest.main()

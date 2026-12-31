"""Voice-config remap is order-independent for chains and fails loud on cycles."""
import contextlib
import copy
import errno
from functools import partial
import io
import itertools
import json
import os
from pathlib import Path
import re
import tempfile
import types
import unittest
import unittest.mock

from hypothesis import event, example, given, strategies as st

from lora_evidence import GENERATION_FILES
from repair_voice_config import apply_unseeded_voice_seeds
import review_script as review
import cliff_speaker_dedupe
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from tests.test_support import skip_unless_symlink
from tests.frontend_source import build_frontend_js_dir
import badigadi_artifacts
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family
from timeline_anchors import full_uid_index_context, resolve_timeline_anchors
from tts import (get_chunk_render_voice_selection, get_voice_alias, get_voice_config_for_version,
                 get_voice_render_identity, resolve_flat_ensemble_members)


def _cfg(values):
    return {name: {'v': value} for name, value in values.items()}


@st.composite
def get_linked_cast(draw):
    """Four cards that link to each other. Each has up to three saved changes, on any lines, and no card is missing."""
    names = ("Ally", "Bob", "Carol", "Dora")
    voices = st.sampled_from([*({"type": "custom", "voice": voice, "seed": 1} for voice in ("Ryan", "Serena", "Vivian")),
                              {"type": "clone", "ref_audio": "a.wav", "ref_text": "Hi.", "character_style": "calm"}])
    cards = {}
    for name in names:
        links = st.fixed_dictionaries({"alias_of": st.sampled_from([other for other in names if other != name])})
        states = st.one_of(links, links, voices, voices.map(lambda voice: {**voice, "alias_of": ""}))
        lines = sorted(draw(st.sets(st.integers(0, 6), max_size=3)))
        cards[name] = {**draw(voices), **draw(st.one_of(links, st.just({})))}
        if lines:
            cards[name].update(versions={f"v{line}": draw(states) for line in lines},
                               version_timeline=[{"from_index": line, "from_uid": f"@{line}", "version_id": f"v{line}"} for line in lines])
        if draw(st.integers(0, 3)) == 0:
            line = draw(st.integers(0, 6))
            cards[name]["style_timeline"] = [{"from_index": line, "from_uid": f"@{line}", "character_style": "angry"}]
    return cards


class VoiceConfigRemapTests(unittest.TestCase):
    def test_three_chain_all_permutations_converge(self):
        values = {'A': 'a', 'B': 'b', 'C': 'c'}
        for order in itertools.permutations([('A', 'B'), ('B', 'C')]):
            with self.subTest(order=order):
                cfg = _cfg(values)
                before = copy.deepcopy(cfg)
                result, moved = review._remapped_voice_config(cfg, dict(order))
                self.assertEqual({'C': {'v': 'c'}}, result)
                self.assertEqual(2, moved)
                self.assertEqual(before, cfg, 'caller config must be left untouched')

    def test_four_chain_all_permutations_converge(self):
        values = {'A': 'a', 'B': 'b', 'C': 'c', 'D': 'd'}
        for order in itertools.permutations([('A', 'B'), ('B', 'C'), ('C', 'D')]):
            with self.subTest(order=order):
                cfg = _cfg(values)
                before = copy.deepcopy(cfg)
                result, moved = review._remapped_voice_config(cfg, dict(order))
                self.assertEqual({'D': {'v': 'd'}}, result)
                self.assertEqual(3, moved)
                self.assertEqual(before, cfg, 'caller config must be left untouched')

    def test_merge_precedence_when_root_exists(self):
        cfg = {'A': {'voice': 'va', 'extra': 1}, 'B': {'voice': 'vb'}}
        before = copy.deepcopy(cfg)
        result, moved = review._remapped_voice_config(cfg, {'A': 'B'})
        self.assertEqual({'B': {'voice': 'vb', 'extra': 1}}, result)
        self.assertEqual('{"B": {"extra": 1, "voice": "vb"}}', json.dumps(result, sort_keys=True))
        self.assertEqual(1, moved)
        self.assertEqual(before, cfg, 'caller config must be left untouched')

    def test_input_and_nested_values_are_never_mutated(self):
        # Merging A's extra key into an existing B used to write through the
        # shallow copy into cfg['B'] itself. Keep a fixture that discriminates
        # the Rule 17 fix: the returned config has the merged value, while the
        # caller's dict and its nested dicts stay byte-for-byte identical.
        cfg = {'A': {'voice': 'va', 'extra': 1}, 'B': {'voice': 'vb'}}
        original_a = copy.deepcopy(cfg['A'])
        original_b = copy.deepcopy(cfg['B'])
        before = copy.deepcopy(cfg)
        result, moved = review._remapped_voice_config(cfg, {'A': 'B'})
        self.assertEqual(1, moved)
        self.assertEqual({'voice': 'vb', 'extra': 1}, result['B'])
        self.assertEqual(before, cfg)
        self.assertEqual(original_a, cfg['A'])
        self.assertEqual(original_b, cfg['B'])
        self.assertIsNot(result['B'], cfg['B'], 'returned nested values must not be shared')

    def test_cycles_raise_value_error_naming_the_cycle(self):
        for mapping, names in (
                ({'A': 'B', 'B': 'A'}, ('A', 'B')),
                ({'A': 'B', 'B': 'C', 'C': 'A'}, ('A', 'B', 'C'))):
            with self.subTest(mapping=mapping):
                cfg = _cfg({'A': 'a', 'B': 'b', 'C': 'c'})
                before = copy.deepcopy(cfg)
                with self.assertRaises(ValueError) as context:
                    review._remapped_voice_config(cfg, mapping)
                message = str(context.exception)
                self.assertIn('cycle', message.lower())
                for name in names:
                    self.assertIn(name, message)
                self.assertEqual(before, cfg,
                                 'a detected cycle must not leave a half-applied remap')

    def test_flattened_map_matches_main_byte_for_byte(self):
        cfg = _cfg({'A': 'a', 'B': 'b', 'C': 'c'})
        before = copy.deepcopy(cfg)
        result, moved = review._remapped_voice_config(cfg, {'A': 'C', 'B': 'C'})
        self.assertEqual('{"C": {"v": "c"}}', json.dumps(result, sort_keys=True))
        self.assertEqual(2, moved)
        self.assertEqual(before, cfg, 'caller config must be left untouched')


class ChosenVoiceTests(unittest.TestCase):
    """A join never replaces a chosen voice, and every link follows it. `main` in a comment is the old answer."""
    RYAN = {"type": "custom", "voice": "Ryan", "seed": 42}
    SERENA = {"type": "custom", "voice": "Serena", "seed": 5}
    CLONE = {"type": "clone", "ref_audio": "a.wav", "ref_text": "Hi.", "seed": 7}
    # What the Voices page saves for a character that nobody gave a voice: the first voice of its list.
    UNSET = {"type": "custom", "voice": "Aiden", "seed": "-1", "character_style": "", "alias_of": None, "ready": False,
             "voice_status": "unassigned", "persona_status": "unreviewed"}

    def join(self, cards, mapping=None, **options):
        return review._remapped_voice_config(cards, mapping or {"Al": "Alice"}, **options)[0]

    def save_adapter(self, folder):
        folder.mkdir(parents=True)
        self.save_adapter_files(folder, b"RIFF")

    def save_adapter_files(self, folder, data):
        for name in GENERATION_FILES:
            Path(folder, name).write_bytes(data)

    def test_join_uses_stored_keys_for_chains_links_and_groups(self):
        target = {**self.CLONE, "versions": {"early": {"alias_of": "PÉPE"}},
                  "version_timeline": [{"from_index": 1, "version_id": "early"}]}
        cards = {"JOSE": target, "PÉPE": self.SERENA, "Joe.": self.RYAN,
                 "Friend": {"alias_of": "Joe."}, "Other": {"alias_of": "Joe"},
                 "Crowd": {"type": "ensemble", "members": ["PÉPE", "JOSE", "Joe.", "Friend"]}}
        before = copy.deepcopy(cards)
        for order in itertools.permutations([("Pepe", "Joe"), ("Joe", "José")]):
            with self.subTest(order=order):
                saved, moved = review._remapped_voice_config(cards, dict(order))
                self.assertEqual(2, moved)
                self.assertEqual({"JOSE", "Friend", "Other", "Crowd"}, set(saved))
                self.assertEqual({"alias_of": "JOSE"}, saved["Friend"])
                self.assertEqual(cards["Other"], saved["Other"])  # a missing exact link stays missing
                self.assertEqual(["JOSE", "Friend"], saved["Crowd"]["members"])
                self.assertEqual(target["version_timeline"], saved["JOSE"]["version_timeline"])
                self.assertEqual(self.CLONE["ref_audio"], saved["JOSE"]["ref_audio"])
                early = saved["JOSE"]["versions"]["early"]
                self.assertNotIn("alias_of", early)
                self.assertEqual("Serena", early["voice"])
                self.assertEqual(before, cards)

    def test_a_shared_spelling_is_one_card_and_preserved_sources_stay_linked(self):
        cards = {"ALICE": self.CLONE, "Bob": {"alias_of": "ALICE"}}
        self.assertEqual((cards, 0), review._remapped_voice_config(cards, {"ALICE": "Alice"}))
        saved, moved = review._remapped_voice_config(
            {"AL": self.RYAN, "ALICE": self.CLONE}, {"Al": "Alice", "Ál": "Alice"})
        self.assertEqual(({"ALICE": self.CLONE}, 1), (saved, moved))
        # Updating ALICE counts once. The script's change of case moves no second card.
        saved, moved = review._remapped_voice_config(
            {"ALICE": {"voice": "Aiden"}, "AL": self.SERENA}, {"ALICE": "Alice", "Al": "Alice"})
        self.assertEqual(({"ALICE": self.SERENA}, 1), (saved, moved))
        cards = {"System": self.SERENA, "Bob": {"alias_of": "System"}}
        self.assertEqual(({**cards, "NARRATOR": self.SERENA}, 1), review._remapped_voice_config(
            cards, {"SYSTEM": "NARRATOR"}, keep_sources=("SYSTEM",)))
        # The script still uses José, even though it joined the separate spelling Jose into Bob.
        cards = {"JOSE": self.CLONE, "Pepe": self.SERENA, "Friend": {"alias_of": "JOSE"}}
        self.assertEqual({"JOSE": self.CLONE, "Bob": self.CLONE, "Friend": cards["Friend"]},
                         self.join(cards, {"Pepe": "José", "Jose": "Bob"}))

    def test_links_and_places_stay_right_when_another_speaker_shares_a_card(self):
        # Álice speaks with ALICE too. Bob keeps his separate link to the saved voice of AL.
        cards = {"ALICE": self.CLONE, "AL": self.SERENA, "Bob": {"alias_of": "AL"}}
        self.assertEqual((cards, 0), review._remapped_voice_config(
            cards, {"Al": "Alice"}, remaining_speakers={"Alice", "Álice", "Bob"}))
        self.assertEqual((cards, 0), review._remapped_voice_config(
            cards, {"Al": "Alice"}, remaining_speakers={"Alice", "Álice", "Ál", "Bob"}))
        # The exact join fills Alice's placeholder for both spellings. A
        # separate saved card under ALICE keeps its old voice for Alice.
        for key in ("Alice", "ALICE"):
            before = {key: self.UNSET, "Al": self.SERENA}
            saved = self.join(before, remaining_speakers={"Alice", "Alice."})
            if key == "Alice":
                self.assertEqual({"Alice"}, set(saved))
            else:
                self.assertEqual(self.UNSET, saved["Alice."])
            self.assertEqual(self.SERENA["voice"], saved["Alice"]["voice"])
        # A protected speaker keeps the card, and does not replace the one that is saved for the narrator.
        cards = {"SYSTEM": self.SERENA, "NARRATOR": self.UNSET}
        self.assertEqual((cards, 0), review._remapped_voice_config(
            cards, {"SYSTEM": "NARRATOR"}, keep_sources=("SYSTEM",), remaining_speakers={"SYSTEM", "NARRATOR"}))
        # One card can go to one name only. An empty card is nothing that BOB would lose.
        self.assertEqual({"Alice": self.SERENA}, self.join({"Al": self.SERENA}, {"Al": "Alice", "al": "Carol"}))
        self.assertEqual({"Bob": self.SERENA}, self.join(
            {"Narrator": self.SERENA, "Bob": {}}, {"Narrator": "Bob"}, remaining_speakers={"Bob", "BOB"}))

    def test_a_linked_group_keeps_a_member_that_a_line_id_selects(self):
        group = {"type": "ensemble", "members": ["AL", "Bob"]}
        points = [{"from_index": 2, "from_uid": uid, "version_id": version} for uid, version in (("a", "group"), ("b", "solo"))]
        chorus = {**self.CLONE, "versions": {"group": group, "solo": self.CLONE}, "version_timeline": points}
        saved = self.join({"ALICE": {"alias_of": "Chorus"}, "Chorus": chorus, "AL": self.RYAN, "Bob": self.SERENA})
        self.assertEqual((self.RYAN, ["AL", "Bob"]), (saved.get("AL"), saved["Chorus"]["versions"]["group"]["members"]))

    def test_a_link_into_the_join_is_followed_before_two_voices_are_compared(self):
        # José is linked to Al. When Al is Jose, José speaks as Jose, so no two voices are left to choose from.
        cards = {"José": {"alias_of": "Al"}, "Jose": self.CLONE, "Al": self.SERENA}
        self.assertEqual({"José": {"alias_of": "Jose"}, "Jose": self.CLONE},
                         self.join(cards, {"Al": "Jose"}, remaining_speakers={"José", "Jose"}))
        # The same when the target itself is linked to another joined name.
        cards = {"Ál": {"alias_of": "Bob"}, "AL": self.RYAN, "Bob": self.SERENA, "Joe": {"type": "custom", "voice": "Aiden"}}
        self.assertEqual({"Ál": {"alias_of": "AL"}, "AL": self.RYAN},
                         self.join(cards, {"Bob": "AL", "Joe": "Ál"}, remaining_speakers={"AL", "Ál"}))

    def test_a_link_to_a_missing_destination_gets_the_chosen_clone(self):
        cards = {"ALICE": {"alias_of": "Reader"}, "Reader": {"alias": "Alice"}, "Al": self.CLONE}
        saved = self.join(cards, remaining_speakers={"Alice", "ALICE"})
        self.assertEqual({"Alice": self.CLONE, "ALICE": cards["ALICE"], "Reader": cards["Reader"]}, saved)

    def test_a_broken_card_under_another_spelling_does_not_replace_the_joined_voice(self):
        broken = {"a link to a name without a card": {"alias_of": "Reader"}, "a link to her other spelling": {"alias_of": "alice"},
                  "a loop": {"alias_of": "Loop"}, "a group without a member": {"type": "ensemble", "members": ["Reader", "Bob"]}}
        for label, card in broken.items():
            with self.subTest(label):  # Al spoke, so his voice must not go
                cards = {"ALICE": card, "Loop": {"alias_of": "ALICE"}, "Bob": self.RYAN}
                self.assertEqual({**cards, "Alice": self.SERENA}, self.join({**cards, "Al": self.SERENA}, remaining_speakers={"Alice", "Bob"}))
        # A clone whose recording is missing was chosen. It stays, and generation says what is missing.
        cards = {"ALICE": self.CLONE, "Al": self.SERENA}
        self.assertEqual({"ALICE": self.CLONE}, self.join(cards, is_usable=lambda card: card.get("type") != "clone"))

    def test_a_change_that_spoke_as_alice_keeps_her_voice_when_she_takes_the_card(self):
        point = {"version_timeline": [{"from_index": 4, "version_id": "later"}]}
        for source, target in itertools.product(("Al", "AL"), ("Alice", "ALICE")):
            for schedule, speakers in ((point, {"Alice"}), ({}, {"Alice"}), (point, {"Alice", "Ál"})):
                with self.subTest(source=source, target=target, schedule=schedule, speakers=speakers):
                    cards = {source: {**self.SERENA, "versions": {"later": {"alias_of": target}}, **schedule}, target: self.UNSET}
                    saved = self.join(cards, remaining_speakers=speakers)
                    self.assertEqual("Serena", saved[target]["voice"])
                    later = saved[target]["versions"]["later"]
                    self.assertEqual((None, "Aiden"), (later.get("alias_of"), later["voice"]))

    @example(1, 0, "Alice", "alias_of", False)
    @example(2, 2, " AL ", "alias", True)
    @example(3, 1, "Alice", "alias_of", True)
    @given(st.integers(1, 12), st.integers(0, 5), st.sampled_from(["Alice", " AL "]),
           st.sampled_from(["alias_of", "alias"]), st.booleans())
    def test_a_join_breaks_only_the_circular_version_link(self, change, hops, target, field, borrowed):
        base = {"alias_of": "Reader"} if borrowed else self.RYAN
        links = {}
        for i in range(hops):
            links[f"Link{i}"] = {field: target}
            target = f"Link{i}"
        solo = {"alias_of": "Other"}
        group = {"type": "ensemble", "members": ["Reader", "Other"], "alias_of": ""}
        points = [{"from_index": change + i, "version_id": key}
                  for i, key in enumerate(("old", "solo", "group"))]
        al = {**base, "versions": {"old": {field: target, "label": "Old"}, "solo": solo, "group": group},
              "version_timeline": points}
        cards = {" AL ": al, **links, "Reader": self.RYAN, "Other": self.SERENA,
                 "Unjoined": {**self.RYAN, "versions": {"old": {"alias_of": "Alice"}}}}
        before = copy.deepcopy(cards)
        saved = self.join(cards)
        self.assertEqual(before, cards)
        self.assertEqual(cards["Unjoined"], saved["Unjoined"])
        self.assertEqual(points, saved["Alice"]["version_timeline"])
        versions = saved["Alice"]["versions"]
        if borrowed and field == "alias":
            # The inherited alias_of masks the legacy link, even if its target moves.
            self.assertEqual("Reader", get_voice_alias(get_voice_config_for_version(saved["Alice"], "old")))
            self.assertEqual({"alias": "Alice" if target == " AL " else target, "label": "Old"}, versions["old"])
        else:
            self.assertEqual({"label": "Old"}, versions["old"])
        self.assertEqual((solo, group), (versions["solo"], versions["group"]))
        for line, expected in ((0, "Ryan"), (change, "Ryan"), (change + 1, "Serena")):
            key, active, _ = get_chunk_render_voice_selection(saved, "Alice", {}, line)
            self.assertEqual(expected, active[key]["voice"])
        key, active, _ = get_chunk_render_voice_selection(saved, "Alice", {}, change + 2)
        self.assertEqual(group["members"], resolve_flat_ensemble_members(active, active[key]))

    def test_a_join_prefers_a_voice_independent_of_every_saved_change(self):
        for link in ({"alias_of": "Alice"}, {"type": "ensemble", "members": ["Alice", "Bob"]}):
            with self.subTest(link=link):
                cards = {"Alice": self.UNSET, "Al": {"alias_of": "Reader"},
                         "Reader": {**self.RYAN, "versions": {"archive": link}},
                         "Ally": self.SERENA, "Bob": self.RYAN}
                saved = self.join(cards, {"Al": "Alice", "Ally": "Alice"})
                self.assertEqual("Serena", saved["Alice"]["voice"])
                self.assertEqual(cards["Reader"], saved["Reader"])
                # Saved links name exact keys, even when that spelling is missing.
                cards["Reader"]["versions"]["archive"] = {"alias_of": " ALICE "}
                saved = self.join(cards, {"Al": "Alice", "Ally": "Alice"})
                self.assertEqual("Reader", get_voice_alias(saved["Alice"]))

    def test_a_version_chain_uses_the_changes_that_play_together(self):
        points = [{"from_index": 1, "version_id": "old"}]
        al = {**self.RYAN, "versions": {"old": {"alias_of": "Reader"}}, "version_timeline": points}
        for target in ("Alice", "Al", "Reader"):
            with self.subTest(target=target):
                reader = {**self.SERENA, "versions": {"old": {"alias_of": target}}, "version_timeline": points}
                saved = self.join({"Al": al, "Reader": reader})
                self.assertEqual(reader, saved["Reader"])
                self.assertIsNone(get_voice_alias(saved["Alice"]["versions"]["old"]))
                key, active, _ = get_chunk_render_voice_selection(saved, "Alice", {}, 1)
                self.assertEqual("Ryan", active[key]["voice"])

        # Reader stops borrowing Alice just as Alice starts borrowing Reader.
        reader = {"alias_of": "Alice", "versions": {"old": {**self.SERENA, "alias_of": ""}},
                  "version_timeline": points}
        saved = self.join({"Al": al, "Reader": reader})
        self.assertEqual(al, saved["Alice"])
        key, active, _ = get_chunk_render_voice_selection(saved, "Alice", {}, 1)
        self.assertEqual("Serena", active[key]["voice"])

        # Simultaneous joins must see the same loop, whichever name is visited first.
        bob = {**self.SERENA, "versions": {"old": {"alias_of": "Alice"}}, "version_timeline": points}
        saved = self.join({"Al": al, "Bob": bob}, {"Al": "Alice", "Bob": "Reader"})
        for name, expected in (("Alice", "Ryan"), ("Reader", "Serena")):
            self.assertIsNone(get_voice_alias(saved[name]["versions"]["old"]))
            key, active, _ = get_chunk_render_voice_selection(saved, name, {}, 1)
            self.assertEqual(expected, active[key]["voice"])

    def get_heard(self, cards, speaker, line):
        """-> the voices that the renderer uses for the line, or None if it refuses the line."""
        try:
            key, active, _ = get_chunk_render_voice_selection(cards, speaker, {}, line)
            card = active.get(key)
            if card and card.get("type") == "ensemble":
                return [active[name]["voice"] for name in resolve_flat_ensemble_members(active, card)]
            return card.get("voice") or card.get("ref_audio") if card else None
        except (AttributeError, ValueError):  # a damaged card, or a loop
            return None

    def get_sound(self, cards, speaker, line):
        """-> every field that can be heard on the line, or None if the renderer refuses it."""
        try:
            key, active, _ = get_chunk_render_voice_selection(cards, speaker, {}, line)
        except ValueError:
            return None
        return {field: value for field, value in get_voice_render_identity(active[key]).items() if value}

    # #4438: the voice of Ally works until a change of a card on her way to it leads back to her.
    @example(1, 1, 0, "alias_of", "Alice", False)
    @example(3, 2, 1, "alias", "Al", False)
    @example(2, 0, 0, "alias_of", None, True)
    @given(st.integers(1, 9), st.integers(0, 4), st.integers(0, 4), st.sampled_from(["alias_of", "alias"]),
           st.sampled_from(["Alice", "Al", None]), st.booleans())
    def test_a_loop_on_later_lines_does_not_cost_the_joined_speaker_the_voice(self, change, hops, back, field, unset, reverse):
        path = ["Ally", *(f"Link{i}" for i in range(hops))]
        points = [{"from_index": change, "version_id": "old"}, {"from_index": change + 2, "version_id": "later"}]
        cards = {name: {**self.SERENA, "voice": "Dylan", field: target} for name, target in zip(path, path[1:], strict=False)}
        cards[path[-1]] = {**self.RYAN, "versions": {"old": {field: path[min(back, hops)]}, "later": self.SERENA, "saved": self.CLONE},
                           "version_timeline": points, "candidates": [{"candidate_id": "c1"}], "active_candidate": "c1"}
        cards.update({name: self.UNSET for name in ("Alice", "Al") if name != unset})
        names = ["Al", "Ally"][::-1 if reverse else 1]
        before = copy.deepcopy(cards)
        self.assertEqual(["Ryan", None, "Serena"], [self.get_heard(cards, "Ally", line) for line in (0, change, change + 2)])
        saved = self.join(cards, dict.fromkeys(names, "Alice"))
        self.assertEqual(before, cards)
        self.assertEqual(["Ryan", "Ryan", "Serena"], [self.get_heard(saved, "Alice", line) for line in (0, change, change + 2)])
        # The voices that a user can choose from stay on the card that they were saved on.
        keeper = saved["Alice" if hops == 0 else path[-1]]
        self.assertEqual((points, self.CLONE, "c1"), (keeper["version_timeline"], keeper["versions"]["saved"], keeper["active_candidate"]))
        self.assertEqual(hops == 0, "active_candidate" in saved["Alice"])
        self.assertEqual("active_candidate" in saved["Alice"], "candidates" in saved["Alice"])
        for name in set(path[1:]) & saved.keys():
            for line in (0, change, change + 2):
                old, new = self.get_heard(cards, name, line), self.get_heard(saved, name, line)
                self.assertIn(old, (new, None), f"{name} speaks with another voice on line {line}")

    def test_a_loop_on_later_lines_is_the_last_choice_of_a_voice(self):
        loop = {"Ally": {**self.SERENA, "alias_of": "Dora"},
                "Dora": {**self.RYAN, "versions": {"old": {"alias_of": "Ally"}}, "version_timeline": [{"from_index": 1, "version_id": "old"}]}}
        names = {"Ally": "Alice", "Al": "Alice"}
        for label, alice, al, options, expected in (
                ("Alice has a voice", self.CLONE, self.UNSET, {}, "a.wav"),
                ("Al has a voice", self.UNSET, self.CLONE, {}, "a.wav"),
                ("the recording of Al cannot be checked now", self.UNSET, self.CLONE,
                 {"is_usable": lambda card: None if card.get("type") == "clone" else True}, "a.wav"),
                ("the recording of Al is gone", self.UNSET, self.CLONE, {"is_usable": lambda card: card.get("type") != "clone"}, "Ryan"),
                ("the recording of Alice is not there yet", {**self.CLONE, "ref_audio": ""}, self.UNSET, {}, "Ryan"),
                ("Alice is a loop", {"alias_of": "Bob"}, self.UNSET, {}, "Ryan"),
                ("the voice cannot be checked now", self.UNSET, self.UNSET, {"is_usable": lambda card: None}, "Ryan"),
                ("the voice cannot be used", self.UNSET, self.UNSET, {"is_usable": lambda card: False}, "Aiden")):
            with self.subTest(label):
                cards = {"Alice": alice, "Al": al, "Bob": {"alias_of": "Alice"}, **loop}
                saved = self.join(cards, names, **options)
                self.assertEqual([expected] * 2, [self.get_heard(saved, "Alice", line) for line in (0, 1)])

    def test_only_a_loop_is_repaired_and_only_for_a_voice_that_worked(self):
        points = [{"from_index": 1, "version_id": "old"}]
        change = {"versions": {"old": {"alias_of": "Dora"}}, "version_timeline": points}
        ally, mapping = {**self.RYAN, **change}, {"Al": "Alice", "Ally": "Alice"}
        for label, more in (
                ("a link to a card that is missing", {"Ally": ally}),
                ("a group without a member", {"Ally": ally, "Dora": {"type": "ensemble", "members": ["Nobody"]}}),
                ("a loop on every line", {"Ally": {**ally, "version_timeline": [{"from_index": 0, "version_id": "old"}]}, "Dora": {"alias_of": "Ally"}}),
                ("a loop without a change", {"Ally": {"alias_of": "Dora"}, "Dora": {"alias_of": "Ally"}}),
                ("a loop on one line and a missing card on another", {
                    "Ally": {**ally, "versions": {**ally["versions"], "gone": {"alias_of": "Nobody"}},
                             "version_timeline": [*points, {"from_index": 3, "version_id": "gone"}]}, "Dora": {"alias_of": "Ally"}}),
                ("a damaged card on the way", {
                    "Ally": {"alias_of": "Dora", "versions": {"old": {**self.RYAN, "alias_of": ""}}, "version_timeline": points}, "Dora": 5}),
                ("a protected speaker", {"Ally": ally, "Dora": {"alias_of": "Ally"}})):
            with self.subTest(label):
                options = {"keep_sources": {"Ally"}, "remaining_speakers": {"Ally", "Alice"}} if label == "a protected speaker" else {}
                cards = {"Alice": self.UNSET, "Al": self.UNSET, **more}
                saved = self.join(cards, mapping, **options)
                self.assertEqual(self.UNSET, saved["Alice"])
                for name, line in itertools.product(more, (0, 1, 3)):
                    self.assertIn(self.get_heard(cards, name, line), (self.get_heard(saved, mapping.get(name, name), line),
                                                                      self.get_heard(saved, name, line), None))

    @example({"Ally": {**RYAN, "alias_of": "Dora", "versions": {"new": {**SERENA, "alias_of": ""}},
                       "version_timeline": [{"from_index": 4, "from_uid": "@4", "version_id": "new"}]}, "Bob": CLONE,
              "Dora": {**RYAN, "versions": {"new": {"alias_of": "Bob"}, "old": {"alias_of": "Ally"}},
                       "version_timeline": [{"from_index": 1, "from_uid": "@1", "version_id": "new"},
                                            {"from_index": 2, "from_uid": "@2", "version_id": "old"}]}, "Carol": RYAN})
    # The links loop from the first line on. A later change ends the loop.
    @example({"Ally": {**SERENA, "alias_of": "Dora"}, "Bob": CLONE, "Carol": RYAN,
              "Dora": {**RYAN, "alias_of": "Ally", "versions": {"old": {"alias_of": "Bob"}},
                       "version_timeline": [{"from_index": 3, "from_uid": "@3", "version_id": "old"}]}})
    # The links of the cards alone would loop, but a change is in force from the first line on.
    @example({"Ally": {**SERENA, "alias_of": "Carol", "versions": {"old": {"alias_of": "Bob"}},
                       "version_timeline": [{"from_index": 0, "from_uid": "@0", "version_id": "old"}]},
              "Bob": RYAN, "Carol": {"alias_of": "Ally"}, "Dora": CLONE})
    # Dora's style changes on a line of its own, and does not reach the voice of Bob.
    @example({"Ally": {**SERENA, "alias_of": "Dora"}, "Bob": SERENA, "Carol": RYAN,
              "Dora": {**RYAN, "style_timeline": [{"from_index": 2, "from_uid": "@2", "character_style": "angry"}],
                       "versions": {"new": {"alias_of": "Bob"}, "old": {"alias_of": "Ally"}},
                       "version_timeline": [{"from_index": 3, "from_uid": "@3", "version_id": "new"},
                                            {"from_index": 5, "from_uid": "@5", "version_id": "old"}]}})
    @given(get_linked_cast())
    def test_a_joined_speaker_sounds_the_same_on_every_line_outside_a_loop(self, cast):
        # Zed is not on the way to the voice of Ally. The lines that his changes were saved on are gone.
        zed = {**self.CLONE, "versions": {"new": self.SERENA, "old": self.RYAN}, "version_timeline": [
            {"from_index": line, "from_uid": "@gone", "version_id": ("new", "old")[line % 2]} for line in range(7)]}
        cards = {"Alice": self.UNSET, **cast, "Zed": zed}
        before = copy.deepcopy(cards)
        old = [self.get_sound(cards, "Ally", line) for line in range(7)]
        event(f"loops={old.count(None) > 0} speaks={any(old)}")
        saved = self.join(cards, {"Ally": "Alice"})
        self.assertEqual(before, cards)
        if any(old):
            spoken = next(filter(None, old))
            for line, sound in enumerate(old):
                new = self.get_sound(saved, "Alice", line)
                self.assertNotIn(new, (None, {"type": "custom", "voice": "Aiden", "seed": "-1"}))
                self.assertIn(sound, (new, None), f"line {line}")
                if None in old:  # In a loop the voice from before it goes on. A loop on the first line has only the voice after it.
                    spoken = sound or spoken
                    self.assertEqual(spoken, new, f"line {line}")
            for point in saved["Alice"].get("version_timeline", ()):
                self.assertEqual({"from_index": point["from_index"], "from_uid": f"@{point['from_index']}", "version_id": point["version_id"]}, point)
        else:
            self.assertEqual(self.UNSET, saved["Alice"])
        for name, line in itertools.product(("Bob", "Carol", "Dora"), range(7)):
            sound = self.get_sound(cards, name, line)
            if sound is not None:
                self.assertEqual(sound, self.get_sound(saved, name, line), f"{name} sounds different on line {line}")

    def test_a_repaired_loop_keeps_what_was_saved_on_the_joined_card(self):
        clip = {"whisper": {"ref_audio": "w.wav", "ref_text": "W.", "for_ref_audio": "a.wav", "sha256": "a" * 64}}
        extra = {"candidates": [{"candidate_id": "c1", "seed": 2}], "delivery_clips": clip, "delivery_lines": [{"from_index": 0, "clip": "whisper"}]}
        change = {"versions": {"old": {"alias_of": "Ally", "label": "Older"}, "mine": self.RYAN},
                  "version_timeline": [{"from_index": 1, "version_id": "old"}]}
        damaged = {"Zoe": {**self.RYAN, "version_timeline": 5}, "Zed": {**self.RYAN, "style_timeline": [7, {"from_index": "x"}]}}
        for label, more in (
                ("her own change", {"Ally": {**self.CLONE, **extra, **change, "versions": {"old": {"alias_of": "Dora"}, "mine": self.RYAN}},
                                    "Dora": {"alias_of": "Ally"}}),
                ("a change of a linked card", {"Ally": {"alias_of": "Dora", **extra, "versions": {"mine": {**self.RYAN, "alias_of": ""}}},
                                               "Dora": {**self.CLONE, **change}})):
            with self.subTest(label):
                cards = {"Alice": {**self.UNSET, "candidates": [{"candidate_id": "c1", "seed": 1}]}, **more, **damaged}
                saved = self.join(cards, {"Ally": "Alice"})
                self.assertEqual(["w.wav", "a.wav", "a.wav"], [self.get_heard(resolve_timeline_anchors(saved), "Alice", line) for line in range(3)])
                self.assertEqual(extra, {key: saved["Alice"][key] for key in extra})
                kept = saved["Alice"] if label == "her own change" else saved["Ally"]
                self.assertEqual("Ryan", kept["versions"]["mine"]["voice"])
                self.assertEqual(damaged, {key: saved[key] for key in damaged})

    def test_a_repaired_loop_keeps_a_style_that_is_stronger_than_the_saved_one(self):
        # The renderer lays the style points of Dora over the style of her saved change.
        cards = {"Alice": self.UNSET, "Ally": {"alias_of": "Dora"}, "Dora": {
            **self.RYAN, "style_timeline": [{"from_index": 2, "character_style": "angry"}],
            "versions": {"old": {"alias_of": "Ally"}, "later": {**self.SERENA, "character_style": "calm"}},
            "version_timeline": [{"from_index": 1, "version_id": "old"}, {"from_index": 3, "version_id": "later"}]}}
        heard = self.get_sound(cards, "Ally", 3)
        self.assertEqual(("Serena", "angry"), (heard["voice"], heard["character_style"]))
        self.assertEqual(heard, self.get_sound(self.join(cards, {"Ally": "Alice"}), "Alice", 3))

    def test_a_card_whose_loop_is_repaired_leaves_the_book_as_every_joined_card_does(self):
        # Only the link of the change goes, because it leads into a loop of two other cards.
        points = [{"from_index": 4, "version_id": "old"}]
        cards = {"Alice": self.UNSET, "Ally": {**self.CLONE, "versions": {"old": {"alias_of": "Dora"}}, "version_timeline": points},
                 "Carol": {"alias_of": "Dora"}, "Dora": {"alias_of": "Carol"}}
        saved = self.join(cards, {"Ally": "Alice"})
        self.assertEqual({"Alice", "Carol", "Dora"}, saved.keys())
        self.assertEqual(["a.wav"] * 6, [self.get_heard(saved, "Alice", line) for line in range(6)])

    def test_a_repaired_loop_saves_no_more_than_the_voices_that_are_heard(self):
        # After the loop Dora speaks as before: without a change, and with one that nobody can hear.
        points = [{"from_index": 1, "version_id": "old"}, {"from_index": 3, "version_id": None}, {"from_index": 5, "version_id": "again"}]
        cards = {"Alice": self.UNSET, "Ally": {"alias_of": "Dora"}, "Bob": {**self.CLONE, "versions": {"new": self.RYAN}, "version_timeline": [
                     {"from_index": 4, "from_uid": "@4", "version_id": "new"}]},
                 "Dora": {**self.RYAN, "versions": {"old": {"alias_of": "Ally"}, "again": {"label": "Again"}, "solo": self.SERENA},
                          "version_timeline": points, "active_version": "solo", "active_candidate": "c1"}}
        self.assertEqual({**self.RYAN, "persona_status": "unreviewed"}, self.join(cards, {"Ally": "Alice"})["Alice"])

        # Dora and Bob each have a change with the name "new". Only one of the two points at line 5 names its line.
        for label, first, second in (("Bob", {}, {"from_uid": "@5"}), ("Dora", {"from_uid": "@5"}, {})):
            with self.subTest(label):
                cards["Dora"] = {**self.RYAN, "versions": {"new": {**self.SERENA, "label": "Later"}, "old": {"alias_of": "Ally"}, "part": {"alias_of": "Bob"}},
                                 "version_timeline": [{"from_index": 1, "version_id": "old"}, {"from_index": 3, "from_uid": "@3", "version_id": "new"},
                                                      {"from_index": 5, **first, "version_id": "part"}]}
                cards["Bob"] = {**self.CLONE, "versions": {"new": {**self.CLONE, "seed": 9}}, "version_timeline": [{"from_index": 5, **second, "version_id": "new"}]}
                order = ("Alice", "Ally", "Dora", "Bob")
                for names in (order, order[::-1]):
                    alice = self.join({name: cards[name] for name in names}, {"Ally": "Alice"})["Alice"]
                    self.assertEqual([{"from_index": 3, "from_uid": "@3", "version_id": "new"}, {"from_index": 5, "from_uid": "@5", "version_id": "new_5"}],
                                     alice["version_timeline"])
                    self.assertEqual((["new", "new_5"], "Later", "Serena", 9), ([*alice["versions"]], alice["versions"]["new"]["label"],
                                                                               alice["versions"]["new"]["voice"], alice["versions"]["new_5"]["seed"]))

    def test_a_clip_line_of_the_joined_speaker_is_no_voice_of_its_own(self):
        clip = {"whisper": {"ref_audio": "w.wav", "ref_text": "W.", "for_ref_audio": "a.wav", "sha256": "a" * 64}}
        change = {"version_timeline": [{"from_index": 2, "version_id": "old"}]}
        loop = {"Dora": {"alias_of": "Carol"}, "Carol": {**self.RYAN, "versions": {"old": {"alias_of": "Dora"}}, **change}}
        for line in (0, 1, 2, 3):
            with self.subTest(line=line):
                lines = {"delivery_clips": clip, "delivery_lines": [{"from_index": line, "clip": "whisper"}]}
                cards = {"Alice": self.UNSET, "Ally": {**self.CLONE, "alias_of": "Dora", **lines}, **loop}
                saved = self.join(cards, {"Ally": "Alice"})
                self.assertEqual({"Alice", "Dora", "Carol"}, saved.keys())
                self.assertEqual(["Ryan"] * 5, [self.get_heard(resolve_timeline_anchors(saved), "Alice", index) for index in range(5)])
                # Here the clip is another take of her own voice. After it Bob speaks for her, until his link leads back.
                cards = {"Alice": self.UNSET, "Ally": {**self.CLONE, **lines, "versions": {"part": {"alias_of": "Bob"}},
                                                       "version_timeline": [{"from_index": 4, "version_id": "part"}]},
                         "Bob": {**self.SERENA, "versions": {"old": {"alias_of": "Ally"}}, "version_timeline": [{"from_index": 5, "version_id": "old"}]}}
                saved = self.join(cards, {"Ally": "Alice"})
                self.assertEqual(["voice_4"], [*saved["Alice"]["versions"]])
                self.assertEqual([*("w.wav" if index == line else "a.wav" for index in range(4)), "Serena", "Serena"],
                                 [self.get_heard(resolve_timeline_anchors(saved), "Alice", index) for index in range(6)])

    def test_a_missing_clip_is_no_loop_and_does_not_stop_the_repair_of_one(self):
        clip = {"delivery_clips": {"whisper": {"ref_audio": "w.wav", "ref_text": "W.", "for_ref_audio": "a.wav", "sha256": "a" * 64}},
                "delivery_lines": [{"from_index": 0, "clip": "whisper"}]}
        cards = {"Alice": self.UNSET, "Ally": {**self.CLONE, **clip}}
        options = {"is_usable": lambda card: card.get("ref_audio") != "w.wav"}
        self.assertEqual(self.UNSET["voice"], self.join(cards, {"Ally": "Alice"}, **options)["Alice"]["voice"])
        change = {"versions": {"old": {"alias_of": "Dora", "label": "Older"}}, "version_timeline": [{"from_index": 1, "version_id": "old"}]}
        saved = self.join({**cards, "Ally": {**cards["Ally"], **change}, "Dora": {"alias_of": "Ally"}}, {"Ally": "Alice"}, **options)
        self.assertEqual(("a.wav", {"old": {"label": "Older"}}, change["version_timeline"]),
                         tuple(saved["Alice"][key] for key in ("ref_audio", "versions", "version_timeline")))

    def test_the_first_joined_card_with_a_loop_gives_its_voice(self):
        change = {"version_timeline": [{"from_index": 1, "version_id": "old"}]}
        cards = {"Alice": self.UNSET, "Bob": {"alias_of": "Al"}, "Dora": {"alias_of": "Ally"},
                 "Al": {**self.RYAN, "versions": {"old": {"alias_of": "Bob"}}, **change},
                 "Ally": {**self.SERENA, "versions": {"old": {"alias_of": "Dora"}}, **change}}
        for names, voice in ((("Al", "Ally"), "Ryan"), (("Ally", "Al"), "Serena")):
            with self.subTest(names=names):
                self.assertEqual(voice, self.get_heard(self.join(cards, dict.fromkeys(names, "Alice")), "Alice", 1))

    def test_a_group_behind_a_loop_speaks_for_the_joined_speaker(self):
        choir = {"type": "ensemble", "members": ["Bob", "Carol"], "seed": 1}
        points = [{"from_index": line, "version_id": f"v{line}"} for line in (1, 2, 3, 4)]
        cards = {"Alice": self.UNSET, "Bob": self.RYAN, "Carol": self.SERENA, "Ally": {"alias_of": "Dora"},
                 "Dora": {**choir, "version_timeline": points, "versions": {
                     "v1": {"alias_of": "Ally"}, "v2": self.CLONE, "v3": {"alias_of": "Ally", "label": "Again"}, "v4": {**choir, "label": "Choir"}}}}
        saved = self.join(cards, {"Ally": "Alice"})
        both = ["Ryan", "Serena"]
        self.assertEqual([both, both, "a.wav", "a.wav", both], [self.get_heard(saved, "Alice", line) for line in range(5)])
        self.assertEqual("Choir", saved["Alice"]["versions"]["v4"]["label"])

    def test_a_loop_of_alice_keeps_her_saved_voices(self):
        cards = {"Alice": {"alias_of": "Bob", "versions": {"solo": {**self.CLONE, "alias_of": ""}}}, "Bob": {"alias_of": "Alice"},
                 "Al": {**self.RYAN, "versions": {"old": {"alias_of": "Dora"}, "solo": self.SERENA},
                        "version_timeline": [{"from_index": 1, "version_id": "old"}]}, "Dora": {"alias_of": "Al"}}
        self.assertEqual(cards["Alice"]["versions"], self.join(cards)["Alice"]["versions"])

    def test_a_repaired_loop_keeps_the_pre_loop_voice_instead_of_an_earlier_base_voice(self):
        cases = (
            ("unset base behind line-zero version", self.UNSET,
             {"v0": self.SERENA, "v2": {"alias_of": "Dora"}},
             [{"from_index": 0, "version_id": "v0"}, {"from_index": 2, "version_id": "v2"}],
             ["Serena", "Serena", "Serena", "Serena"]),
            ("earlier base voice behind a later pre-loop version", self.RYAN,
             {"v1": self.SERENA, "v2": {"alias_of": "Dora"}},
             [{"from_index": 1, "version_id": "v1"}, {"from_index": 2, "version_id": "v2"}],
             ["Ryan", "Serena", "Serena", "Serena"]),
            ("line-zero loop starts with the first working voice", self.RYAN,
             {"v0": {"alias_of": "Dora"}, "v1": self.SERENA},
             [{"from_index": 0, "version_id": "v0"}, {"from_index": 1, "version_id": "v1"}],
             ["Serena", "Serena", "Serena", "Serena"]),
        )
        for label, base, versions, timeline, expected in cases:
            with self.subTest(label):
                cards = {"Alice": self.UNSET, "Al": self.UNSET, "Dora": {"alias_of": "Ally"},
                         "Ally": {**base, "versions": versions, "version_timeline": timeline}}
                saved = self.join(cards, {"Al": "Alice", "Ally": "Alice"})
                self.assertEqual(expected, [self.get_heard(saved, "Alice", line) for line in range(4)])

    def test_an_unrelated_speaker_timeline_anchor_cannot_hijack_a_repaired_loop(self):
        zed = {**self.SERENA, "versions": {"z1": self.CLONE},
               "version_timeline": [{"from_index": 4, "from_uid": "@99", "version_id": "z1"}]}
        for label, dora_uid in (("live anchor", {"from_uid": "@4"}), ("index-only anchor", {})):
            dora = {**self.RYAN, "versions": {"loop": {"alias_of": "Ally"}, "later": self.SERENA},
                    "version_timeline": [{"from_index": 2, "from_uid": "@2", "version_id": "loop"},
                                         {"from_index": 4, **dora_uid, "version_id": "later"}]}
            for order in (("Alice", "Ally", "Dora", "Zed"), ("Zed", "Alice", "Ally", "Dora")):
                with self.subTest(label=label, order=order):
                    base = {"Alice": self.UNSET, "Ally": {"alias_of": "Dora"}, "Dora": dora, "Zed": zed}
                    saved = self.join({name: base[name] for name in order}, {"Ally": "Alice"})
                    self.assertEqual([{"from_index": 4, **dora_uid, "version_id": "later"}], saved["Alice"]["version_timeline"])

    def test_a_change_that_nobody_hears_does_not_move_the_change_of_a_repaired_loop(self):
        # The line that "@gone" was saved on is gone, so that change stays at line 4. The change that is heard moves with its line.
        gone, angry = {"from_index": 4, "from_uid": "@gone"}, {"character_style": "angry"}
        dora = {**self.RYAN, "versions": {"loop": {"alias_of": "Ally"}, "later": self.SERENA},
                "version_timeline": [{"from_index": 2, "from_uid": "@2", "version_id": "loop"}, {"from_index": 4, "from_uid": "@4", "version_id": "later"}]}
        link, after_loop = {**self.RYAN, "alias_of": "Dora"}, ["Ryan", "Serena"]
        rows = [{"speaker": "Bob", "text": str(line), "uid": f"@{line}"} for line in range(6)]
        for label, more, expected in (
                ("a style of Ally, but Dora speaks", {"Ally": {**link, "style_timeline": [{**gone, **angry}]}, "Dora": dora}, after_loop),
                ("a change of Ally that keeps her link", {"Ally": {**link, "versions": {"note": {"label": "Note"}},
                                                                   "version_timeline": [{**gone, "version_id": "note"}]}, "Dora": dora}, after_loop),
                ("a style of Dora that changes nothing", {"Ally": link, "Dora": {**dora, "style_timeline": [{**gone, "character_style": ""}]}}, after_loop),
                ("a style of Dora, and the same voice once more", {"Ally": link, "Dora": {
                    **dora, "style_timeline": [{"from_index": 4, "from_uid": "@4", **angry}],
                    "version_timeline": [dora["version_timeline"][0], {"from_index": 3, "from_uid": "@3", "version_id": "later"},
                                         {**gone, "version_id": "later"}]}}, ["Serena", "Serena"]),
                ("a voice and a style of Dora", {"Ally": link, "Dora": {**dora, "style_timeline": [{**gone, **angry}]}}, after_loop),
                ("a member of a group", {"Ally": link, "Bob": {**self.RYAN, "versions": {"new": self.SERENA}, "version_timeline": [{**gone, "version_id": "new"}]},
                                         "Dora": {**dora, "versions": {**dora["versions"], "later": {"type": "ensemble", "members": ["Bob"]}}}}, ["Ryan", ["Serena"]])):
            with self.subTest(label):
                saved = self.join({"Alice": self.UNSET, **more}, {"Ally": "Alice"})
                self.assertEqual([4, "@4"], [saved["Alice"]["version_timeline"][-1][key] for key in ("from_index", "from_uid")])
                moved = resolve_timeline_anchors(saved, [{"speaker": "Bob", "text": "New.", "uid": "@new"}, *rows])
                self.assertEqual(expected, [self.get_heard(moved, "Alice", line) for line in (4, 5)])
        # The change to a group has no line identity of its own, and does not get the one of a member.
        group = {**more["Dora"], "version_timeline": [dora["version_timeline"][0], {"from_index": 4, "version_id": "later"}]}
        saved = self.join({"Alice": self.UNSET, **more, "Dora": group}, {"Ally": "Alice"})
        self.assertEqual([{"from_index": 4, "version_id": "later"}], saved["Alice"]["version_timeline"])

    def test_a_damaged_point_does_not_hide_the_changes_after_it_from_a_repaired_loop(self):
        cards = {"Alice": self.UNSET, "Ally": {"alias_of": "Dora"}, "Dora": {
            **self.RYAN, "versions": {"loop": {"alias_of": "Ally"}, "later": {**self.SERENA, "description": "Keep note."}},
            "version_timeline": [7, {"from_index": 1, "version_id": "loop"}, {"from_index": 3, "version_id": "later"}]}}
        saved = self.join(cards, {"Ally": "Alice"})
        self.assertEqual(["Ryan", "Ryan", "Ryan", "Serena"], [self.get_heard(saved, "Alice", line) for line in range(4)])
        self.assertEqual("Keep note.", saved["Alice"]["versions"]["later"]["description"])

    def test_a_damaged_preset_cannot_hide_a_separate_loop(self):
        bad = {"version_timeline": [{"from_index": -1, "version_id": "bad"}]}
        versions = {"broken": {"alias_of": "Damaged"}, "old": {"alias_of": "Alice", "voice": "Vivian"}}
        al = {**self.RYAN, "versions": versions}
        saved = self.join({"Al": al, "Damaged": bad})
        self.assertEqual({"broken": versions["broken"], "old": {"voice": "Vivian"}}, saved["Alice"]["versions"])
        self.assertEqual(bad, saved["Damaged"])
        saved = self.join({"Al": {**al, **bad}, "Damaged": bad})
        self.assertEqual(versions, saved["Alice"]["versions"])

    def test_a_working_part_of_a_borrowed_timeline_stays_with_the_old_spelling(self):
        cards = {"Al": self.SERENA, "Mr. Snow": {"alias_of": "Reader"},
                 "Reader": {**self.SERENA, "versions": {"late": {"alias_of": "Missing"}},
                            "version_timeline": [{"from_index": 1, "version_id": "late"}]}}
        saved = self.join(cards, {"Al": "MR SNOW"}, original_speakers={"Al", "Mr Snow"},
                          remaining_speakers={"Mr Snow", "MR SNOW"})
        self.assertEqual(self.SERENA, saved["MR SNOW"])
        self.assertEqual(cards["Mr. Snow"], saved["Mr Snow"])
        self.assertEqual(cards["Reader"], saved["Reader"])

    def test_a_new_spelling_does_not_import_a_broken_later_change(self):
        old = {**self.RYAN, "versions": {"late": {"alias_of": "Missing"}},
               "version_timeline": [{"from_index": 2, "version_id": "late"}]}
        cards = {"ALICE": old, "Al": self.SERENA}
        saved = self.join(cards, original_speakers={"Al"}, remaining_speakers={"Alice"})
        self.assertEqual({"ALICE": old, "Alice": self.SERENA}, saved)
        # The same change on a card already in use is for its owner to repair.
        self.assertEqual({"ALICE": old}, self.join(cards, original_speakers={"Alice", "Al"},
                                                    remaining_speakers={"Alice"}))

    def test_an_active_group_does_not_lose_a_second_copy_of_the_same_voice(self):
        for names in (["Al", "Ally"], ["Al", "Alice"], ["Al", "Al"]):
            cards = {"Alice": self.RYAN, "Al": self.RYAN, "Ally": self.RYAN,
                     "Bob": {"alias_of": "Both"}, "Both": {"type": "ensemble", "members": names}}
            saved = self.join(cards, {"Al": "Alice", "Ally": "Alice"}, remaining_speakers={"Alice", "Bob"})
            self.assertEqual(names, saved["Both"]["members"])
            for member in names:
                self.assertEqual(self.RYAN, saved[member])

    def test_a_surviving_source_spelling_does_not_split_from_its_other_voice(self):
        cards = {"AL": self.SERENA, "Ál": {"alias_of": "Al"}, "Al": self.SERENA, "ALICE": self.RYAN}
        saved = self.join(cards, original_speakers={"AL", "Ál", "Al"}, remaining_speakers={"AL", "Ál", "Alice"})
        self.assertEqual(cards, saved)

    def test_an_identical_seed_can_leave_the_shared_spelling_in_place(self):
        from utils import character_voice_seed
        # This seed is the default for ALICE but an explicit choice for Al.
        card = {**self.UNSET, "seed": character_voice_seed("ALICE")}
        saved = self.join({"ALICE": card, "Al": dict(card)}, remaining_speakers={"Alice", "Álice"})
        self.assertEqual({"ALICE": card}, saved)

    def test_an_alias_used_only_by_the_other_spelling_follows_the_join(self):
        timed = {**self.SERENA, "versions": {"later": self.CLONE},
                 "version_timeline": [{"from_index": 2, "version_id": "later"}]}
        cards = {"Al": timed, "José": {"alias_of": "Al"}, "Jose": self.RYAN}
        self.assertEqual({"Al": timed, "José": {"alias_of": "Jose"}, "Jose": self.RYAN},
                         self.join(cards, {"Al": "Jose"}, remaining_speakers={"José", "Jose"}))

    def test_two_joined_names_that_share_a_voice_leave_no_link_behind(self):
        for order in (("Al", "Ally"), ("Ally", "Al")):
            cards = {"Al": {"alias_of": "Ally"}, "Ally": self.UNSET}
            self.assertEqual({"Alice": self.UNSET}, self.join({name: cards[name] for name in order}, dict.fromkeys(order, "Alice")))

    def test_crossed_joins_do_not_turn_two_working_links_into_a_loop(self):
        cards = {"Al": self.SERENA, "Ben": self.CLONE, "Alice": {"alias_of": "Ben"}, "Bob": {"alias": "Al"}}
        for joins in itertools.permutations([("Al", "Alice"), ("Ben", "Bob")]):
            self.assertEqual(cards, self.join(cards, dict(joins), remaining_speakers={"Alice", "Bob"}))

    def test_a_broken_destination_does_not_break_another_speakers_link(self):
        for link in ("Missing", "Alice"):
            cards = {"Al": self.CLONE, "Alice": {"alias_of": link}, "Carol": {"alias_of": "Al"}}
            for usable in (False, None):
                self.assertEqual(cards, self.join(cards, remaining_speakers={"Alice", "Carol"},
                                                  is_usable=lambda card, usable=usable: usable))
        missing = {"Al": self.RYAN, "Alice": {"alias_of": "Missing"}, "Carol": {"alias_of": "Al"}}
        self.assertEqual(missing, self.join(missing, remaining_speakers={"Alice", "Carol"}))

    @example(1, 0, "alias_of")
    @example(2, 0, "alias_of")
    @example(3, 0, "alias_of")
    @example(4, 2, "alias")
    @given(st.integers(1, 10), st.integers(0, 9), st.sampled_from(["alias_of", "alias"]))
    def test_a_join_repairs_a_cycle_at_or_beyond_the_destination(self, length, start, field):
        names = ["Alice", "Bob", *(f"Link{i}" for i in range(2, length))][:length]
        loop = names[start % length]
        cards = {name: {field: target} for name, target in zip(names, [*names[1:], loop], strict=True)}
        cards["Alice"].update(self.RYAN)
        cards.update({"Al": self.RYAN, "Dora": {"alias_of": "Al"}, "Eve": {"alias": "Dora"}})
        before = copy.deepcopy(cards)
        saved, moved = review._remapped_voice_config(cards, {"Al": "Alice"})
        self.assertEqual(before, cards)
        self.assertEqual(1, moved)
        self.assertNotIn("Al", saved)
        self.assertEqual(self.RYAN, saved["Alice"])
        self.assertEqual("Alice", get_voice_alias(saved["Dora"]))
        for name in ["Alice", "Dora", "Eve", *(names[1:] if loop == "Alice" else [])]:
            key, voices, _ = get_chunk_render_voice_selection(saved, name, {}, 0)
            self.assertEqual(("Alice", self.RYAN), (key, voices[key]))
        for name in names[1:]:
            self.assertEqual(before[name], saved[name])

    @example(1, True, "alias_of")
    @example(2, False, "alias")
    @given(st.integers(1, 12), st.booleans(), st.sampled_from(["alias_of", "alias"]))
    def test_aliases_follow_a_versioned_source_into_its_new_voice(self, line, chosen, field):
        timed = {**self.RYAN, "versions": {"old": self.SERENA},
                 "version_timeline": [{"from_index": line, "version_id": "old"}]}
        cards = {"Bob": timed, "Ally": {field: "Bob"}, "Eve": {"alias_of": "Ally"}}
        if chosen:
            cards["Carol"] = self.SERENA
        before = copy.deepcopy(cards)
        saved, moved = review._remapped_voice_config(cards, {"Bob": "Carol"})
        self.assertEqual(before, cards)
        self.assertEqual(1, moved)
        self.assertEqual(self.SERENA if chosen else timed, saved["Carol"])
        self.assertEqual("Carol", get_voice_alias(saved["Ally"]))
        self.assertEqual("Ally", get_voice_alias(saved["Eve"]))
        for index in (line - 1, line):
            expected = self.SERENA if chosen or index == line else self.RYAN
            for name in ("Ally", "Eve"):
                key, voices, _ = get_chunk_render_voice_selection(saved, name, {}, index)
                self.assertEqual("Carol", key)
                self.assertLessEqual(expected.items(), voices[key].items())

    @example(1, "later", True, True)
    @example(2, "old", True, True)
    @example(1, "other", True, False)
    @example(1, "old", False, False)
    @given(st.integers(1, 12), st.sampled_from(["old", "later"]), st.booleans(), st.booleans())
    def test_a_join_keeps_each_speakers_own_saved_versions(self, line, key, schedule_bob, schedule_carol):
        bob = {**self.RYAN, "versions": {"old": {"voice": "Vivian", "seed": 11}}}
        carol = {**self.SERENA, "versions": {key: {"voice": "Aiden", "seed": 81}}}
        if schedule_bob:
            bob["version_timeline"] = [{"from_index": line, "version_id": "old"}]
        if schedule_carol:
            carol["version_timeline"] = [{"from_index": line + 1, "version_id": key}]
        cards = {"Bob": bob, "Carol": carol, "Ally": {"alias_of": "Bob"}}
        saved = self.join(cards, {"Bob": "Carol"})
        self.assertEqual({**cards, "Ally": {"alias_of": "Carol"}}, saved)
        for index in (line - 1, line, line + 1):
            name, voices, _ = get_chunk_render_voice_selection(saved, "Ally", {}, index)
            expected = "Aiden" if schedule_carol and index > line else "Serena"
            self.assertEqual(("Carol", expected), (name, voices[name]["voice"]))

    def test_a_saved_card_stays_until_the_destination_takes_its_history(self):
        bob = {**self.RYAN, "versions": {"old": self.SERENA},
               "version_timeline": [{"from_index": 1, "version_id": "old"}]}
        for extra in ({}, {"Ally": {"alias_of": "Bob"}}):
            cards = {"Bob": bob, **extra}
            moved = self.join(cards, {"Bob": "Carol"})
            self.assertNotIn("Bob", moved)
            self.assertEqual(bob, moved["Carol"])
            kept = self.join({**cards, "Carol": self.SERENA}, {"Bob": "Carol"})
            self.assertEqual(bob, kept.get("Bob"))
            self.assertEqual(self.SERENA, kept["Carol"])

    def test_a_join_repairs_a_live_cycle_despite_saved_changes(self):
        solo = {**self.RYAN, "alias_of": ""}
        for owner, metadata in (
                ("Bob", {"style_timeline": [{"from_index": 1, "character_style": "Soft"}]}),
                ("Alice", {"versions": {"solo": solo}}),
                ("Bob", {"versions": {"later": {"alias_of": "Alice"}},
                         "version_timeline": [{"from_index": 1, "version_id": "later"}]})):
            with self.subTest(owner=owner, metadata=metadata):
                cards = {"Alice": {"alias_of": "Bob"}, "Bob": {"alias_of": "Alice"},
                         "Al": self.SERENA, "Dora": {"alias_of": "Al"}}
                cards[owner].update(metadata)
                saved = self.join(cards)
                self.assertEqual("Alice", get_voice_alias(saved["Dora"]))
                self.assertLessEqual(metadata.items(), saved[owner].items())
                for speaker, index in itertools.product(("Alice", "Bob", "Dora"), (0, 1)):
                    key, voices, _ = get_chunk_render_voice_selection(saved, speaker, {}, index)
                    self.assertEqual(("Alice", "Serena"), (key, voices[key]["voice"]))

    def test_a_join_repairs_only_the_live_link_when_both_speakers_own_versions(self):
        solo = {**self.RYAN, "alias_of": ""}
        alice = {"alias_of": "Bob", "versions": {"solo": solo}}
        al = {**self.SERENA, "versions": {"solo": {"voice": "Vivian"}},
              "version_timeline": [{"from_index": 2, "version_id": "solo"}]}
        cards = {"Alice": alice, "Bob": {"alias_of": "Alice"}, "Al": al, "Dora": {"alias_of": "Al"}}
        saved = self.join(cards)
        self.assertEqual("Alice", get_voice_alias(saved["Dora"]))
        self.assertEqual(al, saved.get("Al"))
        self.assertEqual(alice["versions"], saved["Alice"]["versions"])
        for index, expected in ((0, "Serena"), (2, "Vivian")):
            key, voices, _ = get_chunk_render_voice_selection(saved, "Dora", {}, index)
            self.assertEqual(expected, voices[key]["voice"])

    def test_a_later_preset_does_not_hide_an_earlier_live_loop(self):
        alice = {"alias_of": "Bob", "versions": {"solo": {**self.RYAN, "alias_of": ""}},
                 "version_timeline": [{"from_index": 2, "version_id": "solo"}]}
        saved = self.join({"Alice": alice, "Bob": {"alias_of": "Alice"}, "Al": self.SERENA})
        for index, expected in ((0, "Serena"), (2, "Ryan")):
            key, voices, _ = get_chunk_render_voice_selection(saved, "Alice", {}, index)
            self.assertEqual(expected, voices[key]["voice"])

    @example(2, "Alice", "alias_of", None, False, False)
    @example(3, "Reader", "alias", "style", False, False)
    @example(2, "Alice", "alias_of", "archive", False, False)
    @example(2, "Alice", "alias_of", None, True, False)
    @example(2, "Reader", "alias_of", None, False, True)
    @example(2, "Reader", "alias", "archive", True, True)
    @given(st.integers(1, 12), st.sampled_from(["Alice", "Reader", "Bob"]), st.sampled_from(["alias_of", "alias"]),
           st.sampled_from([None, "style", "archive"]), st.booleans(), st.booleans())
    def test_a_donor_can_borrow_the_repaired_voice_after_the_cycle_ends(
            self, change, link, field, extra, borrowed, reader_archive):
        base = {field: "SerenaVoice"} if borrowed else self.SERENA
        cards = {"Alice": {"alias_of": "Bob"}, "Reader": {"alias_of": "Alice"}, "Dora": {"alias_of": "Al"},
                 "Bob": {"alias_of": "Alice", "versions": {"solo": {**self.RYAN, "alias_of": ""}},
                         "version_timeline": [{"from_index": change, "version_id": "solo"}]},
                 "Al": {**base, "versions": {"later": {field: link}},
                        "version_timeline": [{"from_index": change, "version_id": "later"}]}}
        if borrowed:
            cards["SerenaVoice"] = self.SERENA
        if reader_archive:
            cards["Reader"]["versions"] = {"archive": {**self.SERENA, "alias_of": ""}}
        if extra == "style":
            cards["Alice"]["style_timeline"] = [{"from_index": 1, "character_style": "Soft"}]
        elif extra == "archive":
            cards["Alice"]["versions"] = {"solo": {**self.RYAN, "alias_of": ""}}
        saved = self.join(cards)
        self.assertEqual("Alice", get_voice_alias(saved["Dora"]))
        self.assertEqual(cards["Reader"], saved["Reader"])
        if extra:
            metadata = "versions" if extra == "archive" else "style_timeline"
            self.assertEqual(cards["Alice"][metadata], saved["Alice"][metadata])
        for speaker in ("Alice", "Reader", "Dora", "Bob"):
            for index, expected in ((change - 1, "Serena"), (change, "Ryan"), (change + 4, "Ryan")):
                key, voices, _ = get_chunk_render_voice_selection(saved, speaker, {}, index)
                self.assertEqual(expected, voices[key]["voice"])

    def test_a_transferred_preset_only_replaces_an_effective_link(self):
        for base, link in itertools.product(("alias_of", "alias"), repeat=2):
            with self.subTest(base=base, link=link):
                cards = {"Alice": self.UNSET, "SerenaVoice": self.SERENA,
                         "Al": {base: "SerenaVoice", "versions": {"later": {link: "Alice"}},
                                "version_timeline": [{"from_index": 2, "version_id": "later"}]}}
                saved = self.join(cards)
                masked = base == "alias_of" and link == "alias"
                if masked:
                    self.assertEqual(cards["Al"]["versions"], saved["Alice"]["versions"])
                for index, expected in ((0, "Serena"), (2, "Serena" if masked else "Aiden")):
                    key, voices, _ = get_chunk_render_voice_selection(saved, "Alice", {}, index)
                    self.assertEqual(expected, voices[key]["voice"])

    def test_a_repair_cannot_make_a_working_member_its_own_ensemble(self):
        cards = {"Alice": {"alias_of": "Bob"}, "Zed": self.SERENA,
                 "Bob": {"alias_of": "Alice", "versions": {"solo": {**self.RYAN, "alias_of": ""}},
                         "version_timeline": [{"from_index": 2, "version_id": "solo"}]},
                 "Al": {**self.SERENA, "versions": {"pair": {"type": "ensemble", "members": ["Alice", "Zed"]}},
                        "version_timeline": [{"from_index": 2, "version_id": "pair"}]}}
        saved = self.join(cards)
        for voices in (cards, saved):
            owner = "Al" if "Al" in voices else "Alice"
            key, active, _ = get_chunk_render_voice_selection(voices, owner, {}, 2)
            self.assertEqual(["Bob", "Zed"], resolve_flat_ensemble_members(active, active[key]))

    def test_a_borrower_on_the_destination_path_does_not_block_an_independent_alias(self):
        bob = {**self.RYAN, "versions": {"old": {"voice": "Vivian"}},
               "version_timeline": [{"from_index": 1, "version_id": "old"}]}
        carol = {"alias_of": "Reader", "versions": {"later": {**self.SERENA, "alias_of": ""}},
                 "version_timeline": [{"from_index": 2, "version_id": "later"}]}
        keeper = {**self.RYAN, "versions": {"archive": {"alias_of": "Reader"}}}
        for source, extra in itertools.product((bob, self.RYAN), ({}, {"Keeper": keeper})):
            cards = {"Bob": source, "Reader": {"alias_of": "Bob"}, "Carol": carol, "Ally": {"alias_of": "Bob"}, **extra}
            for order in (cards, dict(reversed(cards.items()))):
                saved = self.join(order, {"Bob": "Carol"}, remaining_speakers=set(cards) - {"Bob"})
                self.assertEqual({**cards, "Ally": {"alias_of": "Carol"}}, saved)
                for index, voice in enumerate(("Ryan", "Vivian" if source == bob else "Ryan", "Serena")):
                    key, voices, _ = get_chunk_render_voice_selection(saved, "Ally", {}, index)
                    self.assertEqual(voice, voices[key]["voice"])

    @example(1, 6, "Eve")
    @example(1, 6, "Ally")
    @given(st.integers(1, 5), st.integers(6, 12), st.sampled_from(["Eve", "Ally"]))
    def test_a_later_missing_voice_does_not_veto_an_earlier_redirect(self, change, missing, owner):
        cards = {"Bob": {**self.RYAN, "versions": {"old": {"voice": "Vivian"}},
                         "version_timeline": [{"from_index": change, "version_id": "old"}]},
                 "Carol": self.SERENA, "Ally": {"alias_of": "Bob"}, "Eve": {"alias_of": "Ally"}}
        cards[owner].update(versions={"away": {"alias_of": "Missing"}},
                            version_timeline=[{"from_index": missing, "version_id": "away"}])
        saved = self.join(cards, {"Bob": "Carol"})
        self.assertEqual("Carol", get_voice_alias(saved["Ally"]))
        for index in (0, change, missing - 1):
            key, voices, _ = get_chunk_render_voice_selection(saved, "Eve", {}, index)
            self.assertEqual(("Carol", "Serena"), (key, voices[key]["voice"]))
        for voices in (cards, saved):
            self.assertEqual("Missing", get_chunk_render_voice_selection(voices, "Eve", {}, missing)[0])

    @example(4, "Dora", True, "alias_of")
    @example(4, "Ally", True, "alias_of")
    @example(4, "Ally", False, "alias")
    @given(st.integers(2, 12), st.sampled_from(["Dora", "Ally"]), st.booleans(), st.sampled_from(["alias_of", "alias"]))
    def test_only_the_links_used_by_an_ensemble_preset_keep_their_old_voice(self, change, member, scheduled, field):
        group = {field: "", "type": "ensemble", "members": [member, "Missing"]}
        cards = {"Bob": {**self.RYAN, "versions": {"old": {"voice": "Vivian"}},
                         "version_timeline": [{"from_index": 1, "version_id": "old"}]},
                 "Carol": self.SERENA, "Dora": self.RYAN, "Ally": {"alias_of": "Bob"},
                 "Eve": {field: "Ally", "versions": {"group": group}}}
        if scheduled:
            cards["Eve"]["version_timeline"] = [{"from_index": change, "version_id": "group"}]
        saved = self.join(cards, {"Bob": "Carol"}, remaining_speakers=set(cards) - {"Bob"})
        target, voice = ("Bob", "Vivian") if member == "Ally" else ("Carol", "Serena")
        self.assertEqual({**cards, "Ally": {"alias_of": target}}, saved)
        key, voices, _ = get_chunk_render_voice_selection(saved, "Eve", {}, change - 1)
        self.assertEqual((target, voice), (key, voices[key]["voice"]))
        selected = {**saved, "Eve": get_voice_config_for_version(saved["Eve"], "group")}
        key, voices, _ = get_chunk_render_voice_selection(selected, "Eve", {}, change)
        with self.assertRaisesRegex(ValueError, "member 'Missing' has no voice"):
            resolve_flat_ensemble_members(voices, voices[key])

    def test_a_member_only_protects_its_link_while_it_uses_it(self):
        for change, target in ((0, "Carol"), (1, "Bob")):
            with self.subTest(change=change):
                cards = {"Bob": {**self.RYAN, "versions": {"old": {"voice": "Vivian"}},
                                 "version_timeline": [{"from_index": 1, "version_id": "old"}]},
                         "Carol": self.SERENA, "Ally": {"alias_of": "Bob"},
                         "Dora": {"alias_of": "Ally", "versions": {"solo": {**self.SERENA, "alias_of": ""}},
                                  "version_timeline": [{"from_index": change, "version_id": "solo"}]},
                         "Choir": {"type": "ensemble", "members": ["Dora", "Carol"]}}
                saved = self.join(cards, {"Bob": "Carol"}, remaining_speakers=set(cards) - {"Bob"})
                self.assertEqual({**cards, "Ally": {"alias_of": target}}, saved)
                for index in (0, 1):
                    key, voices, _ = get_chunk_render_voice_selection(saved, "Choir", {}, index)
                    members = resolve_flat_ensemble_members(voices, voices[key])
                    self.assertEqual(["Bob" if index < change else "Dora", "Carol"], members)

    def test_a_versioned_join_respects_other_uses_of_the_source(self):
        timed = {**self.RYAN, "versions": {"old": self.SERENA},
                 "version_timeline": [{"from_index": 1, "version_id": "old"}]}
        cards = {"Bob": timed, "Carol": self.SERENA, "Ally": {"alias_of": "Bob"}}
        for options in ({"keep_sources": {"Bob"}}, {"remaining_speakers": {"Bob", "Carol", "Ally"}}):
            self.assertEqual(cards, self.join(cards, {"Bob": "Carol"}, **options))
        for target in ({"alias_of": "Ally", "versions": {"solo": self.SERENA}}, {"alias_of": "Missing"},
                       {**self.SERENA, "versions": {"later": {"alias_of": "Ally"}},
                        "version_timeline": [{"from_index": 2, "version_id": "later"}]}):
            linked = {**cards, "Carol": target}
            self.assertEqual(linked, self.join(linked, {"Bob": "Carol"}))
        for extra in ({"Mara": {**self.RYAN, "versions": {"solo": {"alias_of": "Reader"}}}},
                      {"Choir": {"type": "ensemble", "members": ["Reader", "Zed"]}, "Zed": self.RYAN}):
            shared = {**cards, **extra, "Reader": {"alias_of": "Bob"}}
            saved = self.join(shared, {"Bob": "Carol"}, remaining_speakers=set(shared) - {"Bob"})
            self.assertEqual({**shared, "Ally": {"alias_of": "Carol"}}, saved)

    def test_a_working_alias_or_partial_schedule_is_not_a_cycle(self):
        cards = {"Al": self.SERENA, "Alice": {"alias_of": "Bob"}, "Dora": {"alias_of": "Al"}}
        for bob in (self.RYAN,
                    {**self.RYAN, "versions": {"later": {"alias_of": "Alice"}},
                     "version_timeline": [{"from_index": 2, "version_id": "later"}]},
                    {"alias_of": "Bob", "versions": {"solo": {**self.RYAN, "alias_of": ""}},
                     "version_timeline": [{"from_index": 0, "version_id": "solo"}]}):
            saved = self.join({**cards, "Bob": bob})
            self.assertEqual({"alias_of": "Bob"}, saved["Alice"])
            key, voices, _ = get_chunk_render_voice_selection(saved, "Alice", {}, 0)
            self.assertEqual(("Bob", "Ryan"), (key, voices[key]["voice"]))

    def test_a_versioned_join_does_not_exceed_the_alias_limit_for_an_indirect_borrower(self):
        timed = {**self.RYAN, "versions": {"old": self.SERENA},
                 "version_timeline": [{"from_index": 1, "version_id": "old"}]}
        cards = {"Al": timed, "Alice": {"alias_of": "Link0"}, "Eve": {"alias_of": "Dora"},
                 "Dora": {"alias_of": "Al"}, "Link13": self.SERENA,
                 **{f"Link{i}": {"alias_of": f"Link{i + 1}"} for i in range(13)}}
        self.assertEqual(cards, self.join(cards))
        cards["Link12"] = self.SERENA
        saved = self.join(cards)
        self.assertEqual("Alice", get_voice_alias(saved["Dora"]))
        self.assertEqual("Link12", get_chunk_render_voice_selection(saved, "Eve", {}, 0)[0])

        cards["Link12"] = {"alias_of": "Link13"}
        cards["Ally"] = {"alias_of": "Al"}
        self.assertEqual({**cards, "Ally": {"alias_of": "Alice"}}, self.join(cards))

    def test_a_cycle_can_take_a_default_but_prefers_a_chosen_working_source(self):
        cards = {"Alice": {"alias_of": "Alice", "notes": "Keep this."}, "Al": self.UNSET}
        self.assertEqual({**self.UNSET, "notes": "Keep this."}, self.join(cards)["Alice"])
        cards.update({"Other": {"alias_of": "Alice"}, "Allie": self.SERENA})
        result = self.join(cards, dict.fromkeys(["Al", "Other", "Allie"], "Alice"))
        self.assertEqual({**self.SERENA, "notes": "Keep this.", "persona_status": "unreviewed"}, result["Alice"])

    def test_an_ordinary_join_keeps_the_chosen_voice_or_moves_the_source(self):
        self.assertEqual({"Alice": self.SERENA}, self.join({"Alice": self.SERENA, "Al": self.RYAN}))
        self.assertEqual({"Alice": self.RYAN}, self.join({"Al": self.RYAN}))

    def test_a_join_keeps_the_path_to_a_timed_voice_through_another_join(self):
        timed = {**self.SERENA, "style_timeline": [{"from_index": 3, "character_style": "warm"}]}
        cards = {"Alice": self.CLONE, "Bob": self.RYAN, "Al": timed,
                 "Reader": {"alias_of": "Al"}, "Carol": {"alias_of": "Reader"}}
        self.assertEqual(cards, self.join(cards, {"Al": "Alice", "Reader": "Bob"}))

    def test_another_speakers_unscheduled_link_keeps_the_chosen_voice(self):
        cards = {"Alice": self.CLONE, "Al": self.SERENA, "Reader": {"alias_of": "Al"},
                 "Bob": {**self.RYAN, "versions": {"later": {"alias_of": "Reader"}}}}
        self.assertEqual(cards, self.join(cards))

    def test_an_active_spelling_can_confirm_but_not_override_a_voice(self):
        cards = {"ALICE": self.CLONE, "alice": self.SERENA}
        speakers = {"ALICE", "Alice"}
        match = self.join({**cards, "Al": self.CLONE}, remaining_speakers=speakers)
        self.assertEqual({**cards, "Alice": self.CLONE}, match)
        conflict = {**cards, "Al": self.RYAN}
        self.assertEqual(conflict, self.join(conflict, remaining_speakers=speakers))

    def test_a_saved_group_of_another_speaker_keeps_its_original_members(self):
        group = {"type": "ensemble", "members": ["Al", "Alice"]}
        for member in (self.RYAN, self.CLONE):
            for version in (group, {"alias_of": "Choir"}):
                cards = {"Alice": self.CLONE, "Al": member, "Choir": group,
                         "Bob": {**self.RYAN, "versions": {"later": version}}}
                self.assertEqual(cards, self.join(cards))

    def test_a_member_link_cannot_be_redirected_to_another_group(self):
        cards = {"Alice": {"type": "ensemble", "members": ["Ben"]}, "Ben": self.SERENA,
                 "Al": self.CLONE, "Reader": {"alias_of": "Al"}, "Choir": {"type": "ensemble", "members": ["Reader"]}}
        self.assertEqual(cards, self.join(cards))

    def test_adding_only_a_note_does_not_create_a_second_card(self):
        cards = {"Alice": self.CLONE, "Al": {"description": "Kind."}, "Bob": {"alias_of": "Álice"}}
        saved = self.join(cards, remaining_speakers={"Alice", "Álice", "Bob"})
        self.assertEqual({"Alice": {**self.CLONE, "description": "Kind."}, "Bob": cards["Bob"]}, saved)

    def test_joins_respect_exact_cards_and_word_boundaries(self):
        cards = {"Alice": self.CLONE, "ALICE": self.SERENA, "Al": self.RYAN, "AL": self.SERENA}
        self.assertEqual({key: cards[key] for key in ("Alice", "ALICE", "AL")}, self.join(cards))
        # Without the script we cannot tell whether either saved voice is in use.
        split = {"ALICE": self.CLONE, "alice": self.SERENA, "Al": self.RYAN}
        self.assertEqual(split, self.join(split))
        cards = {"ANNA BELL": self.CLONE, "Al": self.SERENA}
        self.assertEqual({"ANNA BELL": self.CLONE, "Ann Abell": self.SERENA},
                         self.join(cards, {"Al": "Ann Abell"}))
        self.assertEqual(cards, self.join(cards, {"Ann Abell": "Alice"}))
        self.assertEqual({"MR  SNOW": self.CLONE},
                         self.join({"MR  SNOW": self.CLONE, "Al": self.SERENA}, {"Al": "Mr. Snow"}))

    def test_two_joins_into_one_person_use_the_exact_destination_of_the_link(self):
        cards = {"Al": self.RYAN, "Bob": {"alias_of": "Al"}, "Alice": self.SERENA, "ALICE": self.CLONE}
        for pairs in itertools.permutations([("Al", "Alice"), ("Bob", "alice")]):
            with self.subTest(pairs=pairs):
                saved = self.join(cards, dict(pairs), original_speakers={"Al", "Bob"},
                                  remaining_speakers={"Alice", "alice"})
                self.assertEqual(self.SERENA, saved["Alice"])
                self.assertEqual({"alias_of": "Alice"}, saved["alice"])
                self.assertEqual(self.CLONE, saved["ALICE"])

    def test_a_join_under_an_alternate_source_key_keeps_one_card_for_both_spellings(self):
        for alice, al, expected in (({"alias_of": "AL"}, self.SERENA, self.SERENA),
                                    (self.CLONE, {"description": "Kind."}, {**self.CLONE, "description": "Kind."})):
            with self.subTest(alice=alice):
                cards = {"Alice": alice, "AL": al}
                self.assertEqual({"Alice": expected}, self.join(cards, remaining_speakers={"Alice", "Álice"}))

    def test_an_active_spelling_can_confirm_an_alternate_source_key(self):
        cards = {"ALICE": self.CLONE, "alice": self.SERENA, "AL": self.CLONE}
        saved = self.join(cards, remaining_speakers={"ALICE", "Alice"})
        self.assertEqual({"ALICE": self.CLONE, "alice": self.SERENA, "Alice": self.CLONE}, saved)

    def test_an_indirect_or_scheduled_link_follows_the_join_on_every_line(self):
        from tts import get_chunk_render_voice_selection
        cards = {"Al": self.RYAN, "Old": {"alias_of": "Al"}, "Alice": self.SERENA, "ALICE": self.CLONE}
        for link in ({"alias_of": "Old"}, {**self.RYAN, "versions": {"part": {"alias_of": "Al"}},
                                           "version_timeline": [{"from_index": 0, "version_id": "part"}]}):
            with self.subTest(link=link):
                saved = self.join({**cards, "BOB": link}, {"Al": "Alice", "Bob": "alice"},
                                  original_speakers={"Al", "Bob"}, remaining_speakers={"Alice", "alice"})
                key, voices, _ = get_chunk_render_voice_selection(saved, "alice", {}, 0)
                self.assertEqual(self.SERENA, voices[key])
                self.assertEqual(self.CLONE, saved["ALICE"])

        # The first link follows the join, but the later one still needs
        # its separate recording. It cannot vouch for the new spelling.
        link = {"alias_of": "Al", "versions": {"part": {"alias_of": "ALICE"}},
                "version_timeline": [{"from_index": 2, "version_id": "part"}]}
        saved = self.join({**cards, "BOB": link}, {"Al": "Alice", "Bob": "alice"},
                          original_speakers={"Al", "Bob"}, remaining_speakers={"Alice", "alice"})
        self.assertNotIn("alice", saved)
        for line, expected in ((0, self.SERENA), (2, self.CLONE)):
            key, voices, _ = get_chunk_render_voice_selection(saved, "BOB", {}, line)
            self.assertEqual(expected, voices[key])

    def test_two_links_into_one_join_can_already_share_the_same_voice(self):
        from tts import get_chunk_render_voice_selection
        cards = {"AL": {"alias_of": "Snow"}, "bob": {"alias_of": "AL"}, "Snow": self.RYAN, "BOB": self.SERENA}
        saved = self.join(cards, {"Al": "Bob", "Snow": "bob"}, original_speakers={"Al", "Snow", "bob"},
                          remaining_speakers={"Bob", "bob"})
        for speaker in ("Bob", "bob"):
            key, voices, _ = get_chunk_render_voice_selection(saved, speaker, {}, 0)
            self.assertEqual(self.RYAN, voices[key])
        self.assertEqual(self.SERENA, saved["BOB"])

    def test_a_dead_link_cannot_silence_a_default_on_another_joined_name(self):
        for spelling in ("Al", "AL"):
            cards = {spelling: {"alias_of": "Missing"}, "Bob": self.UNSET}
            for order in (("Al", "Bob"), ("Bob", "Al")):
                with self.subTest(spelling=spelling, order=order):
                    saved = self.join(cards, dict.fromkeys(order, "Robert"), remaining_speakers={"Robert"})
                    self.assertEqual(self.UNSET, saved["Robert"])

    def test_a_link_that_a_group_still_uses_cannot_move_to_an_unfinished_voice(self):
        cards = {"Al": {"type": "lora", "adapter_path": ""}, "Ál": {"alias_of": "CAROL"},
                 "CAROL": {**self.UNSET, "versions": {"late": {"type": "lora", "adapter_path": ""}},
                           "version_timeline": [{"from_index": 3, "version_id": "late"}]},
                 "Choir": {"type": "ensemble", "members": ["CAROL", "Ál"]}}
        saved = self.join(cards, {"CAROL": "AL"}, original_speakers=set(cards),
                          remaining_speakers={"Al", "AL", "Ál", "Choir"})
        self.assertEqual(cards["Ál"], saved["Ál"])
        self.assertEqual(cards["CAROL"], saved["CAROL"])
        self.assertEqual(cards["Choir"], saved["Choir"])

    def test_a_spelling_in_another_group_cannot_follow_a_join_to_a_group(self):
        cards = {"BOB": self.RYAN, "AL": {"alias_of": "BOB"}, "Zed": self.SERENA, "Fox": self.CLONE,
                 "Ál": {"type": "ensemble", "members": ["Zed", "Fox"]},
                 "Choir": {"type": "ensemble", "members": ["AL", "Zed"]}}
        saved = self.join(cards, {"BOB": "Ál"}, remaining_speakers={"Choir", "AL", "Ál"})
        self.assertEqual(cards, saved)

    def test_a_saved_card_keeps_a_link_when_the_new_target_would_loop(self):
        cards = {"BOB": self.RYAN, "AL": {"alias_of": "BOB", "versions": {"other": self.CLONE}},
                 "Ál": {**self.RYAN, "versions": {"late": {"alias_of": "AL"}},
                        "version_timeline": [{"from_index": 2, "version_id": "late"}]},
                 "Mara": {**self.CLONE, "versions": {"old": {"alias_of": "BOB"}}}}
        self.assertEqual(cards, self.join(cards, {"BOB": "Ál"}, remaining_speakers={"AL", "Ál"}))

    def test_a_broken_group_under_another_spelling_cannot_silence_a_join(self):
        group = {"type": "ensemble", "members": ["Gone", "Zed"]}
        cards = {"Al": self.SERENA, "Mr. Snow": group, "Zed": self.RYAN}
        saved = self.join(cards, {"Al": "MR SNOW"}, original_speakers={"Al", "Mr Snow", "Zed"},
                          remaining_speakers={"MR SNOW", "Mr Snow", "Zed"})
        self.assertEqual(self.SERENA, saved["MR SNOW"])
        self.assertEqual(self.SERENA, saved["Mr Snow"])
        self.assertEqual(group, saved["Mr. Snow"])

        # A working alternate take can still be selected on a broken card.
        versioned = {"alias_of": "Gone", "versions": {"solo": {"alias_of": "Zed"}}}
        saved = self.join({**cards, "Mr. Snow": versioned}, {"Al": "MR SNOW"},
                          original_speakers={"Al", "Mr Snow", "Zed"}, remaining_speakers={"MR SNOW", "Mr Snow", "Zed"})
        self.assertEqual(self.SERENA, saved["MR SNOW"])
        self.assertEqual(versioned, saved["Mr Snow"])

    def test_a_surviving_spelling_without_a_voice_shares_the_new_card(self):
        # Neither alice nor Álice had a card. ALICE moves to Bob while Al joins Álice.
        cards = {"Alice": self.RYAN, "ALICE": self.CLONE, "Al": self.SERENA}
        saved = self.join(cards, {"ALICE": "Bob", "Al": "Álice"},
                          original_speakers={"ALICE", "Al", "alice"}, remaining_speakers={"Bob", "Álice", "alice"})
        self.assertEqual({"Alice": self.RYAN, "Bob": self.CLONE, "alice": self.SERENA, "Álice": self.SERENA}, saved)

    def test_an_unrelated_link_survives_a_join_with_two_unused_cards(self):
        cards = {"Alice": self.RYAN, "ALICE": self.CLONE, "AL": self.SERENA, "Bob": {"alias_of": "AL"}}
        saved = self.join({**cards, "Ally": self.RYAN}, {"Ally": "Álice", "Al": "Álice"},
                          original_speakers={"Ally", "Al", "Bob"}, remaining_speakers={"Álice", "Bob"})
        self.assertEqual({**cards, "Álice": self.RYAN}, saved)

    def test_links_that_never_play_together_do_not_form_a_loop(self):
        # Bob uses Alice only before Al switches to Bob's second voice.
        bob = {"type": "ensemble", "members": ["Alice", "Zed"], "versions": {"solo": self.RYAN},
               "version_timeline": [{"from_index": 2, "version_id": "solo"}]}
        al = {**self.SERENA, "versions": {"later": {"alias_of": "Bob"}},
              "version_timeline": [{"from_index": 3, "version_id": "later"}]}
        cards = {"AL": al, "Alice": self.UNSET, "Bob": bob, "Zed": self.RYAN}
        saved = self.join(cards, original_speakers={"Al", "Bob", "Zed"}, remaining_speakers={"Alice", "Bob", "Zed"})
        self.assertEqual(al, {key: saved["Alice"][key] for key in al})
        # Selecting the same version manually before line 2 would make
        # Alice a member of her own ensemble. It still works on AL.
        selected = {**saved, "AL": get_voice_config_for_version(saved["AL"], "later")}
        key, voices, _ = get_chunk_render_voice_selection(selected, "AL", {}, 0)
        self.assertEqual(["Alice", "Zed"], resolve_flat_ensemble_members(voices, voices[key]))
        # One line of overlap would make Alice a member of her own group.
        early = {**al, "version_timeline": [{"from_index": 1, "version_id": "later"}]}
        overlap = {**cards, "AL": early}
        self.assertEqual(overlap, self.join(overlap, original_speakers={"Al", "Bob", "Zed"},
                                            remaining_speakers={"Alice", "Bob", "Zed"}))

    def test_a_voice_that_nobody_chose_gives_way_to_a_chosen_one(self):
        for label, alice in {"as the page saves it": self.UNSET, "a note": {"description": "Kind."}, "a type": {"type": "custom"},
                             "a seed": {"seed": 9}, "nothing": {}, "null": None}.items():
            for voice in (self.CLONE, self.SERENA, {"alias_of": "Bob"}, {"type": "ensemble", "members": ["Bob"]}):
                with self.subTest(label, voice=voice):  # main: stock Ryan, or a mix of both cards
                    card = self.join({"Alice": alice, "Al": dict(voice), "Bob": dict(self.RYAN)})["Alice"]
                    self.assertEqual({**voice, **(alice if label == "a note" else {})},
                                     {key: value for key, value in card.items() if key in cliff_speaker_dedupe._CARD_VOICE_FIELDS})

    def test_the_voice_that_nobody_chose_is_the_first_one_of_the_page(self):
        page = (build_frontend_js_dir() / 'app-core.js').read_text(encoding="utf-8")
        self.assertEqual(cliff_speaker_dedupe._PAGE_DEFAULT_VOICE, re.search(r'const AVAILABLE_VOICES = \["(\w+)"', page).group(1))

    def test_a_preset_that_was_picked_on_the_page_is_never_replaced(self):
        for voice in ("Ryan", "Serena"):  # the page saves nothing but the name for it
            for al in (self.UNSET, self.CLONE, self.SERENA):
                with self.subTest(voice, al=al):
                    alice = {**self.UNSET, "voice": voice}
                    self.assertEqual(alice, self.join({"Alice": alice, "Al": dict(al)})["Alice"])

    def test_a_kind_of_voice_without_its_recording_does_not_replace_a_working_one(self):
        for al in ({"type": "clone", "ref_audio": "", "ref_text": ""}, {"type": "clone", "ref_audio": "a.wav", "ref_text": ""},
                   {"type": "lora", "adapter_id": "", "adapter_path": ""}, {"type": "design", "description": ""}, {"alias_of": "Bob"}):
            with self.subTest(al):
                card = self.join({"Alice": dict(self.UNSET), "Al": {"seed": "-1", **al}, "Bob": {"type": "clone", "seed": "-1"}})["Alice"]
                self.assertEqual(self.UNSET, {key: card[key] for key in self.UNSET})

    def test_the_first_voice_of_the_page_was_picked_when_the_card_shows_it(self):
        """The page keeps what a clone or an adapter left on the card. Only a cast or a suggestion writes voice_gender."""
        for label, sign in (("it replaced a clone", {"ref_audio": "b.wav", "ref_text": "Hi."}), ("it replaced an adapter", {"adapter_id": "x", "adapter_path": "lora_models/x"}),
                            ("it replaced a group", {"members": ["Bob"]}), ("it came with a cast", {"voice_gender": "unknown"})):
            with self.subTest(label):
                alice = {**self.UNSET, **sign}
                self.assertEqual(alice, self.join({"Alice": alice, "Al": dict(self.SERENA)})["Alice"])

    def test_the_button_for_stable_seeds_chooses_no_voice(self):
        # The stable seed belongs to the saved spelling even if a second speaker shares the card.
        shared = apply_unseeded_voice_seeds({"ÁLICE": dict(self.UNSET), "Al": self.SERENA})
        saved = self.join(shared, remaining_speakers={"Alice", "Alice."})
        self.assertEqual(self.SERENA["voice"], saved["Alice"]["voice"])
        self.assertEqual(shared["ÁLICE"], saved["ÁLICE"])
        cards = apply_unseeded_voice_seeds({"Alice": dict(self.UNSET), "Al": {**self.UNSET, "voice": "Serena"}, "Ally": dict(self.UNSET)})
        self.assertNotIn(cards["Alice"]["seed"], ("-1", cards["Ally"]["seed"]))
        self.assertEqual("Serena", self.join(cards)["Alice"]["voice"])
        self.assertEqual("Aiden", self.join({**cards, "Alice": {**cards["Alice"], "seed": cards["Ally"]["seed"]}})["Alice"]["voice"])
        # The seed belongs to the name on the card, not to the name that it is joined into.
        cards = {"Alice": cards["Alice"], "Ally": cards["Ally"], "Al": cards["Al"]}
        self.assertEqual("Serena", self.join(cards, {"Ally": "Alice", "Al": "Alice"})["Alice"]["voice"])
        self.assertEqual("Aiden", self.join({"Alice": {"description": "Kind."}, "Ally": cards["Ally"]}, {"Ally": "Alice"})["Alice"]["voice"])

    def test_the_review_of_a_loose_script_checks_the_voice_too(self):
        """`review_script.py --remap-voice-config` has a join of its own, apart from the open and the saved book."""
        lines = [{"speaker": "Alice", "text": "Hello.", "instruct": "calm"}, {"speaker": "Al", "text": "Bye.", "instruct": "calm"}]
        design = {"type": "design", "description": "Low.", "seed": 3}
        still_speaks = [{"speaker": "Ál", "text": "Wait.", "instruct": "calm"}]  # with the card of Al
        for mode, speaks, others in (("local", "design", []), ("external", "custom", []), ("local", "design", still_speaks)):
            rows = lines + others
            answer = types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(
                finish_reason="stop", message=types.SimpleNamespace(content=json.dumps(rows)))])
            client = types.SimpleNamespace(close=lambda: None, chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda answer=answer, **_request: answer)))
            with self.subTest(mode, others=others), tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
                script, voices, aliases = (Path(folder, name) for name in ("book.json", "voices.json", "aliases.json"))
                for path, content in ((script, rows), (voices, {"Alice": dict(self.UNSET), "Al": design}), (aliases, {})):
                    path.write_text(json.dumps(content), encoding="utf-8")
                for name, value in {"load_app_config": {"tts": {"mode": mode}}, "get_active_llm_config": {}, "make_run_client": client,
                                    "ensure_ideal_settings": (False, {}, "fixture"), "get_current_status": {"loaded": False},
                                    "wait_for_vram_headroom": True, "ensure_cached_or_benchmarked_concurrency": 1,
                                    "dedupe_speakers": review.DedupeResult({"Al": "Alice"}, 1, [(1, "speaker", "Alice")])}.items():
                    stack.enter_context(unittest.mock.patch.object(review, name, return_value=value))
                stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=folder + "/response.log"))
                stack.enter_context(unittest.mock.patch("sys.argv", ["review", "--input", str(script), "--dedupe-speakers", "--alias-registry", str(aliases),
                                                                     "--remap-voice-config", str(voices)]))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                review.main()
                self.assertEqual({"Alice": speaks, **({"Al": "design"} if others else {})}, {name: card["type"] for name, card in json.loads(voices.read_text(encoding="utf-8")).items()})

    def test_no_part_of_a_voice_that_takes_over_is_unfinished(self):
        empty = {"type": "clone", "ref_audio": "", "ref_text": "", "seed": "-1"}
        point = {"version_timeline": [{"from_index": 0, "version_id": "old"}]}
        for label, al, works in (
                ("a group with an unfinished member", {"type": "ensemble", "members": ["Bob", "Carol"]}, False),
                ("a group", {"type": "ensemble", "members": ["Bob", "Dora"]}, True),
                ("an unfinished voice for a part of the book", {**self.UNSET, **point, "versions": {"old": dict(empty)}}, False),
                ("a voice for a part of the book", {**self.UNSET, **point, "versions": {"old": dict(self.CLONE), "unused": dict(empty)}}, True)):
            with self.subTest(label):
                card = self.join({"Alice": dict(self.UNSET), "Al": al, "Bob": dict(self.SERENA), "Carol": dict(empty), "Dora": dict(self.CLONE)})["Alice"]
                self.assertEqual(works, card != self.UNSET)

    def test_her_own_unfinished_voice_gives_way_but_a_link_does_not(self):
        empty = {**self.UNSET, "type": "clone", "voice": None}
        self.assertEqual("Serena", self.join({"Alice": dict(empty), "Al": dict(self.SERENA)})["Alice"]["voice"])
        for al in (dict(self.UNSET), dict(empty)):  # nobody has a voice that works, so hers stays and generation says what is missing
            self.assertEqual("clone", self.join({"Alice": dict(empty), "Al": al})["Alice"]["type"])
        linked = {**empty, "alias_of": "Bob"}
        self.assertEqual(linked, self.join({"Alice": dict(linked), "Al": dict(self.SERENA), "Bob": dict(self.CLONE)})["Alice"])

    def test_the_renderer_says_which_cards_a_voice_that_takes_over_is_made_of(self):
        """A link, a group and a voice change can stand inside each other, and each line from the first one on counts."""
        empty = {**self.UNSET, "type": "clone", "voice": None, "ref_audio": "", "ref_text": ""}
        late, early = ({"versions": {"v": dict(voice)}, "version_timeline": [{"from_index": line, "version_id": "v"}]} for voice, line in ((empty, 5), (self.CLONE, 0)))
        group = {"type": "ensemble", "members": ["Bob", "Dora"]}
        for label, al, dora, works in (
                ("a link to a voice that changes to an unfinished one", {"alias_of": "Dora"}, {**self.CLONE, **late}, False),
                ("a link to an empty voice that a finished one replaces", {"alias_of": "Dora"}, {**empty, **early}, True),
                ("a group with a member that changes to an unfinished one", group, {**self.CLONE, **late}, False),
                ("a group with an empty member that a finished one replaces", group, {**empty, **early}, True),
                ("an empty voice that a finished one replaces", {**empty, **early}, self.SERENA, True),
                ("an empty voice that a finished one replaces only later", {**empty, **early, "version_timeline": late["version_timeline"]}, self.SERENA, False),
                ("a change to a link to an unfinished voice", {**self.SERENA, **late, "versions": {"v": {"alias_of": "Dora"}}}, empty, False),
                ("a change to a group with an unknown member", {**self.SERENA, **late, "versions": {"v": {"type": "ensemble", "members": ["Zed"]}}}, self.SERENA, False)):
            with self.subTest(label):
                card = self.join({"Alice": dict(self.UNSET), "Al": copy.deepcopy(al), "Bob": dict(self.SERENA), "Dora": copy.deepcopy(dora)})["Alice"]
                self.assertEqual(works, card != self.UNSET)

    def test_her_own_voice_stays_if_a_line_can_use_it(self):
        empty, design = ({**self.UNSET, "type": kind, "voice": None, "description": ""} for kind in ("clone", "design"))
        change = {"versions": {"v": dict(self.CLONE)}, "version_timeline": [{"from_index": 5, "version_id": "v"}]}
        for label, own, mode, stays in (
                ("the local model speaks a design voice without a description", design, "local", True), ("an external server does not", design, "external", False),
                ("a finished voice from line 5 on", {**empty, **change}, "local", True), ("a link from line 5 on", {**empty, **change, "versions": {"v": {"alias_of": "Bob"}}}, "local", True),
                ("nothing finished", {**empty, **change, "versions": {"v": dict(empty)}}, "local", False),
                ("a group without members", {**empty, "type": "ensemble", "members": []}, "local", False),
                ("a finished clone under an unfinished change", {**self.CLONE, "versions": {"v": {**empty, "ref_audio": ""}}, "version_timeline": [{"from_index": 0, "version_id": "v"}]}, "local", True),
                ("an unfinished clone from the first line on", {**design, "versions": {"v": dict(empty)}, "version_timeline": [{"from_index": 0, "version_id": "v"}]}, "local", False),
                ("a damaged voice change", {**design, "version_timeline": [{"from_index": "x", "version_id": "v"}]}, "local", True)):
            with self.subTest(label):
                card = self.join({"Alice": copy.deepcopy(own), "Al": dict(self.SERENA), "Bob": dict(self.SERENA)},
                                 is_usable=partial(review._is_voice_usable, config={"tts": {"mode": mode}}))["Alice"]
                self.assertEqual(own if stays else "Serena", card if stays else card["voice"])

    def test_a_busy_adapter_list_costs_one_wait_and_a_renamed_adapter_keeps_its_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("a", "b"):
                self.save_adapter(Path(folder, name))
            Path(folder, "manifest.json").write_text(json.dumps([{"id": "a", "previous_ids": ["before"]}, {"id": "b"}]), encoding="utf-8")
            for path, usable in (("before/ref_sample.wav", True), ("a/ref_sample.wav", True), ("a", False), ("before/gone.wav", False)):
                with self.subTest(path):
                    self.assertEqual(usable, review._is_voice_usable({**self.CLONE, "ref_audio": str(Path(folder, path))}, {}))
            self.assertTrue(review._is_voice_usable({"type": "lora", "adapter_path": str(Path(folder, "before"))}, {}))
            loose = Path(folder, "loose.wav")
            loose.write_bytes(b"RIFF")
            for path, usable in ((str(loose), True), (str(loose) + os.sep, False)):  # the engine cannot open the second one
                self.assertEqual(usable, review._is_voice_usable({**self.CLONE, "ref_audio": path}, {}))
            with unittest.mock.patch.dict("os.environ", ALEXANDRIA_DATA_DIR=folder):  # the form in which the app saves a path
                for path, usable in (("a/ref_sample.wav", True), ("a/gone.wav", False)):
                    self.assertEqual(usable, review._is_voice_usable({**self.CLONE, "ref_audio": path}, {}))
            busy = set()
            with unittest.mock.patch("voice_manifest.get_resolved_adapter_path", side_effect=TimeoutError) as wait:
                for name in ("a", "b"):
                    self.assertTrue(review._is_voice_usable({"type": "lora", "adapter_path": str(Path(folder, name))}, {}, busy))
            self.assertEqual(({os.path.normcase(os.path.realpath(folder))}, 1), (busy, wait.call_count))
            busy = set()
            with unittest.mock.patch("voice_manifest.ensure_adapter_asset_file_info", side_effect=TimeoutError) as wait:
                for name in ("old_a", "old_b"):
                    self.assertIsNone(review._is_voice_usable({**self.CLONE, "ref_audio": str(Path(folder, name, "ref_sample.wav"))}, {}, busy))
            self.assertEqual(({os.path.normcase(os.path.realpath(folder))}, 1), (busy, wait.call_count))

    def test_a_busy_join_checks_each_recording_before_saving_the_winner(self):
        import adapter_checkpoint_transaction as checkpoint
        from utils import file_lock

        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder).resolve() / "lora_models"
            self.save_adapter(models / "one")
            self.save_adapter(models / "two")
            manifest = models / "manifest.json"
            manifest.write_text('[{"id":"one"},{"id":"two"}]', encoding="utf-8")
            first = models / "one/ref.bin"
            alternate = models / "two/ref_sample.wav"
            config = Path(folder, "voices.json")
            cards = {"Alice": self.UNSET, "Al": {**self.CLONE, "ref_audio": str(first)},
                     "Allie": {**self.CLONE, "ref_audio": str(alternate)}}
            quick_check = partial(checkpoint.ensure_adapter_checkpoint, timeout=0)
            with file_lock(str(manifest)), unittest.mock.patch("voice_manifest.MAX_VOICE_ASSET_BYTES", 4), \
                    unittest.mock.patch.object(checkpoint, "ensure_adapter_checkpoint", side_effect=quick_check) as wait:
                for data in (b"", b"large", b"RIFF"):
                    for cached in (False, True):
                        with self.subTest(size=len(data), cached=cached):
                            first.write_bytes(data)
                            config.write_text(json.dumps(cards), encoding="utf-8")
                            wait.reset_mock()
                            is_usable = partial(review._is_voice_usable, config={}, busy_folders=set())
                            if cached:
                                self.assertTrue(is_usable(cards["Allie"]))
                            review._remap_voice_config(str(config), {"Al": "Alice", "Allie": "Alice"}, is_usable=is_usable)
                            saved = json.loads(config.read_text(encoding="utf-8"))
                            self.assertEqual(str(first if data == b"RIFF" else alternate), saved["Alice"].get("ref_audio"))
                            self.assertEqual(1, wait.call_count)

    def test_a_busy_join_prefers_a_verified_voice_to_a_missing_recording(self):
        import adapter_checkpoint_transaction as checkpoint
        from utils import file_lock

        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder).resolve() / "lora_models"
            self.save_adapter(models / "current")
            nested = models / "current/refs"
            nested.mkdir()
            (nested / "empty.wav").touch()
            (nested / "good.wav").write_bytes(b"RIFF")
            working = Path(folder, "working.wav")
            working.write_bytes(b"RIFF")
            manifest = models / "manifest.json"
            manifest.write_text('[{"id":"current","previous_ids":["old"]}]', encoding="utf-8")
            config = Path(folder, "voices.json")
            check = partial(checkpoint.ensure_adapter_checkpoint, timeout=0)
            names = {"Al": "Alice", "Allie": "Alice"}
            with file_lock(str(manifest)), unittest.mock.patch.object(checkpoint, "ensure_adapter_checkpoint", side_effect=check):
                old_good = str(models / "old/refs/good.wav")
                for path in (nested / "gone.wav", models / "deleted/refs/gone.wav", models / "old/refs/empty.wav", old_good):
                    for cached in (False, True):
                        with self.subTest(path=path, cached=cached):
                            is_usable = partial(review._is_voice_usable, config={}, busy_folders=set())
                            if cached:
                                self.assertTrue(is_usable({**self.CLONE, "ref_audio": str(nested / "good.wav")}))
                            cards = {"Alice": self.UNSET, "Al": {**self.CLONE, "ref_audio": str(path)},
                                     "Allie": {**self.CLONE, "ref_audio": str(working)}}
                            config.write_text(json.dumps(cards), encoding="utf-8")
                            review._remap_voice_config(str(config), names, is_usable=is_usable)
                            self.assertEqual(str(working), json.loads(config.read_text(encoding="utf-8"))["Alice"].get("ref_audio"))
                kept = self.join({"Alice": self.UNSET, "Al": {**self.CLONE, "ref_audio": old_good}},
                                 is_usable=partial(review._is_voice_usable, config={}, busy_folders=set()))
                self.assertEqual(old_good, kept["Alice"].get("ref_audio"))
            self.assertTrue(review._is_voice_usable(kept["Alice"], {}))

    def test_a_busy_join_does_not_take_a_lora_voice_without_its_files(self):
        import adapter_checkpoint_transaction as checkpoint
        import voice_manifest
        from utils import file_lock

        def get_lora(name):
            return {"type": "lora", "adapter_id": name, "adapter_path": str(models / name)}

        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder).resolve() / "lora_models"
            self.save_adapter(models / "now")
            self.save_adapter(models / "empty")
            (models / "empty/ref_sample.wav").write_bytes(b"")
            (models / "half").mkdir()
            (models / "half" / GENERATION_FILES[0]).write_bytes(b"RIFF")
            manifest = models / "manifest.json"
            manifest.write_text('[{"id":"now","previous_ids":["old"]}]', encoding="utf-8")
            working = Path(folder, "working.wav")
            working.write_bytes(b"RIFF")
            recording = {**self.CLONE, "ref_audio": str(working)}
            renamed = {**self.CLONE, "ref_audio": str(models / "old/ref_sample.wav")}
            check = partial(checkpoint.ensure_adapter_checkpoint, timeout=0)
            names = {"Al": "Alice", "Allie": "Alice"}
            with file_lock(str(manifest)), unittest.mock.patch.object(checkpoint, "ensure_adapter_checkpoint", side_effect=check), \
                    unittest.mock.patch.object(voice_manifest, "get_resolved_adapter_path", side_effect=TimeoutError):
                for name, usable in (("now", True), ("half", False), ("empty", False), ("gone", None), ("old", None)):
                    for cached in (False, True):
                        with self.subTest(name, cached=cached):
                            busy = {os.path.normcase(str(models))} if cached else set()
                            is_usable = partial(review._is_voice_usable, config={}, busy_folders=busy)
                            lora = get_lora(name)
                            self.assertIs(is_usable(lora), usable)
                            won = self.join({"Alice": self.UNSET, "Al": lora, "Allie": recording}, names, is_usable=is_usable)["Alice"]
                            self.assertEqual("lora" if usable else "clone", won["type"])
                            won = self.join({"Alice": self.UNSET, "Al": renamed, "Allie": lora}, names, is_usable=is_usable)["Alice"]
                            self.assertEqual("lora" if usable else "clone", won["type"])
                            won = self.join({"Alice": self.UNSET, "Al": lora, "Allie": renamed}, names, is_usable=is_usable)["Alice"]
                            self.assertEqual("lora" if usable else "clone", won["type"])
                            if usable is None:
                                self.assertEqual(lora["adapter_path"], self.join(
                                    {"Alice": self.UNSET, "Al": lora}, is_usable=is_usable)["Alice"]["adapter_path"])

    def test_an_empty_folder_under_an_old_name_does_not_cost_the_only_recording(self):
        import adapter_checkpoint_transaction as checkpoint
        from utils import file_lock
        from voice_manifest import get_adapter_asset_snapshot

        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder).resolve() / "lora_models"
            self.save_adapter(models / "now")
            (models / "old").mkdir()
            manifest = models / "manifest.json"
            manifest.write_text('[{"id":"now","previous_ids":["old"]}]', encoding="utf-8")
            old = {**self.CLONE, "ref_audio": str(models / "old/ref_sample.wav")}
            check = partial(checkpoint.ensure_adapter_checkpoint, timeout=0)
            with file_lock(str(manifest)), unittest.mock.patch.object(checkpoint, "ensure_adapter_checkpoint", side_effect=check):
                usable = partial(review._is_voice_usable, config={}, busy_folders=set())
                self.assertIsNone(usable(old))
                saved = self.join({"Alice": self.UNSET, "Al": old}, is_usable=usable)["Alice"]
                self.assertEqual(old["ref_audio"], saved["ref_audio"])
                self.assertEqual("Serena", self.join({"Alice": self.UNSET, "Al": old, "Allie": self.SERENA},
                                 {"Al": "Alice", "Allie": "Alice"}, is_usable=usable)["Alice"]["voice"])
            self.assertEqual(b"RIFF", get_adapter_asset_snapshot(saved["ref_audio"], recording=True)[1])

    def test_a_busy_family_does_not_prevent_alias_lookup_in_another_family(self):
        import adapter_checkpoint_transaction as checkpoint
        from utils import file_lock

        with tempfile.TemporaryDirectory() as folder:
            first, second = (Path(folder).resolve() / name for name in ("first", "second"))
            for family in (first, second):
                self.save_adapter(family / "now")
                (family / "manifest.json").write_text('[{"id":"now","previous_ids":["old"]}]', encoding="utf-8")
            old = {**self.CLONE, "ref_audio": str(first / "old/ref_sample.wav")}
            other = {**self.CLONE, "ref_audio": str(second / "old/ref_sample.wav")}
            check = partial(checkpoint.ensure_adapter_checkpoint, timeout=0)
            with file_lock(str(first / "manifest.json")), unittest.mock.patch.object(
                    checkpoint, "ensure_adapter_checkpoint", side_effect=check) as checked:
                usable = partial(review._is_voice_usable, config={}, busy_folders=set())
                won = self.join({"Alice": self.UNSET, "Al": old, "Allie": other},
                                {"Al": "Alice", "Allie": "Alice"}, is_usable=usable)["Alice"]
                self.assertEqual(other["ref_audio"], won["ref_audio"])
                self.assertEqual([first, second], [call.args[0].parent for call in checked.call_args_list])

    def test_a_join_keeps_the_first_unresolved_voice_only_if_every_member_can_still_speak(self):
        def usability(card):
            return {"old.wav": None, "other.wav": None, "empty.wav": False}.get(card.get("ref_audio"), True)

        names = {"Al": "Alice", "Allie": "Alice"}
        group = {"type": "ensemble", "members": ["Bob", "Carol"]}
        cards = {"Alice": {"voice": "Aiden", "seed": -1}, "Al": group, "Bob": {**self.CLONE, "ref_audio": "old.wav"},
                 "Carol": self.RYAN, "Allie": {**self.CLONE, "ref_audio": "other.wav"}}
        self.assertEqual(group, self.join(cards, names, is_usable=usability)["Alice"])
        self.assertEqual(self.SERENA, self.join({**cards, "Allie": self.SERENA}, names, is_usable=usability)["Alice"])
        invalid = {**cards, "Carol": {**self.CLONE, "ref_audio": "empty.wav"}}
        self.assertEqual(cards["Allie"], self.join(invalid, names, is_usable=usability)["Alice"])

    def test_a_missing_recording_does_not_take_over_while_the_adapter_list_is_busy(self):
        """A missing file in a populated adapter folder does not stand for a renamed recording."""
        import adapter_checkpoint_transaction as checkpoint
        from adapter_publication import NAMING_PUBLICATION_JOURNAL
        from utils import file_lock

        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder).resolve() / "lora_models"
            self.save_adapter(models / "now")
            (models / "now/takes").mkdir()
            manifest = models / "manifest.json"
            manifest.write_text('[{"id":"now","previous_ids":["old"]}]', encoding="utf-8")
            good = Path(folder, "good.wav")
            for recording in (good, models / "loose.wav"):
                recording.write_bytes(b"RIFF")
            quick_check = partial(checkpoint.ensure_adapter_checkpoint, timeout=0)
            (models / NAMING_PUBLICATION_JOURNAL).write_text("{}", encoding="utf-8")
            for name, expected in (("now/gone.wav", False), ("now/takes/gone.wav", False), ("now/lost/gone.wav", False),
                                   ("gone.wav", False), ("loose.wav", True), ("old/ref_sample.wav", None),
                                   ("old/takes/ref.wav", None)):
                for busy in (set(), {os.path.normcase(str(models))}):
                    with self.subTest(name, cached=bool(busy)), file_lock(str(manifest)), \
                            unittest.mock.patch.object(checkpoint, "ensure_adapter_checkpoint", side_effect=quick_check):
                        cards = {"Alice": self.UNSET, "Al": {**self.CLONE, "ref_audio": str(models / name)},
                                 "Allie": {**self.CLONE, "ref_audio": str(good)}}
                        is_usable = partial(review._is_voice_usable, config={}, busy_folders=busy)
                        joined = self.join(cards, {"Al": "Alice", "Allie": "Alice"}, is_usable=is_usable)
                        self.assertEqual(str(models / name if expected else good), joined["Alice"].get("ref_audio"))
                        self.assertIs(is_usable(cards["Al"]), expected)

    def test_a_list_in_another_folder_does_not_claim_a_recording_in_a_subfolder(self):
        from voice_manifest import get_adapter_asset_family
        with tempfile.TemporaryDirectory() as folder:
            library = Path(folder).resolve() / "library"
            self.save_adapter(library / "now/takes")
            (library / "manifest.json").write_text("[{", encoding="utf-8")
            self.assertIsNone(get_adapter_asset_family(str(library / "now/takes/ref_sample.wav")))
            self.assertTrue(review._is_voice_usable({**self.CLONE, "ref_audio": str(library / "now/takes/ref_sample.wav")}, {}))

    def test_a_network_share_that_does_not_answer_keeps_the_voice(self):
        card = {**self.CLONE, "ref_audio": str(Path("share", "ref.wav").resolve())}
        for error, kept in ((errno.ETIMEDOUT, None), (errno.EIO, False)):
            with self.subTest(error), unittest.mock.patch("voice_manifest.get_bounded_asset_file_info",
                                                        side_effect=OSError(error, os.strerror(error))):
                self.assertIs(review._is_voice_usable(card, {}), kept)

        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder).resolve() / "lora_models"
            self.save_adapter(models / "now")
            (models / "manifest.json").write_text('[{"id":"now","previous_ids":["old"]}]', encoding="utf-8")
            old = {**self.CLONE, "ref_audio": str(models / "old/ref_sample.wav")}
            busy = set()
            with unittest.mock.patch("voice_manifest.get_bounded_asset_file_info",
                                     side_effect=OSError(errno.ETIMEDOUT, os.strerror(errno.ETIMEDOUT))) as lookup:
                self.assertIsNone(review._is_voice_usable(old, {}, busy))
                self.assertEqual(1, lookup.call_count)
            self.assertFalse(busy)
            self.assertTrue(review._is_voice_usable(old, {}, busy))

    def test_a_share_that_answers_nothing_does_not_stop_the_join(self):
        """Path.is_file raises for a timeout before Python 3.14, so even the search for an adapter list fails."""
        with tempfile.TemporaryDirectory() as folder:
            share, config = Path(folder).resolve() / "share", Path(folder, "voices.json")
            card = {**self.CLONE, "ref_audio": str(share / "voices/al.wav")}
            config.write_text(json.dumps({"Alice": self.UNSET, "Al": card}), encoding="utf-8")
            is_file = Path.is_file

            def ask(path, **options):
                if share in path.parents:
                    raise TimeoutError(errno.ETIMEDOUT, os.strerror(errno.ETIMEDOUT))
                return is_file(path, **options)

            for busy in (set(), {"another adapter list"}):
                with self.subTest(busy=busy), unittest.mock.patch.object(Path, "is_file", ask), \
                        unittest.mock.patch("voice_manifest.get_bounded_asset_file_info", side_effect=TimeoutError):
                    self.assertIsNone(review._is_voice_usable(card, {}, busy))
            with unittest.mock.patch.object(Path, "is_file", ask), \
                    unittest.mock.patch("voice_manifest.get_bounded_asset_file_info", side_effect=TimeoutError):
                review._remap_voice_config(str(config), {"Al": "Alice"}, strict=True,
                                           is_usable=partial(review._is_voice_usable, config={}, busy_folders=set()))
            self.assertEqual({"Alice": card["ref_audio"]},
                             {name: saved.get("ref_audio") for name, saved in json.loads(config.read_text(encoding="utf-8")).items()})

    def test_manifest_discovery_timeout_does_not_abort_a_join(self):
        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder).resolve() / "lora_models"
            self.save_adapter(models / "current")
            manifest = models / "manifest.json"
            manifest.write_text('[{"id":"current"}]', encoding="utf-8")
            recording = models / "current/ref_sample.wav"
            config = Path(folder, "voices.json")
            cards = {"Alice": self.UNSET, "Al": {**self.CLONE, "ref_audio": str(recording)}}
            config.write_text(json.dumps(cards), encoding="utf-8")
            path_stat = Path.stat
            os_stat = os.stat

            def check_manifest(path, *args, **kwargs):
                if path == manifest:
                    raise OSError(errno.ETIMEDOUT, os.strerror(errno.ETIMEDOUT))
                return path_stat(path, *args, **kwargs)

            def check_recording(path, *args, **kwargs):
                if isinstance(path, (str, Path)) and Path(path) == recording:
                    raise OSError(errno.ETIMEDOUT, os.strerror(errno.ETIMEDOUT))
                return os_stat(path, *args, **kwargs)

            with unittest.mock.patch.object(Path, "stat", check_manifest), \
                    unittest.mock.patch("os.stat", side_effect=check_recording):
                review._remap_voice_config(str(config), {"Al": "Alice"}, strict=True,
                                           is_usable=partial(review._is_voice_usable, config={}))

            saved = json.loads(config.read_text(encoding="utf-8"))
            self.assertEqual({"Alice"}, saved.keys())
            self.assertEqual(str(recording), saved["Alice"].get("ref_audio"))

    def test_a_busy_join_prefers_a_working_recording_to_a_share_timeout(self):
        import adapter_checkpoint_transaction as checkpoint
        from utils import file_lock

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            models = root / "lora_models"
            self.save_adapter(models / "current")
            (models / "current/booth").mkdir()
            (models / "current/booth/take.wav").touch()
            manifest = models / "manifest.json"
            manifest.write_text('[{"id":"current","previous_ids":["former"]}]', encoding="utf-8")
            historical = models / "former/booth/take.wav"
            good = root / "good.wav"
            good.write_bytes(b"RIFF")
            cards = {"Alice": self.UNSET, "Al": {**self.CLONE, "ref_audio": str(historical)},
                     "Allie": {**self.CLONE, "ref_audio": str(good)}}
            check = partial(checkpoint.ensure_adapter_checkpoint, timeout=0)
            path_lstat = Path.lstat

            def check_old_folder(path):
                if path == models / "former":
                    raise OSError(errno.ETIMEDOUT, os.strerror(errno.ETIMEDOUT))
                return path_lstat(path)

            with file_lock(str(manifest)), unittest.mock.patch.object(Path, "lstat", check_old_folder), \
                    unittest.mock.patch.object(checkpoint, "ensure_adapter_checkpoint", side_effect=check):
                for busy in (set(), {os.path.normcase(str(models))}):
                    with self.subTest(cached=bool(busy)):
                        usable = partial(review._is_voice_usable, config={}, busy_folders=busy)
                        joined = self.join(cards, {"Al": "Alice", "Allie": "Alice"}, is_usable=usable)
                        self.assertEqual(str(good), joined["Alice"].get("ref_audio"))
                        single = self.join({name: cards[name] for name in ("Alice", "Al")}, is_usable=usable)
                        self.assertEqual(str(historical), single["Alice"].get("ref_audio"))

    def test_nested_recordings_wait_only_once_for_the_same_adapter_list(self):
        import adapter_checkpoint_transaction as checkpoint
        from delivery_clips import get_voice_asset_sha256
        from utils import file_lock
        from voice_manifest import ADAPTER_ID_ALIASES_FILE, get_adapter_asset_snapshot

        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder).resolve() / "lora_models"
            self.save_adapter(models / "now")
            manifest = models / "manifest.json"
            manifest.write_text('[{"id":"now"}]', encoding="utf-8")
            alias_list = models / ADAPTER_ID_ALIASES_FILE
            nested = models / "now/sub/ref_sample.wav"
            nested.parent.mkdir()
            nested.write_bytes(b"RIFF")
            empty = models / "now/sub/empty.wav"
            empty.touch()
            alternate = Path(folder, "alternate.wav")
            alternate.write_bytes(b"RIFF")
            quick_check = partial(checkpoint.ensure_adapter_checkpoint, timeout=0)
            for aliases in (False, True):
                with self.subTest(aliases=aliases):
                    if aliases:
                        alias_list.write_text('{"version":1,"aliases":{"old":"now"}}', encoding="utf-8")
                    busy = set()
                    is_usable = partial(review._is_voice_usable, config={}, busy_folders=busy)
                    with file_lock(str(manifest)), unittest.mock.patch.object(
                            checkpoint, "ensure_adapter_checkpoint", side_effect=quick_check) as wait:
                        self.assertTrue(is_usable({**self.CLONE, "ref_audio": str(nested)}))
                        if aliases:
                            self.assertIsNone(is_usable({**self.CLONE, "ref_audio": str(models / "old/sub/ref_sample.wav")}))
                        self.assertFalse(is_usable({**self.CLONE, "ref_audio": str(models.parent / "missing.wav")}))
                        cards = {"Alice": self.UNSET, "Al": {**self.CLONE, "ref_audio": str(empty)},
                                 "Allie": {**self.CLONE, "ref_audio": str(alternate)}}
                        joined = self.join(cards, {"Al": "Alice", "Allie": "Alice"}, is_usable=is_usable)
                        self.assertEqual(str(alternate), joined["Alice"]["ref_audio"])
                        self.assertEqual(({os.path.normcase(str(models))}, 1), (busy, wait.call_count))
                        for read in (get_adapter_asset_snapshot, get_voice_asset_sha256):
                            with self.assertRaises(TimeoutError):
                                read(str(nested))

            alias_list.unlink()
            manifest.write_text("[{", encoding="utf-8")
            self.assertTrue(review._is_voice_usable({**self.CLONE, "ref_audio": str(nested)}, {}))
            for read in (get_adapter_asset_snapshot, get_voice_asset_sha256):
                with self.assertRaises(ValueError):
                    read(str(nested))

    def test_a_voice_whose_files_are_only_half_there_does_not_take_over(self):
        """Generation refuses an adapter without one of its files and a recording without a byte."""
        with tempfile.TemporaryDirectory() as folder:
            adapter, wav = Path(folder, "lora_models", "a"), Path(folder, "a.wav")
            self.save_adapter(adapter)
            wav.write_bytes(b"")
            Path(adapter, "training_meta.json").unlink()
            for voice in ({**self.CLONE, "ref_audio": str(wav)}, {"type": "lora", "adapter_id": "a", "adapter_path": str(adapter), "seed": 1}):
                with self.subTest(voice["type"]):
                    self.assertEqual(self.UNSET, self.join({"Alice": dict(self.UNSET), "Al": voice}, is_usable=partial(review._is_voice_usable, config={}))["Alice"])

    def test_an_oversized_reference_does_not_displace_a_usable_joined_voice(self):
        with tempfile.TemporaryDirectory() as folder:
            small = Path(folder, "small.wav")
            small.write_bytes(b"fit")
            is_usable = partial(review._is_voice_usable, config={})
            for suffix in (".wav", ".bin"):
                with self.subTest(suffix=suffix), unittest.mock.patch("voice_manifest.MAX_VOICE_ASSET_BYTES", 3):
                    large = Path(folder, "large" + suffix)
                    large.write_bytes(b"over")
                    cards = {"Alice": dict(self.UNSET),
                             "Al": {**self.CLONE, "ref_audio": str(large)},
                             "Allie": {**self.CLONE, "ref_audio": str(small)}}
                    remapped = self.join(cards, {"Al": "Alice", "Allie": "Alice"}, is_usable=is_usable)
                    self.assertEqual(str(small), remapped["Alice"]["ref_audio"])

    def test_join_checks_the_resolved_recording_under_the_family_lock_without_reading_audio(self):
        from utils import file_lock
        import voice_manifest

        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder).resolve()
            manifest = models / "manifest.json"
            manifest.write_text(json.dumps([{"id": "now", "previous_ids": ["old"]}]), encoding="utf-8")
            (models / "now").mkdir()
            (models / "now/ref.wav").write_bytes(b"voice")
            inspect_file = voice_manifest.get_bounded_asset_file_info

            def check_lock(path, *, recording):
                self.assertEqual(models / "now/ref.wav", Path(path))
                with self.assertRaises(TimeoutError), file_lock(str(manifest), timeout=0):
                    self.fail("the family lock was released before the file check")
                return inspect_file(path, recording=recording)

            with unittest.mock.patch.object(voice_manifest, "get_bounded_asset_file_info", side_effect=check_lock) as checked, \
                    unittest.mock.patch("os.read", side_effect=AssertionError("read the recording")):
                for name in ("old", "now"):
                    card = {**self.CLONE, "ref_audio": str(models / name / "ref.wav")}
                    self.assertTrue(review._is_voice_usable(card, {}))
            self.assertEqual(2, checked.call_count)

    @skip_unless_symlink
    def test_a_recording_behind_a_linked_folder_of_an_adapter_does_not_take_over(self):
        import adapter_checkpoint_transaction as checkpoint
        from utils import file_lock
        from voice_manifest import ADAPTER_ID_ALIASES_FILE, get_adapter_asset_snapshot
        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder, "lora_models")
            for name in ("now/real", "now/plain", "elsewhere"):
                (models / name).mkdir(parents=True)
                (models / name / "ref.wav").write_bytes(b"RIFF")
            (models / ADAPTER_ID_ALIASES_FILE).write_text(json.dumps({"version": 1, "aliases": {"old": "now"}}), encoding="utf-8")
            (models / "now/inside").symlink_to(models / "now/real", target_is_directory=True)
            (models / "now/outside").symlink_to(models / "elsewhere", target_is_directory=True)
            (models / "linked").symlink_to(models / "now", target_is_directory=True)
            small = Path(folder, "small.wav")
            small.write_bytes(b"RIFF")
            for name, usable in (("now/plain", True), ("old/plain", True), ("now/inside", False), ("old/inside", False),
                                 ("now/outside", False), ("linked/plain", False)):
                recording = models / name / "ref.wav"
                with self.subTest(name):
                    if usable:
                        self.assertEqual(b"RIFF", get_adapter_asset_snapshot(str(recording), recording=True)[1])
                    else:
                        with self.assertRaises(ValueError):
                            get_adapter_asset_snapshot(str(recording), recording=True)
                    cards = {"Alice": dict(self.UNSET), "Al": {**self.CLONE, "ref_audio": str(recording)},
                             "Allie": {**self.CLONE, "ref_audio": str(small)}}
                    joined = self.join(cards, {"Al": "Alice", "Allie": "Alice"}, is_usable=partial(review._is_voice_usable, config={}))
                    self.assertEqual(str(recording if usable else small), joined["Alice"]["ref_audio"])
            # Both spellings use the same family lock.
            linked_family = Path(folder, "linked_family")
            linked_family.symlink_to(models, target_is_directory=True)
            busy = set()
            manifest = models.resolve() / "manifest.json"
            quick_check = partial(checkpoint.ensure_adapter_checkpoint, timeout=0)
            with file_lock(str(manifest)), unittest.mock.patch.object(
                    checkpoint, "ensure_adapter_checkpoint", side_effect=quick_check) as wait:
                for family in (models, linked_family):
                    self.assertTrue(review._is_voice_usable(
                        {**self.CLONE, "ref_audio": str(family / "now/plain/ref.wav")}, {}, busy))
                self.assertFalse(review._is_voice_usable(
                    {**self.CLONE, "ref_audio": str(linked_family / "now/inside/ref.wav")}, {}, busy))
            self.assertEqual(1, wait.call_count)
            # A stale file at the old name must not hide a refusal of the renamed bundle.
            (models / ADAPTER_ID_ALIASES_FILE).write_text('{"version":1,"aliases":{"elsewhere":"linked"}}', encoding="utf-8")
            self.assertFalse(review._is_voice_usable({**self.CLONE, "ref_audio": str(models / "elsewhere/ref.wav")}, {}))
            (models / ADAPTER_ID_ALIASES_FILE).write_text("{", encoding="utf-8")
            (models / "now/link.wav").symlink_to(small)
            self.assertTrue(review._is_voice_usable({**self.CLONE, "ref_audio": str(linked_family / "now/real/ref.wav")}, {}))
            for name in ("now/inside/ref.wav", "now/outside/ref.wav", "linked/plain/ref.wav", "now/link.wav"):
                with self.subTest(damaged_list=name):
                    self.assertFalse(review._is_voice_usable({**self.CLONE, "ref_audio": str(models / name)}, {}))

            # The real folder still identifies the family when only its manifest remains.
            (models / ADAPTER_ID_ALIASES_FILE).unlink()
            manifest.write_text("[{", encoding="utf-8")
            nested = str(linked_family / "now/real/ref.wav")
            self.assertTrue(review._is_voice_usable({**self.CLONE, "ref_audio": nested}, {}))
            with self.assertRaises(ValueError):
                get_adapter_asset_snapshot(nested, recording=True)

            # The link itself can also be the only folder named lora_models.
            models.rename(Path(folder, "library"))
            models.symlink_to(Path(folder, "library"), target_is_directory=True)
            self.assertTrue(review._is_voice_usable({**self.CLONE, "ref_audio": str(models / "now/real/ref.wav")}, {}))
            with self.assertRaises(ValueError):
                get_adapter_asset_snapshot(str(models / "now/real/ref.wav"), recording=True)

    def test_a_damaged_or_waiting_adapter_list_does_not_cost_a_voice_its_recording(self):
        """A join keeps the recording even while publication or a damaged list blocks playback."""
        import adapter_checkpoint_transaction as checkpoint
        from adapter_publication import (CHECKPOINT_SWAP_JOURNAL, CLI_PUBLICATION_JOURNAL, NAMING_PUBLICATION_JOURNAL,
                                         get_adapter_checkpoint_generation_journal)
        from voice_manifest import ADAPTER_ID_ALIASES_FILE, get_adapter_asset_snapshot

        def stop_while_publishing(models):
            """The app stops after it wrote the journal of a new checkpoint for another adapter."""
            class Stopped(BaseException):
                pass
            self.save_adapter(models / "other")
            recover = checkpoint.recover_adapter_checkpoint_locked
            journal = get_adapter_checkpoint_generation_journal(models / "other")
            with unittest.mock.patch.object(checkpoint, "_move", side_effect=Stopped), \
                    unittest.mock.patch.object(checkpoint, "validate_adapter_checkpoint_generation", return_value={}), \
                    unittest.mock.patch.object(checkpoint, "recover_adapter_checkpoint_locked",
                                               side_effect=lambda path: None if journal.exists() else recover(path)), \
                    self.assertRaises(Stopped):
                checkpoint.save_adapter_checkpoint(str(models / "other"), partial(self.save_adapter_files, data=b"NEW!"))
            return journal

        def write(name, text):
            def damage(models):
                (models / name).write_text(text, encoding="utf-8")
                return models / name
            return damage

        rows = json.dumps([{"id": "now"}, {"id": "other"}])
        for label, damage in {
                "another checkpoint": stop_while_publishing, "a rename": write(NAMING_PUBLICATION_JOURNAL, "{}"),
                "a legacy swap": write("now/" + CHECKPOINT_SWAP_JOURNAL, "{}"),
                "a promotion": write(CLI_PUBLICATION_JOURNAL, "{}"), "an alias list": write(ADAPTER_ID_ALIASES_FILE, "{"),
                "a manifest": write("manifest.json", "[{"), "a deep manifest": write("manifest.json", "[" * 200_000),
                "an ID in two rows": write("manifest.json", json.dumps([{"id": "now"}, {"id": "now"}]))}.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as folder:
                models, small = Path(folder).resolve() / "lora_models", Path(folder, "small.wav")
                self.save_adapter(models / "now")
                (models / "manifest.json").write_text(rows, encoding="utf-8")
                small.write_bytes(b"RIFF")
                damaged = damage(models)
                recording = str(models / "now/ref_sample.wav")
                with self.assertRaises((ValueError, RecursionError)):
                    get_adapter_asset_snapshot(recording, recording=True)
                is_usable = partial(review._is_voice_usable, config={})
                config = Path(folder, "voices.json")
                config.write_text(json.dumps({"Alice": self.UNSET, "Al": {**self.CLONE, "ref_audio": recording}}), encoding="utf-8")
                review._remap_voice_config(str(config), {"Al": "Alice"}, is_usable=is_usable)
                saved = json.loads(config.read_text(encoding="utf-8"))["Alice"]
                self.assertEqual(recording, saved.get("ref_audio"))
                (models / "now/empty.wav").touch()
                (models / "now/large.bin").write_bytes(b"large")
                for name in ("now/ref_sample.wav", "gone/ref_sample.wav", "now/empty.wav", "now/large.bin"):
                    path = str(models / name)
                    cards = {"Alice": dict(self.UNSET), "Al": {**self.CLONE, "ref_audio": path},
                             "Allie": {**self.CLONE, "ref_audio": str(small)}}
                    with unittest.mock.patch("voice_manifest.MAX_VOICE_ASSET_BYTES", 4):
                        joined = self.join(cards, {"Al": "Alice", "Allie": "Alice"}, is_usable=is_usable)
                    self.assertEqual(recording if path == recording else str(small), joined["Alice"]["ref_audio"])
                damaged.unlink()
                (models / "manifest.json").write_text(rows, encoding="utf-8")
                self.assertEqual(b"RIFF", get_adapter_asset_snapshot(saved["ref_audio"], recording=True)[1])

    def test_a_join_keeps_an_adapter_voice_while_recovery_waits(self):
        """A crash moves whole folders. Until recovery has run, the files under the saved name decide (#4235)."""
        from adapter_publication import (CLI_PUBLICATION_JOURNAL, NAMING_PUBLICATION_JOURNAL,
                                         get_adapter_checkpoint_generation_journal)
        from voice_manifest import ADAPTER_ID_ALIASES_FILE, get_resolved_adapter_path

        def empty_a_file(models):
            (models / "now" / GENERATION_FILES[0]).write_bytes(b"")

        states = {"complete": (lambda models: None, True), "moved away": (lambda models: (models / "now").rename(models / "held"), None),
                  "damaged": (empty_a_file, False)}
        for journal in ("rename", "promotion", "another checkpoint", "its own checkpoint", "a damaged list"):
            for state, (change, expected) in states.items():
                with self.subTest(journal=journal, state=state), tempfile.TemporaryDirectory() as folder:
                    models = Path(folder).resolve() / "lora_models"
                    self.save_adapter(models / "now")
                    self.save_adapter(models / "other")
                    (models / "manifest.json").write_text('[{"id":"now"},{"id":"other"}]', encoding="utf-8")
                    change(models)
                    waiting = {"rename": models / NAMING_PUBLICATION_JOURNAL, "promotion": models / CLI_PUBLICATION_JOURNAL,
                               "another checkpoint": get_adapter_checkpoint_generation_journal(models / "other"),
                               "its own checkpoint": get_adapter_checkpoint_generation_journal(models / "now"),
                               "a damaged list": models / ADAPTER_ID_ALIASES_FILE}[journal]
                    waiting.write_text("{", encoding="utf-8")
                    path = str(models / "now")
                    with self.assertRaises(ValueError):
                        get_resolved_adapter_path(path)
                    adapter = {"type": "lora", "adapter_id": "now", "adapter_path": path, "seed": 3}
                    is_usable = partial(review._is_voice_usable, config={})
                    if journal == "a damaged list":
                        expected = False  # no recovery is waiting, so the voice stays refused
                    self.assertIs(expected, is_usable(adapter))
                    self.assertIs(expected, is_usable({**adapter, "adapter_path": path + os.sep}))
                    kept = expected is not False
                    self.assertEqual("lora" if kept else "custom",
                                     self.join({"Alice": dict(self.UNSET), "Al": adapter}, is_usable=is_usable)["Alice"]["type"])
                    own = self.join({"Alice": adapter, "Al": dict(self.UNSET)}, is_usable=is_usable)["Alice"]
                    self.assertEqual(path, own.get("adapter_path"))
                    # A voice that is known to work still goes before one whose files are away.
                    joined = self.join({"Alice": dict(self.UNSET), "Al": adapter, "Allie": self.SERENA},
                                       {"Al": "Alice", "Allie": "Alice"}, is_usable=is_usable)["Alice"]
                    self.assertEqual("lora" if expected else "custom", joined["type"])

    def test_a_recovery_that_finishes_during_the_check_does_not_cost_a_voice(self):
        from adapter_publication import NAMING_PUBLICATION_JOURNAL
        import voice_manifest
        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder).resolve() / "lora_models"
            self.save_adapter(models / "now")
            journal = models / NAMING_PUBLICATION_JOURNAL
            journal.write_text("{}", encoding="utf-8")
            resolve = voice_manifest.get_resolved_adapter_path

            def finish_after_the_refusal(path):
                try:
                    return resolve(path)
                finally:
                    journal.unlink(missing_ok=True)
            with unittest.mock.patch.object(voice_manifest, "get_resolved_adapter_path", finish_after_the_refusal):
                self.assertTrue(review._is_voice_usable({"type": "lora", "adapter_path": str(models / "now")}, {}))

    def test_a_waiting_publication_keeps_a_recording_beside_the_adapters(self):
        from adapter_publication import CLI_PUBLICATION_JOURNAL, NAMING_PUBLICATION_JOURNAL
        from voice_manifest import ADAPTER_ID_ALIASES_FILE, get_adapter_asset_snapshot
        for journal in (NAMING_PUBLICATION_JOURNAL, CLI_PUBLICATION_JOURNAL):
            with self.subTest(journal), tempfile.TemporaryDirectory() as folder:
                models = Path(folder).resolve() / "lora_models"
                self.save_adapter(models / "now")
                (models / "manifest.json").write_text('[{"id":"now"}]', encoding="utf-8")
                (models / "loose.wav").write_bytes(b"RIFF")
                (models / "empty.wav").touch()
                (models / journal).write_text("{}", encoding="utf-8")
                for path, kept in ((models / "loose.wav", True), (models / "empty.wav", False)):
                    with self.assertRaises(ValueError):
                        get_adapter_asset_snapshot(str(path), recording=True)
                    self.assertEqual(kept, review._is_voice_usable({**self.CLONE, "ref_audio": str(path)}, {}))
                (models / ADAPTER_ID_ALIASES_FILE).write_text('{"version":1,"aliases":{}}', encoding="utf-8")
                self.assertFalse(review._is_voice_usable({**self.CLONE, "ref_audio": str(models / "loose.wav")}, {}))
                (models / ADAPTER_ID_ALIASES_FILE).unlink()
                (models / journal).unlink()
                self.assertEqual(b"RIFF", get_adapter_asset_snapshot(str(models / "loose.wav"), recording=True)[1])

    def test_an_unreadable_manifest_does_not_hide_a_recording_or_allow_playback(self):
        import voice_manifest
        with tempfile.TemporaryDirectory() as folder:
            self.save_adapter(Path(folder, "now"))
            Path(folder, "manifest.json").write_text("[]", encoding="utf-8")
            path = str(Path(folder, "now/ref_sample.wav"))
            with unittest.mock.patch.object(voice_manifest, "get_voice_manifest", side_effect=PermissionError):
                self.assertTrue(review._is_voice_usable({**self.CLONE, "ref_audio": path}, {}))
                with self.assertRaises(PermissionError):
                    voice_manifest.ensure_adapter_asset_file_info(path, recording=True)
                with self.assertRaises(PermissionError):
                    voice_manifest.get_adapter_asset_snapshot(path, recording=True)

    def test_a_voice_without_its_file_or_its_tts_mode_does_not_take_over(self):
        with tempfile.TemporaryDirectory() as folder:
            wav, adapter = Path(folder, "a.wav"), Path(folder, "lora_models", "a")
            wav.write_bytes(b"RIFF")
            self.save_adapter(adapter)
            clone, lora = {**self.CLONE, "ref_audio": str(wav)}, {"type": "lora", "adapter_id": "a", "adapter_path": str(adapter), "seed": 1}
            for label, voice, mode, usable in (
                    ("clone", clone, "local", True), ("clone, external", clone, "external", True), ("clone, no file", {**clone, "ref_audio": folder + "/b.wav"}, "local", False),
                    ("adapter", lora, "local", True), ("adapter, external", lora, "external", False), ("adapter, no folder", {**lora, "adapter_path": str(adapter) + "2"}, "local", False),
                    ("built-in adapter, not downloaded yet", {**lora, "type": "builtin_lora", "adapter_path": "builtin_lora/builtin_none"}, "local", True),
                    ("design", {"type": "design", "description": "Low."}, "local", True), ("design, external", {"type": "design", "description": "Low."}, "external", False),
                    ("preset", self.SERENA, "external", True), ("a path outside the data folder", {**clone, "ref_audio": "../a.wav"}, "local", False)):
                config = {"tts": {"mode": mode}}
                with self.subTest(label):
                    self.assertEqual(usable, review._is_voice_usable(voice, config))
                    card = self.join({"Alice": dict(self.UNSET), "Al": dict(voice)}, is_usable=partial(review._is_voice_usable, config=config))["Alice"]
                    self.assertEqual(voice if usable else self.UNSET, {key: card[key] for key in (voice if usable else self.UNSET)})
                    chosen = {"Alice": {**self.UNSET, **voice}, "Al": dict(self.SERENA)}  # her own voice stays: she picked it, and it can come back
                    self.assertEqual(chosen["Alice"], self.join(chosen, is_usable=partial(review._is_voice_usable, config=config))["Alice"])
            with unittest.mock.patch("voice_manifest.get_resolved_adapter_path", side_effect=TimeoutError):
                self.assertTrue(review._is_voice_usable(lora, {}))
            for damaged in ({"tts": None}, {"tts": {"mode": "gone"}}, {"tts": {"synthesis_windows": 5}}):
                self.assertFalse(review._is_voice_usable(clone, damaged))

    def test_the_default_voice_counts_as_chosen_when_somebody_set_something_for_it(self):
        for sign in ({"seed": "42"}, {"ready": True}, {"voice_status": "approved"}, {"voice_status": "assigned"}, {"voice_status": "reviewed"},
                     {"character_style": "stern"}, {"style_timeline": [{"from_index": 0, "character_style": "old"}]}):
            with self.subTest(sign):
                alice = {**self.UNSET, **sign}
                self.assertEqual(alice, self.join({"Alice": alice, "Al": dict(self.CLONE)})["Alice"])

    def test_the_first_joined_name_gives_the_voice(self):
        cards = {"Alice": dict(self.UNSET), "Al": dict(self.CLONE), "Allie": dict(self.SERENA)}
        for names in (("Al", "Allie"), ("Allie", "Al")):
            with self.subTest(names):  # as on main, which filled the card up in this order
                card = self.join(cards, dict.fromkeys(names, "Alice"))["Alice"]
                self.assertEqual(cards[names[0]], {key: card[key] for key in cards[names[0]]})

    def test_a_state_or_a_style_that_was_set_before_a_voice_is_not_lost(self):
        states = {"versions": {"old": dict(self.SERENA)}, "version_timeline": [{"from_index": 0, "version_id": "old"}]}
        self.assertEqual(states, self.join({"Alice": dict(states), "Al": dict(self.CLONE)})["Alice"])  # she speaks as Serena
        for style in ({"character_style": "stern"}, {"versions": {"old": dict(self.SERENA)}}, {"narrator_strategy": "chapter"}):
            with self.subTest(style):  # no voice yet
                self.assertEqual({**self.CLONE, **style}, self.join({"Alice": dict(style), "Al": dict(self.CLONE)})["Alice"])

    def test_what_belongs_to_the_joined_voice_is_not_added_to_a_chosen_voice(self):
        for field, value in {"style_timeline": [{"from_index": 2, "character_style": "aged"}], "narrator_strategy": "chapter",
                             "version_timeline": [{"from_index": 2, "version_id": "old"}], "versions": {"old": {"voice": "Serena"}},
                             "character_style": "stern", "alias_of": "Bob", "alias": "Bob", "active_version": "old"}.items():
            with self.subTest(field):
                cards = {"Alice": dict(self.RYAN), "Al": {**self.RYAN, field: value}, "Bob": dict(self.SERENA)}
                self.assertEqual(self.RYAN, self.join(cards)["Alice"])

    def test_a_description_stays_as_a_note_but_never_changes_a_designed_voice(self):
        design, note = {"type": "design", "description": "Low.", "seed": 3}, {"description": "Kind."}
        self.assertEqual({**self.CLONE, **note}, self.join({"Alice": dict(self.CLONE), "Al": dict(note)})["Alice"])
        self.assertEqual(design, self.join({"Alice": dict(note), "Al": dict(design)})["Alice"])
        self.assertEqual({"type": "design", "seed": 3}, self.join({"Alice": {"type": "design", "seed": 3}, "Al": dict(note)})["Alice"])

    def test_a_link_to_another_character_is_a_chosen_voice(self):
        for link in ("alias_of", "alias"):
            with self.subTest(link):
                cards = {"Alice": {link: "Bob"}, "Al": dict(self.CLONE), "Bob": dict(self.RYAN)}
                self.assertEqual({link: "Bob"}, self.join(cards)["Alice"])

    def test_a_voice_that_leads_back_to_alice_is_not_taken(self):
        for al in ({"alias_of": "Alice"}, {"alias": "Alice"}, {"type": "ensemble", "members": ["Alice", "Bob"]},
                   {"alias_of": "Carol"}, {"type": "ensemble", "members": ["Bob", "Carol"]}):
            with self.subTest(al):  # main: Alice could not be rendered any more
                cards = {"Alice": dict(self.UNSET), "Al": al, "Bob": dict(self.RYAN), "Allie": dict(self.CLONE), "Carol": {"alias_of": "Alice"}}
                self.assertEqual(self.UNSET, self.join(cards)["Alice"])
                alice = self.join(cards, {"Al": "Alice", "Allie": "Alice"})["Alice"]
                self.assertEqual(self.CLONE, {key: value for key, value in alice.items() if key in cliff_speaker_dedupe._CARD_VOICE_FIELDS})

    def test_a_voice_that_cannot_speak_does_not_replace_one_that_does(self):
        loop = {"Bob": {"alias_of": "Carol"}, "Carol": {"alias_of": "Bob"}}
        for label, al, more in (("a link to nobody", {"alias_of": "Nobody"}, {}), ("a loop", {"alias_of": "Bob"}, loop),
                                ("a member is gone", {"type": "ensemble", "members": ["Nobody"]}, {}),
                                ("a seed that is no number", {**self.CLONE, "seed": "x"}, {}),
                                ("a style that is no text", {**self.SERENA, "character_style": 5}, {})):
            with self.subTest(label):
                self.assertEqual(self.UNSET, self.join({"Alice": dict(self.UNSET), "Al": al, **more})["Alice"])
                self.assertEqual(al, self.join({"Al": al, **more})["Alice"])  # no other voice: generation says what is wrong

    def test_the_voice_that_alice_was_linked_to_is_taken_whole(self):
        for label, cards, voice in (
                ("directly", {"Alice": {**self.UNSET, "alias_of": "Al"}, "Al": self.CLONE}, self.CLONE),
                ("the older link", {"Alice": {**self.SERENA, "alias": "Al"}, "Al": self.CLONE}, self.CLONE),
                ("through Bob", {"Alice": {"alias_of": "Bob"}, "Bob": {"alias_of": "Al"}, "Al": self.CLONE}, self.CLONE),
                ("through both", {"Alice": {"alias_of": "Al"}, "Al": {"alias_of": "Allie"}, "Allie": self.CLONE}, self.CLONE),
                ("on to Bob", {"Alice": {"alias_of": "Al"}, "Al": {"alias_of": "Bob"}, "Bob": self.RYAN}, {"alias_of": "Bob"}),
                ("a joined link", {"Alice": self.UNSET, "Al": {"alias_of": "Allie"}, "Allie": self.CLONE}, self.CLONE)):
            with self.subTest(label):  # main: no voice, or stock Ryan
                card = self.join(cards, {"Al": "Alice", "Allie": "Alice"})["Alice"]
                self.assertEqual(voice, {key: value for key, value in card.items() if key in cliff_speaker_dedupe._CARD_VOICE_FIELDS})

    def test_groups_and_links_of_other_characters_follow_the_join(self):
        cards = {"Alice": dict(self.RYAN), "Al": dict(self.RYAN), "Carol": {"type": "ensemble", "members": ["Al", "Alice", "Bob"]},
                 "Dora": {**self.RYAN, "versions": {"old": {"alias_of": "Al"}, "odd": 5}}, "Eve": {"alias": "Al", "alias_of": ""},
                 "Finn": {"type": "ensemble", "members": {"Al": 1, "Bob": 1}}, "Gus": {"type": "ensemble", "members": "Al"},
                 "Hal": {"type": "ensemble", "members": ["Bob", "Al", "Bob"]}}
        result = self.join(cards)
        self.assertEqual({"type": "ensemble", "members": ["Alice", "Bob"]}, result["Carol"])
        self.assertEqual({"old": {"alias_of": "Alice"}, "odd": 5}, result["Dora"]["versions"])
        self.assertEqual({"alias_of": "Alice"}, result["Eve"])
        self.assertEqual((["Alice", "Bob"], ["Alice"]), (result["Finn"]["members"], result["Gus"]["members"]))
        self.assertEqual(["Bob", "Alice", "Bob"], result["Hal"]["members"])  # the user has Bob speak twice
        self.assertEqual(["Alice", "Bob"], self.join(cards, {"Al": "Alice", "Dora": "Alice"})["Carol"]["members"])

    def test_a_state_of_alice_that_was_linked_to_al_speaks_with_his_voice(self):
        lora = {"type": "lora", "adapter_path": "x", "adapter_generation_sha256": "f" * 64, "seed": 3, "character_style": "stern"}
        cards = {"Alice": {**lora, "versions": {"old": {"label": "Old", "alias_of": "Al"}}}, "Al": {**self.CLONE, "gender": "male"}}
        card = self.join(cards)["Alice"]
        state = {**card, **card["versions"]["old"]}  # as the renderer reads it
        self.assertLessEqual({**self.CLONE, "label": "Old", "character_style": "", "adapter_generation_sha256": None}.items(), state.items())
        self.assertNotIn("alias_of", state)
        self.assertEqual(lora, {key: card[key] for key in lora})
        # A saved version can be selected again even when it has no scheduled lines now.
        timed = {**self.SERENA, "versions": {"later": self.RYAN},
                 "version_timeline": [{"from_index": 2, "version_id": "later"}]}
        cards = {"Alice": cards["Alice"], "Al": timed}
        self.assertEqual(cards, self.join(cards))

    def test_a_join_repairs_an_alias_loop_but_does_not_replace_a_group(self):
        group = {"Alice": {"type": "ensemble", "members": ["Al", "Bob"]}, "Al": dict(self.CLONE)}
        self.assertEqual(group["Alice"], self.join(group)["Alice"])
        for cards in ({"Alice": {"alias_of": "Alice"}, "Al": dict(self.CLONE)},
                      {"Alice": {"alias_of": "Bob"}, "Bob": {"alias_of": "Alice"}, "Al": dict(self.CLONE)}):
            with self.subTest(cards):
                self.assertEqual(self.CLONE, self.join(cards)["Alice"])
                self.assertEqual(cards["Alice"], self.join(cards, keep_sources={"Al"})["Alice"])

    def test_whisper_recordings_and_their_lines_are_united_and_alice_wins(self):
        lines = [{"from_index": 2, "from_uid": "u2", "clip": "whisper"}, {"from_index": 3, "from_uid": "u3", "clip": "shout"}]
        cards = {"Alice": {**self.CLONE, "delivery_clips": {"whisper": "hers"}, "delivery_lines": [{**lines[0], "clip": None}]},
                 "Al": {**self.CLONE, "delivery_clips": {"whisper": "his", "shout": "his"}, "delivery_lines": lines}}
        card = self.join(cards)["Alice"]
        self.assertEqual({"whisper": "hers", "shout": "his"}, card["delivery_clips"])
        self.assertEqual([*lines, {**lines[0], "clip": None}], card["delivery_lines"])  # the renderer takes the last one of a line
        for damaged in ({"delivery_clips": 5}, {"delivery_lines": "x"}):
            with self.subTest(damaged):
                card = self.join({"Alice": {**cards["Alice"], **damaged}, "Al": cards["Al"]})["Alice"]
                self.assertLessEqual(damaged.items(), card.items())

    def test_a_name_that_stays_keeps_its_card_and_its_links(self):
        cards = {"NARRATOR": dict(self.RYAN), "SYSTEM": dict(self.SERENA), "Carol": {"alias_of": "SYSTEM"},
                 "Crowd": {"type": "ensemble", "members": ["SYSTEM"]}}
        before = copy.deepcopy(cards)
        self.assertEqual((before, 0), review._remapped_voice_config(cards, {"SYSTEM": "NARRATOR"}, keep_sources=("SYSTEM",)))
        self.assertEqual(({"SYSTEM": self.SERENA, "NARRATOR": self.SERENA}, 1), review._remapped_voice_config(
            {"SYSTEM": dict(self.SERENA)}, {"SYSTEM": "NARRATOR"}, keep_sources=("SYSTEM",)))
        # SYSTEM is another character, so the narrator does not start to speak with that voice.
        cards = {"NARRATOR": dict(self.UNSET), "SYSTEM": dict(self.SERENA)}
        self.assertEqual((cards, 0), review._remapped_voice_config(cards, {"SYSTEM": "NARRATOR"}, keep_sources=("SYSTEM",)))
        self.assertEqual(self.SERENA["voice"], self.join(cards, {"SYSTEM": "NARRATOR"})["NARRATOR"]["voice"])

    def test_a_kept_source_fills_only_a_missing_destination_card(self):
        names = {"Al": "Alice", "Allie": "Alice"}
        cards = {"Al": self.SERENA, "Allie": self.RYAN}
        for existing, winner in (({}, self.SERENA), ({"Alice": self.UNSET}, self.RYAN)):
            with self.subTest(existing=existing):
                joined = self.join({**cards, **existing}, names, keep_sources=("Al",))
                self.assertEqual({"Alice", "Al"}, joined.keys())
                self.assertEqual(self.SERENA, joined["Al"])
                self.assertEqual(winner["voice"], joined["Alice"]["voice"])

    def test_the_marks_and_the_saved_takes_of_a_voice_go_with_it(self):
        al = {**self.UNSET, "ready": True, "voice_status": "approved", "candidates": [{"candidate_id": "c1", "seed": 1}], "active_candidate": "c1"}
        hers = [{"candidate_id": "c1", "seed": 2}, {"candidate_id": "c2"}]
        alice = self.join({"Alice": {**self.UNSET, "candidates": hers}, "Al": al})["Alice"]
        self.assertEqual({**al, "candidates": [*al["candidates"], hers[1]]}, alice)  # both can still be chosen
        alice = self.join({"Alice": {**self.CLONE, "candidates": hers, "active_candidate": "c2"}, "Al": al})["Alice"]
        self.assertEqual((hers, "c2", "clone"), (alice["candidates"], alice["active_candidate"], alice["type"]))
        for damaged, expected in (5, 5), ([5, {"candidate_id": ["c"]}], [*al["candidates"], 5, {"candidate_id": ["c"]}]):
            with self.subTest(damaged):
                self.assertEqual(expected, self.join({"Alice": {**self.CLONE, "candidates": damaged}, "Al": al})["Alice"]["candidates"])
        self.assertEqual({**self.CLONE, "candidates": al["candidates"]}, self.join({"Alice": dict(self.CLONE), "Al": {
            key: value for key, value in al.items() if key != "persona_status"}})["Alice"])  # her voice is not marked for his

    def test_damaged_cards_and_names_without_a_card_change_nothing_else(self):
        self.assertEqual(({"Alice": self.CLONE}, 1), review._remapped_voice_config({"Alice": dict(self.CLONE), "Al": 5}, {"Al": "Alice"}))
        self.assertEqual({"Alice": self.CLONE}, self.join({"Alice": ["damaged"], "Al": dict(self.CLONE)}))
        self.assertEqual({"Alice": "damaged"}, self.join({"Al": "damaged"}))
        self.assertEqual(({"Bob": {"alias_of": "Al"}}, 0), review._remapped_voice_config({"Bob": {"alias_of": "Al"}}, {"Al": "Alice"}))

    def test_joining_a_member_into_a_group_keeps_other_groups_flat_while_outside_links_follow(self):
        # #4233: Al is in Crowd and joins Alice (a group). Crowd keeps Al, while non-group Dora follows Alice.
        cards = {
            "Alice": {"type": "ensemble", "members": ["Bob", "Joe"], "seed": 3},
            "Crowd": {"type": "ensemble", "members": ["Al", "Bob"], "seed": 3},
            "Dora": {"alias_of": "Al"},
            "Al": dict(self.RYAN),
            "Bob": dict(self.SERENA),
            "Joe": {**self.SERENA, "voice": "Dylan"},
        }
        saved = self.join(cards, remaining_speakers={"Alice", "Crowd", "Dora", "Bob", "Joe"})
        self.assertEqual(self.RYAN, saved["Al"])
        self.assertEqual(["Al", "Bob"], saved["Crowd"]["members"])
        self.assertEqual(["Al", "Bob"], resolve_flat_ensemble_members(saved, saved["Crowd"]))
        self.assertEqual("Alice", get_voice_alias(saved["Dora"]))
        key, voices, _ = get_chunk_render_voice_selection(saved, "Dora", {}, 0)
        self.assertEqual(["Bob", "Joe"], resolve_flat_ensemble_members(voices, voices[key]))

        # Crossed two-step join where Alice aliases Ben -> Carol (group) still keeps Crowd flat.
        crossed = {
            "Alice": {"alias_of": "Ben"},
            "Ben": dict(self.RYAN),
            "Carol": {"type": "ensemble", "members": ["Joe"], "seed": 3},
            "Crowd": {"type": "ensemble", "members": ["Al", "Joe"], "seed": 3},
            "Al": dict(self.RYAN),
            "Joe": dict(self.SERENA),
        }
        saved_crossed = self.join(crossed, {"Al": "Alice", "Ben": "Carol"},
                                  remaining_speakers={"Alice", "Carol", "Crowd", "Joe"})
        self.assertEqual(["Al", "Joe"], resolve_flat_ensemble_members(saved_crossed, saved_crossed["Crowd"]))

        # Same-person link in an unscheduled group version and retained version-link member must not follow into a group.
        unscheduled_group_member = {
            "Alice": {"type": "ensemble", "members": ["Bob", "Joe"], "seed": 3},
            "Crowd": {**self.SERENA, "versions": {"v1": {"type": "ensemble", "members": ["ALICE", "Bob"], "seed": 3}}},
            "ALICE": {"alias_of": "Al"},
            "Al": dict(self.RYAN),
            "Bob": dict(self.SERENA),
            "Joe": {**self.SERENA, "voice": "Dylan"},
        }
        saved_same = self.join(unscheduled_group_member, {"Al": "Alice"},
                               remaining_speakers={"Alice", "ALICE", "Crowd", "Bob", "Joe"})
        self.assertEqual("Al", get_voice_alias(saved_same["ALICE"]))
        selected_crowd = {**saved_same, "Crowd": get_voice_config_for_version(saved_same["Crowd"], "v1")}
        self.assertEqual(["Al", "Bob"], resolve_flat_ensemble_members(selected_crowd, selected_crowd["Crowd"]))

        retained_member_link = {
            "Alice": {"type": "ensemble", "members": ["Bob", "Joe"], "seed": 3},
            "MID": {"type": "ensemble", "members": ["Bob", "Joe"], "seed": 3},
            "Crowd": {"type": "ensemble", "members": ["Mid", "Bob"], "seed": 3},
            "Mid": {**self.SERENA, "versions": {"v1": {"alias_of": "Mid2"}}},
            "Mid2": {"alias_of": "Al"},
            "Al": dict(self.RYAN),
            "Bob": dict(self.SERENA),
            "Joe": {**self.SERENA, "voice": "Dylan"},
        }
        saved_unsched = self.join(retained_member_link, {"Al": "Alice", "Mid2": "MID"},
                                  remaining_speakers={"Alice", "MID", "Crowd", "Mid", "Bob", "Joe"})
        self.assertEqual("Al", get_voice_alias(saved_unsched["Mid2"]))
        selected_mid = {**saved_unsched, "Mid": get_voice_config_for_version(saved_unsched["Mid"], "v1")}
        self.assertEqual(["Al", "Bob"], resolve_flat_ensemble_members(selected_mid, selected_mid["Crowd"]))

    def test_joining_a_group_into_a_working_group_member_skips_the_group_donor(self):
        # #4485: Ally contains Carol (unset). Bob (group) cannot nest into Carol; solo Al can still win.
        base = {
            "Ally": {"type": "ensemble", "members": ["Carol"], "seed": 3},
            "Bob": {"type": "ensemble", "members": ["Alice"], "seed": 3},
            "Carol": dict(self.UNSET),
            "Alice": dict(self.RYAN),
            "Dora": {"alias_of": "Bob"},
        }
        saved = self.join(base, {"Bob": "Carol"}, remaining_speakers={"Ally", "Carol", "Alice", "Dora"})
        self.assertEqual(self.UNSET, saved["Carol"])
        self.assertEqual(["Carol"], resolve_flat_ensemble_members(saved, saved["Ally"]))
        self.assertEqual("Carol", get_voice_alias(saved["Dora"]))

        # When a solo donor also joins Carol, Carol skips Bob's group and takes Al's solo voice.
        with_solo = {**base, "Al": dict(self.SERENA)}
        saved_solo = self.join(with_solo, {"Bob": "Carol", "Al": "Carol"},
                               remaining_speakers={"Ally", "Carol", "Alice", "Dora"})
        self.assertEqual("Serena", saved_solo["Carol"]["voice"])
        self.assertEqual(["Carol"], resolve_flat_ensemble_members(saved_solo, saved_solo["Ally"]))

        # A loop-repaired donor that produces an ensemble must also be skipped for a working group member.
        loop_group = {
            "Ally": {"type": "ensemble", "members": ["Carol"], "seed": 3},
            "Carol": dict(self.UNSET),
            "Alice": dict(self.RYAN),
            "Bob": {"alias_of": "Echo"},
            "Echo": {
                "type": "ensemble", "members": ["Alice"], "seed": 3,
                "versions": {"loop": {"alias_of": "Bob"}},
                "version_timeline": [{"from_index": 2, "version_id": "loop"}],
            },
        }
        saved_loop = self.join(loop_group, {"Bob": "Carol"}, remaining_speakers={"Ally", "Carol", "Alice", "Echo"})
        self.assertEqual(self.UNSET, saved_loop["Carol"])
        self.assertEqual(["Carol"], resolve_flat_ensemble_members(saved_loop, saved_loop["Ally"]))

    def test_broken_later_version_on_joining_speaker_still_replaces_unfinished_card(self):
        # #4246 item 1: Bob speaks on earlier lines and breaks only at line 3; unfinished CAROL/Alice yields.
        empty_clone = {"type": "clone", "ref_audio": "", "ref_text": "", "seed": 5}
        empty_group = {"type": "ensemble", "members": []}
        for target_key, target_card in (("CAROL", empty_clone), ("CAROL", empty_group), ("Carol", empty_clone)):
            for late_version in (empty_clone, {"alias_of": target_key}):
                with self.subTest(target_key=target_key, target_type=target_card["type"], late_version=late_version):
                    bob = {
                        **self.SERENA,
                        "versions": {"older": dict(late_version)},
                        "version_timeline": [{"from_index": 3, "version_id": "older"}],
                    }
                    cards = {target_key: dict(target_card), "Bob": bob, "Zed": dict(self.RYAN)}
                    saved = self.join(cards, {"Bob": "Carol"},
                                      original_speakers={target_key, "Bob", "Zed"},
                                      remaining_speakers={target_key, "Carol", "Zed"})
                    self.assertEqual("Serena", self.get_heard(saved, "Carol", 0))
                    self.assertEqual("Serena", self.get_heard(saved, "Carol", 2))

        # Unused unfinished alternate spelling is updated in place (no duplicate card) and keeps its note.
        bob_partial = {
            **self.SERENA,
            "versions": {"older": dict(empty_clone)},
            "version_timeline": [{"from_index": 3, "version_id": "older"}],
        }
        for empty_card in (empty_clone, empty_group):
            with self.subTest(in_place_type=empty_card["type"]):
                in_place = self.join(
                    {"CAROL": {**empty_card, "description": "Saved Carol note."},
                     "Bob": bob_partial, "Zed": dict(self.RYAN)},
                    {"Bob": "Carol"},
                    original_speakers={"Bob", "Zed"},
                    remaining_speakers={"Carol", "Zed"},
                )
                self.assertNotIn("Carol", in_place)
                self.assertEqual("Serena", self.get_heard(in_place, "Carol", 0))
                self.assertEqual("Serena", self.get_heard(in_place, "CAROL", 0))
                self.assertEqual("Saved Carol note.", in_place["CAROL"].get("description"))

        # With no destination card yet, a partly working donor beats an earlier unfinished donor.
        no_target = self.join(
            {"EmptyBob": dict(empty_clone), "Bob": bob_partial, "Zed": dict(self.RYAN)},
            {"EmptyBob": "Carol", "Bob": "Carol"},
            original_speakers={"EmptyBob", "Bob", "Zed"},
            remaining_speakers={"Carol", "Zed"},
        )
        self.assertEqual("Serena", self.get_heard(no_target, "Carol", 0))

        # Control: a working default (Aiden) target is NOT replaced by a partly broken joining speaker.
        partly_broken = {
            **self.SERENA,
            "versions": {"older": dict(empty_clone)},
            "version_timeline": [{"from_index": 3, "version_id": "older"}],
        }
        saved_ctrl = self.join({"Alice": dict(self.UNSET), "Al": partly_broken})
        self.assertEqual("Aiden", self.get_heard(saved_ctrl, "Alice", 0))

    def test_missing_recording_behind_linked_alternate_card_yields_to_working_donor(self):
        # #4246 item 2a: AL links to Albert (missing recording), while Bob (Serena) also joins Al.
        gone = {**self.CLONE, "ref_audio": "designed_voices/gone.wav"}
        usable = lambda card: card.get("ref_audio") != "designed_voices/gone.wav"
        cards = {"AL": {"alias_of": "Albert"}, "Albert": gone, "Bob": dict(self.SERENA), "Zed": dict(self.RYAN)}
        saved = self.join(cards, {"Albert": "Al", "Bob": "Al"},
                          original_speakers={"Al", "Albert", "Bob", "Zed"},
                          remaining_speakers={"Al", "Zed"}, is_usable=usable)
        self.assertEqual("Serena", self.get_heard(saved, "Al", 0))

        # Controls: if only Albert joins, keep gone.wav so generation reports it; exact direct ALICE keeps missing file.
        only_albert = self.join(cards, {"Albert": "Al"},
                                original_speakers={"Al", "Albert", "Bob", "Zed"},
                                remaining_speakers={"Al", "Bob", "Zed"}, is_usable=usable)
        self.assertEqual("designed_voices/gone.wav", self.get_heard(only_albert, "Al", 0))
        direct = self.join({"ALICE": gone, "Al": dict(self.SERENA)}, is_usable=usable)
        self.assertEqual({"ALICE": gone}, direct)

    def test_circular_saved_alias_and_unfinished_saved_version_do_not_trap_borrowers(self):
        # #4246 item 2c: saved version pointing to an unfinished joining card follows to working target.
        cards_unf = {
            "CAROL": {"type": "ensemble", "members": []},
            "Mr Snow": {**self.SERENA, "voice": "Vivian"},
            "BOB": {
                **self.RYAN,
                "versions": {"v0": {"alias_of": "CAROL"}, "v1": {"alias_of": "Mr Snow"}},
                "version_timeline": [{"from_index": 1, "version_id": "v0"}, {"from_index": 3, "version_id": None}],
            },
        }
        saved_unf = self.join(cards_unf, {"Mr. Snow": "Bob", "CAROL": "Mr Snow"},
                              original_speakers={"Bob", "Mr. Snow", "CAROL"},
                              remaining_speakers={"Bob", "Mr Snow"})
        self.assertEqual(["Ryan", "Vivian", "Vivian", "Ryan"],
                         [self.get_heard(saved_unf, "Bob", line) for line in range(4)])

        # Circular saved alias on joined AL must not keep BOB pinned in a loop when Alice has a chosen voice.
        cards_loop = {
            "Alice": dict(self.CLONE),
            "BOB": {"alias_of": "AL"},
            "AL": {
                **self.UNSET,
                "versions": {"v0": {"alias_of": "BOB"}},
                "version_timeline": [{"from_index": 3, "version_id": "v0"}],
            },
        }
        saved_loop = self.join(cards_loop, {"AL": "Alice", "Álice": "bob"},
                               original_speakers={"AL", "Álice", "ALICE", "bob"},
                               remaining_speakers={"Alice", "ALICE", "bob"})
        for line in (0, 3):
            self.assertEqual("a.wav", self.get_heard(saved_loop, "bob", line))

    def test_separate_saved_default_on_sibling_spelling_follows_exact_chosen_join(self):
        # #4246 item 3: Carol and CAROL each have an unset default card; Bob's chosen Vivian wins for both.
        vivian = {**self.SERENA, "voice": "Vivian"}
        cards = {
            "Carol": dict(self.UNSET),
            "CAROL": {**self.UNSET, "description": "Sibling note."},
            "Bob": dict(vivian),
        }
        saved = self.join(cards, {"Bob": "Carol"},
                          original_speakers={"Bob", "CAROL"},
                          remaining_speakers={"Carol", "CAROL"})
        self.assertEqual("Vivian", self.get_heard(saved, "Carol", 0))
        self.assertEqual("Vivian", self.get_heard(saved, "CAROL", 0))
        self.assertEqual("Sibling note.", saved["CAROL"].get("description"))

        # Controls: sibling with a chosen voice, or borrowed by another person, must not be overwritten.
        chosen_sibling = {"Carol": dict(self.UNSET), "CAROL": dict(self.SERENA), "Bob": dict(vivian)}
        saved_chosen = self.join(chosen_sibling, {"Bob": "Carol"},
                                 original_speakers={"Bob", "CAROL"}, remaining_speakers={"Carol", "CAROL"})
        self.assertEqual("Serena", self.get_heard(saved_chosen, "CAROL", 0))

        borrowed_sibling = {"Carol": dict(self.UNSET), "CAROL": dict(self.UNSET),
                            "Bob": dict(vivian), "Dora": {"alias_of": "CAROL"}}
        for rem in ((), {"Carol", "CAROL", "Dora"}):
            with self.subTest(remaining=rem):
                saved_borrowed = self.join(borrowed_sibling, {"Bob": "Carol"},
                                           original_speakers={"Bob", "CAROL", "Dora"}, remaining_speakers=rem)
                self.assertEqual("Aiden", self.get_heard(saved_borrowed, "Dora", 0))

        # Control: sibling inside a working group must not take a group voice.
        group_donor = {"type": "ensemble", "members": ["Zed"], "seed": 3}
        grouped_sibling = {
            "Carol": dict(self.UNSET), "CAROL": dict(self.UNSET),
            "Bob": group_donor, "Zed": dict(self.RYAN),
            "Choir": {"type": "ensemble", "members": ["CAROL", "Zed"], "seed": 3},
        }
        saved_grouped = self.join(grouped_sibling, {"Bob": "Carol"},
                                  original_speakers={"Bob", "CAROL", "Choir", "Zed"},
                                  remaining_speakers={"Carol", "CAROL", "Choir", "Zed"})
        self.assertEqual(["CAROL", "Zed"], resolve_flat_ensemble_members(saved_grouped, saved_grouped["Choir"]))

    EMPTY_CLONE = {"type": "clone", "ref_audio": "", "ref_text": "", "seed": 5}

    @staticmethod
    def get_group(*members):
        return {"type": "ensemble", "members": list(members), "seed": 3}

    def get_heard_version(self, cards, speaker, version):
        return self.get_heard({**cards, speaker: get_voice_config_for_version(cards[speaker], version)}, speaker, 0)

    def test_a_chosen_group_voice_beats_a_default_voice_for_a_name_without_a_card(self):
        # #4599 item 1: Dora still has the default voice, and she speaks in the group that the other name chose.
        default = {**self.UNSET, "persona_notes": "Dora is patient."}
        for group_name in ("Crew", "Zed Crew"):
            for names in ((group_name, "Dora"), ("Dora", group_name)):
                with self.subTest(names=names):
                    cards = {group_name: self.get_group("Dora", "Bob"), "Dora": default, "Bob": dict(self.SERENA)}
                    before = copy.deepcopy(cards)
                    saved = self.join({name: cards[name] for name in (*names, "Bob")}, dict.fromkeys(names, "The Crew"),
                                      original_speakers={*names, "Bob"}, remaining_speakers={"The Crew", "Bob"})
                    self.assertEqual(before, cards)
                    self.assertEqual(["Aiden", "Serena"], self.get_heard(saved, "The Crew", 0))
                    self.assertNotIn("voice", saved["The Crew"])  # nothing of the default voice is mixed in
                    self.assertEqual(default, saved["Dora"])  # the group still needs her card
                    # The script can also have no line for them. The group can speak every line, so it still wins.
                    saved = self.join({name: cards[name] for name in (*names, "Bob")}, dict.fromkeys(names, "The Crew"),
                                      original_speakers={*names, "Bob"}, remaining_speakers={"Bob"},
                                      reviewed_entries=[{"speaker": "Bob", "text": "Hello."}])
                    self.assertEqual(["Aiden", "Serena"], self.get_heard(saved, "The Crew", 0))
        # Without a chosen voice, the default voice is still taken.
        saved = self.join({"Al": dict(self.UNSET), "Ben": dict(self.EMPTY_CLONE)}, {"Al": "Alice", "Ben": "Alice"},
                          original_speakers={"Al", "Ben"}, remaining_speakers={"Alice"})
        self.assertEqual("Aiden", self.get_heard(saved, "Alice", 0))
        # A chosen voice that can't speak at all never replaces a default voice that can.
        saved = self.join({"Al": self.get_group("Nobody"), "Ben": dict(self.UNSET)}, {"Al": "Alice", "Ben": "Alice"},
                          original_speakers={"Al", "Ben"}, remaining_speakers={"Alice"})
        self.assertEqual("Aiden", self.get_heard(saved, "Alice", 0))
        # BEN still speaks, so his default voice stays with him. An unfinished voice then keeps the default fields.
        saved = self.join({"Al": dict(self.EMPTY_CLONE), "BEN": dict(self.UNSET)}, {"Al": "Alice", "Ben": "Alice"},
                          original_speakers={"Al", "Ben", "BEN"}, remaining_speakers={"Alice", "BEN"})
        self.assertEqual(("clone", "Aiden"), (saved["Alice"]["type"], saved["Alice"]["voice"]))

    def test_a_partly_broken_chosen_voice_beats_a_default_voice_only_if_it_speaks_every_line_that_uses_it(self):
        # #4599 item 1: the chosen voice of Crowd has no recording from line 3. Choir has the default voice.
        crowd = {**self.SERENA, "versions": {"late": dict(self.EMPTY_CLONE)},
                 "version_timeline": [{"from_index": 3, "version_id": "late"}]}
        base = {"Crowd": crowd, "Choir": dict(self.UNSET), "Zed": dict(self.RYAN), "Yan": dict(self.RYAN)}
        both, linked = {"Crowd": "Bob", "Choir": "Bob"}, {"Zoe": {"alias_of": "Crowd"}}
        for case, extra, mapping, last, expected in (
                ("nobody", {}, both, "Yan", "Serena"),
                ("Bob himself", {}, both, "Bob", "Aiden"),
                ("another spelling of Bob", {}, both, "BOB", "Aiden"),
                ("a character that borrows it", linked, both, "Zoe", "Aiden"),
                ("another spelling of the borrower", linked, both, "ZOE", "Aiden"),
                ("a borrower that is joined too", linked, {**both, "Zoe": "Zack"}, "Zack", "Aiden"),
                ("a character that borrows it later", {"Zoe": {
                    **self.RYAN, "versions": {"borrowed": {"alias_of": "Crowd"}},
                    "version_timeline": [{"from_index": 2, "version_id": "borrowed"}]}}, both, "Zoe", "Aiden"),
                ("a character with an own voice", {"Zoe": dict(self.RYAN)}, both, "Zoe", "Serena")):
            for order in (("Crowd", "Choir"), ("Choir", "Crowd")):
                with self.subTest(case=case, order=order):
                    spoken = ["Bob", "Zed", "Bob", "Zed", last, "Zed"]
                    cards = {**base, **extra}
                    saved = self.join(cards, {**{name: mapping[name] for name in order}, **mapping},
                                      original_speakers={*cards}, remaining_speakers={*spoken},
                                      reviewed_entries=[{"speaker": name, "text": f"Line {index}."}
                                                        for index, name in enumerate(spoken)])
                    self.assertEqual([expected] * 2, [self.get_heard(saved, "Bob", line) for line in (0, 2)])
                    self.assertIsNotNone(self.get_heard(saved, last, 4))
        # Without the script nobody knows the lines, so one line that it speaks is enough.
        saved = self.join(base, both, original_speakers={*base}, remaining_speakers={"Bob", "Zed", "Yan"})
        self.assertEqual("Serena", self.get_heard(saved, "Bob", 0))
        # If no line uses the voice, the script says nothing for the partly broken one, and the default voice stays.
        saved = self.join(base, both, original_speakers={*base}, remaining_speakers={"Zed", "Yan"},
                          reviewed_entries=[{"speaker": "Zed", "text": "Line 0."}, {"speaker": "Yan", "text": "Line 1."}])
        self.assertEqual("Aiden", self.get_heard(saved, "Bob", 0))

    def test_a_chosen_voice_that_needs_no_joined_card_beats_a_chosen_group_with_one(self):
        # #4599 item 1: Dora is in the group of Crew. Crowd speaks both lines without another card of the join.
        crowd = {**self.CLONE, "versions": {"late": dict(self.EMPTY_CLONE)},
                 "version_timeline": [{"from_index": 3, "version_id": "late"}]}
        cards = {"Crew": self.get_group("Dora", "Bob"), "Dora": dict(self.UNSET), "Crowd": crowd, "Bob": dict(self.SERENA)}
        for names in itertools.permutations(("Crew", "Dora", "Crowd")):
            with self.subTest(names=names):
                saved = self.join({name: cards[name] for name in (*names, "Bob")}, dict.fromkeys(names, "The Crew"),
                                  original_speakers={*cards}, remaining_speakers={"The Crew", "Bob"},
                                  reviewed_entries=[{"speaker": name, "text": "Hello."} for name in ("The Crew", "Bob")])
                self.assertEqual("a.wav", self.get_heard(saved, "The Crew", 0))

    def test_a_join_that_fails_does_not_cost_another_joined_speaker_the_voice(self):
        # #4599 item 2: Dora can't join Mr. Snow, because her later group needs his unfinished card. Bob is in that
        # group too, but his own join to Robert is fine.
        cards = {
            "Mr. Snow": dict(self.EMPTY_CLONE),
            "Dora": {**self.RYAN, "versions": {"group": self.get_group("Mr. Snow", "Bob")},
                     "version_timeline": [{"from_index": 2, "version_id": "group"}]},
            "Bob": dict(self.SERENA),
        }
        for mapping in ({"Dora": "Mr. Snow", "Bob": "Robert"}, {"Bob": "Robert", "Dora": "Mr. Snow"}):
            with self.subTest(mapping=mapping):
                saved, moved = review._remapped_voice_config(
                    copy.deepcopy(cards), mapping, original_speakers={"Mr. Snow", "Dora", "Bob"},
                    remaining_speakers={"Mr. Snow", "Robert"})
                self.assertEqual(1, moved)
                self.assertEqual("Serena", self.get_heard(saved, "Robert", 0))
                self.assertEqual({name: cards[name] for name in ("Mr. Snow", "Dora")},
                                 {name: saved[name] for name in ("Mr. Snow", "Dora")})

    def test_a_failed_join_leaves_the_link_of_another_joined_speaker(self):
        # #4599 item 2: Alice can't join with Al, because her saved group needs him through Robert. Robert only gets
        # another name, and he still speaks with the voice of Al.
        cards = {
            "Robert": {"alias_of": "Al"},
            "Alice": {**self.EMPTY_CLONE, "versions": {"group": self.get_group("Robert")}},
            "Al": {**self.RYAN, "versions": {"old": dict(self.SERENA)}},
        }
        for mapping in ({"Robert": "Bob", "Al": "Alice"}, {"Al": "Alice", "Robert": "Bob"}):
            with self.subTest(mapping=mapping):
                saved = self.join(copy.deepcopy(cards), mapping, original_speakers={*cards},
                                  remaining_speakers={"Bob", "Alice"})
                self.assertEqual("Ryan", self.get_heard(saved, "Bob", 0))
                self.assertEqual(["Ryan"], self.get_heard_version(saved, "Alice", "group"))

    def test_a_failed_join_into_one_spelling_leaves_the_join_of_the_other_spelling(self):
        # #4599 item 2: Robert can't join Al, because Robert borrows the voice of Mr. Snow later. AL is a different
        # spelling in the script, and he and Mr. Snow become Carol.
        cards = {
            "Robert": {**self.RYAN, "versions": {"late": {"alias_of": "Mr Snow"}},
                       "version_timeline": [{"from_index": 4, "version_id": "late"}]},
            "AL": dict(self.EMPTY_CLONE), "Mr. Snow": dict(self.SERENA),
        }
        for mapping in itertools.permutations({"Robert": "Al", "AL": "Carol", "Mr. Snow": "Carol"}.items()):
            with self.subTest(mapping=mapping):
                saved = self.join(copy.deepcopy(cards), dict(mapping), original_speakers={*cards},
                                  remaining_speakers={"Al", "Carol"})
                self.assertEqual("Serena", self.get_heard(saved, "Carol", 0))

    def test_a_failed_join_leaves_a_joined_speaker_whose_new_name_has_no_card(self):
        # #4599 item 2: Bob borrows the voice of Al, whose saved group has Carol. She can't take that link. Robert has no
        # card of his own, so without the voice of Al he could not speak at all.
        cards = {"Carol": dict(self.EMPTY_CLONE), "Bob": {"alias_of": "Al"},
                 "Al": {**self.RYAN, "versions": {"group": self.get_group("Carol")}}}
        for mapping in ({"Al": "Robert", "Bob": "Carol"}, {"Bob": "Carol", "Al": "Robert"}):
            with self.subTest(mapping=mapping):
                saved = self.join(copy.deepcopy(cards), mapping, original_speakers={*cards},
                                  remaining_speakers={"Robert", "Carol"})
                self.assertEqual("Ryan", self.get_heard(saved, "Robert", 0))
                self.assertEqual(self.EMPTY_CLONE, saved["Carol"])

    def test_a_failed_join_leaves_a_join_into_a_speaker_whose_voice_it_borrows(self):
        # #4599 item 2: Mr. Snow would lose his saved voice, so Dora can't join him. That saved voice is a link to Carol,
        # who gets the voice of Zed, and this join is fine.
        cards = {
            "Carol": dict(self.EMPTY_CLONE), "Alice": dict(self.RYAN), "Zed": dict(self.SERENA),
            "Mr. Snow": {**self.EMPTY_CLONE, "versions": {"old": {"alias_of": "Carol"}}},
            "Dora": {"alias_of": "Alice", "versions": {"later": {"alias_of": "The Crew"}}},
        }
        for mapping in ({"Dora": "Mr. Snow", "Zed": "Carol"}, {"Zed": "Carol", "Dora": "Mr. Snow"}):
            with self.subTest(mapping=mapping):
                saved = self.join(copy.deepcopy(cards), mapping, original_speakers={*cards},
                                  remaining_speakers={"Mr. Snow", "Carol", "Alice"})
                self.assertEqual("Serena", self.get_heard(saved, "Carol", 0))
                self.assertEqual("Serena", self.get_heard_version(saved, "Mr. Snow", "old"))

    def test_a_join_of_two_unfinished_voices_leaves_the_card_that_another_speaker_borrows(self):
        # Nobody can speak yet, and Alice has no card. Zed borrows the clone of Al, and the group of Crew is empty. The
        # join would leave Zed with the empty group, so it changes nothing, and the user can still finish the clone.
        cards = {"Al": dict(self.EMPTY_CLONE), "Crew": self.get_group(), "Zed": {"alias_of": "Al"}}
        self.assertEqual((cards, 0), review._remapped_voice_config(
            copy.deepcopy(cards), {"Crew": "Alice", "Al": "Alice"}, original_speakers={*cards},
            remaining_speakers={"Alice", "Zed"}))

    def test_a_link_to_a_joined_group_member_follows_the_join_unless_it_would_get_the_whole_group(self):
        # Bob borrows the voice of Dora, who joins The Crew. Her card stays, because The Crew has her as a member.
        # #4599 item 3: a group that is only saved doesn't speak now, so Bob gets the own voice of The Crew.
        for case, crew, dora, expected in (
                ("now", self.get_group("Dora", "Joe"), self.RYAN, "Ryan"),
                ("saved version", {**self.SERENA, "versions": {"group": self.get_group("Dora", "Joe")}}, self.RYAN, "Serena"),
                ("saved version, no voice", {**self.SERENA, "versions": {"group": self.get_group("Dora", "Joe")}},
                 self.EMPTY_CLONE, "Serena")):
            with self.subTest(case):
                cards = {"Bob": {"alias_of": "Dora"}, "Dora": dict(dora), "The Crew": crew, "Joe": dict(self.SERENA)}
                saved = self.join(cards, {"Dora": "The Crew"}, original_speakers={*cards},
                                  remaining_speakers={"Bob", "The Crew", "Joe"})
                self.assertEqual(expected, self.get_heard(saved, "Bob", 0))
                self.assertEqual(dora, saved["Dora"])

    def test_a_group_in_a_saved_version_does_not_block_a_join_that_its_owner_can_take(self):
        # #4599 item 3: the saved group of Alice reaches Al through ALICE. Alice takes the voice of Al, and he keeps
        # his card for that group.
        cards = {
            "Alice": {**self.EMPTY_CLONE, "versions": {"group": self.get_group("ALICE", "Bob")}},
            "ALICE": {"alias_of": "Al"}, "Al": dict(self.RYAN), "Bob": dict(self.SERENA),
        }
        saved, moved = review._remapped_voice_config(
            copy.deepcopy(cards), {"Al": "Alice"}, original_speakers={"Alice", "ALICE", "Al", "Bob"},
            remaining_speakers={"Alice", "ALICE", "Bob"})
        self.assertEqual(1, moved)
        self.assertEqual(["Ryan", "Ryan"], [self.get_heard(saved, name, 0) for name in ("Alice", "ALICE")])
        self.assertEqual(["Ryan", "Serena"], self.get_heard_version(saved, "Alice", "group"))

    def test_a_group_that_cannot_play_does_not_cost_the_joining_group_its_card(self):
        # #4599 item 4: Carol has no voice yet, so no group with her in it can play. Harriet can't become a group in
        # such a group either, but the user can still pick her card.
        group, harriet = self.get_group("Carol", "Bob"), self.get_group("Bob", "Joe")
        for case, walter in (
                ("now", group), ("saved version", {**self.RYAN, "versions": {"group": group}}),
                ("later version", {**self.RYAN, "versions": {"group": group},
                                   "version_timeline": [{"from_index": 2, "version_id": "group"}]})):
            with self.subTest(case):
                cards = {"Carol": dict(self.EMPTY_CLONE), "Walter": walter, "Harriet": harriet,
                         "Bob": dict(self.SERENA), "Joe": dict(self.RYAN)}
                saved, moved = review._remapped_voice_config(
                    copy.deepcopy(cards), {"Harriet": "Carol"}, original_speakers={*cards},
                    remaining_speakers={"Carol", "Walter", "Bob", "Joe"})
                self.assertEqual((cards, 0), (saved, moved))

    def test_a_join_keeps_a_working_group_that_only_a_saved_version_has(self):
        # #4599 item 5: Carol is in the saved group of Crowd. As a group herself she would break it.
        cards = {
            "Crowd": {**self.RYAN, "versions": {"group": self.get_group("Carol", "Bob")}},
            "Carol": dict(self.UNSET), "Harriet": self.get_group("Bob", "Joe"),
            "Bob": dict(self.SERENA), "Joe": dict(self.RYAN),
        }
        remaining = {"Crowd", "Carol", "Bob", "Joe"}
        saved = self.join(cards, {"Harriet": "Carol"}, original_speakers={*cards}, remaining_speakers=remaining)
        self.assertEqual(self.UNSET, saved["Carol"])
        self.assertEqual(["Aiden", "Serena"], self.get_heard_version(saved, "Crowd", "group"))
        # The voice of one person fits in the group, so Carol takes that one.
        cards["Zoe"] = {**self.SERENA, "voice": "Vivian"}
        for names in (("Harriet", "Zoe"), ("Zoe", "Harriet")):
            with self.subTest(names=names):
                saved = self.join(cards, dict.fromkeys(names, "Carol"), original_speakers={*cards},
                                  remaining_speakers=remaining)
                self.assertEqual("Vivian", self.get_heard(saved, "Carol", 0))
                self.assertEqual(["Vivian", "Serena"], self.get_heard_version(saved, "Crowd", "group"))

    def test_a_voice_that_becomes_a_group_later_does_not_fit_in_a_working_group(self):
        # #4599 item 4: Harriet is one person at first. From line 2 she is a group, and that would break the group of
        # Crowd there. So Carol takes the voice of Zoe.
        group = self.get_group("Carol", "Bob")
        later = {**self.RYAN, "versions": {"both": self.get_group("Bob", "Joe")},
                 "version_timeline": [{"from_index": 2, "version_id": "both"}]}
        for case, crowd in (("now", group), ("saved version", {**self.RYAN, "versions": {"group": group}})):
            for names in (("Harriet", "Zoe"), ("Zoe", "Harriet")):
                with self.subTest(case=case, names=names):
                    cards = {"Crowd": crowd, "Carol": dict(self.UNSET), "Bob": dict(self.SERENA), "Joe": dict(self.RYAN),
                             **{name: {"Harriet": later, "Zoe": {**self.SERENA, "voice": "Vivian"}}[name] for name in names}}
                    saved = self.join(cards, dict.fromkeys(names, "Carol"), original_speakers={*cards},
                                      remaining_speakers={"Crowd", "Carol", "Bob", "Joe"})
                    self.assertEqual(["Vivian"] * 2, [self.get_heard(saved, "Carol", line) for line in (0, 2)])
                    self.assertEqual(crowd, saved["Crowd"])
            with self.subTest(case=case, already_broken=True):
                # Bob is a group from line 2 too, so Crowd has no voice there anyway. Harriet breaks nothing more.
                cards["Bob"] = {**self.SERENA, "versions": {"both": self.get_group("Joe", "Ann")},
                                "version_timeline": later["version_timeline"]}
                cards["Harriet"] = {**later, "versions": {"both": self.get_group("Joe", "Ann")}}
                saved = self.join({**cards, "Ann": dict(self.SERENA)}, {"Harriet": "Carol", "Zoe": "Carol"},
                                  original_speakers={*cards, "Ann"}, remaining_speakers={"Crowd", "Carol", "Bob", "Joe", "Ann"})
                self.assertEqual("Ryan", self.get_heard(saved, "Carol", 0))
                self.assertEqual("both", saved["Carol"]["version_timeline"][0]["version_id"])

    def test_two_joins_that_fail_one_after_the_other_are_both_undone(self):
        # Carol borrows her voice from Zed, he from Dora, and she from Alice, whose clone is unfinished. One undo is
        # not enough here. The second one must take the other join, not the first join again.
        cards = {"Al": self.get_group(), "Dora": {"alias_of": "Alice"}, "Alice": dict(self.EMPTY_CLONE),
                 "Carol": {"alias_of": "Zed"}, "Zed": {"alias_of": "Dora"}}
        for mapping in ({"Zed": "Carol", "Dora": "Al"}, {"Dora": "Al", "Zed": "Carol"}):
            with self.subTest(mapping=mapping):
                self.assertEqual((cards, 0), review._remapped_voice_config(
                    copy.deepcopy(cards), mapping, original_speakers={*cards}))

    def join_script(self, cards, mapping, speakers, **options):
        """Join the names in a script with one short line for each of `speakers`. -> the cards and the new speakers."""
        rows = [{"speaker": mapping.get(name, name), "text": f"Line number {index}."} for index, name in enumerate(speakers)]
        before = copy.deepcopy(cards)
        saved = self.join(cards, mapping, original_speakers=set(speakers), reviewed_entries=rows,
                          remaining_speakers={row["speaker"] for row in rows}, **options)
        self.assertEqual(before, cards)
        return saved, [row["speaker"] for row in rows]

    def test_undoing_one_join_leaves_a_new_name_the_voice_of_the_other_join(self):
        # #4647 item 1: Dora borrows the unfinished clone of The Crew. Robert has no card. He took the voice of Alice,
        # whose saved voice from line 5 links to a missing card, so Dora would lose hers there. Both joins were undone.
        cards = {"The Crew": dict(self.EMPTY_CLONE), "Dora": {"alias_of": "The Crew"},
                 "Alice": {**self.SERENA, "versions": {"late": {"alias_of": "Missing"}},
                           "version_timeline": [{"from_index": 5, "version_id": "late"}]}}
        for mapping in ({"The Crew": "Robert", "Alice": "Robert"}, {"Alice": "Robert", "The Crew": "Robert"}):
            for speakers in itertools.permutations(("The Crew", "Alice", "Dora")):
                with self.subTest(mapping=mapping, speakers=speakers):
                    saved, _ = self.join_script(cards, mapping, speakers)
                    self.assertEqual("Serena", self.get_heard(saved, "Robert", 0))
                    self.assertEqual((cards["The Crew"], cards["Dora"]), (saved["The Crew"], saved["Dora"]))
            with self.subTest(mapping=mapping, script=False):
                saved = self.join(cards, mapping, original_speakers={*cards}, remaining_speakers={"Robert", "Dora"})
                self.assertEqual("Serena", self.get_heard(saved, "Robert", 0))

    def test_each_group_of_joined_names_keeps_the_card_that_it_needs(self):
        # The case above twice in one review: two joins fail, and neither new name may lose its voice (#4647).
        def get_group(clone, borrower, chosen):
            return {clone: dict(self.EMPTY_CLONE), borrower: {"alias_of": clone},
                    chosen: {**self.SERENA, "versions": {"late": {"alias_of": "Missing"}},
                             "version_timeline": [{"from_index": 5, "version_id": "late"}]}}
        cards = {**get_group("The Crew", "Dora", "Alice"), **get_group("Zed", "Carol", "Bob")}
        saved, _ = self.join_script(cards, {"The Crew": "Robert", "Alice": "Robert", "Zed": "Eve", "Bob": "Eve"}, (*cards,))
        self.assertEqual(("Serena", "Serena"), (self.get_heard(saved, "Robert", 0), self.get_heard(saved, "Eve", 3)))

    def test_a_card_stays_only_if_no_other_line_loses_its_voice(self):
        """The rule of the retry (#4647), with a made-up result for each set of cards that stay."""
        plans = {"": ({"cards": "none"}, 4, {1, 2}, ["Al", "Bob", "Carol"]),
                 "Al": ({"cards": "a line that had a voice loses it"}, 3, {3}, []),
                 "Bob": ({"cards": "the same lines have no voice"}, 3, {1, 2}, []),
                 "Carol": ({"cards": "better"}, 3, {2}, ["Dora"]),
                 "Carol Dora": ({"cards": "best"}, 2, set(), [])}
        with unittest.mock.patch.object(
                cliff_speaker_dedupe, "_get_voice_remap_plan",
                side_effect=lambda cfg, mapping, *, keep_sources, **_: plans[" ".join(sorted(keep_sources - {"Eve"}))]) as plan:
            self.assertEqual(({"cards": "best"}, 2), review._remapped_voice_config({}, {}, keep_sources=["Eve"]))
        self.assertEqual([True] * 5, ["Eve" in call.kwargs["keep_sources"] for call in plan.call_args_list])

    def test_a_card_that_is_no_object_does_not_stop_a_join(self):
        for card in ("Ryan", 5, ["Ryan"]):
            with self.subTest(card=card):
                cards = {"Zed": card, "Al": {"alias_of": "Zed"}}
                self.assertEqual((cards, 0), review._remapped_voice_config(
                    cards, {"Al": "Zed"}, original_speakers={"Al", "Zed"}, remaining_speakers={"Zed"},
                    is_usable=partial(review._is_voice_usable, config={})))
        # A card that stays can also stop on a damaged voice change. The first result is then the best one.
        first = {"cards": "first"}
        with unittest.mock.patch.object(cliff_speaker_dedupe, "_get_voice_remap_plan",
                                        side_effect=[(first, 1, {1}, ["Al"]), ValueError("a damaged voice change")]):
            self.assertEqual((first, 1), review._remapped_voice_config({}, {}))

    def test_a_line_gets_its_voice_back_from_a_card_that_differs_only_in_its_seed(self):
        # The app gives every speaker their own seed. Only a voice that is designed from a description changes with it.
        late = {"versions": {"late": {"alias_of": "Missing"}}, "version_timeline": [{"from_index": 3, "version_id": "late"}]}
        for voice, seed in ((self.RYAN, 7), ({"type": "design", "description": "An old man."}, 3)):
            with self.subTest(voice=voice):
                cards = {"Skipper": {**voice, "seed": 3, **late}, "Captain": {"alias_of": "Skipper"}, "Capt": {**voice, "seed": 7}}
                saved, _ = self.join_script(cards, {"Skipper": "Captain", "Capt": "Captain"}, ("Captain", "Nell", "Capt", "Nell", "Skipper"))
                self.assertEqual([seed] * 2, [self.get_sound(saved, "Captain", line)["seed"] for line in (0, 2)])

    def test_a_line_that_gets_its_voice_back_costs_no_other_line_its_chosen_voice(self):
        # Captain speaks with the voice of Skipper, and from line 7 that one is broken. A card that stays would give
        # Captain a voice there, but it would also replace Dylan on every line before.
        dylan = {**self.RYAN, "voice": "Dylan"}
        for case, late in (("missing card", {"alias_of": "Missing"}), ("missing member", self.get_group("Nell", "Missing"))):
            for capt in (self.UNSET, {**self.SERENA, "voice": "Vivian"}, {"persona_notes": "Old."}):
                cards = {"Skipper": {**dylan, "versions": {"late": late}, "version_timeline": [{"from_index": 7, "version_id": "late"}]},
                         "Captain": {"alias_of": "Skipper"}, "Capt": capt, "Nell": self.SERENA}
                for mapping in ({"Skipper": "Captain", "Capt": "Captain"}, {"Capt": "Captain", "Skipper": "Captain"}):
                    with self.subTest(case=case, capt=capt, mapping=mapping):
                        saved, names = self.join_script(cards, mapping, (
                            "Captain", "Nell", "Skipper", "Nell", "Capt", "Nell", "Captain", "Nell", "Skipper", "Nell", "Captain"))
                        self.assertEqual(["Dylan"] * 4, [self.get_heard(saved, names[line], line) for line in (0, 2, 4, 6)])
                        saved = self.join(cards, mapping, original_speakers={*cards}, remaining_speakers={"Captain", "Nell"})  # no script
                        self.assertEqual("Dylan", self.get_heard(saved, "Captain", 0))
        for case, capt, skipper, captain, speakers, voices in (
                ("a new name", {**self.SERENA, "versions": {"late": {"alias_of": "Missing"}}, "version_timeline": [{"from_index": 5, "version_id": "late"}]},
                 {**dylan, "versions": {"late": {"alias_of": "Missing"}}, "version_timeline": [{"from_index": 3, "version_id": "late"}]},
                 {}, ("Skipper", "Nell", "Capt", "Nell", "Skipper", "Nell", "Skipper"), ["Dylan", "Dylan", None, None]),
                ("a voice that starts later", self.SERENA,
                 {**self.get_group("Missing"), "versions": {"late": dylan}, "version_timeline": [{"from_index": 1, "version_id": "late"}]},
                 {"Captain": {"alias_of": "Skipper"}}, ("Captain", "Nell", "Captain"), [None, "Dylan"]),
                ("the voice of a group member", self.SERENA,
                 {**dylan, "versions": {"late": {"alias_of": "Missing"}}, "version_timeline": [{"from_index": 1, "version_id": "late"}]},
                 {"Captain": {"alias_of": "Skipper"}, "Duo": self.get_group("Nell", "Captain"), "Nell": self.SERENA},
                 ("Duo", "Nell", "Captain"), ["Dylan", None]),
                ("a second chosen voice", dylan,
                 {**dylan, "versions": {"next": {**dylan, "voice": "Eric"}, "late": {"alias_of": "Missing"}},
                  "version_timeline": [{"from_index": 2, "version_id": "next"}, {"from_index": 5, "version_id": "late"}]},
                 {"Captain": {"alias_of": "Skipper"}}, ("Captain", "Nell", "Skipper", "Nell", "Capt", "Nell", "Captain"), ["Dylan", "Eric", "Eric", None])):
            with self.subTest(case=case):
                saved, names = self.join_script({**captain, "Skipper": skipper, "Capt": capt}, {"Skipper": "Captain", "Capt": "Captain"}, speakers)
                self.assertEqual(voices, [self.get_heard(saved, "Captain", line) for line in range(0, len(names), 2)])

    def test_a_line_that_gets_its_voice_back_may_change_the_voice_of_another_line(self):
        def get_late(line, state):
            return {"versions": {"late": state}, "version_timeline": [{"from_index": line, "version_id": "late"}]}

        eric = {**self.RYAN, "voice": "Eric"}
        for case, cards, mapping, speakers, name, voice in (
                ("the speaker had that voice before the join",
                 {"Mary": {"alias_of": "Doc"}, "Doc": eric, "Landlord": {**self.RYAN, **get_late(1, self.EMPTY_CLONE)}},
                 {"Doc": "Landlord"}, ("Mary", "Olga", "Mary"), "Mary", "Eric"),
                ("nobody chose the other voice",
                 {"Smith": {"persona_notes": "Tall.", **get_late(1, {"alias_of": "Missing"})}, "Nell": {**self.SERENA, **get_late(3, self.EMPTY_CLONE)}},
                 {"Smith": "Skipper", "Nell": "Skipper"}, ("Smith", "Olga", "Nell", "Olga", "Smith"), "Skipper", "Serena"),
                ("the other voice starts later and stays",
                 {"Mary": {"alias_of": "Al"}, "Al": eric, "Skipper": {**self.EMPTY_CLONE, **get_late(3, self.SERENA)}},
                 {"Al": "Skipper"}, ("Mary", "Olga", "Mary", "Olga", "Skipper"), "Mary", "Eric")):
            with self.subTest(case=case):
                saved, _ = self.join_script(cards, mapping, speakers)
                self.assertEqual([voice] * 2, [self.get_heard(saved, name, line) for line in (0, 2)])

    def test_a_line_that_gets_its_voice_back_gives_no_person_a_second_voice(self):
        # Mary and MARY are one person. Only Mary speaks after line 5, where the voice of Olga is broken.
        from voice_collisions import get_split_people
        cards = {"Olga": {**self.RYAN, "versions": {"late": self.EMPTY_CLONE}, "version_timeline": [{"from_index": 5, "version_id": "late"}]},
                 "Mary": {"alias_of": "Hill"}, "MARY": {"alias_of": "Dale"}, "Hill": self.SERENA, "Dale": self.SERENA}
        saved, names = self.join_script(cards, {"Hill": "Olga", "Dale": "Olga"},
                                        ("Mary", "Olga", "MARY", "Hill", "Mary", "Dale", "Mary", "Olga"))
        self.assertEqual([], get_split_people(saved, names, names))

        # Here they had two voices before the join too, and only a card that stays gives MARY hers back.
        for field, card in (("ref_audio", {"type": "clone", "ref_text": "Hello."}), ("adapter_path", {"type": "lora"})):
            with self.subTest(field=field):
                cards = {"Mary": self.RYAN, "MARY": {"alias_of": "Doc"}, "Doc": {**card, field: "good"}, "Nell": {**card, field: "gone"}}
                saved, _ = self.join_script(cards, {"Doc": "Nell"}, ("Mary", "MARY"), is_usable=lambda voice, field=field: voice.get(field) != "gone")
                self.assertEqual("good", self.get_sound(saved, "MARY", 1)[field])

    def test_a_line_that_gets_its_voice_back_costs_no_other_line_its_whisper(self):
        # Nell is broken from line 4. Dale speaks with a recording and whispers one line, and one of these two files is gone.
        def get_whisper(recording, *lines):
            return {"delivery_clips": {"whisper": {"ref_audio": "whisper", "ref_text": "Hush.", "sha256": "0", "for_ref_audio": recording}},
                    "delivery_lines": [{"from_index": line, "clip": "whisper"} for line in lines]}

        clone = {"type": "clone", "ref_audio": "dale", "ref_text": "Hello."}
        nell = {**self.SERENA, "versions": {"late": {"alias_of": "Missing"}}, "version_timeline": [{"from_index": 4, "version_id": "late"}]}
        for gone, whisper, voice in (("dale", get_whisper("dale", 2, 4), "whisper"), ("whisper", get_whisper("dale", 0), "dale")):
            with self.subTest(gone=gone):
                cards = {"Dale": {**clone, **whisper}, "Nell": nell, "Mary": {"alias_of": "Dale"}}
                saved, _ = self.join_script(cards, {"Dale": "Captain", "Nell": "Captain"}, ("Dale", "Olga", "Dale", "Olga", "Mary"),
                                            is_usable=lambda card, gone=gone: card.get("ref_audio") != gone)
                saved = resolve_timeline_anchors(saved)
                self.assertEqual([voice] * 2, [self.get_heard(saved, name, line) for name, line in (("Captain", 2), ("Mary", 4))])

        # A whisper is another take of the same voice, so Mary may get one when Captain gets that voice back. But its file must be there.
        cards = {"Doc": clone, "Mary": {"alias_of": "Doc"}, "Al": {**self.EMPTY_CLONE, **get_whisper("dale", 2)},
                 "Nell": {"alias_of": "Missing"}, "Captain": {"alias_of": "Nell"}}
        for gone, voices in (("", ["dale", "whisper"]), ("whisper", [None, "dale"])):
            with self.subTest(gone=gone):
                saved, _ = self.join_script(cards, {"Al": "Captain", "Nell": "Captain", "Doc": "Nell"}, ("Captain", "Olga", "Mary"),
                                            is_usable=lambda card, gone=gone: card.get("ref_audio") != gone)
                saved = resolve_timeline_anchors(saved)
                self.assertEqual(voices, [self.get_heard(saved, name, line) for name, line in (("Captain", 0), ("Mary", 2))])

    def test_a_line_that_gets_its_voice_back_silences_no_line_that_only_the_join_gave_one(self):
        # rose, Hub and Tom link in a loop, so only the join of Hub gives rose and Tom a voice.
        for rose in (self.SERENA, self.UNSET):
            with self.subTest(rose=rose["voice"]):
                cards = {"rose": {"alias_of": "Hub"}, "Hub": {"alias_of": "Tom"}, "Tom": {"alias_of": "rose"}, "Rose": rose,
                         "TOM": {**self.EMPTY_CLONE, "versions": {"old": {"alias_of": "Hub"}}}, "Trio": self.get_group("Kid"), "Kid": self.RYAN}
                saved, names = self.join_script(cards, {"Hub": "Rose", "Trio": "TOM"}, ("rose", "TOM", "rose", "Tom", "Kid", "rose", "Kid", "TOM"))
                self.assertEqual([rose["voice"]] * 4, [self.get_heard(saved, names[line], line) for line in (0, 2, 3, 5)])

    def test_a_line_gets_its_voice_back_wherever_the_saved_book_has_it(self):
        # The voice of Skipper is broken on the last line. Its number changed, or the saved book still has a line that was struck out.
        for case, index, text in (("the line moved", 1, "Yes."), ("struck text", 2, "~~Yes.~~")):
            with self.subTest(case=case), full_uid_index_context({"@2": 2}):
                rows = [{"speaker": speaker, "text": text} for speaker, text in (("Captain", "Hello."), ("Nell", text), ("Captain", "There."))]
                cards = {"Skipper": {**self.RYAN, "versions": {"late": {"alias_of": "Missing"}},
                                     "version_timeline": [{"from_index": index, "from_uid": "@2", "version_id": "late"}]},
                         "Captain": {"alias_of": "Skipper"}, "Capt": {**self.RYAN, "seed": 7}, "Nell": self.SERENA}
                saved = self.join(cards, {"Skipper": "Captain", "Capt": "Captain"}, original_speakers={*cards},
                                  remaining_speakers={"Captain", "Nell"}, reviewed_entries=rows)
                self.assertEqual(["Ryan"] * 2, [self.get_heard(saved, "Captain", line) for line in (0, 2)])

    def test_a_card_is_checked_for_the_kind_of_voice_that_it_has(self):
        # A card can keep the recording of a kind of voice that it no longer has, and here that file is gone.
        gone = {**self.CLONE, "ref_audio": "/gone.wav"}
        cards = {"Al": gone, "Bob": {**gone, **self.RYAN}}
        for names in (("Al", "Bob"), ("Bob", "Al")):
            with self.subTest(names=names):
                saved, _ = self.join_script(cards, dict.fromkeys(names, "Captain"), names, is_usable=partial(review._is_voice_usable, config={}))
                self.assertEqual("Ryan", self.get_sound(saved, "Captain", 0)["voice"])
        # The first member of the group has no text or no description, so generation would refuse the group.
        design = {"type": "design", "description": "An old man.", "seed": 1}
        for voice, field in ((self.CLONE, "ref_text"), (design, "description")):
            with self.subTest(field=field):
                cards = {"Crew": self.get_group("Al", "Bob"), "Dora": {**self.UNSET, "persona_notes": "Patient."}, "Al": {**voice, field: ""}, "Bob": voice}
                saved, _ = self.join_script(cards, dict.fromkeys(("Crew", "Dora"), "The Crew"), ("Dora", "Crew", "Al", "Bob"))
                self.assertEqual("Aiden", self.get_heard(saved, "The Crew", 0))

    def test_a_card_stays_only_if_every_line_can_be_compared(self):
        cards = {"Skipper": {**self.RYAN, "versions": {"late": {"alias_of": "Missing"}}, "version_timeline": [{"from_index": 3, "version_id": "late"}]},
                 "Captain": {"alias_of": "Skipper"}, "Capt": {**self.RYAN, "seed": 7}, "Nell": self.SERENA}

        def get_captain(nell):
            saved, _ = self.join_script({**cards, "Nell": nell}, {"Skipper": "Captain", "Capt": "Captain"}, ("Captain", "Nell", "Capt", "Nell", "Skipper"))
            return [self.get_heard(saved, "Captain", line) for line in (0, 2, 4)]

        # Generation reports a damaged voice change to its own speaker. It does not matter to Captain.
        for point in ({"from_index": "soon", "version_id": "late"}, "late"):
            with self.subTest(point=point):
                self.assertEqual(["Ryan"] * 3, get_captain({**self.SERENA, "version_timeline": [point]}))
        # Otherwise nobody knows whether the card that stays costs another line its voice.
        with unittest.mock.patch.object(cliff_speaker_dedupe, "_get_take_change_lines", side_effect=ValueError("a damaged voice change")):
            self.assertEqual(["Ryan", "Ryan", None], get_captain(self.SERENA))

    def test_a_failed_join_undoes_as_few_other_joins_as_possible(self):
        """#4599: the retry of #4647 repairs the casts of these tests too, so here the first plan must be right."""
        plan = cliff_speaker_dedupe._get_voice_remap_plan
        with unittest.mock.patch.object(
                cliff_speaker_dedupe, "_get_voice_remap_plan", side_effect=lambda *args, **options: (*plan(*args, **options)[:3], [])):
            for test in (self.test_a_failed_join_into_one_spelling_leaves_the_join_of_the_other_spelling,
                         self.test_a_failed_join_leaves_a_join_into_a_speaker_whose_voice_it_borrows,
                         self.test_a_failed_join_leaves_a_joined_speaker_whose_new_name_has_no_card,
                         self.test_a_failed_join_leaves_the_link_of_another_joined_speaker,
                         self.test_a_join_that_fails_does_not_cost_another_joined_speaker_the_voice):
                with self.subTest(test=test.__name__):
                    test()

    def test_a_join_does_not_take_the_voice_that_another_joined_speaker_borrows(self):
        late = {"from_index": 2, "version_id": "late"}
        for case, cards, mapping, speakers, name, voice in (
                # The Crew borrows from Al and becomes Robert. The clone of Carol has no recording from line 2.
                ("the link leads to a broken card",
                 {"Al": self.SERENA, "The Crew": {"alias_of": "Al"},
                  "Carol": {**self.RYAN, "versions": {"late": self.EMPTY_CLONE}, "version_timeline": [late]}},
                 {"Al": "Carol", "The Crew": "Robert"}, ("Al", "Bob", "The Crew"), "Robert", "Serena"),
                # Alice borrows from Mr Snow. The voice of Zed links to Carol from line 2, and she has no card.
                ("a borrower stops the join",
                 {"Zed": {**self.UNSET, "versions": {"late": {"alias_of": "Carol"}}, "version_timeline": [late]},
                  "Alice": {"alias_of": "Mr Snow"}, "Mr Snow": self.UNSET},
                 {"Mr Snow": "The Crew", "Zed": "The Crew"}, ("Zed", "Carol", "Mr Snow"), "The Crew", "Aiden"),
                # The group of ALICE has Dora and Al. Al has an unfinished clone, and he can't become a group too.
                ("a group stops the join",
                 {"ALICE": self.get_group("Dora", "Al"), "Al": self.EMPTY_CLONE, "Bob": {**self.RYAN, "voice": "Dylan"},
                  "Zed": self.get_group("Dora"), "Dora": {**self.UNSET, "seed": 42}},
                 {"Dora": "AL", "Zed": "Al", "Bob": "Al"}, ("ALICE", "Zed", "Bob", "Dora", "Al"), "Al", "Dylan"),
                # AL links to the group of Bob, and Bob's only member is a group too. The join of Robert leaves AL no card.
                ("the link goes another way",
                 {"Robert": self.get_group("AL"), "Bob": self.get_group("Robert"), "AL": {"alias_of": "Bob"}, "Alice": self.SERENA},
                 {"Alice": "AL", "Bob": "AL", "Robert": "Dora"}, ("AL", "Bob", "Alice", "Robert"), "AL", "Serena"),
                # The Crew borrows from Bob, and the only join gives the lines of Bob to a clone without a recording.
                ("a single join",
                 {"Bob": self.RYAN, "The Crew": {"alias_of": "Bob"},
                  "Alice": {**self.EMPTY_CLONE, "versions": {"late": {"alias_of": "The Crew"}}, "version_timeline": [late]}},
                 {"Bob": "ALICE"}, ("The Crew", "Bob"), "The Crew", "Ryan")):
            with self.subTest(case=case):
                saved, names = self.join_script(cards, mapping, speakers)
                for line, speaker in enumerate(names):
                    if speaker == name:
                        self.assertEqual(voice, self.get_heard(saved, speaker, line), line)

    def test_a_review_tries_other_joins_only_for_a_line_that_lost_its_voice(self):
        """A long book must not pay for one more plan per joined name if no other card can help."""
        both = {"Al": "Alice", "Bob": "Alice"}
        for case, cards, mapping, speakers, options in (
                ("the chosen voice was broken before",
                 {"Alice": self.get_group("Missing"), "Al": self.SERENA, "Bob": self.RYAN}, both, ("Al", "Bob", "Alice"), {}),
                ("nobody had a voice", {"Al": {"alias_of": "Missing"}}, both, ("Al", "Alice", "Bob"), {}),
                ("the voice is that of another join", {"Dora": self.SERENA, "Al": self.SERENA},
                 {"Al": "Carol", "Bob": "Zed"}, ("Dora", "Al", "Bob"), {}),
                ("no line comes after the change that is broken",
                 {"Alice": {"alias_of": "Carol", "versions": {"late": {"alias_of": "Alice"}},
                            "version_timeline": [{"from_index": 5, "version_id": "late"}]},
                  "Al": self.SERENA, "Carol": self.EMPTY_CLONE, "Bob": self.RYAN}, both, ("Al", "Bob", "Dora"), {}),
                ("both cards stay already", {"Al": self.EMPTY_CLONE, "Bob": self.RYAN}, {"Al": "Alice", "Bob": "AL"},
                 ("Bob", "Al"), {"keep_sources": ["Al", "Bob"]})):
            with self.subTest(case=case), unittest.mock.patch.object(
                    cliff_speaker_dedupe, "_get_voice_remap_plan", wraps=cliff_speaker_dedupe._get_voice_remap_plan) as plan:
                self.join_script(cards, mapping, speakers, **options)
                self.assertEqual(1, plan.call_count)

    def test_a_damaged_voice_change_does_not_stop_a_join(self):
        cards = {"Alice": {**self.SERENA, "version_timeline": [{"from_index": "x", "version_id": "late"}]}, "Al": self.RYAN}
        self.assertEqual({"Alice": cards["Alice"]}, self.join_script(cards, {"Al": "Alice"}, ("Bob", "Al", "Alice"))[0])

    def test_a_failed_join_leaves_the_join_of_a_name_that_only_borrows_from_its_source(self):
        # #4647: Dora can't join Al, so Zed can't join him either. Alice and Eve have nothing to do with that.
        cards = {"Al": dict(self.EMPTY_CLONE), "Alice": dict(self.RYAN), "Carol": {"alias_of": "Alice"},
                 "Dora": dict(self.SERENA), "Zed": self.get_group("Dora", "Bob")}
        names = {*cards, "Bob", "Eve"}
        saved, moved = review._remapped_voice_config(
            copy.deepcopy(cards), {"Eve": "Carol", "Dora": "Al", "Alice": "Zed"},
            original_speakers=names, remaining_speakers=names - {"Eve", "Dora", "Alice"})
        self.assertEqual((2, "Serena"), (moved, self.get_heard(saved, "Al", 0)))

    @example([{"type": "clone", "voice": ""}, {"alias_of": "Al"}, {"type": "custom", "voice": "Ryan", "seed": 1}], True)
    @given(st.lists(st.sampled_from([
        {"type": "clone", "voice": ""}, {"alias_of": "Al"}, {"alias_of": "Alice"}, {"type": "ensemble", "members": ["Al", "Alice"]},
        {"type": "ensemble", "members": ["Bob"]}, {"type": "custom", "voice": "Ryan", "seed": 1}]), min_size=3, max_size=3),
        st.booleans())
    def test_a_new_name_always_gets_the_voice_that_one_of_its_joined_names_has(self, others, has_late_break):
        """Rule (#4647): Alice has a voice of her own on the first line, so Robert has one there, whoever joins with her."""
        alice = {**self.SERENA, **({"versions": {"late": {"alias_of": "Missing"}},
                                    "version_timeline": [{"from_index": 3, "version_id": "late"}]} if has_late_break else {})}
        cards = {"Al": others[0], "Dora": others[1], "Bob": others[2], "Alice": alice}

        def has_voice(voices, speaker, line):
            heard = self.get_heard(voices, speaker, line)
            return all(heard) if isinstance(heard, list) else bool(heard)

        for mapping in ({"Al": "Robert", "Alice": "Robert"}, {"Al": "Robert", "Alice": "Robert", "Bob": "Robert"}):
            speakers = ("Al", "Dora", "Bob", "Alice", "Dora")
            saved, names = self.join_script(cards, mapping, speakers)
            for line, (old, new) in enumerate(zip(speakers, names, strict=True)):
                if new == "Robert" and line < 3 or new == "Dora" and has_voice(cards, old, line):
                    self.assertTrue(has_voice(saved, new, line), (new, line, saved))

    @example(True, "clone", False)
    @example(True, "ensemble", True)
    @example(False, "lora", False)
    @given(st.booleans(), st.sampled_from(["clone", "ensemble", "lora"]), st.booleans())
    def test_unfinished_or_sibling_default_card_never_silences_working_exact_join(
            self, has_late_break, empty_kind, sibling_default):
        """Property (#4246): an unfinished target or unborrowed sibling default yields to a working join."""
        empty = {
            "clone": {"type": "clone", "ref_audio": "", "ref_text": "", "seed": 5},
            "ensemble": {"type": "ensemble", "members": []},
            "lora": {"type": "lora", "adapter_id": "", "adapter_path": ""},
        }[empty_kind]
        bob = (
            {**self.SERENA, "versions": {"late": dict(empty)},
             "version_timeline": [{"from_index": 3, "version_id": "late"}]}
            if has_late_break else dict(self.SERENA)
        )
        if sibling_default:
            cards = {"Carol": dict(self.UNSET), "CAROL": dict(self.UNSET), "Bob": bob}
        else:
            cards = {"CAROL": dict(empty), "Bob": bob}
        before = copy.deepcopy(cards)
        saved = self.join(cards, {"Bob": "Carol"},
                          original_speakers={"CAROL", "Bob"},
                          remaining_speakers={"CAROL", "Carol"})
        self.assertEqual(before, cards)
        if sibling_default and has_late_break:
            # Working default target does not accept a partly broken joining card.
            self.assertEqual("Aiden", self.get_heard(saved, "Carol", 0))
            self.assertEqual("Aiden", self.get_heard(saved, "CAROL", 0))
        else:
            self.assertEqual("Serena", self.get_heard(saved, "Carol", 0))
            self.assertEqual("Serena", self.get_heard(saved, "CAROL", 0))


if __name__ == '__main__':
    unittest.main()

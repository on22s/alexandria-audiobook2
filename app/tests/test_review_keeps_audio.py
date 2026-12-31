"""A review that joins character spellings keeps finished audio iff sound and settings match (#3753).

Exercises `_remapped_voice_config`, `get_publication_plan`, `publish_controlled_script_edit`,
crash-recovery rollback, old saved layouts/cards, and the real `/api/review_script` route
with a stand-in model and real audio files on disk. All text and voices are synthetic.
"""
import contextlib
import copy
from functools import partial
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import book_state_transaction as books
import core
from audio_take_history import AudioTakeHistory
from project import ProjectManager, group_into_chunks
from pronunciation import get_occurrence_pronunciation_candidates
import publication_chunks
import review_script
import cliff_speaker_dedupe
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from timeline_anchors import TIMELINE_KEYS, resolve_timeline_anchors
from routers.editor import _refuse_unusable_voices
from routers import script as script_routes
from routers import voices as voice_routes
import script_selection_binding as binding
from speech_policy import SIGNS_OF_3768
from speech_verification_receipt import get_speech_verification_chunk_digest
from take_publication import get_receipt_voice_digest
from take_retention import make_retained_take
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from tests.test_generation_model_binding import config as gen_config
from tests.test_support import intercept_book_publications
from tts import (get_chunk_render_voice_selection, get_ensemble_member_names, get_voice_alias,
                 get_voice_config_for_version, resolve_flat_ensemble_members)
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


PRESET = {"type": "custom", "voice": "Ryan", "seed": 42}
SERENA = {"type": "custom", "voice": "Serena", "seed": 42}
CLONE = {"type": "clone", "ref_audio": "designed_voices/alice.wav", "ref_text": "Sample line.", "seed": 42}
DESIGN = {"type": "design", "description": "Warm, steady voice.", "seed": 42}
LORA = {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 42}


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")


class ReviewKeepsAudioCase(unittest.TestCase):
    def seed_book(self, entries, voices, *, layout=None, config_override=None, modify_rows=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / "source.txt"
        source.write_bytes(" ".join(row["text"] for row in entries).encode("utf-8"))
        script_path = root / "annotated_script.json"
        script_path.write_bytes(encode(entries))
        cfg = gen_config()
        if config_override:
            cfg.update(config_override)
        (root / "config.json").write_bytes(encode(cfg))
        (root / "state.json").write_bytes(encode({
            "active_book_id": "reviewkeep-fixture",
            "book_generation": "gen-1",
            "input_file_path": str(source),
            "script_generation_run_id": "f" * 32,
            "script_generation_base_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
        }))
        selection = binding.capture_generation_selection(str(root), str(source))
        (root / binding.BINDING_NAME).write_bytes(encode(binding.make_script_selection_binding(
            selection["book_token"], selection["source_sha256"],
            script_path.read_bytes(), source_path=str(source),
        )))
        manager = ProjectManager(str(root))
        voices_path = Path(manager.voice_config_path)
        voices_path.write_bytes(encode(voices))
        if layout:
            with patch("project.group_into_chunks", partial(group_into_chunks, **layout)):
                rows = manager.load_chunks()
        else:
            rows = manager.load_chunks()
        audio_by_path = {}
        for index, row in enumerate(rows):
            rel = f"voicelines/{row['uid']}.wav"
            payload = f"RIFF-SYNTH-{index}-{row['speaker']}-{row['uid']}".encode("utf-8")
            (root / rel).write_bytes(payload)
            audio_by_path[rel] = payload
            row.update(status="done", audio_path=rel, audio_revision=f"{index + 1:032x}", take=1)
            row["_retained_take"] = make_retained_take(root, row)
        if modify_rows:
            modify_rows(root, rows, selection["book_token"])
        manager.save_chunks(rows)
        return SimpleNamespace(
            root=root,
            source=source,
            script_path=script_path,
            voices_path=voices_path,
            manager=manager,
            token=selection["book_token"],
            rows=manager.load_chunks(),
            audio_by_path=audio_by_path,
        )

    def publish_review(self, book, after_entries, mapping=None, *, keep_sources=()):
        remapper = (
            (lambda cfg, m: review_script._remapped_voice_config(cfg, m, keep_sources=keep_sources))
            if keep_sources else review_script._remapped_voice_config
        )
        kwargs = {}
        if mapping is not None:
            kwargs = {
                "voice_config_path": str(book.voices_path),
                "voice_mapping": mapping,
                "remap_voice_config": remapper,
            }
        binding.publish_controlled_script_edit(
            str(book.root), book.script_path.read_bytes(), encode(after_entries), **kwargs,
        )
        return ProjectManager(str(book.root)).load_chunks()

    def assert_kept(self, book, after_row, old_row, expected_speaker):
        self.assertEqual("done", after_row["status"])
        self.assertEqual(old_row["uid"], after_row["uid"])
        self.assertEqual(expected_speaker, after_row["speaker"])
        self.assertEqual(old_row["audio_path"], after_row["audio_path"])
        actual_bytes = (book.root / after_row["audio_path"]).read_bytes()
        self.assertEqual(book.audio_by_path[old_row["audio_path"]], actual_bytes)

    def assert_reset(self, after_row, old_rows):
        self.assertEqual("pending", after_row["status"])
        self.assertIsNone(after_row["audio_path"])
        self.assertNotIn(after_row["uid"], {row["uid"] for row in old_rows})


class ReviewMergePositiveTests(ReviewKeepsAudioCase):
    def setUp(self):
        self.before = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Al", "text": "The train arrived on time."},
        ]
        self.after = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Alice", "text": "The train arrived on time."},
        ]

    def test_a_loop_of_the_joined_speaker_does_not_keep_audio_in_the_default_voice(self):
        # Nobody chose a voice for Alice. Ally speaks as Serena, until a change links her to Dora, who is linked to Ally (#4438).
        before = [{"speaker": name, "text": f"The train number {line} came."} for line, name in enumerate(("Ally", "Bob", "Alice", "Bob", "Alice"))]
        after = [{**row, "speaker": "Alice" if row["speaker"] == "Ally" else row["speaker"]} for row in before]
        default = {"type": "custom", "voice": "Aiden", "seed": "-1", "voice_status": "unassigned"}
        for label, base, first in (("the default voice is below her voice", default, 0), ("an earlier voice is below her voice", PRESET, 1)):
            with self.subTest(label):
                book = self.seed_book(before, {"Alice": default, "Bob": PRESET, "Dora": {"alias_of": "Ally"}, "Ally": {
                    **base, "versions": {"new": SERENA, "loop": {"alias_of": "Dora"}},
                    "version_timeline": [{"from_index": first, "version_id": "new"}, {"from_index": 2, "version_id": "loop"}]}})
                rows = self.publish_review(book, after, {"Ally": "Alice"})
                voices = json.loads(book.voices_path.read_bytes())
                heard = [get_chunk_render_voice_selection(voices, "Alice", {}, line)[1]["Alice"]["voice"] for line in range(5)]
                self.assertEqual([*[base["voice"]] * first, *["Serena"] * (5 - first)], heard)
                for line, (old, new) in enumerate(zip(book.rows, rows, strict=True)):
                    if before[line]["speaker"] == "Alice":
                        self.assert_reset(new, book.rows)
                    else:
                        self.assert_kept(book, new, old, after[line]["speaker"])

    @example("ALICE", "Al", CLONE, SERENA)
    @example("Alice", "AL", None, SERENA)
    @example("Alice", "Al", None, None)
    @example(" ÁLICE. ", "Al!", PRESET, PRESET)
    @example("ALICE", "AL", PRESET, {**PRESET, "seed": 43})
    @given(st.sampled_from(["Alice", "ALICE", " ÁLICE. ", "A\u0301lice"]),
           st.sampled_from(["Al", "AL", "ál", " Al! "]),
           st.sampled_from([None, CLONE, PRESET, SERENA]),
           st.sampled_from([None, CLONE, PRESET, SERENA]))
    def test_join_keeps_the_saved_voice_and_only_matching_audio(self, target, source, alice, al):
        """A script spelling must not shadow a saved card or change which lines need a new take (#3971)."""
        voices = {"Bob": PRESET}
        if alice:
            voices[target] = alice
        if al:
            voices[source] = al
        book = self.seed_book(self.before, voices)
        rows = self.publish_review(book, self.after, {"Al": "Alice"})
        saved = json.loads(book.voices_path.read_bytes())
        winner = alice or al
        key = target if alice else "Alice"
        self.assertEqual({"Bob": PRESET, **({key: winner} if winner else {})}, saved)
        speaker, cards, _ = get_chunk_render_voice_selection(saved, "Alice", rows[0], 0)
        self.assertEqual((key, winner), (speaker, cards.get(speaker)))
        self.assert_kept(book, rows[1], book.rows[1], "Bob")
        for index, old_voice in ((0, alice), (2, al)):
            if old_voice == winner:
                self.assert_kept(book, rows[index], book.rows[index], "Alice")
            else:
                self.assert_reset(rows[index], book.rows)

    @example("Alice", "Álice", "Al", False)
    @example("Alice", "Álice", "ÁL", False)
    @example("ALICE", "Álice", "Al", True)
    @given(st.sampled_from(["Alice", "ALICE", "ÁLICE", "Alice."]),
           st.sampled_from(["Álice", "alice", "ALICE", "A\u0301lice"]),
           st.sampled_from(["Al", "AL", "ÁL"]),
           st.booleans())
    def test_a_shared_source_and_destination_keep_the_other_spellings_voices(
            self, target, other, source, second_join):
        """A join cannot split Alice's shared voice, even if another join has no card to move."""
        unassigned = {"type": "custom", "voice": "Aiden", "seed": -1}
        cards = {target: unassigned, source: SERENA}
        mapping = {"Al": "Alice"}
        if second_join:
            mapping["Ally"] = other
        saved, _ = review_script._remapped_voice_config(
            cards, mapping, remaining_speakers={"Alice", other, "Ál"})
        _refuse_unusable_voices([{"speaker": name} for name in ("Alice", other, "Ál")], [0, 1, 2], voices=saved)
        # An exact join replaces the unassigned voice for everyone who used that card.
        winner = SERENA if source == "Al" and target == "Alice" else unassigned
        for name, expected in (("Alice", winner), (other, winner), ("Ál", SERENA)):
            key, voices, _ = get_chunk_render_voice_selection(saved, name, {}, 0)
            self.assertEqual(expected, voices.get(key))

    @example("ALICE", "alice", "Alice", False, False)
    @example("ALICE", "Álice", "Alice", False, False)
    @example("JOSE", "Jose", "José", True, True)
    @given(st.sampled_from(["ALICE", "ÁLICE"]), st.sampled_from(["alice", "Álice"]),
           st.sampled_from(["Alice", "álice"]), st.booleans(), st.booleans())
    def test_joined_spellings_still_resolve_after_the_last_card_moves(self, chosen, other, root, reverse, both):
        """Whether the join names one or both cards, the chosen clone must reach the renderer."""
        unset = {"type": "custom", "voice": "Aiden", "seed": -1}
        cards = {chosen: CLONE, other: unset}
        names = [chosen, other] if both else [chosen]
        if reverse:
            names.reverse()
        saved, moved = review_script._remapped_voice_config(cards, dict.fromkeys(names, root), remaining_speakers={root})
        self.assertEqual(saved != cards, bool(moved))
        key, voices, _ = get_chunk_render_voice_selection(saved, root, {}, 0)
        self.assertEqual(CLONE, voices.get(key))
        _refuse_unusable_voices([{"speaker": root}], [0], voices=saved)

    @given(st.sampled_from(["Carol", "CAROL", "Cárol", "Carol.", "Car Ol"]),
           st.sampled_from(["Al", "AL"]), st.booleans())
    def test_two_joins_share_a_voice_only_for_the_same_new_person(self, other, source, reverse):
        cards = {source: SERENA, "Alice": PRESET}
        pairs = [("Al", "Carol"), ("Alice", other)]
        if reverse:
            pairs.reverse()
        saved, _ = review_script._remapped_voice_config(
            cards, dict(pairs), original_speakers={"Al", "Alice"}, remaining_speakers={"Carol", other})
        rows = [{"speaker": name} for _, name in pairs]
        _refuse_unusable_voices(rows, [0, 1], voices=saved)
        for index, (old, name) in enumerate(pairs):
            chosen = pairs[0][0] if other in ("Carol", "CAROL", "Cárol") else old
            key, voices, _ = get_chunk_render_voice_selection(saved, name, rows[index], index)
            self.assertEqual(SERENA if chosen == "Al" else PRESET, voices.get(key))

    @example("ALICE", "Al", {"alias_of": "Reader"}, None)
    @example("Alice", "AL", {"type": "custom", "voice": "Aiden", "seed": -1}, "scheduled")
    @given(st.sampled_from(["ALICE", "ÁLICE", "alice"]), st.sampled_from(["Al", "AL", "Ál"]),
           st.sampled_from([None, SERENA, {"type": "custom", "voice": "Aiden", "seed": -1}, {"alias_of": "Reader"}, {"alias_of": "Alice"}]),
           st.sampled_from([None, "saved", "scheduled"]))
    def test_a_line_that_spoke_before_the_join_still_speaks(self, target, source, alice, change):
        """Al spoke on every line, so no card of Alice under another spelling may leave a line without a voice."""
        al = {**PRESET, **({"versions": {"later": {"alias_of": target}}} if change else {}),
              **({"version_timeline": [{"from_index": 2, "version_id": "later"}]} if change == "scheduled" else {})}
        cards = {source: al, **({target: alice} if alice else {})}
        if any(not self.get_voice(cards, "Al", index) for index in range(4)):
            return  # Al had no voice on a line, so the join has nothing to keep there.
        saved, _ = review_script._remapped_voice_config(cards, {"Al": "Alice"}, remaining_speakers={"Alice"})
        for index in range(4):
            self.assertTrue(self.get_voice(saved, "Alice", index), (index, saved))

    @staticmethod
    def get_voice(cards, speaker, index):
        try:
            key, voices, _ = get_chunk_render_voice_selection(cards, speaker, {}, index)
        except ValueError:  # links that form a loop
            return None
        return voices.get(key)

    @example("Alice", "Álice", "Al", "link")
    @example("ALICE", "Alice.", "AL", "saved group")
    @example("ALICE", "alice", "AL", "link to a group")
    @example("ALICE", "Álice", "Al", "waits for Alice")
    @given(st.sampled_from(["Alice", "ALICE", "ÁLICE"]), st.sampled_from(["alice", "Álice", "Alice."]),
           st.sampled_from(["Al", "AL", "Ál"]),
           st.sampled_from(["link", "saved link", "saved group", "link to a group", "waits for Alice"]))
    def test_no_saved_card_names_a_card_that_the_join_removed(self, target, other, source, shape):
        """Every spelling and saved version still has a voice, even before a version has a schedule."""
        group = {"type": "ensemble", "members": [source, "Bob"]}
        saved_state = {"saved link": {"alias_of": source}, "saved group": group, "link to a group": {"alias_of": "Choir"}}
        own = {"link": {"alias_of": source}, "waits for Alice": {"alias_of": "Alice" if target != "Alice" else source}}
        cards = {target: own.get(shape) or {**CLONE, "versions": {"later": saved_state[shape]}},
                 source: SERENA, "Bob": PRESET, "Choir": group}
        saved, _ = review_script._remapped_voice_config(cards, {"Al": "Alice"}, remaining_speakers={"Alice", other, "Bob"})
        removed = cards.keys() - saved.keys()
        for card in saved.values():
            for state in (card, *card.get("versions", {}).values()):
                self.assertNotIn(get_voice_alias(state), removed)
                self.assertTrue(removed.isdisjoint(get_ensemble_member_names(state)))
        _refuse_unusable_voices([{"speaker": name} for name in ("Alice", other)], [0, 1], voices=saved)
        for speaker in ("Alice", other):
            key, voices, _ = get_chunk_render_voice_selection(saved, speaker, {}, 0)
            expected = SERENA if shape in own else CLONE
            self.assertEqual(expected, {field: voices[key][field] for field in expected})
        if "group" in shape:
            key = next(name for name in saved if "versions" in saved[name])
            chosen = {**saved, key: {**saved[key], "version_timeline": [{"from_index": 0, "version_id": "later"}]}}
            key, voices, _ = get_chunk_render_voice_selection(chosen, "Alice", {}, 0)
            self.assertEqual([SERENA, PRESET], [voices[name] for name in resolve_flat_ensemble_members(voices, voices[key])])

    @example("AL", 2, False)
    @example("Al", 1, True)
    @given(st.sampled_from(["Al", "AL", "Ál"]), st.integers(min_value=1, max_value=6), st.booleans())
    def test_a_borrowed_voice_follows_the_linked_cards_changes(self, source, line, indirect):
        """A version links to a whole voice, including its later settings."""
        link = {"alias_of": source}
        borrowed = {"alias_of": "Reader"} if indirect else link
        cards = {"ALICE": {**PRESET, "versions": {"borrowed": borrowed},
                           "version_timeline": [{"from_index": 0, "version_id": "borrowed"}]},
                 source: {**SERENA, "versions": {"later": PRESET},
                          "version_timeline": [{"from_index": line, "version_id": "later"}]}}
        if indirect:
            cards["Reader"] = link
        saved, _ = review_script._remapped_voice_config(cards, {"Al": "Alice"})
        for index, expected in ((line - 1, SERENA), (line, PRESET)):
            key, voices, _ = get_chunk_render_voice_selection(saved, "Alice", {}, index)
            self.assertEqual(expected["voice"], voices[key]["voice"])

    def test_saved_review_moves_a_legacy_card_with_its_voice_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder, "scripts")
            directory.mkdir()
            script = directory / "book.json"
            voices = directory / "book.voice_config.json"
            script.write_bytes(encode(self.before))
            card = {"voice": "Ryan", "versions": {"later": SERENA},
                    "version_timeline": [{"from_index": 2, "version_id": "later"}]}
            voices.write_bytes(encode({"AL": card, "Bob": CLONE}))
            moved = binding.publish_saved_script_edit(
                folder, str(directory), str(script), script.read_bytes(), encode(self.after),
                voice_config_path=str(voices), voice_mapping={"Al": "Alice"},
                remap_voice_config=review_script._remapped_voice_config)
            self.assertEqual(1, moved)
            self.assertEqual(self.after, json.loads(script.read_bytes()))
            saved = json.loads(voices.read_bytes())
            self.assertEqual({"Alice": card, "Bob": CLONE}, saved)
            for index, expected in ((0, "Ryan"), (2, "Serena")):
                speaker, cards, _ = get_chunk_render_voice_selection(saved, "Alice", self.after[index], index)
                self.assertEqual(expected, cards[speaker]["voice"])

    def test_stale_ref_text_empty_style_and_identical_cards_keep_all_audio(self):
        cases = {
            "stale ref_text": {**PRESET, "ref_text": "leftover clone text", "ref_audio": "old.wav"},
            "empty styles": {**PRESET, "character_style": "", "default_style": ""},
            "identical cards": dict(PRESET),
            "string seed and missing type": {"voice": "Ryan", "seed": "42"},
        }
        for label, al_card in cases.items():
            with self.subTest(label):
                book = self.seed_book(self.before, {"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": al_card})
                rows = self.publish_review(book, self.after, {"Al": "Alice"})
                self.assert_kept(book, rows[0], book.rows[0], "Alice")
                self.assert_kept(book, rows[1], book.rows[1], "Bob")
                self.assert_kept(book, rows[2], book.rows[2], "Alice")
                voices = json.loads(book.voices_path.read_text(encoding="utf-8"))
                self.assertEqual(PRESET, voices["Alice"])
                self.assertNotIn("Al", voices)

    def test_lora_and_builtin_lora_merge_keeps_audio(self):
        book = self.seed_book(
            self.before,
            {"Alice": dict(LORA), "Bob": dict(SERENA), "Al": {**LORA, "type": "builtin_lora", "adapter_id": "alt"}},
        )
        rows = self.publish_review(book, self.after, {"Al": "Alice"})
        for index, expected in ((0, "Alice"), (1, "Bob"), (2, "Alice")):
            self.assert_kept(book, rows[index], book.rows[index], expected)

    def test_non_ascii_and_cjk_speaker_merges_keep_audio(self):
        before = [
            {"speaker": "アリス", "text": "朝の駅で待っていた。"},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "アリ", "text": "列車は時間通りに着いた。"},
            {"speaker": "José", "text": "Buenos días."},
            {"speaker": "Bob", "text": "Another pause."},
            {"speaker": "Pepe", "text": "Hasta pronto."},
        ]
        after = [
            {"speaker": "アリス", "text": "朝の駅で待っていた。"},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "アリス", "text": "列車は時間通りに着いた。"},
            {"speaker": "José", "text": "Buenos días."},
            {"speaker": "Bob", "text": "Another pause."},
            {"speaker": "José", "text": "Hasta pronto."},
        ]
        voices = {
            "アリス": dict(PRESET),
            "アリ": {**PRESET, "ref_text": "stale"},
            "José": dict(SERENA),
            "Pepe": {**SERENA, "character_style": ""},
            "Bob": dict(PRESET),
        }
        book = self.seed_book(before, voices)
        rows = self.publish_review(book, after, {"アリ": "アリス", "Pepe": "José"})
        for index, expected in ((0, "アリス"), (1, "Bob"), (2, "アリス"), (3, "José"), (4, "Bob"), (5, "José")):
            self.assert_kept(book, rows[index], book.rows[index], expected)

    def test_chain_a_to_b_to_c_keeps_all_same_sound_lines(self):
        before = [
            {"speaker": "A", "text": "First line."},
            {"speaker": "Bob", "text": "Break one."},
            {"speaker": "B", "text": "Second line."},
            {"speaker": "Bob", "text": "Break two."},
            {"speaker": "C", "text": "Third line."},
        ]
        after = [
            {"speaker": "C", "text": "First line."},
            {"speaker": "Bob", "text": "Break one."},
            {"speaker": "C", "text": "Second line."},
            {"speaker": "Bob", "text": "Break two."},
            {"speaker": "C", "text": "Third line."},
        ]
        for mapping in ({"A": "B", "B": "C"}, {"B": "C", "A": "B"}):
            with self.subTest(mapping=mapping):
                book = self.seed_book(
                    before,
                    {"A": dict(PRESET), "B": {**PRESET, "ref_text": "stale"}, "C": dict(PRESET), "Bob": dict(SERENA)},
                )
                rows = self.publish_review(book, after, mapping)
                for index, expected in ((0, "C"), (1, "Bob"), (2, "C"), (3, "Bob"), (4, "C")):
                    self.assert_kept(book, rows[index], book.rows[index], expected)

    def test_alias_and_reverse_alias_and_ensemble_merges_keep_audio(self):
        # 1. Al is alias_of Alice: Alice must NOT gain alias_of: Alice cycle.
        book1 = self.seed_book(
            self.before,
            {"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": {"alias_of": "Alice", "seed": -1}},
        )
        rows1 = self.publish_review(book1, self.after, {"Al": "Alice"})
        for index, expected in ((0, "Alice"), (1, "Bob"), (2, "Alice")):
            self.assert_kept(book1, rows1[index], book1.rows[index], expected)
        voices1 = json.loads(book1.voices_path.read_text(encoding="utf-8"))
        self.assertNotIn("alias_of", voices1["Alice"])

        # 2. Alice is alias_of Al: Alice inherits Al's voice and drops dangling alias_of.
        book2 = self.seed_book(
            self.before,
            {"Alice": {"alias_of": "Al", "seed": -1}, "Bob": dict(SERENA), "Al": dict(PRESET)},
        )
        rows2 = self.publish_review(book2, self.after, {"Al": "Alice"})
        for index, expected in ((0, "Alice"), (1, "Bob"), (2, "Alice")):
            self.assert_kept(book2, rows2[index], book2.rows[index], expected)
        voices2 = json.loads(book2.voices_path.read_text(encoding="utf-8"))
        self.assertEqual(PRESET, voices2["Alice"])

        # 3. Third-party alias and ensemble member pointing at Al get updated cleanly.
        before3 = [
            {"speaker": "Alice", "text": "Solo one."},
            {"speaker": "Bob", "text": "Break."},
            {"speaker": "Al", "text": "Solo two."},
            {"speaker": "Carol", "text": "Echo line."},
            {"speaker": "Crowd", "text": "Together now."},
        ]
        after3 = [
            {"speaker": "Alice", "text": "Solo one."},
            {"speaker": "Bob", "text": "Break."},
            {"speaker": "Alice", "text": "Solo two."},
            {"speaker": "Carol", "text": "Echo line."},
            {"speaker": "Crowd", "text": "Together now."},
        ]
        book3 = self.seed_book(
            before3,
            {
                "Alice": dict(PRESET),
                "Al": {**PRESET, "ref_text": "stale"},
                "Bob": dict(SERENA),
                "Carol": {"alias_of": "Al", "seed": -1},
                "Crowd": {"type": "ensemble", "members": ["Al", "Bob"], "seed": 7},
            },
        )
        rows3 = self.publish_review(book3, after3, {"Al": "Alice"})
        for index, expected in ((0, "Alice"), (1, "Bob"), (2, "Alice"), (3, "Carol"), (4, "Crowd")):
            self.assert_kept(book3, rows3[index], book3.rows[index], expected)
        voices3 = json.loads(book3.voices_path.read_text(encoding="utf-8"))
        self.assertEqual("Alice", voices3["Carol"]["alias_of"])
        self.assertEqual(["Alice", "Bob"], voices3["Crowd"]["members"])

    def test_preserved_system_bracket_row_keeps_audio_beside_renamed_dialogue(self):
        before = [
            {"speaker": "SYSTEM", "text": "【Level up】", "bracket_role": "system"},
            {"speaker": "Bob", "text": "Break."},
            {"speaker": "SYSTEM", "text": "You cannot leave."},
        ]
        after = [
            {"speaker": "SYSTEM", "text": "【Level up】", "bracket_role": "system"},
            {"speaker": "Bob", "text": "Break."},
            {"speaker": "THE SYSTEM", "text": "You cannot leave."},
        ]
        book = self.seed_book(
            before,
            {"SYSTEM": dict(PRESET), "Bob": dict(SERENA)},
        )
        rows = self.publish_review(book, after, {"SYSTEM": "THE SYSTEM"}, keep_sources=("SYSTEM",))
        self.assert_kept(book, rows[0], book.rows[0], "SYSTEM")
        self.assert_kept(book, rows[1], book.rows[1], "Bob")
        self.assert_kept(book, rows[2], book.rows[2], "THE SYSTEM")

    def test_old_saved_book_layout_and_legacy_cards_and_subsequent_review(self):
        # Pre-#2491/#3768 cut layout + old card without 'type' + seed=None + speech_verification with input_digest.
        before = [
            {"speaker": "Alice", "text": '"Wait," she said. "Hold the lantern up."'},
            {"speaker": "Bob", "text": "Pause here."},
            {"speaker": "Al", "text": "Seven eight nine."},
        ]
        after = [
            {"speaker": "Alice", "text": '"Wait," she said. "Hold the lantern up."'},
            {"speaker": "Bob", "text": "Pause here."},
            {"speaker": "Alice", "text": "Seven eight nine."},
        ]

        def add_verification(_root, rows, token):
            for row in rows:
                row["speech_verification"] = {
                    "book_token": token,
                    "uid": row["uid"],
                    "input_digest": get_speech_verification_chunk_digest(row),
                }

        book = self.seed_book(
            before,
            {"Alice": {"voice": "Ryan", "seed": None}, "Bob": dict(SERENA), "Al": {"voice": "Ryan", "ref_text": "old"}},
            layout={"contextual_breaks": False, "keep_together": False},
            modify_rows=add_verification,
        )
        rows = self.publish_review(book, after, {"Al": "Alice"})
        for index, old_row in enumerate(book.rows):
            expected = "Alice" if old_row["speaker"] == "Al" else old_row["speaker"]
            self.assert_kept(book, rows[index], old_row, expected)
        # The check of the renamed line now carries its new name, so a second review keeps audio too.
        self.assertEqual(get_speech_verification_chunk_digest(rows[-1]), rows[-1]["speech_verification"]["input_digest"])
        rows_again = self.publish_review(book, after)
        for index, kept_row in enumerate(rows):
            self.assert_kept(book, rows_again[index], kept_row, kept_row["speaker"])

    def test_a_line_that_loses_its_audio_in_a_later_round_does_not_stop_the_review(self):
        """Al's older voice starts at Cy's line. That line is reset, so the start moves behind Al's line and Al sounds different."""
        from tests.test_take_publication import TakePublicationTests
        fixture = TakePublicationTests()
        with fixture.fixture() as (root, manager, _, _), fixture.owner():
            engine = fixture.engine()
            before = [{"speaker": "Cy", "text": "Look over there at the station."}, {"speaker": "Bob", "text": "A brief pause."},
                      {"speaker": "Al", "text": "The train arrived on time."}]
            after = [{**entry, "speaker": {"Cy": "Dee", "Al": "Alice"}.get(entry["speaker"], entry["speaker"])} for entry in before]
            Path(manager.config_path).write_bytes(encode({"tts": engine.get_model_settings()}))
            Path(manager.script_path).write_bytes(encode(before))
            Path(manager.chunks_path).unlink(missing_ok=True)
            source = root / "source.txt"
            source.write_bytes(" ".join(e["text"] for e in before).encode("utf-8"))
            state = root / "state.json"
            state.write_bytes(encode({**json.loads(state.read_bytes()), "input_file_path": str(source)}))
            sel = binding.capture_generation_selection(str(root), str(source))
            (root / binding.BINDING_NAME).write_bytes(encode(binding.make_script_selection_binding(
                sel["book_token"], sel["source_sha256"], encode(before), source_path=str(source))))
            rows = manager.load_chunks()
            older = {"versions": {"old": dict(SERENA)},
                     "version_timeline": [{"from_index": 9, "from_uid": rows[0]["uid"], "version_id": "old"}]}
            voices = {"Cy": dict(SERENA), "Dee": {**SERENA, "voice": "Vivian"}, "Bob": dict(SERENA), "Al": {**PRESET, **older}}
            Path(manager.voice_config_path).write_bytes(encode(voices))
            resolved = resolve_timeline_anchors(voices, rows)
            for index, row in enumerate(rows):
                parent = manager._capture_synthesis_recovery_parent(engine, index, row)
                spoken = manager.get_chunk_render_voice_config(resolved, row["speaker"], row, index)
                admission = manager._capture_take_publication_admission(engine, parent, index, row, spoken, row["speaker"])
                pcm, _, synthesis, observed = fixture.render(root, engine, parent, row)
                manager._publish_generated_chunk_audio({**row, "_synthesis_receipt": synthesis, "_speech_input": observed}, str(pcm),
                                                       row["speaker"], recovery_parent=parent, publication_admission=admission)
            self.assertTrue(all(row.get("take_publication") for row in manager.load_chunks()))
            binding.publish_controlled_script_edit(
                str(root), encode(before), encode(after), voice_config_path=str(manager.voice_config_path),
                voice_mapping={"Cy": "Dee", "Al": "Alice"}, remap_voice_config=review_script._remapped_voice_config)
            self.assertEqual([("Dee", "pending"), ("Bob", "done"), ("Alice", "pending")],
                             [(row["speaker"], row["status"]) for row in manager.load_chunks()])

    def test_a_speech_check_follows_a_line_whose_old_name_was_a_link(self):
        """Both names read one card, so the voice inputs are the same. The check still has to name the new speaker."""
        before = [{"speaker": "Bob", "text": "Pause here."}, {"speaker": "Al", "text": "Seven eight nine."}]
        after = [before[0], {**before[1], "speaker": "Alice"}]

        def add_check(_root, rows, token):
            rows[1]["speech_verification"] = {"book_token": token, "uid": rows[1]["uid"],
                                              "input_digest": get_speech_verification_chunk_digest(rows[1])}

        book = self.seed_book(before, {"Alice": dict(CLONE), "Al": {"alias_of": "Alice"}, "Bob": dict(SERENA)}, modify_rows=add_check)
        row = self.publish_review(book, after, {"Al": "Alice"})[1]
        self.assert_kept(book, row, book.rows[1], "Alice")
        self.assertEqual(get_speech_verification_chunk_digest(row), row["speech_verification"]["input_digest"])

    def test_an_old_receipt_does_not_cost_a_line_its_audio_when_a_change_gets_another_line(self):
        """Receipts of version 1 and 2 also cover where the changes of the voice card stand (#4230)."""
        from tests.test_take_publication import TakePublicationTests
        lines = [("Carol", "Look over there at the station."), ("Bob", "A brief pause."), ("Al", "One more word."),
                 ("Dan", "The train arrived on time."), ("Carol", "It left again.")]
        young = {**SERENA, "voice": "Vivian"}

        def check(case, version):
            fixture = TakePublicationTests()
            with fixture.fixture() as (root, manager, _, _), fixture.owner():
                engine = fixture.engine()
                before = [{"speaker": speaker, "text": text} for speaker, text in lines]
                after = [{**entry, "speaker": "Alice" if entry["speaker"] == "Al" else entry["speaker"]} for entry in before]
                if case != "Al's own line":
                    after[3]["text"] = "The train arrived in time."
                if case == "a line is removed too":
                    del after[1]
                Path(manager.config_path).write_bytes(encode({"tts": engine.get_model_settings()}))
                Path(manager.script_path).write_bytes(encode(before))
                Path(manager.chunks_path).unlink(missing_ok=True)
                source = root / "source.txt"
                source.write_bytes(" ".join(entry["text"] for entry in before).encode("utf-8"))
                state = root / "state.json"
                state.write_bytes(encode({**json.loads(state.read_bytes()), "input_file_path": str(source)}))
                selection = binding.capture_generation_selection(str(root), str(source))
                (root / binding.BINDING_NAME).write_bytes(encode(binding.make_script_selection_binding(
                    selection["book_token"], selection["source_sha256"], encode(before), source_path=str(source))))
                rows = manager.load_chunks()
                place = 2 if case == "Al's own line" else 3
                changes = [{"from_index": index, "from_uid": rows[index]["uid"], "version_id": name}
                           for index, name in ((0, "young"), (place, "old"))]
                voices = {"Al": dict(SERENA), "Alice": young, "Bob": dict(SERENA), "Dan": dict(SERENA),
                          "Carol": {**PRESET, "versions": {"young": young, "old": dict(SERENA)}, "version_timeline": changes}}
                Path(manager.voice_config_path).write_bytes(encode(voices))
                resolved = resolve_timeline_anchors(voices, rows)
                for index in (0, 2, 4):  # Carol, Al and Carol
                    row = rows[index]
                    parent = manager._capture_synthesis_recovery_parent(engine, index, row)
                    spoken = manager.get_chunk_render_voice_config(resolved, row["speaker"], row, index)
                    admission = manager._capture_take_publication_admission(engine, parent, index, row, spoken, row["speaker"])
                    pcm, _, synthesis, observed = fixture.render(root, engine, parent, row)
                    manager._publish_generated_chunk_audio(
                        {**row, "_synthesis_receipt": synthesis, "_speech_input": observed}, str(pcm), row["speaker"],
                        recovery_parent=parent, publication_admission=admission)
                rows = manager.load_chunks()
                for index in (0, 4):
                    proof = copy.deepcopy(rows[index]["take_publication"])
                    self.assertEqual(3, proof["version"])
                    if version < 3:
                        card = manager.get_chunk_render_voice_config(resolved, "Carol", rows[index], index, finalize=False)["Carol"]
                        proof["version"] = version
                        proof["dependencies"]["voice_sha256"] = get_receipt_voice_digest(version, card, proof["seed"])
                        if version == 1:
                            proof["dependencies"]["voice_sha256"] = get_receipt_voice_digest(version, card)
                            del proof["seed"]
                    if index == 4 and case == "a damaged receipt":
                        proof["dependencies"]["voice_sha256"] = "0" * 64
                    rows[index]["take_publication"] = proof
                manager.save_chunks(rows)

                def publish(old, new, mapping):
                    binding.publish_controlled_script_edit(
                        str(root), encode(old), encode(new), voice_config_path=str(manager.voice_config_path),
                        voice_mapping=mapping, remap_voice_config=review_script._remapped_voice_config)
                    return manager.load_chunks()

                published = publish(before, after, {"Al": "Alice"})
                saved = json.loads(Path(manager.voice_config_path).read_bytes())["Carol"]["version_timeline"]
                there = place - (len(before) - len(after))
                self.assertEqual([published[0]["uid"], published[there]["uid"]], [point["from_uid"] for point in saved])
                self.assertNotIn(published[there]["uid"], [row["uid"] for row in rows])
                last = len(published) - 1
                kept = [0] if case == "a damaged receipt" else [0, last]
                self.assertEqual(kept, [index for index in (0, last) if published[index]["status"] == "done"])
                for index, old in zip(kept, (rows[0], rows[4]), strict=False):
                    self.assertEqual(old, {**published[index], "id": old["id"],
                                           "take_publication": old["take_publication"]})
                    # A receipt that no longer describes the card would cost the line its audio in the next review.
                    self.assertIs(version == 3, "take_publication" in published[index])
                again = publish(after, after, {"Al": "Alice"})
                self.assertEqual([published[index] for index in kept], [again[index] for index in kept])

        for case, versions in (("Al's own line", (1, 2, 3)), ("an edited line", (2,)),
                               ("a line is removed too", (1, 3)), ("a damaged receipt", (2, 3))):
            for version in versions:
                with self.subTest(case, version=version):
                    check(case, version)

    def test_real_take_proof_survives_rename_and_rejects_tampered_proof(self):
        from tests.test_take_publication import TakePublicationTests
        fixture = TakePublicationTests()
        with fixture.fixture() as (root, manager, _, _), fixture.owner():
            engine = fixture.engine()
            voices = {
                "Alice": dict(PRESET),
                "Bob": dict(SERENA),
                "Al": dict(PRESET),
                "Carol": {"alias_of": "Al"},
            }
            Path(manager.voice_config_path).write_bytes(encode(voices))
            Path(manager.config_path).write_bytes(encode({"tts": engine.get_model_settings()}))
            before = [
                {"speaker": "Alice", "text": "Morning at the station."},
                {"speaker": "Bob", "text": "A brief pause."},
                {"speaker": "Al", "text": "The train arrived on time."},
                {"speaker": "Carol", "text": "It left again."},
            ]
            after = [{**entry, "speaker": {"Al": "Alice"}.get(entry["speaker"], entry["speaker"])} for entry in before]
            source = root / "source.txt"
            source.write_bytes(" ".join(e["text"] for e in before).encode("utf-8"))
            Path(manager.script_path).write_bytes(encode(before))
            Path(manager.chunks_path).unlink(missing_ok=True)
            state = root / "state.json"
            state.write_bytes(encode({**json.loads(state.read_bytes()), "input_file_path": str(source)}))
            sel = binding.capture_generation_selection(str(root), str(source))
            (root / binding.BINDING_NAME).write_bytes(encode(binding.make_script_selection_binding(
                sel["book_token"], sel["source_sha256"], encode(before), source_path=str(source),
            )))
            rows = manager.load_chunks()
            for idx, row in enumerate(rows):
                parent = manager._capture_synthesis_recovery_parent(engine, idx, row)
                admission = manager._capture_take_publication_admission(
                    engine, parent, idx, row, voices, row["speaker"],
                )
                self.assertIsNotNone(admission)
                pcm, _, synthesis, observed = fixture.render(root, engine, parent, row)
                manager._publish_generated_chunk_audio(
                    {**row, "_synthesis_receipt": synthesis, "_speech_input": observed},
                    str(pcm), row["speaker"], recovery_parent=parent, publication_admission=admission,
                )
            origin = manager.load_chunks()
            old_audio = {r["audio_path"]: (root / r["audio_path"]).read_bytes() for r in origin}
            binding.publish_controlled_script_edit(
                str(root), encode(before), encode(after),
                voice_config_path=str(manager.voice_config_path),
                voice_mapping={"Al": "Alice"},
                remap_voice_config=review_script._remapped_voice_config,
            )
            after_rows = manager.load_chunks()
            for i in range(4):
                self.assertEqual("done", after_rows[i]["status"])
                self.assertEqual(origin[i]["uid"], after_rows[i]["uid"])
                self.assertEqual(old_audio[origin[i]["audio_path"]], (root / after_rows[i]["audio_path"]).read_bytes())
            # The v3 proof names the speaker, so only Al's line loses it. It survives a 2nd review without one.
            self.assertIn("take_publication", after_rows[0])
            self.assertNotIn("take_publication", after_rows[2])
            self.assertIn("take_publication", after_rows[3])
            binding.publish_controlled_script_edit(str(root), encode(after), encode(after))
            self.assertEqual([r["uid"] for r in after_rows], [r["uid"] for r in manager.load_chunks()])

            # Tampered v3 proof on Al MUST reset Al even when voice matches.
            Path(manager.script_path).write_bytes(encode(before))
            Path(manager.voice_config_path).write_bytes(encode({"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": dict(PRESET)}))
            (root / binding.BINDING_NAME).write_bytes(encode(binding.make_script_selection_binding(
                sel["book_token"], sel["source_sha256"], encode(before), source_path=str(source),
            )))
            tampered = [dict(r) for r in origin]
            tampered[2]["take_publication"] = {
                **tampered[2]["take_publication"],
                "dependencies": {**tampered[2]["take_publication"]["dependencies"], "inputs_sha256": "0" * 64},
            }
            manager.save_chunks(tampered)
            binding.publish_controlled_script_edit(
                str(root), encode(before), encode(after),
                voice_config_path=str(manager.voice_config_path),
                voice_mapping={"Al": "Alice"},
                remap_voice_config=review_script._remapped_voice_config,
            )
            checked = manager.load_chunks()
            self.assertEqual("done", checked[0]["status"])
            self.assertEqual("pending", checked[2]["status"])


class ReviewMergeNegativeTests(ReviewKeepsAudioCase):
    def setUp(self):
        self.before = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Al", "text": "The train arrived on time."},
        ]
        self.after = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Alice", "text": "The train arrived on time."},
        ]

    def test_a_card_key_change_without_a_join_still_invalidates_the_take(self):
        cards = {"ALICE": PRESET, "Bob": SERENA, "Al": CLONE}
        book = self.seed_book(self.before, cards)
        rows, _ = publication_chunks.get_publication_plan(
            book.manager, book.rows, self.before, self.before, book.token, {**cards, "Alice": PRESET})
        self.assert_reset(rows[0], book.rows)
        self.assert_kept(book, rows[1], book.rows[1], "Bob")

    def test_al_different_voice_never_keeps_old_audio_and_never_hijacks_alice(self):
        different_voices = {
            "different preset": (PRESET, SERENA),
            "different style": (PRESET, {**PRESET, "character_style": "whispering"}),
            "different default_style": (PRESET, {**PRESET, "default_style": "flat"}),
            "different seed": (PRESET, {**PRESET, "seed": 99}),
            "clone ref_audio": (CLONE, {**CLONE, "ref_audio": "designed_voices/other.wav"}),
            "clone ref_text": (CLONE, {**CLONE, "ref_text": "Other reference."}),
            "design description": (DESIGN, {**DESIGN, "description": "Raspy low voice."}),
            "lora adapter_path": (LORA, {**LORA, "adapter_path": "lora_models/other"}),
            "different category": (PRESET, CLONE),
            "alias to different voice": (PRESET, {"alias_of": "Bob", "seed": -1}),
        }
        for label, (alice_card, al_card) in different_voices.items():
            with self.subTest(label):
                book = self.seed_book(self.before, {"Alice": dict(alice_card), "Bob": dict(SERENA), "Al": dict(al_card)})
                rows = self.publish_review(book, self.after, {"Al": "Alice"})
                self.assert_kept(book, rows[0], book.rows[0], "Alice")
                self.assert_kept(book, rows[1], book.rows[1], "Bob")
                self.assert_reset(rows[2], book.rows)
                voices = json.loads(book.voices_path.read_text(encoding="utf-8"))
                self.assertEqual(alice_card, voices["Alice"])

    def test_two_lines_with_the_same_words_never_swap_their_audio(self):
        before = [
            {"speaker": "Alice", "text": "Hello."},
            {"speaker": "Bob", "text": "Break."},
            {"speaker": "Al", "text": "Hello."},
        ]
        # Both remain in after
        book1 = self.seed_book(before, {"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": dict(PRESET)})
        rows1 = self.publish_review(
            book1,
            [{"speaker": "Alice", "text": "Hello."}, {"speaker": "Bob", "text": "Break."}, {"speaker": "Alice", "text": "Hello."}],
            {"Al": "Alice"},
        )
        self.assert_reset(rows1[0], book1.rows)
        self.assert_kept(book1, rows1[1], book1.rows[1], "Bob")
        self.assert_reset(rows1[2], book1.rows)

        # One deleted in after: Alice's own line is still there, with her voice and her words. It is not lost.
        book2 = self.seed_book(before, {"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": dict(PRESET)})
        rows2 = self.publish_review(
            book2,
            [{"speaker": "Bob", "text": "Break."}, {"speaker": "Alice", "text": "Hello."}],
            {"Al": "Alice"},
        )
        self.assert_kept(book2, rows2[0], book2.rows[1], "Bob")
        self.assert_kept(book2, rows2[1], book2.rows[0], "Alice")

        # Two joined names said it, and one line is left: nobody can tell whose recording belongs to it.
        both = [{"speaker": "Al", "text": "Hello."}, {"speaker": "Bob", "text": "Break."}, {"speaker": "Allie", "text": "Hello."}]
        book3 = self.seed_book(both, {name: dict(PRESET) for name in ("Alice", "Al", "Allie", "Bob")})
        rows3 = self.publish_review(
            book3, [{"speaker": "Alice", "text": "Hello."}, both[1]], {"Al": "Alice", "Allie": "Alice"})
        self.assert_reset(rows3[0], book3.rows)
        self.assert_kept(book3, rows3[1], book3.rows[1], "Bob")

    def test_text_change_split_swap_and_coalesced_chunks_never_keep_audio(self):
        # Text changed in the same review
        book1 = self.seed_book(self.before, {"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": dict(PRESET)})
        after_text = [*self.after[:2], {"speaker": "Alice", "text": "The train arrived late."}]
        rows1 = self.publish_review(book1, after_text, {"Al": "Alice"})
        self.assert_kept(book1, rows1[0], book1.rows[0], "Alice")
        self.assert_reset(rows1[2], book1.rows)

        # Character split (Alice -> Alice and Al), not joined
        book2 = self.seed_book(self.after, {"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": dict(PRESET)})
        rows2 = self.publish_review(book2, self.before, None)
        self.assert_kept(book2, rows2[0], book2.rows[0], "Alice")
        self.assert_reset(rows2[2], book2.rows)

        # Names swapped without map
        swap_before = [{"speaker": "Alice", "text": "Line A."}, {"speaker": "Bob", "text": "Line B."}]
        swap_after = [{"speaker": "Bob", "text": "Line A."}, {"speaker": "Alice", "text": "Line B."}]
        book3 = self.seed_book(swap_before, {"Alice": dict(PRESET), "Bob": dict(PRESET)})
        rows3 = self.publish_review(book3, swap_after, None)
        self.assert_reset(rows3[0], book3.rows)
        self.assert_reset(rows3[1], book3.rows)

        # Names swapped with a cyclic map, or a name that leads into one: nothing is changed.
        for mapping in ({"Alice": "Bob", "Bob": "Alice"}, {"X": "Alice", "Alice": "Bob", "Bob": "Alice"}):
            saved = {path.name: path.read_bytes() for path in book3.root.glob("*.json")}
            with self.assertRaisesRegex(ValueError, "cycle"):
                self.publish_review(book3, swap_after, mapping)
            self.assertEqual(saved, {path.name: path.read_bytes() for path in book3.root.glob("*.json")})
            with self.assertRaisesRegex(ValueError, "cycle"):
                publication_chunks.get_publication_plan(
                    book3.manager, book3.rows, swap_before, swap_after, book3.token, None, speaker_mapping=mapping)
        # A stub canonical card without a voice must never gain a self-alias cycle from a variant.
        stub_remapped, _ = review_script._remapped_voice_config(
            {"Alice": {"speed": 1.2}, "Al": {"alias_of": "Alice", "seed": -1}},
            {"Al": "Alice"},
        )
        self.assertNotIn("alias_of", stub_remapped["Alice"])

        # Adjacent Alice + Al coalesce into one chunk -> must reset
        adj_before = [{"speaker": "Alice", "text": "First."}, {"speaker": "Al", "text": "Second."}]
        adj_after = [{"speaker": "Alice", "text": "First."}, {"speaker": "Alice", "text": "Second."}]
        book4 = self.seed_book(adj_before, {"Alice": dict(PRESET), "Al": dict(PRESET)})
        rows4 = self.publish_review(book4, adj_after, {"Al": "Alice"})
        self.assertEqual(1, len(rows4))
        self.assert_reset(rows4[0], book4.rows)

        # Editor already changed the row's speaker away from the script's speaker -> must reset
        def edit_speaker_in_editor(_root, rows, _token):
            rows[2]["speaker"] = "Alice"

        book5 = self.seed_book(
            self.before,
            {"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": dict(PRESET)},
            modify_rows=edit_speaker_in_editor,
        )
        rows5 = self.publish_review(book5, self.after, {"Al": "Alice"})
        self.assert_kept(book5, rows5[0], book5.rows[0], "Alice")
        self.assert_reset(rows5[2], book5.rows)

    def test_chain_partial_mismatch_ensemble_timeline_and_narrator_settings(self):
        # Chain A -> B -> C where A had a different voice, B and C matched
        before = [
            {"speaker": "A", "text": "One."},
            {"speaker": "Bob", "text": "Sep 1."},
            {"speaker": "B", "text": "Two."},
            {"speaker": "Bob", "text": "Sep 2."},
            {"speaker": "C", "text": "Three."},
        ]
        after = [
            {"speaker": "C", "text": "One."},
            {"speaker": "Bob", "text": "Sep 1."},
            {"speaker": "C", "text": "Two."},
            {"speaker": "Bob", "text": "Sep 2."},
            {"speaker": "C", "text": "Three."},
        ]
        book = self.seed_book(before, {"A": dict(SERENA), "B": dict(PRESET), "C": dict(PRESET), "Bob": dict(SERENA)})
        rows = self.publish_review(book, after, {"A": "B", "B": "C"})
        self.assert_reset(rows[0], book.rows)
        self.assert_kept(book, rows[2], book.rows[2], "C")
        self.assert_kept(book, rows[4], book.rows[4], "C")

        # Ensemble member changed voice after Al -> Alice
        ens_before = [{"speaker": "Alice", "text": "Solo."}, {"speaker": "Crowd", "text": "Together."}]
        book_ens = self.seed_book(
            ens_before,
            {
                "Alice": dict(PRESET),
                "Al": dict(SERENA),
                "Bob": dict(PRESET),
                "Crowd": {"type": "ensemble", "members": ["Al", "Bob"], "seed": 7},
            },
        )
        rows_ens = self.publish_review(book_ens, ens_before, {"Al": "Alice"})
        self.assert_kept(book_ens, rows_ens[0], book_ens.rows[0], "Alice")
        self.assert_reset(rows_ens[1], book_ens.rows)

        # Al speaks twice in this group, and Alice speaks once in it after the join.
        cards = {"Alice": dict(PRESET), "Al": dict(PRESET), "Bob": dict(SERENA), "Crowd": {"type": "ensemble", "members": ["Al", "Al", "Bob"]}}
        book_twice = self.seed_book(ens_before, cards)
        self.assert_reset(self.publish_review(book_twice, ens_before, {"Al": "Alice"})[1], book_twice.rows)

        # State timeline / versions differs at renamed line's index
        book_tl = self.seed_book(
            self.before,
            {
                "Alice": {
                    **PRESET,
                    "versions": {"older": dict(SERENA)},
                    "version_timeline": [{"from_index": 2, "version_id": "older"}],
                },
                "Bob": dict(SERENA),
                "Al": dict(PRESET),
            },
        )
        rows_tl = self.publish_review(book_tl, self.after, {"Al": "Alice"})
        self.assert_kept(book_tl, rows_tl[0], book_tl.rows[0], "Alice")
        self.assert_reset(rows_tl[2], book_tl.rows)

        # Narrator setting, instruct, extra script setting (speed/language), and chapter setting changes reset
        narr_before = [
            {"speaker": "NARRATOR", "text": "Opening line.", "narrator_version": "v1"},
            {"speaker": "Al", "text": "Spoken line.", "instruct": "softly"},
            {"speaker": "NARRATOR", "text": "Quiet passage.", "chapter_narrator_version": "c1"},
        ]
        narr_after = [
            {"speaker": "NARRATOR", "text": "Opening line.", "narrator_version": "v2"},
            {"speaker": "Alice", "text": "Spoken line.", "instruct": "loudly"},
            {"speaker": "NARRATOR", "text": "Quiet passage.", "chapter_narrator_version": "c2"},
        ]
        book_n = self.seed_book(narr_before, {"NARRATOR": dict(PRESET), "Alice": dict(PRESET), "Al": dict(PRESET)})
        rows_n = self.publish_review(book_n, narr_after, {"Al": "Alice"})
        for row in rows_n:
            self.assert_reset(row, book_n.rows)

    def test_damaged_cards_and_speaker_scoped_pronunciation_rules(self):
        damaged_configs = {
            "int card": {"Alice": 5, "Bob": dict(SERENA)},
            "list card": {"Alice": ["bad"], "Bob": dict(SERENA)},
            "versions int": {"Alice": {**PRESET, "versions": 5}, "Bob": dict(SERENA), "Al": dict(PRESET)},
            "style_timeline str": {"Alice": {**PRESET, "style_timeline": "bad"}, "Bob": dict(SERENA), "Al": dict(PRESET)},
            "voice int": {"Alice": {"type": "custom", "voice": 123}, "Bob": dict(SERENA), "Al": {"type": "custom", "voice": 123}},
            "ensemble missing member": {
                "Alice": {"type": "ensemble", "members": ["MISSING"]},
                "Bob": dict(SERENA),
                "Al": {"type": "ensemble", "members": ["MISSING"]},
            },
            "alias cycle": {"Alice": {"alias_of": "Alice"}, "Bob": dict(SERENA), "Al": dict(PRESET)},
        }
        for label, voices in damaged_configs.items():
            with self.subTest(label):
                book = self.seed_book(self.before, voices)
                rows = self.publish_review(book, self.after, {"Al": "Alice"})
                if label in ("int card", "list card", "alias cycle"):
                    self.assert_reset(rows[0], book.rows)
                else:  # the review changed neither the line nor its card, so the damage is no reason to lose the audio
                    self.assert_kept(book, rows[0], book.rows[0], "Alice")
                self.assert_kept(book, rows[1], book.rows[1], "Bob")
                if label == "alias cycle":
                    self.assertEqual(PRESET, json.loads(book.voices_path.read_bytes())["Alice"])
                    self.assert_kept(book, rows[2], book.rows[2], "Alice")
                elif label in ("versions int", "style_timeline str", "voice int"):
                    self.assert_kept(book, rows[2], book.rows[2], "Alice")  # the renderer reads both cards alike
                else:  # neither card speaks, so nothing shows that the line would sound the same
                    self.assert_reset(rows[2], book.rows)

        # Speaker-scoped occurrence pronunciation rule on Al stops matching under Alice -> must reset!
        def add_scoped_rule(_root, rows, _token):
            row = rows[2]
            anchor = get_occurrence_pronunciation_candidates(
                row["text"], row["uid"], row["text"], "train",
            )["candidates"][0]
            rule = {k: v for k, v in anchor.items() if k not in ("before", "after")}
            rule.update(id="r1", state="approved", replacement="trayn", restrictions={"speaker": "Al"})
            row["pronunciation_rules"] = [rule]

        book_p = self.seed_book(
            self.before,
            {"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": dict(PRESET)},
            modify_rows=add_scoped_rule,
        )
        rows_p = self.publish_review(book_p, self.after, {"Al": "Alice"})
        self.assert_kept(book_p, rows_p[0], book_p.rows[0], "Alice")
        self.assert_reset(rows_p[2], book_p.rows)

        # So must a line that was cut before #3831, whose rule is bound to the words of that time ("1️⃣" is "1" today).
        for speaker, keeps in (("Al", False), (None, True)):
            with self.subTest(rule_for=speaker):
                def add_former_rule(_root, rows, _token, speaker=speaker):
                    add_scoped_rule(_root, rows, _token)
                    rows[2]["pronunciation_rules"][0]["restrictions"] = {"speaker": speaker} if speaker else {}

                before, after = copy.deepcopy((self.before, self.after))
                before[2]["text"] = after[2]["text"] = "Press 1️⃣ when the train arrives."
                book_f = self.seed_book(
                    before, {"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": dict(PRESET)},
                    layout={"contextual_breaks": SIGNS_OF_3768}, modify_rows=add_former_rule)
                rows_f = self.publish_review(book_f, after, {"Al": "Alice"})
                if keeps:
                    self.assert_kept(book_f, rows_f[2], book_f.rows[2], "Alice")
                else:
                    self.assert_reset(rows_f[2], book_f.rows)

    def test_crash_recovery_rolls_back_audio_and_voices_together(self):
        book = self.seed_book(
            self.before,
            {"Alice": dict(PRESET), "Bob": dict(SERENA), "Al": {**PRESET, "ref_text": "stale"}},
        )
        before_script = book.script_path.read_bytes()
        before_voices = book.voices_path.read_bytes()
        before_chunks = Path(book.manager.chunks_path).read_bytes()
        failed = []

        def fail_once(target):
            if not failed and target == book.voices_path:
                failed.append(target)
                raise OSError("injected crash mid-publication")

        with intercept_book_publications(books, before=fail_once):
            with self.assertRaisesRegex(OSError, "injected crash"):
                self.publish_review(book, self.after, {"Al": "Alice"})
        self.assertEqual([book.voices_path], failed)
        self.assertEqual(before_script, book.script_path.read_bytes())
        self.assertEqual(before_voices, book.voices_path.read_bytes())
        self.assertEqual(before_chunks, Path(book.manager.chunks_path).read_bytes())
        # Retry succeeds and keeps all three lines with intact audio bytes.
        rows = self.publish_review(book, self.after, {"Al": "Alice"})
        for index, expected in ((0, "Alice"), (1, "Bob"), (2, "Alice")):
            self.assert_kept(book, rows[index], book.rows[index], expected)


class LinkedVoiceTests(ReviewKeepsAudioCase):
    """A card that is linked to the joined name, or a line that speaks through it."""

    # What the Voices tab saves for a character that is linked to Al and never had a voice of its own.
    LINKED = {"type": "custom", "voice": "Aiden", "seed": "-1", "alias_of": "Al", "voice_status": "unassigned"}
    BEFORE = [
        {"speaker": "Alice", "text": "Morning at the station."},
        {"speaker": "Bob", "text": "A brief pause."},
        {"speaker": "Al", "text": "The train arrived on time."},
        {"speaker": "Carol", "text": "The train left again."},
    ]
    AFTER = [{**entry, "speaker": {"Al": "Alice"}.get(entry["speaker"], entry["speaker"])} for entry in BEFORE]

    def review(self, voices, **seed):
        book = self.seed_book(self.BEFORE, {"Bob": dict(SERENA), "Carol": dict(SERENA), **voices}, **seed)
        rows = self.publish_review(book, self.AFTER, {"Al": "Alice"})
        return book, rows, json.loads(book.voices_path.read_text(encoding="utf-8"))

    def assert_all_kept(self, book, rows):
        for row, old, entry in zip(rows, book.rows, self.AFTER, strict=True):
            self.assert_kept(book, row, old, entry["speaker"])

    def test_join_reaches_the_stored_cards_on_both_sides(self):
        # Alice and Carol both spoke through AL. The name sent to the local renderer changes, the sound stays.
        book, rows, saved = self.review({"ALICE": {"alias_of": "AL"}, "AL": CLONE, "Carol": {"alias": "AL"}})
        self.assertEqual((CLONE, {"alias_of": "ALICE"}), (saved["ALICE"], saved["Carol"]))
        self.assert_all_kept(book, rows)

        # The old preset omitted its type. The chosen preset sounds the same until its voice changes.
        chosen = {"type": "custom", "voice": "Aiden", "ready": True}
        for source in (chosen, SERENA):
            with self.subTest(source=source):
                book, rows, saved = self.review({"ALICE": {"voice": "Aiden"}, "AL": source})
                self.assertEqual(source, saved["ALICE"])
                if source == chosen:
                    self.assert_all_kept(book, rows)
                else:
                    self.assert_reset(rows[0], book.rows)
                    self.assert_kept(book, rows[2], book.rows[2], "Alice")

    def test_joined_spellings_with_two_voices_give_the_new_name_the_chosen_one(self):
        """An alias file joins ALICE and alice into Alice, who has no card. Her clone and its finished line stay."""
        before = [{"speaker": name, "text": text} for name, text in (
            ("ALICE", "The rain stopped."), ("Bob", "At last."), ("alice", "Shall we go?"))]
        after = [{**row, "speaker": "Bob" if row["speaker"] == "Bob" else "Alice"} for row in before]
        unset = {"type": "custom", "voice": "Aiden", "seed": -1}
        for cards, mapping in (({"ALICE": CLONE, "alice": unset}, {"ALICE": "Alice", "alice": "Alice"}),
                               ({"alice": unset, "ALICE": CLONE}, {"alice": "Alice", "ALICE": "Alice"}),
                               ({"ALICE": CLONE, "alice": unset}, {"ALICE": "Alice"}),
                               ({"ALICE": CLONE, "alice": SERENA, "ÁLICE": PRESET}, {"ALICE": "Alice"})):
            with self.subTest(cards=cards, mapping=mapping):
                book = self.seed_book(before, {**cards, "Bob": PRESET})
                rows = self.publish_review(book, after, mapping)
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(CLONE, saved["Alice"])
                _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
                self.assertEqual({name: card for name, card in cards.items() if name not in mapping},
                                 {name: card for name, card in saved.items() if name not in ("Alice", "Bob")})
                self.assert_kept(book, rows[0], book.rows[0], "Alice")
                self.assert_kept(book, rows[1], book.rows[1], "Bob")
                self.assert_reset(rows[2], book.rows)

    def test_a_new_voice_on_one_spelling_leaves_every_speaker_a_voice(self):
        unset = {"type": "custom", "voice": "Aiden", "seed": -1}
        # Two old spellings of Alice sound the same until the join gives one of them the voice of Al.
        for other in ("alice", "Alice."):
            with self.subTest(other=other):
                book, rows, saved = self.review({"ALICE": unset, other: unset, "Al": SERENA})
                self.assertEqual(SERENA, saved["Alice"])
                self.assertEqual(unset, saved[other])
                _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
                self.assert_reset(rows[0], book.rows)
                self.assert_kept(book, rows[2], book.rows[2], "Alice")

        # Punctuation can distinguish people at admission while the renderer still folds it.
        before = [{"speaker": name, "text": text} for name, text in (
            ("carol", "The kettle is on."), ("Bob", "Good."), ("Al", "Two sugars."))]
        for root, expected in (("CAROL.", SERENA), ("CAROL", CLONE)):
            with self.subTest(root=root):
                after = [{**row, "speaker": root if row["speaker"] == "Al" else row["speaker"]} for row in before]
                book = self.seed_book(before, {"Carol": CLONE, root: {}, "Bob": PRESET, "Al": SERENA})
                remap = partial(review_script._remapped_voice_config, remaining_speakers={"carol", "Bob", root})
                with patch_family((review_script, cliff_speaker_dedupe), "_remapped_voice_config", remap):
                    rows = self.publish_review(book, after, {"Al": root})
                saved = json.loads(book.voices_path.read_bytes())
                _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
                for index, voice in ((0, CLONE), (1, PRESET), (2, expected)):
                    key, voices, _ = get_chunk_render_voice_selection(saved, after[index]["speaker"], rows[index], index)
                    self.assertEqual(voice, voices.get(key))
                    if index == 2 and expected == CLONE:
                        self.assert_reset(rows[index], book.rows)
                    else:
                        self.assert_kept(book, rows[index], book.rows[index], after[index]["speaker"])

    def test_a_join_keeps_a_card_the_target_still_needs_as_a_group_member(self):
        group = {"type": "ensemble", "members": ["AL", "Bob"]}
        later = {**CLONE, "versions": {"later": group}, "version_timeline": [{"from_index": 2, "version_id": "later"}]}
        for target in (group, {"alias_of": "Chorus"}, later):
            with self.subTest(target=target):
                book, rows, saved = self.review({"ALICE": target, "AL": PRESET, "Chorus": group})
                self.assertEqual(PRESET, saved.get("AL"))
                speaker, cards, _ = get_chunk_render_voice_selection(saved, "Alice", rows[2], 2)
                self.assertEqual(group["members"], cards[speaker]["members"])
                self.assert_kept(book, rows[0], book.rows[0], "Alice")
                self.assert_reset(rows[2], book.rows)

    def test_group_members_survive_two_voice_changes_with_the_same_fallback_index(self):
        # The group starts on Alice's first line and ends on her second. The saved indices alone hide it.
        for target, source in (("Alice", "Al"), ("ALICE", "AL")):
            with self.subTest(target=target):
                book = self.seed_book(self.BEFORE, {"Bob": SERENA, "Carol": SERENA})
                group = {"type": "ensemble", "members": [source, "Bob"]}
                points = [{"from_index": 2, "from_uid": book.rows[i]["uid"], "version_id": version}
                          for i, version in ((0, "group"), (2, "solo"))]
                card = {**CLONE, "versions": {"group": group, "solo": CLONE}, "version_timeline": points}
                book.voices_path.write_bytes(encode({target: card, source: PRESET, "Bob": SERENA, "Carol": SERENA}))
                rows = self.publish_review(book, self.AFTER, {"Al": "Alice"})
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(PRESET, saved.get(source))
                effective = resolve_timeline_anchors(saved, rows)
                key, voices, _ = get_chunk_render_voice_selection(effective, "Alice", rows[0], 0)
                self.assertEqual([source, "Bob"], resolve_flat_ensemble_members(voices, voices[key]))
                self.assert_kept(book, rows[0], book.rows[0], "Alice")
                self.assert_reset(rows[2], book.rows)

    def test_a_change_on_a_line_that_the_join_resets_cannot_hide_a_group(self):
        """Two lines are deleted in the Editor, and the review brings them back (#4230).

        Al's line gets a new UID, so the change on it would land at its recorded index: where the group starts now."""
        solo_style, group_style = "calm", "loud"
        texts = ("The gate was open.", "Nobody was home.", "We should all go.", "Then we walk.",
                 "Fine by me.", "See you there.", "Good night.", "Sleep well.")
        cases = {  # speakers, the line of each change before the deletions, the edit that the review makes
            "Al's own line": ("Carol Bob Alice Bob Al Carol Bob Alice", (2, 4), None),
            "a line that the review edits": ("Carol Bob Alice Bob Carol Al Bob Alice", (2, 4), "Fine by me!"),
            "a line that the review removes": ("Carol Bob Alice Bob Carol Al Bob Alice", (2, 4), ""),
        }
        for label, (speakers, starts, edit) in cases.items():
            for target, source in (("Alice", "Al"), ("ALICE", "AL")):
                with self.subTest(label, target=target):
                    before = [{"speaker": name, "text": text} for name, text in zip(speakers.split(), texts, strict=True)]
                    book = self.seed_book(before, {"Bob": SERENA, "Carol": SERENA})
                    uids = [book.rows[index]["uid"] for index in starts]
                    for index in (1, 0):
                        book.manager.delete_chunk(index)
                    rows = book.manager.load_chunks()
                    group = {"type": "ensemble", "members": [source, "Bob"]}
                    card = {**CLONE, "versions": {"group": group, "solo": CLONE},
                            "version_timeline": [{"from_index": 2, "from_uid": uid, "version_id": version}
                                                 for uid, version in zip(uids, ("group", "solo"), strict=True)],
                            "style_timeline": [{"from_index": 2, "from_uid": uid, "character_style": style}
                                               for uid, style in zip(uids, (group_style, solo_style), strict=True)]}
                    cards = {target: card, source: PRESET, "Bob": SERENA, "Carol": SERENA}
                    book.voices_path.write_bytes(encode(cards))

                    after = [{**row, "speaker": "Alice" if row["speaker"] == "Al" else row["speaker"]} for row in before]
                    if edit is not None:
                        after[4]["text"] = edit
                    new = self.publish_review(book, [row for row in after if row["text"]], {"Al": "Alice"})
                    saved = json.loads(book.voices_path.read_bytes())
                    self.assertEqual(PRESET, saved.get(source))
                    by_text = {row["text"]: (index, row) for index, row in enumerate(new)}
                    new_uids = {row["uid"] for row in new}
                    for key in TIMELINE_KEYS:
                        for point in saved[target][key]:
                            self.assertIn(point["from_uid"], new_uids)
                    old_voices, new_voices = resolve_timeline_anchors(cards, rows), resolve_timeline_anchors(saved, new)
                    for old_index, old_row in enumerate(rows):
                        if old_row["speaker"] != "Alice":
                            continue
                        index, row = by_text[old_row["text"]]
                        self.assert_kept(book, row, old_row, "Alice")
                        old_key, old_effective, _ = get_chunk_render_voice_selection(old_voices, "Alice", old_row, old_index)
                        key, effective, _ = get_chunk_render_voice_selection(new_voices, "Alice", row, index)
                        self.assertEqual({**old_effective[old_key], **dict.fromkeys(TIMELINE_KEYS)},
                                         {**effective[key], **dict.fromkeys(TIMELINE_KEYS)})
                    key, effective, _ = get_chunk_render_voice_selection(new_voices, "Alice", *by_text[texts[2]][::-1])
                    self.assertEqual([source, "Bob"], resolve_flat_ensemble_members(effective, effective[key]))
                    self.assertEqual(group_style, effective[key]["character_style"])
                    # Inserting earlier lines in Editor must move the rebound solo anchor too, never colliding with the group.
                    for _ in range(2):
                        book.manager.insert_chunk(0)
                    shifted = book.manager.load_chunks()
                    shifted_voices = resolve_timeline_anchors(saved, shifted)
                    alice_index, alice_row = next((i, r) for i, r in enumerate(shifted) if r["text"] == texts[2])
                    self.assertEqual("done", alice_row["status"])
                    self.assertIsNotNone(alice_row["audio_path"])
                    key, effective, _ = get_chunk_render_voice_selection(shifted_voices, "Alice", alice_row, alice_index)
                    self.assertEqual([source, "Bob"], resolve_flat_ensemble_members(effective, effective[key]))
                    self.assertEqual(group_style, effective[key]["character_style"])

    def test_a_followed_change_keeps_a_live_uid_when_an_anchor_line_is_reset_in_place(self):
        """Even without prior deletions, resetting or editing an anchor line must rebind from_uid (#4230)."""
        texts = ("The gate was open.", "Nobody was home.", "We should all go.", "Then we walk.",
                 "Fine by me.", "See you there.", "Good night.", "Sleep well.")
        for label, speakers, edit in (
            ("Al's own line", "Carol Bob Alice Bob Al Carol Bob Alice", None),
            ("edited line", "Carol Bob Alice Bob Carol Al Bob Alice", "Fine by me!"),
        ):
            with self.subTest(label):
                before = [{"speaker": name, "text": text} for name, text in zip(speakers.split(), texts, strict=True)]
                book = self.seed_book(before, {"Bob": SERENA, "Carol": SERENA})
                group = {"type": "ensemble", "members": ["Al", "Bob"]}
                card = {
                    **CLONE,
                    "versions": {"group": group, "solo": CLONE},
                    "version_timeline": [
                        {"from_index": 2, "from_uid": book.rows[2]["uid"], "version_id": "group"},
                        {"from_index": 4, "from_uid": book.rows[4]["uid"], "version_id": "solo"},
                    ],
                    "style_timeline": [
                        {"from_index": 2, "from_uid": book.rows[2]["uid"], "character_style": "loud"},
                        {"from_index": 4, "from_uid": book.rows[4]["uid"], "character_style": "calm"},
                    ],
                }
                book.voices_path.write_bytes(encode({"Alice": card, "Al": PRESET, "Bob": SERENA, "Carol": SERENA}))
                after = [{**row, "speaker": "Alice" if row["speaker"] == "Al" else row["speaker"]} for row in before]
                if edit is not None:
                    after[4]["text"] = edit
                new = self.publish_review(book, after, {"Al": "Alice"})
                saved = json.loads(book.voices_path.read_bytes())
                new_uids = {row["uid"] for row in new}
                for key in TIMELINE_KEYS:
                    self.assertEqual([new[2]["uid"], new[4]["uid"]], [point["from_uid"] for point in saved["Alice"][key]])
                    for point in saved["Alice"][key]:
                        self.assertIn(point["from_uid"], new_uids)
                for _ in range(2):
                    book.manager.insert_chunk(0)
                shifted = book.manager.load_chunks()
                alice_index, alice_row = next((i, r) for i, r in enumerate(shifted) if r["text"] == texts[2])
                self.assertEqual("done", alice_row["status"])
                self.assertIsNotNone(alice_row["audio_path"])
                shifted_voices = resolve_timeline_anchors(saved, shifted)
                key, effective, _ = get_chunk_render_voice_selection(shifted_voices, "Alice", alice_row, alice_index)
                self.assertEqual(["Al", "Bob"], resolve_flat_ensemble_members(effective, effective[key]))

    def test_two_changes_on_lines_that_the_join_resets_stay_apart(self):
        texts = ("The gate was open.", "Nobody was home.", "We should all go.", "Then we walk.",
                 "Fine by me.", "See you there.", "Good night.", "Sleep well.", "It was late.")
        speakers = "Carol Bob Al Bob Alice Bob Al Bob Alice".split()
        before = [{"speaker": name, "text": text} for name, text in zip(speakers, texts, strict=True)]
        book = self.seed_book(before, {"Bob": SERENA, "Carol": SERENA})
        points = [{"from_index": 2, "from_uid": book.rows[index]["uid"], "version_id": version}
                  for index, version in ((2, "group"), (6, "solo"))]
        for index in (1, 0):
            book.manager.delete_chunk(index)
        rows = book.manager.load_chunks()
        card = {**CLONE, "versions": {"group": {"type": "ensemble", "members": ["Al", "Bob"]}, "solo": CLONE},
                "version_timeline": points}
        book.voices_path.write_bytes(encode({"Alice": card, "Al": PRESET, "Bob": SERENA, "Carol": SERENA}))
        after = [{**row, "speaker": "Alice" if row["speaker"] == "Al" else row["speaker"]} for row in before]
        new = self.publish_review(book, after, {"Al": "Alice"})
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual(PRESET, saved["Al"])
        self.assert_kept(book, new[4], rows[2], "Alice")
        self.assert_kept(book, new[8], rows[6], "Alice")
        self.assertEqual([(2, "group"), (6, "solo")], [
            (point["from_index"], point["version_id"])
            for point in resolve_timeline_anchors(saved, new)["Alice"]["version_timeline"]])

    def test_a_review_of_a_book_without_a_voice_file_is_published(self):
        book = self.seed_book([{"speaker": "Bob", "text": "The gate was open."}, {"speaker": "Carol", "text": "Nobody was home."}], {})
        book.voices_path.unlink()
        after = [{"speaker": "Bob", "text": "The gate was open."}, {"speaker": "Carol", "text": "Nobody was at home."}]
        new = self.publish_review(book, after, {})
        self.assertEqual([row["text"] for row in after], [row["text"] for row in new])
        self.assert_kept(book, new[0], book.rows[0], "Bob")
        self.assertFalse(book.voices_path.exists())

    def test_the_changes_of_another_character_follow_a_line_that_the_join_resets(self):
        texts = ("The gate was open.", "Nobody was home.", "We should all go.", "Then we walk.",
                 "Fine by me.", "See you there.", "Good night.")
        for key, values in (("style_timeline", ({"character_style": "loud"}, {"character_style": "calm"})),
                            ("version_timeline", ({"version_id": "loud"}, {"version_id": "calm"}))):
            with self.subTest(key):
                before = [{"speaker": name, "text": text} for name, text in zip("Carol Bob Carol Bob Al Bob Carol".split(), texts, strict=True)]
                book = self.seed_book(before, {"Bob": SERENA})
                points = [{"from_index": 2, "from_uid": book.rows[index]["uid"], **value}
                          for index, value in zip((2, 4), values, strict=True)]
                for index in (1, 0):
                    book.manager.delete_chunk(index)
                rows = book.manager.load_chunks()
                card = {**SERENA, "versions": {"loud": {**SERENA, "instruct": "Loud."}, "calm": {**SERENA, "instruct": "Calm."}}, key: points}
                book.voices_path.write_bytes(encode({"Alice": CLONE, "Al": PRESET, "Bob": SERENA, "Carol": card}))
                after = [{**row, "speaker": "Alice" if row["speaker"] == "Al" else row["speaker"]} for row in before]
                new = self.publish_review(book, after, {"Al": "Alice"})
                self.assert_reset(new[4], rows)
                self.assert_kept(book, new[2], rows[0], "Carol")
                self.assert_kept(book, new[6], rows[4], "Carol")
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual([{"from_index": 2, **values[0]}, {"from_index": 4, **values[1]}], [
                    {name: value for name, value in point.items() if name != "from_uid"}
                    for point in resolve_timeline_anchors(saved, new)["Carol"][key]])

    def test_a_card_linked_to_the_joined_name_takes_its_voice(self):
        cases = {"as the page saves it": {"Alice": self.LINKED},
                 "with an old voice under the link": {"Alice": {**SERENA, "alias_of": "Al"}},
                 "with a style": {"Alice": {**self.LINKED, "character_style": "stern"}},
                 "through a third card": {"Alice": {**self.LINKED, "alias_of": "Carol"}, "Carol": self.LINKED},
                 "with the older link name": {"Alice": {"alias": "Al"}}}
        for label, voices in cases.items():
            with self.subTest(label):
                book, rows, saved = self.review({"Al": dict(CLONE), **voices})
                self.assert_all_kept(book, rows)
                self.assertEqual(CLONE, {key: saved["Alice"].get(key) for key in CLONE})
                self.assertFalse({"alias", "alias_of", "character_style"} & set(saved["Alice"]))

    def test_a_line_that_moves_is_compared_with_the_voice_at_its_old_place(self):
        """Bob's line is cut in two, so Al's line moves from place 2 to 3. His later state moves along with its line."""
        def add_state(root, rows, _token):
            path = root / "voice_config.json"
            cards = json.loads(path.read_bytes())
            cards["Al"] = {**CLONE, "versions": {"old": dict(SERENA)},
                           "version_timeline": [{"from_index": 3, "from_uid": rows[3]["uid"], "version_id": "old"}]}
            path.write_bytes(encode(cards))
        book = self.seed_book(self.BEFORE, {"Bob": dict(SERENA), "Carol": dict(PRESET)}, modify_rows=add_state)
        after = [self.AFTER[0], {"speaker": "Bob", "text": "A brief"}, {"speaker": "Dora", "text": "pause."}, *self.AFTER[2:]]
        rows = self.publish_review(book, after, {"Al": "Alice"})
        self.assert_kept(book, rows[3], book.rows[2], "Alice")
        self.assert_kept(book, rows[4], book.rows[3], "Carol")

    def test_a_finished_line_stays_when_neither_name_has_a_voice(self):
        book, rows, _ = self.review({})
        self.assert_all_kept(book, rows)

    def test_a_line_that_is_being_rendered_is_never_left_without_a_renderer(self):
        """The render was asked for Al's line. It is refused for Alice's line, so that one starts again."""
        def start_render(_root, rows, _token):
            rows[2].update(status="generating")
        book, rows, _ = self.review({"Alice": dict(CLONE), "Al": dict(CLONE)}, modify_rows=start_render)
        self.assertEqual("pending", rows[2]["status"])
        self.assertNotEqual(book.rows[2]["uid"], rows[2]["uid"])

    def test_the_running_render_of_a_line_that_the_join_does_not_reach_goes_on(self):
        def start_render(_root, rows, _token):
            rows[1].update(status="generating")
        book, rows, _ = self.review({"Alice": dict(CLONE), "Al": dict(CLONE)}, modify_rows=start_render)
        self.assertEqual(("generating", book.rows[1]["uid"]), (rows[1]["status"], rows[1]["uid"]))

    def test_the_older_link_name_follows_a_join(self):
        for label, voices, expected in (
                ("Carol speaks as Al", {"Alice": dict(CLONE), "Al": dict(CLONE), "Carol": {"alias": "Al"}}, {"alias_of": "Alice"}),
                ("Al speaks as Alice", {"Alice": dict(CLONE), "Al": {"alias": "Alice"}}, SERENA),
                ("members by name", {"Alice": dict(CLONE), "Al": dict(CLONE), "Carol": {"type": "ensemble", "members": {"Al": 1, "Bob": 1}}},
                 {"type": "ensemble", "members": ["Alice", "Bob"]})):
            with self.subTest(label):
                book, rows, saved = self.review(voices)
                self.assert_all_kept(book, rows)
                self.assertEqual((CLONE, expected), (saved["Alice"], saved["Carol"]))
        saved = self.review({"Alice": dict(CLONE), "Al": {"alias": "Bob"}})[2]
        self.assertEqual(CLONE, saved["Alice"])  # Alice keeps her own voice and does not speak as Bob

    def test_the_whisper_recording_of_the_joined_name_is_not_lost(self):
        clips = {"whisper": {"ref_audio": "designed_voices/w.wav", "ref_text": "Whispered.", "sha256": "0" * 64}}
        self.assertEqual(clips, self.review({"Alice": dict(CLONE), "Al": {**CLONE, "delivery_clips": clips}})[2]["Alice"]["delivery_clips"])

    def test_a_rule_for_one_voice_that_stops_applying_resets_the_line(self):
        from lora_evidence import get_tts_model_settings
        from tts import get_pronunciation_render_context
        for label, carol in {"a link": {"alias_of": "Al", "seed": -1},
                             "a group": {"type": "ensemble", "members": ["Al", "Bob"], "seed": 7}}.items():
            def add_rule(root, rows, token, carol=carol):
                manager = ProjectManager(str(root))
                voices = {"Alice": PRESET, "Al": PRESET, "Bob": SERENA, "Carol": carol}
                context = get_pronunciation_render_context(voices, rows[3], 3, get_tts_model_settings(manager._read_config()))
                text = rows[3]["text"]
                rule = {key: value for key, value in get_occurrence_pronunciation_candidates(
                    text, rows[3]["uid"], text, "train")["candidates"][0].items() if key not in ("before", "after")}
                rows[3]["pronunciation_rules"] = [{**rule, "id": "r1", "state": "approved", "replacement": "trayn",
                                                   "restrictions": {"voice_sha256": context["voice_sha256"]}}]
            with self.subTest(label), contextlib.redirect_stdout(io.StringIO()):
                book, rows, _ = self.review({"Alice": dict(PRESET), "Al": dict(PRESET), "Carol": carol}, modify_rows=add_rule)
                self.assert_reset(rows[3], book.rows)  # the voice names Alice now, so "train" would be spoken
                self.assert_kept(book, rows[2], book.rows[2], "Alice")

    def test_an_external_server_is_sent_the_name_of_a_cloned_voice(self):
        for mode, voice, kept in ("external", CLONE, False), ("external", PRESET, True), ("local", CLONE, True):
            with self.subTest(mode, voice=voice["type"]):
                book, rows, _ = self.review({"Alice": dict(voice), "Al": dict(voice)}, config_override={"tts": {"mode": mode}})
                self.assert_kept(book, rows[0], book.rows[0], "Alice")
                if kept:
                    self.assert_kept(book, rows[2], book.rows[2], "Alice")
                else:  # such a server can choose a voice by the name
                    self.assert_reset(rows[2], book.rows)

    def test_an_odd_card_of_a_line_that_the_review_did_not_touch_keeps_its_audio(self):
        for label, carol in {"a member is gone": {"type": "ensemble", "members": ["Bob", "Nobody"]}, "an unused text is a number": {**SERENA, "ref_text": 5},
                             "an empty timeline of another kind": {**SERENA, "style_timeline": {}}, "no card": None}.items():
            with self.subTest(label):
                book, rows, saved = self.review({"Alice": dict(CLONE), "Al": dict(CLONE), "Carol": carol})
                self.assert_all_kept(book, rows)
                self.assertEqual(carol, saved["Carol"])

    def test_a_found_fault_stays_on_the_renamed_line(self):
        from editor_review_facts import get_editor_review_facts
        from speech_verification_receipt import get_audio_file_version, get_speech_verification_receipt
        from tests.test_speech_verification_receipt import get_report

        def add_fault(root, rows, token):
            path, row = root / rows[2]["audio_path"], rows[2]
            audio = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size": path.stat().st_size}
            receipt = get_speech_verification_receipt(
                get_report(path, row["text"], "The train arrived.", "corroborated_content_difference"), row, token, row["audio_revision"],
                {"version": 1, "text": row["text"], "language": "English", "provenance": "known_leaf", "audio": audio})
            row["speech_verification"] = {**receipt, "audio_file_version": get_audio_file_version(path)}
        book, rows, _ = self.review({"Alice": dict(CLONE), "Al": dict(CLONE)}, modify_rows=add_fault)
        self.assert_all_kept(book, rows)
        facts = get_editor_review_facts(rows, lambda value: str(book.root / value), book.token)
        self.assertEqual(["corroborated_content_difference"], [fact["speech"] for fact in facts if fact["speech"] != "not_checked"])


class FollowedChangeTests(unittest.TestCase):
    """The place of each voice change when a review joins characters (#4230)."""

    ROWS = [{"uid": uid} for uid in "abcd"]
    RESULT = [{"uid": uid} for uid in ("n0", "n1", "a", "n3", "c", "d")]
    MATCHED = {0: 2, 2: 4, 3: 5}

    def get_card(self, points, key="version_timeline", rows=ROWS, result=RESULT, matched=MATCHED):
        voices = {"Alice": {key: points, "seed": 3}, "Bob": {"seed": 4}}
        saved = copy.deepcopy(voices)
        followed = publication_chunks._get_followed_changes(voices, rows, result, matched)
        self.assertEqual(saved, voices)
        self.assertEqual({"Alice": {"seed": 3}, "Bob": {"seed": 4}},
                         {name: {field: value for field, value in card.items() if field != key} for name, card in followed.items()})
        return followed["Alice"][key]

    def test_a_line_without_a_match_counts_on_from_the_line_before_it(self):
        for expected, count, matched, end in (
            ([2, 3, 4, 5], 4, self.MATCHED, 6),
            ([0, 1, 1, 1], 4, {0: 0, 3: 1}, 2),  # but it never passes the next line that is still there
            ([0, 1, 1], 3, {0: 0}, 1),
            ([0, 1, 2], 3, {}, 5),
            ([3, 0, 1], 3, {0: 3, 1: 0}, 4),
            ([], 0, {}, 0),
        ):
            with self.subTest(matched=matched, count=count):
                self.assertEqual(expected, publication_chunks._get_new_places(count, matched, end))

    def test_a_repeated_line_matches_only_between_the_same_two_lines(self):
        for case, old, new, matched, expected in (
                ("a line before it is gone", "ABxC", "AxC", {0: 0, 3: 2}, {2: 1}),
                ("a line before it is new", "AxC", "ANxC", {0: 0, 2: 3}, {1: 2}),
                ("a line before it is gone and one after it is new", "ABxC", "AxNC", {0: 0, 3: 3}, {2: 1}),
                ("at both ends", "xAx", "NxANx", {1: 2}, {0: 1, 2: 4}),
                ("twice before", "AxBxC", "AxC", {0: 0, 4: 2}, {}),
                ("twice after", "AxC", "AxNxC", {0: 0, 2: 4}, {}),
                ("another text", "AxC", "AyC", {0: 0, 2: 2}, {}),
                ("the lines around it changed places", "AxC", "CxA", {0: 2, 2: 0}, {}),
                ("no line", "", "", {}, {})):
            with self.subTest(case=case):
                saved = dict(matched)
                self.assertEqual({**matched, **expected}, publication_chunks._get_local_matches(matched, [*old], [*new]))
                self.assertEqual(saved, matched)

    def test_lines_that_only_trade_speakers_keep_their_places(self):
        """#4647: a review that corrects speakers moves no line, so "No." is not its twin of the other speaker."""
        old = [("Nora", "The gate was open."), ("Al", "No."), ("Bob", "You came."), ("Al", "I did."), ("Bob", "No."), ("Nora", "Go on.")]
        new = [({"Al": "Bob", "Bob": "Al"}.get(speaker, speaker), text) for speaker, text in old]
        for case, before, after in (
                ("nothing else changed", old, new),
                ("the Editor changed the words between them", [*old[:2], ("Bob", "You are here."), *old[3:]], new),
                ("one speaker was corrected", old[:2] + old[-1:], new[:2] + new[-1:])):
            with self.subTest(case=case):
                matched = {0: 0, len(before) - 1: len(after) - 1}
                self.assertEqual(matched, publication_chunks._get_local_matches(matched, before, after))
        # Only Al says it here, so it is the same line.
        self.assertEqual({0: 0, 3: 2, 2: 1}, publication_chunks._get_local_matches({0: 0, 3: 2}, [old[0], old[2], old[1], old[5]], [old[0], old[1], old[5]]))

    @example("ABxC", 1, "")
    @given(st.text("ABCxy", max_size=9), st.integers(0, 8), st.text("xyN", max_size=2))
    def test_a_line_that_stays_is_never_matched_with_another_one(self, old, cut, added):
        """Rule (#4647): one edit replaces one line. Each line outside the edit is matched with itself or not at all."""
        cut = min(cut, len(old))
        new = old[:cut] + added + old[cut + 1:]
        places = {index: index if index < cut else index + len(added) - 1 for index in range(len(old)) if index != cut}
        matched = {index: new.index(key) for index, key in enumerate(old) if old.count(key) == new.count(key) == 1}
        found = publication_chunks._get_local_matches(matched, [*old], [*new])
        self.assertLessEqual(matched.items(), found.items())
        self.assertEqual({}, {index: place for index, place in found.items()
                              if index in places and place != places[index] and index not in matched})

    def test_only_a_change_that_would_move_is_written_again(self):
        saved, lost = {"from_index": 0, "from_uid": "a", "version_id": "x"}, {"from_index": 0, "from_uid": "b", "version_id": "y"}
        kept, there = {**saved, "from_index": 2}, {"from_index": 3, "from_uid": "n3", "version_id": "y"}
        self.assertEqual([kept, there], self.get_card([saved, lost]))
        self.assertEqual([kept, there], self.get_card([lost, saved]))
        in_place = [kept, {"from_index": "5", "from_uid": "d"}]
        self.assertEqual(in_place, self.get_card(in_place))
        # A live UID that disappeared in result is rebound even when its fallback index already matches.
        self.assertEqual([kept, {"from_index": 3, "from_uid": "n3"}, {"from_index": "5", "from_uid": "d"}],
                         self.get_card([{"from_index": 3, "from_uid": "b"}, kept, {"from_index": "5", "from_uid": "d"}]))
        self.assertEqual([kept, {"from_index": 4, "from_uid": "c"}], self.get_card([kept, {"from_index": 2}]))

    def test_rebind_replaces_lost_uids_without_recomputing_positions(self):
        voices = {
            "Alice": {
                "version_timeline": [{"from_index": 2, "from_uid": "a"}, {"from_index": 4, "from_uid": "b"}],
                "style_timeline": [{"from_index": 2, "from_uid": "a"}, {"from_index": 4, "from_uid": "b"}],
            },
            "Single": {"version_timeline": [{"from_index": 4, "from_uid": "b"}]},
        }
        before = copy.deepcopy(voices)
        rebound = publication_chunks._get_rebound_change_uids(voices, {"b": "fresh-b"})
        self.assertEqual(before, voices)
        self.assertEqual([{"from_index": 2, "from_uid": "a"}, {"from_index": 4, "from_uid": "fresh-b"}],
                         rebound["Alice"]["version_timeline"])
        self.assertEqual([{"from_index": 2, "from_uid": "a"}, {"from_index": 4, "from_uid": "fresh-b"}],
                         rebound["Alice"]["style_timeline"])
        self.assertEqual([{"from_index": 4, "from_uid": "b"}], rebound["Single"]["version_timeline"])

    def test_only_an_id_that_this_review_took_away_is_replaced(self):
        for first in ("a", ["odd"]):
            for uid, expected in (("b", "n1"), ("gone before", "gone before"), (None, None)):
                with self.subTest(first=first, uid=uid):
                    self.assertEqual([{"from_index": 0, "from_uid": first}, {"from_index": 1, "from_uid": expected}], self.get_card(
                        [{"from_index": 0, "from_uid": first}, {"from_index": 1, "from_uid": uid}],
                        rows=self.ROWS[:2], result=[{"uid": "a"}, {"uid": "n1"}], matched={0: 0}))

    def test_a_damaged_change_does_not_stop_the_rebind_of_the_others(self):
        lost, live, damaged = {"from_uid": "b", "version_id": "v"}, {"from_uid": "a"}, ["odd", {"from_uid": ["b"]}, {"from_index": 1}]
        voices = {"Alice": {"seed": 3, "version_timeline": [lost, *damaged, live], "style_timeline": "odd"}, "Bob": "odd",
                  "Carol": {"version_timeline": [lost]}}
        self.assertEqual({**voices, "Alice": {**voices["Alice"], "version_timeline": [{**lost, "from_uid": "new"}, *damaged, live]}},
                         publication_chunks._get_rebound_change_uids(voices, {"b": "new"}))

    def test_a_change_behind_the_last_line_names_no_line(self):
        kept, lost = {"from_index": 0, "from_uid": "a"}, {"from_index": 0, "from_uid": "b"}
        self.assertEqual([kept, {"from_index": 1, "from_uid": "b"}],
                         self.get_card([kept, lost], rows=self.ROWS[:2], result=[{"uid": "a"}], matched={0: 0}))

    def test_a_change_that_no_line_reads_and_the_only_change_stay_as_they_are(self):
        kept, lost = {"from_index": 2, "from_uid": "a"}, {"from_index": 0, "from_uid": "b"}
        for points in ([lost], [kept, {"from_index": 9, "from_uid": "gone"}], [{"from_index": 4}, kept]):
            with self.subTest(points=points):
                self.assertEqual(points, self.get_card(points))

    def test_a_damaged_timeline_stays_as_it_is_and_the_other_one_follows(self):
        points = [{"from_index": 0, "from_uid": "a"}, {"from_index": 0, "from_uid": "b"}]
        followed = [{"from_index": 2, "from_uid": "a"}, {"from_index": 3, "from_uid": "n3"}]
        for damaged in ([{"from_index": "x"}, *points], [*points, "text"], [None, None], 5, "text", {}):
            for good, bad in (("style_timeline", "version_timeline"), ("version_timeline", "style_timeline")):
                with self.subTest(damaged=damaged, bad=bad):
                    voices = {"Alice": {good: points, bad: damaged}, "Odd": "card", "None": None}
                    self.assertEqual({**voices, "Alice": {good: followed, bad: damaged}},
                                     publication_chunks._get_followed_changes(voices, self.ROWS, self.RESULT, self.MATCHED))
        both = {"Alice": dict.fromkeys(("style_timeline", "version_timeline"), points)}
        self.assertEqual({"Alice": dict.fromkeys(("style_timeline", "version_timeline"), followed)},
                         publication_chunks._get_followed_changes(both, self.ROWS, self.RESULT, self.MATCHED))

    def test_a_change_that_follows_its_line_is_saved_when_no_card_moves(self):
        raw = b'{"Alice": {}}'
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "voice_config.json").write_bytes(raw)
            for joined, follow, expected in ((0, None, (raw, 0)), (0, dict, (raw, 0)),
                                             (0, lambda cards: {**cards, "Bob": {}}, ({"Alice": {}, "Bob": {}}, 1)),
                                             (3, lambda cards: {**cards, "Bob": {}}, ({"Alice": {}, "Bob": {}}, 3))):
                with self.subTest(joined=joined, expected=expected):
                    get_bytes = binding._get_voice_remap(folder, "voice_config.json", {"Al": "Alice"},
                                                         lambda cards, mapping, joined=joined: (cards, joined), hashlib.sha256(raw).hexdigest())
                    saved, moved = get_bytes(follow)
                    self.assertEqual(expected, (json.loads(saved) if moved else saved, moved))


class RealReviewRouteStandInModelTests(ReviewKeepsAudioCase):
    def test_a_whole_review_waits_once_for_a_busy_adapter_list(self):
        before = [{"speaker": "Alice", "text": "The old mill stands by the river."}, {"speaker": "Bob", "text": "A brief pause."},
                  {"speaker": "Al", "text": "The train arrived on time."}]
        adapters = {name: {"type": "lora", "adapter_id": name, "adapter_path": f"lora_models/{name}", "seed": 3} for name in ("Carol", "Dora")}
        book = self.seed_book(before, {"Alice": {"type": "custom", "voice": "Aiden", "seed": "-1"}, "Bob": dict(SERENA),
                                       "Al": {"type": "ensemble", "members": ["Carol", "Dora"], "seed": 3}, **adapters})
        with patch("voice_manifest.get_resolved_adapter_path", side_effect=TimeoutError) as wait:
            self.review_through_route(book, before)
        self.assertEqual(1, wait.call_count)
        self.assertEqual("ensemble", json.loads(book.voices_path.read_text(encoding="utf-8"))["Alice"]["type"])

    def test_a_chosen_voice_replaces_the_shared_default_and_keeps_the_joined_takes(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Bob", "Good morning."), ("CAROL", "Hello."), ("Bob", "Come in."))]
        placeholder = {"type": "custom", "voice": "Aiden", "seed": -1}
        for chosen in (PRESET, CLONE):
            with self.subTest(chosen=chosen):
                book = self.seed_book(entries, {"Carol": placeholder, "Bob": chosen})
                if chosen == CLONE:
                    clip = book.root / CLONE["ref_audio"]
                    clip.parent.mkdir(parents=True, exist_ok=True)
                    clip.write_bytes(b"RIFF-SYNTH")
                self.review_through_route(book, entries, registry={"Bob": "Carol"})
                rows = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(["Carol", "CAROL", "Carol"], [row["speaker"] for row in rows])
                _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
                self.assertEqual({"Carol": chosen}, saved)
                self.assert_kept(book, rows[0], book.rows[0], "Carol")
                self.assert_reset(rows[1], book.rows)
                self.assert_kept(book, rows[2], book.rows[2], "Carol")

    def test_an_unfinished_voice_gives_way_to_the_joined_voice_for_every_spelling(self):
        """Generation refuses a voice that was picked but never finished, so keeping it for CAROL would silence Bob."""
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Bob", "Good morning."), ("CAROL", "Hello."), ("Bob", "Come in."))]
        for unfinished in ({"type": "clone", "ref_audio": "", "ref_text": ""}, {"type": "ensemble", "members": []},
                           {"type": "lora", "adapter_id": "", "adapter_path": ""}):
            with self.subTest(unfinished["type"]):
                book = self.seed_book(entries, {"Carol": unfinished, "Bob": PRESET})
                self.review_through_route(book, entries, registry={"Bob": "Carol"})
                rows = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(["Carol", "CAROL", "Carol"], [row["speaker"] for row in rows])
                _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
                for index, row in enumerate(rows):
                    name, effective, _ = get_chunk_render_voice_selection(saved, row["speaker"], row, index)
                    self.assertEqual(("custom", PRESET["voice"]), (effective[name]["type"], effective[name].get("voice")))
                self.assert_kept(book, rows[0], book.rows[0], "Carol")
                self.assert_reset(rows[1], book.rows)
                self.assert_kept(book, rows[2], book.rows[2], "Carol")

    def test_an_unfinished_alternate_card_cannot_silence_a_working_preset(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Bob", "Good morning."), ("CAROL", "Hello."), ("Bob", "Come in."))]
        default = {"type": "custom", "voice": "Aiden", "seed": -1}
        for unfinished in (
            {"type": "clone", "ref_audio": "", "ref_text": ""},
            {"type": "ensemble", "members": []},
            {"type": "lora", "adapter_id": "", "adapter_path": ""},
        ):
            with self.subTest(unfinished=unfinished["type"]):
                book = self.seed_book(entries, {"CAROL": unfinished, "Bob": default})
                self.review_through_route(book, entries, registry={"Bob": "Carol"})
                rows = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(["Carol", "CAROL", "Carol"], [row["speaker"] for row in rows])
                _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
                for index, row in enumerate(rows):
                    key, selected, _ = get_chunk_render_voice_selection(saved, row["speaker"], row, index)
                    self.assertEqual(default, selected[key])
                self.assert_kept(book, rows[0], book.rows[0], "Carol")
                self.assert_reset(rows[1], book.rows)
                self.assert_kept(book, rows[2], book.rows[2], "Carol")

    def test_an_unfinished_alternate_card_cannot_silence_a_finished_voice(self):
        # A recording or a voice with saved changes is worth as much as a plain
        # preset. The last two books link to the unfinished card, which joins too.
        design = {"type": "design", "description": "Warm.", "seed": 5}
        clone, group, adapter = ({"type": "clone", "ref_audio": "", "ref_text": ""}, {"type": "ensemble", "members": []},
                                 {"type": "lora", "adapter_id": "", "adapter_path": ""})
        changing = [{**SERENA, "versions": {"older": PRESET}}, {**SERENA, "versions": {"older": PRESET},
                    "version_timeline": [{"from_index": 3, "version_id": "older"}]}]
        join = {"Bob": "Carol"}
        books = [("CAROL", {"CAROL": card, "Bob": voice}, join)
                 for card in (clone, group, adapter) for voice in (CLONE, design, *changing)]
        books += [("Dan", {"CAROL": {"alias_of": "Dan"}, "Dan": card, "Bob": SERENA}, {**join, "Dan": "Carol"})
                  for card in (group, adapter)]
        for other, cards, registry in books:
            with self.subTest(cards=cards):
                entries = [{"speaker": speaker, "text": text} for speaker, text in (
                    ("Bob", "Good morning."), ("Zed", "Hello."), (other, "Welcome."), ("Zed", "Over here."), ("Bob", "Come in."))]
                book = self.seed_book(entries, {**cards, "Zed": PRESET})
                clip = book.root / CLONE["ref_audio"]
                clip.parent.mkdir(parents=True, exist_ok=True)
                clip.write_bytes(b"RIFF-SYNTH")
                self.review_through_route(book, entries, registry=registry)
                rows = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual("Carol", rows[0]["speaker"])
                _refuse_unusable_voices(rows, [0, 2, 4], voices=saved)
                for index in (0, 2, 4):
                    key, selected, _ = get_chunk_render_voice_selection(saved, rows[index]["speaker"], rows[index], index)
                    wanted, before, _ = get_chunk_render_voice_selection(cards, "Bob", rows[index], index)
                    self.assertEqual(before[wanted], selected[key])
                for index in (0, 4):
                    self.assert_kept(book, rows[index], book.rows[index], "Carol")

    def test_an_unfinished_card_cannot_decide_between_two_join_destinations(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("MR SNOW", "Hello."), ("Zed", "Welcome."), ("Bob", "Good morning."),
            ("Zed", "Come inside."), ("ALICE", "Thank you."))]
        empty = {"type": "ensemble", "members": []}
        cards = {"MR SNOW": empty, "alice": empty, "Bob": SERENA, "Zed": PRESET}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"MR SNOW": "Álice", "Bob": "Alice"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual(["Álice", "Zed", "Alice", "Zed", "ALICE"], [row["speaker"] for row in rows])
        _refuse_unusable_voices(rows, [0, 2, 4], voices=saved)
        for index in (0, 2, 4):
            key, voices, _ = get_chunk_render_voice_selection(saved, rows[index]["speaker"], rows[index], index)
            self.assertEqual(SERENA, voices[key])
        self.assert_kept(book, rows[2], book.rows[2], "Alice")

        # The card lookup also matches punctuation. Keep the two exact
        # choices when the Editor can already tell the speakers apart.
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Mr Snow", "Morning."), ("Zed", "Welcome."), ("Carol", "Hello."),
            ("Zed", "Over here."), ("Alice", "Thank you."))]
        cards = {"Mr Snow": empty, "Carol": SERENA, "Alice": PRESET, "Zed": PRESET}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"Alice": "Mr. Snow", "Carol": "Mr Snow"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        _refuse_unusable_voices(rows, [0, 2, 4], voices=saved)
        self.assertEqual(SERENA, saved["Mr Snow"])
        self.assertEqual(PRESET, saved["Mr. Snow"])
        self.assert_kept(book, rows[2], book.rows[2], "Mr Snow")
        self.assert_kept(book, rows[4], book.rows[4], "Mr. Snow")

    def test_a_join_does_not_split_another_speakers_active_spellings(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("CAROL", "Good morning."), ("ALICE", "Hello."), ("Carol", "Come in."))]
        cards = {"CAROL": PRESET, "ALICE": {"alias_of": "CAROL"},
                 "Carol": {"alias_of": "ALICE"}, "Ál": SERENA}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"ALICE": "Al"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual(["CAROL", "Al", "Carol"], [row["speaker"] for row in rows])
        _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
        for index, expected in enumerate((PRESET, SERENA, PRESET)):
            key, selected, _ = get_chunk_render_voice_selection(saved, rows[index]["speaker"], rows[index], index)
            self.assertEqual(expected, selected[key])
        self.assert_kept(book, rows[0], book.rows[0], "CAROL")
        self.assert_reset(rows[1], book.rows)
        self.assert_kept(book, rows[2], book.rows[2], "Carol")

    def test_a_crossed_join_with_no_usable_source_keeps_the_active_spelling_playable(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("AL", "Good morning."), ("alice", "Hello."), ("MR SNOW", "Come in."), ("Bob", "Wait here."))]
        default = {"type": "custom", "voice": "Aiden", "seed": -1}
        cards = {"AL": default, "alice": default, "ALICE": SERENA,
                 "MR SNOW": {"alias_of": "Bob"}, "Bob": {"alias_of": "MR SNOW"}}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"AL": "alice", "MR SNOW": "Alice"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual(["alice", "Alice", "Bob"], [row["speaker"] for row in rows])
        _refuse_unusable_voices(rows, [0, 1], voices=saved)
        for index in (0, 1):
            key, selected, _ = get_chunk_render_voice_selection(saved, rows[index]["speaker"], rows[index], index)
            self.assertEqual(default, selected[key])
        self.assertEqual(cards["ALICE"], saved["ALICE"])

    def test_a_speaker_renamed_in_the_same_review_keeps_the_link_to_the_alternate_source_card(self):
        unassigned = {"type": "custom", "voice": "Aiden", "seed": -1}
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Bob", "Welcome."), ("Zed", "Good afternoon."), ("Alice", "I am glad you came."),
            ("Zed", "Please have a seat."), ("Al", "Come inside."))]
        for label, more in (("direct link", {"Bob": {"alias_of": "AL"}}),
                            ("indirect link", {"Bob": {"alias_of": "Reader"}, "Reader": {"alias_of": "AL"}}),
                            ("a new name without a chosen voice", {"Bob": {"alias_of": "AL"}, "Robert": unassigned}),
                            ("a new name with another spelling", {"Bob": {"alias_of": "AL"}, "ROBERT": unassigned})):
            with self.subTest(label):
                book = self.seed_book(entries, {"Alice": PRESET, "Zed": PRESET, "AL": SERENA, **more})
                self.review_through_route(book, entries, registry={"Bob": "Robert"})
                rows = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(["Robert", "Zed", "Alice", "Zed", "Alice"], [row["speaker"] for row in rows])
                _refuse_unusable_voices(rows, [0, 2, 4], voices=saved)
                name, effective, _ = get_chunk_render_voice_selection(saved, "Robert", rows[0], 0)
                self.assertEqual(SERENA["voice"], effective[name]["voice"])
                self.assert_kept(book, rows[0], book.rows[0], "Robert")
                self.assert_kept(book, rows[2], book.rows[2], "Alice")
                self.assert_reset(rows[4], book.rows)

    def test_an_exact_link_into_a_crossed_join_does_not_block_the_new_spelling(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("BOB", "I will hear them out."), ("Zed", "That sounds fair."),
            ("CAROL", "I can explain."), ("Zed", "Take your time."),
            ("Álice", "Here is what happened."))]
        placeholder = {"type": "custom", "voice": "Aiden", "seed": -1}
        cards = {"BOB": {"alias_of": "CAROL"}, "bob": PRESET, "CAROL": placeholder,
                 "Álice": SERENA, "Zed": PRESET}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"Álice": "CAROL", "CAROL": "Bob"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual(["BOB", "Zed", "Bob", "Zed", "Bob"], [row["speaker"] for row in rows])
        _refuse_unusable_voices(rows, [0, 2, 4], voices=saved)
        for index in (0, 2, 4):
            name, effective, _ = get_chunk_render_voice_selection(saved, rows[index]["speaker"], rows[index], index)
            self.assertEqual(SERENA, effective[name])
        self.assert_kept(book, rows[4], book.rows[4], "Bob")

    def test_a_fallback_source_does_not_veto_a_compatible_exact_join(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("MR SNOW", "Call for help."), ("Zed", "Use the phone."),
            ("Al", "I found it."), ("Zed", "Give me a moment."),
            ("Carol", "Here it is."))]
        placeholder = {"type": "custom", "voice": "Aiden", "seed": -1}
        cards = {"AL": {"alias_of": "Mr Snow"}, "Al": placeholder, "Carol": {"alias_of": "Al"},
                 "Mr Snow": PRESET, "Zed": PRESET}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"MR SNOW": "Ál", "Carol": "Ál"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual(["Ál", "Zed", "Al", "Zed", "Ál"], [row["speaker"] for row in rows])
        _refuse_unusable_voices(rows, [0, 2, 4], voices=saved)
        self.assertEqual(PRESET, saved["Mr Snow"])
        self.assertEqual({"alias_of": "Al"}, saved["Ál"])
        self.assert_kept(book, rows[4], book.rows[4], "Ál")
        self.assert_kept(book, rows[2], book.rows[2], "Al")

    def test_a_new_spelling_skips_a_broken_change_on_an_active_fallback(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("CAROL", "There is space here."), ("Zed", "Please move over."),
            ("Mr Snow", "Thank you for waiting."))]
        fallback = {**SERENA, "versions": {"late": {"alias_of": "Missing"}},
                    "version_timeline": [{"from_index": 1, "version_id": "late"}]}
        book = self.seed_book(entries, {"CAROL": fallback, "Mr Snow": SERENA, "Zed": PRESET})
        self.review_through_route(book, entries, registry={"Mr Snow": "Carol"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual(["CAROL", "Zed", "Carol"], [row["speaker"] for row in rows])
        _refuse_unusable_voices(rows, [0, 2], voices=saved)
        self.assertEqual(fallback, saved["CAROL"])
        self.assertEqual(SERENA, saved["Carol"])
        self.assert_kept(book, rows[0], book.rows[0], "CAROL")
        self.assert_kept(book, rows[2], book.rows[2], "Carol")

    def test_a_saved_version_can_keep_the_old_card_while_a_spelling_follows_the_join(self):
        entries = [{"speaker": "AL", "text": "Good morning."}, {"speaker": "BOB", "text": "Hello."}]
        old = {"alias_of": "BOB"}
        cards = {"AL": old, "BOB": PRESET, "Ál": SERENA, "Mara": {**DESIGN, "versions": {"solo": old}}}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"BOB": "Ál"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        _refuse_unusable_voices(rows, [0, 1], voices=saved)
        self.assertEqual(["AL", "Ál"], [row["speaker"] for row in rows])
        self.assertEqual(cards["Mara"], saved["Mara"])
        self.assertEqual(PRESET, saved["BOB"])
        self.assertEqual("Ál", get_voice_alias(saved["AL"]))
        for index, row in enumerate(rows):
            key, voices, _ = get_chunk_render_voice_selection(saved, row["speaker"], row, index)
            self.assertEqual(SERENA, voices[key])
            self.assert_reset(row, book.rows)

    def test_a_join_does_not_send_a_scheduled_link_back_to_its_new_owner(self):
        entries = [{"speaker": "Ben", "text": "Good morning."}, {"speaker": "Zed", "text": "Welcome."},
                   {"speaker": "MR SNOW", "text": "Come in."}]
        default = {"type": "custom", "voice": "Aiden", "seed": -1}
        cards = {"Ben": {"alias": "Mr. Snow", "versions": {"late": {"alias_of": "Carol"}},
                         "version_timeline": [{"from_index": 1, "version_id": "late"}]},
                 "Mr. Snow": default, "Carol": {"alias_of": "Ben"}, "Zed": PRESET}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"Ben": "Mr. Snow", "MR SNOW": "Carol"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        _refuse_unusable_voices(rows, [0, 2], voices=saved)
        for index in (0, 2):
            key, voices, _ = get_chunk_render_voice_selection(saved, "Carol", rows[index], index)
            self.assertEqual("Aiden", voices[key]["voice"])
            self.assert_kept(book, rows[index], book.rows[index], "Carol")

    def test_a_fallback_link_that_loops_later_cannot_silence_incoming_lines(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Mr. Snow", "I am here."), ("Zed", "Hello."), ("BOB", "Welcome."),
            ("Zed", "Thank you."), ("BOB", "Come in."))]
        default = {"type": "custom", "voice": "Aiden", "seed": -1}
        cards = {"BOB": default, "MR SNOW": {"alias_of": "Carol"}, "Zed": PRESET,
                 "Carol": {**DESIGN, "versions": {"late": {"alias_of": "MR SNOW"}},
                           "version_timeline": [{"from_index": 1, "version_id": "late"}]}}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"BOB": "Mr. Snow"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        _refuse_unusable_voices(rows, [0, 2, 4], voices=saved)
        self.assertEqual(cards["Carol"], saved["Carol"])
        self.assertEqual(cards["MR SNOW"], saved["MR SNOW"])
        for index in (2, 4):
            key, voices, _ = get_chunk_render_voice_selection(saved, "Mr. Snow", rows[index], index)
            self.assertEqual("Aiden", voices[key]["voice"])
            self.assert_kept(book, rows[index], book.rows[index], "Mr. Snow")

    def test_a_change_outside_the_joined_speakers_lines_does_not_replace_a_working_voice(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Bob", "Wait here."), ("Zed", "Hello."), ("Carol", "Good morning."), ("Zed", "Welcome."))]
        linked = {"alias_of": "Reader"}
        cards = {"BOB": linked, "Reader": {**PRESET, "versions": {"late": {"alias_of": "BOB"}},
                                          "version_timeline": [{"from_index": 3, "version_id": "late"}]},
                 "Carol": SERENA, "Zed": PRESET}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"Carol": "Bob"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        self.assert_kept(book, rows[0], book.rows[0], "Bob")
        self.assert_reset(rows[2], book.rows)
        for index in (0, 2):
            key, voices, _ = get_chunk_render_voice_selection(saved, "Bob", rows[index], index)
            self.assertEqual("Ryan", voices[key]["voice"])

    def test_a_broken_later_change_does_not_cost_the_destination_a_working_voice(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Carol", "Good morning."), ("Zed", "Hello."), ("Bob", "Wait here."), ("Zed", "Welcome."))]
        carol = {**SERENA, "versions": {"late": {"alias_of": "Gone"}},
                 "version_timeline": [{"from_index": 2, "version_id": "late"}]}
        for label, bob in (("chosen", PRESET), ("nobody chose it", {"type": "custom", "voice": "Aiden", "seed": -1}),
                           ("not recorded", {"type": "clone", "ref_audio": "", "ref_text": ""}),
                           ("dead link", {"alias_of": "Away"})):
            with self.subTest(joined_voice=label):
                book = self.seed_book(entries, {"CAROL": carol, "BOB": bob, "Zed": PRESET})
                self.review_through_route(book, entries, registry={"Bob": "Carol"})
                rows = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual("Carol", rows[2]["speaker"])
                self.assert_kept(book, rows[0], book.rows[0], "Carol")
                key, voices, _ = get_chunk_render_voice_selection(saved, "Carol", rows[0], 0)
                self.assertEqual("Serena", voices[key]["voice"])

    def test_a_join_checks_the_saved_line_identity_before_the_fallback_index(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Carol", "Hello."), ("Zed", "Over here."), ("Bob", "Good morning."),
            ("Zed", "Welcome."), ("Bob", "Come in."), ("Zed", "Thank you."))]
        for source, anchor, fallback, replace in (("Bob", 0, 6, True), ("Bob", 2, 6, True),
                                                  ("Bob", 5, 0, False), ("BOB", 0, 6, True),
                                                  ("BOB", 1, 0, False), ("BOB", 2, 0, True)):
            with self.subTest(source=source, anchor=anchor):
                book = self.seed_book(entries, {"CAROL": SERENA, source: PRESET, "Zed": PRESET})
                point = {"from_index": fallback, "from_uid": book.rows[anchor]["uid"], "version_id": "gone"}
                card = {**SERENA, "versions": {"gone": {"alias_of": "Missing"}}, "version_timeline": [point]}
                book.voices_path.write_bytes(encode({"CAROL": card, source: PRESET, "Zed": PRESET}))
                self.review_through_route(book, entries, registry={"Bob": "Carol"})
                rows = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(card, saved["CAROL"])
                self.assertEqual(replace, "Carol" in saved)
                effective = resolve_timeline_anchors(saved, rows)
                _refuse_unusable_voices(rows, [0, 2, 4], voices=effective)
                if replace:
                    for index in (0, 2, 4):
                        key, voices, _ = get_chunk_render_voice_selection(effective, "Carol", rows[index], index)
                        self.assertEqual("Ryan", voices[key]["voice"])
                    for index in (2, 4):
                        if source == "BOB" and anchor == 2:
                            # Resetting Bob's line also removed the anchor. The
                            # fallback at zero would now silence the whole part.
                            self.assert_reset(rows[index], book.rows)
                        else:
                            self.assert_kept(book, rows[index], book.rows[index], "Carol")
                else:
                    self.assert_kept(book, rows[0], book.rows[0], "Carol")
                    self.assertEqual(book.rows[anchor]["uid"], rows[anchor]["uid"])

    def test_the_changes_of_another_character_do_not_decide_which_card_a_join_keeps(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Carol", "Hello."), ("Zed", "Over here."), ("Bob", "Good morning."),
            ("Zed", "Welcome."), ("Bob", "Come in."), ("Zed", "Thank you."))]
        for source, anchor, fallback, replace in (("Bob", 5, 0, False), ("BOB", 1, 0, False), ("BOB", 2, 0, True), ("BOB", 4, 0, True)):
            for start in (2, 4):  # Zed's voice changes on a line of Bob, and the join resets that line
                with self.subTest(source=source, anchor=anchor, start=start):
                    book = self.seed_book(entries, {"CAROL": SERENA, source: PRESET, "Zed": PRESET})
                    point = {"from_index": fallback, "from_uid": book.rows[anchor]["uid"], "version_id": "gone"}
                    zed = {**PRESET, "style_timeline": [
                        {"from_index": 1, "from_uid": book.rows[1]["uid"], "character_style": "calm"},
                        {"from_index": 0, "from_uid": book.rows[start]["uid"], "character_style": "loud"}]}
                    cards = {"CAROL": {**SERENA, "versions": {"gone": {"alias_of": "Missing"}}, "version_timeline": [point]},
                             source: PRESET, "Zed": zed}
                    book.voices_path.write_bytes(encode(cards))
                    self.review_through_route(book, entries, registry={"Bob": "Carol"})
                    rows = book.manager.load_chunks()
                    saved = json.loads(book.voices_path.read_bytes())
                    self.assertEqual(replace, "Carol" in saved)
                    self.assertEqual(cards["CAROL"], saved["CAROL"])
                    for index in (1, 3, 5):
                        self.assert_kept(book, rows[index], book.rows[index], "Zed")
                    for index in (2, 4):
                        self.assert_reset(rows[index], book.rows)

    def test_a_link_to_an_empty_clone_cannot_silence_an_incoming_preset(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("bob", "Good morning."), ("Zed", "Hello."), ("AL", "Welcome."),
            ("Zed", "Over here."), ("bob", "Come in."), ("Mr. Snow", "Thank you."))]
        default = {"type": "custom", "voice": "Aiden", "seed": -1}
        empty = {"type": "clone", "ref_audio": "", "ref_text": "", "seed": 5}
        for direct in (True, False):
            with self.subTest(direct=direct):
                cards = {"Al": {"alias_of": "Mr. Snow" if direct else "Reader"},
                         "Mr. Snow": empty, "bob": default, "Zed": PRESET}
                if not direct:
                    cards["Reader"] = {"alias_of": "Mr. Snow"}
                book = self.seed_book(entries, cards)
                self.review_through_route(book, entries, registry={"bob": "AL"})
                rows = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(empty, saved["Mr. Snow"])
                _refuse_unusable_voices(rows, [0, 2, 4], voices=saved)
                for index in (0, 2, 4):
                    key, voices, _ = get_chunk_render_voice_selection(saved, "AL", rows[index], index)
                    self.assertEqual(default, voices[key])
                for index in (0, 4):
                    self.assert_kept(book, rows[index], book.rows[index], "AL")

    def review_through_route(self, book, before, *, registry=None):
        """Drive the real POST /api/review_script route into review_script.main() with a stand-in LLM."""
        aliases_path = book.root / "character_aliases.json"
        aliases_path.write_text(json.dumps(registry) if registry else "{}", encoding="utf-8")

        def fake_create(**kwargs):
            messages = kwargs.get("messages") or []
            user_text = messages[-1]["content"] if messages else ""
            if "SPEAKER LABELS IN THIS SCRIPT:" in user_text:
                payload = json.dumps({"Al": "Alice"})
            else:
                payload = json.dumps([{**row, "instruct": ""} for row in before])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=payload), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10),
            )

        stand_in_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
        )
        captured_commands = []

        def run_inprocess(command, task_name):
            captured_commands.append((task_name, list(command)))
            argv = [command[2], *command[3:]]
            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(book.root)}), \
                 patch.object(sys, "argv", argv), \
                 patch.object(review_script, "ensure_ideal_settings",
                              return_value=(False, {"loaded": True, "context_length": 32768, "parallel": 1}, "fixture")), \
                 patch.object(review_script, "make_run_client", return_value=stand_in_client), \
                 patch.object(review_script, "ensure_cached_or_benchmarked_concurrency", return_value=1), \
                 contextlib.redirect_stdout(io.StringIO()):
                review_script.main()
            return 0

        state = {"review": {"running": False, "logs": [], "cancel": False}}
        app = FastAPI()
        app.include_router(script_routes.router)
        with patch.object(core, "DATA_DIR", str(book.root)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(book.root)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(book.script_path)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "VOICE_CONFIG_PATH", str(book.voices_path)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "CHARACTER_ALIASES_PATH", str(aliases_path)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "process_state", state), \
             patch_family(SCRIPT_ROUTER_FAMILY, "check_global_gpu_lock"), \
             patch_family(SCRIPT_ROUTER_FAMILY, "run_process", side_effect=run_inprocess), \
             patch.object(core, "process_state", state), \
             patch.object(core, "_task_claims", {}), \
             patch_family(SCRIPT_ROUTER_FAMILY, "_task_log_path",
                          return_value=str(book.root / "logs" / "api" / "review.log")), \
             TestClient(app) as client:
            response = client.post("/api/review_script", json={"dedupe_speakers": True})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual("started", response.json()["status"])

        self.assertEqual(1, len(captured_commands))
        self.assertEqual("review", captured_commands[0][0])
        self.assertIn("--dedupe-speakers", captured_commands[0][1])

    def test_a_join_preserves_the_voice_of_a_spelling_still_in_the_script(self):
        default = {"type": "custom", "voice": "Aiden", "seed": -1}
        for middle, cards, middle_voice, winner in (
                ("Ál", {"ÁL": SERENA, "Alice": PRESET}, SERENA, PRESET),
                ("Ál", {"ÁL": SERENA, "Alice": default}, SERENA, SERENA),
                ("Álice", {"Al": SERENA, "ÁLICE": default}, default, default),
                ("Álice", {"Al": SERENA, "Alice": default}, SERENA, SERENA),
                ("Álice", {"Al": SERENA, "ALICE": default}, default, default),
                ("Álice", {"Al": SERENA, "ÁLICE": CLONE}, CLONE, CLONE)):
            with self.subTest(middle=middle, cards=cards):
                entries = [{"speaker": "Alice", "text": "The door opened."},
                           {"speaker": middle, "text": "I heard it."},
                           {"speaker": "Al", "text": "So did I."}]
                book = self.seed_book(entries, cards)
                self.review_through_route(book, entries)
                rows = ProjectManager(str(book.root)).load_chunks()
                self.assertEqual(["Alice", middle, "Alice"], [row["speaker"] for row in rows])
                saved = json.loads(book.voices_path.read_bytes())
                _refuse_unusable_voices(book.rows, [0, 1], voices=cards)
                _refuse_unusable_voices(rows, [2], voices=saved)
                if winner == default:
                    self.assertEqual(cards, saved)
                for index, expected in enumerate((winner, middle_voice, winner)):
                    key, voices, _ = get_chunk_render_voice_selection(saved, rows[index]["speaker"], rows[index], index)
                    self.assertEqual(expected, voices.get(key))
                if middle_voice == SERENA and middle == "Álice":
                    self.assert_reset(rows[1], book.rows)
                else:
                    self.assert_kept(book, rows[1], book.rows[1], middle)
                if winner == SERENA:
                    self.assert_reset(rows[0], book.rows)
                    self.assert_kept(book, rows[2], book.rows[2], "Alice")
                else:
                    self.assert_kept(book, rows[0], book.rows[0], "Alice")
                    self.assert_reset(rows[2], book.rows)
                if winner == CLONE:
                    self.assertEqual({"ÁLICE": CLONE}, saved)

    def test_new_spelling_uses_the_voice_shared_by_joined_and_surviving_speakers(self):
        before = [
            {"speaker": "Álice", "text": "The gate is open."},
            {"speaker": "Zed", "text": "I can see it."},
            {"speaker": "Al", "text": "We can leave now."},
        ]
        book = self.seed_book(before, {"Álice": SERENA, "ALICE": PRESET, "Al": SERENA, "Zed": PRESET})
        self.review_through_route(book, before, registry={"Al": "Alice"})

        saved = json.loads(book.voices_path.read_bytes())
        rows = book.manager.load_chunks()
        self.assertEqual(PRESET, saved["ALICE"])
        self.assertEqual(SERENA, saved["Alice"])
        _refuse_unusable_voices(rows, [0, 2], voices=saved)
        self.assert_kept(book, rows[0], book.rows[0], "Álice")
        self.assert_kept(book, rows[2], book.rows[2], "Alice")

    def test_two_unused_cards_that_differ_do_not_cost_the_joined_speaker_a_voice(self):
        """Only Al speaks. Old cards of Alice disagree, but no line uses them, so there is nothing to choose."""
        unset = {"type": "custom", "voice": "Aiden", "seed": -1}
        for first, second, speakers in ((PRESET, SERENA, ("Al", "Zed", "Al")), (PRESET, unset, ("Al", "Zed", "Al")),
                                        (PRESET, SERENA, ("Al", "Zed", "Álice")), (PRESET, SERENA, ("Al", "Zed", "Ally"))):
            with self.subTest(second=second, speakers=speakers):
                before = [{"speaker": speaker, "text": text} for speaker, text in zip(
                    speakers, ("The gate is open.", "I can see it.", "We can leave now."), strict=True)]
                own = {"type": "custom", "voice": "Dylan", "seed": 7}
                book = self.seed_book(before, {"Alice": first, "ALICE": second, "Al": own, "Ally": own, "Zed": PRESET})
                self.review_through_route(book, before, registry={"Al": "Álice", "Ally": "Álice"})

                saved = json.loads(book.voices_path.read_bytes())
                rows = book.manager.load_chunks()
                self.assertEqual((first, second, own), (saved["Alice"], saved["ALICE"], saved["Álice"]))
                _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
                for index, speaker in enumerate(speakers):
                    if speaker in ("Al", "Ally"):
                        self.assert_kept(book, rows[index], book.rows[index], "Álice")

    def test_two_cards_that_differ_still_need_a_choice_if_a_line_uses_one(self):
        before = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Al", "The gate is open."), ("Zed", "I can see it."), ("Alice", "We can leave now."))]
        cards = {"Alice": SERENA, "ALICE": PRESET, "Al": {"type": "custom", "voice": "Dylan", "seed": 7}, "Zed": PRESET}
        book = self.seed_book(before, cards)
        self.review_through_route(book, before, registry={"Al": "Álice"})

        self.assertEqual(cards, json.loads(book.voices_path.read_bytes()))
        rows = book.manager.load_chunks()
        self.assert_kept(book, rows[2], book.rows[2], "Alice")
        with self.assertRaises(core.AppError) as refused:
            _refuse_unusable_voices(rows, [0], voices=cards)
        self.assertEqual(409, refused.exception.status_code)

    def test_two_new_spellings_share_the_first_chosen_voice(self):
        before = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Al", "Come in."), ("Zed", "Hello."), ("Alice", "Thank you."))]
        unset = {"type": "custom", "voice": "Aiden", "seed": -1}
        for other, first, expected in (("CAROL", PRESET, PRESET), ("Cárol", unset, SERENA)):
            with self.subTest(other=other):
                book = self.seed_book(before, {"Al": first, "Zed": PRESET, "Alice": SERENA})
                self.review_through_route(book, before, registry={"Al": "Carol", "Alice": other})
                rows = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(["Carol", "Zed", other], [row["speaker"] for row in rows])
                _refuse_unusable_voices(rows, [0, 2], voices=saved)
                for index, original in ((0, first), (2, SERENA)):
                    name = rows[index]["speaker"]
                    key, voices, _ = get_chunk_render_voice_selection(saved, name, rows[index], index)
                    self.assertEqual(expected, voices.get(key))
                    if original == expected:
                        self.assert_kept(book, rows[index], book.rows[index], name)
                    else:
                        self.assert_reset(rows[index], book.rows)

    def test_join_keeps_the_active_ensemble_of_another_speaker(self):
        before = [
            {"speaker": "Bob", "text": "The gate is open."},
            {"speaker": "Zed", "text": "I can see it."},
            {"speaker": "Al", "text": "We can leave now."},
        ]
        group = {"type": "ensemble", "members": ["AL", "Zed"]}
        book = self.seed_book(before, {"Bob": group, "Alice": PRESET, "AL": SERENA, "Zed": PRESET})
        self.review_through_route(book, before, registry={"Al": "Alice"})

        saved = json.loads(book.voices_path.read_bytes())
        rows = book.manager.load_chunks()
        speaker, cards, _ = get_chunk_render_voice_selection(saved, "Bob", rows[0], 0)
        self.assertEqual(["AL", "Zed"], resolve_flat_ensemble_members(cards, cards[speaker]))
        self.assertEqual(SERENA, saved["AL"])
        self.assert_kept(book, rows[0], book.rows[0], "Bob")
        self.assert_reset(rows[2], book.rows)

    def test_two_names_join_a_spelling_that_shares_the_chosen_voice(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Al", "Welcome."), ("Alice", "Come inside."), ("Ally", "Thank you."))]
        cards = {"alice": PRESET, "Alice": {"alias_of": "Al"}, "Al": SERENA,
                 "Ally": {"type": "custom", "voice": "Aiden", "seed": -1}}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"Al": "Álice", "Ally": "Álice"})
        saved = json.loads(book.voices_path.read_bytes())
        rows = book.manager.load_chunks()
        self.assertEqual(PRESET, saved["alice"])
        _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
        self.assert_kept(book, rows[0], book.rows[0], "Álice")
        self.assert_kept(book, rows[1], book.rows[1], "Alice")
        self.assert_reset(rows[2], book.rows)

    def test_a_join_keeps_unrelated_exact_links_to_the_alternate_source_card(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Bob", "Welcome."), ("Zed", "Good afternoon."), ("Alice", "I am glad you came."),
            ("Zed", "Please have a seat."), ("Al", "Come inside."))]
        for key in ("AL", "Al"):
            for indirect in (False, True):
                with self.subTest(key=key, indirect=indirect):
                    cards = {"Alice": PRESET, "Zed": PRESET, key: SERENA,
                             "Bob": {"alias_of": "Reader" if indirect else key}}
                    if indirect:
                        cards["Reader"] = {"alias_of": key}
                    book = self.seed_book(entries, cards)
                    self.review_through_route(book, entries)
                    rows = book.manager.load_chunks()
                    saved = json.loads(book.voices_path.read_bytes())
                    self.assertEqual(["Bob", "Zed", "Alice", "Zed", "Alice"], [row["speaker"] for row in rows])
                    _refuse_unusable_voices(rows, [0, 2, 4], voices=saved)
                    name, effective, _ = get_chunk_render_voice_selection(saved, "Bob", rows[0], 0)
                    self.assertEqual((SERENA if key == "AL" else PRESET)["voice"], effective[name]["voice"])
                    if key == "AL":
                        self.assert_kept(book, rows[0], book.rows[0], "Bob")
                    else:
                        self.assert_reset(rows[0], book.rows)
                    self.assert_kept(book, rows[2], book.rows[2], "Alice")
                    self.assert_reset(rows[4], book.rows)

    def test_a_join_preserves_links_to_the_alternate_destination_card(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Alice", "Please take a seat."), ("Bob", "I am happy to be here."), ("Al", "Thank you."))]
        placeholder = {"type": "custom", "voice": "Aiden", "seed": -1}
        for key in ("Alice", "ALICE"):
            for mode in ("direct", "indirect", "scheduled"):
                with self.subTest(key=key, mode=mode):
                    bob = {"alias_of": key}
                    cards = {key: placeholder, "Al": SERENA, "Bob": bob}
                    if mode == "indirect":
                        cards.update(Bob={"alias_of": "Reader"}, Reader={"alias": key})
                    elif mode == "scheduled":
                        cards["Bob"] = {**PRESET, "versions": {"loan": bob},
                                        "version_timeline": [{"from_index": 1, "version_id": "loan"}]}
                    book = self.seed_book(entries, cards)
                    self.review_through_route(book, entries)
                    saved = json.loads(book.voices_path.read_bytes())
                    rows = book.manager.load_chunks()
                    self.assertEqual(["Alice", "Bob", "Alice"], [row["speaker"] for row in rows])
                    _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
                    speaker, effective, _ = get_chunk_render_voice_selection(saved, "Bob", rows[1], 1)
                    if key == "ALICE":
                        self.assertEqual(placeholder, saved[key])
                        self.assertEqual("Aiden", effective[speaker]["voice"])
                        self.assert_kept(book, rows[1], book.rows[1], "Bob")
                    else:
                        self.assertEqual("Serena", effective[speaker]["voice"])
                        self.assert_reset(rows[1], book.rows)
                    self.assertEqual(SERENA, saved["Alice"])
                    self.assert_reset(rows[0], book.rows)
                    self.assert_kept(book, rows[2], book.rows[2], "Alice")

    def test_a_renamed_borrower_keeps_the_alternate_destination_voice(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Alice", "Good to see you."), ("Bob", "Come inside."), ("Al", "Thank you."))]
        placeholder = {"type": "custom", "voice": "Aiden", "seed": -1}
        for key in ("ALICE", "Alice"):
            with self.subTest(key=key):
                cards = {key: placeholder, "Al": SERENA, "Bob": {"alias_of": key}, "ROBERT": placeholder}
                book = self.seed_book(entries, cards)
                self.review_through_route(book, entries, registry={"Bob": "Robert"})
                saved = json.loads(book.voices_path.read_bytes())
                rows = book.manager.load_chunks()
                self.assertEqual(["Alice", "Robert", "Alice"], [row["speaker"] for row in rows])
                _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
                speaker, effective, _ = get_chunk_render_voice_selection(saved, "Robert", rows[1], 1)
                self.assertEqual(SERENA, saved["Alice"])
                if key == "ALICE":
                    self.assertEqual(placeholder, effective[speaker])
                    self.assert_kept(book, rows[1], book.rows[1], "Robert")
                else:
                    self.assertEqual(SERENA, effective[speaker])
                    self.assert_reset(rows[1], book.rows)
                self.assert_kept(book, rows[2], book.rows[2], "Alice")

    def test_a_join_preserves_an_ensemble_using_the_alternate_destination_card(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Alice", "Good to see you."), ("Mara", "Come inside."), ("bob", "Thanks for having us."))]
        placeholder = {"type": "custom", "voice": "Aiden", "seed": -1}
        group = {"type": "ensemble", "members": ["Colin", "Danny"]}
        cards = {"ALICE": placeholder, "Bob": group, "Colin": SERENA, "Danny": PRESET,
                 "Mara": {"type": "ensemble", "members": ["ALICE", "Danny"]}}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"bob": "Alice"})
        saved = json.loads(book.voices_path.read_bytes())
        rows = book.manager.load_chunks()
        self.assertEqual("Alice", rows[2]["speaker"])
        _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
        speaker, effective, _ = get_chunk_render_voice_selection(saved, "Mara", rows[1], 1)
        self.assertEqual(["ALICE", "Danny"], resolve_flat_ensemble_members(effective, effective[speaker]))
        self.assertEqual(placeholder, saved["ALICE"])
        self.assertEqual(group, saved["Alice"])
        self.assert_kept(book, rows[1], book.rows[1], "Mara")
        self.assert_kept(book, rows[2], book.rows[2], "Alice")

    def test_a_join_does_not_send_a_borrowed_voice_change_back_to_its_owner(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Al", "Come inside."), ("Zed", "Hello."), ("Bob", "Welcome."), ("Alice", "Thank you."))]
        unset = {"type": "custom", "voice": "Aiden", "seed": -1}
        for link in ({"alias_of": "Alice"}, {"type": "ensemble", "members": ["Alice", "Zed"]}):
            for borrowed in (True, False):
                with self.subTest(link=link, borrowed=borrowed):
                    timed = {**PRESET, "versions": {"later": link},
                             "version_timeline": [{"from_index": 0, "version_id": "later"}]}
                    cards = {"Alice": unset, "Zed": SERENA, "Bob": timed if borrowed else PRESET,
                             "AL": {"alias_of": "Bob"} if borrowed else timed}
                    book = self.seed_book(entries, cards)
                    self.review_through_route(book, entries, registry={"Al": "Alice"})
                    saved = json.loads(book.voices_path.read_bytes())
                    rows = book.manager.load_chunks()
                    self.assertEqual("Alice", rows[0]["speaker"])
                    _refuse_unusable_voices(rows, [0, 2, 3], voices=saved)
                    key, voices, _ = get_chunk_render_voice_selection(saved, "Alice", rows[0], 0)
                    self.assertEqual("Aiden", voices[key]["voice"])
                    if borrowed:
                        self.assertEqual(timed, saved["Bob"])
                    if "members" in link:
                        self.assert_reset(rows[0], book.rows)
                    else:
                        self.assert_kept(book, rows[0], book.rows[0], "Alice")
                    for index in (2, 3):
                        self.assert_kept(book, rows[index], book.rows[index], entries[index]["speaker"])

    def test_a_join_preserves_which_alias_the_version_uses(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Bob", "Welcome."), ("Zed", "Good afternoon."), ("Al", "Come inside."))]
        for base, version in (({"alias_of": "Zed"}, {"alias": "Al"}), ({"alias": "Al"}, {"alias": "Zed"})):
            with self.subTest(base=base):
                bob = {**base, "versions": {"later": version},
                       "version_timeline": [{"from_index": 0, "version_id": "later"}]}
                book = self.seed_book(entries, {"Alice": PRESET, "Al": SERENA, "Zed": CLONE, "Bob": bob})
                self.review_through_route(book, entries, registry={"Al": "Alice"})
                saved = json.loads(book.voices_path.read_bytes())
                rows = book.manager.load_chunks()
                self.assertEqual("Zed", get_chunk_render_voice_selection(saved, "Bob", rows[0], 0)[0])
                self.assert_kept(book, rows[0], book.rows[0], "Bob")

    def test_another_spelling_keeps_the_voice_that_alice_borrowed(self):
        """Alice is linked to Al. The review moves his voice to her card, and Álice speaks with that card too."""
        entries = [{"speaker": "Alice", "text": "The door opened."}, {"speaker": "Álice", "text": "I heard it."},
                   {"speaker": "Al", "text": "So did I."}]
        cards = {"Alice": {"alias_of": "Al"}, "Al": SERENA}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries)
        rows = ProjectManager(str(book.root)).load_chunks()
        self.assertEqual({"Alice": SERENA}, json.loads(book.voices_path.read_bytes()))
        for row, old, speaker in zip(rows, book.rows, ("Alice", "Álice", "Alice"), strict=True):
            self.assert_kept(book, row, old, speaker)

    def test_a_live_alias_follows_a_versioned_join_and_keeps_only_matching_takes(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Ally", "It is early."), ("Bob", "Time to leave."), ("Ally", "Already?"), ("Carol", "Yes."))]
        timed = {**PRESET, "versions": {"old": SERENA},
                 "version_timeline": [{"from_index": 1, "version_id": "old"}]}
        book = self.seed_book(entries, {"Bob": timed, "Carol": SERENA, "Ally": {"alias_of": "Bob"}})
        self.review_through_route(book, entries, registry={"Bob": "Carol"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual("Carol", get_voice_alias(saved["Ally"]))
        self.assert_reset(rows[0], book.rows)
        for index, speaker in enumerate(("Carol", "Ally", "Carol"), 1):
            self.assert_kept(book, rows[index], book.rows[index], speaker)

    def select_saved_voice(self, book, speaker, version):
        app = FastAPI()
        app.include_router(voice_routes.router)
        with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(book.script_path)), \
             patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(book.voices_path)), \
             TestClient(app) as client:
            response = client.post(f"/api/voices/{speaker}/versions/{version}/select")
        self.assertEqual(200, response.status_code, response.text)
        return response.json()["config"]

    def test_a_returning_speaker_can_select_the_version_from_before_the_join(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Ally", "Here we are."), ("Bob", "I need to go."), ("Ally", "Safe travels."), ("Carol", "Bye."))]
        bob = {**PRESET, "versions": {"old": {"voice": "Vivian", "seed": 11}},
               "version_timeline": [{"from_index": 1, "version_id": "old"}]}
        carol = {**SERENA, "versions": {"later": {"voice": "Aiden", "seed": 81}},
                 "version_timeline": [{"from_index": 2, "version_id": "later"}]}
        book = self.seed_book(entries, {"Bob": bob, "Carol": carol, "Ally": {"alias_of": "Bob"}})
        self.review_through_route(book, entries, registry={"Bob": "Carol"})
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual("Carol", get_voice_alias(saved["Ally"]))
        published = json.loads(book.script_path.read_bytes())
        self.assertNotIn("Bob", {row["speaker"] for row in published})
        self.publish_review(book, [*published, {"speaker": "Bob", "text": "I am back."}])
        self.assertEqual("Vivian", self.select_saved_voice(book, "Bob", "old")["voice"])
        self.assertEqual("Aiden", self.select_saved_voice(book, "Carol", "later")["voice"])
        self.assertEqual((bob, carol), (saved["Bob"], saved["Carol"]))

    def test_review_repairs_a_live_loop_and_keeps_the_unused_voice_selectable(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Alice", "It is early."), ("Dora", "I know."), ("Al", "Time to go."), ("Bob", "Already?"))]
        cards = {"Alice": {"alias_of": "Bob", "versions": {"solo": {**PRESET, "alias_of": ""}}},
                 "Bob": {"alias_of": "Alice", "style_timeline": [{"from_index": 1, "character_style": "Soft"}]},
                 "Al": SERENA, "Dora": {"alias_of": "Al"}}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"Al": "Alice"})
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual("Alice", get_voice_alias(saved["Dora"]))
        rows = book.manager.load_chunks()
        self.assertEqual(["Alice", "Dora", "Alice", "Bob"], [row["speaker"] for row in rows])
        for index, row in enumerate(rows):
            key, voices, _ = get_chunk_render_voice_selection(saved, row["speaker"], row, index)
            self.assertEqual(("Alice", "Serena"), (key, voices[key]["voice"]))
        self.assertEqual("Ryan", self.select_saved_voice(book, "Alice", "solo")["voice"])

    def test_review_repairs_the_early_cycle_without_retiring_later_takes(self):
        self.check_cycle_repair(SERENA, "Alice", {})

    def test_review_repairs_a_cycle_when_the_donor_borrows_its_base_voice(self):
        self.check_cycle_repair({"alias_of": "SerenaVoice"}, "Alice", {"SerenaVoice": SERENA})

    def test_review_follows_a_live_link_past_an_unused_saved_voice(self):
        reader = {"alias_of": "Alice", "versions": {"archive": {**SERENA, "alias_of": ""}}}
        self.check_cycle_repair(SERENA, "Reader", {"Reader": reader})

    def seed_book_with_wavs(self, entries, cards):
        from tests.property_rules_state_harness import write_tiny_wav

        def record_takes(root, rows, _token):
            for index, row in enumerate(rows):
                write_tiny_wav(root / row["audio_path"], frames=800 + index)
                row["_retained_take"] = make_retained_take(root, row)

        book = self.seed_book(entries, cards, modify_rows=record_takes)
        book.audio_by_path = {path: (book.root / path).read_bytes() for path in book.audio_by_path}
        return book

    def check_cycle_repair(self, base, later, extra):
        speakers = ("Alice", "Zed", "Dora", "Zed", "Al", "Zed", "Bob", "Zed", "Alice")
        entries = [{"speaker": speaker, "text": f"Read line {index}."} for index, speaker in enumerate(speakers)]
        cards = {**extra, "Alice": {"alias_of": "Bob"}, "Dora": {"alias_of": "Al"}, "Zed": PRESET,
                 "Bob": {"alias_of": "Alice", "versions": {"solo": {**PRESET, "alias_of": ""}},
                         "version_timeline": [{"from_index": 2, "version_id": "solo"}]},
                 "Al": {**base, "versions": {"later": {"alias_of": later}},
                        "version_timeline": [{"from_index": 2, "version_id": "later"}]}}
        book = self.seed_book_with_wavs(entries, cards)
        self.review_through_route(book, entries, registry={"Al": "Alice"})
        saved = json.loads(book.voices_path.read_bytes())
        rows = book.manager.load_chunks()
        self.assertEqual(["Alice" if s == "Al" else s for s in speakers], [row["speaker"] for row in rows])
        self.assertEqual("Alice", get_voice_alias(saved["Dora"]))
        for name, card in extra.items():
            self.assertEqual(card, saved[name])
        _refuse_unusable_voices(rows, list(range(len(rows))), voices=saved)
        retired = {record["uid"] for bundle in AudioTakeHistory(book.root).list_retired_bundles()
                   for record in bundle["records"]}
        self.assertEqual({book.rows[0]["uid"]}, retired)  # Only the original cycle had no playable voice.
        for index, row in enumerate(rows):
            key, voices, _ = get_chunk_render_voice_selection(saved, row["speaker"], row, index)
            self.assertEqual("Serena" if index == 0 else "Ryan", voices[key]["voice"])
            if index:
                self.assert_kept(book, row, book.rows[index], row["speaker"])
                self.assertNotIn(book.rows[index]["uid"], retired)

    def test_review_redirects_an_early_link_despite_a_separate_broken_ensemble(self):
        entries = [{"speaker": speaker, "text": f"Read line {index}."}
                   for index, speaker in enumerate(("Eve", "Bob", "Ally", "Carol", "Eve"))]
        group = {"alias_of": "", "type": "ensemble", "members": ["Dora", "Missing"]}
        cards = {"Bob": {**PRESET, "versions": {"old": {"voice": "Vivian"}},
                         "version_timeline": [{"from_index": 1, "version_id": "old"}]},
                 "Carol": SERENA, "Dora": PRESET, "Ally": {"alias_of": "Bob"},
                 "Eve": {"alias_of": "Ally", "versions": {"group": group},
                         "version_timeline": [{"from_index": 4, "version_id": "group"}]}}
        book = self.seed_book_with_wavs(entries, cards)
        self.review_through_route(book, entries, registry={"Bob": "Carol"})
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual({**cards, "Ally": {"alias_of": "Carol"}}, saved)
        for speaker, index in (("Eve", 0), ("Ally", 2)):
            key, voices, _ = get_chunk_render_voice_selection(saved, speaker, {}, index)
            self.assertEqual(("Carol", "Serena"), (key, voices[key]["voice"]))
        for config in (cards, saved):
            key, voices, _ = get_chunk_render_voice_selection(config, "Eve", {}, 4)
            with self.assertRaisesRegex(ValueError, "member 'Missing' has no voice"):
                resolve_flat_ensemble_members(voices, voices[key])

    def test_selecting_a_saved_alias_still_borrows_the_original_timed_voice(self):
        entries = [{"speaker": speaker, "text": f"Read line {index}."}
                   for index, speaker in enumerate(("Bob", "Ally", "Keeper", "Carol"))]
        for field in ("alias", "alias_of"):
            with self.subTest(field=field):
                cards = {"Bob": {**PRESET, "versions": {"old": {"voice": "Vivian"}},
                                 "version_timeline": [{"from_index": 1, "version_id": "old"}]},
                         "Carol": SERENA, "Ally": {"alias_of": "Bob"},
                         "Keeper": {"alias_of": "Bob", "versions": {"archive": {field: "Bob"}}}}
                book = self.seed_book(entries, cards)
                self.review_through_route(book, entries, registry={"Bob": "Carol"})
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual("Carol", get_voice_alias(saved["Ally"]))
                self.assertEqual("Carol", get_voice_alias(saved["Keeper"]))
                self.select_saved_voice(book, "Keeper", "archive")
                selected = json.loads(book.voices_path.read_bytes())
                key, voices, _ = get_chunk_render_voice_selection(selected, "Keeper", {}, 2)
                self.assertEqual(("Bob", "Vivian"), (key, voices[key]["voice"]))

    def test_review_redirects_only_the_independent_alias_when_a_saved_voice_needs_reader(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Ally", "Good morning."), ("Bob", "Welcome."), ("Ally", "Who is here?"),
            ("Carol", "Just us."), ("Reader", "Hello."), ("Keeper", "Come in."))]
        cards = {"Bob": {**PRESET, "versions": {"old": {"voice": "Vivian", "seed": 11}},
                         "version_timeline": [{"from_index": 1, "version_id": "old"}]},
                 "Carol": {"alias_of": "Reader", "versions": {"later": {**PRESET, "voice": "Aiden", "alias_of": ""}},
                           "version_timeline": [{"from_index": 2, "version_id": "later"}]},
                 "Reader": {"alias_of": "Bob"}, "Keeper": {**SERENA, "versions": {"archive": {"alias_of": "Reader"}}},
                 "Ally": {"alias_of": "Bob"}}
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"Bob": "Carol"})
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual({**cards, "Ally": {"alias_of": "Carol"}}, saved)
        rows = book.manager.load_chunks()
        self.assert_kept(book, rows[0], book.rows[0], "Ally")
        self.assert_reset(rows[2], book.rows)
        self.assert_kept(book, rows[4], book.rows[4], "Reader")
        self.select_saved_voice(book, "Keeper", "archive")
        selected = json.loads(book.voices_path.read_bytes())
        for index, expected in ((2, "Aiden"), (4, "Vivian"), (5, "Vivian")):
            key, voices, _ = get_chunk_render_voice_selection(selected, rows[index]["speaker"], rows[index], index)
            self.assertEqual(expected, voices[key]["voice"])

    def test_a_linked_voice_version_keeps_its_own_timeline_after_join(self):
        entries = [{"speaker": "Alice", "text": "The door is open."},
                   {"speaker": "Bob", "text": "Please come inside."},
                   {"speaker": "Alice", "text": "I put down the lamp."},
                   {"speaker": "Bob", "text": "Here is a chair."},
                   {"speaker": "Al", "text": "It is warm here."}]
        later = {"type": "custom", "voice": "Aiden", "seed": 81}
        for anchored in (False, True):
            with self.subTest(anchored=anchored):
                target = {**PRESET, "versions": {"borrowed": {"alias_of": "AL"}, "solo": PRESET},
                          "version_timeline": [{"from_index": 0, "version_id": "borrowed"}]}
                source = {**SERENA, "versions": {"later": later},
                          "version_timeline": [{"from_index": 2, "version_id": "later"}]}
                voices = {"ALICE": target, "AL": source, "Bob": PRESET}
                book = self.seed_book(entries, voices)
                if anchored:
                    target["version_timeline"] = [
                        {"from_index": 4, "from_uid": book.rows[i]["uid"], "version_id": version}
                        for i, version in ((0, "borrowed"), (4, "solo"))
                    ]
                    book.voices_path.write_bytes(encode(voices))

                self.review_through_route(book, entries)
                rows = ProjectManager(str(book.root)).load_chunks()
                self.assertEqual("Alice", rows[4]["speaker"])
                self.assert_kept(book, rows[2], book.rows[2], "Alice")
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(source, saved.get("AL"))
                effective = resolve_timeline_anchors(saved, rows)
                key, rendered, _ = get_chunk_render_voice_selection(effective, "Alice", rows[2], 2)
                self.assertEqual(later["voice"], rendered[key]["voice"])

    def test_join_keeps_the_timed_voice_used_by_another_speakers_version(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Alice", "The tide is rising."), ("Bob", "The rope is ready."),
            ("Zed", "Another minute."), ("Bób", "I will hold it."), ("Al", "Stand clear."))]
        timed = {**SERENA, "versions": {"later": {"type": "custom", "voice": "Aiden", "seed": 81}},
                 "version_timeline": [{"from_index": 2, "version_id": "later"}]}
        borrowed = {**PRESET, "versions": {"borrowed": {"alias_of": "Reader"}},
                    "version_timeline": [{"from_index": 0, "version_id": "borrowed"}]}
        cards = {"ALICE": PRESET, "AL": timed, "Reader": {"alias_of": "AL"},
                 "Bob": borrowed, "Bób": timed, "Zed": PRESET}
        book = self.seed_book(entries, cards)
        _refuse_unusable_voices(book.rows, [1, 3], voices=cards)

        self.review_through_route(book, entries)

        rows = ProjectManager(str(book.root)).load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        self.assertEqual("Alice", rows[4]["speaker"])
        self.assertEqual(timed, saved["AL"])
        self.assertEqual(cards["Reader"], saved["Reader"])
        _refuse_unusable_voices(rows, [1, 3], voices=saved)
        self.assert_kept(book, rows[1], book.rows[1], "Bob")
        self.assert_kept(book, rows[3], book.rows[3], "Bób")

    def test_join_keeps_members_of_an_unscheduled_destination_version(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Alice", "The hall is empty."), ("Bob", "A brief pause."), ("Al", "They left already."))]
        cards = {"Alice": {**PRESET, "versions": {"group": {"type": "ensemble", "members": ["AL", "Bob"]}}},
                 "AL": SERENA, "Bob": PRESET}
        book = self.seed_book(entries, cards)

        self.review_through_route(book, entries)

        saved = json.loads(book.voices_path.read_bytes())
        selected = {**saved, "Alice": get_voice_config_for_version(saved["Alice"], "group")}
        name, rendered, _ = get_chunk_render_voice_selection(selected, "Alice", entries[0], 0)
        members = resolve_flat_ensemble_members(rendered, rendered[name])
        self.assertEqual(["AL", "Bob"], members)
        self.assertEqual([SERENA, PRESET], [rendered[member] for member in members])

    def test_a_link_with_its_own_versions_keeps_both_voices_and_takes(self):
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Alice", "The tide is low."), ("Bob", "Time to go."), ("Alice", "Ready."),
            ("Bob", "All aboard."), ("Al", "Wait."))]
        later = {**PRESET, "alias_of": ""}
        alice = {"alias_of": "Al", "versions": {"later": later},
                 "version_timeline": [{"from_index": 2, "version_id": "later"}]}
        book = self.seed_book(entries, {"Alice": alice, "Bob": CLONE, "Al": SERENA})
        self.review_through_route(book, entries)
        saved = json.loads(book.voices_path.read_bytes())
        rows = ProjectManager(str(book.root)).load_chunks()
        self.assertEqual(alice, saved["Alice"])
        for i, expected in ((0, SERENA), (2, PRESET)):
            key, voices, _ = get_chunk_render_voice_selection(saved, "Alice", rows[i], i)
            self.assertEqual(expected["voice"], voices[key]["voice"])
            self.assert_kept(book, rows[i], book.rows[i], "Alice")

    def test_malformed_style_on_an_alternate_card_does_not_stop_other_lines(self):
        entries = [{"speaker": "Alice", "text": "The bell rang."},
                   {"speaker": "Bob", "text": "I will get it."},
                   {"speaker": "Al", "text": "Wait."}]
        damaged = {**CLONE, "style_timeline": [{"from_index": 0, "character_style": 27}]}
        cards = {"ALICE": damaged, "alice": CLONE, "Al": SERENA, "Bob": PRESET}
        self.assertEqual({"Al", "Alice"}, publication_chunks._get_joined_card_keys({"Al": "Alice"}, cards))
        self.assertEqual((cards, 0), review_script._remapped_voice_config(cards, {"Alice": "Bob"}))
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries)
        self.assertEqual(cards, json.loads(book.voices_path.read_bytes()))
        rows = ProjectManager(str(book.root)).load_chunks()
        self.assertEqual("Alice", rows[2]["speaker"])
        self.assert_kept(book, rows[1], book.rows[1], "Bob")

    def test_review_script_route_with_stand_in_model_keeps_finished_audio_on_disk(self):
        before = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Al", "text": "The train arrived on time."},
        ]
        book = self.seed_book(
            before,
            {
                "Alice": dict(PRESET),
                "Bob": dict(SERENA),
                "Al": {**PRESET, "ref_text": "old clone text", "character_style": ""},
            },
        )
        self.review_through_route(book, before)

        published_script = json.loads(book.script_path.read_text(encoding="utf-8"))
        self.assertEqual(["Alice", "Bob", "Alice"], [entry["speaker"] for entry in published_script])
        published_voices = json.loads(book.voices_path.read_text(encoding="utf-8"))
        self.assertEqual(PRESET, published_voices["Alice"])
        self.assertNotIn("Al", published_voices)
        after_rows = ProjectManager(str(book.root)).load_chunks()
        for index, expected in ((0, "Alice"), (1, "Bob"), (2, "Alice")):
            self.assert_kept(book, after_rows[index], book.rows[index], expected)

    def test_a_voice_that_cannot_speak_here_does_not_replace_a_finished_line(self):
        before = [{"speaker": "Alice", "text": "Morning at the station."},
                  {"speaker": "Bob", "text": "A brief pause."},
                  {"speaker": "Al", "text": "The train arrived on time."}]
        page_default = {"type": "custom", "voice": "Aiden", "seed": "-1"}
        for label, own, joined, mode, takes_over in (
                ("a design voice in local mode", page_default, DESIGN, "local", True),
                ("a design voice with an external server", page_default, DESIGN, "external", False),
                ("a clone without its recording", page_default, {**CLONE, "ref_audio": "designed_voices/gone.wav"}, "local", False),
                ("her own design voice without a description speaks", {**page_default, "type": "design", "description": ""}, dict(SERENA), "local", False)):
            with self.subTest(label):
                book = self.seed_book(before, {"Alice": own, "Bob": dict(SERENA), "Al": joined},
                                      config_override={"tts": {"mode": mode}})
                self.review_through_route(book, before)
                alice = json.loads(book.voices_path.read_text(encoding="utf-8"))["Alice"]
                self.assertEqual((joined if takes_over else own)["type"], alice["type"])
                row = ProjectManager(str(book.root)).load_chunks()[0]
                if takes_over:
                    self.assertEqual("pending", row["status"])
                else:
                    self.assert_kept(book, row, book.rows[0], "Alice")

    def test_group_join_keeps_other_group_audio_and_never_nests_groups(self):
        # #4233: Alice is a group [Bob, Joe], Crowd is a group [Al, Bob]. Joining Al -> Alice keeps Crowd's audio.
        entries = [
            {"speaker": "Crowd", "text": "Everyone cheered together."},
            {"speaker": "Zed", "text": "A brief pause."},
            {"speaker": "Al", "text": "We made it in time."},
            {"speaker": "Zed", "text": "Another pause."},
            {"speaker": "Dora", "text": "I heard the news."},
        ]
        cards = {
            "Alice": {"type": "ensemble", "members": ["Bob", "Joe"], "seed": 3},
            "Crowd": {"type": "ensemble", "members": ["Al", "Bob"], "seed": 3},
            "Dora": {"alias_of": "Al"},
            "Al": dict(PRESET),
            "Bob": dict(SERENA),
            "Joe": {**SERENA, "voice": "Dylan"},
            "Zed": dict(PRESET),
        }
        book = self.seed_book(entries, cards)
        self.review_through_route(book, entries, registry={"Al": "Alice"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        _refuse_unusable_voices(rows, list(range(len(rows))), voices=saved)
        self.assertEqual(["Al", "Bob"], resolve_flat_ensemble_members(saved, saved["Crowd"]))
        self.assert_kept(book, rows[0], book.rows[0], "Crowd")
        self.assertEqual("Alice", saved["Dora"].get("alias_of"))

    def test_broken_later_version_keeps_earlier_take_over_unfinished_alternate_card(self):
        # #4246 item 1 through real route, Editor admission, and take retention.
        empty_clone = {"type": "clone", "ref_audio": "", "ref_text": "", "seed": 5}
        empty_group = {"type": "ensemble", "members": []}
        entries = [
            {"speaker": "CAROL", "text": "Good morning."},
            {"speaker": "Zed", "text": "Hello."},
            {"speaker": "Bob", "text": "We arrive early."},
            {"speaker": "Zed", "text": "Wait here."},
            {"speaker": "Bob", "text": "Now it is late."},
            {"speaker": "Zed", "text": "Goodbye."},
        ]
        for target_card in (empty_clone, empty_group):
            for late_version in (empty_clone, {"alias_of": "CAROL"}):
                with self.subTest(target=target_card["type"], late=late_version):
                    bob = {
                        **SERENA,
                        "versions": {"older": dict(late_version)},
                        "version_timeline": [{"from_index": 3, "version_id": "older"}],
                    }
                    book = self.seed_book(entries, {"CAROL": dict(target_card), "Bob": bob, "Zed": dict(PRESET)})
                    self.review_through_route(book, entries, registry={"Bob": "Carol"})
                    rows = book.manager.load_chunks()
                    saved = json.loads(book.voices_path.read_bytes())
                    _refuse_unusable_voices(rows, [0, 2], voices=saved)
                    key, selected, _ = get_chunk_render_voice_selection(saved, "Carol", rows[2], 2)
                    self.assertEqual("Serena", selected[key]["voice"])
                    self.assert_kept(book, rows[2], book.rows[2], "Carol")

    def test_crossed_joins_with_unfinished_cards_and_missing_linked_recording_keep_playable_voices(self):
        # #4246 item 2a: AL links to joining Albert with a missing recording file; Bob's Serena wins and keeps takes.
        gone = {**CLONE, "ref_audio": "designed_voices/gone.wav"}
        entries_g4 = [
            {"speaker": "Al", "text": "Opening line."},
            {"speaker": "Zed", "text": "Pause one."},
            {"speaker": "Albert", "text": "Second line."},
            {"speaker": "Zed", "text": "Pause two."},
            {"speaker": "Bob", "text": "Third line."},
            {"speaker": "Zed", "text": "Pause three."},
            {"speaker": "Bob", "text": "Fourth line."},
        ]
        book_g4 = self.seed_book(entries_g4, {"AL": {"alias_of": "Albert"}, "Albert": gone,
                                              "Bob": dict(SERENA), "Zed": dict(PRESET)})
        self.review_through_route(book_g4, entries_g4, registry={"Albert": "Al", "Bob": "Al"})
        rows_g4 = book_g4.manager.load_chunks()
        saved_g4 = json.loads(book_g4.voices_path.read_bytes())
        _refuse_unusable_voices(rows_g4, [0, 2, 4, 6], voices=saved_g4)
        for index in (0, 2, 4, 6):
            key, selected, _ = get_chunk_render_voice_selection(saved_g4, "Al", rows_g4[index], index)
            self.assertEqual("Serena", selected[key]["voice"])
        for index in (4, 6):
            self.assert_kept(book_g4, rows_g4[index], book_g4.rows[index], "Al")

        # #4246 item 2b: rare crossed joins (601005773, 600006225, 600025269) pass Editor admission and keep voices.
        empty_clone = {"type": "clone", "ref_audio": "", "ref_text": "", "seed": 5}
        empty_group = {"type": "ensemble", "members": []}
        empty_lora = {"type": "lora", "adapter_id": "", "adapter_path": ""}
        default = {"type": "custom", "voice": "Aiden", "seed": -1}
        rare_cases = (
            ("601005773",
             {"Bob": dict(DESIGN), "Ál": dict(empty_lora), "Carol": dict(PRESET), "BOB": dict(empty_lora),
              "Mr Snow": dict(empty_clone),
              "Mr. Snow": {"alias_of": "Bob", "versions": {"v0": dict(empty_clone)},
                           "version_timeline": [{"from_index": 0, "version_id": "v0"}]}},
             {"Carol": "Al", "Bob": "Ál"},
             ["Mr. Snow", "Bob", "Mr Snow", "BOB", "AL", "Carol", "Ál"],
             {1: "design", 3: "design", 4: "design", 5: "design", 6: "design"},
             [1]),
            ("600006225",
             {"Mr Snow": dict(empty_clone), "Bob": dict(empty_lora), "Ál": dict(empty_group), "Álice": dict(default)},
             {"Ál": "MR SNOW", "Álice": "Al", "Mr Snow": "AL"},
             ["Ál", "Mr Snow", "Álice", "BOB", "BOB"],
             {0: "custom", 1: "custom", 2: "custom"},
             [2]),
            ("600025269",
             {"CAROL": dict(default), "ALICE": dict(empty_group), "MR SNOW": {"alias_of": "BOB"}, "BOB": dict(empty_group)},
             {"CAROL": "Mr. Snow", "Mr. Snow": "bob", "ALICE": "Bob"},
             ["Mr. Snow", "ALICE", "CAROL", "Mr Snow", "bob", "ALICE"],
             {0: "custom", 1: "custom", 2: "custom", 3: "custom", 4: "custom", 5: "custom"},
             [2]),
        )
        for seed, cards, registry, speakers, expected_types, kept_positions in rare_cases:
            with self.subTest(seed=seed):
                entries = [row for i, sp in enumerate(speakers)
                           for row in ({"speaker": sp, "text": f"Line {i}."}, {"speaker": "Zed", "text": f"Sep {i}."})]
                book = self.seed_book(entries, {**cards, "Zed": dict(PRESET)})
                self.review_through_route(book, entries, registry=registry)
                rows = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                selected_indices = [2 * pos for pos in expected_types]
                _refuse_unusable_voices(rows, selected_indices, voices=saved)
                for pos, expected_type in expected_types.items():
                    idx = 2 * pos
                    key, voices, _ = get_chunk_render_voice_selection(saved, rows[idx]["speaker"], rows[idx], idx)
                    self.assertEqual(expected_type, voices[key]["type"])
                for pos in kept_positions:
                    idx = 2 * pos
                    self.assert_kept(book, rows[idx], book.rows[idx], rows[idx]["speaker"])

    def test_separate_saved_default_on_sibling_spelling_keeps_joined_take_through_route(self):
        # #4246 item 3: Carol and CAROL both have saved default cards; Bob (Vivian) -> Carol keeps Bob's take.
        default = {"type": "custom", "voice": "Aiden", "seed": -1}
        vivian = {**SERENA, "voice": "Vivian"}
        entries = [
            {"speaker": "Bob", "text": "Good morning."},
            {"speaker": "Zed", "text": "Pause."},
            {"speaker": "CAROL", "text": "Hello there."},
        ]
        book = self.seed_book(entries, {"Carol": dict(default), "CAROL": dict(default),
                                        "Bob": dict(vivian), "Zed": dict(PRESET)})
        self.review_through_route(book, entries, registry={"Bob": "Carol"})
        rows = book.manager.load_chunks()
        saved = json.loads(book.voices_path.read_bytes())
        _refuse_unusable_voices(rows, [0, 1, 2], voices=saved)
        for index in (0, 2):
            key, voices, _ = get_chunk_render_voice_selection(saved, rows[index]["speaker"], rows[index], index)
            self.assertEqual("Vivian", voices[key]["voice"])
        self.assert_kept(book, rows[0], book.rows[0], "Carol")
        self.assert_reset(rows[2], book.rows)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for #3971: review speaker joins respect voice cards saved under alternate spellings.

Covers `_remapped_voice_config` (unit) and `get_publication_plan` / `publish_controlled_script_edit` (integration)
for case, accent, punctuation, narrator, alias, ensemble, version-state, shared-by-chance, and cross-person cases.
All text and voices are synthetic.
"""
import copy
import json
import unittest

import publication_chunks
import review_script
import tts
from tests.test_review_keeps_audio import CLONE, PRESET, ReviewKeepsAudioCase, SERENA
from utils import character_voice_seed

UNSET = {"type": "custom", "voice": "Aiden", "seed": "-1", "character_style": "", "alias_of": None, "voice_status": "unassigned"}
MISSING_CLONE = {"type": "clone", "ref_audio": "", "ref_text": "", "seed": 7}


class ReviewVoiceSpellingUnitTests(unittest.TestCase):
    def test_issue_3971_repro_keeps_cloned_voice_saved_under_uppercase_spelling(self):
        cfg = {"ALICE": dict(CLONE), "Al": dict(SERENA)}
        original = copy.deepcopy(cfg)

        result, moved = review_script._remapped_voice_config(cfg, {"Al": "Alice"})

        self.assertEqual(original, cfg)
        self.assertEqual(1, moved)
        self.assertEqual({"ALICE": CLONE}, result)
        self.assertNotIn("Alice", result)
        self.assertNotIn("Al", result)
        speaker, effective, _ = tts.get_chunk_render_voice_selection(result, "Alice", {}, 0)
        self.assertEqual("ALICE", speaker)
        self.assertEqual("clone", effective[speaker]["type"])
        self.assertEqual(CLONE["ref_audio"], effective[speaker]["ref_audio"])

    def test_alternate_target_spellings_case_accents_punctuation_and_narrator(self):
        cases = [
            ("case", {"ALICE": dict(CLONE), "Al": dict(SERENA)}, {"Al": "Alice"}, "ALICE", "Alice", ()),
            ("accent", {"JOS\u00c9": dict(CLONE), "Joe": dict(SERENA)}, {"Joe": "Jose"}, "JOS\u00c9", "Jose", ()),
            ("diaeresis", {"ZO\u00cb": dict(CLONE), "Z": dict(SERENA)}, {"Z": "Zoe"}, "ZO\u00cb", "Zoe", ()),
            ("punctuation", {"Mrs. Bennet": dict(CLONE), "Bennet": dict(SERENA)}, {"Bennet": "Mrs Bennet"}, "Mrs. Bennet", "Mrs Bennet", ()),
            ("narrator_kept_source", {"Narrator": dict(CLONE), "SYSTEM": dict(SERENA)}, {"SYSTEM": "NARRATOR"}, "Narrator", "NARRATOR", ("SYSTEM",)),
        ]
        for label, cfg, mapping, stored_key, query_name, keep_sources in cases:
            with self.subTest(label):
                result, moved = review_script._remapped_voice_config(cfg, mapping, keep_sources=keep_sources)
                self.assertEqual(CLONE, result[stored_key])
                self.assertNotIn(query_name, result)
                expected_moved = 0 if keep_sources else 1
                self.assertEqual(expected_moved, moved)
                speaker, effective, _ = tts.get_chunk_render_voice_selection(result, query_name, {}, 0)
                self.assertEqual(stored_key, speaker)
                self.assertEqual(CLONE["ref_audio"], effective[speaker]["ref_audio"])

    def test_unset_or_auto_seeded_alternate_spelling_card_takes_joined_chosen_voice(self):
        seeded_unset = {"type": "custom", "voice": "Aiden", "seed": character_voice_seed("ALICE")}
        for label, alice_card in (
            ("page_default_unset", dict(UNSET)),
            ("auto_seeded_uppercase", seeded_unset),
            ("missing_clone", dict(MISSING_CLONE)),
            ("empty_dict", {}),
            ("note_only", {"description": "Quiet voice."}),
        ):
            with self.subTest(label):
                cfg = {"ALICE": alice_card, "Al": dict(CLONE)}
                result, moved = review_script._remapped_voice_config(cfg, {"Al": "Alice"})
                self.assertEqual(1, moved)
                self.assertEqual({"ALICE"}, set(result))
                self.assertEqual("clone", result["ALICE"]["type"])
                self.assertEqual(CLONE["ref_audio"], result["ALICE"]["ref_audio"])
                speaker, effective, _ = tts.get_chunk_render_voice_selection(result, "Alice", {}, 0)
                self.assertEqual("ALICE", speaker)
                self.assertEqual(CLONE["ref_audio"], effective[speaker]["ref_audio"])

    def test_aliases_ensembles_and_version_states_use_stored_target_spelling_without_cycles(self):
        cfg = {
            "ALICE": {
                **CLONE,
                "versions": {"old": {"alias_of": "Al", "seed": -1}},
            },
            "Al": dict(SERENA),
            "Bob": {"alias_of": "Al", "seed": -1},
            "Carol": {"alias_of": "ALICE", "seed": -1},
            "Team": {"type": "ensemble", "members": ["ALICE", "Al", "Carol"]},
        }
        result, moved = review_script._remapped_voice_config(cfg, {"Al": "Alice"})
        self.assertEqual(1, moved)
        self.assertNotIn("Alice", result)
        self.assertNotIn("Al", result)
        self.assertEqual("ALICE", result["Bob"]["alias_of"])
        self.assertEqual("ALICE", result["Carol"]["alias_of"])
        self.assertEqual(["ALICE", "Carol"], result["Team"]["members"])
        self.assertEqual("Serena", result["ALICE"]["versions"]["old"]["voice"])
        self.assertNotIn("alias_of", result["ALICE"]["versions"]["old"])

        # Reverse alias from Al to stub ALICE must never create a self-alias cycle.
        stub_cfg = {"ALICE": {"speed": 1.2}, "Al": {"alias_of": "ALICE", "seed": -1}}
        stub_result, _ = review_script._remapped_voice_config(stub_cfg, {"Al": "Alice"})
        self.assertEqual({"ALICE"}, set(stub_result))
        self.assertNotIn("alias_of", stub_result["ALICE"])

        # Linked ALICE -> Al inlines Al's voice directly onto ALICE.
        linked_cfg = {"ALICE": {"alias_of": "Al", "seed": -1}, "Al": dict(CLONE)}
        linked_result, _ = review_script._remapped_voice_config(linked_cfg, {"Al": "Alice"})
        self.assertEqual({"ALICE"}, set(linked_result))
        self.assertEqual("clone", linked_result["ALICE"]["type"])
        self.assertNotIn("alias_of", linked_result["ALICE"])

    def test_multi_source_mapping_with_root_spelling_preserves_target_voice_regardless_of_order(self):
        for mapping in ({"Al": "Alice", "ALICE": "Alice"}, {"ALICE": "Alice", "Al": "Alice"}):
            with self.subTest(order=list(mapping)):
                cfg = {"ALICE": dict(CLONE), "Al": dict(SERENA)}
                result, moved = review_script._remapped_voice_config(cfg, mapping)
                self.assertEqual(2, moved)
                self.assertEqual({"Alice": CLONE}, result)

        # Case-only rename still moves card to the new canonical key (including empty dict).
        renamed, moved = review_script._remapped_voice_config({"Al": dict(CLONE)}, {"Al": "AL"})
        self.assertEqual(1, moved)
        self.assertEqual({"AL": CLONE}, renamed)
        renamed_empty, moved_empty = review_script._remapped_voice_config({"ALICE": {}}, {"ALICE": "Alice"})
        self.assertEqual(1, moved_empty)
        self.assertEqual({"Alice": {}}, renamed_empty)

        # Multi-source with auto-seeded uppercase ALICE treats ALICE's seed as unchosen and takes Al's clone.
        seeded_alice = {"type": "custom", "voice": "Aiden", "seed": character_voice_seed("ALICE")}
        seeded_res, seeded_moved = review_script._remapped_voice_config(
            {"ALICE": seeded_alice, "Al": dict(CLONE)}, {"Al": "Alice", "ALICE": "Alice"}
        )
        self.assertEqual(2, seeded_moved)
        self.assertEqual({"Alice"}, set(seeded_res))
        self.assertEqual("clone", seeded_res["Alice"]["type"])

    def test_shared_by_chance_and_conflicting_duplicate_cards_stay_safe(self):
        # Two unset cards matching Alice: updating only ALICE would make ALICE and alice disagree.
        unset_shared = {"ALICE": dict(UNSET), "alice": dict(UNSET), "Al": dict(CLONE), "Bob": {"alias_of": "Al"}}
        result, moved = review_script._remapped_voice_config(unset_shared, {"Al": "Alice"})
        self.assertEqual(1, moved)
        self.assertEqual(UNSET, result["ALICE"])
        self.assertEqual(UNSET, result["alice"])
        self.assertEqual(CLONE, result["Alice"])
        self.assertEqual("Alice", result["Bob"]["alias_of"])
        speaker, effective, _ = tts.get_chunk_render_voice_selection(result, "Alice", {}, 0)
        self.assertEqual("Alice", speaker)
        self.assertEqual(CLONE["ref_audio"], effective[speaker]["ref_audio"])

        # Two chosen cards with the same voice: keeping ALICE preserves agreement and avoids duplicate card.
        same_shared = {"ALICE": dict(CLONE), "alice": dict(CLONE), "Al": dict(SERENA), "Bob": {"alias_of": "Al"}}
        result_same, moved_same = review_script._remapped_voice_config(same_shared, {"Al": "Alice"})
        self.assertEqual(1, moved_same)
        self.assertNotIn("Alice", result_same)
        self.assertEqual(CLONE, result_same["ALICE"])
        self.assertEqual("ALICE", result_same["Bob"]["alias_of"])
        self.assertEqual("ALICE", tts.get_voice_config_key("Alice", result_same))

        # Two conflicting chosen cards: Alice had no resolved card before, so Al moves cleanly to Alice.
        conflict = {"ALICE": dict(CLONE), "alice": dict(SERENA), "Al": dict(PRESET)}
        result_conflict, _ = review_script._remapped_voice_config(conflict, {"Al": "Alice"})
        self.assertEqual(CLONE, result_conflict["ALICE"])
        self.assertEqual(SERENA, result_conflict["alice"])
        self.assertEqual(PRESET, result_conflict["Alice"])

    def test_source_saved_under_alternate_spelling_fills_empty_or_unset_target_without_deleting_source(self):
        # Target absent: Alice gets AL's clone, AL stays untouched for any unmapped lines or links.
        result_absent, moved_absent = review_script._remapped_voice_config({"AL": dict(CLONE)}, {"Al": "Alice"})
        self.assertEqual(1, moved_absent)
        self.assertEqual(CLONE, result_absent["Alice"])
        self.assertEqual(CLONE, result_absent["AL"])

        # Target unset under uppercase spelling: ALICE gets AL's clone, AL stays untouched.
        result_unset, moved_unset = review_script._remapped_voice_config(
            {"ALICE": dict(UNSET), "AL": dict(CLONE)}, {"Al": "Alice"}
        )
        self.assertEqual(1, moved_unset)
        self.assertEqual("clone", result_unset["ALICE"]["type"])
        self.assertEqual(CLONE["ref_audio"], result_unset["ALICE"]["ref_audio"])
        self.assertEqual(CLONE, result_unset["AL"])

        # Target already chosen: keeps target's voice and reports 0 moved.
        result_kept, moved_kept = review_script._remapped_voice_config(
            {"ALICE": dict(SERENA), "AL": dict(CLONE)}, {"Al": "Alice"}
        )
        self.assertEqual(0, moved_kept)
        self.assertEqual(SERENA, result_kept["ALICE"])
        self.assertEqual(CLONE, result_kept["AL"])

        # Self-join via spelling (alice -> Alice when only ALICE exists): no-op.
        result_noop, moved_noop = review_script._remapped_voice_config({"ALICE": dict(CLONE)}, {"alice": "Alice"})
        self.assertEqual(0, moved_noop)
        self.assertEqual({"ALICE": CLONE}, result_noop)

        # Alternate source must never steal a card that is itself a mapped source or target.
        res_src_guard, moved_src_guard = review_script._remapped_voice_config(
            {"AL": dict(CLONE)}, {"al": "Alice", "AL": "Bob"}
        )
        self.assertEqual(1, moved_src_guard)
        self.assertEqual({"Bob": CLONE}, res_src_guard)

        res_dst_guard, moved_dst_guard = review_script._remapped_voice_config(
            {"Alice": dict(CLONE)}, {"Al": "Alice", "ALICE": "Bob"}
        )
        self.assertEqual(0, moved_dst_guard)
        self.assertEqual({"Alice": CLONE}, res_dst_guard)

        # If a duplicate alternate source is in keep_sources, it does not overwrite an existing unset card.
        res_kept_alt, moved_kept_alt = review_script._remapped_voice_config(
            {"AL": dict(CLONE), "Alice": dict(UNSET)}, {"Al": "Alice", "al": "Alice"}, keep_sources=("al",)
        )
        self.assertEqual(0, moved_kept_alt)
        self.assertEqual(UNSET, res_kept_alt["Alice"])
        self.assertEqual(CLONE, res_kept_alt["AL"])

    def test_cross_person_space_split_and_damaged_alternate_cards_are_ignored(self):
        # Cross-person space split (ANNA BELL vs ANN ABELL) must never hijack or pollute ANNA BELL.
        cross_cfg = {"ANNA BELL": dict(CLONE), "Al": dict(SERENA)}
        cross_result, moved = review_script._remapped_voice_config(cross_cfg, {"Al": "ANN ABELL"})
        self.assertEqual(1, moved)
        self.assertEqual(CLONE, cross_result["ANNA BELL"])
        self.assertEqual(SERENA, cross_result["ANN ABELL"])
        self.assertNotIn("Al", cross_result)

        # Cross-person source lookup must not steal ANNA BELL's voice when mapping ANN ABELL -> Alice.
        cross_src_result, cross_src_moved = review_script._remapped_voice_config(
            {"ANNA BELL": dict(CLONE), "Alice": dict(UNSET)}, {"ANN ABELL": "Alice"}
        )
        self.assertEqual(0, cross_src_moved)
        self.assertEqual(CLONE, cross_src_result["ANNA BELL"])
        self.assertEqual(UNSET, cross_src_result["Alice"])

        # Damaged non-dict card under another spelling must not block or get clobbered.
        damaged_cfg = {"ALICE": ["damaged"], "Al": dict(CLONE)}
        damaged_result, moved_damaged = review_script._remapped_voice_config(damaged_cfg, {"Al": "Alice"})
        self.assertEqual(1, moved_damaged)
        self.assertEqual(["damaged"], damaged_result["ALICE"])
        self.assertEqual(CLONE, damaged_result["Alice"])

        # Null card under another spelling behaves like no card.
        null_cfg = {"ALICE": None, "Al": dict(CLONE)}
        null_result, moved_null = review_script._remapped_voice_config(null_cfg, {"Al": "Alice"})
        self.assertEqual(1, moved_null)
        self.assertIsNone(null_result["ALICE"])
        self.assertEqual(CLONE, null_result["Alice"])


class ReviewVoiceSpellingPublicationTests(ReviewKeepsAudioCase):
    def test_issue_3971_publish_keeps_alice_cloned_audio_and_resets_al_different_voice(self):
        before = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Al", "text": "The train arrived on time."},
            {"speaker": "Carol", "text": "It left again."},
        ]
        after = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Alice", "text": "The train arrived on time."},
            {"speaker": "Carol", "text": "It left again."},
        ]
        voices = {
            "ALICE": dict(CLONE),
            "Bob": dict(PRESET),
            "Al": dict(SERENA),
            "Carol": {"alias_of": "ALICE", "seed": -1},
        }
        book = self.seed_book(before, voices)
        rows = self.publish_review(book, after, {"Al": "Alice"})

        self.assert_kept(book, rows[0], book.rows[0], "Alice")
        self.assert_kept(book, rows[1], book.rows[1], "Bob")
        self.assert_reset(rows[2], book.rows)
        self.assert_kept(book, rows[3], book.rows[3], "Carol")

        saved_voices = json.loads(book.voices_path.read_text(encoding="utf-8"))
        self.assertEqual(CLONE, saved_voices["ALICE"])
        self.assertNotIn("Alice", saved_voices)
        self.assertNotIn("Al", saved_voices)

    def test_publish_keeps_audio_when_alice_and_al_both_use_same_voice_under_alternate_spellings(self):
        before = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Al", "text": "The train arrived on time."},
        ]
        after = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Alice", "text": "The train arrived on time."},
        ]
        voices = {"ALICE": dict(CLONE), "Bob": dict(PRESET), "Al": dict(CLONE)}
        book = self.seed_book(before, voices)
        rows = self.publish_review(book, after, {"Al": "Alice"})

        self.assert_kept(book, rows[0], book.rows[0], "Alice")
        self.assert_kept(book, rows[1], book.rows[1], "Bob")
        self.assert_kept(book, rows[2], book.rows[2], "Alice")

    def test_publication_plan_recognizes_alternate_spelling_card_in_joined_cards(self):
        before = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Carol", "text": "The train arrived on time."},
        ]
        after = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Carol", "text": "The train arrived on time."},
        ]
        # Before: ALICE holds Alice's clone; Carol aliases ALICE.
        # Proposed voices move the same clone sound onto Alice (key spelling change only).
        old_voices = {"ALICE": dict(CLONE), "Bob": dict(PRESET), "Al": dict(CLONE), "Carol": {"alias_of": "ALICE", "seed": -1}}
        new_voices = {"Alice": dict(CLONE), "Bob": dict(PRESET), "Carol": {"alias_of": "Alice", "seed": -1}}
        book = self.seed_book(before, old_voices)

        planned, losses = publication_chunks.get_publication_plan(
            book.manager, book.rows, before, after, book.token, new_voices, speaker_mapping={"Al": "Alice"}
        )
        self.assertIsNotNone(planned)
        self.assertEqual([], losses)
        self.assert_kept(book, planned[0], book.rows[0], "Alice")
        self.assert_kept(book, planned[1], book.rows[1], "Bob")
        self.assert_kept(book, planned[2], book.rows[2], "Carol")

    def test_publication_plan_recognizes_alternate_source_spelling_for_aliased_listener(self):
        before = [
            {"speaker": "Al", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Carol", "text": "The train arrived on time."},
        ]
        after = [
            {"speaker": "Alice", "text": "Morning at the station."},
            {"speaker": "Bob", "text": "A brief pause."},
            {"speaker": "Carol", "text": "The train arrived on time."},
        ]
        old_voices = {"AL": dict(CLONE), "Bob": dict(PRESET), "Alice": dict(CLONE), "Carol": {"alias_of": "AL", "seed": -1}}
        new_voices = {"Alice": dict(CLONE), "Bob": dict(PRESET), "Carol": {"alias_of": "Alice", "seed": -1}}
        book = self.seed_book(before, old_voices)

        planned, losses = publication_chunks.get_publication_plan(
            book.manager, book.rows, before, after, book.token, new_voices, speaker_mapping={"Al": "Alice"}
        )
        self.assertIsNotNone(planned)
        self.assertEqual([], losses)
        self.assert_kept(book, planned[0], book.rows[0], "Alice")
        self.assert_kept(book, planned[1], book.rows[1], "Bob")
        self.assert_kept(book, planned[2], book.rows[2], "Carol")


if __name__ == "__main__":
    unittest.main()

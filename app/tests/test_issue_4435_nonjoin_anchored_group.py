"""Regression and property tests for #4435: non-join script review preserves anchored group voices.

All text, characters, and voices are synthetic.
"""
import contextlib
import copy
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
import completed_review_receipt as receipts
import core
from project import ProjectManager
import publication_chunks
import review_script
from routers import script as script_routes
import script_selection_binding as binding
from take_publication import get_receipt_voice_digest
from take_retention import make_retained_take
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_generation_model_binding import config as gen_config
from tests.test_support import intercept_book_publications
from timeline_anchors import TIMELINE_KEYS, resolve_timeline_anchors
from tts import get_chunk_render_voice_selection, resolve_flat_ensemble_members
from voice_config_store import InvalidVoiceConfigError, read_voice_config


PRESET = {"type": "custom", "voice": "Ryan", "seed": 42}
SERENA = {"type": "custom", "voice": "Serena", "seed": 42}
VIVIAN = {"type": "custom", "voice": "Vivian", "seed": 42}
CLONE = {"type": "clone", "ref_audio": "designed_voices/alice.wav", "ref_text": "Sample line.", "seed": 42}


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")


class NonJoinFixtureCase(unittest.TestCase):
    def seed_book(self, entries, voices, *, modify_rows=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / "source.txt"
        source.write_bytes(" ".join(row["text"] for row in entries).encode("utf-8"))
        script_path = root / "annotated_script.json"
        script_path.write_bytes(encode(entries))
        (root / "config.json").write_bytes(encode(gen_config()))
        (root / "state.json").write_bytes(encode({
            "active_book_id": "issue-4435-fixture",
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

    def publish_nonjoin(self, book, after_entries, *, with_voice_path=False):
        kwargs = {}
        if with_voice_path:
            kwargs = {
                "voice_config_path": str(book.voices_path),
                "voice_mapping": {},
                "remap_voice_config": review_script._remapped_voice_config,
            }
        proof = binding.publish_controlled_script_edit(
            str(book.root), book.script_path.read_bytes(), encode(after_entries), **kwargs,
        )
        return proof, ProjectManager(str(book.root)).load_chunks()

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


class AnchoredGroupBookCase(NonJoinFixtureCase):
    TEXTS = (
        "The gate was open.",
        "Nobody was home.",
        "We should all go.",
        "Then we walk.",
        "Fine by me.",
        "See you there.",
        "Good night.",
        "Sleep well.",
    )

    def _seed_repro_book(self, *, target_key="Alice", delete_leading=True):
        speakers = "Carol Bob Alice Bob Carol Dan Bob Alice".split()
        before = [{"speaker": name, "text": text} for name, text in zip(speakers, self.TEXTS, strict=True)]
        book = self.seed_book(before, {"Bob": SERENA, "Carol": SERENA, "Dan": PRESET})
        uids = [book.rows[2]["uid"], book.rows[4]["uid"]]
        if delete_leading:
            for idx in (1, 0):
                book.manager.delete_chunk(idx)
        rows = book.manager.load_chunks()
        group = {"type": "ensemble", "members": ["Dan", "Bob"]}
        solo_fallback = 2 if delete_leading else 4
        card = {
            **CLONE,
            "versions": {"group": group, "solo": CLONE},
            "version_timeline": [
                {"from_index": 2, "from_uid": uids[0], "version_id": "group"},
                {"from_index": solo_fallback, "from_uid": uids[1], "version_id": "solo"},
            ],
            "style_timeline": [
                {"from_index": 2, "from_uid": uids[0], "character_style": "loud"},
                {"from_index": solo_fallback, "from_uid": uids[1], "character_style": "calm"},
            ],
        }
        cards = {target_key: card, "Dan": PRESET, "Bob": SERENA, "Carol": SERENA}
        book.voices_path.write_bytes(encode(cards))
        return book, before, rows, cards


class NonJoinAnchoredGroupTests(AnchoredGroupBookCase):
    def test_nonjoin_edit_or_delete_on_solo_change_line_keeps_anchored_group_and_audio(self):
        for edit in ("Fine by me!", ""):
            for with_voice_path in (False, True):
                for target_key in ("Alice", "ALICE"):
                    with self.subTest(edit=edit, with_voice_path=with_voice_path, target_key=target_key):
                        book, before, rows, cards = self._seed_repro_book(target_key=target_key, delete_leading=True)
                        after = [dict(row) for row in before]
                        after[4]["text"] = edit
                        after_entries = [row for row in after if row["text"]]
                        proof, new = self.publish_nonjoin(book, after_entries, with_voice_path=with_voice_path)
                        self.assertEqual(1, int(proof))
                        saved = json.loads(book.voices_path.read_bytes())
                        self.assertEqual(PRESET, saved["Dan"])
                        new_uids = {row["uid"] for row in new}
                        for key in TIMELINE_KEYS:
                            for point in saved[target_key][key]:
                                self.assertIn(point["from_uid"], new_uids)

                        by_text = {row["text"]: (index, row) for index, row in enumerate(new)}
                        old_voices = resolve_timeline_anchors(cards, rows)
                        new_voices = resolve_timeline_anchors(saved, new)
                        for old_index, old_row in enumerate(rows):
                            if old_row["speaker"] != "Alice":
                                continue
                            index, row = by_text[old_row["text"]]
                            self.assert_kept(book, row, old_row, "Alice")
                            old_key, old_eff, _ = get_chunk_render_voice_selection(old_voices, "Alice", old_row, old_index)
                            new_key, new_eff, _ = get_chunk_render_voice_selection(new_voices, "Alice", row, index)
                            self.assertEqual(
                                {**old_eff[old_key], **dict.fromkeys(TIMELINE_KEYS)},
                                {**new_eff[new_key], **dict.fromkeys(TIMELINE_KEYS)},
                            )

                        group_idx, group_row = by_text[self.TEXTS[2]]
                        key, eff, _ = get_chunk_render_voice_selection(new_voices, "Alice", group_row, group_idx)
                        self.assertEqual(["Dan", "Bob"], resolve_flat_ensemble_members(eff, eff[key]))
                        self.assertEqual("loud", eff[key]["character_style"])

                        # Later Editor inserts move both rebound anchors together without colliding.
                        for _ in range(2):
                            book.manager.insert_chunk(0)
                        shifted = book.manager.load_chunks()
                        shifted_voices = resolve_timeline_anchors(saved, shifted)
                        alice_idx, alice_row = next(
                            (i, r) for i, r in enumerate(shifted) if r["text"] == self.TEXTS[2]
                        )
                        self.assertEqual("done", alice_row["status"])
                        self.assertIsNotNone(alice_row["audio_path"])
                        key, eff, _ = get_chunk_render_voice_selection(shifted_voices, "Alice", alice_row, alice_idx)
                        self.assertEqual(["Dan", "Bob"], resolve_flat_ensemble_members(eff, eff[key]))
                        self.assertEqual("loud", eff[key]["character_style"])

    def test_nonjoin_in_place_anchor_edit_rebinds_live_uid_without_prior_deletions(self):
        for with_voice_path in (False, True):
            with self.subTest(with_voice_path=with_voice_path):
                book, before, _, _ = self._seed_repro_book(delete_leading=False)
                after = [dict(row) for row in before]
                after[4]["text"] = "Fine by me!"
                proof, new = self.publish_nonjoin(book, after, with_voice_path=with_voice_path)
                self.assertEqual(1, int(proof))
                saved = json.loads(book.voices_path.read_bytes())
                for key in TIMELINE_KEYS:
                    self.assertEqual([new[2]["uid"], new[4]["uid"]], [p["from_uid"] for p in saved["Alice"][key]])
                self.assert_kept(book, new[2], book.rows[2], "Alice")
                self.assert_reset(new[4], book.rows)
                for _ in range(2):
                    book.manager.insert_chunk(0)
                shifted = book.manager.load_chunks()
                shifted_voices = resolve_timeline_anchors(saved, shifted)
                alice_idx, alice_row = next((i, r) for i, r in enumerate(shifted) if r["text"] == self.TEXTS[2])
                self.assertEqual("done", alice_row["status"])
                key, eff, _ = get_chunk_render_voice_selection(shifted_voices, "Alice", alice_row, alice_idx)
                self.assertEqual(["Dan", "Bob"], resolve_flat_ensemble_members(eff, eff[key]))
                self.assertEqual("loud", eff[key]["character_style"])

    def test_nonjoin_later_round_rejection_rebinds_anchor_and_keeps_unrelated_group(self):
        """A line rejected inside `while retained:` loses its UID on a non-join review and must rebind."""
        from tests.test_take_publication import TakePublicationTests

        for with_voice_path in (False, True):
            with self.subTest(with_voice_path=with_voice_path):
                fixture = TakePublicationTests()
                with fixture.fixture() as (root, manager, _, _), fixture.owner():
                    engine = fixture.engine()
                    speakers = "Carol Bob Alice Bob Carol Dan Bob Alice".split()
                    texts = list(self.TEXTS)
                    texts[4] = "The train arrived on time."
                    before = [{"speaker": name, "text": text} for name, text in zip(speakers, texts, strict=True)]
                    Path(manager.config_path).write_bytes(encode({"tts": engine.get_model_settings()}))
                    Path(manager.script_path).write_bytes(encode(before))
                    Path(manager.chunks_path).unlink(missing_ok=True)
                    source = root / "source.txt"
                    source.write_bytes(" ".join(entry["text"] for entry in before).encode("utf-8"))
                    state = root / "state.json"
                    state.write_bytes(encode({**json.loads(state.read_bytes()), "input_file_path": str(source)}))
                    selection = binding.capture_generation_selection(str(root), str(source))
                    (root / binding.BINDING_NAME).write_bytes(encode(binding.make_script_selection_binding(
                        selection["book_token"], selection["source_sha256"], encode(before), source_path=str(source),
                    )))
                    rows = manager.load_chunks()
                    group = {"type": "ensemble", "members": ["Dan", "Bob"]}
                    alice_card = {
                        **PRESET,
                        "versions": {"group": group, "solo": PRESET},
                        "version_timeline": [
                            {"from_index": 2, "from_uid": rows[2]["uid"], "version_id": "group"},
                            {"from_index": 4, "from_uid": rows[4]["uid"], "version_id": "solo"},
                        ],
                    }
                    voices = {"Alice": alice_card, "Dan": PRESET, "Bob": SERENA, "Carol": VIVIAN}
                    Path(manager.voice_config_path).write_bytes(encode(voices))
                    resolved = resolve_timeline_anchors(voices, rows)

                    # Give line 4 a real native receipt, then tamper with its voice_sha256 so it fails
                    # inside `can_keep_audio` (not in `_can_keep_row`).
                    row4 = rows[4]
                    parent = manager._capture_synthesis_recovery_parent(engine, 4, row4)
                    spoken = manager.get_chunk_render_voice_config(resolved, row4["speaker"], row4, 4)
                    admission = manager._capture_take_publication_admission(engine, parent, 4, row4, spoken, row4["speaker"])
                    pcm, _, synthesis, observed = fixture.render(root, engine, parent, row4)
                    manager._publish_generated_chunk_audio(
                        {**row4, "_synthesis_receipt": synthesis, "_speech_input": observed},
                        str(pcm), row4["speaker"], recovery_parent=parent, publication_admission=admission,
                    )
                    # Give line 0 (Carol) a valid v2 receipt, and line 2 (Alice group) a retained take.
                    rows = manager.load_chunks()
                    rows[4]["take_publication"]["dependencies"]["voice_sha256"] = "0" * 64
                    for idx in (2, 7):
                        rel = f"voicelines/{rows[idx]['uid']}.wav"
                        (root / rel).write_bytes(f"RIFF-SYNTH-{idx}".encode("utf-8"))
                        rows[idx].update(status="done", audio_path=rel, audio_revision=f"{idx + 1:032x}", take=1)
                        rows[idx]["_retained_take"] = make_retained_take(root, rows[idx])
                    manager.save_chunks(rows)

                    kwargs = {}
                    if with_voice_path:
                        kwargs = {
                            "voice_config_path": str(manager.voice_config_path),
                            "voice_mapping": {},
                            "remap_voice_config": review_script._remapped_voice_config,
                        }
                    proof = binding.publish_controlled_script_edit(
                        str(root), encode(before), encode(before), **kwargs,
                    )
                    self.assertEqual(1, int(proof))
                    published = manager.load_chunks()
                    self.assertEqual("pending", published[4]["status"])
                    self.assertNotEqual(rows[4]["uid"], published[4]["uid"])
                    self.assertEqual("done", published[2]["status"])
                    self.assertEqual(rows[2]["uid"], published[2]["uid"])
                    self.assertEqual("done", published[7]["status"])
                    self.assertEqual(rows[7]["uid"], published[7]["uid"])

                    saved = json.loads(Path(manager.voice_config_path).read_bytes())
                    self.assertEqual(
                        [published[2]["uid"], published[4]["uid"]],
                        [p["from_uid"] for p in saved["Alice"]["version_timeline"]],
                    )
                    for _ in range(2):
                        manager.insert_chunk(0)
                    shifted = manager.load_chunks()
                    shifted_voices = resolve_timeline_anchors(saved, shifted)
                    alice_idx, alice_row = next((i, r) for i, r in enumerate(shifted) if r["text"] == self.TEXTS[2])
                    self.assertEqual("done", alice_row["status"])
                    key, eff, _ = get_chunk_render_voice_selection(shifted_voices, "Alice", alice_row, alice_idx)
                    self.assertEqual(["Dan", "Bob"], resolve_flat_ensemble_members(eff, eff[key]))

    def test_nonjoin_legacy_and_v3_take_receipts_survive_timeline_follow_and_damaged_resets(self):
        from tests.test_take_publication import TakePublicationTests

        lines = [
            ("Carol", "Look over there at the station."),
            ("Bob", "A brief pause."),
            ("Eve", "One more word."),
            ("Dan", "The train arrived on time."),
            ("Carol", "It left again."),
        ]

        def check(case, version, with_voice_path):
            fixture = TakePublicationTests()
            with fixture.fixture() as (root, manager, _, _), fixture.owner():
                engine = fixture.engine()
                before = [{"speaker": speaker, "text": text} for speaker, text in lines]
                after = [dict(entry) for entry in before]
                if case != "later-round rebind":
                    after[3]["text"] = "The train arrived in time."
                if case == "removed line":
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
                    selection["book_token"], selection["source_sha256"], encode(before), source_path=str(source),
                )))
                rows = manager.load_chunks()
                changes = [
                    {"from_index": 0, "from_uid": rows[0]["uid"], "version_id": "young"},
                    {"from_index": 3, "from_uid": rows[3]["uid"], "version_id": "old"},
                ]
                voices = {
                    "Bob": dict(SERENA),
                    "Eve": dict(SERENA),
                    "Dan": dict(SERENA),
                    "Carol": {**PRESET, "versions": {"young": dict(VIVIAN), "old": dict(SERENA)}, "version_timeline": changes},
                }
                Path(manager.voice_config_path).write_bytes(encode(voices))
                resolved = resolve_timeline_anchors(voices, rows)
                render_indices = (0, 3, 4) if case == "later-round rebind" else (0, 4)
                for index in render_indices:
                    row = rows[index]
                    parent = manager._capture_synthesis_recovery_parent(engine, index, row)
                    spoken = manager.get_chunk_render_voice_config(resolved, row["speaker"], row, index)
                    admission = manager._capture_take_publication_admission(
                        engine, parent, index, row, spoken, row["speaker"],
                    )
                    pcm, _, synthesis, observed = fixture.render(root, engine, parent, row)
                    manager._publish_generated_chunk_audio(
                        {**row, "_synthesis_receipt": synthesis, "_speech_input": observed},
                        str(pcm), row["speaker"], recovery_parent=parent, publication_admission=admission,
                    )
                rows = manager.load_chunks()
                for index in (0, 4):
                    proof = copy.deepcopy(rows[index]["take_publication"])
                    self.assertEqual(3, proof["version"])
                    if version < 3:
                        card = manager.get_chunk_render_voice_config(
                            resolved, "Carol", rows[index], index, finalize=False,
                        )["Carol"]
                        proof["version"] = version
                        proof["dependencies"]["voice_sha256"] = get_receipt_voice_digest(version, card, proof["seed"])
                        if version == 1:
                            proof["dependencies"]["voice_sha256"] = get_receipt_voice_digest(version, card)
                            del proof["seed"]
                    if index == 4 and case == "damaged receipt":
                        proof["dependencies"]["voice_sha256"] = "0" * 64
                    rows[index]["take_publication"] = proof
                if case == "later-round rebind":
                    rows[3]["take_publication"]["dependencies"]["voice_sha256"] = "0" * 64
                manager.save_chunks(rows)

                kwargs = {}
                if with_voice_path:
                    kwargs = {
                        "voice_config_path": str(manager.voice_config_path),
                        "voice_mapping": {},
                        "remap_voice_config": review_script._remapped_voice_config,
                    }
                binding.publish_controlled_script_edit(str(root), encode(before), encode(after), **kwargs)
                published = manager.load_chunks()
                saved = json.loads(Path(manager.voice_config_path).read_bytes())["Carol"]["version_timeline"]
                there = 3 - (len(before) - len(after))
                self.assertEqual([published[0]["uid"], published[there]["uid"]], [p["from_uid"] for p in saved])
                self.assertNotIn(published[there]["uid"], [row["uid"] for row in rows])
                last = len(published) - 1
                kept = [0] if case == "damaged receipt" else [0, last]
                self.assertEqual(kept, [index for index in (0, last) if published[index]["status"] == "done"])
                for index, old in zip(kept, (rows[0], rows[4]), strict=False):
                    self.assertEqual(
                        old,
                        {**published[index], "id": old["id"], "take_publication": old["take_publication"]},
                    )
                    self.assertIs(version == 3, "take_publication" in published[index])

                # A second non-join review keeps every surviving take as well.
                binding.publish_controlled_script_edit(str(root), encode(after), encode(after), **kwargs)
                again = manager.load_chunks()
                self.assertEqual([published[index] for index in kept], [again[index] for index in kept])

        for case, versions in (
            ("edited line", (1, 2, 3)),
            ("removed line", (1, 3)),
            ("damaged receipt", (2, 3)),
            ("later-round rebind", (2, 3)),
        ):
            for version in versions:
                for with_voice_path in (False, True):
                    with self.subTest(case=case, version=version, with_voice_path=with_voice_path):
                        check(case, version, with_voice_path)

    def test_nonjoin_third_character_timeline_follows_edited_line(self):
        texts = self.TEXTS[:7]
        before = [
            {"speaker": name, "text": text}
            for name, text in zip("Carol Bob Carol Bob Dan Bob Carol".split(), texts, strict=True)
        ]
        for key, values in (
            ("style_timeline", ({"character_style": "loud"}, {"character_style": "calm"})),
            ("version_timeline", ({"version_id": "loud"}, {"version_id": "calm"})),
        ):
            with self.subTest(key=key):
                book = self.seed_book(before, {"Bob": SERENA, "Dan": PRESET})
                points = [
                    {"from_index": 2, "from_uid": book.rows[index]["uid"], **value}
                    for index, value in zip((2, 4), values, strict=True)
                ]
                for index in (1, 0):
                    book.manager.delete_chunk(index)
                rows = book.manager.load_chunks()
                card = {
                    **SERENA,
                    "versions": {
                        "loud": {**SERENA, "instruct": "Loud."},
                        "calm": {**SERENA, "instruct": "Calm."},
                    },
                    key: points,
                }
                book.voices_path.write_bytes(encode({"Dan": PRESET, "Bob": SERENA, "Carol": card}))
                after = [dict(row) for row in before]
                after[4]["text"] = "Fine by me!"
                _, new = self.publish_nonjoin(book, after)
                self.assert_reset(new[4], rows)
                self.assert_kept(book, new[2], rows[0], "Carol")
                self.assert_kept(book, new[6], rows[4], "Carol")
                saved = json.loads(book.voices_path.read_bytes())
                self.assertEqual(
                    [{"from_index": 2, **values[0]}, {"from_index": 4, **values[1]}],
                    [
                        {name: value for name, value in point.items() if name != "from_uid"}
                        for point in resolve_timeline_anchors(saved, new)["Carol"][key]
                    ],
                )

    def test_nonjoin_crash_rolls_back_script_chunks_and_voice_config_together(self):
        book, before, rows, _ = self._seed_repro_book(delete_leading=True)
        after = [dict(row) for row in before]
        after[4]["text"] = "Fine by me!"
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
                self.publish_nonjoin(book, after)
        self.assertEqual([book.voices_path], failed)
        self.assertEqual(before_script, book.script_path.read_bytes())
        self.assertEqual(before_voices, book.voices_path.read_bytes())
        self.assertEqual(before_chunks, Path(book.manager.chunks_path).read_bytes())

        _, new = self.publish_nonjoin(book, after)
        self.assert_kept(book, new[2], rows[0], "Alice")
        self.assert_kept(book, new[7], rows[5], "Alice")

    def test_nonjoin_safety_invariants_and_get_voice_remap_unit_contract(self):
        # 1. Missing voice_config.json stays absent on non-join review.
        entries = [{"speaker": "Bob", "text": "The gate was open."}, {"speaker": "Carol", "text": "Nobody was home."}]
        book = self.seed_book(entries, {})
        book.voices_path.unlink()
        after = [entries[0], {"speaker": "Carol", "text": "Nobody was at home."}]
        proof, new = self.publish_nonjoin(book, after)
        self.assertEqual(0, int(proof))
        self.assertIsNone(proof.companions["voice"])
        self.assertFalse(book.voices_path.exists())
        self.assert_kept(book, new[0], book.rows[0], "Bob")

        # 2. Unchanged voice_config.json keeps exact raw bytes and returns 0.
        raw_voice = b'{\n  "Bob":   {"type":"custom","voice":"Serena","seed":42},\n  "Carol": {"type":"custom","voice":"Ryan","seed":42}\n}\n'
        book2 = self.seed_book(entries, {})
        book2.voices_path.write_bytes(raw_voice)
        proof2, new2 = self.publish_nonjoin(book2, after)
        self.assertEqual(0, int(proof2))
        self.assertEqual(raw_voice, book2.voices_path.read_bytes())
        self.assert_kept(book2, new2[0], book2.rows[0], "Bob")

        # 3. Single-point timeline keeps legacy fallback semantics (len(points) < 2).
        book3 = self.seed_book(entries, {})
        single = {
            **PRESET,
            "style_timeline": [{"from_index": 0, "from_uid": book3.rows[1]["uid"], "character_style": "quiet"}],
        }
        book3.voices_path.write_bytes(encode({"Bob": single, "Carol": SERENA}))
        before_single = book3.voices_path.read_bytes()
        proof3, new3 = self.publish_nonjoin(book3, after)
        self.assertEqual(0, int(proof3))
        self.assertEqual(before_single, book3.voices_path.read_bytes())
        self.assert_reset(new3[0], book3.rows)

        # 4. Non-join card key change without a join still invalidates the take (with or without stage_review_voices).
        book4 = self.seed_book(entries, {"BOB": SERENA, "Carol": PRESET})
        rewritten_cards = {"BOB": SERENA, "Bob": SERENA, "Carol": PRESET}
        for stage_cb in (None, lambda *_a, **_k: rewritten_cards):
            with self.subTest(stage_cb=stage_cb is not None):
                planned, _ = publication_chunks.get_publication_plan(
                    book4.manager, book4.rows, entries, entries, book4.token,
                    None if stage_cb else rewritten_cards,
                    stage_review_voices=stage_cb,
                )
                self.assert_reset(planned[0], book4.rows)
                self.assert_kept(book4, planned[1], book4.rows[1], "Carol")

        # 4b. Non-join v2 receipt only relaxes when stage_review_voices actually updated new_voices.
        from tests.test_take_publication import TakePublicationTests
        fixture = TakePublicationTests()
        with fixture.fixture() as (root4b, manager4b, _, _), fixture.owner():
            engine = fixture.engine()
            lines4b = [
                {"speaker": "Bob", "text": "A brief opening pause."},
                {"speaker": "Carol", "text": "The train arrived on time."},
            ]
            Path(manager4b.config_path).write_bytes(encode({"tts": engine.get_model_settings()}))
            Path(manager4b.script_path).write_bytes(encode(lines4b))
            Path(manager4b.chunks_path).unlink(missing_ok=True)
            src4b = root4b / "source.txt"
            src4b.write_bytes(" ".join(r["text"] for r in lines4b).encode("utf-8"))
            st4b = root4b / "state.json"
            st4b.write_bytes(encode({**json.loads(st4b.read_bytes()), "input_file_path": str(src4b)}))
            sel4b = binding.capture_generation_selection(str(root4b), str(src4b))
            rows4b = manager4b.load_chunks()
            card4b = {
                **PRESET,
                "style_timeline": [{"from_index": 1, "from_uid": rows4b[1]["uid"], "character_style": "calm"}],
            }
            voices4b = {"Bob": dict(SERENA), "Carol": card4b}
            Path(manager4b.voice_config_path).write_bytes(encode(voices4b))
            resolved4b = resolve_timeline_anchors(voices4b, rows4b)
            parent = manager4b._capture_synthesis_recovery_parent(engine, 1, rows4b[1])
            spoken = manager4b.get_chunk_render_voice_config(resolved4b, "Carol", rows4b[1], 1)
            adm = manager4b._capture_take_publication_admission(engine, parent, 1, rows4b[1], spoken, "Carol")
            pcm, _, synth, obs = fixture.render(root4b, engine, parent, rows4b[1])
            manager4b._publish_generated_chunk_audio(
                {**rows4b[1], "_synthesis_receipt": synth, "_speech_input": obs},
                str(pcm), "Carol", recovery_parent=parent, publication_admission=adm,
            )
            rows4b = manager4b.load_chunks()
            proof4b = copy.deepcopy(rows4b[1]["take_publication"])
            raw_card = manager4b.get_chunk_render_voice_config(resolved4b, "Carol", rows4b[1], 1, finalize=False)["Carol"]
            proof4b["version"] = 2
            proof4b["dependencies"]["voice_sha256"] = get_receipt_voice_digest(2, raw_card, proof4b["seed"])
            rows4b[1]["take_publication"] = proof4b
            manager4b.save_chunks(rows4b)
            # Single-point timeline moved by deleting line 0 without stage_review_voices producing new_voices -> resets.
            planned_no_new, _ = publication_chunks.get_publication_plan(
                manager4b, rows4b, lines4b, lines4b[1:], sel4b["book_token"], None,
                stage_review_voices=lambda *_a, **_k: None,
            )
            self.assertIsNone(planned_no_new)
            # Passing new_voices directly without stage_review_voices also resets on v2 card mismatch.
            shifted_voices = {
                **voices4b,
                "Carol": {**card4b, "style_timeline": [{"from_index": 0, "from_uid": rows4b[1]["uid"], "character_style": "calm"}]},
            }
            planned_no_stage, _ = publication_chunks.get_publication_plan(
                manager4b, rows4b, lines4b, lines4b[1:], sel4b["book_token"], shifted_voices,
                stage_review_voices=None,
            )
            self.assertIsNone(planned_no_stage)

        # 5. Unbound or no-chunks edit with omitted voice_config_path never opens corrupt voice_config.json.
        for mode in ("unbound", "no_chunks"):
            with self.subTest(mode=mode):
                book5 = self.seed_book(entries, {"Bob": SERENA})
                book5.voices_path.write_bytes(b"{corrupt")
                if mode == "unbound":
                    (book5.root / binding.BINDING_NAME).unlink()
                else:
                    Path(book5.manager.chunks_path).unlink()
                    Path(str(book5.manager.chunks_path) + ".status.jsonl").unlink(missing_ok=True)
                proof5, _ = self.publish_nonjoin(book5, after)
                self.assertEqual(0, int(proof5))
                self.assertEqual(b"{corrupt", book5.voices_path.read_bytes())

        # 6. Concurrent unrelated voice card added before commit is preserved while timeline follows.
        book6, before6, rows6, _ = self._seed_repro_book(delete_leading=True)
        cards6 = json.loads(book6.voices_path.read_bytes())
        cards6["Extra"] = {"type": "custom", "voice": "Vivian", "seed": 7}
        book6.voices_path.write_bytes(encode(cards6))
        after6 = [dict(row) for row in before6]
        after6[4]["text"] = "Fine by me!"
        _, new6 = self.publish_nonjoin(book6, after6)
        saved6 = json.loads(book6.voices_path.read_bytes())
        self.assertEqual(cards6["Extra"], saved6["Extra"])
        self.assert_kept(book6, new6[2], rows6[0], "Alice")

        # 7. Direct unit contract of _get_voice_remap with empty mapping / None remapper.
        with tempfile.TemporaryDirectory() as folder:
            raw = b'{"Alice": {"seed": 1}}'
            Path(folder, "voice_config.json").write_bytes(raw)
            get_bytes = binding._get_voice_remap(folder, "voice_config.json", {}, None, None)
            self.assertEqual((raw, 0), get_bytes(None))
            self.assertEqual((raw, 0), get_bytes(dict))
            updated_bytes, moved = get_bytes(lambda cards: {**cards, "Bob": {"seed": 2}})
            self.assertEqual(1, moved)
            self.assertEqual({"Alice": {"seed": 1}, "Bob": {"seed": 2}}, json.loads(updated_bytes))
            rebound_bytes, moved2 = get_bytes(lambda cards: {**cards, "Carol": {"seed": 3}}, rebind=True)
            self.assertEqual(1, moved2)
            self.assertEqual(
                {"Alice": {"seed": 1}, "Bob": {"seed": 2}, "Carol": {"seed": 3}},
                json.loads(rebound_bytes),
            )


class GenerationAnchoredGroupTests(AnchoredGroupBookCase):
    """#4600: a new script for the same source keeps the anchored voices, as a review does."""

    PUBLISHERS = ("app", "cli")

    def publish_generation(self, book, entries, publisher, **options):
        digest = hashlib.sha256(book.source.read_bytes()).hexdigest()
        if publisher == "app":
            result = binding.publish_generated_script(
                str(book.root), book.token, str(book.source), digest, encode(entries),
                expected_run_id="f" * 32, **options,
            )
        else:
            result = binding.publish_active_cli_generation(
                str(book.root), encode(entries), str(book.source), digest,
                expected_token=book.token, **{"before_replace": None, **options},
            )
        self.assertEqual({"pronunciation_rule_losses": []}, result)
        self.assertEqual(entries, json.loads(book.script_path.read_bytes()))
        return ProjectManager(str(book.root)).load_chunks()

    def get_changed_script(self, before, edit="Fine by me!"):
        after = [dict(row) for row in before]
        after[4]["text"] = edit
        return [row for row in after if row["text"]]

    def test_a_new_script_keeps_the_anchored_group_and_its_audio(self):
        for publisher in self.PUBLISHERS:
            for edit in ("Fine by me!", ""):
                for target_key in ("Alice", "ALICE"):
                    with self.subTest(publisher=publisher, edit=edit, target_key=target_key):
                        book, before, rows, cards = self._seed_repro_book(target_key=target_key)
                        new = self.publish_generation(book, self.get_changed_script(before, edit), publisher)
                        saved = json.loads(book.voices_path.read_bytes())
                        self.assertEqual({**cards, target_key: saved[target_key]}, saved)
                        uids = {row["uid"] for row in new}
                        for key in TIMELINE_KEYS:
                            self.assertLessEqual({point["from_uid"] for point in saved[target_key][key]}, uids)
                        voices = resolve_timeline_anchors(saved, new)
                        by_text = {row["text"]: (index, row) for index, row in enumerate(new)}
                        for old, members, style in ((rows[0], ["Dan", "Bob"], "loud"), (rows[5], [], "calm")):
                            index, row = by_text[old["text"]]
                            self.assert_kept(book, row, old, "Alice")
                            key, effective, _ = get_chunk_render_voice_selection(voices, "Alice", row, index)
                            card = effective[key]
                            self.assertEqual(style, card["character_style"])
                            self.assertEqual(members, resolve_flat_ensemble_members(effective, card)
                                             if card["type"] == "ensemble" else [])

    def test_a_new_script_without_a_moved_voice_change_leaves_the_voice_file_alone(self):
        for publisher in self.PUBLISHERS:
            with self.subTest(publisher=publisher):
                entries = [{"speaker": "Bob", "text": text} for text in self.TEXTS[:3]]
                book = self.seed_book(entries, {})
                raw = b'{\n  "Bob":   {"type":"custom","voice":"Serena","seed":42}\n}\n'
                book.voices_path.write_bytes(raw)
                self.publish_generation(book, [*entries, {"speaker": "Carol", "text": "Sleep well."}], publisher)
                self.assertEqual(raw, book.voices_path.read_bytes())
                book.voices_path.unlink()
                state = json.loads((book.root / "state.json").read_bytes())
                state.update(script_generation_run_id="f" * 32,
                             script_generation_base_sha256=hashlib.sha256(book.script_path.read_bytes()).hexdigest())
                (book.root / "state.json").write_bytes(encode(state))
                self.publish_generation(book, entries, publisher)
                self.assertFalse(book.voices_path.exists())

    def test_the_updated_voice_file_is_never_larger_than_the_next_publication_can_read(self):
        """Its limit counts bytes. Indented JSON is only for the user, so it yields to compact JSON."""
        cards = {"Zo\u00eb": {"type": "custom", "voice": "Serena", "notes": [[1, 2.5, None, "\u304a\u306f\u3088\u3046"]]}}
        indented = json.dumps(cards, ensure_ascii=False, indent=2).encode()
        compact = json.dumps(cards, ensure_ascii=False, separators=(",", ":")).encode()
        self.assertEqual(indented, binding._encode_voice_remap(cards))
        for limit, expected in ((len(indented), indented), (len(indented) - 1, compact), (len(compact), compact)):
            with self.subTest(limit=limit), patch.object(binding, "_MAX_VOICE_REMAP_BYTES", limit):
                self.assertEqual(expected, binding._encode_voice_remap(cards))
        with patch.object(binding, "_MAX_VOICE_REMAP_BYTES", len(compact) - 1), \
                self.assertRaisesRegex(ValueError, "too large; review was not published"):
            binding._encode_voice_remap(cards)
        with self.assertRaisesRegex(ValueError, "not JSON compliant"):
            binding._encode_voice_remap({"Zo\u00eb": {"seed": float("nan")}})

    def test_a_voice_file_with_deep_lists_can_still_be_read_after_its_voice_changes_moved(self):
        """The indents of this list alone take 70 MiB, and the app reads no voice file over 64 MiB."""
        for publisher in (*self.PUBLISHERS, "review"):
            with self.subTest(publisher=publisher):
                book, before, rows, cards = self._seed_repro_book()
                notes = [0] * 420_000
                for _ in range(85):
                    notes = [notes]
                cards["Bob"] = {**cards["Bob"], "notes": notes}
                book.voices_path.write_bytes(json.dumps(cards, separators=(",", ":")).encode())
                after = self.get_changed_script(before)
                if publisher == "review":
                    _, new = self.publish_nonjoin(book, after)
                else:
                    new = self.publish_generation(book, after, publisher)
                saved = read_voice_config(book.voices_path)
                self.assertEqual(cards["Bob"], saved["Bob"])
                for key in TIMELINE_KEYS:
                    self.assertEqual([new[2]["uid"], new[4]["uid"]], [point["from_uid"] for point in saved["Alice"][key]])
                self.assert_kept(book, new[2], rows[0], "Alice")
                self.assertLess(book.voices_path.stat().st_size, 2**20)

    def test_a_join_saves_a_voice_file_of_15_mib(self):
        """#4647: the limit is 16 MiB. A user with many saved voices must not lose the join to a smaller one."""
        cards = {"Al": SERENA, "Bob": {**PRESET, "notes": "n" * 15 * 1024**2}}
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "voice_config.json").write_bytes(encode(cards))
            raw, moved = binding._voice_remap_bytes(folder, "voice_config.json", {"Al": "Alice"},
                                                    review_script._remapped_voice_config)
        self.assertEqual((1, {"Alice": SERENA, "Bob": cards["Bob"]}), (moved, json.loads(raw)))
        with self.assertRaisesRegex(ValueError, "too large; review was not published"):
            binding._encode_voice_remap({"Bob": {"notes": "n" * 16 * 1024**2}})

    def test_the_only_voice_change_of_a_card_keeps_the_line_that_the_user_saved(self):
        """#4647: it can hide no other change. Its ID follows the line, and its number applies once the line is gone."""
        entries = [{"speaker": speaker, "text": text} for speaker, text in
                   zip(("Alice", "Carol", "Alice", "Carol"), self.TEXTS, strict=False)]
        for publisher in (*self.PUBLISHERS, "review"):
            for case, after, line in (
                    ("moved", [{"speaker": "Bob", "text": "A new first line."}, *entries], 3),
                    ("gone", [{"speaker": "Bob", "text": "A new first line."}, *entries[:2], entries[3]], 2)):
                with self.subTest(publisher=publisher, case=case):
                    book = self.seed_book(entries, {})
                    book.voices_path.write_bytes(raw := encode({"Bob": PRESET, "Carol": PRESET, "Alice": {
                        **SERENA, "versions": {"late": VIVIAN},
                        "version_timeline": [{"from_index": 2, "from_uid": book.rows[2]["uid"], "version_id": "late"}]}}))
                    new = (self.publish_nonjoin(book, after)[1] if publisher == "review"
                           else self.publish_generation(book, after, publisher))
                    self.assertEqual(raw, book.voices_path.read_bytes())
                    change, = resolve_timeline_anchors(json.loads(raw), new)["Alice"]["version_timeline"]
                    self.assertEqual(line, change["from_index"])

    def test_a_voice_change_at_a_repeated_line_stays_there_when_a_line_before_it_changes(self):
        """#4647: "No." comes twice, so only the lines around each of them tell which one has the change."""
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Alice", "The gate was open."), ("Bob", "No."), ("Alice", "Nobody was home."), ("Carol", "Go on."),
            ("Dan", "Wait here."), ("Bob", "No."), ("Alice", "The bell rang."))]
        voices = {**dict.fromkeys(("Alice", "Carol", "Dan"), SERENA), "Bob": {
            **PRESET, "versions": {"soft": VIVIAN, "loud": SERENA}}}
        for publisher in (*self.PUBLISHERS, "review"):
            for case, after in (("gone", [*entries[:4], *entries[5:]]),
                                ("new", [*entries[:5], {"speaker": "Carol", "text": "Who is there?"}, *entries[5:]])):
                with self.subTest(publisher=publisher, case=case):
                    book = self.seed_book(entries, {})
                    voices["Bob"]["version_timeline"] = [
                        {"from_index": index, "from_uid": book.rows[index]["uid"], "version_id": version}
                        for index, version in ((1, "soft"), (5, "loud"))]
                    book.voices_path.write_bytes(encode(voices))
                    new = (self.publish_nonjoin(book, after)[1] if publisher == "review"
                           else self.publish_generation(book, after, publisher))
                    changes = resolve_timeline_anchors(json.loads(book.voices_path.read_bytes()), new)["Bob"]["version_timeline"]
                    self.assertEqual([index for index, row in enumerate(new) if row["text"] == "No."],
                                     [change["from_index"] for change in changes])

    def test_voice_changes_that_do_not_fit_stay_in_a_new_script_and_stop_a_review(self):
        for publisher in (*self.PUBLISHERS, "review"):
            with self.subTest(publisher=publisher):
                book, before, _, cards = self._seed_repro_book()
                for key in TIMELINE_KEYS:
                    for point in cards["Alice"][key]:
                        point.pop("from_uid")  # so the update adds it
                raw = json.dumps(cards, ensure_ascii=False, separators=(",", ":")).encode()
                book.voices_path.write_bytes(raw)
                after = self.get_changed_script(before)
                files = {path: path.read_bytes() for path in book.root.glob("*.json")}
                with patch.object(binding, "_MAX_VOICE_REMAP_BYTES", len(raw), create=True):
                    if publisher == "review":
                        with self.assertNoLogs("script_selection_binding", "WARNING"), \
                                self.assertRaisesRegex(ValueError, "too large"):
                            self.publish_nonjoin(book, after)
                        self.assertEqual(files, {path: path.read_bytes() for path in files})
                        continue
                    with self.assertLogs("script_selection_binding", "WARNING") as logs:
                        self.publish_generation(book, after, publisher)
                self.assertEqual(raw, book.voices_path.read_bytes())
                self.assertEqual(1, len(logs.output), logs.output)
                self.assertIn("keep their old line numbers", logs.output[0])

    def test_voice_changes_that_no_longer_fit_in_a_later_round_take_back_the_earlier_file(self):
        book, _, rows, cards = self._seed_repro_book()
        other = {"annotated_script.json": b"[]"}

        def add(name):
            return lambda saved: {**saved, name: VIVIAN}

        limit = len(json.dumps(add("Eve")(cards), ensure_ascii=False, separators=(",", ":")).encode())
        for generated in (True, False):
            with self.subTest(generated=generated), \
                    patch.object(binding, "_MAX_VOICE_REMAP_BYTES", limit, create=True):
                book.voices_path.write_bytes(json.dumps(cards, separators=(",", ":")).encode())
                replacements = dict(other)
                stage, staged = binding._get_voice_staging(str(book.root), replacements, generated=generated)
                self.assertEqual(add("Eve")(cards), stage(rows, add("Eve")))
                self.assertEqual(limit, len(replacements["voice_config.json"]))
                if not generated:
                    with self.assertRaisesRegex(ValueError, "too large"):
                        stage(rows, add("A longer name"))
                    continue
                with self.assertLogs("script_selection_binding", "WARNING") as logs:
                    self.assertIsNone(stage(rows, add("A longer name")))
                    self.assertIsNone(stage(rows, add("Eve"), rebind=True))  # the file stays out from now on
                self.assertEqual(1, len(logs.output), logs.output)
                self.assertEqual(other, replacements)
                self.assertEqual({"bytes": None, "moved": 0}, staged)

    def test_a_voice_file_that_cannot_be_saved_again_does_not_stop_a_new_script(self):
        """Only the voice changes stay where they were. Before #4600 no generation wrote this file."""
        readable = {
            "a name twice": lambda raw: b'{"Bob": {"type": "custom"}, ' + raw.lstrip()[1:],
            "not a number": lambda raw: b'{"Eve": {"note": NaN}, ' + raw.lstrip()[1:],
            "too large a number": lambda raw: b'{"Eve": {"note": 1e999}, ' + raw.lstrip()[1:],
            "half a character": lambda raw: b'{"Eve": {"note": "\\ud800"}, ' + raw.lstrip()[1:],
            "over 16 MiB": lambda raw: raw + b" " * 16 * 1024**2,
        }
        for publisher in self.PUBLISHERS:
            for case, change in readable.items():
                with self.subTest(publisher=publisher, case=case):
                    book, before, _, _ = self._seed_repro_book()
                    raw = change(book.voices_path.read_bytes())
                    book.voices_path.write_bytes(raw)
                    with self.assertLogs("script_selection_binding", "WARNING") as logs:
                        new = self.publish_generation(book, self.get_changed_script(before), publisher)
                    self.assertEqual(8, len(new))
                    self.assertEqual(raw, book.voices_path.read_bytes())
                    self.assertEqual(1, len(logs.output), logs.output)
                    self.assertIn("keep their old line numbers", logs.output[0])
                    self.assertNotIn(str(book.root), logs.output[0])

    def test_a_review_still_refuses_a_voice_file_that_cannot_be_saved_again(self):
        """A review costs less than a new script, and its proof must describe the voice file."""
        book, before, _, _ = self._seed_repro_book()
        book.voices_path.write_bytes(b'{"Bob": {"type": "custom"}, ' + book.voices_path.read_bytes().lstrip()[1:])
        files = {path: path.read_bytes() for path in book.root.glob("*.json")}
        with self.assertNoLogs("script_selection_binding", "WARNING"), self.assertRaisesRegex(ValueError, "Duplicate"):
            self.publish_nonjoin(book, self.get_changed_script(before))
        self.assertEqual(files, {path: path.read_bytes() for path in files})

    def test_the_last_check_of_the_voice_changes_decides_what_is_published(self):
        book, _, rows, cards = self._seed_repro_book()
        other = {"annotated_script.json": b"[]"}
        book.voices_path.write_bytes(json.dumps(cards, separators=(",", ":")).encode())  # unlike what the app writes
        for generated in (False, True):
            with self.subTest(generated=generated):
                replacements = dict(other)
                stage, staged = binding._get_voice_staging(str(book.root), replacements, generated=generated)
                self.assertIsNone(stage(rows))
                changed = {**cards, "Eve": VIVIAN}
                self.assertEqual(changed, stage(rows, lambda saved: {**saved, "Eve": VIVIAN}))
                self.assertEqual(changed, json.loads(replacements["voice_config.json"]))
                self.assertEqual((1, replacements["voice_config.json"]), (staged["moved"], staged["bytes"]))
                self.assertIsNone(stage(rows, dict))
                self.assertEqual(other, replacements)
                self.assertEqual((0, book.voices_path.read_bytes()), (staged["moved"], staged["bytes"]))

    def test_a_damaged_voice_file_still_refuses_a_new_script_and_changes_nothing(self):
        for publisher in self.PUBLISHERS:
            with self.subTest(publisher=publisher):
                book, before, _, _ = self._seed_repro_book()
                book.voices_path.write_bytes(b"{broken")
                files = {path: path.read_bytes() for path in book.root.glob("*.json*") if path.suffix != ".lock"}
                with self.assertNoLogs("script_selection_binding", "WARNING"), \
                        self.assertRaisesRegex(InvalidVoiceConfigError, "could not be decoded"):
                    self.publish_generation(book, self.get_changed_script(before), publisher)
                self.assertEqual(files, {path: path.read_bytes() for path in files})

    def test_a_new_script_for_an_unbound_book_does_not_read_the_voice_file(self):
        for publisher in self.PUBLISHERS:
            for missing in ("binding", "chunks"):
                with self.subTest(publisher=publisher, missing=missing):
                    book, before, _, _ = self._seed_repro_book()
                    book.voices_path.write_bytes(b"{broken")
                    if missing == "binding":
                        (book.root / binding.BINDING_NAME).unlink()
                    else:
                        for name in ("chunks.json", "chunks.json.status.jsonl"):
                            (book.root / name).unlink(missing_ok=True)
                    self.publish_generation(book, self.get_changed_script(before), publisher)
                    self.assertEqual(b"{broken", book.voices_path.read_bytes())

    def test_a_crash_leaves_the_script_the_lines_and_the_voices_as_they_were(self):
        for publisher in self.PUBLISHERS:
            with self.subTest(publisher=publisher):
                book, before, rows, _ = self._seed_repro_book()
                after = self.get_changed_script(before)
                paths = [book.script_path, book.voices_path, Path(book.manager.chunks_path), book.root / "state.json"]
                files = [path.read_bytes() for path in paths]
                failed = []

                def fail_once(target, voices=book.voices_path, failed=failed):
                    if not failed and target == voices:
                        failed.append(target)
                        raise OSError("injected crash mid-publication")

                with intercept_book_publications(books, before=fail_once), \
                        self.assertRaisesRegex(OSError, "injected crash"):
                    self.publish_generation(book, after, publisher)
                self.assertEqual([book.voices_path], failed)
                self.assertEqual(files, [path.read_bytes() for path in paths])
                new = self.publish_generation(book, after, publisher)
                self.assert_kept(book, new[2], rows[0], "Alice")

    def test_a_voice_file_that_the_caller_brings_is_published_as_it_is(self):
        book, before, _, cards = self._seed_repro_book()
        brought = encode({**cards, "Dan": VIVIAN})
        self.publish_generation(book, self.get_changed_script(before), "cli",
                                extra_replacements={"voice_config.json": brought})
        self.assertEqual(brought, book.voices_path.read_bytes())


class NonJoinReviewRouteTests(NonJoinFixtureCase):
    TEXTS = NonJoinAnchoredGroupTests.TEXTS

    def _run_route(self, book, reply_entries, *, endpoint="/api/review_script", payload=None, dedupe_reply=None):
        aliases_path = book.root / "character_aliases.json"
        if not aliases_path.exists():
            aliases_path.write_text("{}", encoding="utf-8")
        llm_calls = []
        self.review_log = io.StringIO()

        def fake_create(**kwargs):
            messages = kwargs.get("messages") or []
            user_text = messages[-1]["content"] if messages else ""
            if "SPEAKER LABELS IN THIS SCRIPT:" in user_text:
                llm_calls.append("dedupe")
                body = json.dumps(dedupe_reply or {})
            else:
                llm_calls.append("review")
                body = json.dumps([{"instruct": "", **row} for row in reply_entries])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=body), finish_reason="stop")],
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
                 patch.object(
                     review_script, "ensure_ideal_settings",
                     return_value=(False, {"loaded": True, "context_length": 32768, "parallel": 1}, "fixture"),
                 ), \
                 patch.object(review_script, "make_run_client", return_value=stand_in_client), \
                 patch.object(review_script, "ensure_cached_or_benchmarked_concurrency", return_value=1), \
                 contextlib.redirect_stdout(self.review_log):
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
             patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(book.root / "config.json")), \
             patch_family(SCRIPT_ROUTER_FAMILY, "process_state", state), \
             patch_family(SCRIPT_ROUTER_FAMILY, "check_global_gpu_lock"), \
             patch_family(SCRIPT_ROUTER_FAMILY, "run_process", side_effect=run_inprocess), \
             patch.object(core, "process_state", state), \
             patch.object(core, "_task_claims", {}), \
             patch_family(
                 SCRIPT_ROUTER_FAMILY, "_task_log_path",
                 return_value=str(book.root / "logs" / "api" / "review.log"),
             ), \
             TestClient(app) as client:
            response = client.post(endpoint, json=payload or {"dedupe_speakers": False})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual("started", response.json()["status"])
        return llm_calls, captured_commands

    def _seed_route_book(self):
        speakers = "Carol Bob Alice Bob Carol Dan Bob Alice".split()
        before = [{"speaker": name, "text": text} for name, text in zip(speakers, self.TEXTS, strict=True)]
        book = self.seed_book(before, {"Bob": SERENA, "Carol": SERENA, "Dan": PRESET})
        uids = [book.rows[2]["uid"], book.rows[4]["uid"]]
        for idx in (1, 0):
            book.manager.delete_chunk(idx)
        rows = book.manager.load_chunks()
        group = {"type": "ensemble", "members": ["Dan", "Bob"]}
        card = {
            **CLONE,
            "versions": {"group": group, "solo": CLONE},
            "version_timeline": [
                {"from_index": 2, "from_uid": uids[0], "version_id": "group"},
                {"from_index": 2, "from_uid": uids[1], "version_id": "solo"},
            ],
            "style_timeline": [
                {"from_index": 2, "from_uid": uids[0], "character_style": "loud"},
                {"from_index": 2, "from_uid": uids[1], "character_style": "calm"},
            ],
        }
        book.voices_path.write_bytes(encode({"Alice": card, "Dan": PRESET, "Bob": SERENA, "Carol": SERENA, "Eve": VIVIAN}))
        after = [dict(row) for row in before]
        # Realistic source-preserving review edit: re-attribute line 4 and add delivery instruct.
        after[4]["speaker"] = "Eve"
        after[4]["instruct"] = "firmly"
        return book, rows, after

    def test_standard_and_contextual_routes_dedupe_false_preserve_group_and_receipt(self):
        for endpoint, payload in (
            ("/api/review_script", {"dedupe_speakers": False}),
            ("/api/review_script_contextual", {"window_size": 4, "dedupe_speakers": False}),
        ):
            with self.subTest(endpoint=endpoint):
                book, rows, after = self._seed_route_book()
                calls, commands = self._run_route(book, after, endpoint=endpoint, payload=payload)
                self.assertEqual(["review"], calls)
                self.assertNotIn("--dedupe-speakers", commands[0][1])
                self.assertNotIn("--remap-voice-config", commands[0][1])

                published = book.manager.load_chunks()
                saved = json.loads(book.voices_path.read_bytes())
                self.assert_kept(book, published[2], rows[0], "Alice")
                self.assert_kept(book, published[7], rows[5], "Alice")
                self.assert_reset(published[4], rows)
                new_uids = {row["uid"] for row in published}
                for key in TIMELINE_KEYS:
                    for point in saved["Alice"][key]:
                        self.assertIn(point["from_uid"], new_uids)

                resolved = resolve_timeline_anchors(saved, published)
                key, eff, _ = get_chunk_render_voice_selection(resolved, "Alice", published[2], 2)
                self.assertEqual(["Dan", "Bob"], resolve_flat_ensemble_members(eff, eff[key]))
                self.assertEqual("loud", eff[key]["character_style"])

                # Receipt stays reusable on repeat run and is not invalidated by unrelated Voices edits.
                fact = receipts.read_durable_review_fact(str(book.script_path), "forward")
                self.assertIsNotNone(fact)
                self.assertIsNone(fact["companions"]["voice"])
                saved["Dan"] = dict(VIVIAN)
                book.voices_path.write_bytes(encode(saved))
                repeat_calls, _ = self._run_route(book, after, endpoint=endpoint, payload=payload)
                self.assertEqual([], repeat_calls)

    def test_review_route_dedupe_true_empty_merge_preserves_group_and_authenticates_voice_hash(self):
        book, rows, after = self._seed_route_book()
        calls, commands = self._run_route(
            book, after, endpoint="/api/review_script", payload={"dedupe_speakers": True}, dedupe_reply={},
        )
        self.assertEqual(["review", "dedupe"], calls)
        self.assertIn("--dedupe-speakers", commands[0][1])
        self.assertIn("--remap-voice-config", commands[0][1])

        published = book.manager.load_chunks()
        saved_bytes = book.voices_path.read_bytes()
        saved = json.loads(saved_bytes)
        self.assert_kept(book, published[2], rows[0], "Alice")
        self.assert_kept(book, published[7], rows[5], "Alice")
        resolved = resolve_timeline_anchors(saved, published)
        key, eff, _ = get_chunk_render_voice_selection(resolved, "Alice", published[2], 2)
        self.assertEqual(["Dan", "Bob"], resolve_flat_ensemble_members(eff, eff[key]))
        self.assertEqual("loud", eff[key]["character_style"])

        # Committed voice hash in receipt matches the updated voice_config.json bytes.
        fact = receipts.read_durable_review_fact(str(book.script_path), "forward")
        self.assertIsNotNone(fact)
        self.assertEqual(hashlib.sha256(saved_bytes).hexdigest(), fact["companions"]["voice"]["sha256"])

        # Repeat run reuses the receipt with zero LLM calls.
        repeat_calls, _ = self._run_route(
            book, after, endpoint="/api/review_script", payload={"dedupe_speakers": True}, dedupe_reply={},
        )
        self.assertEqual([], repeat_calls)

        # An external post-commit edit to voice_config.json still forces a rerun for dedupe_speakers=True.
        book.voices_path.write_bytes(encode({**saved, "Dan": dict(VIVIAN)}))
        rerun_calls, _ = self._run_route(
            book, after, endpoint="/api/review_script", payload={"dedupe_speakers": True}, dedupe_reply={},
        )
        self.assertTrue(rerun_calls)


    def test_a_voice_change_at_a_repeated_line_stays_there_when_the_review_joins_its_speaker(self):
        """#4647: the line of Al is the same line after the review gave it to Alice."""
        entries = [{"speaker": speaker, "text": text} for speaker, text in (
            ("Alice", "The gate was open."), ("Carol", "Go on."), ("Al", "No."), ("Bob", "Nobody was home."),
            ("Dan", "Wait here."), ("Bob", "Who is there?"), ("Al", "No."), ("Carol", "The bell rang."))]
        book = self.seed_book(entries, {})
        book.manager.delete_chunk(5)  # the review adds this line again
        rows = book.manager.load_chunks()
        book.voices_path.write_bytes(encode({**dict.fromkeys(("Bob", "Carol", "Dan"), SERENA), "Al": {
            **PRESET, "versions": {"soft": VIVIAN, "loud": SERENA}, "version_timeline": [
                {"from_index": index, "from_uid": rows[index]["uid"], "version_id": version}
                for index, version in ((2, "soft"), (5, "loud"))]}}))
        self._run_route(book, entries, payload={"dedupe_speakers": True}, dedupe_reply={"Al": "Alice"})
        published = book.manager.load_chunks()
        self.assertEqual(["Alice", "Alice"], [row["speaker"] for row in published if row["text"] == "No."])
        changes = resolve_timeline_anchors(json.loads(book.voices_path.read_bytes()), published)["Alice"]["version_timeline"]
        self.assertEqual([index for index, row in enumerate(published) if row["text"] == "No."],
                         [change["from_index"] for change in changes])

    def test_the_log_speaks_of_canonical_names_only_if_the_review_joined_names(self):
        """#4600: a voice change that followed its line is counted too, but it gives no card another name."""
        message = "voice config entr(y/ies) to canonical names."
        for payload, reply in (({"dedupe_speakers": False}, None), ({"dedupe_speakers": True}, {})):
            with self.subTest(payload=payload):
                book, _, after = self._seed_route_book()
                voices = book.voices_path.read_bytes()
                self._run_route(book, after, payload=payload, dedupe_reply=reply)
                self.assertNotEqual(voices, book.voices_path.read_bytes())
                self.assertNotIn(message, self.review_log.getvalue())
        entries = [{"speaker": name, "text": text} for name, text in zip(("Al", "Alice", "Al"), self.TEXTS, strict=False)]
        book = self.seed_book(entries, {"Al": PRESET, "Alice": SERENA})
        self._run_route(book, entries, payload={"dedupe_speakers": True}, dedupe_reply={"Al": "Alice"})
        self.assertEqual({"Alice": SERENA}, json.loads(book.voices_path.read_bytes()))
        self.assertIn(f"Remapped 1 {message}", self.review_log.getvalue())
        # Carol joins Bob without a card, and the voice changes of Alice follow their lines in the same review (#4647).
        for has_card in (False, True):
            with self.subTest(has_card=has_card):
                book, _, after = self._seed_route_book()
                cards = json.loads(book.voices_path.read_bytes())
                if not has_card:
                    del cards["Carol"]
                book.voices_path.write_bytes(encode(cards))
                self._run_route(book, after, payload={"dedupe_speakers": True}, dedupe_reply={"Carol": "Bob"})
                self.assertIn("Merged 1 alias label(s)", self.review_log.getvalue())
                self.assertNotEqual(cards["Alice"], json.loads(book.voices_path.read_bytes())["Alice"])
                self.assertEqual([f"Remapped 1 {message}"] if has_card else [],
                                 [line for line in self.review_log.getvalue().splitlines() if message in line])
        # The names were joined, but nobody gave Al a card.
        book = self.seed_book(entries, {"Alice": SERENA})
        self._run_route(book, entries, payload={"dedupe_speakers": True}, dedupe_reply={"Al": "Alice"})
        self.assertIn("Merged 1 alias label(s)", self.review_log.getvalue())
        self.assertNotIn(message, self.review_log.getvalue())


class NonJoinAnchoredGroupPropertyTests(NonJoinFixtureCase):
    @example(
        leading_deletes=2,
        group_offset=0,
        solo_gap=2,
        trailing_gap=3,
        solo_fallback_offset=0,
        delete_solo_line=False,
        with_voice_path=False,
    )
    @given(
        leading_deletes=st.integers(min_value=0, max_value=3),
        group_offset=st.integers(min_value=0, max_value=2),
        solo_gap=st.integers(min_value=1, max_value=3),
        trailing_gap=st.integers(min_value=1, max_value=3),
        solo_fallback_offset=st.integers(min_value=0, max_value=5),
        delete_solo_line=st.booleans(),
        with_voice_path=st.booleans(),
    )
    def test_nonjoin_review_preserves_anchored_group_and_solo_voices_across_edits(
        self,
        leading_deletes,
        group_offset,
        solo_gap,
        trailing_gap,
        solo_fallback_offset,
        delete_solo_line,
        with_voice_path,
    ):
        group_idx = leading_deletes + group_offset
        solo_idx = group_idx + solo_gap
        # Keep at least one non-Alice separator between group_idx and tail_idx when solo_idx is deleted,
        # so the two Alice lines do not legitimately coalesce into a single merged chunk.
        effective_trailing_gap = trailing_gap + (1 if delete_solo_line and solo_gap == 1 and trailing_gap == 1 else 0)
        tail_idx = solo_idx + effective_trailing_gap
        total = tail_idx + 1

        before = []
        for idx in range(total):
            if idx in (group_idx, tail_idx):
                speaker = "Alice"
            elif idx % 2 == 0:
                speaker = "Carol"
            else:
                speaker = "Bob"
            before.append({"speaker": speaker, "text": f"Synthetic sentence number {idx}."})

        book = self.seed_book(before, {"Bob": SERENA, "Carol": SERENA, "Dan": PRESET})
        group_uid = book.rows[group_idx]["uid"]
        solo_uid = book.rows[solo_idx]["uid"]
        for idx in reversed(range(leading_deletes)):
            book.manager.delete_chunk(idx)
        rows = book.manager.load_chunks()

        group = {"type": "ensemble", "members": ["Dan", "Bob"]}
        fallback = min(solo_fallback_offset, group_idx)
        card = {
            **CLONE,
            "versions": {"group": group, "solo": CLONE},
            "version_timeline": [
                {"from_index": group_idx, "from_uid": group_uid, "version_id": "group"},
                {"from_index": fallback, "from_uid": solo_uid, "version_id": "solo"},
            ],
            "style_timeline": [
                {"from_index": group_idx, "from_uid": group_uid, "character_style": "loud"},
                {"from_index": fallback, "from_uid": solo_uid, "character_style": "calm"},
            ],
        }
        cards = {"Alice": card, "Dan": PRESET, "Bob": SERENA, "Carol": SERENA}
        book.voices_path.write_bytes(encode(cards))

        after = [dict(row) for row in before]
        if delete_solo_line:
            del after[solo_idx]
        else:
            after[solo_idx]["text"] = f"Edited sentence number {solo_idx}!"

        _, new = self.publish_nonjoin(book, after, with_voice_path=with_voice_path)
        saved = json.loads(book.voices_path.read_bytes())
        old_voices = resolve_timeline_anchors(cards, rows)
        new_voices = resolve_timeline_anchors(saved, new)
        by_text = {row["text"]: (index, row) for index, row in enumerate(new)}
        new_uids = {row["uid"] for row in new}

        for key in TIMELINE_KEYS:
            for point in saved["Alice"][key]:
                self.assertIn(point["from_uid"], new_uids)

        for old_index, old_row in enumerate(rows):
            if old_row["speaker"] != "Alice":
                continue
            index, row = by_text[old_row["text"]]
            self.assert_kept(book, row, old_row, "Alice")
            old_key, old_eff, _ = get_chunk_render_voice_selection(old_voices, "Alice", old_row, old_index)
            new_key, new_eff, _ = get_chunk_render_voice_selection(new_voices, "Alice", row, index)
            self.assertEqual(
                {**old_eff[old_key], **dict.fromkeys(TIMELINE_KEYS)},
                {**new_eff[new_key], **dict.fromkeys(TIMELINE_KEYS)},
            )

        # Group line stays ensemble + loud even after inserting earlier lines in Editor.
        for _ in range(2):
            book.manager.insert_chunk(0)
        shifted = book.manager.load_chunks()
        shifted_voices = resolve_timeline_anchors(saved, shifted)
        group_text = before[group_idx]["text"]
        alice_idx, alice_row = next((i, r) for i, r in enumerate(shifted) if r["text"] == group_text)
        self.assertEqual("done", alice_row["status"])
        key, eff, _ = get_chunk_render_voice_selection(shifted_voices, "Alice", alice_row, alice_idx)
        self.assertEqual(["Dan", "Bob"], resolve_flat_ensemble_members(eff, eff[key]))
        self.assertEqual("loud", eff[key]["character_style"])


if __name__ == "__main__":
    unittest.main()

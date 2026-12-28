"""Round 3 stateful Hypothesis machines (Editor, Characters & Voices, Saved Books) + #3940.

Each machine drives real FastAPI HTTP routes through ``IsolatedAppSession`` and
checks invariants against an independent model after every step. Exposed as
``RuleBasedStateMachine.TestCase`` subclasses so both CI and nightly fresh runs
discover them automatically.
"""
from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

from tests import hypothesis_profile
from tests.property_rules_pools import stateful_settings
from tests.property_rules_state_harness import IsolatedAppSession, write_json, write_tiny_wav


# ── Machine 1: Editor ────────────────────────────────────────────────────────

EDITOR_SPEAKERS = ["NARRATOR", "CLARA VANCE", "ARTHUR PENDLETON", "MARA CHEN"]
EDITOR_TEXTS = [
    "Harbor lantern flickered at dusk.",
    "Watch the jetty steps carefully.",
    "The ferry bell rang three times.",
    "Cold rain tapped the brass rail.",
    "No one answered from the pier.",
    "Tomorrow we sail past the cape.",
]
EDITOR_INSTRUCTS = ["", "calm and steady", "urgent whisper", "dry amusement"]
ERROR_PLAIN = "TTS returned empty audio"


def _seed_editor_book(data_dir: Path, initial_rows: list[dict]) -> None:
    write_json(data_dir / "state.json", {"active_book_id": "synthetic-editor-book", "book_generation": "gen-1"})
    write_json(data_dir / "voice_config.json", {
        "NARRATOR": {"type": "custom", "voice": "Ryan"},
        "CLARA VANCE": {"type": "custom", "voice": "Serena"},
        "ARTHUR PENDLETON": {"type": "custom", "voice": "Eric"},
        "MARA CHEN": {"type": "custom", "voice": "Vivian"},
    })
    write_json(
        data_dir / "annotated_script.json",
        [{"speaker": r["speaker"], "text": r["text"], "instruct": r["instruct"]} for r in initial_rows],
    )
    chunks = []
    for i, r in enumerate(initial_rows):
        row = {
            "id": i,
            "uid": r["uid"],
            "speaker": r["speaker"],
            "text": r["text"],
            "instruct": r["instruct"],
            "status": r["status"],
            "audio_path": r["audio_path"],
            "error": r["error"],
        }
        if r.get("take"):
            row["take"] = r["take"]
        if r.get("pause_after") is not None:
            row["pause_after"] = r["pause_after"]
        if r["audio_path"]:
            write_tiny_wav(data_dir / r["audio_path"])
        chunks.append(row)
    write_json(data_dir / "chunks.json", chunks)


class EditorStateMachine(RuleBasedStateMachine):
    """If this breaks, editing, deleting, or undoing lines in the Editor loses text or leaves stale audio attached.

    Promise: app/routers/editor.py (`apply_chunk_insertion`, `apply_chunk_restore`); app/project.py (`update_chunk`, `insert_chunk`, `restore_chunk`).
    """

    def __init__(self):
        super().__init__()
        self.session: IsolatedAppSession | None = None
        self.model: list[dict] = []
        self.undo_stack: list[dict] = []
        self.stale_undos: list[dict] = []
        self.book_token: str | None = None
        self.render_seq = 0

    def teardown(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def _refresh_book_token(self):
        r = self.session.client.get("/api/chunks/status")
        assert r.status_code == 200, f"GET /api/chunks/status failed: {r.status_code} {r.text}"
        self.book_token = r.json()["book_token"]

    def _invalidate_undos(self):
        if self.undo_stack:
            self.stale_undos.extend(self.undo_stack)
            self.stale_undos = self.stale_undos[-8:]
            self.undo_stack.clear()

    @initialize(
        count=st.integers(min_value=3, max_value=5),
        statuses=st.lists(st.sampled_from(["pending", "done", "error_plain"]), min_size=5, max_size=5),
    )
    def init_book(self, count, statuses):
        if self.session is not None:
            self.session.close()
        rows = []
        for i in range(count):
            kind = statuses[i]
            speaker = EDITOR_SPEAKERS[i % len(EDITOR_SPEAKERS)]
            text = EDITOR_TEXTS[i % len(EDITOR_TEXTS)]
            instruct = EDITOR_INSTRUCTS[i % len(EDITOR_INSTRUCTS)]
            audio_path = f"voicelines/init-{i}.wav" if kind == "done" else None
            status = "done" if kind == "done" else ("error" if kind == "error_plain" else "pending")
            err = ERROR_PLAIN if kind == "error_plain" else None
            rows.append({
                "uid": f"uid-init-{i}",
                "speaker": speaker,
                "text": text,
                "instruct": instruct,
                "status": status,
                "audio_path": audio_path,
                "error": err,
                "take": 0,
                "pause_after": None,
                "rendered_inputs": (speaker, text, instruct, 0) if status == "done" else None,
            })
        self.session = IsolatedAppSession(lambda d: _seed_editor_book(d, rows))
        self.model = rows
        self.undo_stack = []
        self.stale_undos = []
        self.render_seq = 0
        self._refresh_book_token()

    def _idx(self, idx_seed: int) -> int:
        return idx_seed % len(self.model)

    @rule(
        idx_seed=st.integers(0, 15),
        field=st.sampled_from(["text", "speaker", "instruct", "pause_after", "take"]),
        val_seed=st.integers(0, 15),
    )
    def edit_chunk(self, idx_seed, field, val_seed):
        i = self._idx(idx_seed)
        row = self.model[i]
        if field == "text":
            val = EDITOR_TEXTS[val_seed % len(EDITOR_TEXTS)]
        elif field == "speaker":
            val = EDITOR_SPEAKERS[val_seed % len(EDITOR_SPEAKERS)]
        elif field == "instruct":
            val = EDITOR_INSTRUCTS[val_seed % len(EDITOR_INSTRUCTS)]
        elif field == "pause_after":
            val = [None, 0, 250, 750][val_seed % 4]
        else:
            val = row["take"] + 1

        r = self.session.client.post(
            f"/api/chunks/{i}",
            params={"expected_book_token": self.book_token, "expected_uid": row["uid"]},
            json={field: val},
        )
        assert r.status_code == 200, f"edit_chunk({field}) failed: {r.status_code} {r.text}"
        changed = row[field] != val
        row[field] = val
        if changed:
            if field in ("text", "speaker", "instruct", "take"):
                row["status"] = "pending"
                row["audio_path"] = None
                row["error"] = None
                row["rendered_inputs"] = None
            self._invalidate_undos()

    @precondition(lambda self: len(self.model) < 8)
    @rule(idx_seed=st.integers(0, 15))
    def insert_after(self, idx_seed):
        i = self._idx(idx_seed)
        row = self.model[i]
        r = self.session.client.post(
            f"/api/chunks/{i}/insert",
            params={"expected_book_token": self.book_token, "expected_uid": row["uid"]},
            json={},
        )
        assert r.status_code == 200, f"insert_after failed: {r.status_code} {r.text}"
        actual = self.session.client.get("/api/chunks").json()
        new_uid = actual[i + 1]["uid"]
        assert new_uid and new_uid not in {m["uid"] for m in self.model}
        self.model.insert(i + 1, {
            "uid": new_uid,
            "speaker": row["speaker"],
            "text": "",
            "instruct": "",
            "status": "pending",
            "audio_path": None,
            "error": None,
            "take": 0,
            "pause_after": None,
            "rendered_inputs": None,
        })
        self._invalidate_undos()

    @precondition(lambda self: len(self.model) >= 2)
    @rule(idx_seed=st.integers(0, 15))
    def delete_line(self, idx_seed):
        i = self._idx(idx_seed)
        row = self.model[i]
        r = self.session.client.delete(
            f"/api/chunks/{i}",
            params={"expected_book_token": self.book_token, "expected_uid": row["uid"]},
        )
        assert r.status_code == 200, f"delete_line failed: {r.status_code} {r.text}"
        body = r.json()
        self.undo_stack.append({
            "pos": i,
            "row": self.model.pop(i),
            "resp_deleted": body["deleted"],
            "token": body["undo_token"],
        })

    @precondition(lambda self: len(self.model) == 1)
    @rule()
    def delete_last_refused(self):
        row = self.model[0]
        r = self.session.client.delete(
            "/api/chunks/0",
            params={"expected_book_token": self.book_token, "expected_uid": row["uid"]},
        )
        assert r.status_code == 400

    @precondition(lambda self: bool(self.undo_stack))
    @rule()
    def undo_delete(self):
        top = self.undo_stack.pop()
        r = self.session.client.post(
            "/api/chunks/restore",
            json={"chunk": top["resp_deleted"], "at_index": top["pos"], "undo_token": top["token"]},
        )
        assert r.status_code == 200, f"undo_delete failed: {r.status_code} {r.text}"
        self.model.insert(top["pos"], top["row"])

    @precondition(lambda self: len(self.undo_stack) >= 2)
    @rule()
    def undo_out_of_order_refused(self):
        older = self.undo_stack[0]
        r = self.session.client.post(
            "/api/chunks/restore",
            json={"chunk": older["resp_deleted"], "at_index": older["pos"], "undo_token": older["token"]},
        )
        assert r.status_code == 409

    @precondition(lambda self: bool(self.stale_undos))
    @rule()
    def undo_stale_refused(self):
        stale = self.stale_undos.pop()
        r = self.session.client.post(
            "/api/chunks/restore",
            json={"chunk": stale["resp_deleted"], "at_index": stale["pos"], "undo_token": stale["token"]},
        )
        assert r.status_code == 409

    @rule(idx_seed=st.integers(0, 15))
    def stale_uid_edit_refused(self, idx_seed):
        i = self._idx(idx_seed)
        r = self.session.client.post(
            f"/api/chunks/{i}",
            params={"expected_book_token": self.book_token, "expected_uid": "uid-does-not-exist"},
            json={"text": "Should not save."},
        )
        assert r.status_code == 409

    @precondition(lambda self: any(row["text"].strip() for row in self.model))
    @rule(idx_seed=st.integers(0, 15))
    def finish_render(self, idx_seed):
        candidates = [idx for idx, row in enumerate(self.model) if row["text"].strip()]
        i = candidates[idx_seed % len(candidates)]
        row = self.model[i]
        self.render_seq += 1
        rel = f"voicelines/rendered-{self.render_seq}.wav"
        write_tiny_wav(self.session.data_dir / rel)
        updated = self.session.manager._update_chunk_fields_by_uid(
            row["uid"], status="done", audio_path=rel, error=None, audio_revision=f"rev-{self.render_seq}",
        )
        assert updated is not None
        row["status"] = "done"
        row["audio_path"] = rel
        row["error"] = None
        row["rendered_inputs"] = (row["speaker"], row["text"], row["instruct"], row["take"])
        self._invalidate_undos()

    @invariant()
    def app_matches_model(self):
        if not self.model:
            return
        r = self.session.client.get("/api/chunks")
        assert r.status_code == 200
        actual = r.json()
        assert len(actual) == len(self.model)
        uids = [c.get("uid") for c in actual]
        assert len(set(uids)) == len(uids)
        for i, (app_row, exp) in enumerate(zip(actual, self.model, strict=True)):
            assert app_row.get("id") == i
            assert app_row.get("uid") == exp["uid"]
            assert app_row.get("speaker") == exp["speaker"]
            assert app_row.get("text") == exp["text"]
            assert app_row.get("instruct", "") == exp["instruct"]
            assert app_row.get("status") == exp["status"]
            assert app_row.get("audio_path") == exp["audio_path"]
            assert int(app_row.get("take") or 0) == exp["take"]
            assert app_row.get("pause_after") == exp["pause_after"]
            if app_row.get("status") == "done" or app_row.get("audio_path"):
                assert exp["rendered_inputs"] == (exp["speaker"], exp["text"], exp["instruct"], exp["take"])


class TestEditorStateMachine(EditorStateMachine.TestCase):
    """Stateful Editor machine exposed directly for CI and nightly discovery."""

    settings = stateful_settings(ci_examples=5, step_count=15)


class EditorStaleUndoTests(unittest.TestCase):
    """Fixed runs of the Editor machine. Each one brings the lines back to a state that an old undo knows (#4249)."""

    def start(self):
        state = EditorStateMachine()
        self.addCleanup(state.teardown)
        state.init_book(3, ["pending"] * 5)
        return state

    def check_stale(self, state, count):
        self.assertEqual(count, len(state.stale_undos))
        for _ in range(count):
            state.undo_stale_refused()
            state.app_matches_model()

    def test_an_undo_stays_expired_when_an_insert_is_deleted_again(self):
        state = self.start()
        state.delete_line(0)
        state.delete_line(0)
        state.insert_after(0)
        state.delete_line(1)
        state.undo_delete()
        self.check_stale(state, 2)

    def test_an_undo_stays_expired_when_an_edit_is_taken_back(self):
        for field, seeds in (("text", (3, 1)), ("instruct", (3, 1)), ("speaker", (3, 1)), ("pause_after", (2, 0))):
            with self.subTest(field):
                state = self.start()
                state.delete_line(0)
                for seed in seeds:
                    state.edit_chunk(0, field, seed)
                self.check_stale(state, 1)

    def test_an_undo_stays_expired_when_an_edit_takes_back_a_change_from_a_task(self):
        state = self.start()
        state.delete_line(0)
        self.assertIsNotNone(state.session.manager._update_chunk_fields_by_uid(state.model[0]["uid"], pause_after=250))
        state.model[0]["pause_after"] = 250
        state._invalidate_undos()
        state.app_matches_model()
        state.edit_chunk(0, "pause_after", 0)
        self.check_stale(state, 1)

    def test_an_undo_survives_an_edit_that_changes_nothing_or_is_refused(self):
        state = self.start()
        state.delete_line(0)
        state.edit_chunk(0, "text", 1)
        self.assertEqual([], state.stale_undos)
        state.stale_uid_edit_refused(0)
        state.undo_delete()
        state.app_matches_model()


# ── Machine 2: Characters and Voices ─────────────────────────────────────────

CV_SOURCE_TEXT = (
    "Clara Vance stood by the brass lantern while Miss Clara checked the tide. "
    "Arthur Pendleton spoke beside Old Arthur near the jetty. "
    "Mara Chen watched Captain Mara moor the ferry. "
    "Julian Thorne called to Dr. Thorne from the quay. "
    "Lady Vance and Squire Pendleton signed the harbor ledger."
)
CID_CLARA = "character_00000000000000000001"
CID_ARTHUR = "character_00000000000000000002"
CID_MARA = "character_00000000000000000003"
CID_JULIAN = "character_00000000000000000004"
CV_SPEAKERS = ["NARRATOR", "CLARA VANCE", "ARTHUR PENDLETON", "MARA CHEN", "JULIAN THORNE"]
CV_CUSTOM_VOICES = ["Ryan", "Serena", "Eric", "Vivian", "Dylan"]
CV_DESIGN_DESCS = ["warm steady alto", "crisp dry baritone", "bright youthful tenor"]
CV_RENAME_POOL = [
    ("CLARA HOLT", "Clara"),
    ("LADY VANCE", "Lady Vance"),
    ("ARTHUR REED", "Arthur"),
    ("SQUIRE PENDLETON", "Squire Pendleton"),
    ("MARA BELL", "Mara"),
    ("JULIAN SHAW", "Julian"),
]


def _quote_evidence(quote: str) -> list[dict]:
    pos = CV_SOURCE_TEXT.index(quote)
    return [{"source_quote": quote, "start_char": pos, "end_char": pos + len(quote)}]


def _voice_summary(card: dict | None) -> tuple:
    if not isinstance(card, dict):
        return ("none",)
    alias = card.get("alias_of") or card.get("alias") or None
    vtype = card.get("type") or "custom"
    if vtype == "design":
        return ("design", card.get("description") or "", alias)
    return ("custom", card.get("voice") or "Ryan", card.get("description") or "", alias)


def _seed_cv_book(data_dir: Path) -> None:
    source_path = data_dir / "uploads" / "harbor_book.txt"
    source_path.write_text(CV_SOURCE_TEXT, encoding="utf-8")
    write_json(data_dir / "state.json", {
        "active_book_id": "synthetic-cv-book",
        "book_generation": "gen-cv-1",
        "input_file_path": str(source_path),
    })
    script = [
        {"speaker": "NARRATOR", "text": "The harbor bell echoed over calm water.", "instruct": ""},
        {"speaker": "CLARA VANCE", "text": "We leave at first light.", "instruct": ""},
        {"speaker": "ARTHUR PENDLETON", "text": "The lantern oil is packed.", "instruct": ""},
        {"speaker": "MARA CHEN", "text": "Check the starboard line.", "instruct": ""},
        {"speaker": "JULIAN THORNE", "text": "All cargo is logged.", "instruct": ""},
    ]
    write_json(data_dir / "annotated_script.json", script)
    chunks = []
    for i, row in enumerate(script):
        rel = f"voicelines/cv-{i}.wav"
        write_tiny_wav(data_dir / rel)
        chunks.append({
            "id": i, "uid": f"cv-uid-{i}", "speaker": row["speaker"], "text": row["text"],
            "instruct": row["instruct"], "status": "done", "audio_path": rel, "error": None,
        })
    write_json(data_dir / "chunks.json", chunks)
    write_json(data_dir / "voice_config.json", {
        "NARRATOR": {"type": "custom", "voice": "Ryan", "description": "calm narrator"},
        "CLARA VANCE": {"type": "custom", "voice": "Serena", "description": "clear mezzo"},
        "ARTHUR PENDLETON": {"type": "custom", "voice": "Eric", "description": "deep baritone"},
        "MARA CHEN": {"type": "custom", "voice": "Vivian", "description": "steady voice"},
        "JULIAN THORNE": {"type": "custom", "voice": "Dylan", "description": "warm tenor"},
    })
    write_json(data_dir / "voice_library.json", {
        "shared": {},
        "casts": {
            "HarborCast": {
                "members": {
                    "clara vance": {
                        "name": "CLARA VANCE", "known_as": ["CLARA VANCE", "Miss Clara"],
                        "config": {"type": "custom", "voice": "Vivian", "description": "cast clara"},
                        "line_count": 10, "generic": False, "book_id": None, "assignments": {}, "saved_at": 1.0,
                    },
                    "arthur pendleton": {
                        "name": "ARTHUR PENDLETON", "known_as": ["ARTHUR PENDLETON", "Old Arthur"],
                        "config": {"type": "design", "description": "cast gravelly baritone"},
                        "line_count": 10, "generic": False, "book_id": None, "assignments": {}, "saved_at": 1.0,
                    },
                }
            }
        },
        "favorites": [],
    })
    write_json(data_dir / "character_aliases.json", {})


class CharactersVoicesMachine(RuleBasedStateMachine):
    """If this breaks, renaming characters, assigning voices, or applying a cast loses voices or breaks undo.

    Promise: app/routers/character_roster.py (`find_character_source`); app/routers/voices.py (`_apply_voice_save`, `_ensure_voice_snapshot`); app/routers/voice_library.py (`_get_kept_alias`).
    """

    def __init__(self):
        super().__init__()
        self.session: IsolatedAppSession | None = None
        self.roster_entries: list[dict] = []
        self.retired_ids: set[str] = set()
        self.roster_prev_snapshot = None
        self.roster_has_undo = False
        self.alias_registry: dict[str, str] = {}
        self.voices: dict[str, tuple] = {}
        self.book_token: str | None = None
        self.cast_members: dict[str, tuple] = {}

    def teardown(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def _get_voice_snapshot(self):
        r = self.session.client.get("/api/voice_config/snapshot")
        assert r.status_code == 200
        body = r.json()
        self.book_token = body["book_token"]
        return body

    def _get_roster_meta(self):
        r = self.session.client.get("/api/character_roster")
        assert r.status_code == 200
        return r.json()

    def _discard_roster_undo_if_needed(self):
        if not self.roster_has_undo:
            return
        u = self.session.client.get("/api/character_roster/undo").json()
        if u.get("available") and u.get("revision"):
            d = self.session.client.post("/api/character_roster/discard_undo", json={"expected_revision": u["revision"]})
            assert d.status_code == 200
        self.roster_has_undo = False
        self.roster_prev_snapshot = None

    def _apply_roster_proposal(self, entries, decisions):
        self._discard_roster_undo_if_needed()
        meta = self._get_roster_meta()
        req = {
            "context_revision": meta["context_revision"],
            "proposal": {
                "source_sha256": meta["source_sha256"],
                "entries": copy.deepcopy(entries),
                "decisions": copy.deepcopy(decisions),
            },
            "imported_roster": None,
            "import_id_mapping": None,
        }
        prev = self.session.client.post("/api/character_roster/preview", json=req)
        assert prev.status_code == 200
        pbody = prev.json()
        assert pbody["review"]["can_approve"]
        app = self.session.client.post("/api/character_roster/apply", json={**req, "expected_revision": pbody["revision"]})
        assert app.status_code == 200

    @initialize()
    def init_world(self):
        if self.session is not None:
            self.session.close()
        self.session = IsolatedAppSession(_seed_cv_book)
        initial_entries = [
            {"id": CID_CLARA, "canonical_name": "CLARA VANCE", "aliases": [], "evidence": _quote_evidence("Clara Vance")},
            {"id": CID_ARTHUR, "canonical_name": "ARTHUR PENDLETON", "aliases": [], "evidence": _quote_evidence("Arthur Pendleton")},
            {"id": CID_MARA, "canonical_name": "MARA CHEN", "aliases": [], "evidence": _quote_evidence("Mara Chen")},
            {"id": CID_JULIAN, "canonical_name": "JULIAN THORNE", "aliases": [], "evidence": _quote_evidence("Julian Thorne")},
        ]
        self._apply_roster_proposal(
            initial_entries,
            [{"action": "add", "from_ids": [], "to_ids": [e["id"]]} for e in initial_entries],
        )
        self.roster_entries = initial_entries
        self.retired_ids = set()
        self.roster_has_undo = True
        self._discard_roster_undo_if_needed()
        snap = self._get_voice_snapshot()
        self.voices = {s: _voice_summary(snap["config"].get(s)) for s in CV_SPEAKERS}
        self.alias_registry = {}
        self.cast_members = {
            "clara vance": ("custom", "Vivian", "cast clara", None),
            "arthur pendleton": ("design", "cast gravelly baritone", None),
        }

    def _all_roster_names_upper(self) -> set[str]:
        names = set()
        for e in self.roster_entries:
            names.add(e["canonical_name"].strip().upper())
            for a in e["aliases"]:
                names.add(a.strip().upper())
        return names

    @precondition(lambda self: len(self.roster_entries) >= 1)
    @rule(char_idx=st.integers(0, 10), rename_idx=st.integers(0, len(CV_RENAME_POOL) - 1))
    def roster_rename_and_rename_back(self, char_idx, rename_idx):
        idx = char_idx % len(self.roster_entries)
        temp_name, _ = CV_RENAME_POOL[rename_idx]
        if temp_name.upper() in self._all_roster_names_upper():
            return
        self._discard_roster_undo_if_needed()
        before_meta = self._get_roster_meta()
        orig_name = self.roster_entries[idx]["canonical_name"]
        cid = self.roster_entries[idx]["id"]

        step1 = copy.deepcopy(self.roster_entries)
        step1[idx]["canonical_name"] = temp_name
        self._apply_roster_proposal(step1, [{"action": "update", "from_ids": [cid], "to_ids": [cid]}])
        self.roster_has_undo = True

        step2 = copy.deepcopy(step1)
        step2[idx]["canonical_name"] = orig_name
        self._apply_roster_proposal(step2, [{"action": "update", "from_ids": [cid], "to_ids": [cid]}])
        self.roster_has_undo = True
        self._discard_roster_undo_if_needed()

        after_meta = self._get_roster_meta()
        assert after_meta["cast"] == before_meta["cast"]
        assert after_meta["roster"]["entries"] == before_meta["roster"]["entries"]

    @precondition(lambda self: len(self.roster_entries) >= 2)
    @rule(idx_a=st.integers(0, 10), idx_b=st.integers(0, 10))
    def roster_merge_two(self, idx_a, idx_b):
        n = len(self.roster_entries)
        a = idx_a % n
        b = idx_b % n
        if a == b:
            b = (a + 1) % n
        self.roster_prev_snapshot = (copy.deepcopy(self.roster_entries), set(self.retired_ids))
        updated = copy.deepcopy(self.roster_entries)
        keep, drop = updated[a], updated[b]
        existing_upper = {keep["canonical_name"].upper()} | {x.upper() for x in keep["aliases"]}
        for label in [drop["canonical_name"], *drop["aliases"]]:
            if label.upper() not in existing_upper:
                keep["aliases"].append(label)
                existing_upper.add(label.upper())
        seen_ev = {(ev["start_char"], ev["end_char"]) for ev in keep["evidence"]}
        for ev in drop["evidence"]:
            if (ev["start_char"], ev["end_char"]) not in seen_ev:
                keep["evidence"].append(ev)
                seen_ev.add((ev["start_char"], ev["end_char"]))
        updated.pop(b)
        self._apply_roster_proposal(updated, [{"action": "merge", "from_ids": [keep["id"], drop["id"]], "to_ids": [keep["id"]]}])
        self.roster_entries = updated
        self.retired_ids.add(drop["id"])
        self.roster_has_undo = True

    @precondition(lambda self: self.roster_has_undo and self.roster_prev_snapshot is not None)
    @rule()
    def roster_undo(self):
        u = self.session.client.get("/api/character_roster/undo").json()
        assert u["available"] and u["can_undo"]
        r = self.session.client.post("/api/character_roster/undo", json={"expected_revision": u["revision"]})
        assert r.status_code == 200
        self.roster_entries, self.retired_ids = self.roster_prev_snapshot
        self.roster_prev_snapshot = None
        self.roster_has_undo = False

    @rule(
        speaker=st.sampled_from(CV_SPEAKERS),
        kind=st.sampled_from(["custom", "design"]),
        val_seed=st.integers(0, 10),
    )
    def assign_voice(self, speaker, kind, val_seed):
        snap = self._get_voice_snapshot()
        if kind == "custom":
            voice_name = CV_CUSTOM_VOICES[val_seed % len(CV_CUSTOM_VOICES)]
            desc = f"assigned {voice_name.lower()}"
            payload = {"type": "custom", "voice": voice_name, "description": desc, "alias_of": None}
            new_summary = ("custom", voice_name, desc, None)
        else:
            desc = CV_DESIGN_DESCS[val_seed % len(CV_DESIGN_DESCS)]
            payload = {"type": "design", "description": desc, "alias_of": None}
            new_summary = ("design", desc, None)
        r = self.session.client.post(
            "/api/voice_config/save",
            json={"revision": snap["revision"], "book_token": snap["book_token"], "voices": {speaker: payload}},
        )
        assert r.status_code == 200
        self.voices[speaker] = new_summary

    @rule(
        speaker=st.sampled_from(CV_SPEAKERS[1:]),
        alias_target=st.sampled_from(CV_SPEAKERS),
        clear=st.booleans(),
    )
    def set_or_clear_voice_alias(self, speaker, alias_target, clear):
        snap = self._get_voice_snapshot()
        alias_val = None if clear else alias_target
        would_cycle = False
        if alias_val is not None:
            cur = alias_val
            seen = {speaker}
            while cur is not None:
                if cur in seen:
                    would_cycle = True
                    break
                seen.add(cur)
                summary = self.voices.get(cur)
                cur = summary[-1] if summary else None
        r = self.session.client.post(
            "/api/voice_config/save",
            json={"revision": snap["revision"], "book_token": snap["book_token"], "voices": {speaker: {"alias_of": alias_val}}},
        )
        if would_cycle:
            assert r.status_code == 400
            return
        assert r.status_code == 200
        old = self.voices[speaker]
        self.voices[speaker] = (*old[:-1], alias_val)

    @rule(speaker=st.sampled_from(["CLARA VANCE", "ARTHUR PENDLETON"]))
    def save_and_apply_cast(self, speaker):
        r = self.session.client.post(
            "/api/voice_library/save",
            json={"cast": "HarborCast", "characters": [speaker], "cast_specific": [speaker]},
        )
        assert r.status_code == 200
        cur = self.voices[speaker]
        self.cast_members[speaker.lower()] = (*cur[:-1], None)
        m = self.session.client.post("/api/voice_library/match", json={"name": "HarborCast"})
        assert m.status_code == 200
        a = self.session.client.post(
            "/api/voice_library/apply",
            json={"cast": "HarborCast", "mapping": {speaker: speaker.lower()}, "book_token": m.json()["book_token"]},
        )
        assert a.status_code == 200
        self.voices[speaker] = self.cast_members[speaker.lower()]

    @rule()
    def stale_voice_save_refused(self):
        r = self.session.client.post(
            "/api/voice_config/save",
            json={
                "revision": "0" * 64,
                "book_token": self.book_token,
                "voices": {"CLARA VANCE": {"type": "custom", "voice": "Dylan"}},
            },
        )
        assert r.status_code == 409

    @invariant()
    def app_matches_model(self):
        if not self.voices:
            return
        snap = self._get_voice_snapshot()
        cfg = snap["config"]
        voice_rows = {row["name"]: row for row in snap["voices"]}
        for sp in CV_SPEAKERS:
            assert sp in voice_rows
            assert sp in cfg
            assert _voice_summary(cfg[sp]) == self.voices[sp]
        meta = self._get_roster_meta()
        actual_by_id = {e["id"]: e for e in meta["roster"]["entries"]}
        assert len(actual_by_id) == len(self.roster_entries)
        for exp in self.roster_entries:
            assert actual_by_id[exp["id"]]["canonical_name"] == exp["canonical_name"]
            assert actual_by_id[exp["id"]]["aliases"] == exp["aliases"]
        assert set(meta["roster"]["retired_ids"]) == self.retired_ids


class TestCharactersVoicesStateMachine(CharactersVoicesMachine.TestCase):
    """Stateful Characters & Voices machine exposed directly for CI and nightly discovery."""

    settings = stateful_settings(ci_examples=4, step_count=12)


# ── Machine 3: Saved Books ───────────────────────────────────────────────────

BOOK_TEMPLATES = {
    "Harbor_Chronicle": {
        "script": [
            {"speaker": "NARRATOR", "text": "The harbor lantern burned blue in the fog.", "instruct": ""},
            {"speaker": "CLARA VANCE", "text": "Keep the tiller steady past the shoal.", "instruct": "firm"},
            {"speaker": "ARTHUR PENDLETON", "text": "The bell buoy is two lengths ahead.", "instruct": ""},
        ],
        "voices": {
            "NARRATOR": {"type": "custom", "voice": "Ryan", "description": "harbor narrator"},
            "CLARA VANCE": {"type": "custom", "voice": "Serena", "description": "harbor clara"},
            "ARTHUR PENDLETON": {"type": "custom", "voice": "Eric", "description": "harbor arthur"},
        },
    },
    "Mountain_Ledger": {
        "script": [
            {"speaker": "NARRATOR", "text": "Snow drifted across the stone viaduct.", "instruct": ""},
            {"speaker": "MARA CHEN", "text": "Check every lantern before nightfall.", "instruct": "calm"},
            {"speaker": "JULIAN THORNE", "text": "The pass closes at sundown.", "instruct": "urgent"},
        ],
        "voices": {
            "NARRATOR": {"type": "custom", "voice": "Dylan", "description": "mountain narrator"},
            "MARA CHEN": {"type": "design", "description": "crisp alpine alto"},
            "JULIAN THORNE": {"type": "custom", "voice": "Vivian", "description": "mountain julian"},
        },
    },
    "Silent_Atlas": {
        "script": [
            {"speaker": "NARRATOR", "text": "Dust settled over the brass astrolabe.", "instruct": ""},
            {"speaker": "ELENA MOSS", "text": "Count the meridian notches twice.", "instruct": ""},
        ],
        "voices": {},
    },
}
SAVE_NAMES = ["Harbor_Chronicle", "Mountain_Ledger", "Silent_Atlas", "Archive_Draft", "Backup_Copy"]


def _voice_summary_map(cfg: dict) -> dict[str, tuple]:
    out = {}
    for sp, card in (cfg or {}).items():
        if not isinstance(card, dict):
            continue
        vtype = card.get("type") or "custom"
        if vtype == "design":
            out[sp] = ("design", card.get("description") or "")
        else:
            out[sp] = ("custom", card.get("voice") or "Ryan", card.get("description") or "")
    return out


def _seed_saved_books(data_dir: Path) -> None:
    scripts_dir = data_dir / "scripts"
    scripts_dir.mkdir(exist_ok=True)
    for name, tpl in BOOK_TEMPLATES.items():
        write_json(scripts_dir / f"{name}.json", tpl["script"])
        write_json(scripts_dir / f"{name}.meta.json", {"book_id": f"book-{name.lower()}"})
        if tpl["voices"]:
            write_json(scripts_dir / f"{name}.voice_config.json", tpl["voices"])
    start = BOOK_TEMPLATES["Harbor_Chronicle"]
    write_json(data_dir / "state.json", {"active_book_id": "book-initial-active", "book_generation": "gen-sb-1"})
    write_json(data_dir / "annotated_script.json", start["script"])
    write_json(data_dir / "voice_config.json", start["voices"])
    write_json(data_dir / "chunks.json", [
        {
            "id": i, "uid": f"sb-init-{i}", "speaker": row["speaker"], "text": row["text"],
            "instruct": row["instruct"], "status": "pending", "audio_path": None, "error": None,
        }
        for i, row in enumerate(start["script"])
    ])


class SavedBooksMachine(RuleBasedStateMachine):
    """If this breaks, saving, loading, or deleting books mixes lines or voices from Book B into Book A.

    Promise: app/routers/scripts_library.py (`_load_script_sync`, `_delete_script_sync`); app/book_state_transaction.py (`ensure_book_state`, `apply_book_state_locked`).
    """

    def __init__(self):
        super().__init__()
        self.session: IsolatedAppSession | None = None
        self.saved: dict[str, dict] = {}
        self.active_script: list[dict] = []
        self.active_voices: dict[str, tuple] = {}
        self.loaded_name: str | None = None
        self.deleted_names: list[str] = []
        self.old_book_tokens: list[str] = []

    def teardown(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def _get_workspace(self):
        r = self.session.client.get("/api/workspace")
        assert r.status_code == 200
        return r.json()

    @initialize()
    def init_books(self):
        if self.session is not None:
            self.session.close()
        self.session = IsolatedAppSession(_seed_saved_books)
        self.saved = {
            name: {"script": copy.deepcopy(tpl["script"]), "voices": _voice_summary_map(tpl["voices"])}
            for name, tpl in BOOK_TEMPLATES.items()
        }
        start = BOOK_TEMPLATES["Harbor_Chronicle"]
        self.active_script = copy.deepcopy(start["script"])
        self.active_voices = _voice_summary_map(start["voices"])
        self.loaded_name = None
        self.deleted_names = []
        self.old_book_tokens = []

    @rule(name=st.sampled_from(SAVE_NAMES))
    def save_current_book(self, name):
        ws = self._get_workspace()
        r = self.session.client.post("/api/scripts/save", json={"name": name, "expected_book_token": ws.get("book_token")})
        assert r.status_code == 200
        self.saved[name] = {"script": copy.deepcopy(self.active_script), "voices": copy.deepcopy(self.active_voices)}
        if name in self.deleted_names:
            self.deleted_names.remove(name)

    @precondition(lambda self: bool(self.saved))
    @rule(idx=st.integers(0, 20))
    def load_saved_book(self, idx):
        names = sorted(self.saved.keys())
        name = names[idx % len(names)]
        ws_before = self._get_workspace()
        if ws_before.get("book_token"):
            self.old_book_tokens.append(ws_before["book_token"])
            self.old_book_tokens = self.old_book_tokens[-6:]
        r = self.session.client.post("/api/scripts/load", json={"name": name})
        assert r.status_code == 200
        target = self.saved[name]
        self.active_script = copy.deepcopy(target["script"])
        self.active_voices = copy.deepcopy(target["voices"])
        self.loaded_name = name

    @precondition(lambda self: bool(self.active_script))
    @rule(sp_idx=st.integers(0, 10), voice=st.sampled_from(CV_CUSTOM_VOICES))
    def edit_active_voice(self, sp_idx, voice):
        speakers = sorted({row["speaker"] for row in self.active_script})
        sp = speakers[sp_idx % len(speakers)]
        snap = self.session.client.get("/api/voice_config/snapshot").json()
        desc = f"edited {voice.lower()}"
        r = self.session.client.post(
            "/api/voice_config/save",
            json={
                "revision": snap["revision"],
                "book_token": snap["book_token"],
                "voices": {sp: {"type": "custom", "voice": voice, "description": desc}},
            },
        )
        assert r.status_code == 200
        self.active_voices[sp] = ("custom", voice, desc)

    @precondition(lambda self: bool(self.saved))
    @rule(idx=st.integers(0, 20))
    def delete_saved_book(self, idx):
        names = sorted(self.saved.keys())
        name = names[idx % len(names)]
        r = self.session.client.delete(f"/api/scripts/{name}")
        if name == self.loaded_name:
            assert r.status_code == 409
            return
        assert r.status_code == 200
        del self.saved[name]
        if name not in self.deleted_names:
            self.deleted_names.append(name)

    @precondition(lambda self: bool(self.deleted_names))
    @rule(idx=st.integers(0, 10))
    def load_deleted_book_refused(self, idx):
        name = self.deleted_names[idx % len(self.deleted_names)]
        r = self.session.client.post("/api/scripts/load", json={"name": name})
        assert r.status_code == 404

    @precondition(lambda self: bool(self.old_book_tokens))
    @rule()
    def save_stale_token_refused(self):
        current_token = self._get_workspace().get("book_token")
        stale = next((t for t in reversed(self.old_book_tokens) if t != current_token), None)
        if stale is None:
            return
        r = self.session.client.post("/api/scripts/save", json={"name": "Archive_Draft", "expected_book_token": stale})
        assert r.status_code == 409

    @invariant()
    def app_matches_model(self):
        if not self.active_script:
            return
        body = self.session.client.get("/api/scripts").json()
        listed = body if isinstance(body, list) else body.get("scripts", [])
        listed_names = {item["name"] if isinstance(item, dict) else item for item in listed}
        assert listed_names == set(self.saved.keys())

        app_script = self.session.client.get("/api/annotated_script").json()
        assert len(app_script) == len(self.active_script)
        for got, exp in zip(app_script, self.active_script, strict=True):
            assert got.get("speaker") == exp["speaker"] and got.get("text") == exp["text"]

        app_chunks = self.session.client.get("/api/chunks").json()
        assert len(app_chunks) == len(self.active_script)
        for got, exp in zip(app_chunks, self.active_script, strict=True):
            assert got.get("speaker") == exp["speaker"] and got.get("text") == exp["text"]

        app_voices = _voice_summary_map(self.session.client.get("/api/voice_config/snapshot").json().get("config") or {})
        assert app_voices == self.active_voices


class TestSavedBooksStateMachine(SavedBooksMachine.TestCase):
    """Stateful Saved Books machine exposed directly for CI and nightly discovery."""

    settings = stateful_settings(ci_examples=5, step_count=15)


class EditorMachineWalkTests(unittest.TestCase):
    def test_edit_finished_lines_and_undo_twice_at_the_end(self):
        """If this breaks, an edited line keeps its old recording, stale/out-of-order Undo succeeds, or Undo restores a deleted line in the wrong place.

        The few examples of CI can miss these steps, so this walk always takes them.
        """
        machine = EditorStateMachine()
        try:
            machine.init_book(count=5, statuses=["done"] * 5)
            for i, field in enumerate(("text", "speaker", "instruct", "pause_after", "take")):
                machine.edit_chunk(idx_seed=i, field=field, val_seed=i + 1)
                machine.app_matches_model()
            machine.stale_uid_edit_refused(idx_seed=0)
            for _ in range(2):
                machine.delete_line(idx_seed=len(machine.model) - 1)
                machine.app_matches_model()
            machine.undo_out_of_order_refused()
            for _ in range(2):
                machine.undo_delete()
                machine.app_matches_model()
            machine.delete_line(idx_seed=0)
            machine.insert_after(idx_seed=0)
            machine.undo_stale_refused()
            machine.finish_render(idx_seed=0)
            machine.app_matches_model()
        finally:
            machine.teardown()

    def test_undo_after_a_voice_change_renders_the_line_again(self):
        """If this breaks, Undo brings back a recording in the character's old voice.

        Promise: app/project.py (`restore_chunk`).
        """
        machine = EditorStateMachine()
        try:
            machine.init_book(count=3, statuses=["done"] * 5)
            for new_voice in (False, True):
                machine.delete_line(idx_seed=1)
                if new_voice:
                    client = machine.session.client
                    snap = client.get("/api/voice_config/snapshot").json()
                    r = client.post("/api/voice_config/save", json={
                        "revision": snap["revision"], "book_token": snap["book_token"],
                        "voices": {"CLARA VANCE": {"type": "custom", "voice": "Vivian"}}})
                    self.assertEqual(200, r.status_code, r.text)
                    machine.undo_stack[-1]["row"].update(status="pending", audio_path=None, error=None)
                machine.undo_delete()
                machine.app_matches_model()
        finally:
            machine.teardown()

    def test_the_last_line_stays(self):
        """If this breaks, Delete empties the whole book."""
        machine = EditorStateMachine()
        try:
            machine.init_book(count=1, statuses=["done"])
            machine.delete_last_refused()
            machine.app_matches_model()
        finally:
            machine.teardown()


class CharactersVoicesMachineWalkTests(unittest.TestCase):
    def test_save_a_cast_apply_it_and_undo_a_merge(self):
        """If this breaks, a cast gives a character the wrong voice, voice aliases allow loops, or Undo fails to restore a merged character.

        The few examples of CI can miss these steps, so this walk always takes them.
        """
        machine = CharactersVoicesMachine()
        try:
            machine.init_world()
            machine.assign_voice(speaker="CLARA VANCE", kind="design", val_seed=1)
            machine.save_and_apply_cast(speaker="CLARA VANCE")
            machine.app_matches_model()
            machine.save_and_apply_cast(speaker="ARTHUR PENDLETON")
            machine.app_matches_model()
            machine.set_or_clear_voice_alias(speaker="MARA CHEN", alias_target="JULIAN THORNE", clear=False)
            machine.set_or_clear_voice_alias(speaker="JULIAN THORNE", alias_target="MARA CHEN", clear=False)
            machine.set_or_clear_voice_alias(speaker="MARA CHEN", alias_target="JULIAN THORNE", clear=True)
            machine.stale_voice_save_refused()
            machine.roster_rename_and_rename_back(char_idx=0, rename_idx=0)
            machine.roster_merge_two(idx_a=0, idx_b=1)
            machine.app_matches_model()
            machine.roster_undo()
            machine.app_matches_model()
        finally:
            machine.teardown()


class SavedBooksMachineWalkTests(unittest.TestCase):
    def test_save_load_stale_token_and_delete_loaded_book_refusals(self):
        """If this breaks, saving over a switched book with an old token succeeds, deleting the loaded book succeeds, or loading a book mixes voices.

        The few examples of CI can miss these steps, so this walk always takes them.
        """
        machine = SavedBooksMachine()
        try:
            machine.init_books()
            machine.save_current_book(name="Archive_Draft")
            machine.app_matches_model()
            machine.edit_active_voice(sp_idx=0, voice="Dylan")
            machine.load_saved_book(idx=2)
            machine.app_matches_model()
            machine.save_stale_token_refused()
            loaded_idx = sorted(machine.saved.keys()).index(machine.loaded_name)
            machine.delete_saved_book(idx=loaded_idx)
            unloaded_idx = next(i for i, n in enumerate(sorted(machine.saved.keys())) if n != machine.loaded_name)
            machine.delete_saved_book(idx=unloaded_idx)
            machine.load_deleted_book_refused(idx=0)
            machine.app_matches_model()
        finally:
            machine.teardown()


class EditorUndoPathErrorTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        """The @given regression rule in this module stays on the shared CI profile."""
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(1, len(configured), sorted(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(clip_name=st.sampled_from(["clara_voice.wav", "arthur_ref.wav", "mara_clip.wav"]))
    @example("clara_voice.wav")
    def test_editor_undo_deleted_failed_line_with_path_error_issue_3940(self, clip_name):
        """If this breaks, deleting a failed line whose error names a file path loses the line from Undo (#3940).

        Promise: app/routers/editor.py (`apply_chunk_restore`).
        """
        rows = [
            {
                "uid": "uid-err-0",
                "speaker": "CLARA VANCE",
                "text": "Harbor lantern flickered at dusk.",
                "instruct": "",
                "status": "error",
                "audio_path": None,
                "error": f"Reference clip /srv/synth/{clip_name} is gone.",
                "take": 0,
                "pause_after": None,
            },
            {
                "uid": "uid-ok-1",
                "speaker": "NARRATOR",
                "text": "Cold rain tapped the brass rail.",
                "instruct": "",
                "status": "pending",
                "audio_path": None,
                "error": None,
                "take": 0,
                "pause_after": None,
            },
        ]
        session = IsolatedAppSession(lambda d: _seed_editor_book(d, rows))
        try:
            token = session.client.get("/api/chunks/status").json()["book_token"]
            deleted = session.client.delete(
                "/api/chunks/0",
                params={"expected_book_token": token, "expected_uid": "uid-err-0"},
            )
            self.assertEqual(200, deleted.status_code, deleted.text)
            body = deleted.json()
            restored = session.client.post(
                "/api/chunks/restore",
                json={"chunk": body["deleted"], "at_index": 0, "undo_token": body["undo_token"]},
            )
            self.assertEqual(200, restored.status_code, restored.text)
        finally:
            session.close()


class IsolatedAppSessionTests(unittest.TestCase):
    """The harness itself: CI loads every test module, with many experiment modules, before a shard starts."""

    def test_a_later_module_with_its_own_data_path_is_isolated_and_restored(self):
        import core
        app_dir = Path(os.path.abspath(core.__file__)).parent
        real = os.path.join(core.DATA_DIR, "ab_test_runtime", "ledger.json")
        module = types.ModuleType("rules_later_module")
        module.__file__ = str(app_dir / "rules_later_module.py")
        module.LEDGER = real
        module.PROGRAM_FILE = str(app_dir / "static" / "index.html")
        module.NEIGHBOUR = neighbour = os.path.join(core.DATA_DIR + "-old", "ledger.json")
        with patch.dict(sys.modules, {module.__name__: module}):
            session = IsolatedAppSession()
            try:
                self.assertEqual(str(session.data_dir / "ab_test_runtime" / "ledger.json"), module.LEDGER)
                self.assertEqual(str(app_dir / "static" / "index.html"), module.PROGRAM_FILE)
                self.assertEqual(neighbour, module.NEIGHBOUR)
            finally:
                session.close()
        self.assertEqual(real, module.LEDGER)

    def test_settings_and_uploads_beside_the_program_are_isolated(self):
        """If this breaks, a rule reads the owner's own settings, and is red or green with them.

        If the data folder is the checkout, as in CI, config.json and uploads are in app/.
        """
        import core
        app_dir = os.path.dirname(os.path.abspath(core.__file__))
        inside = os.path.join(app_dir, "my_books")
        for data, storage in ((os.path.dirname(app_dir), app_dir), (inside, inside)):
            real = {"DATA_DIR": data, "CHUNKS_PATH": os.path.join(data, "chunks.json"),
                    "CONFIG_PATH": os.path.join(storage, "config.json"), "UPLOADS_DIR": os.path.join(storage, "uploads")}
            with patch.multiple(core, **real):
                session = IsolatedAppSession()
                try:
                    private = [str(session.data_dir / name) for name in ("chunks.json", "config.json", "uploads")]
                    self.assertEqual(private, [core.CHUNKS_PATH, core.CONFIG_PATH, core.UPLOADS_DIR])
                    self.assertEqual(os.path.join(app_dir, "static"), core.STATIC_DIR)
                finally:
                    session.close()
                self.assertEqual(real, {name: getattr(core, name) for name in real})

    def test_only_a_write_of_this_process_to_a_real_path_is_reported(self):
        """A second test run or the running app may use the same checkout, and must not turn a rule red."""
        import book_state_transaction as bst
        import core

        def save_book():  # most of its paths are relative to a handle of the folder
            with bst.ensure_book_state(folder):
                bst.apply_book_state_locked(folder, {"chunks.json": b"[]"}, [])

        with tempfile.TemporaryDirectory() as folder, patch.object(core, "DATA_DIR", folder), \
                patch.object(core, "SCRIPTS_DIR", os.path.join(folder, "scripts")):
            os.mkdir(core.SCRIPTS_DIR)
            book = Path(core.SCRIPTS_DIR, "book.json")
            for change, reported in (
                (lambda: subprocess.run([sys.executable, "-c", f"open({str(book)!r}, 'w').write('x')"], check=True), False),
                (book.read_bytes, False),
                (lambda: os.makedirs(book.parent, exist_ok=True), False),
                (Path(folder, "__pycache__").mkdir, False),
                (lambda: (book.parent / "gone.json").unlink(missing_ok=True), False),
                (lambda: book.write_text("y", encoding="utf-8"), True),
                (lambda: os.replace(book, book.with_suffix(".bak")), True),
                (lambda: (book.parent / "new").mkdir(), True),
                (book.with_suffix(".bak").unlink, True),
                (save_book, True),
            ):
                session = IsolatedAppSession()
                change()
                if reported:
                    with self.assertRaisesRegex(AssertionError, "wrote outside its temp folder"):
                        session.close()
                else:
                    session.close()

    def test_a_temporary_folder_inside_the_data_folder_is_not_real_data(self):
        """If this breaks, a run with TMPDIR in the checkout is red: Hypothesis writes its cache there."""
        import core
        with tempfile.TemporaryDirectory() as folder, patch.object(core, "DATA_DIR", folder):
            real = os.path.join(folder, "book.json")

            def get_book(path=real):
                return path

            modules = {}
            for name in ("rules_first_module", "rules_second_module"):  # both see the same function
                modules[name] = types.ModuleType(name)
                modules[name].__file__ = os.path.join(os.path.dirname(os.path.abspath(core.__file__)), name + ".py")
                modules[name].get_book = get_book
            temp_dir = os.path.join(folder, "tmp")
            os.mkdir(temp_dir)
            with patch.object(tempfile, "tempdir", temp_dir), patch.dict(sys.modules, modules):
                session = IsolatedAppSession()
                moved = get_book()
                Path(temp_dir, "cache").write_text("x", encoding="utf-8")
                session.close()
                self.assertEqual(str(session.data_dir / "book.json"), moved)
                session = IsolatedAppSession()
                Path(folder, "chunks.json").write_text("[]", encoding="utf-8")
                with self.assertRaisesRegex(AssertionError, "wrote outside its temp folder"):
                    session.close()

    def test_a_failed_setup_gives_the_real_paths_back(self):
        import core
        before = core.DATA_DIR, core.project_manager, logging.root.manager.disable, os.environ.get("ALEXANDRIA_DATA_DIR")
        with patch.object(core.project_manager.__class__, "__init__", side_effect=RuntimeError("broken setup")):
            with self.assertRaisesRegex(RuntimeError, "broken setup"):
                IsolatedAppSession()
        with patch("fastapi.testclient.TestClient", side_effect=RuntimeError("broken client")):
            with self.assertRaisesRegex(RuntimeError, "broken client"):
                IsolatedAppSession()
        self.assertEqual(before, (core.DATA_DIR, core.project_manager, logging.root.manager.disable,
                                  os.environ.get("ALEXANDRIA_DATA_DIR")))


if __name__ == "__main__":
    unittest.main()

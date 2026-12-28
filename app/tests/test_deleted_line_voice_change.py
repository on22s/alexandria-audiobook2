"""Deleting the line where a voice change starts moves the change to the next line (#3921).

A change used to fall back to the line number from the day it was saved, so earlier
inserts and deletes gave other lines the wrong voice. All text and voices are synthetic.
"""
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import project
from project import ProjectManager
from routers import editor
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from tests import test_voice_followups_733 as v733
from tests.refactor_patch_helpers import get_editor_family, patch_family
from timeline_anchors import (TIMELINE_KEYS, ambiguous_uids, get_voices_with_line, get_voices_without_line,
                              resolve_timeline_anchors)
from tts import get_chunk_voice_inputs

OLD = {"type": "custom", "voice": "Serena", "seed": 2}


def get_card(*starts, key="version_timeline", values=None):
    """A voice with a change at each start. A start is a line number, or (line number, uid)."""
    points = []
    for number, start in enumerate(starts):
        index, uid = start if isinstance(start, tuple) else (start, f"u{start}")
        value = values[number] if values else ("old" if key == "version_timeline" else f"style {number}")
        field = "version_id" if key == "version_timeline" else "character_style"
        points.append({"from_index": index, **({"from_uid": uid} if uid else {}), field: value})
    return {"type": "custom", "voice": "Ryan", "seed": 1, "character_style": "",
            "versions": {"old": OLD, "older": {**OLD, "voice": "Aiden"}}, key: points}


def get_rows(count, speakers="A"):
    return [{"id": index, "uid": f"u{index}", "speaker": speakers[index % len(speakers)], "text": f"Line {index}.",
             "instruct": "", "status": "done", "audio_path": f"voicelines/{index}.wav"} for index in range(count)]


def save_book(root, voices, count=9, speakers="A"):
    manager = ProjectManager(str(root))
    Path(manager.voice_config_path).write_text(json.dumps(voices))
    manager.save_chunks(get_rows(count, speakers))
    return manager


def get_voices(manager):
    return json.loads(Path(manager.voice_config_path).read_bytes())


def get_heard(voices, rows):
    """-> {uid: what every character of the book sounds like at that line}."""
    resolved = resolve_timeline_anchors(voices, rows)
    return {row["uid"]: [get_chunk_voice_inputs(resolved, {**row, "speaker": name}, index) for name in sorted(voices)]
            for index, row in enumerate(rows)}


def get_state(manager):
    rows = manager.load_chunks()
    return get_heard(get_voices(manager), rows), {row["uid"]: (row["status"], row["audio_path"]) for row in rows}


def get_position(manager, uid):
    return [row["uid"] for row in manager.load_chunks()].index(uid)


class DeletedLineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def assert_others_keep_voice_and_audio(self, manager, before):
        for was, now in zip(before, get_state(manager), strict=True):
            self.assertEqual({uid: was[uid] for uid in now if uid in was}, now)

    def test_the_change_starts_at_the_next_line_after_any_earlier_edit(self):
        for key in TIMELINE_KEYS:
            for inserted, removed in ((0, 0), (1, 0), (3, 0), (0, 2), (1, 1), (0, 4)):
                with self.subTest(key=key, inserted=inserted, removed=removed):
                    manager = save_book(self.root, {"A": get_card(4, key=key)})
                    for _ in range(inserted):
                        manager.insert_chunk(0)
                    for _ in range(removed):
                        manager.delete_chunk(0)
                    index = get_position(manager, "u4")
                    before = get_state(manager)
                    manager.delete_chunk(index)
                    self.assert_others_keep_voice_and_audio(manager, before)
                    point, = get_voices(manager)["A"][key]
                    self.assertEqual((index, "u5"), (point["from_index"], point["from_uid"]))
                    # The change stays with its new line.
                    before = get_state(manager)
                    manager.insert_chunk(0)
                    self.assert_others_keep_voice_and_audio(
                        manager, [{**now, **was} for was, now in zip(before, get_state(manager), strict=True)])
                    self.assertEqual([OLD["voice"] if key == "version_timeline" else "Ryan"],
                                     [get_state(manager)[0]["u5"][0]["A"]["voice"]])

    def test_a_change_on_another_characters_line_moves_too(self):
        manager = save_book(self.root, {"A": get_card(4), "B": get_card(4, 7, key="style_timeline")}, speakers="AB")
        manager.insert_chunk(1)
        before = get_state(manager)
        manager.delete_chunk(5)
        self.assert_others_keep_voice_and_audio(manager, before)
        self.assertEqual([["u5"], ["u5", "u7"]],
                         [[point["from_uid"] for point in points] for points in
                          (get_voices(manager)["A"]["version_timeline"], get_voices(manager)["B"]["style_timeline"])])

    def test_the_change_of_the_next_line_wins_in_any_saved_order(self):
        for starts, values in (((4, 5), ["old", None]), ((5, 4), [None, "old"]), ((5, 4, 4), ["older", None, "old"])):
            with self.subTest(starts=starts):
                manager = save_book(self.root, {"A": get_card(*starts, values=values)})
                manager.insert_chunk(0)
                voices, before = get_voices(manager), get_state(manager)
                deleted, _rows = manager.delete_chunk(5)
                self.assert_others_keep_voice_and_audio(manager, before)
                self.assertEqual(["u5"], [point["from_uid"] for point in get_voices(manager)["A"]["version_timeline"]])
                manager.restore_chunk(5, deleted)
                self.assertEqual((voices, before), (get_voices(manager), get_state(manager)))

    def test_a_change_of_the_last_line_never_reaches_another_line(self):
        manager = save_book(self.root, {"A": get_card(8)})
        voices, start = get_voices(manager), get_state(manager)
        deleted, _rows = manager.delete_chunk(8)
        self.assertEqual([], get_voices(manager)["A"]["version_timeline"])
        manager.restore_chunk(8, deleted)
        self.assertEqual((voices, start), (get_voices(manager), get_state(manager)))
        manager.delete_chunk(8)
        manager.insert_chunk(0)
        heard, audio = get_state(manager)
        self.assertEqual({"Ryan"}, {voice["A"]["voice"] for voice, in heard.values()})
        self.assertEqual(8, sum(status == "done" for status, _path in audio.values()))

    def test_undo_brings_back_the_voices_and_the_audio(self):
        for order in ((3, 3, 3), (5, 4, 3), (3, 4, 3)):
            with self.subTest(order=order):
                manager = save_book(self.root, {"A": get_card(2, 3, 4, values=["old", "older", None])})
                manager.insert_chunk(0)
                states, undo = [], []
                for index in order:
                    states.append((get_voices(manager), get_state(manager), manager.load_chunks()))
                    undo.append((index, manager.delete_chunk(index)[0]))
                while undo:
                    manager.restore_chunk(*undo.pop())
                    self.assertEqual(states.pop(), (get_voices(manager), get_state(manager), manager.load_chunks()))

    def test_a_line_without_a_change_leaves_the_voice_file_alone(self):
        manager = save_book(self.root, {"A": get_card(4)})
        path = Path(manager.voice_config_path)
        path.write_text(json.dumps(get_voices(manager), indent=7))
        original = path.read_bytes()
        manager.restore_chunk(1, manager.delete_chunk(1)[0])
        self.assertEqual(original, path.read_bytes())
        path.unlink()
        manager.restore_chunk(1, manager.delete_chunk(1)[0])
        self.assertFalse(path.exists())
        row = manager.load_chunks()[1]
        deleted, _rows = manager.delete_chunk(1)
        self.assertEqual({**row, "_deleted_voice_inputs": deleted["_deleted_voice_inputs"]}, deleted)

    def test_a_restored_row_without_saved_points_changes_no_voice(self):
        manager = save_book(self.root, {"A": get_card(4)})
        voices, before = get_voices(manager), get_state(manager)
        rows = manager.restore_chunk(2, {**get_rows(1)[0], "uid": "copy"})
        self.assertEqual(("copy", "pending"), (rows[2]["uid"], rows[2]["status"]))
        self.assertEqual(voices, get_voices(manager))
        self.assertEqual(before[1], {uid: state for uid, state in get_state(manager)[1].items() if uid != "copy"})

    def test_a_line_restored_somewhere_else_resets_the_lines_that_change_voice(self):
        # The Editor refuses this Undo, so only a direct caller can move the change past other lines.
        manager = save_book(self.root, {"A": get_card(4)})
        deleted, _rows = manager.delete_chunk(4)
        rows = manager.restore_chunk(1, deleted)
        self.assertEqual(["u0", "u4", "u1", "u2", "u3", "u5", "u6", "u7", "u8"], [row["uid"] for row in rows])
        self.assertEqual(["u1", "u2", "u3"], [row["uid"] for row in rows if row["status"] == "pending"])

    def test_the_saved_rows_need_no_second_identity_check(self):
        manager = save_book(self.root, {"A": get_card(4)})
        for index in (1, 4):
            with self.subTest(index=index):
                deleted, _rows = manager.delete_chunk(index)
                self.assertTrue(manager._uids_backfilled)
                manager.restore_chunk(index, deleted)
                self.assertTrue(manager._uids_backfilled)

    def test_a_failed_save_changes_neither_file(self):
        manager = save_book(self.root, {"A": get_card(4)})
        paths = [Path(manager.chunks_path), Path(manager.voice_config_path)]
        replace = os.replace

        def edit_with_failure(edit, failing):
            before = [json.loads(path.read_bytes()) for path in paths]
            failures = []

            def fail_once(source, target):
                if Path(target) == failing and not failures:
                    failures.append(target)
                    raise OSError("synthetic rename failure")
                replace(source, target)

            with patch("os.replace", side_effect=fail_once), self.assertRaisesRegex(OSError, "synthetic"):
                edit()
            self.assertEqual(before, [json.loads(path.read_bytes()) for path in paths])

        for failing in paths:
            edit_with_failure(lambda: manager.delete_chunk(4), failing)
        deleted, _rows = manager.delete_chunk(4)
        for failing in paths:
            edit_with_failure(lambda: manager.restore_chunk(4, deleted), failing)
        manager.restore_chunk(4, deleted)
        self.assertEqual("u4", get_voices(manager)["A"]["version_timeline"][0]["from_uid"])

    def test_rows_that_cannot_be_saved_never_touch_the_voice_file(self):
        manager = save_book(self.root, {"A": get_card(4)})
        original = Path(manager.voice_config_path).read_bytes()
        with patch.object(manager, "_save_chunks_locked", side_effect=OSError("synthetic full disk")), \
                self.assertRaisesRegex(OSError, "synthetic"):
            manager.delete_chunk(4)
        self.assertEqual(original, Path(manager.voice_config_path).read_bytes())

    def test_failed_voice_write_does_not_rewrite_and_journal_compaction_writes_once(self):
        manager = save_book(self.root, {"A": get_card(4)})
        original = Path(manager.voice_config_path).read_bytes()
        orig_write = project.atomic_json_write
        attempts = []

        def fail_voice(data, path, *args, **kwargs):
            if Path(path) == Path(manager.voice_config_path):
                attempts.append(1)
                raise OSError("synthetic voice write failure")
            return orig_write(data, path, *args, **kwargs)

        with patch.object(project, "atomic_json_write", side_effect=fail_voice), \
                self.assertRaisesRegex(OSError, "synthetic voice write failure"):
            manager.delete_chunk(4)
        self.assertEqual(1, len(attempts))
        self.assertEqual(original, Path(manager.voice_config_path).read_bytes())

        # With an active ChunkStatusJournal, save_compacted invokes before_replace twice;
        # voice_config.json should still be written only once.
        journal = manager._get_status_journal_locked()
        journal.apply_update("u0", {"status": "done"})
        voice_writes = []

        def count_voice(data, path, *args, **kwargs):
            if Path(path) == Path(manager.voice_config_path):
                voice_writes.append(data)
            return orig_write(data, path, *args, **kwargs)

        with patch.object(project, "atomic_json_write", side_effect=count_voice):
            deleted, _rows = manager.delete_chunk(4)
        self.assertEqual(1, len(voice_writes))
        self.assertEqual("u5", get_voices(manager)["A"]["version_timeline"][0]["from_uid"])
        manager.restore_chunk(4, deleted)
        self.assertEqual("u4", get_voices(manager)["A"]["version_timeline"][0]["from_uid"])

    def test_no_other_program_saves_voices_between_the_read_and_the_write(self):
        manager = save_book(self.root, {"A": get_card(4)})
        read, busy = manager.get_voice_config_for_update, []

        def read_while_another_program_waits():
            try:
                with project.file_lock(manager.voice_config_path, timeout=0):
                    busy.append(False)
            except TimeoutError:
                busy.append(True)
            return read()

        with patch.object(manager, "get_voice_config_for_update", side_effect=read_while_another_program_waits):
            deleted, _rows = manager.delete_chunk(4)
            manager.restore_chunk(4, deleted)
        self.assertEqual([True, True], busy)

    def test_the_editor_routes_move_the_change_and_undo_moves_it_back(self):
        with ExitStack() as stack:
            root, manager, client, path, _config, rows = v733.VoiceTimelineAudioTests.fixture(
                self, str(self.root), stack)
            client.app.include_router(editor.router)
            for name, value in (("SCRIPT_PATH", manager.script_path), ("project_manager", manager)):
                stack.enter_context(patch_family(get_editor_family(), name, value))
            stack.enter_context(patch_family(get_editor_family(), "check_global_gpu_lock"))
            stack.enter_context(patch.object(editor, "_deleted_chunk_receipts", {}))
            # A browser cannot repeat this number, so the page never gets the saved points.
            card = {**get_card(2, key="style_timeline"), "type": "custom"}
            card["style_timeline"][0]["note"] = 2**60 + 1
            path.write_text(json.dumps({"A": card, "B": {"type": "custom", "voice": "Ryan"}}))
            self.assertEqual(200, client.post("/api/chunks/0/insert").status_code)
            voices, before = get_voices(manager), get_state(manager)
            response = client.delete("/api/chunks/3", params={"expected_uid": rows[2]["uid"]})
            self.assertEqual(200, response.status_code, response.text)
            self.assertNotIn("_deleted_voice_changes", response.json()["deleted"])
            self.assert_others_keep_voice_and_audio(manager, before)
            self.assertEqual("u3", get_voices(manager)["A"]["style_timeline"][0]["from_uid"])
            response = client.post("/api/chunks/restore", json={
                "chunk": response.json()["deleted"], "at_index": 3, "undo_token": response.json()["undo_token"]})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual((voices, before), (get_voices(manager), get_state(manager)))
            self.assertNotIn("_deleted_voice_changes", Path(manager.chunks_path).read_text())

    def test_undo_accepts_the_rows_that_the_deletes_returned(self):
        manager = save_book(self.root, {"A": get_card(4)})
        with ExitStack() as stack:
            for name, value in (("SCRIPT_PATH", manager.script_path), ("project_manager", manager)):
                stack.enter_context(patch_family(get_editor_family(), name, value))
            stack.enter_context(patch.object(editor, "_deleted_chunk_receipts", {}))
            undo = []
            for index in (1, 3, 3):  # A line without a change, then two lines where the change starts.
                before, row = (get_voices(manager), get_state(manager)), manager.load_chunks()[index]
                deleted, _rows, token = editor._apply_chunk_edit(
                    editor.apply_chunk_deletion, index, None, row["uid"], recover=False)
                self.assertEqual({**row, "_deleted_voice_inputs": deleted["_deleted_voice_inputs"]}, deleted)
                undo.append((index, deleted, token, before))
            self.assertEqual("u6", get_voices(manager)["A"]["version_timeline"][0]["from_uid"])
            self.assertEqual([deleted for _index, deleted, _token, _before in undo], editor._get_undo_take_rows())
            for index, deleted, token, before in reversed(undo):
                editor._apply_chunk_edit(editor.apply_chunk_restore, editor.ChunkRestoreRequest(
                    chunk=deleted, at_index=index, undo_token=token))
                self.assertEqual(before, (get_voices(manager), get_state(manager)))


class SavedPointTests(unittest.TestCase):
    """What the two functions do with points that the Editor did not just write."""

    def lose_line(self, voices, index=4, rows=None):
        rows = rows or get_rows(9)
        original = copy.deepcopy(voices)
        result = get_voices_without_line(voices, rows, rows[:index] + rows[index + 1:], index)
        self.assertEqual(original, voices)
        return result

    def restore_line(self, voices, moves, index=4, rows=None):
        original = copy.deepcopy(voices)
        result = get_voices_with_line(voices, moves, rows or get_rows(9), index)
        self.assertEqual(original, voices)
        return result

    def test_a_point_without_an_identity_gets_one_and_undo_restores_it_exactly(self):
        for uid in (None, "gone"):
            with self.subTest(uid=uid):
                voices = {"A": get_card(("004", uid))}
                voices["A"]["version_timeline"][0]["extension"] = {"audit": 7}
                moved, moves = self.lose_line(voices)
                self.assertEqual([{"from_index": 4, "from_uid": "u5", "version_id": "old", "extension": {"audit": 7}}],
                                 moved["A"]["version_timeline"])
                self.assertEqual(voices, self.restore_line(moved, moves))

    def test_a_shared_identity_is_never_written(self):
        rows = get_rows(9)
        rows[7]["uid"] = rows[5]["uid"]
        self.assertEqual({"u5"}, ambiguous_uids(rows))
        moved, _moves = self.lose_line({"A": get_card(4)}, rows=rows)
        self.assertEqual([{"from_index": 4, "version_id": "old"}], moved["A"]["version_timeline"])

    def test_damaged_and_unrelated_entries_stay_as_they_are(self):
        damaged = {**get_card(4), "style_timeline": [None, {"from_index": "x", "character_style": "a"}]}
        voices = {"A": damaged, "B": None, "C": {"version_timeline": {"from_index": 4}}, "D": get_card(1),
                  "E": {"version_timeline": 4}}
        moved, moves = self.lose_line(voices)
        self.assertEqual({**voices, "A": {**damaged, "version_timeline": [
            {"from_index": 4, "from_uid": "u5", "version_id": "old"}]}}, moved)
        self.assertEqual(voices, self.restore_line(moved, moves))
        for bad_timeline in (4, {"from_index": 4}, "corrupt"):
            with self.subTest(bad_timeline=bad_timeline):
                corrupted = copy.deepcopy(moved)
                corrupted["A"]["version_timeline"] = bad_timeline
                self.assertEqual(bad_timeline, self.restore_line(corrupted, moves)["A"]["version_timeline"])
        # A removed change is inserted again. Only a list, or no timeline at all, can take it.
        voices = {"A": get_card(8), "B": get_card(8)}
        moved, moves = self.lose_line(voices, index=8)
        for bad_timeline in (4, {"from_index": 4}, "corrupt"):
            with self.subTest(removed_from=bad_timeline):
                corrupted = {**moved, "A": {**moved["A"], "version_timeline": bad_timeline}}
                self.assertEqual({**corrupted, "B": voices["B"]}, self.restore_line(corrupted, moves, index=8))
        del moved["A"]["version_timeline"]
        self.assertEqual(voices, self.restore_line(moved, moves, index=8))

    def test_a_removed_change_comes_back_beside_an_empty_saved_point(self):
        voices = {"A": get_card(4, 5, values=["old", None])}
        voices["A"]["version_timeline"].append(None)
        moved, moves = self.lose_line(voices)
        self.assertEqual(voices["A"]["version_timeline"][1:], moved["A"]["version_timeline"])
        self.assertEqual(voices, self.restore_line(moved, moves))

    def test_undo_keeps_what_the_user_changed_since(self):
        style = {"from_index": 4, "from_uid": "u5", "character_style": "edited"}
        saved = {"from_index": 4, "from_uid": "u4", "character_style": "style 0"}
        voices = {"A": get_card(4, key="style_timeline")}
        moved, moves = self.lose_line(voices)
        for label, now, expected in (("edited", [style], [saved, style]), ("cleared", [], []),
                                     ("another line", [{**style, "from_uid": "u7"}], [{**style, "from_uid": "u7"}])):
            with self.subTest(label):
                moved["A"]["style_timeline"] = now
                self.assertEqual(expected, self.restore_line(moved, moves)["A"]["style_timeline"])
        self.assertEqual({"A": {"voice": "Ryan"}}, self.restore_line({"A": {"voice": "Ryan"}}, moves))
        for card in (None, "damaged"):
            self.assertEqual({"A": card}, self.restore_line({"A": card}, moves))
        self.assertEqual({}, self.restore_line({}, moves))

    def test_undo_never_names_a_voice_version_that_is_gone(self):
        voices = {"A": get_card(8)}
        moved, moves = self.lose_line(voices, index=8)
        for versions, expected in (({"old": OLD}, voices["A"]["version_timeline"]), ({}, []), (None, []), (["old"], [])):
            with self.subTest(versions=versions):
                moved["A"]["versions"] = versions
                self.assertEqual(expected, self.restore_line(moved, moves, index=8)["A"]["version_timeline"])
        # A change back to the character's own voice names no version.
        voices = {"A": get_card(8, values=[None])}
        moved, moves = self.lose_line(voices, index=8)
        moved["A"]["versions"] = {}
        self.assertEqual(voices["A"]["version_timeline"],
                         self.restore_line(moved, moves, index=8)["A"]["version_timeline"])


_EDITS = st.lists(st.tuples(st.sampled_from(("insert", "delete", "undo")), st.integers(0, 20)), min_size=1, max_size=7)
_STARTS = st.lists(st.tuples(st.integers(0, 5), st.sampled_from(("old", "older", None))), max_size=4)


class EveryOtherLineKeepsItsVoiceTests(unittest.TestCase):
    @given(versions=_STARTS, styles=_STARTS, edits=_EDITS)
    @example(versions=[(4, "old")], styles=[], edits=[("insert", 0)] * 3 + [("delete", 7)])
    @example(versions=[(4, "old")], styles=[], edits=[("delete", 0), ("delete", 0), ("delete", 2)])
    @example(versions=[(5, "old")], styles=[], edits=[("delete", 5), ("insert", 0), ("insert", 0)])
    @example(versions=[(3, None), (2, "old")], styles=[(2, "old")], edits=[("insert", 0), ("delete", 3), ("undo", 0)])
    def test_inserting_deleting_and_undoing_lines(self, versions, styles, edits):
        """If this breaks, an edit of one line changes the voice of another line, or drops its finished audio."""
        voices = {
            "A": {**get_card(*(start for start, _value in versions), values=[value for _start, value in versions]),
                  "style_timeline": get_card(*(start for start, _value in styles), key="style_timeline",
                                             values=[value or "" for _start, value in styles])["style_timeline"]},
            "B": get_card(3, 1, values=["older", "old"])}
        with tempfile.TemporaryDirectory() as directory:
            manager = save_book(directory, voices, count=6, speakers="ABA")
            undo = []
            for action, number in edits:
                rows = manager.load_chunks()
                before = get_state(manager)
                if action == "insert":
                    manager.insert_chunk(number % len(rows))
                    undo.clear()  # Undo belongs to the lines that the delete left.
                elif action == "delete" and len(rows) > 1:
                    index = number % len(rows)
                    undo.append((index, manager.delete_chunk(index)[0], voices, before, rows))
                elif action == "undo" and undo:
                    index, deleted, *saved = undo.pop()
                    manager.restore_chunk(index, deleted)
                    self.assertEqual(saved, [get_voices(manager), get_state(manager), manager.load_chunks()])
                voices = get_voices(manager)
                for was, now in zip(before, get_state(manager), strict=True):
                    self.assertEqual({uid: was[uid] for uid in was if uid in now},
                                     {uid: now[uid] for uid in was if uid in now})


if __name__ == "__main__":
    unittest.main()

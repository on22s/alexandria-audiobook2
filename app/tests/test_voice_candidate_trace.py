"""Metadata-only diagnostics from the real candidate and persona workflows."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, Mock, patch

from book_state_transaction import get_book_snapshot
from fastapi import FastAPI
from fastapi.testclient import TestClient
import generate_personas as personas
import elinalise_advanced_personas
import elinalise_voice_config
from tests.refactor_patch_helpers import patch_family
from routers import system, voices
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from tests import test_voice_candidates as fixtures
from tests.test_voice_design_count import book
from tests.test_voice_design_text_range import FakeEngine, run_main
import tts_diagnostics
from utils import file_lock
import voice_candidates as vc
import generate_personas


def token(value):
    return hashlib.sha256(value.encode()).hexdigest()[:16]


NAME = "TraceSecretSpeaker"
LINE = "Synthetic unheard line."
SECRET = "TraceSecretShape"
ID = NAME + "\n" + SECRET * 1000
CARD = {"type": "clone", "ref_audio": r"C:\TraceSecretFolder\sound.wav",
        "adapter_path": "/home/TraceSecretAdapter", "description": "TraceSecretDescription",
        "ref_text": LINE, "character_style": "TraceSecretStyle", "active_candidate": ID,
        "TraceSecretField": SECRET}
SAVED = {**CARD, "candidate_id": ID, "ref_audio": "C:/TraceSecretFolder/sound.wav",
         "adapter_path": r"\home\TraceSecretAdapter", "ref_text": "TraceSecretOld",
         "gender": "TraceSecretGender", "TraceSecretField": "TraceSecretOld", "favorite": True}
del SAVED["character_style"]
DRIFT = {**CARD, "candidates": [SAVED]}
TAGS = ["adapter_path:sep_only", "character_style:added", "gender:removed",
        "other_key:changed", "ref_audio:sep_only", "ref_text:changed"]


class TraceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "voice_candidate_events.jsonl"

    def report(self):
        api = FastAPI()
        api.include_router(system.router)
        with patch.object(system, "DATA_DIR", str(self.root)), TestClient(api, raise_server_exceptions=False) as client:
            response = client.get("/api/tts/diagnostics")
        self.assertEqual(200, response.status_code)
        self.assert_private(response.text)
        return response.json()["sections"]["voice_candidates"]["events"]

    def assert_private(self, text):
        for secret in (NAME, LINE, SECRET, "TraceSecret", "ALICE", "C:", "/home/", str(self.root)):
            self.assertNotIn(secret, text)

    def test_exact_archive_events_do_not_normalize_the_saved_voice(self):
        now = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
        noop = dict(seq=None, ts="2026-03-04T05:06:07Z", stage="design_archive_previous", action="noop",
                    voice_type="none", versioned=False, step=None, active_before=None, active_after=None,
                    count_before=0, count_after=0, active_before_in_list=False,
                    active_before_diff_keys=[], duplicate_audio_pairs=0)
        old = copy.deepcopy(DRIFT)
        new = vc.get_entry_with_current_candidate(DRIFT, now)
        self.assertEqual(2, len(new["candidates"]))
        self.assertEqual(CARD["ref_audio"], new["candidates"][1]["ref_audio"])
        active = token(new["active_candidate"])
        appended = dict(noop, voice_type="clone", action="appended", count_before=1, count_after=2,
                        active_before=token(ID), active_after=active, active_before_in_list=True,
                        active_before_diff_keys=TAGS, duplicate_audio_pairs=1)
        reused = dict(appended, action="reused", count_before=2, active_before=active, active_before_diff_keys=[])
        for card, expected in (({}, noop), (DRIFT, appended), (new, reused)):
            after = vc.get_entry_with_current_candidate(card, now)
            self.assertEqual(expected, vc.describe_candidate_transition(noop["stage"], card, after, now=now))
        self.assertEqual(old, DRIFT)
        self.assertEqual(new, vc.get_entry_with_current_candidate(new))

    def test_duplicate_groups_count_distinct_ids_and_types(self):
        rows = [dict(SAVED, candidate_id=i) for i in ("a", "b", "b", "c", "", None)]
        rows += [dict(SAVED, type="external"), dict(SAVED, ref_audio="other"), {}, None]
        event = vc.describe_candidate_transition("add", {}, {"candidates": rows, "type": SECRET})
        self.assertEqual(3, event["duplicate_audio_pairs"])
        self.assertEqual("unknown", event["voice_type"])
        for kind in ("custom", "design", "clone", "lora", "builtin_lora", "external"):
            self.assertEqual(kind.removeprefix("builtin_"),
                             vc.describe_candidate_transition("delete", {}, {"type": kind})["voice_type"])

    def test_line_disk_and_endpoint_share_only_safe_metadata(self):
        after = vc.get_entry_with_current_candidate(DRIFT)
        with patch("builtins.print") as output:
            vc.record_candidate_transition(self.root, "design_archive_previous", DRIFT, after,
                                           versioned=True, step="2/3")
        output.assert_called_once_with(
            "[voice-candidate] seq=1 stage=design_archive_previous action=appended type=clone "
            f"versioned=True step=2/3 active={token(ID)}->{token(after['active_candidate'])} "
            f"count=1->2 in_list=True diff_keys={','.join(TAGS)} dup_audio=1", flush=True)
        self.assertEqual(1, json.loads(self.path.read_text())["seq"])
        self.assert_private(self.path.read_text())
        events = self.report()
        self.assertEqual([json.loads(self.path.read_text())], events)
        self.assertEqual(1, events[0]["seq"])
        self.assertEqual(TAGS, events[0]["active_before_diff_keys"])
        self.assertEqual("2/3", events[0]["step"])
        self.assertIs(True, events[0]["versioned"])

    def test_untrusted_lines_cannot_add_fields_or_inject_known_fields(self):
        self.assertEqual([], self.report())
        event = vc.describe_candidate_transition("delete", {}, {})
        bad = [{key: SECRET} for key in (*event, SECRET)]
        bad += [{"active_before_diff_keys": [SECRET + ":added"]}, {"active_after": "a"*17},
                {"active_before": "z"*16}, {"count_after": True}, {"count_before": -1},
                {"duplicate_audio_pairs": 10**12 + 1}, {"active_before_in_list": 1},
                {"step": "0/2"}, {"step": "2/1"}, {"step": "1/101"}, {"voice_type": []},
                {"ts": "2026-01-01T01:02:03Z\n"}, {"stage": None}, {"active_after": []},
                {"seq": 0}, {"seq": -1}, {"seq": True}, {"seq": 10**12 + 1}, {"seq": "1"}]
        self.path.write_bytes(b"\xff\n{bad\n[]\n" + b"[\n" + b"["*2000 + b"\n" +
                              b"".join((json.dumps({**event, **change}) + "\n").encode() for change in bad + [{}]))
        self.assertEqual([event], self.report())
        with patch("builtins.print") as output:
            vc.record_candidate_transition(self.root, SECRET, {}, {})
            vc.record_candidate_transition(self.root, "add", {}, {}, step=SECRET)
            output.assert_not_called()
            vc.record_candidate_transition(self.root, "delete", {}, {})
        self.assert_private(self.path.read_text())
        self.assertEqual(2, len(self.path.read_bytes().splitlines()))
        self.path.write_bytes((json.dumps(event).encode() + b"\n").ljust(128 * 1024, b" "))
        self.assertEqual([event], self.report())
        self.path.write_bytes(self.path.read_bytes() + b" ")
        self.assertEqual([], self.report())
        self.assertEqual([], vc._read_candidate_events(self.root))
        with tempfile.TemporaryDirectory() as fresh:
            fresh_root = Path(fresh)
            (fresh_root / vc._EVENT_FILE).write_bytes(b" " * (vc._EVENT_BYTES + 1))
            self.assertEqual(1, vc.reserve_candidate_event_seqs(fresh_root))
        with patch.object(vc, "get_candidate_events", side_effect=OSError(SECRET)):
            self.assertEqual([], self.report())

    def test_latest_fifty_survive_rollover_and_full_tts_history(self):
        after = vc.get_entry_with_current_candidate(DRIFT)
        with patch("builtins.print"):
            for n in range(1, 54):
                vc.record_candidate_transition(self.root, "add", DRIFT, after, step=f"{n}/100")
        rows = [json.loads(line) for line in self.path.read_bytes().splitlines()]
        self.assertEqual([f"{n}/100" for n in range(4, 54)], [e["step"] for e in rows])
        self.assertLessEqual(self.path.stat().st_size, 128 * 1024)
        self.path.write_bytes(json.dumps(dict(rows[0], step="1/2")).encode() + b"\n" + self.path.read_bytes())
        groups = [{"category": category, "stage": stage} for category in tts_diagnostics._FAILURES
                  for stage in tts_diagnostics._STAGES]
        history = [{"operation": "generate_voice", "outcome": "failed", "failure_groups": groups}] * 50
        with patch.object(tts_diagnostics, "_RECORDS", history):
            bundle = tts_diagnostics.get_tts_diagnostics_bundle(data_dir=self.root)
        self.assertLessEqual(len(json.dumps(bundle)), 65536)
        self.assertEqual(rows, bundle["sections"]["voice_candidates"]["events"])
        tts = bundle["sections"]["tts"]
        self.assertIsInstance(tts, dict)
        self.assertGreater(len(tts["records"]), 0)
        self.assertEqual(50, tts["records_omitted"] + len(tts["records"]))

    def test_atomic_failure_symlinks_and_independent_sinks(self):
        logger = Mock()
        logger.info.side_effect = OSError(SECRET)
        with patch("builtins.print") as output, patch.object(vc, "file_lock", wraps=vc.file_lock) as lock:
            try:
                vc.record_candidate_transition(self.root, "delete", {}, {}, logger=logger)
            except OSError:
                self.fail("A failed live log must still allow the file write")
        logger.info.assert_called_once()
        output.assert_not_called()
        self.assertTrue(self.path.is_file())
        self.assertTrue(Path(str(self.path) + ".lock").is_file())
        self.assertTrue((self.root / vc._SEQ_FILE).is_file())
        self.assertTrue((self.root / (vc._SEQ_FILE + ".lock")).is_file())
        self.assertIs(False, json.loads(self.path.read_bytes())["versioned"])
        self.assertEqual(2, lock.call_count)
        seq_call, event_call = lock.call_args_list
        self.assertEqual(str(self.root / vc._SEQ_FILE), seq_call.args[0])
        self.assertEqual(0.05, seq_call.kwargs["timeout"])
        self.assertTrue(seq_call.kwargs["lock_handle"].closed)
        self.assertEqual(str(self.path), event_call.args[0])
        self.assertEqual(0.2, event_call.kwargs["timeout"])
        self.assertTrue(event_call.kwargs["lock_handle"].closed)
        original = self.path.read_bytes()
        with file_lock(self.path):
            vc.record_candidate_transition(self.root, "add", {}, {}, logger=logger)
        self.assertEqual(original, self.path.read_bytes())
        files = set(self.root.iterdir())
        with patch.object(vc.os, "replace", side_effect=OSError(SECRET)):
            vc.record_candidate_transition(self.root, "add", {}, {}, logger=logger)
        self.assertEqual(original, self.path.read_bytes())
        self.assertEqual(files, set(self.root.iterdir()))
        with patch.object(vc, "_EVENT_BYTES", 10):
            vc.record_candidate_transition(self.root, "add", {}, {}, logger=logger)
        self.assertEqual(original, self.path.read_bytes())
        if os.name != "nt":
            target = self.root / "target"
            self.path.rename(target)
            self.path.symlink_to(target)
            self.assertEqual([], vc.get_candidate_events(self.root))
            vc.record_candidate_transition(self.root, "add", {}, {}, logger=logger)
            self.assertTrue(self.path.is_symlink())
            self.path.unlink()
            lock_path = Path(str(self.path) + ".lock")
            lock_path.unlink()
            lock_path.symlink_to(target)
            vc.record_candidate_transition(self.root, "add", {}, {}, logger=logger)
            self.assertFalse(self.path.exists())
            self.assertEqual(original, target.read_bytes())
            lock_path.unlink()
            seq_path = self.root / vc._SEQ_FILE
            seq_target = self.root / "seq_target"
            seq_target.write_bytes(b"42\n")
            seq_path.unlink()
            seq_path.symlink_to(seq_target)
            self.assertIsNone(vc.reserve_candidate_event_seqs(self.root))
            self.assertTrue(seq_path.is_symlink())
            self.assertEqual(b"42\n", seq_target.read_bytes())
            seq_path.unlink()
            seq_lock = Path(str(seq_path) + ".lock")
            seq_lock.unlink()
            seq_lock.symlink_to(seq_target)
            self.assertIsNone(vc.reserve_candidate_event_seqs(self.root))
            self.assertFalse(seq_path.exists())
            self.assertEqual(b"42\n", seq_target.read_bytes())

    def design(self, version=None):
        config = {NAME: {"versions": {version: DRIFT}} if version else DRIFT}
        path = self.root / "voice_config.json"
        path.write_text(json.dumps(config))
        pending = []
        with patch("builtins.print") as output:
            result = personas.design_from_chosen_line(config, NAME, LINE, [LINE], FakeEngine(self.root),
                                                       self.root, version_id=version,
                                                       on_transition=pending.append)
            personas.save_generated_voice_config(str(path), result, config, [NAME], {},
                                                 pending_events=pending)
        lines = [c.args[0] for c in output.call_args_list if str(c.args[0]).startswith("[voice-candidate]")]
        self.assert_private("".join(lines))
        card = result[NAME]["versions"][version] if version else result[NAME]
        self.assertEqual(3, len(card["candidates"]))
        self.assertEqual(card["candidates"][-1]["candidate_id"], card["active_candidate"])
        return lines

    def test_single_and_state_design_reach_support_report(self):
        for version in (None, SECRET):
            self.assertEqual(2, len(self.design(version)))
            events = self.report()[-2:]
            self.assertEqual([("design_archive_previous", 1, 2), ("design_save_new", 2, 3)],
                             [(e["stage"], e["count_before"], e["count_after"]) for e in events])
            self.assertTrue(all(e["versioned"] == bool(version) and e["action"] == "appended" for e in events))
            self.assertTrue(all(e["step"] is None for e in events))
            self.assertEqual(events[0]["active_after"], events[1]["active_before"])
            self.assertEqual(TAGS, events[0]["active_before_diff_keys"])

    def test_cli_steps_match_each_saved_design(self):
        book(self.root)
        run_main(str(self.root), ["--speaker", "ALICE", "--ref-text=Okay", "--design-count", "3"],
                 engine=FakeEngine(self.root))
        events = self.report()
        self.assertEqual(["1/3", "1/3", "2/3", "2/3", "3/3", "3/3"], [e["step"] for e in events])
        self.assertEqual(["appended", "appended", "reused", "appended", "reused", "appended"],
                         [e["action"] for e in events])
        self.assertEqual([1, 2, 2, 3, 3, 4], [e["count_after"] for e in events])
        self.assertEqual([1, 2, 3, 4, 5, 6], [e["seq"] for e in events])

    def test_cli_design_refuses_stale_book_without_emitting_events(self):
        book(self.root)
        original = (self.root / "voice_config.json").read_bytes()
        orig_design = personas.design_from_chosen_line

        def stale_design(*args, **kwargs):
            result = orig_design(*args, **kwargs)
            (self.root / "annotated_script.json").write_text(
                json.dumps([{"speaker": "ALICE", "text": "Changed synthetic line."}]))
            return result

        with patch.object(personas, "design_from_chosen_line", side_effect=stale_design):
            with self.assertRaisesRegex(ValueError, "generated voices were not published"):
                run_main(str(self.root), ["--speaker", "ALICE", "--ref-text=Okay", "--design-count", "1"],
                         engine=FakeEngine(self.root))
        self.assertEqual(original, (self.root / "voice_config.json").read_bytes())
        self.assertEqual([], self.report())
        self.assertFalse((self.root / vc._SEQ_FILE).exists())

    def test_concurrent_edits_and_removed_speakers_win(self):
        path = self.root / "voices.json"
        initial = {NAME: {"versions": {SECRET: CARD}}}
        generated = {NAME: {**DRIFT, "versions": {SECRET: DRIFT}}}
        for expected_seqs, current in (
                ([1, 2, 3], {NAME: {"candidates": [], "active_candidate": NAME, "versions": {}}}),
                ([4, 5, 6], {})):
            path.write_text(json.dumps(current))
            with patch("builtins.print") as output, \
                 patch.object(vc, "_append_candidate_events", wraps=vc._append_candidate_events) as append:
                merged = personas.save_generated_voice_config(path, generated, initial, [NAME], {})
            self.assertEqual(3, output.call_count)
            self.assertEqual(1, append.call_count)
            self.assert_private(str(output.call_args_list))
            for key in ("candidates", "active_candidate", "versions"):
                self.assertEqual(current.get(NAME, {}).get(key), merged.get(NAME, {}).get(key))
            events = self.report()
            self.assertEqual([False, False, True], sorted(e["versioned"] for e in events))
            self.assertEqual(expected_seqs, [e["seq"] for e in events])
            self.assertTrue(all(e["stage"] == "save_merge_skip" and e["action"] == "skipped" for e in events))
            self.path.unlink()
        self.assertEqual(b"6\n", (self.root / vc._SEQ_FILE).read_bytes())

    def test_concurrent_creation_and_unchanged_fields(self):
        path = self.root / "voice_config.json"
        existing = {NAME: {"active_candidate": NAME}}
        path.write_text(json.dumps(existing))
        with patch("builtins.print"):
            self.assertEqual(existing, personas.save_generated_voice_config(
                path, {NAME: DRIFT}, {}, [NAME], {}))
            self.assertEqual(existing, personas.save_generated_voice_config(
                path, existing, existing, [NAME], {}))
        events = self.report()
        self.assertEqual([token(NAME)] * 2, [e["active_after"] for e in events])
        self.assertTrue(all(e["active_before"] is None for e in events))

    def test_design_survives_formatting_and_storage_failures(self):
        with patch.object(vc, "_append_candidate_events", side_effect=OSError(SECRET)):
            try:
                self.assertEqual(2, len(self.design()))
            except OSError:
                self.fail("Trace persistence must never interrupt preview generation")
        with patch_family((elinalise_voice_config, elinalise_advanced_personas), "describe_candidate_transition", side_effect=RuntimeError(SECRET)):
            try:
                self.assertEqual([], self.design())
            except RuntimeError:
                self.fail("A failed transition description must never interrupt preview generation")
        self.assertFalse(self.path.exists())
        callback = Mock(side_effect=OSError(SECRET))
        with patch("builtins.print"):
            try:
                personas.design_from_chosen_line({NAME: DRIFT}, NAME, LINE, [LINE], FakeEngine(self.root),
                                                 self.root, on_transition=callback)
            except OSError:
                self.fail("A failing transition callback must never interrupt preview generation")
        self.assertEqual(2, callback.call_count)
        self.assertFalse(self.path.exists())
        failed_cb = Mock()
        seq_before = (self.root / vc._SEQ_FILE).read_bytes()
        with patch_family((generate_personas, elinalise_advanced_personas), "_save_generated_preview", return_value=False), \
             patch.object(vc, "_append_candidate_events", wraps=vc._append_candidate_events) as append, \
             patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, f"^Voice design failed for {NAME}$"):
                personas.design_from_chosen_line({NAME: DRIFT}, NAME, LINE, [LINE], FakeEngine(self.root),
                                                 self.root, on_transition=failed_cb)
        failed_cb.assert_not_called()
        append.assert_not_called()
        self.assertEqual([], self.report())
        self.assertEqual(seq_before, (self.root / vc._SEQ_FILE).read_bytes())


class RouteTraceTests(unittest.TestCase):
    setUp = fixtures.UseKeepsTheReplacedVoiceTests.setUp
    add = fixtures.CandidateBoundaryTests.add
    use = fixtures.UseKeepsTheReplacedVoiceTests.use

    def exercise(self):
        self.config.write_text(json.dumps({"ALICE": fixtures.OLD}))
        with patch.object(voices.logger, "info") as log:
            for _ in range(2):
                response = self.add(fixtures.DESIGNED, NAME)
                self.assertEqual(200, response.status_code, response.text)
            selected = self.use(NAME)
            self.assertEqual(NAME, selected["active_candidate"])
            response = self.client.delete(f"/api/voices/ALICE/candidates/{NAME}")
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(404, self.client.post(f"/api/voices/ALICE/candidates/{NAME}/select").status_code)
        saved = json.loads(self.config.read_text())["ALICE"]
        self.assertNotIn("active_candidate", saved)
        self.assertEqual([fixtures.OLD["ref_audio"]], [c["ref_audio"] for c in saved["candidates"]])
        lines = [c.args[0] for c in log.call_args_list if c.args[0].startswith("[voice-candidate]")]
        self.assertEqual(5, len(lines))
        for secret in (NAME, "ALICE", *[fixtures.DESIGNED[k] for k in ("ref_audio", "description", "ref_text")]):
            self.assertNotIn(secret, "".join(lines))

    def test_only_committed_actions_log_the_actual_card(self):
        self.exercise()
        events = vc.get_candidate_events(self.config.parent)
        self.assertEqual([("add", "appended", 0, 1), ("add", "reused", 1, 1),
                          ("select_archive_previous", "appended", 1, 2),
                          ("select_apply", "selected", 2, 2), ("delete", "deleted", 2, 1)],
                         [(e["stage"], e["action"], e["count_before"], e["count_after"]) for e in events])
        self.assertEqual([None, None, None, token(NAME), None], [e["active_after"] for e in events])
        self.assertTrue(all(not e["versioned"] for e in events))
        self.assertTrue(events[-1]["active_before_in_list"])

    def test_state_routes_keep_the_base_and_report_version_scope(self):
        base = {**fixtures.OLD, "versions": {"test": fixtures.DESIGNED}}
        self.config.write_text(json.dumps({"ALICE": base}))
        root = str(self.config.parent)
        Path(root, "annotated_script.json").write_bytes(Path(voices.SCRIPT_PATH).read_bytes())
        scope = {"version_id": "test", "book_token": voices.get_book_snapshot_token(
            voices.get_book_snapshot(root, allow_missing_script=True, include_voices=False))}
        url = "/api/voices/ALICE/candidates"
        response = self.client.post(url, json={**scope, "candidate_id": NAME, "config": fixtures.OLD})
        self.assertEqual(200, response.status_code, response.text)
        response = self.client.post(f"{url}/{NAME}/select", json=scope)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(NAME, response.json()["config"].get("active_candidate"))
        response = self.client.delete(f"{url}/{NAME}", params=scope)
        self.assertEqual(200, response.status_code, response.text)
        saved = json.loads(self.config.read_text())["ALICE"]
        self.assertNotIn("candidates", saved)
        events = vc.get_candidate_events(root)
        self.assertEqual(["add", "select_archive_previous", "select_apply", "delete"],
                         [e["stage"] for e in events])
        self.assertTrue(all(e["versioned"] for e in events))

    def test_voice_operations_survive_io_failure(self):
        with patch.object(vc, "_append_candidate_events", side_effect=OSError(SECRET)):
            self.exercise()
        self.assertEqual([], vc.get_candidate_events(self.config.parent))

    def test_select_batches_archive_and_apply_in_one_write(self):
        self.config.write_text(json.dumps({"ALICE": fixtures.OLD}))
        self.assertEqual(200, self.add(fixtures.DESIGNED, NAME).status_code)
        # Run select at an odd sequence start (3) so arithmetic + and bitwise | differ.
        self.assertEqual(200, self.add(fixtures.DESIGNED, NAME).status_code)
        with patch.object(vc, "_append_candidate_events", wraps=vc._append_candidate_events) as append:
            self.assertEqual(NAME, self.use(NAME)["active_candidate"])
        self.assertEqual(1, append.call_count)
        self.assertEqual(b"4\n", (self.config.parent / vc._SEQ_FILE).read_bytes())
        events = vc.get_candidate_events(self.config.parent)
        self.assertEqual(["add", "add", "select_archive_previous", "select_apply"], [e["stage"] for e in events])
        self.assertEqual([1, 2, 3, 4], [e["seq"] for e in events])
        # Mutating the config dict inside publish must not alter the captured after snapshot.
        orig_write = voices.atomic_json_write
        fallback_flags = []

        def mutating_write(data, path, **kwargs):
            fallback_flags.append(kwargs.get("allow_nonatomic_fallback"))
            orig_write(data, path, **kwargs)
            data["ALICE"]["candidates"] = []

        with patch_family(VOICE_ROUTE_MODULES, "atomic_json_write", side_effect=mutating_write):
            self.assertEqual(200, self.add(fixtures.DESIGNED, "after-copy").status_code)
        self.assertEqual([False], fallback_flags)
        self.assertEqual(3, vc.get_candidate_events(self.config.parent)[-1]["count_after"])

    def test_a_saved_voice_never_makes_the_voice_file_too_large_to_read(self):
        """#4663: each voice that the user keeps to choose from makes voice_config.json larger."""
        import voice_config_store
        self.config.write_text(json.dumps({"ALICE": fixtures.OLD}))
        self.assertEqual(200, self.add(fixtures.DESIGNED, "first").status_code)
        saved = json.loads(self.config.read_text())
        compact = json.dumps(saved, ensure_ascii=False, separators=(",", ":"))
        for limit, status in ((len(compact) - 1, 400), (len(compact), 200)):
            self.config.write_text(before := json.dumps({"ALICE": fixtures.OLD}))
            with self.subTest(status=status), patch.object(voice_config_store, "MAX_VOICE_CONFIG_BYTES", limit, create=True):
                response = self.add(fixtures.DESIGNED, "first")
                self.assertEqual(status, response.status_code, response.text)
                self.assertEqual(before if status == 400 else compact, self.config.read_text())

    def test_contended_trace_lock_does_not_block_unrelated_voice_save(self):
        root = self.config.parent
        main = {"type": "clone", "ref_audio": "one.wav", "description": "Synthetic",
                "ref_text": LINE, "seed": 12}
        cards = {f"Synthetic{i}": {**main, "candidates": []} for i in range(65)}
        edited = {k: {**v, "candidates": [{"candidate_id": "human", **main}]} for k, v in cards.items()}
        generated = {k: {**v, "candidates": [{"candidate_id": "generated", **main}]} for k, v in cards.items()}
        Path(root, "annotated_script.json").write_bytes(Path(voices.SCRIPT_PATH).read_bytes())
        self.config.write_text(json.dumps({**edited, "ALICE": main}))
        snapshot = get_book_snapshot(root, include_voices=False)
        entered = threading.Event()
        orig_load = personas.safe_load_json
        orig_record = personas.record_candidate_transitions
        orig_reserve = personas.reserve_candidate_event_seqs
        reserve_lock_held = []
        flush_lock_held = []

        def read(*args, **kwargs):
            if str(args[0]) == str(self.config):
                entered.set()
            return orig_load(*args, **kwargs)

        def check_lock():
            try:
                with file_lock(self.config, timeout=0.01):
                    return False
            except TimeoutError:
                return True

        def reserve(*args, **kwargs):
            reserve_lock_held.append(check_lock())
            return orig_reserve(*args, **kwargs)

        def record(*args, **kwargs):
            flush_lock_held.append(check_lock())
            return orig_record(*args, **kwargs)

        with patch_family((generate_personas, elinalise_voice_config, elinalise_advanced_personas), "safe_load_json", read), \
             patch_family((generate_personas, elinalise_voice_config), "ensure_book_state", wraps=personas.ensure_book_state) as book_guard, \
             patch.object(elinalise_voice_config, "reserve_candidate_event_seqs", reserve), \
             patch.object(elinalise_voice_config, "record_candidate_transitions", record), \
             patch.object(vc, "_append_candidate_events", wraps=vc._append_candidate_events) as append, \
             patch("builtins.print"), \
             file_lock(root / vc._EVENT_FILE), \
             ThreadPoolExecutor(max_workers=1) as executor:
            start = time.monotonic()
            save = executor.submit(personas.save_generated_voice_config, str(self.config),
                                   generated, cards, cards, {}, book_snapshot=snapshot)
            self.assertTrue(entered.wait(timeout=5))
            response = self.add(main, NAME)
            add_elapsed = time.monotonic() - start
            save.result()
            save_elapsed = time.monotonic() - start
        self.assertEqual(200, response.status_code, response.text)
        self.assertLess(add_elapsed, 2.0)
        self.assertLess(save_elapsed, 2.0)
        book_guard.assert_called_once_with(str(root))
        self.assertEqual(2, append.call_count)
        self.assertEqual([True], reserve_lock_held)
        self.assertEqual([False], flush_lock_held)
        latest = json.loads(self.config.read_text())
        self.assertTrue(all(latest[k] == edited[k] for k in cards))
        self.assertEqual([NAME], [c["candidate_id"] for c in latest["ALICE"]["candidates"]])

    def test_out_of_order_flush_preserves_commit_order(self):
        root = self.config.parent
        self.config.write_text(json.dumps({"ALICE": fixtures.OLD}))
        paused = threading.Event()
        resume = threading.Event()
        original = voices.record_candidate_transitions

        def record(target_root, transitions, **kwargs):
            if any(item[0] == "add" for item in transitions):
                paused.set()
                self.assertTrue(resume.wait(timeout=5))
            return original(target_root, transitions, **kwargs)

        with patch_family(VOICE_ROUTE_MODULES, "record_candidate_transitions", record), \
             ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(self.add, fixtures.DESIGNED, NAME)
            try:
                self.assertTrue(paused.wait(timeout=5))
                self.assertEqual(1, len(json.loads(self.config.read_text())["ALICE"]["candidates"]))
                deleted = self.client.delete(f"/api/voices/ALICE/candidates/{NAME}")
                self.assertEqual(200, deleted.status_code, deleted.text)
            finally:
                resume.set()
            self.assertEqual(200, pending.result().status_code)
        self.assertEqual([], json.loads(self.config.read_text())["ALICE"]["candidates"])
        events = vc.get_candidate_events(root)
        self.assertEqual([("add", 0, 1, 1), ("delete", 1, 0, 2)],
                         [(e["stage"], e["count_before"], e["count_after"], e["seq"]) for e in events])

    def test_failed_commit_does_not_reserve_sequence_or_write_events(self):
        self.config.write_text(json.dumps({"ALICE": fixtures.OLD}))
        with patch_family(VOICE_ROUTE_MODULES, "atomic_json_write", side_effect=OSError(SECRET)), \
             patch_family(VOICE_ROUTE_MODULES, "reserve_candidate_event_seqs", wraps=vc.reserve_candidate_event_seqs) as reserve:
            with self.assertRaises(OSError):
                self.add(fixtures.DESIGNED, NAME)
        reserve.assert_not_called()
        self.assertEqual([], vc.get_candidate_events(self.config.parent))

    def test_busy_seq_lock_fails_open_without_retrying_on_flush(self):
        root = self.config.parent
        self.config.write_text(json.dumps({"ALICE": fixtures.OLD}))
        with file_lock(root / vc._SEQ_FILE), \
             patch_family(VOICE_ROUTE_MODULES, "reserve_candidate_event_seqs", wraps=vc.reserve_candidate_event_seqs) as lock_reserve, \
             patch.object(vc, "reserve_candidate_event_seqs", wraps=vc.reserve_candidate_event_seqs) as flush_reserve:
            response = self.add(fixtures.DESIGNED, NAME)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(1, lock_reserve.call_count)
        flush_reserve.assert_not_called()
        events = vc.get_candidate_events(root)
        self.assertEqual(1, len(events))
        self.assertIsNone(events[0]["seq"])

    def test_legacy_non_string_type_does_not_suppress_traces(self):
        self.config.write_text(json.dumps({"ALICE": {"type": "clone", "ref_audio": "one.wav"}}))
        first = self.client.post("/api/voices/ALICE/candidates",
                                 json={"candidate_id": "legacy", "config": {"type": [], "ref_audio": "two.wav"}})
        second = self.client.post("/api/voices/ALICE/candidates",
                                  json={"candidate_id": "normal", "config": {"type": "clone", "ref_audio": "two.wav"}})
        self.assertEqual([200, 200], [first.status_code, second.status_code])
        stored = json.loads(self.config.read_text())["ALICE"]["candidates"]
        self.assertEqual(["legacy", "normal"], [item["candidate_id"] for item in stored])
        api = FastAPI()
        api.include_router(system.router)
        with patch.object(system, "DATA_DIR", str(self.config.parent)), TestClient(api) as client:
            events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
        self.assertEqual([("add", 0, 1, 0, 1), ("add", 1, 2, 0, 2)],
                         [(e["stage"], e["count_before"], e["count_after"],
                           e["duplicate_audio_pairs"], e["seq"]) for e in events])

    def test_mutate_helpers_preserve_defaults_book_token_and_timeline_flag(self):
        self.config.write_text(json.dumps({"ALICE": fixtures.OLD}))
        Path(self.config.parent, "annotated_script.json").write_bytes(Path(voices.SCRIPT_PATH).read_bytes())
        stale = self.client.post("/api/voices/ALICE/candidates",
                                 json={"candidate_id": NAME, "config": fixtures.DESIGNED,
                                       "book_token": "0" * 64})
        self.assertEqual(409, stale.status_code, stale.text)
        try:
            voices._mutate_book_voice_entry("ALICE", lambda entry: None)
            voices._mutate_voice_target("ALICE", lambda entry: None)
        except (TypeError, voices.AppError) as exc:
            self.fail(f"Default helper arguments must allow tokenless default publishing: {exc}")
        with patch_family(VOICE_ROUTE_MODULES, "_apply_book_voice_update", return_value={"ALICE": fixtures.OLD}) as apply_update:
            voices._mutate_book_voice_entry("ALICE", voices._TimelineMutation(lambda entry, chunks: None))
        self.assertIs(True, apply_update.call_args.kwargs.get("timeline_edit"))
        with self.assertRaises(TypeError):
            voices._mutate_book_voice_entry("ALICE", lambda entry: None, None, False)
        with self.assertRaises(TypeError):
            voices._mutate_voice_target("ALICE", lambda entry: None, None, None, None)


class TraceBoundaryTests(unittest.TestCase):
    setUp = TraceTests.setUp

    def test_merge_reports_both_snapshots_for_each_conflict(self):
        path = self.root / "voice_config.json"
        old = {"active_candidate": "old", "candidates": [{}]}
        edited = {"active_candidate": "edited", "candidates": [{}, {}]}
        generated = {"active_candidate": "new", "candidates": []}
        # Parse keys as the CLI does, without relying on interned string identities.
        versions = json.loads('"versions"')
        for before, latest, proposed, scope in (
                (old, edited, generated, [False, False]),
                (old, None, {**old, "active_candidate": "new"}, [False]),
                ({versions: {"v": old}}, {versions: {"v": edited}}, {versions: {"v": generated}}, [True]),
                ({**old, versions: {"v": old}}, {**edited, versions: {"v": edited}}, old, [True])):
            with self.subTest(scope=scope, proposed=proposed):
                current = {} if latest is None else {NAME: latest}
                path.write_text(json.dumps(current))
                with patch("builtins.print"):
                    result = personas.save_generated_voice_config(path, {NAME: proposed}, {NAME: before}, [NAME], {})
                self.assertEqual(current, result)
                events = vc.get_candidate_events(self.root)
                self.assertEqual(scope, [e["versioned"] for e in events])
                for event in events:
                    self.assertEqual((token("old"), 1), (event["active_before"], event["count_before"]))
                    self.assertEqual((None, 0) if latest is None else (token("edited"), 2),
                                     (event["active_after"], event["count_after"]))
                self.path.unlink()

    def test_merge_ignores_equal_copies_unrelated_fields_and_non_cards(self):
        path = self.root / "voice_config.json"
        card = {"candidates": [{"candidate_id": "old"}], "description": "old"}
        initial = {"same": card, "deleted": card, "legacy": [], "removed": None}
        current = {"same": {"candidates": [], "description": "human"}, "legacy": []}
        proposed = copy.deepcopy(initial)
        proposed["same"]["description"] = "auto"
        proposed["legacy"] = card
        path.write_text(json.dumps(current))
        with patch("builtins.print"):
            try:
                result = personas.save_generated_voice_config(path, proposed, initial, initial.keys(), {})
            except AttributeError:
                self.fail("A removed non-card must bypass candidate field inspection")
        self.assertEqual(current, result)
        self.assertEqual([], vc.get_candidate_events(self.root))

    def test_cli_state_step_and_default_book_target(self):
        from book_state_transaction import get_book_snapshot, get_book_snapshot_token
        from tests.test_voice_design_text_range import state_book
        targets, _ = state_book(self.root)
        book_token = get_book_snapshot_token(get_book_snapshot(str(self.root)))
        state = targets[1]["version_id"]
        run_main(str(self.root), ["--speaker", "ARTHUR", "--state-version", state, "--book-token", book_token,
                                  "--ref-text=This is adult line number 3."], engine=FakeEngine(self.root))
        events = vc.get_candidate_events(self.root)
        self.assertEqual([(True, "1/1")] * 2, [(e["versioned"], e["step"]) for e in events])
        with patch("builtins.print"):
            result = personas.design_from_chosen_line({NAME: CARD}, NAME, LINE, [LINE], FakeEngine(self.root), self.root)
        preview = self.root / result[NAME]["ref_audio"]
        self.assertEqual("book", json.loads(preview.with_name("meta.json").read_text())["book_id"])
        with patch("builtins.print"):
            explicit = personas.design_from_chosen_line(
                {NAME: CARD}, NAME, LINE, [LINE], FakeEngine(self.root), self.root, book_id="explicit-book")
        explicit_preview = self.root / explicit[NAME]["ref_audio"]
        self.assertEqual("explicit-book", json.loads(explicit_preview.with_name("meta.json").read_text())["book_id"])

    def test_missing_scope_does_not_read_the_working_directory(self):
        with patch.object(vc, "get_candidate_events", return_value=[]) as read:
            bundle = tts_diagnostics.get_tts_diagnostics_bundle()
        read.assert_not_called()
        self.assertEqual([], bundle["sections"]["voice_candidates"]["events"])
        self.assertEqual(2, bundle["schema_version"])
        self.assertEqual("Allowlisted local report. No raw errors, logs, text, paths or endpoints. "
                         "Sharing is separate. Null means unobserved or excluded. "
                         "Private troubleshooting logs remain separate; never publish them without review.",
                         bundle["note"])

    def test_report_keeps_newest_records_right_up_to_both_byte_limits(self):
        event = vc.describe_candidate_transition("delete", {}, {})
        for events in ([], [event] * 50):
            limit = 48000 if not events else 58000 - len(json.dumps(events))
            for extra in (0, 1):
                # Size the projected records exactly. Leave the real bundle builder and redaction in place.
                records = [{"data": "x" * 1500} for _ in range(limit // 1512)]
                remaining = limit + extra - sum(len(json.dumps(r)) for r in records)
                records.insert(0, {"data": "y" * (remaining - 12)})
                self.assertEqual(limit + extra, sum(len(json.dumps(r)) for r in records))
                with patch.object(tts_diagnostics, "_RECORDS", records), \
                     patch.object(tts_diagnostics, "_get_report_record", side_effect=lambda r: r), \
                     patch.object(vc, "get_candidate_events", return_value=events):
                    report = tts_diagnostics.get_tts_diagnostics_bundle(data_dir=self.root)["sections"]["tts"]
                self.assertEqual(extra, report["records_omitted"])
                self.assertEqual(records[extra:], report["records"])

    def test_scope_must_be_explicitly_named_before_either_sink_runs(self):
        with self.assertRaises(TypeError):
            vc.describe_candidate_transition("add", {}, {}, True)
        with patch("builtins.print") as output, self.assertRaises(TypeError):
            vc.record_candidate_transition(self.root, "add", {}, {}, True)
        output.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_absent_malformed_and_non_ascii_identifiers_never_leak(self):
        for value in ("", 17, None, "\ud800"):
            card = {"type": [SECRET], "active_candidate": value}
            with patch("builtins.print") as output:
                vc.record_candidate_transition(self.root, "delete", card, card)
            output.assert_called_once()
            self.assertIn("diff_keys=- dup_audio=0", output.call_args.args[0])
            events = vc.get_candidate_events(self.root)
            self.assertEqual(1, len(events))
            expected = hashlib.sha256(b"\xed\xa0\x80").hexdigest()[:16] if value == "\ud800" else None
            self.assertEqual((expected, expected, "unknown"),
                             (events[0]["active_before"], events[0]["active_after"], events[0]["voice_type"]))
            self.path.unlink()

    def test_only_exact_ids_and_growing_lists_describe_an_append(self):
        for saved_id, active in (("a", "b"), ("b", "a"), (None, None)):
            card = {"active_candidate": active, "candidates": [{"candidate_id": saved_id}]}
            event = vc.describe_candidate_transition("delete", card, {})
            self.assertFalse(event["active_before_in_list"])
        for n in (1, 300):
            before = {"candidates": [{"candidate_id": "old"}] * n, "active_candidate": "old"}
            after = dict(before, candidates=[{"candidate_id": "new"}] * n, seed=42)
            event = vc.describe_candidate_transition(json.loads('"add"'), before, after)
            self.assertEqual(("reused", []), (event["action"], event["active_before_diff_keys"]))
        # An add with an existing ID removes all old rows for that ID.
        event = vc.describe_candidate_transition("add", before, {"candidates": [{"candidate_id": "old"}]})
        self.assertEqual("reused", event["action"])
        self.assertEqual("lora", vc.describe_candidate_transition(
            "delete", {}, {"type": json.loads('"builtin_lora"')})["voice_type"])

    def test_slash_only_is_reserved_for_paths_with_identical_components(self):
        saved = {"ref_audio": "b/wav", "adapter_path": "b/dir", "description": "a/b", "seed": [23]}
        for new in ("a", "z"):
            card = {"ref_audio": new + "/wav", "adapter_path": new + "/dir", "description": "a\\b", "seed": [23]}
            self.assertEqual(["adapter_path:changed", "description:changed", "ref_audio:changed"],
                             vc._get_diff_keys(saved, card))

    def test_tags_name_only_what_makes_another_voice(self):
        """#3658: a rewritten seed or empty field is no reason to save a voice again."""
        saved = {**fixtures.OLD, "candidate_id": "old", "adapter_id": "left-over"}
        card = {**fixtures.OLD, "seed": "7", "default_style": "", "candidates": [saved], "active_candidate": "old"}
        for changes, tags in (({}, []), ({"seed": "8"}, ["seed:changed"]),
                              ({"ref_text": "Not yet."}, ["ref_text:changed"]),
                              ({"character_style": ""}, ["character_style:changed"]),
                              ({"ref_audio": saved["ref_audio"].replace("/", "\\")}, ["ref_audio:sep_only"])):
            with self.subTest(changes):
                before = {**card, **changes}
                after = vc.get_entry_with_current_candidate(before)
                event = vc.describe_candidate_transition("design_archive_previous", before, after)
                self.assertEqual(("appended" if tags else "reused", tags), (event["action"], event["active_before_diff_keys"]))
        del saved["seed"], card["seed"]
        self.assertEqual(["ref_text:changed"], vc._get_diff_keys(saved, {**card, "seed": 8, "ref_text": "Not yet."}))
        self.assertEqual(["seed:removed"], vc._get_diff_keys({**saved, "seed": 7}, card))
        del card["character_style"]
        self.assertEqual(["character_style:removed", "other_key:added"],
                         vc._get_diff_keys(saved, {**card, "default_style": "Calm."}))

    def test_validation_limits_and_canonical_tags(self):
        event = vc.describe_candidate_transition("delete", {}, {})
        self.assertIs(True, vc._is_safe_event(dict(event, count_before=10**12)))
        self.assertIs(False, vc._is_safe_event(dict(event, count_before=10**12 + 1)))
        for step in ("1/0", "2/1", 1):
            try:
                self.assertIs(False, vc._is_safe_event(dict(event, step=step)))
            except TypeError:
                self.fail("The step must be a string before parsing")
        self.assertIs(False, vc._is_safe_event(dict(event, extra=0)))
        tags = sorted(vc._DIFF_TAGS)
        for values, accepted in ((tags[:15], True), (tags[:16], False), (tags[1::-1], False),
                                 ([tags[0], tags[0], tags[1]], False), (tags[:2], True)):
            self.assertIs(accepted, vc._is_safe_event(dict(event, active_before_diff_keys=values)))

    def test_untrusted_schema_substitution_does_not_hide_valid_history(self):
        event = vc.describe_candidate_transition("delete", {}, {})
        broken = {**event, SECRET: 0}
        del broken["step"]
        self.path.write_text(json.dumps(broken) + "\n" + json.dumps(event))
        self.assertEqual([event], tts_diagnostics.get_tts_diagnostics_bundle(
            data_dir=self.root)["sections"]["voice_candidates"]["events"])

    def test_opener_rejects_non_files_and_preserves_flags_on_each_platform(self):
        with self.assertRaisesRegex(OSError, "^Expected a regular file$"):
            vc._open_event_file(self.root, os.O_RDONLY)
        # Some platforms lack one or both optional flags. The opener must
        # retain existing flags even when the caller already requested one.
        for flags in ({}, {"O_NOFOLLOW": 8}, {"O_NONBLOCK": 16}, {"O_NOFOLLOW": 8, "O_NONBLOCK": 16},
                      {"O_NOFOLLOW": 24, "O_NONBLOCK": 16}):
            platform = Mock(spec=["path", "open", *flags], **flags)
            platform.path.lexists.return_value = False
            with patch.object(vc, "os", platform):
                try:
                    for requested in (2, 10):
                        vc._open_event_file(self.path, requested)
                except ArithmeticError:
                    self.fail("Missing optional flags must be harmless")
                except TypeError:
                    self.fail("A missing flag must default to zero")
            mask = flags.get("O_NOFOLLOW", 0) | flags.get("O_NONBLOCK", 0)
            self.assertEqual([(self.path, 2 | mask, 0o600), (self.path, 10 | mask, 0o600)],
                             [call.args for call in platform.open.call_args_list])

    def test_store_reads_one_overflow_byte_and_replaces_in_the_same_directory(self):
        self.assertEqual(128 * 1024, vc._EVENT_BYTES)
        for size in (vc._EVENT_BYTES, 511):
            with patch("builtins.open") as reader, patch.object(vc, "_EVENT_BYTES", size):
                stream = reader.return_value.__enter__.return_value
                stream.read.return_value = b""
                self.assertEqual([], vc.get_candidate_events(self.root))
                stream.read.assert_called_once_with(size + 1)
        event = vc.describe_candidate_transition("delete", {}, {})
        limit = len(json.dumps(event).encode("ascii")) + 1
        with patch.object(vc, "_EVENT_BYTES", limit), patch.object(vc, "file_lock", wraps=file_lock) as lock, \
             patch.object(tempfile, "NamedTemporaryFile", wraps=tempfile.NamedTemporaryFile) as temp:
            vc._append_candidate_events(self.root, [event])
        self.assertEqual(0.2, lock.call_args.kwargs["timeout"])
        self.assertTrue(self.path.is_file())
        self.assertEqual(self.root, temp.call_args.kwargs.get("dir"))
        self.assertEqual(limit, self.path.stat().st_size)
        self.assertEqual([event], vc.get_candidate_events(self.root))

    def test_sequence_ordering_retention_and_validation(self):
        self.assertEqual(1, vc._SEQ_LIMIT // 10**12)
        base_event = vc.describe_candidate_transition("delete", {}, {})
        for seq, accepted in ((None, True), (1, True), (10**12, True), (0, False),
                              (-1, False), (10**12 + 1, False), (True, False), ("1", False)):
            self.assertIs(accepted, vc._is_safe_event(dict(base_event, seq=seq)))
        newer = [dict(base_event, seq=n, stage="add") for n in range(2, 53)]
        vc._append_candidate_events(self.root, newer)
        vc._append_candidate_events(self.root, [dict(base_event, seq=1, stage="delete")])
        events = vc.get_candidate_events(self.root)
        self.assertEqual(list(range(3, 53)), [e["seq"] for e in events])
        self.assertTrue(all(e["stage"] == "add" for e in events))
        # High-seq line prepended before 50 lower-seq lines must still win on read.
        lines = [json.dumps(dict(base_event, seq=53, stage="select_apply"))]
        lines += [json.dumps(e) for e in events]
        lines.append(json.dumps(dict(base_event, seq=None, stage="delete")))
        self.path.write_text("\n".join(lines) + "\n")
        ordered = vc.get_candidate_events(self.root)
        self.assertEqual([*range(5, 54), None], [e["seq"] for e in ordered])

    def test_sequence_counter_limits_and_corruption_fail_safe(self):
        self.assertEqual(32, vc._SEQ_BYTES)
        seq_path = self.root / vc._SEQ_FILE
        for bad_count in (0, -1, True, "1"):
            self.assertIsNone(vc.reserve_candidate_event_seqs(self.root, bad_count))
        self.assertFalse(seq_path.exists())
        with patch.object(tempfile, "NamedTemporaryFile", wraps=tempfile.NamedTemporaryFile) as temp:
            self.assertEqual(1, vc.reserve_candidate_event_seqs(self.root))
        self.assertEqual(self.root, temp.call_args.kwargs.get("dir"))
        self.assertEqual(2, vc.reserve_candidate_event_seqs(self.root))
        self.assertEqual(b"2\n", seq_path.read_bytes())
        self.assertEqual(3, vc.reserve_candidate_event_seqs(self.root, 3))
        self.assertEqual(b"5\n", seq_path.read_bytes())
        for content in (b" \n", b"abc\n", b"-1\n", b"0" * (vc._SEQ_BYTES + 1), b"1" * (vc._SEQ_BYTES + 1), b"\xff\n"):
            seq_path.write_bytes(content)
            self.assertIsNone(vc.reserve_candidate_event_seqs(self.root, 1))
            self.assertEqual(content, seq_path.read_bytes())
        # Empty counter beside a valid hwm recovers above hwm; without hwm it stays fail-closed (#4062).
        seq_path.write_bytes(b"")
        self.assertEqual(6, vc.reserve_candidate_event_seqs(self.root, 1))
        self.assertEqual(b"6\n", seq_path.read_bytes())
        self.assertEqual(b"6\n", (self.root / vc._SEQ_HWM_FILE).read_bytes())
        with tempfile.TemporaryDirectory() as empty_no_hwm:
            no_hwm_root = Path(empty_no_hwm)
            (no_hwm_root / vc._SEQ_FILE).write_bytes(b"")
            self.assertIsNone(vc.reserve_candidate_event_seqs(no_hwm_root, 1))
            self.assertEqual(b"", (no_hwm_root / vc._SEQ_FILE).read_bytes())
        exact_limit = (f"{vc._SEQ_LIMIT - 1}\n").encode("ascii")
        seq_path.write_bytes(exact_limit)
        self.assertIsNone(vc.reserve_candidate_event_seqs(self.root, 2))
        self.assertEqual(exact_limit, seq_path.read_bytes())
        self.assertEqual(vc._SEQ_LIMIT, vc.reserve_candidate_event_seqs(self.root, 1))
        self.assertIsNone(vc.reserve_candidate_event_seqs(self.root, 1))
        with tempfile.TemporaryDirectory() as fresh:
            fresh_root = Path(fresh)
            fresh_seq = fresh_root / vc._SEQ_FILE
            padded = b" " * (vc._SEQ_BYTES - 2) + b"7\n"
            self.assertEqual(vc._SEQ_BYTES, len(padded))
            fresh_seq.write_bytes(padded)
            self.assertEqual(8, vc.reserve_candidate_event_seqs(fresh_root, 1))
            self.assertEqual(b"8\n", fresh_seq.read_bytes())
        with tempfile.TemporaryDirectory() as fresh:
            fresh_root = Path(fresh)
            fresh_seq = fresh_root / vc._SEQ_FILE
            Path(str(fresh_seq) + ".lock").touch()
            real_open = open
            seq_streams = []

            def tracking_open(path, *args, **kwargs):
                if os.fspath(path) == str(fresh_seq):
                    stream = MagicMock()
                    stream.__enter__.return_value = stream
                    stream.__exit__.return_value = False
                    stream.read.return_value = b"9\n"
                    seq_streams.append(stream)
                    return stream
                return real_open(path, *args, **kwargs)

            with patch("builtins.open", side_effect=tracking_open), \
                 patch.object(vc, "file_lock"), patch.object(vc.os.path, "lexists", return_value=True):
                self.assertEqual(10, vc.reserve_candidate_event_seqs(fresh_root, 1))
            self.assertEqual(1, len(seq_streams))
            seq_streams[0].read.assert_called_once_with(vc._SEQ_BYTES + 1)

    def test_batch_helpers_isolate_errors_and_preserve_caller_dicts(self):
        with patch.object(vc, "file_lock") as lock, \
             patch.object(vc, "_append_candidate_events") as append, \
             patch.object(vc, "reserve_candidate_event_seqs") as reserve:
            vc.record_candidate_events(self.root, [], assign_seq=True)
            vc.record_candidate_transitions(self.root, [])
            vc.record_candidate_events(self.root, [{"bad": True}], assign_seq=True)
        lock.assert_not_called()
        append.assert_not_called()
        reserve.assert_not_called()
        with patch.object(vc, "file_lock") as lock:
            vc._append_candidate_events(self.root, [])
        lock.assert_not_called()
        preset = vc.describe_candidate_transition("delete", {}, {}, seq=5)
        with patch.object(vc, "reserve_candidate_event_seqs") as reserve, patch("builtins.print"):
            vc.record_candidate_events(self.root, [preset], assign_seq=True)
        reserve.assert_not_called()
        self.path.unlink()
        unsequenced = vc.describe_candidate_transition("add", {}, {})
        with patch("builtins.print"):
            vc.record_candidate_events(self.root, [preset, unsequenced], assign_seq=True)
        self.assertIsNone(unsequenced["seq"])
        self.assertEqual([(1, "add"), (5, "delete")], [(e["seq"], e["stage"]) for e in vc.get_candidate_events(self.root)])
        orig_describe = vc.describe_candidate_transition
        with patch.object(vc, "describe_candidate_transition",
                          side_effect=[RuntimeError(SECRET), orig_describe("add", {}, {}, seq=6)]), \
             patch("builtins.print"):
            try:
                vc.record_candidate_transitions(self.root, [("delete", {}, {}, False, None, None),
                                                            ("add", {}, {}, False, None, 6)])
            except RuntimeError:
                self.fail("A failing transition in a batch must not drop siblings")
        self.assertEqual([1, 5, 6], [e["seq"] for e in vc.get_candidate_events(self.root)])
        with patch.object(vc, "reserve_candidate_event_seqs", return_value=None), patch("builtins.print"):
            vc.record_candidate_events(self.root, [unsequenced], assign_seq=True)
        self.assertEqual([1, 5, 6, None], [e["seq"] for e in vc.get_candidate_events(self.root)])
        self.path.unlink()
        with patch.object(vc, "reserve_candidate_event_seqs") as reserve, patch("builtins.print"):
            vc.record_candidate_events(self.root, [unsequenced])
            vc.record_candidate_transitions(self.root, [("delete", {}, {}, False, None, None)])
        reserve.assert_not_called()
        self.assertEqual([None, None], [e["seq"] for e in vc.get_candidate_events(self.root)])
        # Multi-event assign_seq starting at odd seq 3 distinguishes + from -, |, ^, <<, >>, **.
        self.path.unlink()
        (self.root / vc._SEQ_FILE).write_bytes(b"2\n")
        with patch("builtins.print"):
            vc.record_candidate_events(self.root, [unsequenced, unsequenced, unsequenced], assign_seq=True)
        self.assertIsNone(unsequenced["seq"])
        self.assertEqual([3, 4, 5], [e["seq"] for e in vc.get_candidate_events(self.root)])
        with self.assertRaises(TypeError):
            vc.record_candidate_events(self.root, [], None)
        with self.assertRaises(TypeError):
            vc.record_candidate_transitions(self.root, [], None)

    def test_duplicate_audio_pairs_skips_malformed_type_and_strings(self):
        rows = [
            {"candidate_id": "a", "type": "clone", "ref_audio": "x.wav"},
            {"candidate_id": "b", "type": "clone", "ref_audio": "x/wav"},
            {"candidate_id": "c", "type": "clone", "ref_audio": "x.wav"},
            {"candidate_id": "d", "ref_audio": "y.wav"},
            {"candidate_id": "e", "type": None, "ref_audio": "y.wav"},
            {"candidate_id": "bad1", "type": [], "ref_audio": "x.wav"},
            {"candidate_id": "bad2", "type": {}, "ref_audio": "x.wav"},
            {"candidate_id": "bad3", "type": 1, "ref_audio": "x.wav"},
            {"candidate_id": "bad4", "type": True, "ref_audio": "x.wav"},
            {"candidate_id": "bad5", "type": "clone", "ref_audio": ["x.wav"]},
            {"candidate_id": ["bad6"], "type": "clone", "ref_audio": "x.wav"},
        ]
        self.assertEqual(2, vc._get_duplicate_audio_pairs(rows))

    def test_save_without_conflicts_does_not_reserve_sequence(self):
        path = self.root / "voice_config.json"
        existing = {NAME: {"active_candidate": NAME}}
        path.write_text(json.dumps(existing))
        with patch_family((generate_personas, elinalise_voice_config), "ensure_book_state", wraps=personas.ensure_book_state) as book_guard, \
             patch.object(elinalise_voice_config, "reserve_candidate_event_seqs") as reserve, \
             patch.object(elinalise_voice_config, "record_candidate_transitions") as record:
            self.assertEqual(existing, personas.save_generated_voice_config(path, existing, existing, [NAME], {}))
        book_guard.assert_not_called()
        reserve.assert_not_called()
        record.assert_not_called()

    def test_merge_skip_busy_seq_lock_emits_unsequenced_without_retrying(self):
        path = self.root / "voice_config.json"
        initial = {NAME: {"candidates": []}}
        current = {NAME: {"candidates": [{"candidate_id": "human"}]}}
        generated = {NAME: {"candidates": [{"candidate_id": "auto"}]}}
        path.write_text(json.dumps(current))
        with file_lock(self.root / vc._SEQ_FILE), \
             patch.object(elinalise_voice_config, "reserve_candidate_event_seqs", wraps=vc.reserve_candidate_event_seqs) as lock_reserve, \
             patch.object(vc, "reserve_candidate_event_seqs", wraps=vc.reserve_candidate_event_seqs) as flush_reserve, \
             patch("builtins.print"):
            personas.save_generated_voice_config(path, generated, initial, [NAME], {})
        self.assertEqual(1, lock_reserve.call_count)
        flush_reserve.assert_not_called()
        events = vc.get_candidate_events(self.root)
        self.assertEqual(1, len(events))
        self.assertIsNone(events[0]["seq"])

    def test_merge_write_failure_does_not_reserve_sequence_or_emit(self):
        path = self.root / "voice_config.json"
        initial = {NAME: {"candidates": []}}
        current = {NAME: {"candidates": [{"candidate_id": "human"}]}}
        generated = {NAME: {"candidates": [{"candidate_id": "auto"}], "description": "new"}}
        path.write_text(json.dumps(current))
        with patch_family((elinalise_voice_config, elinalise_advanced_personas), "_atomic_json_write", side_effect=OSError(SECRET)), \
             patch.object(elinalise_voice_config, "reserve_candidate_event_seqs") as reserve, \
             patch.object(elinalise_voice_config, "record_candidate_transitions") as record:
            with self.assertRaises(OSError):
                personas.save_generated_voice_config(path, generated, initial, [NAME], {})
        reserve.assert_not_called()
        record.assert_not_called()

    def test_unsequenced_events_preserve_arrival_order_and_evict_under_retention(self):
        root = self.root
        config = root / "voice_config.json"
        script = root / "annotated_script.json"
        card = {"type": "clone", "ref_audio": "one.wav", "ref_text": LINE, "description": "Fixture"}
        script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
        config.write_text(json.dumps({NAME: card}))
        api = FastAPI()
        api.include_router(voices.router)
        api.include_router(system.router)
        with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script)), \
             patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(config)), \
             patch.object(system, "DATA_DIR", str(root)), \
             TestClient(api) as client:
            with file_lock(root / vc._SEQ_FILE):
                self.assertEqual(200, client.post(
                    f"/api/voices/{NAME}/candidates",
                    json={"candidate_id": "one", "config": card}).status_code)
            self.assertEqual(200, client.delete(f"/api/voices/{NAME}/candidates/one").status_code)
            events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
            self.assertEqual([("add", 0, 1, None), ("delete", 1, 0, 1)],
                             [(e["stage"], e["count_before"], e["count_after"], e["seq"]) for e in events])
        # Corrupt counter emits 50 unsequenced adds; recovery delete must land at the end and evict oldest.
        with tempfile.TemporaryDirectory() as fresh:
            fresh_root = Path(fresh)
            fresh_config = fresh_root / "voice_config.json"
            fresh_script = fresh_root / "annotated_script.json"
            fresh_script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
            fresh_config.write_text(json.dumps({NAME: card}))
            counter = fresh_root / vc._SEQ_FILE
            counter.write_bytes(b"interrupted\n")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(fresh_script)), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(fresh_config)), \
                 patch.object(system, "DATA_DIR", str(fresh_root)), \
                 TestClient(api) as fresh_client:
                for number in range(50):
                    self.assertEqual(200, fresh_client.post(
                        f"/api/voices/{NAME}/candidates",
                        json={"candidate_id": f"c-{number}", "config": card}).status_code)
                self.assertEqual(b"interrupted\n", counter.read_bytes())
                counter.write_bytes(b"0\n")
                self.assertEqual(200, fresh_client.delete(f"/api/voices/{NAME}/candidates/c-0").status_code)
                events = fresh_client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
            self.assertEqual(50, len(events))
            self.assertEqual(b"1\n", counter.read_bytes())
            self.assertEqual(("add", 1, 2, None),
                             (events[0]["stage"], events[0]["count_before"], events[0]["count_after"], events[0]["seq"]))
            self.assertEqual(("delete", 50, 49, 1),
                             (events[-1]["stage"], events[-1]["count_before"], events[-1]["count_after"], events[-1]["seq"]))

    def test_ordered_events_handles_mixed_unsequenced_out_of_order_and_ties(self):
        base = vc.describe_candidate_transition("add", {}, {})
        mixed = [
            dict(base, stage="add", count_after=1, seq=None),
            dict(base, stage="select_apply", count_after=2, seq=2),
            dict(base, stage="delete", count_after=3, seq=None),
            dict(base, stage="design_save_new", count_after=4, seq=1),
            dict(base, stage="save_merge_skip", count_after=5, seq=1),
        ]
        self.path.write_text("".join(json.dumps(item) + "\n" for item in mixed))
        events = vc.get_candidate_events(self.root)
        self.assertEqual([
            ("add", None),
            ("design_save_new", 1),
            ("save_merge_skip", 1),
            ("select_apply", 2),
            ("delete", None),
        ], [(e["stage"], e["seq"]) for e in events])
        # Late seq=1 arriving after [seq=2, None] lands before seq=2 without pushing seq=2 past None.
        self.path.write_text("".join(json.dumps(item) + "\n" for item in (
            dict(base, stage="select_apply", seq=2),
            dict(base, stage="delete", seq=None),
        )))
        vc._append_candidate_events(self.root, [dict(base, stage="add", seq=1)])
        self.assertEqual([("add", 1), ("select_apply", 2), ("delete", None)],
                         [(e["stage"], e["seq"]) for e in vc.get_candidate_events(self.root)])

    def test_missing_counter_recovers_above_event_watermark_without_event_lock(self):
        root = self.root
        config = root / "voice_config.json"
        script = root / "annotated_script.json"
        card = {"type": "clone", "ref_audio": "one.wav", "ref_text": LINE, "description": "Fixture"}
        script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
        config.write_text(json.dumps({NAME: card}))
        api = FastAPI()
        api.include_router(voices.router)
        api.include_router(system.router)
        counter = root / vc._SEQ_FILE
        with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script)), \
             patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(config)), \
             patch.object(system, "DATA_DIR", str(root)), \
             TestClient(api) as client:
            self.assertEqual(200, client.post(
                f"/api/voices/{NAME}/candidates",
                json={"candidate_id": "first", "config": card}).status_code)
            self.assertEqual(200, client.post(
                f"/api/voices/{NAME}/candidates",
                json={"candidate_id": "second", "config": card}).status_code)
            counter.unlink()
            self.assertEqual(200, client.delete(f"/api/voices/{NAME}/candidates/first").status_code)
            events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
        self.assertEqual([("add", 0, 1, 1), ("add", 1, 2, 2), ("delete", 2, 1, 3)],
                         [(e["stage"], e["count_before"], e["count_after"], e["seq"]) for e in events])
        self.assertEqual(b"3\n", counter.read_bytes())
        # Recover above max across >50 lines and mixed None while event lock is held.
        base = vc.describe_candidate_transition("add", {}, {})
        lines = [json.dumps(dict(base, seq=7))]
        lines += [json.dumps(dict(base, seq=None)) for _ in range(50)]
        lines.append(json.dumps(dict(base, seq=3)))
        self.path.write_text("\n".join(lines) + "\n")
        counter.unlink()
        with file_lock(self.path):
            self.assertEqual(8, vc.reserve_candidate_event_seqs(root))
        self.assertEqual(b"8\n", counter.read_bytes())
        # Watermark at _SEQ_LIMIT refuses overflow without writing counter.
        self.path.write_text(json.dumps(dict(base, seq=vc._SEQ_LIMIT)) + "\n")
        counter.unlink()
        self.assertIsNone(vc.reserve_candidate_event_seqs(root))
        self.assertFalse(counter.exists())
        # All-unsequenced event file starts at 1 in a fresh book.
        with tempfile.TemporaryDirectory() as fresh:
            fresh_root = Path(fresh)
            (fresh_root / vc._EVENT_FILE).write_text(json.dumps(dict(base, seq=None)) + "\n")
            self.assertEqual(1, vc.reserve_candidate_event_seqs(fresh_root))
        # Symlinked event file is refused during watermark recovery.
        if os.name != "nt":
            with tempfile.TemporaryDirectory() as fresh:
                fresh_root = Path(fresh)
                fresh_events = fresh_root / vc._EVENT_FILE
                fresh_counter = fresh_root / vc._SEQ_FILE
                target = fresh_root / "event_target"
                target.write_text(json.dumps(dict(base, seq=42)) + "\n")
                fresh_events.symlink_to(target)
                self.assertEqual(1, vc.reserve_candidate_event_seqs(fresh_root))
                self.assertTrue(fresh_events.is_symlink())
                self.assertEqual(b"1\n", fresh_counter.read_bytes())

    def test_design_preview_events_wait_for_accepted_commit(self):
        root = self.root
        config = root / "voice_config.json"
        script = root / "annotated_script.json"
        card = {"type": "clone", "ref_audio": "one.wav", "ref_text": LINE, "description": "Fixture"}
        initial = {NAME: card}
        script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
        config.write_text(json.dumps(initial))
        original_bytes = config.read_bytes()
        snapshot = get_book_snapshot(root, include_voices=False)
        # Direct design preview without on_transition neither describes nor writes events.
        with patch_family((elinalise_voice_config, elinalise_advanced_personas), "describe_candidate_transition",
                          wraps=vc.describe_candidate_transition) as describe, \
             patch("builtins.print"):
            designed = personas.design_from_chosen_line(
                initial, NAME, LINE, [LINE], FakeEngine(root), root, book_id=snapshot["book_id"], step="1/1")
        describe.assert_not_called()
        self.assertEqual([], vc.get_candidate_events(root))
        self.assertFalse((root / vc._SEQ_FILE).exists())
        # Refused merge (stale book snapshot) emits zero events even when pending_events are collected.
        pending = []
        with patch("builtins.print"):
            designed = personas.design_from_chosen_line(
                initial, NAME, LINE, [LINE], FakeEngine(root), root, book_id=snapshot["book_id"],
                step="1/1", on_transition=pending.append)
        self.assertEqual(2, len(pending))
        self.assertTrue(all(e["seq"] is None for e in pending))
        self.assertEqual([], vc.get_candidate_events(root))
        script.write_text(json.dumps([{"speaker": NAME, "text": "Changed synthetic line."}]))
        with self.assertRaisesRegex(ValueError, "generated voices were not published"):
            personas.save_generated_voice_config(
                str(config), designed, initial, [NAME], {}, book_snapshot=snapshot, pending_events=pending)
        self.assertEqual(original_bytes, config.read_bytes())
        self.assertEqual([], vc.get_candidate_events(root))
        self.assertFalse((root / vc._SEQ_FILE).exists())
        # Unchanged config write (written=False) does not emit pending_events.
        with patch.object(elinalise_voice_config, "reserve_candidate_event_seqs") as reserve, \
             patch.object(elinalise_voice_config, "record_candidate_events") as record:
            personas.save_generated_voice_config(str(config), initial, initial, [NAME], {}, pending_events=pending)
        reserve.assert_not_called()
        record.assert_not_called()
        # Write failure does not reserve sequences or emit pending_events.
        with patch_family((elinalise_voice_config, elinalise_advanced_personas), "_atomic_json_write", side_effect=OSError(SECRET)), \
             patch.object(elinalise_voice_config, "reserve_candidate_event_seqs") as reserve, \
             patch.object(elinalise_voice_config, "record_candidate_events") as record:
            with self.assertRaises(OSError):
                personas.save_generated_voice_config(str(config), designed, initial, [NAME], {},
                                                     pending_events=pending)
        reserve.assert_not_called()
        record.assert_not_called()
        # Concurrent candidate edit skips candidates while committing active_candidate: emit skip plus design_save_new.
        config.write_text(json.dumps({NAME: {**card, "candidates": [{"candidate_id": "human", **card}]}}))
        with patch("builtins.print"):
            personas.save_generated_voice_config(str(config), designed, initial, [NAME], {}, pending_events=pending)
        events = vc.get_candidate_events(root)
        self.assertEqual([("save_merge_skip", "skipped", None, 1),
                          ("design_save_new", "reused", token(designed[NAME]["active_candidate"]), 2)],
                         [(e["stage"], e["action"], e["active_after"], e["seq"]) for e in events])
        self.assertEqual((1, 1), (events[-1]["count_before"], events[-1]["count_after"]))
        # Accepted commit at odd seq_start (3) allocates inside lock, flushes outside lock, preserves caller dicts.
        self.path.unlink()
        config.write_text(json.dumps(initial))
        (root / vc._SEQ_FILE).write_bytes(b"2\n")
        orig_reserve = personas.reserve_candidate_event_seqs
        orig_record = personas.record_candidate_events
        reserve_held = []
        flush_held = []

        def check_lock():
            try:
                with file_lock(config, timeout=0.01):
                    return False
            except TimeoutError:
                return True

        def wrapped_reserve(*args, **kwargs):
            reserve_held.append(check_lock())
            return orig_reserve(*args, **kwargs)

        def wrapped_record(*args, **kwargs):
            flush_held.append(check_lock())
            return orig_record(*args, **kwargs)

        with patch.object(elinalise_voice_config, "reserve_candidate_event_seqs", wrapped_reserve), \
             patch.object(elinalise_voice_config, "record_candidate_events", wrapped_record), \
             patch("builtins.print"):
            personas.save_generated_voice_config(str(config), designed, initial, [NAME], {}, pending_events=pending)
        self.assertEqual([True], reserve_held)
        self.assertEqual([False], flush_held)
        self.assertTrue(all(e["seq"] is None for e in pending))
        events = vc.get_candidate_events(root)
        self.assertEqual([("design_archive_previous", 3), ("design_save_new", 4)],
                         [(e["stage"], e["seq"]) for e in events])
        # Busy sequence lock during accepted design commit emits seq=None without retrying on flush.
        self.path.unlink()
        config.write_text(json.dumps(initial))
        with file_lock(root / vc._SEQ_FILE), \
             patch.object(vc, "reserve_candidate_event_seqs", wraps=vc.reserve_candidate_event_seqs) as flush_reserve, \
             patch("builtins.print"):
            personas.save_generated_voice_config(str(config), designed, initial, [NAME], {}, pending_events=pending)
        flush_reserve.assert_not_called()
        self.assertEqual([("design_archive_previous", None), ("design_save_new", None)],
                         [(e["stage"], e["seq"]) for e in vc.get_candidate_events(root)])
        # New empty file creation (no speaker committed candidate state) writes file and emits zero events.
        self.path.unlink()
        new_path = root / "fresh_voices.json"
        with patch("builtins.print"):
            personas.save_generated_voice_config(str(new_path), {}, {}, [], {}, pending_events=pending[:1])
        self.assertTrue(new_path.is_file())
        self.assertEqual([], vc.get_candidate_events(root))
        # Accepted write without pending_events (default ()) does not reserve sequences or emit.
        config.write_text(json.dumps(initial))
        with patch.object(elinalise_voice_config, "reserve_candidate_event_seqs") as reserve, \
             patch.object(elinalise_voice_config, "record_candidate_events") as record:
            personas.save_generated_voice_config(str(config), designed, initial, [NAME], {})
        reserve.assert_not_called()
        record.assert_not_called()
        # Keyword-only parameter boundaries.
        with self.assertRaises(TypeError):
            personas.design_from_chosen_line(initial, NAME, LINE, [LINE], FakeEngine(root), root,
                                             None, None, None, pending.append)
        with self.assertRaises(TypeError):
            personas.save_generated_voice_config(str(config), initial, initial, [NAME], {}, None, pending)

    def test_stale_counter_restore_and_negative_counter_preserve_latest_events(self):
        root = self.root
        config = root / "voice_config.json"
        script = root / "annotated_script.json"
        card = {"type": "clone", "ref_audio": "one.wav", "ref_text": LINE, "description": "Fixture"}
        script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
        config.write_text(json.dumps({NAME: card}))
        api = FastAPI()
        api.include_router(voices.router)
        api.include_router(system.router)
        counter = root / vc._SEQ_FILE
        hwm = root / vc._SEQ_HWM_FILE
        book_key = os.path.realpath(str(root))
        with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script)), \
             patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(config)), \
             patch.object(system, "DATA_DIR", str(root)), \
             TestClient(api) as client:
            for number in range(51):
                self.assertEqual(200, client.post(
                    f"/api/voices/{NAME}/candidates",
                    json={"candidate_id": f"c-{number}", "config": card}).status_code)
            # Restore counter to 0 with 50 retained events (seq 2..51).
            counter.write_bytes(b"0\n")
            self.assertEqual(200, client.delete(f"/api/voices/{NAME}/candidates/c-0").status_code)
            events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
            self.assertEqual(50, len(events))
            self.assertEqual(list(range(3, 53)), [e["seq"] for e in events])
            self.assertEqual(("delete", 51, 50, 52),
                             (events[-1]["stage"], events[-1]["count_before"], events[-1]["count_after"], events[-1]["seq"]))
            self.assertEqual(b"52\n", counter.read_bytes())
            self.assertTrue(hwm.is_file())
            self.assertEqual(b"52\n", hwm.read_bytes())
            # Restore counter to max - 5 with hwm and in-process watermark removed so JSONL alone floors it.
            hwm.unlink()
            with vc._RESERVED_WATERMARKS_LOCK:
                vc._RESERVED_WATERMARKS.pop(book_key, None)
            counter.write_bytes(b"47\n")
            self.assertEqual(200, client.delete(f"/api/voices/{NAME}/candidates/c-1").status_code)
            events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
            self.assertEqual(b"53\n", counter.read_bytes())
            self.assertTrue(hwm.is_file())
            self.assertEqual(b"53\n", hwm.read_bytes())
            self.assertEqual(("delete", 50, 49, 53),
                             (events[-1]["stage"], events[-1]["count_before"], events[-1]["count_after"], events[-1]["seq"]))
            # Negative counter fails open as unsequenced at tail without modifying counter; later restore continues at 54.
            counter.write_bytes(b"-5\n")
            self.assertEqual(200, client.delete(f"/api/voices/{NAME}/candidates/c-2").status_code)
            self.assertEqual(b"-5\n", counter.read_bytes())
            events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
            self.assertEqual(("delete", 49, 48, None),
                             (events[-1]["stage"], events[-1]["count_before"], events[-1]["count_after"], events[-1]["seq"]))
            self.assertEqual(5, events[0]["seq"])
            counter.write_bytes(b"0\n")
            self.assertEqual(200, client.post(
                f"/api/voices/{NAME}/candidates",
                json={"candidate_id": "c-after", "config": card}).status_code)
            events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
            self.assertEqual(b"54\n", counter.read_bytes())
            self.assertEqual(("add", 48, 49, 54),
                             (events[-1]["stage"], events[-1]["count_before"], events[-1]["count_after"], events[-1]["seq"]))
            self.assertIsNone(events[-2]["seq"])
        # Shorter history restored to 0 must not duplicate or reverse the last two saves.
        with tempfile.TemporaryDirectory() as fresh:
            fresh_root = Path(fresh)
            fresh_config = fresh_root / "voice_config.json"
            fresh_script = fresh_root / "annotated_script.json"
            fresh_script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
            fresh_config.write_text(json.dumps({NAME: card}))
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(fresh_script)), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(fresh_config)), \
                 patch.object(system, "DATA_DIR", str(fresh_root)), \
                 TestClient(api) as client:
                self.assertEqual(200, client.post(
                    f"/api/voices/{NAME}/candidates",
                    json={"candidate_id": "a", "config": card}).status_code)
                self.assertEqual(200, client.post(
                    f"/api/voices/{NAME}/candidates",
                    json={"candidate_id": "b", "config": card}).status_code)
                (fresh_root / vc._SEQ_FILE).write_bytes(b"0\n")
                self.assertEqual(200, client.delete(f"/api/voices/{NAME}/candidates/a").status_code)
                events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
            self.assertEqual([("add", 0, 1, 1), ("add", 1, 2, 2), ("delete", 2, 1, 3)],
                             [(e["stage"], e["count_before"], e["count_after"], e["seq"]) for e in events])
            self.assertEqual(b"3\n", (fresh_root / vc._SEQ_FILE).read_bytes())
        # Sidecar watermark edge cases: exact limit, out-of-range, equal, larger, corrupt, symlink, write failure, mem-only.
        with tempfile.TemporaryDirectory() as fresh:
            fresh_root = Path(fresh)
            f_seq = fresh_root / vc._SEQ_FILE
            f_hwm = fresh_root / vc._SEQ_HWM_FILE
            f_key = os.path.realpath(str(fresh_root))
            f_seq.write_bytes(b"0\n")
            f_hwm.write_bytes(b"9\n")
            self.assertEqual(10, vc.reserve_candidate_event_seqs(fresh_root))
            self.assertEqual(b"10\n", f_seq.read_bytes())
            self.assertTrue(f_hwm.is_file())
            self.assertEqual(b"10\n", f_hwm.read_bytes())
            # Deleting both counter and hwm still honors in-process watermark.
            f_seq.unlink()
            f_hwm.unlink()
            self.assertEqual(11, vc.reserve_candidate_event_seqs(fresh_root))
            self.assertTrue(f_hwm.is_file())
            self.assertEqual(b"11\n", f_hwm.read_bytes())
            # Higher valid hwm floors a reset counter and advances both files.
            f_hwm.write_bytes(b"20\n")
            with vc._RESERVED_WATERMARKS_LOCK:
                vc._RESERVED_WATERMARKS.pop(f_key, None)
            with patch.object(vc, "_atomic_write_bytes", wraps=vc._atomic_write_bytes) as write_bytes:
                self.assertEqual(21, vc.reserve_candidate_event_seqs(fresh_root))
            self.assertEqual(2, write_bytes.call_count)
            self.assertEqual(b"21\n", f_seq.read_bytes())
            self.assertEqual(b"21\n", f_hwm.read_bytes())
            # Direct hwm == _SEQ_LIMIT blocks overflow; hwm > _SEQ_LIMIT is ignored as invalid.
            with tempfile.TemporaryDirectory() as lim:
                lim_root = Path(lim)
                (lim_root / vc._SEQ_FILE).write_bytes(b"0\n")
                (lim_root / vc._SEQ_HWM_FILE).write_bytes(f"{vc._SEQ_LIMIT}\n".encode("ascii"))
                self.assertIsNone(vc.reserve_candidate_event_seqs(lim_root))
                self.assertEqual(b"0\n", (lim_root / vc._SEQ_FILE).read_bytes())
            with tempfile.TemporaryDirectory() as over:
                over_root = Path(over)
                (over_root / vc._SEQ_FILE).write_bytes(b"4\n")
                (over_root / vc._SEQ_HWM_FILE).write_bytes(f"{vc._SEQ_LIMIT + 1}\n".encode("ascii"))
                self.assertEqual(5, vc.reserve_candidate_event_seqs(over_root))
                self.assertEqual(f"{vc._SEQ_LIMIT + 1}\n".encode("ascii"), (over_root / vc._SEQ_HWM_FILE).read_bytes())
            # Corrupt hwm stays untouched and never blocks valid reservations.
            with tempfile.TemporaryDirectory() as bad:
                bad_root = Path(bad)
                (bad_root / vc._SEQ_FILE).write_bytes(b"2\n")
                (bad_root / vc._SEQ_HWM_FILE).write_bytes(b"corrupt\n")
                self.assertEqual(3, vc.reserve_candidate_event_seqs(bad_root))
                self.assertEqual(b"corrupt\n", (bad_root / vc._SEQ_HWM_FILE).read_bytes())
            # hwm write failure is suppressed and still updates counter and in-process watermark.
            with tempfile.TemporaryDirectory() as fail:
                fail_root = Path(fail)
                real_atomic = vc._atomic_write_bytes

                def fail_hwm(r, p, payload):
                    if os.path.basename(p) == vc._SEQ_HWM_FILE:
                        raise OSError(SECRET)
                    return real_atomic(r, p, payload)

                with patch.object(vc, "_atomic_write_bytes", side_effect=fail_hwm):
                    self.assertEqual(1, vc.reserve_candidate_event_seqs(fail_root))
                (fail_root / vc._SEQ_FILE).unlink()
                self.assertEqual(2, vc.reserve_candidate_event_seqs(fail_root))
            # Symlinked hwm and symlinked root (realpath canonicalization) stay safe.
            if os.name != "nt":
                with tempfile.TemporaryDirectory() as sym:
                    sym_root = Path(sym)
                    real_book = sym_root / "book"
                    real_book.mkdir()
                    link_book = sym_root / "book_link"
                    link_book.symlink_to(real_book)
                    self.assertEqual(1, vc.reserve_candidate_event_seqs(real_book))
                    (real_book / vc._SEQ_FILE).unlink()
                    (real_book / vc._SEQ_HWM_FILE).unlink()
                    self.assertEqual(2, vc.reserve_candidate_event_seqs(link_book))
                    target = real_book / "hwm_target"
                    target.write_bytes(b"99\n")
                    hwm_sym = real_book / vc._SEQ_HWM_FILE
                    hwm_sym.unlink()
                    hwm_sym.symlink_to(target)
                    self.assertEqual(3, vc.reserve_candidate_event_seqs(real_book))
                    self.assertTrue(hwm_sym.is_symlink())
                    self.assertEqual(b"99\n", target.read_bytes())
            # Same-process hwm == last skips rewriting hwm; mem watermark alone prevents overflow at _SEQ_LIMIT.
            with tempfile.TemporaryDirectory() as eq:
                eq_root = Path(eq)
                eq_key = os.path.realpath(str(eq_root))
                (eq_root / vc._SEQ_FILE).write_bytes(b"5\n")
                (eq_root / vc._SEQ_HWM_FILE).write_bytes(b"6\n")
                with patch.object(vc, "_atomic_write_bytes", wraps=vc._atomic_write_bytes) as wb:
                    self.assertEqual(7, vc.reserve_candidate_event_seqs(eq_root))
                self.assertEqual(2, wb.call_count)
                (eq_root / vc._SEQ_FILE).write_bytes(b"0\n")
                (eq_root / vc._SEQ_HWM_FILE).write_bytes(b"8\n")
                with vc._RESERVED_WATERMARKS_LOCK:
                    vc._RESERVED_WATERMARKS[eq_key] = 7
                with patch.object(vc, "_atomic_write_bytes", wraps=vc._atomic_write_bytes) as wb:
                    self.assertEqual(9, vc.reserve_candidate_event_seqs(eq_root))
                # last=9 > hwm=8 writes both; verify mem_watermark keeps max even if smaller count ran.
                with vc._RESERVED_WATERMARKS_LOCK:
                    self.assertEqual(9, vc._RESERVED_WATERMARKS[eq_key])
                    vc._RESERVED_WATERMARKS[eq_key] = vc._SEQ_LIMIT
                (eq_root / vc._SEQ_FILE).unlink()
                (eq_root / vc._SEQ_HWM_FILE).unlink()
                self.assertIsNone(vc.reserve_candidate_event_seqs(eq_root))
                self.assertFalse((eq_root / vc._SEQ_FILE).exists())

    def test_lost_counter_with_inflight_writers_and_cross_process_reset(self):
        root = self.root
        config = root / "voice_config.json"
        script = root / "annotated_script.json"
        card = {"type": "clone", "ref_audio": "one.wav", "ref_text": LINE, "description": "Fixture"}
        script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
        config.write_text(json.dumps({NAME: card}))
        api = FastAPI()
        api.include_router(voices.router)
        api.include_router(system.router)
        entered = []
        entered_lock = threading.Lock()
        both_entered = threading.Event()
        release = threading.Event()
        original = voices.record_candidate_transitions

        def delayed(target_root, transitions, **kwargs):
            if transitions[0][0] == "add":
                with entered_lock:
                    entered.append(transitions[0][5])
                    if len(entered) == 2:
                        both_entered.set()
                self.assertTrue(release.wait(timeout=5))
            return original(target_root, transitions, **kwargs)

        with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script)), \
             patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(config)), \
             patch.object(system, "DATA_DIR", str(root)), \
             patch_family(VOICE_ROUTE_MODULES, "record_candidate_transitions", delayed), \
             TestClient(api) as client, \
             ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(client.post, f"/api/voices/{NAME}/candidates",
                                json={"candidate_id": "w1", "config": card})
            second = pool.submit(client.post, f"/api/voices/{NAME}/candidates",
                                 json={"candidate_id": "w2", "config": card})
            try:
                self.assertTrue(both_entered.wait(timeout=5))
                self.assertEqual([1, 2], sorted(entered))
                self.assertEqual(b"2\n", (root / vc._SEQ_FILE).read_bytes())
                # Delete BOTH counter and sidecar while 2 writers are in flight; in-process watermark gives seq 3.
                self.assertTrue((root / vc._SEQ_HWM_FILE).is_file())
                (root / vc._SEQ_FILE).unlink()
                (root / vc._SEQ_HWM_FILE).unlink()
                deleted = client.delete(f"/api/voices/{NAME}/candidates/w1")
                self.assertEqual(200, deleted.status_code)
                events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
                self.assertEqual([("delete", 3)], [(e["stage"], e["seq"]) for e in events])
            finally:
                release.set()
            self.assertEqual(200, first.result(timeout=5).status_code)
            self.assertEqual(200, second.result(timeout=5).status_code)
            events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
        self.assertEqual([1, 2, 3], [e["seq"] for e in events])
        self.assertEqual("delete", events[-1]["stage"])
        # Cross-process counter deletion while subprocess holds an un-flushed seq=1 reservation.
        with tempfile.TemporaryDirectory() as fresh:
            fresh_root = Path(fresh)
            ready = fresh_root / "ready"
            go = fresh_root / "go"
            worker = (
                "from pathlib import Path; import sys, time; "
                "import voice_candidates as vc; "
                "r = Path(sys.argv[1]); "
                "seq = vc.reserve_candidate_event_seqs(r); assert seq == 1; "
                "(r / 'ready').touch(); "
                "deadline = time.monotonic() + 10\n"
                "while not (r / 'go').exists() and time.monotonic() < deadline: time.sleep(0.01)\n"
                "assert (r / 'go').exists()\n"
                "vc.record_candidate_events(r, [vc.describe_candidate_transition('add', {}, {}, seq=seq)])"
            )
            env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
            with subprocess.Popen([sys.executable, "-c", worker, str(fresh_root)], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  stdin=subprocess.DEVNULL, text=True) as proc:
                try:
                    deadline = time.monotonic() + 10
                    while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertTrue(ready.exists())
                    (fresh_root / vc._SEQ_FILE).unlink()
                    self.assertEqual(2, vc.reserve_candidate_event_seqs(fresh_root))
                    with patch("builtins.print"):
                        vc.record_candidate_events(
                            fresh_root, [vc.describe_candidate_transition("delete", {}, {}, seq=2)])
                finally:
                    go.touch()
                _, stderr = proc.communicate(timeout=10)
                self.assertEqual(0, proc.returncode, stderr)
            events = vc.get_candidate_events(fresh_root)
            self.assertEqual([("add", 1), ("delete", 2)], [(e["stage"], e["seq"]) for e in events])
            # Cross-process stale counter restore with hwm removed still recovers above JSONL watermark.
            (fresh_root / vc._SEQ_FILE).write_bytes(b"0\n")
            self.assertTrue((fresh_root / vc._SEQ_HWM_FILE).is_file())
            (fresh_root / vc._SEQ_HWM_FILE).unlink()
            with vc._RESERVED_WATERMARKS_LOCK:
                vc._RESERVED_WATERMARKS.pop(os.path.realpath(str(fresh_root)), None)
            with file_lock(fresh_root / vc._EVENT_FILE):
                self.assertEqual(3, vc.reserve_candidate_event_seqs(fresh_root))
            self.assertEqual(b"3\n", (fresh_root / vc._SEQ_FILE).read_bytes())

    def test_partial_design_merge_emits_committed_and_skipped_events(self):
        root = self.root
        config = root / "voice_config.json"
        script = root / "annotated_script.json"
        base_voice = {"type": "clone", "ref_audio": "one.wav", "ref_text": LINE, "description": "Fixture"}
        starting = {
            **base_voice,
            "candidates": [
                {**base_voice, "candidate_id": "first"},
                {**base_voice, "candidate_id": "second", "ref_audio": "two.wav"},
            ],
            "active_candidate": "first",
        }
        initial = {NAME: starting}
        script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
        config.write_text(json.dumps(initial))
        snapshot = get_book_snapshot(root, include_voices=False)
        pending = []
        with patch("builtins.print"):
            designed = personas.design_from_chosen_line(
                initial, NAME, LINE, [LINE], FakeEngine(root), root,
                book_id=snapshot["book_id"], step="1/1", on_transition=pending.append)
        api = FastAPI()
        api.include_router(voices.router)
        api.include_router(system.router)
        with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script)), \
             patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(config)), \
             patch.object(system, "DATA_DIR", str(root)), \
             TestClient(api) as client:
            selected = client.post(f"/api/voices/{NAME}/candidates/second/select", json={})
            self.assertEqual(200, selected.status_code, selected.text)
            with patch("builtins.print"):
                saved = personas.save_generated_voice_config(
                    str(config), designed, initial, [NAME], {},
                    book_snapshot=snapshot, pending_events=pending)
            events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
        self.assertEqual(3, len(saved[NAME]["candidates"]))
        self.assertEqual("second", saved[NAME]["active_candidate"])
        self.assertTrue(all(e["seq"] is None for e in pending))
        self.assertEqual([
            ("select_archive_previous", 2, 2, 1),
            ("select_apply", 2, 2, 2),
            ("save_merge_skip", 2, 2, 3),
            ("design_archive_previous", 2, 2, 4),
            ("design_save_new", 2, 3, 5),
        ], [(e["stage"], e["count_before"], e["count_after"], e["seq"]) for e in events])
        self.assertEqual(token("second"), events[-1]["active_after"])
        self.assertEqual("appended", events[-1]["action"])
        self.assertEqual("1/1", events[-1]["step"])
        # Partial conflict with no initial candidates preserves human active_candidate and reports count 2.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_script = f_root / "annotated_script.json"
            f_init = {NAME: base_voice}
            f_script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
            f_config.write_text(json.dumps(f_init))
            f_snap = get_book_snapshot(f_root, include_voices=False)
            f_pending = []
            with patch("builtins.print"):
                f_designed = personas.design_from_chosen_line(
                    f_init, NAME, LINE, [LINE], FakeEngine(f_root), f_root,
                    book_id=f_snap["book_id"], step="1/1", on_transition=f_pending.append)
            f_config.write_text(json.dumps({NAME: {**base_voice, "active_candidate": "human"}}))
            with patch("builtins.print"):
                f_saved = personas.save_generated_voice_config(
                    str(f_config), f_designed, f_init, [NAME], {},
                    book_snapshot=f_snap, pending_events=f_pending)
            f_events = vc.get_candidate_events(f_root)
            self.assertEqual(2, len(f_saved[NAME]["candidates"]))
            self.assertEqual("human", f_saved[NAME]["active_candidate"])
            self.assertEqual([("save_merge_skip", 0, 0, 1),
                              ("design_archive_previous", 0, 1, 2),
                              ("design_save_new", 1, 2, 3)],
                             [(e["stage"], e["count_before"], e["count_after"], e["seq"]) for e in f_events])
            self.assertEqual(token("human"), f_events[-1]["active_after"])
        # Concurrent voice type edit reports the actual saved card's voice_type on design_save_new.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_script = f_root / "annotated_script.json"
            f_init = {NAME: {**base_voice, "type": "design"}}
            f_script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
            f_config.write_text(json.dumps(f_init))
            f_snap = get_book_snapshot(f_root, include_voices=False)
            f_pending = []
            with patch("builtins.print"):
                f_designed = personas.design_from_chosen_line(
                    f_init, NAME, LINE, [LINE], FakeEngine(f_root), f_root,
                    book_id=f_snap["book_id"], step="1/1", on_transition=f_pending.append)
            f_config.write_text(json.dumps({NAME: {**f_init[NAME], "type": "custom"}}))
            with patch("builtins.print"):
                f_saved = personas.save_generated_voice_config(
                    str(f_config), f_designed, f_init, [NAME], {},
                    book_snapshot=f_snap, pending_events=f_pending)
            f_events = vc.get_candidate_events(f_root)
            self.assertEqual("custom", f_saved[NAME]["type"])
            self.assertEqual([("design_archive_previous", "design", 1),
                              ("design_save_new", "custom", 2)],
                             [(e["stage"], e["voice_type"], e["seq"]) for e in f_events])
            self.assertIn("type:changed", f_events[-1]["active_before_diff_keys"])
        # Held-out: candidates skips while active_candidate commits -> emit save_merge_skip plus redescribed design_save_new.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            human_list = starting["candidates"] + [{**base_voice, "candidate_id": "human"}]
            f_config.write_text(json.dumps({NAME: {**starting, "candidates": human_list}}))
            with patch("builtins.print"):
                f_saved = personas.save_generated_voice_config(
                    str(f_config), designed, initial, [NAME], {}, pending_events=pending)
            self.assertEqual(human_list, f_saved[NAME]["candidates"])
            self.assertEqual(designed[NAME]["active_candidate"], f_saved[NAME]["active_candidate"])
            self.assertEqual([
                ("save_merge_skip", "skipped", token("first"), token("first"), 2, 3, 1),
                ("design_save_new", "reused", token("first"), token(designed[NAME]["active_candidate"]), 3, 3, 2),
            ], [(e["stage"], e["action"], e["active_before"], e["active_after"],
                 e["count_before"], e["count_after"], e["seq"])
                for e in vc.get_candidate_events(f_root)])
        # Busy seq lock with both skip and committed events emits all three unsequenced in one batch.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text(json.dumps({NAME: {**starting, "active_candidate": "second"}}))
            with file_lock(f_root / vc._SEQ_FILE), \
                 patch.object(vc, "reserve_candidate_event_seqs", wraps=vc.reserve_candidate_event_seqs) as retry, \
                 patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), designed, initial, [NAME], {}, pending_events=pending)
            retry.assert_not_called()
            self.assertEqual([("save_merge_skip", 2, 2, None),
                              ("design_archive_previous", 2, 2, None),
                              ("design_save_new", 2, 3, None)],
                             [(e["stage"], e["count_before"], e["count_after"], e["seq"])
                              for e in vc.get_candidate_events(f_root)])
        # Skip formatting failure in combined batch preserves offset for committed events.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text(json.dumps({NAME: {**starting, "active_candidate": "second"}}))
            real_desc = vc.describe_candidate_transition

            def flake_skip(stage, *args, **kwargs):
                if stage == "save_merge_skip":
                    raise RuntimeError(SECRET)
                return real_desc(stage, *args, **kwargs)

            with patch_family((elinalise_voice_config, elinalise_advanced_personas), "describe_candidate_transition", side_effect=flake_skip), \
                 patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), designed, initial, [NAME], {}, pending_events=pending)
            self.assertEqual([("design_archive_previous", 2), ("design_save_new", 3)],
                             [(e["stage"], e["seq"]) for e in vc.get_candidate_events(f_root)])
        # Brand-new speaker commits with pending_events; non-dict initial speaker removed from current skips only.
        for label, init_map in (("new", {}), ("legacy", {NAME: "old"})):
            with tempfile.TemporaryDirectory() as fresh:
                f_root = Path(fresh)
                f_config = f_root / "voice_config.json"
                f_config.write_text("{}")
                with patch("builtins.print"):
                    personas.save_generated_voice_config(
                        str(f_config), designed, init_map, [NAME], {}, pending_events=pending)
                f_events = vc.get_candidate_events(f_root)
                expected_stages = (["design_archive_previous", "design_save_new"] if label == "new"
                                   else ["save_merge_skip", "save_merge_skip"])
                self.assertEqual(expected_stages, [e["stage"] for e in f_events])
                if label == "new":
                    self.assertEqual(3, f_events[-1]["count_after"])
        # Removed speaker with pending_events emits only save_merge_skip.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text("{}")
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), designed, initial, [NAME], {}, pending_events=pending)
            f_events = vc.get_candidate_events(f_root)
            self.assertTrue(f_events)
            self.assertTrue(all(e["stage"] == "save_merge_skip" for e in f_events))
        # Versioned design: v1 commits while v2 skips; v1 commits while top-level active skips; v1 skips; non-dict versions skips.
        v1 = {**base_voice, "candidates": []}
        v2 = {**base_voice, "ref_audio": "v2.wav", "candidates": []}
        v_init = {NAME: {**base_voice, "active_candidate": "top1", "versions": {"v1": v1, "v2": v2}}}
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text(json.dumps(v_init))
            v_pending = []
            with patch("builtins.print"):
                v_designed = personas.design_from_chosen_line(
                    v_init, NAME, LINE, [LINE], FakeEngine(f_root), f_root,
                    version_id="v1", step="1/1", on_transition=v_pending.append)
            v_designed[NAME]["versions"]["v2"] = {**v2, "description": "auto"}
            # Case A: v2 skipped, v1 commits.
            f_config.write_text(json.dumps({
                NAME: {**v_init[NAME], "versions": {"v1": v1, "v2": {**v2, "description": "human"}}}}))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), v_designed, v_init, [NAME], {}, pending_events=v_pending)
            f_events = vc.get_candidate_events(f_root)
            self.assertEqual([("save_merge_skip", True, 1),
                              ("design_archive_previous", True, 2),
                              ("design_save_new", True, 3)],
                             [(e["stage"], e["versioned"], e["seq"]) for e in f_events])
            self.assertEqual(2, f_events[-1]["count_after"])
            # Case B: v1 skipped with unrelated description write -> only save_merge_skip.
            (f_root / vc._EVENT_FILE).unlink()
            v1_only = copy.deepcopy(v_designed)
            v1_only[NAME]["versions"]["v2"] = copy.deepcopy(v2)
            v1_only[NAME]["description"] = "updated"
            f_config.write_text(json.dumps({
                NAME: {**v_init[NAME], "versions": {"v1": {**v1, "description": "human"}, "v2": v2}}}))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), v1_only, v_init, [NAME], {}, pending_events=v_pending)
            self.assertEqual([("save_merge_skip", True)],
                             [(e["stage"], e["versioned"]) for e in vc.get_candidate_events(f_root)])
            # Case B2: versioned pending batch with candidates skip only and written=True -> only save_merge_skip.
            (f_root / vc._EVENT_FILE).unlink()
            cand_skip_gen = {NAME: {**v_init[NAME], "candidates": [{"candidate_id": "auto"}], "description": "u"}}
            f_config.write_text(json.dumps({
                NAME: {**v_init[NAME], "candidates": [{"candidate_id": "human"}]}}))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), cand_skip_gen, v_init, [NAME], {}, pending_events=v_pending)
            self.assertEqual([("save_merge_skip", False)],
                             [(e["stage"], e["versioned"]) for e in vc.get_candidate_events(f_root)])
            # Case B3: multi-version commit (v2 first) does not misattribute v2 card to design_save_new.
            (f_root / vc._EVENT_FILE).unlink()
            multi_v_init = {NAME: {**base_voice, "versions": {"v2": v2, "v1": v1}}}
            multi_v_gen = {NAME: {**base_voice, "versions": {
                "v2": {**v2, "description": "other", "candidates": [{"candidate_id": "other"}]},
                "v1": v_designed[NAME]["versions"]["v1"],
            }}}
            f_config.write_text(json.dumps(multi_v_init))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), multi_v_gen, multi_v_init, [NAME], {}, pending_events=v_pending)
            f_events = vc.get_candidate_events(f_root)
            self.assertEqual([("design_archive_previous", True), ("design_save_new", True)],
                             [(e["stage"], e["versioned"]) for e in f_events])
            self.assertEqual(v_pending[-1]["active_after"], f_events[-1]["active_after"])
            self.assertEqual(v_pending[-1]["count_after"], f_events[-1]["count_after"])
            # Case C: non-dict versions conflict with written=True -> only save_merge_skip.
            (f_root / vc._EVENT_FILE).unlink()
            f_config.write_text(json.dumps({NAME: {**v_init[NAME], "versions": "bad"}}))
            bad_v_gen = {NAME: {**v_init[NAME], "versions": "new", "description": "updated"}}
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), bad_v_gen, v_init, [NAME], {}, pending_events=v_pending)
            self.assertEqual([("save_merge_skip", True)],
                             [(e["stage"], e["versioned"]) for e in vc.get_candidate_events(f_root)])
            # Case D: v1 commits while top-level active_candidate skips -> both emitted.
            (f_root / vc._EVENT_FILE).unlink()
            v_designed[NAME]["active_candidate"] = "top2"
            f_config.write_text(json.dumps({NAME: {**v_init[NAME], "active_candidate": "human_top"}}))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), v_designed, v_init, [NAME], {}, pending_events=v_pending)
            f_events = vc.get_candidate_events(f_root)
            self.assertEqual([("save_merge_skip", False),
                              ("design_archive_previous", True),
                              ("design_save_new", True)],
                             [(e["stage"], e["versioned"]) for e in f_events])
            self.assertEqual(2, f_events[-1]["count_after"])
        # Multi-speaker save (OTHER first) does not overwrite design_save_new with an unrelated speaker card.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            other_init = {"OTHER": {"type": "clone", "candidates": []}, NAME: starting}
            other_gen = {"OTHER": {"type": "custom", "candidates": [{"candidate_id": "x"}]}, NAME: designed[NAME]}
            f_config.write_text(json.dumps(other_init))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), other_gen, other_init, ["OTHER", NAME], {}, pending_events=pending)
            f_events = vc.get_candidate_events(f_root)
            self.assertEqual([("design_archive_previous", 1), ("design_save_new", 2)],
                             [(e["stage"], e["seq"]) for e in f_events])
            self.assertEqual(pending[-1]["active_after"], f_events[-1]["active_after"])
            self.assertEqual(pending[-1]["count_after"], f_events[-1]["count_after"])
        # Brand-new speaker commits while another speaker skips candidates (written=True, has_skip=True).
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            mix_init = {"OTHER": {"type": "clone", "candidates": []}}
            mix_cur = {"OTHER": {"type": "clone", "candidates": [{"candidate_id": "human"}]}}
            mix_gen = {"OTHER": {"type": "clone", "candidates": [{"candidate_id": "auto"}]}, NAME: designed[NAME]}
            f_config.write_text(json.dumps(mix_cur))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), mix_gen, mix_init, ["OTHER", NAME], {}, pending_events=pending)
            self.assertEqual(["save_merge_skip", "design_archive_previous", "design_save_new"],
                             [e["stage"] for e in vc.get_candidate_events(f_root)])
        # Non-dict replacement skip with written=True suppresses both unversioned and versioned pending_events.
        for label, batch, init_card, gen_card in (
            ("unversioned", pending, starting, {**designed[NAME]}),
            ("versioned", v_pending, {"type": "clone", "versions": {"v1": v1}},
             {"type": "clone", "versions": {"v1": {**v1, "description": "auto"}}}),
        ):
            with tempfile.TemporaryDirectory() as fresh:
                f_root = Path(fresh)
                f_config = f_root / "voice_config.json"
                nd_init = {NAME: init_card, "OTHER": {"description": "old"}}
                nd_cur = {NAME: "legacy", "OTHER": {"description": "old"}}
                nd_gen = {NAME: gen_card, "OTHER": {"description": "new"}}
                f_config.write_text(json.dumps(nd_cur))
                with patch("builtins.print"):
                    personas.save_generated_voice_config(
                        str(f_config), nd_gen, nd_init, [NAME, "OTHER"], {}, pending_events=batch)
                f_events = vc.get_candidate_events(f_root)
                self.assertTrue(f_events, label)
                self.assertTrue(all(e["stage"] == "save_merge_skip" for e in f_events), (label, f_events))
        # Wait: written=False with active_candidate skip and no candidates commit emits only save_merge_skip.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            only_active_gen = {NAME: {**starting, "active_candidate": "third"}}
            f_config.write_text(json.dumps({NAME: {**starting, "active_candidate": "second"}}))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), only_active_gen, initial, [NAME], {}, pending_events=pending)
            self.assertEqual([("save_merge_skip", 1)],
                             [(e["stage"], e["seq"]) for e in vc.get_candidate_events(f_root)])

    def test_seq_reservation_handles_oversized_hwm_and_writes_in_book_dir(self):
        # Oversized hwm file (> _SEQ_BYTES) must fail open and still reserve using seq_path,
        # while writing temporary files in the book directory (never system TMPDIR).
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            seq_path = f_root / vc._SEQ_FILE
            hwm_path = f_root / vc._SEQ_HWM_FILE
            seq_path.write_bytes(b"4\n")
            oversized = b"9" * (vc._SEQ_BYTES + 1)
            hwm_path.write_bytes(oversized)
            with patch.object(tempfile, "NamedTemporaryFile", wraps=tempfile.NamedTemporaryFile) as temp:
                reserved = vc.reserve_candidate_event_seqs(f_root, 2)
            self.assertEqual(5, reserved)
            self.assertEqual(b"6\n", seq_path.read_bytes())
            self.assertEqual(oversized, hwm_path.read_bytes())
            self.assertEqual([f_root], [call.kwargs.get("dir") for call in temp.call_args_list])
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            with patch.object(tempfile, "NamedTemporaryFile", wraps=tempfile.NamedTemporaryFile) as temp:
                reserved = vc.reserve_candidate_event_seqs(f_root, 1)
            self.assertEqual(1, reserved)
            self.assertEqual([f_root, f_root], [call.kwargs.get("dir") for call in temp.call_args_list])

    def test_merge_skip_field_classification_with_json_decoded_keys(self):
        base_voice = {"type": "clone", "ref_audio": "one.wav", "ref_text": LINE, "description": "Fixture"}
        cand_a = {**base_voice, "candidate_id": "a"}
        cand_b = {**base_voice, "candidate_id": "b", "ref_audio": "two.wav"}
        unver_pending = [vc.describe_candidate_transition(
            "design_save_new", {**base_voice, "candidates": [cand_a]},
            {**base_voice, "candidates": [cand_a, cand_b]}, versioned=False, step="1/1")]
        ver_pending = [vc.describe_candidate_transition(
            "design_save_new", {**base_voice, "candidates": [cand_a]},
            {**base_voice, "candidates": [cand_a, cand_b]}, versioned=True, step="1/1")]

        def run_case(init_obj, cur_obj, gen_obj, batch):
            with tempfile.TemporaryDirectory() as fresh:
                f_root = Path(fresh)
                f_config = f_root / "voice_config.json"
                f_config.write_text(json.dumps(cur_obj))
                # Round-trip through json.loads so dict keys are non-interned strings as in production.
                init_dec = json.loads(json.dumps(init_obj))
                gen_dec = json.loads(json.dumps(gen_obj))
                with patch("builtins.print"):
                    personas.save_generated_voice_config(
                        str(f_config), gen_dec, init_dec, list(gen_dec), {}, pending_events=batch)
                return vc.get_candidate_events(f_root)

        # Non-dict / removed speaker skip classification (written=True via OTHER).
        other_init = {"description": "old"}
        other_gen = {"description": "new"}
        base_card = {**base_voice, "candidates": [cand_a], "active_candidate": "a"}
        # Only candidates changed on removed speaker -> suppresses unversioned pending_events.
        ev = run_case(
            {NAME: base_card, "OTHER": other_init},
            {"OTHER": other_init},
            {NAME: {**base_card, "candidates": [cand_a, cand_b]}, "OTHER": other_gen},
            unver_pending,
        )
        self.assertEqual(["save_merge_skip"], [e["stage"] for e in ev])
        # Only active_candidate changed on removed speaker -> emits ONLY save_merge_skip for both batches.
        for batch in (unver_pending, ver_pending):
            ev = run_case(
                {NAME: base_card, "OTHER": other_init},
                {"OTHER": other_init},
                {NAME: {**base_card, "active_candidate": "b"}, "OTHER": other_gen},
                batch,
            )
            self.assertEqual(["save_merge_skip"], [e["stage"] for e in ev])
        # Only versions changed on removed speaker -> emits ONLY save_merge_skip when no speaker committed candidates.
        ev = run_case(
            {NAME: {**base_card, "versions": {"v1": base_voice}}, "OTHER": other_init},
            {"OTHER": other_init},
            {NAME: {**base_card, "versions": {"v1": {**base_voice, "description": "auto"}}}, "OTHER": other_gen},
            unver_pending,
        )
        self.assertEqual(["save_merge_skip"], [e["stage"] for e in ev])

        # Dict-to-dict merge with JSON-decoded non-interned keys.
        # NAME commits candidates while OTHER skips candidates -> has_commit=True emits both.
        ev = run_case(
            {NAME: base_card, "OTHER": base_card},
            {NAME: base_card, "OTHER": {**base_card, "candidates": [cand_b]}},
            {NAME: {**base_card, "candidates": [cand_a, cand_b]},
             "OTHER": {**base_card, "candidates": [cand_a, cand_b]}},
            unver_pending,
        )
        self.assertEqual(["save_merge_skip", "design_save_new"], [e["stage"] for e in ev])
        # NAME skips only candidates (non-interned key) while OTHER writes -> suppresses unversioned batch.
        ev = run_case(
            {NAME: base_card, "OTHER": other_init},
            {NAME: {**base_card, "candidates": [cand_b]}, "OTHER": other_init},
            {NAME: {**base_card, "candidates": [cand_a, cand_b]}, "OTHER": other_gen},
            unver_pending,
        )
        self.assertEqual(["save_merge_skip"], [e["stage"] for e in ev])
        # Non-dict versions conflict (non-interned key) while OTHER writes description -> ONLY save_merge_skip.
        for batch in (unver_pending, ver_pending):
            ev = run_case(
                {NAME: {**base_card, "versions": "old"}, "OTHER": other_init},
                {NAME: {**base_card, "versions": "human"}, "OTHER": other_init},
                {NAME: {**base_card, "versions": "auto"}, "OTHER": other_gen},
                batch,
            )
            self.assertEqual(["save_merge_skip"], [e["stage"] for e in ev])
        # Only active_candidate conflicts on unchanged candidates while OTHER writes -> ONLY save_merge_skip.
        for batch in (unver_pending, ver_pending):
            ev = run_case(
                {NAME: base_card, "OTHER": other_init},
                {NAME: {**base_card, "active_candidate": "human"}, "OTHER": other_init},
                {NAME: {**base_card, "active_candidate": "auto"}, "OTHER": other_gen},
                batch,
            )
            self.assertEqual(["save_merge_skip"], [e["stage"] for e in ev])

    def test_partial_design_redescription_and_combined_sequence_offsets(self):
        base_voice = {"type": "design", "ref_audio": "one.wav", "ref_text": LINE, "description": "Fixture"}
        cand_a = {**base_voice, "candidate_id": "a"}
        cand_b = {**base_voice, "candidate_id": "b", "ref_audio": "two.wav"}
        saved_custom = {
            **base_voice, "type": "custom", "candidates": [cand_a, cand_b], "active_candidate": "b",
        }
        stale_unver = vc.describe_candidate_transition(
            "design_save_new", {**base_voice, "candidates": [cand_a]},
            {**base_voice, "candidates": [cand_a]}, versioned=False, step="2/2")
        stale_ver = vc.describe_candidate_transition(
            "design_save_new", {**base_voice, "candidates": [cand_a]},
            {**base_voice, "candidates": [cand_a]}, versioned=True, step="2/2")

        # 1. Brand-new speaker 1-event batch redescribes from merged[speaker] (kills changed_cards=None and [1]/[+1]).
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text("{}")
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), {NAME: saved_custom}, {}, [NAME], {}, pending_events=[stale_unver])
            ev = vc.get_candidate_events(f_root)
            self.assertEqual(1, len(ev))
            self.assertEqual(("design_save_new", "custom", 2, "2/2"),
                             (ev[0]["stage"], ev[0]["voice_type"], ev[0]["count_after"], ev[0]["step"]))

        # 2. Versioned single-card 1-event batch redescribes from merged[speaker]["versions"][version_id].
        v1_before = {**base_voice, "candidates": [cand_a], "active_candidate": "a"}
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            v_init = {NAME: {**base_voice, "versions": {"v1": v1_before}}}
            v_gen = {NAME: {**base_voice, "versions": {"v1": saved_custom}}}
            f_config.write_text(json.dumps(v_init))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), v_gen, v_init, [NAME], {}, pending_events=[stale_ver])
            ev = vc.get_candidate_events(f_root)
            self.assertEqual(1, len(ev))
            self.assertEqual(("design_save_new", True, "custom", 2, "2/2"),
                             (ev[0]["stage"], ev[0]["versioned"], ev[0]["voice_type"],
                              ev[0]["count_after"], ev[0]["step"]))

        # 3. Cross-branch isolation: unversioned ignores changed_versions; versioned ignores changed_cards.
        lora_card = {**base_voice, "type": "lora", "candidates": [cand_a], "active_candidate": "a"}
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            init_a = {NAME: v1_before, "OTHER": {**base_voice, "versions": {"v1": v1_before}}}
            gen_a = {NAME: saved_custom, "OTHER": {**base_voice, "versions": {"v1": lora_card}}}
            f_config.write_text(json.dumps(init_a))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), gen_a, init_a, [NAME, "OTHER"], {}, pending_events=[stale_unver])
            ev = vc.get_candidate_events(f_root)
            self.assertEqual(("custom", 2), (ev[-1]["voice_type"], ev[-1]["count_after"]))
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            init_b = {
                NAME: {**base_voice, "versions": {"v1": v1_before, "v2": v1_before}},
                "OTHER": {**base_voice, "candidates": []},
            }
            gen_b = {
                NAME: {**base_voice, "versions": {"v1": saved_custom, "v2": saved_custom}},
                "OTHER": lora_card,
            }
            f_config.write_text(json.dumps(init_b))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), gen_b, init_b, [NAME, "OTHER"], {}, pending_events=[stale_ver])
            ev = vc.get_candidate_events(f_root)
            self.assertEqual(("design", 1), (ev[-1]["voice_type"], ev[-1]["count_after"]))

        # 4. Last-event stage gate: non-interned design_save_new redescribes; earlier/later stages do not.
        for stage, expect_type in (
            ("design_save_new", "custom"),
            ("design_archive_previous", "design"),
            ("select_apply", "design"),
        ):
            with tempfile.TemporaryDirectory() as fresh:
                f_root = Path(fresh)
                f_config = f_root / "voice_config.json"
                f_config.write_text(json.dumps({NAME: v1_before}))
                # Round-trip through json.loads so stage string is non-interned.
                batch = json.loads(json.dumps([vc.describe_candidate_transition(
                    stage, v1_before, v1_before, versioned=False, step="1/1")]))
                with patch("builtins.print"):
                    personas.save_generated_voice_config(
                        str(f_config), {NAME: saved_custom}, {NAME: v1_before}, [NAME], {}, pending_events=batch)
                ev = vc.get_candidate_events(f_root)
                self.assertEqual((stage, expect_type), (ev[-1]["stage"], ev[-1]["voice_type"]))

        # 5. Multi-event batch where earlier event has a different step preserves the last event's step.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text(json.dumps({NAME: v1_before}))
            first_ev = vc.describe_candidate_transition(
                "design_archive_previous", v1_before, v1_before, versioned=False, step="1/2")
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), {NAME: saved_custom}, {NAME: v1_before}, [NAME], {},
                    pending_events=[first_ev, stale_unver])
            ev = vc.get_candidate_events(f_root)
            self.assertEqual([("design_archive_previous", "1/2"), ("design_save_new", "2/2")],
                             [(e["stage"], e["step"]) for e in ev])
            self.assertEqual("custom", ev[-1]["voice_type"])

        # 6. Combined batch with 2 skips + 2 commits starting at seq_start=3 checks +, |, ^, -, <<, >> offsets.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            (f_root / vc._SEQ_FILE).write_bytes(b"2\n")
            c_init = {NAME: v1_before, "SKIP_OTHER": v1_before}
            c_cur = {
                NAME: {**v1_before, "active_candidate": "human"},
                "SKIP_OTHER": {**v1_before, "candidates": [cand_b]},
            }
            c_gen = {
                NAME: saved_custom,
                "SKIP_OTHER": {**v1_before, "candidates": [cand_a, cand_b]},
            }
            f_config.write_text(json.dumps(c_cur))
            first_ev = vc.describe_candidate_transition(
                "design_archive_previous", v1_before, v1_before, versioned=False, step="1/2")
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), c_gen, c_init, [NAME, "SKIP_OTHER"], {},
                    pending_events=[first_ev, stale_unver])
            ev = vc.get_candidate_events(f_root)
            self.assertEqual([
                ("save_merge_skip", 3),
                ("save_merge_skip", 4),
                ("design_archive_previous", 5),
                ("design_save_new", 6),
            ], [(e["stage"], e["seq"]) for e in ev])
            self.assertEqual(b"6\n", (f_root / vc._SEQ_FILE).read_bytes())
            self.assertEqual(7, vc.reserve_candidate_event_seqs(f_root))

    def test_partial_merge_candidates_skipped_and_multispeaker_active_skip(self):
        base_voice = {"type": "clone", "ref_audio": "one.wav", "ref_text": LINE, "description": "Fixture"}
        cand_a = {**base_voice, "candidate_id": "first"}
        cand_b = {**base_voice, "candidate_id": "second", "ref_audio": "two.wav"}
        starting = {**base_voice, "candidates": [cand_a, cand_b], "active_candidate": "first"}

        def setup_api(root, stack):
            config = root / "voice_config.json"
            script = root / "annotated_script.json"
            script.write_text(json.dumps([{"speaker": NAME, "text": LINE}]))
            config.write_text(json.dumps({NAME: starting}))
            api = FastAPI()
            api.include_router(voices.router)
            api.include_router(system.router)
            for name, value in (("SCRIPT_PATH", str(script)), ("VOICE_CONFIG_PATH", str(config))):
                stack.enter_context(patch_family(VOICE_ROUTE_MODULES, name, value))
            stack.enter_context(patch.object(system, "DATA_DIR", str(root)))
            return config, stack.enter_context(TestClient(api))

        def run_design(root):
            initial = {NAME: starting}
            snap = get_book_snapshot(root, include_voices=False)
            pending = []
            with patch("builtins.print"):
                designed = personas.design_from_chosen_line(
                    initial, NAME, LINE, [LINE], FakeEngine(root), root,
                    book_id=snap["book_id"], step="1/1", on_transition=pending.append)
            return initial, snap, designed, pending

        def get_diag_events(client):
            resp = client.get("/api/tts/diagnostics")
            self.assertEqual(200, resp.status_code, resp.text)
            return resp.json()["sections"]["voice_candidates"]["events"]

        # 1. Both candidates and active_candidate commit: 0 skips, archive + appended save.
        with tempfile.TemporaryDirectory() as fresh, ExitStack() as stack:
            f_root = Path(fresh)
            f_config, client = setup_api(f_root, stack)
            initial, snap, designed, pending = run_design(f_root)
            with patch("builtins.print"):
                saved = personas.save_generated_voice_config(
                    str(f_config), designed, initial, [NAME], {}, book_snapshot=snap, pending_events=pending)
            events = get_diag_events(client)
            self.assertEqual([
                ("design_archive_previous", "reused", token("first"), token("first"), 2, 2, 1),
                ("design_save_new", "appended", token("first"), token(saved[NAME]["active_candidate"]), 2, 3, 2),
            ], [(e["stage"], e["action"], e["active_before"], e["active_after"],
                 e["count_before"], e["count_after"], e["seq"]) for e in events])

        # 2. Concurrent POST add during design: candidates skips, active_candidate commits.
        with tempfile.TemporaryDirectory() as fresh, ExitStack() as stack:
            f_root = Path(fresh)
            f_config, client = setup_api(f_root, stack)
            initial, snap, designed, pending = run_design(f_root)
            designed_tok = token(designed[NAME]["active_candidate"])
            add_resp = client.post(
                f"/api/voices/{NAME}/candidates",
                json={"candidate_id": "human_added", "config": {**base_voice, "ref_audio": "human.wav"}},
            )
            self.assertEqual(200, add_resp.status_code, add_resp.text)
            with patch("builtins.print"):
                saved = personas.save_generated_voice_config(
                    str(f_config), designed, initial, [NAME], {}, book_snapshot=snap, pending_events=pending)
            self.assertEqual(designed[NAME]["active_candidate"], saved[NAME]["active_candidate"])
            self.assertEqual(["first", "second", "human_added"], [c["candidate_id"] for c in saved[NAME]["candidates"]])
            events = get_diag_events(client)
            self.assertEqual([
                ("add", "appended", token("first"), token("first"), 2, 3, True, 1),
                ("save_merge_skip", "skipped", token("first"), token("first"), 2, 3, True, 2),
                ("design_save_new", "reused", token("first"), designed_tok, 3, 3, True, 3),
            ], [(e["stage"], e["action"], e["active_before"], e["active_after"],
                 e["count_before"], e["count_after"], e["active_before_in_list"], e["seq"]) for e in events])
            self.assertEqual(("1/1", False), (events[-1]["step"], events[-1]["versioned"]))
            # Subsequent select observes the orphaned active_candidate without a hidden transition.
            sel_resp = client.post(f"/api/voices/{NAME}/candidates/first/select", json={})
            self.assertEqual(200, sel_resp.status_code, sel_resp.text)
            after_sel = get_diag_events(client)
            self.assertEqual(("select_archive_previous", designed_tok, False, 3, 4, 4), (
                after_sel[-2]["stage"], after_sel[-2]["active_before"],
                after_sel[-2]["active_before_in_list"], after_sel[-2]["count_before"],
                after_sel[-2]["count_after"], after_sel[-2]["seq"],
            ))

        # 3. Concurrent DELETE of inactive candidate during design: candidates skips, active_candidate commits.
        with tempfile.TemporaryDirectory() as fresh, ExitStack() as stack:
            f_root = Path(fresh)
            f_config, client = setup_api(f_root, stack)
            initial, snap, designed, pending = run_design(f_root)
            designed_tok = token(designed[NAME]["active_candidate"])
            del_resp = client.delete(f"/api/voices/{NAME}/candidates/second")
            self.assertEqual(200, del_resp.status_code, del_resp.text)
            with patch("builtins.print"):
                saved = personas.save_generated_voice_config(
                    str(f_config), designed, initial, [NAME], {}, book_snapshot=snap, pending_events=pending)
            self.assertEqual(designed[NAME]["active_candidate"], saved[NAME]["active_candidate"])
            self.assertEqual(["first"], [c["candidate_id"] for c in saved[NAME]["candidates"]])
            self.assertEqual([
                ("delete", "deleted", token("first"), token("first"), 2, 1, 1),
                ("save_merge_skip", "skipped", token("first"), token("first"), 2, 1, 2),
                ("design_save_new", "reused", token("first"), designed_tok, 1, 1, 3),
            ], [(e["stage"], e["action"], e["active_before"], e["active_after"],
                 e["count_before"], e["count_after"], e["seq"]) for e in get_diag_events(client)])

        # 4. Concurrent DELETE of active candidate during design: both skip -> zero design events.
        with tempfile.TemporaryDirectory() as fresh, ExitStack() as stack:
            f_root = Path(fresh)
            f_config, client = setup_api(f_root, stack)
            initial, snap, designed, pending = run_design(f_root)
            del_resp = client.delete(f"/api/voices/{NAME}/candidates/first")
            self.assertEqual(200, del_resp.status_code, del_resp.text)
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), designed, initial, [NAME], {}, book_snapshot=snap, pending_events=pending)
            self.assertEqual([
                ("delete", "deleted", 1),
                ("save_merge_skip", "skipped", 2),
                ("save_merge_skip", "skipped", 3),
            ], [(e["stage"], e["action"], e["seq"]) for e in get_diag_events(client)])

        # 5. Brand-new speaker without candidates/active_candidate does not emit pending_events on OTHER's active skip.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            init_obj = {NAME: starting}
            cur_obj = {NAME: {**starting, "active_candidate": "human"}}
            gen_obj = {NAME: {**starting, "active_candidate": "auto"}, "OTHER": {"description": "new"}}
            batch = [vc.describe_candidate_transition(
                "design_save_new", starting, {**starting, "active_candidate": "auto"}, versioned=False, step="2/2")]
            f_config.write_text(json.dumps(cur_obj))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), gen_obj, init_obj, [NAME, "OTHER"], {}, pending_events=batch)
            self.assertEqual([("save_merge_skip", 1)],
                             [(e["stage"], e["seq"]) for e in vc.get_candidate_events(f_root)])

        # 6. Brand-new speaker with active_candidate only or candidates only, and active-only non-dict pre-write/non-design stage.
        save_batch = json.loads(json.dumps([
            vc.describe_candidate_transition("design_archive_previous", starting, starting, versioned=False, step="1/2"),
            vc.describe_candidate_transition("design_save_new", starting, starting, versioned=False, step="2/2"),
        ]))
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text("{}")
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), {NAME: {**base_voice, "active_candidate": "only_active"}}, {}, [NAME], {},
                    pending_events=save_batch)
            ev = vc.get_candidate_events(f_root)
            self.assertEqual([("design_save_new", "reused", None, token("only_active"), 0, 0, "2/2", 1)],
                             [(e["stage"], e["action"], e["active_before"], e["active_after"],
                               e["count_before"], e["count_after"], e["step"], e["seq"]) for e in ev])
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text("{}")
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), {NAME: {**base_voice, "candidates": [cand_a]}}, {}, [NAME], {},
                    pending_events=save_batch)
            ev = vc.get_candidate_events(f_root)
            self.assertEqual([("design_archive_previous", "1/2", 1), ("design_save_new", "2/2", 2)],
                             [(e["stage"], e["step"], e["seq"]) for e in ev])
            self.assertEqual((0, 1, None), (ev[-1]["count_before"], ev[-1]["count_after"], ev[-1]["active_after"]))
        # Active-only commit with JSON-decoded keys and non-design_save_new last stage emits only save_merge_skip.
        archive_only = json.loads(json.dumps([
            vc.describe_candidate_transition("design_archive_previous", starting, starting, versioned=False, step="1/2"),
        ]))
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            cur_obj = json.loads(json.dumps({NAME: {**starting, "candidates": [cand_a]}}))
            gen_obj = json.loads(json.dumps({
                NAME: {**starting, "candidates": [cand_a, cand_b, {**base_voice, "candidate_id": "auto"}],
                       "active_candidate": "second"},
            }))
            f_config.write_text(json.dumps(cur_obj))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), gen_obj, json.loads(json.dumps({NAME: starting})), [NAME], {},
                    pending_events=archive_only)
            self.assertEqual([("save_merge_skip", 1)],
                             [(e["stage"], e["seq"]) for e in vc.get_candidate_events(f_root)])
        # Same JSON-decoded active-only commit with non-interned design_save_new emits skip + redescribed save.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            cur_obj = json.loads(json.dumps({NAME: {**starting, "candidates": [cand_a]}}))
            gen_obj = json.loads(json.dumps({
                NAME: {**starting, "candidates": [cand_a, cand_b, {**base_voice, "candidate_id": "auto"}],
                       "active_candidate": "second"},
            }))
            f_config.write_text(json.dumps(cur_obj))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), gen_obj, json.loads(json.dumps({NAME: starting})), [NAME], {},
                    pending_events=save_batch)
            self.assertEqual([
                ("save_merge_skip", "skipped", token("first"), token("first"), 2, 1, 1),
                ("design_save_new", "reused", token("first"), token("second"), 1, 1, 2),
            ], [(e["stage"], e["action"], e["active_before"], e["active_after"],
                 e["count_before"], e["count_after"], e["seq"])
                for e in vc.get_candidate_events(f_root)])
        # Versioned single-card redescription with JSON-decoded non-interned design_save_new stage.
        v_init = {NAME: {**base_voice, "versions": {"v1": {**base_voice, "candidates": [cand_a]}}}}
        v_gen = {NAME: {**base_voice, "versions": {"v1": {**base_voice, "candidates": [cand_a, cand_b]}}}}
        ver_json_batch = json.loads(json.dumps([
            vc.describe_candidate_transition("design_save_new", starting, starting, versioned=True, step="2/2"),
        ]))
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text(json.dumps(v_init))
            v_custom = {NAME: {**base_voice, "versions": {"v1": {**base_voice, "type": "custom", "candidates": [cand_a, cand_b]}}}}
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), v_custom, v_init, [NAME], {}, pending_events=ver_json_batch)
            self.assertEqual([("design_save_new", True, "custom", 2, "2/2")],
                             [(e["stage"], e["versioned"], e["voice_type"], e["count_after"], e["step"])
                              for e in vc.get_candidate_events(f_root)])
        # Unversioned batch with only versioned commit emits zero events; versioned batch with only unversioned commit emits zero events.
        ver_save = [vc.describe_candidate_transition("design_save_new", starting, starting, versioned=True, step="1/1")]
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text(json.dumps(v_init))
            with patch("builtins.print"):
                personas.save_generated_voice_config(str(f_config), v_gen, v_init, [NAME], {}, pending_events=save_batch)
            self.assertEqual([], vc.get_candidate_events(f_root))
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text(json.dumps({NAME: starting}))
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), {NAME: {**starting, "active_candidate": "second"}}, {NAME: starting}, [NAME], {},
                    pending_events=ver_save)
            self.assertEqual([], vc.get_candidate_events(f_root))

    def test_merge_tracking_stage_guards_and_noop_write_skip(self):
        base_voice = {"type": "clone", "ref_audio": "one.wav", "ref_text": LINE, "description": "Fixture"}
        cand_a = {**base_voice, "candidate_id": "first"}
        cand_b = {**base_voice, "candidate_id": "second", "ref_audio": "two.wav"}
        starting = {**base_voice, "candidates": [cand_a, cand_b], "active_candidate": "first"}
        save_batch = [
            vc.describe_candidate_transition("design_archive_previous", starting, starting, versioned=False, step="1/2"),
            vc.describe_candidate_transition("design_save_new", starting, starting, versioned=False, step="2/2"),
        ]

        # Non-candidate field sorting before "active_candidate" must not emit design_save_new.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            init_obj = {NAME: {**starting, "a_note": "old"}}
            gen_obj = {NAME: {**starting, "a_note": "new"}}
            f_config.write_text(json.dumps(init_obj))
            with patch("builtins.print"):
                saved = personas.save_generated_voice_config(
                    str(f_config), gen_obj, init_obj, [NAME], {}, pending_events=save_batch)
            self.assertEqual("new", saved[NAME]["a_note"])
            self.assertEqual([], vc.get_candidate_events(f_root))

        # No-op save against an existing voice_config.json must not rewrite the file.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            f_config.write_text(json.dumps({NAME: starting}))
            with patch("builtins.print"), patch_family((elinalise_voice_config, elinalise_advanced_personas), "_atomic_json_write") as write_mock:
                personas.save_generated_voice_config(
                    str(f_config), copy.deepcopy({NAME: starting}), copy.deepcopy({NAME: starting}),
                    [NAME], {}, pending_events=save_batch)
            write_mock.assert_not_called()
            self.assertEqual([], vc.get_candidate_events(f_root))

        # Single versioned commit preserves non-design_save_new final stages on both sides of string order.
        v_init = {NAME: {**base_voice, "versions": {"v1": {**base_voice, "candidates": [cand_a]}}}}
        v_gen = {NAME: {**base_voice, "versions": {"v1": {**base_voice, "candidates": [cand_a, cand_b]}}}}
        for stage, step in (("design_archive_previous", "1/2"), ("select_apply", None)):
            with tempfile.TemporaryDirectory() as fresh:
                f_root = Path(fresh)
                f_config = f_root / "voice_config.json"
                f_config.write_text(json.dumps(v_init))
                batch = [vc.describe_candidate_transition(stage, starting, starting, versioned=True, step=step)]
                with patch("builtins.print"):
                    personas.save_generated_voice_config(
                        str(f_config), v_gen, v_init, [NAME], {}, pending_events=batch)
                self.assertEqual(
                    [(stage, True, step)],
                    [(e["stage"], e["versioned"], e["step"]) for e in vc.get_candidate_events(f_root)],
                )

        # Unversioned active-only commit with a stage sorting after "design_save_new" emits only save_merge_skip.
        with tempfile.TemporaryDirectory() as fresh:
            f_root = Path(fresh)
            f_config = f_root / "voice_config.json"
            cur_obj = {NAME: {**starting, "candidates": [cand_a]}}
            gen_obj = {
                NAME: {**starting, "candidates": [cand_a, cand_b, {**base_voice, "candidate_id": "auto"}],
                       "active_candidate": "second"},
            }
            f_config.write_text(json.dumps(cur_obj))
            select_batch = [vc.describe_candidate_transition("select_apply", starting, starting, versioned=False)]
            with patch("builtins.print"):
                personas.save_generated_voice_config(
                    str(f_config), gen_obj, {NAME: starting}, [NAME], {}, pending_events=select_batch)
            self.assertEqual(
                [("save_merge_skip", 1)],
                [(e["stage"], e["seq"]) for e in vc.get_candidate_events(f_root)],
            )

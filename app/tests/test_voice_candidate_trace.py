"""Metadata-only diagnostics from the real candidate and persona workflows."""
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from book_state_transaction import get_book_snapshot
from fastapi import FastAPI
from fastapi.testclient import TestClient
import generate_personas as personas
from routers import system, voices
from tests import test_voice_candidates as fixtures
from tests.test_voice_design_count import book
from tests.test_voice_design_text_range import FakeEngine, run_main
import tts_diagnostics
from utils import file_lock
import voice_candidates as vc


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
        (self.root / vc._SEQ_FILE).unlink(missing_ok=True)
        self.assertEqual(1, vc.reserve_candidate_event_seqs(self.root))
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
        with patch.object(personas, "describe_candidate_transition", side_effect=RuntimeError(SECRET)):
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
        with patch.object(personas, "_save_generated_preview", return_value=False), \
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

        with patch.object(voices, "atomic_json_write", side_effect=mutating_write):
            self.assertEqual(200, self.add(fixtures.DESIGNED, "after-copy").status_code)
        self.assertEqual([False], fallback_flags)
        self.assertEqual(3, vc.get_candidate_events(self.config.parent)[-1]["count_after"])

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

        with patch.object(personas, "safe_load_json", read), \
             patch.object(personas, "ensure_book_state", wraps=personas.ensure_book_state) as book_guard, \
             patch.object(personas, "reserve_candidate_event_seqs", reserve), \
             patch.object(personas, "record_candidate_transitions", record), \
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

        with patch.object(voices, "record_candidate_transitions", record), \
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
        with patch.object(voices, "atomic_json_write", side_effect=OSError(SECRET)), \
             patch.object(voices, "reserve_candidate_event_seqs", wraps=vc.reserve_candidate_event_seqs) as reserve:
            with self.assertRaises(OSError):
                self.add(fixtures.DESIGNED, NAME)
        reserve.assert_not_called()
        self.assertEqual([], vc.get_candidate_events(self.config.parent))

    def test_busy_seq_lock_fails_open_without_retrying_on_flush(self):
        root = self.config.parent
        self.config.write_text(json.dumps({"ALICE": fixtures.OLD}))
        with file_lock(root / vc._SEQ_FILE), \
             patch.object(voices, "reserve_candidate_event_seqs", wraps=vc.reserve_candidate_event_seqs) as lock_reserve, \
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
        with patch.object(voices, "_apply_book_voice_update", return_value={"ALICE": fixtures.OLD}) as apply_update:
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
        for content in (b"", b"abc\n", b"-1\n", b"0" * (vc._SEQ_BYTES + 1), b"1" * (vc._SEQ_BYTES + 1), b"\xff\n"):
            seq_path.write_bytes(content)
            self.assertIsNone(vc.reserve_candidate_event_seqs(self.root, 1))
            self.assertEqual(content, seq_path.read_bytes())
        exact_limit = (f"{vc._SEQ_LIMIT - 1}\n").encode("ascii")
        seq_path.write_bytes(exact_limit)
        self.assertIsNone(vc.reserve_candidate_event_seqs(self.root, 2))
        self.assertEqual(exact_limit, seq_path.read_bytes())
        self.assertEqual(vc._SEQ_LIMIT, vc.reserve_candidate_event_seqs(self.root, 1))
        self.assertIsNone(vc.reserve_candidate_event_seqs(self.root, 1))
        padded = b" " * (vc._SEQ_BYTES - 2) + b"7\n"
        self.assertEqual(vc._SEQ_BYTES, len(padded))
        seq_path.write_bytes(padded)
        self.assertEqual(8, vc.reserve_candidate_event_seqs(self.root, 1))
        with patch("builtins.open") as opener:
            stream = opener.return_value.__enter__.return_value
            stream.read.return_value = b"9\n"
            with patch.object(vc, "file_lock"), patch.object(vc.os.path, "lexists", return_value=True):
                self.assertEqual(10, vc.reserve_candidate_event_seqs(self.root, 1))
            stream.read.assert_called_once_with(vc._SEQ_BYTES + 1)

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
        with patch.object(personas, "ensure_book_state", wraps=personas.ensure_book_state) as book_guard, \
             patch.object(personas, "reserve_candidate_event_seqs") as reserve, \
             patch.object(personas, "record_candidate_transitions") as record:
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
             patch.object(personas, "reserve_candidate_event_seqs", wraps=vc.reserve_candidate_event_seqs) as lock_reserve, \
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
        with patch.object(personas, "_atomic_json_write", side_effect=OSError(SECRET)), \
             patch.object(personas, "reserve_candidate_event_seqs") as reserve, \
             patch.object(personas, "record_candidate_transitions") as record:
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
        with patch.object(voices, "SCRIPT_PATH", str(script)), \
             patch.object(voices, "VOICE_CONFIG_PATH", str(config)), \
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
            self.path.unlink()
            counter = root / vc._SEQ_FILE
            counter.write_bytes(b"interrupted\n")
            for number in range(50):
                self.assertEqual(200, client.post(
                    f"/api/voices/{NAME}/candidates",
                    json={"candidate_id": f"c-{number}", "config": card}).status_code)
            self.assertEqual(b"interrupted\n", counter.read_bytes())
            counter.write_bytes(b"0\n")
            self.assertEqual(200, client.delete(f"/api/voices/{NAME}/candidates/c-0").status_code)
            events = client.get("/api/tts/diagnostics").json()["sections"]["voice_candidates"]["events"]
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
        with patch.object(voices, "SCRIPT_PATH", str(script)), \
             patch.object(voices, "VOICE_CONFIG_PATH", str(config)), \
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
        # All-unsequenced event file starts at 1.
        self.path.write_text(json.dumps(dict(base, seq=None)) + "\n")
        self.assertEqual(1, vc.reserve_candidate_event_seqs(root))
        # Symlinked event file is refused during watermark recovery.
        if os.name != "nt":
            target = root / "event_target"
            target.write_text(json.dumps(dict(base, seq=42)) + "\n")
            self.path.unlink()
            self.path.symlink_to(target)
            counter.unlink()
            self.assertEqual(1, vc.reserve_candidate_event_seqs(root))
            self.assertTrue(self.path.is_symlink())
            self.assertEqual(b"1\n", counter.read_bytes())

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
        with patch.object(personas, "describe_candidate_transition",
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
        with patch.object(personas, "reserve_candidate_event_seqs") as reserve, \
             patch.object(personas, "record_candidate_events") as record:
            personas.save_generated_voice_config(str(config), initial, initial, [NAME], {}, pending_events=pending)
        reserve.assert_not_called()
        record.assert_not_called()
        # Write failure does not reserve sequences or emit pending_events.
        with patch.object(personas, "_atomic_json_write", side_effect=OSError(SECRET)), \
             patch.object(personas, "reserve_candidate_event_seqs") as reserve, \
             patch.object(personas, "record_candidate_events") as record:
            with self.assertRaises(OSError):
                personas.save_generated_voice_config(str(config), designed, initial, [NAME], {},
                                                     pending_events=pending)
        reserve.assert_not_called()
        record.assert_not_called()
        # Concurrent candidate edit skips generated candidates: emits ONLY save_merge_skip, not design events.
        config.write_text(json.dumps({NAME: {**card, "candidates": [{"candidate_id": "human", **card}]}}))
        with patch("builtins.print"):
            personas.save_generated_voice_config(str(config), designed, initial, [NAME], {}, pending_events=pending)
        events = vc.get_candidate_events(root)
        self.assertEqual([("save_merge_skip", 1)], [(e["stage"], e["seq"]) for e in events])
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

        with patch.object(personas, "reserve_candidate_event_seqs", wrapped_reserve), \
             patch.object(personas, "record_candidate_events", wrapped_record), \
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
        # New file creation (written=True even when merged == current == {}) still commits pending_events.
        self.path.unlink()
        new_path = root / "fresh_voices.json"
        with patch("builtins.print"):
            personas.save_generated_voice_config(str(new_path), {}, {}, [], {}, pending_events=pending[:1])
        self.assertTrue(new_path.is_file())
        self.assertEqual([("design_archive_previous", 5)],
                         [(e["stage"], e["seq"]) for e in vc.get_candidate_events(root)])
        # Accepted write without pending_events (default ()) does not reserve sequences or emit.
        config.write_text(json.dumps(initial))
        with patch.object(personas, "reserve_candidate_event_seqs") as reserve, \
             patch.object(personas, "record_candidate_events") as record:
            personas.save_generated_voice_config(str(config), designed, initial, [NAME], {})
        reserve.assert_not_called()
        record.assert_not_called()
        # Keyword-only parameter boundaries.
        with self.assertRaises(TypeError):
            personas.design_from_chosen_line(initial, NAME, LINE, [LINE], FakeEngine(root), root,
                                             None, None, None, pending.append)
        with self.assertRaises(TypeError):
            personas.save_generated_voice_config(str(config), initial, initial, [NAME], {}, None, pending)

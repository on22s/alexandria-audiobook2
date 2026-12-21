"""Metadata-only diagnostics from the real candidate and persona workflows."""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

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
        noop = dict(ts="2026-03-04T05:06:07Z", stage="design_archive_previous", action="noop",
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
            "[voice-candidate] stage=design_archive_previous action=appended type=clone "
            f"versioned=True step=2/3 active={token(ID)}->{token(after['active_candidate'])} "
            f"count=1->2 in_list=True diff_keys={','.join(TAGS)} dup_audio=1", flush=True)
        self.assert_private(self.path.read_text())
        events = self.report()
        self.assertEqual([json.loads(self.path.read_text())], events)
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
                {"ts": "2026-01-01T01:02:03Z\n"}, {"stage": None}, {"active_after": []}]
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
        with patch.object(vc, "file_lock", wraps=vc.file_lock) as lock:
            try:
                vc.record_candidate_transition(self.root, "delete", {}, {}, logger=logger)
            except OSError:
                self.fail("A failed live log must still allow the file write")
        self.assertTrue(self.path.is_file())
        self.assertTrue(Path(str(self.path) + ".lock").is_file())
        self.assertIs(False, json.loads(self.path.read_bytes())["versioned"])
        self.assertEqual(str(self.path), lock.call_args.args[0])
        self.assertLess(lock.call_args.kwargs["timeout"], 1)
        self.assertTrue(lock.call_args.kwargs["lock_handle"].closed)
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

    def design(self, version=None):
        config = {NAME: {"versions": {version: DRIFT}} if version else DRIFT}
        with patch("builtins.print") as output:
            result = personas.design_from_chosen_line(config, NAME, LINE, [LINE], FakeEngine(self.root),
                                                       self.root, version_id=version)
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

    def test_concurrent_edits_and_removed_speakers_win(self):
        path = self.root / "voices.json"
        initial = {NAME: {"versions": {SECRET: CARD}}}
        generated = {NAME: {**DRIFT, "versions": {SECRET: DRIFT}}}
        for current in ({NAME: {"candidates": [], "active_candidate": NAME, "versions": {}}}, {}):
            path.write_text(json.dumps(current))
            with patch("builtins.print") as output:
                merged = personas.save_generated_voice_config(path, generated, initial, [NAME], {})
            self.assertEqual(3, output.call_count)
            self.assert_private(str(output.call_args_list))
            for key in ("candidates", "active_candidate", "versions"):
                self.assertEqual(current.get(NAME, {}).get(key), merged.get(NAME, {}).get(key))
            events = self.report()
            self.assertEqual([False, False, True], sorted(e["versioned"] for e in events))
            self.assertTrue(all(e["stage"] == "save_merge_skip" and e["action"] == "skipped" for e in events))
            self.path.unlink()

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
        with patch.object(vc, "_append_candidate_event", side_effect=OSError(SECRET)):
            try:
                self.assertEqual(2, len(self.design()))
            except OSError:
                self.fail("Trace persistence must never interrupt preview generation")
        with patch.object(vc, "describe_candidate_transition", side_effect=RuntimeError(SECRET)):
            self.assertEqual([], self.design())
        self.assertFalse(self.path.exists())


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
        with patch.object(vc, "_append_candidate_event", side_effect=OSError(SECRET)):
            self.exercise()
        self.assertEqual([], vc.get_candidate_events(self.config.parent))

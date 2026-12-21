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
            vc._append_candidate_event(self.root, event)
        self.assertEqual(0.2, lock.call_args.kwargs["timeout"])
        self.assertTrue(self.path.is_file())
        self.assertEqual(self.root, temp.call_args.kwargs.get("dir"))
        self.assertEqual(limit, self.path.stat().st_size)
        self.assertEqual([event], vc.get_candidate_events(self.root))

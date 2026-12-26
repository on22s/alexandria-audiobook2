"""Saved JSON and HTTP bodies must be bounded before the decoder runs (#3891, #4084)."""
import asyncio
from contextlib import ExitStack, contextmanager
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import tests.hypothesis_profile  # noqa: F401 - use the deterministic CI settings
from hypothesis import example, given, strategies as st

import book_state_transaction as books
import cast_list
import casting_catalog
import chunk_status_journal
import config_settings
import core
import generation_checkpoint_deltas
import generation_checkpoint_shards
from json_depth import (CHECKPOINT_MAX_JSON_DEPTH, CONFIG_MAX_JSON_DEPTH, SCRIPT_MAX_JSON_DEPTH, STATE_MAX_JSON_DEPTH,
                        JSONDepthError, check_json_depth, is_json_depth_exceeded, load_bounded, loads_bounded)
from json_metadata import extract_bounded_json_object, safe_load_json
from project_scope_exports import read_book_state_bounded
import review_script
from routers import (casting, editor, preparer, pronunciation_panel, script, scripts_library, system,
                     voice_library, voices)
from script_selection_binding import MalformedSelectionState, _output_proof_values, _read_selection_state
import sound_design_context
from voice_config_store import InvalidVoiceConfigError, read_voice_config


def _nested(depth):
    return "[" * depth + "0" + "]" * depth


def _state(depth):
    return ('{"active_book_id":"prior","extra":' + _nested(depth - 1) + '}').encode()


@contextmanager
def _forbid_decode(raw):
    """Let TestClient and transaction helpers parse their own unrelated JSON."""
    decode = json.loads
    calls = []

    def checked(value, *args, **kwargs):
        if value == raw or value == raw.decode():
            calls.append(True)
            raise AssertionError("the deep document reached json.loads")
        return decode(value, *args, **kwargs)

    with patch.object(json, "loads", checked):
        yield
    if calls:
        raise AssertionError("a reader swallowed the decoder sentinel")


class JsonDepthTests(unittest.TestCase):
    def test_limits_and_fast_path(self):
        self.assertEqual((64, 100, 250), (SCRIPT_MAX_JSON_DEPTH, STATE_MAX_JSON_DEPTH, CONFIG_MAX_JSON_DEPTH))
        for limit in (64, 100, 250):
            for text in (_nested(limit), '{"key":' * limit + '0' + '}' * limit):
                for raw in (text, text.encode(), bytearray(text.encode())):
                    with patch("json_depth._TOKEN", None), patch("json_depth._BYTE_TOKEN", None):
                        self.assertEqual(json.loads(raw), loads_bounded(raw, max_depth=limit))
                    with self.assertRaises(JSONDepthError):
                        loads_bounded(raw, max_depth=limit - 1)
        self.assertFalse(is_json_depth_exceeded({"a": [()]}, 3))
        self.assertTrue(is_json_depth_exceeded({"a": [()]}, 2))
        self.assertFalse(is_json_depth_exceeded([{}] * 1000, 2))

    @given(text=st.text(alphabet='"\t\r\n\\{}[]字é🙂', max_size=80),
           depth=st.integers(min_value=2, max_value=65))
    @example(text='\\', depth=65)
    @example(text='\\"[' * 90, depth=6)
    @example(text='"}][{\\\\"' * 90, depth=32)
    def test_quoted_keys_values_and_siblings_have_exact_depth(self, text, depth):
        # The escaped string comes before the deep branch. A missed closing
        # quote would hide that branch. Shallow siblings force the full scan.
        key = json.dumps(text, ensure_ascii=False)
        payload = '{"first":' + key + ',' + key + ':' + _nested(depth - 1) + ',"wide":[' + '0,' * 8 + '0]}'
        for raw in (payload, payload.encode(), payload.encode("utf-8-sig")):
            self.assertEqual(json.loads(raw), loads_bounded(raw, max_depth=depth))
            with self.assertRaises(JSONDepthError):
                loads_bounded(raw, max_depth=depth - 1)

    def test_wide_encodings_and_malformed_input(self):
        # These non-ASCII code points contain structural bytes in UTF-16/32.
        text = '["ĢśŜŽ",' + _nested(100) + ']'
        for encoding in ("utf-16", "utf-32", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"):
            raw = text.encode(encoding)
            self.assertEqual(json.loads(raw), loads_bounded(raw, max_depth=101))
            with self.assertRaises(JSONDepthError):
                loads_bounded(raw)
        with self.assertRaises(json.JSONDecodeError):
            loads_bounded('"' + '\\"' * 5000 + "[" * 200)
        with self.assertRaises(JSONDepthError):
            check_json_depth("]" * 1000 + "[" * 101)
        with self.assertRaises(json.JSONDecodeError):
            loads_bounded('\ufeff{}')
        with self.assertRaises(UnicodeDecodeError):
            loads_bounded(b'"\xff"')

    def test_decoder_hooks_streams_and_byte_limits(self):
        raw = '{"字":1.5,"字":3.5}'.encode()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            path.write_bytes(raw)
            for source in (path, StringIO(raw.decode()), BytesIO(raw)):
                self.assertEqual([("字", "1.5"), ("字", "3.5")],
                                 load_bounded(source, max_bytes=len(raw), object_pairs_hook=list, parse_float=str))
                if source != path:
                    source.seek(0)
                with self.assertRaisesRegex(ValueError, "byte limit"):
                    load_bounded(source, max_bytes=len(raw) - 1)
        stream = BytesIO(b" " * 10000)
        with self.assertRaises(ValueError):
            load_bounded(stream, max_bytes=12)
        self.assertEqual(13, stream.tell())

    def test_free_form_paste_checks_each_candidate_from_its_own_opening_brace(self):
        preface = 'Here is {a label} and an unmatched quote " '
        self.assertEqual({"name": "A"}, extract_bounded_json_object(preface + '{"name":"A"}'))
        self.assertIsNone(extract_bounded_json_object('[{"name":"A"}]'))
        raw = b'{"extra":' + _nested(2000).encode() + b'}'
        with _forbid_decode(raw):
            self.assertIsNone(extract_bounded_json_object(preface + raw.decode() + ' {"name":"B"}'))
        with patch("utils.EXTRACT_JSON_OBJECT_WORK_BUDGET", 30):
            self.assertIsNone(extract_bounded_json_object('text {bad} {"name":"A"}'))

    def test_extreme_depth_never_reaches_decoder(self):
        with patch.object(json, "loads", side_effect=AssertionError("decoder ran")) as decode:
            for depth in (2_000, 10_000, 65_000):
                for text in (_nested(depth), '{"a":' * depth + '0' + '}' * depth):
                    for raw in (text, text.encode(), bytearray(text.encode())):
                        with self.assertRaises(JSONDepthError):
                            loads_bounded(raw, max_depth=250)
            decode.assert_not_called()


class SavedDepthTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_book_selection_and_snapshot_refuse_before_decode_or_publish(self):
        path = self.root / "state.json"
        path.write_bytes(_state(100))
        for loaded in (read_book_state_bounded(self.root), _read_selection_state(self.root, required=True),
                       books._loads_snapshot_json(path.read_bytes(), label="Book state")):
            self.assertEqual("prior", loaded["active_book_id"])
        source = self.root / "source.txt"
        source.write_text("Synthetic input.", encoding="utf-8")
        for depth in (101, 2000, 10000, 65000):
            raw = _state(depth)
            path.write_bytes(raw)
            with _forbid_decode(raw):
                with self.assertRaises(JSONDepthError):
                    read_book_state_bounded(self.root)
                with self.assertRaises(MalformedSelectionState):
                    _read_selection_state(self.root, required=True)
                with self.assertRaisesRegex(ValueError, "too deeply nested"):
                    books.get_book_snapshot(str(self.root), allow_missing_script=True)
                with self.assertRaises(MalformedSelectionState):
                    books.apply_book_input_selection(str(self.root), str(source), "new")
                with self.assertRaisesRegex(ValueError, "too deeply nested"):
                    chunk_status_journal._decode_json(raw, "snapshot")
                self.assertIsNone(_output_proof_values(raw)[1])
            self.assertEqual(raw, path.read_bytes())
            self.assertFalse((self.root / books.JOURNAL).exists())

    def test_script_and_voice_validation_keep_the_callers_status(self):
        for expected, limit, make in ((list, 64, lambda n: _nested(n).encode()), (dict, 100, _state)):
            scripts_library.validate_book_json_bytes(make(limit), expected, 400, "Saved")
            for status in (400, 409, 422):
                raw = make(limit + 1)
                with _forbid_decode(raw), self.assertRaises(HTTPException) as refused:
                    scripts_library.validate_book_json_bytes(raw, expected, status, "Saved")
                self.assertEqual(status, refused.exception.status_code)
        with patch.object(json, "loads", side_effect=RecursionError), self.assertRaises(HTTPException) as refused:
            scripts_library.validate_book_json_bytes(b"[]", list, 409, "Saved")
        self.assertEqual(409, refused.exception.status_code)

    def test_config_and_voice_files_use_different_limits(self):
        path = self.root / "voice_config.json"
        path.write_bytes(_state(100))
        self.assertEqual("prior", read_voice_config(path)["active_book_id"])
        raw = _state(101)
        path.write_bytes(raw)
        with _forbid_decode(raw):
            with self.assertRaises(InvalidVoiceConfigError):
                read_voice_config(path)
            with self.assertRaises(RecursionError):
                safe_load_json(path, {}, raise_on_recursion=True)
            self.assertEqual({}, safe_load_json(path, {}, record_diagnostics=False))
            self.assertEqual({"ok": True}, safe_load_json(path, {}, content=b'{"ok":true}'))
        path = self.root / "config.json"
        path.write_bytes(_state(250))
        self.assertFalse(config_settings.load_app_config_result(str(path)).needs_backup)
        raw = _state(251)
        path.write_bytes(raw)
        with _forbid_decode(raw):
            self.assertTrue(config_settings.load_app_config_result(str(path)).needs_backup)
        self.assertEqual(raw, path.read_bytes())
        manifest = self.root / "manifest.json"
        legacy = ('[{"id":"keep","notes":' + '{"a":' * 130 + '1' + '}' * 130 + '}]').encode()
        manifest.write_bytes(legacy)
        self.assertEqual(["keep"], [row["id"] for row in core._load_manifest(str(manifest))])
        too_deep = ('[{"id":"keep","notes":' + '{"a":' * 250 + '1' + '}' * 250 + '}]').encode()
        manifest.write_bytes(too_deep)
        with _forbid_decode(too_deep), self.assertRaises(RecursionError):
            core._load_manifest(str(manifest))

    def test_checkpoint_headers_and_cast_are_checked_before_parsing(self):
        path = self.root / "checkpoint.json"
        raw = _state(CHECKPOINT_MAX_JSON_DEPTH + 1)
        path.write_bytes(raw)
        with _forbid_decode(raw):
            for load in (generation_checkpoint_shards.load_generation_shard_checkpoint,
                         generation_checkpoint_deltas.load_generation_checkpoint_document,
                         generation_checkpoint_deltas.get_generation_checkpoint_snapshot):
                with self.assertRaises(JSONDepthError):
                    load(path)
        with patch.object(json.JSONDecoder, "raw_decode", side_effect=AssertionError("decoder ran")):
            with self.assertRaises(JSONDepthError):
                cast_list.parse_cast_list(raw.decode())

    def test_switch_refuses_deep_active_state_and_saved_script_without_writes(self):
        saved = self.root / "scripts"
        saved.mkdir()
        active = self.root / "annotated_script.json"
        state = self.root / "state.json"
        incoming = saved / "next.json"
        active.write_bytes(b'[{"text":"Keep this."}]')
        api = FastAPI()
        api.include_router(scripts_library.router)
        with (patch.multiple(scripts_library, DATA_DIR=str(self.root), SCRIPTS_DIR=str(saved),
                             SCRIPT_PATH=str(active), VOICE_CONFIG_PATH=str(self.root / "voice_config.json"),
                             CHUNKS_PATH=str(self.root / "chunks.json")),
              patch.multiple(core, DATA_DIR=str(self.root), SCRIPTS_DIR=str(saved)),
              TestClient(api, raise_server_exceptions=False) as client):
            for bad, raw, status in ((state, _state(10000), 409), (incoming, _nested(65).encode(), 400)):
                state.write_bytes(b'{"active_book_id":"prior"}')
                incoming.write_bytes(b'[{"text":"New."}]')
                bad.write_bytes(raw)
                before = {p: p.read_bytes() for p in (state, active, incoming)}
                with _forbid_decode(raw):
                    response = client.post("/api/scripts/load", json={"name": "next"})
                    self.assertEqual(status, response.status_code, response.text)
                    self.assertNotIn(str(self.root), response.text)
                self.assertEqual(before, {p: p.read_bytes() for p in before})
                self.assertFalse((self.root / books.JOURNAL).exists())

    def test_export_readiness_refuses_deep_files_before_scheduling(self):
        api = FastAPI()
        api.include_router(editor.router)
        script_path = self.root / "annotated_script.json"
        voices = self.root / "voice_config.json"
        with (patch.multiple(editor, DATA_DIR=str(self.root), SCRIPT_PATH=str(script_path)),
              patch.object(editor, "schedule_claimed_background_task") as schedule,
              TestClient(api, raise_server_exceptions=False) as client):
            with patch.object(editor.MasteringOptions, "model_validate_json", side_effect=AssertionError) as decode:
                response = client.get("/api/export_chapters/preview", params={"mastering": _nested(65)})
                self.assertEqual(422, response.status_code, response.text)
                decode.assert_not_called()
            for file, raw in ((script_path, _nested(65).encode()), (voices, _state(101))):
                script_path.write_bytes(b"[]")
                voices.write_bytes(b"{}")
                file.write_bytes(raw)
                for path in ("/api/merge_m4b", "/api/export_chapters"):
                    with self.subTest(file=file.name, path=path), _forbid_decode(raw):
                        response = client.post(path, json={"require_ready": True})
                        self.assertEqual(409, response.status_code, response.text)
                        self.assertEqual(raw, file.read_bytes())
                        schedule.assert_not_called()

    def test_shared_readers_and_pronunciation_editor_refuse_deep_documents(self):
        api = FastAPI()
        api.include_router(pronunciation_panel.router)
        path = self.root / "shared.json"
        with (patch.object(pronunciation_panel.pronunciation, "get_pronunciation_path", return_value=str(path)),
              TestClient(api, raise_server_exceptions=False) as client):
            for depth in (101, 1800, 65000):
                raw = _state(depth)
                path.write_bytes(raw)
                with self.subTest(depth=depth), _forbid_decode(raw):
                    self.assertIsNone(preparer._read_manifest_volume_keys(str(path), "book.zip"))
                    if depth == 65000:  # This file exceeds the existing 64 KiB byte cap first.
                        with self.assertRaisesRegex(ValueError, "meta.json is too large"):
                            casting_catalog._read_meta(path)
                    else:
                        with self.assertRaises(JSONDepthError):
                            casting_catalog._read_meta(path)
                    with self.assertRaises(casting_catalog.CastingMarksCorrupt):
                        casting_catalog._load_marks_document(path)
                    self.assertEqual(422, client.get("/api/pronunciation").status_code)
                    response = client.post("/api/pronunciation/save", json={"revision": "0" * 64, "names": {}})
                    self.assertEqual(422, response.status_code, response.text)
                    self.assertEqual(raw, path.read_bytes())

    def test_routes_refuse_deep_files_and_request_bodies_before_decoding(self):
        api = FastAPI()
        api.add_exception_handler(core.AppError, core.handle_app_error)
        for router in (script, editor, scripts_library, system, preparer, pronunciation_panel):
            api.include_router(router.router)
        with TestClient(api, raise_server_exceptions=False) as client:
            for path, limit, status in (("/api/config", 250, 400), ("/api/config/preview", 250, 400),
                                        ("/api/tts/recovery/clear", 250, 422),
                                        ("/api/chunks/0", 64, 422), ("/api/scripts/load", 64, 422)):
                raw = _state(limit + 1)
                with self.subTest(path=path), _forbid_decode(raw):
                    response = client.post(path, content=raw, headers={"Content-Type": "application/json"})
                    self.assertEqual(status, response.status_code, response.text)
                    self.assertNotIn("prior", response.text)
                    if path == "/api/tts/recovery/clear":
                        self.assertNotIn("Settings contain", response.text)
            raw = _state(2000)
            with _forbid_decode(raw):
                for path in ("/api/preparer/start", "/api/preparer/batch/upload_start"):
                    response = client.post(path, data={"config_json": raw.decode()})
                    self.assertEqual(422, response.status_code, response.text)
                    self.assertNotIn("prior", response.text)
            active = self.root / "annotated_script.json"
            raw = ('[{"text":"Hello.","extra":' + _nested(63) + '}]').encode()
            active.write_bytes(raw)
            with patch.object(script, "DATA_DIR", str(self.root)), patch.object(script, "SCRIPT_PATH", str(active)):
                with _forbid_decode(raw):
                    response = client.get("/api/annotated_script")
                    self.assertEqual(409, response.status_code, response.text)
                active.write_bytes(b'[{"text":"Hello."}]')
                with patch.object(script, "MAX_SCRIPT_BYTES", 4):
                    self.assertEqual(409, client.get("/api/annotated_script").status_code)
                self.assertEqual(200, client.get("/api/annotated_script").status_code)

    def test_every_script_within_the_limit_can_resume_its_checkpoint(self):
        for depth in (3, 60, 61, SCRIPT_MAX_JSON_DEPTH):
            row = {"speaker": "Ann", "text": "Hello.", "extra": json.loads(_nested(depth - 2))}
            review_script._loads_bounded_json(json.dumps([row]))
            path = self.root / f"checkpoint{depth}.json"
            writer = generation_checkpoint_deltas.GenerationCheckpointDeltas(path, reset=True)
            for rows in ([], [row], [row, row]):
                writer.save_checkpoint({"all_corrected": rows, "batch": len(rows)})
            with self.subTest(depth=depth):
                self.assertEqual([row, row], review_script._load_bounded_checkpoint_document(str(path))["all_corrected"])

    def test_a_deep_book_file_answers_409_and_keeps_non_depth_damage_separate(self):
        import app as app_module
        saved, state, config = self.root / "scripts", self.root / "state.json", self.root / "voice_config.json"
        saved.mkdir()
        script_path = self.root / "annotated_script.json"
        script_path.write_bytes(b'[{"speaker":"Ann","text":"Hello.","instruct":""}]')
        (saved / "next.json").write_bytes(script_path.read_bytes())
        paths = {"DATA_DIR": str(self.root), "SCRIPTS_DIR": str(saved), "SCRIPT_PATH": str(script_path),
                 "VOICE_CONFIG_PATH": str(config), "VOICE_LIBRARY_PATH": str(self.root / "voice_library.json")}
        api = FastAPI()
        api.exception_handlers.update(app_module.app.exception_handlers)
        persona = json.dumps({"description": "A warm steady adult voice.", "ref_text": "Hello."})
        suggestion = {"adapter_id": "warm", "book_id": "prior"}
        requests = [(state, "GET", "/api/voice_library", None), (state, "DELETE", "/api/scripts/next", None),
                    (state, "GET", "/api/review/checkpoints", None),
                    (state, "POST", "/api/suggest_voices/apply",
                     {"character": "Ann", "cast": "main", "suggestion": suggestion}),
                    (state, "POST", "/api/suggest_voices/apply_bulk",
                     {"cast": "main", "suggestions": {"Ann": suggestion}}),
                    (state, "POST", "/api/voice_config/seed_unseeded",
                     {"revision": "0" * 64, "book_token": "0" * 64}),
                    (config, "POST", "/api/persona/recover", {"speaker": "Ann", "persona_json": persona})]
        with ExitStack() as stack:
            for module in (core, scripts_library, voice_library, voices, script, casting, editor):
                if module is not core:
                    api.include_router(module.router)
                stack.enter_context(patch.multiple(module, **{k: v for k, v in paths.items() if hasattr(module, k)}))
            client = stack.enter_context(TestClient(api, raise_server_exceptions=False))
            for target, method, url, body in requests:
                for depth in (101, 2000, 65000):
                    state.write_bytes(b'{"active_book_id":"prior"}')
                    config.write_bytes(b'{"Ann":{"type":"custom","voice":"Serena"}}')
                    target.write_bytes(_state(depth))
                    before = {p: p.read_bytes() for p in self.root.rglob("*.json")}
                    with self.subTest(url=url, depth=depth):
                        response = client.request(method, url, json=body)
                        self.assertEqual(409, response.status_code, response.text)
                        self.assertTrue(response.json()["message_key"])
                        self.assertNotIn(str(self.root), response.text)
                        self.assertEqual(before, {p: p.read_bytes() for p in before})

        # Non-depth MalformedSelectionState and InvalidVoiceConfigError stay unhandled (500).
        check_api = FastAPI()
        check_api.exception_handlers.update(app_module.app.exception_handlers)

        @check_api.get("/bad-state")
        def _bad_state():
            raise MalformedSelectionState("broken") from json.JSONDecodeError("x", "{", 0)

        @check_api.get("/bad-voice")
        def _bad_voice():
            raise InvalidVoiceConfigError("broken") from json.JSONDecodeError("x", "{", 0)

        @check_api.get("/deep-voice")
        def _deep_voice():
            raise InvalidVoiceConfigError("deep") from JSONDepthError("too deep")

        with TestClient(check_api, raise_server_exceptions=False) as client:
            self.assertEqual(500, client.get("/bad-state").status_code)
            self.assertEqual(500, client.get("/bad-voice").status_code)
            self.assertEqual(409, client.get("/deep-voice").status_code)

    def test_a_client_that_leaves_during_the_body_is_no_server_failure(self):
        api, sent = FastAPI(), []
        api.include_router(system.router)

        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": "/api/config", "raw_path": b"/api/config", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"), (b"content-length", b"10")],
                 "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80)}
        asyncio.run(api(scope, receive, send))
        self.assertEqual(400, sent[0]["status"])

    def test_the_depth_error_is_both_kinds_that_readers_already_refuse(self):
        for kind in (ValueError, RecursionError):
            with self.assertRaises(kind):
                loads_bounded(_nested(101))

    def test_sound_design_context_uses_script_depth_limit(self):
        (self.root / "state.json").write_bytes(b'{"active_book_id":"book"}')
        raw = ('[{"speaker":"Ann","text":"Hello.","extra":' + _nested(SCRIPT_MAX_JSON_DEPTH - 1) + '}]').encode()
        (self.root / "annotated_script.json").write_bytes(raw)
        (self.root / "chunks.json").write_bytes(b"[]")
        with (patch.object(sound_design_context, "is_scope_admitted", return_value=True),
              _forbid_decode(raw),
              self.assertRaises(JSONDepthError)):
            sound_design_context.capture_sound_design_context(self.root)

    def test_cast_label_keeps_deep_prose_and_rejects_encoded_deep_arrays(self):
        for label in ("[" * 65 + "label", "Role " + "[" * 65, "[" * 65 + "0" + "]" * 64,
                      "[" * 65 + "0" + "]" * 65 + " note", "[" * 65 + "NaN" + "]" * 65):
            with self.subTest(label=label[:24]):
                self.assertEqual({"name": label}, cast_list._get_cast_label(label))
        for encoded in ("[" * 65 + "0" + "]" * 65, " " + "[" * 120 + '{"a":1}' + "]" * 120):
            with self.subTest(encoded=encoded[:24]), self.assertRaisesRegex(ValueError, "encoded cast entry"):
                cast_list._get_cast_label(encoded)
        self.assertEqual({"name": "A"}, extract_bounded_json_object("Note " + "[" * 65 + ' {"name":"A"}'))
        self.assertIsNone(extract_bounded_json_object("[" * 65 + '{"name":"A"}' + "]" * 65))
        self.assertIsNone(extract_bounded_json_object("{" * 65 + '{"name":"A"}' + "}" * 65))

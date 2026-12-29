"""Saved JSON and HTTP bodies must be bounded before the decoder runs (#3891, #4084)."""
import asyncio
from contextlib import ExitStack, contextmanager
from io import BytesIO, StringIO
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import tests.hypothesis_profile  # noqa: F401 - use the deterministic CI settings
from hypothesis import example, given, strategies as st

import book_state_transaction as books
import cast_list
import paul_cast_parsing
import casting_catalog
import chunk_status_journal
from collection_overview import get_saved_book_overview
import config_settings
import core
import generation_checkpoint_deltas
import generation_checkpoint_shards
from json_depth import (CHECKPOINT_MAX_JSON_DEPTH, CONFIG_MAX_JSON_DEPTH, SCRIPT_MAX_JSON_DEPTH, STATE_MAX_JSON_DEPTH,
                        JSONDepthError, check_json_depth, is_json_depth_exceeded, load_bounded, loads_bounded)
from json_metadata import extract_bounded_json_object, safe_load_json
from project_scope_exports import read_book_state_bounded
import review_script
import cliff_review_source_order
from routers import (casting, dataset_builder, editor, preparer, pronunciation_panel, script, scripts_library, system,
                     voice_library, voices)
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
import script_recovery_facts as recovery
from script_selection_binding import MalformedSelectionState, _output_proof_values, _read_selection_state
import sound_design_context
from voice_config_store import InvalidVoiceConfigError, read_voice_config
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.refactor_patch_helpers import get_editor_family, patch_family


def _nested(depth):
    return "[" * depth + "0" + "]" * depth


def _state(depth):
    return ('{"active_book_id":"prior","extra":' + _nested(depth - 1) + '}').encode()


def _script_rows(depth):
    return [{"speaker": "Ann", "text": "Hello.", "extra": json.loads(_nested(depth - 2))}]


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

    def test_explicit_utf8_rejects_otherwise_detectable_utf16(self):
        import voice_manifest
        from project import ProjectManager

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ProjectManager(tmp)
            for name, payload, read in (
                ("manifest.json", [{"id": "warm"}], lambda: voice_manifest.get_voice_manifest(root / "manifest.json")),
                (voice_manifest.ADAPTER_ID_ALIASES_FILE, {"version": 1, "aliases": {}},
                 lambda: voice_manifest.get_adapter_alias_registry(tmp)),
                ("state.json", {"active_book_id": "book"}, manager._get_status_journal_locked),
            ):
                raw = json.dumps(payload).encode("utf-16")
                (root / name).write_bytes(raw)
                with self.subTest(name=name):
                    self.assertEqual(payload, loads_bounded(raw))
                    with self.assertRaises(UnicodeDecodeError):
                        read()
            Path(manager.script_path).write_bytes('[{"speaker":"A","text":"Hello."}]'.encode("utf-16"))
            with self.assertLogs("project", level="WARNING"):
                self.assertIsNone(manager._build_initial_chunks())

    def test_standalone_import_only_tolerates_the_missing_identity_helper(self):
        import json_depth

        original = __import__

        def missing(name, *args, **kwargs):
            if name == "loaded_module_code":
                raise ModuleNotFoundError(name=dependency)
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", missing):
            dependency = "loaded_module_code"
            self.assertIsNone(runpy.run_path(json_depth.__file__)["_LOADED_RECOVERY_CODE_SHA256"])
            dependency = "other_dependency"
            with self.assertRaises(ModuleNotFoundError) as caught:
                runpy.run_path(json_depth.__file__)
            self.assertEqual(dependency, caught.exception.name)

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

    def test_listable_voices_decode_through_depth_250_and_filter_rows_separately(self):
        path = self.root / "manifest.json"
        # The deep row exceeds the per-row limit. Its shallow sibling proves the file decoded.
        for depth in (250, 251):
            raw = ('[{"id":"keep"},{"id":"deep","notes":' + _nested(depth - 2) + '}]').encode()
            path.write_bytes(raw)
            if depth == 250:
                self.assertEqual([{"id": "keep"}], core._get_listable_voice_rows(str(path)))
            else:
                with _forbid_decode(raw):
                    self.assertEqual([], core._get_listable_voice_rows(str(path)))

    def test_voice_manifest_update_refuses_depth_101_before_decode(self):
        path = self.root / "manifest.json"
        rows = [{"id": "keep", "notes": json.loads(_nested(98))}]
        path.write_text(json.dumps(rows), encoding="utf-8")
        self.assertEqual(rows, core._load_manifest(str(path), for_update=True))
        raw = ('[{"id":"keep","notes":' + _nested(99) + '}]').encode()
        path.write_bytes(raw)
        with _forbid_decode(raw), self.assertRaises(core.ManifestStorageError) as refused:
            core._load_manifest(str(path), for_update=True)
        self.assertIsInstance(refused.exception.__cause__, JSONDepthError)
        self.assertEqual(raw, path.read_bytes())

    def test_compact_checkpoint_proves_source_and_completion_for_deep_scripts(self):
        output = str(self.root / "book.json")
        path = Path(recovery.three_pass_checkpoint_path(output))
        Path(recovery.three_pass_manifest_path(output)).write_text('{"status":"complete"}', encoding="utf-8")
        writer = generation_checkpoint_deltas.GenerationCheckpointDeltas(path)
        source, other = "a" * 64, "b" * 64
        for depth in range(61, 65):
            rows = _script_rows(depth)
            Path(output).write_text(json.dumps(rows), encoding="utf-8")
            # A compact annotated list adds one level. Synthetic chunk metadata adds four.
            data = {"stage": "done", "fingerprint": {"source_sha256": source}, "annotated": rows}
            for levels, extra in ((1, {}), (4, {"metadata": {"chunks": [{"entries": rows}]}})):
                writer.save_checkpoint({**data, **extra}, compact=True)
                raw = path.read_bytes()
                check_json_depth(raw, depth + levels)
                with self.assertRaises(JSONDepthError):
                    check_json_depth(raw, depth + levels - 1)
                with self.subTest(depth=depth, levels=levels, reader="source"):
                    self.assertTrue(recovery.is_checkpoint_from_different_source(output, other))
                    self.assertFalse(recovery.is_checkpoint_from_different_source(output, source))
                with self.subTest(depth=depth, levels=levels, reader="candidate"):
                    self.assertFalse(recovery.has_selected_source_checkpoint(self.root, output, other))
                    self.assertTrue(recovery.has_selected_source_checkpoint(self.root, output, source))
                with self.subTest(depth=depth, levels=levels, reader="overview"):
                    book = get_saved_book_overview(str(self.root), "book", voices.get_voice_rows)
                    self.assertEqual("available", book["script"]["status"])
                self.assertEqual(raw, path.read_bytes())

    def test_checkpoint_readers_keep_the_depth_72_boundary(self):
        self.assertEqual(72, CHECKPOINT_MAX_JSON_DEPTH)
        output = str(self.root / "book.json")
        path = Path(recovery.three_pass_checkpoint_path(output))
        Path(output).write_text(json.dumps(_script_rows(64)), encoding="utf-8")
        Path(recovery.three_pass_manifest_path(output)).write_text('{"status":"complete"}', encoding="utf-8")
        for depth in (72, 73):
            data = {"stage": "done", "fingerprint": {"source_sha256": "a" * 64},
                    "extra": json.loads(_nested(depth - 1))}
            raw = json.dumps(data).encode()
            path.write_bytes(raw)
            with self.subTest(depth=depth):
                self.assertEqual(depth == 72, recovery.is_checkpoint_from_different_source(output, "b" * 64))
                self.assertEqual(depth == 73, recovery.has_selected_source_checkpoint(self.root, output, "b" * 64))
                book = get_saved_book_overview(str(self.root), "book", voices.get_voice_rows)
                self.assertEqual("available" if depth == 72 else "incomplete", book["script"]["status"])
                for read in (generation_checkpoint_deltas.load_generation_checkpoint_document,
                             generation_checkpoint_shards.load_generation_shard_checkpoint):
                    if depth == 72:
                        self.assertEqual(data, read(path))
                    else:
                        with _forbid_decode(raw), self.assertRaises(JSONDepthError):
                            read(path)

    def test_plain_and_indexed_checkpoints_round_trip_deep_scripts(self):
        for depth in range(61, 65):
            rows = _script_rows(depth)
            check_json_depth(json.dumps(rows), 64)
            path = self.root / f"delta{depth}.json"
            writer = generation_checkpoint_deltas.GenerationCheckpointDeltas(path)
            writer.save_checkpoint({"annotated": []})
            data = {"annotated": rows}
            writer.save_checkpoint(data)
            with self.subTest(depth=depth, storage="delta"):
                self.assertEqual(data, generation_checkpoint_deltas.load_generation_delta_checkpoint(path))
                self.assertEqual(data, generation_checkpoint_deltas.get_generation_checkpoint_snapshot(path)[0])
            writer.save_checkpoint(data, compact=True)
            with self.subTest(depth=depth, storage="plain"):
                self.assertEqual(data, generation_checkpoint_deltas.load_generation_checkpoint_document(path))
                self.assertEqual(data, generation_checkpoint_shards.load_generation_shard_checkpoint(path))

    def test_chunk_shards_round_trip_deep_scripts(self):
        for depth in range(61, 65):
            path = self.root / f"shards{depth}.json"
            chunks = [{"entries": _script_rows(depth)}]
            writer = generation_checkpoint_shards.GenerationCheckpointShards(path, {"source_sha256": "a" * 64})
            writer.save_chunks(chunks)
            with self.subTest(depth=depth):
                saved = generation_checkpoint_shards.load_generation_shard_checkpoint(path)
                self.assertEqual(chunks, saved["accepted_chunks"])

    def test_delta_and_shard_parts_keep_the_depth_72_boundary(self):
        for depth in (72, 73):
            # The delta wraps a new value in record, changes, fields and change.
            delta = generation_checkpoint_deltas.GenerationCheckpointDeltas(self.root / f"delta{depth}.json")
            delta.save_checkpoint({"annotated": []})
            data = {"annotated": _script_rows(64), "extra": json.loads(_nested(depth - 4))}
            delta.save_checkpoint(data)
            # The shard wraps its metadata in the record and chunk.
            shard = generation_checkpoint_shards.GenerationCheckpointShards(self.root / f"shard{depth}.json", {})
            chunks = [{"entries": _script_rows(64), "extra": json.loads(_nested(depth - 2))}]
            shard.save_chunks(chunks)
            for writer, read in ((delta, generation_checkpoint_deltas.load_generation_delta_checkpoint),
                                 (shard, generation_checkpoint_shards.load_generation_shard_checkpoint)):
                with self.subTest(depth=depth, reader=read.__name__):
                    raw = (writer.directory / "00000000.json").read_bytes()
                    if depth == 72:
                        saved = read(writer.path)
                        if writer is delta:
                            self.assertEqual(data, saved)
                        else:
                            self.assertEqual(chunks, saved["accepted_chunks"])
                    else:
                        with _forbid_decode(raw), self.assertRaises(JSONDepthError):
                            read(writer.path)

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
        with (patch_family(get_editor_family(), 'DATA_DIR', str(self.root)),
              patch_family(get_editor_family(), 'SCRIPT_PATH', str(script_path)),
              patch_family(get_editor_family(), "schedule_claimed_background_task") as schedule,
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
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(self.root)), patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(active)):
                with _forbid_decode(raw):
                    response = client.get("/api/annotated_script")
                    self.assertEqual(409, response.status_code, response.text)
                active.write_bytes(b'[{"text":"Hello."}]')
                with patch_family(SCRIPT_ROUTER_FAMILY, "MAX_SCRIPT_BYTES", 4):
                    self.assertEqual(409, client.get("/api/annotated_script").status_code)
                self.assertEqual(200, client.get("/api/annotated_script").status_code)

    def test_seven_readers_answer_depth_1500_json_without_a_server_error(self):
        # Python 3.10 cannot decode this depth and Python 3.14 can, so only a
        # limit checked before decoding gives both the same answer (#4084).
        # The voice library also reads state.json, so the config route gets its own.
        projects, saved, settings = (self.root / name for name in ("projects", "scripts", "settings"))
        for folder in (projects / "voice", saved, settings):
            folder.mkdir(parents=True)
        deep = _nested(1500)
        lexicon, marks = self.root / "pronunciation.json", self.root / "casting_marks.json"
        library = self.root / "voice_library.json"
        files = {projects / "voice" / "state.json": '{"samples":' + deep + "}", saved / "book.json": deep,
                 lexicon: '{"names":' + deep + "}", settings / "state.json": '{"input_file_path":' + deep + "}",
                 library: '{"shared":{"x":' + deep + "}}", marks: '{"designer/x":{"tags":' + deep + "}}"}
        for path, text in files.items():
            path.write_text(text, encoding="utf-8")
        sample = {"description": "calm", "text": "Hello.", "dataset_name": "voice", "sample_index": 0}
        api = FastAPI()
        api.add_exception_handler(core.AppError, core.handle_app_error)
        for router in (preparer, dataset_builder, scripts_library, pronunciation_panel, system, voice_library, casting):
            api.include_router(router.router)
        with (patch.object(dataset_builder, "DATASET_BUILDER_DIR", str(projects)),
              patch.object(pronunciation_panel.pronunciation, "get_pronunciation_path", return_value=str(lexicon)),
              patch.object(system, "DATA_DIR", str(settings)),
              patch.object(casting, "CASTING_MARKS_PATH", str(marks)),
              patch.multiple(scripts_library, DATA_DIR=str(self.root), SCRIPTS_DIR=str(saved),
                             SCRIPT_PATH=str(self.root / "annotated_script.json"),
                             VOICE_CONFIG_PATH=str(self.root / "voice_config.json"),
                             CHUNKS_PATH=str(self.root / "chunks.json")),
              patch.multiple(core, DATA_DIR=str(self.root), SCRIPTS_DIR=str(saved), VOICE_LIBRARY_PATH=str(library)),
              TestClient(api, raise_server_exceptions=False) as client):
            for method, path, request, status, key, value in (
                    ("POST", "/api/preparer/batch/upload_start", {"data": {"config_json": '{"tasks":' + deep + "}"}},
                     422, "message_key", "error.preparer.invalid_config"),
                    ("POST", "/api/dataset_builder/generate_sample", {"json": sample},
                     409, "message_key", "error.dataset.state_unreadable"),
                    ("GET", "/api/dataset_builder/status/voice", {},
                     409, "message_key", "error.dataset.state_unreadable"),
                    ("POST", "/api/scripts/load", {"json": {"name": "book"}}, 400, "detail",
                     "Saved script contains malformed JSON; repair the file before continuing."),
                    ("GET", "/api/scripts/book/repair/speakers/preview", {},
                     422, "detail", "Saved script must contain a JSON array."),
                    ("GET", "/api/pronunciation", {},
                     422, "detail", "Pronunciation file is invalid; repair it before editing."),
                    ("GET", "/api/config", {}, 200, "current_file", None),
                    ("GET", "/api/voice_library", {}, 200, "shared", []),
                    ("GET", "/api/casting/voices", {}, 422, "message_key", "error.voice.casting_marks_corrupt")):
                with self.subTest(path=path):
                    response = client.request(method, path, **request)
                    self.assertEqual(status, response.status_code, response.text[:300])
                    self.assertEqual(value, response.json()[key])
                    self.assertNotIn(str(self.root), response.text)
            response = client.get("/api/dataset_builder/list")
            self.assertEqual(200, response.status_code, response.text[:300])
            self.assertEqual([("voice", 0)], [(row["name"], row["sample_count"]) for row in response.json()])
        self.assertEqual(files, {path: path.read_text(encoding="utf-8") for path in files})

    def test_every_script_within_the_limit_can_resume_its_checkpoint(self):
        for depth in (3, 60, 61, SCRIPT_MAX_JSON_DEPTH):
            row = {"speaker": "Ann", "text": "Hello.", "extra": json.loads(_nested(depth - 2))}
            review_script._loads_bounded_json(json.dumps([row]))
            path = self.root / f"checkpoint{depth}.json"
            writer = generation_checkpoint_deltas.GenerationCheckpointDeltas(path, reset=True)
            for rows in ([], [row], [row, row]):
                writer.save_checkpoint({"all_corrected": rows, "batch": len(rows)})
            with self.subTest(depth=depth):
                self.assertEqual([row, row], cliff_review_source_order._load_bounded_checkpoint_document(str(path))["all_corrected"])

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
            for module in (core, scripts_library, voice_library, voices, script, casting, *get_editor_family()):
                if module is not core and module.__name__.startswith("routers.") and not module.__name__.startswith("routers.ariel_"):
                    api.include_router(module.router)
                if module is script:
                    for key, value in paths.items():
                        if hasattr(script, key):
                            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, key, value))
                elif module is voices:
                    for key, value in paths.items():
                        if any(key in vars(part) for part in VOICE_ROUTE_MODULES):
                            stack.enter_context(patch_family(VOICE_ROUTE_MODULES, key, value))
                else:
                    matching = {k: v for k, v in paths.items() if hasattr(module, k)}
                    if matching:
                        stack.enter_context(patch.multiple(module, **matching))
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
                self.assertEqual({"name": label}, paul_cast_parsing._get_cast_label(label))
        for encoded in ("[" * 65 + "0" + "]" * 65, " " + "[" * 120 + '{"a":1}' + "]" * 120):
            with self.subTest(encoded=encoded[:24]), self.assertRaisesRegex(ValueError, "encoded cast entry"):
                paul_cast_parsing._get_cast_label(encoded)
        self.assertEqual({"name": "A"}, extract_bounded_json_object("Note " + "[" * 65 + ' {"name":"A"}'))
        self.assertIsNone(extract_bounded_json_object("[" * 65 + '{"name":"A"}' + "]" * 65))
        self.assertIsNone(extract_bounded_json_object("{" * 65 + '{"name":"A"}' + "}" * 65))


def _nested_config(depth):
    value = 1
    for _ in range(depth):
        value = {"k": value}
    return value


class AudioFingerprintDepthTests(unittest.TestCase):
    """#3891 audio-fingerprint readers and #4262 voice routes stay bounded across Pythons."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    @given(depth=st.integers(min_value=100, max_value=250), tail=st.text(min_size=1, max_size=32))
    @example(depth=100, tail="Here is the result.")
    @example(depth=2000, tail='text {"later":true}')
    def test_deep_array_with_trailing_prose_never_yields_an_inner_object(self, depth, tail):
        import utils

        array = "[" * depth + '{"name":"A","note":"]["}' + "]" * depth
        with patch.object(json, "loads", side_effect=AssertionError("decoder ran")):
            self.assertIsNone(utils.extract_json_object(" \n" + array + " " + tail))
        # A shallow label followed by stray brackets in prose is not a deep array.
        self.assertEqual({"ok": 1}, utils.extract_json_object('[note] ' + '[' * depth + ' {"ok":1}'))

    def test_utils_safe_load_json_and_extract_object_bound_depth(self):
        import utils

        target = self.root / "sample.json"
        at_limit = _state(STATE_MAX_JSON_DEPTH)
        target.write_bytes(at_limit)
        self.assertEqual("prior", utils.safe_load_json(target, {}, raise_on_recursion=True)["active_book_id"])
        self.assertEqual("prior", utils.safe_load_json(target, {}, content=at_limit, raise_on_recursion=True)["active_book_id"])

        script_ok = _nested(SCRIPT_MAX_JSON_DEPTH).encode()
        target.write_bytes(script_ok)
        self.assertIsInstance(
            utils.safe_load_json(target, [], raise_on_recursion=True, max_depth=SCRIPT_MAX_JSON_DEPTH), list)

        script_deep = _nested(SCRIPT_MAX_JSON_DEPTH + 1).encode()
        target.write_bytes(script_deep)
        with _forbid_decode(script_deep), self.assertRaises(JSONDepthError):
            utils.safe_load_json(target, [], raise_on_recursion=True, max_depth=SCRIPT_MAX_JSON_DEPTH)

        for depth in (STATE_MAX_JSON_DEPTH + 1, 2000, 65000):
            raw = _state(depth)
            target.write_bytes(raw)
            default = {"keep": [1]}
            with self.subTest(depth=depth), _forbid_decode(raw):
                with self.assertRaises(JSONDepthError):
                    utils.safe_load_json(target, default, raise_on_recursion=True)
                with self.assertRaises(JSONDepthError):
                    utils.safe_load_json(target, default, content=raw, raise_on_recursion=True)
                with self.assertLogs(utils.logger, level="WARNING"):
                    result = utils.safe_load_json(target, default, record_diagnostics=False)
                self.assertIs(result, default)
                self.assertEqual({"keep": [1]}, default)

        target.write_bytes(b"{not valid json")
        with self.assertLogs(utils.logger, level="WARNING"):
            self.assertEqual({"ok": 1}, utils.safe_load_json(target, {"ok": 1}, raise_on_recursion=True,
                                                             record_diagnostics=False))

        # Unhashed _extract_json_object_with_work preserves stray-brace recovery and refuses deep docs.
        self.assertEqual({"ok": 1}, utils.extract_json_object("{" * 200 + ' prior {"ok": 1}'))
        self.assertEqual({"ok": 1}, utils.extract_json_object('{"ok": 1} ' + "{" * 200))
        self.assertEqual({"ok": 1}, utils.extract_json_object("[" * 200 + ' prior {"ok": 1}'))
        self.assertEqual({"name": "A"}, utils.extract_json_object("Note " + "[" * 101 + ' {"name":"A"}'))
        # A whole reply that is one over-deep array or truncated deep object never yields an inner dict.
        for depth in (STATE_MAX_JSON_DEPTH, STATE_MAX_JSON_DEPTH + 1, 2000):
            array = "[" * depth + '{"name":"A","note":"]["}' + "]" * depth
            with self.subTest(array_depth=depth):
                self.assertIsNone(utils.extract_json_object(array))
                self.assertIsNone(utils.extract_json_object("\n " + array + " \n"))
                self.assertIsNone(utils.extract_json_object('[{"name":"B"},' + array + "]"))
        deep_obj = '{"a":' * (STATE_MAX_JSON_DEPTH + 1) + '1' + '}' * (STATE_MAX_JSON_DEPTH + 1)
        at_limit_obj = _nested_config(STATE_MAX_JSON_DEPTH)
        self.assertEqual(at_limit_obj, utils.extract_json_object(json.dumps(at_limit_obj)))
        for text in (
            deep_obj,
            '{"a":' * 2000 + '1' + '}' * 2000,
            "[" * (STATE_MAX_JSON_DEPTH + 1) + '{"name":"A"}' + "]" * (STATE_MAX_JSON_DEPTH + 1),
            "[" * 2000 + '{"name":"A"}' + "]" * 2000,
            "  " + "[" * (STATE_MAX_JSON_DEPTH + 1) + '{"name":"A"}' + "]" * (STATE_MAX_JSON_DEPTH + 1),
            '{"a":' * (STATE_MAX_JSON_DEPTH + 1) + '{"name":"A"}',
            '{"a":' * 2000 + '{"name":"A"}',
        ):
            with self.subTest(extract_len=len(text)), patch.object(json, "loads", side_effect=AssertionError("decoder ran")) as decode:
                self.assertIsNone(utils._extract_json_object_with_work(text, utils.EXTRACT_JSON_OBJECT_WORK_BUDGET)[0])
                decode.assert_not_called()
        with _forbid_decode(deep_obj.encode()):
            self.assertIsNone(utils._extract_json_object_with_work('note " ' + deep_obj, utils.EXTRACT_JSON_OBJECT_WORK_BUDGET)[0])

    @given(depth=st.integers(min_value=1, max_value=STATE_MAX_JSON_DEPTH + 30),
           strict=st.booleans(), from_disk=st.booleans())
    @example(depth=STATE_MAX_JSON_DEPTH, strict=True, from_disk=True)
    @example(depth=STATE_MAX_JSON_DEPTH + 1, strict=True, from_disk=True)
    @example(depth=STATE_MAX_JSON_DEPTH + 1, strict=False, from_disk=False)
    def test_utils_safe_load_json_depth_contract(self, depth, strict, from_disk):
        import utils

        raw = _nested(depth).encode()
        target = self.root / "prop.json"
        if from_disk:
            target.write_bytes(raw)
        default = []
        if depth <= STATE_MAX_JSON_DEPTH:
            loaded = utils.safe_load_json(target, default, content=None if from_disk else raw,
                                          record_diagnostics=False, raise_on_recursion=strict)
            self.assertEqual(json.loads(raw), loaded)
        else:
            with _forbid_decode(raw):
                if strict:
                    with self.assertRaises(JSONDepthError):
                        utils.safe_load_json(target, default, content=None if from_disk else raw,
                                             record_diagnostics=False, raise_on_recursion=True)
                else:
                    with self.assertLogs(utils.logger, level="WARNING"):
                        loaded = utils.safe_load_json(target, default, content=None if from_disk else raw,
                                                      record_diagnostics=False, raise_on_recursion=False)
                    self.assertIs(loaded, default)

    def test_pronunciation_lexicon_and_voice_manifest_bound_depth(self):
        import pronunciation
        import voice_manifest

        lex = self.root / "pronunciation.json"
        lex.write_text('{"Kenji": "Kehn-jee"}', encoding="utf-8")
        with pronunciation._cache_lock:
            self.assertEqual({"Kenji": "Kehn-jee"}, pronunciation._load_lexicon(str(lex), force=True))
        for depth in (STATE_MAX_JSON_DEPTH + 1, 2000):
            raw = b"\xef\xbb\xbf" + _state(depth)
            lex.write_bytes(raw)
            with self.subTest(lexicon_depth=depth), patch.object(json, "load", side_effect=AssertionError("decoder ran")) as decode:
                with self.assertLogs(pronunciation.logger, level="WARNING"), pronunciation._cache_lock:
                    self.assertEqual({}, pronunciation._load_lexicon(str(lex), force=True))
                decode.assert_not_called()

        manifest = self.root / "manifest.json"
        manifest.write_text('[{"id":"warm"}]', encoding="utf-8")
        self.assertEqual([{"id": "warm"}], voice_manifest.get_voice_manifest(str(manifest)))
        models = self.root / "models"
        models.mkdir()
        aliases = models / voice_manifest.ADAPTER_ID_ALIASES_FILE
        aliases.write_text('{"version":1,"aliases":{"old":"new"}}', encoding="utf-8")
        self.assertEqual({"old": "new"}, voice_manifest.get_adapter_alias_registry(str(models)))

        # The library reader allows 250 levels, so voice lookup must accept the same list.
        for depth in (STATE_MAX_JSON_DEPTH + 1, CONFIG_MAX_JSON_DEPTH):
            row = '[{"id":"warm"},{"id":"second","notes":' + _nested(depth - 2) + "}]"
            manifest.write_text(row, encoding="utf-8")
            with self.subTest(manifest_ok=depth):
                self.assertEqual(json.loads(row), voice_manifest.get_voice_manifest(str(manifest)))
                self.assertEqual(json.loads(row), core._load_manifest(str(manifest)))
        for depth in (CONFIG_MAX_JSON_DEPTH + 1, 2000):
            raw = _state(depth)
            manifest.write_bytes(raw)
            with self.subTest(manifest_depth=depth), _forbid_decode(raw), self.assertRaises(JSONDepthError):
                voice_manifest.get_voice_manifest(str(manifest))
        for depth in (STATE_MAX_JSON_DEPTH + 1, 2000):
            raw = _state(depth)
            aliases.write_bytes(raw)
            with self.subTest(alias_depth=depth), _forbid_decode(raw), self.assertRaises(JSONDepthError):
                voice_manifest.get_adapter_alias_registry(str(models))

    def test_project_readers_refuse_deep_script_state_and_chunks(self):
        from project import ProjectManager

        manager = ProjectManager(str(self.root))
        ok_chunks = ('[{"uid":"u1","text":"hi","extra":' + _nested(SCRIPT_MAX_JSON_DEPTH - 2) + '}]').encode()
        self.assertEqual("u1", manager._parse_chunks_snapshot(ok_chunks)[0]["uid"])

        for depth in (SCRIPT_MAX_JSON_DEPTH + 1, 2000):
            raw = _nested(depth).encode()
            with self.subTest(chunks_depth=depth), _forbid_decode(raw):
                with self.assertRaisesRegex(JSONDepthError, "too deeply nested"):
                    manager._parse_chunks_snapshot(raw)
                with self.assertRaisesRegex(JSONDepthError, "too deeply nested"):
                    chunk_status_journal._decode_json(raw, "snapshot")

        script_path = self.root / "annotated_script.json"
        ok_script = ('[{"speaker":"Alice","text":"Hello.","extra":' + _nested(SCRIPT_MAX_JSON_DEPTH - 2) + '}]').encode()
        script_path.write_bytes(ok_script)
        self.assertEqual(1, len(manager._build_initial_chunks()))
        manager._literal_script_version = None
        manager.ensure_literal_render_inputs([{"uid": "u1", "text": "Hello."}], [0])
        for depth in (SCRIPT_MAX_JSON_DEPTH + 1, 2000):
            raw = _nested(depth).encode()
            script_path.write_bytes(raw)
            manager._literal_script_version = None
            with self.subTest(script_depth=depth), _forbid_decode(raw):
                with self.assertRaises(JSONDepthError):
                    manager._build_initial_chunks()
                with self.assertRaises(JSONDepthError):
                    manager.ensure_literal_render_inputs([{"uid": "u1", "text": "Hello."}], [0])

        state_path = self.root / "state.json"
        state_path.write_text('{"active_book_id":"b1","book_generation":1}', encoding="utf-8")
        self.assertEqual({"active_book_id": "b1", "book_generation": 1},
                         manager._get_status_journal_locked().book_identity)
        for depth in (STATE_MAX_JSON_DEPTH + 1, 2000):
            raw = _state(depth)
            state_path.write_bytes(raw)
            with self.subTest(state_depth=depth), _forbid_decode(raw):
                with self.assertRaises(JSONDepthError):
                    manager._get_status_journal_locked()

        with self.assertRaisesRegex(JSONDepthError, "too deeply nested"):
            chunk_status_journal._ensure_supported_depth(json.loads(_nested(SCRIPT_MAX_JSON_DEPTH + 1)), "snapshot")

    def _voice_route_fixture(self, *, extra_voice=None):
        import app as app_module
        from project import ProjectManager
        from utils import atomic_json_write

        root = Path(tempfile.mkdtemp(dir=self.root))
        script_path = root / "annotated_script.json"
        config_path = root / "voice_config.json"
        library_path = root / "voice_library.json"
        chunks_path = root / "chunks.json"
        state_path = root / "state.json"
        atomic_json_write([
            {"speaker": "Hero", "text": "Synthetic hero line."},
            {"speaker": "NARRATOR", "text": "Synthetic narrator line."},
        ], str(script_path))
        hero_card = {"type": "custom", "voice": "Ryan"}
        if extra_voice:
            hero_card.update(extra_voice)
        atomic_json_write({"Hero": hero_card, "NARRATOR": {"type": "custom", "voice": "Aiden"}}, str(config_path))
        atomic_json_write({"shared": {}, "favorites": [], "casts": {}}, str(library_path))
        atomic_json_write([{"id": 0, "uid": "u0", "speaker": "Hero", "text": "Synthetic hero line.",
                            "status": "pending", "audio_path": None}], str(chunks_path))
        atomic_json_write({"active_book_id": "active-book", "book_generation": 1}, str(state_path))

        manager = ProjectManager(str(root))
        manager.voice_config_path = str(config_path)
        manager.chunks_path = str(chunks_path)

        stack = ExitStack()
        for key, value in (("SCRIPT_PATH", str(script_path)), ("VOICE_CONFIG_PATH", str(config_path)),
                           ("VOICE_LIBRARY_PATH", str(library_path))):
            stack.enter_context(patch.object(core, key, value))
            stack.enter_context(patch_family(VOICE_ROUTE_MODULES, key, value))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "CHUNKS_PATH", str(chunks_path)))
        stack.enter_context(patch.object(core, "DATA_DIR", str(root)))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "project_manager", manager))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "_script_line_counts",
                                         side_effect=lambda path=None: {"Hero": 1, "NARRATOR": 1}))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates",
                                         return_value=[{"adapter_id": "warm_alto", "name": "Warm Alto", "type": "lora"}]))
        api = FastAPI()
        api.exception_handlers.update(app_module.app.exception_handlers)
        api.include_router(voices.router)
        client = stack.enter_context(TestClient(api, raise_server_exceptions=False))
        return stack, root, client, chunks_path, config_path

    def test_voice_routes_map_deep_chunks_to_409_and_deep_bodies_to_422(self):
        suggestion_body = {"suggestions": {"Hero": {"adapter_id": "warm_alto", "book_id": "active-book"}}}
        routes = (
            ("POST", "/api/narrator/strategy", {"strategy": "global"}),
            ("POST", "/api/suggest_voices/apply_bulk", suggestion_body),
            ("POST", "/api/voices/Hero/candidates", {"candidate_id": "c1", "config": {"type": "custom", "voice": "Ryan"}}),
            ("POST", "/api/voices/Hero/versions", {"version_id": "v1", "config": {"type": "custom", "voice": "Ryan"}}),
        )
        # Depth 64 chunks.json keeps all four routes working.
        stack, root, client, chunks_path, config_path = self._voice_route_fixture()
        with stack:
            base_config = config_path.read_bytes()
            valid_chunks = ('[{"id":0,"uid":"u0","speaker":"Hero","text":"Hi.","status":"pending",'
                            '"audio_path":null,"extra":' + _nested(SCRIPT_MAX_JSON_DEPTH - 2) + '}]').encode()
            for method, url, body in routes:
                config_path.write_bytes(base_config)
                chunks_path.write_bytes(valid_chunks)
                with self.subTest(ok_url=url):
                    resp = client.request(method, url, json=body)
                    self.assertEqual(200, resp.status_code, resp.text)

            for depth in (SCRIPT_MAX_JSON_DEPTH + 1, 2000):
                bad_chunks = ('[{"id":0,"uid":"u0","speaker":"Hero","text":"Hi.","status":"pending",'
                              '"audio_path":null,"extra":' + _nested(depth - 2) + '}]').encode()
                chunks_path.write_bytes(bad_chunks)
                for with_journal in (False, True):
                    journal_path = Path(str(chunks_path) + ".status.jsonl")
                    if with_journal:
                        journal_path.write_bytes(b'{"version":1,"sequence":1}\n')
                    elif journal_path.exists():
                        journal_path.unlink()
                    before = (chunks_path.read_bytes(), config_path.read_bytes())
                    for method, url, body in routes:
                        with self.subTest(depth=depth, journal=with_journal, url=url):
                            resp = client.request(method, url, json=body)
                            self.assertEqual(409, resp.status_code, resp.text)
                            self.assertEqual("error.book.chunk_snapshot_unreadable", resp.json().get("message_key"))
                            self.assertNotIn(str(root), resp.text)
                            self.assertEqual(before, (chunks_path.read_bytes(), config_path.read_bytes()))

        # Request body depth 96-98 succeeds; 99-101 returns 422 before locking.
        stack, _root, client, _chunks_path, config_path = self._voice_route_fixture()
        with stack:
            before_config = config_path.read_bytes()
            for url, id_key in (("/api/voices/Hero/versions", "version_id"),
                                ("/api/voices/Hero/candidates", "candidate_id")):
                for body_depth in (99, 100, 101):
                    body = {id_key: f"id_{body_depth}", "config": _nested_config(body_depth - 1)}
                    with self.subTest(url=url, body_depth=body_depth), \
                            patch_family(VOICE_ROUTE_MODULES, "file_lock", wraps=voices.file_lock) as lock_spy:
                        resp = client.post(url, json=body)
                        self.assertEqual(422, resp.status_code, resp.text)
                        self.assertEqual(before_config, config_path.read_bytes())
                        lock_spy.assert_not_called()
                for body_depth in (96, 97, 98):
                    body = {id_key: f"id_{body_depth}", "config": _nested_config(body_depth - 1)}
                    with self.subTest(url=url, body_depth=body_depth):
                        resp = client.post(url, json=body)
                        self.assertEqual(200, resp.status_code, resp.text)
                    config_path.write_bytes(before_config)

        # Without a config the route copies the saved card, which must still fit two levels deeper.
        for nested, expected in ((96, 200), (97, 409), (98, 409)):
            stack, root, client, _chunks_path, config_path = self._voice_route_fixture(
                extra_voice={"extra": json.loads(_nested(nested))})
            with stack:
                before_config = config_path.read_bytes()
                for body in ({"version_id": "copy"}, {"version_id": "copy", "config": {}}):
                    with self.subTest(card_nesting=nested, body=body):
                        resp = client.post("/api/voices/Hero/versions", json=body)
                        self.assertEqual(expected, resp.status_code, resp.text)
                        if expected == 409:
                            self.assert_voice_depth_refusal(resp)
                            self.assertNotIn(str(root), resp.text)
                            self.assertEqual(before_config, config_path.read_bytes())
                    config_path.write_bytes(before_config)

        # Versioned candidates (regular and state) wrap config two levels deeper (max config depth 95 -> body depth 96).
        state_id = "state_000000000000000000000001"
        state_target = {"label": "calm"}
        stack, root, client, _chunks_path, config_path = self._voice_route_fixture(
            extra_voice={"versions": {
                "v1": {"type": "custom", "voice": "Ryan"},
                state_id: {"type": "custom", "voice": "Ryan", "persona_state": state_target},
            }})
        with stack, patch_family(VOICE_ROUTE_MODULES, "get_current_persona_state", return_value=state_target):
            book_token = books.get_book_snapshot_token(
                books.get_book_snapshot(str(root), allow_missing_script=True, include_voices=False))
            before_config = config_path.read_bytes()
            for version_id in ("v1", state_id):
                for body_depth in (97, 98):
                    body = {"version_id": version_id, "candidate_id": f"sc_{body_depth}",
                            "book_token": book_token, "config": _nested_config(body_depth - 1)}
                    with self.subTest(version_id=version_id, body_depth=body_depth), \
                            patch_family(VOICE_ROUTE_MODULES, "file_lock", wraps=voices.file_lock) as lock_spy:
                        resp = client.post("/api/voices/Hero/candidates", json=body)
                        self.assertEqual(422, resp.status_code, resp.text)
                        self.assertEqual(before_config, config_path.read_bytes())
                        lock_spy.assert_not_called()
                body = {"version_id": version_id, "candidate_id": "sc_96",
                        "book_token": book_token, "config": _nested_config(95)}
                resp = client.post("/api/voices/Hero/candidates", json=body)
                self.assertEqual(200, resp.status_code, resp.text)
                config_path.write_bytes(before_config)

    def assert_voice_depth_refusal(self, response):
        error = response.json()
        self.assertEqual("error.voice.nesting_limit", error["message_key"])
        self.assertEqual({"character": "Hero", "limit": 100}, error["message_values"])
        for part in ("Hero", "nesting limit", "100"):
            self.assertIn(part, error["detail"])

    def test_voice_version_accepts_null_type_and_rejects_invalid_types(self):
        legacy = {"type": None, "voice": "Eric", "age_group": "adult"}
        stack, _root, client, chunks, config = self._voice_route_fixture(
            extra_voice={"versions": {"legacy": legacy}})
        url = "/api/voices/Hero/versions"
        with stack:
            selected = client.post(f"{url}/legacy/select")
            self.assertEqual(200, selected.status_code, selected.text)
            self.assertIsNone(json.loads(config.read_bytes())["Hero"]["type"])
            for version_id, body in (("duplicate", {}), ("duplicate2", {"config": {}}),
                                     ("partial", {"config": {"voice": "Vivian"}}),
                                     ("explicit_null", {"config": {"type": None}})):
                with self.subTest(version_id=version_id):
                    response = client.post(url, json={"version_id": version_id, **body})
                    self.assertEqual(200, response.status_code, response.text)
                    hero = json.loads(config.read_bytes())["Hero"]
                    saved = hero["versions"][version_id]
                    self.assertEqual(saved, response.json()["versions"][version_id])
                    self.assertEqual(legacy, hero["versions"]["legacy"])
                    self.assertEqual("legacy", hero["active_version"])
                    if version_id == "partial":
                        self.assertEqual("Vivian", saved["voice"])
                        self.assertNotIn("type", saved)
                    elif version_id == "explicit_null":
                        self.assertIsNone(saved["type"])
                    else:
                        self.assertEqual("Eric", saved["voice"])
                        self.assertIsNone(saved["type"])

            before = config.read_bytes(), chunks.read_bytes()
            for kind in ([1], {}, 123, True):
                with self.subTest(kind=kind):
                    response = client.post(url, json={"version_id": "bad", "config": {"type": kind}})
                    self.assertEqual(422, response.status_code, response.text)
                    self.assertEqual(before, (config.read_bytes(), chunks.read_bytes()))

    def test_voice_version_refuses_non_string_types_without_writing(self):
        stack, _root, client, chunks, config = self._voice_route_fixture()
        with stack:
            before = config.read_bytes(), chunks.read_bytes()
            for kind in ([1], {}, [], {"type": "custom"}, True, 2, "unknown"):
                with self.subTest(kind=kind):
                    response = client.post("/api/voices/Hero/versions",
                                           json={"version_id": "v2", "config": {"type": kind}})
                    self.assertEqual(422, response.status_code, response.text)
                    self.assertEqual("Unsupported voice version type", response.json()["detail"])
                    self.assertEqual(before, (config.read_bytes(), chunks.read_bytes()))

    def test_voice_configs_refuse_invalid_json_values_before_locking(self):
        bad_configs = (
            b'{"x":NaN}', b'{"x":Infinity}', b'{"x":-Infinity}', b'{"x":1e400}',
            b'{"x":[0,{"y":[NaN]}]}', b'{"x":{"y":[Infinity]}}', b'{"x":[-Infinity]}',
            br'{"\uD800":1}', br'{"x":"\uDFFF"}',
            br'{"x":[{"a\uD800b":1}]}', br'{"x":[{"y":"a\uD800b"}]}',
        )
        valid = br'{"x":[true,false,null,1.25,-1e300,{"\uD83D\uDE00":"\uD83D\uDE00"}]}'
        for route, key in (("versions", "version_id"), ("candidates", "candidate_id")):
            stack, _root, client, chunks, config = self._voice_route_fixture()
            with stack:
                before = config.read_bytes(), chunks.read_bytes()
                url = f"/api/voices/Hero/{route}"
                prefix = ('{"' + key + '":"new","config":').encode()
                headers = {"Content-Type": "application/json"}
                for raw in bad_configs:
                    with self.subTest(route=route, raw=raw), \
                            patch_family(VOICE_ROUTE_MODULES, "ensure_book_state", wraps=voices.ensure_book_state) as admission, \
                            patch_family(VOICE_ROUTE_MODULES, "file_lock", wraps=voices.file_lock) as lock:
                        response = client.post(url, content=prefix + raw + b'}', headers=headers)
                        self.assertEqual(422, response.status_code, response.text)
                        self.assertEqual(["body", "config"], response.json()["detail"][0]["loc"])
                        message = response.json()["detail"][0]["msg"]
                        self.assertIn("valid UTF-8 text" if br"\uD" in raw else "finite JSON values", message)
                        self.assertEqual(before, (config.read_bytes(), chunks.read_bytes()))
                        admission.assert_not_called()
                        lock.assert_not_called()
                response = client.post(url, content=prefix + valid + b'}', headers=headers)
                self.assertEqual(200, response.status_code, response.text)
                saved = json.loads(config.read_bytes())["Hero"][route]
                item = saved["new"] if route == "versions" else saved[0]
                self.assertEqual(json.dumps(json.loads(valid)["x"]), json.dumps(item["x"]))

    @given(wrappers=st.lists(st.booleans(), max_size=92),
           bad=st.sampled_from([float("nan"), float("inf"), -float("inf"), "\ud800", {"\udfff": 1}]))
    @example(wrappers=[True, False], bad=float("nan"))
    @example(wrappers=[False, True], bad={"\ud800": 1})
    def test_voice_config_rejects_invalid_leaves_at_any_allowed_depth(self, wrappers, bad):
        value = bad
        for as_list in wrappers:
            value = [0, value] if as_list else {"other": True, "value": value}
        for model, ids in ((voices.VoiceVersionRequest, {"version_id": "v"}),
                           (voices.VoiceCandidateRequest, {"candidate_id": "c", "version_id": "v"})):
            with self.assertRaises(ValueError):
                model(**ids, config={"extra": value})

    def test_candidate_select_refuses_only_archives_over_the_saved_depth_limit(self):
        for version_id in (None, "v1"):
            for depth in (100, 101, 102):
                # The archive adds a list and a candidate object below the card.
                extra = json.loads(_nested(depth - (6 if version_id else 4)))
                card = {"type": "custom", "voice": "Ryan", "description": "Warm", "extra": extra,
                        "candidates": [{"candidate_id": "new", "type": "custom", "voice": "Serena"}]}
                saved = {"versions": {version_id: card}} if version_id else card
                stack, root, client, chunks, config = self._voice_route_fixture(extra_voice=saved)
                with stack, self.subTest(version_id=version_id, depth=depth):
                    token = books.get_book_snapshot_token(
                        books.get_book_snapshot(str(root), allow_missing_script=True, include_voices=False))
                    before = config.read_bytes(), chunks.read_bytes()
                    response = client.post("/api/voices/Hero/candidates/new/select",
                                           json={"book_token": token, "version_id": version_id})
                    if depth > 100:
                        self.assertEqual(409, response.status_code, response.text)
                        self.assert_voice_depth_refusal(response)
                        self.assertNotIn(str(root), response.text)
                        self.assertEqual(before, (config.read_bytes(), chunks.read_bytes()))
                    else:
                        self.assertEqual(200, response.status_code, response.text)
                        hero = read_voice_config(config)["Hero"]
                        selected = hero["versions"][version_id] if version_id else hero
                        self.assertEqual("Serena", selected["voice"])
                        self.assertEqual(extra, selected["candidates"][-1]["extra"])

    def test_voice_suggestion_apply_refuses_lone_surrogates_before_locking(self):
        from tests.test_voices_apply_and_personas import STRING_SUGGESTION_FIELDS

        stack, root, client, chunks, config = self._voice_route_fixture()
        library = root / "voice_library.json"
        headers = {"Content-Type": "application/json"}
        base = {"book_id": "active-book", "adapter_id": "warm_alto"}
        with stack, patch.object(voices, "run_claimed_task_worker", return_value={}) as dispatch:
            before = config.read_bytes(), chunks.read_bytes(), library.read_bytes()
            for field in (*STRING_SUGGESTION_FIELDS, "cast", "character"):
                bad = "x\ud800y"
                cast = {"cast": bad} if field == "cast" else {}
                name = bad if field == "character" else "Hero"
                suggestion = {**base, field: bad} if field in STRING_SUGGESTION_FIELDS else base
                bodies = [
                    ("/apply", {"character": name, "suggestion": suggestion, **cast}),
                    ("/apply_bulk", {"suggestions": {"NARRATOR": base, name: suggestion}, **cast}),
                ]
                if field in {"cast", "character"}:
                    bodies.append(("", {"characters": [name], **cast}))
                for suffix, body in bodies:
                    with self.subTest(route=suffix, field=field), \
                            patch_family(VOICE_ROUTE_MODULES, "ensure_book_state", wraps=voices.ensure_book_state) as admission, \
                            patch_family(VOICE_ROUTE_MODULES, "_lock_voice_library", wraps=voices._lock_voice_library) as lock:
                        dispatch.reset_mock()
                        response = client.post("/api/suggest_voices" + suffix,
                                               content=json.dumps(body).encode(), headers=headers)
                        self.assertEqual(422, response.status_code, response.text)
                        self.assertEqual(before, (config.read_bytes(), chunks.read_bytes(), library.read_bytes()))
                        admission.assert_not_called()
                        lock.assert_not_called()
                        dispatch.assert_not_called()

            cast_name = "Series \U0001f600"
            library.write_text(json.dumps({"shared": {}, "favorites": [], "casts": {cast_name: {"members": {}}}}))
            valid = {**base, "character_style": "Warm \U0001f600", "reason": "Match \U0001f600"}
            body = {"character": "Hero", "cast": cast_name, "suggestion": valid}
            response = client.post("/api/suggest_voices/apply", content=json.dumps(body).encode(), headers=headers)
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(cast_name, response.json()["cast"])
            self.assertEqual(valid["character_style"], read_voice_config(config)["Hero"]["character_style"])

    @given(code=st.integers(min_value=0xD800, max_value=0xDFFF), prefix=st.text(max_size=20))
    @example(code=0xD800, prefix="")
    @example(code=0xDFFF, prefix="\U0001f600")
    def test_suggestion_text_rejects_surrogates_beside_valid_unicode(self, code, prefix):
        bad = prefix + chr(code)
        with self.assertRaises(ValueError):
            voices.VoiceSuggestionApplyRequest(character="Hero", suggestion={"reason": bad})
        with self.assertRaises(ValueError):
            voices.VoiceSuggestionApplyBulkRequest(cast=bad, suggestions={})
        self.assertEqual(prefix, voices.SuggestVoicesRequest(cast=prefix).cast)

    def test_delivery_phrase_refuses_lone_surrogates_before_preview_or_freeze(self):
        stack, root, client, chunks, config = self._voice_route_fixture()
        with stack, patch_family(VOICE_ROUTE_MODULES, "ensure_book_state", wraps=voices.ensure_book_state) as admission:
            token = books.get_book_snapshot_token(
                books.get_book_snapshot(str(root), allow_missing_script=True, include_voices=False))
            before = config.read_bytes(), chunks.read_bytes()
            for action, extra in (("preview", {}), ("freeze", {"preview_file": "test.wav"})):
                body = {"book_token": token, "phrase": "quiet\udfff", **extra}
                with self.subTest(action=action):
                    response = client.post(f"/api/voices/Hero/delivery_clips/whisper/{action}",
                                           content=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                    self.assertEqual(422, response.status_code, response.text)
                    admission.assert_not_called()
                    self.assertEqual(["body", "phrase"], response.json()["detail"][0]["loc"])
                    self.assertEqual(before, (config.read_bytes(), chunks.read_bytes()))

    def test_voice_suggestion_apply_refuses_archives_over_the_saved_depth_limit(self):
        suggestion = {"book_id": "active-book", "adapter_id": "warm_alto", "character_style": "Warm", "reason": "Match"}
        for depth in (100, 101, 102):
            extra = json.loads(_nested(depth - 4))
            card = {"type": "custom", "voice": "Ryan", "description": "Warm", "extra": extra}
            for url, body in (
                ("/api/suggest_voices/apply", {"character": "Hero", "suggestion": suggestion}),
                ("/api/suggest_voices/apply_bulk", {"suggestions": {"NARRATOR": suggestion, "Hero": suggestion}}),
            ):
                stack, root, client, chunks, config = self._voice_route_fixture(extra_voice=card)
                with stack, self.subTest(url=url, depth=depth):
                    before = config.read_bytes(), chunks.read_bytes()
                    response = client.post(url, json=body)
                    if depth > 100:
                        self.assertEqual(409, response.status_code, response.text)
                        self.assert_voice_depth_refusal(response)
                        self.assertNotIn(str(root), response.text)
                        self.assertEqual(before, (config.read_bytes(), chunks.read_bytes()))
                    else:
                        self.assertEqual(200, response.status_code, response.text)
                        saved = read_voice_config(config)["Hero"]
                        self.assertEqual("warm_alto", saved["adapter_id"])
                        self.assertEqual(extra, saved["candidates"][-1]["extra"])

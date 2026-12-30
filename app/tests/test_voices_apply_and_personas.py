"""Regression tests for #4077 (suggestion validation) and #4082 (persona GPU claim order).

Every fixture uses synthetic speaker names and synthetic lines.
"""
import asyncio
import contextlib
import copy
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

import app as app_module
import core
from project import ProjectManager
from routers import voices
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from utils import atomic_json_write


STRING_SUGGESTION_FIELDS = (
    "state_version",
    "book_token",
    "book_id",
    "adapter_id",
    "character_style",
    "reason",
    "character_gender",
    "character_age_group",
    "voice_gender",
    "voice_age_group",
    "trait_evidence",
    "local_trait_evidence",
    "llm_trait_evidence",
    "gender_confidence",
    "age_confidence",
)

BOOL_SUGGESTION_FIELDS = (
    "gender_fallback",
    "existing_trait_mismatch",
)

NON_STRING_VALUES = (123, 0, 1.5, True, False, [1], [], {"nested": 1}, {})
NON_BOOL_VALUES = (1, 0, 1.5, "true", "", [True], [], {"flag": True}, {})


def _full_valid_suggestion():
    return {
        "method": "llm",
        "adapter_id": "warm_alto",
        "adapter_name": "Warm Alto",
        "type": "lora",
        "ranked_adapter_ids": ["warm_alto", "bright_tenor"],
        "character_style": "Measured, calm delivery",
        "reason": "Fits the dialogue tone",
        "line_count": 4,
        "priority": "major",
        "book_id": "active-book",
        "book_token": None,
        "state_version": None,
        "cast_member_key": "hero",
        "reuse_count_before": 0,
        "reuse_count_after": 1,
        "reused": False,
        "forced_reuse": False,
        "character_gender": "female",
        "character_age_group": "adult",
        "voice_gender": "female",
        "voice_age_group": "adult",
        "trait_evidence": "Synthetic label evidence",
        "local_trait_evidence": "Synthetic local evidence",
        "llm_trait_evidence": "Synthetic LLM evidence",
        "gender_confidence": "high",
        "age_confidence": "medium",
        "gender_fallback": False,
        "existing_trait_mismatch": False,
        "ui_extra_note": {"preview": [1, 2, 3]},
    }


@contextlib.contextmanager
def _suggestion_fixture():
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        root = Path(tmp)
        script = root / "annotated_script.json"
        config = root / "voice_config.json"
        library = root / "voice_library.json"
        chunks = root / "chunks.json"
        state = root / "state.json"

        atomic_json_write([
            {"speaker": "Hero", "text": "Synthetic hero line."},
            {"speaker": "Companion", "text": "Synthetic companion line."},
        ], str(script))
        atomic_json_write({
            "Hero": {"type": "custom", "voice": "Ryan"},
            "Companion": {"type": "custom", "voice": "Aiden"},
        }, str(config))
        atomic_json_write({
            "shared": {},
            "favorites": [],
            "casts": {"series": {"members": {}}},
        }, str(library))
        atomic_json_write([], str(chunks))
        atomic_json_write({"active_book_id": "active-book"}, str(state))

        for key, value in (
            ("SCRIPT_PATH", str(script)),
            ("VOICE_CONFIG_PATH", str(config)),
            ("VOICE_LIBRARY_PATH", str(library)),
        ):
            stack.enter_context(patch.object(core, key, value))
            stack.enter_context(patch_family(VOICE_ROUTE_MODULES, key, value))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "CHUNKS_PATH", str(chunks)))
        stack.enter_context(patch.object(core, "DATA_DIR", str(root)))

        manager = ProjectManager(str(root))
        manager.voice_config_path = str(config)
        manager.chunks_path = str(chunks)
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "project_manager", manager))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "_script_line_counts",
            side_effect=lambda path=None: {"Hero": 4, "Companion": 2},
        ))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates",
            return_value=[{"adapter_id": "warm_alto", "name": "Warm Alto", "type": "lora"}],
        ))
        app = FastAPI()
        app.include_router(voices.router)
        with TestClient(app, raise_server_exceptions=False) as client:
            yield root, client


class VoiceSuggestionValidationTests(unittest.TestCase):
    def test_non_string_fields_return_422_on_single_and_bulk_apply(self):
        with _suggestion_fixture() as (root, client):
            tracked = (root / "voice_config.json", root / "voice_library.json", root / "chunks.json")
            before = {path: path.read_bytes() for path in tracked}
            for field in STRING_SUGGESTION_FIELDS:
                for bad_value in NON_STRING_VALUES:
                    payload = {"adapter_id": "warm_alto", "book_id": "active-book", field: bad_value}
                    for bulk in (False, True):
                        with self.subTest(field=field, bad_value=bad_value, bulk=bulk):
                            if bulk:
                                response = client.post(
                                    "/api/suggest_voices/apply_bulk",
                                    json={"cast": "series", "suggestions": {"Hero": payload}},
                                )
                            else:
                                response = client.post(
                                    "/api/suggest_voices/apply",
                                    json={"character": "Hero", "cast": "series", "suggestion": payload},
                                )
                            self.assertEqual(422, response.status_code, response.text)
                            detail = response.json()["detail"]
                            self.assertIsInstance(detail, list)
                            self.assertTrue(any(field in item["msg"] for item in detail), detail)
            self.assertEqual(before, {path: path.read_bytes() for path in tracked})

    def test_non_bool_flag_fields_return_422_on_single_and_bulk_apply(self):
        with _suggestion_fixture() as (root, client):
            tracked = (root / "voice_config.json", root / "voice_library.json", root / "chunks.json")
            before = {path: path.read_bytes() for path in tracked}
            for field in BOOL_SUGGESTION_FIELDS:
                for bad_value in NON_BOOL_VALUES:
                    payload = {"adapter_id": "warm_alto", "book_id": "active-book", field: bad_value}
                    for bulk in (False, True):
                        with self.subTest(field=field, bad_value=bad_value, bulk=bulk):
                            if bulk:
                                response = client.post(
                                    "/api/suggest_voices/apply_bulk",
                                    json={"suggestions": {"Hero": payload}},
                                )
                            else:
                                response = client.post(
                                    "/api/suggest_voices/apply",
                                    json={"character": "Hero", "suggestion": payload},
                                )
                            self.assertEqual(422, response.status_code, response.text)
                            detail = response.json()["detail"]
                            self.assertIsInstance(detail, list)
                            self.assertTrue(any(field in item["msg"] for item in detail), detail)
            self.assertEqual(before, {path: path.read_bytes() for path in tracked})

    def test_bulk_apply_rejects_second_malformed_entry_with_422_before_any_write(self):
        with _suggestion_fixture() as (root, client):
            tracked = (root / "voice_config.json", root / "voice_library.json", root / "chunks.json")
            before = {path: path.read_bytes() for path in tracked}
            response = client.post(
                "/api/suggest_voices/apply_bulk",
                json={
                    "cast": "series",
                    "suggestions": {
                        "Hero": _full_valid_suggestion(),
                        "Companion": {"adapter_id": "warm_alto", "book_id": "active-book", "reason": 999},
                    },
                },
            )
            self.assertEqual(422, response.status_code, response.text)
            detail = response.json()["detail"]
            self.assertTrue(any("Companion" in item["msg"] and "reason" in item["msg"] for item in detail), detail)
            self.assertEqual(before, {path: path.read_bytes() for path in tracked})

    def test_non_dict_suggestion_containers_return_422(self):
        with _suggestion_fixture() as (_root, client):
            for bad in (None, 123, "warm_alto", ["warm_alto"], True):
                with self.subTest(bad=bad):
                    single = client.post("/api/suggest_voices/apply", json={"character": "Hero", "suggestion": bad})
                    self.assertEqual(422, single.status_code, single.text)
                    bulk = client.post("/api/suggest_voices/apply_bulk", json={"suggestions": {"Hero": bad}})
                    self.assertEqual(422, bulk.status_code, bulk.text)

    def test_valid_ui_payload_optional_nulls_and_empty_dict_preserve_parity(self):
        for bulk in (False, True):
            with self.subTest(bulk=bulk), _suggestion_fixture() as (root, client):
                suggestion = _full_valid_suggestion()
                snapshot = copy.deepcopy(suggestion)
                if bulk:
                    response = client.post(
                        "/api/suggest_voices/apply_bulk",
                        json={"cast": "series", "suggestions": {"Hero": suggestion}},
                    )
                else:
                    response = client.post(
                        "/api/suggest_voices/apply",
                        json={"character": "Hero", "cast": "series", "suggestion": suggestion},
                    )
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(["Hero"], response.json()["applied"])
                self.assertEqual(snapshot, suggestion)
                saved = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))["Hero"]
                self.assertEqual("warm_alto", saved["adapter_id"])
                self.assertEqual("Measured, calm delivery", saved["character_style"])
                self.assertEqual("Fits the dialogue tone", saved["persona_voice_audit"]["suggestion_reason"])
                self.assertEqual("female", saved["character_gender"])
                self.assertEqual("Synthetic label evidence", saved["trait_evidence"])
                self.assertFalse(saved["gender_fallback"])
                library = json.loads((root / "voice_library.json").read_text(encoding="utf-8"))
                assignment = library["casts"]["series"]["members"]["hero"]["assignments"]["active-book"]
                self.assertEqual("major", assignment["priority"])

        # Explicit None on all optional fields and empty {} remain valid at request validation.
        null_suggestion = {field: None for field in (*STRING_SUGGESTION_FIELDS, *BOOL_SUGGESTION_FIELDS)}
        null_suggestion.update({"adapter_id": "warm_alto", "book_id": "active-book"})
        with _suggestion_fixture() as (_root, client):
            ok = client.post("/api/suggest_voices/apply", json={"character": "Hero", "suggestion": null_suggestion})
            self.assertEqual(200, ok.status_code, ok.text)
            empty_single = client.post("/api/suggest_voices/apply", json={"character": "Hero", "suggestion": {}})
            self.assertEqual(409, empty_single.status_code, empty_single.text)
            empty_bulk = client.post("/api/suggest_voices/apply_bulk", json={"suggestions": {"Hero": {}}})
            self.assertEqual(409, empty_bulk.status_code, empty_bulk.text)

    def test_priority_parity_allows_int_and_keeps_nan_400_refusal(self):
        with _suggestion_fixture() as (root, client):
            response = client.post(
                "/api/suggest_voices/apply",
                json={
                    "character": "Hero",
                    "cast": "series",
                    "suggestion": {"adapter_id": "warm_alto", "book_id": "active-book", "priority": 3},
                },
            )
            self.assertEqual(200, response.status_code, response.text)
            library = json.loads((root / "voice_library.json").read_text(encoding="utf-8"))
            self.assertEqual(3, library["casts"]["series"]["members"]["hero"]["assignments"]["active-book"]["priority"])

        with _suggestion_fixture() as (_root, client):
            raw = (
                '{"character":"Hero","cast":"series","suggestion":'
                '{"adapter_id":"warm_alto","book_id":"active-book","priority":NaN}}'
            )
            response = client.post(
                "/api/suggest_voices/apply",
                content=raw,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(400, response.status_code, response.text)
            self.assertIn("finite JSON values", response.json()["detail"])

    def test_nonfinite_and_lone_surrogate_validation_errors_return_422_not_500(self):
        cases = (
            ("single", "/api/suggest_voices/apply",
             '{"character":"Hero","cast":"series","suggestion":{"adapter_id":"warm_alto","book_id":"active-book","state_version":NaN}}'),
            ("single", "/api/suggest_voices/apply",
             '{"character":"Hero","cast":"series","suggestion":{"adapter_id":"warm_alto","book_id":"active-book","gender_fallback":NaN}}'),
            ("single", "/api/suggest_voices/apply",
             '{"character":"Hero","cast":"series","suggestion":{"adapter_id":"warm_alto","book_id":"active-book","gender_fallback":"\\ud800"}}'),
            ("bulk", "/api/suggest_voices/apply_bulk",
             '{"cast":"series","suggestions":{"Hero\\ud800":{"adapter_id":"warm_alto","reason":123}}}'),
            ("bulk", "/api/suggest_voices/apply_bulk",
             '{"cast":"series","suggestions":{"Jos\\u00e9\\ud800":{"adapter_id":"warm_alto","reason":123}}}'),
            ("single", "/api/suggest_voices/apply",
             '{"character":"Hero","cast":"series","suggestion":{"adapter_id":"warm_alto","book_id":"active-book","reason":NaN}}'),
            ("single", "/api/suggest_voices/apply",
             '{"character":"Hero","cast":"series","suggestion":{"adapter_id":"warm_alto","book_id":"active-book","reason":Infinity}}'),
            ("single", "/api/suggest_voices/apply",
             '{"character":"Hero","cast":"series","suggestion":{"adapter_id":"warm_alto","book_id":"active-book","reason":-Infinity}}'),
            ("single", "/api/suggest_voices/apply",
             '{"character":"Hero","cast":"series","suggestion":{"adapter_id":"warm_alto","book_id":"active-book","reason":1e400}}'),
            ("single", "/api/suggest_voices/apply",
             '{"character":"Hero","cast":"series","suggestion":{"adapter_id":"warm_alto","book_id":"active-book","reason":{"x":NaN}}}'),
            ("single", "/api/suggest_voices/apply",
             '{"character":"Hero","cast":"series","suggestion":{"adapter_id":"warm_alto","book_id":"active-book","reason":{"x":"\\ud800"}}}'),
            ("deep", "/api/suggest_voices/apply",
             '{"character":"Hero","cast":"series","suggestion":{"adapter_id":"warm_alto","book_id":"active-book","reason":'
             + '{"x":' * 800 + '1' + '}' * 800 + '}}'),
        )
        with _suggestion_fixture() as (root, _bare_client):
            tracked = (root / "voice_config.json", root / "voice_library.json", root / "chunks.json")
            before = {path: path.read_bytes() for path in tracked}
            api = FastAPI()
            api.add_exception_handler(
                RequestValidationError,
                app_module.app.exception_handlers[RequestValidationError],
            )
            api.include_router(voices.router)
            with TestClient(api, raise_server_exceptions=False) as client:
                for kind, url, raw in cases:
                    with self.subTest(kind=kind, raw=raw):
                        response = client.post(
                            url,
                            content=raw,
                            headers={"Content-Type": "application/json"},
                        )
                        self.assertEqual(422, response.status_code, response.text)
                        detail = response.json()["detail"]
                        self.assertIsInstance(detail, list)
                        self.assertTrue(detail)
                        if "Jos\\u00e9" in raw:
                            self.assertTrue(any("Jos\u00e9" in item["msg"] for item in detail), detail)
                        if kind == "deep":
                            self.assertIn("JSON nesting exceeds maximum supported depth", detail[0]["msg"])
            self.assertEqual(before, {path: path.read_bytes() for path in tracked})
        # Also cover bytes, BaseException with surrogate, and list depth cap directly.
        self.assertEqual(r"\xff\xfe", app_module._sanitize_validation_detail(b"\xff\xfe"))
        self.assertEqual("bad \\ud800", app_module._sanitize_validation_detail(ValueError("bad \ud800")))
        deep_list = 1
        for _ in range(40):
            deep_list = [deep_list]
        self.assertIn("<nested>", json.dumps(app_module._sanitize_validation_detail(deep_list)))


class GeneratePersonasGpuClaimOrderTests(unittest.TestCase):
    @contextlib.contextmanager
    def persona_fixture(self, *, cancel=True, engine=None, accepts_manual=False):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            script = root / "annotated_script.json"
            config = root / "voice_config.json"
            atomic_json_write([{"speaker": "Hero", "text": "Synthetic persona line."}], str(script))
            atomic_json_write({"Hero": {"type": "custom", "voice": "Ryan"}}, str(config))

            state = copy.deepcopy(core.process_state)
            for entry in state.values():
                entry["running"] = False
            state["persona"]["cancel"] = cancel
            state["persona"]["accepts_manual_requests"] = accepts_manual

            manager = SimpleNamespace(
                engine=engine if engine is not None else object(),
                ensure_idle_local_models_released=lambda: True,
            )

            stack.enter_context(patch.object(core, "DATA_DIR", str(root)))
            stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script)))
            stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(config)))
            stack.enter_context(patch.object(core, "process_state", state))
            stack.enter_context(patch.object(voices, "process_state", state))
            stack.enter_context(patch.object(core, "project_manager", manager))
            stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "project_manager", manager))
            stack.enter_context(patch.object(core, "_task_claims", {}))
            stack.enter_context(patch.object(core, "_gpu_leases", {}))
            stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
            stack.enter_context(patch.object(core, "llm_is_on_this_gpu", return_value=True))

            app = FastAPI()
            app.include_router(voices.router)
            try:
                with TestClient(app) as client:
                    yield root, client, state, manager
            finally:
                for task_name, owner in list(core._task_claims.items()):
                    core.release_gpu_task_claim(task_name, owner["id"])

    def test_409_from_schedule_leaves_cancel_engine_and_manual_flag_untouched(self):
        sentinel_engine = object()
        with self.persona_fixture(cancel=True, engine=sentinel_engine, accepts_manual=False) as (
            _root, client, state, manager
        ):
            with patch.object(voices, "check_global_gpu_lock"), \
                 patch.object(
                     voices, "schedule_claimed_background_task",
                     side_effect=HTTPException(status_code=409, detail="GPU claim busy"),
                 ), \
                 patch.object(voices.gc, "collect") as collect:
                response = client.post("/api/generate_personas", json={})

            self.assertEqual(409, response.status_code, response.text)
            self.assertTrue(state["persona"]["cancel"])
            self.assertIs(sentinel_engine, manager.engine)
            self.assertFalse(state["persona"]["accepts_manual_requests"])
            collect.assert_not_called()

    def test_real_409_when_local_tts_engine_is_busy_leaves_cancel_and_engine_untouched(self):
        sentinel_engine = object()
        with self.persona_fixture(cancel=True, engine=sentinel_engine, accepts_manual=False) as (
            _root, client, state, manager
        ):
            observed_engine_during_release = []

            def busy_release():
                observed_engine_during_release.append(manager.engine)
                return False

            manager.ensure_idle_local_models_released = busy_release
            with patch.object(voices, "run_process") as run, \
                 patch.object(voices.gc, "collect") as collect:
                response = client.post("/api/generate_personas", json={})

            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual([sentinel_engine], observed_engine_during_release)
            self.assertTrue(state["persona"]["cancel"])
            self.assertIs(sentinel_engine, manager.engine)
            self.assertFalse(state["persona"]["accepts_manual_requests"])
            self.assertFalse(state["persona"]["running"])
            self.assertEqual({}, core._task_claims)
            run.assert_not_called()
            collect.assert_not_called()

    def test_real_race_between_unlocked_check_and_claim_does_not_mutate_active_persona_cancel_or_engine(self):
        sentinel_engine = object()
        with self.persona_fixture(cancel=False, engine=sentinel_engine, accepts_manual=False) as (
            _root, client, state, manager
        ):
            original_check = voices.check_global_gpu_lock
            winner_claim = []

            def inject_concurrent_persona_claim(task_name, *args, **kwargs):
                original_check(task_name, *args, **kwargs)
                # Another request wins the persona claim and receives a cancel before our claim runs.
                claim_id = core.claim_gpu_task("persona")
                winner_claim.append(claim_id)
                state["persona"]["cancel"] = True

            with patch.object(voices, "check_global_gpu_lock", side_effect=inject_concurrent_persona_claim), \
                 patch.object(voices, "run_process") as run, \
                 patch.object(voices.gc, "collect") as collect:
                response = client.post("/api/generate_personas", json={})

            self.assertEqual(400, response.status_code, response.text)
            self.assertEqual(1, len(winner_claim))
            self.assertTrue(state["persona"]["running"])
            self.assertTrue(state["persona"]["cancel"])
            self.assertIs(sentinel_engine, manager.engine)
            self.assertFalse(state["persona"]["accepts_manual_requests"])
            self.assertEqual(winner_claim[0], core._task_claims["persona"]["id"])
            run.assert_not_called()
            collect.assert_not_called()

    def test_concurrent_requests_admit_one_and_loser_cannot_clear_winners_cancel(self):
        sentinel_engine = object()
        with self.persona_fixture(cancel=False, engine=sentinel_engine, accepts_manual=False) as (
            _root, _client, state, manager
        ):
            both_passed_check = threading.Barrier(2, timeout=5)
            winner_cancelled = threading.Event()
            original_schedule = voices.schedule_claimed_background_task
            results = []
            lock = threading.Lock()
            checked = []

            def synchronized_check(task_name, *args, **kwargs):
                core.check_global_gpu_lock(task_name, *args, **kwargs)
                with lock:
                    is_first = not checked
                    checked.append(is_first)
                both_passed_check.wait()
                if not is_first:
                    # Wait until the winner has claimed and been cancelled before the loser advances.
                    self.assertTrue(winner_cancelled.wait(5))

            def ordered_schedule(background_tasks, task_name, callback, *args, **kwargs):
                claim_id = original_schedule(background_tasks, task_name, callback, *args, **kwargs)
                state["persona"]["cancel"] = True
                winner_cancelled.set()
                return claim_id

            def invoke():
                tasks = BackgroundTasks()
                try:
                    outcome = asyncio.run(voices.generate_personas(tasks, voices.GeneratePersonasRequest()))
                    with lock:
                        results.append(("ok", outcome, len(tasks.tasks)))
                except HTTPException as exc:
                    with lock:
                        results.append(("err", exc.status_code, len(tasks.tasks)))

            with patch.object(voices, "check_global_gpu_lock", side_effect=synchronized_check), \
                 patch.object(voices, "schedule_claimed_background_task", side_effect=ordered_schedule), \
                 patch.object(voices, "run_process"):
                t1 = threading.Thread(target=invoke)
                t2 = threading.Thread(target=invoke)
                t1.start()
                t2.start()
                t1.join(timeout=10)
                t2.join(timeout=10)

            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            ok_results = [r for r in results if r[0] == "ok"]
            err_results = [r for r in results if r[0] == "err"]
            self.assertEqual(1, len(ok_results), results)
            self.assertEqual(1, len(err_results), results)
            self.assertEqual(400, err_results[0][1])
            self.assertEqual(0, err_results[0][2])
            self.assertTrue(state["persona"]["cancel"])
            self.assertIsNone(manager.engine)

    def test_post_claim_exception_releases_pending_claim_and_preserves_manual_flag(self):
        sentinel_engine = object()
        with self.persona_fixture(cancel=True, engine=sentinel_engine, accepts_manual=False) as (
            _root, _client, state, manager
        ):
            tasks = BackgroundTasks()
            with patch.object(core, "claim_gpu_task", wraps=core.claim_gpu_task) as claim_spy, \
                 patch.object(voices, "release_gpu_task_claim", wraps=voices.release_gpu_task_claim) as release_spy, \
                 patch.object(voices.gc, "collect", side_effect=RuntimeError("gc failed")), \
                 patch.object(voices, "run_process") as run:
                with self.assertRaisesRegex(RuntimeError, "gc failed"):
                    asyncio.run(voices.generate_personas(tasks, voices.GeneratePersonasRequest()))

            claim_spy.assert_called_once_with("persona")
            release_spy.assert_called_once()
            self.assertEqual({"pending_only": True}, release_spy.call_args.kwargs)
            self.assertFalse(state["persona"]["running"])
            self.assertNotIn("persona", core._task_claims)
            self.assertFalse(state["persona"]["accepts_manual_requests"])
            # Even if queued tasks were executed afterwards, the released claim blocks execution.
            asyncio.run(tasks())
            run.assert_not_called()

    def test_accepted_request_clears_cancel_unloads_engine_and_runs_command(self):
        sentinel_engine = object()
        with self.persona_fixture(cancel=True, engine=sentinel_engine, accepts_manual=False) as (
            _root, client, state, manager
        ):
            observed = []

            def observe_run(command, task_name):
                observed.append((list(command), task_name, state["persona"]["cancel"], manager.engine))

            with patch.object(voices, "run_process", side_effect=observe_run), \
                 patch.object(voices.gc, "collect") as collect:
                response = client.post("/api/generate_personas", json={"speaker": "Hero", "advanced": True})

            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual({"status": "started", "advanced": True}, response.json())
            collect.assert_called_once_with()
            self.assertIsNone(manager.engine)
            self.assertFalse(state["persona"]["cancel"])
            self.assertTrue(state["persona"]["accepts_manual_requests"])
            self.assertEqual(1, len(observed))
            cmd, task_name, cancel_at_run, engine_at_run = observed[0]
            self.assertEqual("persona", task_name)
            self.assertIn("--speaker", cmd)
            self.assertIn("Hero", cmd)
            self.assertIn("--advanced", cmd)
            self.assertFalse(cancel_at_run)
            self.assertIsNone(engine_at_run)
            self.assertEqual({}, core._task_claims)

    def test_ref_text_clears_manual_flag_before_gc_and_restores_on_failure(self):
        with self.persona_fixture(cancel=True, engine=object(), accepts_manual=True) as (
            root, client, state, manager
        ):
            atomic_json_write(
                {"Hero": {"type": "design", "description": "Calm voice"}},
                str(root / "voice_config.json"),
            )
            seen_during_gc = {}

            def observe_gc():
                seen_during_gc["running"] = state["persona"]["running"]
                seen_during_gc["accepts_manual"] = state["persona"]["accepts_manual_requests"]
                seen_during_gc["engine_is_none"] = manager.engine is None

            with patch.object(voices.gc, "collect", side_effect=observe_gc), \
                 patch.object(voices, "run_process"):
                ok = client.post(
                    "/api/generate_personas",
                    json={"speaker": "Hero", "ref_text": "Synthetic persona line."},
                )

            self.assertEqual(200, ok.status_code, ok.text)
            self.assertEqual(
                {"running": True, "accepts_manual": False, "engine_is_none": True},
                seen_during_gc,
            )
            self.assertFalse(state["persona"]["accepts_manual_requests"])

            state["persona"]["accepts_manual_requests"] = True
            manager.engine = object()
            tasks = BackgroundTasks()
            with patch.object(voices.gc, "collect", side_effect=RuntimeError("gc failed")), \
                 patch.object(voices, "run_process"):
                with self.assertRaisesRegex(RuntimeError, "gc failed"):
                    asyncio.run(voices.generate_personas(
                        tasks,
                        voices.GeneratePersonasRequest(
                            speaker="Hero", ref_text="Synthetic persona line."
                        ),
                    ))
            self.assertTrue(state["persona"]["accepts_manual_requests"])
            self.assertFalse(state["persona"]["running"])
            self.assertNotIn("persona", core._task_claims)

            # When accepts_manual_requests was initially absent, rollback removes it.
            state["persona"].pop("accepts_manual_requests", None)
            manager.engine = object()
            with patch.object(voices.gc, "collect", side_effect=RuntimeError("gc failed")), \
                 patch.object(voices, "run_process"):
                with self.assertRaisesRegex(RuntimeError, "gc failed"):
                    asyncio.run(voices.generate_personas(
                        BackgroundTasks(),
                        voices.GeneratePersonasRequest(
                            speaker="Hero", ref_text="Synthetic persona line."
                        ),
                    ))
            self.assertNotIn("accepts_manual_requests", state["persona"])

            # If another owner already took over (release returns False), rollback must not overwrite its flag.
            state["persona"]["accepts_manual_requests"] = True
            manager.engine = object()

            def simulate_replacement_during_gc():
                state["persona"]["accepts_manual_requests"] = "successor"
                raise RuntimeError("gc failed")

            with patch.object(voices.gc, "collect", side_effect=simulate_replacement_during_gc), \
                 patch.object(voices, "release_gpu_task_claim", return_value=False), \
                 patch.object(voices, "run_process"):
                with self.assertRaisesRegex(RuntimeError, "gc failed"):
                    asyncio.run(voices.generate_personas(
                        BackgroundTasks(),
                        voices.GeneratePersonasRequest(
                            speaker="Hero", ref_text="Synthetic persona line."
                        ),
                    ))
            self.assertEqual("successor", state["persona"]["accepts_manual_requests"])


class VoiceSuggestionLegacyDefaultStyleTests(unittest.TestCase):
    """#4507: applying a LoRA suggestion clears stale legacy default_style."""

    def test_apply_and_bulk_apply_clear_legacy_default_style_for_lora_and_builtin_lora(self):
        import tts

        catalog = [
            {"adapter_id": "warm_alto", "name": "Warm Alto", "type": "lora"},
            {"adapter_id": "builtin_sage", "name": "Builtin Sage", "type": "builtin_lora"},
        ]
        for adapter_id in ("warm_alto", "builtin_sage"):
            for style in ("", "   ", "Calm, measured"):
                for bulk in (False, True):
                    with self.subTest(adapter_id=adapter_id, style=style, bulk=bulk), \
                         _suggestion_fixture() as (root, client), \
                         patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=catalog):
                        cfg_path = root / "voice_config.json"
                        lib_path = root / "voice_library.json"
                        atomic_json_write({
                            "Hero": {"type": "custom", "voice": "Ryan", "default_style": "Legacy gruff"},
                            "Companion": {"type": "custom", "voice": "Aiden"},
                        }, str(cfg_path))
                        suggestion = {
                            "adapter_id": adapter_id,
                            "book_id": "active-book",
                            "character_style": style,
                        }
                        if bulk:
                            res = client.post("/api/suggest_voices/apply_bulk", json={
                                "cast": "series",
                                "suggestions": {"Hero": suggestion},
                            })
                        else:
                            res = client.post("/api/suggest_voices/apply", json={
                                "character": "Hero",
                                "cast": "series",
                                "suggestion": suggestion,
                            })
                        self.assertEqual(200, res.status_code, res.text)
                        saved = json.loads(cfg_path.read_text(encoding="utf-8"))["Hero"]
                        self.assertEqual("", saved["default_style"])
                        self.assertEqual(
                            f"Line {style.strip()}".strip(),
                            tts.get_lora_served_instruct(saved, "Line"),
                        )
                        # The archived previous custom voice retains its original default_style.
                        self.assertEqual("Legacy gruff", saved["candidates"][0]["default_style"])
                        # Cast library entry also has cleared default_style.
                        lib = json.loads(lib_path.read_text(encoding="utf-8"))
                        lib_cfg = lib["casts"]["series"]["members"]["hero"]["config"]
                        self.assertEqual("", lib_cfg["default_style"])

    def test_apply_clears_legacy_default_style_from_alternate_spelling_and_keeps_absent_absent(self):
        import tts

        with _suggestion_fixture() as (root, client):
            cfg_path = root / "voice_config.json"
            atomic_json_write({
                "hero": {"type": "custom", "voice": "Ryan", "default_style": "Old fallback"},
                "Companion": {"type": "custom", "voice": "Aiden"},
            }, str(cfg_path))
            res = client.post("/api/suggest_voices/apply_bulk", json={
                "suggestions": {
                    "Hero": {"adapter_id": "warm_alto", "book_id": "active-book", "character_style": ""},
                    "Companion": {"adapter_id": "warm_alto", "book_id": "active-book", "character_style": ""},
                },
            })
            self.assertEqual(200, res.status_code, res.text)
            all_cards = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual("Old fallback", all_cards["hero"]["default_style"])
            self.assertEqual("", all_cards["Hero"]["default_style"])
            self.assertEqual("Line", tts.get_lora_served_instruct(all_cards["Hero"], "Line"))
            self.assertNotIn("default_style", all_cards["Companion"])

    def test_reapplying_same_lora_with_empty_default_style_keeps_finished_audio(self):
        from utils import character_voice_seed

        with _suggestion_fixture() as (root, client):
            cfg_path = root / "voice_config.json"
            chunks_path = root / "chunks.json"
            seed = str(character_voice_seed("Hero"))
            atomic_json_write({
                "Hero": {
                    "type": "lora",
                    "adapter_id": "warm_alto",
                    "adapter_path": "lora_models/warm_alto",
                    "character_style": "Calm",
                    "default_style": "",
                    "seed": seed,
                },
            }, str(cfg_path))
            atomic_json_write([{
                "id": 0, "uid": "u0", "speaker": "Hero", "text": "Synthetic hero line.",
                "status": "done", "audio_path": "audio/c0.wav",
            }], str(chunks_path))
            res = client.post("/api/suggest_voices/apply", json={
                "character": "Hero",
                "suggestion": {"adapter_id": "warm_alto", "book_id": "active-book", "character_style": "Calm"},
            })
            self.assertEqual(200, res.status_code, res.text)
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            self.assertEqual("done", chunks[0]["status"])

    def test_a_default_style_goes_only_if_the_suggestion_changes_what_the_line_is_read_with(self):
        """#4596: applying the same adapter in the same style again changes nothing, so its audio stays."""
        import tts
        from utils import character_voice_seed

        alto, sage = ("lora", "warm_alto"), ("builtin_lora", "builtin_sage")
        catalog = [{"adapter_id": name, "name": name, "type": kind} for kind, name in (alto, sage)]
        # saved adapter, character_style, default_style, suggested adapter and style, whether default style and audio stay
        cases = (
            (alto, "Calm", "Legacy gruff", alto, "Calm", True),  # the character style hides the default style
            (alto, "Calm", "Legacy gruff", alto, "  Calm ", True),
            (sage, "Calm", "Legacy gruff", sage, "Calm", True),
            (alto, "Calm", "   ", alto, "Calm", True),
            (alto, "", "   ", alto, "", True),
            (alto, "", "Calm", alto, "Calm", False),  # sounds the same, but the card changes, so its audio is made again
            (alto, None, "   ", alto, "", False),
            (alto, 5, "Legacy gruff", alto, "Calm", False),
            (alto, "Calm", "Legacy gruff", alto, "Bright", False),
            (alto, "Calm", "Legacy gruff", alto, "", False),
            (alto, "", "Legacy gruff", alto, "", False),
            (alto, "Calm", "Legacy gruff", sage, "Calm", False),
            (sage, "Calm", "Legacy gruff", alto, "Calm", False),
            # Blanks hide this default style today. Without them it would be read, so it goes.
            (alto, "   ", "Legacy gruff", alto, "", False),
        )
        for case in cases:
            (kind, name), character_style, default_style, (_, suggested), style, stays = case
            for bulk in (False, True):
                with self.subTest(case=case, bulk=bulk), _suggestion_fixture() as (root, client), \
                        patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=catalog):
                    folder = "builtin_lora" if kind == "builtin_lora" else "lora_models"
                    atomic_json_write({"Hero": {
                        "type": kind, "adapter_id": name, "adapter_path": f"{folder}/{name}",
                        "character_style": character_style, "default_style": default_style,
                        "seed": str(character_voice_seed("Hero")), "adapter_generation_sha256": "a" * 64,
                    }}, str(root / "voice_config.json"))
                    atomic_json_write([{
                        "id": 0, "uid": "u0", "speaker": "Hero", "text": "Synthetic hero line.",
                        "status": "done", "audio_path": "audio/c0.wav",
                    }], str(root / "chunks.json"))
                    suggestion = {"adapter_id": suggested, "book_id": "active-book", "character_style": style}
                    if bulk:
                        res = client.post("/api/suggest_voices/apply_bulk", json={"suggestions": {"Hero": suggestion}})
                    else:
                        res = client.post("/api/suggest_voices/apply", json={"character": "Hero", "suggestion": suggestion})
                    self.assertEqual(200, res.status_code, res.text)
                    saved = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))["Hero"]
                    chunk = json.loads((root / "chunks.json").read_text(encoding="utf-8"))[0]
                    self.assertEqual((suggested, style.strip()), (saved["adapter_id"], saved["character_style"]))
                    self.assertEqual(style.strip(), tts.get_lora_served_instruct(saved, "").strip())
                    self.assertEqual("done" if stays else "pending", chunk["status"])
                    # The pinned files belong to the adapter, so another adapter must not keep them.
                    self.assertEqual("a" * 64 if suggested == name else None, saved["adapter_generation_sha256"])
                    if stays:
                        self.assertEqual(default_style, saved["default_style"])
                    else:
                        self.assertEqual("", saved["default_style"])


if __name__ == "__main__":
    unittest.main()

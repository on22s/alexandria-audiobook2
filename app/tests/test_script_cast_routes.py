"""The Script tab's cast list reaches generation (#653).

What matters is the command three_pass_generate receives: --cast-file when the
selected book has a list and only then; a resumed run keeps the list it started
with, because the list's hash is part of the checkpoint identity and an edited
list would otherwise send Retry back to chunk 1; and a batch builds a list per
book only when asked.
"""
import asyncio
import copy
import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException

import core
from cast_list import get_cast_list_path
from routers import script as script_module
from tests.test_support import capture_script_worker_starts
from utils import atomic_json_write
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
import badigadi_artifacts
import badigadi_llm
import generate_script

CAST = [{"name": "THE DETECTIVE", "aliases": []},
        {"name": "MAURICE OAKLEY", "aliases": ["MR. OAKLEY"]}]


def _cast_file_of(command):
    return command[command.index("--cast-file") + 1] if "--cast-file" in command else None


class CastRoutesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.source = os.path.join(self.dir, "book.txt")
        with open(self.source, "w", encoding="utf-8") as handle:
            handle.write('"Who was it?" asked the detective.')
        atomic_json_write({"input_file_path": self.source}, os.path.join(self.dir, "state.json"))
        self.list_path = get_cast_list_path(self.source, self.dir)
        self.scheduled = []

        def reserve(_task, **_kwargs):
            claim_id = uuid4().hex
            core._task_claims['script'] = {'id': claim_id, 'phase': 'pending'}
            return claim_id

        self.patches = [
            patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", self.dir),
            patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", os.path.join(self.dir, "annotated_script.json")),
            patch_family(SCRIPT_ROUTER_FAMILY, "check_global_gpu_lock"),
            patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None),
            patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None),
            patch.object(core, "_task_claims", {}),
            patch.dict(core.process_state, {"script": {"running": False, "logs": []}}),
            patch_family(SCRIPT_ROUTER_FAMILY, "reserve_background_task", side_effect=reserve),
            patch_family(SCRIPT_ROUTER_FAMILY, "register_claimed_background_task",
                         side_effect=lambda _tasks, name, _claim, _run, command, *_: self.scheduled.append(command)),
        ]
        for p in self.patches:
            p.__enter__()

    def tearDown(self):
        for p in reversed(self.patches):
            p.__exit__(None, None, None)
        self._tmp.cleanup()

    def write_list(self, cast=CAST):
        os.makedirs(os.path.dirname(self.list_path), exist_ok=True)
        atomic_json_write({"cast": cast, "provenance": {}}, self.list_path)

    def start(self, recovery=False):
        script_module.start_script_generation(
            script_module.BackgroundTasks(), self.source, None, require_recovery=recovery)
        return self.scheduled[-1]

    def _start_over(self):
        with capture_script_worker_starts():
            return script_module.start_script_generation(
                script_module.BackgroundTasks(), self.source,
                script_module.GenerateScriptRequest(start_over=True))

    def stored_options(self):
        with open(os.path.join(self.dir, "state.json"), encoding="utf-8") as handle:
            return json.load(handle)["script_generation_options"]

    def test_command_carries_cast_file_only_when_given(self):
        self.assertIsNone(_cast_file_of(script_module.build_generate_script_command(self.source)))
        command = script_module.build_generate_script_command(self.source, cast_file="c.json")
        self.assertEqual("c.json", _cast_file_of(command))

    def test_a_book_without_a_list_generates_without_one(self):
        self.assertIsNone(_cast_file_of(self.start()))
        self.assertIsNone(self.stored_options()["cast_sha256"])

    def test_a_book_with_a_list_generates_from_a_frozen_copy(self):
        self.write_list()
        command = self.start()
        frozen = script_module.get_run_cast_path()
        self.assertEqual(frozen, _cast_file_of(command))
        with open(self.list_path, "rb") as a, open(frozen, "rb") as b:
            listed, copied = a.read(), b.read()
        self.assertEqual(listed, copied)
        self.assertEqual(hashlib.sha256(copied).hexdigest(), self.stored_options()["cast_sha256"])

    def test_first_partial_discovery_fails_batch_and_leaves_generation_unseeded(self):
        self._check_partial_discovery(rebuild=False)

    def test_partial_rebuild_leaves_both_generators_on_the_legacy_cast(self):
        self._check_partial_discovery(rebuild=True)

    def _check_partial_discovery(self, *, rebuild):
        import contextlib
        import io
        from pathlib import Path

        import cast_list
        from generate_script import LLMGenParams
        from tests.test_incremental_cast import ALICE, BOB, Client
        from three_pass_generate import build_attribute_request, get_seeded_attribution_roster, load_cast

        Path(self.source).write_bytes(b"Alice, The Pilot.\n\nWait.\n\nBob, The Cook.\n\n")
        self.list_path = get_cast_list_path(self.source, self.dir)
        active = Path(self.list_path)
        if rebuild:
            self.write_list()
            previous = active.read_bytes()
        settings = {"incremental": True, "source_chars": 20, "max_tokens": 8000}
        client = Client([ALICE] + [("bad", "stop")] * cast_list.MAX_ATTEMPTS + [BOB])

        def discover(command):
            with (
                patch("config_settings.load_app_config", return_value={}),
                patch("lmstudio_settings.get_active_llm_config", return_value={"model_name": "fixture"}),
                patch("llm_provider.make_run_client", return_value=client),
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(self.dir, "private"))),
                patch("review_startup.get_failure_log_path", return_value=Path(self.dir, "diagnostic")),
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()),
            ):
                return cast_list.main(command[command.index("cast_list.py") + 1:])

        def check_generation(command):
            frozen = _cast_file_of(command)
            if rebuild:
                self.assertEqual(previous, Path(frozen).read_bytes())
            else:
                self.assertIsNone(frozen)
            roster = get_seeded_attribution_roster([], load_cast(frozen) if frozen else None, None)
            self.assertEqual([row["name"] for row in CAST] if rebuild else [], roster)
            params = LLMGenParams(attribute_user_prompt_template="Cast: {roster}\n{batch}")
            _, prompt = build_attribute_request([{"type": "SPOKEN", "text": "Look up."}], params, roster)
            self.assertNotIn("ALICE", prompt)
            self.assertNotIn("BOB", prompt)
            if rebuild:
                self.assertIn("THE DETECTIVE", prompt)

        def stream(command, *args, **kwargs):
            if "cast_list.py" in command:
                self.assertFalse(rebuild)
                return discover(command), []
            self.assertTrue(rebuild)
            check_generation(command)
            return 0, []

        if rebuild:
            # Batch skips discovery when a cast already exists. Rebuild it first.
            self.assertEqual(1, discover(script_module.build_cast_list_command(self.source, self.list_path, settings)))
        job = {"index": 0, "filename": "book.txt", "input_path": self.source,
               "output_path": os.path.join(self.dir, "out.json"), "safe_stem": "out",
               "dispatch_context": 32768, "build_cast_list": True, "cast_list_settings": settings}
        state = {"workers": 1, "tasks": [{}], "logs": [], "cancel": False}
        with patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={}), \
                patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", side_effect=stream) as child:
            script_module._run_claimed_batch_script_job(job, state, None, 1)
        self.assertEqual(1, child.call_count)
        self.assertEqual("done" if rebuild else "failed", state["tasks"][0]["status"])
        self.assertEqual(CAST if rebuild else None, asyncio.run(script_module.get_cast_list())["cast"])
        check_generation(self.start())
        if rebuild:
            self.assertEqual(previous, active.read_bytes())
        else:
            self.assertFalse(active.exists())
        partial = Path(self.list_path + ".partial.json")
        self.assertTrue(partial.is_file())
        self.assertEqual(ALICE + BOB, json.loads(partial.read_bytes())["accepted_rows"])
        with self.assertRaises(ValueError):
            load_cast(partial)

    def test_retry_keeps_the_list_the_run_started_with(self):
        self.write_list()
        self._start_over()
        with open(script_module.get_run_cast_path(), "rb") as handle:
            started_with = handle.read()
        self.write_list(CAST + [{"name": "THE CLERK", "aliases": []}])     # edited after a failure
        command = self.start(recovery=True)
        self.assertEqual(script_module.get_run_cast_path(), _cast_file_of(command))
        with open(script_module.get_run_cast_path(), "rb") as handle:
            self.assertEqual(started_with, handle.read())

    def test_retry_refuses_when_the_frozen_list_changed(self):
        self.write_list()
        self._start_over()
        atomic_json_write({"cast": [{"name": "SOMEONE ELSE", "aliases": []}]},
                          script_module.get_run_cast_path())
        with self.assertRaises(HTTPException) as caught:
            self.start(recovery=True)
        self.assertEqual(409, caught.exception.status_code)

    def test_saving_a_bad_list_is_refused_and_writes_nothing(self):
        update = script_module.CastListUpdate(cast=[{"aliases": ["X"]}])
        with self.assertRaises(HTTPException) as caught:
            asyncio.run(script_module.save_cast_list_endpoint(update))
        self.assertEqual(400, caught.exception.status_code)
        self.assertFalse(os.path.exists(self.list_path))
        asyncio.run(script_module.save_cast_list_endpoint(script_module.CastListUpdate(cast=CAST)))
        got = asyncio.run(script_module.get_cast_list())
        self.assertEqual((CAST, 2, True), (got["cast"], got["count"], got["edited"]))

    def test_alias_collisions_refuse_edits_without_changing_saved_bytes(self):
        self.write_list()
        with open(self.list_path, "rb") as handle:
            before = handle.read()
        for bad in ([{"name": "ALICE", "aliases": ["NARRATOR"]}],
                    [{"name": "ALICE", "aliases": ["CROWD"]}],
                    [{"name": "ALICE", "aliases": ["BOB"]}, {"name": "BOB"}],
                    [{"name": "ALICE", "aliases": ["ALLY"]}, {"name": "BOB", "aliases": ["ALLY"]}]):
            with self.subTest(cast=bad), self.assertRaises(HTTPException) as caught:
                asyncio.run(script_module.save_cast_list_endpoint(script_module.CastListUpdate(cast=bad)))
            self.assertEqual(400, caught.exception.status_code)
            with open(self.list_path, "rb") as handle:
                self.assertEqual(before, handle.read())

    def test_cast_list_is_an_llm_task_under_the_lock(self):
        self.assertIn("cast_list", core.LLM_TASKS)
        self.assertIn("cast_list", core.GPU_TASKS)


class BatchCastTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.source = os.path.join(self.dir, "book.txt")
        with open(self.source, "w", encoding="utf-8") as handle:
            handle.write("text")
        self.list_path = get_cast_list_path(self.source, self.dir)
        self.commands = []
        self.state = {"workers": 1, "tasks": [{"status": "pending"}], "logs": [], "cancel": False}

    def tearDown(self):
        self._tmp.cleanup()

    def run_job(self, build, cast_rc=0):
        def stream(command, *_args, **_kwargs):
            self.commands.append(command)
            if "cast_list.py" in command:
                if cast_rc == 0:
                    os.makedirs(os.path.dirname(self.list_path), exist_ok=True)
                    atomic_json_write({"cast": CAST}, self.list_path)
                return cast_rc, []
            frozen_cast = _cast_file_of(command)
            if frozen_cast:
                with open(frozen_cast, "rb") as frozen, open(self.list_path, "rb") as listed:
                    self.assertEqual(listed.read(), frozen.read())
            return 1, []
        job = {"index": 0, "filename": "book.txt", "input_path": self.source,
               "output_path": os.path.join(self.dir, "out.json"), "safe_stem": "out",
               "dispatch_context": 32768, "strip_front_matter": True, "build_cast_list": build}
        with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", self.dir), \
                patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None), \
                patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", side_effect=stream):
            script_module._run_claimed_batch_script_job(job, self.state, None, 1)

    def test_asked_to_build_builds_then_generates_with_it(self):
        self.run_job(build=True)
        self.assertEqual(2, len(self.commands))
        self.assertIn("cast_list.py", self.commands[0])
        self.assertIsNotNone(_cast_file_of(self.commands[1]))
        self.assertFalse(os.path.exists(_cast_file_of(self.commands[1])))

    def test_not_asked_builds_nothing(self):
        self.run_job(build=False)
        self.assertEqual(1, len(self.commands))
        self.assertIsNone(_cast_file_of(self.commands[0]))

    def test_a_failed_build_fails_the_book_without_generating(self):
        self.run_job(build=True, cast_rc=1)
        self.assertEqual(1, len(self.commands))
        self.assertEqual("failed", self.state["tasks"][0]["status"])


if __name__ == "__main__":
    unittest.main()

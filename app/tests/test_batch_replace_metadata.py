"""Batch replacement must preserve two matching generations of a saved book."""
import contextlib
import errno
import hashlib
import io
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx2
from openai import APIConnectionError, NotFoundError

import book_state_transaction as books
import bracket_roles as br
import core
from routers import script, scripts_library
from sound_design_registry import (ACTIVE_CUES, MAX_REGISTRY_BYTES, get_saved_sound_design_path,
                                   get_sound_design_registry_bytes)
from sound_design_renditions import (ACTIVE_RENDITIONS, MAX_RENDITION_BYTES,
                                     get_saved_sound_renditions_path, get_sound_rendition_ledger_bytes)
import three_pass_generate as worker
from tests.test_sound_design_registry import registry as make_sound_registry
from tests.test_support import can_symlink, write_three_pass_completion_manifest
import ghislaine_book_journal
import ghislaine_book_exchange
import ghislaine_book_workspace_cleanup
import ghislaine_book_transaction_recovery
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY

OLD = b'[{"text":"Old words."}]\r\n'
META = b'{"book_id":"prior", "strip_front_matter":true,"foreign":1}\r\n'
NEW = [{"speaker": "NARRATOR", "text": "New words.", "instruct": "Read."}]


def config():
    return {"llm_mode": "local", "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1"},
            "generation": {"max_tokens": 4096}}


def run_worker(root, command, entries, *, write_manifest=write_three_pass_completion_manifest):
    """Run the dispatched CLI with synthetic generation and a bound manifest."""
    def generate(*args, **kwargs):
        write_manifest(
            worker.three_pass_manifest_path(kwargs["output_path"]), entries,
            run_id=kwargs["run_id"], source_normalizations=kwargs["source_normalizations"],
            status="publishing" if kwargs.get("defer_final_publication") else "complete")
        return entries

    with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
            patch.object(sys, "argv", command[2:]), \
            patch.object(worker, "load_app_config", return_value=config()), \
            patch.object(worker, "ensure_ideal_settings", return_value=(False, {"context_length": 32768}, "test")), \
            patch.object(worker, "make_run_client", return_value=object()), \
            patch.object(worker, "run_three_pass", side_effect=generate), contextlib.redirect_stdout(io.StringIO()) as log:
        worker.main()
    return log.getvalue()


class BatchReplacementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.library = self.root / "scripts"
        self.library.mkdir()
        self.output = self.library / "my.book.json"
        self.meta = self.library / "my.book.meta.json"
        self.output.write_bytes(OLD)
        self.meta.write_bytes(META)
        self.source = self.root / "my.book.txt"
        self.source.write_text("“New words.”", encoding="utf-8")
        self.manifest = Path(worker.three_pass_manifest_path(str(self.output)))
        self.params = SimpleNamespace(bracket_roles=br.get_bracket_roles({"square": "speech"}), model_system=True)

    def publish(self, guard=lambda: None):
        return worker.publish_batch_replacement(
            self.root, str(self.output), b"[]", b'{"status":"complete"}',
            params=self.params, strip_front_matter=False, source_normalizations=[{"change": "test"}],
            before_replace=guard)

    def dispatch(self, exit_code=0, *, replace=True):
        state = {"logs": [], "tasks": [{}]}
        job = dict(index=0, input_path=str(self.source), output_path=str(self.output),
                   filename=self.source.name, safe_stem=self.output.stem, backup_output=replace,
                   strip_front_matter=False, bracket_roles=self.params.bracket_roles, model_system=True)

        def stream(command, *args, **kwargs):
            if replace:
                self.worker_log = run_worker(self.root, command, NEW)
            return exit_code, []

        with patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", side_effect=stream), \
                patch_family(SCRIPT_ROUTER_FAMILY, "_saved_book_meta_path", return_value=str(self.meta)), \
                patch_family(SCRIPT_ROUTER_FAMILY, "save_batch_bracket_choice", wraps=script.save_batch_bracket_choice) as late:
            script._run_batch_script_from_snapshot(
                job, state, None, {}, str(self.source), hashlib.sha256(self.source.read_bytes()).hexdigest(),
                None, worker.get_batch_config_digest(config()))
            late.assert_not_called()
        return state["tasks"][0]["status"]

    def test_reserve_before_output_lock_only_for_replace_policy(self):
        events = []

        @contextlib.contextmanager
        def reserve(path):
            events.append(("reserve", path))
            yield
            events.append(("release", path))

        @contextlib.contextmanager
        def lock(path):
            events.append(("lock", path))
            yield
            events.append(("unlock", path))

        output = str(self.output)
        job = dict(output_path=output, input_path=str(self.source))
        with patch_family(SCRIPT_ROUTER_FAMILY, "ensure_saved_book_destination_available", reserve), \
                patch_family(SCRIPT_ROUTER_FAMILY, "file_lock", lock):
            for policy in json.loads('["replace", "version", "cancel"]'):
                events.clear()
                with script.ensure_batch_script_output(dict(job, collision_policy=policy, index=0),
                                                       {"logs": []}) as prepared:
                    if policy == "cancel":
                        self.assertEqual("skipped", prepared)
                        self.assertEqual([("lock", output)], events)
                        continue
                    self.assertEqual(policy == "replace", prepared["backup_output"])
                    events.append(("generate", prepared["output_path"]))
                if policy == "replace":
                    self.assertEqual([(event, output) for event in ("reserve", "lock", "generate", "unlock", "release")],
                                     events)
                else:
                    self.assertEqual(["lock", "unlock", "lock", "generate", "unlock"], [e for e, _ in events])

    def test_parallel_replacements_hold_distinct_destinations_together(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        import core

        start, claimed = Barrier(4), Barrier(4)

        def reserve(i):
            output = self.library / f"book{i}.json"
            output.write_bytes(OLD)
            job = dict(output_path=str(output), input_path=str(self.source), collision_policy="replace")
            start.wait(timeout=5)
            with script.ensure_batch_script_output(job, {}) as prepared:
                claimed.wait(timeout=5)
                return prepared["backup_output"]

        with patch.object(core, "DATA_DIR", str(self.root)), ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual([True] * 4, list(pool.map(reserve, range(4))))

    def test_dispatched_replacement_uses_only_run_metadata_even_on_late_error(self):
        for rc in (0, 1):
            with self.subTest(rc=rc):
                self.meta.write_bytes(META)
                self.assertEqual("failed" if rc else "done", self.dispatch(rc))
                self.assertEqual(NEW, json.loads(self.output.read_bytes()))
                self.assertEqual({"strip_front_matter": False, br.BRACKET_ROLES_KEY: self.params.bracket_roles,
                                  br.MODEL_SYSTEM_KEY: True}, json.loads(self.meta.read_bytes()))
                manifest = json.loads(self.manifest.read_bytes())
                self.assertNotIn("publication", manifest)
                self.assertEqual("complete", manifest["status"])
                self.assertEqual("complete", manifest["completion"]["status"])
                self.assertEqual(hashlib.sha256(self.output.read_bytes()).hexdigest(),
                                 manifest["completion"]["script_sha256"])

    def run_finished_book(self, *, replace, available, before_run=None, declared_context=32768,
                          manual=False, models_response=None, recheck=True, client=None,
                          batch=True, send_digest=True, strip_front_matter=True):
        """Use the batch command and the real worker. Only the initial run needs speakers and notes."""
        settings = config()
        if declared_context is not None:
            settings["llm_local"]["context_length"] = declared_context
        if manual:
            settings["llm_local"]["transport"] = "manual"
        settings["generation"]["three_pass_segmentation"] = "quotes"
        settings["generation"]["three_pass_turn_slip_recheck"] = recheck
        cast = self.root / "cast.json"
        command = script.build_generate_script_command(
            str(self.source), output_path=str(self.output), cast_file=str(cast) if cast.exists() else None,
            cast_aliases=cast.exists(), strip_front_matter=strip_front_matter)
        if batch:
            command.extend(["--batch-source-snapshot", str(self.source), hashlib.sha256(self.source.read_bytes()).hexdigest()])
            if send_digest:
                command.extend(["--batch-config-sha256", worker.get_batch_config_digest(settings)])
        if replace:
            command.append("--batch-backup-output")

        def attribute(_client, _model, batch, *_args, **_kwargs):
            self.assertFalse(replace)
            return ([{"text": row["text"], "speaker": "NITA" if row["text"] == "It was late," else "OLAF"}
                     for row in batch], [])

        def instruct(_client, _model, batch, *_args, **_kwargs):
            self.assertFalse(replace)
            return [dict(row, instruct="Read calmly.") for row in batch]

        def old_step(_client, _model, _params, _segmented, named, *_args, answers, **_kwargs):
            self.assertFalse(replace)
            return {"speakers": [row["speaker"] for row in named], "answers": answers, "summary": {}}

        def client_factory(*_args):
            if before_run:
                before_run()
            if client is not None:
                return client
            request = httpx2.Request("GET", "http://localhost:1234/v1/models")

            def list_models():
                if models_response is None:
                    raise APIConnectionError(request=request)
                if models_response == 404:
                    raise NotFoundError("No model list", response=httpx2.Response(404, request=request), body=None)
                return object()

            models = SimpleNamespace(with_raw_response=SimpleNamespace(list=list_models))
            return SimpleNamespace(with_options=lambda **_: SimpleNamespace(models=models))

        status = {"available": available, "context_length": 32768 if available else None}
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(self.root)}), \
                patch.object(sys, "argv", command[2:]), patch.object(worker, "load_app_config", return_value=settings), \
                patch.object(worker, "ensure_ideal_settings", return_value=(False, status, "fixture")), \
                patch.object(worker, "attribute_batch_voted", side_effect=attribute), \
                patch.object(worker, "instruct_batch", side_effect=instruct), \
                patch.object(worker, "recheck_turn_slips", side_effect=old_step), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            worker.main(client_factory=client_factory)
        return log.getvalue()

    def finish_old_book(self, *, declared_context=32768, available=True, batch=True, send_digest=True, client=None):
        self.output.unlink()
        self.meta.unlink()
        self.source.write_text("“It was late,” said Olaf, “and it was dark by then.”", encoding="utf-8")
        self.run_finished_book(replace=False, available=available, declared_context=declared_context,
                               batch=batch, send_digest=send_digest, client=client)
        self.assertEqual("NITA", json.loads(self.output.read_bytes())[0]["speaker"])
        self.meta.write_bytes(META)
        Path(get_saved_sound_design_path(str(self.output))).write_bytes(b"{}")

    def remove_batch_telemetry(self):
        manifest = json.loads(self.manifest.read_bytes())
        for key in ("runtime_available", "context_length", "batch_inputs"):
            manifest["telemetry"].pop(key, None)
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")

    def test_offline_replace_keeps_the_finished_book_and_all_its_companions(self):
        self.finish_old_book()
        self.remove_batch_telemetry()

        def files():
            return {p.name: p.read_bytes() for p in self.library.iterdir() if p.is_file() and p.suffix != ".lock"}

        before = files()
        for _ in range(2):
            log = self.run_finished_book(replace=True, available=False)
            self.assertEqual(before, files())
            self.assertIn("Kept the finished script", log)
        log = self.run_finished_book(replace=True, available=True)
        self.assertIn("Backed up existing script", log)
        self.assertEqual(META, next(self.library.glob("my.book.meta.json.bak-*")).read_bytes())

    def test_offline_replace_rechecks_the_upload_before_reporting_success(self):
        self.finish_old_book()
        before = self.output.read_bytes()
        with self.assertRaises(ValueError):
            self.run_finished_book(replace=True, available=False,
                                   before_run=lambda: self.source.write_text("The upload changed.", encoding="utf-8"))
        self.assertEqual(before, self.output.read_bytes())
        self.assertEqual(META, self.meta.read_bytes())

    def test_offline_replace_can_verify_a_previously_detected_context(self):
        (self.root / "cast.json").write_text(json.dumps({
            "cast": [{"name": "OLAF", "aliases": ["OLF"]}, {"name": "NITA", "aliases": ["NIA"]}]}), encoding="utf-8")
        self.finish_old_book(declared_context=None)
        before = self.manifest.read_bytes()
        log = self.run_finished_book(replace=True, available=False, declared_context=None)
        self.assertIn("Kept the finished script", log)
        self.assertEqual(before, self.manifest.read_bytes())
        self.assertEqual(META, self.meta.read_bytes())

    def test_offline_replace_keeps_a_book_whose_live_context_was_below_its_declaration(self):
        self.finish_old_book(declared_context=65536)
        before = {path: path.read_bytes() for path in (self.output, self.meta, self.manifest)}
        log = self.run_finished_book(replace=True, available=False, declared_context=65536)
        self.assertIn("Kept the finished script", log)
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        self.assertEqual([], list(self.library.glob("my.book.json.bak-*")))

    def test_legacy_replace_with_no_native_probe_still_backs_up_when_the_server_answers(self):
        self.finish_old_book(available=False)
        self.remove_batch_telemetry()
        original = self.output.read_bytes()
        log = self.run_finished_book(replace=True, available=False, models_response=404)
        self.assertIn("Backed up existing script", log)
        self.assertEqual(original, next(self.library.glob("my.book.json.bak-*")).read_bytes())

    def test_offline_replace_keeps_normal_backup_for_changed_source_bytes(self):
        self.finish_old_book()
        original = self.output.read_bytes()
        self.source.write_bytes(b"\xef\xbb\xbf" + self.source.read_bytes())
        log = self.run_finished_book(replace=True, available=False)
        self.assertIn("Backed up existing script", log)
        self.assertEqual(original, next(self.library.glob("my.book.json.bak-*")).read_bytes())

    def test_offline_replace_keeps_normal_backup_for_changed_recheck_settings(self):
        self.finish_old_book()
        original = self.output.read_bytes()
        log = self.run_finished_book(replace=True, available=False, recheck=False)
        self.assertIn("Backed up existing script", log)
        self.assertEqual(original, next(self.library.glob("my.book.json.bak-*")).read_bytes())

    def test_legacy_probe_uses_one_bounded_model_list_request(self):
        from llm_provider import OpenAI

        self.finish_old_book()
        for result in ("timeout", "connection", 200, 404, 503):
            self.remove_batch_telemetry()
            calls = []

            def respond(request, result=result, calls=calls):
                calls.append((request.method, request.url.path, request.extensions["timeout"]["read"]))
                if result == "timeout":
                    raise httpx2.ReadTimeout("Slow model list", request=request)
                if result == "connection":
                    raise httpx2.ConnectError("No connection", request=request)
                return httpx2.Response(result, text="No model details")

            with self.subTest(result=result), OpenAI(
                    api_key="fixture", base_url="http://localhost:1234/v1",
                    http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
                before = self.manifest.read_bytes()
                count = len(list(self.library.glob("my.book.json.bak-*")))
                log = self.run_finished_book(replace=True, available=False, client=client)
                self.assertEqual([("GET", "/v1/models", 3)], calls)
                if result in ("timeout", "connection"):
                    self.assertIn("Kept the finished script", log)
                    self.assertEqual(before, self.manifest.read_bytes())
                else:
                    self.assertIn("Backed up existing script", log)
                    count += 1
                self.assertEqual(count, len(list(self.library.glob("my.book.json.bak-*"))))

    def test_legacy_probe_without_a_model_list_leaves_replacement_to_the_worker(self):
        self.finish_old_book()
        self.remove_batch_telemetry()
        log = self.run_finished_book(replace=True, available=False, client=object())
        self.assertIn("Backed up existing script", log)
        self.assertEqual(META, next(self.library.glob("my.book.meta.json.bak-*")).read_bytes())

    def test_legacy_model_list_headers_still_count_when_the_body_times_out(self):
        from llm_provider import OpenAI

        self.finish_old_book()
        self.remove_batch_telemetry()
        original = self.output.read_bytes()
        calls = []
        private_detail = "Synthetic private provider detail"

        class SlowBody(httpx2.SyncByteStream):
            def __iter__(self):
                yield b"{"
                raise httpx2.ReadTimeout(private_detail)

        def respond(request):
            calls.append((request.method, request.url.path, request.extensions["timeout"]["read"]))
            return httpx2.Response(200, stream=SlowBody())

        with OpenAI(api_key="fixture", base_url="http://localhost:1234/v1",
                    http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
            log = self.run_finished_book(replace=True, available=False, client=client)
        self.assertEqual([("GET", "/v1/models", 3)], calls)
        self.assertIn("Backed up existing script", log)
        self.assertEqual(original, next(self.library.glob("my.book.json.bak-*")).read_bytes())
        self.assertNotIn(private_detail, log)

    def test_legacy_failover_outage_checks_every_provider_without_switching(self):
        from llm_provider import FailoverClient, OpenAI

        calls = []
        secondary_available = True

        def respond(request):
            calls.append((request.url.host, request.method, request.url.path,
                          request.extensions["timeout"]["read"]))
            if request.url.host == "primary.localhost":
                raise httpx2.ConnectError("Synthetic connection failure", request=request)
            if not secondary_available:
                raise httpx2.ReadTimeout("Synthetic timeout", request=request)
            return httpx2.Response(200, text="The model server answered")

        with OpenAI(api_key="fixture", base_url="http://primary.localhost/v1",
                    http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as primary, \
                OpenAI(api_key="fixture", base_url="http://secondary.localhost/v1",
                       http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as secondary:
            client = FailoverClient(primary, "fixture", secondary, "other-fixture")
            self.finish_old_book(client=client)
            self.remove_batch_telemetry()
            expected = [("primary.localhost", "GET", "/v1/models", 3),
                        ("secondary.localhost", "GET", "/v1/models", 3)]
            original = self.output.read_bytes()
            online = self.run_finished_book(replace=True, available=False, client=client)
            self.assertIn("Backed up existing script", online)
            self.assertEqual(original, next(self.library.glob("my.book.json.bak-*")).read_bytes())
            self.assertEqual(expected, calls)
            self.assertFalse(client.switched)

            self.remove_batch_telemetry()
            before = {path: path.read_bytes() for path in (self.output, self.meta, self.manifest)}
            calls.clear()
            secondary_available = False
            offline = self.run_finished_book(replace=True, available=False, client=client)
            self.assertIn("Kept the finished script", offline)
            self.assertEqual(before, {path: path.read_bytes() for path in before})
            self.assertEqual(1, len(list(self.library.glob("my.book.json.bak-*"))))
            self.assertEqual(expected, calls)
            self.assertFalse(client.switched)

    def test_native_runtime_history_does_not_hide_a_reachable_secondary(self):
        from llm_provider import OpenAI

        settings = config()
        settings.update(llm_failover=True, llm_remote={
            "base_url": "http://secondary.localhost/v1", "model_name": "second"})
        calls = []
        reachable = set()

        def respond(request):
            calls.append((request.url.host, request.method, request.url.path, request.extensions["timeout"]["read"]))
            if request.url.host not in reachable:
                raise httpx2.ConnectError("Synthetic connection failure", request=request)
            return httpx2.Response(200, text="Ready")

        with contextlib.ExitStack() as stack:
            def make_client(profile, _timeout):
                return stack.enter_context(OpenAI(api_key="fixture", base_url=profile["base_url"],
                                                  http_client=httpx2.Client(transport=httpx2.MockTransport(respond))))

            stack.enter_context(patch(f"{__name__}.config", return_value=settings))
            with patch("llm_provider.make_llm_client", side_effect=make_client):
                client = worker.make_run_client(settings, settings["llm_local"], 30)
            self.finish_old_book(client=client)
            manifest = self.manifest.read_bytes()
            self.assertIs(json.loads(manifest)["telemetry"]["runtime_available"], True)
            original = self.output.read_bytes()
            expected = [("localhost", "GET", "/v1/models", 3), ("secondary.localhost", "GET", "/v1/models", 3)]
            offline = self.run_finished_book(replace=True, available=False, client=client)
            self.assertIn("Kept the finished script", offline)
            self.assertEqual(manifest, self.manifest.read_bytes())
            self.assertEqual([], list(self.library.glob("my.book.json.bak-*")))
            self.assertFalse(client.switched)
            self.assertEqual(expected, calls)
            calls.clear()
            reachable.add("secondary.localhost")
            log = self.run_finished_book(replace=True, available=False, client=client)
            self.assertIn("Backed up existing script", log)
            self.assertEqual(original, next(self.library.glob("my.book.json.bak-*")).read_bytes())
            self.assertEqual(expected, calls)
            self.assertFalse(client.switched)

    def test_batch_inputs_are_absent_on_a_single_book(self):
        self.finish_old_book(batch=False)
        telemetry = json.loads(self.manifest.read_bytes())["telemetry"]
        self.assertNotIn("batch_inputs", telemetry)
        self.assertNotIn("runtime_available", telemetry)
        log = self.run_finished_book(replace=True, available=False, models_response=200)
        self.assertIn("Backed up existing script", log)

    def test_batch_without_a_dispatch_digest_still_records_the_settings(self):
        self.finish_old_book(send_digest=False)
        telemetry = json.loads(self.manifest.read_bytes())["telemetry"]
        self.assertIn("batch_inputs", telemetry)
        inputs = telemetry["batch_inputs"]
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), inputs["source_sha256"])
        self.assertRegex(inputs["config_sha256"], r"^[0-9a-f]{64}$")
        self.assertIs(inputs["strip_front_matter"], True)
        self.assertIs(telemetry["runtime_available"], True)
        log = self.run_finished_book(replace=True, available=False)
        self.assertIn("Kept the finished script", log)
        log = self.run_finished_book(replace=True, available=False, recheck=False, send_digest=False)
        self.assertIn("Backed up existing script", log)

    def test_damaged_batch_inputs_cannot_authorize_an_offline_skip(self):
        self.finish_old_book()
        manifest = json.loads(self.manifest.read_bytes())
        inputs = manifest["telemetry"]["batch_inputs"]
        for bad in (None, [], "invalid", {}, dict(inputs, config_sha256=None), dict(inputs, strip_front_matter=1),
                    *({k: v for k, v in inputs.items() if k != missing} for missing in inputs)):
            with self.subTest(inputs=bad), patch.object(worker, "run_three_pass", side_effect=KeyboardInterrupt):
                manifest["telemetry"]["batch_inputs"] = bad
                self.manifest.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(KeyboardInterrupt):
                    self.run_finished_book(replace=True, available=False)

    def test_offline_replace_honors_a_new_front_matter_choice(self):
        self.finish_old_book()
        log = self.run_finished_book(replace=True, available=False, strip_front_matter=False)
        self.assertIn("Backed up existing script", log)
        self.assertEqual(META, next(self.library.glob("my.book.meta.json.bak-*")).read_bytes())
        self.assertIs(json.loads(self.meta.read_bytes())["strip_front_matter"], False)

    def test_offline_replace_needs_matching_completion_evidence(self):
        self.finish_old_book()
        checkpoint = Path(worker.three_pass_checkpoint_path(str(self.output)))
        original = {path: path.read_bytes() for path in (checkpoint, self.manifest, self.output)}
        saved = json.loads(original[checkpoint])
        manifest = json.loads(original[self.manifest])
        first, *rest = saved["annotated"]
        # A normal worker must decide these cases. Stop it before it can write new progress.
        with patch.object(worker, "run_three_pass", side_effect=KeyboardInterrupt):
            for case, path, changed in (
                    ("manual transport", None, None),
                    ("unverified even on success", self.manifest, dict(
                        manifest, telemetry=dict(manifest["telemetry"], runtime_available=False))),
                    ("active receipt", self.manifest, dict(manifest, publication={
                        "script_sha256": manifest["completion"]["script_sha256"]})),
                    ("edited output", self.output, NEW),
                    ("other settings", self.manifest, dict(manifest, fingerprint={})),
                    ("publishing", self.manifest, dict(manifest, status="publishing",
                                                       completion=dict(manifest["completion"], status="publishing"))),
                    ("wrong count", self.manifest, dict(manifest, completion=dict(manifest["completion"], entries=0))),
                    ("not finished", checkpoint, dict(saved, stage="instruct")),
                    ("failed", checkpoint, dict(saved, failed={"pass": "instruct"})),
                    ("failed segment", checkpoint, dict(saved, resolutions=["fail"])),
                    ("diagnostic", checkpoint, dict(saved, diagnostic_failures=[{"pass": "dialogue_map"}])),
                    ("pending", checkpoint, dict(saved, annotated=[None, *rest])),
                    ("missing row", checkpoint, dict(saved, annotated=saved["annotated"][:-1])),
                    ("unchecked note", checkpoint, dict(saved, annotated=[dict(first, instruct_unchecked=True), *rest])),
                    ("unchecked speaker", checkpoint, dict(saved, named=[
                        dict(saved["named"][0], attribution_unchecked=["test"]), *saved["named"][1:]])),
                    ("changed note", checkpoint, dict(saved, annotated=[dict(first, instruct="Slowly."), *rest]))):
                with self.subTest(case):
                    if path:
                        path.write_text(json.dumps(changed), encoding="utf-8")
                    try:
                        with self.assertRaises(KeyboardInterrupt):
                            self.run_finished_book(replace=True, available=False, manual=path is None)
                    finally:
                        if path:
                            path.write_bytes(original[path])

    def test_failed_new_output_never_records_a_bracket_choice(self):
        self.output.unlink()
        self.meta.unlink()
        for rc in (1, -1):
            with self.subTest(rc=rc):
                self.assertEqual("failed", self.dispatch(rc, replace=False))
                self.assertFalse(self.meta.exists())

    def test_dispatch_binds_source_repairs_and_reports_the_actual_backup(self):
        raw = "“" + " ".join(["Hello"] * 20) + "?”"
        self.source.write_text(raw, encoding="utf-8")
        _, prepared = worker.get_preprocessed_source(raw, strip_front_matter=False)
        changes = prepared["source_normalizations"]
        self.assertEqual(1, len(changes))
        self.assertEqual("done", self.dispatch())
        backup, = self.library.glob("my.book.json.bak-*")
        self.assertIn(f"Backed up existing script as '{backup.name}'.", self.worker_log.splitlines())
        metadata = json.loads(self.meta.read_bytes())
        self.assertEqual(changes, metadata.get("source_normalizations"))
        self.assertEqual(hashlib.sha256(self.output.read_bytes()).hexdigest(),
                         metadata.get("source_normalizations_script_sha256"))
        manifest = json.loads(self.manifest.read_bytes())
        self.assertEqual(changes, manifest["source_normalizations"])
        expected = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        self.assertFalse(expected.isascii())
        self.assertEqual(expected, self.manifest.read_bytes())

    def test_nonfinite_metadata_or_manifest_cannot_replace_the_book(self):
        with self.assertRaises(ValueError):
            worker.publish_batch_replacement(
                self.root, str(self.output), b"[]", b"{}", params=self.params, strip_front_matter=True,
                source_normalizations=[{"offset": float("nan")}], before_replace=lambda: None)

        def overflow(path, *args, **kwargs):
            write_three_pass_completion_manifest(path, *args, **kwargs)
            # A valid JSON number can overflow a float when the worker reloads it.
            manifest = Path(path)
            manifest.write_bytes(manifest.read_bytes()[:-1] + b', "seconds": 1e999}')

        command = script.build_generate_script_command(str(self.source), output_path=str(self.output))
        command.extend(["--batch-source-snapshot", str(self.source),
                        hashlib.sha256(self.source.read_bytes()).hexdigest(), "--batch-backup-output"])
        with self.assertRaises(ValueError):
            run_worker(self.root, command, NEW, write_manifest=overflow)
        self.assertEqual((OLD, META), (self.output.read_bytes(), self.meta.read_bytes()))
        self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_script_size_limit_applies_to_backup_and_recheck(self):
        import project_scope_files as scope
        with patch.object(scope, "capture_scope_file", wraps=scope.capture_scope_file) as capture:
            self.publish()
        limits = [call.kwargs.get("limit", scope.MAX_SCOPE_METADATA_BYTES) for call in capture.call_args_list
                  if call.args[1] == self.output.name]
        self.assertEqual([scope.MAX_SCRIPT_BYTES, scope.MAX_SCRIPT_BYTES], limits)

    def test_publication_controls_require_keywords(self):
        signature = inspect.signature(worker.publish_batch_replacement)
        with self.assertRaises(TypeError):
            signature.bind(self.root, str(self.output), b"[]", b"{}", self.params, False, [], lambda: None)

    def test_active_cli_backs_up_only_on_explicit_request(self):
        active = self.root / "annotated_script.json"
        active.write_bytes(OLD)
        command = script.build_generate_script_command(str(self.source), output_path=str(active))
        with patch("script_selection_binding.publish_active_cli_generation",
                   return_value={"pronunciation_rule_losses": []}):
            run_worker(self.root, command, NEW)
            self.assertEqual([], list(self.root.glob("annotated_script.json.bak-*")))
            command.extend(["--batch-source-snapshot", str(self.source),
                            hashlib.sha256(self.source.read_bytes()).hexdigest(), "--batch-backup-output"])
            log = run_worker(self.root, command, NEW)
            backups = list(self.root.glob("annotated_script.json.bak-*"))
            self.assertEqual([OLD], [path.read_bytes() for path in backups])
            self.assertIn(f"Backed up existing script as '{backups[0].name}'.", log.splitlines())
            # When the active script does not exist yet, --batch-backup-output creates no backup.
            backups[0].unlink()
            active.unlink()
            with patch.object(worker, "backup_file_with_timestamp",
                              return_value=str(self.root / "annotated_script.json.bak-unexpected")) as backup_fn:
                missing_log = run_worker(self.root, command, NEW)
            backup_fn.assert_not_called()
            self.assertEqual([], list(self.root.glob("annotated_script.json.bak-*")))
            self.assertFalse(any("Backed up existing script" in line for line in missing_log.splitlines()))

    def test_backups_restore_exact_bytes_or_remove_previously_absent_metadata(self):
        for prior in (META, b"", b"damaged", None):
            with self.subTest(prior=prior):
                if prior is None:
                    self.meta.unlink()
                else:
                    self.meta.write_bytes(prior)
                backup = self.publish()
                self.assertTrue(backup.startswith("my.book.json.bak-"))
                suffix = backup[len(self.output.name):]
                companion = self.library / (self.meta.name + suffix)
                absent = Path(str(companion) + ".absent")
                self.assertEqual(prior is None, absent.exists())
                self.assertEqual(prior is not None, companion.exists())
                self.assertTrue((self.library / backup).is_file())
                self.assertEqual(b"[]", self.output.read_bytes())
                self.assertEqual({"strip_front_matter": False, br.BRACKET_ROLES_KEY: self.params.bracket_roles,
                                  br.MODEL_SYSTEM_KEY: True, "source_normalizations": [{"change": "test"}],
                                  "source_normalizations_script_sha256": hashlib.sha256(b"[]").hexdigest()},
                                 json.loads(self.meta.read_bytes()))
                restore = {self.output.name: (self.library / backup).read_bytes()}
                if companion.exists():
                    restore[self.meta.name] = companion.read_bytes()
                else:
                    self.assertEqual(b"", absent.read_bytes())
                self.assertFalse(any(scripts_library._is_saved_book_filename(p.name)
                                     for p in self.library.glob("*.bak-*")))
                with books.ensure_saved_book_state(self.root, self.library):
                    books.apply_book_state_locked(self.library, restore, [self.meta.name] if absent.exists() else [])
                self.assertEqual(OLD, self.output.read_bytes())
                self.assertEqual(prior, self.meta.read_bytes() if self.meta.exists() else None)

    def test_backup_collision_and_disappeared_script_refuse_publication(self):
        for name in ("my.book.json.bak-1", "my.book.meta.json.bak-1", "my.book.meta.json.bak-1.absent"):
            with self.subTest(name=name), patch("utils.get_timestamped_backup_path", return_value="my.book.json.bak-1"):
                collision = self.library / name
                collision.write_bytes(b"existing")
                with self.assertRaisesRegex(ValueError, "^Batch backup already exists$"):
                    self.publish()
                self.assertEqual(b"existing", collision.read_bytes())
                collision.unlink()
                self.assertEqual((OLD, META), (self.output.read_bytes(), self.meta.read_bytes()))
        self.output.unlink()
        with self.assertRaisesRegex(ValueError, "^Saved script disappeared before batch replacement$"):
            self.publish()
        self.assertFalse(self.output.exists())

    def test_changed_backup_inputs_are_preserved(self):
        for path in (self.output, self.meta):
            with self.subTest(name=path.name):
                self.output.write_bytes(OLD)
                self.meta.write_bytes(META)
                with self.assertRaisesRegex(ValueError, "^Saved book changed before batch replacement$"):
                    self.publish(lambda target=path: target.write_bytes(b"edited"))
                self.assertEqual(b"edited", path.read_bytes())
                self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_disk_failure_between_live_writes_rolls_back_backups_and_pair(self):
        def fail():
            if self.output.read_bytes() == b"[]" and self.meta.read_bytes() == META:
                raise OSError(errno.ENOSPC, "full")

        with self.assertRaisesRegex(OSError, "full"):
            self.publish(fail)
        self.assertEqual((OLD, META), (self.output.read_bytes(), self.meta.read_bytes()))
        self.assertFalse(self.manifest.exists())
        self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_interrupted_publication_recovers_on_saved_book_admission_in_either_order(self):
        from tests.test_support import intercept_book_publications
        apply = books.apply_book_state_locked

        def interrupt(target):
            if target == first:
                raise books.BookJournalPublicationUncertain("stopped")

        def reorder(root, replacements, removals, **kwargs):
            rows = dict(replacements)
            rows[second.name] = rows.pop(second.name)
            return apply(root, rows, removals, **kwargs)

        for first, second in ((self.output, self.meta), (self.meta, self.output)):
            with self.subTest(first=first.name), patch.object(books, "apply_book_state_locked", side_effect=reorder), \
                    intercept_book_publications(books, after=interrupt):
                with self.assertRaisesRegex(books.BookJournalPublicationUncertain, "stopped"):
                    self.publish()
                self.assertTrue((self.library / books.JOURNAL).exists())
                self.assertNotEqual(OLD if first == self.output else META, first.read_bytes())
                self.assertEqual(OLD if second == self.output else META, second.read_bytes())
            with books.ensure_saved_book_state(self.root, self.library):
                self.assertEqual((OLD, META), (self.output.read_bytes(), self.meta.read_bytes()))
                self.assertFalse(self.manifest.exists())
                self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_metadata_replace_error_rolls_back(self):
        from tests.test_support import intercept_book_publications
        failed = []

        def deny(target):
            if target == self.meta and not failed:
                failed.append(target)
                raise PermissionError("replace refused")

        with intercept_book_publications(books, before=deny), self.assertRaisesRegex(PermissionError, "replace refused"):
            self.publish()
        self.assertEqual([self.meta], failed)
        self.assertEqual((OLD, META), (self.output.read_bytes(), self.meta.read_bytes()))
        self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_default_choice_clears_old_roles_under_saved_book_and_metadata_locks(self):
        self.params.bracket_roles = None
        self.params.model_system = False
        self.meta.write_bytes(b'{"model_system":true,"three_pass_bracket_roles":{"square":"system"}}')
        observations = []

        def guard():
            observations.append(books.is_book_state_admitted(self.library))
            with self.assertRaises(TimeoutError), worker.file_lock(self.meta, timeout=0):
                self.fail("metadata was unlocked")

        self.publish(guard)
        self.assertTrue(observations and all(observations))
        self.assertNotIn(br.BRACKET_ROLES_KEY, json.loads(self.meta.read_bytes()))
        self.assertNotIn(br.MODEL_SYSTEM_KEY, json.loads(self.meta.read_bytes()))

    def test_parent_journal_or_invalid_metadata_target_blocks_publication(self):
        journal = self.root / books.JOURNAL
        journal.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Active-book recovery"):
            self.publish()
        journal.unlink()
        self.meta.unlink()
        self.meta.mkdir()
        with self.assertRaises((OSError, ValueError)):
            self.publish()
        self.assertEqual(OLD, self.output.read_bytes())
        self.assertTrue(self.meta.is_dir())
        self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_ensure_batch_script_output_recovers_before_collision_and_releases_journal(self):
        events = []

        @contextlib.contextmanager
        def reserve(path):
            events.append(("reserve", path))
            yield
            events.append(("release", path))

        @contextlib.contextmanager
        def recover(data_dir, scripts_dir):
            events.append(("recover_enter", str(data_dir), str(scripts_dir)))
            yield
            events.append(("recover_exit", str(data_dir), str(scripts_dir)))

        @contextlib.contextmanager
        def lock(path):
            events.append(("lock", path))
            yield
            events.append(("unlock", path))

        real_resolve = script._resolve_batch_output_path

        def resolve(*args, **kwargs):
            events.append(("resolve", args[0]))
            return real_resolve(*args, **kwargs)

        output = str(self.output)
        job = dict(output_path=output, input_path=str(self.source))
        with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(self.root)), \
                patch_family(SCRIPT_ROUTER_FAMILY, "ensure_saved_book_destination_available", reserve), \
                patch_family(SCRIPT_ROUTER_FAMILY, "ensure_saved_book_state", recover), \
                patch_family(SCRIPT_ROUTER_FAMILY, "file_lock", lock), \
                patch_family(SCRIPT_ROUTER_FAMILY, "_resolve_batch_output_path", side_effect=resolve):
            for policy in ("replace", "version", "cancel"):
                events.clear()
                with script.ensure_batch_script_output(dict(job, collision_policy=policy, index=0),
                                                       {"logs": []}) as prepared:
                    if policy == "cancel":
                        self.assertEqual("skipped", prepared)
                        continue
                    events.append(("generate", prepared["output_path"]))
                if policy == "replace":
                    self.assertEqual([
                        ("reserve", output),
                        ("recover_enter", str(self.root), str(self.library)),
                        ("recover_exit", str(self.root), str(self.library)),
                        ("lock", output),
                        ("resolve", output),
                        ("generate", output),
                        ("unlock", output),
                        ("release", output),
                    ], events)
                elif policy == "cancel":
                    self.assertEqual([
                        ("recover_enter", str(self.root), str(self.library)),
                        ("recover_exit", str(self.root), str(self.library)),
                        ("lock", output),
                        ("resolve", output),
                        ("unlock", output),
                    ], events)
                else:
                    self.assertEqual("recover_enter", events[0][0])
                    self.assertEqual("recover_exit", events[1][0])
                    self.assertEqual("lock", events[2][0])
                    self.assertEqual("resolve", events[3][0])

    def test_worker_main_recovers_saved_journal_before_run_three_pass_and_releases_it(self):
        from tests.test_support import intercept_book_publications

        def interrupt(target):
            if target == self.output:
                raise books.BookJournalPublicationUncertain("stopped")

        with intercept_book_publications(books, after=interrupt):
            with self.assertRaises(books.BookJournalPublicationUncertain):
                self.publish()
        self.assertTrue((self.library / books.JOURNAL).exists())

        observed = []

        def generate(*args, **kwargs):
            self.assertFalse((self.library / books.JOURNAL).exists())
            self.assertFalse(books.is_book_state_admitted(self.library))
            observed.append((self.output.read_bytes(), self.meta.read_bytes()))
            write_three_pass_completion_manifest(
                worker.three_pass_manifest_path(kwargs["output_path"]), NEW,
                run_id=kwargs["run_id"], source_normalizations=kwargs["source_normalizations"],
                status="publishing")
            return NEW

        command = script.build_generate_script_command(str(self.source), output_path=str(self.output))
        command.extend(["--batch-source-snapshot", str(self.source),
                        hashlib.sha256(self.source.read_bytes()).hexdigest(), "--batch-backup-output"])
        with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(self.root)}), \
                patch.object(sys, "argv", command[2:]), \
                patch.object(worker, "load_app_config", return_value=config()), \
                patch.object(worker, "ensure_ideal_settings", return_value=(False, {"context_length": 32768}, "test")), \
                patch.object(worker, "make_run_client", return_value=object()), \
                patch.object(worker, "run_three_pass", side_effect=generate), \
                contextlib.redirect_stdout(io.StringIO()):
            worker.main()
        self.assertEqual([(OLD, META)], observed)
        self.assertFalse((self.library / books.JOURNAL).exists())
        self.assertEqual(NEW, json.loads(self.output.read_bytes()))

        # Active-book CLI runs (chunks_path is not None) must not call saved-book recovery.
        active = self.root / "annotated_script.json"
        active.write_bytes(OLD)
        active_cmd = script.build_generate_script_command(str(self.source), output_path=str(active))
        active_cmd.extend(["--batch-source-snapshot", str(self.source),
                           hashlib.sha256(self.source.read_bytes()).hexdigest(), "--batch-backup-output"])
        with patch.object(books, "ensure_saved_book_state") as saved_recovery, \
                patch("script_selection_binding.publish_active_cli_generation",
                      return_value={"pronunciation_rule_losses": []}):
            run_worker(self.root, active_cmd, NEW)
        saved_recovery.assert_not_called()

        # Non-replacement saved-book runs (without --batch-backup-output) must not call saved-book recovery.
        fresh = self.library / "fresh.json"
        fresh_cmd = script.build_generate_script_command(str(self.source), output_path=str(fresh))
        fresh_cmd.extend(["--batch-source-snapshot", str(self.source),
                          hashlib.sha256(self.source.read_bytes()).hexdigest()])
        with patch.object(books, "ensure_saved_book_state") as saved_recovery:
            run_worker(self.root, fresh_cmd, NEW)
        saved_recovery.assert_not_called()

    def test_crashed_replacement_subprocess_retries_cleanly_under_both_journal_protocols(self):
        from tests.test_recovery_validation_matrix import _Harness, _factory, _payloads

        app_dir = str(Path(worker.__file__).resolve().parent)
        child_code = (
            "import contextlib, json, os, sys\n"
            "from pathlib import Path\n"
            "from unittest.mock import patch\n"
            "app_dir, root_str, cmd_json, point, use_v3 = sys.argv[1:6]\n"
            "sys.path.insert(0, app_dir)\n"
            "import ghislaine_book_exchange\n"
            "import ghislaine_book_journal\n"
            "import book_state_transaction as books\n"
            "import ghislaine_book_transaction_recovery\n"
            "import ghislaine_book_workspace_cleanup\n"
            "import source_upload_publication\n"
            "import three_pass_generate as worker\n"
            "from tests.refactor_patch_helpers import patch_family\n"
            "from tests.three_pass_family import THREE_PASS_FAMILY\n"
            "from tests.test_recovery_validation_matrix import _factory, _payloads\n"
            "from tests.test_support import intercept_book_publications\n"
            "root = Path(root_str)\n"
            "lib = root / 'scripts'\n"
            "out = lib / 'book.json'\n"
            "manifest = Path(worker.three_pass_manifest_path(str(out)))\n"
            "cmd = json.loads(cmd_json)\n"
            "orig_save = ghislaine_book_journal._save_journal\n"
            "orig_move = ghislaine_book_exchange._move\n"
            "def stop_journal(jroot, data, **kw):\n"
            "    res = orig_save(jroot, data, **kw)\n"
            "    if Path(jroot) == lib:\n"
            "        if point == 'journal_init' and data.get('phase') != 'committed':\n"
            "            os._exit(37)\n"
            "        if point == 'committed' and data.get('phase') == 'committed':\n"
            "            os._exit(37)\n"
            "    return res\n"
            "def stop_row(path):\n"
            "    if (point == 'script_write' and path == out) or (point == 'manifest_write' and path == manifest):\n"
            "        os._exit(37)\n"
            "def stop_move(src, dst, **kw):\n"
            "    res = orig_move(src, dst, **kw)\n"
            "    if point == 'portable_old_move' and Path(src) == out and Path(dst).name.startswith('old-'):\n"
            "        os._exit(37)\n"
            "    return res\n"
            "with contextlib.ExitStack() as st:\n"
            "    st.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}))\n"
            "    st.enter_context(patch.object(sys, 'argv', [cmd[0]] + cmd[3:]))\n"
            "    st.enter_context(patch_family(THREE_PASS_FAMILY, 'get_runtime_data_dir', return_value=str(root)))\n"
            "    st.enter_context(patch.object(worker, 'ensure_ideal_settings', return_value=(False, {'context_length': 32768}, 'test')))\n"
            "    st.enter_context(patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=stop_journal))\n"
            "    st.enter_context(intercept_book_publications(books, after=stop_row))\n"
            "    if use_v3 == '1':\n"
            "        st.enter_context(patch.object(source_upload_publication, 'probe_exchange_support', return_value=False))\n"
            "        st.enter_context(patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=stop_move))\n"
            "    worker.main(client_factory=_factory(_payloads()))\n"
        )
        old_script = b'[{"speaker":"NARRATOR","text":"Prior edition.","instruct":""}]'
        old_meta = b'{"book_id":"prior_book","strip_front_matter":true}'
        other_script = b'[{"speaker":"NARRATOR","text":"Other saved book.","instruct":""}]'
        old_cues = get_sound_design_registry_bytes(make_sound_registry("prior_book"))
        old_ledger = get_sound_rendition_ledger_bytes({"schema": 1, "book_id": "prior_book", "records": [], "keep": []})

        cases = (
            ("journal_init", False),
            ("script_write", False),
            ("manifest_write", False),
            ("committed", False),
            ("portable_old_move", True),
        )
        def run_case(point, portable_v3):
            harness = _Harness({})
            self.addCleanup(harness.close)
            root = harness.root.resolve()
            lib = root / "scripts"
            lib.mkdir(exist_ok=True)
            out = lib / "book.json"
            meta = out.with_suffix(".meta.json")
            cues = Path(get_saved_sound_design_path(out))
            ledger = Path(get_saved_sound_renditions_path(out))
            other = lib / "other.json"
            out.write_bytes(old_script)
            meta.write_bytes(old_meta)
            cues.write_bytes(old_cues)
            ledger.write_bytes(old_ledger)
            other.write_bytes(other_script)

            cfg = script.load_app_config(str(root / "config.json"))
            job = dict(
                index=0, filename="book.txt", input_path=str(harness.source),
                output_path=str(out), safe_stem="book", collision_policy="replace",
                strip_front_matter=False, dispatch_context=32768,
                dispatch_config_sha256=worker.get_batch_config_digest(cfg),
            )

            def launch_crash(command, *args, **kwargs):
                if hasattr(os, "fork"):
                    pid = os.fork()
                    if pid == 0:
                        code = 91
                        try:
                            orig_save = ghislaine_book_journal._save_journal
                            orig_move = ghislaine_book_exchange._move
                            manifest = Path(worker.three_pass_manifest_path(str(out)))

                            def stop_journal(jroot, data, **kw):
                                res = orig_save(jroot, data, **kw)
                                if Path(jroot) == lib:
                                    if point == "journal_init" and data.get("phase") != "committed":
                                        os._exit(37)
                                    if point == "committed" and data.get("phase") == "committed":
                                        os._exit(37)
                                return res

                            def stop_row(path):
                                if ((point == "script_write" and path == out)
                                        or (point == "manifest_write" and path == manifest)):
                                    os._exit(37)

                            def stop_move(src, dst, **kw):
                                res = orig_move(src, dst, **kw)
                                if (point == "portable_old_move" and Path(src) == out
                                        and Path(dst).name.startswith("old-")):
                                    os._exit(37)
                                return res

                            from tests.test_support import intercept_book_publications
                            import source_upload_publication
                            with contextlib.ExitStack() as st:
                                st.enter_context(patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=stop_journal))
                                st.enter_context(intercept_book_publications(books, after=stop_row))
                                if portable_v3:
                                    st.enter_context(patch.object(
                                        source_upload_publication, "probe_exchange_support", return_value=False))
                                    st.enter_context(patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=stop_move))
                                code = harness.worker(command, _factory(_payloads()))
                        finally:
                            os._exit(code)
                    _, status = os.waitpid(pid, 0)
                    return os.waitstatus_to_exitcode(status), None
                proc = subprocess.run(
                    [sys.executable, "-c", child_code, app_dir, str(root),
                     json.dumps(command), point, "1" if portable_v3 else "0"],
                    cwd=app_dir, capture_output=True, text=True, check=False,
                )
                return proc.returncode, None

            retry_calls = []

            def launch_retry(command, *args, **kwargs):
                return harness.worker(command, _factory(_payloads(), calls=retry_calls)), None

            with contextlib.ExitStack() as patches:
                for mod in (core, *SCRIPT_ROUTER_FAMILY, scripts_library):
                    for attr, val in {
                        "DATA_DIR": root, "SCRIPTS_DIR": lib, "SCRIPT_PATH": harness.script_path,
                        "VOICE_CONFIG_PATH": root / "voice_config.json",
                        "CHUNKS_PATH": root / "chunks.json",
                        "AUDIOBOOK_PATH": root / "book.mp3",
                        "M4B_PATH": root / "book.m4b",
                    }.items():
                        if hasattr(mod, attr):
                            patches.enter_context(patch.object(mod, attr, str(val)))
                patches.enter_context(patch.object(scripts_library, "process_state", harness.states))

                state1 = {"logs": [], "tasks": [{}], "workers": 1}
                with patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", side_effect=launch_crash):
                    script._run_batch_script_job(job, state1, None, 1)
                self.assertEqual("failed", state1["tasks"][0]["status"], state1["logs"])
                self.assertTrue(any("exit 37" in line for line in state1["logs"]), state1["logs"])
                self.assertTrue((lib / books.JOURNAL).exists())
                if portable_v3:
                    self.assertFalse(out.exists())
                pre_retry_baks = sorted(lib.glob("book.json.bak-*"))
                if point == "committed":
                    self.assertEqual(1, len(pre_retry_baks))

                # Retry directly BEFORE any library load or list call.
                state2 = {"logs": [], "tasks": [{}], "workers": 1}
                with patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", side_effect=launch_retry):
                    script._run_batch_script_job(job, state2, None, 1)
                self.assertEqual("done", state2["tasks"][0]["status"], state2["logs"])
                self.assertEqual([], retry_calls)
                self.assertFalse((lib / books.JOURNAL).exists())
                self.assertTrue(out.exists())
                self.assertNotEqual(old_script, out.read_bytes())
                self.assertFalse(cues.exists())
                self.assertFalse(ledger.exists())

                script_baks = sorted(lib.glob("book.json.bak-*"))
                self.assertEqual(2 if point == "committed" else 1, len(script_baks))
                # Identify the first backup explicitly rather than relying on
                # lexicographic sort across utils.get_timestamped_backup_path's
                # strftime/time_ns second-boundary split.
                prior_bak = pre_retry_baks[0] if point == "committed" else script_baks[0]
                self.assertEqual(old_script, prior_bak.read_bytes())
                first_suffix = prior_bak.name[len(out.name):]
                self.assertEqual(old_meta, (lib / (meta.name + first_suffix)).read_bytes())
                self.assertEqual(old_cues, (lib / (cues.name + first_suffix)).read_bytes())
                self.assertEqual(old_ledger, (lib / (ledger.name + first_suffix)).read_bytes())
                if point == "committed":
                    retry_bak = next(p for p in script_baks if p != prior_bak)
                    self.assertEqual(out.read_bytes(), retry_bak.read_bytes())
                    retry_suffix = retry_bak.name[len(out.name):]
                    self.assertTrue((lib / (cues.name + retry_suffix + ".absent")).is_file())
                    self.assertTrue((lib / (ledger.name + retry_suffix + ".absent")).is_file())

                api = FastAPI()
                api.include_router(scripts_library.router)
                with TestClient(api) as client:
                    load_book = client.post("/api/scripts/load", json={"name": "book"})
                    load_other = client.post("/api/scripts/load", json={"name": "other"})
                    listed = client.get("/api/scripts")
                self.assertEqual(200, load_book.status_code, load_book.text)
                self.assertEqual(200, load_other.status_code, load_other.text)
                self.assertEqual(200, listed.status_code, listed.text)
                names = [item["name"] if isinstance(item, dict) else str(item)
                         for item in (listed.json() if isinstance(listed.json(), list)
                                      else listed.json().get("scripts", []))]
                self.assertFalse(any(".bak-" in name for name in names), names)

        for point, portable_v3 in cases:
            with self.subTest(point=point, portable_v3=portable_v3):
                run_case(point, portable_v3)

    def test_sound_design_companions_backed_up_removed_and_restorable_for_any_book_id(self):
        cues_path = Path(get_saved_sound_design_path(self.output))
        ledger_path = Path(get_saved_sound_renditions_path(self.output))
        states = {"script": {"running": False, "logs": [], "cancel": False},
                  "review": {"running": False, "logs": [], "cancel": False}}
        api = FastAPI()
        api.include_router(scripts_library.router)
        with contextlib.ExitStack() as patches, TestClient(api) as client:
            for mod in (core, scripts_library):
                for attr, val in {
                    "DATA_DIR": self.root, "SCRIPTS_DIR": self.library,
                    "SCRIPT_PATH": self.root / "annotated_script.json",
                    "VOICE_CONFIG_PATH": self.root / "voice_config.json",
                    "CHUNKS_PATH": self.root / "chunks.json",
                    "AUDIOBOOK_PATH": self.root / "book.mp3",
                    "M4B_PATH": self.root / "book.m4b",
                }.items():
                    if hasattr(mod, attr):
                        patches.enter_context(patch.object(mod, attr, str(val)))
            patches.enter_context(patch.object(scripts_library, "process_state", states))
            for book_id in ("prior_id", self.output.stem):
                for mode in ("both_valid", "cues_only", "ledger_only", "empty", "damaged", "absent"):
                    with self.subTest(book_id=book_id, mode=mode):
                        for p in list(self.library.glob("*.bak-*")):
                            p.unlink()
                        self.output.write_bytes(OLD)
                        meta_bytes = json.dumps({"book_id": book_id, "strip_front_matter": True}).encode("utf-8")
                        self.meta.write_bytes(meta_bytes)
                        valid_cues = get_sound_design_registry_bytes(make_sound_registry(book_id))
                        valid_ledger = get_sound_rendition_ledger_bytes(
                            {"schema": 1, "book_id": book_id, "records": [], "keep": []})
                        prior_cues = {
                            "both_valid": valid_cues, "cues_only": valid_cues,
                            "ledger_only": None, "empty": b"", "damaged": b"damaged", "absent": None,
                        }[mode]
                        prior_ledger = {
                            "both_valid": valid_ledger, "cues_only": None,
                            "ledger_only": valid_ledger, "empty": b"", "damaged": b"damaged", "absent": None,
                        }[mode]
                        for path, data in ((cues_path, prior_cues), (ledger_path, prior_ledger)):
                            if data is None:
                                path.unlink(missing_ok=True)
                            else:
                                path.write_bytes(data)

                        backup = self.publish()
                        suffix = backup[len(self.output.name):]
                        self.assertFalse(cues_path.exists())
                        self.assertFalse(ledger_path.exists())
                        for path, prior in ((self.meta, meta_bytes), (cues_path, prior_cues),
                                            (ledger_path, prior_ledger)):
                            bak = self.library / (path.name + suffix)
                            absent = self.library / (path.name + suffix + ".absent")
                            if prior is not None:
                                self.assertTrue(bak.is_file())
                                self.assertFalse(absent.exists())
                                self.assertEqual(prior, bak.read_bytes())
                            else:
                                self.assertFalse(bak.exists())
                                self.assertTrue(absent.is_file())
                                self.assertEqual(b"", absent.read_bytes())
                        self.assertFalse(any(scripts_library._is_saved_book_filename(p.name)
                                             for p in self.library.glob("*.bak-*")))

                        # Loading the replaced book must succeed (HTTP 200) and clear any active cues/renditions.
                        (self.root / ACTIVE_CUES).write_bytes(valid_cues)
                        (self.root / ACTIVE_RENDITIONS).write_bytes(valid_ledger)
                        (self.root / "state.json").write_text(json.dumps({"active_book_id": book_id}), encoding="utf-8")
                        listed = client.get("/api/scripts")
                        loaded = client.post("/api/scripts/load", json={"name": self.output.stem})
                        self.assertEqual(200, listed.status_code, listed.text)
                        self.assertEqual(200, loaded.status_code, loaded.text)
                        self.assertEqual(self.output.stem,
                                         json.loads((self.root / "state.json").read_bytes())["active_book_id"])
                        self.assertFalse((self.root / ACTIVE_CUES).exists())
                        self.assertFalse((self.root / ACTIVE_RENDITIONS).exists())

                        # Simulate post-replacement sound-design files created on the new book, then restore backup.
                        cues_path.write_bytes(b"post-replacement-cues")
                        ledger_path.write_bytes(b"post-replacement-ledger")
                        restore = {self.output.name: (self.library / backup).read_bytes()}
                        removals = []
                        for path in (self.meta, cues_path, ledger_path):
                            bak = self.library / (path.name + suffix)
                            absent = self.library / (path.name + suffix + ".absent")
                            if bak.exists():
                                restore[path.name] = bak.read_bytes()
                            else:
                                self.assertTrue(absent.exists())
                                removals.append(path.name)
                        with books.ensure_saved_book_state(self.root, self.library):
                            books.apply_book_state_locked(self.library, restore, removals)
                        self.assertEqual(OLD, self.output.read_bytes())
                        self.assertEqual(meta_bytes, self.meta.read_bytes())
                        self.assertEqual(prior_cues, cues_path.read_bytes() if cues_path.exists() else None)
                        self.assertEqual(prior_ledger, ledger_path.read_bytes() if ledger_path.exists() else None)
                        if mode in ("both_valid", "cues_only", "ledger_only", "absent"):
                            reloaded = client.post("/api/scripts/load", json={"name": self.output.stem})
                            self.assertEqual(200, reloaded.status_code, reloaded.text)
                            self.assertEqual(book_id,
                                             json.loads((self.root / "state.json").read_bytes())["active_book_id"])
                            self.assertEqual(prior_cues, (self.root / ACTIVE_CUES).read_bytes()
                                             if (self.root / ACTIVE_CUES).exists() else None)
                            self.assertEqual(prior_ledger, (self.root / ACTIVE_RENDITIONS).read_bytes()
                                             if (self.root / ACTIVE_RENDITIONS).exists() else None)

    def test_sound_design_companion_locks_limits_collisions_changes_and_rollback(self):
        import project_scope_files as scope

        cues_path = Path(get_saved_sound_design_path(self.output))
        ledger_path = Path(get_saved_sound_renditions_path(self.output))
        cues_bytes = get_sound_design_registry_bytes(make_sound_registry("prior"))
        ledger_bytes = get_sound_rendition_ledger_bytes({"schema": 1, "book_id": "prior", "records": [], "keep": []})
        cues_path.write_bytes(cues_bytes)
        ledger_path.write_bytes(ledger_bytes)

        # 1. Locks and exact size limits apply to sound-design companions on capture and recheck.
        locked = []

        def check_locks():
            for path in (self.meta, cues_path, ledger_path):
                with self.assertRaises(TimeoutError), worker.file_lock(path, timeout=0):
                    self.fail(f"{path.name} was unlocked")
            locked.append(True)

        with patch.object(scope, "capture_scope_file", wraps=scope.capture_scope_file) as capture:
            self.publish(check_locks)
        self.assertTrue(locked)
        cue_limits = [call.kwargs.get("limit") for call in capture.call_args_list if call.args[1] == cues_path.name]
        ledger_limits = [call.kwargs.get("limit") for call in capture.call_args_list if call.args[1] == ledger_path.name]
        self.assertEqual([MAX_REGISTRY_BYTES, MAX_REGISTRY_BYTES], cue_limits)
        self.assertEqual([MAX_RENDITION_BYTES, MAX_RENDITION_BYTES], ledger_limits)

        # 2. Backup collisions on any sound-design backup or absent marker refuse publication.
        for name in (
            cues_path.name + ".bak-1",
            cues_path.name + ".bak-1.absent",
            ledger_path.name + ".bak-1",
            ledger_path.name + ".bak-1.absent",
        ):
            with self.subTest(collision=name), patch("utils.get_timestamped_backup_path", return_value="my.book.json.bak-1"):
                for p in list(self.library.glob("*.bak-*")):
                    p.unlink()
                self.output.write_bytes(OLD)
                self.meta.write_bytes(META)
                cues_path.write_bytes(cues_bytes)
                ledger_path.write_bytes(ledger_bytes)
                collision = self.library / name
                collision.write_bytes(b"existing")
                with self.assertRaisesRegex(ValueError, "^Batch backup already exists$"):
                    self.publish()
                self.assertEqual(b"existing", collision.read_bytes())
                collision.unlink()
                self.assertEqual((OLD, META, cues_bytes, ledger_bytes),
                                 (self.output.read_bytes(), self.meta.read_bytes(),
                                  cues_path.read_bytes(), ledger_path.read_bytes()))

        # 3. Companion edited between capture and staging refuses publication and preserves edit.
        for path in (cues_path, ledger_path):
            with self.subTest(changed=path.name):
                for p in list(self.library.glob("*.bak-*")):
                    p.unlink()
                self.output.write_bytes(OLD)
                self.meta.write_bytes(META)
                cues_path.write_bytes(cues_bytes)
                ledger_path.write_bytes(ledger_bytes)
                with self.assertRaisesRegex(ValueError, "^Saved book changed before batch replacement$"):
                    self.publish(lambda target=path: target.write_bytes(b"edited"))
                self.assertEqual(b"edited", path.read_bytes())
                self.assertEqual([], list(self.library.glob("*.bak-*")))

        # 4. Disk failure rolls back sound-design companions and removes all backups.
        for p in list(self.library.glob("*.bak-*")):
            p.unlink()
        self.output.write_bytes(OLD)
        self.meta.write_bytes(META)
        cues_path.write_bytes(cues_bytes)
        ledger_path.write_bytes(ledger_bytes)

        def fail_midway():
            if self.output.read_bytes() == b"[]" and self.meta.read_bytes() == META:
                raise OSError(errno.ENOSPC, "full")

        with self.assertRaisesRegex(OSError, "full"):
            self.publish(fail_midway)
        self.assertEqual((OLD, META, cues_bytes, ledger_bytes),
                         (self.output.read_bytes(), self.meta.read_bytes(),
                          cues_path.read_bytes(), ledger_path.read_bytes()))
        self.assertEqual([], list(self.library.glob("*.bak-*")))

        # 5. Directory or symlink at sound-design companion refuses publication safely.
        outside = self.root / "outside.json"
        outside.write_bytes(b'{"secret":1}')
        for path in (cues_path, ledger_path):
            with self.subTest(dir_target=path.name):
                for p in list(self.library.glob("*.bak-*")):
                    p.unlink()
                path.unlink(missing_ok=True)
                path.mkdir()
                with self.assertRaises((OSError, ValueError)):
                    self.publish()
                self.assertEqual(OLD, self.output.read_bytes())
                self.assertTrue(path.is_dir())
                self.assertEqual([], list(self.library.glob("*.bak-*")))
                path.rmdir()
                path.write_bytes(cues_bytes if path == cues_path else ledger_bytes)
            if can_symlink():
                with self.subTest(symlink_target=path.name):
                    for p in list(self.library.glob("*.bak-*")):
                        p.unlink()
                    path.unlink(missing_ok=True)
                    path.symlink_to(outside)
                    with self.assertRaises((OSError, ValueError)):
                        self.publish()
                    self.assertEqual(OLD, self.output.read_bytes())
                    self.assertEqual(b'{"secret":1}', outside.read_bytes())
                    self.assertEqual([], list(self.library.glob("*.bak-*")))
                    path.unlink()
                    path.write_bytes(cues_bytes if path == cues_path else ledger_bytes)

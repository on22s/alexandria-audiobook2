"""Qwen read-aloud integration (#1844) — bounded, fail-first.

Receipt v2/legacy semantics, Qwen stub-worker whole builds against a
synthetic nesting EPUB, GPU admission edges via the real claim
functions, and API route start with a pinned timing policy. Real MP3
encoding and real export paths run throughout; inference is the
test-only fake worker (CONTROLLED INFERENCE ONLY).
"""
import asyncio
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from tests.refactor_patch_helpers import get_editor_family, patch_family

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _clip(tmp, name, frames=4800):
    import wave
    with wave.open(str(Path(tmp) / name), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(24000)
        stream.writeframes(b"\x00\x20" * frames)


def _chapter_epub():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        archive.writestr("META-INF/container.xml",
                         '<?xml version="1.0"?>'
                         '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                         '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>')
        archive.writestr("OEBPS/content.opf",
                         '<?xml version="1.0" encoding="UTF-8"?>'
                         '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
                         '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                         '<dc:identifier id="id">urn:test:1</dc:identifier>'
                         '<dc:title>Synthetic Title</dc:title><dc:creator>Test Author</dc:creator>'
                         '<dc:language>en</dc:language></metadata>'
                         '<manifest>'
                         '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
                         '<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
                         '<item id="cover" href="cover.jpg" media-type="image/jpeg" properties="cover-image"/>'
                         '</manifest>'
                         '<spine><itemref idref="c1"/></spine></package>')
        archive.writestr("OEBPS/nav.xhtml",
                         '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml" '
                         'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title></head><body>'
                         '<nav epub:type="toc"><ol>'
                         '<li><a href="ch1.xhtml">Chapter One</a></li>'
                         '</ol></nav></body></html>')
        archive.writestr("OEBPS/ch1.xhtml",
                         '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
                         '<head><title>Chapter One</title></head><body>'
                         '<section><div><h1>Chapter One</h1>'
                         '<p id="lead">Hello synthetic world. Second sentence here.</p>'
                         '</div></section>'
                         '</body></html>')
        archive.writestr("OEBPS/cover.jpg", b"\xff\xd8\xff\xe0\xff\xd9")
    return buffer.getvalue()


def _setup_book(tmp):
    texts = ["Chapter One", "Hello synthetic world. Second sentence here."]
    for i, text in enumerate(texts):
        _clip(tmp, f"clip{i}.wav")
    chunks = [{"id": i, "uid": f"u{i}", "speaker": "Narrator", "text": text,
               "audio_path": f"clip{i}.wav", "audio_revision": f"r{i}",
               "status": "done"} for i, text in enumerate(texts)]
    (Path(tmp) / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    book = Path(tmp) / "book.txt"
    book.write_text(" ".join(texts), encoding="utf-8")
    (Path(tmp) / "state.json").write_text(
        json.dumps({"input_file_path": str(book)}), encoding="utf-8")
    (Path(tmp) / "annotated_script.json").write_text("[]", encoding="utf-8")
    epub_bytes = _chapter_epub()
    text_sha = hashlib.sha256(book.read_bytes()).hexdigest()
    origin_sha = hashlib.sha256(epub_bytes).hexdigest()
    origin_id = hashlib.sha256(
        f"AA2_epub_publication_v1:{origin_sha}:{text_sha}".encode()).hexdigest()
    candidate = {"version": 1, "id": origin_id,
                 "origin": {"kind": "epub", "filename": "source.epub",
                            "sha256": origin_sha, "text_sha256": text_sha},
                 "fields": {"title": ["Synthetic Title"], "author": ["Test Author"]},
                 "other_creators": [], "metadata_status": "available",
                 "cover": None, "cover_status": "not_declared", "warnings": []}
    from publication_source import get_new_upload_publication_bytes
    (Path(tmp) / "book.txt.publication.json").write_bytes(
        get_new_upload_publication_bytes(text_sha, candidate, 1024 * 1024))
    (Path(tmp) / "book.source.epub").write_bytes(epub_bytes)
    return chunks


class _FixtureMixin(unittest.TestCase):
    def _ready_capability(self, tmp):
        model = Path(tmp) / "model"
        model.mkdir(exist_ok=True)
        (model / "config.json").write_text("{}", encoding="utf-8")
        from qwen_runtime import (get_qwen_provider_digest,
                                  get_qwen_runtime_identity)
        identity = get_qwen_runtime_identity(sys.executable)
        return {"available": True, "python": sys.executable, "model_dir": str(model),
                "devices": [], "cpu_fallback": True,
                "provider_digest": get_qwen_provider_digest(
                    str(model), runtime_identity={
                        "qwen_asr_version": "0.0.6", "torch_version": "2.10.0+cpu",
                        "device": "cpu", "dtype": "float32", "identity": identity}),
                "runtime": identity,
                "reason": None, "qwen_asr_version": "0.0.6",
                "torch_version": "2.10.0+cpu", "device": "cpu", "dtype": "float32"}

    def _mkdtmp(self):
        tmp = tempfile.mkdtemp(prefix="qwen-")
        self.addCleanup(shutil.rmtree, tmp, True)
        return tmp

    def _release(self):
        import core
        for name in ("readaloud_epub", "audio", "lora_training", "script"):
            if name in core._task_claims:
                try:
                    core.release_gpu_task_claim(name)
                except Exception:
                    core._task_claims.pop(name, None)

    def _fixture(self, tmp):
        from routers import editor
        import core
        from project import ProjectManager
        _setup_book(tmp)
        manager = ProjectManager(tmp)
        patches = [
            patch_family(get_editor_family(), "DATA_DIR", tmp),
            patch_family(get_editor_family(), "SCRIPT_PATH", str(Path(tmp) / "annotated_script.json")),
            patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(Path(tmp) / "cloned_audiobook.mp3")),
            patch_family(get_editor_family(), "project_manager", manager),
            patch.object(core, "DATA_DIR", tmp),
        ]
        stack = ExitStack()
        self.addCleanup(stack.close)
        for item in patches:
            stack.enter_context(item)
        editor.process_state["readaloud_epub"].update(
            {"running": False, "cancel": False, "result": None, "logs": []})
        self._release()
        self.addCleanup(self._release)
        return editor, manager


class QwenClaimTests(_FixtureMixin):
    """Qwen GPU claims exclude other GPU work in BOTH directions; chunk
    claims (cpu_only=True) stay compatible like the old exemption."""

    def test_gpu_claim_conflicts_both_ways(self):
        import core
        editor, _manager = self._fixture(self._mkdtmp())
        # Simulate a running Qwen GPU claim for readaloud_epub.
        core._task_claims["readaloud_epub"] = {"id": "c" * 32, "phase": "started",
                                              "cpu_only": False}
        try:
            # Qwen GPU readaloud_epub blocks a starting audio task...
            with self.assertRaises(Exception) as ctx:
                core.check_global_gpu_lock("audio")
            self.assertIn("readaloud", str(ctx.exception.detail).lower())
            # ... and stale task claim cleanup is the only exemption.
            self.assertIn("audio", {name for name in
                                    core.gpu_lock_conflicts("readaloud_epub")})
        finally:
            core._task_claims.pop("readaloud_epub", None)

    def test_route_qwen_gpu_refused_while_audio_runs(self):
        import core
        editor, _manager = self._fixture(self._mkdtmp())
        from fastapi import HTTPException
        core._task_claims["audio"] = {"id": "d" * 32, "phase": "started",
                                      "cpu_only": False}
        editor.process_state["audio"]["running"] = True
        gpu_ready = self._ready_capability(self._mkdtmp())
        gpu_ready["devices"] = [{"device": "cuda:0", "name": "fake-gpu",
                                 "capability": [8, 6],
                                 "free_bytes": 6 * 1024**3,
                                 "total_bytes": 8 * 1024**3}]
        import qwen_runtime
        from routers.editor import ReadaloudEpubRequest
        try:
            with patch.object(qwen_runtime, "get_qwen_capability", lambda _root: gpu_ready), \
                    self.assertRaises(HTTPException) as ctx:
                editor._start_readaloud_epub(
                    _CaptureTasks(),
                    ReadaloudEpubRequest(timing_mode="qwen"))
            self.assertEqual(400, ctx.exception.status_code)
            # Chunk mode still starts alongside the same running task.
            with patch.object(qwen_runtime, "get_qwen_capability", lambda _root: gpu_ready):
                response = editor._start_readaloud_epub(
                    _CaptureTasks(), ReadaloudEpubRequest(timing_mode="chunk"))
            self.assertEqual("started", response["status"])
            self.assertEqual("chunk", response["timing_mode"])
            self.assertTrue(core._task_claims["readaloud_epub"]["cpu_only"])
        finally:
            core._task_claims.pop("audio", None)
            editor.process_state["audio"]["running"] = False

    def test_chunk_claim_stays_cpu_only_and_unblocked(self):
        import core
        editor, _manager = self._fixture(self._mkdtmp())
        self.assertEqual(set(), core.gpu_lock_conflicts("readaloud_epub", cpu_only=True))
        core._task_claims["readaloud_epub"] = {"id": "c" * 32, "phase": "started",
                                              "cpu_only": True}
        try:
            for name in ("audio", "script", "lora_training"):
                self.assertNotIn("readaloud_epub", core.gpu_lock_conflicts(name))
        finally:
            core._task_claims.pop("readaloud_epub", None)

    def test_promotion_into_gpu_tasks(self):
        import core
        self.assertNotIn("readaloud_epub", core.NON_GPU_TASKS)
        self.assertIn("readaloud_epub", core.GPU_TASKS)


class ExportOwnerTests(_FixtureMixin):
    def test_failed_encoder_close_retains_the_registered_export_until_job_exit(self):
        import core
        import windows_subprocess_owner as windows
        from unittest.mock import Mock

        tmp = self._mkdtmp()
        editor, manager = self._fixture(tmp)
        for name, encoder, start in (
                ("readalong_sidecar", "audio_export.export_pcm_mp3",
                 lambda tasks: editor._start_readalong_sidecar(tasks, None)),
                ("audio", "audio_export.export_pcm_mp3",
                 lambda tasks: editor._start_merge_audio(tasks, None)),
                ("m4b_export", "m4b_encode.encode_m4b",
                 lambda tasks: asyncio.run(editor.merge_m4b_endpoint(editor.M4bExportRequest(), tasks))),
                ("chapter_export", "audio_export.export_audio_segment",
                 lambda tasks: asyncio.run(editor.export_chapters(editor.ChapterExportRequest(), tasks)))):
            state = dict(running=False, cancel=False, logs=[])
            job, process = Mock(), Mock(pid=41)
            job.get_process_ids.return_value = [42]
            job.get_active_process_count.side_effect = lambda: len(job.get_process_ids())
            job.terminate.side_effect = OSError(5, "denied")
            job.close.side_effect = lambda: setattr(job, "handle", None)
            control = windows.WindowsOwnerControl(job, process, Mock())
            with self.subTest(task=name), (Path(tmp) / "gpu.lock").open("a") as gpu, \
                    patch.dict(core.process_state, {name: state}), \
                    patch.object(core, "_task_claims", {}), patch.object(core, "_gpu_leases", {}), \
                    patch.object(core, "acquire_gpu_lock", return_value=gpu), \
                    patch.object(core, "release_gpu_lock") as release, \
                    patch.object(windows, "_retained_windows_owners", set()):
                tasks = _CaptureTasks()
                reap = core._reap_gpu_leases
                with patch.object(core, "_reap_gpu_leases"):
                    start(tasks)
                    claim = core._task_claims[name]
                    lease = claim["lease"]
                    self.addCleanup(lambda lease=lease: lease.close() if not lease.closed else None)
                    claim["lease"] = Mock(wraps=lease)
                    function, args, kwargs = tasks.registered[0]
                    with patch(encoder, side_effect=lambda *a, **kw: control.close()) as encode, \
                            self.assertLogs(level="ERROR"), \
                            self.assertRaises(windows.WindowsOwnerCleanupError) as raised:
                        function(*args, **kwargs)
                    encode.assert_called_once()
                self.assertIs(control.cleanup_error, raised.exception)
                self.assertEqual("cleanup_failed", claim["phase"])
                self.assertIs(process, state["process"])
                self.assertEqual("failed", (state if name == "audio" else state["result"])["status"])
                self.assertTrue(core.get_task_lifecycle(name)["ownership_unconfirmed"])
                with self.assertRaisesRegex(core.HTTPException, "already running"):
                    core.check_global_gpu_lock(name)
                if name != "audio":
                    core.check_global_gpu_lock("audio")
                claim["lease"].close.assert_not_called()
                release.assert_not_called()
                job.get_process_ids.return_value = []
                control._cleanup_retry_at = 0
                with patch.object(core.time, "sleep", side_effect=AssertionError("job still held")):
                    reap()
                self.assertFalse(core.release_gpu_task_claim(name, claim["id"]))
                job.close.assert_called_once_with()
                claim["lease"].close.assert_called_once_with()
                self.assertEqual(int(name == "audio"), release.call_count)
                retry = _CaptureTasks()
                start(retry)
                pending = core.get_task_lifecycle(name)
                function, args, kwargs = retry.registered[0]
                retry_target = "readalong_export.build_sidecar_export" if name == "readalong_sidecar" else encoder
                with patch(retry_target, side_effect=PermissionError("ordinary failure")) as encode:
                    function(*args, **kwargs)
                encode.assert_called_once()
                self.assertEqual("running", pending["status"])
                self.assertEqual("failed", (state if name == "audio" else state["result"])["status"])
                self.assertNotIn(name, core._task_claims)
                self.assertFalse(core.get_task_lifecycle(name)["ownership_unconfirmed"])

        import readalong_export
        with patch("audio_export.export_pcm_mp3", side_effect=PermissionError("ordinary encode")):
            ok, message = readalong_export.build_sidecar_export(manager, lambda: False)
        self.assertFalse(ok)
        self.assertIn("ordinary encode", message)

    def test_finished_media_probe_preserves_owner_failure_and_wraps_ordinary_io(self):
        import export_quality as quality
        from windows_subprocess_owner import WindowsOwnerCleanupError
        from unittest.mock import Mock

        path = Path(self._mkdtmp()) / "stage.mp3"
        path.write_bytes(b"stage")
        plan = quality.get_export_quality_plan(24000, 24000, 1, format_name="mp3")
        owner = Mock()
        owner.job.get_process_ids.return_value = [42]
        failure = WindowsOwnerCleanupError(owner, OSError(5, "denied"))
        with patch.object(quality, "_run_owned_check", side_effect=PermissionError("ordinary")):
            with self.assertRaisesRegex(quality.ExportQualityError, "ordinary"):
                quality.validate_finished_export(path, plan)
        with patch.object(quality, "_run_owned_check", side_effect=failure):
            with self.assertRaises(WindowsOwnerCleanupError) as raised:
                quality.validate_finished_export(path, plan)
            self.assertIs(failure, raised.exception)


class ReadaloudOwnerTests(_FixtureMixin):
    def test_source_capture_preserves_cleanup_error_without_selected_source(self):
        import readalong_export as export
        import talhand_export_builders
        import talhand_retained_source
        from unittest.mock import Mock
        from windows_subprocess_owner import WindowsOwnerCleanupError

        tmp = self._mkdtmp()
        _editor, manager = self._fixture(tmp)
        (Path(tmp) / "state.json").write_text("{}", encoding="utf-8")
        with patch.object(talhand_export_builders, "ExportSourceSnapshot", side_effect=OSError("capture failed")):
            ok, message = export.build_epub_export(manager, lambda: False)
        self.assertFalse(ok)
        self.assertIn("capture failed", message)
        self.assertIn(talhand_retained_source._READALOUD_STATE_RESTORE_ADVICE, message)

        owner = Mock()
        owner.job.get_process_ids.return_value = [42]
        failure = WindowsOwnerCleanupError(owner, OSError(5, "denied"))
        with patch.object(talhand_export_builders, "ExportSourceSnapshot", side_effect=failure), \
                self.assertRaises(WindowsOwnerCleanupError) as raised:
            export.build_epub_export(manager, lambda: False)
        self.assertIs(failure, raised.exception)

    def test_alignment_close_failure_holds_claim_until_job_empties(self):
        self._check_owner_failure(at_identity=False)

    def test_runtime_identity_failure_holds_claim_until_job_empties(self):
        self._check_owner_failure(at_identity=True)

    def test_ordinary_editor_error_is_reported_and_releases_the_claim(self):
        import core
        import readalong_export
        from unittest.mock import Mock

        tmp = self._mkdtmp()
        editor, _manager = self._fixture(tmp)
        tasks = _CaptureTasks()
        name = "readaloud_epub"
        with (Path(tmp) / "gpu.lock").open("a") as gpu, \
                patch.object(core, "API_LOG_DIR", tmp), \
                patch.dict(core.process_state, {name: dict(running=False, cancel=False)}), \
                patch.object(core, "_task_claims", {}), patch.object(core, "_gpu_leases", {}), \
                patch.object(core, "acquire_gpu_lock", return_value=gpu), \
                patch.object(core, "release_gpu_lock"), \
                patch.object(core.project_manager, "ensure_idle_local_models_released", return_value=True):
            editor._start_readaloud_epub(tasks, editor.ReadaloudEpubRequest(timing_mode="chunk"))
            claim = core._task_claims[name]
            lease = claim["lease"]
            self.addCleanup(lambda: lease.close() if not lease.closed else None)
            claim["lease"] = Mock(wraps=lease)
            function, args, kwargs = tasks.registered[0]
            # An ordinary OSError is a failed build, not an owner-cleanup failure.
            with patch.object(readalong_export, "build_epub_export",
                              side_effect=PermissionError(13, "denied")):
                function(*args, **kwargs)
            state = core.process_state[name]
            self.assertEqual("failed", state["result"]["status"])
            self.assertFalse(state.get("_windows_cleanup_failed"))
            self.assertNotIn(name, core._task_claims)
            claim["lease"].close.assert_called_once_with()
            self.assertEqual("idle", core.get_task_lifecycle(name)["status"])

    def _check_owner_failure(self, *, at_identity):
        import core
        import qwen_runtime
        import windows_subprocess_owner as windows
        from unittest.mock import Mock

        tmp = self._mkdtmp()
        editor, _manager = self._fixture(tmp)
        capability = self._ready_capability(self._mkdtmp())
        capability["runtime_identity"] = capability.pop("runtime")
        capability["devices"] = [dict(device="cuda:0", capability=[8, 6],
                                      free_bytes=6 * 1024**3, total_bytes=8 * 1024**3)]
        tasks = _CaptureTasks()
        name = "readaloud_epub"
        job, process = Mock(), Mock(pid=41)
        job.get_process_ids.return_value = [42]
        job.get_active_process_count.side_effect = lambda: len(job.get_process_ids())
        job.terminate.side_effect = OSError(5, "denied")
        job.close.side_effect = lambda: setattr(job, "handle", None)
        process.wait.return_value = process.poll.return_value = 0
        control = windows.WindowsOwnerControl(job, process, Mock())
        process._alexandria_control = control

        # Run the reaper synchronously so we can check both sides of job exit.
        with (Path(tmp) / "gpu.lock").open("a") as gpu, \
                patch.object(core, "API_LOG_DIR", tmp), \
                patch.dict(core.process_state, {name: dict(running=False, cancel=False)}), \
                patch.object(core, "_task_claims", {}), patch.object(core, "_gpu_leases", {}), \
                patch.object(core, "acquire_gpu_lock", return_value=gpu), \
                patch.object(core, "release_gpu_lock") as release, \
                patch.object(core.project_manager, "ensure_idle_local_models_released", return_value=True), \
                patch.object(qwen_runtime, "get_qwen_capability", return_value=capability), \
                patch.object(windows, "_retained_windows_owners", set()):
            with patch.object(core.threading, "Thread"):
                editor._start_readaloud_epub(tasks, editor.ReadaloudEpubRequest(
                    timing_mode="qwen", timing_device="cuda:0"))
            claim = core._task_claims[name]
            lease = claim["lease"]
            self.addCleanup(lambda: lease.close() if not lease.closed else None)
            claim["lease"] = Mock(wraps=lease)
            self.assertEqual("pending", claim["phase"])
            function, args, kwargs = tasks.registered[0]
            if at_identity:
                inject = patch.object(qwen_runtime, "run_owned_capture", side_effect=lambda *a, **kw: control.close())
            else:
                inject = patch.object(qwen_runtime, "start_owned_subprocess", return_value=process)
            with inject as worker, self.assertLogs(level="ERROR"), \
                    self.assertRaises(windows.WindowsOwnerCleanupError) as raised:
                function(*args, **kwargs)
            worker.assert_called_once()
            self.assertIs(control.cleanup_error, raised.exception)
            state = core.process_state[name]
            self.assertIsNotNone(state["result"])
            self.assertEqual("failed", state["result"]["status"])
            self.assertTrue(state["_windows_cleanup_failed"])
            self.assertIs(process, state["process"])
            self.assertIn("Win32 error 5", (Path(tmp) / "readaloud_epub-latest.log").read_text("utf-8"))
            self.assertEqual("cleanup_failed", claim["phase"])
            self.assertIs(claim, core._task_claims[name])
            self.assertIs(gpu, core._gpu_leases[name])
            self.assertEqual([42], job.get_process_ids())
            control._cleanup_retry_at = 0
            control.retry_cleanup()
            self.assertFalse(core.release_gpu_task_claim(name, claim["id"]))
            with self.assertRaises(core.HTTPException) as busy:
                core.check_global_gpu_lock("audio")
            self.assertIn("readaloud epub", busy.exception.detail)
            release.assert_not_called()
            claim["lease"].close.assert_not_called()

            job.get_process_ids.return_value = []
            with patch.object(core.time, "sleep", side_effect=AssertionError("job still held")):
                core._reap_gpu_leases()
            self.assertFalse(core.release_gpu_task_claim(name, claim["id"]))
            job.close.assert_called_once_with()
            release.assert_called_once_with(gpu)
            claim["lease"].close.assert_called_once_with()
            self.assertFalse(state.get("_windows_cleanup_failed"))
            self.assertIsNone(state["process"])
            self.assertNotIn(name, core._task_claims)
            self.assertNotIn(name, core._gpu_leases)
            core.check_global_gpu_lock("audio")

            # A fresh build must not inherit the retained owner's failed status.
            retry = _CaptureTasks()
            editor._start_readaloud_epub(retry, editor.ReadaloudEpubRequest(timing_mode="chunk"))
            pending = core.get_task_lifecycle(name)
            function, args, kwargs = retry.registered[0]
            function(*args, **kwargs)
            self.assertEqual("running", pending["status"])
            self.assertEqual("done", state["result"]["status"])
            self.assertEqual("idle", core.get_task_lifecycle(name)["status"])
            release.assert_called_once_with(gpu)


class QwenReceiptTests(unittest.TestCase):
    @staticmethod
    def _legacy():
        return {key: "a" * 64 for key in (
            "book_token", "rows_digest", "source_sha256", "settings_digest",
            "retained_epub_sha256", "audio_sha256", "epub_sha256")}

    def test_v2_and_legacy_shapes(self):
        from readalong_export import get_validated_epub_receipt, get_epub_receipt_timing_mode
        legacy = self._legacy()
        get_validated_epub_receipt(json.dumps(legacy).encode("utf-8"))
        self.assertEqual("chunk", get_epub_receipt_timing_mode(legacy))
        v2 = dict(legacy, timing_mode="qwen", timing_device="cpu", timing_dtype="float32",
                  timing_language="English", timing_provider="b" * 64)
        get_validated_epub_receipt(json.dumps(v2).encode("utf-8"))
        self.assertEqual("qwen", get_epub_receipt_timing_mode(v2))

    def test_bad_shapes_rejected(self):
        from readalong_export import get_validated_epub_receipt
        legacy = self._legacy()
        for wrong in (
                {"timing_mode": "qwen"},                       # missing others
                dict(legacy, extra="x"),
                dict(legacy, timing_mode="sideways", timing_device="cpu", timing_dtype="float32",
                     timing_language="English", timing_provider="b" * 64),
                dict(legacy, timing_mode="qwen", timing_device="cpu", timing_dtype="float32",
                     timing_language="English", timing_provider="short")):
            with self.assertRaises(ValueError):
                get_validated_epub_receipt(json.dumps(wrong).encode("utf-8"))


class QwenBuildTests(_FixtureMixin):
    def test_model_language_subset_refuses_before_assembly(self):
        tmp, upstream = self._mkdtmp(), self._mkdtmp()
        _editor, manager = self._fixture(tmp)
        capability = self._capability(tmp, upstream)
        capability['languages'] = ['French']
        timing = dict(timing_mode='qwen', device='cpu', language='English',
            provider_digest=capability['provider_digest'], capability=capability,
            qwen_asr_version='0.0.6', torch_version='2.10.0+cpu', dtype='float32')
        import readalong_export as rexp
        import talhand_export_builders
        with patch.object(talhand_export_builders, '_assemble_with_store', side_effect=AssertionError('must refuse before assembly')) as assembly:
            success, message = rexp.build_epub_export(manager, lambda: False, timing=timing)
        self.assertFalse(success)
        self.assertIn('selected Qwen model', message)
        assembly.assert_not_called()

    def test_builder_accepts_canonical_capability_runtime_identity(self):
        tmp = self._mkdtmp()
        upstream = self._mkdtmp()
        _editor, manager = self._fixture(tmp)
        capability = self._capability(tmp, upstream)
        capability['runtime_identity'] = capability.pop('runtime')
        timing = dict(timing_mode='qwen', device='cpu', language=None,
                      provider_digest=capability['provider_digest'], capability=capability,
                      qwen_asr_version='0.0.6', torch_version='2.10.0+cpu', dtype='float32')
        import qwen_runtime
        from readalong_export import build_epub_export
        fake = Path(__file__).resolve().parent / 'fixtures' / 'qwen_fake_worker.py'
        with patch.object(qwen_runtime, 'get_qwen_worker_command', lambda _py: [sys.executable, str(fake)]):
            success, message = build_epub_export(manager, lambda: False, timing=timing)
        self.assertTrue(success, message)
        receipt = json.loads((Path(tmp) / 'readaloud.receipt.json').read_text(encoding='utf-8'))
        self.assertEqual('qwen', receipt['timing_mode'])
        self.assertEqual(capability['provider_digest'], receipt['timing_provider'])

    def _capability(self, tmp, upstream_tmp):
        model = Path(upstream_tmp) / "model"
        model.mkdir(exist_ok=True)
        (model / "config.json").write_text('{"synthetic": true}', encoding="utf-8")
        (model / "tokenizer_config.json").write_text('{}', encoding="utf-8")
        from qwen_runtime import (get_qwen_provider_digest,
                                  get_qwen_runtime_identity)
        identity = get_qwen_runtime_identity(sys.executable)
        return {"available": True, "python": sys.executable, "model_dir": str(model),
                "devices": [], "cpu_fallback": True,
                "provider_digest": get_qwen_provider_digest(
                    str(model), runtime_identity={
                        "qwen_asr_version": "0.0.6", "torch_version": "2.10.0+cpu",
                        "device": "cpu", "dtype": "float32", "identity": identity}),
                "runtime": identity,
                "reason": None, "qwen_asr_version": "0.0.6",
                "torch_version": "2.10.0+cpu"}

    def test_qwen_build_sentence_pars_and_receipt(self):
        tmp = self._mkdtmp()
        upstream = self._mkdtmp()
        _editor, manager = self._fixture(tmp)
        capability = self._capability(tmp, upstream)
        timing = {"timing_mode": "qwen", "device": "cpu", "language": None,
                  "provider_digest": capability["provider_digest"],
                  "capability": capability, "reason": "Qwen ready; using cpu.", "qwen_asr_version": "0.0.6", "torch_version": "2.10.0+cpu", "dtype": "float32", "runtime": capability["runtime"]}
        import qwen_runtime
        fake_worker = Path(__file__).resolve().parent / "fixtures" / "qwen_fake_worker.py"
        from readalong_export import build_epub_export, get_epub_receipt_timing_mode
        with patch.object(qwen_runtime, "get_qwen_worker_command",
                          lambda _py: [sys.executable, str(fake_worker)]):
            ok, message = build_epub_export(manager, lambda: False, timing=timing)
        self.assertTrue(ok, message)
        receipt_path = Path(tmp) / "readaloud.receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertEqual("qwen", get_epub_receipt_timing_mode(receipt))
        self.assertEqual("cpu", receipt["timing_device"])
        self.assertEqual("English", receipt["timing_language"])
        self.assertEqual(capability["provider_digest"], receipt["timing_provider"])
        from epub_readaloud import validate_epub_readaloud
        epub_bytes = (Path(tmp) / "readaloud.epub").read_bytes()
        validate_epub_readaloud(epub_bytes)
        smil_ns = "{http://www.w3.org/ns/SMIL}"
        with zipfile.ZipFile(io.BytesIO(epub_bytes)) as archive:
            smil = __import__("xml.etree.ElementTree", fromlist=["x"]).fromstring(
                archive.read("OEBPS/ch1.smil"))
        self.assertGreaterEqual(len(smil.findall(".//" + smil_ns + "par")), 3)

    def test_qwen_provider_replacement_refuses_publish(self):
        tmp = self._mkdtmp()
        upstream = self._mkdtmp()
        _editor, manager = self._fixture(tmp)
        capability = self._capability(tmp, upstream)
        timing = {"timing_mode": "qwen", "device": "cpu", "language": None,
                  "provider_digest": capability["provider_digest"],
                  "capability": capability, "reason": "test", "qwen_asr_version": "0.0.6", "torch_version": "2.10.0+cpu", "dtype": "float32", "runtime": capability["runtime"]}
        import qwen_runtime
        fake_worker = Path(__file__).resolve().parent / "fixtures" / "qwen_fake_worker.py"
        from readalong_export import build_epub_export
        with patch.object(qwen_runtime, "get_qwen_worker_command",
                          lambda _py: [sys.executable, str(fake_worker)]):
            ok, message = build_epub_export(manager, lambda: False, timing=timing)
        self.assertTrue(ok, message)
        # Replace the model after a successful build: next build must fail.
        model = Path(capability["model_dir"]) / "config.json"
        model.write_text('{"synthetic": "replaced"}', encoding="utf-8")
        timing2 = dict(timing)
        timing2["provider_digest"] = capability["provider_digest"]
        with patch.object(qwen_runtime, "get_qwen_worker_command",
                          lambda _py: [sys.executable, str(fake_worker)]):
            ok2, message2 = build_epub_export(manager, lambda: False, timing=timing2)
        self.assertFalse(ok2)
        self.assertIn("provider changed", message2.lower())

    def test_chunk_build_unchanged(self):
        tmp = self._mkdtmp()
        _editor, manager = self._fixture(tmp)
        from readalong_export import build_epub_export, get_epub_receipt_timing_mode
        ok, message = build_epub_export(manager, lambda: False)
        self.assertTrue(ok, message)
        receipt = json.loads((Path(tmp) / "readaloud.receipt.json").read_text(encoding="utf-8"))
        self.assertEqual("chunk", get_epub_receipt_timing_mode(receipt))
        self.assertNotIn("timing_provider", receipt)


class QwenRouteTests(_FixtureMixin):
    def test_route_start_pins_policy(self):
        from fastapi import HTTPException
        tmp = self._mkdtmp()
        editor, _manager = self._fixture(tmp)
        import qwen_runtime
        ready = self._ready_capability(tmp)
        with patch.object(qwen_runtime, "get_qwen_capability", lambda _root: ready):
            response = editor._start_readaloud_epub(
                None, None) if False else _start_with(editor, tmp)
        self.assertEqual("qwen", response["timing_mode"])
        self.assertEqual("cpu", response["timing_device"])

    def test_route_explicit_unavailable_refuses(self):
        tmp = self._mkdtmp()
        editor, _manager = self._fixture(tmp)
        import qwen_runtime
        from fastapi import HTTPException
        from routers.editor import ReadaloudEpubRequest
        not_ready = {"available": False, "devices": [], "cpu_fallback": False,
                     "reason": "missing module: qwen_asr"}
        with patch.object(qwen_runtime, "get_qwen_capability", lambda _root: not_ready):
            with self.assertRaises(HTTPException):
                editor._start_readaloud_epub(
                    _CaptureTasks(),
                    ReadaloudEpubRequest(timing_mode="qwen"))

    def test_capability_endpoint(self):
        tmp = self._mkdtmp()
        editor, _manager = self._fixture(tmp)
        import qwen_runtime
        ready = self._ready_capability(tmp)
        with patch.object(qwen_runtime, "get_qwen_capability", lambda _root, **kw: ready):
            payload = asyncio.run(editor.get_readaloud_epub_capability())
        self.assertTrue(payload["capability"]["available"])
        self.assertIn("timing_mode", payload["policy"])
        self.assertNotIn("python", payload["capability"])
        self.assertNotIn("model_dir", payload["capability"])
        self.assertNotIn("provider_digest", payload["capability"])

    def _ready_capability(self, tmp):
        model = Path(tmp) / "model"
        model.mkdir(exist_ok=True)
        (model / "config.json").write_text("{}", encoding="utf-8")
        from qwen_runtime import (get_qwen_provider_digest,
                                  get_qwen_runtime_identity)
        identity = get_qwen_runtime_identity(sys.executable)
        return {"available": True, "python": sys.executable, "model_dir": str(model),
                "devices": [], "cpu_fallback": True,
                "provider_digest": get_qwen_provider_digest(
                    str(model), runtime_identity={
                        "qwen_asr_version": "0.0.6", "torch_version": "2.10.0+cpu",
                        "device": "cpu", "dtype": "float32", "identity": identity}),
                "runtime": identity,
                "reason": None, "qwen_asr_version": "0.0.6",
                "torch_version": "2.10.0+cpu"}


class _CaptureTasks:
    def __init__(self):
        self.registered = []

    def add_task(self, func, *args, **kwargs):
        self.registered.append((func, args, kwargs))


def _start_with(editor, tmp):
    # Direct production route call; integrity/data overridden by fixture.
    return editor._start_readaloud_epub(_CaptureTasks(), None)


if __name__ == "__main__":
    unittest.main()

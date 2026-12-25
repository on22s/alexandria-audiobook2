"""Startup safety and damaged-record regression tests for run_history (#4159).

Every fixture is synthetic. Keeps zero top-level hypothesis imports so bare
Python CI runs cleanly.
"""

import asyncio
import contextlib
import errno
import io
import json
import logging
import os
from pathlib import Path
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app as app_module
import core
import run_history
from routers import system as system_router
from utils import atomic_json_write, file_lock


def _make_deep_array_json(depth=1500):
    return "[" * depth + "0" + "]" * depth


def _make_deep_running_record_json(run_id, depth=1500):
    return (
        '{"id":"' + run_id + '","task":"review","status":"running",'
        '"started_at":"2026-01-01T00:00:00+00:00","extra":'
        + '{"a":' * depth + "1" + "}" * depth
        + "}"
    )


def _drive_lifespan(root):
    async def _run():
        async with app_module.lifespan(app_module.app):
            pass

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(app_module, "DATA_DIR", str(root)))
        stack.enter_context(patch.object(app_module, "RUN_HISTORY_DIR", str(Path(root) / "run_history")))
        stack.enter_context(patch.object(app_module, "EVALUATION_REVIEWS_DIR", str(Path(root) / "reviews")))
        record = stack.enter_context(patch.object(app_module, "record_failure"))
        asyncio.run(_run())
    return record


class RunHistoryStartupSafetyTests(unittest.TestCase):
    def test_damaged_run_files_never_crash_startup_and_valid_runs_still_interrupt(self):
        damaged_payloads = {
            "run_missing_id.json": b'{"status":"running","task":"review"}',
            "run_int_id.json": b'{"id":123,"status":"running","task":"review"}',
            "run_bool_id.json": b'{"id":true,"status":"running","task":"review"}',
            "run_empty_id.json": b'{"id":"","status":"running","task":"review"}',
            "run_traversal_id.json": b'{"id":"../state","status":"running","task":"review"}',
            "run_mismatch_id.json": b'{"id":"run_other","status":"running","task":"review"}',
            "run_nondict_list.json": b'[1, 2, 3]',
            "run_nondict_int.json": b'42',
            "run_nondict_str.json": b'"not a dict"',
            "run_nondict_null.json": b'null',
            "run_nondict_bool.json": b'true',
            "run_empty_obj.json": b'{}',
            "run_truncated.json": b'{"id":"run_truncated","status":"run',
            "run_invalid_utf8.json": b'\xff\xfe\x00\x80',
            "run_deep_array.json": _make_deep_array_json(1500).encode("utf-8"),
            "run_deep_dict.json": _make_deep_running_record_json("run_deep_dict", 1500).encode("utf-8"),
            "run_depth_100.json": _make_deep_running_record_json("run_depth_100", 100).encode("utf-8"),
            "run_artifacts_null.json": b'{"id":"run_artifacts_null","status":"running","started_at":"2026-01-01T00:00:00+00:00","artifacts":null}',
            "run_artifacts_dict.json": b'{"id":"run_artifacts_dict","status":"running","started_at":"2026-01-01T00:00:00+00:00","artifacts":{"a":1}}',
            "run_artifacts_str.json": b'{"id":"run_artifacts_str","status":"running","started_at":"2026-01-01T00:00:00+00:00","artifacts":"bad"}',
            "run_artifacts_elem.json": b'{"id":"run_artifacts_elem","status":"running","started_at":"2026-01-01T00:00:00+00:00","artifacts":[123]}',
            "run_nan.json": b'{"id":"run_nan","status":"running","started_at":"2026-01-01T00:00:00+00:00","progress":NaN}',
            "run_nan_in_list.json": b'{"id":"run_nan_in_list","status":"running","started_at":"2026-01-01T00:00:00+00:00","x":[[NaN]]}',
            "run_inf.json": b'{"id":"run_inf","status":"running","started_at":"2026-01-01T00:00:00+00:00","progress":Infinity}',
            "run_neginf.json": b'{"id":"run_neginf","status":"running","started_at":"2026-01-01T00:00:00+00:00","progress":-Infinity}',
            "run_overflow_float.json": b'{"id":"run_overflow_float","status":"running","started_at":"2026-01-01T00:00:00+00:00","progress":1e400}',
            "run_surrogate_val.json": b'{"id":"run_surrogate_val","status":"running","started_at":"2026-01-01T00:00:00+00:00","error":"bad \\ud800"}',
            "run_surrogate_key.json": b'{"id":"run_surrogate_key","status":"running","started_at":"2026-01-01T00:00:00+00:00","k\\ud800":1}',
            "run_bad_started_at.json": b'{"id":"run_bad_started_at","status":"running","started_at":12345}',
            "run_bad_finished_at.json": b'{"id":"run_bad_finished_at","status":"running","finished_at":12345}',
            "run_bad_task.json": b'{"id":"run_bad_task","status":"running","task":12345}',
            "run_bad_error.json": b'{"id":"run_bad_error","status":"running","error":["x"]}',
            "run_bad_status.json": b'{"id":"run_bad_status","status":123,"started_at":"2026-01-01T00:00:00+00:00"}',
            "run_list_nan.json": b'{"id":"run_list_nan","status":"running","started_at":"2026-01-01T00:00:00+00:00","artifacts":[{"score":NaN}]}',
            "run_list_surrogate.json": b'{"id":"run_list_surrogate","status":"running","started_at":"2026-01-01T00:00:00+00:00","items":["bad \\ud800"]}',
            "run_list_deep.json": (
                '{"id":"run_list_deep","status":"running","started_at":"2026-01-01T00:00:00+00:00","items":'
                + "[" * 70 + "1" + "]" * 70 + "}"
            ).encode("utf-8"),
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history_dir = root / "run_history"
            history_dir.mkdir()

            valid_running = run_history.start_run(str(history_dir), "review")
            valid_done = run_history.start_run(str(history_dir), "audio")
            run_history.finish_run(str(history_dir), valid_done, "completed")

            for name, raw in damaged_payloads.items():
                (history_dir / name).write_bytes(raw)
            (history_dir / "run_dir.json").mkdir()

            _drive_lifespan(root)

            # Valid records keep exact expected behavior.
            interrupted = run_history.get_run(str(history_dir), valid_running)
            completed = run_history.get_run(str(history_dir), valid_done)
            self.assertIsNotNone(interrupted)
            self.assertEqual("interrupted", interrupted["status"])
            self.assertIsNotNone(completed)
            self.assertEqual("completed", completed["status"])

            # Every damaged file is preserved untouched on disk.
            for name, raw in damaged_payloads.items():
                self.assertEqual(raw, (history_dir / name).read_bytes(), name)
                stem = name[:-5]
                self.assertIsNone(run_history.get_run(str(history_dir), stem), name)

            # Listing and pruning also ignore all damaged files without crashing.
            listed = run_history.list_runs(str(history_dir))
            self.assertEqual({valid_running, valid_done}, {row["id"] for row in listed})
            pruned = run_history.prune_runs(str(history_dir), max_count=0, max_age_days=0)
            self.assertIn(valid_done, pruned)
            # Newest failed/interrupted run survives pruning.
            self.assertIsNotNone(run_history.get_run(str(history_dir), valid_running))

            # Exact inclusive depth boundary: leaf at depth MAX_RUN_RECORD_DEPTH is accepted, +1 rejected.
            nested_ok = 1
            for _ in range(run_history.MAX_RUN_RECORD_DEPTH - 1):
                nested_ok = [nested_ok]
            (history_dir / "run_depth_exact.json").write_text(
                json.dumps({"id": "run_depth_exact", "status": "completed", "items": nested_ok}),
                encoding="utf-8",
            )
            (history_dir / "run_depth_over.json").write_text(
                json.dumps({"id": "run_depth_over", "status": "completed", "items": [nested_ok]}),
                encoding="utf-8",
            )
            self.assertIsNotNone(run_history.get_run(str(history_dir), "run_depth_exact"))
            self.assertIsNone(run_history.get_run(str(history_dir), "run_depth_over"))

    def test_symlink_fifo_and_oversized_run_files_are_refused_without_hanging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history_dir = root / "run_history"
            history_dir.mkdir()
            valid_running = run_history.start_run(str(history_dir), "review")

            # Outside target for symlink test.
            outside = root / "outside_run.json"
            outside_payload = json.dumps({
                "id": "run_symlink",
                "task": "review",
                "status": "running",
                "started_at": "2026-01-01T00:00:00+00:00",
                "artifacts": [],
            }).encode("utf-8")
            outside.write_bytes(outside_payload)

            symlink_path = history_dir / "run_symlink.json"
            symlink_created = False
            try:
                os.symlink(outside, symlink_path)
                symlink_created = True
            except OSError:
                symlink_created = False

            fifo_path = history_dir / "run_fifo.json"
            if hasattr(os, "mkfifo"):
                os.mkfifo(fifo_path)

            # Oversized file (> MAX_RUN_RECORD_BYTES) using a tight patched limit for speed.
            oversized_path = history_dir / "run_oversized.json"
            oversized_payload = json.dumps({
                "id": "run_oversized",
                "task": "review",
                "status": "running",
                "started_at": "2026-01-01T00:00:00+00:00",
                "pad": "x" * 8192,
            }).encode("utf-8")
            oversized_path.write_bytes(oversized_payload)

            outcome = {}

            def worker():
                try:
                    with patch.object(run_history, "MAX_RUN_RECORD_BYTES", 4096):
                        out = {
                            "interrupted": run_history.mark_interrupted_runs(str(history_dir)),
                            "listed": run_history.list_runs(str(history_dir)),
                            "get_oversized": run_history.get_run(str(history_dir), "run_oversized"),
                            "load_content_oversized": run_history._load_run_record(
                                str(oversized_path), content=oversized_payload, expected_id="run_oversized"
                            ),
                        }
                        if symlink_created:
                            out["get_symlink"] = run_history.get_run(str(history_dir), "run_symlink")
                        if hasattr(os, "mkfifo"):
                            out["get_fifo"] = run_history.get_run(str(history_dir), "run_fifo")
                            if hasattr(os, "O_NONBLOCK"):
                                try:
                                    with run_history._open_run_file_bounded(str(fifo_path), "rb"):
                                        out["open_fifo_raised"] = False
                                except OSError:
                                    out["open_fifo_raised"] = True
                        outcome["result"] = out
                except (
                    AssertionError,
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                    RecursionError,
                    RuntimeError,
                ) as exc:
                    outcome["error"] = exc

            with self.assertLogs(run_history.logger, level="WARNING") as captured:
                thread = threading.Thread(target=worker, daemon=True)
                thread.start()
                thread.join(timeout=5.0)
            if thread.is_alive():
                self.fail("run_history reader hung on FIFO or special file")
            # Startup recovery reads first, so its skip is the first line about this file.
            first = next(line for line in captured.output if "run_oversized.json" in line)
            self.assertIn("Skipping unreadable run history file run_oversized.json (OSError)", first)
            self.assertGreaterEqual(sum("run_oversized.json" in line for line in captured.output), 3)
            if "error" in outcome:
                raise outcome["error"]
            self.assertIn("result", outcome)
            result = outcome["result"]

            self.assertEqual([valid_running], [row["id"] for row in result["interrupted"]])
            self.assertEqual([valid_running], [row["id"] for row in result["listed"]])
            self.assertIsNone(result["get_oversized"])
            self.assertEqual({}, result["load_content_oversized"])
            self.assertEqual(oversized_payload, oversized_path.read_bytes())
            if symlink_created:
                self.assertIsNone(result["get_symlink"])
                self.assertEqual(outside_payload, outside.read_bytes())
                if hasattr(os, "O_NOFOLLOW"):
                    with self.assertRaises(OSError):
                        with run_history._open_run_file_bounded(str(symlink_path), "rb"):
                            pass
            if hasattr(os, "mkfifo"):
                self.assertIsNone(result["get_fifo"])
                if hasattr(os, "O_NONBLOCK"):
                    self.assertTrue(result["open_fifo_raised"])

            # Verify fd is closed when os.fdopen fails after os.open succeeds, and EBADF does not mask it.
            valid_path = history_dir / f"{valid_running}.json"
            closed_fds = []
            real_close = os.close
            with patch("run_history.os.fdopen", side_effect=OSError(errno.ENOMEM, "fdopen failed")), \
                 patch("run_history.os.close", side_effect=lambda fd: (closed_fds.append(fd), real_close(fd))):
                with self.assertRaises(OSError) as ctx:
                    run_history._open_run_file_bounded(str(valid_path), "rb")
            self.assertEqual(errno.ENOMEM, ctx.exception.errno)
            self.assertEqual(1, len(closed_fds))

            def fdopen_closed_then_failed(fd, _mode):
                real_close(fd)
                raise OSError(errno.ENOMEM, "fdopen closed then failed")

            with patch("run_history.os.fdopen", side_effect=fdopen_closed_then_failed):
                with self.assertRaises(OSError) as ctx_ebadf:
                    run_history._open_run_file_bounded(str(valid_path), "rb")
            self.assertEqual(errno.ENOMEM, ctx_ebadf.exception.errno)

            # Exact inclusive size boundary: == MAX_RUN_RECORD_BYTES accepted, +1 refused.
            exact_prefix = '{"id":"run_exact_cap","status":"completed","pad":"'
            exact_suffix = '"}'
            exact_payload = (
                exact_prefix + "x" * (4096 - len(exact_prefix) - len(exact_suffix)) + exact_suffix
            ).encode("utf-8")
            self.assertEqual(4096, len(exact_payload))
            exact_path = history_dir / "run_exact_cap.json"
            exact_path.write_bytes(exact_payload)
            with patch.object(run_history, "MAX_RUN_RECORD_BYTES", 4096):
                self.assertIsNotNone(run_history.get_run(str(history_dir), "run_exact_cap"))
                self.assertEqual(
                    "run_exact_cap",
                    run_history._load_run_record(
                        str(exact_path), content=exact_payload, expected_id="run_exact_cap"
                    )["id"],
                )
            exact_path.unlink()

            # Non-UTF-8 (surrogateescape) filename logging never raises on strict UTF-8 handlers.
            if os.name == "posix":
                surrogate_dir = root / "surrogate_history"
                surrogate_dir.mkdir()
                raw_surrogate = os.fsencode(str(surrogate_dir)) + b"/run_surrogate\xff.json"
                with open(raw_surrogate, "wb") as handle:
                    handle.write(b'{"id":"run_other","status":"running"}')
                buf = io.BytesIO()
                strict_stream = io.TextIOWrapper(buf, encoding="utf-8", errors="strict")
                handler = logging.StreamHandler(strict_stream)
                run_history.logger.addHandler(handler)
                try:
                    self.assertEqual([], run_history.mark_interrupted_runs(str(surrogate_dir)))
                    strict_stream.flush()
                finally:
                    run_history.logger.removeHandler(handler)
                    strict_stream.detach()
                log_output = buf.getvalue().decode("utf-8")
                self.assertIn("run_surrogate", log_output)

            # Verify prune_runs checks lstat before os.unlink, refuses symlinks, and continues pruning later files.
            if symlink_created:
                expired_id = run_history.start_run(str(history_dir), "audio")
                expired_path = history_dir / f"{expired_id}.json"
                run_history.update_run(str(history_dir), expired_id, {"status": "completed"})
                second_expired_id = run_history.start_run(str(history_dir), "audio")
                second_expired_path = history_dir / f"{second_expired_id}.json"
                run_history.update_run(str(history_dir), second_expired_id, {"status": "completed"})
                for rid, ts in ((expired_id, "2026-01-02T00:00:00+00:00"),
                                (second_expired_id, "2026-01-01T00:00:00+00:00")):
                    rec_path = history_dir / f"{rid}.json"
                    data = json.loads(rec_path.read_text(encoding="utf-8"))
                    data["started_at"] = ts
                    atomic_json_write(data, str(rec_path))
                real_iter = run_history._iter_run_records

                def iter_then_swap(hdir):
                    rows = list(real_iter(hdir))
                    expired_path.unlink()
                    os.symlink(outside, expired_path)
                    return iter(rows)

                with patch.object(run_history, "_iter_run_records", side_effect=iter_then_swap):
                    removed = run_history.prune_runs(str(history_dir), max_count=0, max_age_days=0)
                self.assertNotIn(expired_id, removed)
                self.assertIn(second_expired_id, removed)
                self.assertFalse(second_expired_path.exists())
                self.assertTrue(expired_path.is_symlink())
                self.assertEqual(outside_payload, outside.read_bytes())

    def test_synthetic_fifo_and_symlink_lstat_modes_are_refused_cross_platform(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run_special.json"
            path.write_text('{"id":"run_special","status":"running"}', encoding="utf-8")
            real_lstat = os.lstat

            for mode_bits in (stat.S_IFLNK | 0o777, stat.S_IFIFO | 0o600):
                fake_stat = os.stat_result((mode_bits, 1, 1, 1, 0, 0, 40, 0, 0, 0))
                with self.subTest(mode=oct(mode_bits)), \
                     patch("run_history.os.lstat",
                           side_effect=lambda p, st=fake_stat: st if Path(p) == path else real_lstat(p)):
                    self.assertIsNone(run_history.get_run(tmp, "run_special"))
                    self.assertEqual([], run_history.mark_interrupted_runs(tmp))
                    self.assertEqual([], run_history.list_runs(tmp))

    def test_toctou_file_growth_past_limit_is_refused_by_bounded_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run_growing.json"
            payload = json.dumps({
                "id": "run_growing",
                "task": "review",
                "status": "running",
                "pad": "a" * 2048,
            }).encode("utf-8")
            path.write_bytes(payload)
            real_fstat = os.fstat
            real_lstat = os.lstat

            def small_stat(st):
                return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                                       st.st_uid, st.st_gid, 100, st.st_atime, st.st_mtime, st.st_ctime))

            with patch.object(run_history, "MAX_RUN_RECORD_BYTES", 512), \
                 patch("run_history.os.lstat", side_effect=lambda p: small_stat(real_lstat(p))), \
                 patch("run_history.os.fstat", side_effect=lambda fd: small_stat(real_fstat(fd))):
                with self.assertRaises(OSError) as ctx:
                    with run_history._open_run_file_bounded(str(path), "rb") as reader:
                        reader.read()
                self.assertEqual(errno.EFBIG, ctx.exception.errno)
                # Multi-chunk streaming reads (as in utils.read_file_snapshot) also enforce the cumulative cap.
                with self.assertRaises(OSError) as ctx_chunked:
                    with run_history._open_run_file_bounded(str(path), "rb") as reader:
                        while reader.read(128):
                            pass
                self.assertEqual(errno.EFBIG, ctx_chunked.exception.errno)
                self.assertIsNone(run_history.get_run(tmp, "run_growing"))

            exact_chunk_path = Path(tmp) / "run_chunk_exact.json"
            exact_chunk_path.write_bytes(b"a" * 512)
            with patch.object(run_history, "MAX_RUN_RECORD_BYTES", 512):
                with run_history._open_run_file_bounded(str(exact_chunk_path), "rb") as reader:
                    chunks = []
                    while True:
                        part = reader.read(128)
                        if not part:
                            break
                        chunks.append(part)
                self.assertEqual(512, len(b"".join(chunks)))

            requested_sizes = []

            class _RecordingStream:
                def __init__(self, data):
                    self._inner = io.BytesIO(data)

                def read(self, n=-1):
                    requested_sizes.append(n)
                    return self._inner.read(n)

                def close(self):
                    self._inner.close()

            with run_history._BoundedFileReader(_RecordingStream(b"a" * 2048), 512) as bounded:
                self.assertEqual(128, len(bounded.read(128)))
                with self.assertRaises(OSError) as ctx_cap:
                    bounded.read(10000)
                self.assertEqual(errno.EFBIG, ctx_cap.exception.errno)
            self.assertEqual([128, 385], requested_sizes)

    def test_per_file_lock_timeout_does_not_abort_other_running_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            first_id = run_history.start_run(tmp, "review")
            second_id = run_history.start_run(tmp, "audio")
            real_apply = run_history._apply_run_update

            def flaky_apply(history_dir, run_id, get_updates):
                if run_id == first_id:
                    raise TimeoutError("lock held by another process")
                return real_apply(history_dir, run_id, get_updates)

            with patch.object(run_history, "_apply_run_update", side_effect=flaky_apply), \
                 patch("review_startup.record_failure") as diagnostic, \
                 self.assertLogs(run_history.logger, level="WARNING") as captured:
                changed = run_history.mark_interrupted_runs(tmp)

            self.assertIn(first_id, "\n".join(captured.output))
            # The skipped record leaves the same saved diagnostic as any other skipped startup step.
            diagnostic.assert_called_once()
            self.assertEqual("startup_recovery_skipped", diagnostic.call_args.args[0])
            self.assertIsInstance(diagnostic.call_args.args[1], TimeoutError)
            self.assertEqual("run_history_recovery", diagnostic.call_args.kwargs["operation"])
            self.assertEqual(first_id, diagnostic.call_args.kwargs["resource"])

            self.assertEqual([second_id], [row["id"] for row in changed])
            self.assertEqual("running", run_history.get_run(tmp, first_id)["status"])
            self.assertEqual("interrupted", run_history.get_run(tmp, second_id)["status"])

    def test_nested_valid_record_is_kept_and_a_damaged_one_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = 1
            for _ in range(60):
                nested = {"a": nested}
            run_id = run_history.start_run(tmp, "voicelab")
            run_history.update_run(tmp, run_id, {"preflight": nested})
            (Path(tmp) / "run_damaged.json").write_bytes(b'{"id":"run_other","status":"completed"}')
            with self.assertLogs(run_history.logger, level="WARNING") as captured:
                listed = run_history.list_runs(tmp)
            self.assertEqual([run_id], [row["id"] for row in listed])
            self.assertEqual(nested, listed[0]["preflight"])
            self.assertIn("run_damaged.json", "\n".join(captured.output))

    def test_mismatched_id_cannot_modify_or_delete_another_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            victim_id = run_history.start_run(tmp, "review")
            victim_path = Path(tmp) / f"{victim_id}.json"
            run_history.finish_run(tmp, victim_id, "completed")
            victim_before = victim_path.read_bytes()

            attacker_path = Path(tmp) / "run_attacker.json"
            attacker_payload = json.dumps({
                "id": victim_id,
                "task": "review",
                "status": "completed",
                "started_at": "2000-01-01T00:00:00+00:00",
                "artifacts": [],
            }).encode("utf-8")
            attacker_path.write_bytes(attacker_payload)

            missing_target_path = Path(tmp) / "run_dangling.json"
            missing_target_payload = json.dumps({
                "id": "run_does_not_exist",
                "task": "review",
                "status": "running",
                "started_at": "2026-01-01T00:00:00+00:00",
                "artifacts": [],
            }).encode("utf-8")
            missing_target_path.write_bytes(missing_target_payload)

            # Cold-cache list_runs must reject mismatched-id files directly and cache valid=False.
            cold_listed = run_history.list_runs(tmp)
            self.assertEqual([victim_id], [row["id"] for row in cold_listed])
            _, sort_cache = run_history._get_run_sort_cache(os.path.abspath(tmp))
            self.assertFalse(sort_cache["run_attacker.json"][2])

            self.assertEqual([], run_history.mark_interrupted_runs(tmp))
            self.assertEqual(victim_before, victim_path.read_bytes())
            self.assertEqual("completed", run_history.get_run(tmp, victim_id)["status"])

            # Expired mismatched record must never delete victim_path during prune_runs.
            removed = run_history.prune_runs(tmp, max_count=10, max_age_days=1)
            self.assertEqual([], removed)
            self.assertTrue(victim_path.exists())
            self.assertEqual(victim_before, victim_path.read_bytes())
            self.assertEqual(attacker_payload, attacker_path.read_bytes())
            self.assertEqual(missing_target_payload, missing_target_path.read_bytes())

    def test_non_string_and_surrogate_run_ids_never_crash_get_run_or_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad_id in (None, 123, True, ["run_1"], {"id": "run_1"}, "a" * 160 + "\ud800", "run_\x00bad"):
                with self.subTest(bad_id=repr(bad_id)):
                    self.assertIsNone(run_history.get_run(tmp, bad_id))
                    with self.assertRaises(FileNotFoundError):
                        run_history.update_run(tmp, bad_id, {"status": "failed"})

    def test_record_artifact_guards_against_null_or_non_list_artifacts(self):
        with tempfile.TemporaryDirectory() as data_dir:
            history_dir = os.path.join(data_dir, "run_history")
            output = os.path.join(data_dir, "report.txt")
            Path(output).write_bytes(b"synthetic report")
            run_id = run_history.start_run(history_dir, "review")
            record_path = Path(history_dir) / f"{run_id}.json"

            # Corrupt on-disk record: artifacts=null -> treated as damaged (FileNotFoundError, never TypeError).
            corrupted = json.loads(record_path.read_text(encoding="utf-8"))
            corrupted["artifacts"] = None
            atomic_json_write(corrupted, str(record_path))
            with self.assertRaises(FileNotFoundError):
                run_history.record_artifact(history_dir, run_id, output, "report", data_dir)

            # Defense in depth: even if get_run returns a dict with non-list artifacts, raise ValueError, not TypeError.
            for bad_artifacts in (None, "bad", {"a": 1}, 42, [123]):
                with self.subTest(bad_artifacts=bad_artifacts), \
                     patch.object(run_history, "get_run", return_value={"id": run_id, "artifacts": bad_artifacts}):
                    with self.assertRaises(ValueError):
                        run_history.record_artifact(history_dir, run_id, output, "report", data_dir)

    def test_lifespan_survives_unexpected_run_history_exceptions(self):
        for exc in (
            RecursionError("deep json"),
            KeyError("id"),
            AttributeError("'int' object has no attribute 'replace'"),
            TypeError("bad field"),
        ):
            with self.subTest(exc=type(exc).__name__), tempfile.TemporaryDirectory() as root:
                with patch.object(app_module, "mark_interrupted_runs", side_effect=exc):
                    record = _drive_lifespan(root)
                found = [
                    call for call in record.call_args_list
                    if call.args and call.args[0] == "startup_recovery_skipped"
                    and call.kwargs.get("operation") == "run_history_recovery"
                ]
                self.assertEqual(1, len(found))

        with tempfile.TemporaryDirectory() as root:
            host_secret = "/secret/host/dir/run_private.json"
            with patch.object(
                app_module,
                "mark_interrupted_runs",
                side_effect=PermissionError(13, "Permission denied", host_secret),
            ), self.assertLogs(app_module.logger, level="WARNING") as captured:
                _drive_lifespan(root)
            joined = "\n".join(captured.output)
            self.assertIn("run_history_recovery", joined)
            self.assertIn("PermissionError", joined)
            self.assertNotIn("/secret/host/dir", joined)

    def test_api_runs_endpoints_return_strict_json_beside_damaged_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            history_dir = Path(tmp) / "run_history"
            history_dir.mkdir()
            valid_id = run_history.start_run(str(history_dir), "review")
            run_history.finish_run(str(history_dir), valid_id, "completed")

            (history_dir / "run_nan.json").write_bytes(
                b'{"id":"run_nan","status":"completed","started_at":"2026-01-01T00:00:00+00:00","score":NaN}'
            )
            (history_dir / "run_surrogate.json").write_bytes(
                b'{"id":"run_surrogate","status":"completed","started_at":"2026-01-01T00:00:00+00:00","error":"\\ud800"}'
            )
            (history_dir / "run_bad_ts.json").write_bytes(
                b'{"id":"run_bad_ts","status":"completed","started_at":999}'
            )
            (history_dir / "run_deep.json").write_bytes(
                _make_deep_running_record_json("run_deep", 1500).encode("utf-8")
            )

            with patch.object(system_router, "RUN_HISTORY_DIR", str(history_dir)), \
                 patch.object(core, "RUN_HISTORY_DIR", str(history_dir)), \
                 patch.object(app_module, "RUN_HISTORY_DIR", str(history_dir)), \
                 patch.object(app_module, "DATA_DIR", tmp), \
                 patch.object(app_module, "EVALUATION_REVIEWS_DIR", str(Path(tmp) / "reviews")):
                with TestClient(app_module.app, raise_server_exceptions=False) as client:
                    resp = client.get("/api/runs")
                    self.assertEqual(200, resp.status_code, resp.text)
                    payload = json.loads(
                        resp.text,
                        parse_constant=lambda val: (_ for _ in ()).throw(ValueError(val)),
                    )
                    self.assertEqual([valid_id], [row["id"] for row in payload["runs"]])

                    for damaged_id in ("run_nan", "run_surrogate", "run_bad_ts", "run_deep"):
                        missing = client.get(f"/api/runs/{damaged_id}")
                        self.assertEqual(404, missing.status_code, damaged_id)

                    ok = client.get(f"/api/runs/{valid_id}")
                    self.assertEqual(200, ok.status_code, ok.text)
                    self.assertEqual(valid_id, ok.json()["id"])

    def test_valid_run_history_file_lock_behavior_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_id = run_history.start_run(tmp, "review")
            with file_lock(os.path.join(tmp, f"{run_id}.json")):
                pass
            updated = run_history.update_run(tmp, run_id, {"progress": 50})
            self.assertEqual(50, updated["progress"])
            self.assertEqual(50, run_history.get_run(tmp, run_id)["progress"])


if __name__ == "__main__":
    unittest.main()

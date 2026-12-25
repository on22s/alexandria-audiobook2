"""Safety regression tests for qwen_align_worker protocol and I/O (#4168)."""
import errno
import importlib.metadata
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch
import wave

import qwen_align_worker as worker
from tests.test_support import assert_linear_time, create_test_symlink_or_skip


def _write_test_wav(path, *, frames=1600, rate=16000, channels=1, width=2):
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(width)
        stream.setframerate(rate)
        stream.writeframes(b"\x00" * (frames * channels * width))


def _fake_worker_modules(*, from_pretrained=None):
    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"

    fake_qwen_asr = types.ModuleType("qwen_asr")
    fake_qwen_asr.Qwen3ForcedAligner = types.SimpleNamespace(
        from_pretrained=(from_pretrained or (lambda *a, **kw: object()))
    )

    fake_decoder = types.ModuleType("qwen_score_decoder")
    fake_decoder.decode_timestamp_bins = lambda *a, **kw: []
    return {
        "torch": fake_torch,
        "qwen_asr": fake_qwen_asr,
        "qwen_score_decoder": fake_decoder,
    }


def _stat_clone(info, **overrides):
    fields = ("st_mode", "st_ino", "st_dev", "st_nlink", "st_uid", "st_gid",
              "st_size", "st_atime", "st_mtime", "st_ctime",
              "st_atime_ns", "st_mtime_ns", "st_ctime_ns", "st_file_attributes")
    attrs = {name: getattr(info, name, 0) for name in fields}
    attrs.update(overrides)
    return types.SimpleNamespace(**attrs)


def _run_without_fifo_hang(fifo_path, fn):
    outcome = {}

    def target():
        try:
            outcome["result"] = fn()
        except (OSError, ValueError) as exc:
            outcome["exc"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=3.0)
    if thread.is_alive():
        for flag in (os.O_RDONLY, os.O_WRONLY):
            try:
                fd = os.open(fifo_path, flag | os.O_NONBLOCK)
                os.close(fd)
            except OSError:
                pass
        raise AssertionError("Operation blocked on FIFO")
    if "exc" in outcome:
        raise outcome["exc"]
    return outcome.get("result")


class ResultAtomicWriteSafetyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_write_result_refuses_existing_and_dangling_symlinks_and_linked_parent(self):
        victim = self.root / "victim.txt"
        victim.write_text("KEEP", encoding="utf-8")
        link = self.root / "result_link.json"
        create_test_symlink_or_skip(link, victim)

        with self.assertRaises(ValueError):
            worker._write_result(link, {"ok": True})
        self.assertEqual("KEEP", victim.read_text(encoding="utf-8"))
        self.assertTrue(link.is_symlink())
        self.assertEqual([], list(self.root.glob(".qwen-result-*")))

        missing = self.root / "should_not_exist.txt"
        dangling = self.root / "dangling_result.json"
        create_test_symlink_or_skip(dangling, missing)
        with self.assertRaises(ValueError):
            worker._write_result(dangling, {"ok": True})
        self.assertFalse(missing.exists())
        self.assertEqual([], list(self.root.glob(".qwen-result-*")))

        outside_dir = self.root / "outside_dir"
        outside_dir.mkdir()
        linked_dir = self.root / "linked_dir"
        create_test_symlink_or_skip(linked_dir, outside_dir, target_is_directory=True)
        with self.assertRaises(ValueError):
            worker._write_result(linked_dir / "result.json", {"ok": True})
        self.assertFalse((outside_dir / "result.json").exists())

    def test_write_result_refuses_non_regular_paths_and_reparse_points(self):
        sub = self.root / "as_dir"
        sub.mkdir()
        for bad in (
            "",
            str(self.root / "bad\x00.json"),
            str(self.root / "bad\ud800.json"),
            str(self.root / ".." / "escape.json"),
            str(self.root / "nonexistent") + os.sep + ".",
            str(self.root / "nonexistent") + "/.",
            str(sub),
            str(self.root / "trailing") + os.sep,
        ):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    worker._write_result(bad, {"ok": True})

        fifo_target = self.root / "result.fifo"
        if hasattr(os, "mkfifo"):
            os.mkfifo(fifo_target)
            with self.assertRaises(ValueError):
                _run_without_fifo_hang(
                    fifo_target, lambda: worker._write_result(fifo_target, {"ok": True}))

        # Portable Windows reparse-point check via mocked stat attributes.
        regular = self.root / "reparse_target.json"
        regular.write_text("KEEP", encoding="utf-8")
        real_lstat = worker.os.lstat
        reparse_flag = 0x0400

        def fake_reparse_lstat(path, *args, **kwargs):
            info = real_lstat(path, *args, **kwargs)
            if Path(path).name == regular.name:
                return _stat_clone(info, st_file_attributes=reparse_flag)
            return info

        with patch.object(worker.stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, create=True), \
                patch.object(worker.os, "lstat", side_effect=fake_reparse_lstat):
            with self.assertRaises(ValueError):
                worker._write_result(regular, {"ok": True})
        self.assertEqual("KEEP", regular.read_text(encoding="utf-8"))

    def test_write_result_writes_atomically_fsyncs_file_and_parent_and_cleans_up_on_error(self):
        dest = self.root / "result.json"
        dest.write_text('{"ok": false, "error": "prior"}', encoding="utf-8")

        events = []
        real_mkstemp = worker.tempfile.mkstemp
        real_fsync = worker.os.fsync
        real_replace = worker.os.replace
        created_tmps = []

        def spy_mkstemp(*args, **kwargs):
            fd, tmp_path = real_mkstemp(*args, **kwargs)
            created_tmps.append(tmp_path)
            events.append(("mkstemp", Path(tmp_path).parent))
            return fd, tmp_path

        def spy_fsync(fd):
            mode = os.fstat(fd).st_mode
            events.append(("fsync", "dir" if stat.S_ISDIR(mode) else "file"))
            return real_fsync(fd)

        def spy_replace(src, dst):
            events.append(("replace", Path(src).parent, Path(dst).name))
            return real_replace(src, dst)

        with patch.object(worker.tempfile, "mkstemp", side_effect=spy_mkstemp), \
                patch.object(worker.os, "fsync", side_effect=spy_fsync), \
                patch.object(worker.os, "replace", side_effect=spy_replace):
            fits = worker._write_result(dest, {"ok": True, "tokens": {}})

        self.assertTrue(fits)
        self.assertEqual({"ok": True, "tokens": {}}, json.loads(dest.read_text(encoding="utf-8")))
        self.assertEqual([], list(self.root.glob(".qwen-result-*")))
        self.assertEqual("mkstemp", events[0][0])
        self.assertEqual(("fsync", "file"), events[1])
        self.assertEqual("replace", events[2][0])
        if hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"):
            self.assertEqual(("fsync", "dir"), events[3])

        # Failed replace preserves prior result and removes staged temp file.
        prior_bytes = dest.read_bytes()
        with patch.object(worker.os, "replace", side_effect=OSError(errno.EIO, "replace failed")):
            with self.assertRaises(OSError):
                worker._write_result(dest, {"ok": True, "tokens": {"r0": []}})
        self.assertEqual(prior_bytes, dest.read_bytes())
        self.assertEqual([], list(self.root.glob(".qwen-result-*")))

    def test_write_result_catches_toctou_symlink_before_replace(self):
        victim = self.root / "victim.txt"
        victim.write_text("KEEP", encoding="utf-8")
        dest = self.root / "raced_result.json"
        real_fsync = worker.os.fsync
        raced = []

        def swap_after_file_fsync(fd):
            real_fsync(fd)
            if not raced and stat.S_ISREG(os.fstat(fd).st_mode):
                raced.append(True)
                create_test_symlink_or_skip(dest, victim)

        with patch.object(worker.os, "fsync", side_effect=swap_after_file_fsync):
            with self.assertRaises(ValueError):
                worker._write_result(dest, {"ok": True})
        self.assertEqual("KEEP", victim.read_text(encoding="utf-8"))
        self.assertEqual([], list(self.root.glob(".qwen-result-*")))

        # Parent directory swap between mkstemp and os.replace must also refuse.
        swap_parent = self.root / "swap_parent"
        swap_parent.mkdir()
        moved_parent = self.root / "moved_parent"
        outside_parent = self.root / "outside_parent"
        outside_parent.mkdir()
        raced_parent_target = swap_parent / "result.json"
        parent_raced = []

        def swap_parent_after_file_fsync(fd):
            real_fsync(fd)
            if not parent_raced and stat.S_ISREG(os.fstat(fd).st_mode):
                parent_raced.append(True)
                swap_parent.rename(moved_parent)
                create_test_symlink_or_skip(swap_parent, outside_parent, target_is_directory=True)

        with patch.object(worker.os, "fsync", side_effect=swap_parent_after_file_fsync):
            with self.assertRaises(ValueError):
                worker._write_result(raced_parent_target, {"ok": True})
        self.assertEqual([], list(outside_parent.iterdir()))

        # Replacing parent directory with a different real directory must also refuse.
        real_swap_parent = self.root / "real_swap_parent"
        real_swap_parent.mkdir()
        real_moved = self.root / "real_moved_parent"
        real_replacement = self.root / "real_replacement_parent"
        real_replacement.mkdir()
        real_parent_target = real_swap_parent / "result.json"
        real_raced = []

        def swap_parent_to_dir(fd):
            real_fsync(fd)
            if not real_raced and stat.S_ISREG(os.fstat(fd).st_mode):
                real_raced.append(True)
                real_swap_parent.rename(real_moved)
                real_replacement.rename(real_swap_parent)

        with patch.object(worker.os, "fsync", side_effect=swap_parent_to_dir):
            with self.assertRaisesRegex(ValueError, "changed during write"):
                worker._write_result(real_parent_target, {"ok": True})
        self.assertEqual([], list(real_swap_parent.iterdir()))

    def test_write_result_refuses_non_finite_and_surrogates_without_touching_file(self):
        dest = self.root / "result.json"
        dest.write_text('{"ok": true}', encoding="utf-8")
        for bad_doc in (
            {"ok": True, "score": float("nan")},
            {"ok": True, "score": float("inf")},
            {"ok": True, "score": float("-inf")},
            {"ok": True, "bad": "a\ud800b"},
        ):
            with self.subTest(bad_doc=bad_doc):
                with self.assertRaises(ValueError) as ctx:
                    worker._write_result(dest, bad_doc)
                self.assertNotIsInstance(ctx.exception, UnicodeEncodeError)
        self.assertEqual('{"ok": true}', dest.read_text(encoding="utf-8"))

    def test_main_refuses_symlink_result_path_cleanly(self):
        job = self.root / "job.json"
        job.write_text("{}", encoding="utf-8")
        victim = self.root / "victim.txt"
        victim.write_text("KEEP", encoding="utf-8")
        link = self.root / "result.json"
        create_test_symlink_or_skip(link, victim)

        rc = worker.main(["qwen_align_worker.py", str(job), str(link)])
        self.assertEqual(1, rc)
        self.assertEqual("KEEP", victim.read_text(encoding="utf-8"))
        self.assertTrue(link.is_symlink())


class JobJsonDepthOverflowSurrogateTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model_dir = self.root / "model"
        self.model_dir.mkdir()
        self.wav = self.root / "row.wav"
        _write_test_wav(self.wav)

    def _run_job_text(self, raw_text, *, with_modules=True):
        job = self.root / "job.json"
        out = self.root / "result.json"
        if out.exists():
            out.unlink()
        job.write_bytes(raw_text.encode("utf-8") if isinstance(raw_text, str) else raw_text)
        if with_modules:
            with patch.dict(sys.modules, _fake_worker_modules()):
                rc = worker.main(["qwen_align_worker.py", str(job), str(out)])
        else:
            rc = worker.main(["qwen_align_worker.py", str(job), str(out)])
        return rc, json.loads(out.read_text(encoding="utf-8"))

    def test_depth_scanner_boundaries_escapes_and_linear_time(self):
        limit = worker.MAX_JOB_JSON_DEPTH
        worker._check_json_nesting_depth("[" * limit + "]" * limit, limit)
        with self.assertRaises(ValueError):
            worker._check_json_nesting_depth("[" * (limit + 1) + "]" * (limit + 1), limit)

        # Brackets and tricky escapes inside strings must not corrupt depth tracking.
        for valid_text in (
            r'{"a": "[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[["}',
            r'{"a": "\a", "b": "\\", "c": "\\\"", "d": "\"{", "e": "\\{", "f": "\{}"}',
            r'{"u1": "\u0022{", "u2": "\u005c", "nl": "line\n\"["}',
            '{"a": "' + '[' * 2000 + ']' * 2000 + '"}',
        ):
            with self.subTest(valid_text=valid_text[:40]):
                worker._check_json_nesting_depth(valid_text, 4)

        for invalid_text in (
            '"unterminated',
            '{"a": "unterminated',
            '}{',
            '[]]',
            '{"a": [1, 2}',
        ):
            with self.subTest(invalid_text=invalid_text):
                with self.assertRaises(ValueError):
                    worker._check_json_nesting_depth(invalid_text, 64)

        assert_linear_time(
            self,
            worker._check_json_nesting_depth,
            lambda n: '{"a":"' + '\\"' * n + '{' * n + '\\\\' * n + '"}',
            20000,
        )

    def test_main_refuses_deep_json_consistently_without_recursion_error(self):
        limit = worker.MAX_JOB_JSON_DEPTH
        for label, payload in (
            ("arrays_2000", b"[" * 2000 + b"]" * 2000),
            ("objects_over_limit", b'{"a":' * (limit + 1) + b"1" + b"}" * (limit + 1)),
        ):
            with self.subTest(label=label):
                rc, doc = self._run_job_text(payload, with_modules=False)
                self.assertEqual(1, rc)
                self.assertFalse(doc["ok"])
                self.assertEqual("invalid job.", doc["error"])

    def test_main_refuses_non_finite_duplicate_keys_and_oversized_int_strings(self):
        for label, raw in (
            ("non_dict_list", "[]"),
            ("nan", '{"device": "cpu", "x": NaN}'),
            ("inf", '{"device": "cpu", "x": Infinity}'),
            ("neg_inf", '{"device": "cpu", "x": -Infinity}'),
            ("float_overflow", '{"device": "cpu", "x": 1e400}'),
            ("duplicate_key", '{"device": "cpu", "device": "cuda:0"}'),
            ("int_5000_digits", '{"device": "cpu", "x": ' + "9" * 5000 + "}"),
        ):
            with self.subTest(label=label):
                rc, doc = self._run_job_text(raw, with_modules=False)
                self.assertEqual(1, rc)
                self.assertFalse(doc["ok"])
                self.assertEqual("invalid job.", doc["error"])

    def test_main_refuses_huge_int_overflow_and_bool_in_windows_and_duration(self):
        base = {
            "model_dir": str(self.model_dir),
            "device": "cpu",
            "dtype": "float32",
            "language": "English",
        }
        bad_window_cases = [
            ("est_start_10e400", {"char_start": 0, "char_end": 2, "est_start_sec": 10**400, "est_end_sec": 1}),
            ("est_end_10e400", {"char_start": 0, "char_end": 2, "est_start_sec": 0, "est_end_sec": 10**400}),
            ("both_10e400", {"char_start": 0, "char_end": 2, "est_start_sec": 10**400, "est_end_sec": 10**400 + 1}),
            ("negative_start", {"char_start": 0, "char_end": 2, "est_start_sec": -1.0, "est_end_sec": 1.0}),
            ("span_overflow", {"char_start": 0, "char_end": 2, "est_start_sec": -1e308, "est_end_sec": 1e308}),
            ("bool_start", {"char_start": 0, "char_end": 2, "est_start_sec": False, "est_end_sec": 1.0}),
            ("bool_char", {"char_start": False, "char_end": True, "est_start_sec": 0.0, "est_end_sec": 1.0}),
        ]
        for label, window in bad_window_cases:
            with self.subTest(label=label):
                payload = json.dumps({
                    **base,
                    "rows": [{"id": "r0", "wav_path": str(self.wav), "text": "hi", "windows": [window]}],
                })
                rc, doc = self._run_job_text(payload)
                self.assertEqual(1, rc)
                self.assertFalse(doc["ok"])
                self.assertEqual("job windows are malformed.", doc["error"])

        for label, duration in (
            ("dur_10e400", 10**400),
            ("dur_bool", True),
            ("dur_zero", 0),
            ("dur_neg", -1.0),
            ("dur_missing_no_windows", None),
        ):
            with self.subTest(label=label):
                row = {"id": "r0", "wav_path": str(self.wav), "text": "hi"}
                if duration is not None:
                    row["duration_sec"] = duration
                payload = json.dumps({**base, "rows": [row]})
                rc, doc = self._run_job_text(payload)
                self.assertEqual(1, rc)
                self.assertFalse(doc["ok"])
                self.assertEqual("job rows are malformed.", doc["error"])

        # Direct helper calls must raise ValueError, never OverflowError.
        self.assertIsNone(worker._to_finite_float(float("inf")))
        self.assertIsNone(worker._to_finite_float(float("-inf")))
        self.assertIsNone(worker._to_finite_float(float("nan")))
        with self.assertRaises(ValueError):
            worker._check_slice_tokens([{"text": "a", "start_time": 0.0, "end_time": 10**400}], 1.0)
        with self.assertRaises(ValueError):
            worker._align_row(
                object(),
                {"id": "r0", "wav_path": str(self.wav), "text": "hi", "duration_sec": 10**400},
                "English",
                None,
                self.root,
            )
        with self.assertRaises(ValueError):
            worker._align_row(
                object(),
                {"id": "r0", "wav_path": str(self.wav), "text": "hi", "duration_sec": 1e308},
                "English",
                None,
                self.root,
            )

    def test_surrogates_never_raise_unicode_encode_error(self):
        self.assertTrue(worker._has_surrogate("\ud800"))
        self.assertTrue(worker._has_surrogate("\udfff"))
        with self.assertRaises(ValueError) as ctx:
            worker._get_result_row_bytes("r\ud800", [], [], False)
        self.assertIs(type(ctx.exception), ValueError)

        with self.assertRaises(ValueError) as ctx2:
            worker._get_result_row_bytes(
                "r0", [{"text": "bad\ud800", "start_time": 0.0, "end_time": 0.5}], [], False)
        self.assertIs(type(ctx2.exception), ValueError)

        sanitized = worker._worker_error("row r\ud800 failed \udcff")
        encoded = json.dumps(sanitized, ensure_ascii=False).encode("utf-8")
        self.assertIn("failed", json.loads(encoded)["error"])

        # Lone surrogate in row id or row text rejected cleanly at validation.
        for label, row_override in (
            ("surrogate_id", {"id": "r\\ud800"}),
            ("surrogate_text", {"text": "hi\\ud800"}),
        ):
            with self.subTest(label=label):
                raw = (
                    '{"model_dir":' + json.dumps(str(self.model_dir))
                    + ',"device":"cpu","dtype":"float32","language":"English","rows":[{'
                    + '"id":"' + row_override.get("id", "r0") + '",'
                    + '"wav_path":' + json.dumps(str(self.wav)) + ','
                    + '"text":"' + row_override.get("text", "hello") + '",'
                    + '"duration_sec":0.1}]}'
                )
                rc, doc = self._run_job_text(raw)
                self.assertEqual(1, rc)
                self.assertFalse(doc["ok"])
                self.assertEqual("job rows are malformed.", doc["error"])

        # Error handler sanitizes surrogates raised inside _align_row.
        valid_job = json.dumps({
            "model_dir": str(self.model_dir),
            "device": "cpu",
            "dtype": "float32",
            "language": "English",
            "rows": [{"id": "r0", "wav_path": str(self.wav), "text": "hello", "duration_sec": 0.1}],
        })
        job = self.root / "job_err.json"
        out = self.root / "out_err.json"
        job.write_text(valid_job, encoding="utf-8")
        with patch.dict(sys.modules, _fake_worker_modules()), \
                patch.object(importlib.metadata, "version", return_value="0.0.6"), \
                patch.object(worker, "_apply_encoder_mask_adapter", return_value="sdpa"), \
                patch.object(worker, "_align_row", side_effect=OSError("bad path \udcff")):
            rc = worker.main(["qwen_align_worker.py", str(job), str(out)])
        self.assertEqual(1, rc)
        doc = json.loads(out.read_text(encoding="utf-8"))
        self.assertFalse(doc["ok"])
        self.assertIn("alignment failed on row r0", doc["error"])

    def test_align_slice_rejects_surrogate_token_text(self):
        class FakeItem:
            text = "bad\ud800"

        class FakeThinker:
            def register_forward_hook(self, hook, with_kwargs=True):
                self.hook = hook

                class Handle:
                    def remove(self):
                        pass

                return Handle()

        class FakeScores:
            shape = (2, 4)

            def __getitem__(self, _key):
                return self

            def detach(self):
                return self

            def float(self):
                return self

            def cpu(self):
                return self

        class FakeModel:
            timestamp_token_id = 1
            timestamp_segment_time = 80
            aligner_processor = types.SimpleNamespace(
                encode_timestamp=lambda piece, lang: (["bad"], "in"))
            model = types.SimpleNamespace(thinker=FakeThinker())

            def align(self, **_kwargs):
                output = types.SimpleNamespace(logits=[[FakeScores()]])
                self.model.thinker.hook(None, (), {"input_ids": [[1]]}, output)
                return [[FakeItem()]]

        with patch.dict(sys.modules, {
            "qwen_score_decoder": types.SimpleNamespace(
                MAX_SCORE_CELLS=100000,
                MAX_TIMESTAMP_TOKENS=1000,
                get_timestamp_score_shape=lambda s: s.shape,
            )
        }):
            with self.assertRaisesRegex(ValueError, "surrogates"):
                worker._align_slice(
                    FakeModel(), self.wav, "bad", "English", lambda _s: [0, 1], slice_seconds=1.0)


class RegularFileIdentityAndRowValidationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model_dir = self.root / "model"
        self.model_dir.mkdir()
        self.wav = self.root / "row.wav"
        _write_test_wav(self.wav)

    def _base_job(self, **overrides):
        doc = {
            "model_dir": str(self.model_dir),
            "device": "cpu",
            "dtype": "float32",
            "language": "English",
            "rows": [{
                "id": "r0",
                "wav_path": str(self.wav),
                "text": "Hello world.",
                "duration_sec": 0.1,
            }],
        }
        doc.update(overrides)
        return doc

    def test_job_path_and_wav_path_refuse_symlinks_and_model_dir_refuses_symlink(self):
        real_job = self.root / "real_job.json"
        real_job.write_text(json.dumps(self._base_job()), encoding="utf-8")
        sym_job = self.root / "sym_job.json"
        create_test_symlink_or_skip(sym_job, real_job)
        out = self.root / "out_sym_job.json"
        with patch.dict(sys.modules, _fake_worker_modules()):
            rc = worker.main(["qwen_align_worker.py", str(sym_job), str(out)])
        self.assertEqual(1, rc)
        self.assertEqual("invalid job.", json.loads(out.read_text(encoding="utf-8"))["error"])

        sym_wav = self.root / "sym_row.wav"
        create_test_symlink_or_skip(sym_wav, self.wav)
        job_sym_wav = self.root / "job_sym_wav.json"
        job_sym_wav.write_text(json.dumps(self._base_job(rows=[{
            "id": "r0", "wav_path": str(sym_wav), "text": "Hello.", "duration_sec": 0.1,
        }])), encoding="utf-8")
        out_wav = self.root / "out_sym_wav.json"
        with patch.dict(sys.modules, _fake_worker_modules()):
            rc = worker.main(["qwen_align_worker.py", str(job_sym_wav), str(out_wav)])
        self.assertEqual(1, rc)
        self.assertEqual("job rows are malformed.", json.loads(out_wav.read_text(encoding="utf-8"))["error"])

        sym_model = self.root / "sym_model"
        create_test_symlink_or_skip(sym_model, self.model_dir, target_is_directory=True)
        job_sym_model = self.root / "job_sym_model.json"
        job_sym_model.write_text(json.dumps(self._base_job(model_dir=str(sym_model))), encoding="utf-8")
        out_model = self.root / "out_sym_model.json"
        with patch.dict(sys.modules, _fake_worker_modules()):
            rc = worker.main(["qwen_align_worker.py", str(job_sym_model), str(out_model)])
        self.assertEqual(1, rc)
        self.assertEqual(
            "model directory is unavailable.",
            json.loads(out_model.read_text(encoding="utf-8"))["error"],
        )

    def test_fifo_and_raced_fifo_refused_without_blocking_and_flags_enforced(self):
        if hasattr(os, "mkfifo"):
            fifo_job = self.root / "job.fifo"
            os.mkfifo(fifo_job)
            out = self.root / "fifo_job_out.json"
            rc = _run_without_fifo_hang(
                fifo_job, lambda: worker.main(["qwen_align_worker.py", str(fifo_job), str(out)]))
            self.assertEqual(1, rc)
            self.assertEqual("invalid job.", json.loads(out.read_text(encoding="utf-8"))["error"])

            fifo_wav = self.root / "row.fifo"
            os.mkfifo(fifo_wav)
            job_fifo_wav = self.root / "job_fifo_wav.json"
            job_fifo_wav.write_text(json.dumps(self._base_job(rows=[{
                "id": "r0", "wav_path": str(fifo_wav), "text": "Hello.", "duration_sec": 0.1,
            }])), encoding="utf-8")
            out_wav = self.root / "fifo_wav_out.json"
            with patch.dict(sys.modules, _fake_worker_modules()):
                rc_wav = _run_without_fifo_hang(
                    fifo_wav,
                    lambda: worker.main(["qwen_align_worker.py", str(job_fifo_wav), str(out_wav)]),
                )
            self.assertEqual(1, rc_wav)
            self.assertEqual(
                "job rows are malformed.", json.loads(out_wav.read_text(encoding="utf-8"))["error"])

            # Raced FIFO swapped after lstat and before os.open.
            raced = self.root / "raced_job.json"
            raced.write_text("{}", encoding="utf-8")
            real_open = worker.os.open
            seen_flags = []

            def swap_to_fifo(path, flags, *args, **kwargs):
                if Path(path) == raced:
                    seen_flags.append(flags)
                    raced.unlink()
                    os.mkfifo(raced)
                return real_open(path, flags, *args, **kwargs)

            out_raced = self.root / "raced_out.json"
            with patch.object(worker.os, "open", side_effect=swap_to_fifo):
                rc_race = _run_without_fifo_hang(
                    raced, lambda: worker.main(["qwen_align_worker.py", str(raced), str(out_raced)]))
            self.assertEqual(1, rc_race)
            self.assertTrue(seen_flags)
            if hasattr(os, "O_NOFOLLOW"):
                self.assertTrue(seen_flags[0] & os.O_NOFOLLOW)
            if hasattr(os, "O_NONBLOCK"):
                self.assertTrue(seen_flags[0] & os.O_NONBLOCK)

        # Portable ELOOP / EISDIR / S_ISFIFO fault-injection tests.
        job = self.root / "plain_job.json"
        job.write_text("{}", encoding="utf-8")
        for err_no in (errno.ELOOP, errno.EISDIR, getattr(errno, "ENXIO", errno.ELOOP)):
            with self.subTest(err_no=err_no):
                with patch.object(worker.os, "open", side_effect=OSError(err_no, "denied")):
                    with self.assertRaises(ValueError):
                        worker._open_regular_file(job, max_bytes=1024, label="job file")

        real_fstat = worker.os.fstat
        with patch.object(
            worker.os,
            "fstat",
            side_effect=lambda fd: _stat_clone(real_fstat(fd), st_mode=stat.S_IFIFO | 0o600),
        ):
            with self.assertRaises(ValueError):
                worker._open_regular_file(job, max_bytes=1024, label="job file")

    def test_windows_zero_inode_accepted_and_real_inode_swap_refused(self):
        job = self.root / "win_zero_ino.json"
        job.write_text('{"ok": true}', encoding="utf-8")
        real_lstat = worker.os.lstat
        real_fstat = worker.os.fstat

        with patch.object(worker.os, "lstat", side_effect=lambda p, *a, **kw: _stat_clone(real_lstat(p, *a, **kw), st_ino=0)), \
                patch.object(worker.os, "fstat", side_effect=lambda fd: _stat_clone(real_fstat(fd), st_ino=0)):
            stream, size = worker._open_regular_file(job, max_bytes=1024, label="job file")
            with stream:
                self.assertEqual(b'{"ok": true}', stream.read())
            self.assertEqual(len(b'{"ok": true}'), size)

        # Non-zero st_ino mismatch, st_dev mismatch, and mixed zero/non-zero must be refused.
        for label, d1, i1, d2, i2 in (
            ("ino_swap", 1, 101, 1, 202),
            ("dev_swap_same_ino", 1, 101, 2, 101),
            ("dev_swap_zero_ino", 1, 0, 2, 0),
            ("real_to_zero_ino", 1, 101, 1, 0),
        ):
            with self.subTest(label=label):
                with patch.object(worker.os, "lstat", side_effect=lambda p, *a, _d=d1, _i=i1, **kw: _stat_clone(real_lstat(p, *a, **kw), st_dev=_d, st_ino=_i)), \
                        patch.object(worker.os, "fstat", side_effect=lambda fd, _d=d2, _i=i2: _stat_clone(real_fstat(fd), st_dev=_d, st_ino=_i)):
                    with self.assertRaisesRegex(ValueError, "changed during open"):
                        worker._open_regular_file(job, max_bytes=1024, label="job file")

        # Symlinked parent directory refused even when final component is regular.
        outside = self.root / "outside_regular"
        outside.mkdir()
        inner_job = outside / "job.json"
        inner_job.write_text("{}", encoding="utf-8")
        link_parent = self.root / "link_parent_job"
        create_test_symlink_or_skip(link_parent, outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            worker._open_regular_file(link_parent / "job.json", max_bytes=1024, label="job file")

    def test_bounded_sizes_for_job_and_wav(self):
        job = self.root / "sized_job.json"
        payload = json.dumps(self._base_job()).encode("utf-8")
        job.write_bytes(payload)
        out = self.root / "sized_out.json"

        with patch.object(worker, "MAX_JOB_BYTES", len(payload) - 1):
            rc = worker.main(["qwen_align_worker.py", str(job), str(out)])
        self.assertEqual(1, rc)
        self.assertEqual("invalid job: oversized.", json.loads(out.read_text(encoding="utf-8"))["error"])

        # Growth after lstat (fstat check) and growth after fstat (read check).
        real_lstat = worker.os.lstat
        real_fstat = worker.os.fstat
        with patch.object(worker, "MAX_JOB_BYTES", len(payload) - 1), \
                patch.object(worker.os, "lstat", side_effect=lambda p, *a, **kw: _stat_clone(real_lstat(p, *a, **kw), st_size=10)):
            with self.assertRaises(worker._OversizedFileError):
                worker._open_regular_file(job, max_bytes=worker.MAX_JOB_BYTES, label="job file")
        with patch.object(worker, "MAX_JOB_BYTES", len(payload) - 1), \
                patch.object(worker.os, "lstat", side_effect=lambda p, *a, **kw: _stat_clone(real_lstat(p, *a, **kw), st_size=10)), \
                patch.object(worker.os, "fstat", side_effect=lambda fd: _stat_clone(real_fstat(fd), st_size=10)):
            with self.assertRaises(worker._OversizedFileError):
                worker._read_job_document(job)

        # Exact WAV bound succeeds; 1 byte over fails.
        wav_size = self.wav.stat().st_size
        with patch.object(worker, "MAX_WAV_BYTES", wav_size):
            stream, opened_size = worker._open_regular_file(
                self.wav, max_bytes=worker.MAX_WAV_BYTES, label="row WAV")
            stream.close()
            self.assertEqual(wav_size, opened_size)

        with patch.object(worker, "MAX_WAV_BYTES", wav_size - 1), \
                patch.dict(sys.modules, _fake_worker_modules()):
            rc = worker.main(["qwen_align_worker.py", str(job), str(out)])
        self.assertEqual(1, rc)
        self.assertEqual("job rows are malformed.", json.loads(out.read_text(encoding="utf-8"))["error"])

    def test_duplicate_and_empty_row_ids_refused_before_model_load(self):
        loaded = []
        modules = _fake_worker_modules(from_pretrained=lambda *a, **kw: loaded.append(True))

        dup_job = self.root / "dup_job.json"
        dup_job.write_text(json.dumps(self._base_job(rows=[
            {"id": "r0", "wav_path": str(self.wav), "text": "One.", "duration_sec": 0.1},
            {"id": "r0", "wav_path": str(self.wav), "text": "Two.", "duration_sec": 0.1},
        ])), encoding="utf-8")
        out = self.root / "dup_out.json"
        with patch.dict(sys.modules, modules):
            rc = worker.main(["qwen_align_worker.py", str(dup_job), str(out)])
        self.assertEqual(1, rc)
        self.assertEqual([], loaded)
        self.assertEqual(
            "job rows contain duplicate ids.", json.loads(out.read_text(encoding="utf-8"))["error"])

        empty_id_job = self.root / "empty_id.json"
        empty_id_job.write_text(json.dumps(self._base_job(rows=[
            {"id": "", "wav_path": str(self.wav), "text": "One.", "duration_sec": 0.1},
        ])), encoding="utf-8")
        with patch.dict(sys.modules, modules):
            rc = worker.main(["qwen_align_worker.py", str(empty_id_job), str(out)])
        self.assertEqual(1, rc)
        self.assertEqual([], loaded)
        self.assertEqual(
            "job rows are malformed.", json.loads(out.read_text(encoding="utf-8"))["error"])

    def test_write_slice_wav_refuses_symlink_source_and_symlink_dest(self):
        sym_src = self.root / "sym_src.wav"
        create_test_symlink_or_skip(sym_src, self.wav)
        with self.assertRaises(ValueError):
            worker._write_slice_wav(sym_src, self.root / "slice.wav", 0, 100)

        victim = self.root / "victim_slice.wav"
        victim.write_bytes(b"KEEP")
        sym_dst = self.root / "sym_dst.wav"
        create_test_symlink_or_skip(sym_dst, victim)
        with self.assertRaises(ValueError):
            worker._write_slice_wav(self.wav, sym_dst, 0, 100)
        self.assertEqual(b"KEEP", victim.read_bytes())

        # Hard-link destination and symlinked parent refused without overwriting victim.
        if hasattr(os, "link"):
            hl_dst = self.root / "hl_dst.wav"
            os.link(victim, hl_dst)
            with self.assertRaisesRegex(ValueError, "hard link"):
                worker._write_slice_wav(self.wav, hl_dst, 0, 100)
            self.assertEqual(b"KEEP", victim.read_bytes())

            # Raced hard link planted after lstat must also be refused before truncation.
            raced_hl = self.root / "raced_hl.wav"
            real_open = worker.os.open

            def plant_hardlink_on_open(path, flags, *args, **kwargs):
                if Path(path) == raced_hl:
                    os.link(victim, raced_hl)
                return real_open(path, flags, *args, **kwargs)

            with patch.object(worker.os, "open", side_effect=plant_hardlink_on_open):
                with self.assertRaisesRegex(ValueError, "hard link"):
                    worker._write_slice_wav(self.wav, raced_hl, 0, 100)
            self.assertEqual(b"KEEP", victim.read_bytes())

        outside_dir = self.root / "outside_slice"
        outside_dir.mkdir()
        linked_dir = self.root / "linked_slice_dir"
        create_test_symlink_or_skip(linked_dir, outside_dir, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            worker._write_slice_wav(self.wav, linked_dir / "slice.wav", 0, 100)

        # Portable reparse-point destination refused even without O_NOFOLLOW.
        plain_dst = self.root / "reparse_dst.wav"
        plain_dst.write_bytes(b"KEEP")
        real_lstat = worker.os.lstat
        reparse_flag = 0x0400

        def fake_reparse_dst(path, *args, **kwargs):
            info = real_lstat(path, *args, **kwargs)
            if Path(path).name == plain_dst.name:
                return _stat_clone(info, st_file_attributes=reparse_flag)
            return info

        with patch.object(worker.stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, create=True), \
                patch.object(worker.os, "lstat", side_effect=fake_reparse_dst):
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                worker._write_slice_wav(self.wav, plain_dst, 0, 100)
        self.assertEqual(b"KEEP", plain_dst.read_bytes())


class SliceDirValidationAndParityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model_dir = self.root / "model"
        self.model_dir.mkdir()
        self.job_dir = self.root / "staging" / "qwen"
        self.job_dir.mkdir(parents=True)
        self.wav = self.job_dir / "row-0.wav"
        _write_test_wav(self.wav, frames=16000, rate=16000)

    def _run_full(self, job_doc, *, tempdir_override=None, pre_align_hook=None):
        job_path = self.job_dir / "job.json"
        result_path = self.job_dir / "result.json"
        if result_path.exists():
            result_path.unlink()
        job_path.write_text(json.dumps(job_doc), encoding="utf-8")
        seen_work_dirs = []

        def fake_align_slice(_model, slice_path, piece, _language, _decode, *_args):
            seen_work_dirs.append(Path(slice_path).parent)
            return [{"text": piece.strip(), "start_time": 0.0, "end_time": 0.5}]

        def fake_from_pretrained(*_args, **_kwargs):
            if pre_align_hook is not None:
                pre_align_hook()
            return object()

        patches = [
            patch.dict(sys.modules, _fake_worker_modules(from_pretrained=fake_from_pretrained)),
            patch.object(importlib.metadata, "version", return_value="0.0.6"),
            patch.object(worker, "_apply_encoder_mask_adapter", return_value="sdpa"),
            patch.object(worker, "_align_slice", side_effect=fake_align_slice),
        ]
        if tempdir_override is not None:
            patches.append(patch.object(worker.tempfile, "gettempdir", return_value=str(tempdir_override)))
        for p in patches:
            p.start()
        try:
            rc = worker.main(["qwen_align_worker.py", str(job_path), str(result_path)])
        finally:
            for p in reversed(patches):
                p.stop()
        return rc, json.loads(result_path.read_text(encoding="utf-8")), seen_work_dirs

    def _valid_doc(self, slice_dir):
        doc = {
            "model_dir": str(self.model_dir),
            "device": "cpu",
            "dtype": "float32",
            "language": "English",
            "rows": [{
                "id": "r0",
                "wav_path": str(self.wav),
                "text": "Hello",
                "duration_sec": 1.0,
                "windows": [{
                    "char_start": 0, "char_end": 5,
                    "est_start_sec": 0.0, "est_end_sec": 1.0,
                }],
            }],
        }
        if slice_dir is not _OMIT:
            doc["slice_dir"] = slice_dir
        return doc

    def test_valid_slice_dir_under_job_parent_temp_root_and_omitted_keeps_exact_parity(self):
        # 1. Production readalong_export.py shape: <staging>/qwen/slices OUTSIDE OS temp dir.
        other_temp = self.root / "isolated_temp"
        other_temp.mkdir()
        prod_slices = self.job_dir / "slices"
        rc, doc, dirs = self._run_full(self._valid_doc(str(prod_slices)), tempdir_override=other_temp)
        self.assertEqual(0, rc, doc)
        self.assertTrue(doc["ok"])
        self.assertEqual([{"text": "Hello", "start_time": 0.0, "end_time": 0.5}], doc["tokens"]["r0"])
        self.assertEqual(1, len(doc["windows"]["r0"]))
        self.assertEqual("sdpa", doc["provider"]["encoder_adapter"])
        self.assertEqual(prod_slices, dirs[0].parent)
        self.assertFalse(dirs[0].exists(), "Worker scratch subdir must be cleaned up")

        # 2. Separate caller temp dir under tempfile.gettempdir().
        caller_tmp_slices = other_temp / "caller_slices"
        rc2, doc2, dirs2 = self._run_full(
            self._valid_doc(str(caller_tmp_slices)), tempdir_override=other_temp)
        self.assertEqual(0, rc2, doc2)
        self.assertEqual(caller_tmp_slices, dirs2[0].parent)
        self.assertFalse(dirs2[0].exists())

        # 3. Omitted slice_dir falls back to OS temp.
        rc3, doc3, dirs3 = self._run_full(self._valid_doc(_OMIT))
        self.assertEqual(0, rc3, doc3)
        self.assertFalse(dirs3[0].exists())

    def test_slice_dir_refuses_traversal_outside_roots_symlinks_and_non_dirs(self):
        other_temp = self.root / "isolated_temp"
        other_temp.mkdir()
        outside = self.root / "outside_target"

        real_inside = self.job_dir / "real_inside"
        real_inside.mkdir()
        sym_inside = self.job_dir / "sym_slices"
        create_test_symlink_or_skip(sym_inside, real_inside, target_is_directory=True)

        sym_parent = self.job_dir / "sym_parent"
        create_test_symlink_or_skip(sym_parent, self.root, target_is_directory=True)

        file_as_dir = self.job_dir / "regular_file.txt"
        file_as_dir.write_text("not a dir", encoding="utf-8")

        deep_sub = self.job_dir
        for i in range(worker.MAX_SLICE_SUBDIR_DEPTH + 2):
            deep_sub = deep_sub / f"d{i}"

        bad_cases = [
            ("traversal_relative", "../escaped"),
            ("traversal_inside", str(self.job_dir / "slices" / ".." / "sibling")),
            ("outside_roots", str(outside / "new_dir")),
            ("symlink_dir", str(sym_inside)),
            ("symlink_parent", str(sym_parent / "slices")),
            ("file_not_dir", str(file_as_dir)),
            ("under_file", str(file_as_dir / "sub")),
            ("empty", ""),
            ("whitespace", "   "),
            ("non_str", 123),
            ("nul_byte", str(self.job_dir / "a\x00b")),
            ("too_deep", str(deep_sub)),
        ]
        for label, bad_slice in bad_cases:
            with self.subTest(label=label):
                rc, doc, dirs = self._run_full(
                    self._valid_doc(bad_slice), tempdir_override=other_temp)
                self.assertEqual(1, rc)
                self.assertFalse(doc["ok"])
                self.assertEqual("job slice_dir is invalid.", doc["error"])
                self.assertEqual([], dirs)
        self.assertFalse(outside.exists())

    def test_slice_dir_refuses_toctou_symlink_swap_during_model_load(self):
        raced_slices = self.job_dir / "raced_slices"
        outside = self.root / "outside_dir"
        outside.mkdir()

        def swap_during_load():
            create_test_symlink_or_skip(raced_slices, outside, target_is_directory=True)

        rc, doc, dirs = self._run_full(
            self._valid_doc(str(raced_slices)), pre_align_hook=swap_during_load)
        self.assertEqual(1, rc)
        self.assertFalse(doc["ok"])
        self.assertIn("could not create alignment scratch", doc["error"])
        self.assertEqual([], dirs)
        self.assertEqual([], list(outside.iterdir()))

        # Direct create=True identity mismatch between lstat and O_DIRECTORY open must refuse.
        real_slice = self.job_dir / "id_swap_slices"
        real_slice.mkdir()
        real_lstat = worker.os.lstat
        real_fstat = worker.os.fstat
        with patch.object(worker.os, "lstat", side_effect=lambda p, *a, **kw: _stat_clone(real_lstat(p, *a, **kw), st_dev=1, st_ino=11)), \
                patch.object(worker.os, "fstat", side_effect=lambda fd: _stat_clone(real_fstat(fd), st_dev=1, st_ino=22)):
            with self.assertRaisesRegex(ValueError, "changed during validation"):
                worker._resolve_slice_dir(real_slice, self.job_dir / "job.json", create=True)


_OMIT = object()


if __name__ == "__main__":
    unittest.main()

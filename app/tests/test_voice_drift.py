"""Voice-drift check: a rendered chunk that doesn't sound like its speaker's
reference is flagged; an unmeasured run is reported, never passed."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import core as core_module
import voice_drift
from project import ProjectManager



def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"RIFF")
    return path


class VoiceDriftScoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.chunks = [
            {"id": 0, "uid": "u0", "speaker": "HOLO", "status": "done", "audio_path": "voicelines/a.mp3"},
            {"id": 1, "uid": "u1", "speaker": "HOLO", "status": "done", "audio_path": "voicelines/b.mp3"},
            {"id": 2, "uid": "u2", "speaker": "LAWRENCE", "status": "done", "audio_path": "voicelines/c.mp3"},
            {"id": 3, "uid": "u3", "speaker": "NARRATOR", "status": "done", "audio_path": "voicelines/d.mp3"},
            {"id": 4, "uid": "u4", "speaker": "NARRATOR", "status": "done", "audio_path": "voicelines/e.mp3"},
            {"id": 5, "uid": "u5", "speaker": "HOLO", "status": "pending", "audio_path": None},
        ]
        for c in self.chunks:
            if c["audio_path"]:
                _touch(os.path.join(self.root, c["audio_path"]))
        _touch(os.path.join(self.root, "clone_voices", "holo.wav"))
        _touch(os.path.join(self.root, "lora_models", "lawrence", "ref_sample.wav"))
        self.voice_config = {
            "HOLO": {"type": "clone", "ref_audio": "clone_voices/holo.wav"},
            "LAWRENCE": {"type": "lora", "adapter_path": "lora_models/lawrence"},
            "NARRATOR": {"type": "design", "description": "warm baritone"},
        }
        self.resolve = lambda rel: os.path.join(self.root, rel)
        # No pydub in the test: pretend decoding is the identity.
        self._decode = patch.object(voice_drift, "_decode_to_wav", side_effect=lambda src, d, stem: src)
        self._decode.start()

    def tearDown(self):
        self._decode.stop()
        self.tmp.cleanup()

    def _run(self, scores, threshold=0.45, indices=None, err=None):
        seen = {}
        def fake_scorer(pairs, python_bin):
            seen["pairs"] = pairs
            return ([None] * len(pairs), err) if err else (scores[:len(pairs)], None)
        report = voice_drift.check_voice_drift(
            self.chunks, self.voice_config, self.root, "/usr/bin/python3", threshold,
            indices=indices, resolve_asset_path=self.resolve, score_pairs=fake_scorer)
        return report, seen

    def test_references_follow_voice_type_and_flags_follow_threshold(self):
        report, seen = self._run([0.72, 0.31, 0.66, 0.44])
        self.assertIsNone(report["error"])
        by_uid = {r["uid"]: r for r in report["results"]}
        # clone -> its ref_audio, lora -> adapter ref_sample, design -> earliest done chunk
        pairs = seen["pairs"]
        self.assertEqual(Path(pairs[0][1]).parts[-2:], ("clone_voices", "holo.wav"))
        self.assertEqual(Path(pairs[2][1]).parts[-3:], ("lora_models", "lawrence", "ref_sample.wav"))
        self.assertEqual(Path(pairs[3][1]).parts[-2:], ("voicelines", "d.mp3"))
        self.assertEqual(by_uid["u0"]["reference"], "clone:HOLO")
        self.assertEqual(by_uid["u2"]["reference"], "lora:LAWRENCE")
        self.assertEqual(by_uid["u3"], {"index": 3, "uid": "u3", "score": None,
                                        "flagged": False, "reference": "self",
                                        "error": "not measured: chunk is its own reference"})
        self.assertEqual(by_uid["u4"]["reference"], "chunk:u3")
        # exactly the below-threshold ones are flagged; 0.44 < 0.45 counts
        self.assertEqual({u for u, r in by_uid.items() if r["flagged"]}, {"u1", "u4"})
        self.assertEqual(by_uid["u1"]["score"], 0.31)
        self.assertNotIn("u5", by_uid)  # pending chunks are not scored

    def test_duplicate_reference_uid_keeps_first_match_and_path_refusal(self):
        chunks = [
            {"uid": ["malformed"], "status": "pending"},
            {"uid": "reference", "speaker": "A", "status": "done",
             "audio_path": "../outside.wav"},
            {"uid": "reference", "speaker": "A", "status": "done",
             "audio_path": "voicelines/a.mp3"},
        ] + [{"uid": f"target-{i}", "speaker": "A", "status": "done",
              "audio_path": "voicelines/b.mp3"} for i in range(65)]
        with patch.object(voice_drift, "_decode_to_wav") as decode:
            report = voice_drift.check_voice_drift(
                chunks, {}, self.root, "/usr/bin/python3", .45,
                indices=list(range(3, len(chunks))), score_pairs=lambda *args: ([], None))
        self.assertIsNone(report["error"])
        self.assertEqual(len(report["results"]), 65)
        self.assertTrue(all(row["error"] == "reference audio path is outside project"
                            for row in report["results"]))
        self.assertTrue(all(row["score"] is None and not row["flagged"]
                            for row in report["results"]))
        decode.assert_not_called()

    def test_indices_restrict_which_chunks_are_scored(self):
        report, seen = self._run([0.9], indices=[1])
        self.assertEqual([r["uid"] for r in report["results"]], ["u1"])
        self.assertEqual(len(seen["pairs"]), 1)

    def test_unmeasured_runs_flag_nothing_and_say_so(self):
        report, _ = self._run([], err="rc=2 speechbrain unavailable")
        self.assertEqual(report["results"], [])
        self.assertTrue(report["error"].startswith("not measured: rc=2"))
        report = voice_drift.check_voice_drift(self.chunks, self.voice_config, self.root, None, 0.45)
        self.assertEqual(report["results"], [])
        self.assertIn("no speechbrain interpreter", report["error"])

    def test_missing_reference_is_reported_per_chunk_not_flagged(self):
        os.remove(os.path.join(self.root, "clone_voices", "holo.wav"))
        report, seen = self._run([0.2, 0.9, 0.9])
        by_uid = {r["uid"]: r for r in report["results"]}
        self.assertEqual(by_uid["u0"]["error"], "reference audio missing")
        self.assertFalse(by_uid["u0"]["flagged"])
        self.assertIsNone(by_uid["u0"]["score"])
        self.assertFalse(any(p[1].endswith("holo.wav") for p in seen["pairs"]))

    def test_threshold_comes_from_config_or_default(self):
        self.assertEqual(voice_drift.get_drift_threshold(None), 0.45)
        self.assertEqual(voice_drift.get_drift_threshold({"voice_drift_min_similarity": 0.6}), 0.6)
        self.assertEqual(voice_drift.get_drift_threshold({"voice_drift_min_similarity": "nope"}), 0.45)
        self.assertEqual(voice_drift.get_drift_threshold({"voice_drift_min_similarity": 3}), 0.45)


class VoiceDriftPersistenceTests(unittest.TestCase):
    def test_results_are_written_onto_chunks_and_cleared_by_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            pm = ProjectManager(tmp)
            chunks = [{"id": 0, "uid": "u0", "speaker": "HOLO", "text": "hi", "status": "done",
                       "audio_path": "voicelines/a.mp3"}]
            with open(pm.chunks_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f)
            flagged = voice_drift.apply_drift_results(
                pm, [{"index": 0, "uid": "u0", "score": 0.3, "flagged": True, "reference": "clone:HOLO"}],
                0.45)
            self.assertEqual(flagged, 1)
            with open(pm.chunks_path, encoding="utf-8") as f:
                saved = json.load(f)[0]["drift"]
            self.assertEqual((saved["score"], saved["flagged"], saved["reference"], saved["threshold"]),
                             (0.3, True, "clone:HOLO", 0.45))
            # Regenerating the chunk produces new audio, so the verdict is dropped.
            _touch(os.path.join(tmp, "temp_batch_0.wav"))
            chunks = pm.load_chunks()
            with patch("project.validate_generated_audio"), \
                 patch.object(pm, "_export_chunk_audio") as export:
                def write_staged_audio(temp_path, filename_base):
                    relative = f"voicelines/{filename_base}.wav"
                    _touch(os.path.join(tmp, relative))
                    return relative
                export.side_effect = write_staged_audio
                outcome = pm._finalize_completed_chunk(0, chunks)
            self.assertEqual(outcome[0], "completed")
            self.assertIsNone(pm.load_chunks()[0]["drift"])
            self.assertEqual(saved, chunks[0]["drift"])

    def test_speaker_model_interpreter_prefers_the_running_env(self):
        import importlib.util
        import voice_reference
        cfg = {"rocm_python": "/opt/rocm_py"}
        # speechbrain importable here -> this interpreter, no cross-repo hop
        with patch.object(importlib.util, "find_spec", return_value=object()):
            self.assertEqual(voice_drift.get_speaker_model_python(cfg), sys.executable)
        # not importable -> Voice Lab's configured interpreter when it exists
        with patch.object(importlib.util, "find_spec", return_value=None), \
             patch.object(voice_reference.os.path, "exists", side_effect=lambda p: p == "/opt/rocm_py"):
            self.assertEqual(voice_drift.get_speaker_model_python(cfg), "/opt/rocm_py")
        # then the sibling repo's env; None when nothing has it (-> NOT MEASURED)
        with patch.object(importlib.util, "find_spec", return_value=None), \
             patch.object(voice_reference.os.path, "exists", side_effect=lambda p: p == voice_reference.SIBLING_PY):
            self.assertEqual(voice_drift.get_speaker_model_python(cfg), voice_reference.SIBLING_PY)
        with patch.object(importlib.util, "find_spec", return_value=None), \
             patch.object(voice_reference.os.path, "exists", return_value=False):
            self.assertIsNone(voice_drift.get_speaker_model_python(cfg))

    def test_drift_check_is_exempt_from_the_gpu_lock(self):
        self.assertIn("drift_check", core_module.NON_GPU_TASKS)
        self.assertIn("drift_check", core_module.process_state)
        with patch.dict(core_module.process_state["audio"], {"running": True}):
            core_module.check_global_gpu_lock("drift_check")  # must not raise




class DriftCheckRouteTests(unittest.TestCase):
    """The literal /api/chunks/drift_check must win over /api/chunks/{index}.
    Registered below the integer wildcard (as it was from #525 until this
    test), every request was a 422 'unable to parse drift_check as an
    integer' and the Editor button never ran a check."""

    def test_drift_check_route_is_not_swallowed_by_chunk_index(self):
        from fastapi.testclient import TestClient
        import app as app_module
        state = core_module.process_state["drift_check"]
        previous = state["running"]
        state["running"] = True   # a claimed task: the endpoint itself must answer, with 400
        try:
            response = TestClient(app_module.app).post("/api/chunks/drift_check", json={"indices": []})
        finally:
            state["running"] = previous
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("already running", response.json()["detail"])


class DriftFailureArtifactTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import soundfile as sf
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.chunks = [{"uid": f"u{i}", "speaker": "ANN", "text": str(i),
                        "status": "done", "audio_path": f"clip{i}.wav"} for i in range(3)]
        for name in ["reference.wav"] + [c["audio_path"] for c in self.chunks]:
            sf.write(self.root / name, np.sin(np.arange(4000) / 20) * 0.2, 16000)
        self.config = {"ANN": {"type": "clone", "ref_audio": "reference.wav"}}
        self.manager = ProjectManager(str(self.root))
        with open(self.manager.chunks_path, "w", encoding="utf-8") as handle:
            json.dump(self.chunks, handle)

    def run_check(self, scores, **options):
        return voice_drift.check_voice_drift(
            self.chunks, self.config, str(self.root), sys.executable, 0.45,
            resolve_asset_path=lambda p: str(self.root / p),
            score_pairs=lambda pairs, python: (scores, None), **options)

    def test_invalid_score_values_are_unmeasured_in_saved_artifacts(self):
        import copy
        for invalid in (float("nan"), float("inf"), -float("inf"),
                        "NaN", "bad", {}, [], True):
            with self.subTest(score=repr(invalid)):
                original = copy.deepcopy((self.chunks, self.config))
                report = self.run_check([0.7, invalid, 0.2])
                self.assertIsNone(report["error"])
                self.assertEqual(["u0", "u1", "u2"], [r["uid"] for r in report["results"]])
                bad = report["results"][1]
                self.assertIsNone(bad["score"])
                self.assertFalse(bad["flagged"])
                self.assertIn("invalid", bad["error"])
                self.assertEqual(1, voice_drift.apply_drift_results(self.manager, report["results"], 0.45))
                saved = self.manager.load_chunks()
                json.dumps(saved, allow_nan=False)
                self.assertIsNone(saved[1]["drift"]["score"])
                self.assertIn("invalid", saved[1]["drift"]["error"])
                self.assertEqual(0.7, saved[0]["drift"]["score"])
                self.assertTrue(saved[2]["drift"]["flagged"])
                self.assertEqual(original, (self.chunks, self.config))

    def test_incomplete_or_malformed_score_lists_cannot_publish_partial_measurement(self):
        for scores in ([], [0.7], [0.7] * 4, None, "0.7", {"0": 0.7}):
            with self.subTest(scores=scores):
                before = Path(self.manager.chunks_path).read_bytes()
                report = self.run_check(scores)
                self.assertEqual([], report["results"])
                self.assertIn("not measured", report["error"])
                self.assertIn("score", report["error"])
                self.assertEqual(before, Path(self.manager.chunks_path).read_bytes())

    def test_self_reference_is_explicitly_unmeasured_on_disk(self):
        self.config = {"ANN": {"type": "custom", "voice": "Ryan"}}
        report = self.run_check([], indices=[0])
        result = report["results"][0]
        self.assertIsNone(result["score"])
        self.assertEqual("self", result["reference"])
        self.assertIn("not measured", result["error"])
        self.assertEqual(0, voice_drift.apply_drift_results(self.manager, report["results"], 0.45))
        saved = self.manager.load_chunks()[0]["drift"]
        self.assertIsNone(saved["score"])
        self.assertIn("not measured", saved["error"])

    def test_unresolved_lora_asset_is_missing_reference_not_a_request_crash(self):
        reference = voice_drift.get_reference_for_speaker(
            "ANN", {"ANN": {"type": "lora", "adapter_path": "missing"}},
            self.chunks, None, lambda p: None)
        self.assertEqual((None, "lora:ANN"), reference)

    def test_failed_decode_does_not_shift_successful_scores_to_wrong_chunk(self):
        # A real corrupt first file must not consume the owner of the next
        # valid pair. Both later chunks still decode through pydub/FFmpeg.
        (self.root / "clip0.wav").write_bytes(b"not audio")
        report = self.run_check([0.7, 0.2])
        self.assertIsNone(report["error"])
        by_uid = {r["uid"]: r for r in report["results"]}
        self.assertEqual({"u0", "u1", "u2"}, set(by_uid))
        self.assertIsNone(by_uid["u0"]["score"])
        self.assertIn("decode failed", by_uid["u0"]["error"])
        self.assertEqual(0.7, by_uid["u1"]["score"])
        self.assertEqual(0.2, by_uid["u2"]["score"])
        self.assertEqual(1, voice_drift.apply_drift_results(self.manager, report["results"], 0.45))
        saved = self.manager.load_chunks()
        self.assertIsNone(saved[0]["drift"]["score"])
        self.assertEqual(0.7, saved[1]["drift"]["score"])
        self.assertTrue(saved[2]["drift"]["flagged"])


class VoiceDriftSafetyHardeningTests(unittest.TestCase):
    """Regression tests for #4184: regular-file decode, depth/cycle guards,
    numeric parsing, and path-type validation in app/voice_drift.py."""

    @staticmethod
    def _write_wav(path):
        import wave
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with wave.open(str(path), "wb") as handle:
            handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            handle.writeframes(b"\x00\x10" * 1600)
        return path

    @staticmethod
    def _make_nested_dict(levels):
        root = {}
        cur = root
        for _ in range(levels - 1):
            nxt = {}
            cur["a"] = nxt
            cur = nxt
        return root

    def test_decode_to_wav_opens_regular_and_dash_prefixed_paths_safely(self):
        import subprocess
        import wave
        from pydub import AudioSegment

        with tempfile.TemporaryDirectory() as tmp:
            dash_dir = Path(tmp) / "-dash-dir"
            dash_wav = self._write_wav(dash_dir / "-dash-clip.wav")
            dash_mp3 = dash_dir / "-dash-clip.mp3"
            with AudioSegment.from_wav(str(dash_wav)).export(str(dash_mp3), format="mp3"):
                pass
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()

            expected_flags = (
                os.O_RDONLY
                | getattr(os, "O_BINARY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            real_open = voice_drift.os.open
            real_popen = subprocess.Popen
            real_open_audio = voice_drift._open_regular_audio_file

            for label, src_path in (("wav", dash_wav), ("mp3", dash_mp3)):
                seen_flags = []
                seen_argvs = []
                read_calls = []

                def spy_open(path, flags, *args, _target=src_path, _seen=seen_flags, **kwargs):
                    if Path(path) == _target:
                        _seen.append(flags)
                    return real_open(path, flags, *args, **kwargs)

                def spy_popen(cmd, *args, _argvs=seen_argvs, **kwargs):
                    _argvs.append(list(cmd) if isinstance(cmd, (list, tuple)) else [cmd])
                    return real_popen(cmd, *args, **kwargs)

                def spy_open_audio(path, _reads=read_calls):
                    handle = real_open_audio(path)

                    class _CountingHandle:
                        def __enter__(self):
                            handle.__enter__()
                            return self

                        def __exit__(self, *exc):
                            return handle.__exit__(*exc)

                        def read(self, size=-1):
                            data = handle.read(size)
                            _reads.append(len(data))
                            return data

                    return _CountingHandle()

                with self.subTest(format=label), \
                     patch.object(voice_drift.os, "open", side_effect=spy_open), \
                     patch.object(subprocess, "Popen", side_effect=spy_popen), \
                     patch.object(voice_drift, "_open_regular_audio_file", side_effect=spy_open_audio):
                    out_path = voice_drift._decode_to_wav(str(src_path), str(out_dir), f"decoded_{label}")

                self.assertTrue(Path(out_path).is_file())
                with wave.open(out_path, "rb") as wav:
                    self.assertGreater(wav.getnframes(), 0)
                self.assertEqual(1, len(seen_flags))
                self.assertEqual(expected_flags, seen_flags[0] & expected_flags)
                self.assertEqual(1, len(read_calls), "Expected single bounded read of audio source")
                self.assertTrue(
                    seen_argvs,
                    "Expected pydub to probe/decode via byte stream instead of path shortcut",
                )
                for argv in seen_argvs:
                    for token in argv:
                        self.assertNotIn("-dash-clip.wav", str(token))
                        self.assertNotIn("-dash-clip.mp3", str(token))
                        self.assertNotIn("-dash-dir", str(token))

            # Exact MAX_AUDIO_BYTES boundary succeeds; +1 byte fails cleanly.
            mp3_size = dash_mp3.stat().st_size
            with patch.object(voice_drift, "MAX_AUDIO_BYTES", mp3_size):
                boundary_out = voice_drift._decode_to_wav(str(dash_mp3), str(out_dir), "exact_cap")
            self.assertTrue(Path(boundary_out).is_file())

    def test_decode_to_wav_refuses_non_regular_files_symlinks_fifos_and_reparse_points(self):
        import errno
        import stat
        import threading
        from types import SimpleNamespace
        from tests.test_support import can_symlink

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = self._write_wav(root / "valid.wav")
            out_dir = root / "out"
            out_dir.mkdir()

            for bad_src in (None, 123, "", "clip\x00.wav", "clip\ud800.wav", b"clip.wav"):
                with self.subTest(bad_src=bad_src):
                    with self.assertRaisesRegex(ValueError, "non-empty string"):
                        voice_drift._decode_to_wav(bad_src, str(out_dir), "bad")

            subdir = root / "folder"
            subdir.mkdir()
            with self.assertRaisesRegex(ValueError, "regular file"):
                voice_drift._decode_to_wav(str(subdir), str(out_dir), "dir")

            if can_symlink():
                sym = root / "linked.wav"
                sym.symlink_to(valid)
                with self.assertRaisesRegex(ValueError, "regular file"):
                    voice_drift._decode_to_wav(str(sym), str(out_dir), "sym")
                dangling = root / "dangling.wav"
                dangling.symlink_to(root / "missing.wav")
                with self.assertRaisesRegex(ValueError, "regular file"):
                    voice_drift._decode_to_wav(str(dangling), str(out_dir), "dangling")

            real_stat = os.lstat(valid)
            for label, mode in (
                ("symlink", stat.S_IFLNK | 0o777),
                ("fifo", stat.S_IFIFO | 0o600),
                ("chr", stat.S_IFCHR | 0o666),
                ("blk", stat.S_IFBLK | 0o600),
                ("sock", stat.S_IFSOCK | 0o600),
                ("dir", stat.S_IFDIR | 0o755),
            ):
                fake_stat = SimpleNamespace(
                    st_mode=mode,
                    st_dev=real_stat.st_dev,
                    st_ino=real_stat.st_ino,
                    st_size=real_stat.st_size,
                    st_mtime_ns=real_stat.st_mtime_ns,
                    st_ctime_ns=real_stat.st_ctime_ns,
                )
                with self.subTest(stage="lstat", label=label), \
                     patch.object(voice_drift.os, "lstat", return_value=fake_stat):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        voice_drift._decode_to_wav(str(valid), str(out_dir), label)
                with self.subTest(stage="fstat", label=label), \
                     patch.object(voice_drift.os, "fstat", return_value=fake_stat):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        voice_drift._decode_to_wav(str(valid), str(out_dir), f"f_{label}")

            if os.path.exists("/dev/null") and not stat.S_ISREG(os.lstat("/dev/null").st_mode):
                with self.assertRaisesRegex(ValueError, "regular file"):
                    voice_drift._decode_to_wav("/dev/null", str(out_dir), "devnull")

            if hasattr(os, "mkfifo"):
                fifo = root / "pipe.wav"
                os.mkfifo(fifo)
                outcome = {}

                def run_fifo():
                    try:
                        voice_drift._decode_to_wav(str(fifo), str(out_dir), "fifo")
                    except (OSError, ValueError) as exc:
                        outcome["exc"] = exc

                worker = threading.Thread(target=run_fifo, daemon=True)
                worker.start()
                worker.join(timeout=3.0)
                self.assertFalse(worker.is_alive(), "_decode_to_wav blocked on FIFO at lstat")
                self.assertIsInstance(outcome.get("exc"), ValueError)

                # Simulate FIFO swapped in after lstat: O_NONBLOCK + fstat S_ISREG must refuse without hanging.
                race_outcome = {}

                def run_fifo_race():
                    try:
                        with patch.object(voice_drift.os, "lstat", return_value=real_stat):
                            voice_drift._decode_to_wav(str(fifo), str(out_dir), "fifo_race")
                    except (OSError, ValueError) as exc:
                        race_outcome["exc"] = exc

                race_worker = threading.Thread(target=run_fifo_race, daemon=True)
                race_worker.start()
                race_worker.join(timeout=3.0)
                self.assertFalse(race_worker.is_alive(), "_decode_to_wav blocked on post-lstat FIFO")
                self.assertIsInstance(race_outcome.get("exc"), ValueError)

            # Windows reparse points via FILE_ATTRIBUTE_REPARSE_POINT and st_reparse_tag.
            reparse_attr_stat = SimpleNamespace(
                st_mode=real_stat.st_mode,
                st_dev=real_stat.st_dev,
                st_ino=real_stat.st_ino,
                st_size=real_stat.st_size,
                st_mtime_ns=real_stat.st_mtime_ns,
                st_ctime_ns=real_stat.st_ctime_ns,
                st_file_attributes=0x400,
                st_reparse_tag=0,
            )
            with patch.object(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400, create=True):
                with patch.object(voice_drift.os, "lstat", return_value=reparse_attr_stat):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        voice_drift._decode_to_wav(str(valid), str(out_dir), "reparse_lstat")
                with patch.object(voice_drift.os, "fstat", return_value=reparse_attr_stat):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        voice_drift._decode_to_wav(str(valid), str(out_dir), "reparse_fstat")

            for tag in (0xA0000003, 0xA000000C):
                tag_stat = SimpleNamespace(
                    st_mode=real_stat.st_mode,
                    st_dev=real_stat.st_dev,
                    st_ino=real_stat.st_ino,
                    st_size=real_stat.st_size,
                    st_mtime_ns=real_stat.st_mtime_ns,
                    st_ctime_ns=real_stat.st_ctime_ns,
                    st_reparse_tag=tag,
                )
                with self.subTest(reparse_tag=hex(tag)), \
                     patch.object(voice_drift.os, "lstat", return_value=tag_stat):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        voice_drift._decode_to_wav(str(valid), str(out_dir), "tag")

            for err_no in (
                errno.ELOOP,
                errno.EISDIR,
                getattr(errno, "EMLINK", errno.ELOOP),
                getattr(errno, "ENXIO", errno.ELOOP),
            ):
                with self.subTest(open_errno=err_no), \
                     patch.object(voice_drift.os, "open", side_effect=OSError(err_no, "non-regular")):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        voice_drift._decode_to_wav(str(valid), str(out_dir), "errno")

            with patch.object(voice_drift.os, "open", side_effect=PermissionError(errno.EACCES, "denied")):
                with self.assertRaises(PermissionError):
                    voice_drift._decode_to_wav(str(valid), str(out_dir), "eacces")

            # Oversized files (lstat, fstat, and post-fstat growth) are refused before decoding.
            oversized_st = SimpleNamespace(
                st_mode=real_stat.st_mode,
                st_dev=real_stat.st_dev,
                st_ino=real_stat.st_ino,
                st_size=voice_drift.MAX_AUDIO_BYTES + 1,
                st_mtime_ns=real_stat.st_mtime_ns,
                st_ctime_ns=real_stat.st_ctime_ns,
            )
            with patch.object(voice_drift.os, "lstat", return_value=oversized_st):
                with self.assertRaisesRegex(ValueError, "maximum size"):
                    voice_drift._decode_to_wav(str(valid), str(out_dir), "big_lstat")
            with patch.object(voice_drift.os, "fstat", return_value=oversized_st):
                with self.assertRaisesRegex(ValueError, "maximum size"):
                    voice_drift._decode_to_wav(str(valid), str(out_dir), "big_fstat")
            small_st = SimpleNamespace(
                st_mode=real_stat.st_mode,
                st_dev=real_stat.st_dev,
                st_ino=real_stat.st_ino,
                st_size=4,
                st_mtime_ns=real_stat.st_mtime_ns,
                st_ctime_ns=real_stat.st_ctime_ns,
            )
            with patch.object(voice_drift, "MAX_AUDIO_BYTES", 8), \
                 patch.object(voice_drift.os, "lstat", return_value=small_st), \
                 patch.object(voice_drift.os, "fstat", return_value=small_st):
                with self.assertRaisesRegex(ValueError, "maximum size"):
                    voice_drift._decode_to_wav(str(valid), str(out_dir), "big_read")

            # Non-integer or boolean reparse metadata fails closed instead of raising TypeError.
            for bad_tag in (object(), True):
                bad_tag_stat = SimpleNamespace(
                    st_mode=real_stat.st_mode,
                    st_dev=real_stat.st_dev,
                    st_ino=real_stat.st_ino,
                    st_size=real_stat.st_size,
                    st_mtime_ns=real_stat.st_mtime_ns,
                    st_ctime_ns=real_stat.st_ctime_ns,
                    st_reparse_tag=bad_tag,
                )
                with self.subTest(bad_reparse_tag=repr(bad_tag)), \
                     patch.object(voice_drift.os, "lstat", return_value=bad_tag_stat):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        voice_drift._decode_to_wav(str(valid), str(out_dir), "bad_tag")

            with patch.object(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400, create=True):
                for bad_attrs in (object(), True):
                    bad_attr_stat = SimpleNamespace(
                        st_mode=real_stat.st_mode,
                        st_dev=real_stat.st_dev,
                        st_ino=real_stat.st_ino,
                        st_size=real_stat.st_size,
                        st_mtime_ns=real_stat.st_mtime_ns,
                        st_ctime_ns=real_stat.st_ctime_ns,
                        st_reparse_tag=0,
                        st_file_attributes=bad_attrs,
                    )
                    with self.subTest(bad_file_attributes=repr(bad_attrs)), \
                         patch.object(voice_drift.os, "lstat", return_value=bad_attr_stat):
                        with self.assertRaisesRegex(ValueError, "regular file"):
                            voice_drift._decode_to_wav(str(valid), str(out_dir), "bad_attrs")

            # Host paths in PermissionError, FileNotFoundError, and RuntimeError are redacted.
            secret_wav = self._write_wav(root / "secret_dir_token" / "clip.wav")
            real_open = voice_drift.os.open
            real_decode = voice_drift._decode_to_wav
            error_cases = (
                ("permission", PermissionError(errno.EACCES, "Permission denied", str(secret_wav))),
                ("missing", FileNotFoundError(errno.ENOENT, "No such file or directory", str(secret_wav))),
                ("runtime", RuntimeError(f"ffmpeg failed on {secret_wav}")),
            )
            for err_label, err_obj in error_cases:
                if isinstance(err_obj, OSError):
                    def fail_open(path, *args, _target=secret_wav, _err=err_obj, **kwargs):
                        if Path(path) == _target:
                            raise _err
                        return real_open(path, *args, **kwargs)
                    cm = patch.object(voice_drift.os, "open", side_effect=fail_open)
                else:
                    def fail_decode(src, dest, stem, _target=secret_wav, _err=err_obj):
                        if Path(src) == _target:
                            raise _err
                        return real_decode(src, dest, stem)
                    cm = patch.object(voice_drift, "_decode_to_wav", side_effect=fail_decode)
                with self.subTest(redacted_error=err_label), cm:
                    leak_report = voice_drift.check_voice_drift(
                        [{"uid": "u_sec", "speaker": "A", "status": "done", "audio_path": "secret_dir_token/clip.wav"}],
                        {"A": {"type": "clone", "ref_audio": "valid.wav"}},
                        str(root), sys.executable, 0.45,
                        resolve_asset_path=lambda p: str(root / p),
                        score_pairs=lambda pairs, py: ([0.9] * len(pairs), None),
                    )
                err_text = leak_report["results"][0]["error"]
                self.assertNotIn("secret_dir_token", err_text)
                self.assertNotIn(str(root), err_text)

    def test_decode_to_wav_identity_matching_and_windows_zero_inode_drives(self):
        from types import SimpleNamespace
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = self._write_wav(root / "valid.wav")
            out_dir = root / "out"
            out_dir.mkdir()
            real = os.lstat(valid)

            def make_stat(*, dev=real.st_dev, ino=real.st_ino, size=real.st_size,
                          mtime_ns=real.st_mtime_ns, ctime_ns=real.st_ctime_ns):
                return SimpleNamespace(
                    st_mode=real.st_mode,
                    st_dev=dev,
                    st_ino=ino,
                    st_size=size,
                    st_mtime_ns=mtime_ns,
                    st_ctime_ns=ctime_ns,
                )

            # Equal (st_dev, 0) on Windows cloud/WebDAV drives MUST succeed.
            zero_before = make_stat(dev=42, ino=0)
            zero_opened = make_stat(dev=42, ino=0)
            with patch.object(voice_drift.os, "lstat", return_value=zero_before), \
                 patch.object(voice_drift.os, "fstat", return_value=zero_opened):
                decoded = voice_drift._decode_to_wav(str(valid), str(out_dir), "cloud_ok")
            with wave.open(decoded, "rb") as wav:
                self.assertGreater(wav.getnframes(), 0)

            # Swaps (inode, device, half-zero, cross-device zero, or zero-inode metadata) MUST fail.
            mismatches = (
                ("ino_swap", make_stat(dev=10, ino=100), make_stat(dev=10, ino=101)),
                ("dev_swap", make_stat(dev=10, ino=100), make_stat(dev=11, ino=100)),
                ("half_zero_before", make_stat(dev=10, ino=0), make_stat(dev=10, ino=100)),
                ("half_zero_after", make_stat(dev=10, ino=100), make_stat(dev=10, ino=0)),
                ("cross_dev_zero", make_stat(dev=10, ino=0), make_stat(dev=11, ino=0)),
                ("zero_size_diff", make_stat(dev=10, ino=0, size=10), make_stat(dev=10, ino=0, size=11)),
                ("zero_mtime_diff", make_stat(dev=10, ino=0, mtime_ns=1), make_stat(dev=10, ino=0, mtime_ns=2)),
                ("zero_ctime_diff", make_stat(dev=10, ino=0, ctime_ns=1), make_stat(dev=10, ino=0, ctime_ns=2)),
            )
            for label, before_st, opened_st in mismatches:
                with self.subTest(mismatch=label), \
                     patch.object(voice_drift.os, "lstat", return_value=before_st), \
                     patch.object(voice_drift.os, "fstat", return_value=opened_st):
                    with self.assertRaisesRegex(ValueError, "changed while opening"):
                        voice_drift._decode_to_wav(str(valid), str(out_dir), label)

            # Verify no file descriptor leaks on fstat or fdopen failures.
            real_open = voice_drift.os.open
            real_close = voice_drift.os.close
            for failing in ("fstat", "fdopen"):
                opened_fds, closed_fds = [], []

                def track_open(path, *args, _open=real_open, _opened=opened_fds, **kwargs):
                    fd = _open(path, *args, **kwargs)
                    _opened.append(fd)
                    return fd

                def track_close(fd, _close=real_close, _closed=closed_fds):
                    _closed.append(fd)
                    return _close(fd)

                with self.subTest(failing=failing), \
                     patch.object(voice_drift.os, "open", side_effect=track_open), \
                     patch.object(voice_drift.os, "close", side_effect=track_close), \
                     patch.object(voice_drift.os, failing, side_effect=RuntimeError(f"{failing} boom")):
                    with self.assertRaisesRegex(RuntimeError, f"{failing} boom"):
                        voice_drift._decode_to_wav(str(valid), str(out_dir), f"leak_{failing}")
                self.assertEqual(1, len(opened_fds))
                self.assertEqual(opened_fds, closed_fds)

    def test_check_voice_drift_batch_reports_non_regular_chunks_without_hanging(self):
        from tests.test_support import can_symlink

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_wav(root / "ref.wav")
            self._write_wav(root / "good.wav")
            (root / "dir_clip.wav").mkdir()
            chunks = [
                {"uid": "u_good", "speaker": "A", "status": "done", "audio_path": "good.wav"},
                {"uid": "u_dir", "speaker": "A", "status": "done", "audio_path": "dir_clip.wav"},
            ]
            if hasattr(os, "mkfifo"):
                os.mkfifo(root / "fifo_clip.wav")
                chunks.append({"uid": "u_fifo", "speaker": "A", "status": "done", "audio_path": "fifo_clip.wav"})
            if can_symlink():
                (root / "sym_clip.wav").symlink_to(root / "good.wav")
                chunks.append({"uid": "u_sym", "speaker": "A", "status": "done", "audio_path": "sym_clip.wav"})
            config = {"A": {"type": "clone", "ref_audio": "ref.wav"}}
            report = voice_drift.check_voice_drift(
                chunks, config, str(root), sys.executable, 0.45,
                resolve_asset_path=lambda p: str(root / p),
                score_pairs=lambda pairs, py: ([0.85] * len(pairs), None),
            )
            self.assertIsNone(report["error"])
            by_uid = {row["uid"]: row for row in report["results"]}
            self.assertEqual(0.85, by_uid["u_good"]["score"])
            for uid in [c["uid"] for c in chunks if c["uid"] != "u_good"]:
                self.assertIsNone(by_uid[uid]["score"])
                self.assertFalse(by_uid[uid]["flagged"])
                self.assertIn("regular file", by_uid[uid]["error"])

    def test_voice_groups_rejects_deep_cyclic_and_exponential_configs_iteratively(self):
        chunks = [{"uid": "u1", "speaker": "A", "status": "done", "audio_path": "a.wav"}]

        # Exact boundary: depth MAX_VOICE_CONFIG_DEPTH (100) succeeds; 101 fails.
        # Outer config (depth 1) -> speaker dict (depth 2) -> character_style (depth 3..100 => 98 levels).
        max_nested = self._make_nested_dict(voice_drift.MAX_VOICE_CONFIG_DEPTH - 2)
        groups, keys = voice_drift.get_drift_voice_groups(
            chunks, {"A": {"type": "custom", "voice": "Ryan", "character_style": max_nested}},
        )
        self.assertEqual(1, len(groups))
        self.assertIn(0, keys)

        # Wide flat list and shared non-cyclic DAG references succeed cleanly.
        shared = {"tone": "warm"}
        wide_groups, wide_keys = voice_drift.get_drift_voice_groups(
            chunks,
            {"A": {"type": "ensemble", "members": [shared] * 5000}},
        )
        self.assertEqual(1, len(wide_groups))
        self.assertIn(0, wide_keys)

        over_nested = self._make_nested_dict(voice_drift.MAX_VOICE_CONFIG_DEPTH - 1)
        for label, cfg in (
            ("character_style_101", {"A": {"type": "custom", "voice": "Ryan", "character_style": over_nested}}),
            ("members_101", {"A": {"type": "ensemble", "members": [self._make_nested_dict(voice_drift.MAX_VOICE_CONFIG_DEPTH - 2)]}}),
            ("character_style_1500", {"A": {"type": "custom", "voice": "Ryan", "character_style": self._make_nested_dict(1500)}}),
            ("members_1500", {"A": {"type": "ensemble", "members": [self._make_nested_dict(1500)]}}),
        ):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, "nesting depth"):
                    voice_drift.get_drift_voice_groups(chunks, cfg)

        # Cyclic dicts and lists are rejected immediately without recursion.
        cyc_dict = {}
        cyc_dict["self"] = cyc_dict
        cyc_list = []
        cyc_list.append(cyc_list)
        mutual_a, mutual_b = {}, {}
        mutual_a["b"] = mutual_b
        mutual_b["a"] = mutual_a
        for label, cfg in (
            ("cyclic_dict", {"A": {"type": "custom", "voice": "Ryan", "character_style": cyc_dict}}),
            ("cyclic_list", {"A": {"type": "ensemble", "members": cyc_list}}),
            ("mutual_cycle", {"A": {"type": "custom", "voice": "Ryan", "character_style": mutual_a}}),
        ):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, "cyclic reference"):
                    voice_drift.get_drift_voice_groups(chunks, cfg)

        # Exponential DAG (2^20 paths) hits container budget cleanly.
        dag = {"leaf": 1}
        for _ in range(20):
            dag = [dag, dag]
        with self.assertRaisesRegex(ValueError, "structure size"):
            voice_drift.get_drift_voice_groups(
                chunks, {"A": {"type": "custom", "voice": "Ryan", "character_style": dag}},
            )

        # RecursionError from encoder.iterencode, get_chunk_voice_inputs, or resolve_timeline_anchors becomes ValueError.
        with patch.object(voice_drift.json.JSONEncoder, "iterencode", side_effect=RecursionError("deep")):
            with self.assertRaisesRegex(ValueError, "nesting depth"):
                voice_drift.get_drift_voice_groups(chunks, {"A": {"type": "custom", "voice": "Ryan"}})

        with patch.object(voice_drift, "get_chunk_voice_inputs", side_effect=RecursionError("deep")):
            with self.assertRaisesRegex(ValueError, "nesting depth"):
                voice_drift.get_drift_voice_groups(chunks, {"A": {"type": "custom", "voice": "Ryan"}})

        with patch.object(voice_drift, "resolve_timeline_anchors", side_effect=RecursionError("deep")):
            with self.assertRaisesRegex(ValueError, "nesting depth"):
                voice_drift.get_drift_voice_groups(chunks, {"A": {"type": "custom", "voice": "Ryan"}})

        # Direct _check_voice_drift_batch rejects cyclic config even when voice_groups are supplied.
        with self.assertRaisesRegex(ValueError, "cyclic reference"):
            voice_drift._check_voice_drift_batch(
                chunks, {"A": {"type": "custom", "character_style": cyc_dict}},
                "/tmp", sys.executable, 0.45,
                voice_groups={"k": chunks}, voice_keys={0: "k"},
            )

        # Tuple roots/children, deep mocked inputs, and batch RecursionError paths are guarded.
        nested_tuple = "leaf"
        for _ in range(voice_drift.MAX_VOICE_CONFIG_DEPTH + 2):
            nested_tuple = (nested_tuple,)
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            voice_drift._validate_voice_structure(nested_tuple)
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            voice_drift.get_drift_voice_groups(chunks, {"A": {"type": "custom", "character_style": nested_tuple}})
        with patch.object(voice_drift, "get_chunk_voice_inputs", return_value={"A": {"character_style": over_nested}}):
            with self.assertRaisesRegex(ValueError, "nesting depth"):
                voice_drift.get_drift_voice_groups(chunks, {"A": {"type": "custom", "voice": "Ryan"}})
        with patch.object(voice_drift, "resolve_timeline_anchors", side_effect=RecursionError("deep")):
            with self.assertRaisesRegex(ValueError, "nesting depth"):
                voice_drift._check_voice_drift_batch(chunks, {"A": {"type": "custom"}}, "/tmp", sys.executable, 0.45)
        with patch.object(voice_drift, "get_chunk_voice_inputs", side_effect=RecursionError("deep")):
            with self.assertRaisesRegex(ValueError, "nesting depth"):
                voice_drift._check_voice_drift_batch(
                    chunks, {"A": {"type": "custom"}}, "/tmp", sys.executable, 0.45,
                    voice_groups={"k": chunks}, voice_keys={0: "k"},
                )

    def test_numeric_validation_rejects_bool_nonfinite_and_huge_ints(self):
        for bad in (
            10**400, -10**400, "1e400", "-1e400", True, False,
            float("nan"), float("inf"), -float("inf"), "nan", "inf", "-inf",
            0.0, 1.0, -0.1, 1.5, None, [], {},
        ):
            with self.subTest(config_threshold=repr(bad)):
                self.assertEqual(
                    voice_drift.DRIFT_MIN_SIMILARITY,
                    voice_drift.get_drift_threshold({"voice_drift_min_similarity": bad}),
                )

        self.assertEqual(voice_drift.DRIFT_MIN_SIMILARITY, voice_drift.get_drift_threshold(["not-a-dict"]))
        self.assertEqual(0.625, voice_drift.get_drift_threshold({"voice_drift_min_similarity": "0.625"}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_wav(root / "ref.wav")
            self._write_wav(root / "clip.wav")
            chunks = [{"uid": "u0", "speaker": "A", "status": "done", "audio_path": "clip.wav"}]
            config = {"A": {"type": "clone", "ref_audio": "ref.wav"}}

            for bad_threshold in (True, False, float("nan"), float("inf"), -float("inf"), 10**400, "bad"):
                with self.subTest(bad_threshold=repr(bad_threshold)):
                    with self.assertRaisesRegex(ValueError, "finite number"):
                        voice_drift.check_voice_drift(
                            chunks, config, str(root), sys.executable, bad_threshold,
                            resolve_asset_path=lambda p: str(root / p),
                            score_pairs=lambda pairs, py: ([0.8], None),
                        )
                    with self.assertRaisesRegex(ValueError, "finite number"):
                        voice_drift.check_voice_drift(
                            [], config, str(root), sys.executable, bad_threshold,
                            resolve_asset_path=lambda p: str(root / p),
                            score_pairs=lambda pairs, py: ([], None),
                        )
                    with self.assertRaisesRegex(ValueError, "finite number"):
                        voice_drift._check_voice_drift_batch(
                            chunks, config, str(root), None, bad_threshold,
                        )

            # Huge int score from scorer becomes per-chunk invalid score, never OverflowError.
            report = voice_drift.check_voice_drift(
                chunks, config, str(root), sys.executable, 0.45,
                resolve_asset_path=lambda p: str(root / p),
                score_pairs=lambda pairs, py: ([10**400], None),
            )
            self.assertIsNone(report["error"])
            self.assertIsNone(report["results"][0]["score"])
            self.assertIn("invalid similarity score", report["results"][0]["error"])

            pm = ProjectManager(str(root))
            two_chunks = [
                {"uid": "u0", "speaker": "A", "status": "done", "audio_path": "clip.wav"},
                {"uid": "u1", "speaker": "A", "status": "done", "audio_path": "clip.wav"},
            ]
            with open(pm.chunks_path, "w", encoding="utf-8") as handle:
                json.dump(two_chunks, handle)
            before = Path(pm.chunks_path).read_bytes()
            for bad_val in (True, float("nan"), float("inf"), 10**400):
                with self.subTest(apply_threshold=repr(bad_val)):
                    with self.assertRaisesRegex(ValueError, "finite number"):
                        voice_drift.apply_drift_results(
                            pm, [{"index": 0, "uid": "u0", "score": 0.5, "flagged": False, "reference": "clone:A"}],
                            bad_val,
                        )
                with self.subTest(apply_score=repr(bad_val)):
                    with self.assertRaisesRegex(ValueError, "finite number"):
                        voice_drift.apply_drift_results(
                            pm, [{"index": 0, "uid": "u0", "score": bad_val, "flagged": False, "reference": "clone:A"}],
                            0.45,
                        )
            # An invalid score in a later row must not partially persist earlier rows.
            with self.assertRaisesRegex(ValueError, "finite number"):
                voice_drift.apply_drift_results(
                    pm,
                    [
                        {"index": 0, "uid": "u0", "score": 0.5, "flagged": False, "reference": "clone:A"},
                        {"index": 1, "uid": "u1", "score": float("nan"), "flagged": False, "reference": "clone:A"},
                    ],
                    0.45,
                )
            self.assertEqual(before, Path(pm.chunks_path).read_bytes())

            # Generator results remain supported after upfront validation.
            gen_rows = (
                row for row in (
                    {"index": 0, "uid": "u0", "score": 0.3, "flagged": True, "reference": "clone:A"},
                    {"index": 1, "uid": "u1", "score": None, "flagged": False, "reference": "clone:A", "error": "x"},
                )
            )
            self.assertEqual(1, voice_drift.apply_drift_results(pm, gen_rows, 0.45))
            saved_rows = pm.load_chunks()
            self.assertEqual(0.3, saved_rows[0]["drift"]["score"])
            self.assertIsNone(saved_rows[1]["drift"]["score"])

    def test_path_type_validation_handles_non_string_and_nul_paths_cleanly(self):
        for bad_path in (123, 0, False, True, ["a.wav"], {"p": "a.wav"}, "a\x00b.wav"):
            with self.subTest(bad_path=repr(bad_path)):
                self.assertEqual(
                    (None, "clone:A"),
                    voice_drift.get_reference_for_speaker(
                        "A", {"A": {"type": "clone", "ref_audio": bad_path}}, [], None, lambda p: p,
                    ),
                )
                self.assertEqual(
                    (None, "lora:A"),
                    voice_drift.get_reference_for_speaker(
                        "A", {"A": {"type": "lora", "adapter_path": bad_path}}, [], None, lambda p: p,
                    ),
                )
                self.assertEqual(
                    (None, "lora:A"),
                    voice_drift.get_reference_for_speaker(
                        "A", {"A": {"type": "builtin_lora", "adapter_path": bad_path}}, [], None, lambda p: p,
                    ),
                )

        # Resolver returning non-string or NUL path degrades to missing reference.
        for bad_resolved in (123, "", "bad\x00.wav"):
            self.assertEqual(
                (None, "clone:A"),
                voice_drift.get_reference_for_speaker(
                    "A", {"A": {"type": "clone", "ref_audio": "rel.wav"}}, [], None,
                    lambda p, res=bad_resolved: res,
                ),
            )
            self.assertEqual(
                (None, "lora:A"),
                voice_drift.get_reference_for_speaker(
                    "A", {"A": {"type": "lora", "adapter_path": "rel_adapter"}}, [], None,
                    lambda p, res=bad_resolved: res,
                ),
            )

        # Malformed voice_config / speaker entries do not raise AttributeError.
        self.assertEqual(
            (None, "none"),
            voice_drift.get_reference_for_speaker("A", {"A": 123}, [], None, lambda p: p),
        )
        self.assertEqual(
            (None, "none"),
            voice_drift.get_reference_for_speaker("A", ["not-a-dict"], [], None, lambda p: p),
        )
        self.assertEqual(
            (None, "none"),
            voice_drift.get_reference_for_speaker("A", None, [], None, lambda p: p),
        )
        with patch.object(voice_drift, "get_resolved_adapter_path", return_value=123):
            self.assertEqual(
                (None, "lora:A"),
                voice_drift.get_reference_for_speaker(
                    "A", {"A": {"type": "lora", "adapter_path": "rel_adapter"}}, [], None, lambda p: "/tmp/" + p,
                ),
            )
        self.assertEqual(
            (None, "clone:A"),
            voice_drift.get_reference_for_speaker(
                "A", {"A": {"type": "clone", "ref_audio": "bad\ud800.wav"}}, [], None, lambda p: p,
            ),
        )
        self.assertEqual(
            (None, "lora:A"),
            voice_drift.get_reference_for_speaker(
                "A", {"A": {"type": "lora", "adapter_path": "bad\ud800"}}, [], None, lambda p: p,
            ),
        )

        # Non-string and NUL reference chunk and target chunk audio_path values degrade cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_wav(root / "ref.wav")
            self._write_wav(root / "b.wav")

            for bad_ref_audio in (123, "bad\x00.wav", "bad\ud800.wav"):
                with self.subTest(bad_ref_audio=repr(bad_ref_audio)):
                    chunks = [
                        None,
                        {"uid": "u0", "speaker": "A", "status": "done", "audio_path": bad_ref_audio},
                        {"uid": "u1", "speaker": "A", "status": "done", "audio_path": "b.wav"},
                    ]
                    report = voice_drift._check_voice_drift_batch(
                        chunks, {"A": {"type": "design"}}, str(root), sys.executable, 0.45,
                        indices=[2], score_pairs=lambda *a: ([], None),
                    )
                    self.assertIsNone(report["error"])
                    self.assertEqual(1, len(report["results"]))
                    self.assertEqual("reference audio missing", report["results"][0]["error"])

            # Reference chunk missing the audio_path key altogether degrades cleanly.
            missing_key_chunks = [
                {"uid": "u0", "speaker": "A", "status": "done", "audio_path": "b.wav"},
                {"uid": "u1", "speaker": "A", "status": "done", "audio_path": "b.wav"},
            ]
            report = voice_drift._check_voice_drift_batch(
                missing_key_chunks, {"A": {"type": "design"}}, str(root), sys.executable, 0.45,
                indices=[1],
                chunks_by_uid={"u0": {"uid": "u0", "speaker": "A", "status": "done"}},
                score_pairs=lambda *a: ([], None),
            )
            self.assertIsNone(report["error"])
            self.assertEqual("reference audio missing", report["results"][0]["error"])

            non_dict_ref_report = voice_drift._check_voice_drift_batch(
                missing_key_chunks, {"A": {"type": "design"}}, str(root), sys.executable, 0.45,
                indices=[1],
                chunks_by_uid={"u0": "bad-entry"},
                score_pairs=lambda *a: ([], None),
            )
            self.assertIsNone(non_dict_ref_report["error"])
            self.assertEqual("reference audio missing", non_dict_ref_report["results"][0]["error"])

            for bad_chunk_audio in (123, "bad\x00.wav", "bad\ud800.wav"):
                with self.subTest(bad_chunk_audio=repr(bad_chunk_audio)):
                    chunks = [
                        {"uid": "u0", "speaker": "A", "status": "done", "audio_path": bad_chunk_audio},
                    ]
                    report = voice_drift.check_voice_drift(
                        chunks, {"A": {"type": "clone", "ref_audio": "ref.wav"}},
                        str(root), sys.executable, 0.45,
                        resolve_asset_path=lambda p: str(root / p),
                        score_pairs=lambda *a: ([], None),
                    )
                    self.assertIsNone(report["error"])
                    self.assertEqual(1, len(report["results"]))
                    self.assertEqual("chunk audio missing", report["results"][0]["error"])



class DriftLineErrorIsolationTests(unittest.TestCase):
    """One unusable line or voice gets its own error; every other line keeps its score (#4193)."""

    TRAVERSAL = "TTS relative asset path must not be absolute or traverse parents"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        # Files beside the book exist, so a followed `..` would find real audio.
        self.root = Path(self.temp.name).resolve() / "book"
        for name in ("ref.wav", "good0.wav", "bad.wav", "good2.wav", "../x.wav", "../evil/ref_sample.wav"):
            VoiceDriftSafetyHardeningTests._write_wav(self.root / name)
        environment = patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(self.root)})
        environment.start()
        self.addCleanup(environment.stop)
        self.chunks = [
            {"id": i, "uid": f"u{i}", "speaker": speaker, "text": str(i), "status": "done", "audio_path": audio}
            for i, (speaker, audio) in enumerate((("GOOD", "good0.wav"), ("BAD", "bad.wav"), ("GOOD", "good2.wav")))]
        self.config = {"GOOD": {"type": "clone", "ref_audio": "ref.wav"},
                       "BAD": {"type": "clone", "ref_audio": "ref.wav"}}

    def _check(self, **options):
        from tts import _resolve_asset_path
        options.setdefault("score_pairs", lambda pairs, python: ([0.8] * len(pairs), None))
        return voice_drift.check_voice_drift(
            self.chunks, self.config, str(self.root), sys.executable, 0.45,
            resolve_asset_path=_resolve_asset_path, **options)

    def _assert_only_bad_line_failed(self, report, reference, *error_parts):
        self.assertIsNone(report["error"])
        self.assertEqual(["u0", "u1", "u2"], [row["uid"] for row in report["results"]])
        first, bad, last = report["results"]
        for row in (first, last):
            self.assertEqual((0.8, False, "clone:GOOD"), (row["score"], row["flagged"], row["reference"]))
            self.assertNotIn("error", row)
        self.assertEqual((None, False, reference), (bad["score"], bad["flagged"], bad["reference"]))
        for part in error_parts:
            self.assertIn(part, bad["error"])
        self.assertNotIn(self.temp.name, json.dumps(report))

    def test_refused_reference_path_fails_only_its_own_line(self):
        from tests.test_support import can_symlink
        cases = [("clone", "ref_audio", "../x.wav", self.TRAVERSAL),
                 ("clone", "ref_audio", "a/../../x.wav", self.TRAVERSAL),
                 ("clone", "ref_audio", "..\\x.wav", self.TRAVERSAL),
                 ("clone", "ref_audio", ".", "must name an asset"),
                 ("lora", "adapter_path", "../evil", self.TRAVERSAL),
                 ("builtin_lora", "adapter_path", "../evil", self.TRAVERSAL)]
        if can_symlink():
            (self.root / "link.wav").symlink_to(self.root.parent / "x.wav")
            cases.append(("clone", "ref_audio", "link.wav", "escapes its data root"))
        for kind, field, path, reason in cases:
            decoded = []
            with self.subTest(kind=kind, path=path), \
                 patch.object(voice_drift, "_decode_to_wav",
                              side_effect=lambda src, folder, stem, decoded=decoded: decoded.append(Path(src).name) or src):
                self.config["BAD"] = {"type": kind, field: path}
                self._assert_only_bad_line_failed(
                    self._check(), f"{'clone' if kind == 'clone' else 'lora'}:BAD",
                    "reference audio unavailable: ValueError", reason)
                # The refused file is never opened.
                self.assertEqual({"ref.wav", "good0.wav", "good2.wav"}, set(decoded))
        # An alias reports the voice whose reference was refused.
        self.config.update(BAD={"alias_of": "OTHER"}, OTHER={"type": "clone", "ref_audio": "../x.wav"})
        self._assert_only_bad_line_failed(self._check(), "clone:OTHER", self.TRAVERSAL)

    def test_file_without_audio_fails_only_its_own_line(self):
        import struct
        import wave
        import zlib

        def part(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

        # pydub finds no audio stream in an image and raises IndexError.
        (self.root / "image.mp3").write_bytes(
            b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
            + part(b"IDAT", zlib.compress(b"\x00" * 14)) + part(b"IEND", b""))
        with wave.open(str(self.root / "empty.wav"), "wb") as handle:
            handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        for name, reason in (("image.mp3", "no readable audio in this file: IndexError"),
                             ("empty.wav", "audio file has no samples")):
            with self.subTest(name=name, use="line"):
                self.chunks[1]["audio_path"] = name
                self._assert_only_bad_line_failed(self._check(), "clone:BAD", "audio decode failed", reason)
            self.chunks[1]["audio_path"] = "bad.wav"
            with self.subTest(name=name, use="reference"):
                self.config["BAD"]["ref_audio"] = name
                self._assert_only_bad_line_failed(self._check(), "clone:BAD", "audio decode failed", reason)
            self.config["BAD"]["ref_audio"] = "ref.wav"

        # The real scorer fails a batch in which every pair failed. An empty clip
        # alone in the last batch must not reach it and discard the earlier scores.
        self.chunks[1], self.chunks[2] = self.chunks[2], {**self.chunks[1], "audio_path": "empty.wav"}

        def score(pairs, python):
            frames = []
            for target, _reference in pairs:
                with wave.open(target, "rb") as handle:
                    frames.append(handle.getnframes())
            return ([0.8] * len(pairs), None) if any(frames) else (None, "rc=3 every pair failed")

        with patch.object(voice_drift, "DRIFT_BATCH_SIZE", 2):
            report = self._check(score_pairs=score)
        self.assertIsNone(report["error"])
        self.assertEqual([0.8, 0.8, None], [row["score"] for row in report["results"]])

    def test_undecodable_file_error_types_stay_on_the_line(self):
        import struct
        from pydub import AudioSegment
        from pydub.exceptions import CouldntDecodeError
        real = AudioSegment.from_file
        for error, reason in (
            *((error, f"no readable audio in this file: {type(error).__name__}") for error in (
                IndexError("x"), KeyError("codec_type"), struct.error("x"), TypeError("x"), ZeroDivisionError("x"))),
            (CouldntDecodeError("long " * 100), "CouldntDecodeError (long long"),
        ):
            calls = []

            def decode(source, calls=calls, error=error):
                calls.append(source)
                if len(calls) == 3:  # good0, its reference, then the bad line
                    raise error
                return real(source, format="wav")

            with self.subTest(error=type(error).__name__), \
                 patch.object(AudioSegment, "from_file", side_effect=decode):
                report = self._check()
                self._assert_only_bad_line_failed(report, "clone:BAD", "audio decode failed", reason)
                self.assertLessEqual(len(report["results"][1]["error"]), len("audio decode failed: ") + 160)
        self.assertEqual(len("audio decode failed: ") + 160, len(report["results"][1]["error"]))

    def test_unreadable_voice_settings_fail_only_their_own_line(self):
        good = {"type": "clone", "ref_audio": "ref.wav"}
        for bad, exc_type, reason in (
            ({"alias_of": "BAD"}, ValueError, "Alias cycle detected"),
            ("not an entry", ValueError, "is malformed"),
            ({**good, "seed": float("nan")}, ValueError, "not JSON compliant"),
            ({**good, "style_timeline": [{"from_index": "x", "character_style": "old"}]}, ValueError, "nonnegative integer"),
            ({**good, "style_timeline": [{"from_index": 0, "character_style": 123}]}, AttributeError, "strip"),
            ({**good, "character_style": 123, "style_timeline": [{"from_index": 5, "character_style": "old"}]}, AttributeError, "strip"),
            ({**good, "seed": b"\x00"}, TypeError, "not JSON serializable"),
        ):
            with self.subTest(bad=bad):
                self.config["BAD"] = bad
                self._assert_only_bad_line_failed(self._check(), "none", "voice settings unreadable", reason)
                # The bad line is not selected here, but it used to stop this check too.
                selected = self._check(indices=[0])
                self.assertIsNone(selected["error"])
                self.assertEqual([("u0", 0.8)], [(row["uid"], row["score"]) for row in selected["results"]])
                # The strict grouping API still refuses the book.
                with self.assertRaisesRegex(exc_type, reason):
                    voice_drift.get_drift_voice_groups(self.chunks, self.config)
                # No other line can take the bad line as its reference.
                groups, keys, errors = voice_drift._get_line_voice_groups(self.chunks, self.config)
                self.assertEqual(({0, 2}, {1}), (set(keys), set(errors)))
                self.assertEqual([[self.chunks[0], self.chunks[2]]], list(groups.values()))
        long_name = "B" * 400
        self.config[long_name] = {"alias_of": long_name}
        self.chunks[1]["speaker"] = long_name
        report = self._check()
        self._assert_only_bad_line_failed(report, "none", "voice settings unreadable")
        self.assertEqual(len("voice settings unreadable: ") + 160, len(report["results"][1]["error"]))
        self.config["BAD"] = good
        self.chunks[1]["speaker"] = ["BAD"]
        self._assert_only_bad_line_failed(self._check(), "none", "voice settings unreadable", "TypeError")

    def test_path_the_system_cannot_resolve_is_refused_for_its_own_line(self):
        real = voice_drift.is_path_inside

        def is_inside(path, base):
            if Path(path).name in ("bad.wav", "dead.wav", "ref_sample.wav"):
                raise OSError(59, "Unexpected network error", path)
            return real(path, base)

        with patch.object(voice_drift, "is_path_inside", side_effect=is_inside):
            self._assert_only_bad_line_failed(self._check(), "clone:BAD", "chunk audio path is outside project")
            for bad, label in (({"type": "clone", "ref_audio": str(self.root / "dead.wav")}, "clone:BAD"),
                               ({"type": "lora", "adapter_path": str(self.root / "voice")}, "lora:BAD")):
                with self.subTest(bad=bad["type"]):
                    self.config["BAD"] = bad
                    self._assert_only_bad_line_failed(self._check(), label, "reference audio path is outside project")

    def test_adapter_store_faults_fail_the_voice_but_a_busy_store_stops_the_check(self):
        self.config["BAD"] = {"type": "lora", "adapter_path": "lora_models/voice"}
        recovery = ValueError(f"adapter publication recovery is required: run {self.root}/python {self.root}/fix.py")
        for error in (recovery, PermissionError(13, "Permission denied", str(self.root / "lora_models")),
                      ValueError("long " * 100)):
            with self.subTest(error=type(error).__name__), \
                 patch.object(voice_drift, "get_resolved_adapter_path", side_effect=error):
                report = self._check()
                self._assert_only_bad_line_failed(report, "lora:BAD", "reference audio unavailable")
                if str(error).startswith("long "):
                    self.assertEqual(len("reference audio unavailable: ") + 160, len(report["results"][1]["error"]))
                else:
                    self.assertLess(len(report["results"][1]["error"]), 200)
        with patch.object(voice_drift, "get_resolved_adapter_path", side_effect=TimeoutError("busy")):
            with self.assertRaises(TimeoutError):
                self._check()

    def test_faults_of_the_whole_check_are_not_written_on_every_line(self):
        import asyncio
        from fastapi import BackgroundTasks
        from pydub import AudioSegment
        from routers import editor
        from tests.refactor_patch_helpers import get_editor_family, patch_family

        for config in (5, ["GOOD"], "GOOD"):
            with self.subTest(config=config), self.assertRaises((AttributeError, TypeError)):
                self.config = config
                self._check()
        self.config = {"GOOD": {"type": "clone", "ref_audio": "ref.wav"},
                       "BAD": {"type": "clone", "ref_audio": "ref.wav"}}
        with patch.dict(sys.modules, {"pydub.exceptions": None}), self.assertRaises(ImportError):
            self._check()
        for fatal in (MemoryError("oom"), ImportError("missing decoder"), RecursionError("deep"), SystemError("vm")):
            with self.subTest(fatal=type(fatal).__name__), \
                 patch.object(AudioSegment, "from_file", side_effect=fatal), \
                 self.assertRaises(type(fatal)):
                self._check()

        # MemoryError during decode must abort the route and preserve saved drift scores.
        prior_drift = {"score": 0.91, "flagged": False, "reference": "clone:GOOD", "threshold": 0.45, "checked_at": 100.0}
        saved_chunks = [{**self.chunks[0], "drift": prior_drift}]
        manager = ProjectManager(str(self.root))
        Path(manager.chunks_path).write_text(json.dumps(saved_chunks), encoding="utf-8")
        Path(manager.voice_config_path).write_text(json.dumps(self.config), encoding="utf-8")
        state = {"running": False, "logs": []}

        async def invoke():
            background = BackgroundTasks()
            await editor.drift_check_endpoint(editor.DriftCheckRequest(), background)
            await background()

        with patch.dict(editor.process_state, drift_check=state), \
             patch.object(core_module, "DATA_DIR", str(self.root)), \
             patch_family(get_editor_family(), "project_manager", manager), \
             patch_family(get_editor_family(), "load_app_config", return_value={}), \
             patch.object(editor, "_load_voicelab_config", return_value={}), \
             patch.object(voice_drift, "get_speaker_model_python", return_value=sys.executable), \
             patch.object(AudioSegment, "from_file", side_effect=MemoryError("oom")):
            asyncio.run(invoke())
        self.assertIn("Voice-drift check error: MemoryError (oom)", "\n".join(state["logs"]))
        after = json.loads(Path(manager.chunks_path).read_text(encoding="utf-8"))
        self.assertEqual(prior_drift, after[0]["drift"])

    def _run_drift_task(self):
        import asyncio
        from functools import partial
        from fastapi import BackgroundTasks
        from routers import editor
        from tests.refactor_patch_helpers import get_editor_family, patch_family

        manager = ProjectManager(str(self.root))
        Path(manager.chunks_path).write_text(json.dumps(self.chunks), encoding="utf-8")
        Path(manager.voice_config_path).write_text(json.dumps(self.config), encoding="utf-8")
        state = {"running": False, "logs": []}
        check = partial(voice_drift.check_voice_drift, score_pairs=lambda pairs, python: ([0.8] * len(pairs), None))

        async def invoke():
            background = BackgroundTasks()
            await editor.drift_check_endpoint(editor.DriftCheckRequest(), background)
            await background()

        with patch.dict(editor.process_state, drift_check=state), \
             patch.object(core_module, "DATA_DIR", str(self.root)), \
             patch_family(get_editor_family(), "project_manager", manager), \
             patch_family(get_editor_family(), "load_app_config", return_value={}), \
             patch.object(editor, "_load_voicelab_config", return_value={}), \
             patch.object(voice_drift, "get_speaker_model_python", return_value=sys.executable), \
             patch.object(voice_drift, "check_voice_drift", check):
            asyncio.run(invoke())
        self.assertFalse(state["running"])
        return "\n".join(state["logs"]), Path(manager.chunks_path).read_bytes()

    def test_route_preserves_saved_scores_if_the_decoder_cannot_start(self):
        import errno
        from pydub import AudioSegment

        for row in self.chunks:
            row["drift"] = {"score": 0.91, "flagged": False, "reference": "clone:GOOD"}
        original = json.dumps(self.chunks).encode()
        # Use the real probe, then fail at the converter launch.
        with patch.object(AudioSegment, "converter", str(self.root / "missing" / "ffmpeg")):
            logs, after = self._run_drift_task()
        self.assertEqual(original, after)
        self.assertIn("ffmpeg", logs)
        self.assertNotIn(self.temp.name, logs)
        self.assertNotIn("Checked ", logs)

        real = AudioSegment.from_file
        for error in (FileNotFoundError(errno.ENOENT, "No such file or directory", "ffmpeg"),
                      PermissionError(errno.EACCES, "Permission denied", "ffprobe"),
                      OSError(errno.ENOEXEC, "Cannot start converter")):
            # A later batch can lose its decoder after a successful batch.
            with self.subTest(error=error), patch.object(voice_drift, "DRIFT_BATCH_SIZE", 1), \
                 patch.object(AudioSegment, "from_file", side_effect=[
                     real(str(self.root / name), format="wav") for name in ("good0.wav", "ref.wav")
                 ] + [error]) as decode:
                logs, after = self._run_drift_task()
                self.assertEqual(3, decode.call_count)
                self.assertEqual(original, after)
                self.assertNotIn("Checked ", logs)
                self.assertIn("ffmpeg", logs)

    def test_missing_clip_and_open_failure_only_replace_the_bad_score(self):
        import errno
        logs, _ = self._run_drift_task()
        self.assertIn("0 with errors", logs)
        for row in self.chunks:
            row["drift"] = {"score": 0.91, "flagged": False}
        real = voice_drift._open_regular_audio_file

        def vanish(src):
            if Path(src).name == "bad.wav":
                raise FileNotFoundError(errno.ENOENT, "No such file or directory", src)
            return real(src)

        with patch.object(voice_drift, "_open_regular_audio_file", side_effect=vanish):
            report = self._check()
            self._assert_only_bad_line_failed(report, "clone:BAD", "audio decode failed",
                                              "FileNotFoundError (No such file or directory)")
            self.assertLessEqual(len(report["results"][1]["error"]), len("audio decode failed: ") + 160)
            logs, after = self._run_drift_task()
        self.assertEqual([0.8, None, 0.8], [row["drift"]["score"] for row in json.loads(after)])
        self.assertIn("FileNotFoundError", json.loads(after)[1]["drift"]["error"])
        self.assertNotIn(self.temp.name, logs + after.decode())
        (self.root / "bad.wav").unlink()
        logs, after = self._run_drift_task()
        self.assertEqual([0.8, None, 0.8], [row["drift"]["score"] for row in json.loads(after)])
        self.assertEqual("chunk audio missing", json.loads(after)[1]["drift"]["error"])
        self.assertIn("1 with errors", logs)

    def test_route_saves_the_good_scores_beside_the_line_errors(self):
        (self.root / "text.mp3").write_bytes(b"not audio")
        self.config["BAD"] = {"type": "clone", "ref_audio": "../x.wav"}
        self.config["WORSE"] = {"type": "clone", "ref_audio": "ref.wav"}
        self.chunks.append({**self.chunks[1], "id": 3, "uid": "u3", "speaker": "WORSE", "audio_path": "text.mp3"})
        logs, after = self._run_drift_task()
        self.assertIn("Checked 2 chunk(s) at threshold 0.45: 0 flagged.", logs)
        self.assertIn("2 with errors", logs)
        self.assertNotIn("Voice-drift check error", logs)
        saved = json.loads(after)
        self.assertEqual([0.8, None, 0.8, None], [row["drift"]["score"] for row in saved])
        self.assertIn(self.TRAVERSAL, saved[1]["drift"]["error"])
        self.assertIn("audio decode failed", saved[3]["drift"]["error"])
        self.assertNotIn(self.temp.name, logs + json.dumps([row["drift"] for row in saved]))


if __name__ == "__main__":
    unittest.main()

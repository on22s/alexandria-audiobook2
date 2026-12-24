"""Full state-table and lifecycle tests for kept unfinished preparer work (#3901, #3939).

Walks every combination of:
  dataset_temp: (empty, own_work, other_work, unknown_work, link, in_use, unreadable)
  kept folder of this book: (none, empty, work, unreadable)
  --force: (False, True)
  outcome: (ends_well, fails_before_asr, fails_after_asr)
using the real run-manifest, batch-processor, and preparer functions.
"""
import errno
import io
import json
import ntpath
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import alexandria_batch_processor as batch
import alexandria_run_manifest as run_manifest
from tests.test_preparer_run_state import preparer


def _make_wav(path: Path, seconds: float = 2.0, seed: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * 24000)) / 24000
    samples = (0.2 * np.sin(2 * np.pi * (200 + 25 * seed) * t)).astype("float32")
    sf.write(str(path), samples, 24000, subtype="PCM_16")


def _seed_work_dir(directory: Path, audio_path: Path, marker_word: str) -> bytes:
    """Create a real run manifest plus verified ASR artifact in directory."""
    identity = run_manifest.get_run_identity(SimpleNamespace(
        audio=str(audio_path), source=None, chunk_size=10.0,
        phase=None, resume=False, hf_token=None, output="fixture.zip",
    ))
    run_manifest.ensure_run_manifest(directory, identity, fresh=True)
    asr = directory / "asr_segments.json"
    payload = json.dumps({"detected_lang": "en", "word_segments": [{"word": marker_word}]}).encode("utf-8")
    asr.write_bytes(payload)
    run_manifest.mark_artifact_complete(directory, identity, "asr", asr)
    return payload


def _expected_cell(dt_state: str, kept_state: str, force: bool) -> tuple[str, str]:
    """Return (expected_run_mode, expected_reason_substring) for one pre-run state.

    expected_run_mode is one of: 'refused', 'fresh', 'resume'.
    """
    if dt_state == "in_use":
        return "refused", "Another preparer run"
    if dt_state == "unreadable":
        return "refused", "cannot be read"
    if dt_state == "link":
        return "refused", "symlink"
    if kept_state == "unreadable":
        return "refused", "cannot be read"
    if force:
        return "fresh", ""
    if dt_state == "unknown_work":
        return "refused", "earlier run"
    if dt_state == "own_work":
        if kept_state == "work":
            return "refused", "both"
        return "resume", ""
    if dt_state in ("empty", "other_work"):
        if kept_state == "work":
            return "resume", ""
        return "fresh", ""
    raise AssertionError(f"Unhandled state: {(dt_state, kept_state, force)}")


class PreparerKeptWorkTableTests(unittest.TestCase):
    """Walks the complete 7 x 4 x 2 x 3 = 168-cell state table with real functions."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"GGUFxxxx")
        self.book_a = self.root / "book_a.wav"
        self.book_b = self.root / "book_b.wav"
        self.book_c = self.root / "book_c.wav"
        _make_wav(self.book_a, seed=1)
        _make_wav(self.book_b, seed=2)
        _make_wav(self.book_c, seed=3)

    def _run_batch_cell(self, work_root: Path, audio_path: Path, *, force: bool, outcome: str):
        work_dir = work_root / "dataset_temp"
        out_zip = work_root / f"{audio_path.stem}.zip"
        seen_cmds: list[list[str]] = []

        class Child:
            pid = 99999
            stdout = io.StringIO("")
            returncode = 0

            def poll(self):
                return self.returncode

            def wait(self):
                return self.returncode

        def spawn(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            child = Child()
            identity = run_manifest.get_run_identity(SimpleNamespace(
                audio=str(audio_path), source=None, chunk_size=10.0,
                phase=None, resume="--resume" in cmd, hf_token=None,
                output=str(out_zip),
            ))
            try:
                run_manifest.ensure_run_manifest(work_dir, identity, fresh="--resume" not in cmd)
            except run_manifest.RunStateError as err:
                child.stdout = io.StringIO(f"error: {err}\n")
                child.returncode = 2
                return child
            if outcome == "fails_before_asr":
                child.returncode = 1
                return child
            if outcome == "fails_after_asr":
                asr = work_dir / "asr_segments.json"
                if not asr.is_file():
                    asr.write_text('{"detected_lang": "en", "word_segments": [{"word": "new_asr"}]}', encoding="utf-8")
                    run_manifest.mark_artifact_complete(work_dir, identity, "asr", asr)
                child.returncode = 1
                return child
            with zipfile.ZipFile(out_zip, "w") as archive:
                archive.writestr("metadata.jsonl", '{"audio_filepath":"train/clip.wav"}\n')
                archive.writestr("train/clip.wav", b"RIFF-sample")
            run_manifest.cleanup_run_artifacts(work_dir, identity)
            return child

        processor = batch.BatchProcessor(str(self.model), force=force, skip_disk_check=True)
        prev_cwd = os.getcwd()
        os.chdir(work_root)
        try:
            with patch.object(batch, "get_output_name", return_value=str(out_zip)), \
                 patch.object(batch, "start_owned_subprocess", side_effect=spawn), \
                 patch.object(batch, "stop_owned_subprocess"), \
                 self.assertLogs(batch.logger, level="INFO") as logs:
                processor.process_file(str(audio_path), 1, 1)
        finally:
            os.chdir(prev_cwd)
        return seen_cmds, processor.results, "\n".join(logs.output)

    def test_full_168_cell_state_table(self):
        dt_states = ("empty", "own_work", "other_work", "unknown_work", "link", "in_use", "unreadable")
        kept_states = ("none", "empty", "work", "unreadable")
        outcomes = ("ends_well", "fails_before_asr", "fails_after_asr")
        real_scandir = os.scandir
        real_islink = os.path.islink
        checked_cells = 0

        for dt_state in dt_states:
            for kept_state in kept_states:
                for force in (False, True):
                    for outcome in outcomes:
                        checked_cells += 1
                        with self.subTest(dt=dt_state, kept=kept_state, force=force, outcome=outcome):
                            cell_dir = Path(tempfile.mkdtemp(dir=self.root))
                            work_dir = cell_dir / "dataset_temp"
                            kept_a = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_a)))
                            kept_b = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_b)))

                            own_bytes = None
                            other_bytes = None
                            unknown_bytes = None
                            kept_bytes = None
                            unreadable_paths: set[str] = set()
                            link_paths: set[str] = set()
                            held_fd = None

                            # Set up dataset_temp state
                            if dt_state == "empty":
                                work_dir.mkdir()
                            elif dt_state == "own_work":
                                own_bytes = _seed_work_dir(work_dir, self.book_a, "own_in_temp")
                            elif dt_state == "other_work":
                                other_bytes = _seed_work_dir(work_dir, self.book_b, "other_in_temp")
                            elif dt_state == "unknown_work":
                                work_dir.mkdir()
                                unknown_bytes = b"pre-707-sample"
                                (work_dir / "sample_0000.wav").write_bytes(unknown_bytes)
                            elif dt_state == "link":
                                work_dir.mkdir()
                                link_paths.add(os.path.abspath(work_dir))
                            elif dt_state == "in_use":
                                own_bytes = _seed_work_dir(work_dir, self.book_a, "in_use_temp")
                                held_fd = run_manifest.acquire_run_lock(work_dir)
                            elif dt_state == "unreadable":
                                work_dir.mkdir()
                                (work_dir / "sample_0000.wav").write_bytes(b"secret")
                                unreadable_paths.add(os.path.abspath(work_dir))

                            # Set up kept folder state for book_a
                            if kept_state == "empty":
                                kept_a.mkdir()
                            elif kept_state == "work":
                                kept_bytes = _seed_work_dir(kept_a, self.book_a, "kept_a_work")
                            elif kept_state == "unreadable":
                                kept_a.mkdir()
                                (kept_a / "sample_0000.wav").write_bytes(b"kept-secret")
                                unreadable_paths.add(os.path.abspath(kept_a))

                            def fake_scandir(path="."):
                                if os.path.abspath(os.fspath(path)) in unreadable_paths:
                                    raise PermissionError(f"denied: {path}")
                                return real_scandir(path)

                            def fake_islink(path):
                                if os.path.abspath(os.fspath(path)) in link_paths:
                                    return True
                                return real_islink(path)

                            def fake_is_link_or_junction(path):
                                return os.path.abspath(os.fspath(path)) in link_paths

                            try:
                                with patch.object(os, "scandir", side_effect=fake_scandir), \
                                     patch.object(os.path, "islink", side_effect=fake_islink), \
                                     patch.object(batch, "is_link_or_junction", side_effect=fake_is_link_or_junction), \
                                     patch.object(run_manifest, "is_link_or_junction", side_effect=fake_is_link_or_junction):
                                    cmds, results, log_text = self._run_batch_cell(
                                        cell_dir, self.book_a, force=force, outcome=outcome
                                    )
                            finally:
                                if held_fd is not None:
                                    os.close(held_fd)

                            expected_mode, expected_reason = _expected_cell(dt_state, kept_state, force)
                            if expected_mode == "refused":
                                self.assertEqual([], cmds, f"Should not have launched preparer: {results}")
                                self.assertEqual(1, len(results["failed"]))
                                self.assertIn(expected_reason, results["failed"][0]["reason"])
                                # Verify NOTHING was deleted!
                                if own_bytes is not None:
                                    self.assertEqual(own_bytes, (work_dir / "asr_segments.json").read_bytes())
                                if other_bytes is not None:
                                    self.assertEqual(other_bytes, (work_dir / "asr_segments.json").read_bytes())
                                if unknown_bytes is not None:
                                    self.assertEqual(unknown_bytes, (work_dir / "sample_0000.wav").read_bytes())
                                if kept_bytes is not None:
                                    self.assertEqual(kept_bytes, (kept_a / "asr_segments.json").read_bytes())
                            elif expected_mode == "resume":
                                self.assertEqual(1, len(cmds))
                                self.assertIn("--resume", cmds[0])
                                self.assertNotIn("--force", cmds[0])
                                # Other book's work must have been safely set aside with size & delete hint!
                                if other_bytes is not None:
                                    self.assertEqual(other_bytes, (kept_b / "asr_segments.json").read_bytes())
                                    self.assertIn("Kept the unfinished work", log_text)
                                    self.assertIn("delete that folder to free disk space", log_text)
                                # Kept folder for book_a was restored into dataset_temp
                                self.assertFalse(kept_a.exists())
                                if outcome == "ends_well":
                                    self.assertEqual(1, len(results["succeeded"]))
                                    self.assertFalse(work_dir.exists())
                                else:
                                    self.assertEqual(1, len(results["failed"]))
                                    expected_work = own_bytes if own_bytes is not None else kept_bytes
                                    self.assertEqual(expected_work, (work_dir / "asr_segments.json").read_bytes())
                            else:  # expected_mode == "fresh"
                                self.assertEqual(1, len(cmds))
                                self.assertNotIn("--resume", cmds[0])
                                if force:
                                    self.assertIn("--force", cmds[0])
                                    self.assertFalse(kept_a.exists())
                                    if kept_bytes is not None:
                                        self.assertIn("--force deletes the kept unfinished work", log_text)
                                    if dt_state in ("own_work", "other_work", "unknown_work"):
                                        self.assertIn("--force deletes the unfinished work", log_text)
                                else:
                                    self.assertNotIn("--force", cmds[0])
                                    if other_bytes is not None:
                                        self.assertEqual(other_bytes, (kept_b / "asr_segments.json").read_bytes())
                                        self.assertIn("Kept the unfinished work", log_text)
                                        self.assertIn("delete that folder to free disk space", log_text)
                                if outcome == "ends_well":
                                    self.assertEqual(1, len(results["succeeded"]))
                                    self.assertFalse(work_dir.exists())
                                elif outcome == "fails_before_asr":
                                    self.assertEqual(1, len(results["failed"]))
                                    self.assertFalse(run_manifest.get_unfinished_work(work_dir)[0])
                                else:  # fails_after_asr
                                    self.assertEqual(1, len(results["failed"]))
                                    self.assertTrue(run_manifest.get_unfinished_work(work_dir)[0])
                                    # After fails_after_asr (including after --force!), next book MUST NOT be stopped!
                                    cmds_next, res_next, _ = self._run_batch_cell(
                                        cell_dir, self.book_c, force=False, outcome="ends_well"
                                    )
                                    self.assertEqual(1, len(cmds_next))
                                    self.assertEqual(1, len(res_next["succeeded"]))
                                    self.assertTrue(kept_a.is_dir())

                            shutil.rmtree(cell_dir)

        self.assertEqual(168, checked_cells)

    def test_1a_force_with_kept_work_fails_again_and_does_not_stop_next_book(self):
        cell_dir = Path(tempfile.mkdtemp(dir=self.root))
        work_dir = cell_dir / "dataset_temp"
        kept_a = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_a)))
        self._run_batch_cell(cell_dir, self.book_a, force=False, outcome="fails_after_asr")
        self._run_batch_cell(cell_dir, self.book_b, force=False, outcome="ends_well")
        self.assertTrue(kept_a.is_dir())
        # --force on book_a clears kept_a first, then fails again after ASR
        _, _, logs = self._run_batch_cell(cell_dir, self.book_a, force=True, outcome="fails_after_asr")
        self.assertIn("--force deletes the kept unfinished work", logs)
        self.assertFalse(kept_a.exists())
        self.assertTrue(work_dir.is_dir())
        # Next book (without --force) sets aside book_a's new work and succeeds!
        _, res_b2, _ = self._run_batch_cell(cell_dir, self.book_b, force=False, outcome="ends_well")
        self.assertEqual(1, len(res_b2["succeeded"]))
        self.assertTrue(kept_a.is_dir())

    def test_1b_direct_preparer_finds_and_resumes_kept_work_with_or_without_resume_flag(self):
        for pass_resume in (False, True):
            with self.subTest(pass_resume=pass_resume):
                cell_dir = Path(tempfile.mkdtemp(dir=self.root))
                work_dir = cell_dir / "dataset_temp"
                kept_a = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_a)))
                # Seed dataset_temp as if CLI batch ran book_a, then set it aside to kept_a
                batch_identity = run_manifest.get_run_identity(SimpleNamespace(
                    audio=str(self.book_a), source=None, chunk_size=10.0,
                    min_chunk_duration=2.0, min_confidence=0.85, min_snr=15,
                    batch_size=1, lang="en", asr_model_revision=preparer.WAV2VEC2_MODEL_REVISION,
                    limit=None, asr_output=None, scratch_audio=None,
                    output="alexandria_dataset_book_a_deadbeef.zip",
                    val_split=0.10, zip_max_files=200, source_threshold=0.65,
                    keep_unaligned=False, source_start=None, source_start_text=None,
                    no_auto_anchor=False, book_title=None, character=None,
                    narrator_style=None, diarize=False, auto_detect_speakers=False,
                    allow_cpu_fallback=False, enrich_with_llm=False, llm_model_path=None,
                    enrich_speaker_attribution=False, enrich_narration_style=False,
                    enrich_emotional_tone=False, model=str(self.model), fallback_model=None,
                    skip_annotation=False, audio_channel="mix",
                ))
                run_manifest.ensure_run_manifest(work_dir, batch_identity, fresh=True)
                asr = work_dir / "asr_segments.json"
                asr.write_text('{"detected_lang": "en", "word_segments": [{"word": "kept"}]}', encoding="utf-8")
                run_manifest.mark_artifact_complete(work_dir, batch_identity, "asr", asr)
                os.rename(work_dir, kept_a)

                # Put book_b's unfinished work in dataset_temp to prove direct Preparer protects it too!
                other_bytes = _seed_work_dir(work_dir, self.book_b, "other_book_b")
                kept_b = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_b)))

                phases_run: list[tuple[str, list[str]]] = []

                def fake_phase(cmd, _fd):
                    phase = cmd[cmd.index("--phase") + 1]
                    phases_run.append((phase, list(cmd)))
                    return SimpleNamespace(returncode=0)

                argv = [
                    "preparer", "--audio", str(self.book_a), "--model", str(self.model),
                    "--output", "standalone_different_name.zip",
                ]
                if pass_resume:
                    argv.append("--resume")
                old_cwd = os.getcwd()
                os.chdir(cell_dir)
                try:
                    with patch.object(sys, "argv", argv), \
                         patch.object(preparer, "LLAMA_CPP_AVAILABLE", True), \
                         patch.object(preparer, "ensure_preparer_logging", return_value="fixture.log"), \
                         patch.object(preparer, "run_phase_with_lock", side_effect=fake_phase):
                        with self.assertRaises(SystemExit) as exited:
                            preparer.main()
                finally:
                    os.chdir(old_cwd)
                self.assertEqual(0, exited.exception.code)
                # ASR was skipped because kept work was found and restored!
                self.assertEqual(["annotate"], [phase for phase, _ in phases_run])
                self.assertIn("--resume", phases_run[0][1])
                self.assertFalse(kept_a.exists())
                self.assertEqual(other_bytes, (kept_b / "asr_segments.json").read_bytes())

    def test_1c_disk_visibility_summary_refusal_and_ignore_files(self):
        cell_dir = Path(tempfile.mkdtemp(dir=self.root))
        work_dir = cell_dir / "dataset_temp"
        kept_a = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_a)))
        _seed_work_dir(kept_a, self.book_a, "big_work")
        (kept_a / "sample_0000.wav").write_bytes(b"\x00" * (2 * 1024 * 1024))

        old_cwd = os.getcwd()
        os.chdir(cell_dir)
        try:
            # Summary prints count, total size, owner path, and safe-to-delete guidance
            proc = batch.BatchProcessor(str(self.model), skip_disk_check=True)
            with patch.object(batch, "save_batch_receipt"), \
                 self.assertLogs(batch.logger, level="WARNING") as logs:
                proc.print_summary()
            summary_text = "\n".join(logs.output)
            self.assertIn("Kept unfinished work folders (1", summary_text)
            self.assertIn("2.0 MB", summary_text)
            self.assertIn(str(self.book_a), summary_text)
            self.assertIn("delete", summary_text.lower())

            # Disk refusal also points out kept folders that can be deleted
            proc_disk = batch.BatchProcessor(str(self.model), skip_disk_check=False)
            with patch.object(batch, "get_audio_duration_seconds", return_value=3600.0), \
                 patch.object(batch, "check_disk_space", return_value=False), \
                 self.assertLogs(batch.logger, level="WARNING") as disk_logs:
                self.assertFalse(proc_disk.ensure_disk_space(str(self.book_b), 1.0))
            self.assertIn("Kept unfinished work folders (1", "\n".join(disk_logs.output))
        finally:
            os.chdir(old_cwd)

        # .gitignore and .dockerignore both cover dataset_temp_kept_*/
        self.assertIn("dataset_temp_kept_*/", (ROOT / ".gitignore").read_text(encoding="utf-8"))
        dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
        self.assertIn("dataset_temp/", dockerignore)
        self.assertIn("dataset_temp_kept_*/", dockerignore)

    def test_1d_edited_renamed_same_content_and_windows_case_standin(self):
        cell_dir = Path(tempfile.mkdtemp(dir=self.root))
        work_dir = cell_dir / "dataset_temp"

        # 1. Windows case stand-in (ntpath.normcase): upper/lower case map to ONE kept dir
        with patch.object(os.path, "normcase", side_effect=ntpath.normcase):
            k1 = run_manifest.get_kept_work_dir("dataset_temp", r"C:\Books\Book.wav")
            k2 = run_manifest.get_kept_work_dir("dataset_temp", r"c:\books\book.wav")
            self.assertEqual(k1, k2)
            id1 = {"audio": {"path": r"C:\Books\Book.wav", "sha256": "abc"}, "source": None, "options": {"chunk_size": 10.0}}
            id2 = {"audio": {"path": r"c:\books\book.wav", "sha256": "abc"}, "source": None, "options": {"chunk_size": 10.0}}
            self.assertTrue(run_manifest.identities_match(id1, id2))

        # 2. Edited audio in place after kept: refused with clear --force message, old work kept, next book succeeds!
        ed = cell_dir / "edited.wav"
        _make_wav(ed, seed=10)
        old_work = _seed_work_dir(Path(run_manifest.get_kept_work_dir(str(work_dir), str(ed))), ed, "old_ed")
        _make_wav(ed, seed=99)  # edited in place -> new SHA-256
        cmds, res, _ = self._run_batch_cell(cell_dir, ed, force=False, outcome="ends_well")
        self.assertEqual([], cmds)
        self.assertIn("changed since unfinished work was saved", res["failed"][0]["reason"])
        self.assertIn("--force", res["failed"][0]["reason"])
        kept_ed = Path(run_manifest.get_kept_work_dir(str(work_dir), str(ed)))
        self.assertEqual(old_work, (kept_ed / "asr_segments.json").read_bytes())
        # Next book still succeeds!
        _, res_next, _ = self._run_batch_cell(cell_dir, self.book_b, force=False, outcome="ends_well")
        self.assertEqual(1, len(res_next["succeeded"]))

        # 3. Renamed audio (same content, new path): old kept work preserved, renamed succeeds with hint, rename back resumes!
        orig = cell_dir / "orig.wav"
        renamed = cell_dir / "renamed.wav"
        _make_wav(orig, seed=11)
        orig_work = _seed_work_dir(Path(run_manifest.get_kept_work_dir(str(work_dir), str(orig))), orig, "orig_work")
        orig.rename(renamed)
        cmds_r, res_r, logs_r = self._run_batch_cell(cell_dir, renamed, force=False, outcome="ends_well")
        self.assertEqual(1, len(cmds_r))
        self.assertNotIn("--resume", cmds_r[0])
        self.assertEqual(1, len(res_r["succeeded"]))
        self.assertIn("same audio content exists", logs_r)
        kept_orig = Path(run_manifest.get_kept_work_dir(str(work_dir), str(orig)))
        self.assertEqual(orig_work, (kept_orig / "asr_segments.json").read_bytes())
        renamed.rename(orig)
        cmds_back, res_back, _ = self._run_batch_cell(cell_dir, orig, force=False, outcome="ends_well")
        self.assertIn("--resume", cmds_back[0])
        self.assertEqual(1, len(res_back["succeeded"]))
        self.assertFalse(kept_orig.exists())

        # 4. Two files with identical content: distinct kept folders, zero collision!
        copy1 = cell_dir / "copy1.wav"
        copy2 = cell_dir / "copy2.wav"
        shutil.copyfile(self.book_a, copy1)
        shutil.copyfile(self.book_a, copy2)
        self.assertNotEqual(
            run_manifest.get_kept_work_dir(str(work_dir), str(copy1)),
            run_manifest.get_kept_work_dir(str(work_dir), str(copy2)),
        )
        self._run_batch_cell(cell_dir, copy1, force=False, outcome="fails_after_asr")
        _, res_c2, _ = self._run_batch_cell(cell_dir, copy2, force=False, outcome="fails_after_asr")
        self.assertEqual(1, len(res_c2["failed"]))
        _, res_b, _ = self._run_batch_cell(cell_dir, self.book_b, force=False, outcome="ends_well")
        self.assertEqual(1, len(res_b["succeeded"]))
        self.assertTrue(Path(run_manifest.get_kept_work_dir(str(work_dir), str(copy1))).is_dir())
        self.assertTrue(Path(run_manifest.get_kept_work_dir(str(work_dir), str(copy2))).is_dir())

    def test_1e_crash_between_ops_symlink_target_exdev_and_windows_open_file(self):
        cell_dir = Path(tempfile.mkdtemp(dir=self.root))
        work_dir = cell_dir / "dataset_temp"

        # 1. Target symlink must NEVER have files deleted inside its target directory
        innocent = cell_dir / "innocent"
        innocent.mkdir()
        (innocent / run_manifest.MANIFEST_NAME).write_text("{}", encoding="utf-8")
        saved_a = _seed_work_dir(work_dir, self.book_a, "src_a")
        kept_a = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_a)))
        with patch.object(os.path, "islink", side_effect=lambda p: os.path.abspath(p) == os.path.abspath(kept_a)), \
             patch.object(run_manifest, "is_link_or_junction", side_effect=lambda p: os.path.abspath(p) == os.path.abspath(kept_a)):
            kept_a.mkdir()
            (kept_a / run_manifest.MANIFEST_NAME).write_text("{}", encoding="utf-8")
            with self.assertRaises(run_manifest.RunStateError):
                run_manifest.prepare_work_directory(work_dir, self.book_b)
            self.assertTrue((kept_a / run_manifest.MANIFEST_NAME).is_file())
            self.assertEqual(saved_a, (work_dir / "asr_segments.json").read_bytes())
        shutil.rmtree(kept_a)

        # 2. Cross-drive EXDEV and Windows open-file PermissionError stand-ins keep source intact
        for err in (OSError(errno.EXDEV, "Invalid cross-device link"),
                    PermissionError(errno.EACCES, "File in use by another process")):
            with self.subTest(error=type(err).__name__), \
                 patch.object(run_manifest.os, "rename", side_effect=err):
                with self.assertRaises(run_manifest.RunStateError):
                    run_manifest.prepare_work_directory(work_dir, self.book_b)
                self.assertEqual(saved_a, (work_dir / "asr_segments.json").read_bytes())

        # 3. Stop/crash between every file operation of swap (set aside A, then restore B)
        kept_b = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_b)))
        saved_b = _seed_work_dir(kept_b, self.book_b, "src_b")
        # Crash right after first rename (dataset_temp -> kept_a), before second rename (kept_b -> dataset_temp)
        real_rename = os.rename
        rename_calls = {"n": 0}

        def crash_on_second_rename(src, dst):
            rename_calls["n"] += 1
            if rename_calls["n"] == 2:
                raise OSError("simulated power loss between renames")
            return real_rename(src, dst)

        with patch.object(run_manifest.os, "rename", side_effect=crash_on_second_rename):
            with self.assertRaises(OSError):
                run_manifest.prepare_work_directory(work_dir, self.book_b)
        # Both books are 100% intact in their kept folders!
        self.assertFalse(work_dir.exists())
        self.assertEqual(saved_a, (kept_a / "asr_segments.json").read_bytes())
        self.assertEqual(saved_b, (kept_b / "asr_segments.json").read_bytes())
        # Retry recovers cleanly and restores book_b!
        prep = run_manifest.prepare_work_directory(work_dir, self.book_b)
        self.assertTrue(prep.resume)
        self.assertEqual(saved_b, (work_dir / "asr_segments.json").read_bytes())
        self.assertEqual(saved_a, (kept_a / "asr_segments.json").read_bytes())

    def test_1b_direct_preparer_force_and_resume_mutex(self):
        cell_dir = Path(tempfile.mkdtemp(dir=self.root))
        work_dir = cell_dir / "dataset_temp"
        kept_a = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_a)))
        _seed_work_dir(work_dir, self.book_a, "in_temp")
        os.rename(work_dir, kept_a)
        _seed_work_dir(work_dir, self.book_b, "in_temp_b")

        old_cwd = os.getcwd()
        os.chdir(cell_dir)
        try:
            # --resume and --force together are rejected cleanly
            with patch.object(sys, "argv", [
                    "preparer", "--audio", str(self.book_a), "--model", str(self.model),
                    "--resume", "--force"]), \
                 patch.object(preparer, "LLAMA_CPP_AVAILABLE", True), \
                 patch.object(preparer, "ensure_preparer_logging", return_value="fixture.log"):
                with self.assertRaises(SystemExit) as bad_exit:
                    preparer.main()
            self.assertEqual(2, bad_exit.exception.code)
            self.assertTrue(kept_a.is_dir())

            # --force clears kept_a and starts fresh without --resume (and does not forward --force to phases)
            phases_run: list[tuple[str, list[str]]] = []

            def fake_phase(cmd, _fd):
                phase = cmd[cmd.index("--phase") + 1]
                phases_run.append((phase, list(cmd)))
                return SimpleNamespace(returncode=0)

            with patch.object(sys, "argv", [
                    "preparer", "--audio", str(self.book_a), "--model", str(self.model), "--force"]), \
                 patch.object(preparer, "LLAMA_CPP_AVAILABLE", True), \
                 patch.object(preparer, "ensure_preparer_logging", return_value="fixture.log"), \
                 patch.object(preparer, "run_phase_with_lock", side_effect=fake_phase):
                with self.assertRaises(SystemExit) as ok_exit:
                    preparer.main()
            self.assertEqual(0, ok_exit.exception.code)
            self.assertFalse(kept_a.exists())
            self.assertEqual(["asr", "annotate"], [phase for phase, _ in phases_run])
            for _, phase_cmd in phases_run:
                self.assertNotIn("--force", phase_cmd)
                self.assertNotIn("--resume", phase_cmd)
        finally:
            os.chdir(old_cwd)

    def test_1e_two_batches_concurrent_lock_and_live_recheck(self):
        cell_dir = Path(tempfile.mkdtemp(dir=self.root))
        work_dir = cell_dir / "dataset_temp"
        saved_a = _seed_work_dir(work_dir, self.book_a, "book_a_work")
        kept_a = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_a)))
        kept_b = Path(run_manifest.get_kept_work_dir(str(work_dir), str(self.book_b)))

        # Batch 1 holds lock -> Batch 2 refuses without touching dataset_temp
        fd1 = run_manifest.acquire_run_lock(work_dir)
        try:
            with self.assertRaisesRegex(run_manifest.RunStateError, "Another preparer run"):
                run_manifest.prepare_work_directory(work_dir, self.book_b)
            self.assertEqual(saved_a, (work_dir / "asr_segments.json").read_bytes())
        finally:
            os.close(fd1)

        # Batch 1 moves book_a to kept_a and seeds book_b in dataset_temp;
        # Batch 2 running next inspects LIVE dataset_temp under lock (moves book_b -> kept_b, NEVER into kept_a!)
        run_manifest.prepare_work_directory(work_dir, self.book_b)
        saved_b = _seed_work_dir(work_dir, self.book_b, "book_b_work")
        run_manifest.prepare_work_directory(work_dir, self.book_c)
        self.assertEqual(saved_a, (kept_a / "asr_segments.json").read_bytes())
        self.assertEqual(saved_b, (kept_b / "asr_segments.json").read_bytes())

    def test_wav_declared_duration_distinguishes_piped_placeholders_from_large_wavs(self):
        cell_dir = Path(tempfile.mkdtemp(dir=self.root))
        info = SimpleNamespace(format="WAV", subtype="PCM_16", samplerate=44100, channels=2)
        for data_size, expected_nonzero in (
            (0x7FFFF000, False),      # 2 GiB piped placeholder
            (0x7FFFFFFF, False),      # 2 GiB-1 piped placeholder
            (0xFFFFFFFF, False),      # 4 GiB piped placeholder
            (0xC0000000, True),       # real ~3 GiB stereo PCM_16 WAV (~5.07 hr)
        ):
            with self.subTest(data_size=hex(data_size)):
                wav_path = cell_dir / f"hdr_{data_size:x}.wav"
                wav_path.write_bytes(
                    b"RIFF" + (36).to_bytes(4, "little") + b"WAVE"
                    + b"data" + data_size.to_bytes(4, "little")
                )
                dur = preparer.get_declared_wav_duration(str(wav_path), info)
                if expected_nonzero:
                    self.assertGreater(dur, 18000.0)
                else:
                    self.assertEqual(0.0, dur)
        # Zero samplerate/channels never divides by zero
        bad_info = SimpleNamespace(format="WAV", subtype="PCM_16", samplerate=0, channels=1)
        self.assertEqual(0.0, preparer.get_declared_wav_duration(str(self.book_a), bad_info))


if __name__ == "__main__":
    unittest.main()

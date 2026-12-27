"""Unfinished Preparer work waits, never stops another book, and is found again (#3901).

The batch, the Preparer's main() and the run manifest are the real code. Only the
three phase processes are replaced, by run_phase() below.
"""
import errno
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hypothesis import example, given, strategies as st

import alexandria_batch_processor as batch
import alexandria_run_manifest as run_manifest
from tests import hypothesis_profile  # noqa: F401
from tests.batch_mock_support import adapt_owner_fixture
from tests.test_preparer_run_state import preparer
from tests.refactor_patch_helpers import patch_family
import zanoba_preparer_audio
import zanoba_preparer_runtime
import zanoba_preparer_transcription

GOOD, EARLY, LATE = "ends well", "fails before the transcription", "fails after the transcription"


class KeptWorkCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"GGUF")
        self.one, self.two, self.three = (self.make_book(name) for name in ("one", "two", "three"))
        self.project = self.root / "project"
        (self.project / "app").mkdir(parents=True)
        adapt_owner_fixture(self)
        for target, name, value in (
                (run_manifest, "START_FOLDERS", (self.project, self.project / "app")),
                (zanoba_preparer_runtime, "LLAMA_CPP_AVAILABLE", True),
                (zanoba_preparer_runtime, "ensure_preparer_logging", lambda *a, **k: "fixture.log"),
                (preparer, "run_phase_with_lock", self.run_phase),
                (batch, "start_owned_subprocess", self.start_child)):
            replaced = patch.object(target, name, value)
            replaced.start()
            self.addCleanup(replaced.stop)
        self.outcome, self.phases, self.log = GOOD, [], ""
        self.folder = self.make_folder()
        self.addCleanup(os.chdir, os.getcwd())

    def make_book(self, name, content=None):
        path = self.root / f"{name}.wav"
        path.write_bytes((content or name).encode())
        return path

    def make_folder(self):
        return Path(tempfile.mkdtemp(dir=self.root))

    def run_phase(self, command, _descriptor):
        """Do what the real phase leaves on disk."""
        phase, resume = command[command.index("--phase") + 1], "--resume" in command
        self.phases.append((phase, resume))
        if self.outcome == EARLY:
            return SimpleNamespace(returncode=1)
        work = Path("dataset_temp")
        if phase == "asr":
            transcript = work / "asr_segments.json"
            transcript.write_text('{"detected_lang": "en", "word_segments": []}', encoding="utf-8")
            scratch = work / "audio_24k_scratch.wav"
            scratch.write_bytes(b"scratch")
            identity = run_manifest.get_manifest(work)["identity"]
            run_manifest.mark_artifact_complete(work, identity, "scratch", scratch)
            run_manifest.mark_artifact_complete(work, identity, "asr", transcript)
        elif self.outcome == LATE:
            if not resume:
                (work / "sample_0000.wav").write_bytes(b"new clip")
            return SimpleNamespace(returncode=1)
        else:
            with zipfile.ZipFile(command[-1], "w") as archive:
                archive.writestr("metadata.jsonl", '{"audio_filepath":"train/clip.wav"}\n')
                archive.writestr("train/clip.wav", b"clip")
        return SimpleNamespace(returncode=0)

    def run_preparer(self, arguments, outcome=GOOD, folder=None):
        """Run the Preparer's main() and return its exit code. self.log has what the user reads."""
        self.outcome, self.phases = outcome, []
        locks, acquire, errors = [], preparer.acquire_run_lock, io.StringIO()

        def own_lock(path):
            locks.append(acquire(path))
            return locks[-1]

        previous = os.getcwd()
        os.chdir(folder or self.folder)
        try:
            with patch.object(sys, "argv", ["preparer", *map(str, arguments)]), patch("sys.stderr", errors), \
                    patch.object(preparer, "acquire_run_lock", own_lock), \
                    patch_family((zanoba_preparer_transcription, preparer), "get_missing_speech_model_message", return_value=None), \
                    self.assertLogs("alexandria", "INFO") as logs, self.assertRaises(SystemExit) as stopped:
                preparer.logger.info("start")
                preparer.main()
        finally:
            os.chdir(previous)
            for descriptor in locks:
                os.close(descriptor)
        self.log = "\n".join(logs.output) + errors.getvalue()
        return stopped.exception.code

    def run_alone(self, audio, *options, outcome=GOOD, folder=None):
        return self.run_preparer(["--audio", audio, "--model", self.model, *options], outcome, folder)

    def start_child(self, command, **_options):
        code = self.run_preparer(command[3:], self.outcome)
        return SimpleNamespace(pid=99999999, stdout=io.StringIO(self.log), returncode=code,
                               poll=lambda: code, wait=lambda **_: code)

    def run_batch(self, audio, outcome=GOOD, *, force=False):
        self.outcome = outcome
        processor = batch.BatchProcessor(str(self.model), force=force, skip_disk_check=True)
        previous = os.getcwd()
        os.chdir(self.folder)
        try:
            with patch("sys.stdout", io.StringIO()), self.assertLogs(batch.logger):
                processor.process_file(str(audio), 1, 1)
        finally:
            os.chdir(previous)
        return bool(processor.results["succeeded"])

    def get_kept(self, audio, folder=None):
        digest = hashlib.sha256(audio.read_bytes()).hexdigest()[:12]
        return (folder or self.folder) / f"dataset_temp_kept_{digest}"

    def get_clips(self, folder=None):
        return {path.read_bytes().decode() for path in (folder or self.folder).glob("dataset_temp*/sample_0000.wav")}

    def stop_book(self, audio, mark, *options, folder=None):
        """Leave the unfinished work of a book, with one clip that the test can recognise."""
        self.run_alone(audio, *options, outcome=LATE, folder=folder)
        ((folder or self.folder) / "dataset_temp/sample_0000.wav").write_bytes(mark.encode())


class KeptWorkTableTests(KeptWorkCase):
    """Every state of dataset_temp x of this book's kept folder x --force x how the book ends."""

    RUN = ("empty", "own", "own, other settings", "other book", "no owner", "linked", "in use", "unreadable")
    KEPT = ("none", "empty", "work", "other settings", "unreadable")

    def setUp(self):
        super().setUp()
        no_sync = patch.object(os, "fsync")  # It is most of the time of this test, and no cell cuts the power.
        no_sync.start()
        self.addCleanup(no_sync.stop)

    def make_templates(self):
        templates = {}
        for state, audio, options in (("own", self.one, ()), ("own, other settings", self.one, ("--min-snr", "3")),
                                      ("other book", self.two, ())):
            self.folder = self.make_folder()
            self.stop_book(audio, "x", *options)
            templates[state] = self.folder / "dataset_temp"
        return templates

    def place(self, template, target, mark):
        shutil.copytree(template, target)
        (target / "sample_0000.wav").write_bytes(mark.encode())
        return mark

    def test_every_state(self):
        templates = self.make_templates()
        real_listdir, real_iterdir, real_is_link = os.listdir, Path.iterdir, run_manifest.is_link_or_junction
        cells = 0
        for run, kept, force, outcome in itertools.product(self.RUN, self.KEPT, (False, True), (GOOD, EARLY, LATE)):
            cells += 1
            with self.subTest(dataset_temp=run, kept=kept, force=force, outcome=outcome):
                self.folder = self.make_folder()
                work, kept_one = self.folder / "dataset_temp", self.get_kept(self.one)
                unreadable, same, own, others = set(), [], [], []
                if run == "empty":
                    work.mkdir()
                elif run in ("no owner", "unreadable"):
                    work.mkdir()
                    (work / "sample_0000.wav").write_text("in run folder")
                    others.append("in run folder")
                    if run == "unreadable":
                        unreadable.add(os.stat(work).st_ino)
                else:
                    state = {"linked": "other book", "in use": "own"}.get(run, run)
                    self.place(templates[state], work, "in run folder")
                    {"own": same, "own, other settings": own}.get(state, others).append("in run folder")
                if kept == "empty":
                    kept_one.mkdir()
                elif kept != "none":
                    self.place(templates["own, other settings" if kept == "other settings" else "own"],
                               kept_one, "in kept folder")
                    {"work": same, "other settings": own}.get(kept, others).append("in kept folder")
                    if kept == "unreadable":
                        unreadable.add(os.stat(kept_one).st_ino)
                before = {*same, *own, *others}

                def listdir(path=".", unreadable=unreadable):
                    if not isinstance(path, int) and os.stat(path).st_ino in unreadable:
                        raise PermissionError(errno.EACCES, "denied", str(path))
                    return real_listdir(path)

                def iterdir(path, listdir=listdir):
                    # Not every Python asks os.listdir() here, so the fault needs a door of its own.
                    # Up to 3.12 the error comes with the first name, not with the call.
                    listdir(path)
                    yield from real_iterdir(path)

                def is_link(path, linked=str(work) if run == "linked" else None):
                    return os.path.abspath(path) == linked or real_is_link(path)

                lock = run_manifest.acquire_run_lock(work) if run == "in use" else None
                with patch.object(os, "listdir", listdir), patch.object(Path, "iterdir", iterdir), \
                        patch.object(run_manifest, "is_link_or_junction", is_link):
                    finished = self.run_batch(self.one, outcome, force=force)
                    log, phases, after = self.log, self.phases, self.get_clips()
                    if lock is not None:
                        os.close(lock)
                    if run in ("linked", "in use"):
                        # The only two states that stop a run. Then nothing moves, and --force deletes nothing.
                        self.assertEqual((False, []), (finished, phases))
                        self.assertIn("is a link" if run == "linked" else "Another preparer run", log)
                        self.assertEqual(before, after)
                        self.assertEqual(run == "in use", self.run_batch(self.three))
                        continue
                    if force or not same:
                        expected = [("asr", False)] + [("annotate", False)] * (outcome != EARLY)
                        waiting = {*others} if force else {*others, *own}
                        used = {"new clip"} if outcome == LATE else set()
                    else:
                        mine = "in run folder" if run == "own" else "in kept folder"
                        expected, waiting = [("annotate", True)], before - {mine}
                        used = {mine} if outcome != GOOD else set()
                        self.assertIn("Found unfinished work of this book", log)
                    self.assertEqual(expected, phases)
                    self.assertEqual(outcome == GOOD, finished)
                    self.assertEqual(waiting | used, after)
                    folders = [path.parent for path in self.folder.glob("dataset_temp_kept_*/sample_0000.wav")]
                    for folder in folders:
                        # Work that this run does not use is named with its place.
                        self.assertIn(str(folder), log)
                    if folders:
                        self.assertIn("MB in", log)
                        self.assertIn("You can delete the folders of books that you don't need.", log)
                    if kept == "unreadable":
                        self.assertIn("its record cannot be read", log)
                    self.assertEqual(bool(own) and not force, "with other settings (min_snr)" in log)
                    self.assertEqual(run == "own" and kept == "work" and not force, "also holds unfinished work" in log)
                    if force and (same or own):
                        self.assertIn("--force: deleted the unfinished work of this book", log)
                    # Whatever happened, the next book is made, and this book still finds its work.
                    self.assertTrue(self.run_batch(self.three), self.log)
                    self.assertEqual(waiting | used, self.get_clips())
                    self.assertTrue(self.run_batch(self.one), self.log)
                    left = self.get_clips()
                    self.assertEqual([("annotate", True)] if used or (same and force is False and waiting & {*same})
                                     else [("asr", False), ("annotate", False)], self.phases)
                    self.assertTrue({*others} <= left)
                shutil.rmtree(self.folder)
        self.assertEqual(240, cells)


class KeptWorkTests(KeptWorkCase):
    def test_batch_leaves_the_decision_to_the_preparer(self):
        for force in (False, True):
            with self.subTest(force=force), patch.object(batch, "start_owned_subprocess", side_effect=OSError("stop")) as start:
                self.run_batch(self.one, force=force)
                command = start.call_args.args[0]
                self.assertEqual((force, False), ("--force" in command, "--resume" in command))

    @unittest.skipIf(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, "needs real missing rights")
    def test_a_folder_with_missing_rights_waits_and_the_book_is_made(self):
        for mode, stopped, force in itertools.product((0o000, 0o100, 0o400, 0o500), (EARLY, LATE), (False, True)):
            with self.subTest(mode=oct(mode), stopped=stopped, force=force):
                self.folder = self.make_folder()
                work, moved = self.folder / "dataset_temp", self.folder / "dataset_temp_kept_unknown"
                self.run_alone(self.one, outcome=stopped)
                (work / "alexandria_asr_x").mkdir()
                before = sorted(path.name for path in work.iterdir())
                work.chmod(mode)
                try:
                    self.assertTrue(self.run_batch(self.one, force=force), self.log)
                    self.assertIn(str(moved), self.log)
                    self.assertTrue(self.run_batch(self.two), self.log)
                finally:
                    for path in self.folder.glob("dataset_temp*"):
                        path.chmod(0o755)
                self.assertEqual(before, sorted(path.name for path in moved.iterdir()))

    def test_a_renamed_or_copied_book_keeps_its_work_and_an_edited_book_starts_again(self):
        self.stop_book(self.one, "clip of one")
        renamed = self.one.rename(self.root / "Renamed Book.wav")
        self.run_alone(self.two)
        self.assertEqual({"clip of one"}, self.get_clips())
        self.assertEqual(0, self.run_alone(renamed, "--output", "another name.zip"))
        self.assertEqual([("annotate", True)], self.phases)

        self.stop_book(self.two, "clip of two")
        copy = self.make_book("copy of two", content="two")
        self.assertTrue(self.run_batch(copy))
        self.assertEqual([("annotate", True)], self.phases)

        self.stop_book(self.two, "before the edit")
        self.two.write_bytes(b"two, edited")
        self.assertTrue(self.run_batch(self.two))
        self.assertEqual("asr", self.phases[0][0])
        self.assertEqual({"before the edit"}, self.get_clips())
        self.two.write_bytes(b"two")
        for archive in self.folder.glob("*.zip"):
            os.utime(archive, (1, 1))  # The batch sees a new ZIP by its time, and some disks count in steps longer than this test.
        self.assertTrue(self.run_batch(self.two))
        self.assertEqual([("annotate", True)], self.phases)

    def test_run_changes_name_every_input_and_setting_but_not_names_and_places(self):
        def identity(audio="a", source="s", place="/x", **options):
            return {"audio": {"path": f"{place}/a.wav", "sha256": audio},
                    "source": source and {"path": f"{place}/s.txt", "sha256": source},
                    "options": {"min_snr": 15, "output": "a.zip", **options}}
        self.assertEqual([], run_manifest.get_run_changes(identity(), identity(place="D:\\y", output="b.zip")))
        for changed, expected in ((identity(audio="b"), ["audio"]), (identity(source=None), ["source"]),
                                  (identity(source="t", min_snr=3), ["min_snr", "source"]),
                                  (identity(new_option=1), ["new_option"]), (None, ["identity"]), ("x", ["identity"])):
            self.assertEqual(expected, run_manifest.get_run_changes(changed, identity()))
            self.assertEqual(expected, run_manifest.get_run_changes(identity(), changed))

    OPTIONS = ("lang", "model", "fallback_model", "min_snr", "chunk_size", "audio_channel", "asr_model_revision", "limit",
               "diarize", "book_title", "output", "summary_output", "val_split", "zip_max_files")

    @given(before=st.dictionaries(st.sampled_from(OPTIONS), st.integers(0, 2)), after=st.dictionaries(st.sampled_from(OPTIONS), st.integers(0, 2)))
    @example(before={"lang": 1}, after={"lang": 2})
    @example(before={"summary_output": 1}, after={"summary_output": 2})
    def test_every_setting_counts_except_the_report_and_the_packing(self, before, after):
        saved, current = ({"audio": {"path": path, "sha256": "a"}, "source": None, "options": options}
                          for path, options in (("/x", before), ("/y", after)))
        expected = {name for name in before.keys() | after.keys() if before.get(name, -1) != after.get(name, -1)}
        self.assertEqual(sorted(expected - {"output", "summary_output", "val_split", "zip_max_files"}),
                         run_manifest.get_run_changes(saved, current))

    def test_a_new_report_path_or_zip_option_still_finds_the_work(self):
        # corpus_run_report.py gives every run a --summary-output of its own.
        self.stop_book(self.one, "clip of one", "--summary-output", str(self.root / "run 1.json"))
        self.assertEqual(0, self.run_alone(self.one, "--summary-output", str(self.root / "run 2.json"),
                                           "--zip-max-files", "50", "--val-split", "0.2"))
        self.assertEqual([("annotate", True)], self.phases)
        self.assertEqual([], list(self.folder.glob("dataset_temp*")))

    def test_a_second_transcription_alone_does_not_mix_with_the_old_clips(self):
        self.stop_book(self.one, "clip of one")
        with patch.object(zanoba_preparer_runtime, "_lazy_import_torch", side_effect=SystemExit("transcribing")):
            self.assertEqual("transcribing", self.run_alone(self.one, "--phase", "asr"))
        self.assertFalse((self.folder / "dataset_temp/sample_0000.wav").exists())
        self.assertEqual(b"clip of one", (self.get_kept(self.one) / "sample_0000.wav").read_bytes())
        self.assertIn("also holds unfinished work of this book (clips: 1)", self.log)
        # run_with_restart.sh repeats a killed run with --resume.
        with patch.object(zanoba_preparer_runtime, "_lazy_import_torch", side_effect=SystemExit("transcribing")):
            self.assertEqual("transcribing", self.run_alone(self.one, "--phase", "asr", "--resume"))
        self.assertFalse((self.folder / "dataset_temp/sample_0000.wav").exists())
        self.assertEqual(b"clip of one", (self.get_kept(self.one) / "sample_0000.wav").read_bytes())
        with patch.object(zanoba_preparer_runtime, "_lazy_import_torch", side_effect=SystemExit("transcribing")):
            self.assertEqual("transcribing", self.run_alone(self.one, "--phase", "asr", "--force"))
        self.assertEqual([], list(self.folder.glob("dataset_temp_kept*")))

    def test_several_folders_of_one_book_get_their_own_names_and_the_right_one_goes_on(self):
        for snr in ("1", "2", "3"):
            self.stop_book(self.one, f"snr {snr}", "--min-snr", snr)
        self.run_alone(self.two)
        self.assertEqual({"snr 1", "snr 2", "snr 3"}, self.get_clips())
        self.assertEqual(1, self.run_alone(self.one, "--min-snr", "2", outcome=LATE))
        self.assertEqual(b"snr 2", (self.folder / "dataset_temp/sample_0000.wav").read_bytes())
        self.assertIn("with other settings (min_snr)", self.log)
        self.assertEqual({"snr 1", "snr 2", "snr 3"}, self.get_clips())

    def test_of_two_copies_the_one_with_more_clips_goes_on(self):
        self.stop_book(self.one, "copy")
        for clips, name in ((2, self.get_kept(self.one)), (1, self.folder / "dataset_temp_kept_z")):
            shutil.copytree(self.folder / "dataset_temp", name)
            for number in range(1, clips):
                (name / f"sample_{number:04}.wav").write_bytes(b"copy")
        self.run_alone(self.two, outcome=EARLY)
        self.assertEqual(1, self.run_alone(self.one, outcome=LATE))
        self.assertTrue((self.folder / "dataset_temp/sample_0001.wav").is_file())
        self.assertEqual(2, self.log.count("also holds unfinished work of this book (clips: 1)"))

    def test_page_and_command_line_find_each_others_work(self):
        page = self.project / "app"
        for start, other in ((self.project, page), (page, self.project)):
            with self.subTest(start=start.name):
                self.stop_book(self.one, "clip of one", folder=start)
                self.run_alone(self.one, "--min-snr", "3", folder=other)
                self.assertEqual("asr", self.phases[0][0])
                self.assertIn(f"Not used: {start / 'dataset_temp'} holds unfinished work of this book", self.log)
                self.assertIn("(min_snr)", self.log)
                self.stop_book(self.two, "clip of two", folder=start)  # now the work of one waits beside it
                self.assertEqual(0, self.run_alone(self.one, folder=other))
                self.assertEqual([("annotate", True)], self.phases)
                self.assertEqual({"clip of two"}, self.get_clips(start))
                lock = run_manifest.acquire_run_lock(start / "dataset_temp")
                try:
                    self.run_alone(self.two, folder=other)  # a run uses that folder now
                finally:
                    os.close(lock)
                self.assertEqual("asr", self.phases[0][0])
                self.assertEqual({"clip of two"}, self.get_clips(start))
                self.stop_book(self.two, "second clip of two", "--min-snr", "3", folder=other)
                self.run_alone(self.one, outcome=EARLY, folder=other)
                self.assertEqual({"second clip of two"}, self.get_clips(other))
                self.assertEqual(0, self.run_alone(self.two, "--force", folder=other), self.log)
                self.assertEqual(set(), self.get_clips(start) | self.get_clips(other))

    def test_a_stop_between_two_moves_loses_nothing(self):
        real_rename = os.rename
        for stop_at in (1, 2):
            for before in (True, False):
                with self.subTest(stop_at=stop_at, before=before):
                    self.folder = self.make_folder()
                    self.stop_book(self.two, "clip of two")
                    self.stop_book(self.one, "clip of one")
                    calls = []

                    def rename(source, target, calls=calls, stop_at=stop_at, before=before):
                        calls.append(target)
                        if len(calls) == stop_at and before:
                            raise SystemExit("power cut")
                        real_rename(source, target)
                        if len(calls) == stop_at:
                            raise SystemExit("power cut")

                    with patch.object(os, "rename", rename):
                        self.assertEqual("power cut", self.run_alone(self.two))
                    self.assertEqual({"clip of one", "clip of two"}, self.get_clips())
                    for audio in (self.two, self.one):
                        self.assertEqual(0, self.run_alone(audio))
                        self.assertEqual([("annotate", True)], self.phases)

    def test_work_on_another_drive_is_copied_and_a_stop_loses_nothing(self):
        page, real_rename, real_copy = self.project / "app", os.rename, shutil.copytree

        def rename(source, target):
            if stop_at_the_name and Path(source).name.endswith("copying"):
                raise SystemExit("power cut")
            if Path(source).parent != Path(target).parent:
                raise error
            real_rename(source, target)

        def stop(*args, **kwargs):
            real_copy(*args, **kwargs)
            raise SystemExit("power cut")

        def fill(*args, **kwargs):
            real_copy(*args, **kwargs)
            raise shutil.Error("No space left on device")

        def fill_every_file(*args, **kwargs):
            real_copy(*args, **kwargs)
            raise shutil.Error([("a", "b", "No space left on device")] * 3000)

        synced, real_sync, stop_at_the_name = [], os.fsync, False
        error = PermissionError(errno.EACCES, "open in another program")
        self.stop_book(self.one, "clip of one", folder=page)
        (page / "dataset_temp/alexandria_asr_x1").mkdir()
        (page / "dataset_temp/my notes.txt").touch(mode=0o444)
        (page / "dataset_temp/audio_24k_scratch.wav").write_bytes(b"large, and made again from the audio")
        (self.folder / "dataset_temp_copy").mkdir()  # A user's own backup.
        (self.folder / "dataset_temp_copy/clip.txt").write_text("mine")
        with patch.object(os, "rename", rename):
            self.assertEqual(2, self.run_alone(self.one))  # Only work on another drive is copied.
            self.assertEqual({"clip of one"}, self.get_clips(page))
            error, stop_at_the_name = OSError(errno.EXDEV, "Invalid cross-device link"), True
            self.assertEqual("power cut", self.run_alone(self.one))
            self.assertEqual({"clip of one"}, self.get_clips(page))
            stop_at_the_name = False
            for copytree, expected in ((stop, "power cut"), (fill, 2), (fill_every_file, 2)):
                with patch.object(shutil, "copytree", copytree):
                    self.assertEqual(expected, self.run_alone(self.one))
                self.assertEqual({"clip of one"}, self.get_clips(page))
            self.assertIn("No space left on device", self.log)
            self.assertIn("3000 files could not be copied", self.log)
            self.assertLess(len(self.log), 5000)
            with patch.object(os, "fsync", lambda fd: (synced.append(os.fstat(fd).st_ino), real_sync(fd))[1]):
                self.assertEqual(1, self.run_alone(self.one, outcome=LATE))
            self.assertIn((self.folder / "dataset_temp/sample_0000.wav").stat().st_ino, synced)
            for name in ("alexandria_asr_x1", "audio_24k_scratch.wav"):
                self.assertFalse((self.folder / "dataset_temp" / name).exists(), name)
            self.assertEqual([("annotate", True)], self.phases)
            self.assertEqual(({"clip of one"}, set()), (self.get_clips(), self.get_clips(page)))
            self.assertEqual([], list(self.folder.glob(".dataset_temp*copying")))
            self.assertEqual("mine", (self.folder / "dataset_temp_copy/clip.txt").read_text())

    def test_an_emptied_record_does_not_win_over_a_finished_transcription(self):
        self.stop_book(self.one, "clip of one")
        for name in ("dataset_temp_kept_a", "dataset_temp_kept_b"):
            shutil.copytree(self.folder / "dataset_temp", self.folder / name)
            (self.folder / name / "sample_0000.wav").unlink()
        (self.folder / "dataset_temp_kept_a/asr_segments.json").unlink()
        shutil.rmtree(self.folder / "dataset_temp")
        self.assertEqual(0, self.run_alone(self.one))
        self.assertEqual([("annotate", True)], self.phases)

    def test_the_decoded_audio_of_a_killed_run_is_deleted_at_the_next_start(self):
        stale = self.folder / "dataset_temp/alexandria_asr_x1"
        stale.mkdir(parents=True)
        (stale / "audio_16k.f32").write_bytes(b"decoded")
        self.assertEqual(1, self.run_alone(self.two, outcome=EARLY))
        self.assertFalse(stale.exists())

    def test_a_folder_that_cannot_move_stops_the_run_and_stays(self):
        for error in (PermissionError(errno.EACCES, "open in another program"), OSError(errno.EXDEV, "another drive")):
            with self.subTest(error=error):
                self.folder = self.make_folder()
                self.stop_book(self.one, "clip of one")
                with patch.object(os, "rename", side_effect=error):
                    self.assertEqual(2, self.run_alone(self.two))
                self.assertIn(error.strerror, self.log)
                self.assertIn(str(self.folder / "dataset_temp"), self.log)
                self.assertEqual([], self.phases)
                self.assertEqual({"clip of one"}, self.get_clips())

    def test_a_run_folder_that_is_a_drive_of_its_own_does_not_make_a_finished_book_fail(self):
        with patch.object(Path, "rmdir", side_effect=OSError(errno.EBUSY, "Device or resource busy")):
            self.assertEqual(0, self.run_alone(self.one))
            self.assertEqual([], list((self.folder / "dataset_temp").iterdir()))
            self.assertEqual(0, self.run_alone(self.two))

    def test_a_real_symlink_is_refused_before_anything_is_deleted(self):
        self.stop_book(self.one, "clip of one")
        target = (self.folder / "dataset_temp").rename(self.folder / "elsewhere")
        try:
            (self.folder / "dataset_temp").symlink_to(target, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"symlinks are not permitted here: {error}")
        for options in ((), ("--force",)):
            self.assertEqual(2, self.run_alone(self.one, *options))
            self.assertIn("must not be a symlink", self.log)
            self.assertEqual(b"clip of one", (target / "sample_0000.wav").read_bytes())

    def test_a_linked_kept_folder_is_left_alone(self):
        self.stop_book(self.one, "clip of one")
        target = (self.folder / "dataset_temp").rename(self.folder / "elsewhere")
        link = self.get_kept(self.one)
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"symlinks are not permitted here: {error}")
        for options in ((), ("--force",)):
            self.assertEqual(0, self.run_alone(self.one, *options))
            self.assertEqual("asr", self.phases[0][0])
            self.assertTrue(link.is_symlink())
            self.assertEqual(b"clip of one", (target / "sample_0000.wav").read_bytes())

    def test_resume_without_own_work_moves_nothing(self):
        self.stop_book(self.one, "clip of one")
        self.assertEqual(2, self.run_alone(self.two, "--resume"))
        self.assertIn("changed (audio)", self.log)
        self.assertEqual(b"clip of one", (self.folder / "dataset_temp/sample_0000.wav").read_bytes())
        self.run_alone(self.two, outcome=EARLY)
        self.assertEqual(0, self.run_alone(self.one, "--resume"))
        self.assertEqual([("annotate", True)], self.phases)

    def test_force_needs_a_start_from_scratch(self):
        self.stop_book(self.one, "clip of one")
        for options in (("--resume",), ("--phase", "annotate"), ("--phase", "enrich")):
            self.assertEqual(2, self.run_alone(self.one, "--force", *options))
            self.assertIn("--force starts from scratch", self.log)
            self.assertEqual({"clip of one"}, self.get_clips())

    def run_annotation_alone(self, *options):
        def annotate(*_args, resume, **_options):
            self.assertTrue(resume)
            self.assertEqual({"clip of one"}, self.get_clips())
            raise SystemExit("annotated")
        with patch.object(preparer, "annotate_chunks", annotate), patch_family((zanoba_preparer_audio, preparer), "_wav_overflow_info", return_value=(True, 1, 0)), \
                patch.object(preparer, "_ffmpeg_decode_to_wav", lambda _source, target, *_a, **_k: Path(target).write_bytes(b"scratch")):
            self.assertEqual("annotated", self.run_alone(self.one, "--phase", "annotate", *options))

    def test_a_wrong_model_path_is_refused_before_hours_of_work(self):
        """The transcription needs no model. A corrected path is another setting, so its result would be lost."""
        self.stop_book(self.one, "clip of one")
        gone, quoted, folder = str(self.root / "gone.gguf"), f'"{self.model}"', str(self.root)
        enrich = ("--enrich-with-llm", "--enrich-narration-style", "--llm-model-path")
        for option, more, paths in (("--model", (), (gone, quoted, folder)), ("--model", ("--force",), (gone,)),
                                    ("--model", ("--fallback-model", folder), (gone,)),
                                    ("--fallback-model", (), (gone, quoted)), ("--fallback-model", ("--force",), (gone,)),
                                    ("--llm-model-path", enrich, (gone, quoted, folder)),
                                    ("--llm-model-path", ("--force", *enrich), (gone,))):
            for wrong in paths:
                with self.subTest(option=option, more=more, wrong=wrong):
                    arguments = [*more, wrong] if more[-1:] == (option,) else [*more, option, wrong]
                    self.assertEqual(2, self.run_alone(self.one, *arguments))
                    self.assertIn(f"{option}: this file does not exist: {wrong}", self.log)
                    self.assertEqual(([], {"clip of one"}), (self.phases, self.get_clips()))
                    self.assertEqual(wrong == quoted, "looked for it in this folder" in self.log)
        self.assertEqual(2, self.run_alone(self.one, "--model", "gone.gguf"))
        self.assertIn(f"The Preparer looked for it in this folder: {self.folder}", self.log)
        self.assertEqual(0, self.run_alone(self.one))
        self.assertEqual([("annotate", True)], self.phases)

    def test_a_missing_model_that_the_run_can_do_without_stops_nothing(self):
        gone, folder = str(self.root / "gone.gguf"), str(self.root)
        for options in (("--llm-model-path", gone), ("--fallback-model", folder),
                        ("--model", gone, "--fallback-model", self.model), ("--model", folder, "--fallback-model", self.model)):
            with self.subTest(options=options):
                self.folder = self.make_folder()
                self.assertEqual(0, self.run_alone(self.two, *options), self.log)
                self.assertEqual([("asr", False), ("annotate", False)], self.phases)

    def test_a_transcription_alone_needs_no_model_for_the_later_steps(self):
        gone = self.root / "gone.gguf"
        with patch.object(zanoba_preparer_runtime, "_lazy_import_torch", side_effect=SystemExit("transcribes")):
            for options in (("--model", gone), ("--enrich-with-llm", "--enrich-narration-style", "--llm-model-path", gone)):
                with self.subTest(options=options):
                    self.assertEqual("transcribes", self.run_alone(self.one, "--phase", "asr", *options), self.log)

    def test_a_finished_transcription_goes_on_without_a_model_that_is_gone(self):
        """A dropped option is another setting, so the user could not go on with the hours of work."""
        extra = self.root / "extra.gguf"
        for option in ("--model", "--fallback-model"):
            for resume in ((), ("--resume",)):
                with self.subTest(option=option, resume=resume):
                    self.folder = self.make_folder()
                    extra.write_bytes(b"GGUF")
                    self.stop_book(self.one, "clip of one", option, extra)
                    extra.unlink()
                    self.assertEqual(0, self.run_alone(self.one, option, extra, *resume), self.log)
                    self.assertEqual([("annotate", True)], self.phases)

    def test_an_enrichment_goes_on_after_an_unused_fallback_model_is_gone(self):
        extra = self.root / "extra.gguf"
        extra.write_bytes(b"GGUF")
        options = ("--fallback-model", extra, "--enrich-with-llm", "--enrich-narration-style", "--llm-model-path", self.model)
        self.stop_book(self.one, "clip of one", *options)
        extra.unlink()
        self.assertEqual(0, self.run_alone(self.one, *options), self.log)
        self.assertEqual([("enrich", True), ("annotate", True)], self.phases)

    def test_no_enrichment_starts_without_a_model_for_the_annotation(self):
        enrich = ("--enrich-with-llm", "--enrich-narration-style", "--llm-model-path", self.model)
        extra = self.root / "extra.gguf"
        extra.write_bytes(b"GGUF")
        self.stop_book(self.one, "clip of one", "--model", extra, *enrich)
        extra.unlink()
        self.assertEqual(2, self.run_alone(self.one, "--model", extra, *enrich))
        self.assertIn(f"--model: this file does not exist: {extra}", self.log)
        self.assertEqual(([], {"clip of one"}), (self.phases, self.get_clips()))

    def test_annotation_started_alone_goes_on_with_its_clips(self):
        self.stop_book(self.one, "clip of one")
        self.run_alone(self.two, outcome=EARLY)
        self.run_annotation_alone()

    def test_a_phase_of_a_run_with_force_does_not_delete_the_work_of_that_run(self):
        self.stop_book(self.one, "clip of one")
        lock = run_manifest.acquire_run_lock(self.folder / "dataset_temp")  # The phase below closes it.
        with patch.dict(os.environ, {run_manifest.LOCK_ENV: str(lock)}):
            self.run_annotation_alone("--resume", "--force")

    def test_leftovers_that_are_no_work_do_not_stop_a_kept_book(self):
        self.stop_book(self.one, "clip of one")
        self.run_alone(self.two, outcome=EARLY)
        work = self.folder / "dataset_temp"
        for name in ("alexandria_asr_x1", "alexandria_diarization_prefix_x2"):
            (work / name).mkdir()
            (work / name / "audio.f32").write_bytes(b"decoded")
        (work / "rejected_chunks.jsonl").write_text("{}\n")
        (work / "my notes.txt").write_text("mine")
        (work / "my folder").mkdir()
        (work / "my folder/page.txt").write_text("mine")
        self.assertEqual(0, self.run_alone(self.one))
        self.assertEqual([("annotate", True)], self.phases)
        left = [path.relative_to(self.folder).as_posix() for path in self.folder.glob("dataset_temp*/**/*") if path.is_file()]
        self.assertEqual(["dataset_temp_kept_unknown/my folder/page.txt", "dataset_temp_kept_unknown/my notes.txt"], sorted(left))

    def test_a_pre_scan_leaves_no_kept_folders(self):
        identity = {"audio": {"path": "a", "sha256": "abc"}, "source": None, "options": {"alignment_report": "r.json"}}
        work = self.folder / "dataset_temp"
        for report, expected in (("r.json", None), (None, "a")):
            identity["options"]["alignment_report"] = report
            run_manifest.ensure_run_manifest(work, identity, fresh=True)
            (work / "asr_segments.json").write_text("{}")
            saved = run_manifest.get_saved_work(work)
            self.assertEqual(expected, saved and saved.get_label())

    def test_what_counts_as_work(self):
        work = self.folder / "dataset_temp"
        manifests = (None, "", "[]", '{"identity": "x", "artifacts": {}}', '{"identity": {"audio": {"path": "a"}}, "artifacts": {}}',
                     '{"identity": {"audio": {"sha256": "../../x"}}, "artifacts": {}}', '{"identity": {"audio"')
        for name, text in itertools.product(("metadata.jsonl", "sample_00012.wav", "asr_segments.json", "enriched_segments.json",
                                             "diarization.json", "audio_24k_scratch.wav", "notes.txt"), manifests):
            with self.subTest(name=name, manifest=text):
                shutil.rmtree(work, ignore_errors=True)
                work.mkdir()
                (work / name).write_text("{}")
                if text is not None:
                    (work / run_manifest.MANIFEST_NAME).write_text(text)
                saved = run_manifest.get_saved_work(work)
                is_work = name in ("metadata.jsonl", "sample_00012.wav", "asr_segments.json", "enriched_segments.json")
                self.assertEqual(is_work, saved is not None)
                self.assertTrue(saved is None or saved.identity is None)
        for artifact in ("asr", "enriched", "scratch"):  # the finished transcription can be outside the folder
            (work / run_manifest.MANIFEST_NAME).write_text(json.dumps(
                {"identity": {"audio": {"path": "a", "sha256": "abc"}}, "artifacts": {artifact: {}}}))
            self.assertEqual(artifact != "scratch", run_manifest.get_saved_work(work) is not None)
        self.assertIsNone(run_manifest.get_saved_work(self.folder / "missing"))

    def test_a_kept_folder_drops_only_the_file_that_can_be_made_again(self):
        self.stop_book(self.one, "clip of one")
        self.assertTrue((self.folder / "dataset_temp/audio_24k_scratch.wav").is_file())
        self.run_alone(self.two)
        self.assertEqual({"sample_0000.wav", "asr_segments.json", run_manifest.MANIFEST_NAME},
                         {path.name for path in self.get_kept(self.one).iterdir()})

    def test_a_finished_transcription_is_still_valid_after_a_move_but_not_under_another_name(self):
        self.stop_book(self.one, "clip of one")
        self.run_alone(self.two)
        kept = self.get_kept(self.one)
        identity = run_manifest.get_manifest(kept)["identity"]
        self.assertTrue(run_manifest.is_verified_artifact(kept, identity, "asr", kept / "asr_segments.json"))
        shutil.copy(kept / "asr_segments.json", kept / "copy.json")
        self.assertFalse(run_manifest.is_verified_artifact(kept, identity, "asr", kept / "copy.json"))
        (kept / "asr_segments.json").write_text('{"detected_lang": "en", "word_segments": [{"word": "x"}]}')
        self.assertFalse(run_manifest.is_verified_artifact(kept, identity, "asr", kept / "asr_segments.json"))

    def test_batch_says_how_much_space_unfinished_work_uses(self):
        self.stop_book(self.one, "clip of one")
        self.stop_book(self.two, "clip of two")
        (self.get_kept(self.one) / "sample_0001.wav").write_bytes(bytes(3 * 1024 ** 2))
        processor = batch.BatchProcessor(str(self.model))
        os.chdir(self.folder)
        with self.assertLogs(batch.logger, "WARNING") as end, patch.object(batch, "save_batch_receipt"):
            processor.print_summary()
        with self.assertLogs(batch.logger, "WARNING") as refusal, patch.object(batch, "check_disk_space", return_value=False), \
                patch.object(batch, "get_audio_duration_seconds", return_value=60):
            self.assertFalse(processor.ensure_disk_space(str(self.three), 1))
        for logs in (end, refusal):
            text = "\n".join(logs.output)
            self.assertIn("Unfinished work uses 5 MB of disk space", text)
            self.assertIn(f"4 MB in {self.get_kept(self.one)}: {self.one}", text)
            self.assertIn(f"1 MB in {self.folder / 'dataset_temp'}: {self.two}", text)
            self.assertIn("You can delete the folders of books that you don't need.", text)
        shutil.rmtree(self.folder / "dataset_temp")
        shutil.rmtree(self.get_kept(self.one))
        self.assertEqual([], run_manifest.get_unfinished_work_lines(self.folder / "dataset_temp"))

    def test_page_says_how_much_space_unfinished_work_uses(self):
        from routers import preparer as page
        with patch.multiple(page, BASE_DIR=str(self.project / "app"), ROOT_DIR=str(self.project)):
            self.assertEqual("", page._get_unfinished_work_hint())
            self.stop_book(self.one, "clip of one", folder=self.project)
            self.stop_book(self.two, "clip of two", folder=self.project / "app")
            hint = page._get_unfinished_work_hint()
            self.assertIn("uses 2 MB", hint)
            self.assertIn("You can delete the folders", hint)
            self.assertNotIn(str(self.root), hint)

    def test_git_and_docker_ignore_kept_folders(self):
        self.assertIn("dataset_temp_kept_*/", (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())
        docker = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("app/dataset_temp/", docker)
        self.assertIn("app/dataset_temp_kept_*/", docker)


if __name__ == "__main__":
    unittest.main()

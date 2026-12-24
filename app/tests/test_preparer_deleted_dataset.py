"""A batch and a finished dataset whose ZIP files were deleted or moved away (#3964).

The batch command and the ZIP publication are the real ones. Only the Preparer child is a stand-in: it publishes a new
set of volumes the way the Preparer does.
"""
from contextlib import contextmanager, suppress
import errno
import io
import itertools
import os
from pathlib import Path
import re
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
import alexandria_zip_publication as publication
from tests import hypothesis_profile  # noqa: F401
from tests.batch_mock_support import adapt_owner_fixture

AGAIN, REFUSED, SKIPPED = "made again", "refused", "skipped"


class DeletedDatasetCase(unittest.TestCase):
    def setUp(self):
        adapt_owner_fixture(self)
        for target, name, value in ((batch, "start_owned_subprocess", self.start_child),
                                    (batch, "log_gpu_stats", lambda *_: None),
                                    (batch.time, "sleep", lambda _: None),   # the pause between two books
                                    (os, "fsync", lambda _: None)):          # no test here stops the computer
            replaced = patch.object(target, name, value)
            replaced.start()
            self.addCleanup(replaced.stop)
        self.addCleanup(os.chdir, os.getcwd())
        self.make_project()

    def make_project(self):
        """A new folder with two books. self.volumes is the number of ZIP files that the next run makes for a book."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        os.chdir(self.root)
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"GGUF")
        self.one, self.two = (self.root / f"{name}.wav" for name in ("one", "two"))
        for book in (self.one, self.two):
            book.write_bytes(book.stem.encode())
        self.volumes, self.started, self.before_child, self.after_child = 1, [], lambda _: None, lambda _: None

    def start_child(self, command, **_options):
        audio, output = (command[command.index(option) + 1] for option in ("--audio", "--output"))
        self.before_child(audio)
        self.started.append((Path(audio).name, "--force" in command))
        stem = output[:-len(".zip")]
        names = [output] if self.volumes == 1 else [f"{stem}_vol{i + 1:02d}.zip" for i in range(self.volumes)]
        with publication.apply_zip_volume_set(output, names) as stage:
            for name in names:
                with zipfile.ZipFile(stage / name, "w") as archive:
                    archive.writestr("metadata.jsonl", f'{{"run": {len(self.started)}}}\n')
                    archive.writestr("train/clip.wav", b"clip")
        self.after_child(audio)
        return SimpleNamespace(pid=99999999, stdout=io.StringIO(""), returncode=0, poll=lambda: 0, wait=lambda **_: 0)

    def run_batch(self, *books, force=False):
        """Run the batch, and return whether all went well. self.log has what the user reads."""
        self.started.clear()
        processor = batch.BatchProcessor(str(self.model), force=force, skip_disk_check=True)
        with patch("sys.stdout", io.StringIO()), self.assertLogs(batch.logger, "INFO") as logs:
            finished = processor.run([str(book) for book in books])
        self.log, self.results = "\n".join(logs.output), processor.results
        return finished

    def get_zips(self, book):
        return sorted(self.root.glob(f"alexandria_dataset_{book.stem}_*.zip"))

    def get_files(self):
        """Every file that belongs to the user, with its content. Locks, logs and the summary are the batch's own."""
        return {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*") if path.is_file()
                and not path.name.endswith(".lock") and "logs" not in path.parts and "batch_results" not in path.name}

    def get_runs(self, book):
        """Which run made each volume that is there."""
        runs = {}
        for path in self.get_zips(book):
            with zipfile.ZipFile(path) as archive:
                runs[path.name.rpartition("_")[2]] = archive.read("metadata.jsonl").decode()
        return runs


class DeletedDatasetTests(DeletedDatasetCase):
    def check_state(self, volumes, gone, force):
        """Delete these volumes of a finished book, run the batch again, and check every file."""
        self.make_project()
        self.volumes = volumes
        self.assertTrue(self.run_batch(self.one, self.two), self.log)
        for folder, name in (("dataset_temp_kept_0123456789ab", "sample_0000.wav"), (".", "notes.txt")):
            (self.root / folder).mkdir(exist_ok=True)
            (self.root / folder / name).write_bytes(b"mine")
        zips = self.get_zips(self.one)
        self.assertEqual(volumes, len(zips))
        for index in gone:
            zips[index].unlink()
        before = self.get_files()
        expected = AGAIN if force or len(gone) == volumes else REFUSED if gone else SKIPPED
        finished = self.run_batch(self.one, self.two, force=force)
        after = self.get_files()

        self.assertEqual(expected != REFUSED, finished, self.log)
        self.assertEqual([("one.wav", force)] * (expected == AGAIN) + [("two.wav", True)] * force, self.started)
        if expected == AGAIN:
            self.assertEqual(volumes, len(self.get_zips(self.one)))
            self.assertEqual(['{"run": 1}\n'], sorted(set(self.get_runs(self.one).values())), "old and new volumes mixed")
        if not force:
            changed = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
            self.assertTrue(all(name.startswith("alexandria_dataset_one_") for name in changed), changed)
            self.assertEqual(expected == AGAIN, bool(changed), "a refused or finished book must stay as it is")
        for name in ("notes.txt", "dataset_temp_kept_0123456789ab/sample_0000.wav"):
            self.assertEqual(b"mine", after[str(Path(name))])
        for index in gone:
            self.assertIn(zips[index].name, self.log)
        text = {(AGAIN, False): "The finished ZIP is gone, so the dataset is made again: ",
                (AGAIN, True): "--force: the dataset is made again and replaces what is left of the old one. Missing: ",
                (REFUSED, True): "use --force, or delete the files that are still there."}.get(
                    (expected, 0 < len(gone) < volumes))
        self.assertEqual(bool(gone), "Missing: " in self.log or "ZIP is gone" in self.log)
        if gone:
            self.assertIn(text, self.log)
        # The dataset is complete again, so the next batch has nothing to do.
        if expected == AGAIN:
            self.assertTrue(self.run_batch(self.one, self.two), self.log)
            self.assertEqual([], self.started)

    def test_every_state(self):
        states = [(volumes, gone) for volumes in (1, 3) for size in range(volumes + 1)
                  for gone in itertools.combinations(range(volumes), size)]
        self.assertEqual(10, len(states))
        for (volumes, gone), force in itertools.product(states, (False, True)):
            with self.subTest(volumes=volumes, gone=gone, force=force):
                self.check_state(volumes, gone, force)

    @given(st.integers(1, 4).flatmap(lambda count: st.tuples(st.just(count), st.sets(st.integers(0, count - 1)))),
           st.booleans(), st.integers(1, 4))
    @example((1, {0}), False, 1)
    @example((2, {1}), False, 1)
    @example((2, {0}), True, 1)
    def test_old_and_new_volumes_never_mix(self, state, force, new_count):
        volumes, gone = state
        self.make_project()
        self.volumes = volumes
        self.run_batch(self.one)
        old = self.get_zips(self.one)
        for index in gone:
            old[index].unlink()
        left = self.get_files()
        self.volumes = new_count
        finished = self.run_batch(self.one, force=force)
        if finished and (gone or force):
            self.assertEqual(new_count, len(self.get_zips(self.one)))
            self.assertEqual({'{"run": 1}\n'}, set(self.get_runs(self.one).values()))
            self.assertEqual([("one.wav", force)], self.started)
        else:
            self.assertEqual(not gone, finished)
            self.assertTrue(len(gone) < volumes)
            self.assertEqual(([], left), (self.started, self.get_files()))

    def test_the_deleted_zip_is_made_again_without_its_receipt_or_its_volume_list(self):
        for suffix, message in ((".complete.json", "The finished ZIP is gone"),
                                (".volumes.json", "completion record missing or invalid, reprocessing")):
            with self.subTest(gone=suffix):
                self.make_project()
                self.run_batch(self.one)
                archive = self.get_zips(self.one)[0]
                archive.unlink()
                Path(str(archive) + suffix).unlink()
                self.assertTrue(self.run_batch(self.one), self.log)
                self.assertIn(message, self.log)
                self.assertTrue(archive.exists())

    def test_deleting_the_rest_is_the_other_way_out_of_a_refusal(self):
        self.volumes = 2
        self.run_batch(self.one)
        first, second = self.get_zips(self.one)
        content = first.read_bytes()
        first.unlink()
        self.assertFalse(self.run_batch(self.one))
        first.write_bytes(content)
        self.assertTrue(self.run_batch(self.one), "the file is back")
        self.assertEqual([], self.started)
        first.unlink()
        second.unlink()
        self.assertTrue(self.run_batch(self.one), self.log)
        self.assertEqual([("one.wav", False)], self.started)

    def test_a_volume_that_goes_while_an_earlier_book_runs(self):
        """The list is checked at the start. A later book can start hours after that."""
        for gone, force, started in ((1, False, ["one.wav"]), (2, False, ["one.wav", "two.wav"]),
                                     (1, True, ["one.wav", "two.wav"])):
            with self.subTest(gone=gone, force=force):
                self.make_project()
                self.volumes = 2
                self.run_batch(self.two)
                volumes = self.get_zips(self.two)
                next(self.root.glob("*.complete.json")).unlink()   # not proved complete, so the batch takes the book
                self.before_child = lambda audio, paths=volumes[:gone]: [
                    path.unlink(missing_ok=True) for path in paths if audio == str(self.one)]
                self.assertEqual(len(started) == 2, self.run_batch(self.one, self.two, force=force), self.log)
                self.assertEqual(started, [name for name, _ in self.started])
                self.assertIn(volumes[0].name, self.log)
                if len(started) == 1:
                    self.assertEqual(['{"run": 1}\n'], list(self.get_runs(self.two).values()))
                else:
                    self.assertEqual({'{"run": 2}\n'}, set(self.get_runs(self.two).values()))

    def test_a_zip_moved_away_right_after_it_was_made_fails_only_that_book(self):
        def move(audio):
            if audio == str(self.one):
                for path in self.get_zips(self.one):
                    path.rename(self.root / "moved.zip")
        self.after_child = move
        self.assertFalse(self.run_batch(self.one, self.two))
        self.assertEqual(["one.wav", "two.wav"], [name for name, _ in self.started])
        self.assertEqual([str(self.two)], [row["file"] for row in self.results["succeeded"]])
        self.assertRegex(self.log, r"The dataset is finished, but \S*alexandria_dataset_one_\w+\.zip was moved or deleted")
        self.assertNotIn("Errno", self.log)

    def test_one_dataset_in_a_bad_state_does_not_stop_the_other_books(self):
        self.run_batch(self.one)
        Path(str(self.get_zips(self.one)[0]) + ".volumes.json").write_text("[]", encoding="utf-8")
        self.assertFalse(self.run_batch(self.one, self.two))
        self.assertEqual([("two.wav", False)], self.started)
        self.assertEqual([str(self.one)], [row["file"] for row in self.results["failed"]])

    @contextmanager
    def unreadable_volumes(self, error):
        """The drive with the ZIP volumes of the first book answers every question about them with this error."""
        def get_answer(look):
            def answer(path, *arguments, **options):
                if re.search(r"_one_\w+_vol\d+\.zip\Z", str(path)):
                    raise error
                return look(path, *arguments, **options)
            return answer

        with patch.object(os, "stat", get_answer(os.stat)), patch.object(os, "lstat", get_answer(os.lstat)), \
                patch.object(Path, "stat", get_answer(Path.stat)), patch.object(Path, "lstat", get_answer(Path.lstat)):
            yield

    def test_a_volume_that_cannot_be_read_now_is_not_gone(self):
        """A drive that does not answer must not start hours of work that replaces the dataset."""
        for code in (errno.EIO, errno.EACCES, errno.ESTALE):
            with self.subTest(errno.errorcode[code]):
                self.make_project()
                self.volumes = 2
                self.run_batch(self.one)
                before = self.get_files()
                with self.unreadable_volumes(OSError(code, "the drive does not answer")):
                    self.assertFalse(self.run_batch(self.one, self.two))
                self.assertEqual([("two.wav", False)], self.started)
                self.assertIn("the drive does not answer", self.log)
                self.assertLessEqual(before.items(), self.get_files().items(), "the dataset of the first book changed")

    def test_a_stop_while_the_zips_are_exchanged_does_not_lock_the_book(self):
        """The Preparer can stop between two moves of the ZIP files: a power cut, or Cancel."""
        replace = os.replace
        for volumes, moves, force in itertools.product((1, 2), range(1, 6), (False, True)):
            with self.subTest(volumes=volumes, moves=moves, force=force):
                self.make_project()
                self.volumes = volumes
                self.run_batch(self.one)
                output = str(self.get_zips(self.one)[0]).replace("_vol01", "")
                names = [path.name for path in self.get_zips(self.one)]
                done = []

                def stop(source, target, moves=moves, done=done):
                    if len(done) >= moves and "volumes-stage" in f"{source}{target}":
                        raise SystemExit
                    replace(source, target)
                    done.extend(["move"] * ("volumes-stage" in f"{source}{target}"))

                with patch.object(os, "replace", stop), patch.object(publication, "_recover_publication", side_effect=SystemExit), \
                        suppress(publication.ZipPublicationError, SystemExit):
                    with publication.apply_zip_volume_set(output, names) as stage:
                        for name in names:
                            (stage / name).write_bytes(b"new")
                next(self.root.glob("*.complete.json")).unlink()
                self.assertTrue(self.run_batch(self.one, self.two, force=force), self.log)
                self.assertEqual(volumes, len(self.get_zips(self.one)))
                self.assertEqual([], list(self.root.glob("*.pending.json")) + list(self.root.glob(".*.volumes-stage-*")))

    def test_the_message_comes_once_for_each_book(self):
        self.run_batch(self.one, self.two)
        for book in (self.one, self.two):
            self.get_zips(book)[0].unlink()
        self.assertTrue(self.run_batch(self.one, self.two))
        self.assertEqual(2, self.log.count("The finished ZIP is gone"))

    def test_other_readers_still_refuse_an_incomplete_dataset(self):
        self.volumes = 2
        self.run_batch(self.one)
        gone, there = self.get_zips(self.one)
        output = str(gone).replace("_vol01", "")
        gone.unlink()
        with self.assertRaises(FileNotFoundError):
            with publication.ensure_zip_family_readable(output):
                self.fail("a reader got an incomplete dataset")
        with publication.ensure_zip_family_readable(output, skip_missing=True) as snapshot:
            self.assertEqual(([gone.name], [there.name]), (snapshot["missing"], list(snapshot["files"])))


if __name__ == "__main__":
    unittest.main()

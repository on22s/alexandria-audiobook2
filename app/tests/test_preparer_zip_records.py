"""A damaged record of the ZIP step is named before the work begins, and not hours later (#3978)."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import alexandria_batch_processor as batch
import alexandria_preparer_rocm_compatible as preparer
import alexandria_zip_publication as publication
from tests.test_preparer_speech_steps import MainCase
import zanoba_preparer_runtime

JOURNAL, LIST = publication.JOURNAL_SUFFIX, publication.MANIFEST_SUFFIX
DAMAGED = {"empty": "", "cut": '{"volumes": ["x', "zeros": "\0" * 40, "nested": "[" * 200000, "other": "[1]",
           "bad name": '{"volumes": ["x_\\u0000.zip"]}', "half letter": '{"volumes": ["x_\\ud800.zip"]}'}


def publish(folder, name, volumes=None):
    volumes = volumes or [name]
    with publication.apply_zip_volume_set(Path(folder, name), volumes) as stage:
        for volume in volumes:
            (stage / volume).write_bytes(volume.encode())


def get_files(folder):
    return {str(path.relative_to(folder)): path.read_bytes() for path in Path(folder).rglob("*")
            if path.is_file() and not path.name.endswith(".lock")}


class ZipRecordTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root, self.elsewhere = Path(folder.name).resolve() / "output", Path(folder.name).resolve() / "elsewhere"
        self.root.mkdir()
        self.elsewhere.mkdir()
        self.output = self.root / "x.zip"

    def get_refusal(self, output=None):
        before = get_files(self.root)
        with self.assertRaises(publication.ZipPublicationError) as refused:
            publication.ensure_zip_output_ready(output or self.output)
        self.assertEqual(before, get_files(self.root))
        return str(refused.exception)

    def do_what_it_says(self, message):
        names = message.split("then start again: ")[1].splitlines()[0].split(", ")
        for name in names:
            shutil.move(self.root / name, tempfile.mkdtemp(dir=self.elsewhere))
        return names

    def test_each_damage_of_each_record_is_named_and_the_advice_works(self):
        for kind, content in DAMAGED.items():
            for suffix in (JOURNAL, LIST):
                with self.subTest(kind=kind, suffix=suffix):
                    publish(self.root, "x.zip", ["x_vol01.zip", "x_vol02.zip"])
                    publish(self.root, "x_2.zip")
                    record = Path(str(self.output) + suffix)
                    record.write_text(content)
                    stage = self.root / ".x.zip.volumes-stage-abc"
                    if suffix == JOURNAL:
                        (stage / "previous").mkdir(parents=True)
                        (stage / "previous/x_vol03.zip").write_bytes(b"the only copy")
                    message = self.get_refusal()
                    self.assertIn(str(record), message.splitlines()[0])
                    self.assertIn("empty", message)
                    expected = {"x_vol01.zip", "x_vol02.zip", "x.zip" + LIST} | (
                        {record.name, stage.name} if suffix == JOURNAL else set())
                    if suffix == JOURNAL:
                        self.assertIn(f"Do not delete {stage.name}", message)
                    self.assertEqual(expected, set(self.do_what_it_says(message)))
                    publication.ensure_zip_output_ready(self.output)
                    publish(self.root, "x.zip")
                    self.assertEqual(b"x_2.zip", (self.root / "x_2.zip").read_bytes())
                for path in self.root.iterdir():
                    path.unlink()

    def test_a_damaged_record_of_another_dataset_stops_only_the_names_that_it_can_own(self):
        for suffix in (JOURNAL, LIST):
            publish(self.root, "x.zip")
            Path(str(self.output) + suffix).write_text("")
            self.assertIn(f"x.zip{suffix}", self.get_refusal(self.root / "x_2.zip"))
            for free in ("y.zip", "x2.zip", "ax.zip"):
                publication.ensure_zip_output_ready(self.root / free)
            for path in self.root.iterdir():
                path.unlink()

    def test_a_good_record_of_a_stopped_exchange_is_settled(self):
        for name in ("x.zip", "x_2.zip"):
            with patch.object(publication, "_retire_publication", side_effect=OSError("stopped here")), \
                    self.assertRaisesRegex(publication.ZipPublicationError, "stopped here"):
                publish(self.root, "x.zip")
            self.assertTrue(Path(str(self.output) + JOURNAL).exists())
            publication.ensure_zip_output_ready(self.root / name)
            self.assertFalse(Path(str(self.output) + JOURNAL).exists())
            self.assertEqual(b"x.zip", self.output.read_bytes())
            publish(self.root, name)

    def test_a_name_on_the_list_of_another_dataset_is_refused(self):
        publish(self.root, "x.zip", ["x_anna.zip", "x_bert.zip"])
        self.assertIn("x_anna.zip is one of the ZIP files of the dataset x.zip. Choose another output name.",
                      self.get_refusal(self.root / "x_anna.zip"))
        publication.ensure_zip_output_ready(self.root / "x_carl.zip")

    def test_a_dataset_that_another_program_reads_now_does_not_stop_the_start(self):
        publish(self.root, "x.zip")
        with publication.ensure_zip_family_readable(self.output):
            publication.ensure_zip_output_ready(self.output)

    def test_a_missing_output_folder_is_named(self):
        self.assertIn(f"The folder for the dataset does not exist: {self.root / 'new'}",
                      self.get_refusal(self.root / "new/x.zip"))

    def test_a_record_without_a_name_stops_nothing(self):
        for suffix in (JOURNAL, LIST):
            (self.root / suffix).write_text("")
        self.assertEqual([], publication.ensure_recovered_zip_folder(self.root))
        publication.ensure_zip_output_ready(self.output)
        publish(self.root, "x.zip")
        self.assertEqual(self.output, publication.get_zip_archive_family(self.output))

    def test_the_folder_check_of_a_batch_returns_every_damaged_record(self):
        for number, content in enumerate(DAMAGED.values()):
            Path(self.root, f"{number}.zip{JOURNAL}").write_text(content)
        errors = publication.ensure_recovered_zip_folder(self.root)
        self.assertEqual(len(DAMAGED), len(errors))


class PreparerStartTests(MainCase):
    def test_a_damaged_record_stops_the_start_before_any_phase_and_before_force_deletes(self):
        self.assertEqual((9, ["asr"]), self.run_main("--output", "x.zip")[:2])
        transcript = self.root / "dataset_temp/asr_segments.json"
        transcript.write_text("{}")
        for suffix in (JOURNAL, LIST):
            record = Path("x.zip" + suffix)
            record.write_text("")
            for options in ([], ["--force"], ["--phase", "annotate"]):
                with self.subTest(suffix=suffix, options=options):
                    code, phases, text = self.run_main("--output", "x.zip", *options)
                    self.assertEqual((2, []), (code, phases))
                    self.assertIn("Move these to another folder, then start again: x.zip" + suffix, text)
                    self.assertEqual("{}", transcript.read_text())
            record.unlink()
        self.assertEqual((9, ["asr"]), self.run_main("--output", "x.zip", "--force")[:2])

    def test_the_transcription_alone_needs_no_output(self):
        Path("x.zip" + JOURNAL).write_text("")
        with patch.object(zanoba_preparer_runtime, "_lazy_import_torch", side_effect=SystemExit(7)):
            self.assertEqual(7, self.run_main("--output", "x.zip", "--phase", "asr")[0])


class BatchCommandTests(unittest.TestCase):
    def test_a_damaged_record_fails_its_own_book_before_the_batch_starts(self):
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            self.addCleanup(os.chdir, previous)
            names = [f"{number}.wav" for number in range(2 * len(DAMAGED) + 1)]
            for name in ("model.gguf", *names):
                Path(name).write_bytes(b"x")
            damaged = [(suffix, content) for suffix in (JOURNAL, LIST) for content in DAMAGED.values()]
            for name, (suffix, content) in zip(names, damaged, strict=False):
                Path(batch.get_output_name(name) + suffix).write_text(content.replace("x_", Path(
                    batch.get_output_name(name)).stem + "_"))
            processor = batch.BatchProcessor("model.gguf")
            self.assertEqual(names[-1:], processor.validate_files(names))
            failed = processor.results["failed"]
            self.assertEqual(names[:-1], [entry["file"] for entry in failed])
            for entry in failed:
                self.assertIn("then start again: ", entry["reason"])
            os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
